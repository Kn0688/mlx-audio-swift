# 性能优化复盘记录

> 个人复盘文档。记录 2026-08 对 FireRedASR2 和 Whisper 两轮推理性能优化的
> 完整过程、数据和结论，便于后续复盘与继续优化。
> 相关提交:`a967447`(FireRed 优化)、`0fb6116`(FireRed 文档)、
> `ab2f357`(Whisper 优化)、`05bb684`(Whisper 文档)。

## 结果总览

| 模型 | 整体 RTF | 模型加载 | 转写一致性 | 验证 |
|---|---|---|---|---|
| FireRedASR2 (fp32 1.1B) | 0.571 → **0.222**(2.6x) | 1.8s → 1.3s | 5/5 逐字一致 | 11/11 单元测试 |
| Whisper medium (fp32) | 0.123 → **0.105**(~15%) | 1.4s → 1.2s | 5/5 逐字一致 | 7/7 单元测试 |
| Parakeet TDT 0.6B (bf16) | 0.0123 → 0.0123(**持平**) | 持平 | 5/5 逐字一致 | Parakeet/Canary/BatchParity 全过 |

测试集:5 个 16kHz wav(afconvert 从 Tests/media 转出，共 64.9s 音频，含
1.5s~30s 不同时长),Apple Silicon,MLX 默认 GPU device。
bench 工具:`tools/firered-export/bench`、`tools/whisper-export/bench`、
`tools/parakeet-export/bench`(注意它的参数序是 `bench <wav_dir> <out.jsonl> [model_repo]`,和前两个不同)。

---

## 一、FireRedASR2(RTF 0.571 → 0.222)

### 已落地的优化

1. **位置编码向量化**(`FireRedASR2Model.swift`)
   encoder rel-pos(5000×1280)和 decoder abs-pos 原本在 init 里用 Swift 双重
   循环逐元素算 sin/cos 再拼 ~51MB 的 `[Float]`。改成 MLX 外积 +
   `sin`/`cos`/`stacked` 一次图求值。这是加载时间 1.8s→1.3s 的主因。
   注意 FireRed 是 sin/cos **交错**排布，Whisper 是 **前后两段**排布，别搞混。

2. **beam 顺序不变时跳过 KV cache gather**(收益最大的一项)
   原实现每个 decode step 都对 16 层的 K/V 按 `beamIndices` 做 `take` 重排，
   哪怕顺序没变(beam search 大多数步顺序不变)。加 identity 检查后，长解码
   收益极大:noisy_audio(10s)从 25.1s → 4.2s(**5.9x**)。

3. **cross-attn K/V 先投影再 tile**
   原来先 `repeated(encoderOutput, beam)` 再对 3 份相同内容做 16 层投影。
   改成 batch=1 投影一次再 tile。**注意:MLX 的 SDPA 不支持 batch 维广播**
   (K/V 的 batch 必须等于 Q,C++ 层直接抛错)，所以 tile 这步省不掉，只能
   省投影计算。

4. **`log(softmax(x)+1e-10)` → 融合的 `logSoftmax`**(MLXNN 里有现成的)。

5. **encoder attention 去掉 4 次多余 transpose**:rel-pos bias 直接在
   `[B, H, T, dK]` 布局下加(reshape 成 `[1, H, 1, dK]`)，不用转来转去。

6. **fbank 的 mel 滤波器组 + 汉明窗缓存为静态常量**(`FireRedASR2Audio.swift`)
   原来每次 `generate` 都跑 Swift 循环重建(257×80 双重循环)。静态 `MLXArray`
   非 Sendable，需要 `nonisolated(unsafe)`。

### 顺带发现并修复的正确性 bug

**`topK` 的 2D 分支用错了 gather 语义**:`take(x, indices, axis: -1)` 在 MLX
里对 2D 索引是展开成 `[B, B, k]`(索引不随行绑定)，导致 beam>1 时所有候选
token 都拿 beam 0 那行的分数打分。正确做法是 `takeAlong`。
beam=1 恰好正确所以单 beam 没事;默认 beamSize=3 一直踩着。
实测修复后真实模型转写不变(top token 优势明显时 bug 不影响结果),toy 模型
上行为已纠正并钉死在测试里。

### 放弃/未做的项

- **KV cache 预分配 buffer**(每步 concat 是 O(T²) 拷贝):Whisper 那边已有
  同款实现可借鉴，但 FireRed 这波收益已经够大，改动偏大留给下次。
- **argPartition 替代 argSort**:topK 对 8667 词表全排序，但 GPU 上单 kernel
  开销本来就小，argPartition 收益不确定，没赌。
- **finished beam 提前踢出 batch**:实现复杂度高，收益取决于提前结束频率。
- encoder rel-pos attention 换 SDPA:score 是 `AC + relShift(BD)` 两项之和,
  拆不成单个 QK^T,BD 本来就要物化，换了也省不了。

---

## 二、Whisper(RTF 0.123 → 0.105)

Whisper 起点比 FireRed 高(上个 commit 已做过一轮：预分配 KV buffer、
cross-KV 缓存、SDPA、mel 缓存、混合量化加载),剩余空间小。

### 已落地的优化

1. **suppression mask per-chunk 预计算**(主要收益):原来每个 decode step
   都新建 2~3 个 51865 长度的 `[Float]` mask + 对应 kernel,而 mask 在整个
   chunk 内固定。现在只建两个(首步含 `beginSuppressTokens`、后续步不含),
   循环里每步一次加法。删除了 `suppressLogits`/`suppressFromIndex`。
2. **STFT Hann 窗缓存**(与 mel filterbank 同款静态缓存)。
3. **`whisperSinusoids` 向量化**(mlx-whisper 格式 checkpoint 加载时的
   1500×640 次 sin/cos 循环)。

### 重要教训:encoder 变长输入不可行(已回退)

**尝试**:Whisper 所有参考实现都把音频 zero-pad 到 30s 再送 encoder,1.5s
的音频也跑满 1500 帧。改成按实际长度跑(encoder 结构完全支持变长),短音频
encoder 工作量降 10~20 倍。

**结果**:bench 直接打脸——decoder 失去 padded 帧上下文后**不发射 EOT,
陷入重复循环**("intention intention intention ..." 跑满 maxTokens),整体
RTF 反而从 0.123 劣化到 0.307。30s padding 是 Whisper 训练范式的一部分,
是 load-bearing 的,whisper.cpp / faster-whisper 都留着它不是没道理。

结论写进了 `padOrTrimToWindow` 注释和两个 README，避免后人再试。

---

## 三、Parakeet(RTF 持平——本来就够快)

起点是三个模型里最高的：编译融合的 TDT decode step(整个 step 一张
`compile` 图)、可选编译 encoder、hybrid 批解码、bf16 计算、SDPA + additive
mask 的 rel-pos 技巧都已就绪。本轮只做清理性质的小项:

1. **`NemoRelPositionalEncoding.calculatePE` 向量化**(9999×512 次 Swift 循环
   → 外积 + sin/cos)。NeMo 系共享,Canary/NemotronASR 同款受益。
2. **`ParakeetAudio` 的 window/melFilters 缓存**:原来每次调用重建,
   `generateStream` 是 5s chunk——每 5 秒音频重建一次 mel 滤波器组。
3. **CTC 变体解码逐帧 `.item()` → 一次 `asArray`**:30s 音频省 ~375 次 GPU
   同步。**只影响 CTC 变体**(FastConformer-CTC 类),parakeet-tdt 不走此路。
4. **加载合并 cast**:原来 fp32 全量 `update` 一遍、再整体 cast bf16 第二遍;
   现在加载时直接 cast,2.5GB 权重只过一遍。

**结果:热缓存公平对比 RTF 0.0123 → 0.0122,持平。** 收益在 bench 覆盖不到
的路径(流式 chunk、CTC 变体、NeMo 系加载)。改动行为不变、测试钉死,属于
"值得留着的清理",不是性能故事。

### 测量陷阱:Metal PSO 预热(重要教训)

首轮 before bench 跑出 RTF 0.0519,其中首个文件的 2.72s 里约 2.4s 是 **Metal
PSO(pipeline state)首次编译**——系统级缓存、跨进程共享,新 metallib 的第一次
运行必付。stash 重测热缓存基线后 before 变成 0.0123,与 after 持平。
**教训:bench 对比必须在同一 metallib 下先暖机一轮,或丢弃首轮数据,
否则会把 PSO 编译误算成优化收益(差点误报 4 倍)。**

---

## 四、方法论(可复用)

1. **行为固化测试先行(capture-and-pin)**:先用 `print` + 占位断言跑一轮
   抓到基线值，再钉进 `#expect`。本次固化了：位置编码公式、fbank/log-mel
   数值、topK 语义、beam search 完整输出。优化改动必须保持这些测试绿。
2. **真机 bench 前后对比**:`git stash` → 构建 bench → 跑 → `stash pop` →
   重建 → 再跑。判定标准:**转写文本逐字一致 + RTF 下降**;文本漂移的优化
   (如 Whisper 变长)直接回退。
3. **单元测试命令**(Xcode 16.4 / Swift 6.1):
   ```bash
   xcodebuild test -scheme MLXAudio-Package -destination 'platform=macOS' \
     MACOSX_DEPLOYMENT_TARGET=14.0 -parallel-testing-enabled NO \
     -only-testing:MLXAudioTests/FireRedASR2Tests \
     -only-testing:MLXAudioTests/WhisperTests CODE_SIGNING_ALLOWED=NO
   ```
4. **bench 工具构建**(需要 swift.org 6.2 toolchain + 手动链接 metallib):
   ```bash
   cd tools/<name>-export
   TOOLCHAINS=org.swift.624202602241a swift build -c release --product bench
   xcrun -sdk macosx metallib .build/metal/*.air -o .build/release/mlx.metallib
   .build/release/bench <model_dir> <wav_dir> out.jsonl
   ```
5. **Swift 6.1 严格并发常见坑**:静态缓存 `MLXArray` 要 `nonisolated(unsafe)`;
   `@main` 的 async main 是 MainActor 隔离,跨隔离返回非 Sendable 类型会报错
   (本次给 `LoadedSTSModel` 补了 `@unchecked Sendable`)。

## 五、后续候选(按预期收益排序)

1. **FireRedASR2 KV cache 预分配 buffer**(参照 `WhisperLayerCache` 的
   slice-assignment 实现),消掉每步 concat 的 O(T²) 拷贝。
2. **FireRedASR2 finished beam 提前踢出 batch**。
3. Whisper: 运行时层面已没有明显空间,再往下就是量化部署(工具已就绪:
   encoder int8 + decoder int4,embed_tokens 也要量化——它是解码每步最大的
   权重传输)。
4. Parakeet: 推理侧已榨干(int8 RTF 0.0088 = 114x 实时);若还要压加载时间,
   可以 profile 一遍 `fromDirectory` 看 safetensors 读取和 `compile` 首 trace
   的分布。

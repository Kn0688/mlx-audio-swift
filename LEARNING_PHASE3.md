# 阶段 3：STT 深入（2-3 天）

> 个人学习文档，不提交仓库。对应 `LEARNING_PLAN.md` 阶段 3。
> 目标：吃透 encoder-decoder ASR 的完整实现——工厂加载、Whisper、FireRedASR2、量化加载路径。
> 全部内容基于实际源码，行号均可跳转核对。主线：Day 1 协议+工厂+Whisper 架构，Day 2 Whisper decode 机制，Day 3 FireRedASR2 + 范式对比 + 实战。

---

# Day 1：协议层、工厂、Whisper 架构

## 1.1 STT 协议层（`Sources/MLXAudioSTT/Generation.swift`）

```
STTGenerationModel (protocol)
  ├── defaultGenerationParameters: STTGenerateParameters
  ├── generate(audio: MLXArray, generationParameters:) -> STTOutput
  └── generateStream(...) -> AsyncThrowingStream<STTGeneration, Error>

STTGenerateParameters：maxTokens / temperature / topP / topK /
  language / chunkDuration / repetitionPenalty /
  kvBits + kvGroupSize + quantizedKVStart（KV cache 量化，可选）

STTGeneration:  .token(String) | .info(STTGenerationInfo) | .result(STTOutput)
STTOutput:      text / segments? / language? / 各种 token 计数与耗时
```

注意两个"找起来不顺"的点：

- `STTOutput`/`STTGeneration` 定义在 `Models/GLMASR/STTOutput.swift`——历史遗留位置，但它是**全模块共享**的公共类型。
- STT 的输出是文本，所以不用 Core 的 `AudioGeneration`（那是 TTS/STS 的）。

## 1.2 工厂：`STT.loadModel`（`MLXAudioSTT.swift`）

```
loadModel(modelRepo:)
     │
     ▼
ModelUtils.resolveModelType(repoID)          ← 阶段 2 学过：先下载/命中缓存，
     │                                         读 config.json
     ▼
model_type → architecture → model_version → repo 名首段
     │ 得到字符串（可能 nil）
     ▼
normalizedModelType() ?? inferModelType(from: repo 名)   ← 双保险
     │  inferModelType: repo 名 contains "whisper" → "whisper" 等 14 条规则
     ▼
switch resolved {
  case "whisper":     WhisperModel.fromPretrained(...)
  case "fireredasr2": FireRedASR2Model.fromPretrained(...)
  ... 共 14 个模型族
}
     ▼
fromPretrained → resolveOrDownloadModel → fromDirectory（阶段 2 的加载流程）
```

要点：

- **双重推断**：config.json 字段优先；repo 名兜底。所以 `mlx-community/whisper-medium-mlx` 即使 config 里没写 model_type 也能正确路由。
- 新模型接入 = ① 工厂 switch 加 case ② `inferModelType` 加规则 ③ 实现 `STTGenerationModel`。对照 `ADDING_A_MODEL.md`。
- 本地目录：走工厂时传路径字符串（工厂支持含 config.json 的本地目录），或直接 `fromDirectory`（阶段 2 已学）。

## 1.3 Whisper 架构总览（`Models/Whisper/`，5 个文件 1630 行）

```
                        输入: 16kHz 单声道波形
                               │
              WhisperAudio.encoderFeatures（pad/trim 到 30s + log-mel）
                               ▼
                    features [1, nFrames≤3000, nMels]
                               │
        ┌──────────────────────┴──────────────────────┐
        ▼ ENCODER (WhisperLayers.swift:110)           │
  conv1 (nMels→d, k=3,s=1) → GELU                     │
  conv2 (d→d, k=3,s=2)     → GELU   ← 时间维减半      │
  + embed_positions.weight[0..<T]  ← 可学习位置嵌入    │
  N × WhisperEncoderLayer:                            │
     LN → self-attn → +res → LN → fc1→GELU→fc2 → +res │
  layerNorm                                           │
        │                                             │
        ▼ encoderHidden [1, T/2, d]                   │
        │                                             │
        ▼ DECODER (WhisperLayers.swift:294)           │
  embed_tokens(tokens) + embed_positions              │
  N × WhisperDecoderLayer:                            │
     LN → self-attn(KV cache, causal) → +res          │
     LN → cross-attn(encoderHidden, KV cache) → +res  │
     LN → fc1→GELU→fc2 → +res                         │
  layerNorm                                           │
        │                                             │
        ▼ projectToVocab = embedTokens.asLinear  ← tied embedding（权重共享）
   logits [vocab]
```

关键事实：

- **tied embedding**：输出投影和 token 嵌入共享同一张 `[vocab, d]` 矩阵（`WhisperLayers.swift:363-365`）。这就是为什么量化它收益大——decode 每步都要读它做 logits 投影。
- **k_proj 无 bias**（`WhisperLayers.swift:29`），其他投影都有——加载 checkpoint 时如果对不上会报 verify 错误，这是 Whisper 的已知特征。
- encoder 的 conv stem：conv2 stride=2，3000 帧 mel → 1500 帧隐状态（30s 音频对应 1500 个 encoder 位置）。
- `WhisperSubmodels`（`:372`）包一层 `model.encoder.*`/`model.decoder.*`，让 HF checkpoint 的 key 直接对上 Module 树路径。

## 1.4 两种 checkpoint 布局与 sanitize（`WhisperModel.swift:341-510`）

```
检测: key 含 ".blocks." → mlxWhisper 布局，否则 huggingFace 布局

huggingface 布局 (openai/whisper-*):
  proj_out.weight            → 丢弃（tied，用 embed_tokens）
  缺 "model." 前缀           → 补上
  conv1/conv2.weight [out,in,k] → 转置成 MLX 的 [out,k,in]
                               （条件判断 shape[2]==3 && shape[1]!=3 → 幂等，
                                已转置过的 MLX checkpoint 不会被二次转置）

mlxWhisper 布局 (mlx-community/whisper-*):
  encoder.blocks.0.attn.query → model.encoder.layers.0.self_attn.q_proj
  attn_ln → self_attn_layer_norm,  mlp1/mlp2 → fc1/fc2,  ln_post → layer_norm ...
  alignment_heads            → 丢弃
  缺 encoder 位置嵌入         → 现场合成正弦表 whisperSinusoids()
```

**为什么需要 sanitize**：PyTorch 生态有两种权重命名/布局，而 MLX Module 树的 key 是唯一的。sanitize 是"任意外部格式 → 本模型树"的适配层。这也是每个模型 `fromDirectory` 的标准一环。

## 1.5 WhisperAudio 与 Core DSP 的差异（`WhisperAudio.swift`）

阶段 2 学的 `computeMelSpectrogram` 是通用版；Whisper 用自己的 `logMelSpectrogram`，差异点：

| 差异 | 通用版（DSP.swift） | Whisper 版 | 原因 |
|------|---------------------|-----------|------|
| mel 刻度 | htk | **slaney** | 对齐 OpenAI 官方预处理 |
| 帧数 | 全保留 | **丢弃最后一帧** | 对齐 `torch.stft(center=True)` |
| 滤波器组 | 每次现算 | **按 nMels 缓存**（`filterCache`） | 80/128 两种，反复用 |
| 窗口 | `hanningWindow(size:)` | 内联周期 Hann | 实现对齐 |

教训：**mel 前端的细节差一点都不行**——帧对齐、窗函数周期/对称、刻度选择都会影响识别率。复刻模型时第一件事是对齐前端。

### Day 1 动手任务

- [ ] W1. 跟踪一次 `STT.loadModel(modelRepo: "mlx-community/whisper-medium-mlx")` 的完整调用链（用本文 1.2 的图），在每一层找到对应代码行。
- [ ] W2. 打印 Whisper 参数树：加载模型后 `model.parameters().flattened()` 统计 encoder/decoder 各多少 key，确认 `proj_out` 不存在、`embed_tokens` 被复用。
- [ ] W3. 用 `Tests/media` 的短音频跑 `WhisperAudio.logMelSpectrogram`，对比阶段 2 通用版 `computeMelSpectrogram` 的输出 shape 和数值范围差异。

---

# Day 2：Whisper decode 机制（本阶段核心）

## 2.1 长音频分块（`WhisperModel.swift:166-183`）

```
音频 > 30s  →  切成不重叠的 30s 窗口，各自独立转录，文本拼接
              （无上下文传递，无重叠——简单但边界处可能切词）

chunk 0 [0s, 30s)   chunk 1 [30s, 60s)   chunk 2 [60s, 83.5s)
     │                   │                    │
     └─► 各自: mel → encoder → decode ─► text ─┴─► joined
```

每个 chunk 独立跑 encoder + decode；`detectedLanguage` 取第一个 chunk 的结果（`:125`）。**已知局限**：语言检测每个 chunk 都会重复跑（transcribeChunk 内），review #9 提过可缓存优化。

## 2.2 单 chunk 转录主循环（`WhisperModel.swift:187-291`）

```
① features = encoderFeatures(audio)         [1, 3000, nMels]
② encoderHidden = encoder(features)         [1, 1500, d]      ← 每 chunk 一次
③ 语言检测（可选，见 2.3）
④ prompt = [SOT, lang?, transcribe?, notimestamps]   ← buildPromptTokens
⑤ PREFILL: decoder(全部 prompt tokens, startPosition: 0)
      → 填充 KV cache → 取最后位置 logits
⑥ STEP 循环（最多 maxTokens 步）:
   ┌─────────────────────────────────────────────────┐
   │ a. logits 抑制：beginSuppress(仅第0步) / suppress │
   │    / ≥timestampBeginId 全屏蔽（不出时间戳 token） │
   │ b. sample: temperature≤0 → argmax；否则 categorical│
   │ c. == endOfTextId → break                         │
   │ d. decode-and-diff 流式回调（见 2.5）              │
   │ e. decoder([nextToken], startPosition: 递增)       │
   │    → 写入 KV cache → 新 logits → eval(logits)     │
   │ f. 每 256 token Memory.clearCache()               │
   └─────────────────────────────────────────────────┘
⑦ tokenizer.decode(generated) → text
```

对照阶段 1 的"写法 A"：每步 `eval(logits)`（`:220/:274`），图不膨胀。`maxTokens` 被钳制到 `maxTargetPositions - prompt数 - 1`（`:229-235`），保证不越过位置嵌入和 KV buffer 上限。

## 2.3 语言检测（`detectLanguage`，`:295-312`）

```
未指定 language 且模型是多语言版：
  decoder 只跑 [SOT] 一个 token（独立 caches）
    → logits 取语言 token 子集 argmax → 语言码
  检测出的语言写入 prompt 再正式 decode

为什么需要：prompt 里没有语言 token 时，模型在某些输入上会
漂移输出希腊语/阿拉伯语等任意文字（这是之前修过的真实 bug）。
```

## 2.4 KV cache：预分配 buffer（`WhisperLayers.swift:160-291`）

Whisper 的 cache 是**每层一个结构体**，两种 attention 分开处理：

```
WhisperLayerCache {
  selfKeys/selfValues: [B, H, maxTargetPositions, dK]  ← 预分配大 buffer
  selfLen: Int                                          ← 有效长度
  crossKeys/crossValues: [B, H, 1500, dK]               ← 每 chunk 算一次，不变
}

self-attn 每步（Tq=1）:
  newK/newV = kProj/vProj(当前 token)        [B, H, 1, dK]
  buffer[0..., 0..., selfLen..<selfLen+1, 0...] = newK   ← slice 赋值，不拷贝历史
  selfLen += 1
  SDPA(q, keys: buffer[...0..<selfLen...], ...)           ← 只看有效前缀

cross-attn:
  第一步: 正常算 encoder K/V → 存入 cache
  之后每步: 跳过 kProj/vProj 两个 Linear，直接 SDPA      ← 每步省 2×[d→d] 投影
```

对比"每步 concat"的做法（FireRedASR2 用的）：concat 每步产生 O(T) 拷贝且图节点堆积；slice 赋值零拷贝。实测收益 RTF +4%，文本输出 8/8 完全一致（等价性验证是 review #1 要补的单测的原型）。

为什么 FireRedASR2 不能照搬这个优化：**beam search 每步要按新 beam 顺序重排 cache（`take(keys, beamIndices)`），scatter 写入 + gather 重排交替会打断惰性求值链**——实测负收益（RTF 0.13→0.46），已回退。这是阶段 1"惰性求值"知识的直接应用。

## 2.5 流式输出：decode-and-diff（`:222-263`）

```
问题：BPE 分词器里一个汉字/单词可能由多个 token 拼成，
     逐 token decode 会产生半截乱码。

做法：每步重新 decode 全部 generated → textSoFar
     delta = textSoFar 去掉 previousText 前缀
     只 yield 新增的后缀（前缀不匹配时发全量兜底）
```

代价是每步多一次全量 decode（CPU 字符串操作，便宜），换来干净的流式文本。

## 2.6 logits 抑制三件套（`:323-339`）

| 抑制 | 时机 | 内容 |
|------|------|------|
| `beginSuppress` | 仅第 0 步 | generation_config 规定，默认含 EOT |
| `suppress` | 每步 | 非文本 token（空白符等） |
| `suppressFromIndex(timestampBeginId)` | 每步 | 时间戳 token 全部屏蔽 |

实现都是加性 mask：`logits + mask`，mask 里被抑制位置为 -1e9。

### Day 2 动手任务

- [ ] D1. 逐行跟读 `transcribeChunk`（`:187-291`），用本文 2.2 的图标注每一行属于哪一步。
- [ ] D2. 仪器化实验：在 decode 循环里打印每步耗时，观察 prefill（encoder+prompt）与每 step 的开销比例，理解"decode 是 memory-bound"的含义。
- [ ] D3. 画一遍 `WhisperLayerCache` 在一次 30s chunk 转录中的生命周期：何时创建、cross K/V 何时写入、self buffer 何时增长、何时释放。

---

# Day 3：FireRedASR2 + 范式对比 + 量化加载

## 3.1 Conformer encoder（`FireRedASR2Model.swift:8-310`）

```
输入: Kaldi fbank [B, T, 80]（80 mel，win 400/hop 160，预加重 0.97，log 而非 log10）
  │  applyCMVN: (f - means) × istd        ← cmvn.json，说话人/通道归一化
  │  右补 6 帧零（context-1）
  ▼
Conv2dSubsampling: 2× Conv2d(k=3,s=2) → ReLU → Linear   ← 时间维 4 倍降采样
  ▼  [B, T/4, dModel]
N × ConformerBlock（macaron 结构）:
  ┌───────────────────────────────────────────────┐
  │ y = 0.5·x + 0.5·FFN1(x)        ← 半个 FFN 在前  │
  │ y = RelPosMHSA(y)              ← 相对位置注意力  │
  │ y = ConvModule(y)              ← 见下           │
  │ y = 0.5·y + 0.5·FFN2(y)        ← 半个 FFN 在后  │
  │ LayerNorm                                       │
  └───────────────────────────────────────────────┘
  ▼
encoderOutput [B, T/4, dModel]

ConvModule 内部: LN → pointwise_conv1(Linear d→4d) → GLU 门控(劈两半 a·sigmoid(b))
  → depthwise Conv1d(k=33, groups=2d) → LN → Swish → pointwise_conv2(Linear 2d→d)
```

两个设计细节：

- **pointwise conv 写成 Linear**（`:139-141` 注释明说）：1×1 卷积在 channels-last 输入上与 Linear 数学等价，这样**权重量化能覆盖它们**——这是 sherpa-onnx 借鉴来的思路。
- depthwise conv 是真 Conv1d，不在量化覆盖内。

### 相对位置注意力（`:168-246`）

Transformer-XL 式相对位置编码，核心是把位置信息注入 attention score 而非输入：

```
score = (q + u)·kᵀ  +  (q + v)·pᵀ   ← u,v 是可学习偏置 pos_bias_u/v
         ─────────       ─────────
         内容项(matrixAC)  位置项(matrixBD)
                              │ relShift: 把 p 的绝对位置矩阵
                              ▼ 移位成相对距离矩阵（零填充+reshape 技巧）
score = (AC + BD) × scale → softmax → ×v
```

`relShift`（`:202-215`）用 pad→reshape→slice 的零拷贝技巧完成对角线移位，是 Conformer 实现里最绕的一段，值得对照纸笔推一遍。

## 3.2 beam search decode（`:616-790`）

```
初始化: tokens=[SOS]×beam, scores=[0,-inf,-inf], caches=nil
每步:
  ① decodeOneStep(stepToken [B,1], crossKV, caches, offset=step)
     → logits [B, vocab]，caches 用 concat 追加（见 2.4 的取舍）
  ② log_softmax(logits / softmaxSmoothing=1.25)   ← 温度平滑
  ③ eosPenalty ≠ 1 时单独缩放 EOS 的分数
  ④ topK(stepScores, k=beam) 每 beam 取 top-beam 个候选
  ⑤ 展开 beam×beam 候选矩阵，已完成的 beam 只保留 EOS 延续
  ⑥ 按 totalScore 排序取前 beam 个
  ⑦ beam 重排: take(tokens/caches, beamIndices)    ← 关键！cache 跟随 beam
  ⑧ 全部完成 → break
结束: lengthPenalty 修正 (5+len)/6 ^ 0.6 → 选最佳 beam
```

与 Whisper 的本质差异：

```
Whisper:   greedy（temperature=0 argmax），beam=1 → buffer cache 可行
FireRed:   beam=3，每步 take 重排 cache         → buffer cache 负收益（已验证）
```

`maxDecode` 启发式（`:629-631`）：`min(encoderLen, encoderLen×4/100×8+8)`——encoder 4 倍降采样自 100fps 帧，按 ~8 token/s 估算上限，防止无 EOS 的噪声音频跑满全长。**已知局限**（review #3）：快速英语语音可能超过 8 token/s 被静默截断。

## 3.3 前端对比：Kaldi fbank vs Whisper log-mel

| | Whisper | FireRedASR2 |
|---|---------|-------------|
| 窗 | Hann(周期) | Hamming(非周期) |
| 预加重 | 无 | 0.97 |
| 幅度约定 | [-1,1] | ≤1 时 ×32768（int16 尺度） |
| 归一化 | log10 + 动态截断 + /4 | log + **CMVN**(cmvn.json) |
| 帧数 | 丢最后一帧 | 全保留 |

## 3.4 三种 ASR 范式对比（选读 Parakeet）

```
encoder-decoder + AR decoder（Whisper / FireRedASR2）
  encoder 一次 → decoder 逐 token → 精度高、慢在 decode、支持时间戳

CTC（Wav2Vec2CTC / LasrCTC）
  encoder → 每帧直接出 token 分布 → 贪心/集束对齐去重
  无自回归，极快；无主语言模型，长句连贯性差

RNNT / TDT（Parakeet）
  encoder + prediction network + joint network
  帧级推进、token 级跳转；流式友好；结构最复杂
```

建议挑 `ParakeetModel.swift`（1203 行）只读它的 decode 循环，对照理解"无 cross-attention 时怎么做条件依赖"。

## 3.5 量化加载的 6 条路径（两模型 × 三种 checkpoint 形态）

```
                    checkpoint 里某层有 .scales？     config.quantization 形态？
Whisper fromDirectory:
  路径1 未量化:   无 .scales           → 原样 Linear/Embedding 加载
  路径2 flat:     有 + quantization:{group,bits} 顶层
                 → perLayerQuantization 解析后逐层同参数
  路径3 per-layer:有 + 顶层默认 + 每层覆盖（8e4d 产物）
                 → 每层按自己的 (group,bits) 建 QuantizedLinear
                 → decoder.embed_tokens 特判走 QuantizedEmbedding（tied）
FireRedASR2 fromDirectory:
  路径4/5/6 同上结构，但无 embedding 特判（tgt_word_emb 不量化）
                判定都是: sanitized["\(path).scales"] != nil
                → perLayerQuant.quantization(layer: path)?.asTuple
```

记忆钩子：**加载时量化结构由 checkpoint 内容（有无 .scales）驱动，config 只提供参数（group/bits）**——两者缺一不可：没 scales 不建量化层，有 scales 没 config 则 `perLayerQuantization` 为 nil 也不会建。

### Day 3 动手任务（还债 + 巩固）

- [ ] F1. **补 Whisper decode 离线单测**（review #1）：tiny WhisperConfig（2 层、dModel=64、vocab=100），随机权重构造 decoder；同一串 token 分别走 ①逐步 decode（预分配 buffer cache）②整序列一次前向+causal mask，断言最后位置 logits 全等（容差 1e-5）。放 `Tests/MLXAudioSTTTests.swift`。
- [ ] F2. **合成 checkpoint 测量化加载**（review #2）：临时目录写 3 套（未量化 / flat / per-layer 带 .scales）safetensors + config.json，跑 `fromDirectory` 断言层类型分别为 Linear / QuantizedLinear(8bit) / QuantizedLinear(4bit)。
- [ ] F3. 用 `tools/whisper-export` 的 bench 对 fp32 与 8e4d 各跑一次（已有基线 `/tmp/whisper_medium_fp32_en.jsonl` RTF 0.1088 vs 8e4d 0.0786），用阶段 1 的 memory-bound 原理解释差距为什么不是 4x。
- [ ] F4. 纸笔推一遍 `relShift`：用 4×4 的小矩阵写出 pad→reshape→slice 每步的下标变化。
- [ ] F5.（选做）读 `ParakeetModel.swift` 的 decode 部分，写 5 行笔记对比它和 Whisper decode 的条件依赖方式。

---

# 阶段 3 总验收自测题

1. `STT.loadModel` 拿到 `mlx-community/whisper-medium-mlx` 后，经过哪几步最终变成 `WhisperModel` 实例？
2. Whisper 的 tied embedding 指什么？它对量化和加载各有什么影响？
3. 画出 Whisper 单 chunk 的 prefill → step 循环，标出 KV cache 在每步的读写。
4. 为什么 Whisper 的 KV buffer 优化不能照搬到 FireRedASR2 的 beam search？（用惰性求值 + take 重排解释）
5. Conformer block 的 macaron 结构是什么？conv module 里哪个子层没被量化覆盖，为什么？
6. 加载量化模型时，"checkpoint 有 .scales" 和 "config 有 quantization" 各起什么作用？缺一个会怎样？
7. Whisper 为什么要在没有语言 token 时先跑一步 [SOT] 做语言检测？
8. `sanitize` 解决什么问题？Whisper 要兼容哪两种 checkpoint 布局，各自的特征 key 是什么？

# 参考文件清单

| 文件 | 内容 |
|------|------|
| `Sources/MLXAudioSTT/Generation.swift` | 协议 + 参数 |
| `Sources/MLXAudioSTT/MLXAudioSTT.swift` | 工厂 |
| `Sources/MLXAudioSTT/Models/GLMASR/STTOutput.swift` | 共享输出类型（注意位置） |
| `Sources/MLXAudioSTT/Models/Whisper/WhisperLayers.swift` | encoder/decoder/KV cache |
| `Sources/MLXAudioSTT/Models/Whisper/WhisperModel.swift` | decode 循环/sanitize/加载 |
| `Sources/MLXAudioSTT/Models/Whisper/WhisperAudio.swift` | log-mel 前端 |
| `Sources/MLXAudioSTT/Models/Whisper/WhisperTokenizer.swift` | prompt 构造/特殊 token |
| `Sources/MLXAudioSTT/Models/FireRedASR2/FireRedASR2Model.swift` | Conformer + beam search |
| `Sources/MLXAudioSTT/Models/FireRedASR2/FireRedASR2Audio.swift` | Kaldi fbank + CMVN |
| `Sources/MLXAudioSTT/Streaming/StreamingInferenceSession.swift` | 流式会话（选读，1889 行） |

# 阶段 4：导出与量化工具链（1 天）

> 个人学习文档，不提交仓库。对应 `LEARNING_PLAN.md` 阶段 4。
> 目标：掌握 `tools/` 下三个独立导出包的模式，理解量化配置的 flat/per-layer schema 与解码机制，能把 sherpa-onnx 的部署配方映射到 MLX。
> 前提：阶段 1（量化原理）和阶段 3（两个 STT 模型）的知识。whisper-export / firered-export 是我们自己写的，本阶段重点是**模式复盘 + 补齐理解缺口**。

---

## 1. 工具链全景

```
tools/
├── firered-export/    （FireRedASR2：PyTorch 官方 → MLX 量化产物）
├── whisper-export/    （Whisper：mlx-community fp32 → 8e4d 混合量化）
└── parakeet-export/   （Parakeet：前人留下的完整范例，README 含测量方法论）
         │
         │ 每个包都是独立 SPM package（自己的 Package.swift，swift-tools-version 6.2）
         │ 依赖本地主包（MLXAudioSTT 等）
         ▼
每个包三个可执行工具，每个就是一个 Sources/<name>/main.swift 顶层脚本：
┌──────────┬────────────────────────────────────────────────┐
│ convert  │ safetensors 全量 dtype 预转换（fp32 → bf16/fp16）│
│ quantize │ 权重量化 + 写出可直接加载的模型目录               │
│ bench    │ 加载一次模型，跑整个 wav 目录，输出 JSONL         │
└──────────┴────────────────────────────────────────────────┘
```

为什么是独立包而不是主包的 CLI：导出工具是一次性/低频使用的开发工具，依赖主包但不该进主包构建；独立包可以独立 pin 依赖、独立编译（也独立承受 metallib 问题，见第 5 节）。

## 2. convert：dtype 预转换

```
输入目录（任意个 .safetensors 分片）
   │  loadArrays × N → merge
   ▼
逐张量: dtype 是浮点且 ≠ 目标？→ asType(bf16)
        整数张量原样保留
   ▼
写单个 model.safetensors + 拷贝 config/tokenizer 辅助文件
```

"无损预转换"为什么成立（parakeet README 的论证）：加载器（如 Parakeet 的 `computeDType = .bfloat16`）本来就要在内存里转 bf16，提前在磁盘上转只是把这步左移——**2.51GB → 1.25GB，输出文本逐字不变**。注意这个论证只对"加载器本来就会转"的模型成立；对以 fp32 存储并计算的模型（FireRedASR2），bf16 转换会影响精度，需要 bench 验证。

## 3. quantize：核心工具

### 3.1 流程图

```
quantize <out_dir> [enc_bits=8] [dec_bits=4] [group=64] [model]
        │
        ▼
model 参数是目录？──是──▶ fromDirectory(本地)          sourceDir = 该目录
        │否
        ▼
fromPretrained(repo id) ──▶ resolveOrDownloadModel    sourceDir = 缓存目录 ⚠️见 4.2
        │
        ▼
quantize(model:){ path, module in ... }     ← 阶段 1 学的 filter 机制
        │   encoder Linear → (group, 8, .affine)
        │   decoder Linear → (group, 4, .affine)   记录 path 到 decoderQuantizedPaths
        │   不满足 input_dim % group == 0 → nil（跳过）
        ▼
eval(model) → parameters().flattened() → save(model.safetensors)
        │
        ▼
config.json 打补丁:
  quantization = { group_size, bits: enc_bits,
                   <每个 decoder path>: {group_size, bits: dec_bits} }  ← per-layer 覆盖
        │
        ▼
拷贝辅助文件（whisper: tokenizer.json 等 9 个；firered: cmvn.json + dict.txt）
        ▼
out_dir 直接可被 fromDirectory 加载 ✅
```

### 3.2 两模型的 filter 差异（设计决策复盘）

| | whisper-export | firered-export |
|---|---|---|
| decoder 判定 | `path.hasPrefix("model.decoder")` | `path.hasPrefix("decoder")` |
| embedding | **量化** `decoder.embed_tokens`（tied → 兼做 logits 投影，decode 每步最大单笔权重读取；sherpa 实测仅此一项 tiny 模型 decode 提速 35%）→ `QuantizedEmbedding` | 不量化（`tgt_word_emb` 无 tied 用途） |
| 跳过 | Conv1d stem、LayerNorm | Embedding、Conv1d/Conv2d、LayerNorm；1280×608 投影因 608%64≠0 被整除规则自动跳过 |

### 3.3 per-layer override 的枚举

`encoder_bits ≠ decoder_bits` 时，工具把**每个**被量化的 decoder 层路径写进 config（不是写一条通配规则）：

```json
"quantization": {
  "group_size": 64, "bits": 8,
  "model.decoder.layers.0.self_attn.q_proj": {"group_size": 64, "bits": 4},
  "model.decoder.layers.0.self_attn.k_proj": {"group_size": 64, "bits": 4},
  ...  （decoder 全部命中层，逐条枚举）
}
```

为什么枚举而不是 `"decoder.*"` 通配：解码器（下节）做的是**精确 key 匹配**，不支持通配。枚举也是自文档化的——看 config 就知道哪些层是 int4。

## 4. config schema 的解码机制（`BaseConfiguration.QuantizationContainer`）

MLXLMCommon 的 `BaseConfiguration.swift:119-186` 用手写 `init(from decoder:)` 处理**混合 JSON**：

```
"quantization": {
  "group_size": 64,          ┐
  "bits": 8,                  ├─ 全局键 → Quantization（默认参数）
  "mode": "affine",          ┘
  "quant_method": "..."      → 显式忽略（兼容 bitnet 等仓库的额外键）
  "model.layers.0.xxx": {...} → .quantize(Quantization)   逐层覆盖
  "model.layers.0.yyy": false → .skip                     显式不量化
}
        │
        ▼ 解码为
PerLayerQuantization {
  quantization: 默认参数
  perLayerQuantization: [层路径: QuantizationOption]   // .quantize | .skip
}
        │
        ▼ 查询
quantization(layer: path) → 该层实际参数（覆盖优先，缺省回落默认）
```

各模型的 `*QuantizationConfig`（如 `WhisperQuantizationConfig`）复用这个解码，再在 `fromDirectory` 里按"checkpoint 有 `<path>.scales` 才建量化层"的原则实例化（阶段 3 §3.5 的图）。

### 4.1 已知坑（review 清单相关）

- **#4 quantize 工具硬编码缓存路径**：repo id 分支下载后手工拼 `~/.cache/huggingface/hub/mlx-audio/<org>_<repo>` 找辅助文件（`tools/*/Sources/quantize/main.swift`）。权重加载走的是 `resolveOrDownloadModel` 没问题，但辅助文件拷贝在自定义 HF_HOME 时会失败。**修法**：repo id 分支改为工具自己先调 `ModelUtils.resolveOrDownloadModel` 拿目录 URL，统一走 `fromDirectory`。
- **#6 文档注释的前缀示例**：quantization docstring 里的路径示例必须是**完整点路径**（如 `model.decoder.layers.0.self_attn.q_proj`），只写 `decoder.` 前缀会导致误配。

## 5. 构建与运行的环境约束（阶段 0 的延伸）

```
tools 包声明 swift-tools-version 6.2
  → 系统 Xcode 16.2 (Swift 6.0.3) 解析不了
  → TOOLCHAINS=org.swift.624202602241a swift build -c release

swift.org 工具链不含 Metal 编译器
  → 运行时崩 "Failed to load the default metallib"
  → 手工编译（README 里有完整脚本）:
     .metal → (xcrun metal) → .air → (xcrun metallib) → mlx.metallib
     放在 .build/release/ 二进制旁边
  → 另需 DYLD_FRAMEWORK_PATH=.build/release（找到 MLX 动态框架）
```

## 6. bench 与测量方法论

bench 的三件事：加载一次 → 逐 wav 转写计时 → 写 JSONL（`file/seconds/audio_seconds/rtf/text`）。

**RTF（Real-Time Factor）**= 推理耗时 / 音频时长，<1 即快于实时。对比时固定同一组 wav 和同一 refs。

parakeet-export README 是**测量方法论的范例**，值得学它的报告结构：

- **精度用 WER 不用"听感"**：200 句 LibriSpeech test-clean，逐句 tie/worse/better 分解，把"实现差异"和"量化损失"分开归因（MLX bf16 vs sherpa fp32 差异可忽略；动态量化 int8 掉 0.3-0.4 WER；MLX weight-only int8 在噪声内无损）。
- **速度多配置对照**：GPU/CPU × bf16/int8 × sherpa 各线程数，一张表说清。
- **诚实记录 caveat**：量化模型在 CPU device 会崩（Metal command buffer 超时）——写进 README 而不是藏起来。

我们已有的基线数据（/tmp 下）也按这个套路：fp32 RTF 0.1088 → 8e4d 0.0786 → buffer cache 0.0759（Whisper）；firered 8e4d 0.1296。

## 7. sherpa-onnx 配方的 MLX 映射（跨框架迁移的思路）

```
sherpa-onnx (ONNX 生态)                     MLX (本项目)
─────────────────────────────              ─────────────────────────────
encoder 动态/权重 int8                       encoder weight-only int8
（encoder 是 compute-bound GEMM，            （weight-only 即可省带宽，
 int4 收益小且掉点）                          int4 对 GEMM 同样不划算）
decoder int4                                 decoder weight-only int4
（decode 是 M=1 GEMV，纯 memory-bound，       （同理，带宽减半≈速度翻倍）
 权重读取量是 4 倍压缩直接见效）
logits 投影（tied embedding）int4  ←──关键──→ embed_tokens → QuantizedEmbedding
encoder 的 depthwise conv / LayerNorm 不量化  同左（量化覆盖不到/不值得）
```

迁移要点：先理解**原配方每项决策的硬件原因**（哪层 bound 在什么上），再映射到目标框架的等价机制，而不是照抄位宽数字。

## 8. 动手任务（checklist）

- [ ] E1. **修 review #4**：两个 quantize 工具的 repo id 分支改用 `ModelUtils.resolveOrDownloadModel` 拿目录，删掉手工拼路径；构建后用本地目录和 repo id 各跑一次验证（小模型即可，不必全量重跑）。
- [ ] E2. 通读三个 README，对照源码验证每条声明（如 whisper README 说 tokenizer 缺失时回退下载——找 `WhisperModel.swift:579-596` 确认）。
- [ ] E3. 打开一份我们自己产出的 config（`~/whisper-models/whisper-medium-8e4d/config.json`），数 per-layer 覆盖条数，抽查一条和 `parameters().flattened()` 的 key 对上。
- [ ] E4. 用 `BaseConfiguration` 的解码逻辑（§4）手工推演：如果 config 里写 `"decoder.layer_stack.0.mlp": false`，FireRedASR2 加载时这层会怎样？（答：`.skip` → 不建量化层，即使 checkpoint 有 scales 也按浮点加载——但注意我们模型代码里是 `perLayerQuant.quantization(layer:)` 查询，`.skip` 会返回 nil → 不量化）
- [ ] E5.（选做）读 parakeet-export 的 `quantize/main.swift`（68 行），对比它和 whisper 版少了什么（无 per-layer 枚举——flat int8 就够了，因为 Parakeet 没有 encoder/decoder 位宽分裂的需求）。

## 9. 验收自测

1. 三个工具各自的输入输出目录里有什么文件？quantize 比 convert 多写了什么？
2. 为什么 per-layer 覆盖要逐层枚举而不能写通配符？
3. whisper 的 8e4d 配方中，为什么 encoder 不也用 int4？（从 GEMM vs GEMV、compute/memory-bound 回答）
4. `QuantizationContainer` 解码时遇到 `"some.layer": false` 和 `"quant_method": "x"` 分别怎么处理？
5. 为什么 quantize 工具硬编码 HF 缓存路径是个 bug？正确做法是什么？
6. parakeet README 如何把"实现差异"和"量化损失"分开归因？为什么要分开？

# MLX Audio Swift 学习计划

> 个人学习用文档，不提交到仓库（见 CONTRIBUTING.md：不要提交 planning docs）。

按"由浅入深、读代码 + 动手"组织。每个阶段包含：目标、阅读清单、动手任务、验收标准。

---

## 阶段 0：环境与构建（0.5 天）

**目标**：能独立构建、测试、跑 CLI。

- 阅读：
  - `AGENTS.md`、`CLAUDE.md`
  - `Package.swift`（swift-tools-version 6.2，9 个 library target + 5 个 CLI）
  - `ADDING_A_MODEL.md`
- 动手：
  - `xcodebuild build-for-testing -scheme MLXAudio-Package -destination 'platform=macOS' MACOSX_DEPLOYMENT_TARGET=14.0 CODE_SIGNING_ALLOWED=NO`
  - `xcodebuild test-without-building ... -skip-testing:'MLXAudioTests/SmokeTests'`
  - `swift run mlx-audio-swift-stt --help`，用本地模型目录跑一次推理
- 验收：
  - 能说清 9 个 library target（Core/Codecs/G2P/LID/STS/STT/TTS/UI/VAD）和 5 个 CLI 工具的划分
  - 知道为什么必须用 xcodebuild 而不是裸 `swift build`（Metal shader 编译成 default.metallib）
  - 本机注意：构建需 `TOOLCHAINS=org.swift.624202602241a`；跑二进制需 `DYLD_FRAMEWORK_PATH=.build/debug` 且旁边有手工编译的 `mlx.metallib`

## 阶段 1：MLX Swift 基础（1-2 天）

**目标**：理解 MLX 的核心抽象，这是全项目的地基。

- 阅读（mlx-swift 文档/examples）：
  - `MLXArray` 惰性求值（lazy evaluation）与 `eval()` 时机
  - `Module` / `Linear` / `Embedding` / `QuantizedLinear` 的参数树（`parameters().flattened()`）
  - `quantize(model:)` 的 filter 回调机制
  - safetensors 的 `loadArrays` / `save`
- 动手：
  - 写一个 30 行小脚本：构造两层 Linear → 量化 → 保存 safetensors → 重新加载 → 对比输出误差
- 验收：
  - 能解释惰性求值对 beam search / KV cache 性能的影响（FireRedASR2 buffer cache 负收益的根因）

## 阶段 2：MLXAudioCore（1 天）

**目标**：掌握所有模块共享的底座。

- 阅读（按顺序）：
  - `Sources/MLXAudioCore/ModelUtils.swift` — `resolveOrDownloadModel` 缓存/下载逻辑
  - `Sources/MLXAudioCore/AudioUtils.swift` — `loadAudioArray` / `saveAudioArray`，16kHz 单声道约定
  - DSP 相关（mel spectrogram 等）
  - `Sources/MLXAudioCore/Generation/GenerationTypes.swift` — `AudioGeneration` / `AudioGenerationInfo` 流式协议
- 动手：
  - 用 `loadAudioArray` 加载一个 wav，打印 shape/dtype/采样率，再保存回去
- 验收：
  - 能画出 "wav → MLXArray → 模型 → STTOutput/音频" 的完整数据流

## 阶段 3：STT 深入（2-3 天）

**目标**：吃透 encoder-decoder ASR 模型的完整实现（已有 FireRedASR2/Whisper 实践基础，重点补齐）。

- 阅读：
  - `Sources/MLXAudioSTT/MLXAudioSTT.swift` — `STT.loadModel` 工厂：`model_type` 解析、repo 名推断、本地目录支持
  - `Sources/MLXAudioSTT/Models/Whisper/` 全部 — encoder/decoder、tokenizer（`tokenizer.json` 缺失时回退到 `openai/whisper-*` 下载）、30s 分块、语言检测
  - `Sources/MLXAudioSTT/Models/FireRedASR2/` — Conformer encoder、beam search、CMVN
  - 对照读一个结构不同的：Parakeet（RNNT）或 SenseVoice
- 动手：
  - 给 Whisper decode 新路径补离线单测（小 config + 随机权重，对比"预分配 buffer 逐步 decode"与"整序列 + causal mask"的 logits 一致性）
  - 用 `tools/whisper-export` 的 bench 跑 fp32 vs 8e4d，解释 RTF 差异来源
- 验收：
  - 能讲清 Whisper 逐 token decode 的 KV cache 预分配与写入机制
  - 能讲清量化加载的 6 条路径（两模型 × flat / per-layer / 未量化）

## 阶段 4：导出与量化工具链（1 天）

**目标**：掌握 `tools/` 导出包的模式。

- 阅读：
  - `tools/whisper-export`、`tools/firered-export`（自己写的，快速复盘）
  - `tools/parakeet-export/README.md`
  - ONNX 侧参照：`sherpa-onnx-mobile-wt` 的量化 recipe
- 动手：
  - 修复 quantize 工具硬编码 HF 缓存路径问题（改用 `ModelUtils.resolveOrDownloadModel` 返回值）
- 验收：
  - 理解 config.json `quantization` 字段的 flat vs interleaved 两种 schema 及 `BaseConfiguration` 的解码
  - 理解 sherpa-onnx 的 int8 encoder + int4 decoder 部署配方如何映射到 MLX 的 per-layer quantization

## 阶段 5：Codec 模块（2 天）

**目标**：理解神经音频编解码——TTS/STS 的基石。

- 阅读：
  - `Sources/MLXAudioCodecs/AudioCodecModel.swift` — `AudioCodecModel` / `AudioDecoderModel` 协议
  - 代表性 codec 选 2-3 个：SNAC（被多个 TTS 用）、Encodec（经典）、Mimi
- 动手：
  - `swift run mlx-audio-swift-codec` 做一次 encode→decode 往返，对比重建质量
- 验收：
  - 能解释 codec 在 TTS 里的角色（声学 token ↔ 波形）
  - 能解释 residual vector quantization 的基本原理

## 阶段 6：TTS（2-3 天）

**目标**：掌握 TTS 的多样架构。

- 阅读：
  - `Sources/MLXAudioTTS/TTSModel.swift`（工厂）+ `Generation.swift`（`SpeechGenerationModel` 协议）
  - 架构代表选 3 个：
    - Kokoro — 经典 pipeline，用到 `MLXAudioG2P`
    - Llama/Orpheus — LLM + SNAC codec
    - Qwen3TTS — 较新架构
- 动手：
  - `swift run mlx-audio-swift-tts` 生成一句话
  - 对比两个模型的 `AudioGeneration` 流式输出（`.token` / `.audio` / `.info` / `.progress`）
- 验收：
  - 能总结 TTS 的两种范式（pipeline vs LLM-based）
  - 了解 `MLXAudioG2P` 的作用（ByT5 神经 G2P + 字典）

## 阶段 7：VAD / LID / STS（1-2 天）

- VAD：`Sources/MLXAudioVAD` — SileroVAD、Sortformer 说话人分离
- LID：`Sources/MLXAudioLID` — Wav2Vec2 语言识别（与 STT 的 Wav2Vec2CTC 对照）
- STS：`Sources/MLXAudioSTS` — 依赖 TTS+STT，是模块组合的范例
- 动手：用 VAD 给长音频切分，再逐段喂给 Whisper
- 验收：理解各模块如何通过 `MLXAudioCore` 的共享类型组合

## 阶段 8：高级主题（持续）

- 流式：`Sources/MLXAudioSTT/Streaming/`、`AsyncThrowingStream` 模式
- 添加新模型：严格按 `ADDING_A_MODEL.md` checklist 实操一遍（挑一个小模型）
- Examples：`Examples/VoicesApp`、`SimpleChat` 看 SDK 在真实 App 中的用法
- 性能：Metal 层面优化、benchmark 方法论
- 可能的产出：
  - 把 whisper-medium-8e4d 上传到 HuggingFace
  - MLX vs ONNX（sherpa-onnx）性能对比
  - 同配方跑 whisper large-v3

---

## 总节奏建议

| 阶段 | 时间 | 说明 |
|------|------|------|
| 0-2 | 3-4 天 | 地基，值得慢 |
| 3-4 | 2-3 天 | 已有实践基础，收尾 + 补测试 |
| 5-7 | ~5 天 | 按兴趣取舍 |
| 8 | 持续 | 长期主题 |

**全程原则**：每读一个模块就跑一次对应的 CLI 或测试，只读不跑记不住。

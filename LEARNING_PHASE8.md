# 阶段 8：高级主题（持续）

> 个人学习文档，不提交仓库。对应 `LEARNING_PLAN.md` 阶段 8。
> 这一阶段没有固定时长，按主题分四条线，按需取用。前提：阶段 0-7。

---

## 主线 A：流式 STT 深入（`Sources/MLXAudioSTT/Streaming/`，约 3800 行）

阶段 3 学的是"整段音频离线转录"，这里是**实时流式**——麦克风边收音边出字。四个文件由内到外：

```
IncrementalMelSpectrogram   ← 增量 mel：overlap-save 滚动缓冲
     │                        （chunk 边界的 STFT 帧靠保留 nFft-hop 个样本
     │                         的尾部解决；log 归一化用单调递增的 running max）
     ▼
StreamingEncoder            ← 8s 滑窗编码器：相邻窗口重叠 encoderWindowOverlap，
     │                        缓存最近 maxCachedWindows 个窗口的 encoder 输出
     ▼
StreamingInferenceSession   ← 1889 行的状态机：收音 → 窗口管理 → 定时 decode
     │                        → provisional（暂定）文本 → 延迟确认（confirmed）
     ▼
DelayPreset 三档（StreamingTypes.swift）:
  .realtime  ~200ms   最快反馈，暂定文本修正多     → 实时字幕条
  .agent     ~480ms   延迟/准确平衡               → 语音助手
  .subtitle  ~2400ms  高准确                      → 正式字幕
```

核心概念：**provisional → confirmed 两级文本**。新音频先到先出"暂定"文本（可被后续修正），过了 delay 时长才"确认"不再变。这是所有实时 ASR 产品（包括系统听写）的标准交互模型。

学习路径：

- [ ] A1. 先读 `StreamingTypes.swift`（配置面）和 `IncrementalMelSpectrogram.swift`（最小自包含，overlap-save 是 DSP 经典技巧，对照阶段 2 的整段 STFT 理解边界处理）。
- [ ] A2. 读 `StreamingInferenceSession.swift` 的状态机主干：收音回调 → 窗口满 → decode → 文本提升。1889 行不必全读，抓住 provisional/confirmed 两个列表的管理。
- [ ] A3. 对照 `Tests/` 里的 `IncrementalMelSpectrogramTests.swift`——它有离线单测，是"流式组件如何测试"的范例。
- [ ] A4.（综合）做一个实时 demo：麦克风 → `PCMStreamConverter`（阶段 2）→ `StreamingInferenceSession`，对比三个 DelayPreset 的体感。

## 主线 B：添加一个新模型（实操 `ADDING_A_MODEL.md`）

文档本身很短（6 步 + PR checklist），真正的学习在实操。checklist 复述：

```
1. 找最近的同类模型，镜像它的目录结构/命名/加载流程（不要发明新模式）
2. 实现任务协议（SpeechGenerationModel / STTGenerationModel / AudioCodecModel）
3. config.json → Codable & Sendable 结构体，CodingKeys 映射字段
4. 权重加载放 fromPretrained/fromModelDirectory，sanitize 处理 key 改名/reshape
5. 工厂注册：switch 加 case + inferModelType 加规则（阶段 3/6 的模式）
6. 测试覆盖主生成路径（+流式）；README 更新
7. 权重发 HuggingFace（优先 mlx-community），仓库里绝不提交权重
```

- [ ] B1. 挑一个小模型实操（建议：一个新的 CTC 模型或 vocoder——结构简单、前端现成）。全程对照 checklist。
- [ ] B2. 写完用阶段 3 的 F1/F2 思路补离线单测。
- [ ] B3. 按 `CONTRIBUTING.md` 走一遍 PR 规范：原子提交、签名 commit（GPG/SSH/S/MIME）、本地 build+test 通过。

## 主线 C：Examples——SDK 在真实 App 里的用法

```
Examples/VoicesApp/    TTS 音色试听 App（VoicesApp.xcodeproj 已提交，直接开）
Examples/SimpleChat/   语音聊天 App（XcodeGen 生成工程：
                       xcodegen generate + Config/Local.xcconfig 填
                       APP_BUNDLE_ID / DEVELOPMENT_TEAM）
```

- [ ] C1. 跑通 VoicesApp，找到它调 `TTS.loadModel` / `generatePCMBufferStream` / `AudioPlayer` 的位置——看阶段 2/6 学的组件在 UI 层怎么组合。
- [ ] C2. 注意两个 Example 是独立 SPM 包、本地依赖主包——这是"SDK 使用者视角"的最小复现，调试 API 易用性问题时照这个搭环境。

## 主线 D：性能与 benchmark 方法论（把已有实践体系化）

已有实践回顾（whisper/firered 量化 + bench），深入方向：

- [ ] D1. **Metal 层面**：`GPU.peakMemory` / `Memory.clearCache()` 的观测点；xcodebuild 的 Metal 工具链；`mlx.metallib` 手工编译脚本（阶段 4）背后的 kernel 清单。
- [ ] D2. **benchmark 纪律**（parakeet README 范式，阶段 4 §6）：固定测试集、fp32 基线先行、精度(WER/逐字 diff)与速度(RTF)分开报告、实现差异与量化损失分开归因、caveat 如实写。
- [ ] D3. **profile 工具**：Instruments 的 Metal System Trace 看 kernel 时间分布；找 decode 循环里最大的权重读取（对照阶段 1 的 memory-bound 理论）。

## 产出清单（学完后的可选实战项目）

按投入从小到大：

1. **补测试还债**：review 清单的 #1（Whisper decode 离线单测）、#2（量化加载合成 checkpoint 测试）、#4（quantize 工具路径修复）——半天级，直接可提 PR。
2. **上传 `whisper-medium-8e4d` 到 HuggingFace**（自己 namespace 或推 mlx-community）：README 写清配方和 RTF/WER 数据（参考 parakeet README 格式）。
3. **MLX vs ONNX 性能对比**：`Kn90688/whisper`（encoder int8 + decoder int4）vs 我们的 8e4d，同机同测试集，方法参照此前 firered 的对比和 parakeet README 的表结构。
4. **同配方跑 whisper large-v3**：quantize → bench → 对比 medium，产出"medium vs large-v3 在 Apple Silicon 上的速度/精度权衡"数据。
5. **FireRedASR2 subsampling 投影补齐**：group 64→32 自动降级，让 1280×608 那层也进 int8（目前唯一漏网的 Linear）。

## 学完总验收（能给别人讲清楚这些就算毕业）

1. 画得出全 SDK 的模块依赖图和任一模型的加载流程（工厂 → 缓存 → sanitize → 量化占位 → update → eval）。
2. 讲得出惰性求值如何影响 decode 性能，以及一个真实负优化案例（FireRed buffer cache）。
3. 讲得出 weight-only 量化的原理、flat/per-layer schema、为什么 encoder int8 + decoder int4。
4. 讲得出 codec 在 LLM TTS 里的角色、RVQ 原理、SNAC 多尺度为什么省 token。
5. 能按 checklist 独立添加一个新模型并配上测试。
6. 能搭一条实时语音管线（VAD/流式 STT → LLM → 流式 TTS → 播放）。

---

## 附录：六个阶段文档索引

| 文档 | 内容 | 建议时长 |
|------|------|----------|
| `LEARNING_PHASE0.md` | 环境与构建（xcodebuild/metallib/CI） | 0.5 天 |
| `LEARNING_PHASE1.md` | MLX 基础（惰性求值/Module/量化/safetensors） | 2 天 |
| `LEARNING_PHASE2.md` | MLXAudioCore（音频 IO/DSP/下载/流式类型） | 1 天 |
| `LEARNING_PHASE3.md` | STT 深入（工厂/Whisper/FireRedASR2/量化加载） | 2-3 天 |
| `LEARNING_PHASE4.md` | 导出与量化工具链（tools×3/schema/sherpa 配方） | 1 天 |
| `LEARNING_PHASE5.md` | Codec（协议/RVQ/SNAC/Encodec/Mimi/vocoder） | 2 天 |
| `LEARNING_PHASE6.md` | TTS（协议/四范式/Kokoro/Orpheus/Qwen3TTS） | 2-3 天 |
| `LEARNING_PHASE7.md` | VAD/LID/STS（切分/语言识别/模块组合） | 1-2 天 |
| `LEARNING_PHASE8.md` | 高级主题（流式/加模型/Examples/性能） | 持续 |

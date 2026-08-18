# 阶段 7：VAD / LID / STS（1-2 天）

> 个人学习文档，不提交仓库。对应 `LEARNING_PLAN.md` 阶段 7。
> 目标：掌握三个"周边"模块——语音活动检测（VAD）、语言识别（LID）、语音转语音（STS）。它们规模小但实战价值高：VAD 是长音频/实时管线的前置件，STS 是模块组合的范例。
> 模块规模：VAD ~3.2k 行、LID ~0.8k 行、STS ~12k 行（DeepFilterNet 占大头）。

---

# Day 1：VAD 与 LID

## 1.1 VAD 模块地图（`Sources/MLXAudioVAD/`）

```
MLXAudioVAD
├── SpeechSegmenter.swift   ← 模型无关的"概率 → 语音段"后处理（183 行，重点读）
├── VADOutput.swift         ← 输出类型
└── Models/
    ├── SileroVAD/          ← 帧级语音概率模型（378 行，主力）
    ├── Sortformer/         ← 说话人分离 diarization（"谁什么时候说话"，1433 行）
    ├── SmartTurn/          ← 对话轮次结束检测（"用户说完了吗"，363 行）
    └── FSMNVAD/            ← 另一个 VAD 模型（FSMN 架构，965 行）
```

四个模型解决四个不同问题，别混为一谈：

| 模型 | 输出 | 场景 |
|------|------|------|
| SileroVAD / FSMNVAD | 每帧语音概率 | 切分长音频、实时触发 |
| Sortformer | 每帧 × 每说话人的活动 | 会议记录（多说话人时间线） |
| SmartTurn | 话轮结束概率 | 语音助手判断"用户说完了" |

## 1.2 SileroVAD 架构（`SileroVAD.swift`）

```
波形（16k 或 8k）                        ← 只支持这两种采样率
  │ stftConv: 1 个 stride=hop 的大卷积核    ← 用 Conv1d 算 STFT（不做窗函数 FFT，
  ▼                                          卷积核本身就是学出来的滤波器组）
频谱特征
  │ conv1-4（128 通道卷积塔）
  ▼
LSTM                                       ← 时序上下文（流式时状态要跨 chunk 传递）
  │ finalConv → sigmoid
  ▼
每 512 样本（16k）/256 样本（8k）一个语音概率
```

**流式状态**（`SileroVADStreamingState`）：`lstmState` + 上一块的 `context` 尾部样本——跨 chunk 传递这两样就能无缝流式，这是"causal/有状态模型流式化"的最小范本。

## 1.3 SpeechSegmenter：概率 → 语音段（`SpeechSegmenter.swift`，本阶段精读）

```
predictProba(audio) → 每 32ms(512 样本) 一个概率 p_i
  │
  │ ① 聚合成 ~256ms 决策块：block_p = 1 - Π(1 - p_i)
  │    （"块内有语音" = 8 帧至少一帧有语音的概率；乘积形式保持 [0,1] 语义）
  ▼
② 状态机扫描（threshold=0.5）:
     静音 ──p≥阈值──▶ 语音（起点向前回溯 speechPadMs=30ms）
     语音 ──连续 minSilenceMs=100ms 低于阈值──▶ 段结束
     段长 < minSpeechMs=250ms → 丢弃（防咳嗽/爆音误触发）
  ▼
③ 后处理: 间隔 < mergeGapS=1s 的相邻段合并；超过 maxChunkS=30s 的段硬切
  ▼
[(MLXArray 音频段, 起始秒偏移)]    ← 直接可喂 Whisper 逐段转录
```

三个防御性细节（都值得学）：

1. `:52` 注释明说 `asArray` **强制求值惰性图**——概率落地成 Swift 数组才能跑状态机（阶段 1 知识）。
2. `:66-69` 最小阈值**向上取整**到块数：min 500ms 必须要求 ≥2 块（512ms），否则亚阈值突发会漏过滤。
3. `:134-136` `maxChunkSamples` 钳到 ≥1：非正数会让 `splitLong` 的 `nxt == cur` 死循环——边界输入防御。

无语音时返回整段（`:175-177`）——调用方不用特判空结果。

## 1.4 LID 模块（`Sources/MLXAudioLID/`，最简单的模块）

```
Wav2Vec2LID（201 行）:
  波形 → 零均值/单位方差归一化
       → featureExtractor（多层 stride conv，波形→帧特征）
       → featureProjection + Transformer encoder
       → mean 池化（时间维）
       → projector → classifier → softmax → topK 语言

EcapaTdnnLID（195 行）:
  复用 Codecs 模块的 ECAPA-TDNN 骨干（说话人嵌入模型）+ 语言分类头
```

对比 STT 的 Wav2Vec2CTC：**同一个 backbone，CTC 头做转录、分类头做语言识别**——骨干复用、任务头替换的典型。LID 只有 800 行，30 分钟能读完，是理解"预训练骨干 + 任务头"迁移范式的最小样本。

### Day 1 动手任务

- [ ] V1. 读 `SpeechSegmenter.swift` 全文（183 行），用纸笔画一遍状态机：画一条概率曲线，标出 pad/merge/split 各参数的作用点。
- [ ] V2. **核心实战**：SileroVAD + `segmentSpeech` 切分一段长音频（`Tests/media` 或自己录），逐段喂给阶段 3 的 Whisper，输出带时间偏移的转写。
- [ ] V3. 用 `mlx-audio-swift-lid` CLI 对几段不同语言的音频跑 LID，观察 topK 置信度分布（英语 vs 中文 vs 噪音）。

---

# Day 2：STS（语音转语音）

## 2.1 STS 是什么——四种不同的"语音进语音出"

`Sources/MLXAudioSTS/` 的四个模型其实是**四种任务**，工厂用 `LoadedSTSModel` 枚举包起来：

```
enum LoadedSTSModel {          ← 注意：不是返回协议实例，而是具体类型的枚举
  case samAudio(SAMAudio)              文本描述引导的声源分离："只要狗叫声"
  case lfmAudio(LFM2AudioModel)        全模态 LLM：语音对话（语音进→语音出）
  case mossFormer2SE(MossFormer2SE)    语音增强：去噪/去混响，保内容
  case deepFilterNet(DeepFilterNet)    实时降噪：耳机/会议场景
}
```

为什么工厂返回枚举而不是 `any STSModel`：`STSModel` 协议只有一个 `sampleRate`（`STSModel.swift:8-10`）——四个模型的输入输出差异太大（分离要文本 prompt、增强只要音频、LFM 是对话），无法统一 generate 签名，干脆用枚举让调用方 switch。**协议收敛不了时用枚举装箱，是合理的妥协**。

## 2.2 工厂与本地支持

`STS.loadModel`（`STSModel.swift:52-132`）与 TTS/STT 工厂同构（resolveModelType → 推断 → switch），两点差异：

- 本地目录支持放在**入口第一层**（`:61-71`），且 `resolveLocalModelType` 兼容传目录、传 config.json 本身、传目录里任意文件三种路径形式。
- `strict` 参数透传给 SAMAudio 的权重加载（缺 key 时报错 vs 容忍）。

## 2.3 模块组合范例：STS 依赖 TTS+STT

回忆阶段 0 的依赖图——`MLXAudioSTS` 依赖 Core+Codecs+TTS+STT。LFMAudio 就是例子：语音对话 = 音频 codec（分词/还原）+ LLM（理解/生成）+ STT/TTS 组件复用。**看 LFMAudio 怎么 import 和复用其它模块的类型**，是理解整个 SDK 组合哲学的最佳样本。

## 2.4 DeepFilterNet：实时流式的工程范本

```
DeepFilterNetModel.swift   模型定义
DeepFilterNetForward.swift 单次前向
DeepFilterNetStreamer.swift（932 行）  ← 流式状态机：帧缓冲、重叠相加、
                                         ERB 特征、跨帧状态传递
```

如果只是"学模型"，读前两个；如果目标是**做实时功能**（会议降噪、直播），Streamer 是全仓库最值得精读的流式工程代码。

## 2.5 动手任务（checklist）

- [ ] S1. `swift run mlx-audio-swift-sts --help` 看 CLI 参数，跑一个降噪（DeepFilterNet）或增强（MossFormer2SE）模型，对比输入输出听感。
- [ ] S2. 读 `STSModel.swift` 全文（187 行），对比它和 TTS/STT 工厂的设计差异，回答：什么情况下"枚举装箱"优于"统一协议"？
- [ ] S3.（选做）翻 `SAMAudio.swift` 的 generate 签名，看文本 prompt 如何参与声源分离——这是"多模态条件生成"的一个实例。
- [ ] S4.（选做，工程向）读 `DeepFilterNetStreamer.swift` 的 push/pull 接口，对照阶段 2 的 `PCMStreamConverter`，总结实时音频管线的公共模式（帧缓冲/格式转换/状态传递）。

---

# 阶段 7 验收自测

1. VAD 模块四个模型各自解决什么问题？哪两个是"同一问题的不同实现"？
2. SpeechSegmenter 为什么把 32ms 帧聚成 256ms 决策块？`1-Π(1-p)` 这个聚合式的含义是什么？
3. `segmentSpeech` 在完全没检测到语音时返回什么？为什么这样设计？
4. LID 的 Wav2Vec2 和 STT 的 Wav2Vec2CTC 是什么关系？
5. STS 工厂为什么返回 `LoadedSTSModel` 枚举而不是协议实例？
6. 要做"实时语音助手"（听→判断说完→转写→回答→播报），需要哪几个模块的哪些组件？（综合题，串起阶段 2/3/6/7：PCMStreamConverter + SileroVAD 流式 + SmartTurn + Whisper + Orpheus 流式 + AudioPlayer）

# 参考答案速查

- 自测 2：256ms 块既降低决策频率（少 8 倍状态机迭代）又平滑帧级噪声；乘积式 = "8 帧至少 1 帧有语音"的概率，数学上仍是合法概率。
- 自测 6：麦克风 → `PCMStreamConverter` 重采样 → `SileroVADStreamingState` 流式检测语音起点 → SmartTurn 判话轮结束 → `segmentSpeech`/Whisper 转写 → LLM（外部）→ Orpheus `generatePCMBufferStream` → `AudioPlayer` 流式播报。

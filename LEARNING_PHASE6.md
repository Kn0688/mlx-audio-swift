# 阶段 6：TTS（2-3 天）

> 个人学习文档，不提交仓库。对应 `LEARNING_PLAN.md` 阶段 6。
> 目标：掌握 TTS 的多种架构范式，理解 `SpeechGenerationModel` 协议与流式输出，深读三个代表：Kokoro（pipeline）、Orpheus（LLM+SNAC）、Qwen3TTS（全家桶）。
> 模块规模：15 个模型目录、约 35k 行——全项目最大的模块，抓主线不穷举。

---

# Day 1：协议、工厂与范式地图 + Kokoro 深读

## 1.1 `SpeechGenerationModel` 协议（`Generation.swift`）

```swift
public protocol SpeechGenerationModel: AnyObject {
    var sampleRate: Int { get }
    var defaultGenerationParameters: GenerateParameters { get }   // MLXLMCommon 的通用参数

    func generate(text:voice:refAudio:refText:language:generationParameters:)
        async throws -> MLXArray                                  // 一次性出完整波形
    func generateStream(...) -> AsyncThrowingStream<AudioGeneration, Error>
    func generateStream(..., streamingInterval: Double) -> ...    // 控制多少秒出一个 audio chunk
}
```

统一输入契约的四个维度：

| 参数 | 用途 | 谁在用 |
|------|------|--------|
| `text` | 要合成的文本 | 全部 |
| `voice` | 声音名/风格指令 | Kokoro（音色名）、Qwen3TTS（VoiceDesign 的 instruct） |
| `refAudio` + `refText` | 参考音频 + 其文本 → 声音克隆 | Orpheus、Qwen3TTS(base) 等 |

**流式三层封装**（协议扩展默认实现，`Generation.swift:41-138`）：

```
generateStream          → AsyncThrowingStream<AudioGeneration>   原始事件（.token/.audio/.info/.progress，阶段 2 学的 Core 类型）
  └─ generateSamplesStream  → AsyncThrowingStream<[Float]>       只取 .audio 转成 Float 数组
       └─ generatePCMBufferStream → AsyncThrowingStream<AVAudioPCMBuffer>  直接可喂 AudioPlayer（阶段 2 的流式播放）
```

`proxyAudioStream` 的模式值得学：包一层 stream 做事件过滤/转换，`onTermination` 里 cancel 上游任务——流式 API 组合的标准件。

## 1.2 工厂 `TTS.loadModel`（`TTSModel.swift`）——与 STT 工厂的三处差异

```
loadModel(modelRepo:)
   │
   ├─ ① 先查本地：localModelDirectory()           ← STT 工厂没有的步骤
   │     路径存在且含 config.json → 走 .localDirectory 分支
   │     （类型解析顺序：显式参数 > 本地 config > repo 名推断）
   │
   ├─ ② 远程：resolveModelType → 类型字符串
   │
   ▼
loadResolvedModel → switch 15 个模型族
   │
   └─ ③ 泛型辅助 load(source:pretrained:local:)    ← 每族给两个闭包：
        pretrained: repo → fromPretrained           （有些模型没有 local 闭包，
        local:      dir → fromModelDirectory          本地加载会报错，如 Marvis/OmniVoice）
```

另一个差异：**`textProcessor` 依赖注入**——Kokoro/KittenTTS 这类 pipeline 模型需要 G2P 文本前端，工厂允许外部传入自定义处理器，默认分别是 `KokoroMultilingualProcessor()` / `MisakiTextProcessor()`（`TTSModel.swift:189-203`）。

## 1.3 15 个模型的范式地图

```
【A. 经典 pipeline】文本 → G2P 音素 → 时长/韵律 → 声学 → vocoder/decoder
   Kokoro (StyleTTS2 系)     ← 深读 ①    快、稳、不可克隆音色（固定 voice 向量）
   KittenTTS (同系轻量)

【B. LLM + codec】文本 → LLM 自回归生成声学 token → codec decoder
   Llama/Orpheus (LLaMA3 + SNAC)   ← 深读 ②
   FishSpeech (Qwen 系 LLM + FishS1DAC)
   Qwen3 (LLM + 自研 codec)
   Marvis (Sesame CSM 架构)
   MossTTS / PocketTTS / OmniVoice / IndexTTS

【C. DiT / flow-matching】文本 → 扩散/流匹配 → mel → vocoder
   EchoTTS、IrodoriTTS (DiT)、Soprano
   → 这类才有意义发 .progress（去噪步数确定，进度是精确值——回忆阶段 2 的协议注释）

【D. 全家桶】Qwen3TTS    ← 深读 ③
   talker(LLM) + speech tokenizer(codec) + speaker encoder + code predictor
```

## 1.4 Kokoro 深读（`StyleTTS2/Kokoro/`，pipeline 范式代表）

### 前向数据流（`KokoroModel.swift:58-112`）

```
文本 → tokenize（IPA 音素 id，见下）→ inputIds [1, seqLen]
  │
  ├─ Albert BERT(inputIds) → bertEncoder → dEn        ← 音素上下文编码
  │      │
  │      ▼ predictor.textEncoder + LSTM + durationProj
  │   duration → sigmoid.sum / speed → round → clip[1,100] → predDur
  │      │      （每音素占多少帧；NaN 防御见下）
  │      ▼ 构造对齐矩阵 predAln [音素数, 总帧数]（one-hot 展开：音素 i 重复 dur_i 帧）
  │
  ├─ predictor.predict(en, style) → F0（基频）、N（能量）曲线
  ├─ textEncoder(inputIds) → asr 特征，matmul(tEn, predAln) 拉伸到帧级
  ▼
decoder(asr, F0, N, acousticStyle) → 波形        ← StyleTTS2 系 decoder
```

**voice 是什么**：一个 256 维 style 向量 `refS`——前 128 维 `acousticStyle`（声学风格，给 decoder），后 128 维 `globalStyle`（全局韵律，给 duration/F0 预测）（`:70-71`）。Kokoro 的"音色"就是训练好的若干固定向量，模型带 voiceCache 按名取用。

### 两个值得记住的实现细节

1. **Unicode scalar 分词**（`:116-127`）：必须遍历 `unicodeScalars` 而非 `Character`——IPA 音标里法语鼻化元音是"基础元音 + U+0303 组合符"，Swift 的 `Character` 会把它们熔成一个簇导致查表失败、整个音被静默丢掉（"bonjour"→"bjour"，issue #187）。**处理音素/变音符文本时的经典坑**。
2. **NaN duration 防御**（`:76-81`）：量化后的 encoder 可能产出 NaN 时长，`nanToNum` + `clip` 到 [1, 100] 帧，防止 int32 转换垃圾值导致 OOM；全零时返回静音而不是崩。**量化模型上线前的防御性编程范例**。

### Day 1 动手任务

- [ ] T1. CLI 跑 Kokoro：`swift run mlx-audio-swift-tts --model mlx-community/Kokoro-82M-bf16 --text "Hello world" --output /tmp/kokoro.wav && afplay /tmp/kokoro.wav`
- [ ] T2. 对照 `:58-112` 画出 predAln 对齐矩阵的构造过程（音素 i → 重复 dur_i 帧），理解"时长模型 + 显式对齐"这种非自回归 TTS 的核心机制。
- [ ] T3. 改 `speed`（1.0 → 1.5 / 0.75）各生成一句，听速度变化，对应到代码里 `durRaw / speed` 那一行。

---

# Day 2：Orpheus（LLM+codec）与 Qwen3TTS（全家桶）

## 2.1 Orpheus / Llama TTS（`Llama/LlamaTTS.swift`，993 行）

### 生成流程

```
prompt 组装（prepareInputIds）:
  [SOH] "tara: <文本>" [EOT][EOH]            ← voice 是文本前缀！"tara: ..."
  （+声音克隆时插入参考音频的 codes 段，见下）
       │
       ▼ LLaMA3 架构 LLM 自回归生成（ScaledRoPE、GQA、标准 KV cache）
  输出 token 流：SOS … 声学 token × N … EOS
       │
       ▼ parseOutput（:383-434）
  ① 找最后一个 START_OF_SPEECH，截取其后
  ② 去掉 END_OF_SPEECH
  ③ token - audioTokenOffset(128266) → 还原 SNAC code 值
  ④ 长度裁到 7 的倍数，每 7 个 token = 1 帧
       │
       ▼ llamaDecodeAudioFromCodes
  SNAC decoder（多尺度 RVQ，阶段 5）→ 24kHz 波形
```

**为什么是 7 个 token 一帧**：SNAC 的 3 个码本（该配置 vqStrides [1,2,4] 类）按特定交织顺序展开成 7 个 token——LLM 把"一帧音频"当成 7 个连续词来写。生成速度 ≈ 每秒音频需 7×帧率 个 token。

**SNAC 是独立加载的**（`:599-600`）：`fromPretrained` 里 `post_load_hook` 额外从 `mlx-community/snac_24khz` 拉 codec——**TTS 模型目录只含 LLM 权重，codec 是共享组件**。

**已知局限写在代码里**（`:458-459`）：声音克隆打黄色警告 "doesn't work reliably on Orpheus"——上游 torch 版也同样不可靠。诚实的代码注释范例。

### 流式生成（`generateStream`，`:777+`）

```
LLM 每生成一批 token ──▶ 攒够一个 streamingInterval 的完整帧（7 的倍数）
                      ──▶ SNAC decode 这一段 ──▶ yield .audio(chunk)
                      ──▶ AudioPlayer 立即播放（阶段 2 的流式链路闭环）
```

这就是"边生成边播"的实现：LLM 出 token 是串行的，每攒够 ~2 秒音频的 codes 就解码一段送出去。

## 2.2 Qwen3TTS（`Qwen3TTS/`，6 文件约 4700 行，最复杂的 TTS）

### 组件图

```
Qwen3TTSModel
  ├── talker: Qwen3TTSTalkerForConditionalGeneration   ← 主 LLM（文本→codec codes）
  ├── speechTokenizer: Qwen3TTSSpeechTokenizer         ← 自研 codec（encode 参考音频）
  ├── speakerEncoder: Qwen3TTSSpeakerEncoder           ← 仅 base 版：参考音频→说话人嵌入
  └── codePredictor（Qwen3TTSCodePredictor）           ← 主 LLM 出第 1 码本后，
                                                          它逐层预测其余码本（分层 RVQ 生成）
```

### 三种产品形态（由 config 的 `ttsModelType` 区分）

| 形态 | 输入 | 机制 |
|------|------|------|
| CustomVoice | 预置音色名 | 音色嵌入查表 |
| Base（克隆） | refAudio + refText | speakerEncoder 提嵌入 + codec encode 参考音频做 ICL 条件 |
| VoiceDesign | 自然语言描述（"低沉的男声，语速慢"） | instruct 文本编码进 prompt，无需参考音频 |

**ReferenceAudioContext 缓存**（`:18-26`）：同一段参考音频的 speakerEmbedding/refCodes/codecEmbedIcl 算一次缓存起来（用 `ObjectIdentifier` 判断是不是同一块音频 buffer）——连续生成多句时不重复跑 encoder。性能细节的范例。

## 2.3 两范式对比

```
pipeline（Kokoro）               LLM+codec（Orpheus/Qwen3TTS）
────────────────────────         ────────────────────────────────
非自回归，一次出全部              自回归逐 token，天然流式
时长/对齐显式建模，稳定不丢字      韵律靠 LLM 隐式学，更自然但偶发幻觉
音色=固定 style 向量               音色=prompt/参考音频，可克隆可描述
文本前端重（G2P/音素词表）         文本前端轻（BPE 即可）
RTF 极低（可 CPU 实时）            慢，token 率是硬约束（阶段 5）
```

### Day 2 动手任务

- [ ] O1. CLI 跑 Orpheus：`swift run mlx-audio-swift-tts --model mlx-community/Orpheus-3B-FT-bf16 --text "..." --voice tara`，观察 token 流式输出（verbose）。
- [ ] O2. 读 `parseOutput`（`:383-434`）回答：为什么要找**最后一个** SOS 而不是第一个？（提示：克隆模式 prompt 里也含 codes 段）
- [ ] O3. 计算 Orpheus 的 token 预算：10 秒音频 ≈ 多少 LLM token？（SNAC 24kHz、帧率、×7）对比 `GenerateParameters.maxTokens` 默认值。
- [ ] O4.（选做）读 `Qwen3TTS.swift` 的 `generateVoiceDesign`，梳理 VoiceDesign 模式下 instruct 是怎么进 prompt 的。

---

# Day 3：横向对比、流式链路综合实战

## 3.1 动手任务（checklist）

- [ ] S1. **流式对比实验**：同一句话分别用 `generate`（一次性）和 `generateStream`（流式）跑 Orpheus，计时"首音频时间"（TTFB）与总时长——量化流式的体验价值。
- [ ] S2. **事件流观察**：给 `generateStream` 的每个事件打日志，确认 Kokoro（非自回归）只发 `.audio` 一次，Orpheus 发多次 `.token`+`.audio` 交替，DiT 系（若跑 EchoTTS/IrodoriTTS）发 `.progress`。
- [ ] S3. 读 `TextProcessor.swift`（38 行，很短）+ Kokoro 的 `KokoroMultilingualProcessor`，理解 G2P 在 TTS 链路的位置；`MLXAudioG2P` 模块（ByT5 神经 G2P）留到想深入时再读。
- [ ] S4.（选做，综合性强）写一个 20 行的"语音对话回合"：阶段 3 的 Whisper 识别 → 文本 → 本阶段的 TTS 流式播放，串起 STT → TTS 全链路。

## 3.2 阶段 6 验收自测

1. `SpeechGenerationModel` 的 `voice` 参数在 Kokoro、Orpheus、Qwen3TTS 三家里分别是什么语义？
2. 画出 Orpheus 从文本到波形的完整链路，标出 7-token 帧和 `audioTokenOffset` 的位置。
3. 为什么 Kokoro 的流式只发一次 `.audio`？（从非自回归架构回答）
4. Qwen3TTS 的 codePredictor 解决什么问题？（提示：RVQ 多级码本如何生成）
5. TTS 工厂和 STT 工厂的三处差异是什么？
6. 为什么 Kokoro 分词必须遍历 `unicodeScalars`？
7. `.progress` 事件为什么只有 DiT/扩散类模型发？（对照 `GenerationTypes.swift:57-60` 的注释）

## 3.3 参考文件

| 文件 | 内容 |
|------|------|
| `Sources/MLXAudioTTS/Generation.swift` | 协议 + 流式三层封装 |
| `Sources/MLXAudioTTS/TTSModel.swift` | 工厂（本地目录 + 泛型 load + textProcessor 注入） |
| `Models/StyleTTS2/Kokoro/KokoroModel.swift` | pipeline 代表（对齐矩阵/NaN 防御/scalar 分词） |
| `Models/Llama/LlamaTTS.swift` | LLM+SNAC 代表（parseOutput/7token 帧/流式） |
| `Models/Qwen3TTS/Qwen3TTS.swift` + 5 个兄弟文件 | 全家桶代表 |
| `Sources/MLXAudioG2P/` | G2P 前端（选读） |

# 阶段 2：MLXAudioCore（1 天）

> 个人学习文档，不提交仓库。对应 `LEARNING_PLAN.md` 阶段 2。
> 目标：掌握所有模块共享的底座——音频 I/O、DSP（mel 频谱）、模型下载、流式生成类型。
> 全部内容基于对 `Sources/MLXAudioCore/` 实际源码的阅读（8 个文件，2219 行）。

---

## 1. 模块总览

```
Sources/MLXAudioCore/
├── AudioUtils.swift           348 行  音频文件读写 + 重采样（AVFoundation）
├── DSP.swift                  273 行  mel 频谱计算（STFT/滤波器组/归一化）
├── ModelUtils.swift           173 行  HF Hub 下载与缓存（resolveOrDownloadModel）
├── Generation/
│   └── GenerationTypes.swift  128 行  跨 TTS/STT/STS 的流式生成协议类型
├── SentencePieceTokenizer.swift 642 行 手写 protobuf 解析的 SentencePiece 分词器
├── PCMStreamConverter.swift   154 行  流式 PCM 格式转换（麦克风实时场景）
├── AudioPlayer.swift          414 行  播放（整文件 + 流式，SwiftUI 绑定）
└── AudioSessionManager.swift   87 行  iOS/macOS 音频会话差异封装
```

按职责分三层：

```
┌─────────────────────────────────────────────────────┐
│ 平台/IO 层：AudioPlayer、AudioSessionManager、        │
│            PCMStreamConverter、AudioUtils            │  ← 依赖 AVFoundation
├─────────────────────────────────────────────────────┤
│ 信号处理层：DSP.swift（纯 MLX 实现 mel 频谱）          │  ← 依赖 MLX
├─────────────────────────────────────────────────────┤
│ 模型支撑层：ModelUtils（下载）、SentencePieceTokenizer、│  ← 依赖 HuggingFace
│            GenerationTypes（协议类型）                 │
└─────────────────────────────────────────────────────┘
```

## 2. 端到端数据流总图（本阶段的主线）

以 STT 为例，一次推理的数据流——每个箭头对应 Core 里的一个函数：

```
 input.wav                                    模型输入
     │                                          ▲
     │ loadAudioArray(from:sampleRate:)         │ encoderFeatures(...)
     │  (AudioUtils.swift:62)                   │ （各模型自己实现，
     ▼                                          │  内部调 DSP.swift）
 (sampleRate, MLXArray[N])  ──重采样──▶  MLXArray[N'] 16kHz 单声道 float32
     │   resampleAudio (AudioUtils.swift:130)   │
     ▼                                          │
 computeMelSpectrogram (DSP.swift:230)          │
     │  STFT → power → mel filterbank → log     │
     ▼                                          │
 MLXArray[numFrames, nMels]  ───────────────────┘
     │
     ▼ 模型 generate() → STTOutput.text
```

TTS 方向相反：文本 → 模型 → `MLXArray[N]` → `saveAudioArray`/`writeWavFile` → output.wav。

---

## 3. AudioUtils.swift：音频文件 I/O

### 3.1 读取：`loadAudioArray(from:sampleRate:)`

```
.wav 文件
   │  AVAudioFile(forReading:)          ← AVFoundation 解码（wav/aac/m4a 都行）
   ▼
AVAudioPCMBuffer (float32, 非交错)
   │  floatChannelData[0]               ← 只取第 0 声道（多声道被丢弃！）
   ▼
[Float] 样本数组
   │  目标采样率 == 源采样率？
   ├─ 是 → MLXArray(samples) 直接返回
   └─ 否 → resampleAudio(...) → MLXArray
```

要点：

- **只取第 0 声道**（`AudioUtils.swift:78`）：立体声文件不会混音成单声道，左声道直接被当成全部。处理音乐/会议录音时注意。
- 返回 `(Int, MLXArray)`：实际采样率 + 一维 float32 数组。约定模型输入是 **16kHz 单声道**，但函数本身不做强制——传 `sampleRate: 16000` 才会重采样。
- `@preconcurrency import MLX` 是这个仓库的常见模式（回避 MLX 类型的并发检查警告）。

### 3.2 重采样：`resampleAudio`

不是手写插值，而是包了一层 **AVAudioConverter**（系统级高质量重采样）：

```
[Float] ──memcpy──▶ AVAudioPCMBuffer(源格式)
                        │
                        │ AVAudioConverter(from:to:)
                        │  convert(to:error:){ inputCallback }
                        │   ↑ 回调只喂一次输入，然后报 endOfStream
                        ▼
                   AVAudioPCMBuffer(目标格式) ──▶ [Float]
```

- 输出容量预估：`ceil(N × 目标/源) + 64` 帧余量（`AudioUtils.swift:178`）。
- 有 `[Float]` 和 `MLXArray` 两个重载，后者内部转前者。

### 3.3 写出：三种方式对应三种场景

| API | 场景 |
|-----|------|
| `AudioUtils.writeWavFile(samples:sampleRate:fileURL:)` | 一次性写 `[Float]` |
| `saveAudioArray(_:sampleRate:to:)` | 一次性写 `MLXArray`（注意：它**没有 public**，模块内用） |
| `StreamingWAVWriter` | TTS 流式生成，边产出边写盘，复用 buffer 省内存 |

`StreamingWAVWriter` 的模式值得学：

```
init(url:sampleRate:)     → 打开 AVAudioFile（WAV header 先写占位）
writeChunk(MLXArray)      → asData(access: .noCopyIfContiguous) 零拷贝取字节
                          → memcpy 进复用的 AVAudioPCMBuffer → 追加写
finalize()                → 释放 file 引用关闭（AVAudioFile 析构时修正 header 长度）
```

`writeChunk(MLXArray)` 里有个细节（`AudioUtils.swift:266`）：非 float32 输入先 `asType(.float32)`，且用 `.noCopyIfContiguous` 避免不必要的内存拷贝。

---

## 4. DSP.swift：mel 频谱（全模块技术含量最高的文件）

ASR 模型不吃原始波形，吃 **log-mel 频谱图**。完整管线：

```
音频 x[n]（N 个样本）
   │
   │ ①  padding（reflect 或 constant，两端各 nFft/2）
   ▼
x_padded[N + nFft]
   │
   │ ②  分帧：asStrided 零拷贝视图
   │     numFrames = 1 + (len - nFft) / hopLength
   ▼
frames[numFrames, nFft]
   │
   │ ③  加窗 × hanning[nFft]
   ▼
windowed[numFrames, nFft]
   │
   │ ④  rfft（实数 FFT，只保留正频率）
   ▼
spectrum[numFrames, nFft/2+1]（复数）
   │
   │ ⑤  功率谱 |X|²         ← eval() 释放复数中间结果
   ▼
power[numFrames, nFreqs]
   │
   │ ⑥  mel 滤波器组 matmul  [nFreqs, nMels]
   ▼
mel[numFrames, nMels]        ← eval() 释放 power 和 filters
   │
   │ ⑦  Whisper 式 log 归一化
   ▼
logMel[numFrames, nMels]     → 模型输入
```

### 4.1 分帧为什么用 `asStrided`

```
朴素做法：for i in 0..<numFrames { frames.append(padded[i*hop ..< i*hop+nFft]) }
         → numFrames 次切片+拷贝，O(numFrames × nFft) 内存

asStrided(padded, [numFrames, nFft], strides: [hopLength, 1])
         → 同一内存上的"视图"，frame 之间有重叠也不拷贝
           （hop < nFft 时相邻帧共享样本，视图天然支持）
```

```
内存实际布局:  [s0 s1 s2 s3 s4 s5 s6 s7 s8 ...]
frame 0 视图:  └─nFft=4─┘
frame 1 视图:        └─nFft=4─┘        hop=2，重叠一半
                     ↑ strides=[2,1] 控制起点步长
```

### 4.2 padding 的两种模式（`PadMode`）

```
reflect（Whisper 用）:            constant（NeMo/Sortformer 用）:
  ...c b a | 原始音频 | z y x...      0 0 0 | 原始音频 | 0 0 0
  （镜像反射两端）                    （补零）
```

`stft` 里的 reflect 实现（`DSP.swift:194-211`）：取端部切片 → `reverseArray`（用索引 gather 实现反转）→ 拼接。

### 4.3 mel 滤波器组

把线性频率轴压成符合人耳感知的 mel 轴。每个 mel bin 是一个三角滤波器：

```
权重
 1.0│        △            △            △
    │       ╱ ╲          ╱ ╲          ╱ ╲
    │      ╱   ╲        ╱   ╲        ╱   ╲
 0  │____▱_____▱______▱_____▱______▱_____▱___▶ 频率
      f[j]  f[j+1]  f[j+2]      （低频密、高频疏）
       ▲      ▲
      上升沿  下降沿
      (f-low)/(center-low)   (high-f)/(high-center)
```

- `melFilters()` 返回 `[nFreqs, nMels]` 矩阵，功率谱右乘它即完成滤波（`DSP.swift:258`）。
- 两种 mel 刻度：`htk`（`2595·log10(1+f/700)`）和 `slaney`（1kHz 以下线性、以上对数）。`computeMelSpectrogram` 固定用 `norm: "slaney"` 归一化 + htk 刻度——**对齐 librosa/torchaudio 的 Whisper 预处理**。
- slaney 归一化 `enorm = 2.0 / (fPts[j+2] - fPts[j])`：让每个三角滤波器面积为 1，保证不同 bin 的能量可比。

### 4.4 Whisper 式 log 归一化（`DSP.swift:262-266`）

```
mel ──▶ max(mel, 1e-10)      ← 防 log(0)
    ──▶ log10                 ← 转 dB 尺度
    ──▶ max(·, max - 8.0)    ← 动态范围截断到 80dB（8.0 × 10）
    ──▶ (· + 4.0) / 4.0      ← 大致映射到 [-1, 1]
```

### 4.5 与阶段 1 的呼应：eval 时机

注意 `DSP.swift:247` 和 `:259` 的两处 `eval()` 注释（"Allow MLX to free ..."）：功率谱算完立刻 eval，让 MLX 释放复数 FFT 输出——**惰性图里的中间结果只有 eval 后确认无人引用才会释放**。长音频的 STFT 中间量很大，这两处 eval 是内存优化。

### 4.6 各模型的差异

`computeMelSpectrogram` 是通用版本，但很多模型有自己定制的前端（nFft/hop/nMels/归一化不同），比如 Whisper 用 nFft=400、hop=160、nMels=80/128，FireRedASR2 还有 CMVN（倒谱均值方差归一化，`cmvn.json`）。Core 提供的是积木（window/stft/filters/powerToDB），模型各自组装。

---

## 5. ModelUtils.swift：模型下载与缓存

### 5.1 `resolveOrDownloadModel` 流程

```
        resolveOrDownloadModel(repoID, requiredExtension)
                        │
                        ▼
        modelDir = <HF cache>/mlx-audio/<org>_<repo>
                        │
            ┌──── 目录存在？ ────┐
            │否                 │是
            ▼                   ▼
        创建目录          含非空 *.safetensors
            │            且 config.json 是合法 JSON？
            │            ├─ 是 → 直接返回（"Using cached model"）
            │            └─ 否 → clearCaches() 清掉重下
            ▼
        client.downloadSnapshot(matching: [*.safetensors, *.json, *.txt, *.wav, ...])
            ▼
        下载后校验：必需扩展名文件非空？
            ├─ 否 → clearCaches() + 抛 incompleteDownload
            └─ 是 → 返回 modelDir
```

设计要点：

- **自修复缓存**：缓存损坏（零字节权重、config.json 非法）时自动清除重新下载，不会带着坏缓存反复失败。
- **白名单下载**：`matching` 模式只下权重+配置+tokenizer，跳过 ckpt/其它大文件。
- `HF_TOKEN` 环境变量 / Info.plist 支持 gated 仓库。
- 缓存路径：`HubCache.default.cacheDirectory`（默认 `~/.cache/huggingface/hub`）+ `/mlx-audio/<org>_<repo>`。

### 5.2 `resolveModelType`：工厂的类型解析回退链

```
config.json 的 model_type
      ↓ 没有则
config.json 的 architecture
      ↓ 没有则
config.json 的 model_version
      ↓ 没有则
repo 名按 "-" 切开取第一段小写（如 "mlx-community/whisper-medium-mlx" → "whisper"）
```

各域工厂（`STT.loadModel` 等）拿这个字符串进 switch 分发到具体模型类。

---

## 6. GenerationTypes.swift：流式生成协议

TTS/STS 生成的统一事件流类型：

```swift
public enum AudioGeneration: Sendable {
    case token(Int)                    // 生成的 token id（LLM 类 TTS）
    case info(AudioGenerationInfo)     // 统计信息（结束时发一次）
    case audio(MLXArray)               // 音频块，拼接即完整波形
    case progress(Double)              // 0-1 进度（diffusion 类步数确定的模型发）
}
```

```
模型内部                          调用方（App/CLI）
   │  AsyncThrowingStream               │
   ├─ yield(.token(1523))         ──▶  更新 UI token 计数
   ├─ yield(.token(88))           ──▶
   ├─ yield(.audio(chunk1))       ──▶  喂给 AudioPlayer 流式播放 / StreamingWAVWriter
   ├─ yield(.audio(chunk2))       ──▶
   └─ yield(.info(stats))         ──▶  显示 tokens/s、峰值内存
      finish()
```

- `AudioGenerationInfo`：prompt/generation token 数、prefill/generate 耗时、tokens/s、峰值内存——`summary` 属性直接可打印。
- `AudioGenerateParameters`：maxTokens/temperature/topP/repetitionPenalty 及默认值（TTS 常用温度 0.6）。
- `AudioTokenConfiguration` 协议：模型各自声明 startOfSpeech/endOfSpeech 等特殊 token id。
- 注意 STT 用的是**另一套**类型（`STTOutput`/`STTGeneration`，在 MLXAudioSTT 里），Core 这套主要服务 TTS/STS。

---

## 7. SentencePieceTokenizer.swift：手写 protobuf 解析

为什么不依赖 sentencepiece 库？为了让 Swift 包零 C++ 依赖、纯 Swift 跑。自己解析 `.model` 文件（protobuf 二进制）：

```
.model 文件
  │  SentencePieceProtobufReader
  │   ├─ readVarint()          ← protobuf 变长整数（MSB 续位标志）
  │   ├─ readLengthDelimited() ← 字符串/嵌套字段
  │   └─ readFixed32()         ← float score
  ▼
pieces: [(文本, score, type)]     type: normal/unknown/control/userDefined/byte
  │
  ├─ unigram 模式 → Viterbi 最优切分
  └─ bpe 模式     → 按 score 贪心合并
```

被 Parakeet、SenseVoice、Canary 等用 `.model` 分词器的模型使用。Whisper/FireRedASR2 不用它（分别用 HF tokenizer.json 和 dict.txt）。第一遍学习知道存在和原理即可，642 行细节不必全读。

---

## 8. 平台层三件套（快速过）

- **`AudioPlayer`**（@MainActor + Combine `@Published`）：两种播放模式——`AVAudioPlayer` 整文件播放；`AVAudioEngine + AVAudioPlayerNode` 流式播放（TTS 边生成边播）。SwiftUI 直接绑 `isPlaying`/`currentTime` 等属性。
- **`AudioSessionManager`**：单例，封装 iOS 的 `AVAudioSession` 配置（`.playback` + `.duckOthers` + `.mixWithOthers`，静音开关下也能播）；macOS 上全部空操作（`#if os(iOS)`）。
- **`PCMStreamConverter`**：流式场景的重采样——`push(buffer)` 增量喂入，输入格式变化时自动重建 converter 并 flush 旧的。实时麦克风管线的关键件。

这三个第一阶段了解接口即可，做 App/实时功能时再深入。

---

## 9. 动手任务（checklist）

- [ ] T1. 加载 + 探查：用 `loadAudioArray` 加载 `Tests/media/` 里一个 wav，打印 sampleRate、shape、dtype、时长秒数、最大振幅。
- [ ] T2. 重采样验证：找一个非 16kHz 的 wav（或自己用 `afconvert` 造一个 44.1kHz 的），加载时传 `sampleRate: 16000`，确认样本数 ≈ 原数 × 16000/44100。
- [ ] T3. mel 频谱：对 T1 的音频跑 `computeMelSpectrogram(audio:sampleRate:16000, nFft:400, hopLength:160, nMels:80)`，打印 shape，验证 `numFrames ≈ 时长 × 100`（hop 160 @16kHz → 每帧 10ms）。
- [ ] T4. 保存往返：`saveAudioArray`/`writeWavFile` 把 mel 处理前的音频写回 wav，用 `afplay` 播放确认无损。
- [ ] T5. 阅读验证：打开 `DSP.swift` 找到两处 `eval()`（247、259 行），用自己的话解释为什么在那里（阶段 1 的知识）。
- [ ] T6. （选做）画一次 `StreamingWAVWriter` 的时序：TTS 生成 3 个 chunk 时文件和 buffer 的状态变化。

## 10. 验收自测

1. `loadAudioArray` 读立体声 wav 会发生什么？为什么这对 ASR 通常够用、对音乐不够？
2. 画出从 wav 到 log-mel 的完整管线，标出每步的 shape 变化（以 16kHz、10 秒音频、nFft=400、hop=160、nMels=80 为例）。
3. `asStrided` 分帧相比逐帧切片拷贝省了什么？hop < nFft 时帧之间是什么关系？
4. Whisper 的 log 归一化四步分别解决什么问题？（log(0)、动态范围、数值范围）
5. `resolveOrDownloadModel` 的缓存在什么情况下会被自动清除重下？
6. `AudioGeneration` 四种 case 各自服务什么场景？为什么 STT 不用它？
7. 为什么 `DSP.swift:247` 要手动 `eval(magnitudes)`？不 eval 会怎样？

## 11. 参考答案速查（做完任务再核对）

- T3：10 秒音频 → 160000 样本，padding 后 160400，numFrames = 1 + (160400-400)/160 = 1001，mel shape = [1001, 80]。
- 自测 6：`.token` 给 LLM 类 TTS 的调试/计数；`.audio` 是主输出；`.info` 结束时统计；`.progress` 给步数确定的 diffusion 模型做精确进度条。STT 的输出是文本不是音频流，所以另用 `STTGeneration`。

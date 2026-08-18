# 阶段 5：Codec 模块（2 天）

> 个人学习文档，不提交仓库。对应 `LEARNING_PLAN.md` 阶段 5。
> 目标：理解神经音频编解码——TTS/STS 的基石。掌握 `AudioCodecModel` 协议、RVQ 原理，深读 SNAC/Encodec/Mimi 三个代表。
> 模块规模：13 个子目录、约 16k 行。第一遍不求全读，抓"协议 + 原理 + 三个代表"。

---

# Day 1：Codec 的角色、协议与 RVQ 原理

## 1.1 为什么需要 codec——它在 TTS 里的位置

LLM 类 TTS 不直接生成波形（44.1kHz 一秒 4 万个样本，自回归生成不现实），而是生成**离散声学 token**，再由 codec decoder 还原成波形：

```
【传统 pipeline TTS】文本 → 声学模型 → mel 频谱 → vocoder → 波形
                                              （Vocos/BigVGAN 在这）

【LLM 类 TTS】      文本 → LLM 逐 token 生成 → [声学 codes] → codec decoder → 波形
                                                    ▲
                                    encode 时的逆过程：波形 → encoder → RVQ → codes
                                    （SNAC/Mimi/Encodec 做这一整对）
```

codec 的本质：**把波形压缩成少量离散 token 序列（每秒几十个），且能高保真还原**。压缩率决定 LLM 的生成负担，还原质量决定 TTS 音质上限。

## 1.2 协议层（`AudioCodecModel.swift`，全文 27 行）

```swift
public protocol AudioDecoderModel {          // 只有"解码"能力的都算（vocoder 也是）
    associatedtype DecoderInput
    var codecSampleRate: Double? { get }     // nil = 输出采样率取决于外部上下文
    func decodeAudio(_ input: DecoderInput) -> MLXArray
}

public protocol AudioCodecModel: AudioDecoderModel where DecoderInput == EncodedAudio {
    associatedtype EncodedAudio              // 各模型自定义的编码表示
    func encodeAudio(_ waveform: MLXArray) -> EncodedAudio
}
// 默认实现：reconstruct(waveform) = decode(encode(waveform))  ← 往返测试用这个
```

设计观察：

- **两级协议**：vocoder（mel→波形，没有 encode）只实现 `AudioDecoderModel`；完整 codec 实现 `AudioCodecModel`。
- `EncodedAudio` 是关联类型——SNAC 是 `[MLXArray]`（多个码本各一张 codes 表），别的模型可以是结构体。协议不约束编码格式，只约束往返接口。
- `codecSampleRate` 可空：有的模型输出采样率由输入特征决定。

## 1.3 13 个 codec 的分类地图

```
Sources/MLXAudioCodecs/
│
├─ 完整 codec（encode+decode，给 LLM TTS 产声学 token）
│    SNAC/        多尺度 RVQ，Orpheus 等 TTS 用      ← 深读 ①
│    Encodec/     Meta 经典，SEANet + RVQ            ← 深读 ②
│    Mimi/        Kyutai，SEANet+Transformer+分裂RVQ  ← 深读 ③
│    DACVAE/      Descript 的 DAC 系（带水印！）
│    Descript/    DAC 另一变体
│    FishS1DAC/   FishSpeech 的 DAC 改进版
│    HiggsAudio/  Higgs TTS 的 tokenizer
│    MossAudioTokenizer/  Moss TTS 用（1071 行，最大）
│    S3/          CosyVoice S3TokenizerV2（encode 为主）
│
├─ vocoder（只 decode：特征→波形）
│    Vocos/       ISTFT 头，直接从 mel 出波形
│    BigVGAN/     抗锯齿激活函数的生成器
│
├─ 复合 pipeline
│    S3Gen/       tokenizer + FlowMatching + CAMPPlus(说话人) + HiFTGenerator
│                 （CosyVoice2 的完整声学生成栈，4 个文件 3754 行）
│
└─ 非 codec
     EcapaTdnn/   说话人嵌入（给 LID/声纹用，被放这里是因为复用音频特征代码）
```

## 1.4 RVQ（残差向量量化）原理——codec 的心脏

向量量化（VQ）：把连续的 latent 向量替换成码本里最近的码字索引：

```
latent z ──▶ 找码本中最近的码字 e_k ──▶ 存索引 k（几个 bit）
码本: 4096 个码字 × 8 维（SNAC 配置）→ 每帧每码本只需 log2(4096) = 12 bit
```

单码本量化误差大 → **残差量化（RVQ）逐级逼近**：

```
z ──VQ1──▶ 索引 c1，重建 ẑ1
      └─ 残差 r1 = z - ẑ1 ──VQ2──▶ 索引 c2，重建 ẑ2
                              └─ 残差 r2 = r1 - ẑ2 ──VQ3──▶ ...
最终重建 = ẑ1 + ẑ2 + ẑ3 + ...
codes = [c1, c2, c3, ...]   ← 这就是存盘/喂给 LLM 的"声学 token"
```

- 第 1 级码本承担最粗的信息（音色、基频），越往后级补细节（高频、气息）。
- **码本数 × 帧率 = 每秒 token 数**，直接决定 LLM 生成的序列长度。Mimi: 8 码本 × 12.5fps = 100 token/s；SNAC 的多尺度设计更省（见下）。

## 1.5 SNAC 深读（`SNAC/`，3 文件约 780 行）

```
encode:  波形 [B, 1, T]
           │ preprocess: pad 到 hopLength × LCM(vqStrides, attnWindow) 的倍数
           ▼
         Encoder: 4 级下采样 strides [3,3,7,7]（hopLength = 3×3×7×7 = 441）
                  depthwise conv + 局部注意力（window 32）
           ▼ latent z [B, latentDim, T/441]
         ResidualVectorQuantize（多尺度！）
           │  vqStrides [8, 4, 2, 1]：
           │    码本1 在 z 上再抽 stride 8  → 最稀疏，管全局结构
           │    码本2 stride 4
           │    码本3 stride 2
           │    码本4 stride 1           → 最密，管细节
           ▼ codes: [MLXArray × 4]（每个码本一张 [B, T/441/stride] 索引表）
decode:  codes → 各码本查表 → 上采样回 T/441 对齐 → 求和 → zQ
           ▼
         Decoder: 4 级上采样 rates [7,7,3,3]（encoder 的镜像）
           ▼ 波形 [B, 1, T]（裁回原始长度）
```

**多尺度 RVQ 的精妙**：普通 RVQ 每级码本同帧率（如 Mimi 8×12.5fps=100 tok/s）；SNAC 让粗码本跑低帧率，总 token 率 = 12.5×(1/8+1/4+1/2+1) ≈ 23 tok/s——**约 4 倍省 token，LLM 生成负担直接除以 4**。这就是为什么 Orpheus 系 TTS 选 SNAC。

`preprocess` 的 LCM padding（`SNACDecoder.swift:86-105`）：因为各码本 stride 不同，T 必须能被所有 stride 整除，还要兼容注意力窗口——取 LCM 一次性 pad 到位。

### Day 1 动手任务

- [ ] K1. 手算 SNAC 默认配置的压缩率：44.1kHz 波形 → 4 个码本各需多少 bit/s？（提示：帧率 = 44100/441 = 100fps，各码本实际帧率 ÷ stride；每帧 12 bit）对比 16bit PCM 的 705.6 kbit/s。
- [ ] K2. 画出你自己的"RVQ 残差逼近"小实验：`MLXArray` 随机向量 z（8 维），随机码本 4096×8，手动做 3 级残差量化，打印每级后的重建误差范数，验证逐级下降。
- [ ] K3. 读 `AudioCodecModel.swift` 全文（27 行）+ `SNACDecoder.swift` 的 `encode`/`decode`/`callAsFunction`，回答：`callAsFunction` 返回的 codes 和 `encode` 返回的有区别吗？

---

# Day 2：Encodec / Mimi 对比、vocoder、实战往返

## 2.1 Encodec：经典 SEANet 架构（`Encodec/Encodec.swift`）

```
EncodecEncoder（SEANet）:
  Conv1d(1→numFilters, k=7)
  ┌─ × 4 组（upsamplingRatios 反序遍历）:
  │   2× ResnetBlock（dilation 按 growthRate 指数增长: 1,2,4..）
  │   ELU → Conv1d(通道×2, k=ratio×2, stride=ratio)   ← 下采样
  ▼
  LSTM Block                                       ← 时序建模靠 RNN
  ELU → Conv1d(→hiddenSize)
       │
       ▼ RVQ（同帧率多级）
  EncodecDecoder：镜像上采样（ConvTranspose1d）
```

与 SNAC 对比：同帧率 RVQ（不多尺度）、用 LSTM 而非局部注意力做时序建模、无 depthwise 优化。它是最"教科书"的 codec，适合建立基线理解。

## 2.2 Mimi：为流式 LLM 对话设计（`Mimi/`，3 文件 1170 行）

```
24kHz 波形
  ▼ SEANet（causal=true！ratios [8,6,5,4] → 总下采样 1920× → 12.5 fps）
  ▼ Transformer 8 层（RoPE 位置编码、causal、context 250、layerScale 0.01）
  ▼ 分裂 RVQ:
      码本1 = "semantic"（ distill 自 WavLM，对齐语义，LLM 预测它更容易）
      码本2..N = "acoustic"（补音质细节）
  ▼ 解码镜像
```

三个设计动机都值得记：

- **causal 卷积 + causal 注意力**：所有计算只看过去 → 可流式（实时对话场景，如 Kyutai 的 Moshi）。
- **低帧率 12.5fps**：每秒 token 少，LLM 负担小（对比 SNAC 44.1kHz 配置的 100fps）。
- **语义/声学分 RVQ**：第一个码本蒸馏自语音自监督模型，让 LLM 先预测"内容"再补"音质"。

## 2.3 Vocoder 两位：Vocos 与 BigVGAN

```
Vocos（Vocos.swift 322 行）:
  mel [B, nMels, T] → ConvNeXt 块堆叠 → 预测 ISTFT 的(幅度,相位)系数 → ISTFT → 波形
  特点：不用转置卷积上采样，ISTFT 一步到位，快且无相位伪影

BigVGAN（BigVGANLayers.swift 364 行）:
  mel → 多组转置卷积上采样 + AMP 块（anti-aliased 周期激活 snake）
  特点：抗锯齿激活抑制上采样伪影，音质标杆，计算量大
```

它们只实现 `AudioDecoderModel`（`DecoderInput` = mel/特征），传统 pipeline TTS 的最后一公里。

## 2.4 彩蛋与边角

- **DACVAE 带水印**（`DACVAEWatermark.swift` 247 行）：生成/重建的音频里嵌入可检测水印——音频 Deepfake 溯源思路，值得知道存在。
- **S3Gen 是完整声学生成栈**（不是纯 codec）：S3 tokenizer + flow matching（mel 生成）+ CAMPPlus（说话人嵌入）+ HiFT（波形生成）。CosyVoice2 全家桶，阶段 6 读 TTS 时会再遇到。
- **EcapaTdnn** 是说话人/语言嵌入模型，放在 Codecs 模块是因为复用特征提取——别被目录名误导。

## 2.5 动手任务（checklist）

- [ ] C1. **往返实测**：
  ```bash
  swift run mlx-audio-swift-codec --audio Tests/media/<某个.wav> \
      --model mlx-community/snac_24khz --output /tmp/recon.wav
  afplay /tmp/recon.wav   # 对比原音频听感
  ```
  注意 CLI 只支持 dacvae/encodec/snac/mimi 四种 pattern（`App.swift:237`）。
- [ ] C2. **码本形状验证**：写小脚本调 SNAC 的 `encode`，打印 4 个 codes 数组的 shape，验证多尺度关系（时间维比例 = 8:4:2:1 的倒数）。
- [ ] C3. **采样率不匹配警告**：故意给 24kHz 模型喂 44.1kHz 音频，观察 CLI 的 warning（`App.swift:83`）——思考为什么不自动重采样（提示：codec 对训练采样率强绑定，重采样应在上游做）。
- [ ] C4. 对照阅读 `Encodec.swift:20-72` 的 encoder 构造循环，理解 `upsamplingRatios.reversed()` + `scaling *= 2` 如何生成下采样链。
- [ ] C5.（选做）打开 `Mimi/Mimi.swift` 找 `quantizerNQ`（码本数）参数，改小它再 encode/decode，听码本数对音质的影响。

## 2.6 验收自测

1. 两级协议（`AudioDecoderModel`/`AudioCodecModel`）为什么分开？vocoder 实现哪个？
2. RVQ 为什么用残差而不是直接加大码本？（提示：码本大小 vs 码字数目的 scaling）
3. SNAC 的多尺度 RVQ 相比 Mimi 的同帧率 RVQ 省在哪？各适合什么下游？
4. Mimi 的三个流式设计是什么？如果 conv 不是 causal 会怎样？
5. `preprocess` 为什么要按 LCM padding？
6. codec 的哪些指标决定 LLM TTS 的生成速度上限？（token 率、码本数、帧率的关系）

## 2.7 参考答案速查

- K1：100fps × 12bit × (1/8+1/4+1/2+1) = 2250 bit/s ≈ 2.25 kbit/s，vs PCM 705.6 kbit/s，**约 300 倍压缩**。
- K3：无本质区别——`callAsFunction` 内部就是 encode→decode 串起来并裁剪长度，codes 来自同一次量化。
- 自测 2：码本大小随容量指数增长且单级量化误差下降慢；残差级联让误差以"每级修掉前一级残余"的方式近似乘性下降，码本总开销线性增长。

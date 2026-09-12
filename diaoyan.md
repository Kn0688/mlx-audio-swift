# 离线语音转写与本地知识库：产品前景与技术选型调研

> 调研日期：2026-09-02
> 目标：评估"一次性付费、纯离线"的 iOS/macOS 应用方向，给出市场判断、平台能力分析、端侧模型选型与差异化策略。

---

## 0. 核心结论（TL;DR）

1. **做"通用离线转写工具"没有前景，做"离线引擎 + 场景闭环"有前景。** 系统 API（iOS 26 SpeechAnalyzer）已把"离线、长音频、高精度、流式"变成人人可免费获得的能力，这些只能是及格线，不是卖点。
2. **差异化押在系统与竞品都不做的三件事上：** 说话人分离、自定义词表（专业术语）、超长音频的工程可靠性（数小时录音不崩、断点续转、热管理）。
3. **"本地知识库"不要独立做。** Obsidian（免费）+ Anytype（开源）+ 系统 Spotlight 语义搜索三面夹击；且"标量+向量混合检索"（FTS5 + sqlite-vec + RRF）已是公开标准配方，Obsidian 免费插件已实现。正确姿势是让它作为语音 app 的自然演进：转写稿入库 → 混合检索 → 用户资产沉淀。
4. **目标客户是隐私刚需的知识工作者**（记者、律师、医生、研究者），离线的真实价值是合规（数据不出设备），不是情怀。
5. **中文场景存在信息差红利：** SpeechAnalyzer 与各家 ASR 模型的中文识别率均无公开可靠数据，自己实测得到的数据就是独家决策资产。

---

## 1. 市场分析

### 1.1 大环境：AI 带来的应用通胀

- 2016–2024 年 App Store 新应用提交量累计下滑约 40%–46%，市场一度被认为饱和。
- AI 编程工具（vibe coding）逆转曲线：2025 年新提交 557,000 个（+24%~30%），2016 年以来首次增长；2026 年 Q1 单季度 235,800 个（**同比 +84%**）；2026 上半年近 56 万个，接近 2025 全年。
- 但在架总量几乎未变（约 217 万个）：Apple 同步收紧审核（年审核约 910 万次提交，拒绝约 209 万；下架 16.7 万个低质应用），并针对 AI 应用执法审核条款 2.5.2（下架 Anything、卡审 Replit/Vibecode 更新），审核周期从 24 小时拉长到数天甚至一个月。
- **含义：生产端通胀，分发端通缩。** 做应用的成本趋零，被看见的成本飙升。能跑出来的是有真实差异化的产品：2025 年 Top 100 应用中 40+ 具备面向用户的 AI 能力，其流水增长为其他头部应用的 4 倍。

### 1.2 离线语音转写赛道：拥挤且价格见底

| 产品 | 定价 | 模式 | 关键限制 |
|---|---|---|---|
| Whisper Notes | $6.99 买断 | 纯离线 | 功能基础 |
| Aiko（Sindre Sorhus） | ~$24 买断 | 纯离线，100 语言 | 不做实时、无说话人分离、体积 1.8GB、要求 iOS 26+ |
| EmberType | $29 买断 | 纯离线听写 | — |
| Just Press Record | $6.99 买断 | 录音+导入 | 不支持 MP3；转写可能走 Apple iCloud |
| VoiceScriber | 订阅 | 全离线导入 M4A/MP3/WAV | **单条上限 90 分钟** |
| Flint | $12 买断 | 离线+说话人标注 | — |
| MacWhisper Pro | ~€59–64 买断 | 离线文件转写（Mac 标杆） | Mac 为主 |
| Superwhisper | $8.49/月 或 $249.99 买断 | 离线+云端混合 | 定价高 |
| Handy / whisper.cpp 前端 | 免费开源 | 离线 | 面向技术用户 |

**判断：**
- 纯离线意味着无服务器成本，品类以一次性买断为主流，定价空间被压到 **$7–$60**。
- "导入音频转写"是系统自带功能（Voice Memos 仅支持应用内录制、仅认 M4A、不标说话人、无 SRT 导出）留下的真实缺口，但已被所有第三方竞品覆盖——**它是品类及格线，不是差异化**。
- 竞品的共同裂缝：**没有一款同时做到「全格式（含 MP3/视频音轨）+ 超长音频（3–4 小时）+ 真离线 + 说话人分离 + 小体积」**。

### 1.3 本地知识库赛道：免费军团统治，不建议独立进入

- **Obsidian**：个人使用完全免费，商用授权自愿付费不强制，本地 Markdown，2000+ 插件。
- **Anytype**：免费开源、本地优先、端到端加密，免费版含同步。
- Logseq 免费开源；Bear $2.99/月。
- 混合检索已被免费实现：Obsidian 插件 VaultSearch（BM25 + 多语言 MiniLM 语义向量 + 模糊匹配，RRF 融合，纯本地 WASM 推理，模型 47MB，开源免费）。
- 平台挤压：macOS Tahoe 的 Spotlight 完成史上最大 AI 改版（AI 排序、跨 App 自然语言搜索、App Intents 开放第三方数据）；Foundation Models framework 向开发者免费提供端侧 3B 模型。
- PKM 品类的死亡规律：**迁移成本即锁定**（笔记数据、双链习惯、插件配置），新产品几乎无法让 Obsidian 用户搬家。

**结论：** 不做"又一个 Obsidian 挑战者"。知识库能力作为语音 app 的演进方向（数据沉淀与留存手段），而非独立产品。

---

## 2. Apple 平台能力分析（iOS 26 / macOS 26）

### 2.1 语音识别：两代 API 的断裂带

| | SFSpeechRecognizer（旧，iOS 10+） | SpeechAnalyzer（新，iOS 26+） |
|---|---|---|
| 时长上限 | **官方文档：1 分钟**（超限任务被停止）；另有 ~1000 次/小时/设备速率限制 | **无上限**，专为长音频设计（讲座/会议/对话） |
| 运行方式 | 设备端可选（`requiresOnDeviceRecognition`） | 全设备端，模型系统管理 |
| 流式实时 | 支持，但长音频不稳定 | 原生流式设计（isFinal 增量结果） |
| 自定义词表 | 支持有限 | **SpeechTranscriber（长音频）不支持**；仅 DictationTranscriber（短句）支持 |
| 语言 | 50+ | 约 22–30 种（含简中、繁中、粤语） |
| 包体积 | 系统模型 | 零（首次使用联网下载语言资源，之后纯离线） |

**SpeechAnalyzer 模块构成：** SpeechTranscriber（长音频转写）、DictationTranscriber（短句听写）、SpeechDetector（语音活动检测 VAD，**不提供说话人分离**）。

**实测性能（第三方基准）：**
- LibriSpeech（5,559 句，M2 Pro）：WER 2.12%（clean）/ 4.56%（noisy），优于 Whisper Small（3.74/7.95），与 Whisper Large v3（~2.1%）持平，比旧 API（9.02/16.25）好 3.5–4 倍。
- 速度：34 分钟视频 45 秒转完，比 MacWhisper 跑 Large V3 Turbo 快约 2.2 倍。
- 真实会议音频（earnings22）：WER 14.0、速度因子 70x——弱于 NVIDIA Parakeet v2（11.7、359x）。
- **注意：以上基准均为英语。中文识别率无任何公开可靠数据，必须自测。**
- 已知弱点：专有名词、口音；早期 Beta 有首字延迟 14 秒以上的报告（需预热/优先级调优）。

### 2.2 端侧 LLM：Foundation Models framework

- iOS 26 起免费开放：约 3B 参数，跑在 Neural Engine，要求 iPhone 15 Pro+ / M1+ Mac。
- Swift 原生（@Generable 结构化输出、工具调用），与 SpeechAnalyzer 可串成**全本地管线**：转写 → 摘要/待办提取/打标签，零网络调用。
- 用途定位：转写后处理（摘要、章节、行动项、入库前的元数据抽取），不追求通用对话能力。

### 2.3 文本 Embedding：NLContextualEmbedding

- iOS 17+ 系统自带，512 维，Transformer 架构，100% 设备端，零包体积。
- 27 种语言，按文字系统分三个模型（拉丁 20 / 西里尔 4 / **CJK 3，中文在列**）。
- 限制：**单次 256 token**（长文必须分块）；模型资源按需下载（<100MB，首次触发）。
- 个人数据规模（数千至数万条）线性扫描余弦相似度即毫秒级，**无需 HNSW 等近似索引**。

### 2.4 平台挤压风险小结

| 能力 | 系统免费替代 | 挤压程度 |
|---|---|---|
| 录音+转写 | Voice Memos（仅应用内录音、iPhone 12+） | 中（导入缺口仍在） |
| 长音频转写 API | SpeechAnalyzer | 高（功能层面同质化） |
| 语义搜索 | Spotlight（Tahoe AI 改版） | 中（限系统数据域） |
| 端侧摘要/标签 | Foundation Models | 高（但人人可用，拉平差距） |
| 说话人分离 | **无** | **缺口** |
| 专业词表（长音频） | **无** | **缺口** |

---

## 3. 端侧模型全景（2026 年最新）

### 3.1 语音识别（ASR）——自研/自备模型选项

系统 API 之外，若要覆盖 iOS 26 以下设备、自定义词表或差异化精度，需自集模型：

| 模型 | 参数/体积 | 语言 | 特点 | 协议 |
|---|---|---|---|---|
| **SenseVoice-Small**（阿里 FunASR） | 234M | 中英日韩粤 | **中文识别领先 Whisper**；非自回归，70ms/10s 音频（比 Whisper-Small 快 5x）；自带标点+情感+音频事件检测；<1GB 内存可跑 | FunASR 模型协议（商用需确认） |
| **FireRedASR**（小红书） | 1.1B / 8.3B | 中文 | 中文 CER 3.18%/3.05%，方言（KeSpeech）3.56–4.48%；中文精度天花板 | 开源 |
| Whisper Large V3 Turbo | 809M | 99+ | 多语言覆盖最广；WhisperKit（Argmax）ANE 优化后 WER 2.2%、实时流式 | MIT |
| Distil-Whisper | 756M | 英语 | 长音频 WER 与 Large v3 差 <1%，快 6.3 倍 | MIT |
| Moonshine | 27M–245M | 英语为主（**2025-09 发布中文 tiny-zh**，对标 Whisper Medium） | 专为边缘流式设计，幻觉率低，最小 27MB | MIT |
| Parakeet TDT 0.6B v3 | 600M | 25 欧洲语言 | RTFx 3332，吞吐之王；FluidAudio Swift SDK 跑 ANE 仅 66MB 内存 | CC-BY-4.0 |
| Qwen3-ASR | 1.7B | 52 | 多语言新锐，号称对标商业 API | Apache 2.0 |

**选型建议（中文场景）：**
- 首选实测 **SenseVoice-Small**：中文强、自带标点、体量小、非自回归天然适合长音频分段并行。
- 中文精度极致需求：FireRedASR-AED 1.1B。
- 老设备兼容层：whisper.cpp / WhisperKit（生态最成熟）或 sherpa-onnx（跨 Android/iOS/HarmonyOS，纯 CPU ONNX）。
- Whisper 家族注意**静音幻觉**（无声段编造文本），长会议音频需配合 VAD 使用。

### 3.2 端侧 LLM（转写后处理：摘要/章节/标签/问答）

| 模型 | 规模 | 4bit 占用 | 上下文 | 备注 |
|---|---|---|---|---|
| **Apple Foundation Models** | ~3B | 系统自带 | — | 免费、零体积、Swift 原生；iPhone 15 Pro+；首选打底 |
| Qwen3 | 0.6B–8B | 1.7B ≈1.1GB | 32K | 中文能力强，原生工具调用 |
| Gemma 3 / 4 | 270M–27B | E2B <1GB | 128K | 小尺寸效率极高，QAT 官方量化 |
| Phi-4-mini | 3.8B | ~3GB | 128K | MIT 协议，工具调用强 |
| SmolLM3 | 3B | ~2GB | 128K | 11.2T tokens，双模式推理 |
| Llama 3.2 | 1B/3B | 0.7–2GB | 128K | 生态最广 |

**建议：** iOS 26+ 直接用 Foundation Models（零体积零成本）；需要覆盖老系统或更强中文时叠加 Qwen3-1.7B（GGUF + llama.cpp/Metal）。参考：iPhone 17 Pro（12GB）可流畅跑 4bit 7B 模型（约 6GB），2B 级模型仅需 2.6GB。

### 3.3 Embedding 模型（知识库检索）

#### 文本 Embedding 对比（按端侧适配度排序）

| 模型 | 参数 | 维度 | 上下文 | 中文表现 | 端侧适配 |
|---|---|---|---|---|---|
| **NLContextualEmbedding**（系统自带） | — | 512 | 256 token/次 | ✅ CJK 模型（无公开分数，需自测） | 零体积，iOS 17+，首选打底 |
| Granite Embedding R2 multilingual（IBM） | 97M（28M 活跃参数） | 384–768 | 512 | 多语言 | 官方明确定位"边缘部署、低延迟生产负载" |
| **EmbeddingGemma**（Google，2025） | 300M | 768（MRL 可截至 128） | 2K | 多语言 MTEB ~61 | **官方定位端侧**：手机/笔记本可跑，QAT 量化友好；MTEB Eng v2 ~69.7 |
| **gte-multilingual-base**（阿里） | 305M | 768 | 8K | **C-MTEB 62.94，超过体积近两倍的 BGE-M3（60.34）和 mE5-large（58.08）** | 中文质量/体积比最优 |
| KaLM-embedding-mini-instruct-V2 | 494M | 896 | 32K | **C-MTEB 68.15，中文最强小模型** | 中文质量优先时备选 |
| multilingual-E5 small/base/large | 118M/278M/560M | 384/768/1024 | 512 | 100 语言（large 中文 58.08） | MIT；有现成 Core ML 蒸馏版 |
| **Qwen3-Embedding-0.6B** | 0.6B | 1024（MRL 可截 512） | 32K | 100+ 语言 | 长上下文 + MRL 截断灵活（实测 512d 截断质量不降反优） |
| **BGE-M3** | 568M | 1024 | 8K | 中文 dense 60.34 | MIT；**单模型同出稠密+稀疏+多向量（ColBERT 式），天然契合混合检索** |

**关键数据与判断：**

- **中文排序（C-MTEB，2025-06 榜单）：** KaLM-mini-V2（68.15）> gte-Qwen2-1.5B（67.12）> **gte-multilingual-base（62.94，仅 305M）** > jina-v3（61.82）> BGE-M3 dense（60.34）> mE5-large（58.08）。小模型中文逆袭明显。
- **EmbeddingGemma 是端侧 embedding 的标志性发布**（Google，2025-09）：300M 参数专为"低延迟端侧应用"训练，768 维 MRL 可压到 128 维省存储，是 NLContextualEmbedding 之外最省心的自备选项。
- **MRL（套娃表示学习）已成端侧标配能力**：EmbeddingGemma、Qwen3、Jina v5、Nomic v2 均支持按需截断维度；第三方实测 Qwen3 截到 512d 质量不降（MRR 0.800 vs 全维 0.783），向量存储省 8 倍。
- **上下文长度差异决定分块策略**：NLContextualEmbedding 仅 256 token（必须分块），BGE-M3 8K、Qwen3/KaLM 32K（一篇长转写稿可整块编码）。

**选型建议（分层递进）：**

1. **零体积起步：** NLContextualEmbedding——上线成本为零，先用它验证检索体验；
2. **中文质量升级：** gte-multilingual-base（305M，中文 C-MTEB 超 BGE-M3）或 EmbeddingGemma（300M，端侧优化+MRL）；
3. **中文极致：** KaLM-embedding-mini-instruct-V2（494M，中文第一梯队）；
4. **混合检索一体化：** BGE-M3——稠密向量之外同时产出稀疏词权重，可与 FTS5 互为冗余/替代，一个模型撑起"标量+向量"两条腿。

#### 多模态 Embedding（图文）

| 模型 | 参数 | 中文图文 | 端侧适配 |
|---|---|---|---|
| **MobileCLIP**（Apple 开源） | S0 最小 | 一般 | **专为 iPhone 设计**（FastViT 混合架构）；官方点名"隐私保护端侧视觉搜索"；有开源相册语义搜索 demo（CLIP-Finder） |
| CN-CLIP | 多规格 | ✅ 优化 | 中文图文场景备选 |
| Qwen3-VL-Embedding-2B（2025） | 2B | ✅ 强 | 跨模态检索开源第一（第三方实测 0.945 超闭源 API），支持文本/图像/视频；但 2B 手机端吃力，适合 Mac 端 |
| SigLIP 2 | 偏大 | 多语言强 | 移动端吃力 |
| ImageBind（Meta） | 大 | — | 六模态（图文音+深度/热力/IMU），研究原型向，移动端部署重 |

**架构红利：** 语音入口经转写后归一为文本，**无需音频 embedding**。实际多模态需求 = 文本（转写稿/笔记）+ 图像（截图/拍照）两类：文本用 NLContextualEmbedding 起步、按中文实测结果升级；图像用 MobileCLIP-S0 起步，中文图文需求强再对比 CN-CLIP。

### 3.4 说话人分离（Diarization）——系统缺口，自研方向

系统只提供 VAD（SpeechDetector），**"谁在说"必须自建**。可行路径已被验证：

- **经典管线（离线批处理）：** pyannote segmentation 3.0（PyanNet，~1.49M 参数/5.7MB，10s 滑窗，支持最多 3 人重叠）+ WeSpeaker 声纹 embedding + 聚类。已有 Core ML / MLX 的 Swift 实现（Apple Silicon 原生）。
- **流式近实时：** NVIDIA **Sortformer**（端到端，最多 4 人，免聚类），Core ML 流式会话：560ms lookahead，M 系列 ANE 实测每 500ms 推送中位延迟 12.4ms。
- **工程要点：** pyannote 原生按 10s 分块设计（后处理导向），转 Core ML 需处理 PyTorch→CoreML 不支持算子（如 vmap）；声纹 embedding 在 <3s 语音上精度下降；单通道无特权音频（区别于 Zoom 有内部元数据）是真难题。
- **注意许可：** pyannote 模型权重在 HuggingFace 有门控协议，商用前确认条款。

### 3.5 端侧推理框架

| 框架 | 定位 |
|---|---|
| Core ML | Apple 首选，ANE/GPU/CPU 自动调度；WhisperKit、FluidAudio 均基于此 |
| MLX | Apple Silicon 原生，研究/原型迭代快 |
| llama.cpp（GGUF/Metal） | 端侧 LLM 事实标准 |
| sherpa-onnx | 跨平台 ASR/TTS 部署（Android/iOS/HarmonyOS/RISC-V），纯 CPU |
| sqlite-vec / USearch | 向量索引（个人规模线性扫描已足够） |
| SQLite FTS5 | BM25 全文检索（标量通道） |

---

## 4. 产品定位与差异化策略

### 4.1 推荐定位

> **"手机上把任意格式、任意时长的录音离线转成带说话人标注、可检索的文字稿"**
> 一次性买断，定价锚 $12–$25（对标 Flint $12 / Aiko $24）。

### 4.2 差异化三支柱（系统与竞品均不做）

1. **说话人分离**：会议/采访/庭审刚需，全员竞品缺位，系统 API 不提供。
2. **超长音频工程可靠性**：3–4 小时连续音频分块流式处理——不爆内存、锁屏后台续转、中断断点续转、热降频控制。（竞品 VoiceScriber 卡 90 分钟；云端服务卡 2 小时。）
3. **自定义词表/专业术语**：SpeechTranscriber 长音频模式不支持 contextualStrings；医疗/法律/行业术语是付费意愿最强的场景。

### 4.3 演进路线（两步走）

- **第一步：转写工具做透。** 导入（全格式/分享表单/视频音轨）→ 转写 → 分离 → 编辑导出（SRT/Markdown/Docx）。先不碰录音、笔记、摘要扩张。
- **第二步：顺势长出知识库。** 转写稿自动入库 → FTS5+向量混合检索（留存手段，非卖点）→ Foundation Models 做摘要/标签。每一次转写都在为用户的私人语料库增值，这是从"工具"到"系统"、从"买断即结束"到"舍不得删"的关键一跃。

### 4.4 目标客户与付费逻辑

- 隐私刚需人群：记者（线人保护）、律师（委托人保密）、医生（HIPAA 类合规：数据不出设备则无需 BAA）、研究者（未发表成果）。
- 买断制契合离线成本结构（无服务器）；但天花板 = 下载量 × 客单价，无复购——需靠口碑传播与场景纵深（垂直模板、Pro 功能包）拓展收入。

---

## 5. 推荐技术架构

```
┌─────────────────────────────────────────────────┐
│ 导入层：文件 App / 分享表单 / 视频音轨提取 / iCloud │
├─────────────────────────────────────────────────┤
│ 音频管线（C++/Swift）：解码 → 重采样 → 分块流式      │
│  ├─ VAD：SpeechDetector / Silero                  │
│  ├─ ASR：SpeechAnalyzer（iOS26+）                  │
│  │        └ 回退：SenseVoice-Small / WhisperKit    │
│  └─ 分离：pyannote+WeSpeaker / Sortformer (CoreML) │
├─────────────────────────────────────────────────┤
│ 后处理：标点/段落/时间戳 → Foundation Models 摘要标签 │
├─────────────────────────────────────────────────┤
│ 存储与检索（SQLite 单文件）：                        │
│  ├─ FTS5（BM25 标量通道）                          │
│  ├─ sqlite-vec + NLContextualEmbedding（向量通道）  │
│  └─ RRF 融合排序                                   │
├─────────────────────────────────────────────────┤
│ 导出：SRT / VTT / Markdown / Docx / 分享            │
└─────────────────────────────────────────────────┘
```

---

## 6. 风险清单

| 风险 | 等级 | 应对 |
|---|---|---|
| Apple 将说话人分离/导入转写并入系统 | 中高 | 以工程深度（超长音频、垂直词表）构筑时间差 |
| 中文识别/embedding 质量未知 | 高 | 第一步就建中文实测集（会议/采访真实录音） |
| 竞品跟进分离功能 | 中 | 拼工程质量与速度；保持词表/垂直场景纵深 |
| 买断制收入天花板 | 中 | 垂直模板/Pro 功能包；Mac 版单独定价 |
| pyannote 等模型商用许可 | 中 | 商用前逐一确认权重协议；备选自训分离模型 |
| 首次语言资源联网下载 vs "全离线"宣传 | 低 | 文案措辞与首次启动引导明确说明 |
| App Store 审核（2.5.2 等条款） | 低 | 纯本地推理无远程代码执行，天然合规 |

## 7. 行动清单

1. **实测（1 周）**：收集 5–10 段真实中文会议/采访录音，横向测 SpeechAnalyzer / SenseVoice / WhisperKit 的 CER、速度、发热；测 NLContextualEmbedding 中文召回。
2. **原型（2–3 周）**：导入 + 长音频分块转写 + 进度/断点续转，验证 3 小时音频在 iPhone 上的稳定性。
3. **分离验证（2 周）**：跑通 pyannote Core ML 管线，评估双人/多人对话的标注质量。
4. **付费验证**：触达 10–20 名目标用户（记者/律师/医生社群），用 Demo 验证买断意愿与价格锚点。
5. 通过后再投入完整产品与知识库演进。

---

## 附：主要信息来源

- App Store 数据：Appfigures、Sensor Tower（via The Information）、Apple 官方透明度报告（2026）
- 竞品定价：各产品官网及 App Store 页面（2026-07/08 抓取）
- SpeechAnalyzer：Apple Developer 官方文档、WWDC25 session、MacStories 实测（2026-07）、Inscribe/Lyonesse LibriSpeech 基准（2026-07）、Argmax earnings22 基准
- ASR 模型：Gladia/Resonant/builderai 2026 年模型横评、ruoqijin ASR 深度报告（2026-04）、MacParakeet 工程博客（2026-02）
- 端侧 LLM：digitalapplied 端侧小模型指南（2026-06）、octomil 端侧推理指南（2026-02）、v-chandra On-Device LLMs State of the Union（2026-01）
- 说话人分离：inference.plus CoreML 实时分离实践（2025-08）、Soniqo Sortformer 文档、ivan.digital MLX 实现（2026-02）
- Embedding：Apple 官方 NLContextualEmbedding 文档、Intel 多模态 embedding 指南、CLIP-Finder（GitHub）

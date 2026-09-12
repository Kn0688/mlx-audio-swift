# MLXSTTDemo 集成 Embedding 性能测试 — 设计

日期:2026-09-03
状态:已获用户批准(方案 A)

## 目标

在 MLXSTTDemo(iOS 真机)中集成 Qwen3-Embedding-0.6B 的编码能力,导入外部文本文件,
测量端侧 embedding 编码性能(延迟/吞吐/内存),为后续"对音频转写结果做语义搜索"做技术验证。

本轮只做编码性能测试,不做搜索 UI、不做向量持久化。

## 背景与依据

- 已有验证工程:`/Users/feiguodong1/Documents/github/deep-dive-embedding/embedding-mac-test`
  (Swift/MLX),结论文档 `embedding-eval/RESULTS.md`、`OPTIMIZATION.md`。
- 推荐配置(已在 macOS 实测):`mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ`(333MB,
  常驻内存 ~320MB),句子边界分块 512 token + 句级重叠,batch 8,1024 维 L2 归一化向量。
- 主仓库已解析 mlx-swift-lm 3.31.4,自带 `MLXEmbedders` 产品;mlx-swift 0.31.4,
  与验证工程环境一致。无需改主仓库 Package.swift。

## 方案

方案 A(已选):改动全部在 `Examples/MLXSTTDemo/` 内。

### 依赖

- `project.yml` 的 target dependencies 增加
  `.product(name: "MLXEmbedders", package: "mlx-swift-lm")`,然后跑 `generate.sh`。

### 新增文件

- `MLXSTTDemo/EmbeddingBench.swift`:
  - 模型下载/加载:复用 Transcriber 的 HubClient + hf-mirror 模式;进度用缓存目录大小
    轮询估算(与现有模型一致),approxDownloadBytes ≈ 350MB。
  - 分块:移植 embedding-eval `main.swift` 的 `sentenceChunks`(中文句读符分句,
    整句装箱,句级重叠,超长硬切兜底),512 token 上限。
  - 编码:移植 `embedBatch`(长度排序装箱 + 右 padding + attention mask,batch 8),
    走 `EmbedderModelContainer.perform { context in ... }`,返回前 `eval`。
  - 度量写入 AppLogger(不刷 UI):
    - 模型下载/加载耗时、预热(2 次 dummy 编码)
    - 逐 batch 耗时、总耗时、chunks/s、tokens/s
    - 首 batch(冷启动)vs 稳态对比
    - 峰值内存(phys_footprint)、MLX cacheMemory
  - 编码产出向量用完即释放,不全量驻留(流式:分块→编码→丢弃文本,只累计统计)。

### UI(ContentView.swift 增补)

- 新 section"Embedding 测试":
  - "导入文本"按钮(.txt file picker,复用 MediaImport 的模式)
  - batch size / chunk tokens 的 Stepper(默认 8 / 512)
  - "开始测试"按钮 + 进度条
- embedding 模型独立常驻槽;"释放模型内存"按钮一并卸载。

### 模型

- repo:`mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ`(经 hf-mirror)。
- 加载后预热 2 次 dummy 编码(首次推理 ~1s Metal JIT,不计入稳态数据)。

## 边界与不做项

- 不做搜索/查询 UI,不做向量落盘,不做跨文件索引。
- 不改主仓库任何 target;不动 Package.swift。
- 文本文件大小不设限(流式分块,内存恒定)。
- 错误处理:模型下载失败、文件读取失败、编码异常 → 日志 + UI alert,不 crash。

## 验证

- XcodeGen 重新生成后真机编译通过。
- 真机导入一个中大文本(几十 KB ~ 几 MB)跑通,日志输出完整度量。
- 与 embedding-mac-test 的 macOS 数据做量级对比(真机应慢于 M 系 Mac,记录差异)。

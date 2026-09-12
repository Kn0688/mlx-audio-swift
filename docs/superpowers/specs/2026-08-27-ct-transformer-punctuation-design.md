# CT-Transformer 标点恢复 — 设计文档

日期:2026-08-27
状态:已确认(用户批准)

## 目标

为 mlx-audio-swift 新增中文/英文标点恢复(punctuation restoration)能力,
与 sherpa-onnx 的 ct-transformer 标点模型(SenseTranscription iOS 工程所用)
输出逐字对齐。

参考实现:SenseTranscription 使用 sherpa-onnx 离线标点模型
(`model.int8.onnx` 75.5MB + `tokens.json` 272727 词表),
即 FunASR `punc_ct-transformer_zh-cn-common-vocab272727`。

## 模型架构(来自 config.yaml)

- 类型:CTTransformer,encoder = SANMEncoder
- embed_unit/att_unit = 256,attention_heads = 8,linear_units = 1024
- num_blocks = 4,kernel_size = 11(FSMN memory block 深度卷积)
- input_layer = pe(SinusoidalPositionEncoder),normalize_before = true
- punc_list = `<unk> _ ， 。？ 、`(6 类),head = Linear 256→6
- tokenizer = CharTokenizer,unk = `<unk>`,词表 272727
- 参数量 ~72M,其中 embedding 279MB(fp32)是体积大头

## 模块划分

新增 `Sources/MLXAudioPunct`(依赖 MLXAudioCore),目录:

- `Models/CTTransformerPunct/CTTransformerPunctModel.swift` — 模型 + 推理
- `Models/CTTransformerPunct/CTTransformerPunctConfig.swift` — Codable 配置
- `Models/CTTransformerPunct/SANMEncoder.swift` — SANM block(MHSA + FSMN + FFN)
- `Models/CTTransformerPunct/PuncTokenizer.swift` — 词表贪心最长匹配

公共 API:

```swift
let model = try await CTTransformerPunctModel.fromPretrained("Kn90688/mlx-punc-ct-transformer-int8")
let out = model.addPunctuation(text)
```

`config.json` 由转换工具从 `config.yaml` 生成,`model_type: "ct-transformer-punct"`。
支持 `fromModelDirectory`(本地目录含 config.json)。

## 分词与推理(对齐 sherpa-onnx)

- CharTokenizer:对输入文本做词表贪心最长匹配;OOV 字符/词 → `<unk>`。
- 分段/组 chunk 逻辑逐行对齐 sherpa-onnx `ct-punct-impl` C++ 实现
  (实现时拉取 sherpa-onnx 源码对照),包括分句、最大段长、标点后处理,
  保证输出与 SenseTranscription 中的 onnx 版一致。
- 推理为同步前向(token 级分类),一次性整段前向,无自回归。

## 权重转换与量化

`tools/punct-export`(独立 SPM 包,结构照 `tools/sensevoice-export`):

- `scripts/dump_weights.py`(隔离 venv):
  torch 读 HF 镜像 `lucasjin/punc_ct-transformer_zh-cn-common-vocab272727-pytorch`
  的 `model.pt` → 导出 safetensors(fp32)+ config.json;键名按 MLX 侧命名重映射。
- `quantize`:int8 weight-only 量化,Linear 与 embedding 均量化
  (embedding 按行 scales,lookup 时反量化)——否则到不了 sherpa-onnx ~75MB 的体积。
- `bench`:样例文本标点恢复 + 计时。

## 测试

`Tests/MLXAudioPunctTests.swift`(Swift Testing):

- tokenizer 单测(离线):中文整句、中英混合、OOV、空串。
- 合成小权重的模型前向单测(离线):shape 与输出合法性。
- 对齐测试(网络,默认 skip、手动跑):一组中文/中英混合样例,
  断言 MLX 输出与 sherpa-onnx onnx 版期望文本逐字一致。
- int8 vs fp32:输出一致或仅个别标点差异。

## Demo 集成

MLXSTTDemo 增加标点恢复开关,对识别结果统一过一道 `addPunctuation`;
int8 模型从 HF 下载(与现有模型下载链路一致,走 hf-mirror)。

## 模型发布

转换验证后上传:

- `Kn90688/mlx-punc-ct-transformer`(fp32 基线)
- `Kn90688/mlx-punc-ct-transformer-int8`(默认使用)

## 验收标准

1. 同一批中文/中英混合样例,MLX 输出与 sherpa-onnx 版逐字一致。
2. int8 体积 ~75MB 量级,输出与 fp32 一致或仅个别标点差异。
3. 单测离线可跑、快速;对齐测试可手动触发。
4. iOS 工程(demo)构建通过,真机可用。

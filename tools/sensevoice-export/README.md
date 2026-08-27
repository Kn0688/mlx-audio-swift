# sensevoice-export

SenseVoice 的权重转换 / 基准工具包。独立 SPM 包，依赖父目录的
mlx-audio-swift。

需要 swift.org 6.2 工具链(本地 Xcode 16.4 的 6.1 会因
swift-configuration 的 `Data.bytes` 编译失败):

```bash
export TOOLCHAINS=org.swift.624202602241a   # swift-6.2.4-RELEASE
swift build
# swift build 不编 Metal shader,从已构建的包里拷一份:
cp ../firered-export/.build/arm64-apple-macosx/debug/mlx.metallib .build/debug/
```

## 工具

- **quantize** — 全部 Linear 的 weight-only 量化(默认 int8 g64),
  写出 model.safetensors + config.json(带 `quantization` 对象)+
  am.mvn + SentencePiece tokenizer,可直接被 `SenseVoiceModel.fromDirectory`
  / `STT.loadModel` 加载:
  ```bash
  .build/debug/quantize out-int8 8 64 [model_dir_or_repo]
  ```
- **fp16cast** — 所有 fp32 参数转 fp16,不写 `quantization` 对象
  (SenseVoiceModel 的 forward 跟随权重 dtype):
  ```bash
  .build/debug/fp16cast out-fp16 [model_dir_or_repo]
  ```
- **bench** — 加载模型跑一次热身 + N 次计时转写,打印每轮耗时/RTF
  和最终文本。`[dtype]` 传 `fp16` 可在运行时把 fp32 checkpoint
  转成 fp16(不必先产出 fp16 工件):
  ```bash
  .build/debug/bench <model_dir_or_repo> <audio> [runs=3] [language] [dtype]
  ```
- **gemmbench** — Linear vs QuantizedLinear / fp16 在 SenseVoice 的 GEMM
  形状(512x512、512x2048)和 4096 方阵、M ∈ {1, 512, 10000, 60000} 下的
  微基准,用来解释量化/半精度为什么没有(或有)收益。

## 量化/半精度实测结论(详见 OPTIMIZATION_NOTES.md)

- Mac(M3 Pro):fp32 GEMM 已打满 ~5 TFLOPS,int8/fp16 均无速度收益
  (encoder 整段前向是计算受限;int8 是 weight-only,kernel 内反量化
  回 fp32 计算;M 系 Pro GPU 的 fp16 无 2 倍 ALU 速率)。
- iPhone(A19,g18p):VAD 切 ≤20s 小段后 GEMM 偏小、偏访存受限,
  int8 每段比 fp32 快 20~30%,且发热最低;fp16 依然无收益。
- 效果:3h48m 中文长音频,int8 与 fp32 相似度 99.8%,差异全是
  单字级,无丢段。真机部署选 int8。

# punct-export

CT-Transformer 标点恢复模型的独立工具包:FunASR PyTorch checkpoint ->
MLX safetensors 的权重导出、int8 量化、基准 bench,以及与 sherpa-onnx
fp32 ONNX 基准的逐条对齐。独立 SPM 包,通过 path 依赖主包
`mlx-audio-swift` 的 `MLXAudioPunct` / `MLXAudioCore`。

## 环境准备

```bash
# Python venv(清华镜像加速)
python3 -m venv .venv
.venv/bin/pip install -r scripts/requirements.txt \
    -i https://pypi.tuna.tsinghua.edu.cn/simple

# 调试脚本 debug_segments.py 直接跑 onnxruntime,需要额外依赖
#(未写入 requirements.txt,只有调试时才需要):
.venv/bin/pip install onnx onnxruntime \
    -i https://pypi.tuna.tsinghua.edu.cn/simple

# 下载 sherpa-onnx fp32 onnx 模型 + FunASR pytorch 源模型到 src/
scripts/download_src.sh
```

## 构建

tools 包需要 swift.org 6.2.4 toolchain(主包用 Xcode 自带 6.1):

```bash
export TOOLCHAINS=org.swift.624202602241a   # swift-6.2.4-RELEASE
swift build
```

swift build 不编译 Metal shader,运行时会报
`Failed to load the default metallib`。从兄弟工具或主包的 xcodebuild
产物里拷一份现成的:

```bash
cp ../sensevoice-export/.build/debug/mlx.metallib .build/debug/
# 或:在主包根目录 xcodebuild build-for-testing 之后,
# 从其构建产物目录拷贝同名文件。
```

## Python 脚本(scripts/)

- **download_src.sh** — 下载 FunASR 原始 checkpoint(`model.pt` /
  `config.yaml` / `tokens.json` / 官方示例)和 sherpa-onnx fp32 onnx
  (对齐基准)到 `src/pytorch` / `src/onnx`,走 hf-mirror。
- **dump_weights.py** — FunASR checkpoint -> MLX safetensors(fp32,
  278MB)。处理 checkpoint 与 FunASR 模块命名的差异
  (`decoder.*` -> `punc_linear.*`,`encoders0` 并入 `encoders` 顺移);
  fsmn_block 的转置留给加载端 `sanitize()`(与 SenseVoice 同一约定):
  ```bash
  .venv/bin/python scripts/dump_weights.py src/pytorch out/fp32
  ```
- **gen_expected.py** — 用 sherpa-onnx 的 fp32 onnx 模型对 7 条样例
  (bench 内置样例 + 官方 punc_example.txt)生成对齐基准
  `out/expected.json`:
  ```bash
  .venv/bin/python scripts/gen_expected.py src/onnx out/expected.json
  ```
- **debug_segments.py** — 调试辅助:逐段复现 sherpa-onnx
  `AddPunctuation` 的分段逻辑,直接跑 onnxruntime,打印每段的
  start/end/len/dot_index 与 argmax 序列,用于排查分段不一致:
  ```bash
  .venv/bin/python scripts/debug_segments.py src/onnx "文本..."
  ```

## 可执行(Sources/)

- **bench** — 加载模型跑 `addPunctuation`,打印结果与耗时;给了
  expected.json 时逐条对比 sherpa-onnx 输出:
  ```bash
  .build/debug/bench out/fp32 out/expected.json   # fp32 期望 7/7 ALL MATCH
  .build/debug/bench out/fp32                     # 只对内置样例跑推理 + 计时
  ```
- **quantize** — 全部符合条件的 Linear + token Embedding 做 MLX
  weight-only 量化(默认 int8 g64),写出 model.safetensors +
  config.json(带 `quantization` 对象)+ tokens.json,可直接被
  `CTTransformerPunctModel.fromDirectory` 加载。LayerNorm 和 FSMN
  conv 保持全精度:
  ```bash
  .build/debug/quantize out/int8 8 64 out/fp32
  .build/debug/bench out/int8 out/expected.json   # int8 当前 6/7(见下)
  ```

## 对齐结果(sherpa-onnx fp32 基准,7 条样例)

- fp32:7/7 ALL MATCH
- int8:6/7,已知 1 条差异——"防灾减灾"样例中一处逗号被预测为句号
  (量化误差,可接受)。真机部署默认推荐 int8(78MB)。

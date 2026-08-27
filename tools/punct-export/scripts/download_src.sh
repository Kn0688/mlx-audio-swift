#!/bin/bash
# 下载 FunASR 原始 checkpoint 和 sherpa-onnx fp32 onnx(对齐基准)到 tools/punct-export/src/
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p src/pytorch src/onnx
export HF_ENDPOINT=https://hf-mirror.com
BASE_PYTORCH="https://hf-mirror.com/lucasjin/punc_ct-transformer_zh-cn-common-vocab272727-pytorch/resolve/main"
BASE_ONNX="https://hf-mirror.com/csukuangfj/sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12/resolve/main"
for f in model.pt config.yaml tokens.json example/punc_example.txt; do
  [ -f "src/pytorch/$f" ] || curl -L --create-dirs -o "src/pytorch/$f" "$BASE_PYTORCH/$f"
done
for f in model.onnx tokens.json; do
  [ -f "src/onnx/$f" ] || curl -L -o "src/onnx/$f" "$BASE_ONNX/$f"
done
echo done

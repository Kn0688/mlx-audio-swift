#!/usr/bin/env python3
"""用 sherpa-onnx 的 fp32 onnx 模型生成对齐基准 expected.json。

usage: gen_expected.py <onnx_model_dir> <out.json>
onnx_model_dir 含 model.onnx + tokens.json(scripts/download_src.sh 已下载)。
样例文本 = bench/main.swift 内置样例 + src/pytorch/example/punc_example.txt。
"""
import json
import sys
from pathlib import Path

import sherpa_onnx

SAMPLES = [
    "今天我们来讲一下transformer的原理首先它是谷歌提出来的",
    "大家好欢迎收看今天的节目",
    "its a beautiful day outside and i think we should go for a walk in the park",
    "今天的meeting我们discuss一下project的timeline大家有什么问题吗",
]


def main() -> None:
    model_dir, out_path = sys.argv[1], sys.argv[2]
    punct = sherpa_onnx.OfflinePunctuation(
        sherpa_onnx.OfflinePunctuationConfig(
            model=sherpa_onnx.OfflinePunctuationModelConfig(
                ct_transformer=str(Path(model_dir) / "model.onnx"),
                num_threads=2,
            )
        )
    )
    texts = list(SAMPLES)
    example = Path(model_dir).parent / "pytorch" / "example" / "punc_example.txt"
    if example.exists():
        for line in example.read_text().splitlines():
            line = line.strip()
            if line:
                texts.append(line)

    result = {}
    for t in texts:
        result[t] = punct.add_punctuation(t)
        print(f"{t}\n  -> {result[t]}")
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"wrote {out_path} ({len(result)} samples)")


if __name__ == "__main__":
    main()

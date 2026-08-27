# CT-Transformer Punctuation

Punctuation restoration for raw ASR text, ported from FunASR
`punc_ct-transformer_zh-cn-common-vocab272727`. The model is a SANM
(self-attention with FSMN memory block) encoder: 4 blocks, 256 hidden dim,
8 attention heads, FSMN kernel size 11, over a 272,727-token vocabulary,
predicting 6 punctuation classes (`<unk> _ ， 。？ 、`).

The implementation is aligned line-by-line with the sherpa-onnx
`OfflinePunctuationCtTransformerImpl` (tokenizer, 20-token segmentation with
dot-index look-back, max-len 200 comma→dot fallback), so outputs match
sherpa-onnx on the same input.

## Supported Models

- [`Kn90688/mlx-punc-ct-transformer-int8`](https://huggingface.co/Kn90688/mlx-punc-ct-transformer-int8) — int8 (weight-only, group 64), 78 MB — recommended default

The fp32 baseline (278 MB) is not published; regenerate it locally with
`tools/punct-export` (`dump_weights.py`) if needed.

## Swift Example

```swift
import MLXAudioPunct

let model = try await CTTransformerPunctModel.fromPretrained(
    "Kn90688/mlx-punc-ct-transformer-int8")
let punctuated = model.addPunctuation("今天我们来讲一下transformer的原理首先它是谷歌提出来的")
print(punctuated)
// 今天我们来讲一下transformer的原理，首先它是谷歌提出来的。
```

If the tokenizer (`tokens.json`) is missing, `addPunctuation` returns the
input unchanged (graceful degradation).

## Conversion & Quantization

Weights are converted from the FunASR PyTorch checkpoint with the standalone
toolkit under `tools/punct-export` (dump fp32 safetensors, quantize to int8,
and bench against the sherpa-onnx baseline). See
[tools/punct-export/README.md](../../../../tools/punct-export/README.md).

## Alignment with sherpa-onnx

Verified against the sherpa-onnx fp32 ONNX baseline
(`tools/punct-export/out/expected.json`, 7 sample texts):

- fp32: 7/7 ALL MATCH
- int8: 6/7 — one known difference (the "防灾减灾" sample predicts a period
  where fp32 predicts a comma)

## Notes

- Positional encoding: the ONNX export uses FunASR's *export variant*
  sinusoidal PE (1-based positions, sin/cos half-half concat, timescale
  denominator `d/2 - 1`), which differs from the standard PE in FunASR's
  PyTorch training code. This implementation follows the ONNX export;
  `PuncSinusoidalPositionEncoder` documents the formula.
- Segmentation runs on 20-token windows with a trailing-dot look-back, and a
  comma is promoted to a period when a segment reaches 200 tokens without a
  sentence-ending punctuation — all matching the sherpa-onnx C++ logic.

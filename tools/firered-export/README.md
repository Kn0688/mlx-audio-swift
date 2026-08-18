# FireRedASR2 model export / quantization / benchmark tools

Three small executables for producing deployable FireRedASR2-AED weights from
`mlx-community/FireRedASR2-AED-mlx` (1.1B parameters, fp32, ~4.6 GB) and
benchmarking them end to end.

- **convert** — re-save the checkpoint with all float tensors cast to
  bfloat16 (or float16). Lossless "pre-cast": ~4.6 GB -> ~2.3 GB.
- **quantize** — MLX weight-only quantization of all `Linear` layers
  (`Embedding`, `Conv1d`/`Conv2d` and `LayerNorm` are excluded), writing
  `model.safetensors` plus a `config.json` with the `quantization` key that
  `FireRedASR2Model.fromDirectory` understands. The pointwise 1x1
  convolutions in the Conformer convolution module are implemented as
  `Linear` precisely so they are covered here; the depthwise conv stays in
  full precision.
- **bench** — load a model once (local directory or HF repo id), transcribe a
  directory of wavs, write per-file JSONL (`file`, `seconds`,
  `audio_seconds`, `rtf`, `text`). Use it for the fp32 baseline and for
  comparing quantized-vs-fp32 transcripts.

## Build

Requires a Swift 6.2 toolchain (the parent package declares
swift-tools-version 6.2). Xcode 16.x ships Swift 6.0; install a swift.org
toolchain via [swiftly](https://www.swift.org/install/macos/):

```bash
swiftly install 6.2.4
cd tools/firered-export
swift build -c release
```

Or select the toolchain explicitly:

```bash
TOOLCHAINS=org.swift.624202602241a swift build -c release
```

`swift build` does not compile the Metal shaders (swift.org toolchains lack
the Metal toolchain), so the binary fails at runtime with `Failed to load the
default metallib`. Compile `mlx.metallib` once and place it next to the
binary:

```bash
GEN=.build/checkouts/mlx-swift/Source/Cmlx/mlx-generated/metal
FLAGS="-x metal -Wall -Wextra -fno-fast-math -Wno-c++17-extensions -Wno-c++20-extensions"
mkdir -p .build/metal
for f in arg_reduce conv gemv layer_norm random rms_norm rope scaled_dot_product_attention; do
  xcrun -sdk macosx metal $FLAGS -c $GEN/$f.metal -I$GEN -o .build/metal/$f.air
done
xcrun -sdk macosx metal $FLAGS -c $GEN/steel/attn/kernels/steel_attention.metal -I$GEN -o .build/metal/steel_attention.air
xcrun -sdk macosx metallib .build/metal/*.air -o .build/release/mlx.metallib
```

(Building with `xcodebuild` instead also works when its Swift is new enough,
because Xcode compiles the `.metal` sources itself.)

## Usage

```bash
# 1. bf16 repack (input: the fp32 model directory downloaded from mlx-community)
.build/release/convert /path/to/fp32-model-dir out-bf16 [bfloat16|float16]

# 2. weight-only quantization (writes a ready-to-load directory with
#    patched config.json plus cmvn.json / dict.txt). Defaults mirror the
#    sherpa-onnx deployment recipe: encoder int8 + decoder int4.
#    Usage: quantize <out_dir> [encoder_bits=8] [decoder_bits=4] [group=64] [model]
.build/release/quantize out-8e4d 8 4 64 [model_dir_or_repo]

#    uniform int8 everywhere:
.build/release/quantize out-int8 8 8 64 [model_dir_or_repo]

# 3. benchmark a directory of 16 kHz wavs
.build/release/bench out-int8 /path/to/wavs [out.jsonl]
```

All three tools accept a local model directory, e.g. a manually downloaded
snapshot at
`~/.cache/huggingface/hub/mlx-audio/mlx-community_FireRedASR2-AED-mlx/`;
`quantize` and `bench` also accept a HuggingFace repo id
(`mlx-community/FireRedASR2-AED-mlx`).

Quantized output directories can be loaded through
`FireRedASR2Model.fromDirectory(url)` directly, or through
`STT.loadModel(modelRepo:)` by placing (or hard-linking) the files into the
hub cache as `~/.cache/huggingface/hub/mlx-audio/<org>_<name>/` and passing
`<org>/<name>` (the name must contain "firered" for type inference).

## Benchmark results

fp32 model (`mlx-community/FireRedASR2-AED-mlx`), Apple Silicon, 5 wavs /
64.9 s of 16 kHz audio:

| | RTF | notes |
|---|---|---|
| before 2026-08 optimizations | 0.571 | |
| after | 0.222 | 2.6x; transcripts token-identical |

The optimizations are runtime-only (positional encoding vectorization,
beam-order-aware KV cache gather skip, cross-KV projection at batch 1,
fused logSoftmax, cached mel filterbank/window) — already-exported
checkpoints (bf16, int8, 8e4d) benefit without re-exporting.

## Mixed-precision quantization (encoder int8 + decoder int4)

`FireRedASR2Model.fromDirectory` decodes the standard MLX per-layer
quantization schema from `config.json`. Keys other than
`group_size`/`bits`/`mode` are matched against exact layer paths, e.g.:

```json
"quantization": {
  "group_size": 64,
  "bits": 8,
  "decoder.layer_stack.0.self_attn.w_qs": { "group_size": 64, "bits": 4 }
}
```

Any layer whose checkpoint carries `<path>.scales` is instantiated as
`QuantizedLinear` with these settings; everything else loads in full
precision. When `decoder_bits` differs from `encoder_bits`, the `quantize`
tool automatically enumerates every quantized decoder layer path as a
per-layer override in `config.json` (measured: 161 overrides, model
~1.12 GB vs ~1.34 GB for uniform int8). In-domain (zh/en) output is
token-identical to fp32; out-of-domain audio may drift slightly under int4.

# Whisper model export / quantization / benchmark tools

Three small executables for producing deployable Whisper weights from an
MLX-compatible checkpoint (e.g. `mlx-community/whisper-medium-mlx`) and
benchmarking them end to end. The quantization recipe mirrors the
sherpa-onnx deployment of Whisper (`Kn90688/whisper`: int8 encoder + int4
decoder): the encoder runs compute-bound GEMMs and does not benefit from
int4, while the decoder runs M=1 GEMVs where int4 weight-only quantization
pays off.

- **convert** — re-save the checkpoint with all float tensors cast to
  bfloat16 (or float16). Lossless "pre-cast".
- **quantize** — MLX weight-only quantization of all `Linear` layers
  (`Conv1d` encoder stem and `LayerNorm` are excluded), writing
  `model.safetensors` plus a `config.json` with the `quantization` key that
  `WhisperModel.fromDirectory` understands. The decoder token embedding is
  quantized at decoder bits as well: it is tied to the logits projection,
  the single largest per-step weight transfer during decoding (in the
  sherpa-onnx ONNX export, quantizing this projection alone cut tiny-model
  decode time by 35%).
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
cd tools/whisper-export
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
# 1. bf16 repack (optional; input: a local fp32 model directory)
.build/release/convert /path/to/fp32-model-dir out-bf16 [bfloat16|float16]

# 2. weight-only quantization (writes a ready-to-load directory with
#    patched config.json plus tokenizer assets). Defaults mirror the
#    sherpa-onnx deployment recipe: encoder int8 + decoder int4.
#    Usage: quantize <out_dir> [encoder_bits=8] [decoder_bits=4] [group=64] [model]
.build/release/quantize out-8e4d 8 4 64 [model_dir_or_repo]

#    uniform int8 everywhere:
.build/release/quantize out-int8 8 8 64 [model_dir_or_repo]

# 3. benchmark a directory of 16 kHz wavs (--lang pins the prompt language;
#    without it no language token is added, which is unreliable on some inputs)
.build/release/bench out-8e4d /path/to/wavs [out.jsonl] [--lang en]
```

All three tools accept a local model directory, e.g. a manually downloaded
snapshot at `~/.cache/huggingface/hub/mlx-audio/mlx-community_whisper-medium-mlx/`;
`quantize` and `bench` also accept a HuggingFace repo id
(`mlx-community/whisper-medium-mlx`).

Quantized output directories can be loaded through
`WhisperModel.fromDirectory(url)` directly, or through
`STT.loadModel(modelRepo:)` by placing (or hard-linking) the files into the
hub cache as `~/.cache/huggingface/hub/mlx-audio/<org>_<name>/` and passing
`<org>/<name>` (the name must contain "whisper" for type inference).

## Mixed-precision quantization (encoder int8 + decoder int4)

`WhisperModel.fromDirectory` decodes the standard MLX per-layer quantization
schema from `config.json`. Keys other than `group_size`/`bits`/`mode` are
matched against exact layer paths, e.g.:

```json
"quantization": {
  "group_size": 64,
  "bits": 8,
  "model.decoder.layers.0.self_attn.q_proj": { "group_size": 64, "bits": 4 }
}
```

Any layer whose checkpoint carries `<path>.scales` is instantiated as
`QuantizedLinear` (or `QuantizedEmbedding` for the tied
`model.decoder.embed_tokens`) with these settings; everything else loads in
full precision. When `decoder_bits` differs from `encoder_bits`, the
`quantize` tool automatically enumerates every quantized decoder layer path
as a per-layer override in `config.json`.

## Benchmark results

fp32 `openai/whisper-medium`, Apple Silicon, 5 wavs / 64.9 s of 16 kHz audio:

| | RTF | notes |
|---|---|---|
| before 2026-08 optimizations | 0.123 | |
| after | 0.105 | ~15%; transcripts token-identical |

The optimizations are runtime-only (per-chunk precomputed logit suppression
masks, cached Hann window, vectorized sinusoid synthesis) — exported
checkpoints benefit without re-exporting. Note: feeding the encoder the
audio's actual frame count instead of the zero-padded 30 s window was tried
and reverted — without the padded-frame context the decoder stops emitting
EOT and falls into repetition loops.

2026-08-28 round 2 (6 wavs / 71.9 s, fp32 vs uniform int8 g64; transcripts
identical to baseline in all rows). `WHISPER_TIMING=1` prints per-chunk
mel/enc/dec splits to stderr:

| config | fp32 RTF | int8 RTF | notes |
|---|---|---|---|
| baseline | 0.1108 | 0.0707 | int8 alone is 1.57x |
| + in-graph token feedback (greedy) | 0.1019 | 0.0635 | decode −7.8% / **−16.3%** |
| + fused decoder QKV | 0.1066 | 0.0634 | neutral on Mac within noise |
| + compiled encoder | 0.1021 | 0.0701* | enc ~−4–7% steady state; *first chunk pays a one-time ~0.6 s JIT trace (steady-state total ≈ 0.062) |
| + compiled decode step (`--compiled-step`, opt-in) | 0.1016 | 0.0614 | no Mac dec gain (same as FireRedASR2); kept for on-device A/B |

Mixed-precision `8e4d` (encoder int8 + decoder int4, 649 MB) is the fastest
configuration (RTF 0.0571 with the compiled decode step) and the current
deployment choice. Known caveat: the int4 decoder can hallucinate on
noisy/non-speech segments under greedy decoding (group 32 does not help) —
tracked as a follow-up (see OPTIMIZATION_NOTES §19).

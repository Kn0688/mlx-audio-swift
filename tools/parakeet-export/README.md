# Parakeet model export / quantization / benchmark tools

Three small executables for producing deployable Parakeet weights from
`mlx-community/parakeet-tdt-0.6b-v3` and benchmarking them end to end.

- **convert** — re-save the checkpoint with all float tensors cast to
  bfloat16. The upstream `model.safetensors` stores fp32 (2.51 GB) and the
  loader casts to bf16 in memory anyway (`computeDType = .bfloat16`), so this
  is a lossless "pre-cast": 2.51 GB -> 1.25 GB, same output text.
- **quantize** — MLX weight-only quantization (all `Linear`/`Embedding`
  layers) of the bf16 model, writing `model.safetensors` plus a `config.json`
  with the `quantization` key that `ParakeetModel.fromDirectory` already
  understands. int8/group-64: 744 MB.
- **bench** — load a model once (HF repo id or cache), transcribe a directory
  of wavs, write per-file JSONL (`file`, `seconds`, `audio_seconds`, `text`).
  `--cpu` forces the CPU device.

## Build

Requires a Swift 6.2 toolchain (the parent package declares
swift-tools-version 6.2). Xcode 16.x ships Swift 6.0; install a swift.org
toolchain via [swiftly](https://www.swift.org/install/macos/):

```bash
swiftly install 6.2.4
cd tools/parakeet-export
swift build -c release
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
# 1. bf16 repack (input: the fp32 safetensors downloaded from mlx-community)
.build/release/convert model.fp32.safetensors out-bf16/model.safetensors
#    then copy config.json / tokenizer.model / vocab.txt next to it

# 2. int8 weight-only quantization (loads the bf16 model, quantizes, writes
#    a ready-to-load directory with patched config.json)
.build/release/quantize out-int8 8 64 [repo]

# 3. benchmark a directory of 16 kHz wavs
.build/release/bench /path/to/wavs out.jsonl [repo] [--cpu]
```

Output directories can be loaded through `STT.loadModel(modelRepo:)`; for
local smoke tests, place (or hard-link) the files into the hub cache as
`~/.cache/huggingface/hub/mlx-audio/<org>_<name>/` and pass `<org>/<name>`
(the name must contain "parakeet" for type inference). On iOS, either publish
the directory to a HuggingFace repo or make `ParakeetModel.fromDirectory`
public (it is currently `internal`) and load from the app bundle.

## Measured results

Machine: MacBook Pro, Apple M3 Pro (6P+6E), 18 GB, macOS 15. Eval set: 200
utterances from LibriSpeech test-clean (1818.5 s of audio, 4634 reference
words). sherpa-onnx numbers are from the same machine with the released
`csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3(-int8)` ONNX models for
reference.

### Accuracy (WER, lower is better)

| system                                | WER   | errors |
|---------------------------------------|-------|--------|
| sherpa fp32 (CPU)                     | 2.03% | 94     |
| **MLX int8 g64 (GPU)**                | 2.07% | 96     |
| MLX bf16 (GPU)                        | 2.09% | 97     |
| sherpa int8, graph-optimized encoder  | 2.33% | 108    |
| sherpa int8, released                 | 2.42% | 112    |

Decomposition of the accuracy gap:

- Implementation differences (sherpa fp32 vs MLX bf16) are negligible:
  197/200 utterances tie, MLX worse on 3, better on 0.
- sherpa's dynamic int8 quantization (weights AND activations) costs
  ~0.3-0.4 WER points (fp32 2.03% -> int8 2.33-2.42%).
- MLX weight-only int8 (activations stay bf16) is **lossless within noise**:
  2.07% vs 2.09%, per-utterance 2 better / 1 worse / 197 tie, 180/200
  identical transcripts.

### Speed (RTF, lower is better)

| configuration                     | RTF    |
|-----------------------------------|--------|
| **MLX int8 GPU**                  | 0.0088 |
| MLX bf16 GPU                      | 0.026  |
| MLX bf16 CPU (all cores)          | 0.073  |
| sherpa int8 optimized, 8 threads  | 0.067  |
| sherpa int8 optimized, 2 threads  | 0.139  |
| sherpa fp32, 8 threads            | 0.146  |
| sherpa int8 released, 2 threads   | 0.271  |

int8 is ~3x faster than bf16 on the GPU (halved weight bandwidth + efficient
qmm dequant kernels) — about 114x realtime.

### Caveats

- The quantized model currently crashes on the **CPU device** (Metal command
  buffer timeout inside the quantized path; bf16 CPU works fine). On iOS this
  does not matter — run it on the GPU.
- MLX int8 CPU-only inference is therefore untested; the sherpa int8 numbers
  remain the CPU reference point.
- Expected on-device memory for the MLX int8 model: ~0.9-1.0 GB RSS
  (744 MB weights + activations/Metal overhead). Feasible on 6 GB iPhones,
  comfortable on 8 GB+.

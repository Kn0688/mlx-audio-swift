# mlx-audio-swift-stt

Command-line tool for speech-to-text and forced alignment with `MLXAudioSTT` models.

## Build

Metal shaders only compile under xcodebuild (plain `swift build` skips them
and fails at runtime with "Failed to load the default metallib"):

```bash
xcodebuild build \
  -scheme mlx-audio-swift-stt \
  -destination 'platform=macOS' \
  -configuration Release \
  -derivedDataPath .build/cli-dd \
  CODE_SIGNING_ALLOWED=NO
# binary: .build/cli-dd/Build/Products/Release/mlx-audio-swift-stt
```

## Long-form transcription (recommended for real audio/video)

`--longform` runs the full pipeline, mirroring the MLXSTTDemo iOS app:
video audio-track extraction (mp4/mov… → m4a via AVAssetExportSession) →
streaming 16 kHz decode to a temp PCM file (constant memory for any
duration) → Silero VAD segmentation → per-segment (optionally batched)
decode → punctuation restoration → final file.

Ready-made wrapper (builds the CLI on first run, downloads models via
`HF_ENDPOINT=https://hf-mirror.com`):

```bash
scripts/transcribe/transcribe.sh zh    ~/Desktop/interview.mp4          # 中文 → FireRedASR2, beam 3, batch 4, 标点恢复
scripts/transcribe/transcribe.sh en    ~/Desktop/ted.m4a                # 英文 → Parakeet 8bit(输出自带标点)
scripts/transcribe/transcribe.sh multi ~/Desktop/talk.mp4               # 多语言 → Qwen3-ASR-0.6B-8bit
scripts/transcribe/transcribe.sh multi ~/Desktop/talk.mp4 out --language Japanese
```

Equivalent direct CLI invocation:

```bash
.build/cli-dd/Build/Products/Release/mlx-audio-swift-stt \
  --longform --verbose \
  --model Kn90688/mlx-fireredasr --beam-size 3 --batch-size 4 --punct on \
  --audio ~/Desktop/interview.mp4 --output-path /tmp/transcript
```

Behavior notes:

- **Punctuation**: `--punct auto` (default) applies the CT-Transformer
  punctuation model (`Kn90688/mlx-punc-ct-transformer-int8`,
  Chinese-oriented) to FireRedASR2/SenseVoice output only. Parakeet and
  Qwen3-ASR already emit punctuation, so they are skipped in auto mode.
- **VAD segment length**: `--vad-max-chunk 0` (auto) = 60 s for Qwen3-ASR
  (measured RTF -21~28% vs 20 s at equal accuracy), 20 s for other models.
- **Batching**: `--batch-size N` (FireRedASR2/Qwen3-ASR only) decodes N
  length-sorted segments per step — roughly 2x throughput at N=4.
- **Segments carry VAD timestamps**, so `--format srt|vtt|json` work in
  longform mode too; the timestamps are VAD segment boundaries, not
  word-level alignment (use the forced aligner below for word-level).
- Raw segment texts are appended to the `.txt` output as they finish, so a
  crash mid-run doesn't lose completed work; the final write overwrites
  with the full punctuated text.

## ASR Example (short clip, no VAD)

```bash
swift run mlx-audio-swift-stt \
  --model mlx-community/Qwen3-ASR-0.6B-4bit \
  --audio /path/to/audio.wav \
  --output-path /tmp/transcript \
  --format json \
  --language English
```

## Streaming Example

```bash
swift run mlx-audio-swift-stt \
  --model mlx-community/Qwen3-ASR-0.6B-4bit \
  --audio /path/to/audio.wav \
  --output-path /tmp/transcript \
  --stream
```

## Forced Aligner Example

```bash
swift run mlx-audio-swift-stt \
  --model mlx-community/Qwen3-ForcedAligner-0.6B-4bit \
  --audio /path/to/audio.wav \
  --text "The transcript to align" \
  --language English \
  --output-path /tmp/alignment \
  --format json
```

## Options

- `--model`: Model repo id
- `--audio`: Input audio/video path (required)
- `--output-path`: Output path stem (required)
- `--format`: `txt | srt | vtt | json`
- `--verbose`: Verbose logging
- `--max-tokens`: Max generated tokens
- `--language`: Language hint/code
- `--chunk-duration`: Chunk size in seconds
- `--stream`: Stream generated tokens
- `--gen-kwargs`: Extra generation kwargs JSON
- `--text`: Required for forced aligner models
- `--longform`: Long-audio pipeline (video extraction + VAD + batch + punctuation)
- `--beam-size`: FireRedASR2 beam size (default 3)
- `--batch-size`: Batched decode group size, FireRedASR2/Qwen3-ASR only (default 1)
- `--vad-max-chunk`: Max VAD segment seconds (default 0 = auto: 60 Qwen3-ASR, 20 others)
- `--punct`: Punctuation restoration `auto | on | off` (default auto)
- `--frame-threshold`: Compatibility flag (currently unused)
- `--context`: Compatibility flag (currently unused)
- `--prefill-step-size`: Compatibility flag (currently unused)
- `--help`, `-h`: Show help

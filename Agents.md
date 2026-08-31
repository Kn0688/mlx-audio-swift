# AGENTS.md — MLX Audio Swift

Guidance for AI coding agents working in this repository. Assumes no prior
knowledge of the project.

## Project overview

MLX Audio Swift is a modular Swift SDK for on-device audio processing
(TTS, STT, STS, VAD, LID, punctuation restoration, codecs) built on
[MLX](https://github.com/ml-explore/mlx-swift) for Apple Silicon. It is a
Swift Package Manager package (no `.xcodeproj` at the root); models are
downloaded at runtime from the HuggingFace Hub.

- Package manifest: `Package.swift` (swift-tools-version 6.2)
- Platforms: macOS 14+, iOS 17+ (Apple Silicon recommended)
- CI: `.github/workflows/tests.yaml` (macos-latest, xcodebuild)
- Upstream repo: `https://github.com/Blaizzy/mlx-audio-swift` (PRs target `main`)

Key dependencies (see `Package.swift` / `Package.resolved`):

- `ml-explore/mlx-swift` — MLX, MLXNN, MLXFast
- `ml-explore/mlx-swift-lm` — MLXLMCommon, MLXLLM
- `huggingface/swift-transformers` — tokenizers
- `huggingface/swift-huggingface` — Hub download/cache (`HubCache`)

## Repository layout

- `Sources/MLXAudioCore` — base types and utilities: audio I/O
  (`AudioUtils.swift`, `loadAudioArray`/`saveAudioArray`), DSP, playback,
  audio session management, and shared generation types
  (`Generation/GenerationTypes.swift`: `AudioGeneration`, `AudioGenerationInfo`).
- `Sources/MLXAudioCodecs` — neural audio codecs, one directory per codec
  (SNAC, Encodec, Vocos, Mimi, DACVAE, Descript, FishS1DAC, S3, S3Gen,
  BigVGAN, HiggsAudio, MossAudioTokenizer, EcapaTdnn). Shared protocol in
  `AudioCodecModel.swift` (`AudioCodecModel` / `AudioDecoderModel`).
- `Sources/MLXAudioTTS` — text-to-speech. `TTSModel.swift` holds the `TTS`
  factory enum; `Generation.swift` defines the `SpeechGenerationModel`
  protocol; models live in `Models/<Name>/` (Qwen3TTS, FishSpeech, Soprano,
  Kokoro, KittenTTS, Marvis, PocketTTS, Llama/Orpheus, Chatterbox, IndexTTS,
  OmniVoice, MossTTS, EchoTTS, IrodoriTTS, …).
- `Sources/MLXAudioSTT` — speech-to-text. `MLXAudioSTT.swift` holds the `STT`
  factory enum; models in `Models/<Name>/` (Whisper, Parakeet, Qwen3ASR,
  GLMASR, VoxtralRealtime, CohereTranscribe, SenseVoice, NemotronASR, Canary,
  Moonshine, Wav2Vec2, …). Streaming helpers in `Streaming/`.
- `Sources/MLXAudioVAD` — voice activity detection and speaker diarization
  (Sortformer, SmartTurn, SileroVAD, FSMNVAD).
- `Sources/MLXAudioLID` — language identification (Wav2Vec2, EcapaTdnn).
- `Sources/MLXAudioSTS` — speech-to-speech (LFMAudio, SAMAudio, MossFormer2SE,
  DeepFilterNet). `STSModel.swift` holds the factory.
- `Sources/MLXAudioG2P` — grapheme-to-phoneme: neural ByT5 model plus
  dictionary lexicons. Self-contained (depends only on MLX/MLXNN).
- `Sources/MLXAudioPunct` — punctuation restoration (CT-Transformer /
  SANM, sherpa-onnx-aligned). Single model under
  `Models/CTTransformerPunct/`; entry point `CTTransformerPunctModel`.
- `Sources/MLXAudioUI` — SwiftUI components (currently a placeholder).
- `Sources/Tools/` — five CLI executables: `mlx-audio-swift-tts`,
  `mlx-audio-swift-stt`, `mlx-audio-swift-sts`, `mlx-audio-swift-lid`,
  `mlx-audio-swift-codec`. Each is a single `App.swift` with argument parsing.
- `Tests/` — one test target `MLXAudioTests` (see Testing below).
- `Examples/` — standalone example apps: `VoicesApp` and `SimpleChat` (SPM,
  own `Package.swift` and README), and `MLXSTTDemo` (iOS STT app, XcodeGen —
  run `generate.sh` after changing `project.yml`; on-device long-audio
  lessons in OPTIMIZATION_NOTES.md §13).
- `tools/parakeet-export` — separate SPM package (its own `Package.swift`)
  with convert/quantize/bench executables for Parakeet weights. See its
  README; it needs a swift.org 6.2 toolchain and manual `mlx.metallib`
  compilation.
- `tools/punct-export` — separate SPM package with weight-dump / quantize /
  bench tooling for the CT-Transformer punctuation model, plus Python
  scripts to regenerate the sherpa-onnx alignment baseline. See its README;
  same 6.2 toolchain and `mlx.metallib` caveats as parakeet-export.

Module dependency graph (roughly): everything depends on `MLXAudioCore`;
`MLXAudioCodecs` is used by TTS/STT/LID/STS; `MLXAudioSTS` additionally
depends on TTS and STT; `MLXAudioTTS` depends on `MLXAudioG2P`;
`MLXAudioPunct` depends only on `MLXAudioCore` (plus MLX/MLXFast/MLXNN and
swift-huggingface). A legacy combined `MLXAudio` library product re-exports
all modules for backwards compatibility — prefer the fine-grained products
in new code.

## Architecture conventions

- **One directory per model** under `Sources/MLXAudio<Domain>/Models/<Name>/`,
  with `<Name>Model.swift`/`<Name>.swift` and `<Name>Config.swift` as the
  usual entry points. Many model directories contain their own README.md
  (excluded from the target in `Package.swift` — add new READMEs to the
  target's `exclude` list).
- **Task protocols**: implement the protocol matching the task —
  `SpeechGenerationModel` (TTS), `STTGenerationModel` (STT),
  `AudioCodecModel` (codecs). Keep the public API aligned with sibling models.
- **Factory loading**: each domain has a factory enum (`TTS.loadModel`,
  `STT.loadModel`, …) that resolves `model_type` from the repo's
  `config.json` (via `ModelUtils.resolveModelType`), falls back to inferring
  the type from the repo name, and supports local directories containing a
  `config.json`. New models must be registered in the factory switch and in
  the type-inference logic when applicable.
- **Swift-native configs**: decode `config.json` into a `Codable & Sendable`
  struct; use `CodingKeys` for JSON field mapping; load weights in
  `fromPretrained(_:cache:)` (and `fromModelDirectory` where supported);
  apply key renames / tensor reshaping at load time.
- **Generation API**: async/await throughout; streaming via
  `AsyncThrowingStream<AudioGeneration, Error>` where `AudioGeneration` is
  `.token(Int)` / `.audio(MLXArray)` / `.info(AudioGenerationInfo)` /
  `.progress(Double)`. `@preconcurrency import MLX` is the common pattern.
- **Model weights are never committed** — they are published on HuggingFace
  (preferably under `mlx-community`) and downloaded at runtime.

See `ADDING_A_MODEL.md` for the full new-model checklist.

## Build and test

Use Xcode/xcodebuild on macOS (Apple Silicon) so the default metallib is
produced and bundled correctly. To mirror CI:

```bash
# Optional but recommended, matches CI:
xcodebuild -downloadComponent MetalToolchain

xcodebuild build-for-testing \
  -scheme MLXAudio-Package \
  -destination 'platform=macOS' \
  MACOSX_DEPLOYMENT_TARGET=14.0 \
  CODE_SIGNING_ALLOWED=NO

xcodebuild test-without-building \
  -scheme MLXAudio-Package \
  -destination 'platform=macOS' \
  -skip-testing:'MLXAudioTests/SmokeTests' \
  -parallel-testing-enabled NO \
  CODE_SIGNING_ALLOWED=NO
```

Build/run a CLI tool, e.g.:

```bash
swift run mlx-audio-swift-tts --help
```

Troubleshooting: if you see `Failed to load the default metallib`, verify the
bundle path (`default.metallib` / `mlx.metallib`) or use
`DYLD_FRAMEWORK_PATH` for shell runs. Plain `swift build` from a swift.org
toolchain does not compile Metal shaders — prefer xcodebuild.

## Testing instructions

- Tests use the Swift Testing framework (`import Testing`), not XCTest, and
  live directly under `Tests/` (one file per area: `MLXAudioTTSTests.swift`,
  `MLXAudioSTTTests.swift`, `MLXAudioCodecsTests.swift`, `MLXAudioG2PTests.swift`,
  model-specific files, …). Shared fixtures are copied from `Tests/media`.
- `Tests/MLXAudioSmokeTests.swift` contains end-to-end tests that download
  real models from HuggingFace and run generation. They are slow, need
  network and significant memory, and are **skipped in CI**
  (`-skip-testing:'MLXAudioTests/SmokeTests'`). The file header documents how
  to run them selectively, e.g.
  `-only-testing:'MLXAudioTests/Smoke/TTSSmokeTests'`.
- Unit tests should stay fast and offline where possible; add tests for the
  main generation path of any new model, plus streaming tests when the model
  supports streaming.

## Code style guidelines

- Follow the existing file's conventions: 4-space indentation, `// MARK: -`
  section markers, explicit `public` access control on API, doc comments on
  public protocols/methods.
- Types are `Sendable` where practical; errors are enums conforming to
  `LocalizedError` + `CustomStringConvertible` (see `TTSModelError`).
- Keep changes minimal and atomic; mirror the structure of the closest
  existing model rather than introducing new patterns.

## Contribution and security

- **Remote layout (this fork)**: `origin` (public fork, `Kn0688/mlx-audio-swift`)
  is only for PR branches targeting upstream — never push day-to-day work
  there. `inner` (private, `Kn0688/inner-mlx-audio-swift`) holds the ongoing
  optimization work on `mobile` (local `mobile` tracks `inner/mobile`).
  PR branches are crafted from `upstream/main` (Blaizzy/mlx-audio-swift),
  one atomic commit each, and pushed to `origin` only when ready to open a PR.
- `CONTRIBUTING.md`: keep PRs focused/atomic, include tests and doc updates
  when behavior changes, run local build+test before opening a PR, and do not
  commit planning docs, scratch scripts, local model weights, or personal
  `.gitignore` entries.
- Commits should be signed (GPG, SSH, or S/MIME) per `CONTRIBUTING.md`.
- Do **not** open public issues for security vulnerabilities; report them
  privately via GitHub Security Advisories (see `CONTRIBUTING.md`).

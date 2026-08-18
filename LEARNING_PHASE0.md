# 阶段 0：环境与构建

> 个人学习文档，不提交仓库。对应 `LEARNING_PLAN.md` 阶段 0。
> 目标：能独立构建、测试、跑 CLI，并理解**为什么**是这样构建的。

---

## 1. 项目全景

MLX Audio Swift 是一个纯 SPM 包（根目录没有 `.xcodeproj`），按"音频任务域"切成 9 个 library + 5 个 CLI 工具，全部构建在 MLX（Apple 的阵列计算框架）之上。

### 1.1 模块依赖图

```
                        ┌─────────────┐
                        │ MLXAudioG2P │  （只依赖 MLX/MLXNN，最独立）
                        └──────┬──────┘
                               │
        ┌──────────────────────┼──────────────────────┐
        │                      │                      │
        ▼                      ▼                      ▼
┌───────────────┐      ┌─────────────┐        ┌─────────────┐
│ MLXAudioCodecs│─────▶│MLXAudioCore │◀───────│ MLXAudioVAD │
└──────┬────────┘      └──────▲──────┘        └──────┬──────┘
       │                      │                      │
       │        ┌─────────────┼─────────────┐        │
       │        │             │             │        │
       ▼        ▼             ▼             ▼        ▼
   ┌────────────────┐  ┌────────────┐  ┌────────────────────┐
   │  MLXAudioTTS   │  │MLXAudioLID │  │    MLXAudioSTT     │
   │ (Core+Codecs+  │  │(Core+Codec)│  │ (Core+Codecs+VAD)  │
   │      G2P)      │  └────────────┘  └─────────┬──────────┘
   └───────┬────────┘                            │
           │              ┌──────────────────────┘
           ▼              ▼
      ┌──────────────────────┐       ┌─────────────┐
      │     MLXAudioSTS      │       │ MLXAudioUI  │
      │ (Core+Codecs+TTS+STT)│       │(Core+TTS+STS)│
      └──────────────────────┘       └─────────────┘
```

记忆要点：

- **一切依赖 `MLXAudioCore`**：音频 I/O、DSP、模型下载/缓存、流式生成的共享类型都在这。
- `MLXAudioCodecs`（神经编解码器）被 TTS/STT/LID/STS 复用——codec 是"波形 ↔ 声学 token"的桥梁。
- `MLXAudioSTS` 依赖最重（TTS+STT），是模块组合的范例。
- 还有一个 legacy 的 `MLXAudio` 组合库 re-export 全部模块，**新代码不要用**，用细粒度 product。

### 1.2 外部依赖

```
mlx-audio-swift
  ├── ml-explore/mlx-swift        → MLX, MLXNN, MLXFast      （阵列计算 + 神经网络层）
  ├── ml-explore/mlx-swift-lm     → MLXLMCommon, MLXLLM      （LLM 工具，TTS 里 LLM 架构用）
  ├── huggingface/swift-transformers → Transformers          （tokenizer）
  └── huggingface/swift-huggingface  → HuggingFace           （Hub 下载/缓存 HubCache）
```

模型权重**不在仓库里**，运行时从 HuggingFace Hub 下载，缓存在
`~/.cache/huggingface/hub/mlx-audio/<org>_<repo>/`。

---

## 2. 构建原理：为什么必须用 xcodebuild

这是阶段 0 最核心的一个"为什么"。

### 2.1 MLX 的 Metal 依赖

MLX 在 Apple Silicon 上用 Metal 执行 GPU 计算。GPU kernel 用 Metal Shading Language 写在 `.metal` 文件里，必须先编译成 `mlx.metallib`，运行时由 MLX 加载：

```
 mlx-swift 源码里的 *.metal
        │
        │  metal 编译器（Xcode 工具链自带）
        ▼
   mlx.metallib  ──打包进──▶  产物 bundle（.xctest / App）
        │
        │  运行时: MTLDevice.makeDefaultLibrary() 或显式加载
        ▼
   GPU 执行 kernel
```

### 2.2 两条构建路径的差异

```
xcodebuild build-for-testing          swift build（swift.org 工具链）
        │                                     │
        │  自动编译 .metal → metallib          │  ✗ 不编译 Metal shader
        │  并塞进 bundle                       │
        ▼                                     ▼
  测试/App 直接能跑 GPU               运行时崩: Failed to load
                                      the default metallib
```

所以：

- **跑测试 / 正常开发** → 用 xcodebuild（和 CI 一致）。
- **裸 `swift build` 出的二进制** → 需要手工编译 `mlx.metallib` 放到二进制旁边，并设 `DYLD_FRAMEWORK_PATH=.build/debug` 才能跑（之前调试 quantize/bench 工具时就是这么做的）。

### 2.3 本机环境备忘（这台机器的特殊性）

| 事项 | 值 / 原因 |
|------|-----------|
| 工具链 | 必须 `TOOLCHAINS=org.swift.624202602241a`（系统 Xcode 16.2 的 Swift 6.0.3 解析不了 `Package.swift` 的 swift-tools-version 6.1） |
| 本地补丁 | `.build/checkouts/swift-configuration/.../FileProvider.swift` 打过补丁（`Data.bytes` 需要 macOS 15.4 SDK，本机 15.2）；`swift package update` 会重置它，需要重打 |
| 跑 CLI 二进制 | `DYLD_FRAMEWORK_PATH=.build/debug` + 旁边放手工编译的 `mlx.metallib` |
| 大模型下载 | swift-huggingface 下 GB 级文件会卡死 → 用 `huggingface-cli` / `curl` 手动下到缓存目录 |

---

## 3. 构建与测试命令（与 CI 对齐）

CI 定义在 `.github/workflows/tests.yaml`（macos-latest，PR 到 main 时触发）。本地镜像 CI 的完整流程：

```bash
# 0. 一次性：下载 Metal 工具链组件（CI 也做这步）
xcodebuild -downloadComponent MetalToolchain

# 1. 构建（含测试 target）
TOOLCHAINS=org.swift.624202602241a xcodebuild build-for-testing \
  -scheme MLXAudio-Package \
  -destination 'platform=macOS' \
  MACOSX_DEPLOYMENT_TARGET=14.0 \
  CODE_SIGNING_ALLOWED=NO

# 2. 跑测试（跳过需要联网下载真模型的 SmokeTests）
TOOLCHAINS=org.swift.624202602241a xcodebuild test-without-building \
  -scheme MLXAudio-Package \
  -destination 'platform=macOS' \
  -skip-testing:'MLXAudioTests/SmokeTests' \
  -parallel-testing-enabled NO \
  CODE_SIGNING_ALLOWED=NO
```

几个关键点：

- `-skip-testing:'MLXAudioTests/SmokeTests'`：Smoke 测试会从 HuggingFace 下载真实模型做端到端生成，慢且耗内存，CI 也跳过。要跑的话用 `-only-testing:'MLXAudioTests/Smoke/TTSSmokeTests'` 精确选择。
- `-parallel-testing-enabled NO`：避免多个测试并行抢 GPU/内存。
- `CODE_SIGNING_ALLOWED=NO`：本地构建不签名。

测试框架是 **Swift Testing**（`import Testing`，`@Test`/`#expect`），不是 XCTest。所有测试在一个 target `MLXAudioTests` 里，`Tests/media/` 的音频素材以资源形式拷贝进 bundle。

---

## 4. CLI 工具一览

5 个可执行 target，每个就是 `Sources/Tools/<name>/App.swift` 单文件 + 参数解析：

| 工具 | 依赖模块 | 用途 |
|------|----------|------|
| `mlx-audio-swift-tts` | Core + TTS + STT | 文本转语音 |
| `mlx-audio-swift-stt` | Core + STT | 语音转文字 |
| `mlx-audio-swift-sts` | Core + STS | 语音转语音 |
| `mlx-audio-swift-lid` | Core + LID | 语言识别 |
| `mlx-audio-swift-codec` | Core + Codecs | 编解码往返 |

```bash
swift run mlx-audio-swift-stt --help
```

另外 `tools/` 下有三个**独立的 SPM 包**（自己的 `Package.swift`，不进主包构建）：
`parakeet-export`、`whisper-export`、`firered-export` —— 模型转换/量化/bench 工具。

---

## 5. 动手任务（checklist）

按顺序做，每步确认输出符合预期：

- [ ] 1. 通读 `AGENTS.md`、`CLAUDE.md`、`Package.swift`、`ADDING_A_MODEL.md`
- [ ] 2. `xcodebuild -downloadComponent MetalToolchain`（确认已安装）
- [ ] 3. 用上面的命令完整跑一遍 build-for-testing + test-without-building
- [ ] 4. `swift run mlx-audio-swift-stt --help` 看参数
- [ ] 5. 用本地模型目录跑一次 STT 推理，例如：
  ```bash
  TOOLCHAINS=org.swift.624202602241a swift run mlx-audio-swift-stt \
    --model ~/firered-models/fireredasr2-8e4d \
    --audio Tests/media/<某个wav>
  ```
- [ ] 6. 故意实验（可选但推荐）：把 `.build/debug` 旁的 `mlx.metallib` 移走再跑二进制，观察 `Failed to load the default metallib` 报错，加深对 2.1 的理解

## 6. 验收自测（不看文档能答出来）

1. 9 个 library target 分别是什么？谁依赖谁？
2. 为什么裸 `swift build` 跑不起来模型？metallib 是怎么产生、怎么被加载的？
3. CI 的完整命令是什么？为什么要 `-skip-testing:'MLXAudioTests/SmokeTests'`？
4. 模型权重在哪？从 HF 下载后缓存到什么路径？
5. 本机为什么要设 `TOOLCHAINS=org.swift.624202602241a`？

## 7. 常见坑速查

| 症状 | 原因 | 解法 |
|------|------|------|
| `Failed to load the default metallib` | swift build 不编译 Metal shader | 用 xcodebuild，或手工编 metallib + `DYLD_FRAMEWORK_PATH` |
| 解析 Package.swift 报错 | 系统 Swift 版本太低 | `TOOLCHAINS=org.swift.624202602241a` |
| `Data.bytes` 编译错误 | 本机 SDK 15.2 < 15.4 | 重打 FileProvider.swift 补丁 |
| HF 下载大文件卡死 | swift-huggingface 的已知问题 | curl/huggingface-cli 手动下到缓存目录 |
| 测试抢资源挂掉 | 并行测试 | `-parallel-testing-enabled NO` |

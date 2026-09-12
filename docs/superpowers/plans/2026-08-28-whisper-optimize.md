# Whisper medium 第一轮优化(A+B+C,int8 基准)实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 int8 量化基线上测量并落地 Whisper medium 的三项推理优化:A 图内回喂消同步、B decoder QKV 融合 + 可选 compile step、C encoder compile。

**Architecture:** 全部改动在 `Sources/MLXAudioSTT/Models/Whisper/`(WhisperModel.swift 解码循环、WhisperLayers.swift 层结构),量化模型用 `tools/whisper-export` 本地产出。设计文档:`docs/superpowers/specs/2026-08-28-whisper-optimize-design.md`。

**Tech Stack:** Swift 6 / MLX / MLXFast / MLXNN;测试 Swift Testing;bench 用 tools/whisper-export 的 `quantize`/`bench`。

**约定(用户明确要求,优先级最高):**
- 全程**不执行任何 git commit/push**;每个 Task 完成后汇报,由用户决定是否提交。
- 主包只能 xcodebuild 构建(swift build 因 swift-configuration 编不过);
  tools 包用 `TOOLCHAINS=org.swift.624202602241a swift build -c release`(已构建过,
  `.build/release/` 里已有 `mlx.metallib`,无需重新编译 Metal shaders)。
- 测量纪律(OPTIMIZATION_NOTES 十三节):记录设备状态、先暖机、分解计时优于总耗时。

---

### Task 1: 产出 medium int8 模型 + 优化前双基线 + 分段计时

**Files:**
- Modify: `.gitignore`(追加 `tools/whisper-export/out*/`)
- Modify: `Sources/MLXAudioSTT/Models/Whisper/WhisperModel.swift`(WHISPER_TIMING 环境变量分段计时,无行为变化)

- [ ] **Step 1: gitignore 追加量化产物目录**

`.gitignore` 末尾追加(与 punct-export 同款):

```
tools/whisper-export/out*/
```

- [ ] **Step 2: 产出 uniform int8 模型**

```bash
cd tools/whisper-export
TOOLCHAINS=org.swift.624202602241a swift build -c release
.build/release/quantize out-int8 8 8 64 mlx-community/whisper-medium-mlx
```

预期:生成 `tools/whisper-export/out-int8/`,含 `model.safetensors` + 带
`quantization` 键的 `config.json`。若 HF 缓存未命中会自动下载(~3GB)。

- [ ] **Step 3: 加 WHISPER_TIMING 分段计时(encoder/decode 归因需要)**

`WhisperModel.transcribeChunk`(`WhisperModel.swift:187`)内:

```swift
// 函数开头附近
let timingEnabled = ProcessInfo.processInfo.environment["WHISPER_TIMING"] != nil
let t0 = CFAbsoluteTimeGetCurrent()
let features = WhisperAudio.encoderFeatures(audio: audio, nMels: config.numMelBins)
let t1 = CFAbsoluteTimeGetCurrent()
let encoderHidden = model.encoder(features)
eval(encoderHidden)  // 每 chunk 一次同步,换来干净的 encoder/decode 分界
let t2 = CFAbsoluteTimeGetCurrent()
```

decode 循环结束后(return 之前):

```swift
if timingEnabled {
    let t3 = CFAbsoluteTimeGetCurrent()
    let line = String(format: "TIMING chunk: mel=%.3fs enc=%.3fs dec=%.3fs tokens=%d\n",
                      t1 - t0, t2 - t1, t3 - t2, generated.count)
    FileHandle.standardError.write(line.data(using: .utf8)!)
}
```

(原有 `eval(logits)` 保留;`eval(encoderHidden)` 是显式新增的每 chunk 一次同步,
行为不变。)

- [ ] **Step 4: 准备 bench 音频集并跑优化前双基线**

bench 集 = `Tests/media` 的 6 个输入 wav(排除参考文件 `noisy_audio_target.wav`)。
历史 RTF 0.105 是 5 文件/64.9s 的旧集,只作 sanity 参考;本轮内部自洽比较即可。

```bash
mkdir -p .scratch/whisper-bench-wavs
cp Tests/media/{conversational_a,conversational_fr,false-turn,intention,multi_speaker,noisy_audio}.wav .scratch/whisper-bench-wavs/
cd tools/whisper-export
# 暖机 + 基线(不 pin --lang,与 demo 默认路径一致,顺带覆盖语言检测)
WHISPER_TIMING=1 .build/release/bench mlx-community/whisper-medium-mlx ../../.scratch/whisper-bench-wavs base-fp32.jsonl
WHISPER_TIMING=1 .build/release/bench out-int8 ../../.scratch/whisper-bench-wavs base-int8.jsonl
```

记录:两份 jsonl 的逐文件 RTF 与总 RTF、stderr 的 mel/enc/dec 分解、设备状态
(电量/thermal)。写入 `docs/superpowers/plans/2026-08-28-whisper-optimize-baseline.md`
(本地,不进 git)。同时把 `base-fp32.jsonl` / `base-int8.jsonl` 留档,供逐字比对。

- [ ] **Step 5: 确认测试基线绿**

```bash
xcodebuild build-for-testing -scheme MLXAudio-Package -destination 'platform=macOS' \
  MACOSX_DEPLOYMENT_TARGET=14.0 CODE_SIGNING_ALLOWED=NO
xcodebuild test-without-building -scheme MLXAudio-Package -destination 'platform=macOS' \
  -only-testing:MLXAudioTests/WhisperTests -parallel-testing-enabled NO CODE_SIGNING_ALLOWED=NO
```

预期:WhisperTests 全绿(改动只是计时日志,不应有影响)。

---

### Task 2: A — 图内回喂,消除每 token 同步(greedy 路径)

**Files:**
- Modify: `Sources/MLXAudioSTT/Models/Whisper/WhisperModel.swift:222-286`(greedy decode 循环)
- Test: `Tests/MLXAudioSTTTests.swift`(`struct WhisperTests`,line 4816 起,追加测试)

- [ ] **Step 1: 写失败测试**

`Tests/MLXAudioSTTTests.swift` 的 `WhisperTests` 内追加:

```swift
@Test func drainTokenBlockAppendsUntilEnd() {
    var generated: [Int] = []
    let finished = WhisperModel.drainTokenBlock(
        [MLXArray([Int32(10)]), MLXArray([Int32(11)]), MLXArray([Int32(12)])],
        endOfTextId: 99,
        into: &generated
    )
    #expect(!finished)
    #expect(generated == [10, 11, 12])
}

@Test func drainTokenBlockStopsAtEndOfTextMidBlock() {
    var generated: [Int] = []
    let finished = WhisperModel.drainTokenBlock(
        [MLXArray([Int32(10)]), MLXArray([Int32(99)]), MLXArray([Int32(12)])],
        endOfTextId: 99,
        into: &generated
    )
    #expect(finished)
    #expect(generated == [10])  // EOT 之后的同块 token 丢弃
}
```

- [ ] **Step 2: 跑测试确认失败**

```bash
xcodebuild build-for-testing -scheme MLXAudio-Package -destination 'platform=macOS' \
  MACOSX_DEPLOYMENT_TARGET=14.0 CODE_SIGNING_ALLOWED=NO 2>&1 | tail -5
```

预期:编译错误 `drainTokenBlock` 不存在。

- [ ] **Step 3: 实现 drainTokenBlock + 改写 greedy 循环**

`WhisperModel.swift`,`sample` 方法旁新增:

```swift
/// Read back one block of device-side tokens and append to `generated`,
/// stopping at EOT. The in-graph feedback loop may have computed up to
/// K-1 steps past EOT; those tokens are discarded here. Returns true when
/// EOT was hit.
static func drainTokenBlock(
    _ pending: [MLXArray],
    endOfTextId: Int,
    into generated: inout [Int]
) -> Bool {
    guard !pending.isEmpty else { return false }
    let block = concatenated(pending, axis: -1).asArray(Int32.self)
    for t in block {
        if Int(t) == endOfTextId { return true }
        generated.append(Int(t))
    }
    return false
}
```

`transcribeChunk` 的 decode 循环(现 `:247-286`)改为双路径。`temperature > 0`
保持原循环体逐字不变;greedy 用新循环:

```swift
if generationParameters.temperature <= 0 {
    // Greedy with in-graph token feedback: the argmax stays on device and
    // feeds the next step directly; the host syncs once per block to check
    // EOT and collect text. Every per-token `.item()` drains the GPU
    // pipeline; block sync removes that. Side effect: streaming deltas
    // arrive per block (K tokens) instead of per token.
    let feedbackBlock = 8
    var pending: [MLXArray] = []
    pending.reserveCapacity(feedbackBlock)
    var finished = false

    var step = 0
    while step < maxTokens {
        var stepLogits = logits
        if step == 0 {
            if let firstStepMask { stepLogits = stepLogits + firstStepMask }
        } else if let stepMask {
            stepLogits = stepLogits + stepMask
        }

        // argMax dtype differs across MLX versions; normalize for embedding.
        let tokenArr = stepLogits.argMax(axis: -1).asType(.int32).reshaped([1])
        asyncEval(tokenArr)  // submit without blocking; bounds lazy-graph growth
        pending.append(tokenArr)

        if pending.count == feedbackBlock || step == maxTokens - 1 {
            finished = Self.drainTokenBlock(
                pending, endOfTextId: tokenizer.endOfTextId, into: &generated)
            pending.removeAll(keepingCapacity: true)
            if let onTokenDelta {
                let textSoFar = tokenizer.decode(tokens: generated)
                if textSoFar != previousText {
                    let delta = textSoFar.hasPrefix(previousText)
                        ? String(textSoFar.dropFirst(previousText.count)) : textSoFar
                    onTokenDelta(delta)
                    previousText = textSoFar
                }
            }
            if generated.count % 256 < feedbackBlock { Memory.clearCache() }
            if finished { break }
        }

        let position = promptIds.count + step
        hidden = model.decoder(
            tokens: tokenArr.reshaped([1, 1]),
            startPosition: position,
            encoderHidden: encoderHidden,
            caches: &caches
        )
        logits = model.decoder.projectToVocab(hidden[0, -1])
        step += 1
    }
} else {
    // 原采样循环(逐字保留现有实现,含每步 eval/sample/onTokenDelta)
}
```

注意:原循环末尾的 `eval(logits)` 在新路径里删除(每步 host eval 正是要消除的);
prompt 前向后的 `eval(logits)`(:220)改为 `asyncEval(logits)`。

- [ ] **Step 4: 跑 WhisperTests 确认通过**

同 Task 1 Step 5 命令。预期:全绿(含新增 2 个)。

- [ ] **Step 5: bench 对比(A 项收益)**

```bash
cd tools/whisper-export
WHISPER_TIMING=1 .build/release/bench out-int8 ../../.scratch/whisper-bench-wavs a-int8.jsonl
WHISPER_TIMING=1 .build/release/bench mlx-community/whisper-medium-mlx ../../.scratch/whisper-bench-wavs a-fp32.jsonl
```

验收:int8/fp32 文本与 `base-*.jsonl` 逐字一致;dec 段耗时下降。
若文本不一致或变慢:回退本 Task,记录负结果。汇报数据,等用户指示。

---

### Task 3: B1 — decoder self-attn QKV 融合

**Files:**
- Modify: `Sources/MLXAudioSTT/Models/Whisper/WhisperLayers.swift`(新增 `WhisperFusedSelfAttention`,`WhisperDecoderLayer` 改用)
- Modify: `Sources/MLXAudioSTT/Models/Whisper/WhisperModel.swift`(sanitize 融合 + 量化路径映射)
- Test: `Tests/MLXAudioSTTTests.swift`(`WhisperTests` 追加)

- [ ] **Step 1: 写失败测试**

```swift
@Test func fusedSelfAttentionProjectionMatchesUnfused() {
    let E = 64, H = 4
    MLXRandom.seed(7)
    let wq = MLXRandom.uniform([E, E]); let bq = MLXRandom.uniform([E])
    let wk = MLXRandom.uniform([E, E])
    let wv = MLXRandom.uniform([E, E]); let bv = MLXRandom.uniform([E])
    let x = MLXRandom.uniform([2, 3, E])

    let fused = WhisperFusedSelfAttention(embedDim: E, numHeads: H)
    fused.qkvProj.weight = MLX.concatenated([wq, wk, wv], axis: 0)
    fused.qkvProj.bias = MLX.concatenated([bq, MLXArray.zeros([E]), bv], axis: 0)

    let (q, k, v) = fused.projectQKV(x)
    let dK = E / H
    func heads(_ y: MLXArray) -> MLXArray {
        y.reshaped([2, 3, H, dK]).transposed(0, 2, 1, 3)
    }
    let qRef = heads(MLX.matmul(x, wq.T) + bq)
    let kRef = heads(MLX.matmul(x, wk.T))
    let vRef = heads(MLX.matmul(x, wv.T) + bv)
    #expect(max(abs(q - qRef)).max().item(Float.self) < 1e-5)
    #expect(max(abs(k - kRef)).max().item(Float.self) < 1e-5)
    #expect(max(abs(v - vRef)).max().item(Float.self) < 1e-5)
}

@Test func sanitizeFusesDecoderSelfAttentionQKV() {
    let config = WhisperConfig(decoderLayers: 1)
    let E = config.dModel
    let q = MLXArray.ones([E, E]); let bq = MLXArray.ones([E])
    let k = MLXArray.ones([E, E]) * 2
    let v = MLXArray.ones([E, E]) * 3; let bv = MLXArray.ones([E]) * 3
    var weights: [String: MLXArray] = [
        "model.decoder.layers.0.self_attn.q_proj.weight": q,
        "model.decoder.layers.0.self_attn.q_proj.bias": bq,
        "model.decoder.layers.0.self_attn.k_proj.weight": k,
        "model.decoder.layers.0.self_attn.v_proj.weight": v,
        "model.decoder.layers.0.self_attn.v_proj.bias": bv,
        // encoder 同名键不应被动
        "model.encoder.layers.0.self_attn.q_proj.weight": q,
    ]
    // 量化变体键也一并融合
    weights["model.decoder.layers.0.self_attn.q_proj.scales"] = MLXArray.ones([E, E / 64])
    weights["model.decoder.layers.0.self_attn.k_proj.scales"] = MLXArray.ones([E, E / 64]) * 2
    weights["model.decoder.layers.0.self_attn.v_proj.scales"] = MLXArray.ones([E, E / 64]) * 3
    weights["model.decoder.layers.0.self_attn.q_proj.biases"] = MLXArray.ones([E, E / 64])
    weights["model.decoder.layers.0.self_attn.k_proj.biases"] = MLXArray.ones([E, E / 64]) * 2
    weights["model.decoder.layers.0.self_attn.v_proj.biases"] = MLXArray.ones([E, E / 64]) * 3

    let out = WhisperModel.fuseDecoderSelfAttentionQKV(weights, config: config)
    #expect(out["model.decoder.layers.0.self_attn.w_qkv.weight"] != nil)
    #expect(out["model.decoder.layers.0.self_attn.w_qkv.weight"]!.shape == [3 * E, E])
    #expect(out["model.decoder.layers.0.self_attn.q_proj.weight"] == nil)
    #expect(out["model.decoder.layers.0.self_attn.w_qkv.scales"] != nil)
    #expect(out["model.decoder.layers.0.self_attn.w_qkv.biases"] != nil)
    // k 段 bias 补零
    let fusedBias = out["model.decoder.layers.0.self_attn.w_qkv.bias"]!
    #expect(fusedBias[E].item(Float.self) == 0)
    // encoder 键保留
    #expect(out["model.encoder.layers.0.self_attn.q_proj.weight"] != nil)
}
```

- [ ] **Step 2: 跑测试确认编译错误**(类型/方法不存在)

- [ ] **Step 3: 实现**

`WhisperLayers.swift`,`WhisperAttention` 之后新增(镜像 FireRed 的
`FireRedASR2DecoderSelfAttention`,`FireRedASR2Model.swift:476`):

```swift
/// Decoder self-attention with a fused QKV projection: one matmul per step
/// instead of three (q/k/v_proj are fused into `w_qkv` at load time — see
/// `WhisperModel.fuseDecoderSelfAttentionQKV`). Whisper's k_proj has no
/// bias; the fused bias fills that segment with zeros. Decode is
/// dispatch-bound, so every kernel removed from the step is a direct win.
final class WhisperFusedSelfAttention: Module {
    let embedDim: Int
    let numHeads: Int
    let headDim: Int
    let scaling: Float

    @ModuleInfo(key: "w_qkv") var qkvProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear

    init(embedDim: Int, numHeads: Int) {
        self.embedDim = embedDim
        self.numHeads = numHeads
        self.headDim = embedDim / numHeads
        self.scaling = pow(Float(headDim), -0.5)
        self._qkvProj.wrappedValue = Linear(embedDim, 3 * embedDim, bias: true)
        self._outProj.wrappedValue = Linear(embedDim, embedDim, bias: true)
    }

    /// Project x to queries/keys/values with one matmul; each returned as
    /// [B, numHeads, T, headDim].
    func projectQKV(_ x: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
        let B = x.shape[0], T = x.shape[1]
        let fused = qkvProj(x)
        func splitHeads(_ y: MLXArray) -> MLXArray {
            y.reshaped([B, T, numHeads, headDim]).transposed(0, 2, 1, 3)
        }
        return (
            splitHeads(fused[0..., 0..., 0..<embedDim]),
            splitHeads(fused[0..., 0..., embedDim..<(2 * embedDim)]),
            splitHeads(fused[0..., 0..., (2 * embedDim)...])
        )
    }
}
```

`WhisperDecoderLayer`:`selfAttn` 类型换成 `WhisperFusedSelfAttention`(init 相应改),
`callAsFunction` 解码路径(`:218-220`)的三次投影换成:

```swift
let (q, newK, newV) = selfAttn.projectQKV(h)
```

(后续 buffer 写入、SDPA、outProj 代码不变;`selfAttn.qProj` 等引用全部消失。)

`WhisperModel.swift` 新增静态融合函数,并在 `sanitize(weights:config:)`(`:362`)
的 return 前调用(两种格式的 remap 完成之后):

```swift
/// Fuse decoder self-attention q/k/v projections into `w_qkv` (one matmul
/// per step instead of three). Handles both plain and quantized checkpoints
/// (QuantizedLinear packs along the input dim, so axis-0 concatenation of
/// weight/scales/biases is valid). Runs at load time; the on-disk format is
/// unchanged. Mirrors `FireRedASR2Model`'s fusion (`FireRedASR2Model.swift:2017`).
static func fuseDecoderSelfAttentionQKV(
    _ weights: [String: MLXArray], config: WhisperConfig
) -> [String: MLXArray] {
    var out = weights
    for layer in 0 ..< config.decoderLayers {
        let base = "model.decoder.layers.\(layer).self_attn."
        guard let qWeight = out[base + "q_proj.weight"],
              let kWeight = out[base + "k_proj.weight"],
              let vWeight = out[base + "v_proj.weight"]
        else { continue }
        out[base + "w_qkv.weight"] = MLX.concatenated([qWeight, kWeight, vWeight], axis: 0)
        out.removeValue(forKey: base + "q_proj.weight")
        out.removeValue(forKey: base + "k_proj.weight")
        out.removeValue(forKey: base + "v_proj.weight")

        if let qBias = out[base + "q_proj.bias"], let vBias = out[base + "v_proj.bias"] {
            let zeroBias = MLXArray.zeros(like: qBias)
            out[base + "w_qkv.bias"] = MLX.concatenated([qBias, zeroBias, vBias], axis: 0)
            out.removeValue(forKey: base + "q_proj.bias")
            out.removeValue(forKey: base + "v_proj.bias")
        }
        if let qScales = out[base + "q_proj.scales"],
           let kScales = out[base + "k_proj.scales"],
           let vScales = out[base + "v_proj.scales"],
           let qBiases = out[base + "q_proj.biases"],
           let kBiases = out[base + "k_proj.biases"],
           let vBiases = out[base + "v_proj.biases"]
        {
            out[base + "w_qkv.scales"] = MLX.concatenated([qScales, kScales, vScales], axis: 0)
            out[base + "w_qkv.biases"] = MLX.concatenated([qBiases, kBiases, vBiases], axis: 0)
            for k in ["q_proj", "k_proj", "v_proj"] {
                out.removeValue(forKey: base + "\(k).scales")
                out.removeValue(forKey: base + "\(k).biases")
            }
        }
    }
    return out
}
```

`fromDirectory`(`:571-579`)的量化回调加路径映射(混合精度配置的 per-layer
override 键是 `q_proj`,融合键要解析到同一设置——镜像 FireRed `:2088-2095`):

```swift
quantize(model: model) { path, module in
    guard module is Linear || path.hasSuffix("decoder.embed_tokens") else { return nil }
    guard sanitized["\(path).scales"] != nil else { return nil }
    // The fused `self_attn.w_qkv` resolves its constituents' settings
    // (identical in every quantization recipe we produce).
    let lookupPath = path.hasSuffix("self_attn.w_qkv")
        ? path.replacingOccurrences(of: "w_qkv", with: "q_proj")
        : path
    return perLayerQuant.quantization(layer: lookupPath)?.asTuple
}
```

- [ ] **Step 4: 跑 WhisperTests + WhisperQuantizedTiedEmbeddingTests**

```bash
xcodebuild test-without-building -scheme MLXAudio-Package -destination 'platform=macOS' \
  -only-testing:MLXAudioTests/WhisperTests \
  -only-testing:MLXAudioTests/WhisperQuantizedTiedEmbeddingTests \
  -parallel-testing-enabled NO CODE_SIGNING_ALLOWED=NO
```

预期:全绿。

- [ ] **Step 5: bench 对比(B1 收益)**

同 Task 2 Step 5,输出 `b1-int8.jsonl` / `b1-fp32.jsonl`。验收同前(逐字一致 +
dec 段耗时)。汇报,等用户指示。

---

### Task 4: B2 — 固定形状 decode step + 可选 compile(默认关)

**Files:**
- Modify: `Sources/MLXAudioSTT/Models/Whisper/WhisperModel.swift`(`useCompiledDecodeStep` 开关、编译闭包缓存、`makeCompiledDecodeStep`、greedy 循环接入)
- Test: `Tests/MLXAudioSTTTests.swift`(`WhisperTests` 追加)

- [ ] **Step 1: 写失败测试**

```swift
@Test func compiledDecodeStepMatchesPlainStep() {
    let config = WhisperConfig(
        vocabSize: 128, numMelBins: 80, dModel: 64,
        encoderLayers: 2, encoderAttentionHeads: 4, encoderFfnDim: 128,
        maxSourcePositions: 16, decoderLayers: 2, decoderAttentionHeads: 4,
        decoderFfnDim: 128, maxTargetPositions: 32
    )
    MLXRandom.seed(11)
    let model = WhisperModel(config: config)
    eval(model)

    let encoderHidden = MLXRandom.uniform([1, 16, 64])
    let prompt = MLXArray([Int32(1), Int32(2), Int32(3)]).expandedDimensions(axis: 0)

    // plain:prefill + 5 步逐步解码
    var cachesPlain = (0 ..< config.decoderLayers).map { _ in WhisperLayerCache() }
    var hidden = model.model.decoder(
        tokens: prompt, startPosition: 0, encoderHidden: encoderHidden, caches: &cachesPlain)
    var logitsPlain = model.model.decoder.projectToVocab(hidden[0, -1])
    eval(logitsPlain)
    for step in 0 ..< 5 {
        let token = logitsPlain.argMax(axis: -1).asType(.int32).reshaped([1, 1])
        hidden = model.model.decoder(
            tokens: token, startPosition: 3 + step,
            encoderHidden: encoderHidden, caches: &cachesPlain)
        logitsPlain = model.model.decoder.projectToVocab(hidden[0, -1])
        eval(logitsPlain)
    }

    // compiled:同样的 prefill(共享逐字逻辑)+ 5 步编译 step
    var cachesCompiled = (0 ..< config.decoderLayers).map { _ in WhisperLayerCache() }
    hidden = model.model.decoder(
        tokens: prompt, startPosition: 0, encoderHidden: encoderHidden, caches: &cachesCompiled)
    var logitsCompiled = model.model.decoder.projectToVocab(hidden[0, -1])
    eval(logitsCompiled)
    let stepFn = model.makeCompiledDecodeStep()
    for step in 0 ..< 5 {
        let token = logitsCompiled.argMax(axis: -1).asType(.int32).reshaped([1, 1])
        logitsCompiled = model.decodeOneStepCompiled(
            token, caches: &cachesCompiled, position: 3 + step, compiledStep: stepFn)!
        eval(logitsCompiled)
    }
    let diff = max(abs(logitsPlain - logitsCompiled)).max().item(Float.self)
    #expect(diff < 1e-4)
    #expect(cachesCompiled[0].selfLen == cachesPlain[0].selfLen)
}
```

- [ ] **Step 2: 跑测试确认编译错误**

- [ ] **Step 3: 实现**

`WhisperModel` 新增(镜像 FireRed `makeCompiledDecodeStep`,`FireRedASR2Model.swift:904`):

```swift
/// Opt-in: run each greedy decode step as one compiled fixed-shape graph.
/// Off by default (FireRed's compiled step was a net loss on Mac and a win
/// on iPhone — measure before enabling). GPU only.
public var useCompiledDecodeStep = false

/// Number of leading entries in the compiled-step input/output layout
/// before the per-layer arrays (token, posRow, writeMask, attnMask).
private var compiledStepHeaderCount: Int { 4 }

/// Compile the whole decode step into a single fixed-shape graph.
/// Step-dependent values are passed as input arrays so the graph structure
/// is identical at every step (mirrors FireRedASR2's compiled step):
/// - `arrays[0]`: token `[1, 1]` int32
/// - `arrays[1]`: position-embedding row for the current position `[1, 1, dModel]`
/// - `arrays[2]`: write mask `[1, 1, maxT, 1]` bool (true at the write
///   position) — KV append becomes `MLX.where(writeMask, newK, keys)`
///   instead of a slice assignment whose bounds would re-trace the graph
/// - `arrays[3]`: additive attention mask `[1, 1, 1, maxT]` (0 at valid
///   positions, -1e9 beyond) — attention runs over the full buffer
/// - then per layer: self K, self V buffers and cross K/V
/// Outputs: `[logits] + updated K/V buffers per layer`.
func makeCompiledDecodeStep() -> ([MLXArray]) -> [MLXArray] {
    let n = config.decoderLayers
    let header = compiledStepHeaderCount
    return compile { [self] arrays in
        let token = arrays[0]
        let posRow = arrays[1]
        let writeMask = arrays[2]
        let attnMask = arrays[3]

        var h = model.decoder.embedTokens(token) + posRow
        var updated: [MLXArray] = []
        updated.reserveCapacity(2 * n)
        for index in 0 ..< n {
            let layer = model.decoder.layers[index]
            let keys = arrays[header + index]
            let values = arrays[header + n + index]
            let crossK = arrays[header + 2 * n + index]
            let crossV = arrays[header + 3 * n + index]

            var residual = h
            var x = layer.selfAttnLayerNorm(h)
            let (q, newK, newV) = layer.selfAttn.projectQKV(x)
            let keysOut = MLX.where(writeMask, newK, keys)
            let valuesOut = MLX.where(writeMask, newV, values)
            updated.append(keysOut)
            updated.append(valuesOut)
            let selfOut = MLXFast.scaledDotProductAttention(
                queries: q, keys: keysOut, values: valuesOut,
                scale: layer.selfAttn.scaling, mask: .array(attnMask))
            h = residual + layer.selfAttn.outProj(
                selfOut.transposed(0, 2, 1, 3).reshaped([1, 1, layer.selfAttn.embedDim]))

            residual = h
            x = layer.encoderAttnLayerNorm(h)
            let cq = layer.encoderAttn.qProj(x)
                .reshaped([1, 1, layer.encoderAttn.numHeads, layer.encoderAttn.headDim])
                .transposed(0, 2, 1, 3)
            let crossOut = MLXFast.scaledDotProductAttention(
                queries: cq, keys: crossK, values: crossV,
                scale: layer.encoderAttn.scaling, mask: .none)
            h = residual + layer.encoderAttn.outProj(
                crossOut.transposed(0, 2, 1, 3).reshaped([1, 1, layer.encoderAttn.embedDim]))

            residual = h
            x = layer.finalLayerNorm(h)
            h = residual + layer.fc2(gelu(layer.fc1(x)))
        }
        h = model.decoder.layerNorm(h)
        let logits = model.decoder.projectToVocab(h[0, -1])
        return [logits] + updated
    }
}

/// Run one compiled decode step; updates `caches` with the buffers returned
/// by the graph. Returns `nil` on any shape surprise (caller falls back to
/// the plain path).
func decodeOneStepCompiled(
    _ token: MLXArray,
    caches: inout [WhisperLayerCache],
    position: Int,
    compiledStep: ([MLXArray]) -> [MLXArray]
) -> MLXArray? {
    let n = config.decoderLayers
    let maxT = config.maxTargetPositions
    let decoder = model.decoder
    let posRow = decoder.embedPositions(MLXArray([Int32(position)])).expandedDimensions(axis: 0)
    let steps = MLXArray((0 ..< maxT).map(Int32.init))
    let writeMask = (steps .== Int32(position)).reshaped([1, 1, maxT, 1])
    let attnMask = MLX.where(
        steps .<= Int32(position), MLXArray(Float(0)), MLXArray(Float(-1e9))
    ).reshaped([1, 1, 1, maxT])

    var inputs: [MLXArray] = [token, posRow, writeMask, attnMask]
    inputs.reserveCapacity(compiledStepHeaderCount + 4 * n)
    for c in caches { inputs.append(c.selfKeys!) }
    for c in caches { inputs.append(c.selfValues!) }
    for c in caches { inputs.append(c.crossKeys!) }
    for c in caches { inputs.append(c.crossValues!) }

    let outputs = compiledStep(inputs)
    guard outputs.count == 1 + 2 * n else { return nil }
    for index in 0 ..< n {
        caches[index].selfKeys = outputs[1 + index]
        caches[index].selfValues = outputs[1 + n + index]
        caches[index].selfLen += 1
    }
    return outputs[0]
}
```

进程级编译闭包缓存(VAD 的 SIGILL 教训:`CompiledFunction` 析构与图拆除竞态,
条目进程级常驻;WhisperModel 实践上是长生命周期单例):

```swift
private final class WhisperCompiledStepCache: @unchecked Sendable {
    static let shared = WhisperCompiledStepCache()
    private let lock = NSLock()
    private var steps: [ObjectIdentifier: ([MLXArray]) -> [MLXArray]] = [:]

    func step(for model: WhisperModel) -> ([MLXArray]) -> [MLXArray] {
        let key = ObjectIdentifier(model)
        lock.lock()
        defer { lock.unlock() }
        if let cached = steps[key] { return cached }
        let compiled = model.makeCompiledDecodeStep()
        steps[key] = compiled
        return compiled
    }
}
```

greedy 循环接入(Task 2 的新循环内):循环前

```swift
let compiledStep = (useCompiledDecodeStep && Device.defaultDevice() == .gpu)
    ? WhisperCompiledStepCache.shared.step(for: self) : nil
var compiledStepActive = compiledStep != nil
```

循环尾部(替换 `hidden = model.decoder(...)` + `projectToVocab` 两行):

```swift
let position = promptIds.count + step
if compiledStepActive, let compiledStep {
    if let compiledLogits = decodeOneStepCompiled(
        tokenArr.reshaped([1, 1]), caches: &caches,
        position: position, compiledStep: compiledStep
    ) {
        logits = compiledLogits
    } else {
        compiledStepActive = false  // 一次性回退,后续步走 plain 路径
    }
}
if !compiledStepActive {
    hidden = model.decoder(
        tokens: tokenArr.reshaped([1, 1]),
        startPosition: position,
        encoderHidden: encoderHidden,
        caches: &caches
    )
    logits = model.decoder.projectToVocab(hidden[0, -1])
}
step += 1
```

(prefill/prompt 前向不变;cross-KV 在 prefill 时已写入 cache。)

- [ ] **Step 4: 跑 WhisperTests 确认通过**

- [ ] **Step 5: bench 对比(B2,开/关各一遍)**

bench 二进制需要透传开关:给 `tools/whisper-export/Sources/bench/main.swift` 加
`--compiled-step` flag,设置 `model.useCompiledDecodeStep = true`。

```bash
WHISPER_TIMING=1 .build/release/bench out-int8 ../../.scratch/whisper-bench-wavs b2-off-int8.jsonl
WHISPER_TIMING=1 .build/release/bench out-int8 ../../.scratch/whisper-bench-wavs b2-on-int8.jsonl --compiled-step
```

预期参照 FireRed:Mac 上可能负收益——若负,保留开关默认关、记录数据,不算失败。
文本必须与 base 逐字一致。汇报,等用户指示。

---

### Task 5: C — encoder compile()

**Files:**
- Modify: `Sources/MLXAudioSTT/Models/Whisper/WhisperModel.swift`(`encoderForward` + 进程级缓存)
- Test: `Tests/MLXAudioSTTTests.swift`(`WhisperTests` 追加)

- [ ] **Step 1: 写失败测试**

```swift
@Test func compiledEncoderMatchesEager() {
    let config = WhisperConfig(
        vocabSize: 128, numMelBins: 80, dModel: 64,
        encoderLayers: 2, encoderAttentionHeads: 4, encoderFfnDim: 128,
        maxSourcePositions: 16, decoderLayers: 2, decoderAttentionHeads: 4,
        decoderFfnDim: 128, maxTargetPositions: 32
    )
    MLXRandom.seed(13)
    let model = WhisperModel(config: config)
    eval(model)
    let features = MLXRandom.uniform([1, 80, 32])  // 32 帧 → conv stride 2 → 16
    let eager = model.model.encoder(features)
    let compiled = model.encoderForward(features)
    let diff = max(abs(eager - compiled)).max().item(Float.self)
    #expect(diff < 1e-4)
}
```

(Metal JIT 融合会改变浮点归约顺序,容差 1e-4,不要 bitwise。)

- [ ] **Step 2: 跑测试确认编译错误**

- [ ] **Step 3: 实现**

```swift
/// Process-wide cache of compiled encoder forwards. Releasing a
/// CompiledFunction can race graph teardown on a scheduler worker thread
/// (SIGILL in `ArrayDesc::~ArrayDesc`, seen with Silero VAD), so entries
/// live for the whole process; encoders are long-lived in practice.
private final class WhisperEncoderCompileCache: @unchecked Sendable {
    static let shared = WhisperEncoderCompileCache()
    private let lock = NSLock()
    private var forwards: [Int: (MLXArray) -> MLXArray] = [:]

    func forward(for encoder: WhisperEncoder, shape: [Int]) -> (MLXArray) -> MLXArray {
        let key = ObjectIdentifier(encoder).hashValue &* 31
            &+ shape.reduce(0) { $0 &* 31 &+ $1 }
        lock.lock()
        defer { lock.unlock() }
        if let cached = forwards[key] { return cached }
        let compiled = compile { [encoder] x in encoder(x) }
        forwards[key] = compiled
        return compiled
    }
}
```

`WhisperModel`:

```swift
/// Encoder forward, compiled on GPU. The input shape is always the fixed
/// 30 s window (`[1, nMels, 3000]`), so one trace is replayed for every
/// chunk; CPU falls back to eager (MLX has no CPU compile backend).
func encoderForward(_ features: MLXArray) -> MLXArray {
    guard Device.defaultDevice() == .gpu else { return model.encoder(features) }
    return WhisperEncoderCompileCache.shared
        .forward(for: model.encoder, shape: features.shape)(features)
}
```

`transcribeChunk` 里 `let encoderHidden = model.encoder(features)` 改为
`let encoderHidden = encoderForward(features)`。

- [ ] **Step 4: 跑 WhisperTests 确认通过**

- [ ] **Step 5: bench 对比(C 收益,看 enc 段)**

```bash
WHISPER_TIMING=1 .build/release/bench out-int8 ../../.scratch/whisper-bench-wavs c-int8.jsonl
WHISPER_TIMING=1 .build/release/bench mlx-community/whisper-medium-mlx ../../.scratch/whisper-bench-wavs c-fp32.jsonl
```

验收:文本逐字一致;enc 段耗时下降。汇报,等用户指示。

---

### Task 6: 汇总测量 + 文档 + 汇报

**Files:**
- Modify: `OPTIMIZATION_NOTES.md`(新增"十九、Whisper int8 基准的 A/B/C 优化"一节)
- Modify: `tools/whisper-export/README.md`(Benchmark results 表追加本轮数据)
- Create: `docs/superpowers/plans/2026-08-28-whisper-optimize-baseline.md`(已在 Task 1 创建,补全)

- [ ] **Step 1: 汇总数据表**

每个 Task 的 jsonl + TIMING stderr 汇总成一张表:配置(fp32/int8)× 优化
(base/A/B1/B2off/B2on/C)× (总 RTF、mel、enc、dec、文本是否逐字一致)。
核心问题:**int8 上减派发类优化(A/B)的相对收益是否大于 fp32**——给结论。

- [ ] **Step 2: 写 OPTIMIZATION_NOTES 新节**

结构沿用既有节(背景/做法/数据/坑/验证)。包含:基线重测值、三项各自收益、
负结果(若有)、int8 vs fp32 收益对比结论、固化的新测试清单。

- [ ] **Step 3: 更新 tools/whisper-export/README 的 Benchmark results 表**

- [ ] **Step 4: 全量回归**

```bash
xcodebuild test-without-building -scheme MLXAudio-Package -destination 'platform=macOS' \
  -skip-testing:'MLXAudioTests/SmokeTests' -parallel-testing-enabled NO CODE_SIGNING_ALLOWED=NO
```

- [ ] **Step 5: 向用户汇报全部数据与改动清单,等用户指示是否提交**

---

## Self-Review 记录

- Spec 覆盖:A(Task 2)、B 融合(Task 3)、B compile(Task 4)、C(Task 5)、
  int8 基线 + 双精度测量(Task 1/各 Task Step 5)、文档交付(Task 6)——全覆盖。
- 占位符:无;所有代码为完整可编译形态。
- 类型一致性:`drainTokenBlock` / `fuseDecoderSelfAttentionQKV` /
  `WhisperFusedSelfAttention.projectQKV` / `makeCompiledDecodeStep` /
  `decodeOneStepCompiled` / `encoderForward` / `WhisperCompiledStepCache` /
  `WhisperEncoderCompileCache` 在定义处与使用处签名一致。
- 已知风险(实现时注意):`argMax` 返回 dtype 依 MLX 版本为 int32/uint32,
  统一 `.asType(.int32)`;量化模型的 `embedTokens` 是 `QuantizedEmbedding`,
  编译图内含 dequant gather,MLX 支持;`WhisperQuantizedTiedEmbeddingTests`
  依赖 `decoder.embed_tokens` 路径,融合不改这个键。

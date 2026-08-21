import Foundation
import HuggingFace
@preconcurrency import MLX
import MLXAudioCore
import MLXNN

public struct SileroVADTimestamp: Sendable, Equatable {
    public let start: Int
    public let end: Int

    public init(start: Int, end: Int) {
        self.start = start
        self.end = end
    }
}

public struct SileroVADStreamingState: Sendable {
    public var lstmState: MLXArray?
    public var context: MLXArray
    public var sampleRate: Int

    public init(lstmState: MLXArray?, context: MLXArray, sampleRate: Int) {
        self.lstmState = lstmState
        self.context = context
        self.sampleRate = sampleRate
    }
}

public enum SileroVADError: Error, LocalizedError {
    case invalidRepositoryID(String)
    case unsupportedSampleRate(Int)
    case stateSampleRateMismatch(expected: Int, got: Int)
    case unexpectedChunkSize(expected: Int, got: Int)
    case insufficientReflectPadInput(samples: Int, pad: Int)

    public var errorDescription: String? {
        switch self {
        case .invalidRepositoryID(let r): return "Invalid repository ID: \(r)"
        case .unsupportedSampleRate(let s): return "Silero VAD supports 8000 Hz and 16000 Hz audio (got \(s))"
        case .stateSampleRateMismatch(let exp, let got):
            return "Streaming state is for \(exp) Hz, got \(got) Hz"
        case .unexpectedChunkSize(let exp, let got):
            return "Expected \(exp) samples per chunk, got \(got)"
        case .insufficientReflectPadInput(let s, let p):
            return "Reflect padding of \(p) requires more than \(p) samples (got \(s))"
        }
    }
}

/// Process-wide cache of compiled batched VAD steps, keyed by
/// `(ObjectIdentifier(branch), batch, windowCount)`. The branch is strongly
/// captured by the cached closure, so its address — and thus the cache key —
/// stays valid for the life of the entry.
///
/// A compiled step is traced once and replayed from the compile cache
/// afterwards, so steady-state batches skip graph construction entirely and
/// run as a few fused kernels. The cache deliberately lives for the whole
/// process: releasing a compiled function (`mlx_detail_compile_erase`) can
/// trip an MLX array refcount trap on a scheduler worker thread when it races
/// with graph teardown (observed as SIGILL in `ArrayDesc::~ArrayDesc`).
/// Entries pin their model's weights — acceptable here because VAD instances
/// are long-lived singletons in practice.
private final class CompiledStepCache: @unchecked Sendable {
    private let lock = NSLock()
    private var steps: [Int: (MLXArray, MLXArray) -> (MLXArray, MLXArray)] = [:]

    func step(
        for branch: SileroVADBranch, batch: Int, windowCount: Int
    ) -> (MLXArray, MLXArray) -> (MLXArray, MLXArray) {
        let key = ObjectIdentifier(branch).hashValue &* 31 &+ ((batch << 20) | windowCount)
        lock.lock()
        defer { lock.unlock() }
        if let cached = steps[key] { return cached }
        let compiled = compile { (windows: MLXArray, state: MLXArray) in
            branch(windows: windows, batch: batch, windowCount: windowCount, state: state)
        }
        steps[key] = compiled
        return compiled
    }
}

private func reflectPadRight(_ x: MLXArray, pad: Int) -> MLXArray {    if pad <= 0 { return x }
    let n = x.dim(-1)
    precondition(n > pad, "reflect pad needs more than \(pad) samples (got \(n))")
    let indices = MLXArray(Array(stride(from: Int32(n - 2), to: Int32(n - pad - 2), by: -1)))
    let reflected = take(x, indices, axis: -1)
    return concatenated([x, reflected], axis: -1)
}

private final class SileroVADBranch: Module {
    let config: SileroVADBranchConfig

    @ModuleInfo(key: "stft_conv") var stftConv: Conv1d
    @ModuleInfo(key: "conv1") var conv1: Conv1d
    @ModuleInfo(key: "conv2") var conv2: Conv1d
    @ModuleInfo(key: "conv3") var conv3: Conv1d
    @ModuleInfo(key: "conv4") var conv4: Conv1d
    @ModuleInfo(key: "lstm") var lstm: LSTM
    @ModuleInfo(key: "final_conv") var finalConv: Conv1d

    init(_ config: SileroVADBranchConfig) {
        self.config = config
        self._stftConv.wrappedValue = Conv1d(
            inputChannels: 1, outputChannels: config.cutoff * 2,
            kernelSize: config.filterLength, stride: config.hopLength,
            padding: 0, bias: false
        )
        self._conv1.wrappedValue = Conv1d(
            inputChannels: config.cutoff, outputChannels: 128,
            kernelSize: 3, padding: 1
        )
        self._conv2.wrappedValue = Conv1d(
            inputChannels: 128, outputChannels: 64,
            kernelSize: 3, stride: 2, padding: 1
        )
        self._conv3.wrappedValue = Conv1d(
            inputChannels: 64, outputChannels: 64,
            kernelSize: 3, stride: 2, padding: 1
        )
        self._conv4.wrappedValue = Conv1d(
            inputChannels: 64, outputChannels: 128,
            kernelSize: 3, padding: 1
        )
        self._lstm.wrappedValue = LSTM(inputSize: 128, hiddenSize: 128)
        self._finalConv.wrappedValue = Conv1d(
            inputChannels: 128, outputChannels: 1,
            kernelSize: 1
        )
    }

    func callAsFunction(_ x: MLXArray, state: MLXArray?) -> (MLXArray, MLXArray) {
        var x = x
        if x.ndim == 1 { x = x[.newAxis, 0...] }

        let (hidden, cell) = splitState(state)
        x = reflectPadRight(x, pad: config.pad)
        x = stftConv(x[.ellipsis, .newAxis])
        let real = x[.ellipsis, 0 ..< config.cutoff]
        let imag = x[.ellipsis, config.cutoff ..< (config.cutoff * 2)]
        x = sqrt(real * real + imag * imag)

        // NB: plain maximum(x, 0), not MLXNN.relu — MLXNN.relu is wrapped in
        // compile(), and iOS builds of MLX have no CPU compiler backend
        // ("[Compiled::eval_cpu] CPU compilation not supported"), which broke
        // CPU-stream VAD on device.
        x = maximum(conv1(x), 0)
        x = maximum(conv2(x), 0)
        x = maximum(conv3(x), 0)
        x = maximum(conv4(x), 0)

        let (hSeq, cSeq) = lstm(x, hidden: hidden, cell: cell)
        let lastH = hSeq[0..., -1, 0...]
        let lastC = cSeq[0..., -1, 0...]
        let newState = stacked([lastH, lastC], axis: 0)

        var out = maximum(hSeq, 0)
        out = sigmoid(finalConv(out))
        let prob = mean(out.squeezed(axis: -1), axis: 1, keepDims: true)
        return (prob, newState)
    }

    /// Batched multi-window forward used by `predictProba`.
    ///
    /// The conv stack reduces each window to a single frame, so W windows can
    /// be reshaped into one LSTM sequence of length W — windows are strictly
    /// ordered, which is exactly the recurrence the sequential path computes.
    /// This turns W separate graph builds/dispatches into one.
    ///
    /// - Parameters:
    ///   - windows: stacked windows of shape `(N*W, contextSize + chunkSize)`
    ///   - batch: leading batch size N of the audio the windows came from
    ///   - windowCount: number of windows W
    /// - Returns: per-window probabilities `(N, W)` and the new LSTM state.
    func callAsFunction(
        windows: MLXArray, batch: Int, windowCount: Int, state: MLXArray?
    ) -> (MLXArray, MLXArray) {
        var x = windows
        x = reflectPadRight(x, pad: config.pad)
        x = stftConv(x[.ellipsis, .newAxis])
        let real = x[.ellipsis, 0 ..< config.cutoff]
        let imag = x[.ellipsis, config.cutoff ..< (config.cutoff * 2)]
        x = sqrt(real * real + imag * imag)

        x = maximum(conv1(x), 0)
        x = maximum(conv2(x), 0)
        x = maximum(conv3(x), 0)
        x = maximum(conv4(x), 0)  // (N*W, 1, 128)

        // Window i of batch element n sits at row n*W+i, so this reshape puts
        // windows in time order on the sequence axis. The feature width is
        // conv4's outputChannels (128 for both branches), not cutoff-derived.
        x = x.reshaped([batch, windowCount, 128])

        let (hidden, cell) = splitState(state)
        let (hSeq, cSeq) = lstm(x, hidden: hidden, cell: cell)
        let lastH = hSeq[0..., -1, 0...]
        let lastC = cSeq[0..., -1, 0...]
        let newState = stacked([lastH, lastC], axis: 0)

        var out = maximum(hSeq, 0)
        out = sigmoid(finalConv(out))  // (N, W, 1); one frame per window
        return (out.squeezed(axis: -1), newState)
    }

    private func splitState(_ s: MLXArray?) -> (MLXArray?, MLXArray?) {
        guard let s else { return (nil, nil) }
        precondition(s.ndim == 3 && s.dim(0) == 2, "expected state shape (2, batch, 128)")
        return (s[0], s[1])
    }
}

public final class SileroVAD: Module {
    public let config: SileroVADConfig
    fileprivate let branch16k: SileroVADBranch
    fileprivate let branch8k: SileroVADBranch

    /// Process-wide compiled batched-step cache (see `compiledStep(for:…)`).
    private static let compiledStepCache = CompiledStepCache()

    private static func compiledStep(
        for branch: SileroVADBranch, batch: Int, windowCount: Int
    ) -> (MLXArray, MLXArray) -> (MLXArray, MLXArray) {
        compiledStepCache.step(for: branch, batch: batch, windowCount: windowCount)
    }

    public init(_ config: SileroVADConfig) {
        self.config = config
        self.branch16k = SileroVADBranch(config.branch16k)
        self.branch8k = SileroVADBranch(config.branch8k)
    }

    private func branch(forSampleRate sr: Int) throws -> SileroVADBranch {
        switch sr {
        case 16000: return branch16k
        case 8000: return branch8k
        default: throw SileroVADError.unsupportedSampleRate(sr)
        }
    }

    public func callAsFunction(
        _ x: MLXArray,
        state: MLXArray? = nil,
        sampleRate: Int = 16000
    ) throws -> (MLXArray, MLXArray) {
        let b = try branch(forSampleRate: sampleRate)
        return b(x, state: state)
    }

    public func initialState(batchSize: Int = 1, sampleRate: Int = 16000) throws -> SileroVADStreamingState {
        let b = try branch(forSampleRate: sampleRate)
        let context = MLXArray.zeros([batchSize, b.config.contextSize])
        return SileroVADStreamingState(lstmState: nil, context: context, sampleRate: sampleRate)
    }

    public func feed(
        chunk: MLXArray,
        state: SileroVADStreamingState? = nil,
        sampleRate: Int = 16000
    ) throws -> (MLXArray, SileroVADStreamingState) {
        let b = try branch(forSampleRate: sampleRate)
        var c = chunk
        if c.ndim == 1 { c = c[.newAxis, 0...] }
        if c.dim(-1) != b.config.chunkSize {
            throw SileroVADError.unexpectedChunkSize(expected: b.config.chunkSize, got: c.dim(-1))
        }

        var st = try state ?? initialState(batchSize: c.dim(0), sampleRate: sampleRate)
        if st.sampleRate != sampleRate {
            throw SileroVADError.stateSampleRateMismatch(expected: st.sampleRate, got: sampleRate)
        }

        let window = concatenated([st.context, c], axis: -1)
        let (prob, lstmState) = b(window, state: st.lstmState)
        let newContext = c[0..., (c.dim(-1) - b.config.contextSize)...]
        st = SileroVADStreamingState(lstmState: lstmState, context: newContext, sampleRate: sampleRate)
        return (prob, st)
    }

    public func predictProba(
        _ audio: MLXArray,
        sampleRate: Int = 16000,
        evalEvery: Int = 16,
        windowBatch: Int = 1024
    ) throws -> MLXArray {
        let b = try branch(forSampleRate: sampleRate)
        let cs = b.config.chunkSize
        let ctx = b.config.contextSize
        var a = audio
        let originalNDim = a.ndim
        if originalNDim == 1 { a = a[.newAxis, 0...] }

        if a.dim(-1) == 0 {
            return originalNDim == 1
                ? MLXArray.zeros([0])
                : MLXArray.zeros([a.dim(0), 0])
        }

        let pad = (cs - a.dim(-1) % cs) % cs
        if pad > 0 {
            a = padded(a, widths: [.init((0, 0)), .init((0, pad))])
        }
        let preCtx = MLXArray.zeros([a.dim(0), ctx])
        a = concatenated([preCtx, a], axis: -1)

        var outputs: [MLXArray] = []
        var state: MLXArray? = nil

        if windowBatch <= 1 {
            // Sequential path: one graph build/dispatch per window.
            var step = 0
            var pos = ctx
            while pos < a.dim(-1) {
                let window = a[0..., (pos - ctx) ..< (pos + cs)]
                let (out, newState) = b(window, state: state)
                outputs.append(out)
                state = newState
                step += 1
                pos += cs
                if step % evalEvery == 0 {
                    asyncEval([out, newState])
                }
            }
            if !outputs.isEmpty, outputs.count % evalEvery != 0 {
                asyncEval([outputs.last!, state!])
            }
        } else {
            // Batched path: W windows per graph. Same math — the conv stack
            // reduces each window to one frame and the LSTM consumes the
            // windows as a time sequence — but orders of magnitude fewer
            // graph builds and GPU dispatches (long-audio VAD was ~1.2 ms per
            // 512-sample window, dominated by dispatch overhead).
            //
            // Two further overheads are removed here:
            // - Window extraction used to create one slice node per window
            //   (~1k nodes per batch); a single gather with a precomputed
            //   index matrix does the same in ~4 nodes.
            // - On GPU the per-batch step is wrapped in compile(): the LSTM
            //   unroll is traced once and replayed from the compile cache, so
            //   steady-state batches skip graph construction entirely and run
            //   as a few fused kernels.
            let n = a.dim(0)
            let nWindows = (a.dim(-1) - ctx) / cs
            let winLen = ctx + cs
            let useCompile = Device.defaultDevice() == .gpu

            // Window w starts at w*cs in `a` (the pre-context is already
            // prepended), so row i of the index matrix is i*cs + [0..<winLen).
            let maxBatch = min(windowBatch, nWindows)
            let rowStarts = MLXArray(stride(from: 0, to: maxBatch * cs, by: cs).map(Int32.init))
            let inRow = MLXArray((0 ..< winLen).map(Int32.init))
            let baseIndices = rowStarts[0..., .newAxis] + inRow[.newAxis, 0...]  // (maxBatch, winLen)
            let maxIndex = Int32(a.dim(-1) - 1)

            var w = 0
            while w < nWindows {
                let bs = min(windowBatch, nWindows - w)
                // Compiled steps have a fixed input shape: pad the final
                // partial batch (gather is clamped, extra probs are dropped,
                // and the polluted LSTM state is never used afterwards).
                let effBs = useCompile ? maxBatch : bs
                var indices = baseIndices[0 ..< effBs] + Int32(w * cs)
                indices = minimum(indices, maxIndex)
                let windows = take(a, indices.reshaped([-1]), axis: -1)
                    .reshaped([n, effBs, winLen])
                    .reshaped([n * effBs, winLen])

                let out: MLXArray
                if useCompile {
                    let step = Self.compiledStep(for: b, batch: n, windowCount: effBs)
                    // A zero LSTM state is bit-identical to the nil state
                    // (addMM with a zero hidden adds exactly 0, and
                    // sigmoid(f)*0 + i*g == i*g), which keeps the compiled
                    // signature uniform across batches.
                    let stateIn = state ?? MLXArray.zeros([2, n, 128])
                    let (stepOut, newState) = step(windows, stateIn)
                    out = bs == effBs ? stepOut : stepOut[0..., 0 ..< bs]
                    if bs == effBs { state = newState }
                } else {
                    let (stepOut, newState) = b(
                        windows: windows, batch: n, windowCount: bs, state: state
                    )
                    out = stepOut
                    state = newState
                }
                outputs.append(out)
                if !useCompile {
                    asyncEval(state.map { [out, $0] } ?? [out])
                }
                w += bs
            }
        }

        var probs = concatenated(outputs, axis: 1)
        if originalNDim == 1 {
            probs = probs[0]
        }
        return probs
    }

    public func getSpeechTimestamps(
        _ audio: MLXArray,
        sampleRate: Int = 16000,
        threshold: Float? = nil,
        minSpeechDurationMs: Int? = nil,
        minSilenceDurationMs: Int? = nil,
        speechPadMs: Int? = nil
    ) throws -> [SileroVADTimestamp] {
        let probs = try predictProba(audio, sampleRate: sampleRate)
        eval(probs)
        let audioLen = audio.ndim == 1 ? audio.dim(0) : audio.dim(-1)
        return SileroVAD.probsToTimestamps(
            probs,
            audioLen: audioLen,
            sampleRate: sampleRate,
            threshold: threshold ?? config.threshold,
            minSpeechDurationMs: minSpeechDurationMs ?? config.minSpeechDurationMs,
            minSilenceDurationMs: minSilenceDurationMs ?? config.minSilenceDurationMs,
            speechPadMs: speechPadMs ?? config.speechPadMs
        )
    }

    public static func probsToTimestamps(
        _ probabilities: MLXArray,
        audioLen: Int,
        sampleRate: Int,
        threshold: Float,
        minSpeechDurationMs: Int,
        minSilenceDurationMs: Int,
        speechPadMs: Int
    ) -> [SileroVADTimestamp] {
        let probsRow = probabilities.ndim == 2 ? probabilities[0] : probabilities
        let probs = probsRow.asArray(Float.self)
        let chunkSize = sampleRate == 16000 ? 512 : 256
        let minSpeechSamples = Float(sampleRate) * Float(minSpeechDurationMs) / 1000
        let minSilenceSamples = Float(sampleRate) * Float(minSilenceDurationMs) / 1000
        let speechPadSamples = Int(Float(sampleRate) * Float(speechPadMs) / 1000)
        let negThreshold = max(threshold - 0.15, 0.01)

        struct Run { var start: Int; var end: Int }
        var speeches: [Run] = []
        var triggered = false
        var currentStart = 0
        var tempEnd = 0

        for (idx, p) in probs.enumerated() {
            let chunkStart = idx * chunkSize
            if p >= threshold && !triggered {
                triggered = true
                currentStart = chunkStart
                tempEnd = 0
                continue
            }
            if triggered && p >= threshold {
                tempEnd = 0
                continue
            }
            if triggered && p < negThreshold {
                if tempEnd == 0 { tempEnd = chunkStart }
                if Float(chunkStart - tempEnd) >= minSilenceSamples {
                    if Float(tempEnd - currentStart) >= minSpeechSamples {
                        speeches.append(Run(start: currentStart, end: tempEnd))
                    }
                    triggered = false
                    tempEnd = 0
                }
            }
        }
        if triggered {
            let end = min(audioLen, probs.count * chunkSize)
            if Float(end - currentStart) >= minSpeechSamples {
                speeches.append(Run(start: currentStart, end: end))
            }
        }

        var padded: [Run] = []
        for s in speeches {
            let start = max(0, s.start - speechPadSamples)
            let end = min(audioLen, s.end + speechPadSamples)
            if !padded.isEmpty, start <= padded[padded.count - 1].end {
                padded[padded.count - 1].end = max(padded[padded.count - 1].end, end)
            } else {
                padded.append(Run(start: start, end: end))
            }
        }
        return padded.map { SileroVADTimestamp(start: $0.start, end: $0.end) }
    }

    public static func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        for (k, v) in weights {
            if k.hasPrefix("val_") { continue }
            var key = k
            if key.hasPrefix("vad_16k.") {
                key = "branch16k." + String(key.dropFirst("vad_16k.".count))
            } else if key.hasPrefix("vad_8k.") {
                key = "branch8k." + String(key.dropFirst("vad_8k.".count))
            }
            out[key] = v
        }
        return out
    }

    public static func fromPretrained(_ repoId: String) async throws -> SileroVAD {
        guard let repoID = Repo.ID(rawValue: repoId) else {
            throw SileroVADError.invalidRepositoryID(repoId)
        }
        let modelURL = try await ModelUtils.resolveOrDownloadModel(
            repoID: repoID,
            requiredExtension: "safetensors"
        )
        return try fromModelDirectory(modelURL)
    }

    public static func fromModelDirectory(_ modelURL: URL) throws -> SileroVAD {
        let configURL = modelURL.appendingPathComponent("config.json")
        let configData = try Data(contentsOf: configURL)
        let config = try JSONDecoder().decode(SileroVADConfig.self, from: configData)

        let model = SileroVAD(config)
        let weightFiles = try FileManager.default.contentsOfDirectory(
            at: modelURL,
            includingPropertiesForKeys: nil
        ).filter { $0.pathExtension == "safetensors" }
        var allWeights: [String: MLXArray] = [:]
        for url in weightFiles {
            let w = try MLX.loadArrays(url: url)
            for (k, v) in w { allWeights[k] = v }
        }
        let sanitized = sanitize(weights: allWeights)
        let parameters = ModuleParameters.unflattened(sanitized)
        try model.update(parameters: parameters, verify: [.all])
        eval(model)
        return model
    }
}

import Foundation
import HuggingFace
import MLX
import MLXFast
import MLXNN
import MLXAudioCore
import MLXLMCommon

/// Process-wide cache of compiled decode steps, keyed by model instance.
/// Releasing a CompiledFunction (`mlx_detail_compile_erase`) can race graph
/// teardown on a scheduler worker thread (observed as SIGILL in
/// `ArrayDesc::~ArrayDesc` with Silero VAD), so entries live for the whole
/// process; STT models are long-lived singletons in practice.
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

/// Process-wide cache of compiled encoder forwards — same lifetime rationale
/// as `WhisperCompiledStepCache`. The encoder input shape is always the
/// fixed 30 s window, so one trace per model is replayed for every chunk.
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

public final class WhisperModel: Module, STTGenerationModel {
    public let config: WhisperConfig
    public let generationConfig: WhisperGenerationConfig?

    @ModuleInfo(key: "model") var model: WhisperSubmodels

    private var tokenizer: WhisperTokenizer?

    /// Opt-in: run each greedy decode step as one compiled fixed-shape graph
    /// (GPU only). Off by default — FireRedASR2's compiled step was a net
    /// loss on Mac and a win on iPhone, so measure before enabling.
    public var useCompiledDecodeStep = false

    public init(config: WhisperConfig, generationConfig: WhisperGenerationConfig? = nil) {
        self.config = config
        self.generationConfig = generationConfig
        self._model.wrappedValue = WhisperSubmodels(config: config)
    }

    public var defaultGenerationParameters: STTGenerateParameters {
        STTGenerateParameters(
            maxTokens: config.maxTargetPositions - 16,
            temperature: 0.0,
            topP: 1.0,
            topK: 0,
            verbose: false,
            language: nil,
            chunkDuration: Float(WhisperAudioConfig.chunkLengthSeconds),
            minChunkDuration: 0.1,
            repetitionPenalty: 1.0,
            repetitionContextSize: 32
        )
    }

    public func generate(
        audio: MLXArray,
        generationParameters: STTGenerateParameters
    ) -> STTOutput {
        let startTime = Date()
        let mono = audio.ndim > 1 ? audio.mean(axis: -1) : audio
        let chunks = chunkAudioFor30sWindows(mono)

        var allText: [String] = []
        var allSegments: [[String: Any]] = []
        var totalPromptTokens = 0
        var totalGenerationTokens = 0
        var detectedLanguage: String? = nil

        for (index, chunk) in chunks.enumerated() {
            if generationParameters.verbose {
                let endSeconds = chunk.offsetSeconds + Float(chunk.audio.dim(0)) / Float(WhisperAudioConfig.sampleRate)
                print("[Whisper] chunk \(index + 1)/\(chunks.count) \(String(format: "%.1f", chunk.offsetSeconds))s..\(String(format: "%.1f", endSeconds))s")
            }
            let (text, promptTokens, generationTokens, lang) = transcribeChunk(
                audio: chunk.audio,
                generationParameters: generationParameters
            )
            totalPromptTokens += promptTokens
            totalGenerationTokens += generationTokens
            if detectedLanguage == nil { detectedLanguage = lang }

            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                allText.append(trimmed)
                let endSeconds = Double(chunk.offsetSeconds) + Double(chunk.audio.dim(0)) / Double(WhisperAudioConfig.sampleRate)
                allSegments.append([
                    "text": trimmed,
                    "start": Double(chunk.offsetSeconds),
                    "end": endSeconds
                ])
            }
        }

        let elapsed = Date().timeIntervalSince(startTime)
        let combined = allText.joined(separator: " ")

        return STTOutput(
            text: combined,
            segments: allSegments.isEmpty ? nil : allSegments,
            language: detectedLanguage ?? generationParameters.language,
            promptTokens: totalPromptTokens,
            generationTokens: totalGenerationTokens,
            totalTokens: totalPromptTokens + totalGenerationTokens,
            promptTps: elapsed > 0 ? Double(totalPromptTokens) / elapsed : 0,
            generationTps: elapsed > 0 ? Double(totalGenerationTokens) / elapsed : 0,
            totalTime: elapsed,
            peakMemoryUsage: Double(Memory.peakMemory) / 1e9
        )
    }

    public func generateStream(
        audio: MLXArray,
        generationParameters: STTGenerateParameters
    ) -> AsyncThrowingStream<STTGeneration, Error> {
        AsyncThrowingStream { continuation in
            let startTime = Date()
            let mono = audio.ndim > 1 ? audio.mean(axis: -1) : audio
            let chunks = chunkAudioFor30sWindows(mono)

            var allText: [String] = []
            var allSegments: [[String: Any]] = []
            var totalPromptTokens = 0
            var totalGenerationTokens = 0
            var detectedLanguage: String? = nil

            for (index, chunk) in chunks.enumerated() {
                if generationParameters.verbose {
                    let endSeconds = chunk.offsetSeconds + Float(chunk.audio.dim(0)) / Float(WhisperAudioConfig.sampleRate)
                    print("[Whisper] chunk \(index + 1)/\(chunks.count) \(String(format: "%.1f", chunk.offsetSeconds))s..\(String(format: "%.1f", endSeconds))s")
                }

                let (text, promptTokens, generationTokens, lang) = transcribeChunk(
                    audio: chunk.audio,
                    generationParameters: generationParameters,
                    onTokenDelta: { delta in
                        if !delta.isEmpty {
                            continuation.yield(.token(delta))
                        }
                    }
                )
                totalPromptTokens += promptTokens
                totalGenerationTokens += generationTokens
                if detectedLanguage == nil { detectedLanguage = lang }

                let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty {
                    allText.append(trimmed)
                    let endSeconds = Double(chunk.offsetSeconds) + Double(chunk.audio.dim(0)) / Double(WhisperAudioConfig.sampleRate)
                    allSegments.append([
                        "text": trimmed,
                        "start": Double(chunk.offsetSeconds),
                        "end": endSeconds
                    ])
                }
            }

            let elapsed = Date().timeIntervalSince(startTime)
            let combined = allText.joined(separator: " ")

            let output = STTOutput(
                text: combined,
                segments: allSegments.isEmpty ? nil : allSegments,
                language: detectedLanguage ?? generationParameters.language,
                promptTokens: totalPromptTokens,
                generationTokens: totalGenerationTokens,
                totalTokens: totalPromptTokens + totalGenerationTokens,
                promptTps: elapsed > 0 ? Double(totalPromptTokens) / elapsed : 0,
                generationTps: elapsed > 0 ? Double(totalGenerationTokens) / elapsed : 0,
                totalTime: elapsed,
                peakMemoryUsage: Double(Memory.peakMemory) / 1e9
            )
            continuation.yield(.result(output))
            continuation.finish()
        }
    }

    // MARK: - Chunking

    private struct AudioChunk {
        let audio: MLXArray
        let offsetSeconds: Float
    }

    private func chunkAudioFor30sWindows(_ audio: MLXArray) -> [AudioChunk] {
        let sampleRate = WhisperAudioConfig.sampleRate
        let windowSamples = WhisperAudioConfig.chunkLengthSamples
        let totalSamples = audio.dim(0)
        if totalSamples <= windowSamples {
            return [AudioChunk(audio: audio, offsetSeconds: 0)]
        }

        var chunks: [AudioChunk] = []
        var start = 0
        while start < totalSamples {
            let end = min(start + windowSamples, totalSamples)
            let slice = audio[start..<end]
            chunks.append(AudioChunk(audio: slice, offsetSeconds: Float(start) / Float(sampleRate)))
            start = end
        }
        return chunks
    }

    // MARK: - Single-chunk transcription

    private func transcribeChunk(
        audio: MLXArray,
        generationParameters: STTGenerateParameters,
        onTokenDelta: ((String) -> Void)? = nil
    ) -> (text: String, promptTokens: Int, generationTokens: Int, language: String?) {
        guard let tokenizer else {
            fatalError("WhisperTokenizer not loaded — call fromPretrained / fromDirectory before generate.")
        }
        let timingEnabled = ProcessInfo.processInfo.environment["WHISPER_TIMING"] != nil
        let t0 = CFAbsoluteTimeGetCurrent()
        let features = WhisperAudio.encoderFeatures(audio: audio, nMels: config.numMelBins)
        let t1 = CFAbsoluteTimeGetCurrent()
        let encoderHidden = encoderForward(features)
        // One sync per chunk buys a clean encoder/decode timing split.
        eval(encoderHidden)
        let t2 = CFAbsoluteTimeGetCurrent()

        var caches = (0..<config.decoderLayers).map { _ in WhisperLayerCache() }
        // Official Whisper behaviour: when no language is requested, detect it
        // by running the decoder on [SOT] alone and taking the argmax over the
        // language tokens. Without a language token in the prompt the model
        // drifts into arbitrary scripts on some inputs.
        var promptLanguage = generationParameters.language
        if promptLanguage == nil, tokenizer.isMultilingual {
            promptLanguage = detectLanguage(encoderHidden: encoderHidden)
        }
        let promptIds = tokenizer.buildPromptTokens(
            language: promptLanguage,
            task: "transcribe"
        )

        let promptArray = MLXArray(promptIds.map(Int32.init)).expandedDimensions(axis: 0)
        var hidden = model.decoder(
            tokens: promptArray,
            startPosition: 0,
            encoderHidden: encoderHidden,
            caches: &caches
        )
        var logits = model.decoder.projectToVocab(hidden[0, -1])
        asyncEval(logits)

        var generated: [Int] = []
        // Decode-and-diff: re-decode the full token list each step and emit only
        // the new suffix, so multi-token UTF-8 sequences stream cleanly.
        var previousText = ""
        let beginSuppress = generationConfig?.beginSuppressTokens ?? [tokenizer.endOfTextId]
        let suppress = generationConfig?.suppressTokens ?? []

        // Suppression masks are constant for the whole chunk; build them once
        // instead of allocating a vocab-length mask on every decode step.
        let vocabLength = logits.dim(-1)
        let stepMask: MLXArray? = suppress.isEmpty && tokenizer.timestampBeginId >= vocabLength
            ? nil
            : Self.suppressionMask(
                length: vocabLength, ids: suppress, fromIndex: tokenizer.timestampBeginId)
        let firstStepMask: MLXArray? = Self.suppressionMask(
            length: vocabLength, ids: suppress + beginSuppress, fromIndex: tokenizer.timestampBeginId)

        let maxTokens = max(
            1,
            min(
                generationParameters.maxTokens,
                config.maxTargetPositions - promptIds.count - 1
            )
        )

        if generationParameters.temperature <= 0 {
            // Greedy with in-graph token feedback: the argmax stays on device
            // and feeds the next step directly; the host syncs once per block
            // to check EOT and collect text. Every per-token `.item()` drains
            // the GPU pipeline; block sync removes that. Side effect:
            // streaming deltas arrive per block (K tokens), not per token.
            let feedbackBlock = 8
            var pending: [MLXArray] = []
            pending.reserveCapacity(feedbackBlock)
            var finished = false

            // Opt-in fixed-shape compiled decode step (GPU only). Off by
            // default — measure before enabling (see OPTIMIZATION_NOTES).
            let compiledStep = (useCompiledDecodeStep && Device.defaultDevice() == .gpu)
                ? WhisperCompiledStepCache.shared.step(for: self) : nil
            var compiledStepActive = compiledStep != nil

            var step = 0
            while step < maxTokens {
                var stepLogits = logits
                if step == 0 {
                    if let firstStepMask { stepLogits = stepLogits + firstStepMask }
                } else if let stepMask {
                    stepLogits = stepLogits + stepMask
                }

                // argMax's dtype differs across MLX versions; normalize for
                // the embedding lookup.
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
                            let delta: String
                            if textSoFar.hasPrefix(previousText) {
                                delta = String(textSoFar.dropFirst(previousText.count))
                            } else {
                                delta = textSoFar
                            }
                            onTokenDelta(delta)
                            previousText = textSoFar
                        }
                    }
                    if generated.count % 256 < feedbackBlock { Memory.clearCache() }
                    if finished { break }
                }

                let position = promptIds.count + step
                if compiledStepActive, let compiledStep {
                    if let compiledLogits = decodeOneStepCompiled(
                        tokenArr.reshaped([1, 1]), caches: &caches,
                        position: position, compiledStep: compiledStep
                    ) {
                        logits = compiledLogits
                    } else {
                        // One-shot fallback: later steps use the plain path.
                        compiledStepActive = false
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
            }
        } else {
            for step in 0..<maxTokens {
                var stepLogits = logits
                if step == 0 {
                    if let firstStepMask { stepLogits = stepLogits + firstStepMask }
                } else if let stepMask {
                    stepLogits = stepLogits + stepMask
                }

                let nextToken = sample(stepLogits, temperature: generationParameters.temperature)
                if nextToken == tokenizer.endOfTextId { break }
                generated.append(nextToken)

                if let onTokenDelta {
                    let textSoFar = tokenizer.decode(tokens: generated)
                    if textSoFar != previousText {
                        let delta: String
                        if textSoFar.hasPrefix(previousText) {
                            delta = String(textSoFar.dropFirst(previousText.count))
                        } else {
                            delta = textSoFar
                        }
                        onTokenDelta(delta)
                        previousText = textSoFar
                    }
                }

                let position = promptIds.count + step
                let tokenArray = MLXArray([Int32(nextToken)]).expandedDimensions(axis: 0)
                hidden = model.decoder(
                    tokens: tokenArray,
                    startPosition: position,
                    encoderHidden: encoderHidden,
                    caches: &caches
                )
                logits = model.decoder.projectToVocab(hidden[0, -1])
                eval(logits)
                if generated.count % 256 == 0 {
                    Memory.clearCache()
                }
            }
        }

        if timingEnabled {
            let t3 = CFAbsoluteTimeGetCurrent()
            let line = String(
                format: "TIMING chunk: mel=%.3fs enc=%.3fs dec=%.3fs tokens=%d\n",
                t1 - t0, t2 - t1, t3 - t2, generated.count)
            FileHandle.standardError.write(line.data(using: .utf8)!)
        }

        let text = tokenizer.decode(tokens: generated)
        // The language token sits at prompt index 1 for multilingual models.
        var language: String? = nil
        if tokenizer.isMultilingual, promptIds.count > 1 {
            let langTokenId = promptIds[1]
            for (code, id) in tokenizer.languageToId where id == langTokenId {
                language = code
                break
            }
        }
        return (text, promptIds.count, generated.count, language)
    }

    /// Official Whisper-style language detection: run the decoder on `[SOT]`
    /// alone and take the argmax over the language token logits.
    private func detectLanguage(encoderHidden: MLXArray) -> String? {
        guard let tokenizer, tokenizer.isMultilingual, !tokenizer.languageToId.isEmpty else {
            return nil
        }
        var caches = (0..<config.decoderLayers).map { _ in WhisperLayerCache() }
        let sot = MLXArray([Int32(tokenizer.startOfTranscriptId)]).expandedDimensions(axis: 0)
        let hidden = model.decoder(
            tokens: sot,
            startPosition: 0,
            encoderHidden: encoderHidden,
            caches: &caches
        )
        let logits = model.decoder.projectToVocab(hidden[0, -1]).squeezed()
        let entries = tokenizer.languageToId.sorted { $0.value < $1.value }
        let langIds = MLXArray(entries.map { Int32($0.value) })
        let best = logits.take(langIds).argMax().item(Int.self)
        return entries[best].key
    }

    private func sample(_ logits: MLXArray, temperature: Float) -> Int {
        let logits1D = logits.ndim > 1 ? logits.squeezed() : logits
        if temperature <= 0 {
            return logits1D.argMax(axis: -1).item(Int.self)
        }
        let scaled = (logits1D / temperature).expandedDimensions(axis: 0)
        return categorical(scaled).item(Int.self)
    }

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

    // MARK: - Compiled decode step (opt-in)

    /// Encoder forward, compiled on GPU. The input shape is always the fixed
    /// 30 s window, so one trace is replayed for every chunk; CPU falls back
    /// to eager (MLX has no CPU compile backend).
    func encoderForward(_ features: MLXArray) -> MLXArray {
        guard Device.defaultDevice() == .gpu else { return model.encoder(features) }
        return WhisperEncoderCompileCache.shared
            .forward(for: model.encoder, shape: features.shape)(features)
    }

    /// Number of leading entries in the compiled-step input layout before the
    /// per-layer arrays (token, posRow, writeMask, attnMask).
    private var compiledStepHeaderCount: Int { 4 }

    /// Compile the whole decode step into a single fixed-shape graph.
    /// Step-dependent values are passed as input arrays so the graph
    /// structure is identical at every step (mirrors FireRedASR2's compiled
    /// step):
    /// - `arrays[0]`: token `[1, 1]` int32
    /// - `arrays[1]`: position-embedding row for the current position
    ///   `[1, 1, dModel]`
    /// - `arrays[2]`: write mask `[1, 1, maxT, 1]` bool (true at the write
    ///   position) — KV append becomes `MLX.where(writeMask, newK, keys)`
    ///   instead of a slice assignment whose bounds would re-trace the graph
    /// - `arrays[3]`: additive attention mask `[1, 1, 1, maxT]` (0 at valid
    ///   positions, -1e9 beyond) — attention runs over the full buffer
    /// - then per layer: self K buffer, self V buffer, cross K, cross V
    ///
    /// Outputs: `[logits]` followed by the updated self K/V buffer per layer.
    func makeCompiledDecodeStep() -> ([MLXArray]) -> [MLXArray] {
        let n = config.decoderLayers
        let header = compiledStepHeaderCount
        return compile { [self] arrays in
            let token = arrays[0]
            let posRow = arrays[1]
            let writeMask = arrays[2]
            let attnMask = arrays[3]

            var h = model.decoder.embedTokens(token) + posRow
            var updatedKeys: [MLXArray] = []
            var updatedValues: [MLXArray] = []
            updatedKeys.reserveCapacity(n)
            updatedValues.reserveCapacity(n)
            for index in 0 ..< n {
                let layer = model.decoder.layers[index]
                let keys = arrays[header + index]
                let values = arrays[header + n + index]
                let crossK = arrays[header + 2 * n + index]
                let crossV = arrays[header + 3 * n + index]

                var residual = h
                var x = layer.selfAttnLayerNorm(h)
                let (q, newK, newV) = layer.selfAttn.projectQKV(x)
                // Static-shape KV append: the write position is data (the
                // one-hot mask), so the graph shape never changes per step.
                let keysOut = MLX.where(writeMask, newK, keys)
                let valuesOut = MLX.where(writeMask, newV, values)
                updatedKeys.append(keysOut)
                updatedValues.append(valuesOut)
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
            // Output layout: [logits, K_0..K_{n-1}, V_0..V_{n-1}] — must
            // match `decodeOneStepCompiled`, which reassigns the caches.
            return [logits] + updatedKeys + updatedValues
        }
    }

    /// Run one compiled decode step; `caches` is updated with the buffers
    /// returned by the graph. Returns `nil` on any shape surprise (the caller
    /// falls back to the plain path).
    func decodeOneStepCompiled(
        _ token: MLXArray,
        caches: inout [WhisperLayerCache],
        position: Int,
        compiledStep: ([MLXArray]) -> [MLXArray]
    ) -> MLXArray? {
        let n = config.decoderLayers
        let maxT = config.maxTargetPositions
        guard caches.allSatisfy({ $0.selfKeys != nil && $0.crossKeys != nil }) else {
            return nil
        }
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

    /// Additive logit mask: `-1e9` at each suppressed token id and at every
    /// index from `fromIndex` on, zero elsewhere. Precomputed once per chunk
    /// and reused across decode steps.
    static func suppressionMask(length: Int, ids: [Int], fromIndex: Int?) -> MLXArray {
        var mask = [Float](repeating: 0, count: length)
        for id in ids where id >= 0 && id < length {
            mask[id] = -1e9
        }
        if let fromIndex, fromIndex >= 0, fromIndex < length {
            for i in fromIndex..<length { mask[i] = -1e9 }
        }
        return MLXArray(mask)
    }

    // MARK: - Loading

    /// Source layout for a Whisper safetensors checkpoint.
    enum WeightFormat {
        /// HuggingFace `transformers` layout (`openai/whisper-*`).
        case huggingFace
        /// OpenAI / mlx-whisper layout (`mlx-community/whisper-*`).
        case mlxWhisper
    }

    static func detectFormat(_ weights: [String: MLXArray]) -> WeightFormat {
        for key in weights.keys where key.contains(".blocks.") {
            return .mlxWhisper
        }
        return .huggingFace
    }

    static func sanitize(weights: [String: MLXArray], config: WhisperConfig) -> [String: MLXArray] {
        let remapped: [String: MLXArray]
        switch detectFormat(weights) {
        case .huggingFace: remapped = sanitizeHuggingFace(weights)
        case .mlxWhisper: remapped = sanitizeMlxWhisper(weights)
        }
        return fuseDecoderSelfAttentionQKV(remapped, config: config)
    }

    /// Fuse decoder self-attention q/k/v projections into `w_qkv` (one matmul
    /// per step instead of three). Handles both plain and quantized
    /// checkpoints (QuantizedLinear packs along the input dim, so axis-0
    /// concatenation of weight/scales/biases is valid). Runs at load time;
    /// the on-disk format is unchanged. Mirrors `FireRedASR2Model`'s fusion.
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

            // Whisper's k_proj has no bias; the fused bias fills that
            // segment with zeros.
            if let qBias = out[base + "q_proj.bias"], let vBias = out[base + "v_proj.bias"] {
                out[base + "w_qkv.bias"] = MLX.concatenated(
                    [qBias, MLXArray.zeros(like: qBias), vBias], axis: 0)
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
                for proj in ["q_proj", "k_proj", "v_proj"] {
                    out.removeValue(forKey: base + "\(proj).scales")
                    out.removeValue(forKey: base + "\(proj).biases")
                }
            }
        }
        return out
    }

    private static func sanitizeHuggingFace(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        var sanitized: [String: MLXArray] = [:]
        sanitized.reserveCapacity(weights.count)

        for (rawKey, value) in weights {
            // proj_out is tied to embed_tokens; projectToVocab uses the embedding directly.
            if rawKey == "proj_out.weight" || rawKey == "model.proj_out.weight" {
                continue
            }

            var key = rawKey
            // Re-exports that drop the top-level `model.` still need it for module lookup.
            if !key.hasPrefix("model.") {
                if key.hasPrefix("encoder.") || key.hasPrefix("decoder.") {
                    key = "model." + key
                }
            }

            var newValue = value
            // PyTorch Conv1d [out, in, kernel] -> MLX Conv1d [out, kernel, in].
            // Only transpose when the kernel dim is last — re-saved MLX
            // checkpoints (e.g. from tools/whisper-export) already carry the
            // MLX layout and must pass through untouched (idempotency).
            if (key == "model.encoder.conv1.weight" || key == "model.encoder.conv2.weight"),
                newValue.ndim == 3, newValue.shape[2] == 3, newValue.shape[1] != 3
            {
                newValue = newValue.transposed(0, 2, 1)
            }
            sanitized[key] = newValue
        }

        return sanitized
    }

    private static func sanitizeMlxWhisper(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        var sanitized: [String: MLXArray] = [:]
        sanitized.reserveCapacity(weights.count)

        for (rawKey, value) in weights {
            if rawKey == "alignment_heads" { continue }
            guard let mapped = remapMlxWhisperKey(rawKey) else { continue }
            sanitized[mapped] = value
        }

        // mlx-whisper omits the encoder positional embedding because it's a
        // fixed sinusoid; synthesise it so `update(parameters:verify:.all)` passes.
        let encPosKey = "model.encoder.embed_positions.weight"
        if sanitized[encPosKey] == nil, let conv2 = sanitized["model.encoder.conv2.weight"] {
            sanitized[encPosKey] = whisperSinusoids(length: 1500, channels: conv2.shape[0])
        }

        return sanitized
    }

    static func whisperSinusoids(length: Int, channels: Int) -> MLXArray {
        precondition(channels % 2 == 0, "Whisper sinusoid channels must be even")
        let half = channels / 2
        let logTimescaleIncrement = log(10000.0) / Double(max(half - 1, 1))
        var invTimescale = [Float](repeating: 0, count: half)
        for i in 0..<half {
            invTimescale[i] = Float(exp(-logTimescaleIncrement * Double(i)))
        }
        let positions = MLXArray((0..<length).map { Float($0) })
        let angles = positions.expandedDimensions(axis: 1)
            * MLXArray(invTimescale).expandedDimensions(axis: 0)
        // Whisper layout: sin in the first half of the channels, cos in the
        // second (not interleaved).
        return MLX.concatenated([MLX.sin(angles), MLX.cos(angles)], axis: -1)
    }

    private static func remapMlxWhisperKey(_ rawKey: String) -> String? {
        if rawKey == "encoder.positional_embedding" {
            return "model.encoder.embed_positions.weight"
        }
        if rawKey == "decoder.positional_embedding" {
            return "model.decoder.embed_positions.weight"
        }
        if rawKey.hasPrefix("decoder.token_embedding.") {
            return "model.decoder.embed_tokens."
                + String(rawKey.dropFirst("decoder.token_embedding.".count))
        }
        if rawKey == "encoder.conv1.weight" || rawKey == "encoder.conv1.bias"
            || rawKey == "encoder.conv2.weight" || rawKey == "encoder.conv2.bias"
        {
            return "model." + rawKey
        }
        if rawKey.hasPrefix("encoder.ln_post.") {
            return "model.encoder.layer_norm." + String(rawKey.dropFirst("encoder.ln_post.".count))
        }
        if rawKey.hasPrefix("decoder.ln.") {
            return "model.decoder.layer_norm." + String(rawKey.dropFirst("decoder.ln.".count))
        }

        for stem in ["encoder", "decoder"] {
            let blocksPrefix = "\(stem).blocks."
            guard rawKey.hasPrefix(blocksPrefix) else { continue }
            let rest = rawKey.dropFirst(blocksPrefix.count)
            guard let dot = rest.firstIndex(of: ".") else { return nil }
            let layerIndex = String(rest[..<dot])
            let suffix = String(rest[rest.index(after: dot)...])
            guard let mapped = remapBlockSuffix(suffix, isDecoder: stem == "decoder") else { return nil }
            return "model.\(stem).layers.\(layerIndex).\(mapped)"
        }

        return nil
    }

    private static func remapBlockSuffix(_ suffix: String, isDecoder: Bool) -> String? {
        let attnNameMap: [String: String] = [
            "query": "q_proj", "key": "k_proj", "value": "v_proj", "out": "out_proj"
        ]

        if let rest = stripPrefix(suffix, "attn_ln.") {
            return "self_attn_layer_norm.\(rest)"
        }
        if isDecoder, let rest = stripPrefix(suffix, "cross_attn_ln.") {
            return "encoder_attn_layer_norm.\(rest)"
        }
        if let rest = stripPrefix(suffix, "mlp_ln.") {
            return "final_layer_norm.\(rest)"
        }
        if let rest = stripPrefix(suffix, "mlp1.") {
            return "fc1.\(rest)"
        }
        if let rest = stripPrefix(suffix, "mlp2.") {
            return "fc2.\(rest)"
        }
        if let rest = stripPrefix(suffix, "attn.") {
            return remapAttnSuffix(rest, container: "self_attn", attnNameMap: attnNameMap)
        }
        if isDecoder, let rest = stripPrefix(suffix, "cross_attn.") {
            return remapAttnSuffix(rest, container: "encoder_attn", attnNameMap: attnNameMap)
        }
        return nil
    }

    private static func remapAttnSuffix(
        _ suffix: String,
        container: String,
        attnNameMap: [String: String]
    ) -> String? {
        guard let dot = suffix.firstIndex(of: ".") else { return nil }
        let projName = String(suffix[..<dot])
        let tail = String(suffix[suffix.index(after: dot)...])
        guard let mappedProj = attnNameMap[projName] else { return nil }
        return "\(container).\(mappedProj).\(tail)"
    }

    private static func stripPrefix(_ string: String, _ prefix: String) -> String? {
        guard string.hasPrefix(prefix) else { return nil }
        return String(string.dropFirst(prefix.count))
    }

    public static func fromDirectory(
        _ modelDirectory: URL,
        cache: HubCache = .default
    ) async throws -> WhisperModel {
        let configURL = modelDirectory.appendingPathComponent("config.json")
        let configData = try Data(contentsOf: configURL)
        let config = try JSONDecoder().decode(WhisperConfig.self, from: configData)

        var generationConfig: WhisperGenerationConfig? = nil
        let generationConfigURL = modelDirectory.appendingPathComponent("generation_config.json")
        if FileManager.default.fileExists(atPath: generationConfigURL.path),
           let data = try? Data(contentsOf: generationConfigURL)
        {
            generationConfig = try? JSONDecoder().decode(WhisperGenerationConfig.self, from: data)
        }

        let model = WhisperModel(config: config, generationConfig: generationConfig)
        let quantConfig = try JSONDecoder().decode(
            WhisperQuantizationConfig.self,
            from: configData
        )

        let files = try FileManager.default.contentsOfDirectory(
            at: modelDirectory,
            includingPropertiesForKeys: nil
        )
        let safetensors = files
            .filter { $0.pathExtension == "safetensors" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard !safetensors.isEmpty else {
            throw NSError(
                domain: "WhisperModel",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "No .safetensors files found in \(modelDirectory.path)."]
            )
        }

        var weights: [String: MLXArray] = [:]
        for url in safetensors {
            let shard = try MLX.loadArrays(url: url)
            weights.merge(shard) { _, new in new }
        }
        let sanitized = sanitize(weights: weights, config: config)

        // Instantiate QuantizedLinear/QuantizedEmbedding only for layers whose
        // checkpoint carries quantized weights (`<path>.scales`), leaving
        // everything else untouched. Supports the MLX per-layer mixed-precision
        // schema (e.g. encoder int8 + decoder int4) as well as the flat form.
        if let perLayerQuant = quantConfig.perLayerQuantization {
            quantize(model: model) { path, module in
                guard module is Linear || path.hasSuffix("decoder.embed_tokens") else {
                    return nil
                }
                guard sanitized["\(path).scales"] != nil else { return nil }
                // The fused `self_attn.w_qkv`: newer configs carry an exact
                // override; legacy configs enumerate q/k/v_proj separately,
                // so fall back to the constituents' settings (identical in
                // every recipe).
                if path.hasSuffix("self_attn.w_qkv"),
                   perLayerQuant.perLayerQuantization[path] == nil
                {
                    let legacy = path.replacingOccurrences(of: "w_qkv", with: "q_proj")
                    return perLayerQuant.quantization(layer: legacy)?.asTuple
                }
                return perLayerQuant.quantization(layer: path)?.asTuple
            }
        }

        try model.update(parameters: ModuleParameters.unflattened(sanitized), verify: .all)

        // mlx-community Whisper repos ship weights only; fetch the tokenizer
        // from the sibling openai/whisper-* repo when missing.
        let tokenizerDir: URL
        let localTokenizer = modelDirectory.appendingPathComponent("tokenizer.json")
        if FileManager.default.fileExists(atPath: localTokenizer.path) {
            tokenizerDir = modelDirectory
        } else {
            tokenizerDir = try await downloadTokenizerAssets(
                vocabSize: config.vocabSize,
                cache: cache
            )
            if generationConfig == nil {
                let fetched = tokenizerDir.appendingPathComponent("generation_config.json")
                if let data = try? Data(contentsOf: fetched) {
                    generationConfig = try? JSONDecoder().decode(WhisperGenerationConfig.self, from: data)
                }
            }
        }

        model.tokenizer = try await WhisperTokenizer(
            modelDirectory: modelDirectory,
            baseConfig: config,
            generationConfig: generationConfig,
            tokenizerDirectory: tokenizerDir
        )

        eval(model)
        return model
    }

    private static func downloadTokenizerAssets(
        vocabSize: Int,
        cache: HubCache
    ) async throws -> URL {
        let tokenizerRepo: String
        switch vocabSize {
        case 51866: tokenizerRepo = "openai/whisper-large-v3"
        case 51865: tokenizerRepo = "openai/whisper-medium"
        case 51864: tokenizerRepo = "openai/whisper-medium.en"
        default: tokenizerRepo = "openai/whisper-large-v3"
        }

        let hfToken = ProcessInfo.processInfo.environment["HF_TOKEN"]
            ?? Bundle.main.object(forInfoDictionaryKey: "HF_TOKEN") as? String

        guard let repoID = Repo.ID(rawValue: tokenizerRepo) else {
            throw NSError(
                domain: "WhisperModel",
                code: 3,
                userInfo: [NSLocalizedDescriptionKey: "Invalid tokenizer repo: \(tokenizerRepo)"]
            )
        }

        let client: HubClient
        if let token = hfToken, !token.isEmpty {
            client = HubClient(host: HubClient.defaultHost, bearerToken: token, cache: cache)
        } else {
            client = HubClient(cache: cache)
        }
        let resolvedCache = client.cache ?? cache

        let modelSubdir = repoID.description.replacingOccurrences(of: "/", with: "_")
        let targetDir = resolvedCache.cacheDirectory
            .appendingPathComponent("mlx-audio")
            .appendingPathComponent("\(modelSubdir)_tokenizer_only")

        let needed = [
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "vocab.json",
            "merges.txt",
            "normalizer.json",
            "generation_config.json"
        ]
        if needed.allSatisfy({ FileManager.default.fileExists(atPath: targetDir.appendingPathComponent($0).path) }) {
            return targetDir
        }

        try FileManager.default.createDirectory(at: targetDir, withIntermediateDirectories: true)

        print("Fetching Whisper tokenizer assets from \(tokenizerRepo)…")
        _ = try await client.downloadSnapshot(
            of: repoID,
            kind: .model,
            to: targetDir,
            revision: "main",
            matching: needed,
            progressHandler: { progress in
                print("\(progress.completedUnitCount)/\(progress.totalUnitCount) tokenizer files")
            }
        )

        guard FileManager.default.fileExists(atPath: targetDir.appendingPathComponent("tokenizer.json").path) else {
            throw NSError(
                domain: "WhisperModel",
                code: 4,
                userInfo: [NSLocalizedDescriptionKey:
                    "Tokenizer fallback download from \(tokenizerRepo) did not include tokenizer.json."]
            )
        }
        return targetDir
    }

    public static func fromPretrained(
        _ modelPath: String,
        cache: HubCache = .default
    ) async throws -> WhisperModel {
        let hfToken: String? = ProcessInfo.processInfo.environment["HF_TOKEN"]
            ?? Bundle.main.object(forInfoDictionaryKey: "HF_TOKEN") as? String

        guard let repoID = Repo.ID(rawValue: modelPath) else {
            throw NSError(
                domain: "WhisperModel",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Invalid repository ID: \(modelPath)"]
            )
        }
        let modelDir = try await ModelUtils.resolveOrDownloadModel(
            repoID: repoID,
            requiredExtension: "safetensors",
            additionalMatchingPatterns: ["*.json", "*.txt", "*.model", "merges.txt", "vocab.json"],
            hfToken: hfToken,
            cache: cache
        )
        return try await fromDirectory(modelDir, cache: cache)
    }
}

private struct WhisperQuantizationConfig: Decodable {
    let perLayerQuantization: BaseConfiguration.PerLayerQuantization?

    init(from decoder: Decoder) throws {
        // Whisper configs carry a `model_type`, so BaseConfiguration decodes
        // directly and understands both the flat form
        // ("quantization": {"group_size": N, "bits": N}) and interleaved
        // per-layer overrides ("quantization": {..., "decoder.": {...}}).
        if let base = try? BaseConfiguration(from: decoder) {
            self.perLayerQuantization = base.perLayerQuantization
            return
        }

        // Fall back to reading a flat 'quantization' object directly.
        struct FlatQuantization: Decodable {
            let groupSize: Int
            let bits: Int
            enum CodingKeys: String, CodingKey {
                case groupSize = "group_size"
                case bits
            }
        }
        enum Keys: String, CodingKey { case quantization }
        let container = try decoder.container(keyedBy: Keys.self)
        if let q = try? container.decode(FlatQuantization.self, forKey: .quantization) {
            self.perLayerQuantization = BaseConfiguration.PerLayerQuantization(
                quantization: BaseConfiguration.Quantization(groupSize: q.groupSize, bits: q.bits),
                perLayerQuantization: [:]
            )
        } else {
            self.perLayerQuantization = nil
        }
    }
}

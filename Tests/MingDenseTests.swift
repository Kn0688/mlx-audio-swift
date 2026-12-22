import Foundation
import Testing
import MLX
import MLXNN
@testable import MLXAudioCore
@testable import MLXAudioTTS
import MLXAudioCodecs
import MLXLMCommon
import Tokenizers

@Suite(.serialized)
struct MingDenseTests {
    @Test func textFragmentsPreserveTagsAndAbbreviations() {
        let parts = MingText.fragments("[Laughter] Dr. Smith paid 3.14 dollars, and then walked home. 我今天特别高兴。", maxLength: 7)
        #expect(parts.count > 1)
        #expect(parts.contains { $0.contains("[Laughter]") })
        #expect(parts.contains { $0.contains("3.14") })
        #expect(parts.allSatisfy { MingText.semanticLength($0) <= 7 })
        #expect(MingText.addPeriod("Hello,") == "Hello.")
        #expect(MingText.addPeriod("你好") == "你好。")
        #expect(MingText.isVoice("US_James"))
        #expect(!MingText.isVoice("alloy"))
        let caption = MingText.instruction(emotion: "高兴", voice: "US_James")
        #expect(caption.contains("\"情感\": \"高兴\""))
        #expect(!MingText.isStyle(caption))
        #expect(MingText.isStyle(MingText.instruction(style: "warm")))
    }
    @Test func benchmarkSeedAndFlowStepsAreExplicit() {
        let parameters = GenerateParameters(maxTokens: 60, temperature: 0, seed: 42)
        #expect(parameters.seed == 42)
        var options = MingSpeechOptions()
        options.flowSteps = 7
        #expect(options.flowSteps == 7)
    }
    @Test func nonstandardGuidanceAndFixedNoise() throws {
        let config = MingTransformerConfiguration(hiddenSize: 8, depth: 1, numHeads: 2)
        let flow = MingFlowLoss(latentDim: 4, conditionDim: 8, config: config, ming3: true)
        let condition = MLXArray.ones([1, 1, 8]), history = MLXArray.zeros([1, 1, 4])
        let noise = MLXArray.ones([1, 1, 4]) * 0.1
        let a = try flow.sample(condition, history: history, patchSize: 1, steps: 2, cfg: 0,
                            noise: noise, sdeNoise: MLXArray.zeros([2, 1, 1, 4]))
        let b = try flow.sample(condition, history: history, patchSize: 1, steps: 2, cfg: 2,
                            noise: noise, sdeNoise: MLXArray.zeros([2, 1, 1, 4]))
        let repeatedA = try flow.sample(condition, history: history, patchSize: 1, steps: 2, cfg: 0,
                            noise: noise, sdeNoise: MLXArray.zeros([2, 1, 1, 4]))
        #expect(max(abs(a - repeatedA)).item(Float.self) < 1e-6)
        #expect(a.shape == [1, 1, 4])
        #expect(all(isFinite(a)).item(Bool.self))
        #expect(max(abs(a - b)).item(Float.self) > 1e-5)
        #expect(mingFlowTimesteps(5).asArray(Float.self) == [0, 0.0625, 0.125, 0.25, 0.5, 1])
    }
    @Test(arguments: [(steps: 0, patchSize: 1), (steps: -1, patchSize: 1),
                      (steps: 1, patchSize: 0), (steps: 1, patchSize: -1)])
    func flowSolverRejectsNonPositiveStepsAndPatchSize(steps: Int, patchSize: Int) {
        let config = MingTransformerConfiguration(hiddenSize: 8, depth: 1, numHeads: 2)
        let flow = MingFlowLoss(latentDim: 4, conditionDim: 8, config: config, ming3: true)
        do {
            _ = try flow.sample(
                MLXArray.ones([1, 1, 8]), history: MLXArray.zeros([1, 1, 4]), patchSize: patchSize,
                steps: steps, noise: MLXArray.ones([1, 1, 4]),
                sdeNoise: MLXArray.zeros([1, 1, 1, 4]))
            Issue.record("Expected invalid steps/patchSize to throw")
        } catch AudioGenerationError.invalidInput {
        } catch {
            Issue.record("Expected invalidInput, got \(error)")
        }
    }
    @Test func flowSolverAcceptsMinimumStepsAndPatchSize() throws {
        let config = MingTransformerConfiguration(hiddenSize: 8, depth: 1, numHeads: 2)
        let flow = MingFlowLoss(latentDim: 4, conditionDim: 8, config: config, ming3: true)
        let audio = try flow.sample(
            MLXArray.ones([1, 1, 8]), history: MLXArray.zeros([1, 1, 4]), patchSize: 1,
            steps: 1, noise: MLXArray.ones([1, 1, 4]), sdeNoise: MLXArray.zeros([1, 1, 1, 4]))
        #expect(audio.shape == [1, 1, 4])
        #expect(all(isFinite(audio)).item(Bool.self))
    }
    @Test func flowSolverChecksCancellation() async throws {
        let config = MingTransformerConfiguration(hiddenSize: 8, depth: 1, numHeads: 2)
        let flow = MingFlowLoss(latentDim: 4, conditionDim: 8, config: config, ming3: true)
        let task = Task {
            _ = try flow.sample(
                MLXArray.ones([1, 1, 8]), history: MLXArray.zeros([1, 1, 4]), patchSize: 1,
                steps: 2, noise: MLXArray.ones([1, 1, 4]),
                sdeNoise: MLXArray.zeros([2, 1, 1, 4]))
        }
        task.cancel()
        do {
            try await task.value
            Issue.record("Expected flow solver cancellation")
        } catch is CancellationError {}
    }
    @Test func istftChecksCancellation() async throws {
        let head = MingISTFTHead(dim: 8, nFFT: 16, hop: 4)
        let task = Task {
            _ = try head(MLXArray.zeros([1, 4, 8]))
        }
        task.cancel()
        do {
            try await task.value
            Issue.record("Expected ISTFT cancellation")
        } catch is CancellationError {}
    }
    @Test func preparedGuidanceMatchesDirectDiT() {
        let config = MingTransformerConfiguration(hiddenSize: 8, depth: 1, numHeads: 2)
        let dit = MingDiT(latentDim: 4, conditionDim: 8, config: config)
        let condition = sin(MLXArray(0..<8).asType(.float32)).reshaped(1, 1, 8)
        let history = cos(MLXArray(0..<4).asType(.float32)).reshaped(1, 1, 4)
        let prepared = dit.prepareGuidance(condition: condition, history: history)
        #expect(prepared.condition.shape == [2, 1, 8])
        #expect(prepared.history.shape == [2, 1, 8])
        for (index, timeValue) in [Float(0), 0.25, 1].enumerated() {
            let state = sin(MLXArray(0..<4).asType(.float32) * Float(index + 1) * 0.17).reshaped(1, 1, 4)
            let time = MLXArray(timeValue)
            let directCondition = dit(
                state, time: MLXArray([timeValue]), condition: condition, history: history)
            let directZeroCondition = dit(
                state, time: MLXArray([timeValue]), condition: MLXArray.zeros(like: condition), history: history)
            let direct = concatenated([directCondition, directZeroCondition], axis: 0)
            let parts = direct[0..., (direct.dim(1) - 1)..., 0...].split(parts: 2, axis: 0)
            let reused = dit.guided(state, time: time, prepared: prepared, patchSize: 1)
            #expect(max(abs(parts[0] - reused.0)).item(Float.self) < 3e-4)
            #expect(max(abs(parts[1] - reused.1)).item(Float.self) < 3e-4)
        }
        let changed = dit.prepareGuidance(condition: condition * 2, history: history)
        #expect(max(abs(prepared.condition - changed.condition)).item(Float.self) > 1e-5)
    }
    @Test func rotaryCacheReusesOnlyMatchingShape() {
        let cache = MingRotaryCache()
        let first = cache.table(headDim: 4, sequenceLength: 3)
        let repeated = cache.table(headDim: 4, sequenceLength: 3)
        #expect(cache.count == 1)
        #expect(max(abs(first.0 - repeated.0)).item(Float.self) == 0)
        _ = cache.table(headDim: 4, sequenceLength: 5)
        #expect(cache.count == 2)
        _ = cache.table(headDim: 8, sequenceLength: 5)
        #expect(cache.count == 3)
    }
    @Test func rotaryCacheBoundsAndEvictsLeastRecentlyUsed() {
        let cache = MingRotaryCache()
        for length in 1...MingRotaryCache.capacity {
            _ = cache.table(headDim: 4, sequenceLength: length)
        }
        _ = cache.table(headDim: 4, sequenceLength: 1)
        _ = cache.table(headDim: 4, sequenceLength: MingRotaryCache.capacity + 1)
        #expect(cache.count == MingRotaryCache.capacity)
        #expect(cache.hasTable(headDim: 4, sequenceLength: 1))
        #expect(!cache.hasTable(headDim: 4, sequenceLength: 2))
        for length in 1...(MingRotaryCache.capacity + 4) {
            let cached = cache.table(headDim: 4, sequenceLength: length)
            let expected = MingRotaryCache().table(headDim: 4, sequenceLength: length)
            #expect(max(abs(cached.0 - expected.0)).item(Float.self) == 0)
            #expect(max(abs(cached.1 - expected.1)).item(Float.self) == 0)
        }
        for length in (MingRotaryCache.capacity + 5)...(MingRotaryCache.capacity * 2) {
            _ = cache.table(headDim: 4, sequenceLength: length)
        }
        #expect(cache.count == MingRotaryCache.capacity)
    }
    @Test func aggregatorQuantizedRoundTrip() throws {
        let config = MingTransformerConfiguration(hiddenSize: 64, depth: 1, numHeads: 4)
        let first = MingLatentAggregator(latentDim: 64, outputDim: 64, config: config)
        quantize(model: first, groupSize: 32, bits: 4)
        #expect(first.parameters().flattened().contains { $0.0 == "x_embedder.scales" })
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let file = directory.appendingPathComponent("weights.safetensors")
        try save(arrays: Dictionary(uniqueKeysWithValues: first.parameters().flattened()), url: file)
        let second = MingLatentAggregator(latentDim: 64, outputDim: 64, config: config)
        quantize(model: second, groupSize: 32, bits: 4)
        try second.update(parameters: ModuleParameters.unflattened(loadArrays(url: file)), verify: .all)
        let x = MLXArray.ones([1, 2, 64])
        #expect(max(abs(first(x) - second(x))).item(Float.self) < 1e-6)
    }
    @Test func transformerAudioShapeAndSlidingAttention() throws {
        let qwen = MingQwen2Configuration(hiddenSize: 8, hiddenLayers: 1, intermediateSize: 16,
            attentionHeads: 2, rmsNormEps: 1e-6, vocabularySize: 1, kvHeads: 1)
        let backbone = MingAudioBackboneConfiguration(backbone: qwen, inputDim: 4, outputDim: 4,
            hopSize: 4, latentDim: 2, slidingWindow: 3)
        let vae = MingAudioVAE(.init(encoder: backbone, decoder: backbone, sampleRate: 100, patchSize: 2))
        let latent = vae.encode(MLXArray.ones([1, 17]), noise: MLXArray.zeros([1, 3, 2]))
        #expect(latent.shape == [1, 3, 2])
        let wave = try vae.decode(latent)
        #expect(wave.shape == [1, 24])
        #expect(all(isFinite(wave)).item(Bool.self))
        let stack = MingQwen2ModelInner(qwen, slidingWindow: 3)
        let weights = Dictionary(uniqueKeysWithValues: stack.parameters().flattened().map { key, value in
            let tensor: MLXArray
            if key.hasSuffix("layernorm.weight") || key == "norm.weight" {
                tensor = MLXArray.ones(value.shape)
            } else {
                tensor = (sin(MLXArray(0..<value.size).asType(.float32) * 0.37) * 0.07).reshaped(value.shape)
            }
            return (key, tensor)
        })
        try stack.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
        let embeddings = sin(MLXArray(0..<56).asType(.float32) * 0.17).reshaped(1, 7, 8)
        let cache: [KVCache] = [KVCacheSimple()]
        let whole = stack(inputEmbeddings: embeddings)
        eval(whole)
        let chunks = (0..<7).map { index in
            let output = stack(inputEmbeddings: embeddings[0..., index..<(index + 1), 0...], cache: cache)
            eval(output)
            return output
        }
        // Full-sequence and vector SDPA kernels differ slightly in their reductions.
        #expect(max(abs(whole - concatenated(chunks, axis: 1))).item(Float.self) < 3e-4)

    }
    @Test func campPlusRejects45MillisecondsWithoutTrapping() {
        #expect(throws: AudioGenerationError.self) {
            _ = try MingCAMPPlus.features(MLXArray.zeros([720]))
        }
    }
    @Test func campPlusAcceptsExactlySeventeenFeatureFrames() throws {
        let features = try MingCAMPPlus.features(MLXArray.zeros([2960]))
        #expect(features.shape == [17, 80])
        let embedding = MingCAMPPlus()(features[.newAxis])
        #expect(embedding.shape == [1, 192])
        #expect(all(isFinite(embedding)).item(Bool.self))
    }
    @Test func campPlusRejectsOneFrameBelowSupportedBoundary() {
        #expect(throws: AudioGenerationError.self) {
            _ = try MingCAMPPlus.features(MLXArray.zeros([2944]))
        }
    }
    @Test func rawSpeakerMappingAndFrontend() throws {
        let raw = ["onnx::Conv_4423": MLXArray.ones([32, 1, 3, 3]),
                   "onnx::Conv_4462": MLXArray.ones([128, 128, 1]),
                   "xvector.block1.tdnnd1.nonlinear1.batchnorm.weight": MLXArray.ones([128])]
        let clean = MingCAMPPlus.sanitize(raw)
        #expect(clean["head.conv1.weight"]?.shape == [32, 3, 3, 1])
        #expect(clean["blocks.0.layers.0.linear1.weight"]?.shape == [128, 1, 128])
        #expect(clean["blocks.0.layers.0.nonlinear1.0.weight"] != nil)
        let features = try MingCAMPPlus.features(sin(MLXArray(0..<2960).asType(.float32) * 0.2))
        #expect(features.shape == [17, 80])
        #expect(max(abs(features.mean(axis: 0))).item(Float.self) < 1e-4)
    }
    @Test func configVariantsAndMoeRejection() throws {
        let backbone: [String: Any] = ["hidden_size": 8, "num_hidden_layers": 1, "intermediate_size": 16,
            "num_attention_heads": 2, "num_key_value_heads": 1, "rms_norm_eps": 1e-6, "vocab_size": 1,
            "use_sliding_window": true, "sliding_window": 3, "max_window_layers": 0]
        var root: [String: Any] = ["model_type": "dense", "llm_config": backbone,
            "audio_tokenizer_config": ["sample_rate": 44100, "patch_size": 4,
                "enc_kwargs": ["backbone": backbone, "input_dim": 4, "latent_dim": 2],
                "dec_kwargs": ["backbone": backbone, "output_dim": 4, "latent_dim": 2]],
            "ditar_config": ["patch_size": 1, "history_patch_size": 1], "aggregator_config": [:]]
        let decoder = JSONDecoder()
        let ming3 = try decoder.decode(MingDenseConfiguration.self, from: JSONSerialization.data(withJSONObject: root))
        #expect(ming3.isMing3)
        #expect(ming3.audio.encoder.useSlidingWindow)
        #expect(ming3.audio.encoder.maxWindowLayers == 0)
        root["ditar_config"] = ["patch_size": 4, "history_patch_size": 32]
        let omni = try decoder.decode(MingDenseConfiguration.self, from: JSONSerialization.data(withJSONObject: root))
        #expect(!omni.isMing3)
        var moe = backbone; moe["num_experts"] = 64; root["llm_config"] = moe
        #expect(throws: DecodingError.self) {
            _ = try decoder.decode(MingDenseConfiguration.self, from: JSONSerialization.data(withJSONObject: root))
        }
        #expect(TTS.resolveModelType(modelRepo: "inclusionAI/Ming-omni-tts-0.5B") == "dense")
    }

    @Test func generationRejectsInvalidPresetVoiceBeforeTokenization() async throws {
        let tokenizer = MingTestTokenizer()
        let model = try makeMingTestModel(tokenizer: tokenizer)
        do {
            _ = try await model.generate(
                text: "Hello.", voice: "alloy", refAudio: nil, refText: nil, language: "en",
                generationParameters: GenerateParameters(maxTokens: 6, temperature: 0, seed: 42))
            Issue.record("Expected an invalid preset voice to throw")
        } catch AudioGenerationError.invalidInput {
        } catch {
            Issue.record("Expected invalidInput, got \(error)")
        }
        #expect(tokenizer.totalEncodes == 0)
    }

    @Test func generationAcceptsValidPresetVoice() async throws {
        let model = try makeMingTestModel(tokenizer: MingTestTokenizer())
        let audio = try await model.generate(
            text: "Hello.", voice: "US_James", refAudio: nil, refText: nil, language: "en",
            generationParameters: GenerateParameters(maxTokens: 6, temperature: 0, seed: 42))
        #expect(audio.size > 0)
        #expect(all(isFinite(audio)).item(Bool.self))
    }

    @Test func cloningPathDoesNotTreatVoiceAsPreset() async throws {
        let model = try makeMingTestModel(tokenizer: MingTestTokenizer())
        let audio = try await model.generate(
            text: "Hello.", voice: "alloy", refAudio: MLXArray.ones([8]), refText: nil, language: "en",
            generationParameters: GenerateParameters(maxTokens: 6, temperature: 0, seed: 42))
        #expect(audio.size > 0)
        #expect(all(isFinite(audio)).item(Bool.self))
    }

    @Test func overlappingStreamsSerializeCompleteGeneration() async throws {
        let tokenizer = MingTestTokenizer()
        let model = try makeMingTestModel(tokenizer: tokenizer)
        let parameters = GenerateParameters(maxTokens: 6, temperature: 0.1, seed: 42)
        let outputs = try await withThrowingTaskGroup(of: [Float].self) { group in
            for _ in 0..<4 {
                group.addTask {
                    var samples: [Float] = []
                    for try await event in model.generateStream(
                        text: "Hello.", voice: nil, refAudio: nil, refText: nil, language: "en",
                        generationParameters: parameters)
                    {
                        if case .audio(let audio) = event {
                            samples.append(contentsOf: audio.asArray(Float.self))
                        }
                    }
                    return samples
                }
            }
            var results: [[Float]] = []
            for try await result in group { results.append(result) }
            return results
        }
        #expect(tokenizer.maximumActiveEncodes == 1)
        #expect(outputs.count == 4)
        #expect(outputs.allSatisfy { !$0.isEmpty })
        for output in outputs { #expect(output == outputs[0]) }
    }

    @Test(.timeLimit(.minutes(1))) func inFlightCancellationReleasesGenerationLock() async throws {
        let gate = MingTestGate()
        let model = try makeMingTestModel(tokenizer: MingTestTokenizer(gate: gate))
        let parameters = GenerateParameters(maxTokens: 20, temperature: 0.1, seed: 42)
        let task = Task { () -> [Float] in
            var samples: [Float] = []
            for try await event in model.generateStream(
                text: "Hello.", voice: nil, refAudio: nil, refText: nil, language: "en",
                generationParameters: parameters)
            {
                if case .audio(let audio) = event {
                    samples.append(contentsOf: audio.asArray(Float.self))
                }
            }
            try Task.checkCancellation()
            return samples
        }
        defer {
            task.cancel()
            gate.open()
        }
        #expect(await waitForMingTestSignal(gate.entered, timeout: .now() + 5))
        task.cancel()
        gate.open()
        do {
            let samples = try await task.value
            Issue.record("Cancelled stream completed normally with \(samples.count) samples")
        } catch is CancellationError {
        } catch {
            Issue.record("Expected stream cancellation, got \(error)")
        }
        let audio = try await withThrowingTaskGroup(of: MLXArray.self) { group in
            group.addTask {
                try await model.generate(
                    text: "Hello.", voice: nil, refAudio: nil, refText: nil, language: "en",
                    generationParameters: GenerateParameters(maxTokens: 6, temperature: 0.1, seed: 42))
            }
            group.addTask {
                try await Task.sleep(for: .seconds(10))
                throw MingTestError.timeout
            }
            guard let audio = try await group.next() else { throw MingTestError.timeout }
            group.cancelAll()
            return audio
        }
        #expect(audio.size > 0)
        #expect(all(isFinite(audio)).item(Bool.self))
    }

    @Test func seededGenerationIsTaskLocalAcrossDirectStreamAndConcurrentCalls() async throws {
        let model = try makeMingTestModel(tokenizer: MingTestTokenizer())

        func generate(seed: UInt64) async throws -> [Float] {
            try await model.generate(
                text: "Hello.", voice: nil, refAudio: nil, refText: nil, language: "en",
                generationParameters: GenerateParameters(maxTokens: 6, temperature: 0.1, seed: seed)
            ).asArray(Float.self)
        }

        func generateStream(seed: UInt64) async throws -> [Float] {
            var samples: [Float] = []
            for try await event in model.generateStream(
                text: "Hello.", voice: nil, refAudio: nil, refText: nil, language: "en",
                generationParameters: GenerateParameters(maxTokens: 6, temperature: 0.1, seed: seed)
            ) {
                if case .audio(let audio) = event {
                    samples.append(contentsOf: audio.asArray(Float.self))
                }
            }
            return samples
        }

        let direct = try await preservingMingGlobalRandomSequence { try await generate(seed: 42) }
        let streamed = try await preservingMingGlobalRandomSequence { try await generateStream(seed: 42) }
        let different = try await generate(seed: 43)
        #expect(!direct.isEmpty)
        #expect(direct == streamed)
        #expect(direct != different)

        let concurrent = try await withThrowingTaskGroup(of: (Int, [Float]).self) { group in
            for (index, seed) in [UInt64(42), 42, 43, 42].enumerated() {
                group.addTask { (index, try await generate(seed: seed)) }
            }
            var results: [(Int, [Float])] = []
            for try await result in group { results.append(result) }
            return results
        }
        let ordered = concurrent.sorted { $0.0 < $1.0 }.map(\.1)
        #expect(ordered.count == 4)
        if ordered.count == 4 {
            #expect(ordered[0] == direct)
            #expect(ordered[1] == direct)
            #expect(ordered[2] == different)
            #expect(ordered[3] == direct)
        }
    }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["MLXAUDIO_ENABLE_NETWORK_TESTS"] == "1"))
    func checkpointReferenceAndFragmentStreaming() async throws {
        let source = ProcessInfo.processInfo.environment["MLXAUDIO_MING_REPO"]
            ?? "mlx-community/Ming-3.0-tts-0.5B-bf16"
        let shared = try await TTS.loadModel(modelRepo: source)
        let model = try #require(shared as? MingDenseModel)
        #expect(model.sampleRate == 44100)
        let file = try #require(Bundle.module.url(forResource: "conversational_a", withExtension: "wav", subdirectory: "media"))
        let (_, human) = try loadAudioArray(from: file, sampleRate: model.sampleRate)
        let reference = human[0..<min(human.size, model.sampleRate * 2)]
        let cloned = try await model.generate(text: "Hello world.", voice: nil, refAudio: reference,
            refText: model.configuration.isMing3 ? "Coffee's story likely begins in Ethiopia." : nil, language: "en",
            generationParameters: GenerateParameters(maxTokens: 60, temperature: 0, seed: 42))
        #expect(cloned.size > model.sampleRate / 4)
        #expect(all(isFinite(cloned)).item(Bool.self))
        #expect(sqrt(mean(cloned.square())).item(Float.self) > 1e-4)
        model.options.fragmentLength = 2
        var chunks = 0, samples = 0
        for try await event in model.generateStream(text: "Hello world. Good morning.", voice: "UK_Charlotte",
            refAudio: nil, refText: nil, language: "en",
            generationParameters: GenerateParameters(maxTokens: 60, temperature: 0, seed: 42)) {
            if case .audio(let audio) = event {
                #expect(audio.ndim == 1 && audio.size > 0)
                #expect(all(isFinite(audio)).item(Bool.self))
                chunks += 1; samples += audio.size
            }
        }
        #expect(chunks == (model.configuration.isMing3 ? 2 : 1))
        #expect(samples > model.sampleRate / 2)
    }
}


private func preservingMingGlobalRandomSequence<T>(
    operation: () async throws -> T
) async rethrows -> T {
    MLXRandom.seed(0x5EED_CAFE)
    let baselineBefore = MLXRandom.normal([16]).asArray(Float.self)
    let baselineAfter = MLXRandom.normal([16]).asArray(Float.self)
    MLXRandom.seed(0x5EED_CAFE)
    #expect(MLXRandom.normal([16]).asArray(Float.self) == baselineBefore)
    let result = try await operation()
    #expect(MLXRandom.normal([16]).asArray(Float.self) == baselineAfter)
    return result
}

private func makeMingTestModel(tokenizer: Tokenizers.Tokenizer) throws -> MingDenseModel {
    let backbone: [String: Any] = [
        "hidden_size": 8, "num_hidden_layers": 1, "intermediate_size": 16,
        "num_attention_heads": 2, "num_key_value_heads": 1,
        "rms_norm_eps": 1e-6, "vocab_size": 1,
    ]
    let transformer: [String: Any] = [
        "hidden_size": 8, "depth": 1, "num_heads": 2,
        "patch_size": 1, "history_patch_size": 1,
    ]
    let root: [String: Any] = [
        "model_type": "dense", "llm_config": backbone,
        "audio_tokenizer_config": [
            "sample_rate": 100, "patch_size": 1,
            "enc_kwargs": ["backbone": backbone, "input_dim": 4, "latent_dim": 2],
            "dec_kwargs": ["backbone": backbone, "output_dim": 4, "latent_dim": 2],
        ],
        "ditar_config": transformer, "aggregator_config": transformer,
    ]
    let configuration = try JSONDecoder().decode(
        MingDenseConfiguration.self, from: JSONSerialization.data(withJSONObject: root))
    let model = MingDenseModel(configuration)
    model.tokenizer = tokenizer
    model.options.zeroSpeakerEmbedding = true
    model.options.flowSteps = 2
    model.options.trimSilence = false
    return model
}

private enum MingTestError: Error {
    case timeout
}

private final class MingTestGate: @unchecked Sendable {
    let entered = DispatchSemaphore(value: 0)
    private let released = DispatchSemaphore(value: 0)
    private let lock = NSLock()
    private var isArmed = true

    func wait() {
        lock.lock()
        let shouldWait = isArmed
        isArmed = false
        lock.unlock()
        guard shouldWait else { return }
        entered.signal()
        released.wait()
    }

    func open() {
        released.signal()
    }
}

private func waitForMingTestSignal(_ signal: DispatchSemaphore, timeout: DispatchTime) async -> Bool {
    await withCheckedContinuation { continuation in
        DispatchQueue.global().async {
            continuation.resume(returning: signal.wait(timeout: timeout) == .success)
        }
    }
}

private final class MingTestTokenizer: Tokenizers.Tokenizer, @unchecked Sendable {
    private let lock = NSLock()
    private let gate: MingTestGate?
    private var activeEncodes = 0
    private var peakActiveEncodes = 0
    private var encodeCount = 0
    var maximumActiveEncodes: Int {
        lock.lock()
        defer { lock.unlock() }
        return peakActiveEncodes
    }
    var totalEncodes: Int {
        lock.lock()
        defer { lock.unlock() }
        return encodeCount
    }

    init(gate: MingTestGate? = nil) {
        self.gate = gate
    }

    func tokenize(text: String) -> [String] { [text] }
    func encode(text: String) -> [Int] { encode(text: text, addSpecialTokens: false) }
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        gate?.wait()
        lock.lock()
        activeEncodes += 1
        peakActiveEncodes = max(peakActiveEncodes, activeEncodes)
        encodeCount += 1
        lock.unlock()
        Thread.sleep(forTimeInterval: 0.002)
        lock.lock()
        activeEncodes -= 1
        lock.unlock()
        return [0]
    }
    func decode(tokens: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { 0 }
    func convertIdToToken(_ id: Int) -> String? { "0" }
    var bosToken: String? { nil }
    var bosTokenId: Int? { nil }
    var eosToken: String? { nil }
    var eosTokenId: Int? { nil }
    var unknownToken: String? { nil }
    var unknownTokenId: Int? { nil }
    func applyChatTemplate(messages: [Message]) throws -> [Int] { [] }
    func applyChatTemplate(messages: [Message], tools: [ToolSpec]?) throws -> [Int] { [] }
    func applyChatTemplate(
        messages: [Message], tools: [ToolSpec]?, additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
    func applyChatTemplate(messages: [Message], chatTemplate: ChatTemplateArgument) throws -> [Int] { [] }
    func applyChatTemplate(messages: [Message], chatTemplate: String) throws -> [Int] { [] }
    func applyChatTemplate(
        messages: [Message], chatTemplate: ChatTemplateArgument?, addGenerationPrompt: Bool,
        truncation: Bool, maxLength: Int?, tools: [ToolSpec]?
    ) throws -> [Int] { [] }
    func applyChatTemplate(
        messages: [Message], chatTemplate: ChatTemplateArgument?, addGenerationPrompt: Bool,
        truncation: Bool, maxLength: Int?, tools: [ToolSpec]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

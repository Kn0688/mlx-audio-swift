import Foundation
import Testing
@testable import MLX
import Tokenizers

@testable import MLXAudioCodecs
@testable import MLXAudioTTS

@Suite(.serialized)
struct RandomStateIsolationTests {
    @Test func taskLocalStateReachesNestedCallsAndChildTasks() async throws {
        let result = try await preservingGlobalRandomSequence {
            try await withRandomState(MLXRandom.RandomState(seed: 77)) {
                let parentBefore = randomStateTestSequence()
                let child = await Task { randomStateTestSequence() }.value
                let parentAfter = randomStateTestSequence()
                return [parentBefore, child, parentAfter]
            }
        }

        MLXRandom.seed(77)
        let expected = (0..<3).map { _ in randomStateTestSequence() }
        #expect(result == expected)
    }

    @Test func irodoriSamplingIsSeededWithoutResettingGlobalState() async throws {
        var config = IrodoriDiTConfig()
        config.latentDim = 4
        config.modelDim = 8
        config.numLayers = 1
        config.numHeads = 2
        config.mlpRatio = 2
        config.textMlpRatio = 2
        config.speakerMlpRatio = 2
        config.textVocabSize = 16
        config.textDim = 8
        config.textLayers = 1
        config.textHeads = 2
        config.speakerDim = 8
        config.speakerLayers = 1
        config.speakerHeads = 2
        config.speakerPatchSize = 1
        config.timestepEmbedDim = 8
        config.adalnRank = 4
        let model = RandomStateShared(value: try IrodoriDiT(cfg: config))
        var params = IrodoriSamplerParams()
        params.numSteps = 0
        params.cfgScaleText = 0
        params.cfgScaleSpeaker = 0
        params.contextKvCache = false
        let sharedParams = RandomStateShared(value: params)

        @Sendable func sample(seed: Int) throws -> MLXArray {
            try irodoriSampleEulerCFG(
                model: model.value,
                textInputIDs: MLXArray([Int32(1), 2, 3]).reshaped(1, 3),
                textMask: MLXArray.ones([1, 3], dtype: .bool),
                refLatent: MLXArray.ones([1, 2, 4]),
                refMask: MLXArray.ones([1, 2], dtype: .bool),
                captionInputIDs: nil,
                captionMask: nil,
                latentDim: 4,
                sequenceLength: 3,
                rngSeed: seed,
                params: sharedParams.value
            )
        }

        let first = try preservingGlobalRandomSequence { try sample(seed: 42) }
        let repeated = try sample(seed: 42)
        let different = try sample(seed: 43)
        MLXRandom.seed(42)
        let legacy = MLXRandom.normal([1, 3, 4])
        #expect(first.asArray(Float.self) == legacy.asArray(Float.self))
        #expect(first.asArray(Float.self) == repeated.asArray(Float.self))
        #expect(first.asArray(Float.self) != different.asArray(Float.self))

        let concurrent = try await randomStateConcurrentSamples { try sample(seed: $0) }
        #expect(concurrent.same == first.asArray(Float.self))
        #expect(concurrent.different == different.asArray(Float.self))
    }

    @Test func echoSamplingIsSeededWithoutResettingGlobalState() async throws {
        let model = RandomStateShared(value: makeRandomStateEchoDiT())
        let textInputIDs = MLXArray([Int32(1), 2, 3]).reshaped(1, 3)
        let textMask = MLXArray.ones([1, 3], dtype: .bool)
        let speakerLatent = MLXArray.ones([1, 2, 4])
        let speakerMask = MLXArray.ones([1, 2], dtype: .bool)

        @Sendable func sample(seed: Int) -> MLXArray {
            echoTtsSampleEulerCFGIndependentGuidances(
                model: model.value,
                speakerLatent: speakerLatent,
                speakerMask: speakerMask,
                textInputIDs: textInputIDs,
                textMask: textMask,
                rngSeed: seed,
                numSteps: 0,
                sequenceLength: 3
            )
        }

        let first = preservingGlobalRandomSequence { sample(seed: 42) }
        let repeated = sample(seed: 42)
        let different = sample(seed: 43)
        MLXRandom.seed(42)
        let legacy = MLXRandom.normal([1, 3, 4]) * 0.96
        #expect(first.asArray(Float.self) == legacy.asArray(Float.self))
        #expect(first.asArray(Float.self) == repeated.asArray(Float.self))
        #expect(first.asArray(Float.self) != different.asArray(Float.self))

        let concurrent = try await randomStateConcurrentSamples { sample(seed: $0) }
        #expect(concurrent.same == first.asArray(Float.self))
        #expect(concurrent.different == different.asArray(Float.self))
    }

    @Test func echoBlockwiseSamplingKeepsTheWholeSeededSequenceTaskLocal() async throws {
        let model = RandomStateShared(value: makeRandomStateEchoDiT())
        let textInputIDs = MLXArray([Int32(1), 2, 3]).reshaped(1, 3)
        let textMask = MLXArray.ones([1, 3], dtype: .bool)
        let speakerLatent = MLXArray.ones([1, 2, 4])
        let speakerMask = MLXArray.ones([1, 2], dtype: .bool)

        @Sendable func sample(seed: Int) throws -> MLXArray {
            try echoTtsSampleBlockwiseEulerCFGIndependentGuidances(
                model: model.value,
                speakerLatent: speakerLatent,
                speakerMask: speakerMask,
                textInputIDs: textInputIDs,
                textMask: textMask,
                rngSeed: seed,
                blockSizes: [2, 3],
                numSteps: 0
            )
        }

        let first = try preservingGlobalRandomSequence { try sample(seed: 42) }
        let repeated = try sample(seed: 42)
        let different = try sample(seed: 43)
        MLXRandom.seed(42)
        let legacy = concatenated([
            MLXRandom.normal([1, 2, 4]) * 0.96,
            MLXRandom.normal([1, 3, 4]) * 0.96,
        ], axis: 1)
        #expect(first.asArray(Float.self) == legacy.asArray(Float.self))
        #expect(first.asArray(Float.self) == repeated.asArray(Float.self))
        #expect(first.asArray(Float.self) != different.asArray(Float.self))

        let concurrent = try await randomStateConcurrentSamples { try sample(seed: $0) }
        #expect(concurrent.same == first.asArray(Float.self))
        #expect(concurrent.different == different.asArray(Float.self))
    }

    @Test func echoBlockwiseCancellationBetweenBlocksPreservesGlobalState() async throws {
        let model = RandomStateShared(value: makeRandomStateEchoDiT())
        let textInputIDs = MLXArray([Int32(1), 2, 3]).reshaped(1, 3)
        let textMask = MLXArray.ones([1, 3], dtype: .bool)
        let speakerLatent = MLXArray.ones([1, 2, 4])
        let speakerMask = MLXArray.ones([1, 2], dtype: .bool)
        let probe = RandomStateEchoCancellationProbe(seed: 42)

        await preservingGlobalRandomSequence {
            let task = Task {
                do {
                    _ = try withRandomState(probe) {
                        try echoTtsSampleBlockwiseEulerCFGIndependentGuidancesScoped(
                            model: model.value,
                            speakerLatent: speakerLatent,
                            speakerMask: speakerMask,
                            textInputIDs: textInputIDs,
                            textMask: textMask,
                            blockSizes: [2, 3],
                            numSteps: 0,
                            cfgScaleText: 3,
                            cfgScaleSpeaker: 8,
                            cfgMinT: 0.5,
                            cfgMaxT: 1,
                            truncationFactor: nil,
                            rescaleK: nil,
                            rescaleSigma: nil,
                            speakerKVScale: nil,
                            speakerKVMaxLayers: nil,
                            speakerKVMinT: nil,
                            continuationLatent: nil
                        )
                    }
                    probe.recordFailure("Blockwise sampling completed without cancellation")
                } catch is CancellationError {
                } catch {
                    probe.recordFailure(String(describing: error))
                }
            }
            probe.setTask(task)
            await task.value
        }

        #expect(probe.failure == nil)
        #expect(probe.drawCount == 1)
    }

    @Test func omniVoiceGenerationIsSeededWithoutResettingGlobalState() async throws {
        let model = try makeRandomStateOmniVoiceModel()

        func generate(seed: UInt64) async -> [Float] {
            let probe = RandomStateOmniVoiceProbe()
            let task = Task {
                do {
                    _ = try await model.generateAudio(
                        text: "Hi",
                        voice: nil,
                        refAudio: nil,
                        refText: nil,
                        language: nil,
                        ovParameters: OmniVoiceGenerateParameters(
                            numStep: 1,
                            duration: 0.04,
                            postprocessOutput: false,
                            positionTemperature: 1,
                            classTemperature: 0,
                            seed: seed
                        ),
                        onStepProgress: { _, _ in
                            probe.record(MLXRandom.normal([16]).asArray(Float.self))
                            probe.cancel()
                        }
                    )
                    probe.recordFailure("Generation completed without the requested cancellation")
                } catch is CancellationError {
                } catch {
                    probe.recordFailure(String(describing: error))
                }
            }
            probe.setTask(task)
            await task.value
            #expect(probe.failure == nil)
            return probe.samples
        }

        let first = await preservingGlobalRandomSequence { await generate(seed: 42) }
        let repeated = await generate(seed: 42)
        let different = await generate(seed: 43)
        #expect(first.count == 16)
        #expect(first == repeated)
        #expect(first != different)

        let concurrent = await withTaskGroup(of: (Int, [Float]).self) { group in
            for (index, seed) in [UInt64(42), 42, 43, 42].enumerated() {
                group.addTask { (index, await generate(seed: seed)) }
            }
            var values: [(Int, [Float])] = []
            for await value in group { values.append(value) }
            return values
        }
        let ordered = concurrent.sorted { $0.0 < $1.0 }.map(\.1)
        #expect(ordered.count == 4)
        if ordered.count == 4 {
            #expect(ordered[0] == first)
            #expect(ordered[1] == first)
            #expect(ordered[2] == different)
            #expect(ordered[3] == first)
        }
    }

    @Test func s3GenFixedNoiseMatchesLegacyWithoutResettingGlobalState() async throws {
        func makeDecoder(meanflow: Bool) -> CausalConditionalCFM {
            CausalConditionalCFM(
                inChannels: 16,
                outChannels: 2,
                channels: [8],
                nBlocks: 1,
                numMidBlocks: 1,
                numHeads: 2,
                attentionHeadDim: 4,
                meanflow: meanflow
            )
        }

        MLXRandom.seed(randomStateTestGlobalSeed)
        let baselineBefore = MLXRandom.normal([16]).asArray(Float.self)
        await withTaskGroup(of: Void.self) { group in
            for _ in 0..<4 {
                group.addTask { _ = makeDecoder(meanflow: true) }
            }
        }
        let baselineAfter = MLXRandom.normal([16]).asArray(Float.self)

        MLXRandom.seed(randomStateTestGlobalSeed)
        #expect(MLXRandom.normal([16]).asArray(Float.self) == baselineBefore)
        let noises = await withTaskGroup(of: [Float].self) { group in
            for _ in 0..<4 {
                group.addTask {
                    makeDecoder(meanflow: false).randNoise!.asArray(Float.self)
                }
            }
            var values: [[Float]] = []
            for await value in group { values.append(value) }
            return values
        }
        #expect(MLXRandom.normal([16]).asArray(Float.self) == baselineAfter)

        MLXRandom.seed(0)
        let legacy = MLXRandom.normal([1, 80, 50 * 300]).asArray(Float.self)
        #expect(noises.count == 4)
        for noise in noises {
            #expect(noise == legacy)
        }
    }
}

private let randomStateTestGlobalSeed: UInt64 = 0x5EED_CAFE

private func preservingGlobalRandomSequence<T>(
    operation: () throws -> T
) rethrows -> T {
    MLXRandom.seed(randomStateTestGlobalSeed)
    let baselineBefore = MLXRandom.normal([16]).asArray(Float.self)
    let baselineAfter = MLXRandom.normal([16]).asArray(Float.self)
    MLXRandom.seed(randomStateTestGlobalSeed)
    #expect(MLXRandom.normal([16]).asArray(Float.self) == baselineBefore)
    let result = try operation()
    #expect(MLXRandom.normal([16]).asArray(Float.self) == baselineAfter)
    return result
}

private func preservingGlobalRandomSequence<T>(
    operation: () async throws -> T
) async rethrows -> T {
    MLXRandom.seed(randomStateTestGlobalSeed)
    let baselineBefore = MLXRandom.normal([16]).asArray(Float.self)
    let baselineAfter = MLXRandom.normal([16]).asArray(Float.self)
    MLXRandom.seed(randomStateTestGlobalSeed)
    #expect(MLXRandom.normal([16]).asArray(Float.self) == baselineBefore)
    let result = try await operation()
    #expect(MLXRandom.normal([16]).asArray(Float.self) == baselineAfter)
    return result
}

private func randomStateConcurrentSamples(
    operation: @escaping @Sendable (Int) throws -> MLXArray
) async throws -> (same: [Float], different: [Float]) {
    let values = try await withThrowingTaskGroup(of: (Int, [Float]).self) { group in
        for (index, seed) in [42, 42, 43, 42].enumerated() {
            group.addTask { (index, try operation(seed).asArray(Float.self)) }
        }
        var results: [(Int, [Float])] = []
        for try await result in group { results.append(result) }
        return results
    }
    let ordered = values.sorted { $0.0 < $1.0 }.map(\.1)
    #expect(ordered.count == 4)
    guard ordered.count == 4 else { return ([], []) }
    #expect(ordered[0] == ordered[1])
    #expect(ordered[0] == ordered[3])
    #expect(ordered[0] != ordered[2])
    return (ordered[0], ordered[2])
}

private func randomStateTestSequence() -> [Float] {
    MLXRandom.normal([4]).asArray(Float.self)
        + MLXRandom.uniform(0..<1, [4]).asArray(Float.self)
}

private func makeRandomStateEchoDiT() -> EchoDiT {
    EchoDiT(
        latentSize: 4,
        modelSize: 8,
        numLayers: 1,
        numHeads: 2,
        intermediateSize: 16,
        normEps: 1e-5,
        textVocabSize: 16,
        textModelSize: 8,
        textNumLayers: 1,
        textNumHeads: 2,
        textIntermediateSize: 16,
        speakerPatchSize: 1,
        speakerModelSize: 8,
        speakerNumLayers: 1,
        speakerNumHeads: 2,
        speakerIntermediateSize: 16,
        timestepEmbedSize: 8,
        adalnRank: 4
    )
}

private func makeRandomStateOmniVoiceModel() throws -> OmniVoiceModel {
    let root: [String: Any] = [
        "model_type": "omnivoice",
        "audio_codebook_weights": [2],
        "audio_mask_id": 7,
        "audio_vocab_size": 8,
        "eos_token_id": 1,
        "pad_token_id": 0,
        "num_audio_codebook": 1,
        "llm_config": [
            "head_dim": 4,
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_attention_heads": 2,
            "num_hidden_layers": 1,
            "num_key_value_heads": 1,
            "rms_norm_eps": 1e-6,
            "vocab_size": 16,
        ],
    ]
    let config = try JSONDecoder().decode(
        OmniVoiceConfig.self,
        from: JSONSerialization.data(withJSONObject: root)
    )
    let model = try OmniVoiceModel(config: config)
    model.tokenizer = RandomStateOmniVoiceTokenizer()
    let audioConfig = try JSONDecoder().decode(
        OmniVoiceAudioTokenizerConfig.self,
        from: JSONSerialization.data(withJSONObject: [
            "codebook_size": 8,
            "codebook_dim": 2,
            "n_codebooks": 1,
            "downsampling_ratios": [Int](),
            "upsampling_ratios": [Int](),
            "encoder_hidden_size": 2,
            "decoder_hidden_size": 4,
            "kernel_size": 3,
        ])
    )
    model.audioTokenizer = OmniVoiceAudioTokenizer(config: audioConfig)
    return model
}

private struct RandomStateShared<Value>: @unchecked Sendable {
    let value: Value
}

private final class RandomStateEchoCancellationProbe: MLXRandom.RandomState, @unchecked Sendable {
    private let lock = NSLock()
    private let taskInstalled = DispatchSemaphore(value: 0)
    private var task: Task<Void, Never>?
    private var draws = 0
    private var recordedFailure: String?

    var drawCount: Int {
        lock.withLock { draws }
    }

    var failure: String? {
        lock.withLock { recordedFailure }
    }

    func setTask(_ task: Task<Void, Never>) {
        lock.withLock { self.task = task }
        taskInstalled.signal()
    }

    func recordFailure(_ failure: String) {
        lock.withLock { recordedFailure = failure }
    }

    override func next() -> MLXArray {
        let key = super.next()
        let isFirstDraw = lock.withLock {
            draws += 1
            return draws == 1
        }
        if isFirstDraw {
            taskInstalled.wait()
            lock.withLock { task }?.cancel()
        }
        return key
    }
}

private final class RandomStateOmniVoiceProbe: @unchecked Sendable {
    private let lock = NSLock()
    private let taskInstalled = DispatchSemaphore(value: 0)
    private var task: Task<Void, Never>?
    private var recordedSamples: [Float] = []
    private var recordedFailure: String?

    var samples: [Float] {
        lock.withLock { recordedSamples }
    }

    var failure: String? {
        lock.withLock { recordedFailure }
    }

    func setTask(_ task: Task<Void, Never>) {
        lock.withLock { self.task = task }
        taskInstalled.signal()
    }

    func record(_ samples: [Float]) {
        lock.withLock { recordedSamples = samples }
    }

    func recordFailure(_ failure: String) {
        lock.withLock { recordedFailure = failure }
    }

    func cancel() {
        taskInstalled.wait()
        lock.withLock { task }?.cancel()
    }
}

private final class RandomStateOmniVoiceTokenizer: Tokenizers.Tokenizer, @unchecked Sendable {
    func tokenize(text: String) -> [String] { [text] }
    func encode(text: String) -> [Int] { [0] }
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [0] }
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

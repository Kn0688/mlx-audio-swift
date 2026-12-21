import Testing
import MLXAudioCore
import MLXAudioTTS
import MLXLLM

@Suite
struct MingClientCompilationTests {
    @Test func mingQwenTypesCoexistWithMLXLLMExports() {
        let mingType: Any.Type = MingQwen2Model.self
        let upstreamType: Any.Type = MLXLLM.Qwen2Model.self
        #expect(ObjectIdentifier(mingType) != ObjectIdentifier(upstreamType))
        let configuration = MingQwen2Configuration(
            hiddenSize: 8, hiddenLayers: 1, intermediateSize: 16,
            attentionHeads: 2, rmsNormEps: 1e-6, vocabularySize: 1, kvHeads: 1)
        #expect(configuration.hiddenSize == 8)
    }
}

import Foundation
@preconcurrency import MLX
import MLXAudioCore
import MLXNN
import HuggingFace

/// CT-Transformer punctuation model (FunASR SANM encoder).
/// Weights: Kn90688/mlx-punc-ct-transformer(-int8).
public final class CTTransformerPunctModel: Module {
    public let config: CTTransformerPunctConfig

    @ModuleInfo(key: "embed") var embed: Embedding
    @ModuleInfo(key: "encoder") var encoder: PuncSANMEncoder
    @ModuleInfo(key: "punc_linear") var puncLinear: Linear

    var tokenizer: PuncTokenizer?

    public init(config: CTTransformerPunctConfig) {
        self.config = config
        self._embed.wrappedValue = Embedding(
            embeddingCount: config.vocabSize, dimensions: config.embedDim)
        self._encoder.wrappedValue = PuncSANMEncoder(config: config)
        self._puncLinear.wrappedValue = Linear(config.embedDim, config.puncList.count)
    }

    /// [1, T, numPunc] logits for one token-id segment (no padding).
    public func punctLogits(_ ids: [Int32]) -> MLXArray {
        let x = MLXArray(ids).expandedDimensions(axis: 0)
        return puncLinear(encoder(embed(x)))
    }

    /// Argmax punctuation id per token.
    public func punctIDs(_ ids: [Int32]) -> [Int] {
        let logits = punctLogits(ids)[0]  // [T, P]
        return logits.argMax(axis: -1).asArray(Int.self)
    }

    // MARK: - sherpa-onnx aligned segmentation

    // Upstream sherpa-onnx constants, copied verbatim.
    private static let segmentSize = 20
    private static let maxLen = 200

    /// Port of sherpa-onnx OfflinePunctuationCtTransformerImpl::AddPunctuation
    /// (sherpa-onnx/csrc/offline-punctuation-ct-transformer-impl.h).
    /// `predict` maps a token-id segment to per-token punctuation ids;
    /// defaults to the model itself, injectable for tests.
    func punctuate(_ text: String, predict: ([Int32]) -> [Int]) -> String {
        if text.isEmpty { return "" }
        guard let tokenizer else { return text }

        let tokens = tokenizer.split(text)
        let tokenIDs = tokens.map { t in
            Int32(tokenizer.token2id[t.lowercased()] ?? tokenizer.unkID)
        }

        let seg = CTTransformerPunctModel.segmentSize
        let maxLen = CTTransformerPunctModel.maxLen
        // C++ float formula `ceil((n + seg - 1) / seg)`: for most n this
        // yields one more segment than exact integer ceil. The extra segment
        // re-processes the tail window [last, n) when the previous segment
        // ended on a dot before the token end, so it is NOT always empty —
        // replicate the C++ count verbatim (verified against sherpa-onnx).
        let numSegments = Int(ceil(Double(tokenIDs.count + seg - 1) / Double(seg)))

        var punctuations: [Int] = []
        var last = -1
        for i in 0..<numSegments {
            var thisStart = i * seg
            var thisEnd = min(thisStart + seg, tokenIDs.count)
            if last != -1 { thisStart = last }

            let ids = Array(tokenIDs[thisStart..<thisEnd])
            // The extra C++ segment is empty when the previous one consumed
            // all tokens (last == n); skip it (running argMax on an empty
            // array is unsafe, and nothing is left to append).
            if ids.isEmpty { continue }
            var thisPunct = predict(ids)
            let len = ids.count

            var dotIndex = -1
            var commaIndex = -1
            if thisPunct.count >= 2 {
                for m in stride(from: thisPunct.count - 2, through: 1, by: -1) {
                    let p = thisPunct[m]
                    if p == config.dotID || p == config.questID { dotIndex = m; break }
                    if commaIndex == -1 && p == config.commaID { commaIndex = m }
                }
            }

            if dotIndex == -1 && len >= maxLen && commaIndex != -1 {
                dotIndex = commaIndex
                thisPunct[dotIndex] = config.dotID
            }

            if dotIndex == -1 {
                if last == -1 { last = thisStart }
                if i == numSegments - 1 { dotIndex = thisPunct.count - 1 }
            } else {
                last = thisStart + dotIndex + 1
            }

            if dotIndex != -1 {
                punctuations.append(contentsOf: thisPunct[0...dotIndex])
            }
        }

        let dotStr = config.puncList[config.dotID]
        if punctuations.isEmpty { return text + dotStr }

        var pieces: [String] = []
        for i in 0..<punctuations.count {
            if i >= tokens.count { break }
            let w = tokens[i]
            if i > 0, let back = pieces.last,
               (back.utf8.first ?? 0xFF) < 0x80, (w.utf8.first ?? 0xFF) < 0x80 {
                pieces.append(" ")
            }
            pieces.append(w)
            if punctuations[i] != config.underlineID {
                pieces.append(config.puncList[punctuations[i]])
            }
        }

        let commaStr = config.puncList[config.commaID]
        let pauseStr = config.puncList[config.pauseID]
        let questStr = config.puncList[config.questID]
        if let lastPiece = pieces.last, lastPiece == commaStr || lastPiece == pauseStr {
            pieces[pieces.count - 1] = dotStr
        }
        if let lastPiece = pieces.last, lastPiece != dotStr && lastPiece != questStr {
            pieces.append(dotStr)
        }

        return pieces.joined()
    }

    /// Punctuate raw ASR text. Tokenizer must be loaded; otherwise returns
    /// the input unchanged (graceful degradation, same as SenseTranscription).
    public func addPunctuation(_ text: String) -> String {
        punctuate(text) { self.punctIDs($0) }
    }

    // MARK: - Loading

    static func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (key, value) in weights {
            var v = value
            // torch depthwise Conv1d [C, 1, K] -> MLX Conv1d [C, K, 1]
            if key.contains("fsmn_block.weight"), v.ndim == 3 {
                v = v.transposed(0, 2, 1)
            }
            out[key] = v
        }
        return out
    }

    public static func fromDirectory(_ modelDirectory: URL) throws -> CTTransformerPunctModel {
        let configURL = modelDirectory.appendingPathComponent("config.json")
        let configData = try Data(contentsOf: configURL)
        let config = try JSONDecoder().decode(CTTransformerPunctConfig.self, from: configData)
        let quantConfig = try? JSONDecoder().decode(PunctQuantizationConfig.self, from: configData)
        let model = CTTransformerPunctModel(config: config)

        let files = try FileManager.default.contentsOfDirectory(
            at: modelDirectory, includingPropertiesForKeys: nil)
        let safetensors = files
            .filter { $0.pathExtension == "safetensors" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }

        var weights: [String: MLXArray] = [:]
        for file in safetensors {
            weights.merge(try MLX.loadArrays(url: file)) { _, new in new }
        }
        let sanitized = sanitize(weights: weights)

        // Instantiate QuantizedLinear/QuantizedEmbedding only for layers whose
        // checkpoint carries quantized weights (`<path>.scales`).
        if let quantization = quantConfig?.quantization {
            quantize(model: model) { path, _ in
                guard sanitized["\(path).scales"] != nil else { return nil }
                return (groupSize: quantization.groupSize, bits: quantization.bits, mode: .affine)
            }
        }

        try model.update(
            parameters: ModuleParameters.unflattened(sanitized), verify: .all)

        let tokensURL = modelDirectory.appendingPathComponent("tokens.json")
        model.tokenizer = try? PuncTokenizer(tokensJSON: tokensURL)

        eval(model)
        return model
    }

    public static func fromPretrained(
        _ modelPath: String,
        cache: HubCache = .default
    ) async throws -> CTTransformerPunctModel {
        guard let repoID = Repo.ID(rawValue: modelPath) else {
            throw NSError(
                domain: "CTTransformerPunctModel", code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Invalid repository ID: \(modelPath)"])
        }
        let modelDirectory = try await ModelUtils.resolveOrDownloadModel(
            repoID: repoID,
            requiredExtension: "safetensors",
            additionalMatchingPatterns: ["tokens.json"],
            cache: cache)
        return try fromDirectory(modelDirectory)
    }
}

/// Flat `quantization` object from config.json (uniform group size / bits).
private struct PunctQuantizationConfig: Decodable {
    struct Quantization: Decodable {
        let groupSize: Int
        let bits: Int
        enum CodingKeys: String, CodingKey {
            case groupSize = "group_size"
            case bits
        }
    }
    let quantization: Quantization?
}

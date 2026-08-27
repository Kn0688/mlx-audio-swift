import Foundation

/// Configuration for the CT-Transformer (SANM) punctuation model, decoded
/// from the repo's config.json (converted from FunASR config.yaml).
public struct CTTransformerPunctConfig: Codable, Sendable {
    public let modelType: String
    public let vocabSize: Int
    public let embedDim: Int
    public let attentionHeads: Int
    public let linearUnits: Int
    public let numBlocks: Int
    public let kernelSize: Int
    public let sanmShift: Int
    /// Index in this list is the punctuation id; index 1 ("_") means "no punct".
    public let puncList: [String]

    public init(
        modelType: String = "ct-transformer-punct",
        vocabSize: Int = 272727,
        embedDim: Int = 256,
        attentionHeads: Int = 8,
        linearUnits: Int = 1024,
        numBlocks: Int = 4,
        kernelSize: Int = 11,
        sanmShift: Int = 0,
        puncList: [String] = ["<unk>", "_", "，", "。", "？", "、"]
    ) {
        self.modelType = modelType
        self.vocabSize = vocabSize
        self.embedDim = embedDim
        self.attentionHeads = attentionHeads
        self.linearUnits = linearUnits
        self.numBlocks = numBlocks
        self.kernelSize = kernelSize
        self.sanmShift = sanmShift
        self.puncList = puncList
    }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabSize = "vocab_size"
        case embedDim = "embed_dim"
        case attentionHeads = "attention_heads"
        case linearUnits = "linear_units"
        case numBlocks = "num_blocks"
        case kernelSize = "kernel_size"
        case sanmShift = "sanm_shift"
        case puncList = "punc_list"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try container.decodeIfPresent(String.self, forKey: .modelType) ?? "ct-transformer-punct"
        vocabSize = try container.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 272727
        embedDim = try container.decodeIfPresent(Int.self, forKey: .embedDim) ?? 256
        attentionHeads = try container.decodeIfPresent(Int.self, forKey: .attentionHeads) ?? 8
        linearUnits = try container.decodeIfPresent(Int.self, forKey: .linearUnits) ?? 1024
        numBlocks = try container.decodeIfPresent(Int.self, forKey: .numBlocks) ?? 4
        kernelSize = try container.decodeIfPresent(Int.self, forKey: .kernelSize) ?? 11
        sanmShift = try container.decodeIfPresent(Int.self, forKey: .sanmShift) ?? 0
        puncList = try container.decodeIfPresent([String].self, forKey: .puncList)
            ?? ["<unk>", "_", "，", "。", "？", "、"]
    }

    /// Id of "_" ("no punct"); falls back to 1 when "_" is absent from `puncList`.
    public var underlineID: Int { puncList.firstIndex(of: "_") ?? 1 }
    /// Id of "，"; falls back to 2 when "，" is absent from `puncList`.
    public var commaID: Int { puncList.firstIndex(of: "，") ?? 2 }
    /// Id of "。"; falls back to 3 when "。" is absent from `puncList`.
    public var dotID: Int { puncList.firstIndex(of: "。") ?? 3 }
    /// Id of "？"; falls back to 4 when "？" is absent from `puncList`.
    public var questID: Int { puncList.firstIndex(of: "？") ?? 4 }
    /// Id of "、"; falls back to 5 when "、" is absent from `puncList`.
    public var pauseID: Int { puncList.firstIndex(of: "、") ?? 5 }
}

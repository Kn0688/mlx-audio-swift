# CT-Transformer 标点恢复实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 mlx-audio-swift 新增 `MLXAudioPunct` 模块,实现 FunASR CT-Transformer(SANM)中英标点恢复,输出与 sherpa-onnx 版逐字对齐,并集成进 MLXSTTDemo。

**Architecture:** 新模块 `Sources/MLXAudioPunct`(依赖 MLXAudioCore),SANM encoder 复用 SenseVoice 已验证的 MLX 结构(PE 除外——见 Task 3 注意点);分词与分段/重组逻辑逐行移植 sherpa-onnx `offline-punctuation-ct-transformer-impl.h` 与 `text-utils.cc`;权重从 FunASR PyTorch checkpoint 转换,int8 weight-only 量化(Linear + Embedding)。

**Tech Stack:** Swift 6 / MLX / MLXNN(QuantizedEmbedding);转换工具 tools/punct-export(独立 SPM);Python venv(torch / safetensors / sherpa-onnx)仅用于转权重和生成对齐基准。

**Spec:** `docs/superpowers/specs/2026-08-27-ct-transformer-punctuation-design.md`

**重要约定(本仓库):**
- **不要自动 `git commit`/`git push`**——每个 Task 末尾的提交点只是提示,必须等用户明说"提交"再提交。
- 主包构建/测试用 xcodebuild(swift build 主包当前编不过,见环境备忘):
  ```bash
  xcodebuild build-for-testing -scheme MLXAudio-Package -destination 'platform=macOS' \
    MACOSX_DEPLOYMENT_TARGET=14.0 CODE_SIGNING_ALLOWED=NO
  xcodebuild test-without-building -scheme MLXAudio-Package -destination 'platform=macOS' \
    -skip-testing:'MLXAudioTests/SmokeTests' -parallel-testing-enabled NO CODE_SIGNING_ALLOWED=NO
  ```
- tools/punct-export 构建:`export TOOLCHAINS=org.swift.624202602241a && swift build`,并把 `tools/firered-export/.build/debug/mlx.metallib`(若存在)拷到 `tools/punct-export/.build/debug/`。
- HF 一律走 `export HF_ENDPOINT=https://hf-mirror.com`。

**参考实现(已核对过的关键事实):**
- sherpa-onnx 分段参数:`segment_size = 20`,`max_len = 200`;滑窗逻辑见 Task 4 代码。
- 标点表(punc_list,index 即 id):`0:"<unk>" 1:"_" 2:"，" 3:"。" 4:"？" 5:"、"`;dot_id=3, comma_id=2, quest_id=4, pause_id=5, underline_id=1。
- 权重来源:HF 镜像 `lucasjin/punc_ct-transformer_zh-cn-common-vocab272727-pytorch`(`model.pt` + `config.yaml` + `tokens.json`)。
- 对齐基准:`csukuangfj/sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12` 的 fp32 `model.onnx`,用 pip 包 `sherpa-onnx` 跑。
- checkpoint 键名(FunASR CTTransformer):`embed.weight`、`encoder.encoders.{i}.self_attn.{linear_q_k_v,linear_out}.{weight,bias}`、`encoder.encoders.{i}.self_attn.fsmn_block.weight`(torch 布局 `[256,1,11]`)、`encoder.encoders.{i}.feed_forward.{w_1,w_2}.{weight,bias}`、`encoder.encoders.{i}.{norm1,norm2}.{weight,bias}`、`encoder.after_norm.{weight,bias}`、`punc_linear.{weight,bias}`。

---

### Task 1: Package.swift 接入 + 模块骨架 + Config

**Files:**
- Modify: `Package.swift`(products / targets / testTarget 三处)
- Create: `Sources/MLXAudioPunct/Models/CTTransformerPunct/CTTransformerPunctConfig.swift`
- Test: `Tests/MLXAudioPunctTests.swift`

- [ ] **Step 1: Package.swift 加 product/target/test 依赖**

products 数组在 `.library(name: "MLXAudioG2P", ...)` 后加:

```swift
        // Punctuation restoration (CT-Transformer / SANM)
        .library(name: "MLXAudioPunct", targets: ["MLXAudioPunct"]),
```

legacy `MLXAudio` product 的 targets 列表末尾加 `"MLXAudioPunct"`。

targets 数组在 MLXAudioG2P target 后加:

```swift
        // MARK: - MLXAudioPunct
        .target(
            name: "MLXAudioPunct",
            dependencies: [
                "MLXAudioCore",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "HuggingFace", package: "swift-huggingface")
            ],
            path: "Sources/MLXAudioPunct",
            exclude: [
                "Models/CTTransformerPunct/README.md"
            ]
        ),
```

(README.md 在 Task 11 创建;exclude 先写上。)

testTarget `MLXAudioTests` 的 dependencies 加 `"MLXAudioPunct"`。

- [ ] **Step 2: 写 config 解码的失败测试**

`Tests/MLXAudioPunctTests.swift`:

```swift
import Foundation
import Testing

@testable import MLXAudioPunct

@Suite("CT-Transformer punct config")
struct PunctConfigTests {
    @Test func decodeConfig() throws {
        let json = """
        {
          "model_type": "ct-transformer-punct",
          "vocab_size": 272727,
          "embed_dim": 256,
          "attention_heads": 8,
          "linear_units": 1024,
          "num_blocks": 4,
          "kernel_size": 11,
          "sanm_shift": 0,
          "punc_list": ["<unk>", "_", "，", "。", "？", "、"]
        }
        """
        let config = try JSONDecoder().decode(
            CTTransformerPunctConfig.self, from: Data(json.utf8))
        #expect(config.modelType == "ct-transformer-punct")
        #expect(config.vocabSize == 272727)
        #expect(config.embedDim == 256)
        #expect(config.numBlocks == 4)
        #expect(config.puncList.count == 6)
        #expect(config.dotID == 3)
        #expect(config.commaID == 2)
        #expect(config.questID == 4)
        #expect(config.pauseID == 5)
        #expect(config.underlineID == 1)
    }
}
```

- [ ] **Step 3: 实现 config,跑测试通过**

`Sources/MLXAudioPunct/Models/CTTransformerPunct/CTTransformerPunctConfig.swift`:

```swift
import Foundation

/// Configuration for the CT-Transformer (SANM) punctuation model, decoded
/// from the repo's config.json (converted from FunASR config.yaml).
public struct CTTransformerPunctConfig: Codable, Sendable {
    public var modelType: String
    public var vocabSize: Int
    public var embedDim: Int
    public var attentionHeads: Int
    public var linearUnits: Int
    public var numBlocks: Int
    public var kernelSize: Int
    public var sanmShift: Int
    /// Index in this list is the punctuation id; index 1 ("_") means "no punct".
    public var puncList: [String]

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

    public var underlineID: Int { puncList.firstIndex(of: "_") ?? 1 }
    public var commaID: Int { puncList.firstIndex(of: "，") ?? 2 }
    public var dotID: Int { puncList.firstIndex(of: "。") ?? 3 }
    public var questID: Int { puncList.firstIndex(of: "？") ?? 4 }
    public var pauseID: Int { puncList.firstIndex(of: "、") ?? 5 }
}
```

同时建一个占位 `Sources/MLXAudioPunct/Models/CTTransformerPunct/README.md`(内容一句 "Punctuation model README,see Task 11",Task 11 补全)使目录非空。

Run: 上面的 xcodebuild build-for-testing + `xcodebuild test-without-testing ... -only-testing:'MLXAudioTests/PunctConfigTests'`。
Expected: PASS。

---

### Task 2: PuncTokenizer(移植 sherpa-onnx SplitUtf8/MergeCharactersIntoWords)

**Files:**
- Create: `Sources/MLXAudioPunct/Models/CTTransformerPunct/PuncTokenizer.swift`
- Test: `Tests/MLXAudioPunctTests.swift`(追加)

行为定义(逐行对应 sherpa-onnx `text-utils.cc`):
- 先按 UTF-8 字符切;再合并:
  - `n >= 3` 字节(CJK 等)、`n == 2 && !isSpecial`(西里尔/希腊文等)、`n == 1 && (ispunct 或 isspace)` → 独立 token(space 丢弃);
  - 否则(`n == 1` 普通 ASCII 字母数字,或 `n == 2 && isSpecial` 变音符)→ 与前后同类合并成词。
- `isSpecial` = 2 字节、首字节 0xC3,第二字节 ∈ 德/西/法变音符集合(代码内枚举,与 C++ 完全一致)。
- `isPunct` = C++ `std::ispunct` 且非 `'`(0x27),即 ASCII 区间 0x21-0x2F / 0x3A-0x40 / 0x5B-0x60 / 0x7B-0x7E 去掉 0x27。
- `encode`:token 小写化(Swift `lowercased()`,与 C++ towlower 等价域足够)后查表,OOV → unkID。

- [ ] **Step 1: 写失败测试**

追加到 `Tests/MLXAudioPunctTests.swift`:

```swift
@Suite("PuncTokenizer")
struct PuncTokenizerTests {
    let tokenizer = PuncTokenizer(tokens: [
        "<blank>", "<s>", "</s>", "<unk>", "a", "weather", "hello", ",", ".",
        "今", "天", "不", "错", "你", "好", "吗",
    ])

    @Test func splitChineseChars() {
        #expect(tokenizer.split("今天天气不错") == ["今", "天", "天", "气", "不", "错"])
    }

    @Test func splitMergesEnglishWords() {
        #expect(tokenizer.split("hello weather") == ["hello", "weather"])
    }

    @Test func splitMixedDropsSpaces() {
        #expect(tokenizer.split("今天 weather 不错") == ["今", "天", "weather", "不", "错"])
    }

    @Test func splitPunctStandalone() {
        #expect(tokenizer.split("hello, weather") == ["hello", ",", "weather"])
    }

    @Test func splitApostropheMerges() {
        // "'" 不是 ispunct(C++ 排除),与字母一起并词
        #expect(tokenizer.split("it's ok") == ["it's", "ok"])
    }

    @Test func encodeLowercaseAndUnk() {
        let ids = tokenizer.encode("Hello 你 xyz")
        // hello=6, 你=13, xyz→unk=3
        #expect(ids == [6, 13, 3])
    }
}
```

- [ ] **Step 2: 实现 tokenizer,测试通过**

`Sources/MLXAudioPunct/Models/CTTransformerPunct/PuncTokenizer.swift`:

```swift
import Foundation

/// Character/word tokenizer for the CT-Transformer punctuation model.
/// Ported from sherpa-onnx `SplitUtf8` + `MergeCharactersIntoWords`
/// (sherpa-onnx/csrc/text-utils.cc) so that tokenization — and therefore the
/// punctuated output — matches the sherpa-onnx implementation exactly.
public struct PuncTokenizer: Sendable {
    public let token2id: [String: Int]
    public let unkID: Int

    public init(tokens: [String]) {
        var map = [String: Int]()
        map.reserveCapacity(tokens.count)
        for (i, t) in tokens.enumerated() { map[t] = i }
        self.token2id = map
        self.unkID = map["<unk>"] ?? 0
    }

    /// Load tokens.json (a JSON array of strings; index = token id).
    public init(tokensJSON url: URL) throws {
        let data = try Data(contentsOf: url)
        let tokens = try JSONDecoder().decode([String].self, from: data)
        self.init(tokens: tokens)
    }

    /// C++ `IsPunct(char)`: std::ispunct(c) && c != '\'' (ASCII only).
    private static func isPunctByte(_ c: UInt8) -> Bool {
        guard c != 0x27 else { return false }  // '\''
        return (0x21...0x2F).contains(c) || (0x3A...0x40).contains(c)
            || (0x5B...0x60).contains(c) || (0x7B...0x7E).contains(c)
    }

    /// C++ `IsSpecial`: 2-byte char 0xC3 xx where xx is a German umlaut /
    /// Spanish / French diacritic second byte (union of the three sets in
    /// text-utils.cc).
    private static func isSpecialTwoByte(_ b: [UInt8]) -> Bool {
        guard b.count == 2, b[0] == 0xC3 else { return false }
        switch b[1] {
        case 0xA4, 0xB6, 0xBC, 0x84, 0x96, 0x9C, 0x9F,      // German
             0xA1, 0xA9, 0xAD, 0xB3, 0xBA, 0xB1, 0x81, 0x89,
             0x8D, 0x93, 0x9A, 0x91,                        // Spanish
             0xA0, 0xA8, 0xB9, 0xA7, 0xA2, 0xAA, 0xAE, 0xB4,
             0xBB, 0xAB, 0xAF, 0x80, 0x88, 0x99, 0x87, 0x82,
             0x8A, 0x8E, 0x94, 0x9B, 0x8B, 0x8F:            // French
            return true
        default:
            return false
        }
    }

    /// Split text into tokens: multi-byte chars standalone, runs of ASCII
    /// alphanumerics (and diacritics) merged into words, ASCII punctuation
    /// standalone, whitespace dropped. Mirrors sherpa-onnx SplitUtf8.
    public func split(_ text: String) -> [String] {
        var ans: [String] = []
        ans.reserveCapacity(text.count / 2)
        var pending: String?

        func flush() {
            if let p = pending { ans.append(p); pending = nil }
        }

        for scalar in text.unicodeScalars {
            let w = String(scalar)
            let b = Array(w.utf8)
            let n = b.count

            if n >= 3
                || (n == 2 && !PuncTokenizer.isSpecialTwoByte(b))
                || (n == 1 && (PuncTokenizer.isPunctByte(b[0]) || b[0] == 0x20 || b[0] == 0x09
                                || b[0] == 0x0A || b[0] == 0x0D))
            {
                flush()
                let isSpace = n == 1 && (b[0] == 0x20 || b[0] == 0x09 || b[0] == 0x0A || b[0] == 0x0D)
                if !isSpace { ans.append(w) }
            } else if n == 1 || (n == 2 && PuncTokenizer.isSpecialTwoByte(b)) {
                pending = (pending ?? "") + w
            }
            // (C++ logs "Ignore" for anything else; unreachable for valid UTF-8)
        }
        flush()
        return ans
    }

    /// Tokenize + lowercase + map to ids; OOV maps to unkID.
    public func encode(_ text: String) -> [Int32] {
        split(text).map { t in
            Int32(token2id[t.lowercased()] ?? unkID)
        }
    }
}
```

注意:C++ `MergeCharactersIntoWords` 里 3 字节的 `’`(0xE2 0x80 0x99)虽在 `IsSpecial` 里,但先命中 `w.size() >= 3` 分支 → 独立 token。Swift 版同样处理(n>=3 先判),不要"修正"这个行为——逐字对齐优先。

Run xcodebuild 测试 `-only-testing:'MLXAudioTests/PuncTokenizerTests'`。Expected: PASS。

---

### Task 3: SANM encoder + 模型前向

**Files:**
- Create: `Sources/MLXAudioPunct/Models/CTTransformerPunct/SANMEncoder.swift`
- Create: `Sources/MLXAudioPunct/Models/CTTransformerPunct/CTTransformerPunctModel.swift`(本 Task 只写模型结构与 `punctLogits`,加载在 Task 5)
- Test: `Tests/MLXAudioPunctTests.swift`(追加)

**关键差异(与 SenseVoice 实现相比):**
- 位置编码必须用 **FunASR 标准 SinusoidalPositionEncoder**:0-based position、`div = exp(arange(0,d,2) * -log(10000)/d)`、`pe[:, 0::2]=sin, pe[:, 1::2]=cos` 交错,`x = x * sqrt(d) + pe`。**不要**复制 SenseVoice 的 PE(它 1-based、concat 而非交错、分母 halfDim-1——是 SenseVoice 私有变体)。
- SANM block 结构(MHSA + FSMN + FFN,pre-norm)与 `SenseVoiceModel.swift` 的 `SenseVoiceMultiHeadedAttentionSANM` / `SenseVoiceEncoderLayerSANM` 一致,可以直接移植:`linear_q_k_v` → 切 q/k/v,FSMN 对 v 做 depthwise conv(left pad (kernel-1)/2 + sanmShift),attention 用 `MLXFast.scaledDotProductAttention` mask=nil(分段无 padding),输出 `linearOut(att) + fsmnMemory`。
- encoder:`encoders` 数组 + `after_norm`,无 encoders0/tp_encoders。

- [ ] **Step 1: 写失败测试(小配置前向 shape)**

追加:

```swift
@Suite("CTTransformerPunctModel forward")
struct PunctModelForwardTests {
    @Test func forwardShape() {
        let config = CTTransformerPunctConfig(
            modelType: "ct-transformer-punct", vocabSize: 16, embedDim: 32,
            attentionHeads: 4, linearUnits: 64, numBlocks: 2,
            kernelSize: 3, sanmShift: 0,
            puncList: ["<unk>", "_", "，", "。", "？", "、"]
        )
        let model = CTTransformerPunctModel(config: config)
        let logits = model.punctLogits([1, 2, 3, 4, 5])
        #expect(logits.shape == [1, 5, 6])
        eval(logits)
        // argmax 接口可用
        let ids = model.punctIDs([1, 2, 3, 4, 5])
        #expect(ids.count == 5)
        #expect(ids.allSatisfy { (0..<6).contains($0) })
    }
}
```

- [ ] **Step 2: 实现 SANMEncoder.swift**

```swift
@preconcurrency import MLX
import MLXFast
import MLXNN

/// FunASR standard SinusoidalPositionEncoder (NOT the SenseVoice variant):
/// 0-based positions, interleaved sin/cos, x = x * sqrt(d) + pe.
final class PuncSinusoidalPositionEncoder {
    let dModel: Int
    let xscale: Float

    init(dModel: Int) {
        self.dModel = dModel
        self.xscale = Float(dModel).squareRoot()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let t = x.shape[1]
        let position = MLX.arange(t, dtype: .float32).expandedDimensions(axis: 1)
        let divTerm = MLX.exp(
            MLX.arange(0, dModel, 2, dtype: .float32)
                * MLXArray(-log(10000.0) / Float(dModel)))
        let angles = position * divTerm.expandedDimensions(axis: 0)  // [t, d/2]
        // interleave sin/cos: pe[:, 0::2] = sin, pe[:, 1::2] = cos
        let pe = MLX.stacked([MLX.sin(angles), MLX.cos(angles)], axis: 2)
            .reshaped([t, dModel])
        return x * MLXArray(xscale) + pe.expandedDimensions(axis: 0).asType(x.dtype)
    }
}

final class PuncPositionwiseFeedForward: Module {
    @ModuleInfo(key: "w_1") var w1: Linear
    @ModuleInfo(key: "w_2") var w2: Linear

    init(idim: Int, hiddenUnits: Int) {
        self._w1.wrappedValue = Linear(idim, hiddenUnits)
        self._w2.wrappedValue = Linear(hiddenUnits, idim)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        w2(relu(w1(x)))
    }
}

/// SANM self-attention: MHSA + FSMN memory block. Ported from
/// Sources/MLXAudioSTT/Models/SenseVoice/SenseVoiceModel.swift
/// (SenseVoiceMultiHeadedAttentionSANM), itself aligned with FunASR.
final class PuncMultiHeadedAttentionSANM: Module {
    let dK: Int
    let heads: Int
    let nFeat: Int
    let leftPadding: Int
    let rightPadding: Int

    @ModuleInfo(key: "linear_out") var linearOut: Linear
    @ModuleInfo(key: "linear_q_k_v") var linearQKV: Linear
    @ModuleInfo(key: "fsmn_block") var fsmnBlock: Conv1d

    init(nHead: Int, inFeat: Int, nFeat: Int, kernelSize: Int = 11, sanmShift: Int = 0) {
        self.dK = nFeat / nHead
        self.heads = nHead
        self.nFeat = nFeat
        self._linearOut.wrappedValue = Linear(nFeat, nFeat)
        self._linearQKV.wrappedValue = Linear(inFeat, nFeat * 3)
        self._fsmnBlock.wrappedValue = Conv1d(
            inputChannels: nFeat, outputChannels: nFeat, kernelSize: kernelSize,
            stride: 1, padding: 0, groups: nFeat, bias: false)

        var leftPadding = (kernelSize - 1) / 2
        if sanmShift > 0 { leftPadding += sanmShift }
        self.leftPadding = leftPadding
        self.rightPadding = kernelSize - 1 - leftPadding
    }

    private func forwardFSMN(_ inputs: MLXArray) -> MLXArray {
        let padded = MLX.padded(
            inputs, widths: [.init(0), .init((leftPadding, rightPadding)), .init(0)])
        return fsmnBlock(padded) + inputs
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let batch = x.shape[0]
        let time = x.shape[1]

        let split = MLX.split(linearQKV(x), parts: 3, axis: -1)
        let fsmnMemory = forwardFSMN(split[2])

        let qHeads = split[0].reshaped([batch, time, heads, dK]).transposed(0, 2, 1, 3)
        let kHeads = split[1].reshaped([batch, time, heads, dK]).transposed(0, 2, 1, 3)
        let vHeads = split[2].reshaped([batch, time, heads, dK]).transposed(0, 2, 1, 3)

        let attOut = MLXFast.scaledDotProductAttention(
            queries: qHeads, keys: kHeads, values: vHeads,
            scale: 1.0 / sqrt(Float(dK)), mask: nil)

        var merged = attOut.transposed(0, 2, 1, 3).reshaped([batch, time, nFeat])
        merged = linearOut(merged)
        return merged + fsmnMemory
    }
}

final class PuncEncoderLayerSANM: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: PuncMultiHeadedAttentionSANM
    @ModuleInfo(key: "feed_forward") var feedForward: PuncPositionwiseFeedForward
    @ModuleInfo(key: "norm1") var norm1: LayerNorm
    @ModuleInfo(key: "norm2") var norm2: LayerNorm

    init(size: Int, heads: Int, linearUnits: Int, kernelSize: Int, sanmShift: Int) {
        self._selfAttn.wrappedValue = PuncMultiHeadedAttentionSANM(
            nHead: heads, inFeat: size, nFeat: size,
            kernelSize: kernelSize, sanmShift: sanmShift)
        self._feedForward.wrappedValue = PuncPositionwiseFeedForward(
            idim: size, hiddenUnits: linearUnits)
        self._norm1.wrappedValue = LayerNorm(dimensions: size)
        self._norm2.wrappedValue = LayerNorm(dimensions: size)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // normalize_before = true
        var y = x + selfAttn(norm1(x))
        y = y + feedForward(norm2(y))
        return y
    }
}

final class PuncSANMEncoder: Module {
    let pe: PuncSinusoidalPositionEncoder

    @ModuleInfo(key: "encoders") var encoders: [PuncEncoderLayerSANM]
    @ModuleInfo(key: "after_norm") var afterNorm: LayerNorm

    init(config: CTTransformerPunctConfig) {
        self.pe = PuncSinusoidalPositionEncoder(dModel: config.embedDim)
        self._encoders.wrappedValue = (0..<config.numBlocks).map { _ in
            PuncEncoderLayerSANM(
                size: config.embedDim, heads: config.attentionHeads,
                linearUnits: config.linearUnits,
                kernelSize: config.kernelSize, sanmShift: config.sanmShift)
        }
        self._afterNorm.wrappedValue = LayerNorm(dimensions: config.embedDim)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var hidden = pe(x)
        for layer in encoders { hidden = layer(hidden) }
        return afterNorm(hidden)
    }
}
```

- [ ] **Step 3: 实现 CTTransformerPunctModel.swift(结构 + 前向)**

```swift
import Foundation
import HuggingFace
@preconcurrency import MLX
import MLXAudioCore
import MLXNN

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

    // addPunctuation / fromDirectory / fromPretrained 见 Task 4 / Task 5
}
```

- [ ] **Step 4: 跑测试**

xcodebuild `-only-testing:'MLXAudioTests/PunctModelForwardTests'`。Expected: PASS。

---

### Task 4: addPunctuation 分段/重组逻辑(对齐 sherpa-onnx)

**Files:**
- Modify: `Sources/MLXAudioPunct/Models/CTTransformerPunct/CTTransformerPunctModel.swift`
- Test: `Tests/MLXAudioPunctTests.swift`(追加)

逐行移植 `offline-punctuation-ct-transformer-impl.h` 的 `AddPunctuation`。为可离线单测,推理通过注入的 `predict: ([Int32]) -> [Int]` 完成(默认用 `self.punctIDs`)。

- [ ] **Step 1: 写失败测试(stub predictor 驱动分段逻辑)**

```swift
@Suite("addPunctuation segmentation/reassembly")
struct PunctLogicTests {
    func makeModel() -> CTTransformerPunctModel {
        CTTransformerPunctModel(config: CTTransformerPunctConfig(
            modelType: "ct-transformer-punct", vocabSize: 16, embedDim: 32,
            attentionHeads: 4, linearUnits: 64, numBlocks: 1,
            kernelSize: 3, sanmShift: 0,
            puncList: ["<unk>", "_", "，", "。", "？", "、"]
        ))
    }

    @Test func englishSpaceReassembly() {
        // 两个 ASCII token 相邻补空格;中文与英文间不补。
        let model = makeModel()
        let out = model.punctuate("hello world 你好") { ids in
            // 全 "_"(无标点),最后强制补 "。"
            Array(repeating: 1, count: ids.count)
        }
        #expect(out == "hello world你好。")
    }

    @Test func dotAndCommaPlacement() {
        let model = makeModel()
        // tokens: 你 好 吗 → 吗 后 "？"
        let out = model.punctuate("你好吗") { _ in [1, 1, 4] }
        #expect(out == "你好吗?")  // 注意:输出的是全角 "？"
    }

    @Test func trailingCommaBecomesDot() {
        let model = makeModel()
        let out = model.punctuate("你好今天") { _ in [1, 2, 1, 1] }
        // 末尾 token punct="_",不是 comma/pause,直接补 "。"
        #expect(out == "你好,今天。")
    }

    @Test func emptyReturnsEmpty() {
        #expect(makeModel().punctuate("") { _ in [] } == "")
    }
}
```

(测试 2 修正:`punctuate("你好吗")` 的 punct id 4 = "？",期望输出 "你好吗？"——写测试时用全角。)

- [ ] **Step 2: 实现 punctuate + addPunctuation**

追加到 `CTTransformerPunctModel`:

```swift
    // MARK: - sherpa-onnx aligned segmentation

    private static let segmentSize = 20
    private static let maxLen = 200

    /// Port of sherpa-onnx OfflinePunctuationCtTransformerImpl::AddPunctuation.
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
        let numSegments = (tokenIDs.count + seg - 1) / seg

        var punctuations: [Int] = []
        var last = -1
        for i in 0..<numSegments {
            var thisStart = i * seg
            var thisEnd = min(thisStart + seg, tokenIDs.count)
            if last != -1 { thisStart = last }

            let ids = Array(tokenIDs[thisStart..<thisEnd])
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
```

- [ ] **Step 3: 跑测试**

`-only-testing:'MLXAudioTests/PunctLogicTests'`。Expected: PASS。

---

### Task 5: 权重加载(fromDirectory / fromPretrained / sanitize / 量化)

**Files:**
- Modify: `Sources/MLXAudioPunct/Models/CTTransformerPunct/CTTransformerPunctModel.swift`

照 `SenseVoiceModel.fromDirectory` 模式:sanitize(fsmn_block transpose)+ config.json `quantization` 对象驱动的 `quantize(model:)` 谓词(只替换带 `.scales` 的层;`quantizeSingle` 同时支持 Linear 和 Embedding)。

- [ ] **Step 1: 追加加载代码**

```swift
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
```

- [ ] **Step 2: 编译通过**

xcodebuild build-for-testing。Expected: BUILD SUCCEEDED。

---

### Task 6: 权重转换脚本(model.pt → MLX safetensors + config.json)

**Files:**
- Create: `tools/punct-export/scripts/requirements.txt`
- Create: `tools/punct-export/scripts/dump_weights.py`
- Create: `tools/punct-export/scripts/download_src.sh`

- [ ] **Step 1: requirements.txt**

```
torch
safetensors
pyyaml
numpy
```

- [ ] **Step 2: download_src.sh(拉原始 checkpoint 与对齐基准)**

```bash
#!/bin/bash
# 下载 FunASR 原始 checkpoint 和 sherpa-onnx fp32 onnx(对齐基准)到 tools/punct-export/src/
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p src/pytorch src/onnx
export HF_ENDPOINT=https://hf-mirror.com
BASE_PYTORCH="https://hf-mirror.com/lucasjin/punc_ct-transformer_zh-cn-common-vocab272727-pytorch/resolve/main"
BASE_ONNX="https://hf-mirror.com/csukuangfj/sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12/resolve/main"
for f in model.pt config.yaml tokens.json example/punc_example.txt; do
  [ -f "src/pytorch/$f" ] || curl -L --create-dirs -o "src/pytorch/$f" "$BASE_PYTORCH/$f"
done
for f in model.onnx tokens.json; do
  [ -f "src/onnx/$f" ] || curl -L -o "src/onnx/$f" "$BASE_ONNX/$f"
done
echo done
```

`chmod +x`。

- [ ] **Step 3: dump_weights.py**

```python
#!/usr/bin/env python3
"""FunASR ct-transformer punc checkpoint (model.pt) -> MLX safetensors.

usage: dump_weights.py <src_dir> <out_dir>
src_dir 含 model.pt / config.yaml / tokens.json;out_dir 输出
model.safetensors(fp32,torch 布局)+ config.json + tokens.json。

checkpoint 键名原样保留(FunASR 布局),加载端 sanitize() 负责
fsmn_block 的转置——与 SenseVoice 同一约定。
"""
import json
import shutil
import sys
from pathlib import Path

import torch
import yaml
from safetensors.torch import save_file

EXPECTED_KEYS = {
    "embed.weight",
    "punc_linear.weight", "punc_linear.bias",
    "encoder.after_norm.weight", "encoder.after_norm.bias",
}
LAYER_SUFFIXES = [
    "self_attn.linear_q_k_v.weight", "self_attn.linear_q_k_v.bias",
    "self_attn.linear_out.weight", "self_attn.linear_out.bias",
    "self_attn.fsmn_block.weight",
    "feed_forward.w_1.weight", "feed_forward.w_1.bias",
    "feed_forward.w_2.weight", "feed_forward.w_2.bias",
    "norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias",
]


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    cfg = yaml.safe_load((src / "config.yaml").read_text())
    ec = cfg["encoder_conf"]
    punc_list = cfg["model_conf"]["punc_list"]
    num_blocks = ec["num_blocks"]

    sd = torch.load(src / "model.pt", map_location="cpu", weights_only=True)
    sd = {k: v.float() for k, v in sd.items()}

    expected = set(EXPECTED_KEYS)
    for i in range(num_blocks):
        expected |= {f"encoder.encoders.{i}.{s}" for s in LAYER_SUFFIXES}
    missing = expected - set(sd)
    extra = set(sd) - expected
    assert not missing, f"missing keys: {sorted(missing)}"
    if extra:
        print(f"warning: dropping unexpected keys: {sorted(extra)}")
        sd = {k: v for k, v in sd.items() if k in expected}

    vocab = json.loads((src / "tokens.json").read_text())
    assert sd["embed.weight"].shape[0] == len(vocab), (
        f"embed rows {sd['embed.weight'].shape[0]} != vocab {len(vocab)}")

    out.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(out / "model.safetensors"))

    config = {
        "model_type": "ct-transformer-punct",
        "vocab_size": len(vocab),
        "embed_dim": ec["input_size"],
        "attention_heads": ec["attention_heads"],
        "linear_units": ec["linear_units"],
        "num_blocks": num_blocks,
        "kernel_size": ec["kernel_size"],
        "sanm_shift": ec.get("sanm_shfit", ec.get("sanm_shift", 0)),  # yaml 里是 sanm_shfit(拼写错误,保留兼容)
        "punc_list": punc_list,
    }
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2))
    shutil.copy(src / "tokens.json", out / "tokens.json")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 建 venv、下载、转换**

```bash
cd tools/punct-export
python3 -m venv .venv && .venv/bin/pip install -r scripts/requirements.txt
scripts/download_src.sh
.venv/bin/python scripts/dump_weights.py src/pytorch out/fp32
ls -lh out/fp32   # model.safetensors ~290MB + config.json + tokens.json
```

Expected:无 missing keys 断言失败;若断言失败,打印 `sd.keys()` 实际键名并修正映射(这是转换最容易踩的坑,以实际 checkpoint 为准)。

---

### Task 7: tools/punct-export Swift 包 + bench 工具 + sherpa-onnx 对齐基准

**Files:**
- Create: `tools/punct-export/Package.swift`
- Create: `tools/punct-export/Sources/bench/main.swift`
- Create: `tools/punct-export/scripts/gen_expected.py`
- Create: `tools/punct-export/README.md`

- [ ] **Step 1: Package.swift**(照 sensevoice-export)

```swift
// swift-tools-version:6.2
import PackageDescription

// Standalone tool package for CT-Transformer punctuation model quantization
// and benchmarking. Depends on the parent mlx-audio-swift package by path.
let package = Package(
    name: "punct-export",
    platforms: [.macOS(.v14)],
    dependencies: [
        .package(path: "../.."),
        .package(url: "https://github.com/ml-explore/mlx-swift.git", .upToNextMajor(from: "0.30.6")),
    ],
    targets: [
        .executableTarget(
            name: "bench",
            dependencies: [
                .product(name: "MLXAudioPunct", package: "mlx-audio-swift"),
                .product(name: "MLXAudioCore", package: "mlx-audio-swift"),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ],
            path: "Sources/bench"
        ),
        .executableTarget(
            name: "quantize",
            dependencies: [
                .product(name: "MLXAudioPunct", package: "mlx-audio-swift"),
                .product(name: "MLXAudioCore", package: "mlx-audio-swift"),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ],
            path: "Sources/quantize"
        ),
    ]
)
```

- [ ] **Step 2: bench/main.swift**

```swift
import Foundation
import MLX
import MLXAudioCore
import MLXAudioPunct
import MLXNN

func err(_ s: String) {
    FileHandle.standardError.write((s + "\n").data(using: .utf8)!)
}

// bench <model_dir> [expected.json]
// 对内置样例(或 expected.json 里的所有文本)跑 addPunctuation,
// 打印结果与耗时;给了 expected.json 时逐条对比 sherpa-onnx 输出。

let args = CommandLine.arguments
guard args.count >= 2 else {
    err("usage: bench <model_dir> [expected.json]")
    exit(1)
}

let samples: [String] = [
    "今天我们来讲一下transformer的原理首先它是谷歌提出来的",
    "大家好我是费国栋欢迎收看今天的节目",
    "its a beautiful day outside and i think we should go for a walk in the park",
    "今天的meeting我们discuss一下project的timeline大家有什么问题吗",
]

do {
    let model = try CTTransformerPunctModel.fromDirectory(
        URL(fileURLWithPath: args[1]))

    var texts = samples
    var expected: [String: String] = [:]
    if args.count > 2,
       let data = try? Data(contentsOf: URL(fileURLWithPath: args[2])),
       let obj = try? JSONDecoder().decode([String: String].self, from: data) {
        texts = Array(obj.keys).sorted()
        expected = obj
    }

    var mismatches = 0
    for text in texts {
        let t0 = CFAbsoluteTimeGetCurrent()
        let out = model.addPunctuation(text)
        let dt = CFAbsoluteTimeGetCurrent() - t0
        print("[\(String(format: "%.3f", dt))s] \(text)")
        print("  -> \(out)")
        if let exp = expected[text] {
            if out == exp {
                print("  ✓ match sherpa-onnx")
            } else {
                mismatches += 1
                print("  ✗ sherpa-onnx: \(exp)")
            }
        }
    }
    if !expected.isEmpty {
        print(mismatches == 0 ? "ALL MATCH" : "MISMATCHES: \(mismatches)")
    }
} catch {
    err("error: \(error)")
    exit(1)
}
```

- [ ] **Step 3: gen_expected.py(sherpa-onnx 基准)**

```python
#!/usr/bin/env python3
"""用 sherpa-onnx 的 fp32 onnx 模型生成对齐基准 expected.json。

usage: gen_expected.py <onnx_model_dir> <out.json>
onnx_model_dir 含 model.onnx + tokens.json(scripts/download_src.sh 已下载)。
样例文本 = bench/main.swift 内置样例 + src/pytorch/example/punc_example.txt。
"""
import json
import sys
from pathlib import Path

import sherpa_onnx

SAMPLES = [
    "今天我们来讲一下transformer的原理首先它是谷歌提出来的",
    "大家好我是费国栋欢迎收看今天的节目",
    "its a beautiful day outside and i think we should go for a walk in the park",
    "今天的meeting我们discuss一下project的timeline大家有什么问题吗",
]


def main() -> None:
    model_dir, out_path = sys.argv[1], sys.argv[2]
    punct = sherpa_onnx.OfflinePunctuation(
        sherpa_onnx.OfflinePunctuationConfig(
            model=sherpa_onnx.OfflinePunctuationModelConfig(
                ct_transformer=str(Path(model_dir) / "model.onnx"),
                num_threads=2,
            )
        )
    )
    texts = list(SAMPLES)
    example = Path(model_dir).parent.parent / "pytorch" / "example" / "punc_example.txt"
    if example.exists():
        for line in example.read_text().splitlines():
            line = line.strip()
            if line:
                texts.append(line)

    result = {}
    for t in texts:
        result[t] = punct.add_punct(t)
        print(f"{t}\n  -> {result[t]}")
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"wrote {out_path} ({len(result)} samples)")


if __name__ == "__main__":
    main()
```

`requirements.txt` 追加 `sherpa-onnx`(用于本脚本)。

- [ ] **Step 4: 构建、生成基准、对齐**

```bash
cd tools/punct-export
export TOOLCHAINS=org.swift.624202602241a
swift build 2>&1 | tail -5
cp ../firered-export/.build/debug/mlx.metallib .build/debug/ 2>/dev/null || true
.venv/bin/pip install sherpa-onnx
.venv/bin/python scripts/gen_expected.py src/onnx out/expected.json
export MLX_METAL_PATH="$PWD/.build/debug/mlx.metallib"   # 若默认 metallib 加载失败
.build/debug/bench out/fp32 out/expected.json
```

Expected:`ALL MATCH`。若不匹配,先对比 tokenizer 输出(split/encode 对样例文本打 id 序列,与 sherpa-onnx `--debug` 或手工推),再对比 logits(可用 Python onnxruntime 直接跑同一段 ids 对比中间输出)。

---

### Task 8: quantize 工具 + int8 模型验证

**Files:**
- Create: `tools/punct-export/Sources/quantize/main.swift`

- [ ] **Step 1: quantize/main.swift**

```swift
import Foundation
import MLX
import MLXAudioCore
import MLXAudioPunct
import MLXNN

func err(_ s: String) {
    FileHandle.standardError.write((s + "\n").data(using: .utf8)!)
}

// quantize <out_dir> [bits=8] [group=64] <model_dir>
// 对所有 Linear + embed(Embedding)做 weight-only int8 量化,
// 输出 model.safetensors + config.json(带 quantization 对象)+ tokens.json。

let args = CommandLine.arguments
guard args.count >= 2 else {
    err("usage: quantize <out_dir> [bits] [group_size] <model_dir>")
    exit(1)
}
let outDir = args[1]
let bits = args.count > 2 ? Int(args[2])! : 8
let group = args.count > 3 ? Int(args[3])! : 64
let modelArg = args.count > 4 ? args[4] : "out/fp32"

do {
    let sourceDir = URL(fileURLWithPath: modelArg)
    err("loading \(sourceDir.path) ...")
    let model = try CTTransformerPunctModel.fromDirectory(sourceDir)

    err("quantizing: bits=\(bits) group_size=\(group)")
    quantize(model: model) { path, module in
        if let linear = module as? Linear {
            guard linear.weight.shape[1] % group == 0 else { return nil }
            return (groupSize: group, bits: bits, mode: .affine)
        }
        if module is Embedding {
            return (groupSize: group, bits: bits, mode: .affine)
        }
        return nil
    }
    eval(model)

    var arrays: [String: MLXArray] = [:]
    for (key, value) in model.parameters().flattened() {
        // fsmn_block.weight 写回 checkpoint 布局(见 SenseVoice quantize 同一约定)
        if key.contains("fsmn_block.weight"), value.ndim == 3 {
            arrays[key] = value.transposed(0, 2, 1)
        } else {
            arrays[key] = value
        }
    }

    try FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
    let outURL = URL(fileURLWithPath: outDir)
    try save(arrays: arrays, url: outURL.appendingPathComponent("model.safetensors"))

    // config.json 补 quantization 对象
    let configURL = sourceDir.appendingPathComponent("config.json")
    var config = try JSONSerialization.jsonObject(with: Data(contentsOf: configURL)) as! [String: Any]
    config["quantization"] = ["group_size": group, "bits": bits]
    let data = try JSONSerialization.data(withJSONObject: config, options: [.prettyPrinted, .sortedKeys])
    try data.write(to: outURL.appendingPathComponent("config.json"))

    try FileManager.default.copyItem(
        at: sourceDir.appendingPathComponent("tokens.json"),
        to: outURL.appendingPathComponent("tokens.json"))
    err("wrote \(outDir)")
} catch {
    err("error: \(error)")
    exit(1)
}
```

- [ ] **Step 2: 量化 + 验证**

```bash
.build/debug/quantize out/int8 8 64 out/fp32
ls -lh out/int8        # 期望 ~80MB 量级
.build/debug/bench out/int8 out/expected.json
```

Expected:int8 输出与 expected.json 一致,或仅个别标点差异(在文档记录差异条数)。

---

### Task 9: 网络对齐测试(Swift Testing,默认 skip)

**Files:**
- Modify: `Tests/MLXAudioPunctTests.swift`

- [ ] **Step 1: 追加对齐测试**

照 `Tests/MLXAudioSmokeTests.swift` 的网络测试模式(默认在 CI 跳过):

```swift
@Suite("Punct alignment (network, downloads model)", .serialized)
struct PunctAlignmentTests {
    @Test func matchesSherpaOnnxReference() async throws {
        // 需要本地已转换模型与基准:tools/punct-export/out/{fp32,expected.json}
        let dir = URL(fileURLWithPath: "tools/punct-export/out/fp32")
        let expectedURL = URL(fileURLWithPath: "tools/punct-export/out/expected.json")
        guard FileManager.default.fileExists(atPath: dir.appendingPathComponent("model.safetensors").path),
              let data = try? Data(contentsOf: expectedURL),
              let expected = try? JSONDecoder().decode([String: String].self, from: data)
        else {
            print("SKIP: run tools/punct-export pipeline first")
            return
        }
        let model = try CTTransformerPunctModel.fromDirectory(dir)
        for (text, exp) in expected.sorted(by: { $0.key < $1.key }) {
            #expect(model.addPunctuation(text) == exp, "mismatch for: \(text)")
        }
    }
}
```

（该测试依赖 Task 7 产物，默认环境下自动 skip,CI 不受影响。)

---

### Task 10: MLXSTTDemo 集成

**Files:**
- Modify: `Examples/MLXSTTDemo/project.yml`(dependencies 加 MLXAudioPunct)
- Modify: `Examples/MLXSTTDemo/MLXSTTDemo/Transcriber.swift`
- Modify: `Examples/MLXSTTDemo/MLXSTTDemo/ContentView.swift`(加开关 UI)

- [ ] **Step 1: project.yml 加依赖**

`dependencies:` 列表加:

```yaml
      - package: mlx-audio-swift
        product: MLXAudioPunct
```

- [ ] **Step 2: Transcriber 集成**

在 `Transcriber.swift`:
- `import MLXAudioPunct`
- 加属性:`private var punctModel: CTTransformerPunctModel?` 与开关 `var punctuationEnabled = true`(@MainActor 可绑 UI)
- 惰性加载(照 loadVAD 的模式,HF repo `Kn90688/mlx-punc-ct-transformer-int8`,带进度日志)
- 整段转写完成后:`if punctuationEnabled { text = punctModel.addPunctuation(text) }`——在写结果文件之前;加载失败打日志并保留原文（优雅降级，对齐 SenseTranscription 行为）

- [ ] **Step 3: ContentView 加"标点恢复"开关**

照现有开关样式加 Toggle 绑定 `transcriber.punctuationEnabled`。

- [ ] **Step 4: 重新生成工程 + 构建**

```bash
cd Examples/MLXSTTDemo && ./generate.sh
xcodebuild -project MLXSTTDemo.xcodeproj -scheme MLXSTTDemo \
  -destination 'platform=iOS Simulator,name=iPhone 16' build 2>&1 | tail -3
```

Expected: BUILD SUCCEEDED。真机验证由用户做。

---

### Task 11: 文档收尾

**Files:**
- Create/Modify: `Sources/MLXAudioPunct/Models/CTTransformerPunct/README.md`
- Modify: `AGENTS.md`
- Modify: `tools/punct-export/README.md`

- [ ] **Step 1: 模型 README**——模型来源、架构参数、用法（`fromPretrained` + `addPunctuation`)、转换/量化命令、对齐验证结果（Task 7/8 的 bench 输出结论）。
- [ ] **Step 2: AGENTS.md**——Repository layout 加 `Sources/MLXAudioPunct` 一行；`tools/` 列表加 `punct-export`；模块依赖图说明 MLXAudioPunct 依赖 MLXAudioCore。
- [ ] **Step 3: tools/punct-export/README.md**——照 sensevoice-export README:venv 建法、TOOLCHAINS、mlx.metallib 拷贝、三个脚本/两个可执行用法。
- [ ] **Step 4: 全量验证**——xcodebuild build-for-testing + test-without-building(skip Smoke)全绿。

---

### Task 12: 模型上传(用户确认后执行)

- fp32 → `Kn90688/mlx-punc-ct-transformer`,int8 → `Kn90688/mlx-punc-ct-transformer-int8`
- 用 `HF_ENDPOINT=https://hf-mirror.com huggingface-cli upload`(或让用户在网页传)
- 上传后删除本地 `tools/punct-export/out`、`src` 与 venv 缓存（模型在 HF 上）

## Self-Review 记录

- Spec 覆盖:模块/API(Task 1/3/5)、tokenizer 与分段对齐(Task 2/4)、转换/量化工具(Task 6/8)、测试(Task 1-5/9)、demo 集成(Task 10)、发布(Task 12)均有对应任务。
- 类型一致性:`punctLogits`/`punctIDs`/`punctuate`/`addPunctuation` 签名在 Task 3/4/7/9/10 一致;`CTTransformerPunctModel(config:)` 构造器在测试与实现中一致;`PuncTokenizer(tokens:)`/`(tokensJSON:)` 一致。
- 已知风险点:checkpoint 键名以实际为准(Task 6 Step 4 断言兜底);PE 必须用 FunASR 标准版而非 SenseVoice 变体(Task 3 已强调);提交/推送需用户明说。

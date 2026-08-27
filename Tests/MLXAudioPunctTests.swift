import Foundation
import Testing
import MLX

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

    @Test func decodeConfigWithMissingKeys() throws {
        // puncList 缺 "、" 时 pauseID 回退到默认 5
        let json = """
        {
          "model_type": "ct-transformer-punct",
          "punc_list": ["<unk>", "_", "，", "。", "？"]
        }
        """
        let config = try JSONDecoder().decode(
            CTTransformerPunctConfig.self, from: Data(json.utf8))
        #expect(config.puncList.count == 5)
        #expect(config.pauseID == 5)
        // 其余缺失字段取默认值
        #expect(config.vocabSize == 272727)
        #expect(config.embedDim == 256)
        #expect(config.numBlocks == 4)
    }

    @Test func decodeConfigWithOnlyModelType() throws {
        // 只有 model_type 时其余字段全部取默认值,不抛错
        let json = """
        {
          "model_type": "ct-transformer-punct"
        }
        """
        let config = try JSONDecoder().decode(
            CTTransformerPunctConfig.self, from: Data(json.utf8))
        #expect(config.modelType == "ct-transformer-punct")
        #expect(config.vocabSize == 272727)
        #expect(config.embedDim == 256)
        #expect(config.attentionHeads == 8)
        #expect(config.linearUnits == 1024)
        #expect(config.numBlocks == 4)
        #expect(config.kernelSize == 11)
        #expect(config.sanmShift == 0)
        #expect(config.puncList == ["<unk>", "_", "，", "。", "？", "、"])
        #expect(config.dotID == 3)
        #expect(config.commaID == 2)
        #expect(config.questID == 4)
        #expect(config.pauseID == 5)
        #expect(config.underlineID == 1)
    }
}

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

    @Test func splitDiacriticsMerge() {
        // é = 0xC3 0xA9 属 isSpecial → 与 ASCII 并词
        #expect(tokenizer.split("café") == ["café"])
        #expect(tokenizer.split("über") == ["über"])
    }

    @Test func splitCyrillicStandalone() {
        // 2 字节非 special → 逐字独立
        #expect(tokenizer.split("Привет") == ["П", "р", "и", "в", "е", "т"])
    }

    @Test func splitWhitespaceVariants() {
        // \t \n 与空格一样被丢弃
        #expect(tokenizer.split("hello\tworld\n") == ["hello", "world"])
    }

    @Test func splitEmptyAndConsecutivePunct() {
        #expect(tokenizer.split("") == [])
        #expect(tokenizer.split("a,,b") == ["a", ",", ",", "b"])
    }
}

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
        let ids = model.punctIDs([1, 2, 3, 4, 5])
        #expect(ids.count == 5)
        #expect(ids.allSatisfy { (0..<6).contains($0) })
    }

    // MARK: - FunASR ONNX-export sinusoidal PE semantics
    // (1-based positions, half-half concat layout,
    //  timescale increment log(10000)/(d/2 - 1))

    private func peValues(x: MLXArray, dModel: Int) -> [Float] {
        let pe = PuncSinusoidalPositionEncoder(dModel: dModel)
        let out = pe(x)
        eval(out)
        return out.asArray(Float.self)
    }

    @Test func peRowZeroIsSinCosOfPositionOne() {
        // x = zeros → output = pe directly. position = t + 1 = 1 (row 0).
        // dModel=8: inv[i] = exp(-i * log(10000)/3), i in 0..<4;
        // pe[0, i] = sin(inv[i]), pe[0, 4+i] = cos(inv[i]).
        let values = peValues(x: MLXArray.zeros([1, 4, 8]), dModel: 8)
        #expect(values.count == 4 * 8)
        let inc = Float(Foundation.log(10000.0)) / 3
        for i in 0..<4 {
            let inv = Foundation.exp(-Float(i) * inc)
            #expect(abs(values[i] - Foundation.sin(inv)) < 1e-4)
            #expect(abs(values[4 + i] - Foundation.cos(inv)) < 1e-4)
        }
    }

    @Test func peConcatHalvesNotInterleaved() {
        // Discriminating assertion: half-half concat gives
        // pe[0,1] = sin(inv[1]) ≈ sin(0.0464) ≈ 0.0464, whereas an
        // interleaved variant would give cos(1) ≈ 0.5403.
        let values = peValues(x: MLXArray.zeros([1, 4, 8]), dModel: 8)
        let inv1 = Foundation.exp(-Float(Foundation.log(10000.0)) / 3)
        #expect(abs(values[1] - Foundation.sin(inv1)) < 1e-4)
        #expect(abs(values[1] - Foundation.cos(1)) > 0.1)
    }

    @Test func peXScaleAddsScaledInput() {
        // x = ones([1,1,8]) → out[0,i] = sqrt(8) + pe[0,i].
        let values = peValues(x: MLXArray.ones([1, 1, 8]), dModel: 8)
        let scale = Float(8).squareRoot()
        let inc = Float(Foundation.log(10000.0)) / 3
        for i in 0..<4 {
            let inv = Foundation.exp(-Float(i) * inc)
            #expect(abs(values[i] - (scale + Foundation.sin(inv))) < 1e-4)
            #expect(abs(values[4 + i] - (scale + Foundation.cos(inv))) < 1e-4)
        }
    }
}

@Suite("addPunctuation segmentation/reassembly")
struct PunctLogicTests {
    func makeModel(tokens: [String]? = nil, vocabSize: Int = 16) -> CTTransformerPunctModel {
        let model = CTTransformerPunctModel(config: CTTransformerPunctConfig(
            modelType: "ct-transformer-punct", vocabSize: vocabSize, embedDim: 32,
            attentionHeads: 4, linearUnits: 64, numBlocks: 1,
            kernelSize: 3, sanmShift: 0,
            puncList: ["<unk>", "_", "，", "。", "？", "、"]
        ))
        model.tokenizer = PuncTokenizer(tokens: tokens ?? [
            "<blank>", "<s>", "</s>", "<unk>",
            "hello", "world", "你", "好", "吗", "今", "天",
        ])
        return model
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
        // tokens: 你 好 吗 → 吗 后 "？"(全角)
        let out = model.punctuate("你好吗") { _ in [1, 1, 4] }
        #expect(out == "你好吗？")
    }

    @Test func missingEndingPunctGetsDot() {
        let model = makeModel()
        let out = model.punctuate("你好今天") { _ in [1, 2, 1, 1] }
        // 末尾 token punct="_",不是 comma/pause,直接补 "。"
        #expect(out == "你好，今天。")
    }

    @Test func trailingCommaBecomesDot() {
        let model = makeModel()
        // 最后一个 token 带 comma → 尾逗号被替换为 "。"
        let out = model.punctuate("你好") { _ in [1, 2] }
        #expect(out == "你好。")
    }

    @Test func trailingPauseBecomesDot() {
        let model = makeModel()
        // 最后一个 token 带 pause("、") → 同样替换为 "。"
        let out = model.punctuate("你好") { _ in [1, 5] }
        #expect(out == "你好。")
    }

    @Test func emptyReturnsEmpty() {
        #expect(makeModel().punctuate("") { _ in [] } == "")
    }

    @Test func nilTokenizerReturnsInputUnchanged() {
        // tokenizer 未加载时优雅降级,原样返回(不调用 predictor)
        let model = CTTransformerPunctModel(config: CTTransformerPunctConfig(
            modelType: "ct-transformer-punct", vocabSize: 16, embedDim: 32,
            attentionHeads: 4, linearUnits: 64, numBlocks: 1,
            kernelSize: 3, sanmShift: 0,
            puncList: ["<unk>", "_", "，", "。", "？", "、"]
        ))
        #expect(model.addPunctuation("你好吗") == "你好吗")
    }

    @Test func slidingWindowContinuesFromLastDot() {
        // 50 个 token,segment_size=20;C++ float 公式 ceil((50+19)/20)=4 段。
        // 第二轮在全局 token 25 找到 dot,第三轮从 token 26 继续(last 滑窗);
        // 第四段(C++ 多出的尾段)重复窗口 [26,50),仍无 dot,末段强制补全。
        let tokens = (0..<50).map { "w\($0)" }
        let model = makeModel(
            tokens: ["<blank>", "<s>", "</s>", "<unk>"] + tokens,
            vocabSize: 64)
        let text = tokens.joined(separator: " ")

        var segmentLengths: [Int] = []
        let out = model.punctuate(text) { ids in
            segmentLengths.append(ids.count)
            if ids.count == 40 {
                // 第二轮窗口为 token[0..40);在 index 25 放 dot
                var p = Array(repeating: 1, count: 40)
                p[25] = 3  // "。"
                return p
            }
            return Array(repeating: 1, count: ids.count)
        }

        // 段边界: [0..20), dot 未找到且不追加;
        // [0..40) dot@25 → punctuations += [0...25], last=26;
        // [26..50) dot 未找到,非末段不追加;[26..50)(C++ 尾段)强制补 24 条。
        #expect(segmentLengths == [20, 40, 24, 24])

        // token 25 后是 "。";"。" 是非 ASCII,下一个 ASCII token 前不补空格;
        // 末尾 token punct="_" → 追加 "。"。
        let expected = tokens[0...25].joined(separator: " ") + "。"
            + tokens[26...49].joined(separator: " ") + "。"
        #expect(out == expected)
    }

    @Test func longSegmentPromotesCommaToDot() {
        // 210 个 token,预测始终无 dot/quest:窗口从 last=0 起每轮 +20 增长;
        // 第 11 轮窗口 [0,210) len=210 >= maxLen(200),把扫描范围内最后的
        // comma(index 205)提升为 dot 并在该点截断,last=206;
        // 第 12 轮(C++ 多出的尾段)窗口 [206,210),无 dot,末段强制补全。
        let text = String(repeating: "今", count: 210)
        let model = makeModel()

        var segmentLengths: [Int] = []
        let out = model.punctuate(text) { ids in
            segmentLengths.append(ids.count)
            var p = Array(repeating: 1, count: ids.count)
            if ids.count == 210 { p[205] = 2 }  // "," 仅在第 11 轮进入窗口
            return p
        }

        // 滑窗: [0,20), [0,40), ..., [0,200), [0,210), 尾段 [206,210)
        #expect(segmentLengths == (1...10).map { $0 * 20 } + [210, 4])
        // comma@205 → dot 并截断,punctuations 覆盖 token 0...205(206 个今
        // + "。");尾段补 token 206...209(无标点);输出末尾非 dot/quest →
        // 再补 "。"
        #expect(out == String(repeating: "今", count: 206) + "。"
            + String(repeating: "今", count: 4) + "。")
    }

    @Test func pureSpacesReturnTextPlusDot() {
        // 纯空格: split 后无 token → numSegments=0 → punctuations 为空,
        // 按 C++ 行为返回原文 + "。"(predict 不会被调用)
        #expect(makeModel().punctuate("   ") { _ in [] } == "   。")
    }
}

// MARK: - 网络对齐测试(依赖 tools/punct-export 的本地转换产物,默认 skip)

@Suite("Punct alignment (network, downloads model)", .serialized)
struct PunctAlignmentTests {
    /// 由 #filePath 推导仓库根:本文件在 Tests/ 下,上级即仓库根。
    private static let repoRoot = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .deletingLastPathComponent()

    private static var outDir: URL {
        repoRoot.appendingPathComponent("tools/punct-export/out")
    }

    /// 加载 expected.json(无产物时返回 nil,测试 skip)。
    private static func loadExpected() -> [String: String]? {
        let expectedURL = outDir.appendingPathComponent("expected.json")
        guard let data = try? Data(contentsOf: expectedURL),
              let expected = try? JSONDecoder().decode([String: String].self, from: data)
        else { return nil }
        return expected
    }

    private static func loadModel(_ name: String) throws -> CTTransformerPunctModel? {
        let dir = outDir.appendingPathComponent(name)
        guard FileManager.default.fileExists(
            atPath: dir.appendingPathComponent("model.safetensors").path)
        else { return nil }
        return try CTTransformerPunctModel.fromDirectory(dir)
    }

    @Test func matchesSherpaOnnxReference() async throws {
        guard let model = try Self.loadModel("fp32"),
              let expected = Self.loadExpected()
        else {
            print("SKIP: run tools/punct-export pipeline first (out/fp32 + expected.json)")
            return
        }
        for (text, exp) in expected.sorted(by: { $0.key < $1.key }) {
            #expect(model.addPunctuation(text) == exp, "mismatch for: \(text)")
        }
    }

    @Test func int8CloseToFP32AndReference() async throws {
        guard let int8Model = try Self.loadModel("int8"),
              let fp32Model = try Self.loadModel("fp32"),
              let expected = Self.loadExpected()
        else {
            print("SKIP: run tools/punct-export pipeline first (out/int8 + out/fp32 + expected.json)")
            return
        }
        // int8 量化允许与基准存在少量差异——目前已知有 1 条
        // ("防灾减灾"边界)。统计差异并打印,断言 int8 与 fp32 输出的
        // 差异数 ≤ 2 作为容差。
        var diffFromFP32 = 0
        var diffFromExpected = 0
        for (text, exp) in expected.sorted(by: { $0.key < $1.key }) {
            let int8Out = int8Model.addPunctuation(text)
            let fp32Out = fp32Model.addPunctuation(text)
            if int8Out != fp32Out {
                diffFromFP32 += 1
                print("int8≠fp32 for: \(text)\n  fp32: \(fp32Out)\n  int8: \(int8Out)")
            }
            if int8Out != exp { diffFromExpected += 1 }
        }
        print("int8 vs fp32 diffs: \(diffFromFP32), int8 vs expected diffs: \(diffFromExpected)")
        #expect(diffFromFP32 <= 2, "int8 diverges from fp32 on \(diffFromFP32) cases")
    }
}

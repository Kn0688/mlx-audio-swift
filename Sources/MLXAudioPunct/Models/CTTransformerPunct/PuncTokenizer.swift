import Foundation

/// Character/word tokenizer for the CT-Transformer punctuation model.
/// Ported from sherpa-onnx `SplitUtf8` + `MergeCharactersIntoWords`
/// (sherpa-onnx/csrc/text-utils.cc) so that tokenization — and therefore the
/// punctuated output — matches the sherpa-onnx implementation exactly.
public struct PuncTokenizer: Sendable {
    public let token2id: [String: Int]
    /// ID of the `<unk>` token; falls back to 0 when the vocab has no `<unk>`.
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

    /// C++ std::isspace for the ASCII whitespace bytes: space, \t, \n, \v, \f, \r.
    private static func isSpaceByte(_ c: UInt8) -> Bool {
        c == 0x20 || (0x09...0x0D).contains(c)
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
                || (n == 1 && (PuncTokenizer.isPunctByte(b[0])
                                || PuncTokenizer.isSpaceByte(b[0])))
            {
                flush()
                let isSpace = n == 1 && PuncTokenizer.isSpaceByte(b[0])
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

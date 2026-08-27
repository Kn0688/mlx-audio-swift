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
    "大家好欢迎收看今天的节目",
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

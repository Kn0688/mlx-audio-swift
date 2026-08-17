import Foundation
import MLX

// convert <model_dir> <out_dir> [dtype=bfloat16]
// Casts every floating-point tensor in all .safetensors shards of model_dir
// to the requested dtype (float16 or bfloat16), keeps integer tensors as-is,
// writes a single model.safetensors plus copies of config.json and tokenizer
// assets into out_dir.

func err(_ s: String) {
    FileHandle.standardError.write((s + "\n").data(using: .utf8)!)
}

let args = CommandLine.arguments
guard args.count >= 3 else {
    err("usage: convert <model_dir> <out_dir> [dtype=float16|bfloat16]")
    exit(1)
}
let inDir = URL(fileURLWithPath: args[1])
let outDir = URL(fileURLWithPath: args[2])
let dtype: DType
switch args.count > 3 ? args[3] : "bfloat16" {
case "float16", "fp16": dtype = .float16
case "bfloat16", "bf16": dtype = .bfloat16
default:
    err("unsupported dtype: \(args[3]) (expected float16 or bfloat16)")
    exit(1)
}

let auxFiles = [
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt",
    "normalizer.json", "preprocessor_config.json",
]

do {
    let shards = try FileManager.default.contentsOfDirectory(
        at: inDir, includingPropertiesForKeys: nil
    )
    .filter { $0.pathExtension == "safetensors" }
    .sorted { $0.lastPathComponent < $1.lastPathComponent }
    guard !shards.isEmpty else {
        err("no .safetensors found in \(inDir.path)")
        exit(1)
    }

    var arrays: [String: MLXArray] = [:]
    for shard in shards {
        let part = try MLX.loadArrays(url: shard)
        arrays.merge(part) { _, new in new }
    }

    var out: [String: MLXArray] = [:]
    out.reserveCapacity(arrays.count)
    var nCast = 0
    for (key, value) in arrays {
        if value.dtype.isFloatingPoint, value.dtype != dtype {
            out[key] = value.asType(dtype)
            nCast += 1
        } else {
            out[key] = value
        }
    }

    try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
    try save(arrays: out, url: outDir.appendingPathComponent("model.safetensors"))
    for f in auxFiles {
        let src = inDir.appendingPathComponent(f)
        if FileManager.default.fileExists(atPath: src.path) {
            try FileManager.default.copyItem(at: src, to: outDir.appendingPathComponent(f))
        }
    }
    print("converted \(arrays.count) tensors (\(nCast) cast to \(dtype)) -> \(outDir.path)")
} catch {
    err("FATAL: \(error)")
    exit(1)
}

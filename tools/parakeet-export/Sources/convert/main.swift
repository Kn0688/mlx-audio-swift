import Foundation
import MLX

// convert <in.safetensors> <out.safetensors>
// Casts every floating-point tensor to bfloat16 (mirrors what
// ParakeetModel.fromPretrained does in memory with computeDType = .bfloat16),
// keeps integer tensors as-is, preserves metadata.

let args = CommandLine.arguments
guard args.count == 3 else {
    FileHandle.standardError.write("usage: convert <in.safetensors> <out.safetensors>\n".data(using: .utf8)!)
    exit(1)
}

do {
    let src = URL(fileURLWithPath: args[1])
    let dst = URL(fileURLWithPath: args[2])
    let (arrays, metadata) = try loadArraysAndMetadata(url: src)
    var out: [String: MLXArray] = [:]
    out.reserveCapacity(arrays.count)
    var nCast = 0
    for (key, value) in arrays {
        if value.dtype.isFloatingPoint, value.dtype != .bfloat16 {
            out[key] = value.asType(.bfloat16)
            nCast += 1
        } else {
            out[key] = value
        }
    }
    try save(arrays: out, metadata: metadata, url: dst)
    print("converted \(arrays.count) tensors (\(nCast) cast to bf16) -> \(dst.path)")
} catch {
    FileHandle.standardError.write("FATAL: \(error)\n".data(using: .utf8)!)
    exit(1)
}

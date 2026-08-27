import Foundation
import MLX
import MLXNN

func err(_ s: String) {
    FileHandle.standardError.write((s + "\n").data(using: .utf8)!)
}

// gemmbench — micro-benchmark of Linear vs QuantizedLinear (int8 g64) at
// SenseVoice's layer shapes across sequence lengths M. Demonstrates where
// weight-only quantization wins (memory-bound, small M) vs loses
// (compute-bound, large M).

let shapes: [(in: Int, out: Int, label: String)] = [
    (512, 512, "attn proj 512x512"),
    (512, 2048, "ffn up 512x2048"),
    (4096, 4096, "square 4096x4096"),
]
let ms = [1, 512, 10000, 60000]
let iters = 30

func timeit(_ iters: Int, _ body: () -> MLXArray) -> Double {
    for _ in 0..<3 { eval(body()) }
    let t0 = Date()
    for _ in 0..<iters { eval(body()) }
    return Date().timeIntervalSince(t0) * 1000 / Double(iters)
}

for (inDim, outDim, label) in shapes {
    let linear = Linear(inDim, outDim)
    eval(linear)
    let linear16 = Linear(inDim, outDim)
    var casted: [String: MLXArray] = [:]
    for (key, value) in linear.parameters().flattened() {
        casted[key] = value.asType(.float16)
    }
    try! linear16.update(parameters: ModuleParameters.unflattened(casted), verify: .all)
    eval(linear16)

    err("== \(label) ==")
    for m in ms {
        let x = MLXRandom.normal([m, inDim])
        let x16 = x.asType(.float16)
        eval(x, x16)

        let fp32ms = timeit(iters) { linear(x) }
        let fp16ms = timeit(iters) { linear16(x16) }

        let flops = 2.0 * Double(m) * Double(inDim) * Double(outDim)
        err(String(
            format: "M=%-6d fp32 %8.3f ms (%5.2f TFLOPS)  fp16 %8.3f ms (%5.2f TFLOPS)  ratio %.2fx",
            m, fp32ms, flops / (fp32ms / 1000) / 1e12,
            fp16ms, flops / (fp16ms / 1000) / 1e12, fp32ms / fp16ms))
    }
}

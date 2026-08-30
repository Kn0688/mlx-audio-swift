import Foundation
import MLX
import MLXAudioCore
import MLXAudioSTT
import MLXNN

func err(_ s: String) {
    FileHandle.standardError.write((s + "\n").data(using: .utf8)!)
}

// quantize <out_dir> [encoder_bits=8] [decoder_bits=4] [group=64] [model_dir_or_repo=mlx-community/FireRedASR2-AED-mlx]
// Loads the model, applies MLX weight-only quantization to Linear layers —
// encoder at encoder_bits, decoder at decoder_bits (mirrors the sherpa-onnx
// deployment recipe of an int8 encoder + int4 decoder; pass the same bits
// twice for uniform quantization). Embedding, Conv1d/Conv2d and LayerNorm
// are left untouched; the pointwise 1x1 convs in the Conformer convolution
// module are Linear and therefore covered, the depthwise conv is not.
// Decoder layers are recorded as per-layer overrides in config.json's
// "quantization" object (the interleaved form BaseConfiguration understands),
// and model.safetensors + config.json + cmvn.json / dict.txt are written into
// out_dir, ready for FireRedASR2Model.fromDirectory / STT.loadModel.

let args = CommandLine.arguments
guard args.count >= 2 else {
    err("usage: quantize <out_dir> [encoder_bits] [decoder_bits] [group_size] [model_dir_or_repo]")
    exit(1)
}
let outDir = args[1]
let encoderBits = args.count > 2 ? Int(args[2])! : 8
let decoderBits = args.count > 3 ? Int(args[3])! : 4
let group = args.count > 4 ? Int(args[4])! : 64
let modelArg = args.count > 5 ? args[5] : "mlx-community/FireRedASR2-AED-mlx"

do {
    // Accept either a local directory (e.g. a manually downloaded snapshot)
    // or a HuggingFace repo id resolved through the hub cache.
    var isDir: ObjCBool = false
    let isLocalDir = FileManager.default.fileExists(atPath: modelArg, isDirectory: &isDir)
        && isDir.boolValue
    let sourceDir: URL
    let model: FireRedASR2Model
    if isLocalDir {
        sourceDir = URL(fileURLWithPath: modelArg)
        err("loading \(sourceDir.path) ...")
        model = try FireRedASR2Model.fromDirectory(sourceDir)
    } else {
        err("loading \(modelArg) ...")
        model = try await FireRedASR2Model.fromPretrained(modelArg)
        sourceDir = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(
                ".cache/huggingface/hub/mlx-audio/"
                    + modelArg.replacingOccurrences(of: "/", with: "_"))
    }

    err("quantizing: encoder_bits=\(encoderBits) decoder_bits=\(decoderBits) group_size=\(group)")
    // Only quantize Linear layers whose input dim is divisible by the group
    // size (e.g. the subsampling projection at 608 inputs is skipped). This
    // also excludes the token Embedding (decoder.tgt_word_emb) as well as
    // Conv1d/Conv2d/LayerNorm, which the default filter would (partially)
    // touch. Decoder Linears get decoder_bits; everything else encoder_bits.
    var decoderQuantizedPaths: [String] = []
    quantize(model: model) { path, module in
        guard let linear = module as? Linear, linear.weight.shape[1] % group == 0 else {
            return nil
        }
        if path.hasPrefix("decoder") {
            // The fused self_attn.w_qkv is recorded under its w_qs
            // constituent's path: the loader resolves a w_qkv module's
            // quantization through the w_qs entry (the format existing
            // quantized checkpoints use), so write that key here.
            if path.hasSuffix("self_attn.w_qkv") {
                decoderQuantizedPaths.append(
                    path.replacingOccurrences(of: "w_qkv", with: "w_qs"))
            } else {
                decoderQuantizedPaths.append(path)
            }
            return (groupSize: group, bits: decoderBits, mode: .affine)
        }
        return (groupSize: group, bits: encoderBits, mode: .affine)
    }
    eval(model)

    let params = model.parameters().flattened()
    var arrays: [String: MLXArray] = [:]
    arrays.reserveCapacity(params.count)
    for (key, value) in params {
        arrays[key] = value
    }

    try FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
    let outURL = URL(fileURLWithPath: outDir)
    try save(arrays: arrays, url: outURL.appendingPathComponent("model.safetensors"))

    for f in ["cmvn.json", "dict.txt"] {
        try FileManager.default.copyItem(
            at: sourceDir.appendingPathComponent(f),
            to: outURL.appendingPathComponent(f))
    }
    let configData = try Data(contentsOf: sourceDir.appendingPathComponent("config.json"))
    var obj = try JSONSerialization.jsonObject(with: configData) as! [String: Any]
    var quantization: [String: Any] = ["group_size": group, "bits": encoderBits]
    if decoderBits != encoderBits {
        // Interleaved per-layer overrides, decoded by BaseConfiguration /
        // FireRedASR2QuantizationConfig at load time.
        for path in decoderQuantizedPaths.sorted() {
            quantization[path] = ["group_size": group, "bits": decoderBits]
        }
    }
    obj["quantization"] = quantization
    try JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted])
        .write(to: outURL.appendingPathComponent("config.json"))

    let size = try FileManager.default.attributesOfItem(
        atPath: outURL.appendingPathComponent("model.safetensors").path)[.size] as! Int
    err("done: \(arrays.count) tensors, model.safetensors \(size / 1_000_000) MB -> \(outDir)")
} catch {
    err("FATAL: \(error)")
    exit(1)
}

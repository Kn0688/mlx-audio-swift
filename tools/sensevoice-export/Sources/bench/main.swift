import Foundation
import MLX
import MLXAudioCore
import MLXAudioSTT
import MLXNN

func err(_ s: String) {
    FileHandle.standardError.write((s + "\n").data(using: .utf8)!)
}

// bench <model_dir_or_repo> <audio> [runs=3] [language] [dtype]
// dtype: "fp32" (default) or "fp16" — fp16 casts all float32 parameters
// (including CMVN stats) to float16 before running, for fp16 experiments.

let args = CommandLine.arguments
guard args.count >= 3 else {
    err("usage: bench <model_dir_or_repo> <audio> [runs] [language] [dtype]")
    exit(1)
}
let modelArg = args[1]
let audioPath = args[2]
let runs = args.count > 3 ? Int(args[3])! : 3
let language = args.count > 4 ? args[4] : nil
let dtype = args.count > 5 ? args[5] : "fp32"

do {
    var isDir: ObjCBool = false
    let model: SenseVoiceModel
    if FileManager.default.fileExists(atPath: modelArg, isDirectory: &isDir), isDir.boolValue {
        model = try SenseVoiceModel.fromDirectory(URL(fileURLWithPath: modelArg))
    } else {
        model = try await SenseVoiceModel.fromPretrained(modelArg)
    }
    err("model loaded")

    if dtype == "fp16" {
        var casted: [String: MLXArray] = [:]
        for (key, value) in model.parameters().flattened() {
            casted[key] = value.dtype == .float32 ? value.asType(.float16) : value
        }
        try model.update(parameters: ModuleParameters.unflattened(casted), verify: .all)
        eval(model)
        err("cast to fp16")
    }

    let (sampleRate, rawAudio) = try loadAudioArray(from: URL(fileURLWithPath: audioPath))
    if sampleRate != 16000 {
        err("input sample rate \(sampleRate) Hz, resampling to 16000 Hz")
    }
    // Same prep as the STT CLI: mono mixdown + resample.
    let mono = rawAudio.ndim > 1 ? rawAudio.mean(axis: -1) : rawAudio
    let audio = sampleRate != 16000
        ? try MLXAudioCore.resampleAudio(mono, from: sampleRate, to: 16000)
        : mono
    let audioSeconds = Double(audio.shape[0]) / 16000.0
    err(String(format: "audio: %.1f s", audioSeconds))

    var params = model.defaultGenerationParameters
    if let language {
        params = STTGenerateParameters(
            temperature: params.temperature,
            topP: params.topP,
            topK: params.topK,
            language: language
        )
    }

    // Warmup (not timed).
    _ = model.generate(audio: audio, generationParameters: params)

    var text = ""
    for i in 1...runs {
        let start = Date()
        let output = model.generate(
            audio: audio, language: language ?? "auto", useITN: false, verbose: true)
        let elapsed = Date().timeIntervalSince(start)
        text = output.text
        err(String(format: "run %d: %.2f s  RTF %.4f  tokens/text-len %d", i, elapsed, elapsed / audioSeconds, text.count))
    }
    print(text)
} catch {
    err("FATAL: \(error)")
    exit(1)
}

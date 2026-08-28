import Foundation
import MLX
import MLXAudioCore
import MLXAudioSTT

func err(_ s: String) {
    FileHandle.standardError.write((s + "\n").data(using: .utf8)!)
}

// bench <model_dir_or_repo> <wav_dir> [out.jsonl] [--lang <code>] [--compiled-step]
// Loads the model once (local directory or HF repo id), transcribes every
// .wav in wav_dir, writes per-file JSONL (file, seconds, audio_seconds, rtf,
// text). Use it for fp32 baselines and quantized-vs-fp32 output comparison.
// --lang pins the prompt language (e.g. "en"); without it the model gets no
// language token, which is unreliable on some inputs.
// --compiled-step enables WhisperModel.useCompiledDecodeStep (opt-in fixed-
// shape compiled decode step; default off).

let args = CommandLine.arguments
guard args.count >= 3 else {
    err("usage: bench <model_dir_or_repo> <wav_dir> [out.jsonl] [--lang <code>] [--compiled-step]")
    exit(1)
}
let modelArg = args[1]
let wavDir = args[2]
var outPath: String? = nil
var language: String? = nil
var useCompiledStep = false
var i = 3
while i < args.count {
    if args[i] == "--lang", i + 1 < args.count {
        language = args[i + 1]
        i += 2
    } else if args[i] == "--compiled-step" {
        useCompiledStep = true
        i += 1
    } else if outPath == nil {
        outPath = args[i]
        i += 1
    } else {
        i += 1
    }
}

do {
    try await run(
        modelArg: modelArg, wavDir: wavDir, outPath: outPath,
        language: language, useCompiledStep: useCompiledStep)
} catch {
    err("FATAL: \(error)")
    exit(1)
}

func run(
    modelArg: String, wavDir: String, outPath: String?, language: String?,
    useCompiledStep: Bool
) async throws {
    let fm = FileManager.default
    let wavs = try fm.contentsOfDirectory(atPath: wavDir)
        .filter { $0.hasSuffix(".wav") }
        .sorted()
    err("found \(wavs.count) wavs")

    var isDir: ObjCBool = false
    let isLocalDir = fm.fileExists(atPath: modelArg, isDirectory: &isDir) && isDir.boolValue
    err("loading model \(modelArg) ...")
    let t0 = CFAbsoluteTimeGetCurrent()
    let model: any STTGenerationModel
    if isLocalDir {
        model = try await WhisperModel.fromDirectory(URL(fileURLWithPath: modelArg))
    } else {
        model = try await STT.loadModel(modelRepo: modelArg)
    }
    err(String(format: "model loaded in %.1f s", CFAbsoluteTimeGetCurrent() - t0))

    var out: FileHandle? = nil
    if let outPath {
        if !fm.fileExists(atPath: outPath) {
            fm.createFile(atPath: outPath, contents: nil)
        }
        out = try FileHandle(forWritingTo: URL(fileURLWithPath: outPath))
    }

    let params = STTGenerateParameters(language: language)
    var totalAudio = 0.0
    var totalSecs = 0.0
    for (i, w) in wavs.enumerated() {
        let url = URL(fileURLWithPath: wavDir).appendingPathComponent(w)
        let (sr, audio) = try loadAudioArray(from: url)
        let audioSecs = Double(audio.shape[0]) / Double(sr)
        let start = CFAbsoluteTimeGetCurrent()
        let output = model.generate(audio: audio, generationParameters: params)
        let secs = CFAbsoluteTimeGetCurrent() - start
        totalAudio += audioSecs
        totalSecs += secs
        let record: [String: Any] = [
            "file": w,
            "seconds": secs,
            "audio_seconds": audioSecs,
            "rtf": secs / audioSecs,
            "text": output.text,
        ]
        let data = try JSONSerialization.data(withJSONObject: record)
        if let out {
            out.write(data)
            out.write("\n".data(using: .utf8)!)
        } else {
            FileHandle.standardOutput.write(data)
            FileHandle.standardOutput.write("\n".data(using: .utf8)!)
        }
        if (i + 1) % 20 == 0 {
            err(String(format: "[%d/%d] cum RTF %.4f", i + 1, wavs.count, totalSecs / totalAudio))
        }
    }
    err(String(format: "DONE total %.1f s audio, %.1f s inference, RTF %.4f",
               totalAudio, totalSecs, totalSecs / totalAudio))
}

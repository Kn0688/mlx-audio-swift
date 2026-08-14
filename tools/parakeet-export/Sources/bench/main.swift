import Foundation
import MLX
import MLXAudioCore
import MLXAudioSTT

func err(_ s: String) {
    FileHandle.standardError.write((s + "\n").data(using: .utf8)!)
}

let args = CommandLine.arguments
guard args.count >= 3 else {
    err("usage: bench <wav_dir> <out.jsonl> [model_repo]")
    exit(1)
}
let wavDir = args[1]
let outPath = args[2]
let repo = args.count > 3 && !args[3].hasPrefix("--") ? args[3] : "mlx-community/parakeet-tdt-0.6b-v3"
let useCPU = args.contains("--cpu")

do {
    if useCPU {
        err("forcing CPU device")
        try await Device.withDefaultDevice(.cpu) {
            try await run(wavDir: wavDir, outPath: outPath, repo: repo)
        }
    } else {
        try await run(wavDir: wavDir, outPath: outPath, repo: repo)
    }
} catch {
    err("FATAL: \(error)")
    exit(1)
}

func run(wavDir: String, outPath: String, repo: String) async throws {
    let fm = FileManager.default
    let wavs = try fm.contentsOfDirectory(atPath: wavDir)
        .filter { $0.hasSuffix(".wav") }
        .sorted()
    err("found \(wavs.count) wavs")

    err("loading model \(repo) ...")
    let t0 = CFAbsoluteTimeGetCurrent()
    let model = try await STT.loadModel(modelRepo: repo)
    err(String(format: "model loaded in %.1f s", CFAbsoluteTimeGetCurrent() - t0))

    if !fm.fileExists(atPath: outPath) {
        fm.createFile(atPath: outPath, contents: nil)
    }
    let out = try FileHandle(forWritingTo: URL(fileURLWithPath: outPath))

    let params = STTGenerateParameters()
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
            "text": output.text,
        ]
        let data = try JSONSerialization.data(withJSONObject: record)
        out.write(data)
        out.write("\n".data(using: .utf8)!)
        if (i + 1) % 20 == 0 {
            err(String(format: "[%d/%d] cum RTF %.4f", i + 1, wavs.count, totalSecs / totalAudio))
        }
    }
    err(String(format: "DONE total %.1f s audio, %.1f s inference, RTF %.4f",
               totalAudio, totalSecs, totalSecs / totalAudio))
}

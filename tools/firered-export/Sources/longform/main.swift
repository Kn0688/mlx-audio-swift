import Foundation
import MLX
import MLXAudioCore
import MLXAudioSTT
import MLXAudioVAD

func err(_ s: String) {
    FileHandle.standardError.write((s + "\n").data(using: .utf8)!)
}

// longform <model_dir_or_repo> <wav> <out_prefix> [--beam N] [--max-chunk S]
//   [--batch N] [--compiled]
//
// Long-form transcription: Silero VAD segments the audio (sherpa-onnx-style
// defaults: threshold 0.5, min speech 250 ms, min silence 500 ms, max speech
// 20 s), the STT model transcribes each segment. Any model resolvable by
// STT.loadModel works (FireRedASR2, Parakeet, ...); --beam N only applies to
// FireRedASR2. Local directories load as FireRedASR2. Writes:
//   <out_prefix>.jsonl — one record per segment (offset, duration, text)
//   <out_prefix>.txt   — concatenated transcript
// VAD runs over 10-minute slices to bound graph memory; offsets are rebased
// to the full file.

let args = CommandLine.arguments
guard args.count >= 4 else {
    err("usage: longform <model_dir_or_repo> <wav> <out_prefix> [--beam N] [--max-chunk S] [--batch N] [--compiled]")
    exit(1)
}
let modelArg = args[1]
let wavPath = args[2]
let outPrefix = args[3]
var beamSize = 3
var maxChunkS: Float = 20
var batchSize = 1
var useCompiledStep = false
var qkv8 = false
var i = 4
while i < args.count {
    if args[i] == "--beam", i + 1 < args.count, let n = Int(args[i + 1]) {
        beamSize = n
        i += 2
    } else if args[i] == "--batch", i + 1 < args.count, let n = Int(args[i + 1]) {
        batchSize = n
        i += 2
    } else if args[i] == "--compiled" {
        useCompiledStep = true
        i += 1
    } else if args[i] == "--qkv8" {
        qkv8 = true
        i += 1
    } else if args[i] == "--max-chunk", i + 1 < args.count, let s = Float(args[i + 1]) {
        maxChunkS = s
        i += 2
    } else {
        i += 1
    }
}

do {
    try await run(modelArg: modelArg, wavPath: wavPath, outPrefix: outPrefix,
                  beamSize: beamSize, maxChunkS: maxChunkS, batchSize: batchSize,
                  useCompiledStep: useCompiledStep, qkv8: qkv8)
} catch {
    err("FATAL: \(error)")
    exit(1)
}

func run(modelArg: String, wavPath: String, outPrefix: String,
         beamSize: Int, maxChunkS: Float, batchSize: Int, useCompiledStep: Bool, qkv8: Bool) async throws {
    let fm = FileManager.default

    var isDir: ObjCBool = false
    let isLocalDir = fm.fileExists(atPath: modelArg, isDirectory: &isDir) && isDir.boolValue
    err("loading model \(modelArg) ...")
    let t0 = CFAbsoluteTimeGetCurrent()
    let model: any STTGenerationModel
    if isLocalDir {
        // Local dirs are only used for FireRedASR2 export experiments so far.
        model = try FireRedASR2Model.fromDirectory(URL(fileURLWithPath: modelArg))
    } else {
        model = try await STT.loadModel(modelRepo: modelArg)
    }
    err(String(format: "model loaded in %.1f s", CFAbsoluteTimeGetCurrent() - t0))

    if let frModel = model as? FireRedASR2Model {
        let tw = CFAbsoluteTimeGetCurrent()
        frModel.warmUp(beamSize: beamSize)
        err(String(format: "warmup done in %.1f s", CFAbsoluteTimeGetCurrent() - tw))
    }

    err("loading VAD ...")
    let vad = try await SileroVAD.fromPretrained("mlx-community/silero-vad")

    let (sr, audio) = try loadAudioArray(from: URL(fileURLWithPath: wavPath))
    let totalSamples = audio.shape[0]
    let totalSecs = Double(totalSamples) / Double(sr)
    err(String(format: "audio %.1f s @ %d Hz", totalSecs, sr))

    let segConfig = SpeechSegmentConfig(
        threshold: 0.5,
        minSpeechMs: 250,
        minSilenceMs: 500,
        speechPadMs: 30,
        mergeGapS: 0,
        maxChunkS: maxChunkS
    )

    // VAD over 10-minute slices, then rebase offsets to the full file.
    let sliceSamples = 600 * sr
    var segments: [(MLXArray, Float)] = []
    var pos = 0
    while pos < totalSamples {
        let end = min(pos + sliceSamples, totalSamples)
        let slice = audio[pos ..< end]
        let offsetBase = Float(pos) / Float(sr)
        let segs = try segmentSpeech(
            audio: slice, sampleRate: sr, vadModel: vad, config: segConfig
        )
        for (chunk, off) in segs {
            segments.append((chunk, off + offsetBase))
        }
        err(String(format: "VAD %.0f-%.0f s: %d segments (cum %d)",
                   offsetBase, Float(end) / Float(sr), segs.count, segments.count))
        pos = end
    }
    err("total \(segments.count) segments")

    let jsonlPath = outPrefix + ".jsonl"
    if !fm.fileExists(atPath: jsonlPath) { fm.createFile(atPath: jsonlPath, contents: nil) }
    let jsonl = try FileHandle(forWritingTo: URL(fileURLWithPath: jsonlPath))
    var texts: [String] = []
    var totalInfer = 0.0
    var emptyCount = 0

    let genParams = STTGenerateParameters()
    if batchSize > 1, let frModel = model as? FireRedASR2Model {
        // Demo-style packing: length-sorted groups, generateBatch, un-sort.
        let indexed = segments.enumerated()
            .sorted { $0.element.0.shape[0] < $1.element.0.shape[0] }
        var outputsByIndex: [Int: STTOutput] = [:]
        var groupStart = 0
        while groupStart < indexed.count {
            let groupEnd = min(groupStart + batchSize, indexed.count)
            let group = indexed[groupStart..<groupEnd]
            let start = CFAbsoluteTimeGetCurrent()
            let outs = frModel.generateBatch(
                audio: group.map(\.element.0), beamSize: beamSize,
                useCompiledStep: useCompiledStep,
                crossKVQuantizeBits: qkv8 ? 8 : nil)
            totalInfer += CFAbsoluteTimeGetCurrent() - start
            for (entry, out) in zip(group, outs) { outputsByIndex[entry.offset] = out }
            groupStart = groupEnd
        }
        for (idx, (chunk, offset)) in segments.enumerated() {
            guard let output = outputsByIndex[idx] else { continue }
            let record: [String: Any] = [
                "index": idx,
                "offset": Double(offset),
                "duration": Double(chunk.shape[0]) / Double(sr),
                "text": output.text,
            ]
            jsonl.write(try JSONSerialization.data(withJSONObject: record))
            jsonl.write("\n".data(using: .utf8)!)
            texts.append(output.text)
        }
    } else {
        for (idx, (chunk, offset)) in segments.enumerated() {
            let chunkSecs = Double(chunk.shape[0]) / Double(sr)
            let start = CFAbsoluteTimeGetCurrent()
            let output: STTOutput
            if let frModel = model as? FireRedASR2Model {
                output = frModel.generate(
                    audio: chunk, beamSize: beamSize,
                    crossKVQuantizeBits: qkv8 ? 8 : nil)
            } else {
                output = model.generate(audio: chunk, generationParameters: genParams)
            }
            let secs = CFAbsoluteTimeGetCurrent() - start
            totalInfer += secs
            let text = output.text.trimmingCharacters(in: .whitespacesAndNewlines)
            if text.isEmpty { emptyCount += 1 }
            let record: [String: Any] = [
                "index": idx,
                "offset": Double(offset),
                "duration": chunkSecs,
                "seconds": secs,
                "rtf": chunkSecs > 0 ? secs / chunkSecs : 0,
                "text": output.text,
            ]
            jsonl.write(try JSONSerialization.data(withJSONObject: record))
            jsonl.write("\n".data(using: .utf8)!)
            texts.append(output.text)
            if (idx + 1) % 50 == 0 || idx + 1 == segments.count {
                err(String(format: "[%d/%d] offset %.0f s, cum infer %.0f s, empty %d",
                           idx + 1, segments.count, offset, totalInfer, emptyCount))
            }
        }
    }
    jsonl.closeFile()

    try texts.joined(separator: "\n").write(
        toFile: outPrefix + ".txt", atomically: true, encoding: .utf8
    )
    err(String(format: "DONE %d segments, %.1f s audio, %.1f s inference, RTF %.4f, empty %d",
               segments.count, totalSecs, totalInfer, totalInfer / totalSecs, emptyCount))
}

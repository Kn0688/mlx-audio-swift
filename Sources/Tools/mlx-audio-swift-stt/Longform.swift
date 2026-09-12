import AVFoundation
import Accelerate
import Foundation
@preconcurrency import MLX
import MLXAudioCore
@preconcurrency import MLXAudioPunct
@preconcurrency import MLXAudioSTT
import MLXAudioVAD

/// Long-form transcription pipeline for the CLI, ported from the MLXSTTDemo
/// iOS app (Transcriber.swift / StreamingAudioLoader.swift / MediaImport.swift):
///
/// - Video containers (mp4/mov…) are first reduced to an m4a audio track via
///   AVAssetExportSession.
/// - Audio decodes streaming into a raw 16 kHz PCM temp file — the full
///   waveform is never held in memory (constant RAM for any duration).
/// - <= 30 s: decode the whole clip in one shot.
/// - > 30 s: Silero VAD over 10-minute slices read back from the PCM file;
///   each segment is decoded immediately and released. VAD and decoding run
///   strictly serially (pipelining them was measured to gain nothing).
/// - Optional punctuation restoration with the CT-Transformer model.
enum Longform {

    // MARK: - Options

    enum PunctMode: String {
        case auto
        case on
        case off
    }

    struct Options {
        var beamSize = 3
        var batchSize = 1
        /// VAD max chunk seconds; 0 = auto (60 for Qwen3-ASR, 20 otherwise).
        var vadMaxChunk: Float = 0
        var punct: PunctMode = .auto
        var language: String? = nil
        var maxTokens = 2048
        var verbose = false
    }

    struct SegmentResult {
        let text: String
        let start: Double
        let end: Double
    }

    struct Result {
        let text: String
        let segments: [SegmentResult]
        let totalSeconds: Double
        let inferSeconds: Double
        var rtf: Double { inferSeconds / max(totalSeconds, 0.001) }
    }

    // MARK: - Video audio extraction (ported from MediaImport.swift)

    /// Returns an AVAudioFile-readable URL for `src`. Audio files pass
    /// through; video files get their audio track exported to a temp m4a.
    static func readableAudioURL(for src: URL) async throws -> URL {
        // Fast path: AVAudioFile can already read it (m4a/mp3/wav/caf…).
        if (try? AVAudioFile(forReading: src)) != nil {
            return src
        }

        let asset = AVURLAsset(url: src)
        let audioTracks = try await asset.loadTracks(withMediaType: .audio)
        guard !audioTracks.isEmpty else {
            throw NSError(domain: "Longform", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "No readable audio track in \(src.lastPathComponent)",
            ])
        }

        let dst = FileManager.default.temporaryDirectory
            .appendingPathComponent("mlxstt-extract-\(UUID().uuidString).m4a")
        guard let session = AVAssetExportSession(
            asset: asset, presetName: AVAssetExportPresetAppleM4A
        ) else {
            throw NSError(domain: "Longform", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "Cannot create AVAssetExportSession",
            ])
        }
        session.outputURL = dst
        session.outputFileType = .m4a

        // AVAssetExportSession isn't Sendable; box it for the completion closure.
        final class Box: @unchecked Sendable { let session: AVAssetExportSession
            init(_ s: AVAssetExportSession) { session = s } }
        let box = Box(session)

        log("extracting audio track from video → \(dst.lastPathComponent)")
        return try await withCheckedThrowingContinuation { continuation in
            box.session.exportAsynchronously {
                switch box.session.status {
                case .completed:
                    continuation.resume(returning: dst)
                default:
                    continuation.resume(throwing: box.session.error ?? NSError(
                        domain: "Longform", code: 3, userInfo: [
                            NSLocalizedDescriptionKey: "Audio track extraction failed",
                        ]
                    ))
                }
            }
        }
    }

    // MARK: - Streaming PCM decode (ported from StreamingAudioLoader.swift)

    struct PCMFile {
        let url: URL
        let samples: Int
        var seconds: Double { Double(samples) / 16000 }
    }

    /// Decode `url` to a 16 kHz mono float32 raw PCM temp file.
    /// Caller owns the file and must delete it when done.
    static func load16kToFile(url: URL, chunkSeconds: Double = 120) throws -> PCMFile {
        let file = try AVAudioFile(forReading: url)
        let decodeStart = CFAbsoluteTimeGetCurrent()
        let srcFormat = file.processingFormat
        let srcSR = srcFormat.sampleRate
        let channels = Int(srcFormat.channelCount)
        let totalFrames = file.length
        let totalSecs = Double(totalFrames) / srcSR
        log(String(format: "decoding audio: %.1f s, srcSR=%.0f, ch=%d", totalSecs, srcSR, channels))

        guard let outFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false
        ), let monoSrcFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32, sampleRate: srcSR, channels: 1, interleaved: false
        ) else {
            throw NSError(domain: "Longform", code: 4, userInfo: [
                NSLocalizedDescriptionKey: "Cannot create audio format",
            ])
        }

        let needsResample = srcSR != 16000
        let converter = needsResample ? AVAudioConverter(from: monoSrcFormat, to: outFormat) : nil

        let chunkFrames = AVAudioFrameCount(chunkSeconds * srcSR)
        guard let srcBuffer = AVAudioPCMBuffer(pcmFormat: srcFormat, frameCapacity: chunkFrames),
              let monoBuffer = AVAudioPCMBuffer(pcmFormat: monoSrcFormat, frameCapacity: chunkFrames)
        else {
            throw NSError(domain: "Longform", code: 5, userInfo: [
                NSLocalizedDescriptionKey: "Cannot allocate audio buffer",
            ])
        }
        let outCapacity = AVAudioFrameCount(chunkSeconds * 16000 + 4096)
        guard let outBuffer = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: outCapacity) else {
            throw NSError(domain: "Longform", code: 5, userInfo: [
                NSLocalizedDescriptionKey: "Cannot allocate audio buffer",
            ])
        }

        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("mlxstt-\(UUID().uuidString).pcm")
        guard FileManager.default.createFile(atPath: tmp.path, contents: nil) else {
            throw NSError(domain: "Longform", code: 6, userInfo: [
                NSLocalizedDescriptionKey: "Cannot create temp PCM file",
            ])
        }
        let writer = try FileHandle(forWritingTo: tmp)
        var written = 0
        var finished = false
        defer {
            try? writer.close()
            if !finished { try? FileManager.default.removeItem(at: tmp) }
        }

        while file.framePosition < totalFrames {
            let remaining = totalFrames - file.framePosition
            let framesToRead = min(AVAudioFrameCount(max(remaining, 0)), chunkFrames)
            do {
                try file.read(into: srcBuffer, frameCount: framesToRead)
            } catch {
                // Compressed containers (AAC) only estimate `length`, so the
                // final read can fail right at EOF. Keep what we decoded.
                break
            }
            let read = Int(srcBuffer.frameLength)
            if read == 0 { break }

            // Explicit L+R…downmix. vDSP matters here: a scalar Swift loop is
            // ~400x slower in Debug builds and dominates the decode stage.
            guard let srcData = srcBuffer.floatChannelData else {
                throw NSError(domain: "Longform", code: 7, userInfo: [
                    NSLocalizedDescriptionKey: "Unsupported audio format (non-float PCM); convert to m4a first",
                ])
            }
            let mono = monoBuffer.floatChannelData![0]
            mono.update(from: srcData[0], count: read)
            if channels > 1 {
                for c in 1 ..< channels {
                    vDSP_vadd(mono, 1, srcData[c], 1, mono, 1, vDSP_Length(read))
                }
                var scale = 1.0 / Float(channels)
                vDSP_vsmul(mono, 1, &scale, mono, 1, vDSP_Length(read))
            }
            monoBuffer.frameLength = AVAudioFrameCount(read)

            let outCount: Int
            if let converter {
                var consumed = false
                var error: NSError?
                converter.convert(to: outBuffer, error: &error) { _, status in
                    if consumed {
                        status.pointee = .noDataNow
                        return nil
                    }
                    consumed = true
                    status.pointee = .haveData
                    return monoBuffer
                }
                if let error { throw error }
                outCount = Int(outBuffer.frameLength)
            } else {
                outBuffer.frameLength = AVAudioFrameCount(read)
                outBuffer.floatChannelData![0].update(from: mono, count: read)
                outCount = read
            }
            if outCount > 0 {
                try writer.write(contentsOf: UnsafeRawBufferPointer(
                    start: outBuffer.floatChannelData![0], count: outCount * 4))
                written += outCount
            }
        }

        // Flush the resampler tail.
        if let converter {
            var error: NSError?
            converter.convert(to: outBuffer, error: &error) { _, status in
                status.pointee = .endOfStream
                return nil
            }
            let n = Int(outBuffer.frameLength)
            if n > 0 {
                try writer.write(contentsOf: UnsafeRawBufferPointer(
                    start: outBuffer.floatChannelData![0], count: n * 4))
                written += n
            }
        }

        finished = true
        log(String(format: "PCM ready: %d samples (%d MB), decode %.1f s",
                   written, written * 4 / 1_048_576, CFAbsoluteTimeGetCurrent() - decodeStart))
        return PCMFile(url: tmp, samples: written)
    }

    /// Read `count` samples starting at `offset` from a raw float32 PCM file.
    static func readSlice(_ pcm: PCMFile, offset: Int, count: Int) throws -> MLXArray {
        let n = min(count, pcm.samples - offset)
        guard n > 0 else { return MLXArray([] as [Float]) }
        let reader = try FileHandle(forReadingFrom: pcm.url)
        defer { try? reader.close() }
        try reader.seek(toOffset: UInt64(offset) * 4)
        guard let data = try reader.read(upToCount: n * 4) else {
            return MLXArray([] as [Float])
        }
        var floats = [Float](repeating: 0, count: data.count / 4)
        _ = floats.withUnsafeMutableBytes { data.copyBytes(to: $0) }
        return MLXArray(floats)
    }

    // MARK: - Segment joining (ported from Transcriber.swift)

    /// Smart-join: insert a space only when both boundary characters are
    /// ASCII letters/digits (English words need it; CJK boundaries don't).
    static func smartJoin(_ prev: String, _ next: String) -> String {
        guard let last = prev.last, let first = next.first else { return prev + next }
        let needSpace = last.isASCII && (last.isLetter || last.isNumber)
            && first.isASCII && (first.isLetter || first.isNumber)
        return prev + (needSpace ? " " : "") + next
    }

    // MARK: - Main entry

    /// Full long-form transcription of an audio/video file.
    ///
    /// `incrementalWrite` is called with each finished segment's text so the
    /// caller can persist progress (crash-safe). `onProgress` receives
    /// (processedSeconds, totalSeconds).
    static func run(
        model: any STTGenerationModel,
        inputURL: URL,
        options: Options,
        incrementalWrite: ((String) -> Void)? = nil,
        onProgress: ((Double, Double) -> Void)? = nil
    ) async throws -> Result {
        let sr = 16000

        // 1. Video → m4a if needed, then stream-decode to raw 16 kHz PCM.
        let audioURL = try await readableAudioURL(for: inputURL)
        let extractedTemp = audioURL != inputURL ? audioURL : nil
        defer { if let extractedTemp { try? FileManager.default.removeItem(at: extractedTemp) } }

        let pcm = try load16kToFile(url: audioURL)
        defer { try? FileManager.default.removeItem(at: pcm.url) }
        let totalSecs = pcm.seconds
        log(String(format: "audio decoded: %d samples @ %d Hz = %.1f s", pcm.samples, sr, totalSecs))

        // 2. FireRed warmup (Metal pipeline compile happens on first use).
        if let fr = model as? FireRedASR2Model {
            log("warming up FireRedASR2 …")
            fr.warmUp(beamSize: options.beamSize)
            if options.batchSize > 1 {
                fr.warmUpBatch(beamSize: options.beamSize, segmentCount: options.batchSize)
            }
            log("warmup done")
        }

        var texts: [String] = []
        var segmentResults: [SegmentResult] = []
        var inferSecs = 0.0

        func emit(_ text: String, start: Double, end: Double) {
            guard !text.isEmpty else { return }
            texts.append(text)
            segmentResults.append(SegmentResult(text: text, start: start, end: end))
            incrementalWrite?(text)
        }

        if totalSecs <= 30 {
            // 3a. Short clip: decode in one shot.
            log("short clip, full decode")
            let audio = try readSlice(pcm, offset: 0, count: pcm.samples)
            let t0 = CFAbsoluteTimeGetCurrent()
            let text = decodeOne(model: model, audio: audio, options: options)
            inferSecs += CFAbsoluteTimeGetCurrent() - t0
            emit(text, start: 0, end: totalSecs)
        } else {
            // 3b. Long audio: Silero VAD over 10-minute slices; each segment
            // is decoded immediately and released, so peak memory is one
            // slice (~38 MB) + one segment.
            log("loading VAD (mlx-community/silero-vad) …")
            let vad = try await SileroVAD.fromPretrained("mlx-community/silero-vad")
            log("VAD loaded")

            // Qwen3 uses 60 s segments (Mac A/B: RTF -21~28% vs 20 s at equal
            // accuracy); everything else stays at 20 s.
            let maxChunk: Float = options.vadMaxChunk > 0
                ? options.vadMaxChunk
                : (model is Qwen3ASRModel ? 60 : 20)
            let config = SpeechSegmentConfig(
                threshold: 0.5,
                minSpeechMs: 250,
                minSilenceMs: 500,
                speechPadMs: 30,
                mergeGapS: 0,
                maxChunkS: maxChunk
            )
            let sliceSamples = 600 * sr

            var pos = 0
            while pos < pcm.samples {
                let end = min(pos + sliceSamples, pcm.samples)
                let tVad = CFAbsoluteTimeGetCurrent()
                let slice = try readSlice(pcm, offset: pos, count: end - pos)
                let sliceSegments = try segmentSpeech(
                    audio: slice, sampleRate: sr, vadModel: vad, config: config
                )
                log(String(
                    format: "VAD slice %ds…%ds: %d segments in %.2f s",
                    pos / sr, end / sr, sliceSegments.count, CFAbsoluteTimeGetCurrent() - tVad
                ))

                if options.batchSize > 1, model is FireRedASR2Model || model is Qwen3ASRModel {
                    // Length-sorted batched decode; texts buffered per slice
                    // and flushed in chronological order.
                    let indexed = sliceSegments.enumerated()
                        .sorted { $0.element.0.shape[0] < $1.element.0.shape[0] }
                    var sliceTexts = [String](repeating: "", count: sliceSegments.count)
                    var groupStart = 0
                    while groupStart < indexed.count {
                        let groupEnd = min(groupStart + options.batchSize, indexed.count)
                        let group = indexed[groupStart..<groupEnd]
                        let tBatch = CFAbsoluteTimeGetCurrent()
                        let outputs: [String] = decodeBatch(
                            model: model, audios: group.map(\.element.0), options: options
                        )
                        let batchSecs = CFAbsoluteTimeGetCurrent() - tBatch
                        inferSecs += batchSecs
                        for (entry, text) in zip(group, outputs) {
                            sliceTexts[entry.offset] = text
                        }
                        log(String(
                            format: "batch@%d: %d segs in %.2f s, %d chars",
                            texts.count, group.count, batchSecs,
                            outputs.reduce(0) { $0 + $1.count }
                        ))
                        let sliceOffsetS = Double(pos) / Double(sr)
                        let lastEnd = group.map { entry -> Double in
                            let segLenS = Double(entry.element.0.shape[0]) / Double(sr)
                            return sliceOffsetS + Double(entry.element.1) + segLenS
                        }.max() ?? 0
                        onProgress?(lastEnd, totalSecs)
                        groupStart = groupEnd
                    }
                    for (i, text) in sliceTexts.enumerated() where !text.isEmpty {
                        let seg = sliceSegments[i]
                        emit(
                            text,
                            start: Double(pos) / Double(sr) + Double(seg.1),
                            end: Double(pos) / Double(sr) + Double(seg.1)
                                + Double(seg.0.shape[0]) / Double(sr)
                        )
                    }
                } else {
                    for (chunk, off) in sliceSegments {
                        let segStart = Double(pos) / Double(sr) + Double(off)
                        let t0 = CFAbsoluteTimeGetCurrent()
                        let text = decodeOne(model: model, audio: chunk, options: options)
                        let secs = CFAbsoluteTimeGetCurrent() - t0
                        inferSecs += secs
                        log(String(
                            format: "segment %d @ %.1fs: %.2f s, %d chars",
                            texts.count, segStart, secs, text.count
                        ))
                        emit(
                            text,
                            start: segStart,
                            end: segStart + Double(chunk.shape[0]) / Double(sr)
                        )
                        onProgress?(segStart + Double(chunk.shape[0]) / Double(sr), totalSecs)
                    }
                }
                pos = end
            }
        }

        guard !texts.isEmpty else {
            return Result(text: "", segments: [], totalSeconds: totalSecs, inferSeconds: inferSecs)
        }

        // 4. Join segments. Qwen3 (CJK/EN mixed) smart-joins; English models
        // join with a space; FireRed concatenates directly.
        var finalText: String
        if model is Qwen3ASRModel {
            finalText = texts.reduce("", smartJoin)
        } else if model is FireRedASR2Model {
            finalText = texts.joined(separator: "")
        } else {
            finalText = texts.joined(separator: " ")
        }

        // 5. Punctuation restoration (CT-Transformer, Chinese-oriented).
        //    Qwen3-ASR/Parakeet already emit punctuation — skip them in auto
        //    mode. Any failure degrades gracefully to the raw text.
        let punctOn: Bool
        switch options.punct {
        case .on: punctOn = true
        case .off: punctOn = false
        case .auto: punctOn = model is FireRedASR2Model || model is SenseVoiceModel
        }
        if punctOn {
            do {
                log("loading punctuation model (Kn90688/mlx-punc-ct-transformer-int8) …")
                let punct = try await CTTransformerPunctModel.fromPretrained(
                    "Kn90688/mlx-punc-ct-transformer-int8")
                let tPunct = CFAbsoluteTimeGetCurrent()
                finalText = punct.addPunctuation(finalText)
                log(String(format: "punctuation done in %.2f s", CFAbsoluteTimeGetCurrent() - tPunct))
            } catch {
                log("punctuation model unavailable: \(error.localizedDescription); keeping raw text")
            }
        }

        log(String(
            format: "done: %.1f s audio, %d segments, infer %.1f s, RTF %.3f",
            totalSecs, segmentResults.count, inferSecs, inferSecs / max(totalSecs, 0.001)
        ))
        return Result(
            text: finalText, segments: segmentResults,
            totalSeconds: totalSecs, inferSeconds: inferSecs
        )
    }

    // MARK: - Decode helpers

    private static func decodeOne(
        model: any STTGenerationModel, audio: MLXArray, options: Options
    ) -> String {
        let output: STTOutput
        if let fr = model as? FireRedASR2Model {
            output = fr.generate(audio: audio, beamSize: options.beamSize)
        } else {
            var params = model.defaultGenerationParameters
            params = STTGenerateParameters(
                maxTokens: options.maxTokens,
                temperature: params.temperature,
                topP: params.topP,
                topK: params.topK,
                verbose: options.verbose,
                language: options.language,
                chunkDuration: params.chunkDuration,
                minChunkDuration: params.minChunkDuration,
                repetitionPenalty: params.repetitionPenalty,
                repetitionContextSize: params.repetitionContextSize
            )
            output = model.generate(audio: audio, generationParameters: params)
        }
        return output.text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func decodeBatch(
        model: any STTGenerationModel, audios: [MLXArray], options: Options
    ) -> [String] {
        if let fr = model as? FireRedASR2Model {
            return fr.generateBatch(audio: audios, beamSize: options.beamSize)
                .map { $0.text.trimmingCharacters(in: .whitespacesAndNewlines) }
        }
        if let qwen = model as? Qwen3ASRModel {
            return qwen.generateBatched(
                audioChunks: audios, maxTokens: options.maxTokens, language: options.language
            ).map { $0.text.trimmingCharacters(in: .whitespacesAndNewlines) }
        }
        // Fallback for models without a batch path: serial decode.
        return audios.map { decodeOne(model: model, audio: $0, options: options) }
    }

    // MARK: - Logging

    static func log(_ message: String) {
        let stamp = DateFormatter.localizedString(from: Date(), dateStyle: .none, timeStyle: .medium)
        fputs("[\(stamp)] \(message)\n", stderr)
    }
}

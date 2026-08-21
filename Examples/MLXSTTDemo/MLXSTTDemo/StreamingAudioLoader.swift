import AVFoundation
import Accelerate
import MLX

/// Streams any AVAudioFile-readable audio (m4a/mp3/wav…) to 16 kHz mono
/// Float32, writing to a raw PCM temp file instead of memory.
///
/// Mirrors SenseTranscription's proven design: decode streams to disk, VAD
/// and recognition read it back in small slices — memory stays constant no
/// matter how long the audio is. Holding the full 16 kHz array in RAM
/// (~230 MB/hour) plus a second copy during MLXArray conversion is what
/// killed the previous in-memory version on long files.
enum StreamingAudioLoader {

    struct PCMFile {
        let url: URL
        let samples: Int
        var seconds: Double { Double(samples) / 16000 }
    }

    /// Decode `url` to a 16 kHz mono float32 raw PCM temp file.
    /// Caller owns the file and must delete it when done.
    ///
    /// - Parameters:
    ///   - url: audio file readable by AVAudioFile
    ///   - chunkSeconds: input-side chunk length
    ///   - onProgress: called on the main actor with (seconds converted, total seconds)
    ///   - onLog: debug logging, called on the main actor
    static func load16kToFile(
        url: URL,
        chunkSeconds: Double = 120,
        onProgress: (@MainActor (Double, Double) -> Void)? = nil,
        onLog: (@MainActor (String) -> Void)? = nil
    ) throws -> PCMFile {
        func log(_ msg: String) {
            guard let onLog else { return }
            Task { @MainActor in onLog(msg) }
        }
        let file = try AVAudioFile(forReading: url)
        let decodeStart = CFAbsoluteTimeGetCurrent()
        let srcFormat = file.processingFormat
        let srcSR = srcFormat.sampleRate
        let channels = Int(srcFormat.channelCount)
        let totalFrames = file.length
        let totalSecs = Double(totalFrames) / srcSR
        log("load16k start: \(totalSecs)s, srcSR=\(srcSR), ch=\(channels)")

        guard let outFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false
        ), let monoSrcFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32, sampleRate: srcSR, channels: 1, interleaved: false
        ) else {
            throw NSError(domain: "StreamingAudioLoader", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "无法创建音频格式",
            ])
        }

        let needsResample = srcSR != 16000
        let converter = needsResample ? AVAudioConverter(from: monoSrcFormat, to: outFormat) : nil

        let chunkFrames = AVAudioFrameCount(chunkSeconds * srcSR)
        guard let srcBuffer = AVAudioPCMBuffer(pcmFormat: srcFormat, frameCapacity: chunkFrames),
              let monoBuffer = AVAudioPCMBuffer(pcmFormat: monoSrcFormat, frameCapacity: chunkFrames)
        else {
            throw NSError(domain: "StreamingAudioLoader", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "无法分配音频缓冲",
            ])
        }
        let outCapacity = AVAudioFrameCount(chunkSeconds * 16000 + 4096)
        guard let outBuffer = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: outCapacity) else {
            throw NSError(domain: "StreamingAudioLoader", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "无法分配音频缓冲",
            ])
        }

        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("mlxstt-\(UUID().uuidString).pcm")
        guard FileManager.default.createFile(atPath: tmp.path, contents: nil) else {
            throw NSError(domain: "StreamingAudioLoader", code: 3, userInfo: [
                NSLocalizedDescriptionKey: "无法创建临时 PCM 文件",
            ])
        }
        let writer = try FileHandle(forWritingTo: tmp)
        var written = 0
        var finished = false
        defer {
            try? writer.close()
            if !finished { try? FileManager.default.removeItem(at: tmp) }
        }

        var chunkIndex = 0
        while file.framePosition < totalFrames {
            let remaining = totalFrames - file.framePosition
            let framesToRead = min(AVAudioFrameCount(max(remaining, 0)), chunkFrames)
            do {
                try file.read(into: srcBuffer, frameCount: framesToRead)
            } catch {
                // Compressed containers (AAC) only estimate `length`, so the
                // final read can fail right at EOF (often with a nil NSError).
                // Keep what we decoded instead of failing the whole file.
                log("read failed at \(file.framePosition)/\(totalFrames) frames "
                    + "(\(error.localizedDescription)) — treating as EOF")
                break
            }
            let read = Int(srcBuffer.frameLength)
            if read == 0 { break }

            // Explicit L+R…downmix (AVAudioConverter's implicit downmix can
            // distort the waveform). vDSP matters here: a scalar Swift loop
            // is ~400x slower in Debug builds (measured 172 s vs 0.4 s for
            // a 4 h file) and dominates the whole decode stage.
            guard let srcData = srcBuffer.floatChannelData else {
                throw NSError(domain: "StreamingAudioLoader", code: 4, userInfo: [
                    NSLocalizedDescriptionKey: "不支持的音频格式(非浮点 PCM),请先转成 m4a",
                ])
            }
            let mono = monoBuffer.floatChannelData![0]
            if channels == 1 {
                mono.update(from: srcData[0], count: read)
            } else {
                mono.update(from: srcData[0], count: read)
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

            if let onProgress {
                let done = Double(file.framePosition) / srcSR
                Task { @MainActor in onProgress(done, totalSecs) }
            }
            log("chunk \(chunkIndex): \(file.framePosition)/\(totalFrames) frames, "
                + "out=\(written) samples")
            chunkIndex += 1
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
        log(String(format: "PCM file ready: %d samples (%d MB on disk), decode %.1fs",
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
}

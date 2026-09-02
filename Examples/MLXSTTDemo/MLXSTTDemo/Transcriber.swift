import Foundation
import HuggingFace
import MLX
import MLXAudioCore
import UIKit
@preconcurrency import MLXAudioPunct
@preconcurrency import MLXAudioSTT
@preconcurrency import MLXAudioVAD

/// The ASR models under test, downloaded from HuggingFace on first use.
enum DemoModel: String, CaseIterable, Identifiable {
    case qwen3
    case fireRed
    case parakeet
    case senseVoice

    var id: String { rawValue }

    var title: String {
        switch self {
        case .qwen3: "Qwen3-ASR 多语种"
        case .fireRed: "FireRedASR2 中文"
        case .parakeet: "Parakeet English"
        case .senseVoice: "SenseVoice 多语种"
        }
    }

    var repo: String {
        switch self {
        case .fireRed: "Kn90688/mlx-fireredasr"
        case .parakeet: "Kn90688/mlx-parakeet" // 8bit quantized
        // int8 g64, converted with tools/sensevoice-export. On-device A/B
        // (2min + 3h48m zh, VAD-segmented): fastest of fp32/fp16/int8, 258 MB
        // resident, transcript 99.8% identical to fp32 with no dropped spans.
        // fp16 has no fp16-ALU dividend on this GPU class (same as desktop
        // M3 Pro) and was strictly dominated, so only int8 is kept.
        case .senseVoice: "Kn90688/mlx-sensevoice-int8"
        // 8bit from mlx-community. Mac VAD-segmented A/B (4h zh + 3h40 en):
        // matches FireRedASR2's best config on speed at ~1 GB lower peak,
        // and ships punctuation/ITN inline — no separate punct model needed.
        // FLEURS 8-language A/B vs Whisper medium: better CER/WER on zh/yue/de,
        // tied fr, slightly behind ja/ko/es/ru, ~30% faster on every language.
        case .qwen3: "mlx-community/Qwen3-ASR-0.6B-8bit"
        }
    }

    /// Separator inserted between VAD segment texts (English words need spaces).
    var joinSeparator: String {
        switch self {
        case .fireRed: ""
        case .parakeet, .senseVoice: " "
        // Qwen3 段间拼接走 smartJoin(中英混排,按边界字符决定是否补空格)。
        case .qwen3: ""
        }
    }

    /// Approximate total download size, used to estimate progress because the
    /// Xet download path in swift-huggingface reports no byte-level progress.
    var approxDownloadBytes: Int64 {
        switch self {
        case .fireRed: 1_150_000_000 // ~1.1 GB bf16 safetensors
        case .parakeet: 650_000_000 // ~600 MB 8bit
        case .senseVoice: 280_000_000 // ~268 MB int8 g64
        case .qwen3: 700_000_000 // ~660 MB 8bit
        }
    }

    /// 段间智能拼接:仅当上一段结尾和下一段开头都是 ASCII 字母/数字时
    /// 补一个空格(英文分词需要),中文及中英边界直接相接。
    static func smartJoin(_ prev: String, _ next: String) -> String {
        guard let last = prev.last, let first = next.first else { return prev + next }
        let needSpace = last.isASCII && (last.isLetter || last.isNumber)
            && first.isASCII && (first.isLetter || first.isNumber)
        return prev + (needSpace ? " " : "") + next
    }
}

/// Long-form transcription pipeline: mirrors the SenseTranscription
/// reference app's structure, but runs on MLX.
///
/// - Audio is decoded streaming into a raw 16 kHz PCM temp file — the full
///   waveform is never held in memory (constant RAM for any duration).
/// - <= 30 s: decode the whole clip in one shot.
/// - > 30 s: Silero VAD over 10-minute slices read back from the PCM file
///   (threshold 0.5, min speech 250 ms, min silence 500 ms, max segment
///   20 s); each segment is decoded immediately and released. VAD and
///   decoding run strictly serially — pipelining them was measured on
///   device to gain nothing (concurrent MLX graphs slow the decoder as
///   much as the overlap saves), so the simpler loop won.
///
/// Every step is logged to `AppLogger` (file-backed) so a hard crash on
/// device can be localized from the last log line after relaunch.
@MainActor
final class Transcriber: ObservableObject {

    @Published var status = "未加载模型"
    @Published var progress: Double = 0
    @Published var result = ""
    @Published var stats = ""
    @Published private(set) var isBusy = false
    @Published private(set) var loadedModel: DemoModel?

    /// 标点恢复开关:整段转写完成后,用 CT-Transformer 标点模型对最终
    /// 结果文本过一遍。模型加载失败时优雅降级为原文。
    @Published var punctuationEnabled = true

    private var model: (any STTGenerationModel)?
    private var vad: SileroVAD?
    private var punctModel: CTTransformerPunctModel?

    private var log: AppLogger { AppLogger.shared }

    /// @unchecked Sendable box so model loads can cross from a detached
    /// (nonisolated) task back to the main actor without warnings.
    private final class Box<T>: @unchecked Sendable {
        let value: T
        init(_ value: T) { self.value = value }
    }

    private static let fullDecodeLimitS = 30.0

    /// Total size of all files under `url`, best-effort.
    private nonisolated static func directorySize(_ url: URL) -> Int64 {
        guard let enumerator = FileManager.default.enumerator(
            at: url, includingPropertiesForKeys: [.fileSizeKey]
        ) else { return 0 }
        var total: Int64 = 0
        for case let file as URL in enumerator {
            total += Int64((try? file.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0)
        }
        return total
    }

    /// Sets the status label and records the same line to the crash-safe log.
    private func step(_ message: String) {
        status = message
        log.log(message)
    }

    private nonisolated func formatHMS(_ secs: Double) -> String {
        String(format: "%d:%02d:%02d", Int(secs) / 3600, (Int(secs) % 3600) / 60, Int(secs) % 60)
    }

    // MARK: - Model management

    func ensureModel(_ kind: DemoModel, beamSize: Int, batchSize: Int = 1, useCompiledStep: Bool = false, crossKVQuantizeBits: Int? = nil) async throws {
        if loadedModel == kind, model != nil { return }
        unload()

        let repo = kind.repo
        let title = kind.title

        // Pre-download with byte-level progress, into the same cache dir the
        // loaders use, so fromPretrained/loadModel below hit the cache.
        guard let repoID = Repo.ID(rawValue: repo) else {
            throw NSError(domain: "MLXSTTDemo", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "无效的模型仓库: \(repo)",
            ])
        }
        step("检查模型缓存 \(repo) …")
        let client = HubClient(cache: .default)

        // The Xet download path (>16 MiB files) reports no progress, so
        // estimate it by polling the cache directory size instead.
        let cacheRoot = HubCache.default.cacheDirectory
        let sizeBefore = Self.directorySize(cacheRoot)
        let expected = kind.approxDownloadBytes
        let poller = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(500))
                guard let self, !Task.isCancelled else { return }
                let delta = Self.directorySize(cacheRoot) - sizeBefore
                guard delta > 0 else { continue }
                let ratio = min(Double(delta) / Double(expected), 0.99)
                self.progress = ratio
                self.status = String(
                    format: "下载模型 %lld / ~%lld MB (%@)",
                    delta / 1_000_000, expected / 1_000_000, repo
                )
            }
        }
        defer { poller.cancel() }

        _ = try await ModelUtils.resolveOrDownloadModel(
            client: client,
            repoID: repoID,
            requiredExtension: "safetensors",
            // SenseVoice also needs am.mvn (CMVN) + the SentencePiece *.model
            // tokenizer; fetch them in the same pass so fromPretrained's
            // pattern check sees a complete snapshot.
            // Qwen3-ASR needs the HF tokenizer files (vocab/merges/config).
            additionalMatchingPatterns: kind == .senseVoice
                ? ["*.mvn", "*.model", "tokenizer*"]
                : kind == .qwen3 ? ["tokenizer*", "vocab.json", "merges.txt"] : []
        )
        progress = 1
        log.log("model files ready: \(repo)")

        step("加载模型 \(title) …")
        let box: Box<any STTGenerationModel> = try await Task.detached {
            switch kind {
            case .fireRed:
                return Box(try await FireRedASR2Model.fromPretrained(repo))
            case .parakeet:
                return Box(try await STT.loadModel(modelRepo: repo))
            case .senseVoice:
                return Box(try await SenseVoiceModel.fromPretrained(repo))
            case .qwen3:
                return Box(try await STT.loadModel(modelRepo: repo))
            }
        }.value
        let loaded = box.value
        log.log("model loaded: \(type(of: loaded))")

        if let fr = loaded as? FireRedASR2Model {
            step("预热模型…")
            await Task.detached { fr.warmUp(beamSize: beamSize, crossKVQuantizeBits: crossKVQuantizeBits) }.value
            if batchSize > 1 {
                // The batched decode path uses shapes the serial warmup never
                // touches; its cold Metal pipeline compile costs ~30 s. The
                // compiled-step graph traces on first use as well.
                await Task.detached {
                    fr.warmUpBatch(
                        beamSize: beamSize, segmentCount: batchSize,
                        useCompiledStep: useCompiledStep,
                        crossKVQuantizeBits: crossKVQuantizeBits)
                }.value
            }
            log.log("warmup done")
        }

        model = loaded
        loadedModel = kind
        step("模型已加载:\(title)")
    }

    func unload() {
        model = nil
        loadedModel = nil
        Memory.clearCache()
    }

    /// Runs once per session, before any model load: a minimal MLX GPU
    /// computation. Distinguishes "MLX/Metal broken on this device" from
    /// model-specific crashes, and logs Metal availability + memory stats.
    private func probeMLX() async {
        guard !didProbeMLX else { return }
        didProbeMLX = true
        step("MLX GPU 自检…")
        let info = GPU.deviceInfo()
        log.log("GPU: \(info.architecture), maxWorkingSet=\(info.maxRecommendedWorkingSetSize / 1_048_576)MB")
        let probeResult = await Task.detached { () -> String in
            let a = MLXArray((0 ..< 4096).map { Float($0) })
            let b = ((a * 2) + 1).sum()
            eval(b)
            return "MLX GPU probe OK: sum=\(b.item(Float.self))"
        }.value
        log.log(probeResult)
    }

    private var didProbeMLX = false

    private func logMemory(_ tag: String) {
        log.log("mem[\(tag)]: active=\(Memory.activeMemory / 1_048_576)MB "
            + "peak=\(Memory.peakMemory / 1_048_576)MB "
            + "cache=\(Memory.cacheMemory / 1_048_576)MB "
            + "phys=\(Self.physFootprintMB())MB "
            + "thermal=\(Self.thermalStateName())")
    }

    /// Thermal pressure at log time — long transcriptions throttle, and the
    /// per-segment mem lines are the only place to see when it kicks in.
    private nonisolated static func thermalStateName() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "?"
        }
    }

    /// Process-wide physical footprint per the kernel — includes Metal driver
    /// allocations that MLX's own accounting does not see.
    private nonisolated static func physFootprintMB() -> Int {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.stride / MemoryLayout<natural_t>.stride)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return kr == KERN_SUCCESS ? Int(info.phys_footprint / 1_048_576) : -1
    }

    // MARK: - Transcription

    func transcribe(url: URL, kind: DemoModel, beamSize: Int, batchSize: Int = 1, useCompiledStep: Bool = false, useQuantizedCrossKV: Bool = false) async {
        guard !isBusy else { return }
        isBusy = true
        defer {
            isBusy = false
            log.flush()
        }
        result = ""
        stats = ""
        progress = 0
        let qkvBits: Int? = useQuantizedCrossKV ? 8 : nil
        log.log("transcribe start: \(url.lastPathComponent), model=\(kind.rawValue), beam=\(beamSize), batch=\(batchSize), compiled=\(useCompiledStep), qkv8=\(useQuantizedCrossKV)")
        log.log("device: \(AppLogger.deviceInfo())")

        // Ask the system for extra time if the user locks the screen or
        // backgrounds the app mid-transcription (same as SenseTranscription).
        let bgTask = UIApplication.shared.beginBackgroundTask(withName: "MLXSTT-Transcription") {
            AppLogger.shared.log("background task expired!")
        }
        defer {
            if bgTask != .invalid {
                UIApplication.shared.endBackgroundTask(bgTask)
            }
        }

        do {
            await probeMLX()
            try await ensureModel(kind, beamSize: beamSize, batchSize: batchSize, useCompiledStep: useCompiledStep, crossKVQuantizeBits: qkvBits)
            guard let model else { return }
            logMemory("after model load")
            progress = 0

            // Decode to a raw 16 kHz PCM temp file — memory stays constant
            // regardless of duration (SenseTranscription's design).
            step("读取音频…")
            let sr = 16000
            let pcm = try await Task.detached {
                try StreamingAudioLoader.load16kToFile(url: url) { done, total in
                    self.progress = done / max(total, 1)
                    self.status = String(format: "读取音频 %.0f/%.0f s…", done, total)
                } onLog: { msg in
                    AppLogger.shared.log("loader: \(msg)")
                }
            }.value
            defer { try? FileManager.default.removeItem(at: pcm.url) }
            let totalSecs = pcm.seconds
            log.log("audio decoded: \(pcm.samples) samples @ \(sr) Hz = \(totalSecs) s")
            logMemory("after audio decode")

            var texts: [String] = []
            var inferSecs = 0.0
            var segmentCount = 0

            // Persist the transcript to Documents as we go: one open handle,
            // append per segment (O(1), no atomic rewrite of the whole file),
            // so a jetsam kill mid-run doesn't lose finished work. Visible in
            // Files → On My iPhone → MLXSTTDemo.
            let stamp = Date().timeIntervalSince1970
            let transcriptURL = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
                .appendingPathComponent("transcript_\(Int(stamp)).txt")
            FileManager.default.createFile(atPath: transcriptURL.path, contents: nil)
            let transcriptHandle = try? FileHandle(forWritingTo: transcriptURL)
            defer { try? transcriptHandle?.close() }
            log.log("transcript file: \(transcriptURL.lastPathComponent)")

            var lastWrittenChar: Character?
            func appendTranscript(_ text: String) {
                guard !text.isEmpty else { return }
                var piece = text
                if kind == .qwen3, let last = lastWrittenChar {
                    piece = DemoModel.smartJoin(String(last), text)
                    piece.removeFirst()
                }
                transcriptHandle?.write(Data((piece + kind.joinSeparator).utf8))
                lastWrittenChar = text.last
            }

            if totalSecs <= Self.fullDecodeLimitS {
                log.log("short clip, full decode")
                step("转写中…")
                let audio = try StreamingAudioLoader.readSlice(pcm, offset: 0, count: pcm.samples)
                let (text, secs) = await decodeSegment(audio, index: 0, model: model, beamSize: beamSize, crossKVQuantizeBits: qkvBits)
                inferSecs += secs
                if !text.isEmpty { texts.append(text); appendTranscript(text) }
                segmentCount = 1
            } else {
                // Silero VAD over 10-minute slices read back from the PCM
                // file; each segment is decoded immediately and released,
                // so peak memory is one slice (~38 MB) + one segment.
                let vad = try await loadVAD()
                // Qwen3 用 60s 段:Mac A/B(4h zh + 3h40 en)RTF -21~28%、
                // 峰值内存仅 +400MB;受控实验(合成音频定长强制截断 +
                // FLEURS 真值,CER/WER)证实 20s/60s/120s 准确率无差异。
                // 其余模型(FireRed/Parakeet/SenseVoice)保持 20s。
                let config = SpeechSegmentConfig(
                    threshold: 0.5,
                    minSpeechMs: 250,
                    minSilenceMs: 500,
                    speechPadMs: 30,
                    mergeGapS: 0,
                    maxChunkS: kind == .qwen3 ? 60 : 20
                )
                let sliceSamples = 600 * sr

                // Serial VAD-then-decode per slice. Pipelining the VAD with
                // decoding was tried and reverted: any concurrently executing
                // MLX graph slows the decoder ~3.5x for the duration of the
                // overlap (on device, CPU and GPU VAD alike; not the Swift
                // eval lock — collect was instant), so the overlap saved
                // exactly as much as it cost. The two-phase
                // submitSpeechSlice/collectSpeechSegments API remains in the
                // library for a future MLX with better cross-workload
                // concurrency.
                let logger = AppLogger.shared
                var pos = 0
                while pos < pcm.samples {
                    let end = min(pos + sliceSamples, pcm.samples)
                    step("VAD 切分 \(pos / sr)…\(end / sr) s")
                    // VAD inference is synchronous MLX work — keep it off the
                    // main thread so the UI (and the log view) stays live.
                    let tVad = CFAbsoluteTimeGetCurrent()
                    let sliceSegments = try await Task.detached {
                        let slice = try StreamingAudioLoader.readSlice(
                            pcm, offset: pos, count: end - pos
                        )
                        return Box(try segmentSpeech(
                            audio: slice, sampleRate: sr, vadModel: vad, config: config
                        ))
                    }.value.value
                    log.log(String(
                        format: "VAD slice %ds…: %d segments in %.2f s",
                        pos / sr, sliceSegments.count, CFAbsoluteTimeGetCurrent() - tVad
                    ))
                    // Serial per-segment decode for Parakeet and SenseVoice.
                    // (Batched Parakeet decode — generateBatch with
                    // length-sorted packing — was tried and reverted: -25%
                    // wall clock, but the library batch path pads rows
                    // without an encoder mask, which eats tokens at segment
                    // tails; real-model A/B: "begins in" → "begins", "How
                    // much fun?" → "".)
                    //
                    // FireRed decodes in length-sorted batches instead: its
                    // autoregressive decode is dispatch-bound (~350 tiny
                    // kernels per token), so N segments per step cost about
                    // the same as one. The conformer encoder stays
                    // per-segment (no padding mask); cross-attention padding
                    // is masked in the library's generateBatch.
                    //
                    // Qwen3 decodes in length-sorted batches too
                    // (generateBatched: left-padded prompts, pad-masked
                    // attention, vector-offset RoPE — scalar-offset RoPE
                    // miscomputes rows > 0 in MLX).
                    let fireRed = model as? FireRedASR2Model
                    if let fireRed, batchSize > 1 {
                        let indexed = sliceSegments.enumerated()
                            .sorted { $0.element.0.shape[0] < $1.element.0.shape[0] }
                        // Groups are decoded in length-sorted order, so texts
                        // must be buffered per slice and flushed in original
                        // chronological order — sorting within a group alone
                        // leaves the transcript grouped by length rank.
                        var sliceTexts = [String](repeating: "", count: sliceSegments.count)
                        var groupStart = 0
                        while groupStart < indexed.count {
                            let groupEnd = min(groupStart + batchSize, indexed.count)
                            let group = indexed[groupStart..<groupEnd]
                            let physNow = Self.physFootprintMB()
                            log.log(String(
                                format: "batch start: %d segs (max %.1fs), phys=%dMB",
                                group.count,
                                Double(group.map(\.element.0.shape[0]).max() ?? 0) / Double(sr),
                                physNow))
                            let tBatch = CFAbsoluteTimeGetCurrent()
                            let outputs: [STTOutput]
                            var batchTiming: FireRedASR2BatchTiming?
                            if group.count > 1 {
                                outputs = await Task.detached {
                                    fireRed.generateBatch(
                                        audio: group.map(\.element.0), beamSize: beamSize,
                                        useCompiledStep: useCompiledStep,
                                        crossKVQuantizeBits: qkvBits)
                                }.value
                                batchTiming = fireRed.lastBatchTiming
                            } else {
                                let single = await Task.detached {
                                    fireRed.generate(
                                        audio: group.first!.element.0, beamSize: beamSize,
                                        crossKVQuantizeBits: qkvBits)
                                }.value
                                outputs = [single]
                            }
                            let batchSecs = CFAbsoluteTimeGetCurrent() - tBatch
                            inferSecs += batchSecs
                            if let batchTiming {
                                log.log(String(
                                    format: "batch split: enc=%.2fs dec=%.2fs",
                                    batchTiming.encoder, batchTiming.decode))
                            }
                            // Buffer by original segment index; flushed in
                            // chronological order after the slice's groups
                            // are all decoded.
                            for (segmentEntry, output) in zip(group, outputs) {
                                sliceTexts[segmentEntry.offset] = output.text
                                    .trimmingCharacters(in: .whitespacesAndNewlines)
                            }
                            segmentCount += group.count
                            log.log(String(
                                format: "batch@%d: %d segs in %.2f s, %d chars",
                                segmentCount - group.count, group.count, batchSecs,
                                outputs.reduce(0) { $0 + $1.text.count }
                            ))
                            if segmentCount % 25 < batchSize {
                                logMemory("segment \(segmentCount)")
                            }
                            let lastEnd = group.map { Double($0.element.1) + Double($0.element.0.shape[0]) / Double(sr) }.max() ?? 0
                            progress = min((Double(pos) / Double(sr) + lastEnd) / totalSecs, 1)
                            groupStart = groupEnd
                        }
                        // Flush the slice's buffered texts in chronological
                        // order (batch groups ran in length-sorted order).
                        for text in sliceTexts where !text.isEmpty {
                            texts.append(text)
                            appendTranscript(text)
                        }
                    } else if let qwen = model as? Qwen3ASRModel, batchSize > 1 {
                        // Qwen3 batched decode (generateBatched): same
                        // length-sorted grouping as FireRed. Greedy AR decode
                        // is dispatch-bound (~500 tiny kernels/token), so N
                        // segments per step amortize weight reads and
                        // dispatch. Texts buffered per slice and flushed in
                        // chronological order (groups run length-sorted).
                        let indexed = sliceSegments.enumerated()
                            .sorted { $0.element.0.shape[0] < $1.element.0.shape[0] }
                        var sliceTexts = [String](repeating: "", count: sliceSegments.count)
                        var groupStart = 0
                        while groupStart < indexed.count {
                            let groupEnd = min(groupStart + batchSize, indexed.count)
                            let group = indexed[groupStart..<groupEnd]
                            log.log(String(
                                format: "batch start: %d segs (max %.1fs), phys=%dMB",
                                group.count,
                                Double(group.map(\.element.0.shape[0]).max() ?? 0) / Double(sr),
                                Self.physFootprintMB()))
                            let tBatch = CFAbsoluteTimeGetCurrent()
                            let outputs: [Qwen3ASRModel.BatchedChunkResult]
                            if group.count > 1 {
                                outputs = await Task.detached {
                                    qwen.generateBatched(
                                        audioChunks: group.map(\.element.0),
                                        maxTokens: 2048)
                                }.value
                            } else {
                                let single = await Task.detached {
                                    qwen.generateBatched(
                                        audioChunks: [group.first!.element.0],
                                        maxTokens: 2048)
                                }.value
                                outputs = single
                            }
                            let batchSecs = CFAbsoluteTimeGetCurrent() - tBatch
                            inferSecs += batchSecs
                            for (segmentEntry, output) in zip(group, outputs) {
                                sliceTexts[segmentEntry.offset] = output.text
                                    .trimmingCharacters(in: .whitespacesAndNewlines)
                            }
                            segmentCount += group.count
                            log.log(String(
                                format: "batch@%d: %d segs in %.2f s, %d chars",
                                segmentCount - group.count, group.count, batchSecs,
                                outputs.reduce(0) { $0 + $1.text.count }
                            ))
                            if segmentCount % 25 < batchSize {
                                logMemory("segment \(segmentCount)")
                            }
                            let lastEnd = group.map { Double($0.element.1) + Double($0.element.0.shape[0]) / Double(sr) }.max() ?? 0
                            progress = min((Double(pos) / Double(sr) + lastEnd) / totalSecs, 1)
                            groupStart = groupEnd
                        }
                        // Flush the slice's buffered texts in chronological
                        // order (batch groups ran in length-sorted order).
                        for text in sliceTexts where !text.isEmpty {
                            texts.append(text)
                            appendTranscript(text)
                        }
                    } else {
                        for (chunk, off) in sliceSegments {
                            let segSecs = Double(pos) / Double(sr) + Double(off)
                            step(String(
                                format: "转写中 第 %d 段 (%@ / %@)",
                                segmentCount + 1, formatHMS(segSecs), formatHMS(totalSecs)
                            ))
                            let (text, secs) = await decodeSegment(
                                chunk, index: segmentCount, model: model, beamSize: beamSize,
                                crossKVQuantizeBits: qkvBits
                            )
                            inferSecs += secs
                            if !text.isEmpty { texts.append(text); appendTranscript(text) }
                            segmentCount += 1
                            // Memory curve check: with Memory.cacheLimit set,
                            // cache should plateau; without it grows ~14 MB/segment.
                            if segmentCount % 25 == 0 {
                                logMemory("segment \(segmentCount)")
                            }
                            progress = min((segSecs + Double(chunk.shape[0]) / Double(sr)) / totalSecs, 1)
                            // No result UI publish mid-run — re-laying out a
                            // growing Text made each segment progressively slower.
                            // The transcript file above is the live record.
                        }
                    }
                    pos = end
                    progress = Double(end) / Double(pcm.samples)
                }
            }
            guard !texts.isEmpty else {
                step("未检测到语音")
                return
            }

            // Qwen3 中英混排:段间按边界字符类型智能补空格,其余模型用
            // 固定的分隔符。
            var finalText: String
            if kind == .qwen3 {
                finalText = texts.reduce("", DemoModel.smartJoin)
            } else {
                finalText = texts.joined(separator: kind.joinSeparator)
            }
            // 标点恢复:只作用于最终结果文本,不动中间分段/写文件逻辑。
            // SenseVoice/Parakeet/FireRedASR 的输出本身可能带部分标点——
            // 标点模型把已有标点当普通 token 处理,预测结果一般仍合理,
            // 所以不做额外预处理,开关开着就整段过一遍。
            // Qwen3-ASR 输出自带标点和 ITN,再过一遍标点模型只会更差,跳过。
            if punctuationEnabled, kind != .qwen3, let punct = await loadPunct() {
                step("标点恢复…")
                let tPunct = CFAbsoluteTimeGetCurrent()
                // 同步 MLX 推理,放后台线程避免卡住 UI。
                let boxed = await Task.detached { Box(punct.addPunctuation(finalText)) }.value
                finalText = boxed.value
                log.log(String(format: "punctuation done in %.2f s", CFAbsoluteTimeGetCurrent() - tPunct))
                // 标点版全文也追加进 transcript 文件(原文分段已在上方逐段
                // 写入),降级/关闭时不追加。
                appendTranscript("\n===== 标点版全文 =====\n" + finalText)
            }
            result = finalText
            stats = String(
                format: "音频 %.1f s | %d 段 | 推理 %.1f s | RTF %.3f",
                totalSecs, segmentCount, inferSecs, inferSecs / max(totalSecs, 0.001)
            )
            transcriptHandle?.write(Data("\n\n---\n\(kind.title) | beam \(beamSize) | \(stats)\n".utf8))
            log.log("transcript saved: \(transcriptURL.lastPathComponent)")
            step("完成")
            log.log(stats)
        } catch {
            log.log("ERROR: \(String(reflecting: error))")
            status = "失败:\(error.localizedDescription)"
        }
    }

    /// Decode one VAD segment off the main actor. Returns (trimmed text, seconds).
    private func decodeSegment(
        _ chunk: MLXArray, index: Int, model: any STTGenerationModel, beamSize: Int,
        crossKVQuantizeBits: Int? = nil
    ) async -> (String, Double) {
        log.log("segment \(index): \(chunk.shape[0]) samples, decode start")
        let t0 = CFAbsoluteTimeGetCurrent()
        let output = await Task.detached { () -> (STTOutput, Double, Double, Double) in
            let t1 = CFAbsoluteTimeGetCurrent()
            let start = CFAbsoluteTimeGetCurrent()
            let out: STTOutput
            if let fr = model as? FireRedASR2Model {
                out = fr.generate(audio: chunk, beamSize: beamSize, crossKVQuantizeBits: crossKVQuantizeBits)
            } else {
                out = model.generate(audio: chunk, generationParameters: STTGenerateParameters())
            }
            return (out, t1 - t0, CFAbsoluteTimeGetCurrent() - start, CFAbsoluteTimeGetCurrent())
        }.value
        let tReturn = CFAbsoluteTimeGetCurrent() - output.3
        log.log(String(
            format: "segment %d: decode done in %.2f s (sched %.2f + infer %.2f + return %.2f), %d chars",
            index, output.1 + output.2 + tReturn, output.1, output.2, tReturn, output.0.text.count
        ))
        return (output.0.text.trimmingCharacters(in: .whitespacesAndNewlines), output.2)
    }

    /// 惰性加载 CT-Transformer 标点模型。任何失败(repo 尚未发布、
    /// 无网络等)只记日志并返回 nil —— 转写结果保留原文,优雅降级。
    private func loadPunct() async -> CTTransformerPunctModel? {
        if let punctModel { return punctModel }
        step("下载/加载标点模型…")
        do {
            let model = try await Task.detached {
                Box(try await CTTransformerPunctModel.fromPretrained(
                    "Kn90688/mlx-punc-ct-transformer-int8"))
            }.value.value
            punctModel = model
            log.log("punctuation model loaded")
            return model
        } catch {
            log.log("punctuation model unavailable: \(String(reflecting: error)); keeping raw text")
            return nil
        }
    }

    private func loadVAD() async throws -> SileroVAD {
        if let vad { return vad }
        // Prefer the bundled copy (silero-vad is only ~2 MB) so transcription
        // never blocks on a network fetch; fall back to Hub download.
        // XcodeGen adds resources flat, so the files carry a unique prefix and
        // are re-materialized into a temp dir with the names SileroVAD expects.
        if let configURL = Bundle.main.url(forResource: "silero-vad-config", withExtension: "json"),
           let weightsURL = Bundle.main.url(forResource: "silero-vad-model", withExtension: "safetensors")
        {
            step("加载内置 VAD …")
            let dir = FileManager.default.temporaryDirectory
                .appendingPathComponent("silero-vad-bundled", isDirectory: true)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            for (src, name) in [(configURL, "config.json"), (weightsURL, "model.safetensors")] {
                let dst = dir.appendingPathComponent(name)
                if !FileManager.default.fileExists(atPath: dst.path) {
                    try FileManager.default.copyItem(at: src, to: dst)
                }
            }
            let vad = try SileroVAD.fromModelDirectory(dir)
            self.vad = vad
            log.log("VAD loaded (bundled)")
            return vad
        }
        step("下载/加载 VAD …")
        let vad = try await Task.detached {
            Box(try await SileroVAD.fromPretrained("mlx-community/silero-vad"))
        }.value.value
        self.vad = vad
        log.log("VAD loaded (hub)")
        return vad
    }
}

import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @StateObject private var recorder = AudioRecorder()
    @StateObject private var transcriber = Transcriber()
    @StateObject private var bench = EmbeddingBench()
    @ObservedObject private var logger = AppLogger.shared

    @State private var selectedModel: DemoModel = .qwen3
    @State private var beamSize = 3
    @State private var batchSize = 4
    // 真机/Mac 双端实测 compiled step 均为净损(where-scatter 全量复制
    // KV 的流量 > 省下的派发开销),默认关;MLX 支持图内原地 scatter 后复测
    @State private var useCompiledStep = false
    // cross-KV int8:decode 每步 cross-attn KV 读流量减半(带宽瓶颈项)。
    // 3h48 全量 A/B(Mac+真机):与 dense 相似度 0.9997+,无语义损失;
    // Mac 批量 RTF -16.4%,真机 dec -7.4%(热降频下限)。默认开;打开后
    // compiled step 自动失效(库内不支持组合)
    @State private var useQuantizedCrossKV = true
    @State private var audioURL: URL?
    @State private var showImporter = false
    @State private var textURL: URL?
    @State private var showTextImporter = false
    @State private var embBatchSize = 8
    @State private var embChunkTokens = 512
    @State private var embDim = 1024
    @State private var showPermissionAlert = false
    @State private var shareItem: URL?
    @State private var showShareSheet = false
    @State private var showLog = false

    var body: some View {
        NavigationStack {
            VStack(spacing: 16) {
                Picker("模型", selection: $selectedModel) {
                    ForEach(DemoModel.allCases) { model in
                        Text(model.title).tag(model)
                    }
                }
                .pickerStyle(.segmented)

                if selectedModel == .fireRed {
                    Stepper("Beam size: \(beamSize)", value: $beamSize, in: 1 ... 5)
                    // 1 = 逐段串行; >1 = 批量 decode(FireRed 专有,其余模型忽略)
                    Stepper("批量大小: \(batchSize)", value: $batchSize, in: 1 ... 16)
                    // 整步 decode 编译成一张图,省逐 kernel 派发;失败自动回退
                    Toggle("编译步进 (compiled step)", isOn: $useCompiledStep)
                    // cross-attn KV 量化 int8,省每步读带宽;有损,验证中
                    Toggle("cross-KV int8", isOn: $useQuantizedCrossKV)
                }

                // 整段转写完成后对最终结果过一遍标点模型;模型加载失败
                // 时自动降级为原文。Qwen3-ASR 输出自带标点,不需要。
                if selectedModel != .qwen3 {
                    Toggle("标点恢复", isOn: $transcriber.punctuationEnabled)
                }

                // MARK: Audio source
                HStack(spacing: 24) {
                    Button {
                        toggleRecording()
                    } label: {
                        Label(
                            recorder.isRecording ? "停止 \(formatTime(recorder.elapsed))" : "录音",
                            systemImage: recorder.isRecording ? "stop.circle.fill" : "mic.circle.fill"
                        )
                        .font(.title2)
                    }
                    .disabled(transcriber.isBusy)
                    .tint(recorder.isRecording ? .red : .accentColor)

                    Button {
                        showImporter = true
                    } label: {
                        Label("导入音视频", systemImage: "square.and.arrow.down")
                            .font(.title2)
                    }
                    .disabled(recorder.isRecording || transcriber.isBusy)
                }

                if let audioURL {
                    Text(audioURL.lastPathComponent)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)

                    Button {
                        startTranscription()
                    } label: {
                        Label("开始转写", systemImage: "waveform")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(transcriber.isBusy || recorder.isRecording)
                }

                // MARK: Status
                if transcriber.isBusy || !transcriber.status.isEmpty {
                    VStack(spacing: 4) {
                        if transcriber.isBusy {
                            ProgressView(value: transcriber.progress)
                        }
                        Text(transcriber.status)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }

                if !transcriber.stats.isEmpty {
                    Text(transcriber.stats)
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }

                // MARK: Result
                ScrollView {
                    // .textSelection on a large Text triggers full TextKit
                    // layout on every change — it got ~15x slower per segment
                    // over a 1 h run. Only enable selection when idle.
                    if transcriber.isBusy {
                        Text(transcriber.result.isEmpty ? "转写结果会显示在这里" : transcriber.result)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(8)
                            .foregroundStyle(transcriber.result.isEmpty ? .secondary : .primary)
                    } else {
                        Text(transcriber.result.isEmpty ? "转写结果会显示在这里" : transcriber.result)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(8)
                            .foregroundStyle(transcriber.result.isEmpty ? .secondary : .primary)
                            .textSelection(.enabled)
                    }
                }
                .background(Color(.secondarySystemBackground))
                .clipShape(RoundedRectangle(cornerRadius: 8))

                if !transcriber.result.isEmpty {
                    Button {
                        exportResult()
                    } label: {
                        Label("导出结果", systemImage: "square.and.arrow.up")
                    }
                    .font(.callout)
                }

                if transcriber.loadedModel != nil || bench.isLoaded {
                    Button("释放模型内存", role: .destructive) {
                        transcriber.unload()
                        bench.unload()
                        transcriber.status = "模型已卸载"
                    }
                    .font(.caption)
                }

                // MARK: Embedding benchmark
                // 导入外部文本,用 Qwen3-Embedding-0.6B-4bit 分块批量编码,
                // 性能数据(逐 batch 耗时/吞吐/内存)写日志文件,不刷 UI。
                DisclosureGroup("Embedding 测试") {
                    VStack(spacing: 8) {
                        HStack {
                            Button {
                                showTextImporter = true
                            } label: {
                                Label("导入文本", systemImage: "doc.text")
                            }
                            .disabled(bench.isBusy || transcriber.isBusy)
                            if let textURL {
                                Text(textURL.lastPathComponent)
                                    .foregroundStyle(.secondary)
                                    .lineLimit(1)
                            }
                        }
                        Stepper("batch: \(embBatchSize)", value: $embBatchSize, in: 1 ... 16)
                        Stepper("chunk tokens: \(embChunkTokens)", value: $embChunkTokens, in: 128 ... 1024, step: 128)
                        // MRL 截断维度:编码耗时相同,差异在向量体积和检索带宽
                        Picker("向量维度", selection: $embDim) {
                            Text("1024").tag(1024)
                            Text("512").tag(512)
                        }
                        .pickerStyle(.segmented)
                        if let textURL {
                            Button {
                                startEmbeddingBench(url: textURL)
                            } label: {
                                Label("开始测试", systemImage: "speedometer")
                                    .frame(maxWidth: .infinity)
                            }
                            .buttonStyle(.borderedProminent)
                            .disabled(bench.isBusy || transcriber.isBusy)
                        }
                        if bench.isBusy {
                            ProgressView(value: bench.progress)
                        }
                        if !bench.status.isEmpty {
                            Text(bench.status)
                                .foregroundStyle(.secondary)
                                .lineLimit(2)
                        }
                        if !bench.stats.isEmpty {
                            Text(bench.stats)
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                    }
                    .font(.caption)
                }
                .font(.callout)

                // MARK: Log (crash-safe, file-backed)
                DisclosureGroup("日志", isExpanded: $showLog) {
                    VStack(alignment: .leading, spacing: 4) {
                        ScrollViewReader { proxy in
                            ScrollView {
                                // Snapshot view — logger.text only updates on
                                // expand/refresh, never during a run.
                                Text(logger.text)
                                    .font(.system(size: 10, design: .monospaced))
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .id("logBottom")
                            }
                            .frame(maxHeight: 120)
                            .onAppear { proxy.scrollTo("logBottom") }
                        }
                        HStack {
                            Button {
                                logger.flush()
                            } label: {
                                Label("刷新", systemImage: "arrow.clockwise")
                            }
                            Button {
                                logger.flush()
                                shareItem = logger.fileURL
                                showShareSheet = true
                            } label: {
                                Label("导出日志", systemImage: "square.and.arrow.up")
                            }
                        }
                        .font(.caption)
                    }
                }
                .font(.caption)
                .onChange(of: showLog) { _, expanded in
                    if expanded { logger.flush() }
                }
            }
            .padding()
            .navigationTitle("MLX STT Demo")
            .fileImporter(
                isPresented: $showImporter,
                allowedContentTypes: [.audio, .movie],
                allowsMultipleSelection: false
            ) { result in
                handleImport(result)
            }
            .fileImporter(
                isPresented: $showTextImporter,
                allowedContentTypes: [.plainText, .utf8PlainText],
                allowsMultipleSelection: false
            ) { result in
                handleTextImport(result)
            }
            .sheet(isPresented: $showShareSheet) {
                if let shareItem {
                    ShareSheet(items: [shareItem])
                }
            }
            .alert("需要麦克风权限", isPresented: $showPermissionAlert) {
                Button("好", role: .cancel) {}
            } message: {
                Text("请在系统设置中允许访问麦克风后再录音。")
            }
        }
        // Keep the screen on while the app is open — long transcriptions
        // would otherwise be suspended when the device auto-locks. Setting it
        // in onAppear (not just App.init) guards against the system resetting
        // the idle timer before the UI is up.
        .onAppear {
            UIApplication.shared.isIdleTimerDisabled = true
        }
    }

    // MARK: - Actions

    private func toggleRecording() {
        if recorder.isRecording {
            if let url = recorder.stop() {
                audioURL = url
            }
        } else {
            Task {
                if await recorder.requestPermission() {
                    do {
                        try recorder.start()
                    } catch {
                        transcriber.status = "录音失败:\(error.localizedDescription)"
                    }
                } else {
                    showPermissionAlert = true
                }
            }
        }
    }

    private func startTranscription() {
        guard let audioURL else { return }
        AppLogger.shared.log("tap 开始转写: \(audioURL.lastPathComponent), model=\(selectedModel.rawValue)")
        Task {
            await transcriber.transcribe(
                url: audioURL, kind: selectedModel, beamSize: beamSize, batchSize: batchSize,
                useCompiledStep: useCompiledStep, useQuantizedCrossKV: useQuantizedCrossKV)
        }
    }

    private func handleImport(_ result: Result<[URL], Error>) {
        switch result {
        case .success(let urls):
            guard let src = urls.first else { return }
            AppLogger.shared.log("import start: \(src.lastPathComponent)")
            transcriber.status = "导入中…(视频会先提取音轨)"
            Task {
                do {
                    audioURL = try await MediaImport.importFile(src)
                    AppLogger.shared.log("import done: \(audioURL?.lastPathComponent ?? "?")")
                    transcriber.status = "已导入:\(src.lastPathComponent)"
                } catch {
                    AppLogger.shared.log("ERROR import: \(String(reflecting: error))")
                    transcriber.status = "导入失败:\(error.localizedDescription)"
                }
            }
        case .failure(let error):
            AppLogger.shared.log("ERROR picker: \(String(reflecting: error))")
            transcriber.status = "导入失败:\(error.localizedDescription)"
        }
    }

    private func handleTextImport(_ result: Result<[URL], Error>) {
        switch result {
        case .success(let urls):
            guard let src = urls.first else { return }
            AppLogger.shared.log("text import start: \(src.lastPathComponent)")
            let accessed = src.startAccessingSecurityScopedResource()
            defer { if accessed { src.stopAccessingSecurityScopedResource() } }
            let dst = FileManager.default.temporaryDirectory
                .appendingPathComponent("text_\(Int(Date().timeIntervalSince1970)).txt")
            do {
                try? FileManager.default.removeItem(at: dst)
                try FileManager.default.copyItem(at: src, to: dst)
                textURL = dst
                AppLogger.shared.log("text import done: \(src.lastPathComponent)")
            } catch {
                AppLogger.shared.log("ERROR text import: \(String(reflecting: error))")
                bench.status = "导入失败:\(error.localizedDescription)"
            }
        case .failure(let error):
            AppLogger.shared.log("ERROR text picker: \(String(reflecting: error))")
            bench.status = "导入失败:\(error.localizedDescription)"
        }
    }

    private func startEmbeddingBench(url: URL) {
        AppLogger.shared.log("tap embedding bench: \(url.lastPathComponent)")
        Task {
            await bench.run(url: url, batchSize: embBatchSize, chunkTokens: embChunkTokens, dim: embDim)
        }
    }

    private func exportResult() {
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyyMMdd_HHmmss"
        let stamp = formatter.string(from: Date())
        var content = transcriber.result
        if !transcriber.stats.isEmpty {
            content += "\n\n---\n\(selectedModel.title) | beam \(selectedModel == .fireRed ? beamSize : 0) | batch \((selectedModel == .fireRed || selectedModel == .qwen3) ? batchSize : 1) | qkv8 \(useQuantizedCrossKV) | \(transcriber.stats)\n"
        }
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("transcript_\(stamp).txt")
        do {
            try content.write(to: url, atomically: true, encoding: .utf8)
            shareItem = url
            showShareSheet = true
        } catch {
            transcriber.status = "导出失败:\(error.localizedDescription)"
        }
    }

    private func formatTime(_ t: TimeInterval) -> String {
        String(format: "%d:%02d", Int(t) / 60, Int(t) % 60)
    }
}

#Preview {
    ContentView()
}

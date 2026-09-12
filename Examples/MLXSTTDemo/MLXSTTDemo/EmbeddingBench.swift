import Accelerate
import Foundation
import HuggingFace
import MLX
import MLXEmbedders
import MLXLMCommon
import Tokenizers

/// Bridges swift-huggingface's HubClient to MLXLMCommon.Downloader.
/// Written out by hand (same shape as mlx-swift-lm's #hubDownloader macro)
/// so the demo doesn't need Xcode macro trust for MLXHuggingFaceMacros.
/// `HubClient()` reads the HF_ENDPOINT env var — set to hf-mirror.com at
/// app launch — so downloads go through the mirror.
private struct HubDownloader: MLXLMCommon.Downloader {
    let hub: HubClient

    func download(
        id: String,
        revision: String?,
        matching patterns: [String],
        useLatest: Bool,
        progressHandler: @Sendable @escaping (Progress) -> Void
    ) async throws -> URL {
        guard let repoID = Repo.ID(rawValue: id) else {
            throw NSError(domain: "EmbeddingBench", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "无效的模型仓库: \(id)",
            ])
        }
        return try await hub.downloadSnapshot(
            of: repoID,
            revision: revision ?? "main",
            matching: patterns,
            progressHandler: { @MainActor progress in
                progressHandler(progress)
            }
        )
    }
}

/// Loads a swift-transformers AutoTokenizer and adapts it to
/// MLXLMCommon.Tokenizer (same as the #huggingFaceTokenizerLoader macro).
private struct TransformersTokenizerLoader: MLXLMCommon.TokenizerLoader {
    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        TokenizerBridge(upstream: try await AutoTokenizer.from(modelFolder: directory))
    }
}

private struct TokenizerBridge: MLXLMCommon.Tokenizer {
    let upstream: any Tokenizers.Tokenizer

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        upstream.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        upstream.decode(tokens: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    func convertTokenToId(_ token: String) -> Int? {
        upstream.convertTokenToId(token)
    }

    func convertIdToToken(_ id: Int) -> String? {
        upstream.convertIdToToken(id)
    }

    var bosToken: String? { upstream.bosToken }
    var eosToken: String? { upstream.eosToken }
    var unknownToken: String? { upstream.unknownToken }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        do {
            return try upstream.applyChatTemplate(
                messages: messages, tools: tools, additionalContext: additionalContext)
        } catch Tokenizers.TokenizerError.missingChatTemplate {
            throw MLXLMCommon.TokenizerError.missingChatTemplate
        }
    }
}

/// On-device embedding encoding benchmark. Ports the validated configuration
/// from deep-dive-embedding/embedding-eval (RESULTS.md / OPTIMIZATION.md):
///
/// - Model: mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ (333 MB download,
///   ~320 MB resident), via MLXEmbedders (mlx-swift-lm).
/// - Chunking: sentence-boundary packing, `chunkTokens` budget, one-sentence
///   overlap, hard-cut fallback for over-long sentences.
/// - Encoding: length-sorted batches, right padding + attention mask, one
///   forward pass per batch. Vectors are L2-normalized, optionally
///   MRL-truncated to `dim` (1024/512) and kept flat for the search bench.
/// - Search: brute-force cosine over all chunks via cblas_sgemv, up to 100
///   sampled queries — measures the retrieval-side win of 512-dim vectors.
///
/// Every phase is logged to `AppLogger` (file-backed) for off-device analysis.
@MainActor
final class EmbeddingBench: ObservableObject {

    @Published var status = ""
    @Published var progress: Double = 0
    @Published var stats = ""
    @Published private(set) var isBusy = false
    @Published private(set) var isLoaded = false

    private var container: EmbedderModelContainer?

    private var log: AppLogger { AppLogger.shared }

    static let modelRepo = "mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ"
    /// Approximate download size for the progress estimate (Xet path reports
    /// no byte-level progress — same workaround as Transcriber).
    static let approxDownloadBytes: Int64 = 350_000_000

    // MARK: - Model management

    func ensureModel() async throws {
        if container != nil { return }

        step("检查模型缓存 \(Self.modelRepo) …")

        // Estimate download progress by polling the cache directory size.
        let cacheRoot = HubCache.default.cacheDirectory
        let sizeBefore = Self.directorySize(cacheRoot)
        let expected = Self.approxDownloadBytes
        let poller = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(500))
                guard let self, !Task.isCancelled else { return }
                let delta = Self.directorySize(cacheRoot) - sizeBefore
                guard delta > 0 else { continue }
                let ratio = min(Double(delta) / Double(expected), 0.99)
                self.progress = ratio
                self.status = String(
                    format: "下载模型 %lld / ~%lld MB",
                    delta / 1_000_000, expected / 1_000_000
                )
            }
        }
        defer { poller.cancel() }

        step("加载 embedding 模型 …")
        let loadStart = Date()
        let loaded = try await EmbedderModelFactory.shared.loadContainer(
            from: HubDownloader(hub: HubClient(cache: .default)),
            using: TransformersTokenizerLoader(),
            configuration: ModelConfiguration(id: Self.modelRepo)
        ) { _ in }
        poller.cancel()
        progress = 1
        log.log(String(format: "embedding model loaded in %.1fs, pooling: %@",
            Date().timeIntervalSince(loadStart),
            String(describing: await loaded.poolingStrategy)))
        container = loaded
        isLoaded = true
        logMemory("after embed model load")
    }

    func unload() {
        container = nil
        isLoaded = false
        Memory.clearCache()
    }

    // MARK: - Benchmark

    /// Full pipeline: load model → warm up → read text → chunk → batch encode
    /// → brute-force search micro-benchmark.
    /// Reports per-phase timings and throughput to AppLogger.
    ///
    /// `dim`: MRL truncation — keep the first `dim` components and renormalize
    /// (eval: 512 dims costs only ~0.4pp recall@10 vs 1024). Encoding cost is
    /// identical either way (the model always computes 1024); the win is in
    /// storage and search bandwidth, which the search bench below measures.
    func run(url: URL, batchSize: Int, chunkTokens: Int, dim: Int) async {
        guard !isBusy else { return }
        isBusy = true
        defer {
            isBusy = false
            log.flush()
        }
        stats = ""
        progress = 0
        log.log("embedding bench start: \(url.lastPathComponent), batch=\(batchSize), chunkTokens=\(chunkTokens), dim=\(dim)")

        do {
            try await ensureModel()
            guard let container else { return }

            // Warm up twice — one dummy pass does not fully absorb Metal
            // pipeline-state compilation (same lesson as FireRedASR2).
            step("预热模型…")
            let warmStart = Date()
            _ = await embedTokens([1], container: container)
            _ = await embedTokens([1], container: container)
            log.log(String(format: "warmup done in %.1fs", Date().timeIntervalSince(warmStart)))

            step("读取文本…")
            let text = try String(contentsOf: url, encoding: .utf8)
            log.log(String(format: "text: %d chars", text.count))

            step("分块中…")
            let chunkStart = Date()
            let overlap = max(chunkTokens / 16, 16)
            let chunks = await sentenceChunks(
                text, budget: chunkTokens, overlapBudget: overlap, container: container)
            let totalTokens = chunks.reduce(0) { $0 + $1.count }
            log.log(String(format: "chunked: %d chunks, %d tokens, %.1fs",
                chunks.count, totalTokens, Date().timeIntervalSince(chunkStart)))
            guard !chunks.isEmpty else {
                step("文本为空或全被过滤")
                return
            }

            step("编码中…")
            logMemory("before encode")
            // Sort by length so batches share padding (RESULTS.md: batch
            // encoding is 2x throughput and bit-identical to serial).
            let sorted = chunks.sorted { $0.count < $1.count }
            let encodeStart = Date()
            var encoded = 0
            var checksum: Double = 0
            var batchTimes: [Double] = []
            // Vectors are kept (flat, truncated to `dim`) for the search
            // micro-benchmark below: dim × 4 bytes per chunk — 40 MB per
            // 10k chunks at 1024 dims, 20 MB at 512.
            var vectors: [Float] = []
            vectors.reserveCapacity(chunks.count * dim)
            var cursor = 0
            while cursor < sorted.count {
                let end = min(cursor + batchSize, sorted.count)
                let batchStart = Date()
                let vecs = await embedBatch(Array(sorted[cursor ..< end]), container: container)
                let dt = Date().timeIntervalSince(batchStart)
                batchTimes.append(dt)
                for full in vecs {
                    // MRL truncation: keep the first `dim` components and
                    // renormalize (cheap — the heavy forward pass is
                    // dimension-independent).
                    let v = Self.truncateNormalize(full, dim: dim)
                    checksum += v.prefix(8).reduce(0) { $0 + Double($1) }
                    vectors.append(contentsOf: v)
                }
                encoded += vecs.count
                cursor = end
                progress = Double(encoded) / Double(chunks.count)
                status = String(format: "编码中 %d/%d 块", encoded, chunks.count)
                if batchTimes.count <= 3 || encoded % (batchSize * 20) < batchSize {
                    log.log(String(format: "  batch %d: %d chunks, %.0fms",
                        batchTimes.count, vecs.count, dt * 1000))
                }
            }
            let encodeSeconds = Date().timeIntervalSince(encodeStart)
            logMemory("after encode")
            log.log(String(format: "vectors: %d × %d dims, %.1f MB",
                chunks.count, dim, Double(vectors.count * 4) / 1_048_576))

            // Brute-force top-k search micro-benchmark: this is where the
            // 512-dim truncation pays off (half the memory bandwidth per
            // query). Sample up to 100 queries, stride-picked; the same query
            // set feeds the turbovec bench below so timings are comparable.
            let queryCount = min(100, chunks.count)
            let qStride = max(chunks.count / queryCount, 1)
            let queryRows = (0 ..< queryCount).map { $0 * qStride }
            let brute = searchBench(
                vectors: vectors, count: chunks.count, dim: dim, queryRows: queryRows)
            logMemory("after search")

            // turbovec TurboQuant 4-bit index: build (calibrate/add/prepare),
            // search the same queries, recall@10 vs the brute-force baseline.
            let turbo = turboVecBench(
                vectors: vectors, count: chunks.count, dim: dim,
                queryRows: queryRows, bruteTop10: brute.top10)

            let coldMs = (batchTimes.first ?? 0) * 1000
            let steady = batchTimes.count > 1 ? batchTimes.dropFirst() : []
            let steadyMs = steady.isEmpty ? 0 : steady.reduce(0, +) / Double(steady.count) * 1000
            var summary = String(
                format: "dim %d | %d chunks | %d tokens | %.1fs | %.1f chunks/s | %.0f tok/s | search %.2fms",
                dim, chunks.count, totalTokens, encodeSeconds,
                Double(chunks.count) / encodeSeconds,
                Double(totalTokens) / encodeSeconds, brute.avgMs)
            if let turbo {
                summary += String(format: " | turbo %.2fms R@10 %.3f", turbo.avgMs, turbo.recall)
            }
            stats = summary
            log.log("embedding bench done: \(summary)")
            log.log(String(format: "  cold batch %.0fms vs steady avg %.0fms, checksum %.4f",
                coldMs, steadyMs, checksum))
            step("完成:\(summary)")
        } catch {
            log.log("ERROR embedding bench: \(String(reflecting: error))")
            step("失败:\(error.localizedDescription)")
        }
    }

    // MARK: - Embedding primitives (ported from embedding-eval main.swift)

    private func tokenize(_ text: String, container: EmbedderModelContainer) async -> [Int] {
        await container.perform { context in
            context.tokenizer.encode(text: text, addSpecialTokens: true)
        }
    }

    private func embedTokens(_ tokens: [Int], container: EmbedderModelContainer) async -> [Float] {
        await container.perform { context in
            let input = MLXArray(tokens).expandedDimensions(axis: 0)
            let output = context.model(input, positionIds: nil, tokenTypeIds: nil, attentionMask: nil)
            let pooled = context.pooling(output, normalize: true)
            eval(pooled)
            return pooled.asArray(Float.self)
        }
    }

    /// Batched embedding: right-pad to the longest sequence in the batch and
    /// run one forward pass. Pooling uses the mask to find each row's last
    /// real token.
    private func embedBatch(_ batchTokens: [[Int]], container: EmbedderModelContainer) async
        -> [[Float]]
    {
        await container.perform { context in
            let batchSize = batchTokens.count
            let maxLen = batchTokens.map { $0.count }.max()!
            let padId = context.tokenizer.eosTokenId ?? 0
            var flat: [Int] = []
            var maskFlat: [Int] = []
            flat.reserveCapacity(batchSize * maxLen)
            maskFlat.reserveCapacity(batchSize * maxLen)
            for t in batchTokens {
                flat += t + Array(repeating: padId, count: maxLen - t.count)
                maskFlat += Array(repeating: 1, count: t.count)
                    + Array(repeating: 0, count: maxLen - t.count)
            }
            let input = MLXArray(flat, [batchSize, maxLen])
            let mask = MLXArray(maskFlat, [batchSize, maxLen])
            let output = context.model(input, positionIds: nil, tokenTypeIds: nil, attentionMask: mask)
            let pooled = context.pooling(output, mask: mask, normalize: true)
            eval(pooled)
            let flatVec = pooled.asArray(Float.self)
            let dim = flatVec.count / batchSize
            return (0 ..< batchSize).map { Array(flatVec[$0 * dim ..< ($0 + 1) * dim]) }
        }
    }

    // MARK: - Chunking (ported from embedding-eval main.swift)

    private func splitSentences(_ text: String) -> [String] {
        let delims: Set<Character> = ["。", "！", "？", "；", "\n", "!", "?", ";"]
        var sentences: [String] = []
        var current = ""
        for ch in text {
            current.append(ch)
            if delims.contains(ch) {
                sentences.append(current)
                current = ""
            }
        }
        if !current.isEmpty { sentences.append(current) }
        return sentences.filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
    }

    /// Boundary-aware chunking: pack whole sentences into blocks up to
    /// `budget` tokens, carrying the previous block's last sentence as
    /// overlap. Sentences longer than the budget fall back to hard splitting.
    private func sentenceChunks(
        _ text: String, budget: Int, overlapBudget: Int, container: EmbedderModelContainer
    ) async -> [[Int]] {
        let sentences = splitSentences(text)
        if sentences.isEmpty {
            let tokens = await tokenize(text, container: container)
            return tokens.isEmpty ? [] : [tokens]
        }
        var chunks: [[Int]] = []
        var current: [Int] = []
        var currentSentenceTokens: [[Int]] = []
        for sentence in sentences {
            let t = await tokenize(sentence, container: container)
            if t.isEmpty { continue }
            if t.count > budget {
                // single sentence exceeds budget: flush and hard-cut it
                if !current.isEmpty {
                    chunks.append(current)
                    current = []
                    currentSentenceTokens = []
                }
                var start = 0
                while start < t.count {
                    let end = min(start + budget, t.count)
                    chunks.append(Array(t[start ..< end]))
                    if end == t.count { break }
                    start = end - overlapBudget
                }
                continue
            }
            if !current.isEmpty && current.count + t.count > budget {
                chunks.append(current)
                if let last = currentSentenceTokens.last, last.count <= overlapBudget {
                    current = last
                    currentSentenceTokens = [last]
                } else {
                    current = []
                    currentSentenceTokens = []
                }
            }
            current += t
            currentSentenceTokens.append(t)
        }
        if !current.isEmpty { chunks.append(current) }
        return chunks
    }

    // MARK: - Helpers

    /// MRL truncation: keep the first `dim` components and L2-renormalize.
    /// Vectors shorter than `dim` (defensive — should not happen) pass through.
    private static func truncateNormalize(_ v: [Float], dim: Int) -> [Float] {
        guard v.count > dim else { return v }
        var out = Array(v.prefix(dim))
        var sumSq: Float = 0
        vDSP_svesq(out, 1, &sumSq, vDSP_Length(dim))
        let inv = 1 / sqrt(max(sumSq, Float.ulpOfOne))
        var scale = inv
        vDSP_vsmul(out, 1, &scale, &out, 1, vDSP_Length(dim))
        return out
    }

    /// Brute-force cosine search over the whole corpus with cblas_sgemv
    /// (vectors are already L2-normalized, so dot == cosine). Returns the
    /// average per-query latency in ms plus each query's top-10 row indices —
    /// the recall baseline for the turbovec bench. Logs avg/p50.
    private func searchBench(vectors: [Float], count: Int, dim: Int, queryRows: [Int])
        -> (avgMs: Double, top10: [[Int]])
    {
        guard count >= 10, !queryRows.isEmpty else {
            log.log("search bench skipped: only \(count) chunks")
            return (0, [])
        }
        var scores = [Float](repeating: 0, count: count)
        var times: [Double] = []
        var top10: [[Int]] = []
        vectors.withUnsafeBufferPointer { mat in
            guard let base = mat.baseAddress else { return }
            for row in queryRows {
                // Copy the query row so it can't alias the output buffer.
                var query = Array(mat[row * dim ..< (row + 1) * dim])
                let t0 = Date()
                scores.withUnsafeMutableBufferPointer { out in
                    cblas_sgemv(
                        CblasRowMajor, CblasNoTrans, Int32(count), Int32(dim),
                        1.0, base, Int32(dim), &query, 1, 0.0, out.baseAddress!, 1)
                }
                times.append(Date().timeIntervalSince(t0))
                // Top-10 extraction stays outside the timed region.
                top10.append(
                    scores.enumerated()
                        .sorted { $0.element > $1.element }
                        .prefix(10)
                        .map { $0.offset })
            }
        }
        // Consume scores so the compiler can't elide the gemv.
        let sink = scores.prefix(8).reduce(0) { $0 + Double($1) }
        let sorted = times.sorted()
        let avgMs = times.reduce(0, +) / Double(times.count) * 1000
        let p50Ms = sorted[sorted.count / 2] * 1000
        log.log(String(
            format: "search bench: %d queries × %d docs × %d dims, avg %.3fms, p50 %.3fms (sink %.3f)",
            queryRows.count, count, dim, avgMs, p50Ms, sink))
        return (avgMs, top10)
    }

    /// turbovec (TurboQuant 4-bit) build + search + recall against the
    /// brute-force top-10 baseline. Same sampled queries, issued one at a
    /// time (nq=1) to match real usage. Any failure is logged and skipped
    /// without affecting the embedding/brute results.
    @discardableResult
    private func turboVecBench(
        vectors: [Float], count: Int, dim: Int, queryRows: [Int], bruteTop10: [[Int]]
    ) -> (avgMs: Double, recall: Double)? {
        guard dim % 8 == 0 else {
            log.log("turbovec skipped: dim \(dim) not a multiple of 8")
            return nil
        }
        guard count >= 10, !queryRows.isEmpty, queryRows.count == bruteTop10.count else {
            return nil
        }
        logMemory("before turbovec")
        do {
            // Index lifecycle is scoped to turboVecRun so deinit (tv_index_free)
            // runs before the post-free memory sample.
            let result = try turboVecRun(
                vectors: vectors, count: count, dim: dim,
                queryRows: queryRows, bruteTop10: bruteTop10)
            logMemory("after turbovec (index freed)")
            return result
        } catch {
            log.log("ERROR turbovec: \(String(reflecting: error))")
            return nil
        }
    }

    private func turboVecRun(
        vectors: [Float], count: Int, dim: Int, queryRows: [Int], bruteTop10: [[Int]]
    ) throws -> (avgMs: Double, recall: Double) {
        guard let index = TurboVecIndex(dim: dim, bitWidth: 4) else {
            throw TurboVecIndex.TurboVecError.status(op: "new", code: 3)
        }
        var t0 = Date()
        // Calibrate on the full corpus — it is the most representative sample.
        try index.calibrate(vectors, rows: count)
        let calMs = Date().timeIntervalSince(t0) * 1000
        t0 = Date()
        try index.add(vectors, rows: count)
        let addMs = Date().timeIntervalSince(t0) * 1000
        t0 = Date()
        try index.prepare()
        let prepMs = Date().timeIntervalSince(t0) * 1000
        let indexBytes = try index.serializedSize()
        let fp32Bytes = vectors.count * 4
        log.log(String(
            format: "turbovec: calibrate %.0fms, add %.0fms, prepare %.0fms, index %.2fMB (fp32 %.1fMB, %.1fx), %d rows",
            calMs, addMs, prepMs,
            Double(indexBytes) / 1_048_576, Double(fp32Bytes) / 1_048_576,
            Double(fp32Bytes) / Double(max(indexBytes, 1)), index.count))
        logMemory("after turbovec build")

        var times: [Double] = []
        var recalls: [Double] = []
        for (qi, row) in queryRows.enumerated() {
            let query = Array(vectors[row * dim ..< (row + 1) * dim])
            let qs = Date()
            let res = try index.search(query: query, k: 10)
            times.append(Date().timeIntervalSince(qs))
            recalls.append(Double(Set(res.indices).intersection(bruteTop10[qi]).count) / 10)
        }
        let avgMs = times.reduce(0, +) / Double(times.count) * 1000
        let p50Ms = times.sorted()[times.count / 2] * 1000
        let recall = recalls.reduce(0, +) / Double(recalls.count)
        log.log(String(
            format: "turbovec search: %d queries, avg %.3fms, p50 %.3fms",
            times.count, avgMs, p50Ms))
        log.log(String(format: "turbovec recall@10 vs brute: %.4f", recall))
        return (avgMs, recall)
    }

    private func step(_ message: String) {
        status = message
        log.log(message)
    }

    private func logMemory(_ tag: String) {
        log.log("mem[\(tag)]: active=\(Memory.activeMemory / 1_048_576)MB "
            + "peak=\(Memory.peakMemory / 1_048_576)MB "
            + "cache=\(Memory.cacheMemory / 1_048_576)MB "
            + "phys=\(Self.physFootprintMB())MB")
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
}

import Foundation
import turbovec

/// Swift-friendly wrapper over the turbovec C ABI (turbovec.h): a TurboQuant
/// quantized vector index. Lifecycle: calibrate → add (batched) → prepare →
/// search. The handle is freed in deinit; every owned result buffer is
/// released inside the call that produced it.
///
/// bitWidth 4 = 4x compression vs fp32; dim must be a multiple of 8.
final class TurboVecIndex {

    enum TurboVecError: Error, LocalizedError {
        case status(op: String, code: Int)

        var errorDescription: String? {
            switch self {
            case .status(let op, let code):
                let names = [
                    0: "Ok", 1: "NullPointer", 2: "Panic", 3: "ConstructFailed",
                    4: "CalibrateFailed", 5: "AddFailed", 6: "SearchFailed",
                    7: "SerializeFailed", 8: "DeserializeFailed", 9: "BadArgument",
                ]
                return "turbovec \(op) failed: \(names[code] ?? "code \(code)")"
            }
        }
    }

    private let handle: OpaquePointer
    let dim: Int
    let bitWidth: Int

    /// Returns nil when tv_index_new rejects the arguments (dim % 8 != 0 or
    /// unsupported bit width).
    init?(dim: Int, bitWidth: Int = 4) {
        guard let h = tv_index_new(dim, bitWidth) else { return nil }
        handle = h
        self.dim = dim
        self.bitWidth = bitWidth
    }

    deinit {
        tv_index_free(handle)
    }

    var count: Int { tv_index_len(handle) }

    /// One-time calibration on a representative sample (rows × dim f32,
    /// row-major). The buffer is copied by the library.
    func calibrate(_ vectors: [Float], rows: Int) throws {
        try check(tv_index_calibrate(handle, vectors, rows), op: "calibrate")
    }

    func add(_ vectors: [Float], rows: Int) throws {
        try check(tv_index_add(handle, vectors, rows), op: "add")
    }

    func prepare() throws {
        try check(tv_index_prepare(handle), op: "prepare")
    }

    /// Serialized index size in bytes (also exercises the persistence path).
    func serializedSize() throws -> Int {
        var bytes = TvBytes()
        try check(tv_index_to_bytes(handle, &bytes), op: "to_bytes")
        defer { tv_bytes_free(&bytes) }
        return bytes.len
    }

    /// Single-query top-k — matches real usage (one query at a time).
    func search(query: [Float], k: Int) throws -> (scores: [Float], indices: [Int]) {
        precondition(query.count == dim)
        var result = TvSearchResult()
        try check(tv_index_search(handle, query, 1, k, &result), op: "search")
        defer { tv_search_result_free(&result) }
        let scores = Array(UnsafeBufferPointer(start: result.scores, count: k))
        let indices = Array(UnsafeBufferPointer(start: result.indices, count: k)).map(Int.init)
        return (scores, indices)
    }

    private func check(_ status: turbovec.TvStatus, op: String) throws {
        guard status.rawValue == 0 else {
            throw TurboVecError.status(op: op, code: Int(status.rawValue))
        }
    }
}

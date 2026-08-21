import AVFoundation
import SwiftUI
import UniformTypeIdentifiers

enum MediaImport {

    /// Imports an external media file for transcription. Audio files are
    /// copied as-is; video files get their audio track extracted to m4a.
    /// Returns a local temp file URL.
    static func importFile(_ src: URL) async throws -> URL {
        let accessed = src.startAccessingSecurityScopedResource()
        defer { if accessed { src.stopAccessingSecurityScopedResource() } }

        let stamp = Int(Date().timeIntervalSince1970)
        let tmp = FileManager.default.temporaryDirectory

        let asset = AVURLAsset(url: src)
        let videoTracks = try await asset.loadTracks(withMediaType: .video)
        if videoTracks.isEmpty {
            let dst = tmp.appendingPathComponent("import_\(stamp)_\(src.lastPathComponent)")
            try? FileManager.default.removeItem(at: dst)
            try FileManager.default.copyItem(at: src, to: dst)
            return dst
        }
        return try await extractAudio(from: asset, to: tmp.appendingPathComponent("import_\(stamp).m4a"))
    }

    /// Extracts the audio track of a video asset to an m4a file.
    private static func extractAudio(from asset: AVAsset, to dst: URL) async throws -> URL {
        guard let session = AVAssetExportSession(
            asset: asset, presetName: AVAssetExportPresetAppleM4A
        ) else {
            throw NSError(domain: "MediaImport", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "无法创建音频导出会话",
            ])
        }
        try? FileManager.default.removeItem(at: dst)
        session.outputURL = dst
        session.outputFileType = .m4a

        // AVAssetExportSession isn't Sendable; box it for the completion closure.
        final class Box: @unchecked Sendable { let session: AVAssetExportSession
            init(_ s: AVAssetExportSession) { session = s } }
        let box = Box(session)

        return try await withCheckedThrowingContinuation { continuation in
            box.session.exportAsynchronously {
                switch box.session.status {
                case .completed:
                    continuation.resume(returning: dst)
                default:
                    continuation.resume(throwing: box.session.error ?? NSError(
                        domain: "MediaImport", code: 2, userInfo: [
                            NSLocalizedDescriptionKey: "音频轨道提取失败",
                        ]
                    ))
                }
            }
        }
    }
}

/// System share sheet for exporting the transcript (save to Files, AirDrop, …).
struct ShareSheet: UIViewControllerRepresentable {
    let items: [Any]

    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }

    func updateUIViewController(_ uiViewController: UIActivityViewController, context: Context) {}
}

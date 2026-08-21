import Foundation
import SwiftUI

    /// File-backed logger. Every line is written to Documents/mlxsttdemo.log
    /// immediately, so the log survives a hard crash — relaunch the app and
    /// export the log to see how far the pipeline got.
    ///
    /// The on-screen text is NOT updated live: publishing a growing Text to
    /// SwiftUI during a long run showed up as progressively slower segments.
    /// The panel shows a snapshot — call `flush()` (expand the panel or tap
    /// 刷新) to pull the latest lines. The file always has every line.
@MainActor
final class AppLogger: ObservableObject {
    static let shared = AppLogger()

    @Published private(set) var text = ""

    /// The on-screen log is capped so the log view stays cheap to render on
    /// long sessions. The log *file* always has everything.
    private static let displayCap = 64 * 1024
    private static let displayKeep = 32 * 1024

    private var pending = ""

    let fileURL: URL
    private var handle: FileHandle?

    private static let formatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "HH:mm:ss.SSS"
        return f
    }()

    private init() {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        fileURL = docs.appendingPathComponent("mlxsttdemo.log")
        if !FileManager.default.fileExists(atPath: fileURL.path) {
            FileManager.default.createFile(atPath: fileURL.path, contents: nil)
        }
        // Load previous sessions' lines so the panel shows history across
        // crashes (a crash wipes the in-memory text but not the file).
        if let existing = try? String(contentsOf: fileURL, encoding: .utf8), !existing.isEmpty {
            text = existing.count > Self.displayCap ? String(existing.suffix(Self.displayKeep)) : existing
        }
        handle = try? FileHandle(forWritingTo: fileURL)
        handle?.seekToEndOfFile()
        log("=== session start | \(Self.deviceInfo()) ===")
        flush()
    }

    static func deviceInfo() -> String {
        let p = ProcessInfo.processInfo
        UIDevice.current.isBatteryMonitoringEnabled = true
        let battery = UIDevice.current.batteryLevel >= 0
            ? "\(Int(UIDevice.current.batteryLevel * 100))%" : "?"
        let thermal: String = switch p.thermalState {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "?"
        }
        return "\(UIDevice.current.model) iOS \(UIDevice.current.systemVersion), "
            + "mem \(p.physicalMemory / 1_073_741_824)GB, "
            + "battery \(battery), thermal \(thermal), LPM \(p.isLowPowerModeEnabled)"
    }

    func log(_ message: String) {
        let line = "\(Self.formatter.string(from: Date())) \(message)"
        if let data = (line + "\n").data(using: .utf8) {
            handle?.write(data)
        }
        pending += line + "\n"
    }

    /// Push buffered lines to the on-screen log. Not called automatically
    /// during a run — the panel pulls on expand/refresh, and `Transcriber`
    /// flushes once when a transcription finishes.
    func flush() {
        guard !pending.isEmpty else { return }
        text += pending
        pending = ""
        if text.count > Self.displayCap {
            text = "…(面板仅保留近期日志,完整日志见导出文件)…\n" + text.suffix(Self.displayKeep)
        }
    }
}

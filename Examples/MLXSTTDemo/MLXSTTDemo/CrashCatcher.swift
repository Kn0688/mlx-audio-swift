import Foundation

/// Writes hard crashes (fatalError / assertion / segfault — things Swift's
/// do/catch cannot see) into the log file, using only async-signal-safe
/// operations (open/write) inside the signal handler.
///
/// Note: SIGKILL (jetsam / memory pressure kill) cannot be caught — if the
/// log just ends mid-pipeline with no CRASH line, suspect memory.
enum CrashCatcher {
    static func install(logFile: URL) {
        crashLogFD = open(logFile.path, O_WRONLY | O_APPEND | O_CREAT, 0o644)

        for sig in [SIGABRT, SIGSEGV, SIGBUS, SIGILL, SIGTRAP, SIGFPE] {
            signal(sig, crashSignalHandler)
        }

        NSSetUncaughtExceptionHandler { exception in
            crashLogWrite("CRASH exception \(exception.name.rawValue): \(exception.reason ?? "")\n")
            for symbol in exception.callStackSymbols.prefix(30) {
                crashLogWrite("  \(symbol)\n")
            }
        }
    }
}

private var crashLogFD: Int32 = -1

/// Async-signal-safe-ish write: single write(2) syscall on a pre-opened fd.
private func crashLogWrite(_ s: String) {
    s.withCString { ptr in
        _ = write(crashLogFD, ptr, strlen(ptr))
    }
}

/// C-convention handler: must be a free function (no captured context).
private func crashSignalHandler(_ s: Int32) {
    crashLogWrite("CRASH signal \(s)\n")
    // Restore default handler and re-raise so the system still produces a
    // normal crash report.
    signal(s, SIG_DFL)
    raise(s)
}

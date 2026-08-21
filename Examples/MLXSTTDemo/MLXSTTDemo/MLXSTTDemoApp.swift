import MLX
import SwiftUI
import UIKit

@main
struct MLXSTTDemoApp: App {
    init() {
        // Download models via the hf-mirror.com mirror (HF_ENDPOINT is read
        // by swift-huggingface's HubClient when it is first created).
        setenv("HF_ENDPOINT", "https://hf-mirror.com", 1)
        // Install the crash catcher as early as possible so hard crashes
        // land in the log file.
        CrashCatcher.install(logFile: AppLogger.shared.fileURL)
        // Keep the screen on while the app is open — long transcriptions
        // would otherwise be suspended when the device auto-locks.
        UIApplication.shared.isIdleTimerDisabled = true
        // Cap MLX's GPU buffer cache. VAD segments vary in length, so every
        // segment allocates new buffer sizes and the cache grows ~14 MB per
        // segment without bound — after ~20 min of audio the footprint gets
        // the app jetsam-killed (observed on device). 512 MB is comfortably
        // above the steady-state working set of a ≤20 s segment (~150 MB
        // transient over the 787 MB active baseline): inference time stays
        // flat at this cap, so a larger cache only costs headroom.
        Memory.cacheLimit = 512 * 1024 * 1024
    }

    var body: some Scene {
        WindowGroup {
            ContentView()
        }
    }
}

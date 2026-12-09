import AppKit
import Foundation
import QuartzCore
import WebKit

/// Keep the numeric/original diagnostic CLI isolated from the libmpv process so
/// the application cannot accidentally load two copies of the MLX runtime.
func runDiagnosticHarnessIfRequested() {
    let arguments = Array(CommandLine.arguments.dropFirst())
    let diagnostic = Set(["--headless", "--capture-dir", "--capture-every", "--headroom", "--report", "--frames", "--exit-after-playback"])
    guard arguments.contains(where: diagnostic.contains) else { return }
    let executable = URL(fileURLWithPath: CommandLine.arguments[0]).standardized.deletingLastPathComponent().appendingPathComponent("HDRHarness")
    guard FileManager.default.isExecutableFile(atPath: executable.path) else {
        fputs("HDRHarness is unavailable. Run scripts/build-harness.sh or build the HDRHarness product.\n", stderr)
        exit(2)
    }
    let process = Process()
    process.executableURL = executable; process.arguments = arguments
    process.standardInput = FileHandle.standardInput; process.standardOutput = FileHandle.standardOutput; process.standardError = FileHandle.standardError
    do { try process.run(); process.waitUntilExit(); exit(process.terminationStatus) }
    catch { fputs("HDRHarness: \(error.localizedDescription)\n", stderr); exit(2) }
}

@MainActor
final class PlayerDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate, NSMenuItemValidation, WKScriptMessageHandler, WKNavigationDelegate {
    private var window: NSWindow!
    private var video: NSView!
    private var controls: WKWebView!
    private var player: MPVPlaybackController!
    private var floatingVideo: FloatingVideoController!
    private var headroomMonitor: DisplayHeadroomMonitor!
    private var keyMonitor: Any?
    private var terminating = false
    private var terminated = false
    private var latestState: [String: Any] = [:]
    private var pipelineInspector: Process?
    private var pendingOpenURL: URL?
    private var smoke: PlayerSmokeCheck?
    private var lifecycle: PlayerLifecycleDiagnostics?

    func applicationDidFinishLaunching(_ notification: Notification) {
        makeMenus()
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1060, height: 720),
            styleMask: [.titled, .closable, .miniaturizable, .resizable], backing: .buffered, defer: false)
        window.title = "HDR Player"
        window.minSize = NSSize(width: 680, height: 420)
        window.isReleasedWhenClosed = false
        window.delegate = self
        window.backgroundColor = .black
        window.collectionBehavior = [.fullScreenPrimary]
        if ProcessInfo.processInfo.environment["HDRPLAYER_UI_SMOKE_REPORT"] == nil { window.setFrameAutosaveName("HDRPlayer.mainWindow") }
        let content = NSView()
        let videoSlot = NSView()
        video = NSView()
        video.setAccessibilityElement(true)
        video.setAccessibilityLabel("Native HDR video")
        video.setAccessibilityRole(.image)
        let configuration = WKWebViewConfiguration()
        configuration.preferences.tabFocusesLinks = true
        configuration.userContentController.add(self, name: "player")
        controls = WKWebView(frame: .zero, configuration: configuration)
        controls.navigationDelegate = self
        controls.setAccessibilityLabel("Playback controls")
        for view in [videoSlot, controls!] {
            view.translatesAutoresizingMaskIntoConstraints = false
            content.addSubview(view)
        }
        NSLayoutConstraint.activate([
            videoSlot.topAnchor.constraint(equalTo: content.topAnchor), videoSlot.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            videoSlot.trailingAnchor.constraint(equalTo: content.trailingAnchor), videoSlot.bottomAnchor.constraint(equalTo: controls.topAnchor),
            controls.leadingAnchor.constraint(equalTo: content.leadingAnchor), controls.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            controls.bottomAnchor.constraint(equalTo: content.bottomAnchor), controls.heightAnchor.constraint(equalToConstant: 196)
        ])
        window.contentView = content
        let packaged = Bundle.main.resourceURL?.appendingPathComponent("MetalDLSSVideo_HDRPlayer.bundle")
        let resources = packaged.flatMap { Bundle(url: $0) } ?? Bundle.module
        if let html = resources.url(forResource: "index", withExtension: "html", subdirectory: "Controls") {
            controls.loadFileURL(html, allowingReadAccessTo: html.deletingLastPathComponent())
        }
        player = MPVPlaybackController(hostView: video)
        floatingVideo = FloatingVideoController(host: video, mainSlot: videoSlot, mainWindow: window,
            togglePlay: { [weak self] in self?.togglePlay() }, pause: { [weak self] in self?.player.command("pause", value: nil) },
            seek: { [weak self] delta in self?.seek(by: delta) })
        headroomMonitor = DisplayHeadroomMonitor(
            read: { [weak self] in Double(self?.video.window?.screen?.maximumExtendedDynamicRangeColorComponentValue ?? 1) },
            reconfigure: { [weak self] old, new in
                guard let self else { return }
                self.lifecycle?.record("display-headroom-changed", extra: old.map { ["old": $0, "new": new] } ?? ["first": new])
                if !self.latestState.isEmpty { self.publish(self.latestState) }
            })
        floatingVideo.onChange = { [weak self] placement in
            guard let self else { return }
            self.headroomMonitor.screenChanged()
            self.lifecycle?.record("video-placement", extra: ["placement": String(describing: placement),
                "videoWindowNumber": self.video.window?.windowNumber ?? 0, "mainWindowNumber": self.window.windowNumber])
        }
        player.onState = { [weak self] state in self?.publish(state) }
        player.onStopped = { [weak self] in
            guard let self, self.terminating else { return }
            let complete: @MainActor @Sendable () -> Void = { [weak self] in
                self?.terminated = true
                NSApp.terminate(nil)
            }
            if let lifecycle = self.lifecycle {
                lifecycle.record("native-worker-destroyed", extra: ["nativeChildViews": self.video.subviews.count])
                lifecycle.finish(extra: ["workerDestroyed": true, "nativeChildViews": self.video.subviews.count], completion: complete)
            } else { complete() }
        }
        lifecycle = PlayerLifecycleDiagnostics(path: ProcessInfo.processInfo.environment["HDRPLAYER_LIFECYCLE_LOG"]) { [weak self] in
            guard let self else { return [:] }
            var snapshot = self.player.lifecycleSnapshot()
            snapshot["display"] = self.latestState["display"]
            return snapshot
        }
        player.start()
        publish(player.state)
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            let consumed = MainActor.assumeIsolated { self?.handleKey(event) == nil }
            return consumed ? nil : event
        }
        NSWorkspace.shared.notificationCenter.addObserver(self, selector: #selector(willSleep), name: NSWorkspace.willSleepNotification, object: nil)
        NSWorkspace.shared.notificationCenter.addObserver(self, selector: #selector(didWake), name: NSWorkspace.didWakeNotification, object: nil)
        NotificationCenter.default.addObserver(self, selector: #selector(screenChanged), name: NSWindow.didChangeScreenNotification, object: nil)
        NotificationCenter.default.addObserver(self, selector: #selector(screenChanged), name: NSApplication.didChangeScreenParametersNotification, object: nil)
        headroomMonitor.screenChanged()
        let args = Array(CommandLine.arguments.dropFirst())
        if let url = pendingOpenURL { player.load(url); pendingOpenURL = nil }
        else if let path = args.first(where: { !$0.hasPrefix("--") }) { player.load(URL(fileURLWithPath: path)) }
        if let report = ProcessInfo.processInfo.environment["HDRPLAYER_UI_SMOKE_REPORT"] {
            smoke = PlayerSmokeCheck(webView: controls, window: window, video: video,
                reportURL: URL(fileURLWithPath: report), state: { [weak self] in self?.latestState ?? [:] })
            smoke?.start()
        }
    }

    private func makeMenus() {
        let menu = NSMenu()
        func submenu(_ title: String) -> NSMenu {
            let item = NSMenuItem(title: title, action: nil, keyEquivalent: "")
            let child = NSMenu(title: title); item.submenu = child; menu.addItem(item); return child
        }
        let app = submenu("HDR Player")
        let preferences = app.addItem(withTitle: "Settings…", action: #selector(openSettings), keyEquivalent: ",")
        preferences.target = self
        app.addItem(.separator())
        app.addItem(withTitle: "Quit HDR Player", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        let file = submenu("File")
        let open = file.addItem(withTitle: "Open Video…", action: #selector(openVideo), keyEquivalent: "o"); open.target = self
        let close = file.addItem(withTitle: "Close Window", action: #selector(closeWindow), keyEquivalent: "w"); close.target = self
        let playback = submenu("Playback")
        for (title, action, key) in [("Play/Pause", #selector(togglePlay), "p"), ("Previous Frame", #selector(previousFrame), "["),
                                     ("Next Frame", #selector(nextFrame), "]"), ("Mute", #selector(toggleMute), "m")] {
            let item = playback.addItem(withTitle: title, action: action, keyEquivalent: key); item.target = self
        }
        let view = submenu("View")
        let fullscreen = view.addItem(withTitle: "Toggle Full Screen", action: #selector(toggleFullscreen), keyEquivalent: "f")
        fullscreen.target = self; fullscreen.keyEquivalentModifierMask = [.command, .control]
        view.addItem(withTitle: "Float Video", action: #selector(toggleFloatingVideo), keyEquivalent: "").target = self
        let inspector = view.addItem(withTitle: "Pipeline Inspector", action: #selector(togglePipelineInspector),
                                     keyEquivalent: String(UnicodeScalar(NSF7FunctionKey)!))
        inspector.keyEquivalentModifierMask = []; inspector.target = self
        NSApp.mainMenu = menu
    }
    @objc private func openVideo() {
        floatingVideo.perform(.returnToMain)
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.movie, .video, .audio]
        panel.allowsMultipleSelection = false
        panel.beginSheetModal(for: window) { [weak self] response in
            if response == .OK, let url = panel.url { self?.player.load(url) }
        }
    }
    @objc private func closeWindow() { (video.window?.isKeyWindow == true ? video.window : window)?.performClose(nil) }
    @objc private func openSettings() {
        floatingVideo.perform(.returnToMain)
        controls.evaluateJavaScript("document.getElementById('settings').showModal()")
    }
    @objc private func togglePlay() { player.command("togglePause", value: nil) }

    /// F7: opens the bundled HDRHarness on the current file and time, paused, with
    /// its stage inspector showing. A separate process keeps the inspector's MLX
    /// runtime apart from the one mpv's frame engine loads. F7 again closes it.
    @objc private func togglePipelineInspector() {
        if let running = pipelineInspector, running.isRunning { running.terminate(); pipelineInspector = nil; return }
        guard let source = latestState["source"] as? String, !source.isEmpty,
              let harness = Bundle.main.executableURL?.deletingLastPathComponent().appendingPathComponent("HDRHarness"),
              FileManager.default.isExecutableFile(atPath: harness.path) else { NSSound.beep(); return }
        func firstExisting(_ environment: String, _ bundled: String, _ project: String) -> String? {
            [ProcessInfo.processInfo.environment[environment],
             Bundle.main.resourceURL?.appendingPathComponent(bundled).path,
             MPVLibrary.projectRoot()?.appendingPathComponent(project).path]
                .compactMap { $0 }.first { FileManager.default.fileExists(atPath: $0) }
        }
        var arguments = [source, "--start", String(latestState["position"] as? Double ?? 0), "--inspector"]
        if let vsr = firstExisting("MLXDLSS_VSR_WEIGHTS", "Models/vsr.safetensors", "models/vsr.safetensors") {
            arguments += ["--vsr", vsr]
        }
        if let model = firstExisting("MLXDLSS_NEURAL_RENDERING_PACKAGE", "Models/NeuralRendering.dlssmodel",
                                     "models/neural-rendering/NeuralRendering.dlssmodel") {
            arguments += ["--model", model]
        }
        guard arguments.contains("--vsr") || arguments.contains("--model") else { NSSound.beep(); return }
        if latestState["paused"] as? Bool == false { togglePlay() }
        let process = Process()
        process.executableURL = harness
        process.arguments = arguments
        process.terminationHandler = { [weak self] _ in
            DispatchQueue.main.async { MainActor.assumeIsolated { self?.pipelineInspector = nil } }
        }
        do { try process.run(); pipelineInspector = process } catch { NSSound.beep() }
    }
    @objc private func nextFrame() { player.command("frameStep", value: 1) }
    @objc private func previousFrame() { player.command("frameStep", value: -1) }
    @objc private func toggleMute() { player.command("mute", value: !(latestState["muted"] as? Bool ?? false)) }
    @objc private func toggleFullscreen() {
        floatingVideo.perform(.returnToMain)
        window.toggleFullScreen(nil)
    }
    @objc private func toggleFloatingVideo() { floatingVideo.perform(floatingVideo.placement == .main ? .float : .returnToMain) }
    func validateMenuItem(_ menuItem: NSMenuItem) -> Bool {
        guard menuItem.action == #selector(toggleFloatingVideo) else { return true }
        menuItem.state = floatingVideo.placement == .main ? .off : .on
        switch floatingVideo.placement {
        case .main: return !window.styleMask.contains(.fullScreen)
        case .floating: return true
        case .quitting: return false
        }
    }
    private func seek(by delta: Double) {
        player.command("seek", value: max(0, (latestState["position"] as? Double ?? 0) + delta))
    }
    @objc private func screenChanged(_ notification: Notification) {
        if let changed = notification.object as? NSWindow, changed !== video.window { return }
        headroomMonitor.screenChanged()
    }
    @objc private func willSleep() {
        lifecycle?.record("will-sleep.before-pause")
        player.sleep()
        lifecycle?.record("will-sleep.pause-enqueued")
    }
    @objc private func didWake() {
        lifecycle?.record("did-wake.before-restore")
        player.wake()
        lifecycle?.record("did-wake.restore-enqueued")
    }
    private func handleKey(_ event: NSEvent) -> NSEvent? {
        guard event.window === window || event.window === video.window, !event.modifierFlags.contains(.command),
              !event.modifierFlags.contains(.control), !event.modifierFlags.contains(.option) else { return event }
        if let responder = event.window?.firstResponder as? NSView, responder.isDescendant(of: controls) { return event }
        // A focused panel button has no cancel action, so Escape must still leave the panel.
        if event.keyCode == 53, case .floating = floatingVideo.placement { floatingVideo.perform(.returnToMain); return nil }
        if event.window?.firstResponder is NSControl { return event }
        switch event.keyCode {
        case 98: togglePipelineInspector()  // F7
        case 49: togglePlay()
        case 123, 124:
            let delta: Double = event.modifierFlags.contains(.shift) ? 60 : 5
            seek(by: event.keyCode == 123 ? -delta : delta)
        case 53:
            if window.styleMask.contains(.fullScreen) { toggleFullscreen() } else { return event }
        default:
            switch event.charactersIgnoringModifiers?.lowercased() {
            case "f": toggleFullscreen()
            case "m": toggleMute()
            case ",": previousFrame()
            case ".": nextFrame()
            default: return event
            }
        }
        return nil
    }
    private func publish(_ state: [String: Any]) {
        window.title = (state["title"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? "HDR Player"
        floatingVideo.update(title: window.title, paused: state["paused"] as? Bool ?? true)
        var displayed = state
        if let layer = video.subviews.first?.layer as? CAMetalLayer {
            displayed["display"] = ["edr": layer.wantsExtendedDynamicRangeContent,
                "headroom": video.window?.screen?.maximumExtendedDynamicRangeColorComponentValue ?? 1,
                "screen": video.window?.screen?.localizedName ?? "Unknown",
                "colorSpace": layer.colorspace?.name as String? ?? "Unknown"]
        }
        latestState = displayed
        lifecycle?.recordState()
        guard let data = try? JSONSerialization.data(withJSONObject: displayed, options: [.sortedKeys]),
              let json = String(data: data, encoding: .utf8) else { return }
        controls.evaluateJavaScript("window.dispatchEvent(new CustomEvent('player-state',{detail:\(json)}))")
    }
    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        guard message.frameInfo.isMainFrame, message.frameInfo.request.url?.isFileURL == true,
              let body = message.body as? [String: Any], let command = body["command"] as? String else { return }
        switch command {
        case "open": openVideo()
        case "fullscreen":
            let wanted = body["value"] as? Bool ?? !window.styleMask.contains(.fullScreen)
            if wanted != window.styleMask.contains(.fullScreen) { toggleFullscreen() }
        default: player.command(command, value: body["value"])
        }
    }
    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) { publish(player.state) }
    func webView(_ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction,
                 decisionHandler: @escaping @MainActor @Sendable (WKNavigationActionPolicy) -> Void) {
        decisionHandler(navigationAction.request.url?.isFileURL == true ? .allow : .cancel)
    }
    func windowWillEnterFullScreen(_ notification: Notification) { floatingVideo.perform(.returnToMain) }
    func windowDidEnterFullScreen(_ notification: Notification) { player.fullscreenChanged(true); lifecycle?.record("window-fullscreen-enter") }
    func windowDidExitFullScreen(_ notification: Notification) { player.fullscreenChanged(false); lifecycle?.record("window-fullscreen-exit") }
    func windowDidResize(_ notification: Notification) { lifecycle?.record("window-resized") }
    func windowDidChangeScreen(_ notification: Notification) { lifecycle?.record("window-screen-changed") }
    func windowDidBecomeKey(_ notification: Notification) { lifecycle?.record("window-focused") }
    func windowDidResignKey(_ notification: Notification) { lifecycle?.record("window-unfocused") }
    func application(_ application: NSApplication, open urls: [URL]) {
        guard let url = urls.first else { return }
        if let player { player.load(url) } else { pendingOpenURL = url }
    }
    func windowShouldClose(_ sender: NSWindow) -> Bool { floatingVideo.perform(.closeMain) == .quitting }
    func windowWillClose(_ notification: Notification) {
        guard !terminating else { return }
        lifecycle?.record("main-window-closed")
        NSApp.terminate(nil)
    }
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        if terminated { return .terminateNow }
        if terminating { return .terminateCancel }
        terminating = true
        lifecycle?.record("termination-requested", extra: ["nativeChildViews": video?.subviews.count ?? 0])
        floatingVideo?.perform(.quit)
        if let keyMonitor { NSEvent.removeMonitor(keyMonitor) }
        NSWorkspace.shared.notificationCenter.removeObserver(self)
        controls?.configuration.userContentController.removeScriptMessageHandler(forName: "player")
        player.stop()
        // mpv's VO teardown synchronously detaches its NSView on the main
        // queue. Keep the ordinary AppKit loop running until that completes;
        // terminateLater's nested termination loop does not service that work.
        return .terminateCancel
    }
}

runDiagnosticHarnessIfRequested()
let app = NSApplication.shared
let delegate = PlayerDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()

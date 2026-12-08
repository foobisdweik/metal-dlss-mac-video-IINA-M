import CoreMedia
import CoreVideo
import DLSSMedia
import DLSSMLX
import Foundation
import FrameEngine
import Metal

struct HDRHarnessOptions: Sendable {
    var mediaURL: URL?
    var captureDirectory: URL?
    var reportURL: URL?
    var frameLimit: Int?
    var headless = false
    var exitAfterPlayback = false
    var captureEvery = 30
    var headroom: Double = 4
    /// Neural rendering package (`.dlssmodel`). Enhancement runs only when set.
    var modelURL: URL?
    /// RTX VSR weights (`vsr.safetensors`). Every frame is upscaled 2× when set.
    var superResolutionURL: URL?
    var strength: Float = 1
    var processingSize: (width: Int, height: Int)?
    var processes: Bool { modelURL != nil || superResolutionURL != nil }
    /// Source time to inspect. Decoding starts slightly earlier so neural
    /// enhancement has temporal history, and playback pauses once it is reached.
    var startSeconds: Double?
    /// Open the inspector at launch, as HDR Player's F7 does.
    var openInspector = false

    init(arguments: [String]) throws {
        var i = 0
        while i < arguments.count {
            let argument = arguments[i]
            func value() throws -> String {
                i += 1
                guard i < arguments.count else { throw MLXMediaError("Missing value for \(argument)") }
                return arguments[i]
            }
            switch argument {
            case "--capture-dir": captureDirectory = URL(fileURLWithPath: try value(), isDirectory: true)
            case "--report": reportURL = URL(fileURLWithPath: try value())
            case "--frames":
                guard let count = Int(try value()), count > 0 else { throw MLXMediaError("--frames must be positive") }
                frameLimit = count
            case "--capture-every":
                guard let count = Int(try value()), count > 0 else { throw MLXMediaError("--capture-every must be positive") }
                captureEvery = count
            case "--headroom":
                guard let level = Double(try value()), level.isFinite, level >= 1 else { throw MLXMediaError("--headroom must be at least 1") }
                headroom = level
            case "--model": modelURL = URL(fileURLWithPath: try value(), isDirectory: true)
            case "--vsr": superResolutionURL = URL(fileURLWithPath: try value())
            case "--strength":
                guard let level = Float(try value()), level.isFinite, (0...1).contains(level) else { throw MLXMediaError("--strength must be 0–1") }
                strength = level
            case "--processing":
                let parts = try value().split(separator: "x").compactMap { Int($0) }
                guard parts.count == 2, parts.allSatisfy({ (1...16384).contains($0) }) else { throw MLXMediaError("--processing must be WIDTHxHEIGHT") }
                processingSize = (parts[0], parts[1])
            case "--start":
                guard let seconds = Double(try value()), seconds.isFinite, seconds >= 0 else { throw MLXMediaError("--start must be seconds ≥ 0") }
                startSeconds = seconds
            case "--inspector": openInspector = true
            case "--headless": headless = true
            case "--exit-after-playback": exitAfterPlayback = true
            default:
                guard !argument.hasPrefix("-"), mediaURL == nil else { throw MLXMediaError("Unknown argument: \(argument)") }
                mediaURL = URL(fileURLWithPath: argument)
            }
            i += 1
        }
        if headless { exitAfterPlayback = true }
        if headless && mediaURL == nil { throw MLXMediaError("--headless requires a media path") }
    }
}

struct HDRHarnessReport: Codable, Sendable {
    let source: String
    let mode: String
    let decodedFrames: Int
    let completedFrames: Int
    let sourceDimensions: [Int]
    let presentationDimensions: [Int]
    let firstPTSSeconds: Double?
    let lastPTSSeconds: Double?
    let completedGPUSeconds: Double
    let elapsedSeconds: Double
    let captures: [String]
    let display: HDRDisplayConfiguration
    let machine: String
    let os: String
    let evidence: String
    let audio: String
}

/// Diagnostic video-only playback: one decoded frame and one presentation submission at a time.
@MainActor
final class NativeHDRPlayback {
    private var task: Task<Void, Never>?
    private var generation: UInt64 = 0
    private var paused = false
    var onStatus: ((String) -> Void)?
    var onFinish: ((Result<HDRHarnessReport, any Error>) -> Void)?
    /// Set while the inspector is visible. Each processed frame then also packs
    /// every stage image, which costs extra GPU work and memory per frame.
    var onInspectorFrame: ((HDRInspectorFrame) -> Void)? {
        didSet { if onInspectorFrame != nil { refreshInspector() } }
    }
    /// The last processed frame and its presented buffer, kept so the inspector
    /// can open on the current picture while paused or after playback ends.
    private var latest: (result: NativeHDRProcessedFrame, packed: MLXPixelBuffer)?
    private var inspectorPacking = false
    private var writers: [String: MLXPixelBufferWriter] = [:]
    private let surface: HDRMetalView
    private let options: HDRHarnessOptions
    private var textureCache: CVMetalTextureCache

    init(surface: HDRMetalView, options: HDRHarnessOptions) throws {
        self.surface = surface; self.options = options
        var cache: CVMetalTextureCache?
        let status = CVMetalTextureCacheCreate(nil, nil, surface.renderer.device, nil, &cache)
        guard status == kCVReturnSuccess, let cache else { throw MLXMediaError("Cannot create display texture cache: \(status)") }
        textureCache = cache
    }

    func load(_ url: URL) {
        task?.cancel(); generation &+= 1; paused = false; surface.clear(); latest = nil
        let currentGeneration = generation
        task = Task { [weak self] in
            guard let self else { return }
            do {
                let result = try await run(url: url, generation: currentGeneration)
                guard !Task.isCancelled else { return }
                onFinish?(.success(result))
            } catch {
                guard !Task.isCancelled else { return }
                onFinish?(.failure(error))
            }
        }
    }

    private var modeTitle: String {
        switch (options.modelURL != nil, options.superResolutionURL != nil) {
        case (true, true): "enhanced + VSR 2×"
        case (true, false): "enhanced"
        case (false, true): "VSR 2×"
        case (false, false): "original HDR"
        }
    }

    func play() { paused = false; onStatus?("Playing · \(modeTitle) · video harness") }
    func pause() { paused = true; onStatus?("Paused · \(modeTitle)") }

    private func run(url: URL, generation: UInt64) async throws -> HDRHarnessReport {
        onStatus?("Importing HDR original…")
        let lead = options.modelURL == nil ? 0 : 0.2
        let timeRange = options.startSeconds.map {
            CMTimeRange(start: CMTime(seconds: max(0, $0 - lead), preferredTimescale: 90_000), duration: .positiveInfinity)
        }
        let reader = try await NativeHDRVideoReader(url: url, sourceID: url.standardizedFileURL.path,
                                                    generation: generation, timeRange: timeRange)
        var processor: NativeHDRProcessor?
        var pausedAtStart = options.startSeconds == nil
        var decoded = 0, completed = 0, gpuSeconds: Double = 0
        var firstPTS: Double?, lastPTS: Double?, epoch: Double?
        var sourceDimensions = [Int](), presentationDimensions = [Int](), captures = [String]()
        let started = ProcessInfo.processInfo.systemUptime
        while let imported = try await reader.next() {
            try Task.checkCancellation()
            let metadata = imported.metadata
            if options.processes, processor == nil {
                processor = try NativeHDRProcessor(configuration: .init(
                    modelURL: options.modelURL,
                    processingWidth: (options.processingSize ?? Self.processingSize(imported.original)).width,
                    processingHeight: (options.processingSize ?? Self.processingSize(imported.original)).height,
                    strength: options.modelURL == nil ? 0 : options.strength,
                    superResolutionWeights: options.superResolutionURL))
            }
            let processed = try await processor?.process(imported)
            let presented = processed?.output ?? imported.original
            let packed = try await pack(presented)
            try Task.checkCancellation()
            let frame = try surfaceFrame(imported, packed: packed)
            if let processed {
                latest = (processed, packed)
                if onInspectorFrame != nil, !inspectorPacking {
                    onInspectorFrame?(try await inspectorFrame(processed, packedOutput: packed))
                }
            }
            if !pausedAtStart, let start = options.startSeconds, metadata.time.seconds + metadata.duration.seconds / 2 >= start {
                pausedAtStart = true
                pause()
            }
            sourceDimensions = [imported.original.width, imported.original.height]
            decoded += 1
            let pts = metadata.time.seconds
            if firstPTS == nil { firstPTS = pts }
            if epoch == nil { epoch = ProcessInfo.processInfo.systemUptime - pts }
            // Late frames are never dropped, so every captured original keeps its exact source PTS.
            if !options.headless {
                while true {
                    if paused {
                        let pauseStart = ProcessInfo.processInfo.systemUptime
                        try await Task.sleep(for: .milliseconds(20))
                        epoch! += ProcessInfo.processInfo.systemUptime - pauseStart
                    } else if ProcessInfo.processInfo.systemUptime < epoch! + pts {
                        try await Task.sleep(for: .milliseconds(2))
                    } else { break }
                }
            }
            let capture = options.captureDirectory != nil && (decoded - 1) % options.captureEvery == 0
            let result: HDRPresentationCompletion
            if options.headless {
                let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float,
                    width: frame.texture.width, height: frame.texture.height, mipmapped: false)
                descriptor.usage = [.renderTarget, .shaderRead]; descriptor.storageMode = .private
                guard let target = surface.renderer.device.makeTexture(descriptor: descriptor) else { throw MLXMediaError("Cannot allocate offscreen target") }
                let display = HDRDisplayConfiguration(currentHeadroom: options.headroom, potentialHeadroom: options.headroom)
                result = try await withCheckedThrowingContinuation { continuation in
                    do {
                        try surface.renderer.render(frame, to: target, display: display,
                            captureDirectory: capture ? options.captureDirectory : nil) { result in
                            if let error = result.error { continuation.resume(throwing: MLXMediaError(error)) }
                            else { continuation.resume(returning: result) }
                        }
                    } catch { continuation.resume(throwing: error) }
                }
                presentationDimensions = [target.width, target.height]
            } else {
                result = try await surface.presentAndWait(frame, capture: capture)
                let scale = surface.window?.backingScaleFactor ?? 1
                presentationDimensions = [Int(surface.bounds.width * scale), Int(surface.bounds.height * scale)]
            }
            completed += 1; gpuSeconds += result.gpuSeconds; lastPTS = pts
            if let captureURL = result.captureURL { captures.append(captureURL.path) }
            let size = "\(presented.width)×\(presented.height)"
            let processing = processed.map { String(format: " · %.0f ms", Self.stageSeconds($0).reduce(0) { $0 + $1.1 } * 1000) } ?? ""
            onStatus?(String(format: "%@ %@ · %.3f s · frame %d%@ · %.1f× EDR · video harness", modeTitle, size, pts, completed,
                             processing, options.headless ? options.headroom : surface.displayConfiguration.currentHeadroom))
            if let limit = options.frameLimit, completed >= limit { await reader.cancel(); break }
        }
        let report = HDRHarnessReport(source: url.path, mode: options.processes ? modeTitle : "retained original bypass", decodedFrames: decoded,
            completedFrames: completed, sourceDimensions: sourceDimensions, presentationDimensions: presentationDimensions,
            firstPTSSeconds: firstPTS, lastPTSSeconds: lastPTS, completedGPUSeconds: gpuSeconds,
            elapsedSeconds: ProcessInfo.processInfo.systemUptime - started, captures: captures,
            display: options.headless ? HDRDisplayConfiguration(currentHeadroom: options.headroom, potentialHeadroom: options.headroom) : surface.displayConfiguration,
            machine: surface.renderer.device.name, os: ProcessInfo.processInfo.operatingSystemVersionString,
            evidence: options.headless ? "offscreen completed GPU captures; no physical display validation" :
                "native drawable submission and completed GPU work; physical colour accuracy requires observed/calibrated display validation",
            audio: "video-only development harness; selected-core synchronization is separate")
        if let reportURL = options.reportURL {
            try FileManager.default.createDirectory(at: reportURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try encoder.encode(report).write(to: reportURL, options: .atomic)
        }
        return report
    }

    private func texture(_ packed: MLXPixelBuffer) throws -> (CVMetalTexture, any MTLTexture) {
        var view: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(nil, textureCache, packed.buffer, nil,
            .rgba16Float, packed.width, packed.height, 0, &view)
        guard status == kCVReturnSuccess, let view, let texture = CVMetalTextureGetTexture(view) else {
            throw MLXMediaError("Cannot bind packed HDR texture: \(status)")
        }
        return (view, texture)
    }

    /// Neural processing size when none is given: the source, scaled down to the
    /// 512×288 pixel budget the shared engine admits, keeping its aspect ratio.
    private static func processingSize(_ source: MLXVideoFrame) -> (width: Int, height: Int) {
        let budget = 512.0 * 288.0, pixels = Double(source.width * source.height)
        guard pixels > budget else { return (source.width, source.height) }
        let scale = (budget / pixels).squareRoot()
        return (max(1, Int(Double(source.width) * scale)), max(1, Int(Double(source.height) * scale)))
    }

    private func pack(_ image: MLXVideoFrame) async throws -> MLXPixelBuffer {
        let key = "\(image.width)x\(image.height)"
        if writers[key] == nil { writers[key] = try MLXPixelBufferWriter(width: image.width, height: image.height, halfOutput: true) }
        return try await writers[key]!.write(image)
    }

    /// Shows the latest processed frame without processing or resuming playback.
    private func refreshInspector() {
        guard let latest, !inspectorPacking else { return }
        Task { [weak self] in
            guard let self, let frame = try? await inspectorFrame(latest.result, packedOutput: latest.packed) else { return }
            onInspectorFrame?(frame)
        }
    }

    private static func stageSeconds(_ result: NativeHDRProcessedFrame) -> [(String, Double)] {
        let t = result.timings
        return [("proxy", t.proxySeconds), ("motion", t.motionSeconds), ("inference", t.inferenceSeconds),
                ("reconstruction", t.reconstructionSeconds), ("VSR", t.superResolutionSeconds)].filter { $0.1 > 0 }
    }

    /// Packs every stage of one processed frame for the inspector. The probe
    /// reads CPU copies taken here, so pointing at a pixel never touches the GPU.
    private func inspectorFrame(_ result: NativeHDRProcessedFrame, packedOutput: MLXPixelBuffer) async throws -> HDRInspectorFrame {
        inspectorPacking = true
        defer { inspectorPacking = false }
        var images: [HDRInspectorStage: MLXVideoFrame] = [.original: result.original, .proxy: result.proxy]
        if result.usedModel { images[.enhanced] = result.enhanced; images[.identity] = result.identity }
        if let upscaled = result.upscaled { images[.upscaled] = upscaled }
        var textures: [HDRInspectorStage: any MTLTexture] = [:]
        var owners: [AnyObject] = [result.source, packedOutput.buffer]
        var copies: [HDRInspectorStage: (Data, Int, Int)] = [:]
        for (stage, image) in images {
            let packed = image === result.output ? packedOutput : try await pack(image)
            let (view, metal) = try texture(packed)
            textures[stage] = metal; owners += [packed.buffer, view]
            copies[stage] = (image.copyRGBData(), image.width, image.height)
        }
        let probeData = copies
        let metadata = result.metadata
        var notes = ["source \(result.original.width)×\(result.original.height)"
                     + (result.upscaled.map { " → output \($0.width)×\($0.height)" } ?? "")]
        if result.historyReset { notes.append("history reset on this frame") }
        return HDRInspectorFrame(textures: textures, owner: owners as NSArray, frameIndex: Int(metadata.frameIndex),
            timeSeconds: metadata.time.seconds, referenceWhiteNits: metadata.color.referenceWhiteNits,
            pixelAspectRatio: metadata.pixelAspectRatio, crop: Self.normalizedCrop(metadata.crop, result.original),
            transform: metadata.transform, stageSeconds: Self.stageSeconds(result), notes: notes) { stage, point in
            guard let (data, width, height) = probeData[stage] else { return nil }
            let x = min(width - 1, max(0, Int(point.x * Double(width))))
            let y = min(height - 1, max(0, Int(point.y * Double(height))))
            return data.withUnsafeBytes { raw in
                let values = raw.bindMemory(to: Float.self)
                let i = (y * width + x) * 3
                return SIMD3(values[i], values[i + 1], values[i + 2])
            }
        }
    }

    private static func normalizedCrop(_ crop: CGRect, _ original: MLXVideoFrame) -> CGRect {
        guard !crop.isEmpty else { return CGRect(x: 0, y: 0, width: 1, height: 1) }
        let w = CGFloat(original.width), h = CGFloat(original.height)
        return CGRect(x: crop.minX / w, y: crop.minY / h, width: crop.width / w, height: crop.height / h)
    }

    private func surfaceFrame(_ frame: MLXHDRFrame, packed: MLXPixelBuffer) throws -> HDRSurfaceFrame {
        let (view, texture) = try texture(packed)
        let metadata = frame.metadata
        let owner = HDRPackedOwner(original: frame, packed: packed, view: view)
        // Crop and transform are in source pixels; an upscaled output is larger.
        let scale = Double(packed.width) / Double(frame.original.width)
        let crop = CGRect(x: metadata.crop.minX * scale, y: metadata.crop.minY * scale,
                          width: metadata.crop.width * scale, height: metadata.crop.height * scale)
        var transform = metadata.transform
        transform.tx *= scale; transform.ty *= scale
        var sourceColor = metadata.color.sourceTags
        sourceColor["interpretedTransfer"] = String(describing: metadata.color.transfer)
        sourceColor["interpretedPrimaries"] = String(describing: metadata.color.primaries)
        sourceColor["interpretedMatrix"] = String(describing: metadata.color.matrix)
        sourceColor["range"] = metadata.color.fullRange ? "full" : "video"
        sourceColor["chromaLocation"] = String(describing: metadata.color.chromaLocation)
        sourceColor["hlgPeakNits"] = String(metadata.color.hlgPeakNits)
        sourceColor["assumptions"] = metadata.color.assumptions.joined(separator: "; ")
        sourceColor["masteringDisplayBase64"] = metadata.color.masteringDisplay?.base64EncodedString()
        sourceColor["contentLightLevelBase64"] = metadata.color.contentLightLevel?.base64EncodedString()
        return HDRSurfaceFrame(texture: texture, owner: owner, time: metadata.time, duration: metadata.duration,
            sourceID: metadata.sourceID, frameIndex: Int(metadata.frameIndex), generation: metadata.generation,
            crop: crop, transform: transform, pixelAspectRatio: metadata.pixelAspectRatio,
            referenceWhiteNits: metadata.color.referenceWhiteNits, sourceColor: sourceColor,
            contentKind: options.processes ? "processed" : "original")
    }
}

private final class HDRPackedOwner: @unchecked Sendable {
    let original: MLXHDRFrame
    let packed: MLXPixelBuffer
    let view: CVMetalTexture
    init(original: MLXHDRFrame, packed: MLXPixelBuffer, view: CVMetalTexture) {
        self.original = original; self.packed = packed; self.view = view
    }
}

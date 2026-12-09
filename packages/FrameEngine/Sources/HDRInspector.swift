import AppKit
import Metal
import QuartzCore
import simd

/// One stage of the HDR pipeline that the inspector can show.
public enum HDRInspectorStage: Int, CaseIterable, Sendable {
    case original = 1, enhanced, upscaled, identity, proxy

    public var title: String {
        switch self {
        case .original: "Original"
        case .enhanced: "Enhanced"
        case .upscaled: "VSR 2×"
        case .identity: "Identity"
        case .proxy: "Proxy"
        }
    }

    /// Every stage is linear BT.2020 nits except the proxy, which is the
    /// bounded sRGB image (BT.709, 0–1) that the neural models actually see.
    public var isDisplayReferredSRGB: Bool { self == .proxy }
}

/// Stage images of one source frame. All textures are RGBA16F and cover the
/// same picture, so one normalized coordinate addresses the same point in each,
/// even when the upscaled texture is twice the size of the others.
public struct HDRInspectorFrame: @unchecked Sendable {
    public let textures: [HDRInspectorStage: any MTLTexture]
    public let owner: AnyObject
    public let frameIndex: Int
    public let timeSeconds: Double
    public let referenceWhiteNits: Float
    public let pixelAspectRatio: Double
    /// Visible part of every stage, normalized to its texture (0–1).
    public let crop: CGRect
    /// Display orientation from the source transform, reduced to an axis map:
    /// picture offset from centre = `orientation` × texture offset from centre.
    /// Rows are ±1/0, so it covers 90° rotations and flips.
    public let orientation: simd_double2x2
    /// Completed wall times per stage, in seconds, as reported by the pipeline.
    public let stageSeconds: [(String, Double)]
    public let notes: [String]
    /// Reads linear BT.2020 nits at a normalized point of a stage, for the probe.
    public let probe: (@Sendable (HDRInspectorStage, SIMD2<Double>) -> SIMD3<Float>?)?

    public init(textures: [HDRInspectorStage: any MTLTexture], owner: AnyObject, frameIndex: Int,
                timeSeconds: Double, referenceWhiteNits: Float = 203, pixelAspectRatio: Double = 1,
                crop: CGRect = CGRect(x: 0, y: 0, width: 1, height: 1), transform: CGAffineTransform = .identity,
                stageSeconds: [(String, Double)] = [], notes: [String] = [],
                probe: (@Sendable (HDRInspectorStage, SIMD2<Double>) -> SIMD3<Float>?)? = nil) {
        self.textures = textures; self.owner = owner; self.frameIndex = frameIndex
        self.timeSeconds = timeSeconds; self.referenceWhiteNits = referenceWhiteNits
        self.pixelAspectRatio = pixelAspectRatio; self.stageSeconds = stageSeconds
        let unit = CGRect(x: 0, y: 0, width: 1, height: 1)
        let visible = crop.intersection(unit)
        self.crop = visible.isNull || visible.isEmpty ? unit : visible
        func sign(_ v: CGFloat) -> Double { abs(v) < 1e-6 ? 0 : (v > 0 ? 1 : -1) }
        // CGAffineTransform maps (x, y) to (a x + c y, b x + d y); y points down in both spaces.
        let axes = simd_double2x2(columns: (SIMD2(sign(transform.a), sign(transform.b)),
                                            SIMD2(sign(transform.c), sign(transform.d))))
        orientation = abs(axes.determinant) == 1 ? axes : matrix_identity_double2x2
        self.notes = notes; self.probe = probe
    }

    public var stages: [HDRInspectorStage] { HDRInspectorStage.allCases.filter { textures[$0] != nil } }

    /// True when the picture's horizontal axis comes from the texture's vertical axis.
    public var swapsAxes: Bool { orientation[0][0] == 0 }

    /// Texture coordinate (0–1) of a normalized point in the displayed picture.
    public func textureCoordinate(_ picture: SIMD2<Double>) -> SIMD2<Double> {
        // Orientation is orthogonal, so its transpose is its inverse.
        let s = orientation.transpose * (picture - 0.5) + 0.5
        return SIMD2(crop.minX + s.x * crop.width, crop.minY + s.y * crop.height)
    }

    /// Texels of `texture` that span the picture's width.
    func texelsAcross(_ texture: any MTLTexture) -> Double {
        swapsAxes ? Double(texture.height) * crop.height : Double(texture.width) * crop.width
    }
}

/// What the inspector draws. `left` shows left of the wipe and `right` to its
/// right. In difference mode the whole picture is |right − left| luminance.
public struct HDRInspectorState: Equatable, Sendable {
    public var left: HDRInspectorStage = .original
    public var right: HDRInspectorStage = .enhanced
    public var wipe: Double = 0.5
    public var zoom: Double = 1
    /// Normalized image offset of the view centre from the image centre.
    public var pan = SIMD2<Double>(0, 0)
    public var difference = false
    public var differenceGain: Double = 8
    public init() {}
}

/// Renders two stages with a wipe, or their difference, into an RGBA16F target
/// in extended-linear Display P3, using the same display mapping as
/// `HDRDisplayRenderer`. Zoom above one source pixel per target pixel samples
/// nearest-neighbour so individual pixels stay visible.
public final class HDRInspectorRenderer: @unchecked Sendable {
    public let device: any MTLDevice
    private let queue: any MTLCommandQueue
    private let pipeline: any MTLRenderPipelineState

    struct Parameters {
        var display: SIMD4<Float>  // reference white, headroom, wipe, difference
        var view: SIMD4<Float>     // fit x, fit y, zoom, difference gain
        var pan: SIMD4<Float>      // pan x, pan y, left is proxy, right is proxy
        var target: SIMD4<Float>   // width, height, left nearest, right nearest
        var crop: SIMD4<Float>     // x, y, width, height (normalized)
        var axes: SIMD4<Float>     // transpose of orientation, column-major
    }

    public init(device: (any MTLDevice)? = MTLCreateSystemDefaultDevice()) throws {
        guard let device, let queue = device.makeCommandQueue() else {
            throw ProbeError.unavailable("Metal inspector unavailable")
        }
        self.device = device; self.queue = queue
        let library = try device.makeLibrary(source: Self.shader, options: nil)
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "inspector_vertex")
        descriptor.fragmentFunction = library.makeFunction(name: "inspector_fragment")
        descriptor.colorAttachments[0].pixelFormat = .rgba16Float
        pipeline = try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// Fraction of the target that the whole image covers at zoom 1 (aspect fit).
    public static func fit(frame: HDRInspectorFrame, width: Int, height: Int) -> SIMD2<Double> {
        guard let texture = frame.textures[.original] ?? frame.textures.values.first, width > 0, height > 0 else {
            return SIMD2(1, 1)
        }
        let sourceAspect = Double(texture.width) * frame.crop.width * frame.pixelAspectRatio
            / (Double(texture.height) * frame.crop.height)
        let imageAspect = frame.swapsAxes ? 1 / sourceAspect : sourceAspect
        let targetAspect = Double(width) / Double(height)
        return imageAspect > targetAspect ? SIMD2(1, targetAspect / imageAspect) : SIMD2(imageAspect / targetAspect, 1)
    }

    /// Maps a normalized target point (0–1, y down) to a normalized point of the displayed picture.
    public static func imagePoint(_ point: SIMD2<Double>, state: HDRInspectorState, fit: SIMD2<Double>) -> SIMD2<Double> {
        (point - 0.5) / fit / state.zoom + 0.5 + state.pan
    }

    public func render(_ frame: HDRInspectorFrame, state: HDRInspectorState, to target: any MTLTexture,
                       headroom: Double, drawable: (any CAMetalDrawable)? = nil,
                       completion: (@Sendable (String?) -> Void)? = nil) throws {
        guard let left = frame.textures[state.left] ?? frame.textures[.original],
              let right = frame.textures[state.right] ?? frame.textures[.original],
              target.pixelFormat == .rgba16Float, headroom.isFinite, headroom >= 1 else {
            throw ProbeError.unavailable("Inspector needs RGBA16F target, an original stage and headroom ≥ 1")
        }
        guard let command = queue.makeCommandBuffer() else { throw ProbeError.unavailable("Inspector command allocation failed") }
        command.label = "HDR inspector frame \(frame.frameIndex)"
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        guard let encoder = command.makeRenderCommandEncoder(descriptor: pass) else {
            throw ProbeError.unavailable("Inspector encoder allocation failed")
        }
        let fit = Self.fit(frame: frame, width: target.width, height: target.height)
        // Each side samples nearest once one of its own texels covers at least one target pixel.
        let across = fit.x * Double(target.width) * state.zoom
        let nearestLeft = across >= frame.texelsAcross(left), nearestRight = across >= frame.texelsAcross(right)
        let inverse = frame.orientation.transpose
        var parameters = Parameters(
            display: SIMD4(frame.referenceWhiteNits, Float(headroom), Float(state.wipe), state.difference ? 1 : 0),
            view: SIMD4(Float(fit.x), Float(fit.y), Float(state.zoom), Float(state.differenceGain)),
            pan: SIMD4(Float(state.pan.x), Float(state.pan.y),
                       state.left.isDisplayReferredSRGB ? 1 : 0, state.right.isDisplayReferredSRGB ? 1 : 0),
            target: SIMD4(Float(target.width), Float(target.height), nearestLeft ? 1 : 0, nearestRight ? 1 : 0),
            crop: SIMD4(Float(frame.crop.minX), Float(frame.crop.minY), Float(frame.crop.width), Float(frame.crop.height)),
            axes: SIMD4(Float(inverse[0][0]), Float(inverse[0][1]), Float(inverse[1][0]), Float(inverse[1][1])))
        encoder.setRenderPipelineState(pipeline)
        encoder.setFragmentBytes(&parameters, length: MemoryLayout<Parameters>.stride, index: 0)
        encoder.setFragmentTexture(left, index: 0)
        encoder.setFragmentTexture(right, index: 1)
        encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
        encoder.endEncoding()
        if let drawable { command.present(drawable) }
        command.addCompletedHandler { [frame] completed in
            withExtendedLifetime(frame.owner) {}
            completion?(completed.error?.localizedDescription)
        }
        command.commit()
    }

    private static let shader = """
    #include <metal_stdlib>
    using namespace metal;
    struct Vertex { float4 position [[position]]; float2 uv; };
    struct Parameters { float4 display; float4 view; float4 pan; float4 target; float4 crop; float4 axes; };
    vertex Vertex inspector_vertex(uint id [[vertex_id]]) {
        float2 uv = float2(id & 1, id >> 1);
        Vertex v; v.position = float4(uv.x * 2 - 1, 1 - uv.y * 2, 0, 1); v.uv = uv; return v;
    }
    float srgb_to_linear(float c) { return c <= 0.04045f ? c / 12.92f : pow((c + 0.055f) / 1.055f, 2.4f); }
    // Returns linear BT.2020 relative to reference white.
    float3 stage_value(texture2d<half> t, float2 uv, bool proxy, bool nearest, float white) {
        constexpr sampler linear_s(coord::normalized, address::clamp_to_edge, filter::linear);
        constexpr sampler nearest_s(coord::normalized, address::clamp_to_edge, filter::nearest);
        float3 c = float3(nearest ? t.sample(nearest_s, uv).rgb : t.sample(linear_s, uv).rgb);
        if (!proxy) return c / white;
        float3 l = float3(srgb_to_linear(c.r), srgb_to_linear(c.g), srgb_to_linear(c.b));
        return float3(dot(l, float3(0.6274040, 0.3292820, 0.0433136)),
                      dot(l, float3(0.0690970, 0.9195400, 0.0113612)),
                      dot(l, float3(0.0163916, 0.0880132, 0.8955950)));
    }
    float3 display_map(float3 bt2020, float headroom) {
        float3 p3 = float3(dot(bt2020, float3(1.3435783, -0.2821797, -0.0613986)),
                           dot(bt2020, float3(-0.0652975, 1.0757879, -0.0104905)),
                           dot(bt2020, float3(0.0028218, -0.0195985, 1.0167767)));
        float h = max(1.0f, headroom), knee = min(1.0f, 0.75f * h);
        float peak = max(p3.r, max(p3.g, p3.b));
        if (peak > knee) { float span = h - knee; p3 *= (knee + span * (1.0f - exp(-(peak - knee) / span))) / peak; }
        return p3;
    }
    float luminance(float3 bt2020) { return dot(bt2020, float3(0.2627, 0.6780, 0.0593)); }
    float3 heat(float x) {
        x = clamp(x, 0.0f, 1.0f);
        return clamp(float3(1.5f - abs(4.0f * x - 3.0f), 1.5f - abs(4.0f * x - 2.0f), 1.5f - abs(4.0f * x - 1.0f)), 0.0f, 1.0f);
    }
    fragment half4 inspector_fragment(Vertex v [[stage_in]], texture2d<half> left [[texture(0)]],
                                      texture2d<half> right [[texture(1)]], constant Parameters &p [[buffer(0)]]) {
        float2 picture = (v.uv - 0.5f) / p.view.xy / p.view.z + 0.5f + p.pan.xy;
        float2x2 inverse = float2x2(p.axes.xy, p.axes.zw);
        float2 uv = p.crop.xy + (inverse * (picture - 0.5f) + 0.5f) * p.crop.zw;
        float pixel = 1.0f / p.target.x;
        bool onDivider = p.display.w < 0.5f && abs(v.uv.x - p.display.z) < pixel;
        if (any(picture < 0.0f) || any(picture > 1.0f)) return onDivider ? half4(1, 1, 1, 1) : half4(0, 0, 0, 1);
        bool nearestLeft = p.target.z > 0.5f, nearestRight = p.target.w > 0.5f;
        float white = p.display.x;
        if (p.display.w > 0.5f) {
            float3 a = stage_value(left, uv, p.pan.z > 0.5f, nearestLeft, white);
            float3 b = stage_value(right, uv, p.pan.w > 0.5f, nearestRight, white);
            return half4(half3(heat(abs(luminance(b) - luminance(a)) * p.view.w)), 1.0h);
        }
        if (onDivider) return half4(1, 1, 1, 1);
        bool isRight = v.uv.x >= p.display.z;
        float3 c = isRight ? stage_value(right, uv, p.pan.w > 0.5f, nearestRight, white)
                           : stage_value(left, uv, p.pan.z > 0.5f, nearestLeft, white);
        return half4(half3(display_map(c, p.display.y)), 1.0h);
    }
    """
}

/// Resizable EDR inspector. Mouse and keys:
/// - drag: pan; scroll or pinch: zoom around the cursor; drag near the divider: move the wipe
/// - 1–5: right stage; ⌥1–5: left stage; D: difference; [ and ]: difference gain; 0: reset view
@MainActor
public final class HDRInspectorMetalView: NSView {
    public let renderer: HDRInspectorRenderer
    public private(set) var inspected: HDRInspectorFrame?
    public var state = HDRInspectorState() { didSet { if state != oldValue { redraw() } } }
    private let overlay = NSTextField(labelWithString: "")
    private let slots = DispatchSemaphore(value: 3)
    private var cursor: SIMD2<Double>?
    /// A redraw asked for while all drawables were in flight; replayed when one completes.
    private var redrawPending = false
    private var dragging: (wipe: Bool, start: NSPoint, pan: SIMD2<Double>)?
    private var metalLayer: CAMetalLayer { layer as! CAMetalLayer }

    public init(device: (any MTLDevice)? = MTLCreateSystemDefaultDevice()) throws {
        renderer = try HDRInspectorRenderer(device: device)
        super.init(frame: .zero)
        wantsLayer = true
        let metal = CAMetalLayer()
        metal.device = renderer.device; metal.pixelFormat = .rgba16Float
        metal.colorspace = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3)
        metal.wantsExtendedDynamicRangeContent = true
        metal.maximumDrawableCount = 3
        layer = metal
        overlay.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
        overlay.textColor = .white
        overlay.backgroundColor = NSColor.black.withAlphaComponent(0.6)
        overlay.drawsBackground = true
        overlay.maximumNumberOfLines = 0
        overlay.translatesAutoresizingMaskIntoConstraints = false
        addSubview(overlay)
        NSLayoutConstraint.activate([
            overlay.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 8),
            overlay.topAnchor.constraint(equalTo: topAnchor, constant: 8),
        ])
        setAccessibilityLabel("HDR pipeline inspector")
        setAccessibilityRole(.image)
    }
    required init?(coder: NSCoder) { fatalError("Use init()") }

    public override var acceptsFirstResponder: Bool { true }
    public override func viewDidMoveToWindow() { super.viewDidMoveToWindow(); updateDisplay() }
    public override func viewDidChangeBackingProperties() { super.viewDidChangeBackingProperties(); updateDisplay() }
    public override func layout() { super.layout(); updateDisplay() }
    public override func updateTrackingAreas() {
        super.updateTrackingAreas()
        trackingAreas.forEach(removeTrackingArea)
        addTrackingArea(NSTrackingArea(rect: bounds, options: [.mouseMoved, .activeInKeyWindow, .inVisibleRect], owner: self))
    }

    public func show(_ frame: HDRInspectorFrame) {
        inspected = frame
        if frame.textures[state.right] == nil {
            state.right = [.upscaled, .enhanced].first { frame.textures[$0] != nil } ?? .original
        }
        if frame.textures[state.left] == nil { state.left = .original }
        redraw()
    }

    public func updateDisplay() {
        let scale = window?.backingScaleFactor ?? 1
        metalLayer.contentsScale = scale
        metalLayer.drawableSize = CGSize(width: max(1, bounds.width * scale), height: max(1, bounds.height * scale))
        redraw()
    }

    private var headroom: Double {
        Double(window?.screen?.maximumExtendedDynamicRangeColorComponentValue ?? 1)
    }

    public func redraw() {
        updateOverlay()
        guard let frame = inspected else { return }
        guard slots.wait(timeout: .now()) == .success else { redrawPending = true; return }
        redrawPending = false
        guard let drawable = metalLayer.nextDrawable() else { slots.signal(); return }
        let slots = slots
        do {
            try renderer.render(frame, state: state, to: drawable.texture, headroom: headroom,
                                drawable: drawable) { [weak self] _ in
                slots.signal()
                Task { @MainActor in if self?.redrawPending == true { self?.redraw() } }
            }
        } catch { slots.signal() }
    }

    private func normalized(_ event: NSEvent) -> SIMD2<Double> {
        let point = convert(event.locationInWindow, from: nil)
        return SIMD2(point.x / max(1, bounds.width), 1 - point.y / max(1, bounds.height))
    }

    private var fit: SIMD2<Double> {
        guard let frame = inspected else { return SIMD2(1, 1) }
        return HDRInspectorRenderer.fit(frame: frame, width: Int(bounds.width), height: Int(bounds.height))
    }

    public override func mouseMoved(with event: NSEvent) { cursor = normalized(event); updateOverlay() }

    public override func mouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        let point = normalized(event)
        let nearDivider = !state.difference && abs(point.x - state.wipe) * bounds.width < 6
        dragging = (nearDivider || event.modifierFlags.contains(.option), event.locationInWindow, state.pan)
    }

    public override func mouseDragged(with event: NSEvent) {
        guard let dragging else { return }
        if dragging.wipe {
            state.wipe = min(1, max(0, normalized(event).x))
        } else {
            let dx = (event.locationInWindow.x - dragging.start.x) / max(1, bounds.width)
            let dy = (event.locationInWindow.y - dragging.start.y) / max(1, bounds.height)
            state.pan = dragging.pan - SIMD2(dx / fit.x, -dy / fit.y) / state.zoom
        }
        cursor = normalized(event)
    }

    public override func mouseUp(with event: NSEvent) { dragging = nil }

    public override func scrollWheel(with event: NSEvent) {
        zoom(by: exp(event.scrollingDeltaY * (event.hasPreciseScrollingDeltas ? 0.01 : 0.1)), at: normalized(event))
    }

    public override func magnify(with event: NSEvent) { zoom(by: 1 + event.magnification, at: normalized(event)) }

    private func zoom(by factor: Double, at point: SIMD2<Double>) {
        let before = HDRInspectorRenderer.imagePoint(point, state: state, fit: fit)
        var updated = state
        updated.zoom = min(64, max(0.25, state.zoom * factor))
        let after = HDRInspectorRenderer.imagePoint(point, state: updated, fit: fit)
        updated.pan += before - after  // keep the image point under the cursor fixed
        state = updated
    }

    public override func keyDown(with event: NSEvent) {
        let characters = event.charactersIgnoringModifiers ?? ""
        if let digit = Int(characters), let stage = HDRInspectorStage(rawValue: digit), inspected?.textures[stage] != nil {
            if event.modifierFlags.contains(.option) { state.left = stage } else { state.right = stage }
            return
        }
        switch characters.lowercased() {
        case "d": state.difference.toggle()
        case "[": state.differenceGain = max(1, state.differenceGain / 2)
        case "]": state.differenceGain = min(1024, state.differenceGain * 2)
        case "0": state.zoom = 1; state.pan = .zero; state.wipe = 0.5
        default: super.keyDown(with: event)
        }
    }

    private func updateOverlay() {
        guard let frame = inspected else { overlay.stringValue = "Inspector · waiting for a processed frame"; return }
        func size(_ stage: HDRInspectorStage) -> String {
            frame.textures[stage].map { "\($0.width)×\($0.height)" } ?? "–"
        }
        var lines = [
            String(format: "frame %d · %.3f s · zoom %.2f× · EDR %.1f×", frame.frameIndex, frame.timeSeconds, state.zoom, headroom),
            state.difference
                ? String(format: "difference |%@ − %@| × %.0f", state.right.title, state.left.title, state.differenceGain)
                : "left \(state.left.title) \(size(state.left)) | right \(state.right.title) \(size(state.right))",
            "stages: " + frame.stages.map { "\($0.rawValue) \($0.title)" }.joined(separator: " · "),
        ]
        let total = frame.stageSeconds.reduce(0) { $0 + $1.1 }
        if !frame.stageSeconds.isEmpty {
            lines.append(frame.stageSeconds.map { String(format: "%@ %.1f ms", $0.0, $0.1 * 1000) }.joined(separator: " · ")
                         + String(format: " · total %.1f ms", total * 1000))
        }
        if let cursor, let probe = frame.probe {
            let point = HDRInspectorRenderer.imagePoint(cursor, state: state, fit: fit)
            if (0...1).contains(point.x), (0...1).contains(point.y) {
                let side = cursor.x >= state.wipe ? state.right : state.left
                for stage in Set([HDRInspectorStage.original, side]).sorted(by: { $0.rawValue < $1.rawValue }) {
                    if let rgb = probe(stage, frame.textureCoordinate(point)) {
                        lines.append(String(format: "%@ at (%.3f, %.3f): R %.1f G %.1f B %.1f%@", stage.title, point.x, point.y,
                                            rgb.x, rgb.y, rgb.z, stage.isDisplayReferredSRGB ? " (sRGB 0–1)" : " nits"))
                    }
                }
            }
        }
        lines += frame.notes
        lines.append("1–5 right · ⌥1–5 left · drag divider · scroll zoom · D difference · [ ] gain · 0 reset · F7 close")
        overlay.stringValue = lines.joined(separator: "\n")
    }
}

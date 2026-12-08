import Foundation
import FrameEngine
import Metal
import Testing

private func texture(_ device: any MTLDevice, width: Int, height: Int, value: Float? = nil) throws -> any MTLTexture {
    let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: width, height: height, mipmapped: false)
    descriptor.usage = [.shaderRead, .renderTarget]; descriptor.storageMode = .shared
    let texture = try #require(device.makeTexture(descriptor: descriptor))
    if let value {
        let half = [UInt16](repeating: 0, count: width * height * 4).enumerated().map {
            Float16($0.offset % 4 == 3 ? 1 : value).bitPattern
        }
        half.withUnsafeBytes { texture.replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0,
                                               withBytes: $0.baseAddress!, bytesPerRow: width * 8) }
    }
    return texture
}

private func read(_ texture: any MTLTexture) -> [Float] {
    var bits = [UInt16](repeating: 0, count: texture.width * texture.height * 4)
    bits.withUnsafeMutableBytes { texture.getBytes($0.baseAddress!, bytesPerRow: texture.width * 8,
                                                  from: MTLRegionMake2D(0, 0, texture.width, texture.height), mipmapLevel: 0) }
    return bits.map { Float(Float16(bitPattern: $0)) }
}

private func draw(_ renderer: HDRInspectorRenderer, _ frame: HDRInspectorFrame, _ state: HDRInspectorState,
                  _ target: any MTLTexture) async throws {
    let error: String? = try await withCheckedThrowingContinuation { continuation in
        do { try renderer.render(frame, state: state, to: target, headroom: 4) { continuation.resume(returning: $0) } }
        catch { continuation.resume(throwing: error) }
    }
    #expect(error == nil)
}

@Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil, "Requires a Metal device"))
func inspectorWipeShowsLeftAndRightStagesAcrossSizes() async throws {
    let renderer = try HDRInspectorRenderer()
    // The upscaled stage is twice the size; both must fill the same picture.
    let frame = HDRInspectorFrame(textures: [
        .original: try texture(renderer.device, width: 4, height: 2, value: 20.3),
        .upscaled: try texture(renderer.device, width: 8, height: 4, value: 101.5),
    ], owner: NSObject(), frameIndex: 0, timeSeconds: 0)
    let target = try texture(renderer.device, width: 20, height: 10)
    var state = HDRInspectorState()
    state.left = .original; state.right = .upscaled
    try await draw(renderer, frame, state, target)
    let pixels = read(target)
    func red(_ x: Int, _ y: Int) -> Float { pixels[(y * 20 + x) * 4] }
    #expect(abs(red(2, 5) - 0.1) < 0.001)   // 20.3 nits / 203
    #expect(abs(red(17, 5) - 0.5) < 0.001)  // 101.5 nits / 203
    #expect(red(10, 5) == 1)                // divider
}

@Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil, "Requires a Metal device"))
func inspectorDifferenceIsZeroForIdenticalStagesAndZoomKeepsCentre() async throws {
    let renderer = try HDRInspectorRenderer()
    let same = try texture(renderer.device, width: 4, height: 4, value: 203)
    let frame = HDRInspectorFrame(textures: [.original: same, .enhanced: same], owner: NSObject(),
                                  frameIndex: 0, timeSeconds: 0)
    let target = try texture(renderer.device, width: 8, height: 8)
    var state = HDRInspectorState()
    state.difference = true
    try await draw(renderer, frame, state, target)
    let heat = read(target)
    // Zero difference maps to the cold end of the heat scale: no red, no green.
    #expect(heat[(4 * 8 + 4) * 4] == 0 && heat[(4 * 8 + 4) * 4 + 1] == 0)

    let fit = HDRInspectorRenderer.fit(frame: frame, width: 8, height: 8)
    state.zoom = 4
    #expect(HDRInspectorRenderer.imagePoint(SIMD2(0.5, 0.5), state: state, fit: fit) == SIMD2(0.5, 0.5))
    #expect(HDRInspectorRenderer.imagePoint(SIMD2(1, 1), state: state, fit: fit) == SIMD2(0.625, 0.625))
}

@Test func inspectorMapsRotatedAndCroppedPictureToTexture() {
    // Same quarter turn as the HDRSurface geometry test: source (x, y) shows at (-y, x).
    let frame = HDRInspectorFrame(textures: [:], owner: NSObject(), frameIndex: 0, timeSeconds: 0,
        crop: CGRect(x: 0.5, y: 0, width: 0.5, height: 1),
        transform: CGAffineTransform(a: 0, b: 1, c: -1, d: 0, tx: 2, ty: 0))
    #expect(frame.swapsAxes)
    #expect(frame.textureCoordinate(SIMD2(0, 0)) == SIMD2(0.5, 1))
    #expect(frame.textureCoordinate(SIMD2(1, 0)) == SIMD2(0.5, 0))
    #expect(frame.textureCoordinate(SIMD2(0.5, 0.5)) == SIMD2(0.75, 0.5))
}

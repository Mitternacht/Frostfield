import Foundation
import Frostfield
import Metal
import Testing

@Suite(.enabled(if: MTLCreateSystemDefaultDevice() != nil, "Requires a Metal device"))
struct TextureLoaderTests {
    // A 1 × 2 sRGB PNG. Top: RGBA(128, 64, 255, 128). Bottom: RGBA(20, 230, 100, 255).
    private static let image = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAACCAYAAACZgbYnAAAAAXNSR0IArs4c6QAAABJJREFUeJxjaHD438Ag8izlPwAVTASdmr2NEwAAAABJRU5ErkJggg=="

    @Test("The GPU samples top-left sRGB color as linear RGB with straight alpha")
    func sampling() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let data = try #require(Data(base64Encoded: Self.image))
        let texture = try TextureLoader(device: device).load(data: data)
        #expect(texture.pixelFormat == .rgba8Unorm_srgb)
        #expect(texture.width == 1)
        #expect(texture.height == 2)
        #expect(texture.mipmapLevelCount == 1)

        let library = try device.makeLibrary(source: """
            #include <metal_stdlib>
            using namespace metal;

            kernel void inspect(
                texture2d<float> image [[texture(0)]],
                device float4* samples [[buffer(0)]],
                uint i [[thread_position_in_grid]]
            ) {
                constexpr sampler nearest(coord::normalized, address::clamp_to_edge, filter::nearest);
                samples[i] = image.sample(nearest, float2(0.5, (float(i) + 0.5) * 0.5));
            }
            """, options: nil)
        let function = try #require(library.makeFunction(name: "inspect"))
        let pipeline = try device.makeComputePipelineState(function: function)
        let queue = try #require(device.makeCommandQueue())
        let command = try #require(queue.makeCommandBuffer())
        let encoder = try #require(command.makeComputeCommandEncoder())
        let output = try #require(device.makeBuffer(
            length: 2 * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared
        ))
        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(texture, index: 0)
        encoder.setBuffer(output, offset: 0, index: 0)
        encoder.dispatchThreads(
            MTLSize(width: 2, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 2, height: 1, depth: 1)
        )
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        try #require(command.status == .completed)

        let samples = output.contents().bindMemory(to: SIMD4<Float>.self, capacity: 2)
        let top = SIMD4<Float>(0.216, 0.051, 1, 0.502)
        let bottom = SIMD4<Float>(0.007, 0.791, 0.127, 1)
        for channel in 0..<4 {
            #expect(abs(samples[0][channel] - top[channel]) < 0.012)
            #expect(abs(samples[1][channel] - bottom[channel]) < 0.012)
        }
    }

    @Test("A regular local file loads, while a remote URL or malformed image fails")
    func fileAndMalformedData() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let loader = TextureLoader(device: device)
        let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let file = directory.appending(path: "texture.png")
        let data = try #require(Data(base64Encoded: Self.image))
        try data.write(to: file)

        let texture = try loader.load(contentsOf: file)
        #expect(texture.width == 1)
        #expect(texture.height == 2)
        let remote = try #require(URL(string: "https://example.invalid/texture.png"))
        #expect(throws: TextureLoader.Failure.localFileRequired) { try loader.load(contentsOf: remote) }
        #expect(throws: TextureLoader.Failure.invalidImage) { try loader.load(data: Data([1, 2, 3])) }
    }

    @Test("An oversized image is rejected from its header")
    func oversizedImage() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let data = try #require(Data(base64Encoded:
            "iVBORw0KGgoAAAANSUhEUgAAIAEAAAABCAYAAACZiUteAAAAAXNSR0IArs4c6QAAADZJREFUeJztwQENAAAAwqD3T+1mDqAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgBuABQABHQsoSAAAAABJRU5ErkJggg=="
        ))
        #expect(throws: TextureLoader.Failure.imageDimensions(width: 8_193, height: 1)) {
            try TextureLoader(device: device).load(data: data)
        }
    }
}

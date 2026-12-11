import Frostfield
import Metal
import simd
import Testing

struct ParticleEmitterTests {
    @Test
    func `Seeded GPU updates draw deterministically without a depth attachment`() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { try Test.cancel("No Metal device") }
        let queue = try #require(device.makeCommandQueue())
        let camera = try PerspectiveCamera(verticalFieldOfView: .pi / 3, near: 0.1, far: 20)
        let clip = try camera.projection(aspectRatio: 1) * simd_inverse(
            SceneTransform(translation: SIMD3(0, 0, 3)).matrix
        )
        let side = 64

        func render(seed: UInt64) throws -> [UInt8] {
            let emitter = try ParticleEmitter(queue: queue, colorPixelFormat: .rgba8Unorm, capacity: 64, seed: seed)
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rgba8Unorm, width: side, height: side, mipmapped: false
            )
            descriptor.storageMode = .shared
            descriptor.usage = .renderTarget
            let target = try #require(device.makeTexture(descriptor: descriptor))
            let buffer = try #require(queue.makeCommandBuffer())
            for _ in 0..<3 {
                try emitter.encodeUpdate(deltaTime: 1.0 / 60, commandBuffer: buffer)
            }
            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = target
            pass.colorAttachments[0].loadAction = .clear
            pass.colorAttachments[0].storeAction = .store
            pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1)
            try emitter.encodeDraw(pass: pass, clipFromWorld: clip, commandBuffer: buffer)
            buffer.commit()
            buffer.waitUntilCompleted()
            try #require(buffer.status == .completed)

            var pixels = [UInt8](repeating: 0, count: side * side * 4)
            pixels.withUnsafeMutableBytes { bytes in
                if let address = bytes.baseAddress {
                    target.getBytes(address, bytesPerRow: side * 4, from: MTLRegionMake2D(0, 0, side, side), mipmapLevel: 0)
                }
            }
            return pixels
        }

        let first = try render(seed: 23)
        let repeated = try render(seed: 23)
        let different = try render(seed: 24)
        #expect(stride(from: 0, to: first.count, by: 4).contains { first[$0] > 0 })
        #expect(first == repeated)
        #expect(first != different)
    }

    @Test(arguments: [0, -1, ParticleEmitter.maximumCapacity + 1])
    func `Emitter rejects capacity outside its allocation bounds`(capacity: Int) {
        #expect(throws: ParticleEmitter.Failure.capacity(capacity)) {
            try ParticleEmitter.seededState(capacity: capacity, seed: 17)
        }
    }

    @Test
    func `Equal seeds start with the same particle states`() throws {
        let state = try ParticleEmitter.seededState(capacity: 32, seed: 17)
        let repeated = try ParticleEmitter.seededState(capacity: 32, seed: 17)
        let different = try ParticleEmitter.seededState(capacity: 32, seed: 18)
        #expect(state == repeated)
        #expect(state != different)
        try #require(state.count == 64)
        for particle in stride(from: 0, to: state.count, by: 2) {
            let age = state[particle].w
            let lifetime = state[particle + 1].w
            #expect(age >= 0 && age < lifetime)
            #expect(state[particle].x.isFinite && state[particle].y.isFinite && state[particle].z.isFinite)
        }
    }

    @Test(arguments: [Float(0), -1, .nan, .infinity, -.infinity])
    func `Paused and invalid time deltas skip simulation`(delta: Float) {
        #expect(ParticleEmitter.timeStep(delta) == 0)
    }

    @Test
    func `Large time gaps clamp without changing regular frame steps`() {
        let regular: Float = 1.0 / 60
        let maximum: Float = 1.0 / 30
        #expect(ParticleEmitter.timeStep(regular) == regular)
        #expect(ParticleEmitter.timeStep(12) == maximum)
    }
}

import Foundation
import Metal
import simd

/// A fixed-capacity fountain updated and drawn on one conventional Metal queue.
public final class ParticleEmitter {
    public static let maximumCapacity = 16_384
    public let capacity: Int

    private let queue: any MTLCommandQueue
    private let particles: any MTLBuffer
    private let updatePipeline: any MTLComputePipelineState
    private let drawPipeline: any MTLRenderPipelineState
    private let depthState: (any MTLDepthStencilState)?
    private let colorPixelFormat: MTLPixelFormat
    private let depthPixelFormat: MTLPixelFormat

    public init(
        queue: any MTLCommandQueue,
        colorPixelFormat: MTLPixelFormat,
        depthPixelFormat: MTLPixelFormat = .invalid,
        capacity: Int = 512,
        seed: UInt64
    ) throws {
        let values = try Self.seededState(capacity: capacity, seed: seed)
        let device = queue.device
        let library: any MTLLibrary
        do {
            library = try device.makeDefaultLibrary(bundle: .module)
        } catch {
            throw Failure.library(error.localizedDescription)
        }
        let update = try Self.function("frostfield_particles_update", in: library)
        let vertex = try Self.function("frostfield_particles_vertex", in: library)
        let fragment = try Self.function("frostfield_particles_fragment", in: library)

        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.label = "Frostfield particles"
        descriptor.vertexFunction = vertex
        descriptor.fragmentFunction = fragment
        descriptor.depthAttachmentPixelFormat = depthPixelFormat
        descriptor.inputPrimitiveTopology = .point
        guard let color = descriptor.colorAttachments[0] else {
            throw Failure.resource("particle pipeline color attachment")
        }
        color.pixelFormat = colorPixelFormat
        color.isBlendingEnabled = true
        color.sourceRGBBlendFactor = .one
        color.destinationRGBBlendFactor = .oneMinusSourceAlpha
        color.sourceAlphaBlendFactor = .one
        color.destinationAlphaBlendFactor = .oneMinusSourceAlpha

        do {
            updatePipeline = try device.makeComputePipelineState(function: update)
            drawPipeline = try device.makeRenderPipelineState(descriptor: descriptor)
        } catch {
            throw Failure.pipeline(error.localizedDescription)
        }

        if depthPixelFormat == .invalid {
            depthState = nil
        } else {
            let depth = MTLDepthStencilDescriptor()
            depth.depthCompareFunction = .lessEqual
            depth.isDepthWriteEnabled = false
            guard let state = device.makeDepthStencilState(descriptor: depth) else {
                throw Failure.resource("particle depth state")
            }
            depthState = state
        }

        let buffer = values.withUnsafeBytes { bytes in
            bytes.baseAddress.flatMap {
                device.makeBuffer(bytes: $0, length: bytes.count, options: [.storageModeShared, .hazardTrackingModeTracked])
            }
        }
        guard let buffer else { throw Failure.resource("particle state buffer") }
        buffer.label = "Frostfield particle state"

        self.capacity = capacity
        self.queue = queue
        self.colorPixelFormat = colorPixelFormat
        self.depthPixelFormat = depthPixelFormat
        particles = buffer
    }

    /// Encodes the simulation before its draw. Pass zero while paused.
    /// Negative and nonfinite deltas skip the update. Positive deltas cap at 1/30 second.
    public func encodeUpdate(deltaTime: Float, commandBuffer: any MTLCommandBuffer) throws {
        try validate(commandBuffer)
        var step = Self.timeStep(deltaTime)
        guard step > 0 else { return }

        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw Failure.encoder("compute")
        }
        var count = UInt32(capacity)
        encoder.setComputePipelineState(updatePipeline)
        encoder.setBuffer(particles, offset: 0, index: 0)
        encoder.setBytes(&step, length: MemoryLayout<Float>.size, index: 1)
        encoder.setBytes(&count, length: MemoryLayout<UInt32>.size, index: 2)
        let width = updatePipeline.threadExecutionWidth
        encoder.dispatchThreadgroups(
            MTLSize(width: (capacity + width - 1) / width, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1)
        )
        encoder.endEncoding()
    }

    /// Draws the current state. Use a retained-reference buffer from the emitter's
    /// queue, encode updates before draws, and submit buffers in simulation order.
    /// When overlaying another pass, load its color and optional depth attachments.
    public func encodeDraw(
        pass: MTLRenderPassDescriptor,
        clipFromWorld: simd_float4x4,
        commandBuffer: any MTLCommandBuffer
    ) throws {
        try validate(commandBuffer)
        guard let color = pass.colorAttachments[0].texture,
              color.device === queue.device, color.pixelFormat == colorPixelFormat,
              color.textureType == .type2D, color.sampleCount == 1,
              pass.stencilAttachment.texture == nil,
              (1..<8).allSatisfy({ pass.colorAttachments[$0].texture == nil }) else {
            throw Failure.attachments
        }
        if depthPixelFormat == .invalid {
            guard pass.depthAttachment.texture == nil else { throw Failure.attachments }
        } else {
            guard let depth = pass.depthAttachment.texture,
                  depth.device === queue.device, depth.pixelFormat == depthPixelFormat,
                  depth.textureType == .type2D, depth.sampleCount == 1,
                  depth.width == color.width, depth.height == color.height else {
                throw Failure.attachments
            }
        }

        let (x, y, z, w) = clipFromWorld.columns
        guard Self.isFinite(x), Self.isFinite(y), Self.isFinite(z), Self.isFinite(w) else {
            throw Failure.transform
        }
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else {
            throw Failure.encoder("render")
        }

        var clip = clipFromWorld
        encoder.setRenderPipelineState(drawPipeline)
        if let depthState {
            encoder.setDepthStencilState(depthState)
        }
        encoder.setVertexBuffer(particles, offset: 0, index: 0)
        encoder.setVertexBytes(&clip, length: MemoryLayout<simd_float4x4>.size, index: 1)
        encoder.drawPrimitives(type: .point, vertexStart: 0, vertexCount: capacity)
        encoder.endEncoding()
    }

    private func validate(_ buffer: any MTLCommandBuffer) throws {
        // The directly bound, hazard-tracked buffer stays on this queue. Metal orders
        // its compute writes and render reads, including across submitted buffers.
        guard buffer.commandQueue === queue else { throw Failure.wrongQueue }
        guard buffer.retainedReferences, buffer.status == .notEnqueued || buffer.status == .enqueued else {
            throw Failure.commandBuffer
        }
    }

    package static func timeStep(_ deltaTime: Float) -> Float {
        guard deltaTime.isFinite, deltaTime > 0 else { return 0 }
        return min(deltaTime, 1.0 / 30)
    }

    // Two float4 records per particle: position/age, then velocity/lifetime.
    package static func seededState(capacity: Int, seed: UInt64) throws -> [SIMD4<Float>] {
        guard (1...maximumCapacity).contains(capacity) else { throw Failure.capacity(capacity) }
        var generator = SeedGenerator(state: seed)
        var state: [SIMD4<Float>] = []
        state.reserveCapacity(capacity * 2)
        for _ in 0..<capacity {
            let velocity = SIMD3<Float>(
                (generator.nextUnit() - 0.5) * 1.25,
                0.8 + generator.nextUnit() * 0.6,
                (generator.nextUnit() - 0.5) * 1.25
            )
            let lifetime = 0.8 + generator.nextUnit() * 1.0
            let age = generator.nextUnit() * lifetime
            let position = velocity * age + SIMD3<Float>(0, -0.7 * age * age, 0)
            state.append(SIMD4<Float>(position, age))
            state.append(SIMD4<Float>(velocity, lifetime))
        }
        return state
    }

    private struct SeedGenerator {
        var state: UInt64

        mutating func nextUnit() -> Float {
            state &+= 0x9E3779B97F4A7C15
            var bits = state
            bits = (bits ^ (bits >> 30)) &* 0xBF58476D1CE4E5B9
            bits = (bits ^ (bits >> 27)) &* 0x94D049BB133111EB
            bits ^= bits >> 31
            return Float(bits >> 40) / 16_777_216
        }
    }

    private static func isFinite(_ value: SIMD4<Float>) -> Bool {
        value.x.isFinite && value.y.isFinite && value.z.isFinite && value.w.isFinite
    }

    private static func function(_ name: String, in library: any MTLLibrary) throws -> any MTLFunction {
        guard let function = library.makeFunction(name: name) else { throw Failure.function(name) }
        return function
    }

    public enum Failure: LocalizedError, Equatable {
        case capacity(Int)
        case library(String)
        case function(String)
        case pipeline(String)
        case resource(String)
        case wrongQueue
        case commandBuffer
        case attachments
        case transform
        case encoder(String)

        public var errorDescription: String? {
            switch self {
            case .capacity(let count): "Particle capacity \(count) is outside 1...\(ParticleEmitter.maximumCapacity)."
            case .library(let message): "Could not load Frostfield’s shader library: \(message)"
            case .function(let name): "The shader library does not contain \(name)."
            case .pipeline(let message): "Could not create a particle pipeline: \(message)"
            case .resource(let name): "Metal could not allocate \(name)."
            case .wrongQueue: "Use a command buffer from the particle emitter’s queue."
            case .commandBuffer: "Use an uncommitted command buffer with retained references."
            case .attachments: "Use one matching single-sample color texture and the configured depth texture, if any."
            case .transform: "The particle camera matrix must be finite."
            case .encoder(let kind): "Metal could not create a particle \(kind) encoder."
            }
        }
    }
}

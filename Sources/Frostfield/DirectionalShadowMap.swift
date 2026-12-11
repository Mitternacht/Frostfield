import Foundation
import Metal
import simd

/// One orthographic depth map for a directional light on a single Metal queue.
/// The map covers a cube centered at `center` in the light's coordinate system.
public final class DirectionalShadowMap {
    package let clipFromWorld: simd_float4x4
    package let texture: any MTLTexture
    package let lightParameters: SIMD4<Float>
    package let bias: Float

    private let queue: any MTLCommandQueue
    private let pipeline: any MTLRenderPipelineState
    private let depthState: any MTLDepthStencilState

    /// Resolution is clamped to 1...4096. Bias is measured in normalized depth.
    public init(
        queue: any MTLCommandQueue,
        resolution: Int,
        directionToLight: SIMD3<Float>,
        center: SIMD3<Float> = .zero,
        halfExtent: Float,
        intensity: Float = 1,
        bias: Float = 0.0015
    ) throws {
        let projection = try Self.projection(directionToLight: directionToLight, center: center, halfExtent: halfExtent)
        guard intensity.isFinite, intensity >= 0 else { throw Failure.invalidIntensity }
        guard bias.isFinite, (0...1).contains(bias) else { throw Failure.invalidBias }

        let device = queue.device
        let library: any MTLLibrary
        do {
            library = try device.makeDefaultLibrary(bundle: .module)
        } catch {
            throw Failure.library(error.localizedDescription)
        }
        guard let vertex = library.makeFunction(name: "frostfield_shadow_vertex") else {
            throw Failure.missingShader
        }

        let pipelineDescriptor = MTLRenderPipelineDescriptor()
        pipelineDescriptor.label = "Frostfield directional shadow depth"
        pipelineDescriptor.vertexFunction = vertex
        pipelineDescriptor.depthAttachmentPixelFormat = .depth32Float
        pipelineDescriptor.inputPrimitiveTopology = .triangle
        do {
            pipeline = try device.makeRenderPipelineState(descriptor: pipelineDescriptor)
        } catch {
            throw Failure.pipeline(error.localizedDescription)
        }

        let depthDescriptor = MTLDepthStencilDescriptor()
        depthDescriptor.depthCompareFunction = .less
        depthDescriptor.isDepthWriteEnabled = true
        guard let depthState = device.makeDepthStencilState(descriptor: depthDescriptor) else {
            throw Failure.resource("shadow depth state")
        }

        let size = min(max(resolution, 1), 4096)
        let textureDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: size, height: size, mipmapped: false
        )
        textureDescriptor.storageMode = .private
        textureDescriptor.usage = [.renderTarget, .shaderRead]
        textureDescriptor.hazardTrackingMode = .tracked
        guard let texture = device.makeTexture(descriptor: textureDescriptor) else {
            throw Failure.resource("shadow depth texture")
        }
        texture.label = "Frostfield directional shadow map"

        self.queue = queue
        self.depthState = depthState
        self.texture = texture
        self.clipFromWorld = projection.clipFromWorld
        self.lightParameters = SIMD4<Float>(projection.directionToLight, intensity)
        self.bias = bias
    }

    /// Starts the depth pass. End this encoder before sampling the map on the same queue.
    package func makeEncoder(commandBuffer: any MTLCommandBuffer) throws -> any MTLRenderCommandEncoder {
        guard commandBuffer.commandQueue === queue else { throw Failure.wrongQueue }
        guard commandBuffer.retainedReferences,
              commandBuffer.status == .notEnqueued || commandBuffer.status == .enqueued else {
            throw Failure.commandBuffer
        }

        let pass = MTLRenderPassDescriptor()
        pass.depthAttachment.texture = texture
        pass.depthAttachment.clearDepth = 1
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.storeAction = .store
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else {
            throw Failure.encoder
        }
        encoder.label = "Frostfield directional shadow pass"
        encoder.setRenderPipelineState(pipeline)
        encoder.setDepthStencilState(depthState)
        return encoder
    }

    package static func projection(
        directionToLight: SIMD3<Float>, center: SIMD3<Float>, halfExtent: Float
    ) throws -> (clipFromWorld: simd_float4x4, directionToLight: SIMD3<Float>) {
        guard isFinite(directionToLight), directionToLight != .zero else {
            throw Failure.invalidDirection
        }
        guard isFinite(center), halfExtent.isFinite, halfExtent > 0 else {
            throw Failure.invalidRegion
        }

        // Compute the basis and translation in Double before packing the Float matrix.
        let light = simd_normalize(double(directionToLight))
        let referenceUp = abs(light.y) < 0.99 ? SIMD3<Double>(0, 1, 0) : SIMD3<Double>(1, 0, 0)
        let right = simd_normalize(simd_cross(referenceUp, light))
        let up = simd_cross(light, right)
        let origin = double(center)
        let xyScale = 1 / Double(halfExtent)
        let depthScale = xyScale / 2

        // Looking away from the light, the near face maps to depth 0 and the far face to 1.
        let x = SIMD4<Float>(Float(right.x * xyScale), Float(up.x * xyScale), Float(-light.x * depthScale), 0)
        let y = SIMD4<Float>(Float(right.y * xyScale), Float(up.y * xyScale), Float(-light.y * depthScale), 0)
        let z = SIMD4<Float>(Float(right.z * xyScale), Float(up.z * xyScale), Float(-light.z * depthScale), 0)
        let w = SIMD4<Float>(
            Float(-simd_dot(right, origin) * xyScale),
            Float(-simd_dot(up, origin) * xyScale),
            Float(0.5 + simd_dot(light, origin) * depthScale),
            1
        )
        guard Float(xyScale).isNormal, Float(depthScale).isNormal,
              isFinite(x), isFinite(y), isFinite(z), isFinite(w) else {
            throw Failure.unrepresentableRegion
        }

        return (
            simd_float4x4(columns: (x, y, z, w)),
            SIMD3<Float>(Float(light.x), Float(light.y), Float(light.z))
        )
    }

    private static func double(_ vector: SIMD3<Float>) -> SIMD3<Double> {
        SIMD3<Double>(Double(vector.x), Double(vector.y), Double(vector.z))
    }

    private static func isFinite(_ value: SIMD3<Float>) -> Bool {
        value.x.isFinite && value.y.isFinite && value.z.isFinite
    }

    private static func isFinite(_ value: SIMD4<Float>) -> Bool {
        value.x.isFinite && value.y.isFinite && value.z.isFinite && value.w.isFinite
    }

    public enum Failure: LocalizedError, Equatable {
        case invalidDirection
        case invalidRegion
        case unrepresentableRegion
        case invalidIntensity
        case invalidBias
        case library(String)
        case missingShader
        case pipeline(String)
        case resource(String)
        case wrongQueue
        case commandBuffer
        case encoder

        public var errorDescription: String? {
            switch self {
            case .invalidDirection: "The shadow light direction must be finite and nonzero."
            case .invalidRegion: "The shadow region needs a finite center and a positive finite half extent."
            case .unrepresentableRegion: "The shadow region exceeds the Float projection range."
            case .invalidIntensity: "The shadow light intensity must be nonnegative and finite."
            case .invalidBias: "The shadow bias must be finite and between zero and one."
            case .library(let reason): "Could not load Frostfield's shader library: \(reason)"
            case .missingShader: "The directional shadow vertex shader is missing."
            case .pipeline(let reason): "Could not prepare the shadow depth pipeline: \(reason)"
            case .resource(let name): "Metal could not allocate \(name)."
            case .wrongQueue: "Use a command buffer from the shadow map's queue."
            case .commandBuffer: "Use an uncommitted command buffer with retained references."
            case .encoder: "Metal could not create the shadow render encoder."
            }
        }
    }
}

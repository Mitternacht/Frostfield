import Foundation
import Metal
import simd

/// The fragment shader receives linear color and writes premultiplied RGBA.
public enum MeshMaterial {
    case unlit
    /// Samples a straight-alpha color texture and multiplies it by the scene's RGBA tint.
    /// Metal decodes sRGB formats on sample. Use top-left UV coordinates.
    case textured(any MTLTexture)
    /// Lambertian white surface. Parameters are direction toward the light (xyz)
    /// and nonnegative intensity (w), in linear color space.
    case lambert
    /// A directional Lambert surface that receives a scene shadow map.
    /// Material parameters are a linear RGBA tint.
    case shadowedLambert
    case physicallyBased(PhysicallyBasedMaterial)
    /// The fragment takes the stage-in normal and one read-only float4 at buffer 0.
    /// Its library must have been created on the renderer's device.
    case custom(library: any MTLLibrary, fragment: String)
}

/// Per-frame state for a prepared mesh. The camera looks down its local negative Z axis.
public struct MeshScene {
    public var transform: SceneTransform
    public var camera: PerspectiveCamera
    public var cameraTransform: SceneTransform
    public var materialParameters: SIMD4<Float>

    public init(
        camera: PerspectiveCamera,
        transform: SceneTransform = SceneTransform(),
        cameraTransform: SceneTransform = SceneTransform(),
        materialParameters: SIMD4<Float> = SIMD4(repeating: 1)
    ) {
        self.camera = camera
        self.transform = transform
        self.cameraTransform = cameraTransform
        self.materialParameters = materialParameters
    }
}

/// The ordering of Metal's normalized depth values for a render pass.
public enum MeshDepthMode: Sendable {
    /// Near geometry has smaller depth values. Clear the depth attachment to 1.
    case forward
    /// Near geometry has larger depth values. Clear the depth attachment to 0.
    case reversed
}

/// A prepared indexed mesh and render pipeline on a single Metal device.
public final class MeshRenderer {
    public static let depthPixelFormat: MTLPixelFormat = .depth32Float

    public let device: any MTLDevice
    public let colorPixelFormat: MTLPixelFormat
    public let depthMode: MeshDepthMode
    /// The indexed source used to prepare this renderer and for geometric picking.
    public let geometry: MeshGeometry
    private let pipeline: any MTLRenderPipelineState
    private let colorTexture: (any MTLTexture)?
    private let physicallyBased: PhysicallyBasedMaterial?
    private let receivesShadows: Bool
    private let depthState: any MTLDepthStencilState
    private let vertices: any MTLBuffer
    private let indices: any MTLBuffer
    private let indexCount: Int

    public init(
        device: any MTLDevice,
        colorPixelFormat: MTLPixelFormat,
        geometry: MeshGeometry,
        material: MeshMaterial = .unlit,
        depthMode: MeshDepthMode = .forward
    ) throws {
        let library: any MTLLibrary
        do {
            library = try device.makeDefaultLibrary(bundle: .module)
        } catch {
            throw Failure.library(error.localizedDescription)
        }

        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.label = "Frostfield mesh"
        descriptor.colorAttachments[0].pixelFormat = colorPixelFormat
        descriptor.depthAttachmentPixelFormat = Self.depthPixelFormat
        descriptor.vertexFunction = try Self.function("frostfield_mesh_vertex", in: library)

        let colorTexture: (any MTLTexture)?
        var physicallyBased: PhysicallyBasedMaterial?
        var receivesShadows = false
        switch material {
        case .textured(let texture):
            guard texture.device === device else { throw Failure.wrongDevice }
            guard Self.isColorTexture(texture) else { throw Failure.colorTexture }
            colorTexture = texture
            descriptor.fragmentFunction = try Self.function("frostfield_mesh_textured", in: library)
            pipeline = try Self.makePipeline(device: device, descriptor: descriptor)
        case .unlit:
            colorTexture = nil
            descriptor.fragmentFunction = try Self.function("frostfield_mesh_unlit", in: library)
            pipeline = try Self.makePipeline(device: device, descriptor: descriptor)
        case .lambert:
            colorTexture = nil
            descriptor.fragmentFunction = try Self.function("frostfield_mesh_lambert", in: library)
            pipeline = try Self.makePipeline(device: device, descriptor: descriptor)
        case .shadowedLambert:
            colorTexture = nil
            receivesShadows = true
            descriptor.fragmentFunction = try Self.function("frostfield_mesh_shadowed", in: library)
            pipeline = try Self.makePipeline(device: device, descriptor: descriptor)
        case .physicallyBased(let material):
            physicallyBased = material
            if let texture = material.baseColorTexture {
                guard texture.device === device else { throw Failure.wrongDevice }
                guard Self.isColorTexture(texture) else { throw Failure.colorTexture }
                colorTexture = texture
            } else {
                colorTexture = try Self.makeWhiteTexture(device: device)
            }
            descriptor.fragmentFunction = try Self.function("frostfield_mesh_pbr", in: library)
            pipeline = try Self.makePipeline(device: device, descriptor: descriptor)
        case .custom(let customLibrary, let fragment):
            colorTexture = nil
            guard customLibrary.device === device else { throw Failure.wrongDevice }
            descriptor.fragmentFunction = try Self.function(fragment, in: customLibrary)
            var reflection: MTLRenderPipelineReflection?
            do {
                pipeline = try device.makeRenderPipelineState(
                    descriptor: descriptor, options: [.bindingInfo, .bufferTypeInfo], reflection: &reflection
                )
            } catch {
                throw Failure.pipeline(error.localizedDescription)
            }
            let bindings = reflection?.fragmentBindings.filter { $0.isUsed && $0.isArgument } ?? []
            guard bindings.count == 1,
                  let parameters = bindings.first as? any MTLBufferBinding,
                  parameters.index == 0, parameters.access == .readOnly,
                  parameters.bufferDataType == .float4, parameters.bufferDataSize == 16 else {
                throw Failure.fragmentBindings(fragment)
            }
        }

        let depth = MTLDepthStencilDescriptor()
        depth.depthCompareFunction = depthMode == .forward ? .less : .greater
        depth.isDepthWriteEnabled = true
        guard let depthState = device.makeDepthStencilState(descriptor: depth) else {
            throw Failure.resource("depth state")
        }

        // GPU records have explicit position, normal and UV float4 slots.
        var packed: [SIMD4<Float>] = []
        packed.reserveCapacity(geometry.vertices.count * 3)
        for vertex in geometry.vertices {
            packed.append(SIMD4(vertex.position, 1))
            packed.append(SIMD4(vertex.normal, 0))
            packed.append(SIMD4(vertex.textureCoordinate.x, vertex.textureCoordinate.y, 0, 0))
        }
        self.vertices = try Self.makeBuffer(packed, on: device, label: "mesh vertices")
        self.indices = try Self.makeBuffer(geometry.indices, on: device, label: "mesh indices")
        self.indexCount = geometry.indices.count
        self.depthState = depthState
        self.depthMode = depthMode
        self.device = device
        self.colorPixelFormat = colorPixelFormat
        self.geometry = geometry
        self.colorTexture = colorTexture
        self.physicallyBased = physicallyBased
        self.receivesShadows = receivesShadows
    }

    /// Encodes one draw into the caller's command buffer without submitting it.
    /// Supply single-sample color and depth attachments of equal size, with a
    /// depth clear value of 1 when clearing and a forward-depth renderer.
    /// Keep the renderer and attachments
    /// alive through completion if using a command buffer with unretained references.
    public func encode(
        _ scene: MeshScene,
        pass: MTLRenderPassDescriptor,
        commandBuffer: any MTLCommandBuffer
    ) throws {
        guard commandBuffer.device === device else { throw Failure.wrongDevice }
        guard !receivesShadows else { throw Failure.shadowMap }
        guard depthMode == .forward else { throw Failure.depthMode }
        let color = try Self.colorAttachment(in: pass, device: device)
        guard color.pixelFormat == colorPixelFormat else { throw Failure.attachments }
        let clipFromWorld = try Self.viewProjection(
            camera: scene.camera, cameraTransform: scene.cameraTransform, color: color
        )
        let draw = try prepare(
            world: scene.transform.matrix, clipFromWorld: clipFromWorld,
            cameraPosition: scene.cameraTransform.translation, parameters: scene.materialParameters
        )
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else {
            throw Failure.encoder
        }
        encode(draw, into: encoder, shadowMap: nil)
        encoder.endEncoding()
    }

    fileprivate static func encode(
        _ graph: SceneGraph,
        pass: MTLRenderPassDescriptor,
        commandBuffer: any MTLCommandBuffer,
        shadowMap: DirectionalShadowMap?,
        view: (clipFromWorld: simd_float4x4, cameraPosition: SIMD3<Float>)? = nil,
        viewport: MTLViewport? = nil,
        depthMode: MeshDepthMode = .forward
    ) throws {
        let device = commandBuffer.device
        let color = try colorAttachment(in: pass, device: device)
        let clipFromWorld = try view?.clipFromWorld ?? viewProjection(
            camera: graph.camera, cameraTransform: graph.cameraTransform, color: color
        )
        let cameraPosition = view?.cameraPosition ?? graph.cameraTransform.translation
        if view != nil {
            let determinant = simd_determinant(clipFromWorld)
            guard isFinite(clipFromWorld), determinant.isFinite, determinant != 0,
                  isFinite(SIMD4(cameraPosition, 1)) else { throw Failure.transform }
        }
        if let viewport {
            guard viewport.originX >= 0, viewport.originY >= 0,
                  viewport.width > 0, viewport.height > 0,
                  viewport.originX + viewport.width <= Double(color.width),
                  viewport.originY + viewport.height <= Double(color.height),
                  viewport.znear >= 0, viewport.zfar <= 1, viewport.znear < viewport.zfar else {
                throw Failure.viewport
            }
        }

        // Validate every draw before creating the encoder so a failed node does
        // not leave a partially encoded scene in the caller's command buffer.
        var draws: [(renderer: MeshRenderer, draw: PreparedDraw, shadowClip: simd_float4x4?)] = []
        for node in try graph.resolve() {
            guard let renderer = node.mesh else { continue }
            guard renderer.device === device else { throw Failure.wrongDevice }
            guard renderer.colorPixelFormat == color.pixelFormat else { throw Failure.attachments }
            guard renderer.depthMode == depthMode else { throw Failure.depthMode }
            guard !renderer.receivesShadows || shadowMap != nil else { throw Failure.shadowMap }
            let draw = try renderer.prepare(
                world: node.worldTransform, clipFromWorld: clipFromWorld,
                cameraPosition: cameraPosition, parameters: node.materialParameters
            )
            let shadowClip = node.castsShadow ? shadowMap.map { $0.clipFromWorld * node.worldTransform } : nil
            if let shadowClip, !isFinite(shadowClip) { throw Failure.transform }
            draws.append((renderer, draw, shadowClip))
        }

        if let shadowMap, draws.contains(where: { $0.renderer.receivesShadows }) {
            let depthEncoder = try shadowMap.makeEncoder(commandBuffer: commandBuffer)
            for (renderer, draw, shadowClip) in draws {
                guard var shadowClip else { continue }
                depthEncoder.setFrontFacing(draw.frontFacing)
                depthEncoder.setVertexBuffer(renderer.vertices, offset: 0, index: 0)
                depthEncoder.setVertexBytes(&shadowClip, length: MemoryLayout<simd_float4x4>.size, index: 1)
                renderer.drawIndices(into: depthEncoder)
            }
            depthEncoder.endEncoding()
        }

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else {
            throw Failure.encoder
        }
        if let viewport { encoder.setViewport(viewport) }
        for (renderer, draw, _) in draws {
            renderer.encode(draw, into: encoder, shadowMap: shadowMap)
        }
        encoder.endEncoding()
    }

    private struct PreparedDraw {
        var clip: simd_float4x4
        var normal: simd_float4x4
        var parameters: SIMD4<Float>
        var world: simd_float4x4
        var cameraPosition: SIMD4<Float>
        let frontFacing: MTLWinding
    }

    private func prepare(
        world: simd_float4x4, clipFromWorld: simd_float4x4,
        cameraPosition: SIMD3<Float>, parameters: SIMD4<Float>
    ) throws -> PreparedDraw {
        let determinant = simd_determinant(world)
        guard determinant.isFinite, determinant != 0 else { throw Failure.transform }
        let normal = simd_transpose(simd_inverse(world))
        let clip = clipFromWorld * world
        guard Self.isFinite(clip), Self.isFinite(normal), Self.isFinite(parameters) else {
            throw Failure.transform
        }
        return PreparedDraw(
            clip: clip, normal: normal, parameters: parameters, world: world,
            cameraPosition: SIMD4(cameraPosition, 1), frontFacing: determinant > 0 ? .counterClockwise : .clockwise
        )
    }

    private func encode(
        _ prepared: PreparedDraw,
        into encoder: any MTLRenderCommandEncoder,
        shadowMap: DirectionalShadowMap?
    ) {
        var draw = prepared
        encoder.setRenderPipelineState(pipeline)
        encoder.setDepthStencilState(depthState)
        encoder.setFrontFacing(draw.frontFacing)
        encoder.setCullMode(.back)
        encoder.setVertexBuffer(vertices, offset: 0, index: 0)
        encoder.setVertexBytes(&draw.clip, length: MemoryLayout<simd_float4x4>.size, index: 1)
        encoder.setVertexBytes(&draw.normal, length: MemoryLayout<simd_float4x4>.size, index: 2)
        encoder.setVertexBytes(&draw.world, length: MemoryLayout<simd_float4x4>.size, index: 3)
        encoder.setFragmentBytes(&draw.parameters, length: MemoryLayout<SIMD4<Float>>.size, index: 0)
        if let colorTexture {
            encoder.setFragmentTexture(colorTexture, index: 0)
        }
        if let physicallyBased {
            var light = physicallyBased.lightParameters
            var settings = physicallyBased.settings
            encoder.setFragmentBytes(&light, length: MemoryLayout<SIMD4<Float>>.size, index: 1)
            encoder.setFragmentBytes(&settings, length: MemoryLayout<SIMD4<Float>>.size, index: 2)
            encoder.setFragmentBytes(&draw.cameraPosition, length: MemoryLayout<SIMD4<Float>>.size, index: 3)
        }
        if receivesShadows, let shadowMap {
            var clip = shadowMap.clipFromWorld
            var light = shadowMap.lightParameters
            var bias = shadowMap.bias
            encoder.setFragmentBytes(&clip, length: MemoryLayout<simd_float4x4>.size, index: 1)
            encoder.setFragmentBytes(&light, length: MemoryLayout<SIMD4<Float>>.size, index: 2)
            encoder.setFragmentBytes(&bias, length: MemoryLayout<Float>.size, index: 3)
            encoder.setFragmentTexture(shadowMap.texture, index: 1)
        }
        drawIndices(into: encoder)
    }

    private func drawIndices(into encoder: any MTLRenderCommandEncoder) {
        encoder.drawIndexedPrimitives(
            type: .triangle, indexCount: indexCount, indexType: .uint32, indexBuffer: indices, indexBufferOffset: 0
        )
    }

    private static func colorAttachment(
        in pass: MTLRenderPassDescriptor, device: any MTLDevice
    ) throws -> any MTLTexture {
        guard let color = pass.colorAttachments[0].texture,
              let depth = pass.depthAttachment.texture,
              color.device === device, depth.device === device,
              depth.pixelFormat == Self.depthPixelFormat,
              color.textureType == .type2D, depth.textureType == .type2D,
              color.width == depth.width, color.height == depth.height else {
            throw Failure.attachments
        }
        return color
    }

    private static func viewProjection(
        camera: PerspectiveCamera, cameraTransform: SceneTransform, color: any MTLTexture
    ) throws -> simd_float4x4 {
        let worldFromCamera = cameraTransform.matrix
        let determinant = simd_determinant(worldFromCamera)
        guard determinant.isFinite, determinant != 0 else { throw Failure.transform }
        let aspect = Float(color.width) / Float(color.height)
        let clipFromWorld = try camera.projection(aspectRatio: aspect) * simd_inverse(worldFromCamera)
        guard isFinite(clipFromWorld) else { throw Failure.transform }
        return clipFromWorld
    }

    private static func makeWhiteTexture(device: any MTLDevice) throws -> any MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm, width: 1, height: 1, mipmapped: false
        )
        descriptor.storageMode = .shared
        descriptor.usage = .shaderRead
        guard let texture = device.makeTexture(descriptor: descriptor) else {
            throw Failure.resource("white base color")
        }
        var white: UInt32 = .max
        withUnsafeBytes(of: &white) { bytes in
            if let address = bytes.baseAddress {
                texture.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: address, bytesPerRow: 4)
            }
        }
        return texture
    }

    private static func isColorTexture(_ texture: any MTLTexture) -> Bool {
        guard texture.textureType == .type2D, !texture.isFramebufferOnly,
              texture.usage.isEmpty || texture.usage.contains(.shaderRead) else { return false }
        switch texture.pixelFormat {
        case .rgba8Unorm, .rgba8Unorm_srgb, .bgra8Unorm, .bgra8Unorm_srgb, .rgba16Float:
            return true
        default:
            return false
        }
    }

    private static func isFinite(_ value: SIMD4<Float>) -> Bool {
        value.x.isFinite && value.y.isFinite && value.z.isFinite && value.w.isFinite
    }

    private static func isFinite(_ matrix: simd_float4x4) -> Bool {
        let (x, y, z, w) = matrix.columns
        return isFinite(x) && isFinite(y) && isFinite(z) && isFinite(w)
    }

    private static func function(_ name: String, in library: any MTLLibrary) throws -> any MTLFunction {
        guard let function = library.makeFunction(name: name) else { throw Failure.function(name) }
        return function
    }

    private static func makePipeline(
        device: any MTLDevice, descriptor: MTLRenderPipelineDescriptor
    ) throws -> any MTLRenderPipelineState {
        do {
            return try device.makeRenderPipelineState(descriptor: descriptor)
        } catch {
            throw Failure.pipeline(error.localizedDescription)
        }
    }

    private static func makeBuffer<T>(_ values: [T], on device: any MTLDevice, label: String) throws -> any MTLBuffer {
        let buffer = values.withUnsafeBytes { bytes in
            bytes.baseAddress.flatMap { device.makeBuffer(bytes: $0, length: bytes.count, options: .storageModeShared) }
        }
        guard let buffer else { throw Failure.resource(label) }
        buffer.label = label
        return buffer
    }

    public enum Failure: LocalizedError, Equatable {
        case library(String)
        case function(String)
        case pipeline(String)
        case fragmentBindings(String)
        case resource(String)
        case wrongDevice
        case colorTexture
        case shadowMap
        case attachments
        case depthMode
        case viewport
        case transform
        case encoder

        public var errorDescription: String? {
            switch self {
            case .library(let message): "Could not load Frostfield’s shader library: \(message)"
            case .function(let name): "The shader library does not contain \(name)."
            case .pipeline(let message): "Could not create the mesh pipeline: \(message)"
            case .fragmentBindings(let name): "\(name) must bind one read-only float4 at fragment buffer 0."
            case .resource(let name): "Metal could not allocate \(name)."
            case .wrongDevice: "The supplied Metal object belongs to a different device."
            case .colorTexture: "Use a shader-readable 2D RGBA or BGRA color texture."
            case .shadowMap: "A shadowed Lambert material needs a directional shadow map on its scene graph."
            case .attachments: "Use matching single-sample color and depth textures for the mesh pass."
            case .depthMode: "Prepare each mesh with the depth mode used by the render pass."
            case .viewport: "The viewport must fit within the color attachment and use increasing depth values in zero to one."
            case .transform: "The mesh and camera transforms must be finite and invertible, with finite material parameters."
            case .encoder: "Metal could not create a mesh render encoder."
            }
        }
    }
}

/// The nearest front-facing mesh intersection in a scene graph.
public struct SceneHit {
    public let nodeID: UUID
    public let intersection: MeshRayHit
}

public extension SceneGraph {
    /// Picks a mesh at normalized window coordinates with a top-left origin.
    /// A hit must lie between the camera's clip planes. Equal distances use
    /// the first mesh in depth-first order, matching the depth test.
    func pick(at normalized: SIMD2<Float>, aspectRatio: Float) throws -> SceneHit? {
        let ray = try camera.ray(at: normalized, aspectRatio: aspectRatio, cameraTransform: cameraTransform)
        var nearest: SceneHit?
        for node in try resolve() {
            guard let mesh = node.mesh,
                  let intersection = try mesh.geometry.intersection(ray: ray, localToWorld: node.worldTransform) else {
                continue
            }
            if let nearest, intersection.distance >= nearest.intersection.distance { continue }
            nearest = SceneHit(nodeID: node.id, intersection: intersection)
        }
        return nearest
    }

    /// Encodes all mesh nodes in one render pass without submitting the command
    /// buffer. The meshes share the pass's color and depth targets. A graph
    /// with no mesh nodes still applies the pass's load and store actions.
    func encode(
        pass: MTLRenderPassDescriptor,
        commandBuffer: any MTLCommandBuffer,
        shadowMap: DirectionalShadowMap? = nil
    ) throws {
        try MeshRenderer.encode(self, pass: pass, commandBuffer: commandBuffer, shadowMap: shadowMap)
    }

    /// Encodes a view using a caller-supplied Metal projection and camera position.
    /// Supply a world-to-clip matrix whose depth mapping matches the prepared meshes.
    /// Clear depth to 0 for reversed depth or to 1 for forward depth. Use a separate
    /// render pass for each view. A nil viewport covers the entire attachment.
    func encode(
        pass: MTLRenderPassDescriptor,
        commandBuffer: any MTLCommandBuffer,
        clipFromWorld: simd_float4x4,
        cameraPosition: SIMD3<Float>,
        viewport: MTLViewport? = nil,
        depthMode: MeshDepthMode = .forward,
        shadowMap: DirectionalShadowMap? = nil
    ) throws {
        try MeshRenderer.encode(
            self, pass: pass, commandBuffer: commandBuffer, shadowMap: shadowMap,
            view: (clipFromWorld, cameraPosition), viewport: viewport, depthMode: depthMode
        )
    }
}

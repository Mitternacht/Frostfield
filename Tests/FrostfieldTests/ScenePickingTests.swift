import Frostfield
import Testing
import simd

struct ScenePickingTests {
    @Test
    func `Camera ray maps the top-left pixel through both clip planes`() throws {
        let camera = try PerspectiveCamera(verticalFieldOfView: .pi / 2, near: 1, far: 5)
        let ray = try camera.ray(at: .zero, aspectRatio: 2)
        #expect(simd_length(ray.origin - SIMD3<Float>(-2, 1, -1)) < 1e-5)
        #expect(abs(simd_length(ray.direction) - 1) < 1e-6)
        let end = ray.origin + ray.direction * ray.maximumDistance
        #expect(simd_length(end - SIMD3<Float>(-10, 5, -5)) < 1e-5)
    }

    @Test
    func `Camera transform moves and scales the near-to-far ray`() throws {
        let camera = try PerspectiveCamera(verticalFieldOfView: .pi / 3, near: 1, far: 5)
        let transform = SceneTransform(
            translation: SIMD3(1, 2, 3),
            rotation: simd_quatf(angle: .pi / 2, axis: SIMD3(0, 1, 0)),
            scale: SIMD3(1, 1, 2)
        )
        let ray = try camera.ray(at: SIMD2(0.5, 0.5), aspectRatio: 1, cameraTransform: transform)
        #expect(simd_length(ray.origin - SIMD3<Float>(-1, 2, 3)) < 1e-5)
        #expect(simd_length(ray.direction - SIMD3<Float>(-1, 0, 0)) < 1e-5)
        #expect(abs(ray.maximumDistance - 8) < 1e-5)
    }

    @Test
    func `Ray validates inputs and normalizes even large directions`() throws {
        let ray = try SceneRay(origin: .zero, direction: SIMD3(.greatestFiniteMagnitude, .greatestFiniteMagnitude, 0))
        #expect(abs(simd_length(ray.direction) - 1) < 1e-6)
        #expect(ray.maximumDistance == .infinity)
        #expect(throws: ScenePickingError.invalidOrigin) {
            try SceneRay(origin: SIMD3(.nan, 0, 0), direction: SIMD3(0, 0, -1))
        }
        #expect(throws: ScenePickingError.invalidDirection) {
            try SceneRay(origin: .zero, direction: .zero)
        }
        #expect(throws: ScenePickingError.invalidMaximumDistance) {
            try SceneRay(origin: .zero, direction: SIMD3(0, 0, -1), maximumDistance: -1)
        }

        let camera = try PerspectiveCamera(verticalFieldOfView: .pi / 3, near: 1, far: 5)
        #expect(throws: ScenePickingError.invalidNormalizedPoint) {
            try camera.ray(at: SIMD2(1.1, 0.5), aspectRatio: 1)
        }
        #expect(throws: PerspectiveCamera.ValidationError.invalidAspectRatio) {
            try camera.ray(at: SIMD2(0.5, 0.5), aspectRatio: 0)
        }
    }

    @Test
    func `Nearest front triangle wins and equal distances keep the first index`() throws {
        let vertices = [
            SIMD3<Float>(0, 0, 0), SIMD3<Float>(1, 0, 0), SIMD3<Float>(0, 1, 0),
            SIMD3<Float>(0, 0, 1), SIMD3<Float>(1, 0, 1), SIMD3<Float>(0, 1, 1),
        ].map { MeshVertex(position: $0, normal: SIMD3(0, 0, 1)) }
        let mesh = try MeshGeometry(vertices: vertices, indices: [0, 0, 0, 0, 1, 2, 3, 4, 5, 3, 4, 5])
        let ray = try SceneRay(origin: SIMD3(0.25, 0.25, 3), direction: SIMD3(0, 0, -1))
        let hit = try #require(try mesh.intersection(ray: ray, localToWorld: matrix_identity_float4x4))
        #expect(hit.triangleIndex == 2)
        #expect(hit.distance == 2)
        #expect(hit.position == SIMD3<Float>(0.25, 0.25, 1))
    }

    @Test
    func `Mirrored nonuniform scale preserves the front face and world distance`() throws {
        let mesh = try MeshGeometry(
            vertices: [SIMD3<Float>(0, 0, 0), SIMD3<Float>(1, 0, 0), SIMD3<Float>(0, 1, 0)].map {
                MeshVertex(position: $0, normal: SIMD3(0, 0, 1))
            },
            indices: [0, 1, 2]
        )
        let model = SceneTransform(translation: SIMD3(2, 1, -2), scale: SIMD3(-2, 3, 0.5)).matrix
        let origin = SIMD3<Float>(1.5, 1.75, 1)
        let front = try SceneRay(origin: origin, direction: SIMD3(0, 0, -2), maximumDistance: 3)
        let hit = try #require(try mesh.intersection(ray: front, localToWorld: model))
        #expect(hit.distance == 3)
        #expect(hit.position == SIMD3<Float>(1.5, 1.75, -2))

        let short = try SceneRay(origin: origin, direction: front.direction, maximumDistance: 2.99)
        #expect(try mesh.intersection(ray: short, localToWorld: model) == nil)
        let back = try SceneRay(origin: SIMD3(1.5, 1.75, -3), direction: SIMD3(0, 0, 1))
        #expect(try mesh.intersection(ray: back, localToWorld: model) == nil)
        #expect(throws: ScenePickingError.invalidTransform) {
            try mesh.intersection(ray: front, localToWorld: SceneTransform(scale: SIMD3(1, 0, 1)).matrix)
        }
    }
}

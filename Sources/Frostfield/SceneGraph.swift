import Foundation
import simd

/// One object or transform group in a scene hierarchy.
public struct SceneNode: Identifiable {
    public let id: UUID
    public var transform: SceneTransform
    public var mesh: MeshRenderer?
    public var materialParameters: SIMD4<Float>
    public var children: [SceneNode]
    public var castsShadow: Bool

    public init(
        id: UUID = UUID(),
        transform: SceneTransform = SceneTransform(),
        mesh: MeshRenderer? = nil,
        materialParameters: SIMD4<Float> = SIMD4(repeating: 1),
        children: [SceneNode] = [],
        castsShadow: Bool = true
    ) {
        self.id = id
        self.transform = transform
        self.mesh = mesh
        self.materialParameters = materialParameters
        self.children = children
        self.castsShadow = castsShadow
    }
}

/// A node's resolved draw data, including transform-only groups.
public struct ResolvedSceneNode: Identifiable {
    public let id: UUID
    public let worldTransform: simd_float4x4
    public let mesh: MeshRenderer?
    public let materialParameters: SIMD4<Float>
    public let castsShadow: Bool
}

/// A forest of scene nodes and the camera used to view it.
public struct SceneGraph {
    public var roots: [SceneNode]
    public var camera: PerspectiveCamera
    public var cameraTransform: SceneTransform

    public init(
        roots: [SceneNode],
        camera: PerspectiveCamera,
        cameraTransform: SceneTransform = SceneTransform()
    ) {
        self.roots = roots
        self.camera = camera
        self.cameraTransform = cameraTransform
    }

    /// Resolves parents before their children and preserves the supplied sibling order.
    public func resolve() throws -> [ResolvedSceneNode] {
        var pending = roots.reversed().map { (node: $0, parent: matrix_identity_float4x4) }
        var seen = Set<UUID>()
        var resolved: [ResolvedSceneNode] = []

        while let (node, parent) = pending.popLast() {
            guard seen.insert(node.id).inserted else { throw ValidationError.duplicateID(node.id) }
            let rotationLength = simd_length_squared(node.transform.rotation.vector)
            let local = node.transform.matrix
            guard abs(rotationLength - 1) <= 0.0001, Self.isInvertible(local) else {
                throw ValidationError.invalidLocalTransform(node.id)
            }

            let world = parent * local
            guard Self.isInvertible(world) else { throw ValidationError.invalidWorldTransform(node.id) }
            resolved.append(ResolvedSceneNode(
                id: node.id,
                worldTransform: world,
                mesh: node.mesh,
                materialParameters: node.materialParameters,
                castsShadow: node.castsShadow
            ))

            for child in node.children.reversed() {
                pending.append((node: child, parent: world))
            }
        }

        return resolved
    }

    private static func isInvertible(_ matrix: simd_float4x4) -> Bool {
        guard isFinite(matrix) else { return false }
        let determinant = simd_determinant(matrix)
        return determinant.isFinite && determinant != 0 && isFinite(simd_inverse(matrix))
    }

    private static func isFinite(_ matrix: simd_float4x4) -> Bool {
        func isFinite(_ column: SIMD4<Float>) -> Bool {
            column.x.isFinite && column.y.isFinite && column.z.isFinite && column.w.isFinite
        }

        let (x, y, z, w) = matrix.columns
        return isFinite(x) && isFinite(y) && isFinite(z) && isFinite(w)
    }

    public enum ValidationError: LocalizedError, Equatable {
        case duplicateID(UUID)
        case invalidLocalTransform(UUID)
        case invalidWorldTransform(UUID)

        public var errorDescription: String? {
            switch self {
            case .duplicateID(let id):
                "Scene node \(id) appears more than once."
            case .invalidLocalTransform(let id):
                "Scene node \(id) needs a finite, invertible local transform with a unit rotation."
            case .invalidWorldTransform(let id):
                "The composed world transform for scene node \(id) must be finite and invertible."
            }
        }
    }
}

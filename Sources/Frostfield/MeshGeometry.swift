import Foundation
import simd

/// A position, surface normal, and normalized top-left texture coordinates.
public struct MeshVertex {
    public let position: SIMD3<Float>
    public let normal: SIMD3<Float>
    public let textureCoordinate: SIMD2<Float>

    public init(position: SIMD3<Float>, normal: SIMD3<Float>, textureCoordinate: SIMD2<Float> = .zero) {
        self.position = position
        self.normal = normal
        self.textureCoordinate = textureCoordinate
    }
}

/// Indexed triangles in a right-handed coordinate system.
public struct MeshGeometry {
    public let vertices: [MeshVertex]
    /// Each group of three indices is a counterclockwise triangle viewed from its front.
    public let indices: [UInt32]

    public init(vertices: [MeshVertex], indices: [UInt32]) throws {
        guard !vertices.isEmpty else { throw ValidationError.emptyVertices }
        guard !indices.isEmpty, indices.count.isMultiple(of: 3) else {
            throw ValidationError.invalidTriangleIndexCount
        }

        for (index, vertex) in vertices.enumerated() {
            guard Self.isFinite(vertex.position), Self.isFinite(vertex.normal), vertex.normal != .zero,
                  vertex.textureCoordinate.x.isFinite, vertex.textureCoordinate.y.isFinite else {
                throw ValidationError.invalidVertex(index)
            }
        }

        if let invalidIndex = indices.first(where: { Int($0) >= vertices.count }) {
            throw ValidationError.indexOutOfBounds(invalidIndex)
        }

        self.init(validatedVertices: vertices, indices: indices)
    }

    private init(validatedVertices: [MeshVertex], indices: [UInt32]) {
        vertices = validatedVertices
        self.indices = indices
    }

    /// A unit cube centered at the origin with a separate normal for each face.
    public static func cube() -> MeshGeometry {
        // Each right/up pair has a cross product that points out of the cube.
        let faces: [(normal: SIMD3<Float>, right: SIMD3<Float>, up: SIMD3<Float>)] = [
            (SIMD3(1, 0, 0), SIMD3(0, 0, -1), SIMD3(0, 1, 0)),
            (SIMD3(-1, 0, 0), SIMD3(0, 0, 1), SIMD3(0, 1, 0)),
            (SIMD3(0, 1, 0), SIMD3(1, 0, 0), SIMD3(0, 0, -1)),
            (SIMD3(0, -1, 0), SIMD3(1, 0, 0), SIMD3(0, 0, 1)),
            (SIMD3(0, 0, 1), SIMD3(1, 0, 0), SIMD3(0, 1, 0)),
            (SIMD3(0, 0, -1), SIMD3(-1, 0, 0), SIMD3(0, 1, 0)),
        ]

        var vertices: [MeshVertex] = []
        var indices: [UInt32] = []
        for (normal, right, up) in faces {
            let center = normal * 0.5
            let halfRight = right * 0.5
            let halfUp = up * 0.5
            let base = UInt32(vertices.count)

            vertices.append(MeshVertex(position: center - halfRight - halfUp, normal: normal, textureCoordinate: SIMD2(0, 1)))
            vertices.append(MeshVertex(position: center + halfRight - halfUp, normal: normal, textureCoordinate: SIMD2(1, 1)))
            vertices.append(MeshVertex(position: center + halfRight + halfUp, normal: normal, textureCoordinate: SIMD2(1, 0)))
            vertices.append(MeshVertex(position: center - halfRight + halfUp, normal: normal, textureCoordinate: SIMD2(0, 0)))
            indices += [base, base + 1, base + 2, base, base + 2, base + 3]
        }

        return MeshGeometry(validatedVertices: vertices, indices: indices)
    }

    private static func isFinite(_ value: SIMD3<Float>) -> Bool {
        value.x.isFinite && value.y.isFinite && value.z.isFinite
    }

    public enum ValidationError: LocalizedError, Equatable {
        case emptyVertices
        case invalidTriangleIndexCount
        case invalidVertex(Int)
        case indexOutOfBounds(UInt32)

        public var errorDescription: String? {
            switch self {
            case .emptyVertices:
                "A mesh must contain at least one vertex."
            case .invalidTriangleIndexCount:
                "A mesh must contain at least one triangle and three indices per triangle."
            case .invalidVertex(let index):
                "Mesh vertex \(index) must have finite position and texture coordinates and a finite, nonzero normal."
            case .indexOutOfBounds(let index):
                "Mesh index \(index) is outside the vertex array."
            }
        }
    }
}

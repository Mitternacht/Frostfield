import Foundation
import simd

/// A world-space ray measured from its origin along a unit direction.
public struct SceneRay: Equatable, Sendable {
    public let origin: SIMD3<Float>
    public let direction: SIMD3<Float>
    public let maximumDistance: Float

    /// The maximum distance is inclusive. Use infinity for an unbounded ray.
    public init(
        origin: SIMD3<Float>,
        direction: SIMD3<Float>,
        maximumDistance: Float = .infinity
    ) throws {
        guard isFinite(origin) else { throw ScenePickingError.invalidOrigin }
        guard isFinite(direction), direction != .zero else { throw ScenePickingError.invalidDirection }
        guard maximumDistance >= 0 else { throw ScenePickingError.invalidMaximumDistance }
        self.origin = origin
        self.direction = floatVector(simd_normalize(doubleVector(direction)))
        self.maximumDistance = maximumDistance
    }
}

/// The nearest front-facing triangle hit in world space.
public struct MeshRayHit: Equatable, Sendable {
    public let distance: Float
    public let position: SIMD3<Float>
    /// Zero-based triangle index, counting groups of three indices.
    public let triangleIndex: Int
}

public enum ScenePickingError: LocalizedError, Equatable {
    case invalidOrigin
    case invalidDirection
    case invalidMaximumDistance
    case invalidNormalizedPoint
    case invalidTransform
    case unrepresentableResult

    public var errorDescription: String? {
        switch self {
        case .invalidOrigin: "A picking ray needs a finite origin."
        case .invalidDirection: "A picking ray needs a finite, nonzero direction."
        case .invalidMaximumDistance: "A picking ray's maximum distance must be nonnegative."
        case .invalidNormalizedPoint: "A picking point must lie inside the normalized drawable."
        case .invalidTransform: "Picking needs a finite, invertible affine transform."
        case .unrepresentableResult: "The picking result is outside the representable world coordinates."
        }
    }
}

extension PerspectiveCamera {
    /// Creates a ray through the drawable, starting at the near plane and ending
    /// at the far plane. Normalized (0, 0) is the top-left and (1, 1) the bottom-right.
    public func ray(
        at normalized: SIMD2<Float>,
        aspectRatio: Float,
        cameraTransform: SceneTransform = .init()
    ) throws -> SceneRay {
        guard (0...1).contains(normalized.x), (0...1).contains(normalized.y) else {
            throw ScenePickingError.invalidNormalizedPoint
        }

        let projection = try projection(aspectRatio: aspectRatio)
        let transform = try PickingAffine(cameraTransform.matrix)
        // At camera-space z = -1, undo the projection's horizontal and vertical scales.
        let cameraStep = SIMD3<Double>(
            (2 * Double(normalized.x) - 1) / Double(projection.columns.0.x),
            (1 - 2 * Double(normalized.y)) / Double(projection.columns.1.y),
            -1
        )
        let worldStep = transform.linear * cameraStep
        let worldStepLength = simd_length(worldStep)
        let origin = floatVector(transform.translation + worldStep * Double(near))
        let length = Float(worldStepLength * (Double(far) - Double(near)))
        guard isFinite(origin), length.isFinite, length > 0 else {
            throw ScenePickingError.unrepresentableResult
        }

        return try SceneRay(
            origin: origin, direction: floatVector(worldStep / worldStepLength), maximumDistance: length
        )
    }
}

extension MeshGeometry {
    /// Finds the nearest front-facing indexed triangle. Mirrored transforms
    /// preserve the mesh's original front face. Equal distances prefer the lower
    /// triangle index. Degenerate triangles are ignored.
    public func intersection(ray: SceneRay, localToWorld: simd_float4x4) throws -> MeshRayHit? {
        let transform = try PickingAffine(localToWorld)
        let inverse = simd_inverse(transform.linear)
        let worldOrigin = doubleVector(ray.origin)
        let worldDirection = simd_normalize(doubleVector(ray.direction))
        let localOrigin = inverse * (worldOrigin - transform.translation)
        // Keep this direction unnormalized to preserve the world-space ray parameter.
        let localDirection = inverse * worldDirection

        var closestDistance = Double(ray.maximumDistance)
        var closestTriangle: Int?
        for offset in stride(from: 0, to: indices.count, by: 3) {
            let a = doubleVector(vertices[Int(indices[offset])].position)
            let edgeAB = doubleVector(vertices[Int(indices[offset + 1])].position) - a
            let edgeAC = doubleVector(vertices[Int(indices[offset + 2])].position) - a

            // One-sided Möller–Trumbore in local space. A positive determinant
            // selects the CCW front face before the model's transform is applied.
            let normal = simd_cross(edgeAB, edgeAC)
            let determinant = -simd_dot(localDirection, normal)
            guard determinant > 0 else { continue }
            let fromA = localOrigin - a
            let u = simd_dot(fromA, simd_cross(localDirection, edgeAC))
            guard u >= 0, u <= determinant else { continue }
            let q = simd_cross(fromA, edgeAB)
            let v = simd_dot(localDirection, q)
            guard v >= 0, u + v <= determinant else { continue }

            let distance = simd_dot(edgeAC, q) / determinant
            guard distance.isFinite, distance >= 0, distance <= closestDistance,
                  closestTriangle == nil || distance < closestDistance else { continue }
            closestDistance = distance
            closestTriangle = offset / 3
        }

        guard let closestTriangle else { return nil }
        let distance = Float(closestDistance)
        let position = floatVector(worldOrigin + worldDirection * closestDistance)
        guard distance.isFinite, isFinite(position) else { throw ScenePickingError.unrepresentableResult }
        return MeshRayHit(distance: distance, position: position, triangleIndex: closestTriangle)
    }
}

private struct PickingAffine {
    let linear: simd_double3x3
    let translation: SIMD3<Double>

    init(_ matrix: simd_float4x4) throws {
        let (x, y, z, w) = matrix.columns
        guard x.w == 0, y.w == 0, z.w == 0, w.w == 1 else {
            throw ScenePickingError.invalidTransform
        }
        let basisX = SIMD3(x.x, x.y, x.z)
        let basisY = SIMD3(y.x, y.y, y.z)
        let basisZ = SIMD3(z.x, z.y, z.z)
        let offset = SIMD3(w.x, w.y, w.z)
        guard isFinite(basisX), isFinite(basisY), isFinite(basisZ), isFinite(offset) else {
            throw ScenePickingError.invalidTransform
        }
        let linear = simd_double3x3(columns: (doubleVector(basisX), doubleVector(basisY), doubleVector(basisZ)))
        let determinant = simd_determinant(linear)
        guard determinant.isFinite, determinant != 0 else { throw ScenePickingError.invalidTransform }
        self.linear = linear
        translation = doubleVector(offset)
    }
}

private func isFinite(_ value: SIMD3<Float>) -> Bool {
    value.x.isFinite && value.y.isFinite && value.z.isFinite
}

private func doubleVector(_ value: SIMD3<Float>) -> SIMD3<Double> {
    SIMD3(Double(value.x), Double(value.y), Double(value.z))
}

private func floatVector(_ value: SIMD3<Double>) -> SIMD3<Float> {
    SIMD3(Float(value.x), Float(value.y), Float(value.z))
}

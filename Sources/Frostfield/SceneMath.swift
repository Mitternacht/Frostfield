import Foundation
import simd

/// A local-to-world transform for right-handed coordinates and column vectors.
public struct SceneTransform {
    public var translation: SIMD3<Float>
    /// The unit quaternion that rotates the scaled point.
    public var rotation: simd_quatf
    public var scale: SIMD3<Float>

    public init(
        translation: SIMD3<Float> = .zero,
        rotation: simd_quatf = simd_quatf(angle: 0, axis: SIMD3<Float>(0, 1, 0)),
        scale: SIMD3<Float> = SIMD3<Float>(repeating: 1)
    ) {
        self.translation = translation
        self.rotation = rotation
        self.scale = scale
    }

    /// A column-major matrix that applies scale, rotation, then translation.
    public var matrix: simd_float4x4 {
        var result = simd_float4x4(rotation)
        result.columns.0 *= scale.x
        result.columns.1 *= scale.y
        result.columns.2 *= scale.z
        result.columns.3 = SIMD4<Float>(translation, 1)
        return result
    }
}

/// A right-handed perspective camera with a negative Z viewing direction.
public struct PerspectiveCamera {
    public let verticalFieldOfView: Float
    public let near: Float
    public let far: Float

    /// The field of view is in radians. Clip distances are positive world units.
    public init(verticalFieldOfView: Float, near: Float, far: Float) throws {
        guard verticalFieldOfView.isFinite, verticalFieldOfView > 0, verticalFieldOfView < .pi else {
            throw ValidationError.invalidFieldOfView
        }
        guard near.isFinite, far.isFinite, near > 0, far > near else {
            throw ValidationError.invalidClippingPlanes
        }

        self.verticalFieldOfView = verticalFieldOfView
        self.near = near
        self.far = far
    }

    /// Maps the camera-space clip planes to Metal depth values zero and one.
    /// The aspect ratio is the drawable width divided by its height.
    public func projection(aspectRatio: Float) throws -> simd_float4x4 {
        guard aspectRatio.isFinite, aspectRatio > 0 else {
            throw ValidationError.invalidAspectRatio
        }

        let verticalScale = 1 / tan(Double(verticalFieldOfView) / 2)
        let depthScale = Double(far) / (Double(near) - Double(far))
        let x = Float(verticalScale / Double(aspectRatio))
        let y = Float(verticalScale)
        let z = Float(depthScale)
        let offset = Float(Double(near) * depthScale)

        guard x.isFinite, y.isFinite, z.isFinite, offset.isFinite, x > 0, y > 0 else {
            throw ValidationError.unrepresentableProjection
        }

        return simd_float4x4(columns: (
            SIMD4<Float>(x, 0, 0, 0),
            SIMD4<Float>(0, y, 0, 0),
            SIMD4<Float>(0, 0, z, -1),
            SIMD4<Float>(0, 0, offset, 0)
        ))
    }

    public enum ValidationError: LocalizedError, Equatable {
        case invalidFieldOfView
        case invalidClippingPlanes
        case invalidAspectRatio
        case unrepresentableProjection

        public var errorDescription: String? {
            switch self {
            case .invalidFieldOfView:
                "The vertical field of view must be between zero and pi radians."
            case .invalidClippingPlanes:
                "Clip distances must be finite, with zero < near < far."
            case .invalidAspectRatio:
                "The drawable aspect ratio must be positive and finite."
            case .unrepresentableProjection:
                "The camera and aspect ratio exceed the precision of a Float projection matrix."
            }
        }
    }
}

import Foundation
import Metal
import simd

/// A metallic-roughness surface with one directional light and a constant ambient fill.
public struct PhysicallyBasedMaterial {
    /// A straight-alpha color texture. Metal decodes sRGB texture formats when sampling.
    /// Without a texture, the material uses the scene tint.
    public let baseColorTexture: (any MTLTexture)?
    package let lightParameters: SIMD4<Float>
    package let settings: SIMD4<Float>

    /// Metallic and perceptual roughness range from zero to one. Intensities are
    /// nonnegative linear values. The light direction points from the surface to the light.
    public init(
        baseColorTexture: (any MTLTexture)? = nil,
        metallic: Float = 0,
        roughness: Float = 0.5,
        directionToLight: SIMD3<Float> = SIMD3(0, 1, 1),
        lightIntensity: Float = 1,
        ambientIntensity: Float = 0.12
    ) throws {
        guard (0...1).contains(metallic) else { throw Failure.invalidMetallic }
        guard (0...1).contains(roughness) else { throw Failure.invalidRoughness }
        guard directionToLight.x.isFinite, directionToLight.y.isFinite, directionToLight.z.isFinite else {
            throw Failure.invalidDirection
        }
        let scale = max(abs(directionToLight.x), abs(directionToLight.y), abs(directionToLight.z))
        guard scale > 0 else { throw Failure.invalidDirection }
        guard lightIntensity.isFinite, lightIntensity >= 0 else { throw Failure.invalidLightIntensity }
        guard ambientIntensity.isFinite, ambientIntensity >= 0 else { throw Failure.invalidAmbientIntensity }

        self.baseColorTexture = baseColorTexture
        // Scale before normalizing so finite vectors near Float's limits do not overflow or underflow.
        lightParameters = SIMD4(simd_normalize(directionToLight / scale), lightIntensity)
        settings = SIMD4(roughness, metallic, ambientIntensity, 0)
    }

    public enum Failure: LocalizedError, Equatable {
        case invalidMetallic
        case invalidRoughness
        case invalidDirection
        case invalidLightIntensity
        case invalidAmbientIntensity

        public var errorDescription: String? {
            switch self {
            case .invalidMetallic: "Metallic must be between zero and one."
            case .invalidRoughness: "Roughness must be between zero and one."
            case .invalidDirection: "The direction to the light must be finite and nonzero."
            case .invalidLightIntensity: "The light intensity must be finite and nonnegative."
            case .invalidAmbientIntensity: "The ambient intensity must be finite and nonnegative."
            }
        }
    }
}

import CoreGraphics
import Foundation
import ImageIO
import Metal

/// Loads the first image from encoded data as a single-level sRGB color texture.
/// Rows start at the top left after applying image orientation. RGB samples are
/// linear in the shader, with straight alpha. Fully transparent pixels have zero RGB.
public struct TextureLoader {
    private let device: any MTLDevice

    private static let maxEncodedBytes = 64 * 1_024 * 1_024
    private static let maxDimension = 8_192
    private static let maxPixels = 16_777_216

    public init(device: any MTLDevice) {
        self.device = device
    }

    /// Loads a regular local file. The caller supplies any required sandbox access.
    public func load(contentsOf url: URL) throws -> any MTLTexture {
        guard url.isFileURL else { throw Failure.localFileRequired }

        let data: Data
        do {
            data = try Self.readLocalFile(url)
        } catch let failure as Failure {
            throw failure
        } catch {
            throw Failure.fileRead(error.localizedDescription)
        }
        return try load(data: data)
    }

    /// Loads up to 64 MiB of encoded image data. The decoded image may be at most
    /// 8192 pixels per side and 16,777,216 pixels in total.
    public func load(data: Data) throws -> any MTLTexture {
        guard data.count <= Self.maxEncodedBytes else { throw Failure.inputTooLarge }
        let sourceOptions = [kCGImageSourceShouldCache: false] as CFDictionary
        guard let source = CGImageSourceCreateWithData(data as CFData, sourceOptions),
              CGImageSourceGetCount(source) > 0,
              let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, sourceOptions) as? [String: Any],
              let width = properties[kCGImagePropertyPixelWidth as String] as? Int,
              let height = properties[kCGImagePropertyPixelHeight as String] as? Int else {
            throw Failure.invalidImage
        }
        try Self.validate(width: width, height: height)

        // Force a decode from the full image so an embedded preview cannot replace it.
        let decodeOptions: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: max(width, height),
            kCGImageSourceShouldCacheImmediately: true,
        ]
        guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, decodeOptions as CFDictionary) else {
            throw Failure.invalidImage
        }
        try Self.validate(width: image.width, height: image.height)
        return try makeTexture(from: image)
    }

    private static func readLocalFile(_ url: URL) throws -> Data {
        let values = try url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
        guard values.isRegularFile == true else { throw Failure.localFileRequired }
        if let size = values.fileSize, size > maxEncodedBytes {
            throw Failure.inputTooLarge
        }

        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }

        var data = Data()
        // Read at most one extra byte so a file changed after the metadata check
        // cannot exceed the allocation bound.
        while data.count <= maxEncodedBytes {
            let remaining = maxEncodedBytes + 1 - data.count
            guard let chunk = try file.read(upToCount: min(remaining, 1_024 * 1_024)),
                  !chunk.isEmpty else { break }
            data.append(chunk)
        }
        guard data.count <= maxEncodedBytes else { throw Failure.inputTooLarge }
        return data
    }

    private static func validate(width: Int, height: Int) throws {
        guard width > 0, height > 0,
              width <= maxDimension, height <= maxDimension,
              width <= maxPixels / height else {
            throw Failure.imageDimensions(width: width, height: height)
        }
    }

    private func makeTexture(from image: CGImage) throws -> any MTLTexture {
        let width = image.width
        let height = image.height
        let rowBytes = width * 4
        var pixels = [UInt8](repeating: 0, count: rowBytes * height)
        return try pixels.withUnsafeMutableBytes { raw in
            guard let address = raw.baseAddress,
                  let sRGB = CGColorSpace(name: CGColorSpace.sRGB),
                  let context = CGContext(
                    data: address, width: width, height: height, bitsPerComponent: 8,
                    bytesPerRow: rowBytes, space: sRGB,
                    bitmapInfo: CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue
                  ) else {
                throw Failure.colorConversion
            }

            context.setBlendMode(.copy)
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))

            // Core Graphics draws into premultiplied RGBA. Undo that in the
            // encoded component space before Metal performs sRGB sampling.
            for index in stride(from: 0, to: raw.count, by: 4) {
                let alpha = Int(raw[index + 3])
                if alpha == 0 {
                    raw[index] = 0
                    raw[index + 1] = 0
                    raw[index + 2] = 0
                } else if alpha < 255 {
                    for channel in index..<(index + 3) {
                        raw[channel] = UInt8(min(255, (Int(raw[channel]) * 255 + alpha / 2) / alpha))
                    }
                }
            }

            let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rgba8Unorm_srgb, width: width, height: height, mipmapped: false
            )
            descriptor.storageMode = .shared
            descriptor.usage = .shaderRead
            guard let texture = device.makeTexture(descriptor: descriptor) else {
                throw Failure.textureAllocation(width: width, height: height)
            }
            texture.replace(
                region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0,
                withBytes: address, bytesPerRow: rowBytes
            )
            return texture
        }
    }

    public enum Failure: LocalizedError, Equatable {
        case localFileRequired
        case fileRead(String)
        case inputTooLarge
        case invalidImage
        case imageDimensions(width: Int, height: Int)
        case colorConversion
        case textureAllocation(width: Int, height: Int)

        public var errorDescription: String? {
            switch self {
            case .localFileRequired: "A texture URL must point to a regular local file."
            case .fileRead(let detail): "Could not read the texture file. \(detail)"
            case .inputTooLarge: "The encoded texture exceeds the 64 MiB limit."
            case .invalidImage: "Could not decode an image from the texture data."
            case .imageDimensions(let width, let height):
                "Texture dimensions \(width) × \(height) exceed the supported limits."
            case .colorConversion: "Could not convert the texture to sRGB color."
            case .textureAllocation(let width, let height):
                "Metal could not allocate a \(width) × \(height) texture."
            }
        }
    }
}

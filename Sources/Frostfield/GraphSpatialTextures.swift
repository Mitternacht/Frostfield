import Metal

/// Eight-slot graph texture bindings. A cube or volume slot keeps a matching 2D stand-in
/// so the flat array index still matches the graph slot.
enum GraphSpatialTextures {
    private static let standInLock = NSLock()
    nonisolated(unsafe) private static var cachedStandIns: [ObjectIdentifier: StandIns] = [:]

    struct Bound {
        var flat: [any MTLTexture]
        var cubes: [any MTLTexture]
        var volumes: [any MTLTexture]
    }

    private struct StandIns {
        var flat: any MTLTexture
        var cube: any MTLTexture
        var volume: any MTLTexture
    }

    static func padded(_ textures: [any MTLTexture], device: any MTLDevice) -> Bound {
        let standIn = standIns(on: device)
        var flat: [any MTLTexture] = []
        var cubes: [any MTLTexture] = []
        var volumes: [any MTLTexture] = []
        for texture in textures.prefix(8) {
            switch texture.textureType {
            case .typeCube:
                flat.append(standIn.flat)
                cubes.append(texture)
                volumes.append(standIn.volume)
            case .type3D:
                flat.append(standIn.flat)
                cubes.append(standIn.cube)
                volumes.append(texture)
            default:
                flat.append(texture)
                cubes.append(standIn.cube)
                volumes.append(standIn.volume)
            }
        }
        while flat.count < 8 {
            flat.append(standIn.flat)
            cubes.append(standIn.cube)
            volumes.append(standIn.volume)
        }
        return Bound(flat: flat, cubes: cubes, volumes: volumes)
    }

    static func bind(_ textures: [any MTLTexture], encoder: any MTLRenderCommandEncoder) {
        guard !textures.isEmpty else { return }
        if needsSpatialSlots(textures) {
            for (index, texture) in textures.prefix(8).enumerated() {
                encoder.setFragmentTexture(texture, index: 16 + index)
            }
        } else {
            encoder.setFragmentTextures(textures, range: 16..<(16 + textures.count))
        }
    }

    static func cubeStandIn(on device: any MTLDevice) -> any MTLTexture { standIns(on: device).cube }
    static func volumeStandIn(on device: any MTLDevice) -> any MTLTexture { standIns(on: device).volume }

    static func needsSpatialSlots(_ textures: [any MTLTexture]) -> Bool {
        textures.contains { $0.textureType == .typeCube || $0.textureType == .type3D }
    }

    private static func standIns(on device: any MTLDevice) -> StandIns {
        let key = ObjectIdentifier(device)
        standInLock.lock()
        if let existing = cachedStandIns[key] {
            standInLock.unlock()
            return existing
        }
        standInLock.unlock()
        let created = StandIns(flat: make2D(device), cube: makeCube(device), volume: makeVolume(device))
        standInLock.lock()
        cachedStandIns[key] = created
        standInLock.unlock()
        return created
    }

    private static func make2D(_ device: any MTLDevice) -> any MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm, width: 1, height: 1, mipmapped: false
        )
        descriptor.usage = .shaderRead
        descriptor.storageMode = .shared
        return device.makeTexture(descriptor: descriptor)!
    }

    private static func makeCube(_ device: any MTLDevice) -> any MTLTexture {
        let descriptor = MTLTextureDescriptor.textureCubeDescriptor(
            pixelFormat: .rgba8Unorm, size: 1, mipmapped: false
        )
        descriptor.usage = .shaderRead
        descriptor.storageMode = .shared
        return device.makeTexture(descriptor: descriptor)!
    }

    private static func makeVolume(_ device: any MTLDevice) -> any MTLTexture {
        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .type3D
        descriptor.pixelFormat = .rgba8Unorm
        descriptor.width = 1
        descriptor.height = 1
        descriptor.depth = 1
        descriptor.usage = .shaderRead
        descriptor.storageMode = .shared
        return device.makeTexture(descriptor: descriptor)!
    }
}

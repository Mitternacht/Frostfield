import Darwin
import Foundation
import simd

/// Loads static triangle primitives and node hierarchies from glTF 2.0 assets.
/// Animation, skinning, materials, images, cameras, and lights are outside this importer.
/// The document and total loaded buffers each have a 64 MiB limit.
public enum GLTFMeshLoader {
    private static let maximumBytes = 64 * 1_024 * 1_024
    private static let maximumElements = 1_000_000

    /// Supports local files and their adjacent regular buffer files, without following buffer symlinks.
    public static func load(contentsOf url: URL, meshIndex: Int = 0, primitiveIndex: Int = 0) throws -> MeshGeometry {
        try load(readLocalAsset(url), directory: url.deletingLastPathComponent(), meshIndex: meshIndex, primitiveIndex: primitiveIndex)
    }

    /// Supports JSON with base64 buffers and GLB binary chunks.
    public static func load(data: Data, meshIndex: Int = 0, primitiveIndex: Int = 0) throws -> MeshGeometry {
        try load(data, directory: nil, meshIndex: meshIndex, primitiveIndex: primitiveIndex)
    }

    /// Loads the selected static scene using the same local buffer rules as primitive loading.
    /// With no index, selects the asset's default scene or its first scene.
    public static func loadScene(contentsOf url: URL, sceneIndex: Int? = nil) throws -> GLTFScene {
        try loadScene(readLocalAsset(url), directory: url.deletingLastPathComponent(), sceneIndex: sceneIndex)
    }

    /// Loads the selected static scene from GLB or JSON with base64 buffers.
    public static func loadScene(data: Data, sceneIndex: Int? = nil) throws -> GLTFScene {
        try loadScene(data, directory: nil, sceneIndex: sceneIndex)
    }

    private static func readLocalAsset(_ url: URL) throws -> Data {
        guard url.isFileURL, !url.path.utf8.contains(0),
              url.host == nil || url.host == "" || url.host == "localhost" else {
            throw Failure.localFileRequired
        }
        let descriptor = url.path.withCString { open($0, O_RDONLY | O_CLOEXEC | O_NONBLOCK) }
        return try readFile(descriptor, name: url.lastPathComponent)
    }

    private static func load(_ data: Data, directory: URL?, meshIndex: Int, primitiveIndex: Int) throws -> MeshGeometry {
        let (json, binary) = try unpack(data)
        let document = try decode(Document.self, from: json)
        try validate(document)
        guard let meshes = document.meshes, meshes.indices.contains(meshIndex) else { throw Failure.missingMesh(meshIndex) }
        let primitives = meshes[meshIndex].primitives
        guard primitives.indices.contains(primitiveIndex) else { throw Failure.missingPrimitive(primitiveIndex) }
        var reader = Reader(document: document, binary: binary, directory: directory)
        return try loadPrimitive(primitives[primitiveIndex], reader: &reader)
    }

    private static func loadScene(_ data: Data, directory: URL?, sceneIndex: Int?) throws -> GLTFScene {
        let (json, binary) = try unpack(data)
        let decoded = try decode(SceneDocument.self, from: json)
        try validate(decoded.document)
        let scene = try decoded.hierarchy.resolve(sceneIndex: sceneIndex)
        let sourceMeshes = decoded.document.meshes ?? []
        var reader = Reader(document: decoded.document, binary: binary, directory: directory)
        var meshes: [GLTFScene.Mesh] = []
        var vertexCount = 0
        var indexCount = 0

        for meshIndex in Set(scene.nodes.compactMap(\.meshIndex)).sorted() {
            guard sourceMeshes.indices.contains(meshIndex) else { throw Failure.missingMesh(meshIndex) }
            let mesh = sourceMeshes[meshIndex]
            guard !mesh.primitives.isEmpty else { throw Failure.missingPrimitive(0) }
            var primitives: [MeshGeometry] = []
            for primitive in mesh.primitives {
                let geometry = try loadPrimitive(primitive, reader: &reader)
                guard geometry.vertices.count <= maximumElements - vertexCount,
                      geometry.indices.count <= maximumElements - indexCount else {
                    throw Failure.sceneSizeLimit
                }
                vertexCount += geometry.vertices.count
                indexCount += geometry.indices.count
                primitives.append(geometry)
            }
            meshes.append(GLTFScene.Mesh(sourceIndex: meshIndex, name: mesh.name, primitives: primitives))
        }

        return GLTFScene(sourceIndex: scene.index, name: scene.name, rootNodeIndices: scene.roots, nodes: scene.nodes, meshes: meshes)
    }

    private static func decode<T: Decodable>(_ type: T.Type, from json: Data) throws -> T {
        do {
            return try JSONDecoder().decode(type, from: json)
        } catch {
            throw Failure.invalidJSON(String(describing: error))
        }
    }

    private static func validate(_ document: Document) throws {
        guard document.asset.version == "2.0" else { throw Failure.unsupportedVersion(document.asset.version) }
        if let minimum = document.asset.minVersion, minimum != "2.0" {
            throw Failure.unsupportedVersion(minimum)
        }
        if let required = document.extensionsRequired?.first { throw Failure.unsupportedFeature(required) }
    }

    private static func loadPrimitive(_ primitive: Primitive, reader: inout Reader) throws -> MeshGeometry {
        let mode = primitive.mode ?? 4
        guard mode == 4 else { throw Failure.unsupportedMode(mode) }
        if primitive.extensions?["KHR_draco_mesh_compression"] != nil {
            throw Failure.unsupportedFeature("KHR_draco_mesh_compression")
        }
        if let targets = primitive.targets, !targets.isEmpty { throw Failure.unsupportedFeature("morph targets") }
        let attributes = primitive.attributes ?? [:]
        guard let positionIndex = attributes["POSITION"] else { throw Failure.missingPosition }

        let positions = try reader.layout(positionIndex, semantic: "POSITION", components: 3).vectors3()
        let normals = try attributes["NORMAL"].map {
            try reader.layout($0, semantic: "NORMAL", components: 3).vectors3()
        }
        let coordinates = try attributes["TEXCOORD_0"].map {
            try reader.layout($0, semantic: "TEXCOORD_0", components: 2).vectors2()
        }
        guard normals == nil || normals?.count == positions.count,
              coordinates == nil || coordinates?.count == positions.count else {
            throw Failure.attributeCounts
        }

        let indices: [UInt32]
        if let index = primitive.indices {
            let layout = try reader.layout(index, semantic: "indices", components: 1)
            indices = try layout.indices(vertexCount: positions.count)
        } else {
            indices = positions.indices.map { UInt32($0) }
        }
        guard !indices.isEmpty, indices.count.isMultiple(of: 3) else { throw Failure.invalidTriangleCount }

        if let normals {
            let vertices = positions.indices.map {
                MeshVertex(position: positions[$0], normal: normals[$0], textureCoordinate: coordinates?[$0] ?? .zero)
            }
            return try MeshGeometry(vertices: vertices, indices: indices)
        }

        // A shared index can belong to faces with different flat normals.
        var vertices: [MeshVertex] = []
        vertices.reserveCapacity(indices.count)
        for offset in stride(from: 0, to: indices.count, by: 3) {
            let a = Int(indices[offset])
            let b = Int(indices[offset + 1])
            let c = Int(indices[offset + 2])
            let first = doubleVector(positions[a])
            let normal = simd_cross(doubleVector(positions[b]) - first, doubleVector(positions[c]) - first)
            let length = simd_length(normal)
            guard length > 0 else { throw Failure.degenerateTriangle(offset / 3) }
            let unit = normal / length
            let faceNormal = SIMD3(Float(unit.x), Float(unit.y), Float(unit.z))
            for index in [a, b, c] {
                vertices.append(MeshVertex(position: positions[index], normal: faceNormal, textureCoordinate: coordinates?[index] ?? .zero))
            }
        }
        return try MeshGeometry(vertices: vertices, indices: vertices.indices.map { UInt32($0) })
    }

    private static func doubleVector(_ value: SIMD3<Float>) -> SIMD3<Double> {
        SIMD3(Double(value.x), Double(value.y), Double(value.z))
    }

    private static func unpack(_ data: Data) throws -> (json: Data, binary: Data?) {
        guard data.count <= maximumBytes else { throw Failure.sizeLimit }
        return try data.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
            guard bytes.count >= 4, word(bytes, 0) == 0x4654_6C67 else { return (data, nil) }
            guard bytes.count >= 20 else { throw Failure.invalidGLB("missing header or JSON chunk") }
            guard word(bytes, 4) == 2 else { throw Failure.unsupportedVersion(String(word(bytes, 4))) }
            guard Int(word(bytes, 8)) == bytes.count else { throw Failure.invalidGLB("incorrect total length") }

            var offset = 12
            var chunk = 0
            var json: Data?
            var binary: Data?
            while offset < bytes.count {
                guard bytes.count - offset >= 8 else { throw Failure.invalidGLB("truncated chunk header") }
                let length = Int(word(bytes, offset))
                let type = word(bytes, offset + 4)
                let start = offset + 8
                guard length.isMultiple(of: 4), length <= bytes.count - start else {
                    throw Failure.invalidGLB("invalid chunk length")
                }
                let end = start + length
                if chunk == 0 {
                    guard type == 0x4E4F_534A, length > 0 else { throw Failure.invalidGLB("first chunk must be JSON") }
                    json = Data(bytes[start..<end])
                } else if type == 0x004E_4942 {
                    guard chunk == 1 else { throw Failure.invalidGLB("BIN must be the second chunk") }
                    binary = Data(bytes[start..<end])
                } else if type == 0x4E4F_534A {
                    throw Failure.invalidGLB("duplicate JSON chunk")
                }
                offset = end
                chunk += 1
            }
            guard let json else { throw Failure.invalidGLB("missing JSON chunk") }
            return (json, binary)
        }
    }

    private static func word(_ bytes: UnsafeRawBufferPointer, _ offset: Int) -> UInt32 {
        UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: offset, as: UInt32.self))
    }

    private static func adjacentBuffer(_ uri: String, directory: URL?) throws -> Data {
        guard let name = uri.removingPercentEncoding, !name.isEmpty, name != ".", name != "..",
              name.unicodeScalars.allSatisfy({ !CharacterSet.controlCharacters.contains($0) }),
              !name.contains(where: { "/\\:?#".contains($0) }) else {
            throw Failure.unsafeBufferURI(uri)
        }
        guard let directory else { throw Failure.externalBufferRequiresURL(uri) }
        let parent = directory.path.withCString { open($0, O_RDONLY | O_DIRECTORY | O_CLOEXEC) }
        guard parent >= 0 else { throw Failure.unreadableFile(directory.lastPathComponent) }
        defer { _ = close(parent) }
        let descriptor = name.withCString { openat(parent, $0, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK) }
        return try readFile(descriptor, name: name)
    }

    private static func readFile(_ descriptor: Int32, name: String) throws -> Data {
        guard descriptor >= 0 else { throw Failure.unreadableFile(name) }
        let handle = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
        defer { try? handle.close() }
        var info = stat()
        guard fstat(descriptor, &info) == 0, (Int32(info.st_mode) & Int32(S_IFMT)) == Int32(S_IFREG) else {
            throw Failure.unreadableFile(name)
        }
        guard info.st_size >= 0, info.st_size <= Int64(maximumBytes) else { throw Failure.sizeLimit }

        do {
            var data = Data()
            data.reserveCapacity(Int(info.st_size))
            while data.count <= maximumBytes,
                  let chunk = try handle.read(upToCount: min(65_536, maximumBytes + 1 - data.count)),
                  !chunk.isEmpty {
                data.append(chunk)
            }
            guard data.count <= maximumBytes else { throw Failure.sizeLimit }
            return data
        } catch let error as Failure {
            throw error
        } catch {
            throw Failure.unreadableFile(name)
        }
    }

    private struct Reader {
        let document: Document
        let binary: Data?
        let directory: URL?
        private var cache: [Int: Data] = [:]
        private var totalBytes = 0

        init(document: Document, binary: Data?, directory: URL?) {
            self.document = document
            self.binary = binary
            self.directory = directory
        }

        mutating func layout(_ index: Int, semantic: String, components: Int) throws -> Layout {
            func invalid(_ reason: String) -> Failure { .invalidAccessor(index, reason) }
            guard let accessors = document.accessors, accessors.indices.contains(index) else { throw invalid("missing accessor") }
            let accessor = accessors[index]
            if accessor.sparse != nil { throw Failure.unsupportedFeature("sparse accessor \(index)") }
            let isIndex = components == 1
            let expectedType = isIndex ? "SCALAR" : "VEC\(components)"
            guard accessor.type == expectedType, accessor.normalized != true,
                  let component = Component(rawValue: accessor.componentType),
                  isIndex ? component != .float : component == .float else {
                throw invalid("\(semantic) requires unnormalized \(expectedType) with \(isIndex ? "unsigned byte, short, or int" : "float") components")
            }
            guard (1...maximumElements).contains(accessor.count) else { throw invalid("element count is outside the supported range") }
            guard let views = document.bufferViews, let viewIndex = accessor.bufferView, views.indices.contains(viewIndex) else {
                throw invalid("missing buffer view")
            }
            let view = views[viewIndex]
            if view.extensions?["EXT_meshopt_compression"] != nil {
                throw Failure.unsupportedFeature("EXT_meshopt_compression")
            }
            guard let buffers = document.buffers, buffers.indices.contains(view.buffer) else { throw invalid("missing buffer") }
            let buffer = buffers[view.buffer]
            let viewOffset = view.byteOffset ?? 0
            let accessorOffset = accessor.byteOffset ?? 0
            let elementSize = components * component.width
            let stride = view.byteStride ?? elementSize
            if let declaredStride = view.byteStride {
                guard !isIndex, (4...252).contains(declaredStride), declaredStride.isMultiple(of: 4) else {
                    throw invalid("invalid byte stride")
                }
            }
            guard buffer.byteLength > 0, viewOffset >= 0, viewOffset <= buffer.byteLength,
                  view.byteLength > 0, view.byteLength <= buffer.byteLength - viewOffset,
                  accessorOffset >= 0, accessorOffset <= view.byteLength,
                  stride >= elementSize, accessorOffset.isMultiple(of: component.width),
                  (viewOffset + accessorOffset).isMultiple(of: component.width),
                  elementSize <= view.byteLength - accessorOffset,
                  accessor.count - 1 <= (view.byteLength - accessorOffset - elementSize) / stride else {
                throw invalid("unaligned access or out of bounds")
            }
            let data = try payload(view.buffer, buffer: buffer)
            return Layout(accessor: index, data: data, start: viewOffset + accessorOffset, stride: stride, count: accessor.count, component: component)
        }

        private mutating func payload(_ index: Int, buffer: Buffer) throws -> Data {
            if let stored = cache[index] { return stored }
            guard buffer.byteLength <= maximumBytes else { throw Failure.sizeLimit }
            let bytes: Data
            if let uri = buffer.uri {
                if uri.prefix(5).lowercased() == "data:" {
                    let types = ["data:application/octet-stream;base64", "data:application/gltf-buffer;base64"]
                    guard let comma = uri.firstIndex(of: ","), types.contains(uri[..<comma].lowercased()),
                          let payload = String(uri[uri.index(after: comma)...]).removingPercentEncoding,
                          let decoded = Data(base64Encoded: payload) else {
                        throw Failure.invalidBuffer(index)
                    }
                    bytes = decoded
                } else {
                    bytes = try adjacentBuffer(uri, directory: directory)
                }
            } else {
                guard index == 0, let binary, binary.count >= buffer.byteLength,
                      binary.count - buffer.byteLength <= 3,
                      binary.suffix(binary.count - buffer.byteLength).allSatisfy({ $0 == 0 }) else {
                    throw Failure.invalidBuffer(index)
                }
                bytes = binary
            }
            guard bytes.count >= buffer.byteLength else { throw Failure.invalidBuffer(index) }
            guard bytes.count <= maximumBytes - totalBytes else { throw Failure.sizeLimit }
            totalBytes += bytes.count
            cache[index] = bytes
            return bytes
        }
    }

    private enum Component: Int {
        case unsignedByte = 5_121, unsignedShort = 5_123, unsignedInt = 5_125, float = 5_126

        var width: Int {
            switch self {
            case .unsignedByte: 1
            case .unsignedShort: 2
            case .unsignedInt, .float: 4
            }
        }
    }

    private struct Layout {
        let accessor: Int
        let data: Data
        let start: Int
        let stride: Int
        let count: Int
        let component: Component

        func vectors3() throws -> [SIMD3<Float>] {
            try read { bytes, offset in
                SIMD3(try float(bytes, offset), try float(bytes, offset + 4), try float(bytes, offset + 8))
            }
        }

        func vectors2() throws -> [SIMD2<Float>] {
            try read { bytes, offset in
                SIMD2(try float(bytes, offset), try float(bytes, offset + 4))
            }
        }

        func indices(vertexCount: Int) throws -> [UInt32] {
            try read { bytes, offset in
                let value: UInt32
                let restart: UInt32
                switch component {
                case .unsignedByte:
                    value = UInt32(bytes[offset])
                    restart = UInt32(UInt8.max)
                case .unsignedShort:
                    value = UInt32(UInt16(littleEndian: bytes.loadUnaligned(fromByteOffset: offset, as: UInt16.self)))
                    restart = UInt32(UInt16.max)
                case .unsignedInt:
                    value = word(bytes, offset)
                    restart = UInt32.max
                case .float:
                    throw Failure.invalidAccessor(accessor, "index component must be unsigned")
                }
                guard value != restart, value < UInt32(vertexCount) else { throw Failure.invalidIndex(value) }
                return value
            }
        }

        private func read<T>(_ element: (UnsafeRawBufferPointer, Int) throws -> T) throws -> [T] {
            try data.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
                try (0..<count).map { try element(bytes, start + $0 * stride) }
            }
        }

        private func float(_ bytes: UnsafeRawBufferPointer, _ offset: Int) throws -> Float {
            let value = Float(bitPattern: word(bytes, offset))
            guard value.isFinite else { throw Failure.invalidAccessor(accessor, "nonfinite float component") }
            return value
        }
    }

    private struct Document: Decodable {
        let asset: Asset
        let extensionsRequired: [String]?
        let meshes: [Mesh]?
        let accessors: [Accessor]?
        let bufferViews: [BufferView]?
        let buffers: [Buffer]?
    }

    private struct SceneDocument: Decodable {
        let document: Document
        let hierarchy: GLTFHierarchy

        init(from decoder: any Decoder) throws {
            document = try Document(from: decoder)
            hierarchy = try GLTFHierarchy(from: decoder)
        }
    }

    private struct Asset: Decodable { let version: String; let minVersion: String? }
    private struct Mesh: Decodable {
        let name: String?
        let primitives: [Primitive]
    }
    private struct Primitive: Decodable {
        let mode: Int?
        let attributes: [String: Int]?
        let indices: Int?
        let extensions: [String: Ignored]?
        let targets: [Ignored]?
    }
    private struct Accessor: Decodable {
        let bufferView: Int?
        let byteOffset: Int?
        let componentType: Int
        let normalized: Bool?
        let count: Int
        let type: String
        let sparse: Ignored?
    }
    private struct BufferView: Decodable {
        let buffer: Int
        let byteOffset: Int?
        let byteLength: Int
        let byteStride: Int?
        let extensions: [String: Ignored]?
    }
    private struct Buffer: Decodable { let uri: String?; let byteLength: Int }
    private struct Ignored: Decodable { init(from decoder: any Decoder) throws {} }

    public enum Failure: LocalizedError, Equatable {
        case localFileRequired
        case unreadableFile(String)
        case unsafeBufferURI(String)
        case externalBufferRequiresURL(String)
        case sizeLimit
        case invalidJSON(String)
        case invalidGLB(String)
        case unsupportedVersion(String)
        case unsupportedFeature(String)
        case missingScene(Int)
        case missingNode(Int)
        case duplicateNodeReference(Int)
        case multipleParents(Int)
        case nodeCycle(Int)
        case sceneRootHasParent(Int)
        case invalidNodeTransform(Int, String)
        case sceneSizeLimit
        case missingMesh(Int)
        case missingPrimitive(Int)
        case unsupportedMode(Int)
        case missingPosition
        case invalidAccessor(Int, String)
        case invalidBuffer(Int)
        case attributeCounts
        case invalidTriangleCount
        case invalidIndex(UInt32)
        case degenerateTriangle(Int)

        public var errorDescription: String? {
            switch self {
            case .localFileRequired: "The glTF URL must identify a local file."
            case .unreadableFile(let name): "Could not read glTF file \(name)."
            case .unsafeBufferURI(let uri): "The buffer URI must name one adjacent file. Received \(uri)."
            case .externalBufferRequiresURL(let uri): "Load the glTF from a URL to resolve buffer \(uri)."
            case .sizeLimit: "The glTF document or its referenced buffers exceed the 64 MiB limit."
            case .invalidJSON(let reason): "Invalid glTF JSON. \(reason)"
            case .invalidGLB(let reason): "Invalid GLB container. \(reason)"
            case .unsupportedVersion(let version): "glTF version \(version) is unsupported. Expected 2.0."
            case .unsupportedFeature(let feature): "Unsupported glTF feature \(feature)."
            case .missingScene(let index): "glTF scene \(index) does not exist."
            case .missingNode(let index): "glTF node \(index) does not exist."
            case .duplicateNodeReference(let index): "glTF node \(index) is referenced more than once in the same root or child list."
            case .multipleParents(let index): "glTF node \(index) has more than one parent."
            case .nodeCycle(let index): "The glTF hierarchy has a cycle at node \(index)."
            case .sceneRootHasParent(let index): "glTF scene root node \(index) already has a parent."
            case .invalidNodeTransform(let index, let reason): "Invalid glTF node \(index) transform. \(reason)"
            case .sceneSizeLimit: "The glTF scene exceeds the limit of one million nodes, vertices, or indices."
            case .missingMesh(let index): "glTF mesh \(index) does not exist."
            case .missingPrimitive(let index): "glTF mesh primitive \(index) does not exist."
            case .unsupportedMode(let mode): "glTF primitive mode \(mode) is unsupported. Expected TRIANGLES (4)."
            case .missingPosition: "The glTF primitive has no POSITION accessor."
            case .invalidAccessor(let index, let reason): "Invalid glTF accessor \(index). \(reason)"
            case .invalidBuffer(let index): "The data for glTF buffer \(index) is missing or invalid."
            case .attributeCounts: "The glTF attributes must have the same vertex count."
            case .invalidTriangleCount: "A glTF triangle primitive needs a positive multiple of three indices."
            case .invalidIndex(let index): "glTF vertex index \(index) is out of bounds or a reserved restart value."
            case .degenerateTriangle(let index): "Cannot generate a flat normal for degenerate glTF triangle \(index)."
            }
        }
    }
}

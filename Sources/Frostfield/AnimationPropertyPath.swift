import Foundation
import simd

extension AnimationProperty {
    /// The parts of a Three.js track name, as `PropertyBinding.parseTrackName` returns them for the form
    /// `nodeName.objectName[objectIndex].propertyName[propertyIndex]`. Parts that the name omits are nil.
    public struct ParsedTrackName: Equatable, Sendable {
        public var nodeName: String?
        public var objectName: String?
        public var objectIndex: String?
        public var propertyName: String
        public var propertyIndex: String?

        public init(
            nodeName: String? = nil, objectName: String? = nil, objectIndex: String? = nil,
            propertyName: String, propertyIndex: String? = nil
        ) {
            self.nodeName = nodeName
            self.objectName = objectName
            self.objectIndex = objectIndex
            self.propertyName = propertyName
            self.propertyIndex = propertyIndex
        }
    }

    /// One material of a node, a target of `.material` and `.materials[...]` binding paths.
    public struct MaterialSlot: Sendable {
        /// The material's name, which `.materials[name]` matches before it tries an index.
        public let name: String?
        /// The live factors that the binding writes, from `PhysicallyBasedMaterial.withLiveFactors()`.
        public let factors: PhysicallyBasedMaterial.LiveFactors

        public init(name: String? = nil, factors: PhysicallyBasedMaterial.LiveFactors) {
            self.name = name
            self.factors = factors
        }
    }

    /// Replaces spaces with underscores and removes the characters `[ ] . : /` that track names
    /// reserve, like `PropertyBinding.sanitizeNodeName`.
    public static func sanitizeNodeName(_ name: String) -> String {
        var result = String.UnicodeScalarView()
        for scalar in name.unicodeScalars {
            if Self.isScriptWhitespace(scalar) {
                result.append("_")
            } else if !"[].:/".unicodeScalars.contains(scalar) {
                result.append(scalar)
            }
        }
        return String(result)
    }

    /// Parses a Three.js track name into its parts with the grammar and the same expression as
    /// `PropertyBinding.parseTrackName` in r187: `directory/` and `directory:` prefixes, which
    /// Three.js parses and ignores, a node name that may contain dots, one optional object with an
    /// optional bracketed index, and a property with an optional bracketed index. A trailing node
    /// name segment of `material`, `materials`, `bones` or `map` becomes the object name. Throws
    /// `PathError.malformed` when the name does not fit.
    public static func parseTrackName(_ trackName: String) throws -> ParsedTrackName {
        let word = "[^\\[\\]\\.:\\/]"
        let wordOrDot = "[^\\[\\]:\\/]"
        // The expression of r187, with `\z` for the end of input, which is what `$` means in JavaScript.
        let pattern = "^((?:\(word)+[\\/:])*)(\(wordOrDot)+)?(?:\\.(\(word)+)(?:\\[(.+)\\])?)?\\.(\(word)+)(?:\\[(.+)\\])?\\z"
        let expression = try NSRegularExpression(pattern: pattern)
        let whole = NSRange(trackName.startIndex..., in: trackName)
        guard let match = expression.firstMatch(in: trackName, range: whole) else { throw PathError.malformed(trackName) }
        func group(_ index: Int) -> String? {
            Range(match.range(at: index), in: trackName).map { String(trackName[$0]) }
        }
        guard let propertyName = group(5), !propertyName.isEmpty else { throw PathError.malformed(trackName) }
        var result = ParsedTrackName(
            nodeName: group(2), objectName: group(3), objectIndex: group(4), propertyName: propertyName,
            propertyIndex: group(6)
        )
        // Only these names are objects: otherwise `foo.bar.baz` could not tell a node named `foo.bar` from an object.
        if let node = result.nodeName, let lastDot = node.lastIndex(of: ".") {
            let object = String(node[node.index(after: lastDot)...])
            if ["material", "materials", "bones", "map"].contains(object) {
                result.nodeName = String(node[..<lastDot])
                result.objectName = object
            }
        }
        return result
    }

    /// Parses a Three.js-style binding path against named nodes, such as `"Arm.quaternion"`,
    /// `"Face.morphTargetInfluences[smile]"`, `"Face.morphTargetInfluences[2]"`, `"Lamp.intensity"` or
    /// `".position"` with a default node.
    ///
    /// The grammar is that of `PropertyBinding.parseTrackName`; see `parseTrackName(_:)` for the form
    /// `nodeName.objectName[objectIndex].propertyName[propertyIndex]`.
    ///
    /// **Nodes.** A node name resolves, like `PropertyBinding.findNode`, to the default node for an empty
    /// name, `.` or the default node's own name; then to the first bone of the default node's skeleton with
    /// that name; then to `nodes`, by exact name, by node ID in UUID text, or by its sanitized name (a
    /// node `"Left Hand"` answers to `Left_Hand`), which must be unambiguous. As in Three.js, node names
    /// may contain dots, which split at the last dot before the property. Names that `skeletons` or
    /// `materials` or `morphTargetNames` key by node name use the name in the path or any name that `nodes`
    /// gives the node; the default node also answers to `""`.
    ///
    /// **Properties.** `position`, `quaternion`, `scale`, `morphTargetInfluences`, `castShadow`,
    /// `visible`, `materialParameters`, and for lights `color`, `intensity`, `distance` (range), `angle`
    /// (outer cone) and `innerConeAngle`. A bracketed index names one component of `position`, `scale`,
    /// `materialParameters` and a light's `color`: `x`, `y`, `z`, `w` (or `r`, `g`, `b` for colors) or a
    /// number, as in `.position[x]` and `.scale[2]`. `quaternion` takes no component, because Frostfield
    /// keeps rotations unit length. On `morphTargetInfluences` the index is a morph target index or name,
    /// resolved through `morphTargetNames`; a bracketed key may contain any character, such as the Blender
    /// shape key `smile.L`.
    ///
    /// **Bones.** `.bones[name or index].position` and the other node properties resolve to the joint node
    /// of the first bone with that name in the skeleton that `skeletons` keys by the owning node (a
    /// `PreparedGLTFScene.skeleton(forNode:)`), or to the bone at that index.
    ///
    /// **Materials.** `.material.opacity` and `.materials[name or index].opacity` resolve to a typed live
    /// material factor of a slot in `materials`, keyed by the owning node. `material` without an index needs
    /// exactly one slot. The property names are `opacity` (the alpha of the base color), `color`,
    /// `metalness`, `roughness`, `emissive`, `emissiveIntensity`, `alphaTest`, `aoMapIntensity`,
    /// `clearcoat`, `clearcoatRoughness`, `transmission`, `specularIntensity`, `specularColor`,
    /// `sheenColor`, `sheenRoughness`, `iridescence`, `anisotropy` and `anisotropyRotation`, and
    /// `.map.offset`, `.map.repeat` and `.map.rotation` for the base color texture. `color`, `emissive`,
    /// `specularColor`, `sheenColor` and the texture vectors accept components.
    ///
    /// Throws a `PathError` for anything else, such as a `uuid.skeleton` object, an unknown node, bone,
    /// material or property, or a component a property lacks. Nothing is ignored.
    public init(
        path: String, nodes: [String: UUID], defaultNode: UUID? = nil, morphTargetNames: [String: [String]] = [:],
        skeletons: [String: Skeleton] = [:], materials: [String: [MaterialSlot]] = [:]
    ) throws {
        // Without skeletons the paths that always parsed keep their meaning exactly, including node names
        // that contain `/`, `:` or end in `.material`.
        if skeletons.isEmpty,
           let property = Self.legacyProperty(path: path, nodes: nodes, defaultNode: defaultNode, morphTargetNames: morphTargetNames) {
            self = property
            return
        }
        let parsed = try Self.parseTrackName(path)
        let resolver = PathResolver(
            path: path, nodes: nodes, defaultNode: defaultNode, morphTargetNames: morphTargetNames,
            skeletons: skeletons, materials: materials
        )
        let owner = try resolver.node(named: parsed.nodeName)
        switch parsed.objectName {
        case nil:
            self = .node(owner.id, try resolver.nodeProperty(parsed.propertyName, key: parsed.propertyIndex, of: owner))
        case "bones":
            guard let key = parsed.objectIndex else { throw PathError.missingIndex("bones") }
            let skeleton = try resolver.skeleton(of: owner)
            guard let index = skeleton.boneIndex(named: key)
                    ?? skeleton.bones.firstIndex(where: { Self.sanitizeNodeName($0.name) == key })
                    ?? Self.integerIndex(key).flatMap({ skeleton.bones.indices.contains($0) ? $0 : nil }) else {
                throw PathError.unknownBone(key)
            }
            let jointID = skeleton.bones[index].jointNodeID
            let bone = PathResolver.Node(id: jointID, keys: resolver.keys(for: jointID, named: nil))
            self = .node(bone.id, try resolver.nodeProperty(parsed.propertyName, key: parsed.propertyIndex, of: bone))
        case "material", "materials":
            let slot = try resolver.materialSlot(
                of: owner, index: parsed.objectIndex, object: parsed.objectName ?? "material"
            )
            self = .material(slot.factors, try Self.materialFactor(parsed.propertyName, key: parsed.propertyIndex, map: false))
        case "map":
            let slot = try resolver.materialSlot(of: owner, index: parsed.objectIndex, object: "map")
            self = .material(slot.factors, try Self.materialFactor(parsed.propertyName, key: parsed.propertyIndex, map: true))
        case let other?:
            throw PathError.unsupportedObject(other)
        }
    }

    /// What the string parser did before track names had objects, indices and sanitized names: the node name
    /// is the text before the last dot. Nil for every path that it rejected.
    private static func legacyProperty(
        path: String, nodes: [String: UUID], defaultNode: UUID?, morphTargetNames: [String: [String]]
    ) -> AnimationProperty? {
        // Node names cannot contain brackets, so the first one opens the property's key.
        var head = Substring(path)
        var key: String?
        if let open = path.firstIndex(of: "[") {
            guard path.last == "]", path.index(after: open) < path.index(before: path.endIndex) else { return nil }
            key = String(path[path.index(after: open)..<path.index(before: path.endIndex)])
            head = path[..<open]
        }
        guard let dot = head.lastIndex(of: ".") else { return nil }
        let nodeName = String(head[..<dot])
        let member = String(head[head.index(after: dot)...])
        let id: UUID
        if nodeName.isEmpty {
            guard let defaultNode else { return nil }
            id = defaultNode
        } else {
            guard let named = nodes[nodeName] else { return nil }
            id = named
        }
        let keys = nodeName.isEmpty ? [""] + nodes.filter { $0.value == id }.map(\.key).sorted() : [nodeName]
        let resolver = PathResolver(
            path: path, nodes: nodes, defaultNode: defaultNode, morphTargetNames: morphTargetNames, skeletons: [:], materials: [:]
        )
        // Components are new: a keyed member other than a morph target never parsed.
        if key != nil, member != "morphTargetInfluences" { return nil }
        return (try? resolver.nodeProperty(member, key: key, of: .init(id: id, keys: keys))).map { .node(id, $0) }
    }

    fileprivate static func integerIndex(_ text: String) -> Int? {
        text.isEmpty || !text.allSatisfy({ $0.isASCII && $0.isNumber }) ? nil : Int(text)
    }

    /// The material factor that a Three.js material property name stands for.
    private static func materialFactor(_ name: String, key: String?, map: Bool) throws -> Material {
        let factor: Material
        if map {
            switch name {
            case "offset": factor = .textureOffset(.baseColor)
            case "repeat": factor = .textureScale(.baseColor)
            case "rotation": factor = .textureRotation(.baseColor)
            default: throw PathError.unknownProperty(name)
            }
        } else {
            switch name {
            case "opacity":
                // The alpha of the base color factor, a component of its vector.
                if let key { throw PathError.unsupportedComponent(property: name, key: key) }
                return .component(.baseColorFactor, 3)
            case "color": factor = .baseColorRGB
            case "metalness": factor = .metallic
            case "roughness": factor = .roughness
            case "emissive": factor = .emissiveFactor
            case "emissiveIntensity": factor = .emissiveStrength
            case "alphaTest": factor = .alphaCutoff
            case "aoMapIntensity": factor = .occlusionStrength
            case "clearcoat": factor = .clearcoatFactor
            case "clearcoatRoughness": factor = .clearcoatRoughness
            case "transmission": factor = .transmissionFactor
            case "specularIntensity": factor = .specularFactor
            case "specularColor": factor = .specularColor
            case "sheenColor": factor = .sheenColor
            case "sheenRoughness": factor = .sheenRoughness
            case "iridescence": factor = .iridescenceFactor
            case "anisotropy": factor = .anisotropyStrength
            case "anisotropyRotation": factor = .anisotropyRotation
            default: throw PathError.unknownProperty(name)
            }
        }
        guard let key else { return factor }
        guard let count = factor.componentCount else { throw PathError.unsupportedComponent(property: name, key: key) }
        let letters = factor.valueKind == .color ? "rgb" : "xyzw"
        return .component(factor, try componentIndex(key, property: name, letters: letters, count: count))
    }

    /// A component index from its letter, `x y z w` or `r g b`, or from digits.
    fileprivate static func componentIndex(_ key: String, property: String, letters: String, count: Int) throws -> Int {
        let index: Int
        if key.count == 1, let letter = key.first, let position = letters.firstIndex(of: letter) {
            index = letters.distance(from: letters.startIndex, to: position)
        } else if let number = integerIndex(key) {
            index = number
        } else {
            throw PathError.unsupportedComponent(property: property, key: key)
        }
        guard index < count else { throw PathError.componentOutOfRange(property: property, index: index, count: count) }
        return index
    }

    private static func isScriptWhitespace(_ scalar: Unicode.Scalar) -> Bool {
        // The characters that JavaScript's `\s` matches.
        switch scalar.value {
        case 0x09...0x0D, 0x20, 0xA0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000, 0xFEFF: true
        default: false
        }
    }

    public enum PathError: LocalizedError, Equatable {
        case malformed(String)
        case unknownNode(String)
        case unknownProperty(String)
        case unknownMorphTarget(String)
        /// Several nodes have names that sanitize to the same text.
        case ambiguousNode(String)
        /// An object other than `bones`, `material`, `materials` or `map`, such as `skeleton`.
        case unsupportedObject(String)
        /// `bones` or `materials` without a bracketed name or index.
        case missingIndex(String)
        case unknownBone(String)
        /// The node has no entry in `skeletons`.
        case missingSkeleton(String)
        case unknownMaterial(String)
        /// The node has no entry in `materials`, or `material` without an index found several slots.
        case missingMaterial(String)
        /// A bracketed index on a property that has no components, or a name that is not one.
        case unsupportedComponent(property: String, key: String)
        case componentOutOfRange(property: String, index: Int, count: Int)

        public var errorDescription: String? {
            switch self {
            case .malformed(let path): "The animation path \"\(path)\" needs the form node.object[index].property[index]."
            case .unknownNode(let name): "The animation path names no known node \"\(name)\"."
            case .unknownProperty(let name): "The animation path property \"\(name)\" is not animatable."
            case .unknownMorphTarget(let name): "The animation path names no known morph target \"\(name)\"."
            case .ambiguousNode(let name): "The animation path node \"\(name)\" matches several nodes."
            case .unsupportedObject(let name): "The animation path object \"\(name)\" is not supported; use bones, material, materials or map."
            case .missingIndex(let name): "The animation path object \"\(name)\" needs a bracketed name or index."
            case .unknownBone(let name): "The animation path names no bone \"\(name)\" in the node's skeleton."
            case .missingSkeleton(let name): "No skeleton is given for the animation path node \"\(name)\"."
            case .unknownMaterial(let name): "The animation path names no material \"\(name)\" on the node."
            case .missingMaterial(let name): "The animation path node \"\(name)\" needs exactly one material, or an index to choose one."
            case .unsupportedComponent(let property, let key): "The animation path property \"\(property)\" has no component \"\(key)\"."
            case .componentOutOfRange(let property, let index, let count):
                "The animation path property \"\(property)\" has \(count) components, not \(index + 1)."
            }
        }
    }
}

/// Resolves the names of one binding path against the caller's nodes, skeletons and materials.
private struct PathResolver {
    struct Node {
        let id: UUID
        /// The names under which `skeletons`, `materials` and `morphTargetNames` may key this node.
        let keys: [String]
    }

    let path: String
    let nodes: [String: UUID]
    let defaultNode: UUID?
    let morphTargetNames: [String: [String]]
    let skeletons: [String: Skeleton]
    let materials: [String: [AnimationProperty.MaterialSlot]]

    func keys(for id: UUID, named name: String?) -> [String] {
        let names = nodes.filter { $0.value == id }.map(\.key).sorted()
        let explicit = name.flatMap { $0.isEmpty || $0 == "." ? nil : $0 }
        return (explicit.map { [$0] } ?? []) + names + (id == defaultNode ? [""] : [])
    }

    /// `PropertyBinding.findNode`: the default node, then the default node's skeleton bones, then `nodes`.
    func node(named name: String?) throws -> Node {
        guard let name, !name.isEmpty, name != "." else {
            guard let defaultNode else { throw AnimationProperty.PathError.unknownNode(path) }
            return Node(id: defaultNode, keys: keys(for: defaultNode, named: nil))
        }
        if let defaultNode, keys(for: defaultNode, named: nil).contains(name) || defaultNode.uuidString.caseInsensitiveCompare(name) == .orderedSame {
            return Node(id: defaultNode, keys: keys(for: defaultNode, named: name))
        }
        let sanitized = AnimationProperty.sanitizeNodeName
        if let defaultNode, let skeleton = skeleton(for: keys(for: defaultNode, named: nil)) {
            let bone = skeleton.bone(named: name) ?? skeleton.bones.first { sanitized($0.name) == name }
            if let bone { return Node(id: bone.jointNodeID, keys: keys(for: bone.jointNodeID, named: name)) }
        }
        if let id = nodes[name] { return Node(id: id, keys: keys(for: id, named: name)) }
        if let id = UUID(uuidString: name), nodes.values.contains(id) { return Node(id: id, keys: keys(for: id, named: name)) }
        let matches = Set(nodes.filter { sanitized($0.key) == name }.map(\.value))
        guard let id = matches.first else { throw AnimationProperty.PathError.unknownNode(name) }
        guard matches.count == 1 else { throw AnimationProperty.PathError.ambiguousNode(name) }
        return Node(id: id, keys: keys(for: id, named: name))
    }

    private func skeleton(for keys: [String]) -> Skeleton? {
        keys.lazy.compactMap { skeletons[$0] }.first
    }

    func skeleton(of node: Node) throws -> Skeleton {
        guard let skeleton = skeleton(for: node.keys) else {
            throw AnimationProperty.PathError.missingSkeleton(node.keys.first { !$0.isEmpty } ?? "")
        }
        return skeleton
    }

    func materialSlot(of node: Node, index: String?, object: String) throws -> AnimationProperty.MaterialSlot {
        let label = node.keys.first { !$0.isEmpty } ?? ""
        guard let slots = node.keys.lazy.compactMap({ materials[$0] }).first, !slots.isEmpty else {
            throw AnimationProperty.PathError.missingMaterial(label)
        }
        guard let index else {
            guard object != "materials" else { throw AnimationProperty.PathError.missingIndex("materials") }
            guard slots.count == 1 else { throw AnimationProperty.PathError.missingMaterial(label) }
            return slots[0]
        }
        if let named = slots.first(where: { $0.name == index }) { return named }
        guard let position = AnimationProperty.integerIndex(index), slots.indices.contains(position) else {
            throw AnimationProperty.PathError.unknownMaterial(index)
        }
        return slots[position]
    }

    /// The node property that a Three.js name stands for, with an optional bracketed index.
    func nodeProperty(_ member: String, key: String?, of node: Node) throws -> AnimationProperty.Node {
        typealias Failure = AnimationProperty.PathError
        func component(_ base: AnimationProperty.Node, letters: String) throws -> AnimationProperty.Node {
            guard let key else { return base }
            guard let count = base.componentCount else { throw Failure.unsupportedComponent(property: member, key: key) }
            return .component(base, try AnimationProperty.componentIndex(key, property: member, letters: letters, count: count))
        }
        func whole(_ property: AnimationProperty.Node) throws -> AnimationProperty.Node {
            if let key { throw Failure.unsupportedComponent(property: member, key: key) }
            return property
        }
        switch member {
        case "position": return try component(.translation, letters: "xyzw")
        case "scale": return try component(.scale, letters: "xyzw")
        case "materialParameters": return try component(.materialParameters, letters: "xyzw")
        case "color": return try component(.lightColor, letters: "rgb")
        case "quaternion": return try whole(.rotation)
        case "castShadow": return try whole(.castsShadow)
        case "visible": return try whole(.isVisible)
        case "intensity": return try whole(.lightIntensity)
        case "distance": return try whole(.lightRange)
        case "angle": return try whole(.spotOuterConeAngle)
        case "innerConeAngle": return try whole(.spotInnerConeAngle)
        case "morphTargetInfluences":
            guard let key else { return .morphWeights }
            if let index = Int(key), index >= 0 { return .morphWeight(index) }
            if let index = node.keys.lazy.compactMap({ morphTargetNames[$0]?.firstIndex(of: key) }).first { return .morphWeight(index) }
            throw Failure.unknownMorphTarget(key)
        default: throw Failure.unknownProperty(member)
        }
    }
}

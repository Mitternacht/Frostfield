import Foundation
@testable import Frostfield
import Metal
import Testing
import simd

struct AnimationPropertyPathTests {
    private typealias Parsed = AnimationProperty.ParsedTrackName
    private typealias PathError = AnimationProperty.PathError

    private func graph(_ roots: [SceneNode]) throws -> SceneGraph {
        SceneGraph(roots: roots, camera: try PerspectiveCamera(verticalFieldOfView: 1, near: 0.1, far: 100))
    }

    private func expectInvalidComponent(
        _ body: () throws -> Void,
        fileID: String = #fileID, filePath: String = #filePath, line: Int = #line, column: Int = #column
    ) {
        let sourceLocation = SourceLocation(fileID: fileID, filePath: filePath, line: line, column: column)
        do {
            try body()
            Issue.record("Expected AnimationTrack.Failure.invalidComponent but nothing was thrown.", sourceLocation: sourceLocation)
        } catch let AnimationTrack.Failure.invalidComponent {
            // The expected failure.
        } catch {
            Issue.record("Expected invalidComponent but got \(error).", sourceLocation: sourceLocation)
        }
    }

    private func played(_ clip: AnimationClip, at time: Double, weight: Float = 1) throws -> AnimationMixer {
        var mixer = AnimationMixer()
        let action = try mixer.addAction(for: clip, weight: weight)
        try mixer.play(action)
        try mixer.setTime(time, for: action)
        return mixer
    }

    // MARK: r187 vectors (test/unit/src/animation/PropertyBinding.tests.js)

    @Test
    func `parseTrackName parses every r187 vector`() throws {
        let vectors: [(String, Parsed)] = [
            (".property", Parsed(propertyName: "property")),
            ("nodeName.property", Parsed(nodeName: "nodeName", propertyName: "property")),
            ("a.property", Parsed(nodeName: "a", propertyName: "property")),
            ("no.de.Name.property", Parsed(nodeName: "no.de.Name", propertyName: "property")),
            ("no.d-e.Name.property", Parsed(nodeName: "no.d-e.Name", propertyName: "property")),
            ("nodeName.property[accessor]", Parsed(nodeName: "nodeName", propertyName: "property", propertyIndex: "accessor")),
            ("nodeName.material.property[accessor]", Parsed(
                nodeName: "nodeName", objectName: "material", propertyName: "property", propertyIndex: "accessor"
            )),
            ("no.de.Name.material.property", Parsed(nodeName: "no.de.Name", objectName: "material", propertyName: "property")),
            ("no.de.Name.material[materialIndex].property", Parsed(
                nodeName: "no.de.Name", objectName: "material", objectIndex: "materialIndex", propertyName: "property"
            )),
            ("uuid.property[accessor]", Parsed(nodeName: "uuid", propertyName: "property", propertyIndex: "accessor")),
            ("uuid.objectName[objectIndex].propertyName[propertyIndex]", Parsed(
                nodeName: "uuid", objectName: "objectName", objectIndex: "objectIndex", propertyName: "propertyName",
                propertyIndex: "propertyIndex"
            )),
            ("parentName/nodeName.property", Parsed(nodeName: "nodeName", propertyName: "property")),
            ("parentName/no.de.Name.property", Parsed(nodeName: "no.de.Name", propertyName: "property")),
            ("parentName/parentName/nodeName.property[index]", Parsed(
                nodeName: "nodeName", propertyName: "property", propertyIndex: "index"
            )),
            (".bone[Armature.DEF_cog].position", Parsed(
                objectName: "bone", objectIndex: "Armature.DEF_cog", propertyName: "position"
            )),
            ("scene:helium_balloon_model:helium_balloon_model.position", Parsed(
                nodeName: "helium_balloon_model", propertyName: "position"
            )),
            ("急須.材料[零]", Parsed(nodeName: "急須", propertyName: "材料", propertyIndex: "零")),
            ("📦.🎨[🔴]", Parsed(nodeName: "📦", propertyName: "🎨", propertyIndex: "🔴")),
        ]
        for (path, expected) in vectors {
            #expect(try AnimationProperty.parseTrackName(path) == expected, "\(path)")
        }
        // The bones object that Frostfield resolves, in the same grammar.
        #expect(try AnimationProperty.parseTrackName(".bones[Spine.L].position[y]") == Parsed(
            objectName: "bones", objectIndex: "Spine.L", propertyName: "position", propertyIndex: "y"
        ))
        #expect(try AnimationProperty.parseTrackName("Rig.bones.position") == Parsed(
            nodeName: "Rig", objectName: "bones", propertyName: "position"
        ))
        for malformed in ["", "noProperty", "node.", ".property[]", "a.b[", "a/b", ".[x]"] {
            #expect(throws: PathError.malformed(malformed)) { try AnimationProperty.parseTrackName(malformed) }
        }
    }

    @Test
    func `sanitizeNodeName matches the r187 vectors`() {
        let vectors = [
            ("valid-name-123_", "valid-name-123_"),
            ("急須", "急須"),
            ("space separated name 123_ -", "space_separated_name_123__-"),
            ("\"Mátyás\" %_* 😇", "\"Mátyás\"_%_*_😇"),
            ("/invalid: name ^123.[_]", "invalid_name_^123_"),
            ("tab\tand\u{00A0}nbsp", "tab_and_nbsp"),
        ]
        for (name, expected) in vectors {
            #expect(AnimationProperty.sanitizeNodeName(name) == expected, "\(name)")
        }
    }

    // MARK: Node lookup (PropertyBinding.findNode)

    @Test
    func `Node names resolve by name, uuid, sanitized name and default node`() throws {
        let body = UUID(), hand = UUID(), rig = UUID(), left = UUID(), right = UUID()
        let nodes = ["Body": body, "Left Hand": hand, "Armature.001": rig, "A B": left, "A_[B": right]
        #expect(try AnimationProperty(path: "Body.position", nodes: nodes) == .node(body, .translation))
        // Empty, "." and the default node's own name all mean the default node.
        #expect(try AnimationProperty(path: ".scale", nodes: nodes, defaultNode: hand) == .node(hand, .scale))
        #expect(try AnimationProperty(path: "..scale", nodes: nodes, defaultNode: hand) == .node(hand, .scale))
        #expect(throws: PathError.unknownNode("..scale")) { try AnimationProperty(path: "..scale", nodes: nodes) }
        // A node ID in UUID text, in either case.
        #expect(try AnimationProperty(path: "\(hand.uuidString).quaternion", nodes: nodes) == .node(hand, .rotation))
        #expect(try AnimationProperty(path: "\(hand.uuidString.lowercased()).quaternion", nodes: nodes) == .node(hand, .rotation))
        let stranger = UUID().uuidString
        #expect(throws: PathError.unknownNode(stranger)) { try AnimationProperty(path: "\(stranger).quaternion", nodes: nodes) }
        // A sanitized name stands for the node whose name sanitizes to it; an exact name wins.
        #expect(try AnimationProperty(path: "Left_Hand.position", nodes: nodes) == .node(hand, .translation))
        #expect(try AnimationProperty(path: "Armature001.position", nodes: nodes) == .node(rig, .translation))
        #expect(try AnimationProperty(path: "Armature.001.position", nodes: nodes) == .node(rig, .translation))
        #expect(throws: PathError.ambiguousNode("A_B")) { try AnimationProperty(path: "A_B.scale", nodes: nodes) }
        var withExact = nodes
        withExact["A_B"] = body
        #expect(try AnimationProperty(path: "A_B.scale", nodes: withExact) == .node(body, .scale))
        #expect(throws: PathError.unknownNode("Nobody")) { try AnimationProperty(path: "Nobody.scale", nodes: nodes) }
        // Directories are parsed and ignored, as in Three.js.
        #expect(try AnimationProperty(path: "scene:Body.position", nodes: nodes) == .node(body, .translation))
        #expect(try AnimationProperty(path: "root/arm/Body.position", nodes: nodes) == .node(body, .translation))
    }

    @Test
    func `Paths that parsed before keep their meaning`() throws {
        let a = UUID(), b = UUID(), c = UUID()
        // Node names that contain `:`, `/` or end in an object name are looked up as a whole, as before.
        let nodes = ["scene:foo": a, "a/b": b, "Mesh.material": c]
        #expect(try AnimationProperty(path: "scene:foo.position", nodes: nodes) == .node(a, .translation))
        #expect(try AnimationProperty(path: "a/b.scale", nodes: nodes) == .node(b, .scale))
        #expect(try AnimationProperty(path: "Mesh.material.visible", nodes: nodes) == .node(c, .isVisible))
        #expect(try AnimationProperty(path: "scene:foo.morphTargetInfluences[3]", nodes: nodes) == .node(a, .morphWeight(3)))
        // Once skeletons are given, the r187 grammar and findNode order apply.
        let skeleton = try Skeleton(jointNodeIDs: [b], inverseBindMatrices: [matrix_identity_float4x4], names: ["a/b"])
        #expect(throws: PathError.self) { try AnimationProperty(path: "a/b.scale", nodes: nodes, skeletons: ["": skeleton]) }
    }

    // MARK: Components

    @Test
    func `Component indices select one component of vector and color properties`() throws {
        let node = UUID()
        let nodes = ["Hero": node]
        func parse(_ path: String) throws -> AnimationProperty { try AnimationProperty(path: path, nodes: nodes) }
        #expect(try parse("Hero.position[x]") == .node(node, .component(.translation, 0)))
        #expect(try parse("Hero.position[y]") == .node(node, .component(.translation, 1)))
        #expect(try parse("Hero.position[z]") == .node(node, .component(.translation, 2)))
        #expect(try parse("Hero.position[2]") == .node(node, .component(.translation, 2)))
        #expect(try parse("Hero.scale[2]") == .node(node, .component(.scale, 2)))
        #expect(try parse("Hero.scale[0]") == .node(node, .component(.scale, 0)))
        #expect(try parse("Hero.materialParameters[w]") == .node(node, .component(.materialParameters, 3)))
        #expect(try parse("Hero.color[g]") == .node(node, .component(.lightColor, 1)))
        #expect(try AnimationProperty(path: ".position[y]", nodes: [:], defaultNode: node) == .node(node, .component(.translation, 1)))
        // Distinct components are distinct properties.
        #expect(try parse("Hero.position[x]") != parse("Hero.position[y]"))
        #expect(try parse("Hero.position[x]") != parse("Hero.scale[x]"))
        #expect(try parse("Hero.position[x]") != parse("Hero.position"))

        #expect(throws: PathError.componentOutOfRange(property: "scale", index: 3, count: 3)) { try parse("Hero.scale[w]") }
        #expect(throws: PathError.componentOutOfRange(property: "position", index: 7, count: 3)) { try parse("Hero.position[7]") }
        #expect(throws: PathError.componentOutOfRange(property: "color", index: 3, count: 3)) { try parse("Hero.color[3]") }
        #expect(throws: PathError.unsupportedComponent(property: "position", key: "q")) { try parse("Hero.position[q]") }
        #expect(throws: PathError.unsupportedComponent(property: "position", key: "r")) { try parse("Hero.position[r]") }
        #expect(throws: PathError.unsupportedComponent(property: "color", key: "x")) { try parse("Hero.color[x]") }
        #expect(throws: PathError.unsupportedComponent(property: "position", key: "-1")) { try parse("Hero.position[-1]") }
        #expect(throws: PathError.unsupportedComponent(property: "quaternion", key: "x")) { try parse("Hero.quaternion[x]") }
        #expect(throws: PathError.unsupportedComponent(property: "visible", key: "0")) { try parse("Hero.visible[0]") }
        #expect(throws: PathError.unsupportedComponent(property: "intensity", key: "x")) { try parse("Hero.intensity[x]") }
        // Morph target keys keep their own meaning.
        #expect(try parse("Hero.morphTargetInfluences[1]") == .node(node, .morphWeight(1)))
    }

    @Test
    func `Component tracks reject components their property lacks`() throws {
        let node = UUID()
        func track(_ property: AnimationProperty) throws -> AnimationTrack {
            try .number(property, times: [0], values: [1])
        }
        _ = try track(.node(node, .component(.translation, 2)))
        _ = try track(.node(node, .component(.materialParameters, 3)))
        expectInvalidComponent { try track(.node(node, .component(.translation, 3))) }
        expectInvalidComponent { try track(.node(node, .component(.translation, -1))) }
        expectInvalidComponent { try track(.node(node, .component(.rotation, 0))) }
        expectInvalidComponent { try track(.node(node, .component(.lightIntensity, 0))) }
        expectInvalidComponent { try track(.node(node, .component(.component(.scale, 0), 0))) }
        let live = try #require(PhysicallyBasedMaterial().withLiveFactors().liveFactors)
        _ = try track(.material(live, .component(.baseColorFactor, 3)))
        expectInvalidComponent { try track(.material(live, .component(.baseColorFactor, 4))) }
        expectInvalidComponent { try track(.material(live, .component(.roughness, 0))) }
        expectInvalidComponent { try track(.material(live, .component(.textureOffset(.baseColor), 2))) }
        // A component takes numbers, not vectors.
        #expect(throws: AnimationTrack.Failure.self) {
            try AnimationTrack(property: .node(node, .component(.scale, 1)), times: [0], values: [.vector3(.zero)])
        }
    }

    @Test
    func `A component track changes only its component`() throws {
        let hero = SceneNode(transform: SceneTransform(translation: SIMD3(1, 2, 3)), name: "Hero")
        let lamp = SceneNode(light: try PunctualLight(
            kind: .spot(range: 10, innerConeAngle: 0.2, outerConeAngle: 0.6), color: SIMD3(1, 1, 1), intensity: 5
        ), name: "Lamp")
        let nodes = ["Hero": hero.id, "Lamp": lamp.id]
        let source = try graph([hero, lamp])
        func track(_ path: String, _ values: [Float]) throws -> AnimationTrack {
            try .number(AnimationProperty(path: path, nodes: nodes), times: [0, 2], values: values)
        }

        let clip = try AnimationClip(tracks: [
            track("Hero.position[y]", [0, 10]), track("Hero.scale[2]", [1, 3]),
            track("Hero.materialParameters[3]", [1, 5]), track("Lamp.color[g]", [1, 0]),
        ])
        let posed = try played(clip, at: 1).apply(to: source)
        let node = posed.roots[0]
        #expect(simd_distance(node.transform.translation, SIMD3(1, 5, 3)) < 1e-6)
        #expect(simd_distance(node.transform.scale, SIMD3(1, 1, 2)) < 1e-6)
        #expect(node.materialParameters == SIMD4(1, 1, 1, 3))
        #expect(simd_distance(try #require(posed.roots[1].light).color, SIMD3(1, 0.5, 1)) < 1e-6)
        // The other components and the source graph are untouched.
        #expect(source.roots[0].transform.translation == SIMD3(1, 2, 3))
        #expect(source.roots[0].materialParameters == SIMD4(repeating: 1))

        // Every component, one at a time, hits its own slot.
        for (letter, expected) in [("x", SIMD3<Float>(9, 2, 3)), ("y", SIMD3(1, 9, 3)), ("z", SIMD3(1, 2, 9))] {
            let single = try AnimationClip(tracks: [track("Hero.position[\(letter)]", [9, 9])])
            let result = try played(single, at: 0).apply(to: source)
            #expect(result.roots[0].transform.translation == expected, "position[\(letter)]")
        }
        for (index, expected) in [(0, SIMD3<Float>(9, 1, 1)), (1, SIMD3(1, 9, 1)), (2, SIMD3(1, 1, 9))] {
            let single = try AnimationClip(tracks: [track("Hero.scale[\(index)]", [9, 9])])
            let result = try played(single, at: 0).apply(to: source)
            #expect(result.roots[0].transform.scale == expected, "scale[\(index)]")
        }
    }

    @Test
    func `A component track applies on top of a whole-value track and blends toward the node`() throws {
        let hero = SceneNode(transform: SceneTransform(translation: SIMD3(1, 2, 3)), name: "Hero")
        let nodes = ["Hero": hero.id]
        let source = try graph([hero])
        let clip = try AnimationClip(tracks: [
            .vector(AnimationProperty(path: "Hero.position", nodes: nodes), times: [0, 2], values: [.zero, SIMD3(8, 8, 8)]),
            .number(AnimationProperty(path: "Hero.position[x]", nodes: nodes), times: [0], values: [100]),
        ])
        let posed = try played(clip, at: 1).apply(to: source)
        #expect(posed.roots[0].transform.translation == SIMD3(100, 4, 4))

        // Half weight fills the rest of a component's weight with the node's own value.
        let only = try AnimationClip(tracks: [.number(AnimationProperty(path: "Hero.position[y]", nodes: nodes), times: [0], values: [10])])
        let half = try played(only, at: 0, weight: 0.5).apply(to: source)
        #expect(abs(half.roots[0].transform.translation.y - 6) < 1e-6)
        #expect(half.roots[0].transform.translation.x == 1 && half.roots[0].transform.translation.z == 3)

        // A zero scale is rejected by the graph, not written.
        let flat = try AnimationClip(tracks: [.number(AnimationProperty(path: "Hero.scale[1]", nodes: nodes), times: [0], values: [0])])
        #expect(throws: (any Error).self) { try played(flat, at: 0).apply(to: source) }
        // A component of a light's color needs a light.
        let dark = try AnimationClip(tracks: [.number(AnimationProperty(path: "Hero.color[r]", nodes: nodes), times: [0], values: [0])])
        #expect(throws: AnimationMixer.Failure.self) { try played(dark, at: 0).apply(to: source) }
        // A component of a node that is not in the graph is reported.
        let absent = UUID()
        let lost = try AnimationClip(tracks: [.number(.node(absent, .component(.translation, 0)), times: [0], values: [1])])
        #expect(throws: AnimationMixer.Failure.missingNode(absent)) { try played(lost, at: 0).apply(to: source) }
    }

    // MARK: Bones

    private struct BoneRig {
        let mesh = UUID(), hips = UUID(), armLeft = UUID(), armRight = UUID(), hand = UUID()
        func skeleton(names: [String]? = nil) throws -> Skeleton {
            try Skeleton(
                jointNodeIDs: [hips, armLeft, armRight, hand],
                inverseBindMatrices: Array(repeating: matrix_identity_float4x4, count: 4),
                names: names ?? ["Hips", "Arm", "Arm", "Hand"], parentIndices: [nil, 0, 0, 1]
            )
        }
    }

    @Test
    func `Bone paths resolve to the joint node of the named bone`() throws {
        let rig = BoneRig()
        let skeleton = try rig.skeleton()
        let nodes = ["Body": rig.mesh]
        let skeletons = ["Body": skeleton]
        func parse(_ path: String, default node: UUID? = nil) throws -> AnimationProperty {
            try AnimationProperty(path: path, nodes: nodes, defaultNode: node, skeletons: skeletons)
        }
        #expect(try parse("Body.bones[Hand].position") == .node(rig.hand, .translation))
        #expect(try parse("Body.bones[Hips].quaternion") == .node(rig.hips, .rotation))
        // Duplicate names: the first bone answers, as Skeleton.getBoneByName does.
        #expect(try parse("Body.bones[Arm].position") == .node(rig.armLeft, .translation))
        #expect(try parse("Body.bones[Arm].position") != .node(rig.armRight, .translation))
        // A number is a bone index.
        #expect(try parse("Body.bones[2].scale") == .node(rig.armRight, .scale))
        #expect(try parse("Body.bones[3].scale") == .node(rig.hand, .scale))
        // Components and other node properties work on the bone.
        #expect(try parse("Body.bones[1].position[z]") == .node(rig.armLeft, .component(.translation, 2)))
        #expect(try parse("Body.bones[Hand].scale[x]") == .node(rig.hand, .component(.scale, 0)))
        #expect(try parse("Body.bones[Hand].visible") == .node(rig.hand, .isVisible))
        // The default node's skeleton answers a path with no node name, and the node name can be omitted or ".".
        #expect(try parse(".bones[Hand].position", default: rig.mesh) == .node(rig.hand, .translation))
        // findNode: bone names also name nodes when the default node has a skeleton.
        #expect(try parse("Hips.position", default: rig.mesh) == .node(rig.hips, .translation))
        #expect(try parse("Arm.position", default: rig.mesh) == .node(rig.armLeft, .translation))
        // Whole-node paths still work beside skeletons.
        #expect(try parse("Body.position") == .node(rig.mesh, .translation))

        #expect(throws: PathError.unknownBone("Foot")) { try parse("Body.bones[Foot].position") }
        #expect(throws: PathError.unknownBone("9")) { try parse("Body.bones[9].position") }
        #expect(throws: PathError.unknownBone("hand")) { try parse("Body.bones[hand].position") }
        #expect(throws: PathError.missingIndex("bones")) { try parse("Body.bones.position") }
        #expect(throws: PathError.unknownProperty("fur")) { try parse("Body.bones[Hand].fur") }
        #expect(throws: PathError.unsupportedComponent(property: "quaternion", key: "x")) { try parse("Body.bones[Hand].quaternion[x]") }
        #expect(throws: PathError.componentOutOfRange(property: "position", index: 3, count: 3)) { try parse("Body.bones[Hand].position[w]") }
        // Objects that Frostfield does not resolve are errors, not ignored paths.
        #expect(throws: PathError.unsupportedObject("skeleton")) { try parse("Body.skeleton[Hand].position") }
        #expect(throws: PathError.unsupportedObject("geometry")) { try parse("Body.geometry[0].position") }
        // A node without a skeleton cannot take bone paths.
        let other = UUID()
        #expect(throws: PathError.missingSkeleton("Prop")) {
            try AnimationProperty(path: "Prop.bones[Hand].position", nodes: ["Body": rig.mesh, "Prop": other], skeletons: skeletons)
        }
        // Without any skeleton the bones object cannot resolve either.
        #expect(throws: PathError.missingSkeleton("Body")) { try AnimationProperty(path: "Body.bones[Hand].position", nodes: nodes) }
    }

    @Test
    func `Bone names may contain dots, spaces and reserved characters through sanitizing`() throws {
        let rig = BoneRig()
        let skeleton = try rig.skeleton(names: ["Armature.DEF_cog", "Left Arm", "Arm", "Hand"])
        let nodes = ["Body": rig.mesh]
        func parse(_ path: String) throws -> AnimationProperty {
            try AnimationProperty(path: path, nodes: nodes, defaultNode: rig.mesh, skeletons: ["Body": skeleton])
        }
        #expect(try parse(".bones[Armature.DEF_cog].position") == .node(rig.hips, .translation))
        #expect(try parse(".bones[Left Arm].position") == .node(rig.armLeft, .translation))
        // A track name written for a sanitized bone name finds the bone.
        #expect(try parse("Left_Arm.position") == .node(rig.armLeft, .translation))
        #expect(try parse("ArmatureDEF_cog.position") == .node(rig.hips, .translation))
    }

    @Test
    func `A bone binding drives that joint and no other`() throws {
        let rig = BoneRig()
        let skeleton = try rig.skeleton()
        let nodes = ["Body": rig.mesh]
        let hand = SceneNode(id: rig.hand, transform: SceneTransform(translation: SIMD3(0, 1, 0)))
        let armLeft = SceneNode(id: rig.armLeft, transform: SceneTransform(translation: SIMD3(1, 0, 0)), children: [hand])
        let armRight = SceneNode(id: rig.armRight, transform: SceneTransform(translation: SIMD3(-1, 0, 0)))
        let hips = SceneNode(id: rig.hips, children: [armLeft, armRight])
        let source = try graph([SceneNode(id: rig.mesh), hips])

        func property(_ path: String) throws -> AnimationProperty {
            try AnimationProperty(path: path, nodes: nodes, skeletons: ["Body": skeleton])
        }
        let clip = try AnimationClip(tracks: [
            .vector(property("Body.bones[Hand].position"), times: [0, 1], values: [SIMD3(0, 1, 0), SIMD3(0, 3, 0)]),
            .number(property("Body.bones[2].position[x]"), times: [0, 1], values: [-1, -5]),
        ])
        let posed = try played(clip, at: 1).apply(to: source)
        var translations: [UUID: SIMD3<Float>] = [:]
        var pending = posed.roots
        while let node = pending.popLast() {
            translations[node.id] = node.transform.translation
            pending += node.children
        }
        #expect(translations[rig.hand] == SIMD3(0, 3, 0))
        #expect(translations[rig.armRight] == SIMD3(-5, 0, 0))
        #expect(translations[rig.armLeft] == SIMD3(1, 0, 0))
        #expect(translations[rig.hips] == .zero)
        #expect(translations[rig.mesh] == .zero)
    }

    // MARK: Materials

    private func makeSlots() throws -> (skin: PhysicallyBasedMaterial.LiveFactors, cloth: PhysicallyBasedMaterial.LiveFactors, slots: [AnimationProperty.MaterialSlot]) {
        let skin = try #require(PhysicallyBasedMaterial(
            roughness: 0.5, baseColorFactor: SIMD4(0.2, 0.4, 0.6, 0)
        ).withLiveFactors().liveFactors)
        let cloth = try #require(PhysicallyBasedMaterial(
            roughness: 0.9, baseColorFactor: SIMD4(0.1, 0.1, 0.1, 1)
        ).withLiveFactors().liveFactors)
        return (skin, cloth, [.init(name: "Skin", factors: skin), .init(name: "Cloth", factors: cloth)])
    }

    @Test
    func `Material paths resolve to the typed factor of the named or indexed slot`() throws {
        let body = UUID()
        let (skin, cloth, slots) = try makeSlots()
        let nodes = ["Body": body]
        func parse(_ path: String, materials: [String: [AnimationProperty.MaterialSlot]]? = nil) throws -> AnimationProperty {
            try AnimationProperty(path: path, nodes: nodes, materials: materials ?? ["Body": slots])
        }
        #expect(try parse("Body.materials[Cloth].roughness") == .material(cloth, .roughness))
        #expect(try parse("Body.materials[Skin].roughness") == .material(skin, .roughness))
        #expect(try parse("Body.materials[Cloth].roughness") != .material(skin, .roughness))
        #expect(try parse("Body.materials[0].roughness") == .material(skin, .roughness))
        #expect(try parse("Body.materials[1].metalness") == .material(cloth, .metallic))
        #expect(try parse("Body.materials[1].opacity") == .material(cloth, .component(.baseColorFactor, 3)))
        #expect(try parse("Body.materials[Skin].color") == .material(skin, .baseColorRGB))
        #expect(try parse("Body.materials[Skin].color[g]") == .material(skin, .component(.baseColorRGB, 1)))
        #expect(try parse("Body.materials[Skin].color[2]") == .material(skin, .component(.baseColorRGB, 2)))
        #expect(try parse("Body.materials[Skin].emissive[r]") == .material(skin, .component(.emissiveFactor, 0)))
        #expect(try parse("Body.materials[Skin].emissiveIntensity") == .material(skin, .emissiveStrength))
        #expect(try parse("Body.materials[Skin].alphaTest") == .material(skin, .alphaCutoff))
        #expect(try parse("Body.materials[Skin].aoMapIntensity") == .material(skin, .occlusionStrength))
        #expect(try parse("Body.materials[Skin].clearcoat") == .material(skin, .clearcoatFactor))
        #expect(try parse("Body.materials[Skin].clearcoatRoughness") == .material(skin, .clearcoatRoughness))
        #expect(try parse("Body.materials[Skin].transmission") == .material(skin, .transmissionFactor))
        #expect(try parse("Body.materials[Skin].specularIntensity") == .material(skin, .specularFactor))
        #expect(try parse("Body.materials[Skin].specularColor") == .material(skin, .specularColor))
        #expect(try parse("Body.materials[Skin].sheenColor[b]") == .material(skin, .component(.sheenColor, 2)))
        #expect(try parse("Body.materials[Skin].sheenRoughness") == .material(skin, .sheenRoughness))
        #expect(try parse("Body.materials[Skin].iridescence") == .material(skin, .iridescenceFactor))
        #expect(try parse("Body.materials[Skin].anisotropy") == .material(skin, .anisotropyStrength))
        #expect(try parse("Body.materials[Skin].anisotropyRotation") == .material(skin, .anisotropyRotation))
        // `material` without an index needs exactly one slot, and `.material[0]` indexes like `.materials`.
        #expect(try parse("Body.material[Cloth].opacity") == .material(cloth, .component(.baseColorFactor, 3)))
        #expect(try parse("Body.material.opacity", materials: ["Body": [slots[1]]]) == .material(cloth, .component(.baseColorFactor, 3)))
        #expect(try AnimationProperty(
            path: ".material.opacity", nodes: nodes, defaultNode: body, materials: ["": [slots[0]]]
        ) == .material(skin, .component(.baseColorFactor, 3)))
        // Texture transforms of the base color map.
        let single = ["Body": [slots[0]]]
        #expect(try parse("Body.map.repeat", materials: single) == .material(skin, .textureScale(.baseColor)))
        #expect(try parse("Body.map.offset", materials: single) == .material(skin, .textureOffset(.baseColor)))
        #expect(try parse("Body.map.offset[y]", materials: single) == .material(skin, .component(.textureOffset(.baseColor), 1)))
        #expect(try parse("Body.map.rotation", materials: single) == .material(skin, .textureRotation(.baseColor)))
        #expect(try parse("Body.map.repeat[x]", materials: single) == .material(skin, .component(.textureScale(.baseColor), 0)))

        #expect(throws: PathError.missingMaterial("Body")) { try parse("Body.material.opacity") }
        #expect(throws: PathError.missingIndex("materials")) { try parse("Body.materials.opacity") }
        #expect(throws: PathError.unknownMaterial("Hair")) { try parse("Body.materials[Hair].opacity") }
        #expect(throws: PathError.unknownMaterial("5")) { try parse("Body.materials[5].opacity") }
        #expect(throws: PathError.unknownProperty("shininess")) { try parse("Body.materials[0].shininess") }
        #expect(throws: PathError.unknownProperty("normalScale")) { try parse("Body.materials[0].normalScale") }
        #expect(throws: PathError.unknownProperty("tint")) { try parse("Body.map.tint", materials: single) }
        #expect(throws: PathError.unsupportedComponent(property: "opacity", key: "0")) { try parse("Body.materials[0].opacity[0]") }
        #expect(throws: PathError.unsupportedComponent(property: "roughness", key: "x")) { try parse("Body.materials[0].roughness[x]") }
        #expect(throws: PathError.unsupportedComponent(property: "rotation", key: "0")) { try parse("Body.map.rotation[0]", materials: single) }
        #expect(throws: PathError.componentOutOfRange(property: "color", index: 3, count: 3)) { try parse("Body.materials[0].color[3]") }
        #expect(throws: PathError.componentOutOfRange(property: "offset", index: 2, count: 2)) { try parse("Body.map.offset[z]", materials: single) }
        #expect(throws: PathError.missingMaterial("Hat")) {
            try AnimationProperty(path: "Hat.materials[0].opacity", nodes: ["Hat": UUID()], materials: ["Body": slots])
        }
    }

    @Test
    func `Material bindings write the targeted factor of the targeted slot and stopping restores`() throws {
        let body = UUID()
        let (skin, cloth, slots) = try makeSlots()
        let nodes = ["Body": body]
        func property(_ path: String) throws -> AnimationProperty {
            try AnimationProperty(path: path, nodes: nodes, materials: ["Body": slots])
        }
        let clip = try AnimationClip(tracks: [
            .number(property("Body.materials[Cloth].roughness"), times: [0, 1], values: [0.2, 0.8]),
            .number(property("Body.materials[0].color[g]"), times: [0, 1], values: [1, 0]),
            .number(property("Body.materials[Skin].opacity"), times: [0, 1], values: [0, 1]),
        ])
        var mixer = AnimationMixer()
        let action = try mixer.addAction(for: clip)
        try mixer.play(action)
        try mixer.update(deltaTime: 0.5)
        try mixer.applyLiveProperties()
        // Cloth roughness only.
        #expect(abs(cloth.current.roughness - 0.5) < 1e-6)
        #expect(cloth.current.baseColorFactor == cloth.rest.baseColorFactor)
        // Skin: green and alpha only; red, blue and roughness are untouched.
        #expect(simd_distance(skin.current.baseColorFactor, SIMD4(0.2, 0.5, 0.6, 0.5)) < 1e-6)
        #expect(skin.current.roughness == skin.rest.roughness)

        try mixer.stop(action)
        try mixer.applyLiveProperties()
        #expect(skin.current == skin.rest)
        #expect(cloth.current == cloth.rest)
    }

    @Test
    func `A stopped component track leaves the animated whole factor in charge`() throws {
        let (skin, _, _) = try makeSlots()
        let whole = AnimationProperty.material(skin, .baseColorFactor)
        let alpha = AnimationProperty.material(skin, .component(.baseColorFactor, 3))
        var mixer = AnimationMixer()
        let wholeAction = try mixer.addAction(for: AnimationClip(tracks: [
            AnimationTrack(property: whole, times: [0, 1], values: [.vector4(SIMD4(0, 0, 0, 0)), .vector4(SIMD4(1, 1, 1, 1))]),
        ]))
        let alphaAction = try mixer.addAction(for: AnimationClip(tracks: [
            .number(alpha, times: [0], values: [0.25]),
        ]))
        try mixer.play(wholeAction)
        try mixer.update(deltaTime: 0.5)
        try mixer.applyLiveProperties()
        // The alpha action never played, so the animated whole factor keeps its own alpha.
        #expect(skin.current.baseColorFactor == SIMD4(0.5, 0.5, 0.5, 0.5))

        // Once it plays, the component applies on top of the whole factor.
        try mixer.play(alphaAction)
        try mixer.applyLiveProperties()
        #expect(skin.current.baseColorFactor == SIMD4(0.5, 0.5, 0.5, 0.25))

        // Stopping it again hands the alpha back to the whole factor.
        try mixer.stop(alphaAction)
        try mixer.applyLiveProperties()
        #expect(skin.current.baseColorFactor == SIMD4(0.5, 0.5, 0.5, 0.5))

        // Without any whole-factor track, a stopped component returns to rest.
        try skin.set(skin.rest)
        var alone = AnimationMixer()
        let only = try alone.addAction(for: AnimationClip(tracks: [.number(alpha, times: [0], values: [0.25])]))
        try alone.play(only)
        try alone.applyLiveProperties()
        #expect(skin.current.baseColorFactor.w == 0.25)
        try alone.stop(only)
        try alone.applyLiveProperties()
        #expect(skin.current == skin.rest)
    }

    @Test
    func `The r187 opacity vector sets the alpha of the material`() throws {
        // PropertyBinding.tests.js: opacity starts at 0, setValue([1]) makes it 1.
        let (skin, _, slots) = try makeSlots()
        let mesh = UUID()
        let property = try AnimationProperty(path: ".material.opacity", nodes: [:], defaultNode: mesh, materials: ["": [slots[0]]])
        #expect(skin.current.baseColorFactor.w == 0)
        var mixer = AnimationMixer()
        try mixer.play(mixer.addAction(for: AnimationClip(tracks: [.number(property, times: [0], values: [1])])))
        try mixer.applyLiveProperties()
        #expect(skin.current.baseColorFactor == SIMD4(0.2, 0.4, 0.6, 1))
        #expect(skin.current.roughness == 0.5)
        // The second r187 vector, `.material[opacity]`, reads a material member by a string key. Frostfield
        // properties are typed, so the path is refused instead of ignored.
        #expect(throws: PathError.unknownProperty("material")) {
            try AnimationProperty(path: ".material[opacity]", nodes: [:], defaultNode: mesh, materials: ["": [slots[0]]])
        }
    }

    @Test
    func `A material factor the material lacks cannot be animated through a component either`() throws {
        let (skin, _, slots) = try makeSlots()
        let nodes = ["Body": UUID()]
        let property = try AnimationProperty(path: "Body.map.offset[y]", nodes: nodes, materials: ["Body": [slots[0]]])
        var mixer = AnimationMixer()
        try mixer.play(mixer.addAction(for: AnimationClip(tracks: [.number(property, times: [0], values: [1])])))
        let factor = AnimationProperty.Material.component(.textureOffset(.baseColor), 1)
        #expect(throws: PhysicallyBasedMaterial.LiveFactors.Failure.missingFactor(factor)) { try mixer.applyLiveProperties() }
        #expect(skin.current == skin.rest)
    }

    // MARK: Archives

    @Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil, "Requires a Metal device"))
    func `Component tracks survive a scene archive and are validated against their nodes`() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let hero = SceneNode(name: "Hero")
        let lamp = SceneNode(light: try PunctualLight(kind: .point(range: 4), intensity: 2), name: "Lamp")
        let source = try graph([hero, lamp])
        let clip = try AnimationClip(name: "Components", tracks: [
            .number(.node(hero.id, .component(.translation, 1)), times: [0, 1], values: [0, 2]),
            .number(.node(hero.id, .component(.scale, 2)), times: [0, 1], values: [1, 3]),
            .number(.node(lamp.id, .component(.lightColor, 1)), times: [0, 1], values: [1, 0]),
        ])
        let archive = try SceneArchive(capturing: source, animations: [clip])
        let decoded = try archive.load(device: device)
        let restored = try #require(decoded.animations.first)
        #expect(Set(restored.tracks.map(\.property)) == Set(clip.tracks.map(\.property)))
        #expect(try SceneArchive(capturing: decoded.graph, animations: decoded.animations) == archive)
        let posed = try played(restored, at: 1).apply(to: decoded.graph)
        #expect(posed.roots[0].transform.translation == SIMD3(0, 2, 0))
        #expect(posed.roots[0].transform.scale == SIMD3(1, 1, 3))

        let colorless = try AnimationClip(tracks: [.number(.node(hero.id, .component(.lightColor, 0)), times: [0], values: [1])])
        #expect(throws: SceneArchive.Failure.self) { try SceneArchive(capturing: source, animations: [colorless]) }
    }
}

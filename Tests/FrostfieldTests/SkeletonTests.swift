import Foundation
import Frostfield
import Metal
import Testing
import simd

struct SkeletonTests {
    // MARK: Independent CPU math

    /// T × R × S built from separate matrices, not from `SceneTransform.matrix`.
    private func matrix(_ transform: SceneTransform) -> simd_float4x4 {
        let translation = simd_float4x4(columns: (
            SIMD4(1, 0, 0, 0), SIMD4(0, 1, 0, 0), SIMD4(0, 0, 1, 0), SIMD4(transform.translation, 1)
        ))
        return translation * simd_float4x4(transform.rotation) * simd_float4x4(diagonal: SIMD4(transform.scale, 1))
    }

    /// A matrix inverse with the last row restored to exactly (0, 0, 0, 1), which `JointPalette` requires of affine transforms.
    private func inverse(_ matrix: simd_float4x4) -> simd_float4x4 {
        var result = simd_inverse(matrix)
        result.columns.0.w = 0
        result.columns.1.w = 0
        result.columns.2.w = 0
        result.columns.3.w = 1
        return result
    }

    private func close(_ a: simd_float4x4, _ b: simd_float4x4, tolerance: Float = 1e-4) -> Bool {
        simd_distance(a.columns.0, b.columns.0) <= tolerance && simd_distance(a.columns.1, b.columns.1) <= tolerance
            && simd_distance(a.columns.2, b.columns.2) <= tolerance && simd_distance(a.columns.3, b.columns.3) <= tolerance
    }

    private func rotation(_ degrees: Float, _ axis: SIMD3<Float>) -> simd_quatf {
        simd_quatf(angle: degrees * .pi / 180, axis: simd_normalize(axis))
    }

    // MARK: A rig with a transformed non-bone parent and a transformed mesh node

    private struct Rig {
        let armature = UUID(), root = UUID(), mid = UUID(), tip = UUID(), mesh = UUID()
        var armatureTransform = SceneTransform(
            translation: SIMD3(5, 0, 0), rotation: simd_quatf(angle: .pi / 2, axis: SIMD3(0, 0, 1)), scale: SIMD3(repeating: 2)
        )
        var meshTransform = SceneTransform(
            translation: SIMD3(-3, 2, 1), rotation: simd_quatf(angle: 0.6, axis: SIMD3(0, 1, 0))
        )
        var rootLocal = SceneTransform(translation: SIMD3(0, 1, 0))
        var midLocal = SceneTransform(translation: SIMD3(0, 1, 0), rotation: simd_quatf(angle: 0.35, axis: SIMD3(1, 0, 0)))
        var tipLocal = SceneTransform(translation: SIMD3(0, 0.5, 0), rotation: simd_quatf(angle: -0.17, axis: SIMD3(0, 0, 1)))

        var joints: [UUID] { [root, mid, tip] }

        func graph() throws -> SceneGraph {
            let tipNode = SceneNode(id: tip, transform: tipLocal, name: "Tip")
            let midNode = SceneNode(id: mid, transform: midLocal, children: [tipNode], name: "Mid")
            let rootNode = SceneNode(id: root, transform: rootLocal, children: [midNode], name: "Root")
            let armatureNode = SceneNode(id: armature, transform: armatureTransform, children: [rootNode], name: "Armature")
            let meshNode = SceneNode(id: mesh, transform: meshTransform, name: "Body")
            return SceneGraph(
                roots: [armatureNode, meshNode], camera: try PerspectiveCamera(verticalFieldOfView: 1, near: 0.1, far: 100)
            )
        }

        /// Joint world matrices by hand.
        func worlds(_ matrix: (SceneTransform) -> simd_float4x4) -> [simd_float4x4] {
            let root = matrix(armatureTransform) * matrix(rootLocal)
            let mid = root * matrix(midLocal)
            return [root, mid, mid * matrix(tipLocal)]
        }
    }

    private func makeSkeleton(for rig: Rig) throws -> Skeleton {
        // glTF's inverse bind matrix: inverse(jointBindWorld) × meshBindWorld, computed independently.
        let meshWorld = matrix(rig.meshTransform)
        let inverses = rig.worlds(matrix).map { inverse($0) * meshWorld }
        return try Skeleton(
            jointNodeIDs: rig.joints, inverseBindMatrices: inverses, names: ["Root", "Mid", "Tip"], parentIndices: [nil, 0, 1]
        )
    }

    @Test
    func `The palette of a skeleton equals an independent CPU matrix computation`() throws {
        let bind = Rig()
        let skeleton = try makeSkeleton(for: bind)
        // Bind pose: every palette matrix is the identity.
        let atBind = try skeleton.jointPalette(in: bind.graph(), meshNode: bind.mesh)
        #expect(atBind.matrices.allSatisfy { close($0, matrix_identity_float4x4) })

        var posed = bind
        posed.rootLocal = SceneTransform(translation: SIMD3(0.5, 1.5, -0.25), rotation: rotation(25, SIMD3(0, 1, 0)))
        posed.midLocal = SceneTransform(
            translation: SIMD3(0, 1, 0), rotation: rotation(70, SIMD3(0, 0, 1)), scale: SIMD3(1, 1.4, 1)
        )
        posed.tipLocal = SceneTransform(translation: SIMD3(0.1, 0.5, 0), rotation: rotation(-40, SIMD3(1, 1, 0)))
        posed.meshTransform = SceneTransform(translation: SIMD3(-3, 2, 1), rotation: rotation(34.4, SIMD3(0, 1, 0)))

        let meshBind = matrix(bind.meshTransform)
        let inverses = bind.worlds(matrix).map { inverse($0) * meshBind }
        let expected = zip(posed.worlds(matrix), inverses).map { inverse(matrix(posed.meshTransform)) * $0 * $1 }

        let graph = try posed.graph()
        let palette = try skeleton.jointPalette(in: graph, meshNode: posed.mesh)
        try #require(palette.matrices.count == 3)
        for (index, matrix) in palette.matrices.enumerated() {
            #expect(close(matrix, expected[index]), "bone \(index)")
        }
        #expect(!palette.matrices.allSatisfy { close($0, matrix_identity_float4x4) })

        // It is the palette the renderer builds from the same transforms.
        let resolved = try graph.resolve()
        let world = Dictionary(uniqueKeysWithValues: resolved.map { ($0.id, $0.worldTransform) })
        let meshWorld = try #require(world[posed.mesh])
        let jointWorld = try posed.joints.map { try #require(world[$0]) }
        let direct = try JointPalette(meshWorld: meshWorld, jointWorld: jointWorld, inverseBindMatrices: skeleton.inverseBindMatrices)
        #expect(palette == direct)
        #expect(try skeleton.jointPalette(meshWorld: meshWorld, jointWorldTransforms: world) == direct)

        // A missing joint is an error, not an identity bone.
        var partial = world
        partial[posed.mid] = nil
        #expect(throws: Skeleton.Failure.missingJoint(posed.mid)) {
            try skeleton.jointPalette(meshWorld: matrix_identity_float4x4, jointWorldTransforms: partial)
        }
    }

    @Test
    func `pose restores the bind pose of every joint under a transformed parent`() throws {
        let bind = Rig()
        let skeleton = try makeSkeleton(for: bind)
        var moved = bind
        moved.rootLocal = SceneTransform(translation: SIMD3(2, -1, 4), rotation: rotation(80, SIMD3(1, 0, 0)))
        moved.midLocal = SceneTransform(translation: SIMD3(0, 2, 0), rotation: rotation(-60, SIMD3(0, 1, 0)), scale: SIMD3(1, 2, 1))
        moved.tipLocal = SceneTransform(translation: SIMD3(1, 0.5, 0), rotation: rotation(15, SIMD3(0, 0, 1)))
        let movedGraph = try moved.graph()
        let before = try skeleton.jointPalette(in: movedGraph, meshNode: bind.mesh)
        #expect(!before.matrices.allSatisfy { close($0, matrix_identity_float4x4) })

        let restored = try skeleton.pose(in: movedGraph, meshNode: bind.mesh)
        let palette = try skeleton.jointPalette(in: restored, meshNode: bind.mesh)
        for (index, matrix) in palette.matrices.enumerated() {
            #expect(close(matrix, matrix_identity_float4x4), "bone \(index) is back at its bind pose")
        }
        // The local transforms are the bind ones, found through the armature's own transform.
        let expectedWorlds = bind.worlds(matrix)
        let resolved = try restored.resolve()
        for (index, id) in bind.joints.enumerated() {
            let world = try #require(resolved.first { $0.id == id }).worldTransform
            #expect(close(world, expectedWorlds[index]), "bone \(index) world")
        }
        var nodes: [UUID: SceneTransform] = [:]
        var pending = restored.roots
        while let node = pending.popLast() {
            nodes[node.id] = node.transform
            pending += node.children
        }
        #expect(close(matrix(try #require(nodes[bind.root])), matrix(bind.rootLocal)))
        #expect(close(matrix(try #require(nodes[bind.mid])), matrix(bind.midLocal)))
        #expect(close(matrix(try #require(nodes[bind.tip])), matrix(bind.tipLocal)))
        // Nodes that are not bones keep their transforms.
        #expect(nodes[bind.armature] == bind.armatureTransform)
        #expect(nodes[bind.mesh] == bind.meshTransform)
        // The source graph is a value and stays posed.
        #expect(try skeleton.jointPalette(in: movedGraph, meshNode: bind.mesh) == before)

        // Posing an already restored graph changes nothing.
        let again = try skeleton.pose(in: restored, meshNode: bind.mesh)
        #expect(try skeleton.jointPalette(in: again, meshNode: bind.mesh).matrices.allSatisfy { close($0, matrix_identity_float4x4) })
    }

    @Test
    func `pose reports joints it cannot place`() throws {
        let rig = Rig()
        let skeleton = try makeSkeleton(for: rig)
        var graph = try rig.graph()
        graph.roots[0].children[0].children[0].children = []
        #expect(throws: Skeleton.Failure.missingJoint(rig.tip)) { try skeleton.pose(in: graph, meshNode: rig.mesh) }
        #expect(throws: Skeleton.Failure.missingJoint(rig.tip)) { try skeleton.jointPalette(in: graph, meshNode: rig.mesh) }

        var pivoted = try rig.graph()
        pivoted.roots[0].children[0].pivot = SIMD3(0, 1, 0)
        #expect(throws: Skeleton.Failure.unsupportedJoint(rig.root)) { try skeleton.pose(in: pivoted, meshNode: rig.mesh) }

        let unknownMesh = UUID()
        #expect(throws: Skeleton.Failure.missingJoint(unknownMesh)) { try skeleton.pose(in: rig.graph(), meshNode: unknownMesh) }

        // A singular inverse bind matrix has no bind pose to derive or restore.
        let identities = [matrix_identity_float4x4, matrix_identity_float4x4, simd_float4x4(diagonal: SIMD4(0, 1, 1, 1))]
        #expect(throws: Skeleton.Failure.singularInverseBind("")) {
            try Skeleton(jointNodeIDs: rig.joints, inverseBindMatrices: identities)
        }
        let singular = try Skeleton(
            jointNodeIDs: rig.joints, inverseBindMatrices: identities, restLocalTransforms: Array(repeating: SceneTransform(), count: 3)
        )
        #expect(throws: Skeleton.Failure.singularInverseBind("")) { try singular.pose(in: rig.graph()) }
    }

    @Test
    func `calculatingInverses reproduces the current pose as the bind pose`() throws {
        var rig = Rig()
        let skeleton = try makeSkeleton(for: rig)
        rig.rootLocal = SceneTransform(translation: SIMD3(1, 2, 3), rotation: rotation(33, SIMD3(0, 1, 0)))
        rig.midLocal = SceneTransform(translation: SIMD3(0, 1, 0), rotation: rotation(-12, SIMD3(1, 0, 0)))
        let graph = try rig.graph()
        let calculated = try skeleton.calculatingInverses(in: graph, meshNode: rig.mesh)

        let meshWorld = matrix(rig.meshTransform)
        for (index, world) in rig.worlds(matrix).enumerated() {
            #expect(close(calculated.bones[index].inverseBindMatrix, inverse(world) * meshWorld), "bone \(index)")
        }
        #expect(calculated.bones.map(\.name) == ["Root", "Mid", "Tip"])
        #expect(calculated.bones.map(\.parentIndex) == [nil, 0, 1])
        #expect(calculated.bones[0].restLocalTransform == rig.rootLocal)
        #expect(calculated.bones[1].restLocalTransform == rig.midLocal)
        #expect(calculated.bones[2].restLocalTransform == rig.tipLocal)
        // The current pose is now the bind pose, and pose() from any other pose returns to it.
        #expect(try calculated.jointPalette(in: graph, meshNode: rig.mesh).matrices.allSatisfy { close($0, matrix_identity_float4x4) })
        var other = rig
        let defaults = Rig()
        other.rootLocal = defaults.rootLocal
        other.midLocal = defaults.midLocal
        other.tipLocal = defaults.tipLocal
        let restored = try calculated.pose(in: other.graph(), meshNode: rig.mesh)
        let restoredPalette = try calculated.jointPalette(in: restored, meshNode: rig.mesh)
        #expect(restoredPalette.matrices.allSatisfy { close($0, matrix_identity_float4x4) })
        let resolved = try restored.resolve()
        for (index, id) in rig.joints.enumerated() {
            #expect(close(try #require(resolved.first { $0.id == id }).worldTransform, rig.worlds(matrix)[index]))
        }
    }

    @Test
    func `A skeleton from matrices derives its bind pose like Skeleton.pose`() throws {
        let ids = (0..<3).map { _ in UUID() }
        // Bind worlds in mesh space: (0,1,0), (0,2,0) and (1,2,0) with the last one scaled by two.
        let worlds = [
            matrix(SceneTransform(translation: SIMD3(0, 1, 0))),
            matrix(SceneTransform(translation: SIMD3(0, 2, 0), rotation: rotation(90, SIMD3(0, 0, 1)))),
            matrix(SceneTransform(translation: SIMD3(1, 2, 0), rotation: rotation(90, SIMD3(0, 0, 1)), scale: SIMD3(repeating: 2))),
        ]
        let skeleton = try Skeleton(
            jointNodeIDs: ids, inverseBindMatrices: worlds.map { inverse($0) }, names: ["a", "b", "c"], parentIndices: [nil, 0, 1]
        )
        let locals = try skeleton.bindPoseLocalTransforms()
        try #require(locals.count == 3)
        // Each local transform composes back to the bind world with its parent.
        #expect(close(matrix(locals[0]), worlds[0]))
        #expect(close(matrix(locals[0]) * matrix(locals[1]), worlds[1]))
        #expect(close(matrix(locals[0]) * matrix(locals[1]) * matrix(locals[2]), worlds[2]))
        #expect(simd_distance(locals[1].translation, SIMD3(0, 1, 0)) < 1e-5)
        #expect(simd_distance(locals[2].scale, SIMD3(repeating: 2)) < 1e-5)
        #expect(skeleton.bones.map(\.restLocalTransform) == locals)

        let explicit = [SceneTransform(translation: SIMD3(9, 9, 9)), SceneTransform(), SceneTransform()]
        let given = try Skeleton(
            jointNodeIDs: ids, inverseBindMatrices: worlds.map { inverse($0) }, restLocalTransforms: explicit
        )
        #expect(given.bones.map(\.restLocalTransform) == explicit)
        #expect(given.bones.map(\.name) == ["", "", ""])
        #expect(given.bones.map(\.parentIndex) == [nil, nil, nil])
        #expect(given.jointNodeIDs == ids)
    }

    @Test
    func `Name lookup returns the first bone with the name, and reports missing names`() throws {
        let ids = (0..<4).map { _ in UUID() }
        let skeleton = try Skeleton(
            jointNodeIDs: ids, inverseBindMatrices: Array(repeating: matrix_identity_float4x4, count: 4),
            names: ["Hips", "Arm", "Arm", "Hand"]
        )
        #expect(skeleton.boneIndex(named: "Arm") == 1)
        #expect(skeleton.bone(named: "Arm")?.jointNodeID == ids[1])
        #expect(skeleton.bone(named: "Hand")?.jointNodeID == ids[3])
        #expect(skeleton.bone(named: "Hips")?.jointNodeID == ids[0])
        // Names are exact: no case folding, trimming or sanitizing.
        #expect(skeleton.bone(named: "arm") == nil)
        #expect(skeleton.bone(named: "Arm ") == nil)
        #expect(skeleton.bone(named: "") == nil)
        #expect(skeleton.bone(named: "Missing") == nil)
        #expect(skeleton.boneIndex(named: "Missing") == nil)
        #expect(try skeleton.requiredBone(named: "Hand").jointNodeID == ids[3])
        #expect(throws: Skeleton.Failure.unknownBone("Missing")) { try skeleton.requiredBone(named: "Missing") }
        // Unnamed bones share the empty name, as Three.js Bone.name does; the first answers.
        let unnamed = try Skeleton(jointNodeIDs: ids, inverseBindMatrices: Array(repeating: matrix_identity_float4x4, count: 4))
        #expect(unnamed.bone(named: "")?.jointNodeID == ids[0])
    }

    @Test
    func `Skeleton validation rejects broken hierarchies and counts`() throws {
        let ids = (0..<3).map { _ in UUID() }
        let identities = Array(repeating: matrix_identity_float4x4, count: 3)
        #expect(throws: Skeleton.Failure.jointCount) { try Skeleton(jointNodeIDs: [], inverseBindMatrices: []) }
        #expect(throws: Skeleton.Failure.jointCount) {
            try Skeleton(
                jointNodeIDs: (0..<257).map { _ in UUID() }, inverseBindMatrices: Array(repeating: matrix_identity_float4x4, count: 257)
            )
        }
        #expect(throws: Skeleton.Failure.countMismatch) { try Skeleton(jointNodeIDs: ids, inverseBindMatrices: [matrix_identity_float4x4]) }
        #expect(throws: Skeleton.Failure.countMismatch) { try Skeleton(jointNodeIDs: ids, inverseBindMatrices: identities, names: ["a"]) }
        #expect(throws: Skeleton.Failure.duplicateJoint(ids[0])) {
            try Skeleton(jointNodeIDs: [ids[0], ids[0], ids[1]], inverseBindMatrices: identities)
        }
        #expect(throws: Skeleton.Failure.invalidParent(bone: 1)) {
            try Skeleton(jointNodeIDs: ids, inverseBindMatrices: identities, parentIndices: [nil, 7, nil])
        }
        #expect(throws: Skeleton.Failure.invalidParent(bone: 2)) {
            try Skeleton(jointNodeIDs: ids, inverseBindMatrices: identities, parentIndices: [nil, nil, 2])
        }
        #expect(throws: Skeleton.Failure.parentCycle(bone: 0)) {
            try Skeleton(jointNodeIDs: ids, inverseBindMatrices: identities, parentIndices: [1, 2, 0])
        }
        // A parent may follow its child in the joint order, as glTF allows.
        let reversed = try Skeleton(jointNodeIDs: ids, inverseBindMatrices: identities, parentIndices: [2, 2, nil])
        #expect(reversed.bones.map(\.parentIndex) == [2, 2, nil])
    }

    // MARK: glTF and prepared scenes

    private func skinAsset() throws -> Data {
        var fixture = GLTFMotionFixture()
        let position = fixture.floats([0, 0, 0, 1, 0, 0, 0, 1, 0], type: "VEC3", count: 3)
        let joints = fixture.bytes(Array(repeating: 0, count: 12), type: "VEC4", count: 3, component: 5121)
        let weights = fixture.bytes(
            [255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0], type: "VEC4", count: 3, component: 5121, normalized: true
        )
        let bindMatrices = fixture.floats([
            1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -3, 0, 1,
            1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -1, 0, 1,
        ], type: "MAT4", count: 2)
        let nodes: [[String: Any]] = [
            ["name": "Body", "mesh": 0, "skin": 0],
            ["name": "Hips", "translation": [0, 1, 0], "children": [2]],
            ["name": "Spine", "translation": [0, 2, 0], "rotation": [0, 0, 0.38268343, 0.92387953]],
        ]
        return try fixture.document([
            "scenes": [["nodes": [0, 1]]], "nodes": nodes,
            "meshes": [["primitives": [["attributes": ["POSITION": position, "JOINTS_0": joints, "WEIGHTS_0": weights]]]]],
            "skins": [["name": "Rig", "joints": [2, 1], "inverseBindMatrices": bindMatrices]],
        ])
    }

    @Test
    func `A skeleton is built from a glTF skin with names, parents and rest transforms`() throws {
        let scene = try GLTFMeshLoader.loadScene(data: skinAsset(), includeSkins: true)
        let skin = try #require(scene.skins.first)
        let ids = Dictionary(uniqueKeysWithValues: scene.nodes.map { ($0.sourceIndex, UUID()) })
        let skeleton = try Skeleton(skin: skin, in: scene, nodeIDs: ids)

        #expect(skeleton.bones.map(\.name) == ["Spine", "Hips"])
        #expect(skeleton.jointNodeIDs == [ids[2]!, ids[1]!])
        #expect(skeleton.bones.map(\.parentIndex) == [1, nil])
        #expect(skeleton.inverseBindMatrices.map { $0.columns.3 } == [SIMD4(0, -3, 0, 1), SIMD4(0, -1, 0, 1)])
        let spine = try #require(scene.nodes.first { $0.sourceIndex == 2 })
        #expect(skeleton.bones[0].restLocalTransform == spine.localTransform)
        #expect(skeleton.bones[0].restLocalTransform.translation == SIMD3(0, 2, 0))
        #expect(abs(skeleton.bones[0].restLocalTransform.rotation.angle - .pi / 4) < 1e-5)
        #expect(skeleton.bone(named: "Hips")?.jointNodeID == ids[1])

        var missing = ids
        missing[2] = nil
        #expect(throws: Skeleton.Failure.missingNode(2)) { try Skeleton(skin: skin, in: scene, nodeIDs: missing) }
    }

    @Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil, "Requires a Metal device"))
    func `A prepared scene exposes its skeletons and posing uses their palettes`() throws {
        let scene = try GLTFMeshLoader.loadScene(data: skinAsset(), includeSkins: true)
        let device = try #require(MTLCreateSystemDefaultDevice())
        let prepared = try PreparedGLTFScene(device: device, colorPixelFormat: .bgra8Unorm, scene: scene)
        let body = try #require(prepared.nodeIDs[0])
        let hips = try #require(prepared.nodeIDs[1])
        let spine = try #require(prepared.nodeIDs[2])
        let skeleton = try #require(prepared.skeleton(forNode: body))
        #expect(prepared.skeletons.keys.sorted() == [0])
        #expect(prepared.skeletons[0] == skeleton)
        #expect(skeleton.jointNodeIDs == [spine, hips])
        #expect(skeleton.bones.map(\.name) == ["Spine", "Hips"])
        #expect(prepared.skeleton(forNode: hips) == nil)

        let camera = try PerspectiveCamera(verticalFieldOfView: 1, near: 0.1, far: 20)
        let rest = try prepared.graph(camera: camera)
        let draw = try #require(try rest.resolve().first { $0.mesh != nil })
        // The skinned draws sit at the origin, where inverse bind matrices are plain inverses.
        #expect(close(draw.worldTransform, matrix_identity_float4x4))
        let restPalette = try #require(draw.jointPalette)
        #expect(try skeleton.jointPalette(in: rest, meshNode: draw.id) == restPalette)

        // Move the Hips joint with a typed track. The draw's palette is the skeleton's, and the CPU's.
        let clip = try AnimationClip(tracks: [
            .vector(.node(hips, .translation), times: [0, 1], values: [SIMD3(0, 1, 0), SIMD3(2, 1, 0)]),
        ])
        var mixer = AnimationMixer()
        let action = try mixer.addAction(for: clip)
        try mixer.play(action)
        try mixer.setTime(1, for: action)
        let posed = try prepared.posing(mixer.apply(to: rest))
        let posedDraw = try #require(try posed.resolve().first { $0.id == draw.id })
        let palette = try #require(posedDraw.jointPalette)
        #expect(palette == (try skeleton.jointPalette(in: posed, meshNode: draw.id)))
        let hipsWorld = matrix(SceneTransform(translation: SIMD3(2, 1, 0)))
        let spineWorld = hipsWorld * matrix(SceneTransform(translation: SIMD3(0, 2, 0), rotation: rotation(45, SIMD3(0, 0, 1))))
        let inverseHips = matrix(SceneTransform(translation: SIMD3(0, -1, 0)))
        let inverseSpine = matrix(SceneTransform(translation: SIMD3(0, -3, 0)))
        #expect(close(palette.matrices[1], hipsWorld * inverseHips))
        #expect(close(palette.matrices[0], spineWorld * inverseSpine))

        // A clone's skeleton names the clone's joints, not the original's.
        let clone = prepared.cloned()
        let cloneBody = try #require(clone.nodeIDs[0])
        let cloneSkeleton = try #require(clone.skeleton(forNode: cloneBody))
        #expect(cloneSkeleton.jointNodeIDs == [try #require(clone.nodeIDs[2]), try #require(clone.nodeIDs[1])])
        #expect(Set(cloneSkeleton.jointNodeIDs).isDisjoint(with: skeleton.jointNodeIDs))
        #expect(cloneSkeleton.inverseBindMatrices.map { $0.columns.3 } == skeleton.inverseBindMatrices.map { $0.columns.3 })
        #expect(clone.skeleton(forNode: body) == nil)
    }
}

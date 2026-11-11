import Foundation
import simd

/// The bones of one skin: scene graph joint nodes with their inverse bind matrices,
/// like Three.js `Skeleton` and `Bone`.
///
/// A skeleton is a value and does not own the joint nodes. It names them, remembers the
/// bind pose and builds the `JointPalette` that skinned draws read, through the same
/// `JointPalette(meshWorld:jointWorld:inverseBindMatrices:)` that
/// `PreparedGLTFScene.posing(_:)` uses. Three.js packs the same matrices into a
/// `boneTexture`; Frostfield passes the palette to the vertex stage in a buffer, so
/// there is no bone texture to create or update.
///
/// The inverse bind matrices follow the glTF convention: `inverse(jointBindWorld) ×
/// meshBindWorld`, which is the plain inverse of the joint's bind matrix when the skinned
/// mesh sits at the world origin, as the draws of an imported scene do.
public struct Skeleton: Equatable, Sendable {
    /// One joint of the skeleton, like a Three.js `Bone`.
    public struct Bone: Equatable, Sendable {
        /// The joint node's name. Names need not be unique; `Skeleton.bone(named:)` returns the first.
        public var name: String
        /// The index in `Skeleton.bones` of the nearest ancestor that is also a bone, or nil for a root bone.
        public var parentIndex: Int?
        /// The scene graph node that is this bone, whose transform animation tracks drive.
        public var jointNodeID: UUID
        /// The joint node's local transform when the skeleton was built: the authored transform of a
        /// glTF node, the current one for `calculatingInverses(in:meshNode:)`, or the bind pose that the
        /// inverse bind matrices describe for a skeleton made from matrices alone.
        public var restLocalTransform: SceneTransform
        /// Maps a mesh-space bind-pose point into the joint's local space.
        public var inverseBindMatrix: simd_float4x4

        public init(
            name: String, parentIndex: Int?, jointNodeID: UUID, restLocalTransform: SceneTransform,
            inverseBindMatrix: simd_float4x4
        ) {
            self.name = name
            self.parentIndex = parentIndex
            self.jointNodeID = jointNodeID
            self.restLocalTransform = restLocalTransform
            self.inverseBindMatrix = inverseBindMatrix
        }

        public static func == (lhs: Self, rhs: Self) -> Bool {
            lhs.name == rhs.name && lhs.parentIndex == rhs.parentIndex && lhs.jointNodeID == rhs.jointNodeID
                && lhs.restLocalTransform == rhs.restLocalTransform
                && lhs.inverseBindMatrix.columns.0 == rhs.inverseBindMatrix.columns.0
                && lhs.inverseBindMatrix.columns.1 == rhs.inverseBindMatrix.columns.1
                && lhs.inverseBindMatrix.columns.2 == rhs.inverseBindMatrix.columns.2
                && lhs.inverseBindMatrix.columns.3 == rhs.inverseBindMatrix.columns.3
        }
    }

    /// The bones in joint order, which is the order of a mesh's vertex joint indices and of `JointPalette.matrices`.
    public let bones: [Bone]

    /// Checks the bone count (one to `MeshSkin.maximumJointCount`), that joint nodes are distinct and
    /// that parent indices form a forest. Inverse bind matrices are checked when a palette or pose is
    /// built, as `JointPalette` does.
    public init(bones: [Bone]) throws {
        try Self.validate(bones)
        self.bones = bones
    }

    /// Builds a skeleton from joint nodes and their inverse bind matrices, like
    /// `new Skeleton(bones, boneInverses)`. Names default to empty, as `Bone.name` does in Three.js,
    /// and every bone is a root unless `parentIndices` says otherwise. Without `restLocalTransforms`
    /// the rest transforms are the bind pose that `bindPoseLocalTransforms()` derives.
    public init(
        jointNodeIDs: [UUID], inverseBindMatrices: [simd_float4x4], names: [String]? = nil,
        parentIndices: [Int?]? = nil, restLocalTransforms: [SceneTransform]? = nil
    ) throws {
        let count = jointNodeIDs.count
        guard inverseBindMatrices.count == count, names.map({ $0.count == count }) ?? true,
              parentIndices.map({ $0.count == count }) ?? true,
              restLocalTransforms.map({ $0.count == count }) ?? true else {
            throw Failure.countMismatch
        }
        var bones = (0..<count).map { index in
            Bone(
                name: names?[index] ?? "", parentIndex: parentIndices?[index] ?? nil, jointNodeID: jointNodeIDs[index],
                restLocalTransform: restLocalTransforms?[index] ?? SceneTransform(),
                inverseBindMatrix: inverseBindMatrices[index]
            )
        }
        try Self.validate(bones)
        if restLocalTransforms == nil {
            for (index, transform) in try Self.bindPose(of: bones).enumerated() { bones[index].restLocalTransform = transform }
        }
        self.bones = bones
    }

    /// The skeleton of an imported skin. Bones are named by their glTF node names, keep the skin's joint
    /// order and inverse bind matrices, and rest at their nodes' authored local transforms. `nodeIDs`
    /// maps glTF node indices to scene node IDs, such as `PreparedGLTFScene.nodeIDs`.
    public init(skin: GLTFScene.Skin, in scene: GLTFScene, nodeIDs: [Int: UUID]) throws {
        guard skin.inverseBindMatrices.count == skin.jointNodeIndices.count else { throw Failure.countMismatch }
        let nodes = Dictionary(scene.nodes.map { ($0.sourceIndex, $0) }, uniquingKeysWith: { first, _ in first })
        let positions = Dictionary(
            skin.jointNodeIndices.enumerated().map { ($1, $0) }, uniquingKeysWith: { first, _ in first }
        )
        let bones = try skin.jointNodeIndices.enumerated().map { position, source in
            guard let node = nodes[source], let id = nodeIDs[source] else { throw Failure.missingNode(source) }
            var parent = node.parentIndex
            var parentBone: Int?
            var steps = 0
            while let ancestor = parent, steps <= nodes.count {
                if let bone = positions[ancestor] { parentBone = bone; break }
                parent = nodes[ancestor]?.parentIndex
                steps += 1
            }
            return Bone(
                name: node.name ?? "", parentIndex: parentBone, jointNodeID: id,
                restLocalTransform: node.localTransform, inverseBindMatrix: skin.inverseBindMatrices[position]
            )
        }
        try self.init(bones: bones)
    }

    private init(validated bones: [Bone]) {
        self.bones = bones
    }

    /// The joint node IDs in joint order.
    public var jointNodeIDs: [UUID] { bones.map(\.jointNodeID) }

    /// The inverse bind matrices in joint order, like `Skeleton.boneInverses`.
    public var inverseBindMatrices: [simd_float4x4] { bones.map(\.inverseBindMatrix) }

    // MARK: Lookup

    /// The index of the first bone with this name, as `Skeleton.getBoneByName` searches, or nil.
    public func boneIndex(named name: String) -> Int? {
        bones.firstIndex { $0.name == name }
    }

    /// The first bone with this name, like `Skeleton.getBoneByName`, or nil when there is none.
    public func bone(named name: String) -> Bone? {
        boneIndex(named: name).map { bones[$0] }
    }

    /// The first bone with this name. Throws `Failure.unknownBone` when there is none.
    public func requiredBone(named name: String) throws -> Bone {
        guard let bone = bone(named: name) else { throw Failure.unknownBone(name) }
        return bone
    }

    // MARK: Palette

    /// The palette skinned draws read: `inverse(meshWorld) × jointWorld × inverseBind` for every bone,
    /// from the world transforms of the joint nodes, keyed by node ID. Throws `Failure.missingJoint` for
    /// a joint without a world transform, and `SkinningError` for a singular matrix.
    public func jointPalette(meshWorld: simd_float4x4, jointWorldTransforms: [UUID: simd_float4x4]) throws -> JointPalette {
        let jointWorld = try bones.map { bone in
            guard let world = jointWorldTransforms[bone.jointNodeID] else { throw Failure.missingJoint(bone.jointNodeID) }
            return world
        }
        return try JointPalette(meshWorld: meshWorld, jointWorld: jointWorld, inverseBindMatrices: inverseBindMatrices)
    }

    /// The palette of the graph's current pose, like `Skeleton.update()` followed by reading
    /// `boneMatrices`. `meshNode` is the skinned draw node whose world transform is the mesh's;
    /// nil uses the world origin, where imported skinned draws sit.
    public func jointPalette(in graph: SceneGraph, meshNode: UUID? = nil) throws -> JointPalette {
        let worlds = try Self.worldTransforms(of: graph)
        return try jointPalette(meshWorld: try Self.meshWorld(meshNode, in: worlds), jointWorldTransforms: worlds)
    }

    // MARK: Bind pose

    /// The bind pose each bone's inverse bind matrix describes, as local transforms in joint order, derived
    /// like `Skeleton.pose()`: a bone's bind world matrix is the inverse of its inverse bind matrix, and
    /// its local transform is relative to its parent bone's bind world matrix. A root bone's local
    /// transform is its bind world matrix. Throws `Failure.singularInverseBind` or
    /// `Failure.undecomposableBindPose` for a matrix that has no translation-rotation-scale form.
    public func bindPoseLocalTransforms() throws -> [SceneTransform] {
        try Self.bindPose(of: bones)
    }

    /// Returns the graph with every joint node set to its bind pose, like `Skeleton.pose()`, which
    /// recovers bone transforms from the inverse bind matrices. Each joint's world matrix becomes
    /// `meshWorld × inverse(inverseBind)`, where `meshWorld` is the world matrix of `meshNode` (the
    /// world origin when nil). The local transform takes the joint's actual parent into account, so
    /// joints under non-bone nodes with their own transforms are placed correctly, and the palette of
    /// the result is the identity for every bone. Other nodes keep their local transforms.
    /// Throws `Failure.missingJoint` for a joint absent from the graph and
    /// `Failure.unsupportedJoint` for a joint with a pivot or world-oriented rotation.
    public func pose(in graph: SceneGraph, meshNode: UUID? = nil) throws -> SceneGraph {
        let worlds = try Self.worldTransforms(of: graph)
        let meshWorld = try Self.meshWorld(meshNode, in: worlds)
        let indices = Dictionary(uniqueKeysWithValues: bones.enumerated().map { ($1.jointNodeID, $0) })
        let bindWorld = try bones.map { bone in
            guard let inverse = affineInverse(bone.inverseBindMatrix) else { throw Failure.singularInverseBind(bone.name) }
            return meshWorld * inverse
        }

        var transforms: [UUID: SceneTransform] = [:]
        var pending = graph.roots.reversed().map { (node: $0, parentWorld: simd_float4x4?.none) }
        while let (node, parentWorld) = pending.popLast() {
            let world: simd_float4x4
            if let index = indices[node.id] {
                guard node.pivot == nil, node.orientationMode == .inherited else { throw Failure.unsupportedJoint(node.id) }
                world = bindWorld[index]
                var local = world
                if let parentWorld {
                    guard let inverse = affineInverse(parentWorld) else { throw Failure.unsupportedJoint(node.id) }
                    local = inverse * world
                }
                guard let transform = GLTFSceneGraphExport.decompose(local) else {
                    throw Failure.undecomposableBindPose(bones[index].name)
                }
                transforms[node.id] = transform
            } else {
                world = node.resolvedWorldTransform(relativeTo: parentWorld)
            }
            for child in node.children.reversed() { pending.append((child, world)) }
        }
        if let missing = bones.first(where: { transforms[$0.jointNodeID] == nil }) { throw Failure.missingJoint(missing.jointNodeID) }
        return try graph.updatingTransforms { id, transform in
            if let bind = transforms[id] { transform = bind }
        }
    }

    /// Returns a skeleton whose inverse bind matrices are computed from the graph's current pose, like
    /// `Skeleton.calculateInverses()`: `inverse(jointWorld) × meshWorld` for each bone, and whose rest
    /// transforms are the joints' current local transforms. Names and parents are kept.
    public func calculatingInverses(in graph: SceneGraph, meshNode: UUID? = nil) throws -> Skeleton {
        let worlds = try Self.worldTransforms(of: graph)
        let meshWorld = try Self.meshWorld(meshNode, in: worlds)
        var locals: [UUID: SceneTransform] = [:]
        var pending = graph.roots
        while let node = pending.popLast() {
            locals[node.id] = node.transform
            pending.append(contentsOf: node.children)
        }
        let updated = try bones.map { bone in
            guard let world = worlds[bone.jointNodeID], let local = locals[bone.jointNodeID] else {
                throw Failure.missingJoint(bone.jointNodeID)
            }
            guard let inverse = affineInverse(world) else { throw Failure.singularInverseBind(bone.name) }
            var copy = bone
            copy.inverseBindMatrix = inverse * meshWorld
            copy.restLocalTransform = local
            return copy
        }
        return Skeleton(validated: updated)
    }

    /// The skeleton with every joint node ID mapped, such as to the IDs of a cloned scene.
    func mappingJointIDs(_ map: (UUID) -> UUID) -> Skeleton {
        Skeleton(validated: bones.map { bone in
            var copy = bone
            copy.jointNodeID = map(bone.jointNodeID)
            return copy
        })
    }

    // MARK: Helpers

    private static func validate(_ bones: [Bone]) throws {
        guard (1...MeshSkin.maximumJointCount).contains(bones.count) else { throw Failure.jointCount }
        var joints = Set<UUID>()
        for (index, bone) in bones.enumerated() {
            guard joints.insert(bone.jointNodeID).inserted else { throw Failure.duplicateJoint(bone.jointNodeID) }
            if let parent = bone.parentIndex {
                guard bones.indices.contains(parent), parent != index else { throw Failure.invalidParent(bone: index) }
            }
        }
        for index in bones.indices {
            var current = index
            var steps = 0
            while let parent = bones[current].parentIndex {
                current = parent
                steps += 1
                guard steps <= bones.count else { throw Failure.parentCycle(bone: index) }
            }
        }
    }

    private static func bindPose(of bones: [Bone]) throws -> [SceneTransform] {
        let worlds = try bones.map { bone in
            guard let inverse = affineInverse(bone.inverseBindMatrix) else { throw Failure.singularInverseBind(bone.name) }
            return inverse
        }
        return try bones.indices.map { index in
            var local = worlds[index]
            if let parent = bones[index].parentIndex {
                // The inverse of the parent's bind world matrix is the parent's inverse bind matrix itself.
                local = bones[parent].inverseBindMatrix * worlds[index]
            }
            guard let transform = GLTFSceneGraphExport.decompose(local) else {
                throw Failure.undecomposableBindPose(bones[index].name)
            }
            return transform
        }
    }

    private static func worldTransforms(of graph: SceneGraph) throws -> [UUID: simd_float4x4] {
        Dictionary(uniqueKeysWithValues: try graph.resolve().map { ($0.id, $0.worldTransform) })
    }

    private static func meshWorld(_ node: UUID?, in worlds: [UUID: simd_float4x4]) throws -> simd_float4x4 {
        guard let node else { return matrix_identity_float4x4 }
        guard let world = worlds[node] else { throw Failure.missingJoint(node) }
        return world
    }

    public enum Failure: LocalizedError, Equatable {
        case jointCount
        case countMismatch
        case duplicateJoint(UUID)
        case invalidParent(bone: Int)
        case parentCycle(bone: Int)
        case missingNode(Int)
        case missingJoint(UUID)
        case unknownBone(String)
        case singularInverseBind(String)
        case undecomposableBindPose(String)
        case unsupportedJoint(UUID)

        public var errorDescription: String? {
            switch self {
            case .jointCount: "A skeleton needs between 1 and \(MeshSkin.maximumJointCount) bones."
            case .countMismatch: "Provide one name, parent, rest transform and inverse bind matrix for every joint."
            case .duplicateJoint(let id): "Joint node \(id) is the joint of more than one bone."
            case .invalidParent(let bone): "Bone \(bone) names a parent outside the skeleton or itself."
            case .parentCycle(let bone): "The parents of bone \(bone) form a cycle."
            case .missingNode(let index): "Joint node \(index) is absent from the glTF scene or the node ID map."
            case .missingJoint(let id): "The scene graph has no node \(id) for a bone or the skinned mesh."
            case .unknownBone(let name): "The skeleton has no bone named \"\(name)\"."
            case .singularInverseBind(let name): "The inverse bind matrix of bone \"\(name)\" is not an invertible affine transform."
            case .undecomposableBindPose(let name):
                "The bind pose of bone \"\(name)\" has no translation, rotation and scale form, because it shears."
            case .unsupportedJoint(let id): "Joint node \(id) has a pivot or a world-oriented rotation, which a bind pose cannot restore."
            }
        }
    }
}

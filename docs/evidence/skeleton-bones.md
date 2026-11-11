# Skeletons, bones and property binding paths

Frostfield has a native `Skeleton` with `Skeleton.Bone` elements, and its
Three.js-style string parser, `AnimationProperty(path:nodes:defaultNode:morphTargetNames:skeletons:materials:)`,
now follows the grammar of `PropertyBinding.parseTrackName` with bones,
materials and component indices.

Three.js r187 sources:
[Skeleton](https://github.com/mrdoob/three.js/blob/r187/src/objects/Skeleton.js) ·
[Bone](https://github.com/mrdoob/three.js/blob/r187/src/objects/Bone.js) ·
[SkinnedMesh](https://github.com/mrdoob/three.js/blob/r187/src/objects/SkinnedMesh.js) ·
[PropertyBinding](https://github.com/mrdoob/three.js/blob/r187/src/animation/PropertyBinding.js) ·
[PropertyBinding unit tests](https://github.com/mrdoob/three.js/blob/r187/test/unit/src/animation/PropertyBinding.tests.js)

## Skeleton and Bone

`Skeleton` is a value type that names a skin's joint nodes and keeps their
inverse bind matrices. It does not own scene nodes. A `Bone` has a `name`, the
`parentIndex` of its nearest ancestor bone, the `jointNodeID` of the scene node
that is the bone, a `restLocalTransform` and an `inverseBindMatrix`.

| Three.js | Frostfield |
| --- | --- |
| `new Skeleton(bones, boneInverses)` | `Skeleton(jointNodeIDs:inverseBindMatrices:names:parentIndices:restLocalTransforms:)`, `Skeleton(bones:)` |
| the skeleton of a loaded glTF skin | `Skeleton(skin:in:nodeIDs:)`, `PreparedGLTFScene.skeletons`, `PreparedGLTFScene.skeleton(forNode:)` |
| `Skeleton.getBoneByName(name)` | `bone(named:)` and `boneIndex(named:)` return the first bone with that name or nil; `requiredBone(named:)` throws `Failure.unknownBone` |
| `Skeleton.pose()` | `pose(in:meshNode:)` returns the graph with every joint node at its bind pose; `bindPoseLocalTransforms()` derives the same local transforms without a graph |
| `Skeleton.calculateInverses()` | `calculatingInverses(in:meshNode:)` returns a skeleton with inverse bind matrices from the graph's current pose |
| `Skeleton.update()` and `boneMatrices` | `jointPalette(in:meshNode:)` and `jointPalette(meshWorld:jointWorldTransforms:)` return the `JointPalette` that skinned draws read |
| `Skeleton.boneInverses`, `bones` | `inverseBindMatrices`, `jointNodeIDs`, `bones` |
| `SkinnedMesh.normalizeSkinWeights()` | `MeshSkin(jointCount:influences:)` normalizes weights when it is created (existing) |

The palette is `inverse(meshWorld) × jointWorld × inverseBind` for every bone.
`Skeleton` builds it with the same `JointPalette(meshWorld:jointWorld:inverseBindMatrices:)`
that `PreparedGLTFScene.posing(_:)` calls, and `posing` now takes its matrices
from the prepared scene's skeletons, so the two cannot drift apart.

`pose(in:meshNode:)` sets each joint's world matrix to
`meshWorld × inverse(inverseBind)`. Its local transform comes from the joint's
actual parent in the graph, so an armature node with its own rotation and scale
is handled, and the palette of the result is the identity for every bone.
Three.js treats a root bone's bind world matrix as its local matrix. Other
nodes keep their transforms.

### Departures from Three.js

- **No bone texture.** `boneTexture`, `previousBoneTexture`, `computeBoneTexture()`
  and `dispose()` have no native equivalent to build. Frostfield passes the
  palette to the vertex stage in a buffer (`MeshRenderer`, `ComputeSkinning`),
  so the native equivalent of `boneTexture` is the `JointPalette`.
- **Value type.** A `Skeleton` references joint nodes by ID, `Bone` is not a
  node subclass, and there is no `clone()` beyond copying the value.
  `PreparedGLTFScene.cloned()` remaps a skeleton's joint IDs. `SceneArchive`
  does not store skeletons, and there is no `toJSON` or `fromJSON`.
- **Bind mode.** `SkinnedMesh.bindMode`, `bindMatrix` and `bind(_:_:)` are not
  modeled. Palettes use the skinned draw node's world transform, which is the
  attached bind mode with the mesh at its bind pose.
- **Inverse bind convention.** Matrices follow glTF: `inverse(jointBindWorld) ×
  meshBindWorld`. With the mesh at the world origin this is Three.js's
  `boneInverses`.
- **`restLocalTransform` and `pose()` differ on purpose.** A glTF skeleton
  records each node's authored local transform. `pose(in:)` re-derives the
  bind pose from the inverse bind matrices, as `Skeleton.pose()` does. They agree
  when the file's matrices match its node transforms.
- **Limits.** One to 256 bones, as `MeshSkin`. `pose(in:)` throws for a joint
  with a pivot or world-oriented rotation, and for a bind pose that shears.
  Inverse bind matrices are checked when a palette or pose is built.
- **Names.** Bone names need not be unique, and lookup returns the first match,
  as r187 does. Names match exactly.

## Binding paths

The grammar is the expression of r187:
`nodeName.objectName[objectIndex].propertyName[propertyIndex]`, with
`directory/` and `directory:` prefixes parsed and ignored.
`AnimationProperty.parseTrackName(_:)` returns the parts as
`AnimationProperty.ParsedTrackName`, and
`AnimationProperty.sanitizeNodeName(_:)` is `PropertyBinding.sanitizeNodeName`.

| Path | Resolves to |
| --- | --- |
| `Arm.position`, `.quaternion`, `Face.morphTargetInfluences[smile]` | node properties, as before |
| `Hero.position[x]`, `Hero.scale[2]`, `Hero.materialParameters[w]`, `Lamp.color[g]` | `.node(id, .component(base, index))`: one number of a vector or color |
| `Body.bones[Hand].position`, `.bones[2].scale`, `Body.bones[Arm].position[y]` | the joint node of the first bone with that name, or the bone at that index, in the skeleton that `skeletons` keys by `Body` |
| `Body.materials[Cloth].roughness`, `Body.material.opacity`, `Body.materials[0].color[g]` | `.material(liveFactors, factor)` of the named or indexed slot in `materials[Body]` |
| `Body.map.offset`, `.map.repeat`, `.map.rotation` | the base color texture transform of the node's single material |

`.component(base, index)` exists as a case of `AnimationProperty.Node` and
`AnimationProperty.Material`. A component track keys numbers and is applied by
`AnimationMixer.apply(to:)` and `applyLiveProperties()` on top of the
whole-value tracks of its property, like single morph weights over `.morphWeights`.
Components 0 to 2 of `.translation`, `.scale` and `.lightColor`, 0 to 3 of
`.materialParameters` and `.baseColorFactor`, 0 to 2 of the RGB colors and 0 to 1
of texture offsets and scales are valid; `AnimationTrack` rejects the rest with
`Failure.invalidComponent`. `opacity` is `.component(.baseColorFactor, 3)`.
Component names are `x y z w`, or `r g b` for colors, or digits.

Node names resolve in the order of `PropertyBinding.findNode`: empty, `.` or the
default node's name, then a bone of the default node's skeleton, then `nodes`.
Within `nodes` an exact name wins, then a node ID in UUID text, then a unique
sanitized name (`Left_Hand` finds `Left Hand`; two nodes with the same sanitized
name throw `PathError.ambiguousNode`).

A path that parsed before keeps its exact old meaning: when no `skeletons` are
given, the previous parser runs first, so a node named `scene:foo` or `a/b` still
resolves. `AnimationBindingTests` is unchanged.

### Property names for materials

`opacity`, `color`, `metalness`, `roughness`, `emissive`, `emissiveIntensity`,
`alphaTest`, `aoMapIntensity`, `clearcoat`, `clearcoatRoughness`, `transmission`,
`specularIntensity`, `specularColor`, `sheenColor`, `sheenRoughness`, `iridescence`,
`anisotropy`, `anisotropyRotation`. The material's live factors come from
`PhysicallyBasedMaterial.withLiveFactors()`; a factor the material lacks throws
`LiveFactors.Failure.missingFactor` when it is applied.

### Typed errors

Every unsupported path throws a `PathError` and nothing is skipped:
`malformed`, `unknownNode`, `ambiguousNode`, `unknownProperty`, `unknownMorphTarget`,
`unsupportedObject`, `missingIndex`, `unknownBone`, `missingSkeleton`,
`unknownMaterial`, `missingMaterial`, `unsupportedComponent` and
`componentOutOfRange`.

### Departures from Three.js

- **No `uuid.skeleton` or other object properties.** Only `bones`, `material`,
  `materials` and `map` are objects. Others, such as `Body.skeleton[Hand].position`
  or `Body.geometry[0].position`, throw `PathError.unsupportedObject`.
- **Typed properties only.** Three.js binds any property by name. Its second unit
  test vector, `.material[opacity]`, reads a material member by a string key; here
  it throws `unknownProperty("material")`. Material properties without a typed
  factor (`wireframe`, `side`, `normalScale` as a vector, textures other than the base
  color transform) throw `unknownProperty`.
- **Quaternions take no components.** `quaternion[x]` throws, because a lone
  component would leave a non-unit rotation. Animate `rotation` as a whole.
- **Numeric indices address components.** r187 assigns `resolvedProperty[propertyIndex]`
  directly, so `scale[x]` works on a `Vector3` but `scale[2]` sets an own property
  named `"2"` and no component. Frostfield reads digits as component indices.
- **Material and bone names.** r187 resolves names to indices only for `bones`.
  Frostfield also matches `materials[name]` before it tries an index.
- **`material` needs one slot.** Without an index it requires exactly one
  slot in `materials`, because Three.js has no property on a material array.
  `materials` without an index throws `missingIndex`.
- **Which skeletons and materials a path sees.** A binding object holds no root
  node, so the caller passes `nodes`, `skeletons` and `materials`.
  Uniform properties have no components.
- **UUIDs.** A node ID in UUID text resolves only for IDs in `nodes` or the default node.
- **Regular expression.** The grammar uses r187's expression through
  `NSRegularExpression` with `\z` for the end of input. ICU's `.` also excludes U+000B,
  U+000C and U+0085, which JavaScript's `.` matches, so a bracketed index containing one of
  them parses in r187 and fails here. r187's own test vectors contain none of them.
  `.bones[name]` also accepts a sanitized bone name, like `Name.position` does.

## Verification

Both runs set `MTL_DEBUG_LAYER=1` (the simulator run also set `SIMCTL_CHILD_MTL_DEBUG_LAYER=1`),
but the variable did not reach the test process: a test in the whole-package Mac run printed
`MTL_DEBUG_LAYER=unset`. The only evidence of Metal API Validation is the banner `xcodebuild` prints at
the top of every log. Xcode MCP could not open
the package (`Files of type 'Swift Source' cannot be opened outside of a workspace`),
so the runs used `xcodebuild` from Xcode 27.2.

New tests: `SkeletonTests` (9) and `AnimationPropertyPathTests` (17). Review found that a component track of a stopped action reset the animated value of its whole-factor track in `applyLiveProperties`. A guard now skips it, and a test covers it. With the guard removed on purpose, that test failed at three expectations.

- `AnimationPropertyPathTests` uses all 18 `parseTrackName` vectors of the r187
  unit tests and all 5 `sanitizeNodeName` vectors, plus a tab and a no-break
  space. The r187 file has no `findNode` vectors, so node lookup is tested from
  the r187 source. Its `Instancing` test builds a JavaScript `PropertyBinding` from
  a mesh and has no native counterpart. Its `setValue` test runs as
  `.material.opacity` (alpha 0 becomes 1, other factors unchanged); its
  `.material[opacity]` vector is the refused form above.
- Binding tests assert the exact joint node ID, material slot and component each
  path resolves to, with duplicate and missing bone names, and apply bone, material and
  component tracks to a graph and to live factors to check that only the targeted
  node, slot and component change.
- `SkeletonTests` compares the palette with an independent CPU computation built from
  separate T, R and S matrices with a transformed mesh node and armature, checks that
  `pose(in:)` returns every bone to the bind pose (identity palette and the original
  local transforms) and leaves other nodes alone, checks first-match lookup with
  duplicate, missing and case-different names, validates counts, duplicates, parents
  and cycles, builds a skeleton from a glTF skin, and checks that a prepared scene's
  posed palette equals `Skeleton.jointPalette(in:)`, an independent computation and
  survives `cloned()`.
- As a check of the tests themselves, eight deliberate faults were injected at once
  (wrong scale component, wrong `materialParameters` mapping, last-match bone lookup,
  first bone for every bone path, first slot for every material name, a `pose` that
  ignores the mesh world, a reversed inverse bind order in the palette, and a wrong
  component in live material factors). The run of 26 tests in 3 suites failed with 46 issues
  in 14 tests, and every fault was reported by at least one of them. The wrong scale component
  was reported only by the archive test in that combined run, because the dedicated component
  test stopped earlier on the `materialParameters` fault. The sources were restored afterwards.

| Destination | Suites | Result |
| --- | --- | --- |
| macOS | `SkeletonTests`, `AnimationPropertyPathTests`, `AnimationBindingTests`, `AnimationMixerTests`, `AnimationTrackTests`, `AnimationObjectGroupTests`, `AnimationRetargetTests`, `PreparedGLTFSceneTests`, `GLTFSkinTests`, `MeshSkinTests`, `ComputeSkinningTests`, `SceneAnimationTests`, `SceneArchiveAnimationTests`, `GLTFAnimationTests`, `KHRAnimationPointerTests`, `ProceduralAnimationTests` | `Test run with 101 tests in 16 suites passed`, `** TEST SUCCEEDED **` |
| iPad Pro (M5) simulator | the same suites | `Test run with 101 tests in 16 suites passed`, `** TEST SUCCEEDED **` |
| macOS, whole `Frostfield-Package` scheme | every suite | `Test run with 2209 tests in 428 suites passed` and `Test run with 6 tests in 2 suites passed`, `** TEST SUCCEEDED **` |

Logs: `animation-gaps-mac-run3.log`, `animation-gaps-ipad-run1.log`,
`animation-gaps-mac-full.log` and `animation-gaps-mac-mutation.log` under
`Frostfield-lanes/verification`. The only change after the final runs is the wording
of one doc comment in `AnimationPropertyPath.swift`.

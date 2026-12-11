# Frostfield examples

Open [FrostfieldLab.xcodeproj](FrostfieldLab/FrostfieldLab.xcodeproj) in Xcode 27
with the Metal Toolchain installed. Use the `FrostfieldLab` scheme and a native
destination running OS 27 or later.

| Destination | Window host |
| --- | --- |
| **My Mac** | SwiftUI window with an AppKit `MTKView` |
| iPhone or iPad | UIKit `MTKView` |
| Apple Vision Pro or its simulator | SwiftUI window with a UIKit `MTKView` |

For a local Mac build signed ad hoc, run this from the repository root.

```sh
frostfield_build_dir="$(mktemp -d)"
xcodebuild -project Examples/FrostfieldLab/FrostfieldLab.xcodeproj \
  -scheme FrostfieldLab -configuration Debug \
  -destination 'platform=macOS,arch=arm64' \
  -derivedDataPath "$frostfield_build_dir" \
  CODE_SIGN_STYLE=Manual CODE_SIGN_IDENTITY=- build &&
open "$frostfield_build_dir/Build/Products/Debug/FrostfieldLab.app"
```

For an iPhone, iPad, or Apple Vision Pro, select a local development team in
Signing & Capabilities.

All three hosts link the local Frostfield package and render the same triangle.
On visionOS the lab presents the triangle in a standard window. To exercise
startup failures, add either launch argument to the scheme's Run action.

- `--simulate-no-metal` shows the unavailable device state.
- `--simulate-bad-shader` requests a missing vertex function and shows the shader error.

The triangle draws on demand by default. Use `--continuous` to exercise the draw
loop while a window is active. Add `--trace-render-schedule` to log each window's
drawable size, activity changes, and submission count to standard error.

Add these arguments in the scheme's Run settings or pass them after `open -n … --args`.

| Argument | Fixture |
| --- | --- |
| `--mesh` | Indexed cube under a perspective camera |
| `--custom-material --continuous` | Rotating cube with a caller MSL fragment and changing color |
| `--lit --particles --grade --continuous` | Lambert lighting, a seeded GPU fountain, and a warm color pass |
| `--grade-bypass` | Offscreen render with the color grade set to zero |
| `--swiftui-mesh` | Reusable SwiftUI host with a native Rotate Cube button |
| `--scene-graph` | Three nested cubes. Click or tap a cube to highlight it, or select the background to clear. |
| `--asset-scene` | Textured OBJ octahedra with looping scene keyframes |
| `--gltf-scene` | Textured GLB tetrahedra with looping scene keyframes |
| `--pbr-scene` | Textured metallic-roughness shading with a directional light |
| `--shadow-scene` | Three cubes casting directional shadows onto a plane |

For your own app, import `Frostfield` to prepare a `MeshRenderer`, then update
its `MeshScene` as the camera, transform, or material parameters change.
Import `FrostfieldSwiftUI` to present it with
`FrostfieldSceneView(renderer:scene:)`. [SwiftUI example source](FrostfieldLab/FrostfieldLab/LabSwiftUIScene.swift)

For multiple meshes, group `SceneNode` values under a `SceneGraph`. Pass the
same prepared `MeshRenderer` to each node that shares geometry and material.
Use `graph.encode(pass:commandBuffer:)` for drawing and
`graph.pick(at:aspectRatio:)` for selection. [Scene graph fixture](FrostfieldLab/FrostfieldLab/LabGraphFixture.swift)

Use `OBJMeshLoader` or `GLTFMeshLoader` to load geometry before preparing a
renderer. Load an image with `TextureLoader(device:)` and pass the texture to
`MeshMaterial.textured` or `PhysicallyBasedMaterial`. Apply a `SceneAnimation`
to the base graph at the current playback time before encoding the result.

The app and package share a Swift package access identifier so the fixture can
call the renderer without making it a public API. Use a normal checkout directory
name such as `Frostfield`, without a trailing `.git`. See the
[triangle evidence](../docs/evidence/triangle-fixture.md) for checked destinations.

See the [lifecycle results](../docs/evidence/render-lifecycle.md) and
[remaining tasks](../tasks/todo.md).

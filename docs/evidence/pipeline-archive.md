# Pipeline precompilation

`MeshRenderer.prepare` compiles one renderer on a background queue and returns
it when the pipelines exist. Pass `binaryArchive` to record those render
pipelines in a Metal binary archive. A later `prepare` with the loaded archive
sets `binaryArchives` on the pipeline descriptor and adds any functions that
are not already stored.

```swift
let archive = try ShaderPipelineArchive.make(on: device)
let renderer = try await MeshRenderer.prepare(
    device: device, colorPixelFormat: .rgba16Float, geometry: geometry, binaryArchive: archive
)
let url = FileManager.default.temporaryDirectory.appendingPathComponent("pipelines.metallib")
try ShaderPipelineArchive.serialize(archive, to: url)
let loaded = try ShaderPipelineArchive.load(on: device, from: url)
```

The synchronous `MeshRenderer` initializer is unchanged when no archive is
passed. Identical generated graph sources still share the library cache.
r187's `initTextureAsync` is a deprecated wrapper around `initTexture`;
Frostfield textures are resident when `TextureLoader` or `TextureTransfer`
uploads them.

The iOS Simulator device has no GPU architecture. Metal raises an internal
assertion from `makeBinaryArchive` there, so `ShaderPipelineArchive.make` and
`load` throw `unsupported` before that call. `prepare` without an archive
still compiles.

`ShaderPipelineArchiveTests` passed with Metal API Validation through
`xcodebuild`. The Xcode bridge was not used. On macOS the test writes an empty
archive when Metal allows it, prepares an unlit plane into a second archive,
and checks that the recorded file is larger before loading it for a second
prepare. macOS: `Test run with 1 test in 1 suite passed after 0.038 seconds`.
iPad Pro (M5) simulator: `Test run with 1 test in 1 suite passed after 0.015
seconds`. The simulator run takes the `unsupported` branch and still prepares
a renderer with no archive.

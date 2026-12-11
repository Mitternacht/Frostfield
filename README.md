# Frostfield

An Apple-native creative graphics framework for macOS, iOS, iPadOS, and visionOS,
built with Swift and Metal.

Frostfield takes Three.js as a reference for the kinds of scenes and effects authors
can build. The rendering core is shared across platforms and independent of the
frameworks that present it.

## Status

**Programmable scene preview.** The `Frostfield` product composes indexed
meshes, perspective cameras, keyframe animation, and camera-based picking in
a scene graph. It loads images, OBJ meshes, and glTF 2.0 triangle primitives.
Render with textured, Lambert, or metallic-roughness materials, one directional
shadow map, or your own Metal fragment shaders. The package also includes a
bounded particle emitter, a color grade pass, and completion-aware offscreen
textures. The optional `FrostfieldSwiftUI` product hosts a prepared mesh in a
native Metal view.
[Run FrostfieldLab](Examples/README.md) · [Verification](docs/evidence/programmable-scene.md)

## Direction

The preview uses conventional Metal. glTF material and animation import,
skinning, and windowed stereo are outside the current preview scope. Release
qualification tracks physical devices and sustained performance separately.
[Metal backend](docs/decisions/metal-backend.md) · [Satin comparison](docs/decisions/renderer-foundation.md)

## Start here

- [Implementation handoff](HANDOFF.md)
- [Implementation plan](tasks/plan.md)
- [Ordered tasks and acceptance criteria](tasks/todo.md)
- [Architecture](docs/architecture.md)
- [Language strategy](docs/language-strategy.md)
- [Validation and performance protocol](docs/validation.md)
- [Contributing](CONTRIBUTING.md)

## Development baseline

| Area | Initial choice |
| --- | --- |
| Language | Swift 6 mode; Swift tools version 6.2 |
| Deployment targets | macOS, iOS, iPadOS, and visionOS 27.0 or later |
| Development toolchain | Xcode 27 with the macOS, iOS, and visionOS 27 SDKs |
| Local agent workflow | Xcode 27 skills and the native Xcode MCP server |
| CI checks | macOS tests and Debug and Release builds, plus iOS and visionOS Simulator Release builds |
| Dependencies | None |

Use the native macOS lab for local rendering work. The release gates track
physical device coverage and resource budgets. [Implementation handoff](HANDOFF.md)

Each backend will check Metal capabilities at runtime independently of the OS
deployment target.

## Companion project

[GlassWeave](https://github.com/Mitternacht/GlassWeave) is the independent companion
framework for native and custom glass surfaces. Neither package currently depends on
the other. Shared low-level Metal utilities will be extracted only after both
implementations establish a concrete need; glass must not require a scene engine.

## License

[MIT](LICENSE).

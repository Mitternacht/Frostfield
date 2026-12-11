# Changelog

## Unreleased

### Added

- Initial Frostfield architecture and development plan.
- Ordered implementation tasks, acceptance criteria, and validation protocol.
- Claude implementation handoff and contribution guidance.
- A Swift package foundation with iOS, macOS, and visionOS 27.0 deployment
  targets and a CI build workflow. [Build evidence](docs/evidence/build-baseline.md)
- FrostfieldLab, a native example on macOS, iOS, and visionOS that renders the
  package's bundled Metal triangle and displays device or shader setup errors.
- Per-window drawable sizing and pause and resume behavior. The lab draws on
  demand by default and keeps one submitted frame in flight per window.
- An indexed cube, perspective camera, transforms, and unlit, Lambert, and
  caller-supplied Metal materials.
- A bounded GPU particle fountain, a warm color grade, and leased offscreen
  textures with producer and consumer completion tracking.
- The optional `FrostfieldSwiftUI` product and a lab fixture with a native
  rotate button.
- Nested scene nodes, shared-depth rendering, and camera picking with a
  selectable three-cube lab fixture.
- Image textures, OBJ and glTF triangle geometry, and scene transform
  keyframes with textured and animated lab fixtures.
- Directional shadow mapping and textured metallic-roughness materials.

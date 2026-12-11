# Frostfield implementation handoff

The shared Swift and Metal package powers programmable meshes and the optional
effects in FrostfieldLab. The lab builds for native macOS, iOS/iPadOS, and
windowed visionOS. [Scene and effects evidence](docs/evidence/programmable-scene.md)

## Read in order

1. [AGENTS.md](AGENTS.md) — repository and Apple-tool requirements.
2. [Product and delivery plan](tasks/plan.md).
3. [Architecture and ownership](docs/architecture.md).
4. [Backend experiments](docs/research-spikes.md).
5. [Verification and performance protocol](docs/validation.md).
6. [Ordered implementation tasks](tasks/todo.md) — the only completion checklist.

Before adding GPU code, read the [language strategy](docs/language-strategy.md) for
Swift CPU code, MSL shaders, CPU/GPU data layout, and the criteria for adding C/C++
or Rust.

## Product intent

Build a Swift and Metal graphics framework with the creative breadth of Three.js.
Authors should be able to compose scene graphs, geometry, cameras, materials, and
effects, then extend them with their own shaders. Keep the graphics API independent
of AppKit, UIKit, and SwiftUI. Native hosts supply drawables and lifecycle signals.

The companion [GlassWeave](https://github.com/Mitternacht/GlassWeave) repository
owns glass surfaces and interaction. Its integration proof is the first priority
for the combined effort. Neither repository initially depends on the other.
Frostfield work can run independently when a separate implementer is available.

## Start here

Continue qualification from the task list. The native Mac lifecycle and the
programmable scene have local evidence. Run the Mac lab for development and
record simulator and physical-device evidence separately. The conventional
Metal renderer is the current path after the bounded backend probes.
[Lifecycle results](docs/evidence/render-lifecycle.md)

The first checkpoint is a render host that behaves correctly through resize,
inactivity, and teardown. Use that fixture for the backend comparisons. The
developer preview then adds a composed mesh scene and custom shader.

The limited standalone v0.1 candidate is the programmable core through FF-08
plus Checkpoint C's clean-consumer and physical-device qualification. Later
effects and GlassWeave interoperability do not block that independent release.

## Decisions and latitude

| Fixed direction | Implementation freedom requiring evidence |
| --- | --- |
| Independent public repository; MIT license | Internal file names and target decomposition |
| Swift-first API, Metal rendering, native presentation | Metal 4 adoption and compatibility policy |
| Native AppKit and UIKit Metal hosts, with SwiftUI windows on macOS and visionOS | Custom renderer versus a bounded Satin-backed approach |
| macOS, iOS, iPadOS, and visionOS 27.0 or later | Which configurations qualify for release and which quality tiers ship |
| No GlassWeave scene dependency; no premature shared core | Extraction of a small Metal product after two real consumers exist |

Use Xcode 27 with the macOS, iOS, and visionOS 27 SDKs. The visionOS lab uses a
single raster view in a window. Treat stereo and immersive Compositor Services
as later presentation work.

## Working contract

For Apple work, load the matching installed Xcode 27 skill and use the native
Xcode MCP server for documentation, project edits, builds, runs, diagnostics,
tests, and previews. Verify a working bridge before relying on build results.
Do not replace that workflow silently with terminal builds. A missing package
creation operation can be handled as a documented bootstrap limitation; regular
project editing and verification still use native Xcode tools.

Use short, reviewable slices. Test observable behavior, resource lifetimes, and
failure paths. Add focused CI test jobs with the first testable behavior. Keep
API examples tied to code that actually compiles. Do not add release tags or
performance claims before their acceptance gates pass.

At each checkpoint record the commit, Xcode/SDK versions, destination, build and
test results, visual evidence, and any missing physical-device evidence. Keep
failed checks visible. A simulator cannot satisfy a physical-device performance
gate. Update the task list only after its stated verification passes.

## Suggested implementation kickoff

> Read AGENTS.md and HANDOFF.md, then the linked plan, architecture, experiments,
> validation protocol, and task list. Implement Frostfield in dependency order,
> starting with the first open acceptance item in the task list. Use the required
> Apple skills and native Xcode MCP tools. Keep interfaces experimental until
> working fixtures establish them. Record evidence and update the task list as
> each slice passes. Preserve GlassWeave's independence and avoid expanding the
> first milestone into a complete engine.

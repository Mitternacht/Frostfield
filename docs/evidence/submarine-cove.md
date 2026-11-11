# Submarine Cove

![Split-level view: a submarine under the waterline, a lighthouse with a rotating beam on a rocky point at dusk](scene/submarine-cove-t6.jpg)

A short animated showcase for FrostfieldLab. One camera sits at the waterline, so the lower half of the
frame is underwater and the upper half is the shore. A submarine patrols a slow ellipse in front of a
rocky point with a lighthouse. Kelp sways, waves move, the propeller spins and the lighthouse beam
sweeps round. It runs live in the Lab and renders to frame sequences from the command line.

[Scene fixture](../../Examples/FrostfieldLab/FrostfieldLab/LabSubmarineCove.swift) ·
[Generated geometry](../../Examples/FrostfieldLab/FrostfieldLab/LabCoveGeometry.swift) ·
[Frames to MP4](../../Examples/FrostfieldLab/Scripts/frames-to-mp4.swift) ·
[Asset licenses](../../LICENSES/PolyHaven-CC0.md)

| | |
| --- | --- |
| ![Submarine mid-frame](scene/submarine-cove-t3.jpg) | ![Submarine nearing the right edge](scene/submarine-cove-t11.jpg) |

The Lab window with its inspector (Paused, time scrub, camera sweep, exposure, water murk, bloom,
lighthouse beam):

![FrostfieldLab window running the scene](scene/submarine-cove-lab-window.jpg)

## Run it

Build FrostfieldLab as described in [Examples/README.md](../../Examples/README.md), then pass `--submarine-cove`.

```sh
FrostfieldLab.app/Contents/MacOS/FrostfieldLab --submarine-cove
```

Drag to orbit, scroll to zoom, and use **Paused** to stop the clock. While paused, the **Time** slider
scrubs the animation. The submarine's path repeats every 70 seconds; waves and kelp do not repeat.

```sh
# One still at 6 seconds
FrostfieldLab --capture-submarine-cove still.png 2560 1440 --set cove.time=6
# 16 seconds at 30 fps as numbered PNGs, plus timings.json
FrostfieldLab --capture-submarine-cove-frames frames 1920 1080 30 16 0
# PNGs to H.264 MP4
swiftc -O Examples/FrostfieldLab/Scripts/frames-to-mp4.swift -o frames-to-mp4
./frames-to-mp4 frames submarine-cove.mp4 30
# Frame-time benchmark
FrostfieldLab --benchmark-submarine-cove bench.json 300 1920 1080
```

## How a frame is built

One command buffer, in this order:

1. Cascaded sun shadows: three cascades, 2048², PCF.
2. A half-resolution `PlanarReflection` of the sky and shore for the water.
3. Sky from a CC0 HDRI (`EnvironmentBackground`), then terrain, rocks, lighthouse, submarine and kelp as
   PBR with image-based light from the same HDRI, into RGBA16Float color and depth.
4. A custom `PostProcessGraph` that rebuilds each pixel's world position from stored depth. Where that
   position is below Y = 0 it applies underwater color: per-channel Beer–Lambert absorption (red fades
   about five times faster than green), a depth falloff on light, and a blue-green veil of scattered light.
   Above water it applies light distance haze.
5. The water surface, drawn over the absorbed image and depth-tested against the opaque scene.
6. `MipmapBloom`, then `HDRDisplay` tone mapping (the neutral curve) with antialiasing and
   dithering when the output is 8-bit.

Doing the absorption before the water draw keeps the sky reflection on the water from being tinted as if
it were underwater.

## What is real

- Sky and image-based lighting come from a real photographic HDRI. Sand, rock, grass, plaster and metal
  use real scanned PBR maps (base color, normal, roughness), all CC0 from Poly Haven.
- The sun is a real directional light with cascaded shadow maps. The sun sits in front of the camera, so cast
  shadows fall away from the viewer and are mostly hidden in these shots.
- Waves are real geometry: four traveling sine waves displace a water grid in the vertex stage, and four
  finer ripples add shading detail. Reflection is a real planar capture of the scene and sky, mixed with a
  Fresnel term. The sun glints come from the same normals.
- The submarine, propeller, beam, kelp and water all move. The submarine follows an elliptical path, with
  yaw following the path and a small bob, pitch and roll. The propeller turns at 11 rad/s and the beam at one
  turn every 11 seconds. Kelp sways in a material graph (`positionOffset`) driven by the material clock.
- The submarine has a real point light on its tower that lights the hull. Two real spot lights ride on the
  lighthouse beam.

## What is faked or approximate

- **Underwater is a post effect, not a water volume.** Absorption and veil use a flat water level at Y = 0
  and the depth buffer. There is no refraction: the camera looks straight through the surface, so the
  underwater half is not bent by Snell's law. Light scattering is a single veil color, not a transport
  simulation.
- **The waterline is a dome-port look.** A real split-level photo puts the lens at the waterline behind a
  dome. Here the water surface fades its reflection out below about 6° under the horizon so the underwater
  half stays clear. That angle fade is an art choice, not physics.
- **No caustics.** Nothing projects light patterns onto the seabed or the hull. The raster path has no
  caustic support and I did not add a light-cookie stand-in.
- **The lighthouse beam is an alpha-blended cone mesh** with a view-dependent density, not a volume.
  There are no volumetric god rays. The spot lights exist, but their light on the shore is too faint to see
  in the frames.
- **The sun in the sky is from the HDRI at about 2° elevation.** The directional sun is set a little higher
  (about 6°) so shadows stay readable. They do not match exactly.
- **The models are built in code from primitives and profiles**, not authored in a modeling tool. Hull,
  lighthouse and propeller are lathes, rounded boxes, cylinders and stretched spheres. Terrain is a noise
  heightfield. The kelp is flat ribbons. They are plain next to a hand-modeled asset. Blender was not used.
- **Kelp sway is vertex displacement, not skinning or morph animation.**
- **No bubbles, fish, foam or particles. No depth of field.** Bloom is on, with a threshold of 1.6.
- **No path-traced stills.** The raster-only underwater pass and displaced water graph do not carry over to
  the path tracer, and a path-traced version would need its own scene setup with a closed-mesh fog volume.
  I did not build it, so the stills here are raster renders at 2560 × 1440.

### Rejected approaches

- **A water volume modeled as a closed slab with transmission, seen from the side.** The raster path has no
  order-independent transparency and no clipping planes, so a camera inside or beside the slab would sort
  and clip wrongly. I did not build it.
- **Two views composed with `ArrayCamera`.** It would double the scene cost and leave a hard seam at the
  waterline that has to be hidden by hand. I did not build it. The single-camera depth pass keeps one
  continuous image.

## Measured

Apple M4 Max, macOS 27.2, Release build, offscreen, one frame in flight, 300 frames after 30 warm-up frames.
GPU time comes from command-buffer timestamps. CPU time is the time to encode.

| Size | GPU p50 | GPU p95 | GPU max | CPU encode p50 | Allocated |
| --- | --- | --- | --- | --- | --- |
| 1920 × 1080 | 2.93 ms | 3.83 ms | 4.26 ms | 0.66 ms | 317 MB |
| 2560 × 1440 | 3.87 ms | 4.90 ms | 5.31 ms | 0.67 ms | 380 MB |
| 3840 × 2160 | 7.35 ms | 7.73 ms | 8.31 ms | 0.70 ms | 560 MB |

The 16-second 1080p clip (480 frames) rendered with GPU p50 2.74 ms and p95 2.95 ms per frame. First
frame 11 ms, which includes pipeline setup. These figures exclude presentation and PNG writing. I did not
measure the live window's display frame rate.

The clip and the 480-frame run used `MTL_DEBUG_LAYER=1` (Metal API validation) and printed no validation
messages. The build used Xcode 27.2 command-line `xcodebuild` with a Release configuration, from a copy
of the repository in a folder named `Frostfield`. The Xcode MCP bridge was not used.

## Open items

- A submarine and lighthouse modeled in a DCC tool would look better than the code-built ones.
- Caustics through a spot light cookie, bubbles, and a mild depth of field.
- Real refraction at the waterline, and path-traced reference stills.
- No automated tests. The scene lives in the Lab app, which has no test target, and it adds no new package
  API to test.

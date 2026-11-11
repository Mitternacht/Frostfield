import Foundation
import Frostfield
import Metal
import QuartzCore
import simd

/// Submarine Cove: a split-level view of a submarine cruising near a rocky shore with a
/// lighthouse at dusk. Everything is generated in code except the CC0 Poly Haven sky and surface
/// photos listed in `LICENSES/PolyHaven-CC0.md`.
///
/// Frame structure (one command buffer):
/// 1. cascaded sun shadows, 2. a half-resolution planar capture of the sky and shore for the water,
/// 3. sky, terrain, lighthouse, submarine and kelp into HDR color and depth,
/// 4. a depth-based underwater absorption and air haze pass (`PostProcessGraph`),
/// 5. the water surface drawn over the absorbed image, 6. bloom, tone mapping and dithering.
@MainActor
final class LabSubmarineCove: LabSceneFixture {
    /// The HDRI's sun sits at azimuth 37.8 degrees; the environment is turned so it lands front-left of the camera.
    static let environmentYaw: Float = 2.815
    static let skyIntensity: Float = 0.62
    static let sunDirection = simd_normalize(SIMD3<Float>(-0.55, 0.11, -0.83))
    static let sunIntensity: Float = 2.6
    static let waterPlane = (normal: SIMD3<Float>(0, 1, 0), height: Float(0))
    static let lighthousePosition = SIMD3<Float>(8.5, 0, -23)
    static let lighthouseScale: Float = 0.8
    static let cycleSeconds: Float = 70

    private let device: any MTLDevice
    private let queue: any MTLCommandQueue
    private let controls: LabSceneControls
    private let destinationFormat: MTLPixelFormat
    private let camera: PerspectiveCamera
    private let lighting: EnvironmentLighting
    private let background: EnvironmentBackground
    private let shadow: DirectionalShadowMap
    private let underwaterChain: PostProcessChain
    private let finishChain: PostProcessChain
    private let bloom: MipmapBloom
    private let reflection: PlanarReflection

    // Scene content
    private var staticNodes: [SceneNode] = []
    private let lighthouse: LabCoveGeometry.Lighthouse
    private let lighthouseParts: [SceneNode]
    private let beamRenderer: MeshRenderer
    private let submarine: LabCoveGeometry.Submarine
    private let submarineParts: [SceneNode]
    private let propellerRenderer: MeshRenderer
    private var waterNode: SceneNode
    private let waterGeometry: MeshGeometry
    private let eightBitOutput: Bool
    private var appliedExposure = Float.infinity
    private let waterID = UUID()
    private let lighthouseID = UUID()
    private let submarineID = UUID()
    private let propellerID = UUID()
    private let beamLight: PunctualLight
    private let subLamp: PunctualLight
    private let kelpMaterial: PhysicallyBasedMaterial
    private var waterMaterial: PhysicallyBasedMaterial
    private let beamMaterial: PhysicallyBasedMaterial

    // Render targets
    private var targets: Targets?
    private struct Targets {
        let width: Int
        let height: Int
        let scene: any MTLTexture
        let depth: any MTLTexture
        let absorbed: any MTLTexture
        let reflectionColor: any MTLTexture
        let reflectionDepth: any MTLTexture
    }

    // State
    private var time: Float = 0
    private var lastTimestamp: CFTimeInterval?
    private var yawOffset: Float = 0
    private var heightOffset: Float = 0
    private var distanceScale: Float = 1

    var animates: Bool { true }
    var needsMoreSamples: Bool { false }
    var previewLimit: CGFloat? { nil }

    init(device: any MTLDevice, destinationFormat: MTLPixelFormat, controls: LabSceneControls) throws {
        guard let queue = device.makeCommandQueue() else { throw MeshRenderer.Failure.resource("cove command queue") }
        self.device = device
        self.queue = queue
        self.controls = controls
        self.destinationFormat = destinationFormat
        camera = try PerspectiveCamera(verticalFieldOfView: 1.2, near: 0.12, far: 260)

        // Sky and image-based light: a Poly Haven sunset HDRI.
        guard let hdrURL = Bundle.main.url(forResource: "belfast_sunset_puresky_1k", withExtension: "hdr") else {
            throw MeshRenderer.Failure.resource("bundled belfast_sunset_puresky_1k.hdr")
        }
        lighting = try EnvironmentLighting(queue: queue, radianceHDR: Data(contentsOf: hdrURL))
        background = try EnvironmentBackground(lighting: lighting, destinationPixelFormat: .rgba16Float)
        let environment = try PhysicallyBasedMaterial.Environment(lighting: lighting, intensity: 0.55, yaw: Self.environmentYaw)
        shadow = try DirectionalShadowMap(
            queue: queue, resolution: 2048, directionToLight: Self.sunDirection,
            cascades: .init(count: 3, splitLambda: 0.85, maximumDistance: 75, blendFraction: 0.12, casterMargin: 40),
            color: SIMD3(1.0, 0.62, 0.34), intensity: Self.sunIntensity, bias: 0.0005, normalBias: 1.2,
            shadowStrength: 1, lightAngularRadius: 0.02
        )

        // Materials.
        let loader = TextureLoader(device: device)
        let sampling = PhysicallyBasedMaterial.TextureSampling()
        func photo(_ name: String, tint: SIMD3<Float> = SIMD3(repeating: 1), metallic: Float = 0, roughness: Float = 1,
                   normalScale: Float = 1, sun: Float = Self.sunIntensity, ambient: Float = 0, double: Bool = false) throws -> PhysicallyBasedMaterial {
            func url(_ suffix: String) throws -> URL {
                guard let url = Bundle.main.url(forResource: "\(name)_\(suffix)_1k", withExtension: "jpg") else {
                    throw MeshRenderer.Failure.resource("bundled \(name)_\(suffix)_1k.jpg")
                }
                return url
            }
            let diffuse = try loader.load(contentsOf: url("diff"), interpretation: .color, mipmapped: true)
            let normal = try loader.load(contentsOf: url("nor"), interpretation: .linearData, mipmapped: true)
            let rough = try loader.load(contentsOf: url("rough"), interpretation: .linearData, mipmapped: true)
            return try PhysicallyBasedMaterial(
                baseColorTexture: diffuse, metallic: metallic, roughness: roughness, directionToLight: Self.sunDirection,
                lightIntensity: sun, ambientIntensity: ambient, receivesShadows: true, baseColorFactor: SIMD4(tint, 1),
                baseColorSampler: nil,
                metallicRoughnessTexture: .init(texture: rough, sampling: sampling, device: device),
                normalTexture: .init(texture: normal, sampling: sampling, device: device), normalScale: normalScale,
                alphaMode: .opaque, isDoubleSided: double, environment: environment, baseColorSampling: sampling
            )
        }
        func plain(_ color: SIMD3<Float>, metallic: Float = 0, roughness: Float = 0.5, emissive: SIMD3<Float> = .zero,
                   receivesShadows: Bool = true) throws -> PhysicallyBasedMaterial {
            try PhysicallyBasedMaterial(
                metallic: metallic, roughness: roughness, directionToLight: Self.sunDirection, lightIntensity: Self.sunIntensity,
                ambientIntensity: 0, receivesShadows: receivesShadows, baseColorFactor: SIMD4(color, 1),
                emissiveFactor: emissive / max(simd_reduce_max(emissive), 1), alphaMode: .opaque, environment: environment,
                emissiveStrength: max(simd_reduce_max(emissive), 1)
            )
        }
        func renderer(_ geometry: MeshGeometry, _ material: PhysicallyBasedMaterial) throws -> MeshRenderer {
            try MeshRenderer(device: device, colorPixelFormat: .rgba16Float, geometry: geometry, material: .physicallyBased(material))
        }

        // Terrain: sand and seabed, grass and rock on the land.
        let terrain = try LabCoveGeometry.terrain()
        var nodes: [SceneNode] = []
        let sandMaterial = try photo("coast_sand_01", tint: SIMD3(0.92, 0.88, 0.8), sun: Self.sunIntensity * 0.8, ambient: 0.15)
        let landMaterial = try photo("aerial_grass_rock", tint: SIMD3(0.55, 0.72, 0.38), ambient: 0.3)
        nodes.append(SceneNode(mesh: try renderer(terrain.sand, sandMaterial)))
        nodes.append(SceneNode(mesh: try renderer(terrain.land, landMaterial)))

        // Boulders: three rock shapes scattered along the shore, on the point and on the seabed.
        let rockMaterial = try photo("rocky_terrain_02", tint: SIMD3(0.72, 0.7, 0.66), normalScale: 1.4, ambient: 0.3)
        let rockRenderers = try (0..<3).map { try renderer(LabCoveGeometry.rock(seed: 3 + $0 * 17), rockMaterial) }
        var rockCount = 0
        while rockCount < 46 {
            let n = rockCount
            rockCount += 1
            let area = n % 3
            var x: Float
            var z: Float
            switch area {
            case 0: // shoreline
                x = -30 + 60 * LabCoveGeometry.hash(n, 1, seed: 71)
                z = -15 + 6 * LabCoveGeometry.hash(n, 2, seed: 71)
            case 1: // on and around the point
                x = 2 + 14 * LabCoveGeometry.hash(n, 1, seed: 72)
                z = -30 + 12 * LabCoveGeometry.hash(n, 2, seed: 72)
            default: // seabed
                x = -14 + 28 * LabCoveGeometry.hash(n, 1, seed: 73)
                z = -12 + 9 * LabCoveGeometry.hash(n, 2, seed: 73)
            }
            let ground = LabCoveGeometry.terrainHeight(x: x, z: z)
            let size = 0.35 + 1.5 * pow(LabCoveGeometry.hash(n, 3, seed: 74), 2.2)
            let squash = 0.55 + 0.45 * LabCoveGeometry.hash(n, 4, seed: 74)
            nodes.append(SceneNode(
                transform: SceneTransform(
                    translation: SIMD3(x, ground + size * 0.12, z),
                    rotation: simd_quatf(angle: LabCoveGeometry.hash(n, 5, seed: 74) * 2 * .pi, axis: SIMD3(0, 1, 0)),
                    scale: SIMD3(size, size * squash, size * (0.7 + 0.5 * LabCoveGeometry.hash(n, 6, seed: 74)))
                ),
                mesh: rockRenderers[n % 3]
            ))
        }

        // Kelp, swaying in a material graph (vertex offset driven by the material clock).
        kelpMaterial = try Self.kelpMaterial(environment: environment)
        let kelpBeds = try [
            LabCoveGeometry.kelp(seed: 5, plants: 230, region: (x: (-20)...20, z: (-12.5)...(-7)), minimumDepth: 1.1),
            LabCoveGeometry.kelp(seed: 8, plants: 60, region: (x: (-20)...(-9), z: (-7)...(0)), minimumDepth: 1.1),
            LabCoveGeometry.kelp(seed: 9, plants: 60, region: (x: 10...20, z: (-7)...(0)), minimumDepth: 1.1),
        ]
        nodes.append(SceneNode(mesh: try renderer(LabCoveGeometry.merged(kelpBeds), kelpMaterial), castsShadow: false))
        staticNodes = nodes

        // Lighthouse.
        let tower = try LabCoveGeometry.lighthouse()
        lighthouse = tower
        let plaster = try photo("white_plaster_rough_01", tint: SIMD3(0.92, 0.9, 0.84), normalScale: 0.8)
        let redPlaster = try photo("white_plaster_rough_01", tint: SIMD3(0.55, 0.06, 0.045), normalScale: 0.8)
        let stoneBase = try photo("rocky_terrain_02", tint: SIMD3(0.45, 0.44, 0.42), normalScale: 1.2)
        let iron = try plain(SIMD3(0.025, 0.025, 0.03), metallic: 0.8, roughness: 0.45)
        let roofMaterial = try plain(SIMD3(0.07, 0.11, 0.1), metallic: 0.7, roughness: 0.38)
        let openings = try plain(SIMD3(0.02, 0.02, 0.025), roughness: 0.5, emissive: SIMD3(1.6, 0.95, 0.4))
        let glassMaterial = try PhysicallyBasedMaterial(
            metallic: 0, roughness: 0.04, directionToLight: Self.sunDirection, lightIntensity: Self.sunIntensity,
            ambientIntensity: 0, baseColorFactor: SIMD4(0.85, 0.93, 1, 0.09), alphaMode: .blend, isDoubleSided: true, environment: environment
        )
        let lampMaterial = try PhysicallyBasedMaterial(
            metallic: 0, roughness: 0.4, lightIntensity: 0, ambientIntensity: 0, baseColorFactor: SIMD4(1, 0.9, 0.6, 1),
            emissiveFactor: SIMD3(1, 0.73, 0.33), alphaMode: .opaque, emissiveStrength: 60
        )
        let lampGeometry = try LabCoveGeometry.transformed(
            MeshGeometry.sphere(radius: 0.3, widthSegments: 32, heightSegments: 20), LabCoveGeometry.matrix(translation: tower.lampCenter)
        )
        lighthouseParts = try [
            SceneNode(mesh: renderer(tower.whiteBands, plaster)),
            SceneNode(mesh: renderer(tower.redBands, redPlaster)),
            SceneNode(mesh: renderer(tower.plinth, stoneBase)),
            SceneNode(mesh: renderer(tower.ironwork, iron)),
            SceneNode(mesh: renderer(tower.roof, roofMaterial)),
            SceneNode(mesh: renderer(tower.doors, openings), castsShadow: false),
            SceneNode(mesh: renderer(lampGeometry, lampMaterial), castsShadow: false),
            SceneNode(mesh: renderer(tower.glass, glassMaterial), castsShadow: false),
        ]
        beamMaterial = try Self.beamMaterial()
        beamRenderer = try renderer(LabCoveGeometry.beam(length: 80, endRadius: 6), beamMaterial)
        beamLight = try PunctualLight(
            kind: .spot(range: 90, innerConeAngle: 0.02, outerConeAngle: 0.09), color: SIMD3(1, 0.86, 0.55), intensity: 900
        )

        subLamp = try PunctualLight(kind: .point(range: 11), color: SIMD3(0.78, 0.95, 1.0), intensity: 70)

        // Submarine.
        let sub = try LabCoveGeometry.submarine()
        submarine = sub
        let hullMaterial = try photo("metal_plate", tint: SIMD3(0.78, 0.82, 0.8), metallic: 0.12, roughness: 0.85, sun: Self.sunIntensity * 0.9, ambient: 0.9)
        let planeMaterial = try photo("rusty_painted_metal", tint: SIMD3(1.0, 0.9, 0.85), metallic: 0.2, sun: Self.sunIntensity * 0.9, ambient: 0.8)
        let steel = try photo("metal_plate", tint: SIMD3(0.5, 0.52, 0.55), metallic: 0.8, roughness: 0.9, sun: Self.sunIntensity * 0.9, ambient: 0.8)
        let bronze = try plain(SIMD3(0.75, 0.46, 0.2), metallic: 1, roughness: 0.32)
        let portholes = try plain(SIMD3(0.05, 0.03, 0.01), roughness: 0.3, emissive: SIMD3(9, 6.5, 2.4))
        propellerRenderer = try renderer(sub.propeller, bronze)
        submarineParts = try [
            SceneNode(mesh: renderer(sub.hull, hullMaterial)),
            SceneNode(mesh: renderer(sub.tower, hullMaterial)),
            SceneNode(mesh: renderer(sub.planes, planeMaterial)),
            SceneNode(mesh: renderer(sub.hatches, steel)),
            SceneNode(mesh: renderer(sub.periscopes, steel)),
            SceneNode(mesh: renderer(sub.lights, portholes), castsShadow: false),
        ]

        // Water: displaced grid, sky reflection from the planar capture, Fresnel blend over the seabed.
        let reflectionTexture = try Self.reflectionTexture(device: device, width: 16, height: 16)
        waterMaterial = try Self.waterMaterial(reflection: reflectionTexture)
        let waterGeometry = try LabCoveGeometry.waterGrid(xRange: -110...110, zRange: -18...120, spacing: 0.55)
        self.waterGeometry = waterGeometry
        waterNode = SceneNode(
            id: waterID, mesh: try renderer(waterGeometry, waterMaterial), castsShadow: false
        )
        reflection = PlanarReflection(plane: try Plane3D(normal: Self.waterPlane.normal, through: SIMD3(0, Self.waterPlane.height, 0)), reflector: waterID)

        // Post: underwater absorption and haze, then bloom, tone mapping and dithering.
        underwaterChain = try PostProcessChain(
            queue: queue, destinationPixelFormat: .rgba16Float,
            effects: [.graph(try Self.underwaterGraph(camera: camera))]
        )
        bloom = try MipmapBloom(device: device, settings: .init(strength: 0.16, radius: 0.9, levels: 6, threshold: 1.6, knee: 0.8))
        let eightBit = destinationFormat != .rgba16Float
        eightBitOutput = eightBit
        finishChain = try PostProcessChain(
            queue: queue, destinationPixelFormat: destinationFormat,
            effects: [
                .pass(bloom),
                .toneMapping(HDRDisplay.Settings(exposureStops: -0.2, antiAliasing: true, toneMapping: .neutral, dithering: eightBit)),
            ]
        )

        controls.register([LabControlGroup(id: "cove", title: "Cove", controls: [
            LabControl(id: "cove.paused", title: "Paused", kind: .toggle, initial: 0),
            LabControl(id: "cove.time", title: "Time (when paused)", kind: .slider(0...70, step: 0.1), initial: 0),
            LabControl(id: "cove.sweep", title: "Camera sweep", kind: .toggle, initial: 1),
            LabControl(id: "cove.exposure", title: "Exposure", kind: .slider(-3...3, step: 0.05), initial: -0.9),
            LabControl(id: "cove.murk", title: "Water murk", kind: .slider(0.2...3, step: 0.05), initial: 0.7),
            LabControl(id: "cove.bloom", title: "Bloom", kind: .slider(0...1, step: 0.02), initial: 0.16),
            LabControl(id: "cove.beam", title: "Lighthouse beam", kind: .slider(0...3, step: 0.05), initial: 1),
        ])])
        try applyControls()
    }

    // MARK: Controls and input

    func applyControls() throws {
        controls.status = "Drag to orbit, scroll to zoom. Pause, then drag the time slider to scrub the animation."
    }

    func orbit(horizontal: Float, vertical: Float) {
        guard horizontal.isFinite, vertical.isFinite else { return }
        yawOffset = min(max(yawOffset - horizontal * 0.003, -0.9), 0.9)
        heightOffset = min(max(heightOffset + vertical * 0.01, -0.1), 3.5)
    }

    func zoom(by scale: Float) {
        guard scale.isFinite, scale > 0 else { return }
        distanceScale = min(max(distanceScale / scale, 0.45), 1.6)
    }

    // MARK: Animation

    /// The submarine patrols a slow ellipse in front of the shore, bobbing and pitching.
    static func submarinePose(at t: Float) -> SceneTransform {
        let phase = -0.55 + t * 2 * .pi / cycleSeconds
        let a: Float = 7.5
        let b: Float = 1.6
        let center = SIMD3<Float>(0.2, -1.98, -3.9)
        let velocity = SIMD2<Float>(a * cos(phase), b * sin(phase))
        let heading = atan2(-velocity.y, velocity.x)
        let position = center + SIMD3(a * sin(phase), 0.07 * sin(t * 0.9), -b * cos(phase))
        let yaw = simd_quatf(angle: heading, axis: SIMD3(0, 1, 0))
        let pitch = simd_quatf(angle: 0.028 * sin(t * 0.7 + 1), axis: SIMD3(0, 0, 1))
        let roll = simd_quatf(angle: 0.02 * sin(t * 0.5), axis: SIMD3(1, 0, 0))
        return SceneTransform(translation: position, rotation: yaw * pitch * roll)
    }

    static let propellerRadiansPerSecond: Float = 11
    static let beamRadiansPerSecond: Float = 2 * .pi / 11

    private func cameraTransform(at t: Float, sweep: Bool) -> SceneTransform {
        let target = SIMD3<Float>(1.4, 0.22 + heightOffset, -9)
        let sweepYaw: Float = sweep ? 0.2 * sin(t * 2 * .pi / 56 - 0.6) : 0
        let yaw = sweepYaw + yawOffset
        let radius: Float = (14.4 - (sweep ? 1.8 * (0.5 - 0.5 * cos(t * 2 * .pi / 70)) : 0)) * distanceScale
        let position = SIMD3(target.x + sin(yaw) * radius, 0.22 + heightOffset, target.z + cos(yaw) * radius)
        let forward = simd_normalize(target - position)
        let right = simd_normalize(simd_cross(forward, SIMD3(0, 1, 0)))
        let up = simd_cross(right, forward)
        let rotation = simd_quatf(simd_float3x3(right, up, -forward))
        return SceneTransform(translation: position, rotation: rotation)
    }

    private func buildGraphs(time t: Float, camera pose: SceneTransform) throws -> (scene: SceneGraph, water: SceneGraph) {
        var roots = staticNodes

        // Lighthouse with its two rotating beams and spot lights.
        let ground = LabCoveGeometry.terrainHeight(x: Self.lighthousePosition.x, z: Self.lighthousePosition.z)
        let beamStrength = Float(controls.value("cove.beam"))
        let yaw = t * Self.beamRadiansPerSecond + 0.7
        var children = lighthouseParts
        for half in 0..<2 {
            let rotation = simd_quatf(angle: yaw + Float(half) * .pi, axis: SIMD3(0, 1, 0))
            if beamStrength > 0 {
                children.append(SceneNode(
                    transform: SceneTransform(translation: lighthouse.lampCenter, rotation: rotation),
                    mesh: beamRenderer, materialParameters: SIMD4(beamStrength, 0, 0, 1), castsShadow: false
                ))
                children.append(SceneNode(
                    transform: SceneTransform(
                        translation: lighthouse.lampCenter,
                        rotation: rotation * simd_quatf(angle: -.pi / 2, axis: SIMD3(0, 1, 0))
                    ),
                    light: beamLight
                ))
            }
        }
        roots.append(SceneNode(
            id: lighthouseID,
            transform: SceneTransform(
                translation: SIMD3(Self.lighthousePosition.x, ground - 0.15, Self.lighthousePosition.z),
                rotation: simd_quatf(angle: 0.3, axis: SIMD3(0, 1, 0)), scale: SIMD3(repeating: Self.lighthouseScale)
            ),
            children: children
        ))

        // Submarine and spinning propeller.
        var parts = submarineParts
        let spin = simd_quatf(angle: t * Self.propellerRadiansPerSecond, axis: SIMD3(1, 0, 0))
        parts.append(SceneNode(
            id: propellerID, transform: SceneTransform(translation: submarine.propellerOrigin, rotation: spin), mesh: propellerRenderer
        ))
        parts.append(SceneNode(
            transform: SceneTransform(translation: SIMD3(1.3, 1.9, 0)),
            light: subLamp
        ))
        roots.append(SceneNode(id: submarineID, transform: Self.submarinePose(at: t), children: parts))

        let scene = SceneGraph(roots: roots, camera: camera, cameraTransform: pose)
        let water = SceneGraph(roots: [waterNode], camera: camera, cameraTransform: pose)
        return (scene, water)
    }

    // MARK: Drawing

    func draw(drawable: any CAMetalDrawable, completed: @escaping @Sendable (String?) -> Void) throws {
        let now = CACurrentMediaTime()
        let delta = Float(min(max(now - (lastTimestamp ?? now), 0), 0.1))
        lastTimestamp = now
        if controls.isOn("cove.paused") {
            time = Float(controls.value("cove.time"))
        } else {
            time += delta
        }
        guard let buffer = queue.makeCommandBuffer() else { throw MeshRenderer.Failure.resource("cove frame") }
        try encode(destination: drawable.texture, buffer: buffer)
        buffer.addCompletedHandler { command in
            completed(command.status == .completed ? nil : command.error?.localizedDescription ?? "The cove frame did not finish.")
        }
        buffer.present(drawable)
        buffer.commit()
    }

    #if os(macOS)
    var commandQueue: any MTLCommandQueue { queue }

    func encodeOffscreen(into destination: any MTLTexture, commandBuffer: any MTLCommandBuffer) throws {
        time += 1.0 / 60
        try encode(destination: destination, buffer: commandBuffer)
    }

    func capture(to url: URL, width: Int, height: Int) throws {
        time = Float(controls.value("cove.time"))
        let target = try LabImageCapture.target(device: device, width: width, height: height)
        try render(into: target)
        try LabImageCapture.write(target, to: url)
    }

    /// Renders `seconds` of animation as numbered PNG frames, starting at `start` seconds.
    func captureSequence(directory: URL, width: Int, height: Int, fps: Int, seconds: Float, start: Float) throws -> [Double] {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let target = try LabImageCapture.target(device: device, width: width, height: height)
        var gpuMilliseconds: [Double] = []
        let frames = Int(seconds * Float(fps))
        for frame in 0..<frames {
            time = start + Float(frame) / Float(fps)
            gpuMilliseconds.append(try render(into: target))
            try LabImageCapture.write(target, to: directory.appendingPathComponent(String(format: "frame_%04d.png", frame)))
        }
        return gpuMilliseconds
    }

    @discardableResult
    private func render(into target: any MTLTexture) throws -> Double {
        guard let buffer = queue.makeCommandBuffer() else { throw MeshRenderer.Failure.resource("cove capture") }
        try encode(destination: target, buffer: buffer)
        buffer.commit()
        buffer.waitUntilCompleted()
        guard buffer.status == .completed else { throw buffer.error ?? MeshRenderer.Failure.resource("cove capture") }
        return (buffer.gpuEndTime - buffer.gpuStartTime) * 1000
    }
    #endif

    private func encode(destination: any MTLTexture, buffer: any MTLCommandBuffer) throws {
        let targets = try renderTargets(width: destination.width, height: destination.height)
        let aspect = Float(destination.width) / Float(destination.height)
        let sweep = controls.isOn("cove.sweep")
        let pose = cameraTransform(at: time, sweep: sweep)
        let murk = Float(controls.value("cove.murk"))
        let (sceneGraph, waterGraph) = try buildGraphs(time: time, camera: pose)
        try shadow.fitCascades(camera: camera, cameraTransform: pose, aspectRatio: aspect)

        // Material clocks: kelp sway, beam shimmer and water waves.
        let frame = ShaderFrame(time: Double(time), deltaTime: 1.0 / 60, index: UInt64(max(time * 60, 0)))
        try kelpMaterial.surfaceUniforms?.setFrame(frame)
        try waterMaterial.surfaceUniforms?.setFrame(frame)
        try beamMaterial.surfaceUniforms?.setFrame(frame)

        // 1. Planar capture for the water reflection: sky and shore, half resolution.
        let view = try ShaderGraphCamera(
            viewMatrix: simd_inverse(pose.matrix), projectionMatrix: camera.projection(aspectRatio: aspect),
            near: camera.near, far: camera.far
        )
        _ = try reflection.encode(
            sceneGraph, camera: view, color: targets.reflectionColor, depth: targets.reflectionDepth,
            shadowMap: shadow, background: background, backgroundOptions: .init(rotation: simd_quatf(angle: Self.environmentYaw, axis: SIMD3(0, 1, 0)), intensity: Self.skyIntensity), commandBuffer: buffer
        )

        // 2. Main color and depth: sky, then everything except the water.
        try background.encode(destination: targets.scene, camera: camera, cameraTransform: pose, yaw: Self.environmentYaw, intensity: Self.skyIntensity, commandBuffer: buffer)
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = targets.scene
        pass.colorAttachments[0].loadAction = .load
        pass.colorAttachments[0].storeAction = .store
        pass.depthAttachment.texture = targets.depth
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.storeAction = .store
        pass.depthAttachment.clearDepth = 1
        try sceneGraph.encode(pass: pass, commandBuffer: buffer, shadowMap: shadow)

        // 3. Underwater absorption and air haze, from the stored depth.
        try Self.updateUnderwater(underwaterChain, camera: camera, pose: pose, aspect: aspect, murk: murk)
        try underwaterChain.encode(source: targets.scene, depth: targets.depth, destination: targets.absorbed, commandBuffer: buffer)

        // 4. The water surface over the absorbed image, depth-tested against the opaque scene.
        let waterPass = MTLRenderPassDescriptor()
        waterPass.colorAttachments[0].texture = targets.absorbed
        waterPass.colorAttachments[0].loadAction = .load
        waterPass.colorAttachments[0].storeAction = .store
        waterPass.depthAttachment.texture = targets.depth
        waterPass.depthAttachment.loadAction = .load
        waterPass.depthAttachment.storeAction = .dontCare
        try waterGraph.encode(pass: waterPass, commandBuffer: buffer, shadowMap: shadow)

        // 5. Bloom, tone mapping, dithering.
        bloom.settings.strength = Float(controls.value("cove.bloom"))
        let exposure = Float(controls.value("cove.exposure")) - 0.2
        if exposure != appliedExposure {
            try finishChain.replaceEffect(
                at: 1, with: .toneMapping(HDRDisplay.Settings(
                    exposureStops: exposure, antiAliasing: true, toneMapping: .neutral, dithering: eightBitOutput
                ))
            )
            appliedExposure = exposure
        }
        try finishChain.encode(source: targets.absorbed, destination: destination, commandBuffer: buffer)
    }

    private func renderTargets(width: Int, height: Int) throws -> Targets {
        if let targets, targets.width == width, targets.height == height { return targets }
        func color(_ w: Int, _ h: Int, label: String) throws -> any MTLTexture {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: w, height: h, mipmapped: false)
            descriptor.storageMode = .private
            descriptor.usage = [.renderTarget, .shaderRead]
            guard let texture = device.makeTexture(descriptor: descriptor) else { throw MeshRenderer.Failure.resource(label) }
            texture.label = label
            return texture
        }
        func depth(_ w: Int, _ h: Int, label: String) throws -> any MTLTexture {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: MeshRenderer.depthPixelFormat, width: w, height: h, mipmapped: false)
            descriptor.storageMode = .private
            descriptor.usage = [.renderTarget, .shaderRead]
            guard let texture = device.makeTexture(descriptor: descriptor) else { throw MeshRenderer.Failure.resource(label) }
            texture.label = label
            return texture
        }
        let half = (max(width / 2, 64), max(height / 2, 64))
        let created = Targets(
            width: width, height: height,
            scene: try color(width, height, label: "cove scene"), depth: try depth(width, height, label: "cove depth"),
            absorbed: try color(width, height, label: "cove absorbed"),
            reflectionColor: try color(half.0, half.1, label: "cove reflection"),
            reflectionDepth: try depth(half.0, half.1, label: "cove reflection depth")
        )
        // The water samples this capture, so it is rebuilt whenever the target size changes.
        waterMaterial = try Self.waterMaterial(reflection: created.reflectionColor)
        waterNode = SceneNode(
            id: waterID,
            mesh: try MeshRenderer(device: device, colorPixelFormat: .rgba16Float, geometry: waterGeometry, material: .physicallyBased(waterMaterial)),
            castsShadow: false
        )
        targets = created
        return created
    }
}

// MARK: - Materials and post graph

extension LabSubmarineCove {
    private struct Wave {
        let direction: SIMD2<Float>
        let wavelength: Float
        let amplitude: Float
        let phase: Float
        var k: Float { 2 * .pi / wavelength }
        var omega: Float { (9.81 * k).squareRoot() }
    }

    /// Fine ripples that only shade the surface; the grid is too coarse to displace them.
    private static let ripples: [Wave] = [
        Wave(direction: simd_normalize(SIMD2(0.7, -0.7)), wavelength: 0.42, amplitude: 0.0042, phase: 0.9),
        Wave(direction: simd_normalize(SIMD2(-1, 0.2)), wavelength: 0.31, amplitude: 0.0034, phase: 3.3),
        Wave(direction: simd_normalize(SIMD2(0.2, 1)), wavelength: 0.23, amplitude: 0.0028, phase: 5.1),
        Wave(direction: simd_normalize(SIMD2(-0.6, -0.8)), wavelength: 0.17, amplitude: 0.0022, phase: 1.4),
    ]

    private static let waves: [Wave] = [
        Wave(direction: simd_normalize(SIMD2(1, 0.35)), wavelength: 3.4, amplitude: 0.05, phase: 0.3),
        Wave(direction: simd_normalize(SIMD2(-0.55, 1)), wavelength: 2.1, amplitude: 0.032, phase: 1.9),
        Wave(direction: simd_normalize(SIMD2(0.35, -1)), wavelength: 1.15, amplitude: 0.018, phase: 4.1),
        Wave(direction: simd_normalize(SIMD2(0.9, 0.7)), wavelength: 0.62, amplitude: 0.009, phase: 2.2),
    ]

    fileprivate static func reflectionTexture(device: any MTLDevice, width: Int, height: Int) throws -> any MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: width, height: height, mipmapped: false)
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget, .shaderRead]
        guard let texture = device.makeTexture(descriptor: descriptor) else { throw MeshRenderer.Failure.resource("water reflection") }
        return texture
    }

    /// Sea surface: four traveling sine waves displace the grid and tilt the shading normal.
    /// The color is the planar reflection of the sky and shore blended by Fresnel opacity, so the
    /// seabed and the submarine show through when looking steeply down.
    fileprivate static func waterMaterial(reflection: any MTLTexture) throws -> PhysicallyBasedMaterial {
        let sun = sunDirection
        let graph = try SurfaceShaderGraph { surface in
            let t = surface.time
            // Vertex stage reads the object position, the fragment stage the world position.
            let sums = { (p: ShaderValue<SIMD2<Float>>, set: [Wave]) -> (height: ShaderValue<Float>, slopeX: ShaderValue<Float>, slopeZ: ShaderValue<Float>) in
                var height = surface.constant(Float(0))
                var slopeX = surface.constant(Float(0))
                var slopeZ = surface.constant(Float(0))
                for wave in set {
                    let phase = (p.x * wave.direction.x + p.y * wave.direction.y) * wave.k - t * wave.omega + wave.phase
                    height = height + phase.sin() * wave.amplitude
                    let slope = phase.cos() * (wave.amplitude * wave.k)
                    slopeX = slopeX + slope * wave.direction.x
                    slopeZ = slopeZ + slope * wave.direction.y
                }
                return (height, slopeX, slopeZ)
            }
            let vertexWaves = sums(surface.objectPosition.xz, waves)
            let fragmentWaves = sums(surface.worldPosition.xz, waves)
            let fineWaves = sums(surface.worldPosition.xz, ripples)
            let height = vertexWaves.height
            let slopeX = fragmentWaves.slopeX + fineWaves.slopeX
            let slopeZ = fragmentWaves.slopeZ + fineWaves.slopeZ
            let zero = surface.constant(Float(0))
            let one = surface.constant(Float(1))
            let normal = surface.vector(zero - slopeX, one, zero - slopeZ).normalized()
            let view = surface.viewDirection
            let facing = view.dot(normal).saturated()
            let fresnel = 0.02 + 0.98 * (1 - facing).pow(5)
            let distance = surface.cameraPosition.distance(to: surface.worldPosition).max(1e-3)
            let distortion = normal.xz * (surface.constant(Float(1)) / distance.max(2)) * 0.12
            let reflected = surface.texture("WaterReflection", addressing: .clampToEdge)
                .samplePlanarReflection(at: surface.screenUV + distortion).rgb.min(surface.constant(SIMD3<Float>(repeating: 1.5)))
            let sunDir = surface.constant(sun)
            let glint = view.dot((-sunDir).reflect(normal)).saturated().pow(700) * 30
            let sunColor = surface.constant(SIMD3<Float>(1.0, 0.62, 0.34))
            let color = reflected * (fresnel * 0.8) + sunColor * glint
            // Dome-port look: the lens sits at the waterline, so only shallow view angles meet the mirror-like surface.
            let shallow = (1 - facing).smoothstep(0.90, 0.985)
            let alpha = ((fresnel + glint * 0.05) * shallow).saturated()
            let shaded = color / alpha.max(0.02)
            return .init(emission: shaded, positionOffset: surface.vector(zero, height, zero), opacity: alpha)
        }
        return try PhysicallyBasedMaterial(
            directionToLight: sun, lightIntensity: 0, ambientIntensity: 0, baseColorFactor: SIMD4(1, 1, 1, 1),
            alphaMode: .blend, isDoubleSided: true, surfaceGraph: graph, surfaceTextures: ["WaterReflection": reflection],
            shadingModel: .unlit, unlitUsesGraphEmission: true
        )
    }

    fileprivate static func kelpMaterial(environment: PhysicallyBasedMaterial.Environment) throws -> PhysicallyBasedMaterial {
        let graph = try SurfaceShaderGraph { surface in
            let h = surface.uv0.y
            let w = surface.objectPosition
            let t = surface.time
            let phase = w.x * 0.65 + w.z * 0.9
            let sway = (t * 0.85 + phase).sin() * 0.55 + (t * 1.9 + phase * 2.1).sin() * 0.16
            let cross = (t * 0.7 + phase * 1.3 + 1.7).sin() * 0.3
            let amount = h * h * 1.1
            let zero = surface.constant(Float(0))
            let offset = surface.vector(sway * amount, zero, cross * amount)
            let base = surface.constant(SIMD3<Float>(0.045, 0.075, 0.018))
            let tip = surface.constant(SIMD3<Float>(0.30, 0.22, 0.035))
            let vein = (surface.uv0.x - 0.5).abs() * 2
            let color = base.mix(tip, by: (h * 1.1).saturated()) * (1 - vein * 0.35)
            return .init(baseColor: color, roughness: surface.constant(Float(0.55)), positionOffset: offset)
        }
        return try PhysicallyBasedMaterial(
            metallic: 0, roughness: 0.55, directionToLight: sunDirection, lightIntensity: sunIntensity * 0.5, ambientIntensity: 0,
            baseColorFactor: SIMD4(1, 1, 1, 1), alphaMode: .opaque, isDoubleSided: true, environment: environment, surfaceGraph: graph
        )
    }

    /// A soft, view-dependent light cone: dense on the axis, thin at the edge, fading with distance.
    fileprivate static func beamMaterial() throws -> PhysicallyBasedMaterial {
        let graph = try SurfaceShaderGraph { surface in
            let v = surface.uv0.y
            let facing = surface.viewDirection.dot(surface.normal).abs()
            let density = facing.pow(1.6) * (1 - v).pow(1.4) * (v * 40).saturated()
            let shimmer = 0.92 + 0.08 * (surface.time * 3 + v * 20).sin()
            let color = surface.constant(SIMD3<Float>(1.0, 0.82, 0.5)) * (surface.parameters.x * 3.0 * shimmer)
            return .init(emission: color, opacity: density * (surface.parameters.x * 0.24).saturated())
        }
        return try PhysicallyBasedMaterial(
            directionToLight: sunDirection, lightIntensity: 0, ambientIntensity: 0, baseColorFactor: SIMD4(1, 1, 1, 1),
            alphaMode: .blend, isDoubleSided: true, surfaceGraph: graph, shadingModel: .unlit, unlitUsesGraphEmission: true
        )
    }

    /// Beer-Lambert absorption (red first), light attenuation with depth, a green-blue veil of
    /// scattered light and distance haze for the air above. World position comes from stored depth.
    fileprivate static func underwaterGraph(camera: PerspectiveCamera) throws -> PostProcessGraph {
        try PostProcessGraph { p in
            let near = p.uniform("CameraNear", camera.near)
            let far = p.uniform("CameraFar", camera.far)
            let stored = p.sceneDepth(at: p.screenUV)
            let viewDepth = near / ((1 - stored) + stored * (near / far))
            let tanHalf = p.uniform("TanHalfFOV", tan(camera.verticalFieldOfView * 0.5))
            let aspect = p.texelSize.y / p.texelSize.x
            let sx = p.screenUV.x * 2 - 1
            let sy = 1 - p.screenUV.y * 2
            let right = p.uniform("CameraRight", SIMD3<Float>(1, 0, 0))
            let up = p.uniform("CameraUp", SIMD3<Float>(0, 1, 0))
            let forward = p.uniform("CameraForward", SIMD3<Float>(0, 0, -1))
            let origin = p.uniform("CameraPosition", SIMD3<Float>(0, 0, 0))
            let horizontal: ShaderValue<SIMD3<Float>> = right * (sx * aspect * tanHalf)
            let vertical: ShaderValue<SIMD3<Float>> = up * (sy * tanHalf)
            let ray: ShaderValue<SIMD3<Float>> = horizontal + vertical + forward
            let world: ShaderValue<SIMD3<Float>> = origin + ray * viewDepth
            let distance = ray.length() * viewDepth
            let scene = p.sceneColor(at: p.screenUV)

            let cameraY = origin.y
            let pointY = world.y
            let crossing = (cameraY / (cameraY - pointY).max(1e-4)).saturated()
            let below = pointY.lessThan(p.constant(Float(0)))
            let one = p.constant(Float(1))
            let zero = p.constant(Float(0))
            let underFraction = p.select(below, one - crossing, zero)
            let isSky = stored.greaterThan(p.constant(Float(0.99999)))
            let path = distance * underFraction

            let murk = p.uniform("Murk", Float(1))
            let sigma = p.uniform("Absorption", SIMD3<Float>(0.52, 0.105, 0.072)) * murk
            let depthBelow = (zero - pointY).max(0)
            let lightAtSurface = (-(sigma * (depthBelow * 0.3))).exp()
            let transmittance = (-(sigma * path)).exp()
            let veilAmount = 1 - (zero - (path * (0.07 * murk))).exp()
            let veilColor = p.uniform("Veil", SIMD3<Float>(0.030, 0.200, 0.200))
            let underwater = scene.rgb * lightAtSurface * transmittance + veilColor * veilAmount

            let haze = 1 - (zero - (distance * p.uniform("HazeDensity", Float(0.0105)))).exp()
            let hazeColor = p.uniform("HazeColor", SIMD3<Float>(1.15, 0.78, 0.62))
            let air = scene.rgb.mix(hazeColor, by: haze * 0.28)

            let belowWeight = p.select(below, one, zero)
            let skyWeight = p.select(isSky, one, zero)
            let mixed = air.mix(underwater, by: belowWeight)
            let result = mixed.mix(scene.rgb, by: skyWeight * (one - belowWeight))
            return p.vector(result, scene.a)
        }
    }

    fileprivate static func updateUnderwater(
        _ chain: PostProcessChain, camera: PerspectiveCamera, pose: SceneTransform, aspect: Float, murk: Float
    ) throws {
        guard let uniforms = try chain.uniforms(at: 0) else { return }
        let m = pose.matrix
        try uniforms.set("CameraNear", to: camera.near)
        try uniforms.set("CameraFar", to: camera.far)
        try uniforms.set("TanHalfFOV", to: tan(camera.verticalFieldOfView * 0.5))
        try uniforms.set("CameraRight", to: SIMD3(m.columns.0.x, m.columns.0.y, m.columns.0.z))
        try uniforms.set("CameraUp", to: SIMD3(m.columns.1.x, m.columns.1.y, m.columns.1.z))
        try uniforms.set("CameraForward", to: -SIMD3(m.columns.2.x, m.columns.2.y, m.columns.2.z))
        try uniforms.set("CameraPosition", to: SIMD3(m.columns.3.x, m.columns.3.y, m.columns.3.z))
        try uniforms.set("Murk", to: murk)
    }
}

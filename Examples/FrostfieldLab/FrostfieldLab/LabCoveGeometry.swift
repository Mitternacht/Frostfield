import Foundation
import Frostfield
import simd

/// Code-built geometry for the Submarine Cove scene. Nothing here is imported: the terrain,
/// rocks, lighthouse, submarine and kelp are generated from profiles, noise and primitives.
/// Units are meters. +Y is up and sea level is Y = 0.
enum LabCoveGeometry {
    // MARK: Noise

    static func hash(_ x: Int, _ y: Int, seed: Int = 0) -> Float {
        var h = UInt32(truncatingIfNeeded: x &* 374_761_393 &+ y &* 668_265_263 &+ seed &* 2_147_483_647)
        h = (h ^ (h >> 13)) &* 1_274_126_177
        h ^= h >> 16
        return Float(h & 0xFF_FFFF) / Float(0x100_0000)
    }

    static func valueNoise(_ x: Float, _ y: Float, seed: Int = 0) -> Float {
        let fx = x - floor(x)
        let fy = y - floor(y)
        let xi = Int(floor(x))
        let yi = Int(floor(y))
        let sx = fx * fx * (3 - 2 * fx)
        let sy = fy * fy * (3 - 2 * fy)
        let a = hash(xi, yi, seed: seed)
        let b = hash(xi + 1, yi, seed: seed)
        let c = hash(xi, yi + 1, seed: seed)
        let d = hash(xi + 1, yi + 1, seed: seed)
        return a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy
    }

    /// Fractal value noise in 0...1.
    static func fbm(_ x: Float, _ y: Float, octaves: Int = 5, seed: Int = 0) -> Float {
        var sum: Float = 0
        var amplitude: Float = 0.5
        var frequency: Float = 1
        var norm: Float = 0
        for octave in 0..<octaves {
            sum += amplitude * valueNoise(x * frequency, y * frequency, seed: seed + octave * 31)
            norm += amplitude
            amplitude *= 0.5
            frequency *= 2.03
        }
        return sum / norm
    }

    // MARK: Mesh utilities

    static func transformed(_ geometry: MeshGeometry, _ matrix: simd_float4x4) throws -> MeshGeometry {
        let normalMatrix = simd_transpose(simd_inverse(simd_float3x3(
            SIMD3(matrix.columns.0.x, matrix.columns.0.y, matrix.columns.0.z),
            SIMD3(matrix.columns.1.x, matrix.columns.1.y, matrix.columns.1.z),
            SIMD3(matrix.columns.2.x, matrix.columns.2.y, matrix.columns.2.z))))
        let vertices = geometry.vertices.map { vertex -> MeshVertex in
            let p = matrix * SIMD4(vertex.position, 1)
            return MeshVertex(
                position: SIMD3(p.x, p.y, p.z), normal: simd_normalize(normalMatrix * vertex.normal),
                textureCoordinate: vertex.textureCoordinate, secondaryTextureCoordinate: vertex.secondaryTextureCoordinate,
                tangent: nil, color: vertex.color
            )
        }
        return try MeshGeometry(vertices: vertices, indices: geometry.indices)
    }

    static func matrix(
        translation: SIMD3<Float> = .zero, rotation: simd_quatf = simd_quatf(angle: 0, axis: SIMD3(0, 1, 0)),
        scale: SIMD3<Float> = SIMD3(repeating: 1)
    ) -> simd_float4x4 {
        SceneTransform(translation: translation, rotation: rotation, scale: scale).matrix
    }

    static func merged(_ parts: [MeshGeometry]) throws -> MeshGeometry {
        var vertices: [MeshVertex] = []
        var indices: [UInt32] = []
        for part in parts {
            let offset = UInt32(vertices.count)
            vertices += part.vertices
            indices += part.indices.map { $0 + offset }
        }
        return try MeshGeometry(vertices: vertices, indices: indices)
    }

    static func scaledUV(_ geometry: MeshGeometry, _ scale: SIMD2<Float>) throws -> MeshGeometry {
        let vertices = geometry.vertices.map {
            MeshVertex(
                position: $0.position, normal: $0.normal, textureCoordinate: $0.textureCoordinate * scale,
                secondaryTextureCoordinate: $0.secondaryTextureCoordinate, tangent: nil, color: $0.color
            )
        }
        return try MeshGeometry(vertices: vertices, indices: geometry.indices)
    }

    static func tangents(_ geometry: MeshGeometry) throws -> MeshGeometry {
        try geometry.generatingTangents()
    }

    // MARK: Terrain

    static let shorelineZ: Float = -13

    /// Ground height at a world position: a sloping sandy seabed with ripples, a beach, dunes,
    /// and a rocky point that carries the lighthouse.
    static func terrainHeight(x: Float, z: Float) -> Float {
        let wobble = (fbm(x * 0.07, 3.1, octaves: 3) - 0.5) * 4.5
        let sz = z + wobble
        var height: Float
        if sz >= shorelineZ {
            let d = sz - shorelineZ
            let slope = -min(d * 0.42, 5.2 + (d - 12.4).clamped(0, 40) * 0.05)
            let dune = 0.35 * (fbm(x * 0.22, z * 0.22, octaves: 3, seed: 5) - 0.5)
            let ripple = 0.05 * sin(z * 6.4 + 4 * fbm(x * 0.3, z * 0.3, octaves: 2, seed: 9)) * min(1, d / 3)
            height = slope + dune * min(1, d / 4) + ripple
        } else {
            let u = shorelineZ - sz
            let beach = min(u, 5) * 0.09
            let hills = max(0, u - 5) * 0.11 + 2.1 * (fbm(x * 0.045, z * 0.045, octaves: 4, seed: 2) - 0.35) * min(1, (u - 3) / 10)
            height = beach + max(0, hills)
        }
        let point = rockPoint(x: x, z: z)
        height += point
        return height
    }

    /// The rocky promontory under the lighthouse.
    static func rockPoint(x: Float, z: Float) -> Float {
        let dx = x - 8.5
        let dz = z + 23
        let falloff = exp(-(dx * dx / 40 + dz * dz / 34))
        let rough = 0.65 + 0.7 * fbm(x * 0.35, z * 0.35, octaves: 4, seed: 4)
        return 5.0 * falloff * rough
    }

    /// Cells above a ragged height line use the grass-and-rock texture; the rest is sand.
    static func isLand(x: Float, z: Float, height: Float) -> Bool {
        height > 0.75 + 0.8 * (fbm(x * 0.4, z * 0.4, octaves: 3, seed: 21) - 0.5)
    }

    struct Terrain {
        let sand: MeshGeometry
        let land: MeshGeometry
    }

    static func terrain(
        xRange: ClosedRange<Float> = -42...42, zRange: ClosedRange<Float> = -70...12, spacing: Float = 0.36
    ) throws -> Terrain {
        let columns = Int((xRange.upperBound - xRange.lowerBound) / spacing) + 1
        let rows = Int((zRange.upperBound - zRange.lowerBound) / spacing) + 1
        var heights = [Float](repeating: 0, count: columns * rows)
        func position(_ column: Int, _ row: Int) -> SIMD2<Float> {
            SIMD2(xRange.lowerBound + Float(column) * spacing, zRange.lowerBound + Float(row) * spacing)
        }
        for row in 0..<rows {
            for column in 0..<columns {
                let p = position(column, row)
                heights[row * columns + column] = terrainHeight(x: p.x, z: p.y)
            }
        }
        func height(_ column: Int, _ row: Int) -> Float {
            heights[min(max(row, 0), rows - 1) * columns + min(max(column, 0), columns - 1)]
        }
        let sandTile: Float = 1.6
        let landTile: Float = 2.4
        var vertices: [MeshVertex] = []
        vertices.reserveCapacity(columns * rows)
        for row in 0..<rows {
            for column in 0..<columns {
                let p = position(column, row)
                let nx = height(column - 1, row) - height(column + 1, row)
                let nz = height(column, row - 1) - height(column, row + 1)
                let normal = simd_normalize(SIMD3(nx, 2 * spacing, nz))
                vertices.append(MeshVertex(
                    position: SIMD3(p.x, heights[row * columns + column], p.y), normal: normal,
                    textureCoordinate: SIMD2(p.x, p.y)
                ))
            }
        }
        var sandIndices: [UInt32] = []
        var landIndices: [UInt32] = []
        for row in 0..<(rows - 1) {
            for column in 0..<(columns - 1) {
                let a = UInt32(row * columns + column)
                let b = a + 1
                let c = a + UInt32(columns)
                let d = c + 1
                let center = position(column, row) + SIMD2(repeating: spacing * 0.5)
                let average = (heights[Int(a)] + heights[Int(b)] + heights[Int(c)] + heights[Int(d)]) * 0.25
                let triangles: [UInt32] = [a, c, b, b, c, d]
                if isLand(x: center.x, z: center.y, height: average) {
                    landIndices += triangles
                } else {
                    sandIndices += triangles
                }
            }
        }
        func build(_ indices: [UInt32], tile: Float) throws -> MeshGeometry {
            var remap: [UInt32: UInt32] = [:]
            var compact: [MeshVertex] = []
            var out: [UInt32] = []
            out.reserveCapacity(indices.count)
            for index in indices {
                if let mapped = remap[index] {
                    out.append(mapped)
                } else {
                    let source = vertices[Int(index)]
                    let mapped = UInt32(compact.count)
                    remap[index] = mapped
                    compact.append(MeshVertex(
                        position: source.position, normal: source.normal,
                        textureCoordinate: source.textureCoordinate / tile
                    ))
                    out.append(mapped)
                }
            }
            return try MeshGeometry(vertices: compact, indices: out).generatingTangents()
        }
        return try Terrain(sand: build(sandIndices, tile: sandTile), land: build(landIndices, tile: landTile))
    }

    // MARK: Rocks

    /// A displaced ellipsoid with a flattened base. Unit size; scale it per instance.
    static func rock(seed: Int, uvScale: Float = 2.5) throws -> MeshGeometry {
        let base = try MeshGeometry.sphere(radius: 1, widthSegments: 56, heightSegments: 36)
        let vertices = base.vertices.map { vertex -> MeshVertex in
            let d = simd_normalize(vertex.position)
            let n1 = fbm(d.x * 1.7 + Float(seed) * 7.3, d.y * 1.7 + d.z * 2.1, octaves: 5, seed: seed)
            let n2 = fbm(d.z * 4.0 + 19, d.x * 4.0 - Float(seed), octaves: 3, seed: seed + 11)
            var r: Float = 0.72 + 0.5 * n1 + 0.14 * n2
            var p = d * r
            // Blocky faceting: flatten toward planes.
            p.y = max(p.y, -0.42 * r)
            r = simd_length(p)
            return MeshVertex(position: p, normal: d, textureCoordinate: vertex.textureCoordinate * uvScale)
        }
        return try MeshGeometry(vertices: vertices, indices: base.indices).generatingVertexNormals().generatingTangents()
    }

    // MARK: Kelp

    /// Ribbon kelp. UV.y runs 0 at the holdfast to 1 at the tip so a material graph can sway it.
    static func kelp(seed: Int, plants: Int, region: (x: ClosedRange<Float>, z: ClosedRange<Float>), minimumDepth: Float) throws -> MeshGeometry {
        var vertices: [MeshVertex] = []
        var indices: [UInt32] = []
        var index = 0
        var attempts = 0
        while index < plants, attempts < plants * 12 {
            attempts += 1
            let x = region.x.lowerBound + (region.x.upperBound - region.x.lowerBound) * hash(attempts, 1, seed: seed)
            let z = region.z.lowerBound + (region.z.upperBound - region.z.lowerBound) * hash(attempts, 2, seed: seed)
            let ground = terrainHeight(x: x, z: z)
            guard ground < -minimumDepth else { continue }
            // Cluster the plants with noise so the beds look natural.
            guard fbm(x * 0.35, z * 0.35, octaves: 2, seed: seed + 3) > 0.45 else { continue }
            index += 1
            let blades = 3 + Int(hash(attempts, 3, seed: seed) * 3)
            for blade in 0..<blades {
                let h = min(1.4 + 2.2 * hash(attempts, 10 + blade, seed: seed), max(0.6, -ground - 0.45))
                let width = 0.12 + 0.12 * hash(attempts, 20 + blade, seed: seed)
                let yaw = hash(attempts, 30 + blade, seed: seed) * 2 * .pi
                let lean = (hash(attempts, 40 + blade, seed: seed) - 0.5) * 0.9
                let across = SIMD3<Float>(cos(yaw), 0, sin(yaw))
                let facing = SIMD3<Float>(-sin(yaw), 0, cos(yaw))
                let segments = 12
                let base = UInt32(vertices.count)
                for s in 0...segments {
                    let t = Float(s) / Float(segments)
                    let ripple = sin(t * 9 + Float(blade)) * 0.04 * t
                    let center = SIMD3(x, ground - 0.05, z) + facing * (lean * t * t * h * 0.35 + ripple)
                        + SIMD3(0, t * h, 0)
                    let w = width * (0.55 + 0.7 * sin(.pi * min(t * 1.15, 1)) + 0.1) * (1 - 0.7 * t * t)
                    let normal = simd_normalize(facing + SIMD3(0, 0.25 * t, 0))
                    for side in 0..<2 {
                        let sign: Float = side == 0 ? -1 : 1
                        vertices.append(MeshVertex(
                            position: center + across * (w * sign), normal: normal,
                            textureCoordinate: SIMD2(Float(side), t)
                        ))
                    }
                }
                for s in 0..<segments {
                    let a = base + UInt32(s * 2)
                    indices += [a, a + 1, a + 2, a + 1, a + 3, a + 2]
                }
            }
        }
        return try MeshGeometry(vertices: vertices, indices: indices)
    }

    // MARK: Lighthouse (local origin at the base, +Y up)

    struct Lighthouse {
        let whiteBands: MeshGeometry
        let redBands: MeshGeometry
        let plinth: MeshGeometry
        let ironwork: MeshGeometry
        let glass: MeshGeometry
        let roof: MeshGeometry
        let doors: MeshGeometry
        let lampCenter: SIMD3<Float>
    }

    static let towerBase: Float = 0.6
    static let towerTop: Float = 10.2

    static func towerRadius(at y: Float) -> Float {
        1.65 - (y - towerBase) / (towerTop - towerBase) * 0.55
    }

    static func lighthouse() throws -> Lighthouse {
        func band(_ y0: Float, _ y1: Float) throws -> MeshGeometry {
            let mean = (towerRadius(at: y0) + towerRadius(at: y1)) * 0.5
            let g = try MeshGeometry.lathe(
                profile: [
                    .init(radius: towerRadius(at: y0), y: y0), .init(radius: towerRadius(at: (y0 + y1) / 2) * 1.004, y: (y0 + y1) / 2),
                    .init(radius: towerRadius(at: y1), y: y1),
                ],
                segments: 64, capBottom: false, capTop: false
            )
            return try tangents(scaledUV(g, SIMD2((2 * .pi * mean).rounded() / 1.4, 1 / 1.4)))
        }
        let white = try merged([band(0.6, 3.4), band(5.4, 7.4), band(9.2, 10.2)])
        let red = try merged([band(3.4, 5.4), band(7.4, 9.2)])

        let plinthGeometry = try MeshGeometry.lathe(
            profile: [
                .init(radius: 2.55, y: -1.2), .init(radius: 2.35, y: 0.1), .init(radius: 2.0, y: 0.45),
                .init(radius: 1.72, y: 0.6, hard: true),
            ], segments: 48, capBottom: false, capTop: true
        )
        let plinth = try tangents(scaledUV(plinthGeometry, SIMD2(8, 1.1)))

        // Gallery deck, corbels, railing, lamp-room frame.
        var iron: [MeshGeometry] = []
        let deckY = towerTop + 0.1
        iron.append(try transformed(MeshGeometry.cylinder(radiusTop: 2.0, radiusBottom: 1.95, height: 0.14, radialSegments: 48), matrix(translation: SIMD3(0, deckY, 0))))
        iron.append(try transformed(MeshGeometry.cylinder(radiusTop: 1.9, radiusBottom: 1.2, height: 0.62, radialSegments: 48), matrix(translation: SIMD3(0, deckY - 0.38, 0))))
        let railRadius: Float = 1.9
        for post in 0..<36 {
            let a = Float(post) / 36 * 2 * .pi
            iron.append(try transformed(
                MeshGeometry.cylinder(radiusTop: 0.022, radiusBottom: 0.022, height: 0.98, radialSegments: 6),
                matrix(translation: SIMD3(cos(a) * railRadius, deckY + 0.56, sin(a) * railRadius))
            ))
        }
        for height in [0.55, 1.05] as [Float] {
            iron.append(try transformed(
                MeshGeometry.torus(radius: railRadius, tube: 0.032, radialSegments: 6, tubularSegments: 72),
                matrix(translation: SIMD3(0, deckY + height, 0), rotation: simd_quatf(angle: .pi / 2, axis: SIMD3(1, 0, 0)))
            ))
        }
        let lampBase = deckY + 0.07
        let lampHeight: Float = 1.55
        for post in 0..<8 {
            let a = (Float(post) + 0.5) / 8 * 2 * .pi
            iron.append(try transformed(
                MeshGeometry.bevelBox(size: SIMD3(0.07, lampHeight, 0.07), bevel: 0.015, segments: 2),
                matrix(translation: SIMD3(cos(a) * 0.95, lampBase + lampHeight / 2, sin(a) * 0.95), rotation: simd_quatf(angle: -a, axis: SIMD3(0, 1, 0)))
            ))
        }
        iron.append(try transformed(MeshGeometry.cylinder(radiusTop: 1.0, radiusBottom: 1.0, height: 0.1, radialSegments: 32), matrix(translation: SIMD3(0, lampBase + lampHeight + 0.03, 0))))
        iron.append(try transformed(MeshGeometry.cylinder(radiusTop: 1.0, radiusBottom: 1.0, height: 0.08, radialSegments: 32), matrix(translation: SIMD3(0, lampBase - 0.02, 0))))
        // Dark window slits and a door in the tower.
        var openings: [MeshGeometry] = []
        for (y, angle) in [(4.4, 0.35), (6.6, 1.0), (8.5, 0.5)] as [(Float, Float)] {
            let r = towerRadius(at: y)
            openings.append(try transformed(
                MeshGeometry.bevelBox(size: SIMD3(0.34, 0.72, 0.18), bevel: 0.05, segments: 3),
                matrix(translation: SIMD3(sin(angle) * (r - 0.02), y, cos(angle) * (r - 0.02)), rotation: simd_quatf(angle: angle, axis: SIMD3(0, 1, 0)))
            ))
        }
        let doorAngle: Float = 0.2
        openings.append(try transformed(
            MeshGeometry.bevelBox(size: SIMD3(0.8, 1.5, 0.22), bevel: 0.08, segments: 4),
            matrix(translation: SIMD3(sin(doorAngle) * 1.58, 1.4, cos(doorAngle) * 1.58), rotation: simd_quatf(angle: doorAngle, axis: SIMD3(0, 1, 0)))
        ))

        let glass = try transformed(
            MeshGeometry.cylinder(radiusTop: 0.95, radiusBottom: 0.95, height: lampHeight, radialSegments: 48, openEnded: true),
            matrix(translation: SIMD3(0, lampBase + lampHeight / 2, 0))
        )
        let roofProfile: [LatheProfilePoint] = [
            .init(radius: 1.28, y: 0, hard: true), .init(radius: 1.2, y: 0.12), .init(radius: 0.98, y: 0.42),
            .init(radius: 0.72, y: 0.72), .init(radius: 0.42, y: 0.98), .init(radius: 0.16, y: 1.18),
            .init(radius: 0.14, y: 1.25, hard: true), .init(radius: 0.0, y: 1.5),
        ]
        let roof = try transformed(
            MeshGeometry.lathe(profile: roofProfile, segments: 48, capBottom: true, capTop: true),
            matrix(translation: SIMD3(0, lampBase + lampHeight + 0.08, 0))
        )
        return Lighthouse(
            whiteBands: white, redBands: red, plinth: plinth, ironwork: try merged(iron), glass: glass, roof: roof,
            doors: try merged(openings), lampCenter: SIMD3(0, lampBase + 0.62, 0)
        )
    }

    /// A soft light cone along +X from the apex. UV.y runs 0 at the lamp to 1 at the far end.
    static func beam(length: Float, endRadius: Float, segments: Int = 40, rings: Int = 24) throws -> MeshGeometry {
        var vertices: [MeshVertex] = []
        var indices: [UInt32] = []
        for ring in 0...rings {
            let t = Float(ring) / Float(rings)
            let radius = 0.2 + endRadius * t
            for s in 0...segments {
                let a = Float(s) / Float(segments) * 2 * .pi
                let radial = SIMD3<Float>(0, cos(a), sin(a))
                vertices.append(MeshVertex(
                    position: SIMD3(t * length, 0, 0) + radial * radius, normal: radial,
                    textureCoordinate: SIMD2(Float(s) / Float(segments), t)
                ))
            }
        }
        let stride = UInt32(segments + 1)
        for ring in 0..<rings {
            for s in 0..<segments {
                let a = UInt32(ring) * stride + UInt32(s)
                indices += [a, a + 1, a + stride, a + 1, a + stride + 1, a + stride]
            }
        }
        return try MeshGeometry(vertices: vertices, indices: indices)
    }

    // MARK: Submarine (local origin at the hull center, bow toward +X)

    struct Submarine {
        let hull: MeshGeometry
        let tower: MeshGeometry
        let planes: MeshGeometry
        let hatches: MeshGeometry
        let periscopes: MeshGeometry
        let lights: MeshGeometry
        let propeller: MeshGeometry
        let propellerOrigin: SIMD3<Float>
        let bowLightPositions: [SIMD3<Float>]
    }

    static let hullLength: Float = 7.6
    static let hullRadius: Float = 0.86

    static func hullRadius(at x: Float) -> Float {
        let t = (x + hullLength / 2) / hullLength
        var r = hullRadius
        if t > 0.80 {
            let k = (t - 0.80) / 0.20
            r = hullRadius * max(0, 1 - k * k).squareRoot()
        }
        if t < 0.32 {
            let k = (0.32 - t) / 0.32
            r = hullRadius * (1 - 0.80 * k * k * (3 - 2 * k))
        }
        return r
    }

    static func submarine() throws -> Submarine {
        let samples = 72
        var profile: [LatheProfilePoint] = []
        for i in 0...samples {
            let s = Float(i) / Float(samples)
            let x = -hullLength / 2 + hullLength * (0.5 - 0.5 * cos(.pi * s))
            let r = i == samples ? 0 : max(hullRadius(at: x), 0.004)
            profile.append(.init(radius: r, y: x))
        }
        let lathe = try MeshGeometry.lathe(profile: profile, segments: 64, capBottom: true, capTop: true)
        let alongX = matrix(rotation: simd_quatf(angle: -.pi / 2, axis: SIMD3(0, 0, 1)))
        let hull = try tangents(scaledUV(transformed(lathe, alongX), SIMD2(5, 0.8)))

        let r = hullRadius
        let towerCenter = SIMD3<Float>(-0.35, r + 0.34, 0)
        let tower = try tangents(scaledUV(transformed(
            MeshGeometry.bevelBox(size: SIMD3(2.5, 1.0, 0.78), bevel: 0.3, segments: 6),
            matrix(translation: towerCenter)
        ), SIMD2(1.1, 1.1)))

        var planes: [MeshGeometry] = []
        for side: Float in [-1, 1] {
            planes.append(try transformed(
                MeshGeometry.bevelBox(size: SIMD3(0.85, 0.05, 0.62), bevel: 0.02, segments: 2),
                matrix(translation: SIMD3(0.25, r + 0.16, side * 0.7), rotation: simd_quatf(angle: side * 0.12, axis: SIMD3(1, 0, 0)))
            ))
        }
        let sternX = -hullLength / 2 + 0.55
        planes.append(try transformed(MeshGeometry.bevelBox(size: SIMD3(0.95, 1.7, 0.07), bevel: 0.03, segments: 2), matrix(translation: SIMD3(sternX, 0, 0))))
        planes.append(try transformed(MeshGeometry.bevelBox(size: SIMD3(0.95, 0.07, 2.0), bevel: 0.03, segments: 2), matrix(translation: SIMD3(sternX, 0, 0))))

        var hatches: [MeshGeometry] = []
        let towerTop = towerCenter.y + 0.5
        for x in [-0.75, 0.15] as [Float] {
            hatches.append(try transformed(
                MeshGeometry.cylinder(radiusTop: 0.27, radiusBottom: 0.3, height: 0.07, radialSegments: 32),
                matrix(translation: SIMD3(x, towerTop + 0.02, 0))
            ))
        }
        hatches.append(try transformed(
            MeshGeometry.cylinder(radiusTop: 0.3, radiusBottom: 0.33, height: 0.07, radialSegments: 32),
            matrix(translation: SIMD3(2.35, hullRadius(at: 2.35) - 0.02, 0))
        ))
        hatches.append(try transformed(
            MeshGeometry.torus(radius: 0.22, tube: 0.022, radialSegments: 8, tubularSegments: 32),
            matrix(translation: SIMD3(-0.75, towerTop + 0.06, 0), rotation: simd_quatf(angle: .pi / 2, axis: SIMD3(1, 0, 0)))
        ))

        var scopes: [MeshGeometry] = []
        scopes.append(try transformed(
            MeshGeometry.cylinder(radiusTop: 0.04, radiusBottom: 0.05, height: 2.9, radialSegments: 12),
            matrix(translation: SIMD3(0.65, towerTop + 1.4, 0))
        ))
        scopes.append(try transformed(
            MeshGeometry.cylinder(radiusTop: 0.03, radiusBottom: 0.04, height: 2.2, radialSegments: 12),
            matrix(translation: SIMD3(0.35, towerTop + 1.05, 0.12))
        ))
        scopes.append(try transformed(
            MeshGeometry.bevelBox(size: SIMD3(0.18, 0.12, 0.1), bevel: 0.03, segments: 2),
            matrix(translation: SIMD3(0.7, towerTop + 2.82, 0))
        ))
        scopes.append(try transformed(
            MeshGeometry.cylinder(radiusTop: 0.012, radiusBottom: 0.012, height: 1.3, radialSegments: 6),
            matrix(translation: SIMD3(-1.45, towerTop + 0.65, 0))
        ))

        // Cabin portholes (amber) on the tower sides and bow lamps.
        var lights: [MeshGeometry] = []
        for side: Float in [-1, 1] {
            for x in [-1.3, -0.75, -0.2, 0.35] as [Float] {
                lights.append(try transformed(
                    MeshGeometry.cylinder(radiusTop: 0.075, radiusBottom: 0.075, height: 0.04, radialSegments: 16),
                    matrix(translation: SIMD3(x, towerCenter.y, side * 0.395), rotation: simd_quatf(angle: .pi / 2, axis: SIMD3(1, 0, 0)))
                ))
            }
        }
        let bowX: Float = 3.0
        let bowR = hullRadius(at: bowX)
        var bowLights: [SIMD3<Float>] = []
        for side: Float in [-1, 1] {
            let y = bowR * 0.34
            let z = side * (bowR * bowR - y * y).squareRoot() * 0.98
            let position = SIMD3<Float>(bowX, y, z)
            bowLights.append(position)
            lights.append(try transformed(MeshGeometry.sphere(radius: 0.085, widthSegments: 16, heightSegments: 10), matrix(translation: position)))
        }

        // Propeller: hub, shaft and five pitched blades. It spins about X at `origin`.
        let origin = SIMD3<Float>(-hullLength / 2 - 0.12, 0, 0)
        var prop: [MeshGeometry] = [
            try transformed(MeshGeometry.sphere(radius: 0.13, widthSegments: 20, heightSegments: 12), matrix(scale: SIMD3(1.5, 1, 1))),
        ]
        for blade in 0..<5 {
            let around = simd_quatf(angle: Float(blade) * 2 * .pi / 5, axis: SIMD3(1, 0, 0))
            let pitch = simd_quatf(angle: 0.55, axis: SIMD3(0, 1, 0))
            let shape = matrix(rotation: around) * matrix(translation: SIMD3(0, 0.38, 0), rotation: pitch, scale: SIMD3(0.035, 0.34, 0.15))
            prop.append(try transformed(MeshGeometry.sphere(radius: 1, widthSegments: 20, heightSegments: 12), shape))
        }
        return Submarine(
            hull: hull, tower: tower, planes: try merged(planes), hatches: try merged(hatches), periscopes: try merged(scopes),
            lights: try merged(lights), propeller: try merged(prop), propellerOrigin: origin, bowLightPositions: bowLights
        )
    }

    // MARK: Water

    /// A flat grid so the water graph can displace vertices into waves.
    static func waterGrid(xRange: ClosedRange<Float>, zRange: ClosedRange<Float>, spacing: Float) throws -> MeshGeometry {
        let columns = Int((xRange.upperBound - xRange.lowerBound) / spacing) + 1
        let rows = Int((zRange.upperBound - zRange.lowerBound) / spacing) + 1
        var vertices: [MeshVertex] = []
        for row in 0..<rows {
            for column in 0..<columns {
                let x = xRange.lowerBound + Float(column) * spacing
                let z = zRange.lowerBound + Float(row) * spacing
                vertices.append(MeshVertex(position: SIMD3(x, 0, z), normal: SIMD3(0, 1, 0), textureCoordinate: SIMD2(x, z) * 0.1))
            }
        }
        var indices: [UInt32] = []
        for row in 0..<(rows - 1) {
            for column in 0..<(columns - 1) {
                let a = UInt32(row * columns + column)
                let b = a + 1
                let c = a + UInt32(columns)
                indices += [a, c, b, b, c, c + 1]
            }
        }
        return try MeshGeometry(vertices: vertices, indices: indices)
    }
}

private extension Float {
    func clamped(_ low: Float, _ high: Float) -> Float { Swift.min(Swift.max(self, low), high) }
}

// swift-tools-version: 6.2

import PackageDescription

let package = Package(
    name: "Frostfield",
    platforms: [
        .iOS("27.0"),
        .macOS("27.0"),
        .visionOS("27.0"),
    ],
    products: [
        .library(name: "Frostfield", targets: ["Frostfield"]),
        .library(name: "FrostfieldSwiftUI", targets: ["FrostfieldSwiftUI"]),
    ],
    targets: [
        .target(
            name: "Frostfield",
            resources: [
                .process("Triangle.metal"),
                .process("Scene.metal"),
                .process("Particles.metal"),
                .process("ColorGrade.metal"),
                .process("Shadows.metal"),
                .process("PhysicallyBased.metal"),
            ]
        ),
        .target(name: "FrostfieldSwiftUI", dependencies: ["Frostfield"]),
        .testTarget(name: "FrostfieldTests", dependencies: ["Frostfield"]),
    ],
    swiftLanguageModes: [.v6]
)

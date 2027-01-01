// swift-tools-version: 5.9

import PackageDescription

let package = Package(
    name: "SpektrafilmCore",
    platforms: [
        .iOS(.v17),
        .macOS(.v14),
    ],
    products: [
        .library(
            name: "SpektrafilmCore",
            targets: ["SpektrafilmCore"]
        ),
    ],
    targets: [
        .target(
            name: "SpektrafilmCore",
            // Copy each item individually: a top-level "Resources" folder inside an
            // iOS resource bundle makes codesign reject it ("bundle format unrecognized").
            resources: [
                .process("Resources/SpektrafilmShaders.metal"),
                .copy("Resources/filters"),
                .copy("Resources/arctic2026beta04_spectra.bin"),
                .copy("Resources/hanatos2025_spectra.bin"),
                .copy("Resources/profiles"),
                .copy("Resources/spectral_tables.json"),
            ]
        ),
        .testTarget(
            name: "SpektrafilmCoreTests",
            dependencies: ["SpektrafilmCore"],
            resources: [
                .copy("Fixtures"),
            ]
        ),
    ]
)

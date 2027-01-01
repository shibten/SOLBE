import SwiftUI
import SpektrafilmCore

struct EffectsTabView: View {
    @Bindable var viewModel: EditorViewModel

    private let filterFamilies: [InstrumentStrip<String>.Option] = [
        .init(id: "black_pro_mist", title: "Black Pro-Mist", tag: "TIFFEN", stripe: .indigo),
        .init(id: "pro_mist", title: "Pro-Mist", tag: "TIFFEN", stripe: .cyan),
        .init(id: "glimmerglass", title: "Glimmerglass", tag: "TIFFEN", stripe: .orange),
        .init(id: "cinebloom", title: "CineBloom", tag: "MOMENT", stripe: .pink),
    ]

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            diffusionFilterSection
            grainSection
            halationSection
            dirCouplersSection
        }
    }

    private var grainSection: some View {
        DarkroomSection(
            title: "Film Grain",
            isModified: viewModel.isGrainModified,
            onReset: { viewModel.resetGrainSection() }
        ) {
            DarkroomToggle(title: "Enable Grain", isOn: $viewModel.params.filmRender.grain.active)
            if viewModel.params.filmRender.grain.active {
                ExpertDisclosure(isModified: viewModel.isGrainExpertModified) {
                    DarkroomSlider(
                        title: "Particle Area (µm²)",
                        value: $viewModel.params.filmRender.grain.agxParticleAreaUM2,
                        range: 0.01...2.0,
                        defaultValue: 0.2,
                        unit: "µm²"
                    )
                    DarkroomToggle(title: "Sublayers", isOn: $viewModel.params.filmRender.grain.sublayersActive)
                }
            }
        }
    }

    private var halationSection: some View {
        DarkroomSection(
            title: "Halation & Scatter",
            systemImage: "sun.max",
            isModified: viewModel.isHalationModified,
            onReset: { viewModel.resetHalationSection() }
        ) {
            DarkroomToggle(title: "Enable Halation", isOn: $viewModel.params.filmRender.halation.active)
            if viewModel.params.filmRender.halation.active {
                ExpertDisclosure(isModified: viewModel.isHalationExpertModified) {
                    DarkroomSlider(
                        title: "Halation Amount",
                        value: $viewModel.params.filmRender.halation.halationAmount,
                        range: 0.0...3.0,
                        defaultValue: 1.0
                    )
                    DarkroomSlider(
                        title: "Halation Scale",
                        value: $viewModel.params.filmRender.halation.halationSpatialScale,
                        range: 0.1...3.0,
                        defaultValue: 1.0
                    )
                    DarkroomSlider(
                        title: "Scatter Amount",
                        value: $viewModel.params.filmRender.halation.scatterAmount,
                        range: 0.0...2.0,
                        defaultValue: 1.0
                    )
                    DarkroomSlider(
                        title: "Scatter Scale",
                        value: $viewModel.params.filmRender.halation.scatterSpatialScale,
                        range: 0.1...3.0,
                        defaultValue: 1.0
                    )
                    Group {
                        DarkroomSlider(
                            title: "Highlight Boost (EV)",
                            value: $viewModel.params.filmRender.halation.boostEV,
                            range: 0.0...4.0,
                            defaultValue: 0.0,
                            unit: "EV"
                        )
                        DarkroomSlider(
                            title: "Boost Range",
                            value: $viewModel.params.filmRender.halation.boostRange,
                            range: 0.05...1.0,
                            defaultValue: 0.3
                        )
                    }
                    .disabled(viewModel.sourceKind.isRAW)
                    .opacity(viewModel.sourceKind.isRAW ? 0.45 : 1)
                    if viewModel.sourceKind.isRAW {
                        Text("Halation highlight boost is disabled for RAW photos.")
                            .font(DarkroomFont.note)
                            .foregroundStyle(DarkroomTheme.textMuted)
                    }
                    DarkroomSlider(
                        title: "Highlight Protect (EV)",
                        value: $viewModel.params.filmRender.halation.protectEV,
                        range: 1.0...8.0,
                        defaultValue: 4.0,
                        unit: "EV"
                    )
                    DarkroomTripleSlider(
                        title: "Scatter Core (µm)",
                        x: $viewModel.params.filmRender.halation.scatterCoreUM.x,
                        y: $viewModel.params.filmRender.halation.scatterCoreUM.y,
                        z: $viewModel.params.filmRender.halation.scatterCoreUM.z,
                        labels: ("Red", "Green", "Blue"),
                        range: 0.1...10.0,
                        defaultValues: (2.2, 2.0, 1.6),
                        format: "%.1f"
                    )
                    DarkroomTripleSlider(
                        title: "Scatter Tail (µm)",
                        x: $viewModel.params.filmRender.halation.scatterTailUM.x,
                        y: $viewModel.params.filmRender.halation.scatterTailUM.y,
                        z: $viewModel.params.filmRender.halation.scatterTailUM.z,
                        labels: ("Red", "Green", "Blue"),
                        range: 0.5...30.0,
                        defaultValues: (9.3, 9.7, 9.1),
                        format: "%.1f"
                    )
                    DarkroomTripleSlider(
                        title: "Halation Sigma (µm)",
                        x: $viewModel.params.filmRender.halation.halationFirstSigmaUM.x,
                        y: $viewModel.params.filmRender.halation.halationFirstSigmaUM.y,
                        z: $viewModel.params.filmRender.halation.halationFirstSigmaUM.z,
                        labels: ("Red", "Green", "Blue"),
                        range: 5.0...180.0,
                        defaultValues: (65.0, 65.0, 65.0),
                        format: "%.1f"
                    )
                    DarkroomSlider(
                        title: "Bounces",
                        value: Binding(
                            get: { Double(viewModel.params.filmRender.halation.halationNBounces) },
                            set: { viewModel.params.filmRender.halation.halationNBounces = Int($0.rounded()) }
                        ),
                        range: 1...6,
                        step: 1,
                        defaultValue: 3,
                        format: "%.0f"
                    )
                    DarkroomSlider(
                        title: "Bounce Decay",
                        value: $viewModel.params.filmRender.halation.halationBounceDecay,
                        range: 0.1...0.9,
                        defaultValue: 0.5
                    )
                    DarkroomToggle(
                        title: "Renormalize",
                        isOn: $viewModel.params.filmRender.halation.halationRenormalize
                    )
                }
            }
        }
    }

    private var dirCouplersSection: some View {
        DarkroomSection(
            title: "DIR Couplers",
            systemImage: "drop.halffull",
            isModified: viewModel.isDirCouplersModified,
            onReset: { viewModel.resetDirCouplersSection() }
        ) {
            DarkroomToggle(title: "Enable DIR Couplers", isOn: $viewModel.params.filmRender.dirCouplers.active)
            if viewModel.params.filmRender.dirCouplers.active {
                ExpertDisclosure(isModified: viewModel.isDirCouplersExpertModified) {
                    DarkroomSlider(
                        title: "Coupler Amount",
                        value: $viewModel.params.filmRender.dirCouplers.amount,
                        range: 0.0...2.0,
                        defaultValue: 1.0
                    )
                    DarkroomSlider(
                        title: "Same-Layer Inhibition",
                        value: $viewModel.params.filmRender.dirCouplers.inhibitionSamelayer,
                        range: 0.0...2.0,
                        defaultValue: 1.0
                    )
                    DarkroomSlider(
                        title: "Inter-Layer Inhibition",
                        value: $viewModel.params.filmRender.dirCouplers.inhibitionInterlayer,
                        range: 0.0...2.0,
                        defaultValue: 1.0
                    )
                    DarkroomTripleSlider(
                        title: "Same-Layer Gamma (R/G/B)",
                        x: $viewModel.params.filmRender.dirCouplers.gammaSamelayerRGB.x,
                        y: $viewModel.params.filmRender.dirCouplers.gammaSamelayerRGB.y,
                        z: $viewModel.params.filmRender.dirCouplers.gammaSamelayerRGB.z,
                        labels: ("Red", "Green", "Blue"),
                        range: 0.0...1.0
                    )
                    DarkroomSlider(
                        title: "Diffusion Size (µm)",
                        value: $viewModel.params.filmRender.dirCouplers.diffusionSizeUM,
                        range: 0.0...100.0,
                        defaultValue: 20.0,
                        format: "%.1f",
                        unit: "µm"
                    )
                    DarkroomSlider(
                        title: "Diffusion Tail (µm)",
                        value: $viewModel.params.filmRender.dirCouplers.diffusionTailUM,
                        range: 0.0...500.0,
                        defaultValue: 200.0,
                        format: "%.0f",
                        unit: "µm"
                    )
                    DarkroomSlider(
                        title: "Tail Weight",
                        value: $viewModel.params.filmRender.dirCouplers.diffusionTailWeight,
                        range: 0.0...0.5,
                        defaultValue: 0.06
                    )
                }
            }
        }
    }

    private var diffusionFilterSection: some View {
        DarkroomSection(
            title: "Camera Diffusion Filter",
            systemImage: "camera.filters",
            isModified: viewModel.isCameraDiffusionModified,
            onReset: { viewModel.resetCameraDiffusionSection() },
            showTopDivider: false
        ) {
            let filter = viewModel.params.camera.diffusionFilter
            InstrumentStrip(options: filterFamilies, bypassTag: String(localized: "BYPASS"),
                            selected: filter.active ? filter.filterFamily : nil) { family in
                var updated = filter
                updated.active = family != nil
                if let family { updated.filterFamily = family }
                viewModel.params.camera.diffusionFilter = updated
            }
            if filter.active {
                ExpertDisclosure(isModified: viewModel.isCameraDiffusionExpertModified) {
                    DarkroomSlider(
                        title: "Filter Strength",
                        value: $viewModel.params.camera.diffusionFilter.strength,
                        range: 0.0...2.0,
                        defaultValue: 0.5
                    )
                    DarkroomSlider(
                        title: "Spatial Scale",
                        value: $viewModel.params.camera.diffusionFilter.spatialScale,
                        range: 0.2...3.0,
                        defaultValue: 1.0
                    )
                    DarkroomSlider(
                        title: "Halo Warmth",
                        value: $viewModel.params.camera.diffusionFilter.haloWarmth,
                        range: -1.5...1.5,
                        defaultValue: 0.0
                    )
                    DarkroomSlider(
                        title: "Core Intensity",
                        value: $viewModel.params.camera.diffusionFilter.coreIntensity,
                        range: 0.1...3.0,
                        defaultValue: 1.0
                    )
                    DarkroomSlider(
                        title: "Core Size",
                        value: $viewModel.params.camera.diffusionFilter.coreSize,
                        range: 0.1...3.0,
                        defaultValue: 1.0
                    )
                    DarkroomSlider(
                        title: "Halo Intensity",
                        value: $viewModel.params.camera.diffusionFilter.haloIntensity,
                        range: 0.1...3.0,
                        defaultValue: 1.0
                    )
                    DarkroomSlider(
                        title: "Halo Size",
                        value: $viewModel.params.camera.diffusionFilter.haloSize,
                        range: 0.1...3.0,
                        defaultValue: 1.0
                    )
                    DarkroomSlider(
                        title: "Bloom Intensity",
                        value: $viewModel.params.camera.diffusionFilter.bloomIntensity,
                        range: 0.1...3.0,
                        defaultValue: 1.0
                    )
                    DarkroomSlider(
                        title: "Bloom Size",
                        value: $viewModel.params.camera.diffusionFilter.bloomSize,
                        range: 0.1...3.0,
                        defaultValue: 1.0
                    )
                }
            }
        }
    }
}

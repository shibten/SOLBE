import SwiftUI
import SpektrafilmCore

struct EffectsTabView: View {
    @Environment(\.showAllAdjustments) private var showAll
    @Bindable var viewModel: EditorViewModel

    private let filterFamilies: [InstrumentStrip<String>.Option] = [
        .init(id: "black_pro_mist", title: "Black Pro-Mist", tag: "TIFFEN", stripe: .indigo),
        .init(id: "pro_mist", title: "Pro-Mist", tag: "TIFFEN", stripe: .cyan),
        .init(id: "glimmerglass", title: "Glimmerglass", tag: "TIFFEN", stripe: .orange),
        .init(id: "cinebloom", title: "CineBloom", tag: "MOMENT", stripe: .pink),
    ]

    var body: some View {
        VStack(alignment: .leading, spacing: DarkroomTheme.Spacing.section) {
            diffusionFilterSection
            grainSection
            halationSection
            dirCouplersSection
            if !showAll, viewModel.params.hasHiddenEffectsChanges(from: viewModel.baselineParamsForCurrentStocks()) {
                HiddenAdjustmentsNotice()
            }
        }
    }

    private var grainSection: some View {
        DarkroomSection(
            title: "Film Grain",
            isModified: viewModel.isGrainModified,
            onReset: { viewModel.resetGrainSection() },
            enabled: $viewModel.params.filmRender.grain.active
        ) {
            DarkroomSlider(
                title: "Particle Area (µm²)",
                value: $viewModel.params.filmRender.grain.agxParticleAreaUM2,
                range: 0.01...2.0,
                defaultValue: 0.2,
                unit: "µm²"
            )
            if showAll {
                ExpertDisclosure(isModified: viewModel.isGrainExpertModified) {
                    DarkroomToggle(title: "Sublayers", isOn: $viewModel.params.filmRender.grain.sublayersActive)
                }
            }
        }
    }

    private var halationSection: some View {
        DarkroomSection(
            title: "Halation & Scatter",
            isModified: viewModel.isHalationModified,
            onReset: { viewModel.resetHalationSection() },
            enabled: $viewModel.params.filmRender.halation.active
        ) {
            DarkroomSlider(
                title: "Halation Amount",
                value: $viewModel.params.filmRender.halation.halationAmount,
                range: 0.0...3.0,
                defaultValue: 1.0
            )
            DarkroomSlider(
                title: "Scatter Amount",
                value: $viewModel.params.filmRender.halation.scatterAmount,
                range: 0.0...2.0,
                defaultValue: 1.0
            )
            ExpertDisclosure(isModified: viewModel.isHalationExpertModified) {
                DarkroomSlider(
                    title: "Scatter Scale",
                    value: $viewModel.params.filmRender.halation.scatterSpatialScale,
                    range: 0.1...3.0,
                    defaultValue: 1.0
                )
                if showAll {
                    DarkroomSlider(
                        title: "Halation Scale",
                        value: $viewModel.params.filmRender.halation.halationSpatialScale,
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

    private func limit(_ dc: DirCouplersParams) -> Double {
        let p = viewModel.params
        return Couplers.amountLimit(dc, curves: p.film.data.densityCurves, exposure: p.film.data.logExposure,
                                    positive: p.film.isPositive)
    }

    private func limited(_ key: WritableKeyPath<DirCouplersParams, Double>) -> Binding<Double> {
        Binding { viewModel.params.filmRender.dirCouplers[keyPath: key] } set: { value in
            var dc = viewModel.params.filmRender.dirCouplers
            let old = dc[keyPath: key]
            dc[keyPath: key] = value
            if value > old && dc.amount > limit(dc) {
                var low = old, high = value
                for _ in 0..<16 {
                    let mid = (low + high) / 2
                    dc[keyPath: key] = mid
                    if dc.amount <= limit(dc) { low = mid } else { high = mid }
                }
                dc[keyPath: key] = low
            }
            viewModel.params.filmRender.dirCouplers = dc
        }
    }

    private var dirCouplersSection: some View {
        DarkroomSection(
            title: "DIR Couplers",
            isModified: viewModel.isDirCouplersModified,
            onReset: { viewModel.resetDirCouplersSection() },
            enabled: $viewModel.params.filmRender.dirCouplers.active
        ) {
            let dc = viewModel.params.filmRender.dirCouplers
            DarkroomSlider(
                title: "Inter-Layer Inhibition",
                value: limited(\.inhibitionInterlayer),
                range: 0.0...2.0,
                defaultValue: 1.0
            )
            ExpertDisclosure(isModified: viewModel.isDirCouplersExpertModified) {
                DarkroomSlider(
                    title: "Coupler Amount",
                    value: limited(\.amount),
                    range: 0.0...2.0,
                    defaultValue: 1.0
                )
                if showAll {
                    DarkroomSlider(
                        title: "Same-Layer Inhibition",
                        value: limited(\.inhibitionSamelayer),
                        range: 0.0...2.0,
                        defaultValue: 1.0
                    )
                    DarkroomTripleSlider(
                        title: "Same-Layer Gamma (R/G/B)",
                        x: limited(\.gammaSamelayerRGB.x),
                        y: limited(\.gammaSamelayerRGB.y),
                        z: limited(\.gammaSamelayerRGB.z),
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
            .overlay(alignment: .topTrailing) {
                if dc.amount + 0.0005 >= limit(dc) {
                    Text("Coupler limit reached").font(DarkroomFont.note).foregroundStyle(DarkroomTheme.accent)
                        .padding(.trailing, 24).frame(height: 42).allowsHitTesting(false)
                }
            }
        }
    }

    private var diffusionFilterSection: some View {
        DarkroomSection(
            title: "Camera Diffusion Filter",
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
                DarkroomSlider(
                    title: "Filter Strength",
                    value: $viewModel.params.camera.diffusionFilter.strength,
                    range: 0.0...2.0,
                    defaultValue: 0.5
                )
                ExpertDisclosure(isModified: viewModel.isCameraDiffusionExpertModified) {
                    DarkroomSlider(
                        title: "Spatial Scale",
                        value: $viewModel.params.camera.diffusionFilter.spatialScale,
                        range: 0.2...3.0,
                        defaultValue: 1.0
                    )
                    if showAll {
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
}

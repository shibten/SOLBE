import SwiftUI
import SpektrafilmCore

struct PrintTabView: View {
    @Bindable var viewModel: EditorViewModel
    @State private var isPreflashCollapsed = true

    private let illuminants = ["TH-KG3", "TH-KG3-L", "D50", "D55", "D65", "D75", "T", "K75P", "A", "E"]
    private let lutResolutions: [(value: Int, label: String)] = [
        (17, "17³"),
        (33, "33³"),
        (49, "49³"),
    ]
    private let filterFamilies: [(id: String, label: LocalizedStringKey)] = [
        ("black_pro_mist", "Black Pro-Mist"),
        ("pro_mist", "Pro-Mist"),
        ("glimmerglass", "Glimmerglass"),
        ("cinebloom", "CineBloom"),
    ]

    private var livePrintCurves: [[Double]] {
        let model = viewModel.params.print.data.densityCurvesModel
        if model.nLayers > 0 {
            return MorphCurves.applyPrintCurvesMorph(
                logExposure: viewModel.params.print.data.logExposure,
                densityCurvesModel: model,
                morphParams: viewModel.params.printRender.densityCurvesMorph,
                profileType: viewModel.params.print.info.type
            )
        }
        return viewModel.params.print.data.densityCurves
    }

    private var paperContrast: some View {
        VStack(alignment: .leading, spacing: 14) {
            DarkroomSlider(
                title: "Paper Contrast",
                value: $viewModel.params.printRender.densityCurvesMorph.gammaFactor,
                range: 0.4...2.0,
                defaultValue: 1.0
            )
            DarkroomSlider(
                title: "Fast Layer Gamma",
                value: $viewModel.params.printRender.densityCurvesMorph.gammaFactorFast,
                range: 0.4...2.0,
                defaultValue: 1.0,
                linkedPadActive: adjustingGamma
            )
            DarkroomSlider(
                title: "Slow Layer Gamma",
                value: $viewModel.params.printRender.densityCurvesMorph.gammaFactorSlow,
                range: 0.4...2.0,
                defaultValue: 1.0,
                linkedPadActive: adjustingGamma
            )
        }
    }

    @AppStorage("didUsePrintPad") private var didUsePrintPad = false
    @State private var adjustingColor = false
    @State private var adjustingGamma = false

    @ViewBuilder private var padHint: some View {
        if !didUsePrintPad {
            Label("Press and hold, then drag", systemImage: "hand.draw")
                .font(DarkroomFont.note)
                .foregroundStyle(DarkroomTheme.textSecondary)
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            if !viewModel.params.io.scanFilm {
                PrintPaperStripView(selectedStock: $viewModel.selectedPrintStock)

                padHint
                HStack(spacing: 10) {
                    let morph = viewModel.params.printRender.densityCurvesMorph
                    GammaPadView(
                        title: "GAMMA",
                        vertical: $viewModel.params.printRender.densityCurvesMorph.gammaFactorFast,
                        horizontal: $viewModel.params.printRender.densityCurvesMorph.gammaFactorSlow,
                        verticalLabel: "F",
                        horizontalLabel: "S",
                        readout: String(format: "F %.2f  S %.2f", morph.gammaFactorFast, morph.gammaFactorSlow),
                        scale: .paper,
                        logExposure: viewModel.params.print.data.logExposure,
                        densityCurves: livePrintCurves,
                        onEditing: { editing in
                            adjustingGamma = editing
                            if !editing { didUsePrintPad = true }
                        }
                    )
                    FilterShiftControls(viewModel: viewModel, adjustingColor: $adjustingColor, part: .pad)
                }
            }

            if viewModel.params.io.scanFilm {
                DarkroomSection(
                    title: "Digital Scan Active",
                    showTopDivider: false
                ) {
                    Text("Enlarger and print paper simulation are bypassed. Change mode in the Film tab.")
                        .font(DarkroomFont.note)
                        .foregroundStyle(DarkroomTheme.textSecondary)
                }
            }

            if !viewModel.params.io.scanFilm {
                DarkroomSection(
                    title: "Dichroic Filtration",
                    isModified: viewModel.isPrintFiltrationModified,
                    onReset: { viewModel.resetPrintFiltrationSection() }
                ) {
                    FilterShiftControls(viewModel: viewModel, adjustingColor: $adjustingColor, part: .sliders)
                    ExpertDisclosure(isModified: viewModel.isPrintFiltrationExpertModified) {
                        DarkroomPickerRow(title: "Enlarger Illuminant", selection: $viewModel.enlargerIlluminant) {
                            ForEach(illuminants, id: \.self) { ill in
                                Text(ill).tag(ill)
                            }
                        }
                        DarkroomToggle(
                            title: "Database Neutral Filters",
                            isOn: $viewModel.params.settings.neutralPrintFiltersFromDatabase
                        )
                        if !viewModel.params.settings.neutralPrintFiltersFromDatabase {
                            DarkroomSlider(
                                title: "Cyan Neutral (C)",
                                value: $viewModel.params.enlarger.cFilterNeutral,
                                range: 0...150,
                                step: 1,
                                format: "%.0f"
                            )
                            DarkroomSlider(
                                title: "Magenta Neutral (M)",
                                value: $viewModel.params.enlarger.mFilterNeutral,
                                range: 0...150,
                                step: 1,
                                format: "%.0f"
                            )
                            DarkroomSlider(
                                title: "Yellow Neutral (Y)",
                                value: $viewModel.params.enlarger.yFilterNeutral,
                                range: 0...150,
                                step: 1,
                                format: "%.0f"
                            )
                        }
                    }
                }

                DarkroomSection(
                    title: "Print Exposure",
                    systemImage: "lightbulb.max",
                    isModified: viewModel.isPrintExposureModified,
                    onReset: { viewModel.resetPrintExposureSection() }
                ) {
                    DarkroomSlider(
                        title: "Print Exposure",
                        value: $viewModel.params.enlarger.printExposure,
                        range: 0.1...4.0,
                        defaultValue: 1.0
                    )
                    paperContrast
                    ExpertDisclosure(isModified: viewModel.isPrintExposureExpertModified) {
                        DarkroomToggle(
                            title: "Exposure Compensation",
                            isOn: $viewModel.params.enlarger.printExposureCompensation
                        )
                        DarkroomToggle(
                            title: "Normalize Exposure",
                            isOn: $viewModel.params.enlarger.normalizePrintExposure
                        )
                    }
                }

                DarkroomSection(
                    title: "Print Glare",
                    systemImage: "sparkles",
                    isModified: viewModel.isPrintGlareAndOpticsModified,
                    onReset: { viewModel.resetPrintGlareAndOpticsSection() }
                ) {
                    DarkroomToggle(title: "Enable Glare", isOn: $viewModel.params.printRender.glare.active)
                    if viewModel.params.printRender.glare.active {
                        ExpertDisclosure(isModified: viewModel.isPrintGlareExpertModified) {
                            DarkroomSlider(
                                title: "Glare Percent",
                                value: $viewModel.params.printRender.glare.percent,
                                range: 0.0...0.3,
                                defaultValue: 0.03
                            )
                            DarkroomSlider(
                                title: "Glare Roughness",
                                value: $viewModel.params.printRender.glare.roughness,
                                range: 0.0...2.0,
                                defaultValue: 0.7
                            )
                            DarkroomSlider(
                                title: "Glare Blur",
                                value: $viewModel.params.printRender.glare.blur,
                                range: 0.0...3.0,
                                defaultValue: 0.5
                            )
                            Text("Print Curve Morph")
                                .font(DarkroomFont.section)
                                .foregroundStyle(DarkroomTheme.textSecondary)
                            DarkroomToggle(
                                title: "Enable Curve Morph",
                                isOn: $viewModel.params.printRender.densityCurvesMorph.active
                            )
                            if viewModel.params.printRender.densityCurvesMorph.active {
                                DarkroomSlider(
                                    title: "Red Gamma",
                                    value: $viewModel.params.printRender.densityCurvesMorph.gammaFactorRed,
                                    range: 0.4...2.0,
                                    defaultValue: 1.0
                                )
                                DarkroomSlider(
                                    title: "Green Gamma",
                                    value: $viewModel.params.printRender.densityCurvesMorph.gammaFactorGreen,
                                    range: 0.4...2.0,
                                    defaultValue: 1.0
                                )
                                DarkroomSlider(
                                    title: "Blue Gamma",
                                    value: $viewModel.params.printRender.densityCurvesMorph.gammaFactorBlue,
                                    range: 0.4...2.0,
                                    defaultValue: 1.0
                                )
                                DarkroomSlider(
                                    title: "Developer Exhaustion",
                                    value: $viewModel.params.printRender.densityCurvesMorph.developerExhaustion,
                                    range: 0.0...1.0,
                                    defaultValue: 0.0
                                )
                            }

                            Divider().overlay(DarkroomTheme.border)

                            Text("Enlarger Diffusion Filter")
                                .font(DarkroomFont.section)
                                .foregroundStyle(DarkroomTheme.textSecondary)
                            DarkroomToggle(
                                title: "Enable Diffusion Filter",
                                isOn: $viewModel.params.enlarger.diffusionFilter.active
                            )
                            if viewModel.params.enlarger.diffusionFilter.active {
                                DarkroomPickerRow(title: "Filter Family", selection: $viewModel.params.enlarger.diffusionFilter.filterFamily) {
                                    ForEach(filterFamilies, id: \.id) { fam in
                                        Text(fam.label).tag(fam.id)
                                    }
                                }
                                DarkroomSlider(
                                    title: "Filter Strength",
                                    value: $viewModel.params.enlarger.diffusionFilter.strength,
                                    range: 0.0...2.0,
                                    defaultValue: 0.5
                                )
                                DarkroomSlider(
                                    title: "Spatial Scale",
                                    value: $viewModel.params.enlarger.diffusionFilter.spatialScale,
                                    range: 0.2...3.0,
                                    defaultValue: 1.0
                                )
                                DarkroomSlider(
                                    title: "Halo Warmth",
                                    value: $viewModel.params.enlarger.diffusionFilter.haloWarmth,
                                    range: -1.5...1.5,
                                    defaultValue: 0.0
                                )
                            }

                            Divider().overlay(DarkroomTheme.border)

                            DarkroomSlider(
                                title: "Enlarger Lens Blur (µm)",
                                value: $viewModel.params.enlarger.lensBlurUM,
                                range: 0.0...30.0,
                                defaultValue: EnlargerParams.referenceLensBlurUM
                            )
                            DarkroomSlider(
                                title: "Paper Blur (µm)",
                                value: $viewModel.params.enlarger.paperBlurUM,
                                range: 0.0...30.0,
                                defaultValue: EnlargerParams.referencePaperBlurUM
                            )
                            HStack {
                                Text("LUT Resolution")
                                    .font(.system(size: 13))
                                    .foregroundStyle(DarkroomTheme.textPrimary)
                                Spacer()
                                DarkroomSegmentedPicker(
                                    options: lutResolutions,
                                    selection: $viewModel.params.settings.lutResolution
                                )
                                .frame(maxWidth: 165)
                            }
                        }
                    }
                }

                DarkroomSection(
                    title: "Preflash",
                    systemImage: "flashlight.on.fill",
                    isModified: viewModel.isPrintPreflashModified,
                    onReset: { viewModel.resetPrintPreflashSection() },
                    isCollapsed: $isPreflashCollapsed
                ) {
                    DarkroomSlider(
                        title: "Preflash Exposure",
                        value: $viewModel.params.enlarger.preflashExposure,
                        range: 0.0...0.5,
                        defaultValue: 0.0
                    )
                    if viewModel.params.enlarger.preflashExposure > 0 {
                        DarkroomSlider(
                            title: "Preflash Y Shift",
                            value: $viewModel.params.enlarger.preflashYFilterShift,
                            range: -100...100,
                            step: 1,
                            defaultValue: 0.0,
                            format: "%.0f"
                        )
                        DarkroomSlider(
                            title: "Preflash M Shift",
                            value: $viewModel.params.enlarger.preflashMFilterShift,
                            range: -100...100,
                            step: 1,
                            defaultValue: 0.0,
                            format: "%.0f"
                        )
                    }
                }
            }
        }
    }
}

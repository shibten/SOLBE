import SwiftUI
import SpektrafilmCore

struct FilmTabView: View {
    @Environment(\.showAllAdjustments) private var showAll
    @Bindable var viewModel: EditorViewModel
    @State private var isOpticsCollapsed = true
    @State private var isUVCollapsed = true
    @State private var isIRCollapsed = true
    @State private var isInputGamutCollapsed = true

    private let filmFormats: [(value: Double, label: String)] = [
        (8, "8"),
        (16, "16"),
        (35, "35"),
        (60, "60"),
        (120, "120"),
    ]

    var body: some View {
        VStack(alignment: .leading, spacing: DarkroomTheme.Spacing.section) {
            FilmStockStripView(selectedStock: $viewModel.selectedFilmStock)

            if viewModel.bypassFilmSimulation {
                VStack(alignment: .leading, spacing: 6) {
                    Text("Film simulation is off.")
                        .font(.system(size: 12.5, weight: .medium))
                        .foregroundStyle(DarkroomTheme.textPrimary)
                    Text("SOLBE film, print, and scanner stages are bypassed. You can still adjust RAW settings and apply Lens Emulation (bokeh & depth).")
                        .font(.system(size: 11.5))
                        .foregroundStyle(DarkroomTheme.textSecondary)
                }
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(DarkroomTheme.card, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                        .strokeBorder(DarkroomTheme.border, lineWidth: 0.5)
                )
            } else {
                DarkroomSection(
                    title: "Exposure & Format",
                    isModified: viewModel.isFilmExposureModified,
                    onReset: { viewModel.resetFilmExposureSection() }
                ) {
                    VStack(alignment: .leading, spacing: DarkroomTheme.Spacing.label) {
                        Text("Film Format")
                            .font(DarkroomFont.item)
                            .foregroundStyle(DarkroomTheme.textPrimary.opacity(0.9))
                        DarkroomSegmentedPicker(
                            options: filmFormats,
                            selection: $viewModel.params.camera.filmFormatMM
                        )
                    }
                    .padding(.bottom, DarkroomTheme.Spacing.item - DarkroomTheme.Spacing.slider)
                    VStack(alignment: .leading, spacing: DarkroomTheme.Spacing.label) {
                        Text("Aspect Ratio")
                            .font(DarkroomFont.item)
                            .foregroundStyle(DarkroomTheme.textPrimary.opacity(0.9))
                        DarkroomSegmentedPicker(
                            options: FilmAspectRatio.allCases.map { (value: Optional($0), label: $0.rawValue) },
                            selection: $viewModel.params.io.filmAspectRatio
                        )
                        .accessibilityLabel("Aspect Ratio")
                    }
                    DarkroomToggle(
                        title: viewModel.params.film.isPositive ? "Digital Slide Scan" : "Digital Negative Scan",
                        isOn: Binding(
                            get: { viewModel.params.io.scanFilm },
                            set: { enabled in
                                var updated = viewModel.params
                                updated.setDigitalScan(enabled)
                                viewModel.params = updated
                            }
                        )
                    )
                    .padding(.top, DarkroomTheme.Spacing.scanTop)
                    .padding(.bottom, DarkroomTheme.Spacing.scanBottom)
                    .disabled(viewModel.params.film.isPositive)
                    .opacity(viewModel.params.film.isPositive ? 0.5 : 1.0)

                    DarkroomSlider(
                        title: "Camera Exposure (EV)",
                        value: $viewModel.params.camera.exposureCompensationEV,
                        range: -5.0...5.0,
                        step: 0.05,
                        defaultValue: 0.0,
                        unit: "EV"
                    )

                    DarkroomSlider(
                        title: "Density Curve Gamma",
                        value: $viewModel.params.filmRender.densityCurveGamma,
                        range: 0.4...2.0,
                        defaultValue: 1.0
                    )
                }

            }
            if !viewModel.bypassFilmSimulation && showAll {
                DarkroomSection(
                    title: "Optics & Spectral",
                    isModified: viewModel.isFilmOpticsModified,
                    onReset: { viewModel.resetFilmOpticsSection() },
                    isCollapsed: $isOpticsCollapsed
                ) {
                    DarkroomSlider(
                        title: "Camera Lens Blur (µm)",
                        value: $viewModel.params.camera.lensBlurUM,
                        range: 0.0...30.0,
                        defaultValue: 0.0,
                        format: "%.1f",
                        unit: "µm"
                    )

                    DarkroomPickerRow(title: "Spectral Upsampling", selection: $viewModel.params.settings.rgbToRawMethod, fitSelection: true) {
                        Text("Hanatos 2025").tag("hanatos2025")
                        Text("Arctic 2026 (beta)").tag("arctic2026beta04")
                        Text("Mallett 2019").tag("mallett2019")
                    }
                }

                DarkroomSection(
                    title: "UV Cut Filter",
                    isModified: viewModel.params.camera.filterUV != CameraParams().filterUV,
                    onReset: { viewModel.params.camera.filterUV = CameraParams().filterUV },
                    isCollapsed: $isUVCollapsed
                ) {
                    DarkroomSlider(
                        title: "Cut Strength",
                        value: $viewModel.params.camera.filterUV.x,
                        range: 0.0...1.0,
                        defaultValue: 0.0
                    )
                    DarkroomSlider(
                        title: "Cutoff (nm)",
                        value: $viewModel.params.camera.filterUV.y,
                        range: 380...450,
                        step: 1,
                        defaultValue: 410,
                        format: "%.0f",
                        unit: "nm"
                    )
                    DarkroomSlider(
                        title: "Slope (nm)",
                        value: $viewModel.params.camera.filterUV.z,
                        range: 1...30,
                        step: 0.5,
                        defaultValue: 8.0,
                        format: "%.1f",
                        unit: "nm"
                    )
                }

                DarkroomSection(
                    title: "IR Cut Filter",
                    isModified: viewModel.params.camera.filterIR != CameraParams().filterIR,
                    onReset: { viewModel.params.camera.filterIR = CameraParams().filterIR },
                    isCollapsed: $isIRCollapsed
                ) {
                    DarkroomSlider(
                        title: "Cut Strength",
                        value: $viewModel.params.camera.filterIR.x,
                        range: 0.0...1.0,
                        defaultValue: 0.0
                    )
                    DarkroomSlider(
                        title: "Cutoff (nm)",
                        value: $viewModel.params.camera.filterIR.y,
                        range: 620...750,
                        step: 1,
                        defaultValue: 675,
                        format: "%.0f",
                        unit: "nm"
                    )
                    DarkroomSlider(
                        title: "Slope (nm)",
                        value: $viewModel.params.camera.filterIR.z,
                        range: 1...40,
                        step: 0.5,
                        defaultValue: 15.0,
                        format: "%.1f",
                        unit: "nm"
                    )
                }

                DarkroomSection(
                    title: "Input Gamut Compression",
                    isModified: viewModel.params.io.inputGamutCompress != InputGamutCompressSpec(),
                    onReset: { viewModel.params.io.inputGamutCompress = InputGamutCompressSpec() },
                    isCollapsed: $isInputGamutCollapsed
                ) {
                    DarkroomToggle(
                        title: "Active",
                        isOn: $viewModel.params.io.inputGamutCompress.active
                    )
                    if viewModel.params.io.inputGamutCompress.active {
                        DarkroomPickerRow(title: "Algorithm", selection: $viewModel.params.io.inputGamutCompress.algorithm) {
                            Text("CIE xy").tag("xy")
                            Text("OKLCh").tag("oklch")
                        }
                        DarkroomSlider(
                            title: "Threshold",
                            value: Binding(
                                get: { viewModel.params.io.inputGamutCompress.knee.x },
                                set: { newVal in
                                    viewModel.params.io.inputGamutCompress.knee.x = newVal
                                    if viewModel.params.io.inputGamutCompress.knee.y < newVal + 0.05 {
                                        viewModel.params.io.inputGamutCompress.knee.y = min(2.0, newVal + 0.05)
                                    }
                                }
                            ),
                            range: 0.0...0.95,
                            defaultValue: 0.0
                        )
                        DarkroomSlider(
                            title: "Limit",
                            value: Binding(
                                get: { viewModel.params.io.inputGamutCompress.knee.y },
                                set: { newVal in
                                    viewModel.params.io.inputGamutCompress.knee.y = newVal
                                    if viewModel.params.io.inputGamutCompress.knee.x > newVal - 0.05 {
                                        viewModel.params.io.inputGamutCompress.knee.x = max(0.0, newVal - 0.05)
                                    }
                                }
                            ),
                            range: 0.5...2.0,
                            defaultValue: 1.0
                        )
                        DarkroomSlider(
                            title: "Power",
                            value: $viewModel.params.io.inputGamutCompress.knee.z,
                            range: 1.0...12.0,
                            defaultValue: 6.0,
                            format: "%.1f"
                        )
                    }
                }
            } else if !viewModel.bypassFilmSimulation, viewModel.params.hasHiddenFilmChanges(from: viewModel.baselineParamsForCurrentStocks()) {
                HiddenAdjustmentsNotice()
            }
        }
    }
}

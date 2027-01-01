import SwiftUI
import SpektrafilmCore

struct ScannerTabView: View {
    @Bindable var viewModel: EditorViewModel
    @State private var isGamutCollapsed = true
    @State private var adjustingColor = false
    @State private var adjustingGamma = false
    @AppStorage("didUsePrintPad") private var didUsePrintPad = false

    /// Only the spaces the exporter can write, so the preview always matches the export.
    private let colorSpaceOptions: [(value: String, label: String)] = ExportColorSpace.allCases.map { ($0.rawValue, $0.rawValue) }

    private let outputCompressAlgos: [(id: String, label: LocalizedStringKey)] = [
        ("oklch", "OKLCh"),
        ("oklrab", "OKLrAB"),
        ("jzazbz", "JzAzBz"),
        ("cam16ucs", "CAM16-UCS"),
        ("aces_rgc", "ACES RGC"),
        ("off", "Off"),
    ]

    private let models: [InstrumentStrip<ScannerModel>.Option] = [
        .init(id: .hs1800, title: "HS-1800", tag: "NORITSU", stripe: .orange),
        .init(id: .sp3000, title: "SP-3000", tag: "FUJIFILM", stripe: .mint),
        .init(id: .flextightX5, title: "X5", tag: "FLEXTIGHT", stripe: .cyan),
        .init(id: .drum, title: "DRUM", tag: "PMT", stripe: .pink),
    ]

    private func gammaRatio(_ channel: Int) -> Binding<Double> {
        let film = viewModel.params.film
        let reference = viewModel.params.scanner.referenceGamma(film: film)[channel]
        return Binding(
            get: { viewModel.params.scanner.negativeGamma(film: film)[channel] / reference },
            set: { viewModel.params.scanner.setNegativeGamma($0 * reference, channel: channel, film: film) }
        )
    }

    /// Red against blue moves shadow and highlight casts apart. Green keeps its own slider.
    private var gammaPad: some View {
        let film = viewModel.params.film
        // Slides are not inverted, so the pad rests at neutral and ignores touches.
        let active = film.isNegative
        let neutral = SIMD3<Double>(repeating: 1)
        let gamma = active ? viewModel.params.scanner.negativeGamma(film: film) : neutral
        let reference = active ? viewModel.params.scanner.referenceGamma(film: film) : neutral
        return GammaPadView(
            title: "R / B GAMMA",
            vertical: active ? gammaRatio(0) : .constant(1),
            horizontal: active ? gammaRatio(2) : .constant(1),
            verticalLabel: "R",
            horizontalLabel: "B",
            readout: String(format: "R %.2f  B %.2f", gamma.x, gamma.z),
            scale: .negative,
            logExposure: film.data.logExposure,
            densityCurves: film.data.densityCurves.map { row in
                row.indices.map { $0 < 3 ? row[$0] * reference[$0] / gamma[$0] : row[$0] }
            },
            onEditing: { editing in
                adjustingGamma = editing
                if !editing { didUsePrintPad = true }
            }
        )
        .disabled(!active)
        .allowsHitTesting(active)
        .opacity(active ? 1 : 0.5)
    }

    private func gammaSlider(_ title: LocalizedStringKey, channel: Int) -> some View {
        let film = viewModel.params.film
        return DarkroomSlider(
            title: title,
            value: Binding(
                get: { viewModel.params.scanner.negativeGamma(film: film)[channel] },
                set: { viewModel.params.scanner.setNegativeGamma($0, channel: channel, film: film) }
            ),
            range: ScannerParams.negativeGammaRange,
            defaultValue: viewModel.params.scanner.referenceGamma(film: film)[channel],
            format: "%.2f",
            linkedPadActive: adjustingGamma && channel != 1
        )
    }

    private func levelSlider(
        _ title: LocalizedStringKey, shift: Binding<Double?>, initial: Double?, range: ClosedRange<Double>
    ) -> some View {
        let value = Binding<Double>(
            get: { shift.wrappedValue ?? initial ?? 0 },
            set: { position in
                // Zero is a deliberate override even on a print whose starting position is zero.
                if position == initial && position != 0 {
                    shift.wrappedValue = nil
                } else if abs(position) < 0.005 {
                    shift.wrappedValue = 0
                } else {
                    shift.wrappedValue = position
                }
            }
        )
        // A flat tone curve or high gamma can put the starting position beyond the usual range.
        let start = initial ?? 0
        return DarkroomSlider(
            title: title, value: value, range: min(range.lowerBound, start)...max(range.upperBound, start), defaultValue: initial,
            format: "%+.2f", onReset: { shift.wrappedValue = nil }
        )
        .disabled(initial == nil || viewModel.bypassFilmSimulation)
        .opacity(initial == nil ? 0.5 : 1)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            DarkroomSection(title: "Scanner Model", showTopDivider: false) {
                let params = viewModel.params
                InstrumentStrip(options: models, bypassTag: String(localized: "Print path"),
                                bypassDisabled: params.io.scanFilm,
                                selected: !params.io.scanFilm && params.scanner.isBypassed ? nil : params.scanner.scannerModel) { model in
                    var updated = viewModel.params
                    if let model {
                        updated.scanner.applyProfileDefaults(for: model)
                    } else {
                        updated.scanner.optics = ScannerParams().optics
                    }
                    viewModel.params = updated
                }
                if params.io.scanFilm {
                    Text("Direct scans require a scanner. None is available for prints.")
                        .font(DarkroomFont.note).foregroundStyle(DarkroomTheme.textSecondary)
                }
            }

            DarkroomSection(title: "Output Color Space") {
                DarkroomSegmentedPicker(
                    options: colorSpaceOptions,
                    selection: $viewModel.params.io.outputColorSpace
                )
            }

            if viewModel.params.io.scanFilm {
                DarkroomSection(
                    title: "Color",
                    systemImage: "paintpalette",
                    isModified: viewModel.isScannerColorModified,
                    onReset: { viewModel.resetScannerColorSection() }
                ) {
                    if !didUsePrintPad {
                        Label("Press and hold, then drag", systemImage: "hand.draw")
                            .font(DarkroomFont.note)
                            .foregroundStyle(DarkroomTheme.textSecondary)
                    }
                    let showsGammaPad = !viewModel.params.film.isBW
                    HStack(spacing: 10) {
                        if showsGammaPad { gammaPad }
                        FilterShiftControls(viewModel: viewModel, adjustingColor: $adjustingColor, part: .pad)
                            .frame(maxWidth: showsGammaPad ? .infinity : 180)
                    }
                    FilterShiftControls(viewModel: viewModel, adjustingColor: $adjustingColor, part: .sliders)
                    if viewModel.params.film.isNegative {
                        if viewModel.params.film.isBW {
                            gammaSlider("Gamma", channel: 1)
                        } else {
                            ExpertDisclosure(isModified: viewModel.isScannerColorExpertModified) {
                                gammaSlider("Red Gamma", channel: 0)
                                gammaSlider("Green Gamma", channel: 1)
                                gammaSlider("Blue Gamma", channel: 2)
                            }
                        }
                    }
                }
            }

            DarkroomSection(
                title: "Tone & Balance",
                systemImage: "slider.vertical.3",
                isModified: viewModel.isScannerToneModified,
                onReset: { viewModel.resetScannerToneSection() }
            ) {
                let toneDisabled = !viewModel.params.io.scanFilm || viewModel.params.film.isPositive
                if toneDisabled {
                    Text("Tone contrast is available for direct negative scans.")
                        .font(DarkroomFont.note).foregroundStyle(DarkroomTheme.textSecondary)
                }
                DarkroomSlider(
                    title: "Tone Contrast",
                    value: $viewModel.params.scanner.toneContrast,
                    range: 0.0...3.0,
                    defaultValue: 1.0
                )
                .disabled(toneDisabled)
                .opacity(toneDisabled ? 0.5 : 1.0)

                let defaults = viewModel.levelEndpoints.map { viewModel.params.scanner.defaultLevelShifts(for: $0) }
                levelSlider("White Level", shift: $viewModel.params.scanner.whiteLevelShift,
                            initial: defaults?.white, range: -0.20...0.20)
                levelSlider("Black Level", shift: $viewModel.params.scanner.blackLevelShift,
                            initial: defaults?.black, range: -0.10...0.15)
            }

            DarkroomSection(
                title: "Optics & Sharpening",
                systemImage: "viewfinder",
                isModified: viewModel.isScannerOpticsModified,
                onReset: { viewModel.resetScannerOpticsSection() }
            ) {
                let spec = viewModel.params.defaultScannerOptics
                DarkroomToggle(
                    title: "Chroma NR (Grain Control)",
                    isOn: $viewModel.params.scanner.chromaNREnabled
                )
                if viewModel.params.scanner.chromaNREnabled {
                    DarkroomSlider(
                        title: "Chroma NR Amount",
                        value: $viewModel.params.scanner.chromaNRAmount,
                        range: 0.0...1.0,
                        defaultValue: spec.chromaNRAmount
                    )
                    DarkroomSlider(
                        title: "Chroma NR Sigma (µm)",
                        value: $viewModel.params.scanner.chromaNRSigmaUM,
                        range: 1.0...40.0,
                        defaultValue: spec.chromaNRSigmaUM
                    )
                }
                DarkroomToggle(
                    title: "Unsharp Mask (Luma)",
                    isOn: $viewModel.params.scanner.unsharpMaskEnabled
                )
                if viewModel.params.scanner.unsharpMaskEnabled {
                    DarkroomSlider(
                        title: "USM Sigma (µm)",
                        value: $viewModel.params.scanner.unsharpMaskSigmaUM,
                        range: 0.5...20.0,
                        defaultValue: spec.unsharpMaskSigmaUM
                    )
                    DarkroomSlider(
                        title: "USM Amount",
                        value: $viewModel.params.scanner.unsharpMaskAmount,
                        range: 0.0...2.0,
                        defaultValue: spec.unsharpMaskAmount
                    )
                }
                DarkroomSlider(
                    title: "Scanner Lens Blur (µm)",
                    value: $viewModel.params.scanner.lensBlurUM,
                    range: 0.0...20.0,
                    defaultValue: spec.lensBlurUM
                )
            }

            DarkroomSection(
                title: "Output Gamut Compression",
                systemImage: "cube.transparent",
                isModified: viewModel.isScannerGamutModified,
                onReset: { viewModel.resetScannerGamutSection() },
                isCollapsed: $isGamutCollapsed
            ) {
                DarkroomPickerRow(title: "Algorithm", selection: $viewModel.params.io.outputGamutCompress.algorithm) {
                    ForEach(outputCompressAlgos, id: \.id) { algo in
                        Text(algo.label).tag(algo.id)
                    }
                }

                if viewModel.params.io.outputGamutCompress.active {
                    DarkroomSlider(
                        title: "Threshold",
                        value: Binding(
                            get: { viewModel.params.io.outputGamutCompress.knee.x },
                            set: { newVal in
                                viewModel.params.io.outputGamutCompress.knee.x = newVal
                                if viewModel.params.io.outputGamutCompress.knee.y < newVal + 0.05 {
                                    viewModel.params.io.outputGamutCompress.knee.y = min(2.0, newVal + 0.05)
                                }
                            }
                        ),
                        range: 0.0...0.95,
                        defaultValue: 0.0
                    )
                    DarkroomSlider(
                        title: "Limit",
                        value: Binding(
                            get: { viewModel.params.io.outputGamutCompress.knee.y },
                            set: { newVal in
                                viewModel.params.io.outputGamutCompress.knee.y = newVal
                                if viewModel.params.io.outputGamutCompress.knee.x > newVal - 0.05 {
                                    viewModel.params.io.outputGamutCompress.knee.x = max(0.0, newVal - 0.05)
                                }
                            }
                        ),
                        range: 0.5...2.0,
                        defaultValue: 1.0
                    )
                    DarkroomSlider(
                        title: "Power",
                        value: $viewModel.params.io.outputGamutCompress.knee.z,
                        range: 1.0...12.0,
                        defaultValue: 6.0,
                        format: "%.1f"
                    )

                    if viewModel.params.io.outputGamutCompress.algorithm != "aces_rgc" {
                        DarkroomToggle(
                            title: "Lightness Compression",
                            isOn: Binding(
                                get: { viewModel.params.io.outputGamutCompress.lightnessCompression != nil },
                                set: { enabled in
                                    viewModel.params.io.outputGamutCompress.lightnessCompression = enabled
                                        ? SIMD3(0.7, 1.0, 2.2)
                                        : nil
                                }
                            )
                        )
                        if viewModel.params.io.outputGamutCompress.lightnessCompression != nil {
                            DarkroomSlider(
                                title: "Threshold",
                                value: Binding(
                                    get: { viewModel.params.io.outputGamutCompress.lightnessCompression?.x ?? 0.7 },
                                    set: { newVal in
                                        var lc = viewModel.params.io.outputGamutCompress.lightnessCompression ?? SIMD3(0.7, 1.0, 2.2)
                                        lc.x = newVal
                                        if lc.y < newVal + 0.05 {
                                            lc.y = min(2.0, newVal + 0.05)
                                        }
                                        viewModel.params.io.outputGamutCompress.lightnessCompression = lc
                                    }
                                ),
                                range: 0.0...0.95,
                                defaultValue: 0.7
                            )
                            DarkroomSlider(
                                title: "Limit",
                                value: Binding(
                                    get: { viewModel.params.io.outputGamutCompress.lightnessCompression?.y ?? 1.0 },
                                    set: { newVal in
                                        var lc = viewModel.params.io.outputGamutCompress.lightnessCompression ?? SIMD3(0.7, 1.0, 2.2)
                                        lc.y = newVal
                                        if lc.x > newVal - 0.05 {
                                            lc.x = max(0.0, newVal - 0.05)
                                        }
                                        viewModel.params.io.outputGamutCompress.lightnessCompression = lc
                                    }
                                ),
                                range: 0.5...2.0,
                                defaultValue: 1.0
                            )
                            DarkroomSlider(
                                title: "Power",
                                value: Binding(
                                    get: { viewModel.params.io.outputGamutCompress.lightnessCompression?.z ?? 2.2 },
                                    set: {
                                        var lc = viewModel.params.io.outputGamutCompress.lightnessCompression ?? SIMD3(0.7, 1.0, 2.2)
                                        lc.z = $0
                                        viewModel.params.io.outputGamutCompress.lightnessCompression = lc
                                    }
                                ),
                                range: 1.0...8.0,
                                defaultValue: 2.2,
                                format: "%.1f"
                            )
                        }
                    }
                }
            }
        }
    }
}

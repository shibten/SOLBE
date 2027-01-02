import SwiftUI
import SpektrafilmCore

struct ProRAWTabView: View {
    @Environment(\.showAllAdjustments) private var showAll
    @Bindable var viewModel: EditorViewModel

    private let autoExposureMethods: [(id: String, label: LocalizedStringKey)] = [
        ("center_weighted", "Center Weighted"),
        ("average", "Average"),
        ("median", "Median"),
        ("partial", "Partial"),
        ("matrix", "Matrix"),
        ("multi_zone", "Multi-Zone"),
        ("highlight_weighted", "Highlight Weighted"),
    ]

    private var isRAWActive: Bool {
        viewModel.sourceKind.isRAW
    }

    var body: some View {
        VStack(alignment: .leading, spacing: DarkroomTheme.Spacing.section) {
            DarkroomSection(title: "RAW Decoding", showTopDivider: false) {
                HStack(spacing: 8) {
                    Circle()
                        .fill(statusColor)
                        .frame(width: 6, height: 6)
                    Text(statusTitle)
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(DarkroomTheme.textPrimary)
                    Spacer()
                    if let decoderName = viewModel.rawDecoderBadgeDisplayName {
                        Text(decoderName)
                            .font(.system(size: 10, weight: .semibold, design: .monospaced))
                            .foregroundStyle(statusColor)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 3)
                            .background(DarkroomTheme.card, in: RoundedRectangle(cornerRadius: 4, style: .continuous))
                            .overlay(
                                RoundedRectangle(cornerRadius: 4, style: .continuous)
                                    .strokeBorder(statusColor.opacity(0.4), lineWidth: 0.5)
                            )
                    }
                }
                if !isRAWActive && viewModel.originalUIImage != nil {
                    Text("Exposure is available. White balance, saturation and vibrance require RAW.")
                        .font(DarkroomFont.note)
                        .foregroundStyle(DarkroomTheme.textSecondary)
                }
            }

            DarkroomSection(
                title: "Tone & White Balance",
                isModified: viewModel.isProRAWToneAndWhiteBalanceModified,
                onReset: { viewModel.resetProRAWToneAndWhiteBalanceSection() }
            ) {
                DarkroomSlider(
                    title: "RAW Exposure (EV)",
                    value: Binding(
                        get: { viewModel.displayedRAWExposureEV },
                        set: { viewModel.setProRAWExposureEV($0) }
                    ),
                    range: min(-4, viewModel.activeProRAWDefaults.exposureEV)...max(4, viewModel.activeProRAWDefaults.exposureEV),
                    defaultValue: viewModel.activeProRAWDefaults.exposureEV,
                    unit: "EV"
                )
                .disabled(viewModel.originalUIImage == nil)

                Group {
                    DarkroomSlider(
                        title: "Temperature (K)",
                        value: Binding(
                            get: { viewModel.proRAWParams.temperature ?? viewModel.asShotTemperature },
                            set: { viewModel.proRAWParams.temperature = $0 }
                        ),
                        range: 2000...12000,
                        step: 50,
                        defaultValue: viewModel.asShotTemperature,
                        format: "%.0f",
                        unit: "K"
                    )

                    DarkroomSlider(
                        title: "Tint",
                        value: Binding(
                            get: { viewModel.proRAWParams.tint ?? viewModel.asShotTint },
                            set: { viewModel.proRAWParams.tint = $0 }
                        ),
                        range: -150...150,
                        step: 1,
                        defaultValue: viewModel.asShotTint,
                        format: "%.0f"
                    )
                }
                .disabled(!isRAWActive)
                .opacity(isRAWActive ? 1.0 : 0.45)

                ExpertDisclosure(isModified: viewModel.isProRAWExpertModified) {
                    DarkroomToggle(
                        title: "Auto Exposure",
                        isOn: Binding(
                            get: { viewModel.params.camera.autoExposure },
                            set: { viewModel.setAutoExposure($0) }
                        )
                    )

                    DarkroomPickerRow(title: "Metering Method", selection: $viewModel.params.camera.autoExposureMethod) {
                        ForEach(autoExposureMethods, id: \.id) { item in
                            Text(item.label).tag(item.id)
                        }
                    }

                    Group {
                        DarkroomSlider(
                            title: "Saturation",
                            value: $viewModel.proRAWParams.saturation,
                            range: 0.0...2.0,
                            defaultValue: 1.0
                        )

                        DarkroomSlider(
                            title: "Vibrance",
                            value: $viewModel.proRAWParams.vibrance,
                            range: -1.0...1.0,
                            defaultValue: 0.0
                        )
                        VStack(alignment: .leading, spacing: 4) {
                            DarkroomSlider(
                                title: "Local Tone Map",
                                value: $viewModel.activeProRAWParams.localToneMapAmount,
                                range: 0.0...1.0,
                                defaultValue: viewModel.activeProRAWDefaults.localToneMapAmount
                            )
                            .disabled(!viewModel.hasUsableLocalToneMap)
                            .opacity(viewModel.hasUsableLocalToneMap ? 1.0 : 0.45)

                            if isRAWActive && !viewModel.hasUsableLocalToneMap {
                                Text("This RAW file has no supported local tone map.")
                                    .font(DarkroomFont.note)
                                    .foregroundStyle(DarkroomTheme.textMuted)
                            }
                        }
                        DarkroomSlider(
                            title: "Color Noise Reduction",
                            value: $viewModel.proRAWParams.colorNoiseReduction,
                            range: 0.0...1.0,
                            defaultValue: ProRAWDecodeParams.defaultColorNoiseReduction
                        )
                        DarkroomSlider(
                            title: "Luminance Noise Reduction",
                            value: $viewModel.proRAWParams.luminanceNoiseReduction,
                            range: 0.0...1.0,
                            defaultValue: 0.0
                        )
                        if showAll {
                            DarkroomSlider(
                                title: "Boost",
                                value: $viewModel.activeProRAWParams.boostAmount,
                                range: 0.0...1.0,
                                defaultValue: viewModel.activeProRAWDefaults.boostAmount
                            )
                            DarkroomSlider(
                                title: "Shadow Boost",
                                value: $viewModel.activeProRAWParams.boostShadowAmount,
                                range: 0.0...1.0,
                                defaultValue: viewModel.activeProRAWDefaults.boostShadowAmount,
                                format: "%.2f"
                            )
                            DarkroomSlider(
                                title: "EDR Amount",
                                value: $viewModel.activeProRAWParams.extendedDynamicRangeAmount,
                                range: 0.0...2.0,
                                defaultValue: viewModel.activeProRAWDefaults.extendedDynamicRangeAmount,
                                format: "%.3f",
                                positionMapping: .init(
                                    positionForValue: EDRSliderMapping.position(forAmount:),
                                    valueForPosition: EDRSliderMapping.amount(forPosition:)
                                )
                            )
                            DarkroomToggle(
                                title: "Gamut Mapping",
                                isOn: $viewModel.activeProRAWParams.isGamutMappingEnabled
                            )
                        }
                    }
                    .disabled(!isRAWActive)
                    .opacity(isRAWActive ? 1.0 : 0.45)
                }
            }
            if !showAll, isRAWActive, viewModel.activeProRAWParams.hasHiddenRAWChanges(from: viewModel.activeProRAWDefaults) {
                HiddenAdjustmentsNotice()
            }
        }
    }

    private var statusColor: Color {
        switch viewModel.sourceKind {
        case .appleProRAW: return DarkroomTheme.accent
        case .bayerRAW: return DarkroomTheme.rawBlue
        case .standard, .sample: return DarkroomTheme.textMuted
        }
    }

    private var statusTitle: LocalizedStringKey {
        switch viewModel.sourceKind {
        case .appleProRAW: return "Apple ProRAW Detected"
        case .bayerRAW: return "Bayer RAW Detected"
        case .standard, .sample: return "Standard Image"
        }
    }
}

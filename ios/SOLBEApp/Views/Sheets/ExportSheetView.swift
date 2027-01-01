import OpticalBokehKit
import SwiftUI
import SpektrafilmCore

struct ExportSheetView: View {
    @Bindable var viewModel: EditorViewModel
    @Environment(\.dismiss) private var dismiss

    @AppStorage(ExportPreferenceKeys.format) private var selectedFormat: ExportFormat = .jpeg
    @State private var selectedColorSpace: ExportColorSpace = .sRGB
    @AppStorage(ExportPreferenceKeys.quality) private var quality: Double = 0.95
    @AppStorage(ExportPreferenceKeys.autoDownscaleHighRes) private var autoDownscaleHighRes: Bool = false
    @AppStorage(ExportPreferenceKeys.memorySafetyGuard) private var memorySafetyEnabled: Bool = false
    @AppStorage(ExportPreferenceKeys.includeDepthMap) private var includeDepthMap: Bool = false
    @State private var shareURLs: [URL] = []
    @State private var showShareSheet = false
    @State private var showLastExport = false
    @State private var permissionDenied = false
    @State private var exportError: String?
    @State private var estimatedBytes: Int64?
    @State private var isEstimatingSize = false

    private var isExporting: Bool { viewModel.isExporting }
    private var modelImportError: LensEmulationError? {
        guard viewModel.lensSettings.isActive else { return nil }
        if let error = LensEmulationEngine.shared.depthModels.importError { return error }
        return DepthModelStore.installedInpaintModelURL == nil ? .inpaintModelRequired : nil
    }

    private var compactHeight: CGFloat {
        let base: CGFloat = selectedFormat.is16Bit ? 530 : 600
        return base + (viewModel.lastExportMemorySnapshot == nil ? 0 : 60)
    }

    private var canDownscale: Bool {
        let frame = viewModel.nativeFilmFrameDimensions
        return ImageExporter.autoDownscaledDimensions(width: frame.width, height: frame.height) != nil
    }

    private static let byteCountFormatter: ByteCountFormatter = {
        let formatter = ByteCountFormatter()
        formatter.allowedUnits = [.useKB, .useMB, .useGB]
        formatter.countStyle = .file
        return formatter
    }()

    private var currentExportDimensions: (width: Int, height: Int)? {
        viewModel.finalExportDimensions(
            autoDownscaleHighRes: autoDownscaleHighRes,
            memorySafetyEnabled: memorySafetyEnabled
        )
    }

    private func isActivelyDownscaling(to out: (width: Int, height: Int)?) -> Bool {
        let frame = viewModel.nativeFilmFrameDimensions
        guard frame.width > 0, frame.height > 0, let out else {
            return false
        }
        return out.width < frame.width || out.height < frame.height
    }

    private func exportResolutionLabel(for out: (width: Int, height: Int)?) -> String? {
        guard let out else {
            return viewModel.fullResolutionLabel
        }
        if isActivelyDownscaling(to: out) {
            let frame = viewModel.nativeFilmFrameDimensions
            return "\(frame.width)×\(frame.height) → \(out.width)×\(out.height)"
        }
        return "\(out.width) × \(out.height)"
    }

    private func headerSubtitle(for out: (width: Int, height: Int)?) -> String {
        let fmt: String
        switch selectedFormat {
        case .jpeg: fmt = "JPEG"
        case .heic: fmt = "HEIC"
        case .tiff16: fmt = "TIFF 16bit"
        case .png16: fmt = "PNG 16bit"
        }
        let cs = (selectedColorSpace == .displayP3) ? "DISPLAY P3" : "SRGB"
        if let out {
            return "\(fmt) · \(cs) · \(out.width)×\(out.height)"
        }
        return "\(fmt) · \(cs)"
    }

    private var estimateTaskID: String {
        let qInt = Int((quality * 100).rounded())
        let lensTag = viewModel.lensSettings.selectedLensID ?? "none"
        let fTag = Int((viewModel.lensSettings.fNumber * 10).rounded())
        let depthTag = viewModel.lensSettings.exportDepthVariant.rawValue
        let evTag = Int((viewModel.displayedRAWExposureEV * 100).rounded())
        let frameAspect = viewModel.params.io.filmAspectRatio?.rawValue ?? ""
        return "\(selectedFormat.rawValue)|\(selectedColorSpace.rawValue)|\(qInt)|\(autoDownscaleHighRes)|\(memorySafetyEnabled)|\(viewModel.nativeWidth)x\(viewModel.nativeHeight)|\(viewModel.bypassFilmSimulation)|\(viewModel.params.film.info.stock)|\(viewModel.params.print.info.stock)|\(viewModel.params.io.scanFilm)|\(viewModel.params.filmRender.grain.active)|\(evTag)|\(lensTag)|\(fTag)|\(depthTag)|\(viewModel.lensSettings.redrawHighlights)|\(frameAspect)|\(viewModel.sourceRevision)"
    }

    private var formattedEstimatedSize: String? {
        guard let estimatedBytes, estimatedBytes > 0 else { return nil }
        return "~\(Self.byteCountFormatter.string(fromByteCount: estimatedBytes))"
    }

    private var qualityPercentBinding: Binding<Double> {
        Binding(
            get: { (quality * 100.0).rounded() },
            set: { quality = min(max($0 / 100.0, 0.5), 1.0) }
        )
    }

    var body: some View {
        VStack(spacing: 0) {
            topBar

            Rectangle()
                .fill(DarkroomTheme.border)
                .frame(height: 0.5)

            ScrollView {
                VStack(alignment: .leading, spacing: canDownscale ? 18 : 24) {
                    telemetryCard
                    if !isExporting, viewModel.lastExportMemorySnapshot != nil {
                        Button {
                            showLastExport = true
                        } label: {
                            Label("Last export log", systemImage: "chart.xyaxis.line")
                                .font(DarkroomFont.action)
                                .frame(maxWidth: .infinity, minHeight: 36, alignment: .leading)
                                .contentShape(Rectangle())
                        }
                        .tint(DarkroomTheme.accent)
                    }

                    formatSection
                    if let modelImportError {
                        noticeCard(modelImportError.localizedDescription)
                    }
                    exportDepthModelSection
                    additionalExportsSection
                    resolutionAndMemorySection

                    if let notice = viewModel.lastExportNotice, !isExporting {
                        noticeCard(notice)
                    }
                }
                .padding(.horizontal, 16)
                .padding(.top, 16)
                .padding(.bottom, 22)
            }
            .scrollIndicators(.hidden)
            .background(DarkroomTheme.panel)

            bottomActionDock
        }
        .background(DarkroomTheme.background.ignoresSafeArea())
        .preferredColorScheme(.dark)
        .presentationDetents(canDownscale || viewModel.lensSettings.isActive || isExporting
                             ? [.large] : [.height(compactHeight), .large])
        .interactiveDismissDisabled(isExporting)
        .sheet(isPresented: $showLastExport) {
            BenchmarkSheetView(viewModel: viewModel)
        }
        .sheet(isPresented: $showShareSheet) {
            if let pending = viewModel.pendingSave {
                ShareSheet(activityItems: pending.shareItems) { completed in
                    if completed { viewModel.discardPendingSave() }
                    else { exportError = saveFailure }
                }
            } else if !shareURLs.isEmpty {
                ShareSheet(activityItems: shareURLs) { _ in
                    // Export shares only: the temporary export files are no longer needed.
                    for url in shareURLs {
                        try? FileManager.default.removeItem(at: url)
                    }
                    self.shareURLs = []
                }
            }
        }
        .alert("Export Failed", isPresented: Binding(
            get: { exportError != nil },
            set: { if !$0 { exportError = nil } }
        )) {
            if viewModel.pendingSave != nil {
                Button("Retry Save") { viewModel.beginExport { await runSaveToPhotos(retry: true) } }
                Button("Share") { showShareSheet = true }
                Button("Discard", role: .destructive) { viewModel.discardPendingSave() }
            } else {
                if permissionDenied {
                    Button("Open Settings") { UIApplication.shared.open(URL(string: UIApplication.openSettingsURLString)!) }
                    Button("Share") { viewModel.beginExport { await runShareExport() } }
                }
                Button("OK", role: .cancel) {}
            }
        } message: {
            Text(exportError ?? "")
        }
        .overlay {
            ExportProgressOverlayHost(viewModel: viewModel)
        }
        .onAppear {
            selectedColorSpace = ExportColorSpace(rawValue: viewModel.params.io.outputColorSpace) ?? .sRGB
            // Reconcile depth variants in case models were imported/deleted in Lens Studio and then cancelled.
            let engine = LensEmulationEngine.shared
            let resolvedExport = engine.depthModels.exportVariant(for: viewModel.lensSettings.exportDepthVariant)
            if viewModel.lensSettings.exportDepthVariant != resolvedExport {
                viewModel.lensSettings.exportDepthVariant = resolvedExport
                viewModel.lensSettings.persistDepthPreferences()
            }
            viewModel.scheduleExportDepthPreload()
        }
        .onDisappear {
            viewModel.clearExportEstimateCache()
        }
        .task(id: estimateTaskID) {
            isEstimatingSize = true
            // Brief debounce so dragging the quality slider doesn't re-encode every frame.
            try? await Task.sleep(nanoseconds: 80_000_000)
            guard !Task.isCancelled else { return }
            let bytes = await viewModel.estimateExportFileSize(
                format: selectedFormat,
                colorSpace: selectedColorSpace,
                quality: quality,
                autoDownscaleHighRes: autoDownscaleHighRes,
                memorySafetyEnabled: memorySafetyEnabled
            )
            guard !Task.isCancelled else { return }
            estimatedBytes = bytes
            isEstimatingSize = false
        }
        .onChange(of: selectedColorSpace) { _, newValue in
            UserDefaults.standard.set(newValue.rawValue, forKey: ExportPreferenceKeys.colorSpace)
            // Keep the preview rendering in the export target space.
            if viewModel.params.io.outputColorSpace != newValue.rawValue {
                viewModel.params.io.outputColorSpace = newValue.rawValue
            }
        }
    }

    // MARK: - Top Bar

    private var topBar: some View {
        HStack(spacing: 12) {
            Button {
                DarkroomHaptics.tick()
                dismiss()
            } label: {
                Text("Cancel")
                    .font(.system(size: 14, weight: .medium))
                    .foregroundStyle(isExporting ? DarkroomTheme.textMuted : DarkroomTheme.textSecondary)
                    .padding(.vertical, 4)
            }
            .buttonStyle(.plain)
            .disabled(isExporting)

            Spacer(minLength: 4)

            VStack(spacing: 1.5) {
                Text("Export Photo")
                    .font(.system(size: 12, weight: .semibold, design: .monospaced))
                    .textCase(.uppercase)
                    .tracking(0.9)
                    .foregroundStyle(DarkroomTheme.textPrimary)
                    .lineLimit(1)

                Text(headerSubtitle(for: currentExportDimensions))
                    .font(.system(size: 9, weight: .medium, design: .monospaced))
                    .monospacedDigit()
                    .tracking(0.6)
                    .foregroundStyle(DarkroomTheme.textMuted)
                    .lineLimit(1)
                    .minimumScaleFactor(0.85)
            }

            Spacer(minLength: 4)

            // Visual balance spacer matching Cancel width
            Text("Cancel")
                .font(.system(size: 14, weight: .medium))
                .opacity(0)
                .allowsHitTesting(false)
                .accessibilityHidden(true)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(DarkroomTheme.background)
    }

    // MARK: - Pipeline & Output Telemetry Card

    private var telemetryCard: some View {
        VStack(spacing: 0) {
            // Active Pipeline Readout
            HStack(spacing: 0) {
                Rectangle()
                    .fill(viewModel.bypassFilmSimulation && !viewModel.lensSettings.isActive
                          ? DarkroomTheme.textMuted.opacity(0.6)
                          : DarkroomTheme.accent)
                    .frame(width: 3)

                VStack(alignment: .leading, spacing: 7) {
                    // Film row
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        Text("Film")
                            .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                            .tracking(0.8)
                            .foregroundStyle(DarkroomTheme.textMuted)
                            .frame(width: 48, alignment: .leading)

                        if viewModel.bypassFilmSimulation {
                            Text("None")
                                .font(.system(size: 12, weight: .medium, design: .monospaced))
                                .foregroundStyle(DarkroomTheme.textSecondary)
                            Text("·")
                                .font(.system(size: 11))
                                .foregroundStyle(DarkroomTheme.textMuted)
                            Text("Bypass")
                                .font(.system(size: 11, weight: .regular, design: .monospaced))
                                .foregroundStyle(DarkroomTheme.textMuted)
                        } else {
                            VStack(alignment: .leading, spacing: 5) {
                                Text(ProfileRepository.shared.displayName(for: viewModel.params.film.info.stock))
                                    .font(DarkroomFont.action)
                                    .foregroundStyle(DarkroomTheme.textPrimary)
                                if viewModel.params.io.scanFilm {
                                    Text(viewModel.params.film.isPositive
                                         ? String(localized: "Digital Slide Scan")
                                         : String(localized: "Digital Negative Scan"))
                                } else {
                                    Text(ProfileRepository.shared.displayName(for: viewModel.params.print.info.stock))
                                }
                            }
                            .font(DarkroomFont.note)
                            .foregroundStyle(DarkroomTheme.textSecondary)
                            .fixedSize(horizontal: false, vertical: true)
                        }
                        Spacer(minLength: 0)
                    }

                    // Lens row (if active)
                    if let entry = viewModel.lensSettings.selectedEntry {
                        HStack(alignment: .firstTextBaseline, spacing: 8) {
                            Text("Lens")
                                .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                                .tracking(0.8)
                                .foregroundStyle(DarkroomTheme.textMuted)
                                .frame(width: 48, alignment: .leading)

                            let fStr = entry.apertureLabel(viewModel.lensSettings.fNumber)
                            Text("\(entry.shortName) \(fStr)")
                                .font(.system(size: 12, weight: .semibold, design: .monospaced))
                                .foregroundStyle(DarkroomTheme.textPrimary)
                                .lineLimit(1)

                            Spacer(minLength: 4)

                            Text("\(viewModel.lensSettings.exportDepthVariant.shortLabel) · LAYERED")
                                .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                                .tracking(0.5)
                                .lineLimit(1)
                                .minimumScaleFactor(0.85)
                                .foregroundStyle(DarkroomTheme.accent)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(
                                    DarkroomTheme.accentMuted,
                                    in: RoundedRectangle(cornerRadius: 3, style: .continuous)
                                )
                        }
                    }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 11)
            }

            Rectangle()
                .fill(DarkroomTheme.border)
                .frame(height: 0.5)

            // Output Telemetry Grid (Resolution | Est. Size)
            HStack(spacing: 0) {
                VStack(alignment: .leading, spacing: 3) {
                    Text("Resolution")
                        .font(.system(size: 9, weight: .semibold, design: .monospaced))
                        .textCase(.uppercase)
                        .tracking(0.8)
                        .foregroundStyle(DarkroomTheme.textMuted)

                    let outDims = currentExportDimensions
                    let downscaling = isActivelyDownscaling(to: outDims)
                    Text(exportResolutionLabel(for: outDims) ?? "—")
                        .font(.system(size: 12.5, weight: downscaling ? .semibold : .medium, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(downscaling ? DarkroomTheme.accent : DarkroomTheme.textPrimary)
                        .lineLimit(1)
                        .minimumScaleFactor(0.8)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 12)
                .padding(.vertical, 10)

                Rectangle()
                    .fill(DarkroomTheme.border)
                    .frame(width: 0.5)

                VStack(alignment: .leading, spacing: 3) {
                    Text("Estimated Size")
                        .font(.system(size: 9, weight: .semibold, design: .monospaced))
                        .textCase(.uppercase)
                        .tracking(0.8)
                        .foregroundStyle(DarkroomTheme.textMuted)

                    HStack(spacing: 6) {
                        if isEstimatingSize && formattedEstimatedSize == nil {
                            ProgressView()
                                .controlSize(.mini)
                                .tint(DarkroomTheme.accent)
                        } else if let sizeText = formattedEstimatedSize {
                            Text(sizeText)
                                .font(.system(size: 12.5, weight: .medium, design: .monospaced))
                                .monospacedDigit()
                                .foregroundStyle(DarkroomTheme.textPrimary)
                        } else {
                            Text("—")
                                .font(.system(size: 12.5, design: .monospaced))
                                .foregroundStyle(DarkroomTheme.textMuted)
                        }
                    }
                    .frame(minHeight: 16)
                }
                .frame(width: 118, alignment: .leading)
                .padding(.horizontal, 12)
                .padding(.vertical, 10)
            }
        }
        .background(DarkroomTheme.card)
        .clipShape(RoundedRectangle(cornerRadius: 4, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 4, style: .continuous)
                .strokeBorder(DarkroomTheme.border, lineWidth: 0.5)
        )
    }

    // MARK: - Sections

    private var formatSection: some View {
        DarkroomSection(
            title: "Format",
            showTopDivider: false
        ) {
            DarkroomSegmentedPicker(
                options: [
                    (ExportFormat.jpeg, "JPEG"),
                    (ExportFormat.heic, "HEIC"),
                    (ExportFormat.tiff16, "TIFF 16bit"),
                    (ExportFormat.png16, "PNG 16bit"),
                ],
                selection: $selectedFormat
            )
            .disabled(isExporting)

            if !selectedFormat.is16Bit {
                DarkroomSlider(
                    title: "Quality",
                    value: qualityPercentBinding,
                    range: 50...100,
                    step: 1,
                    defaultValue: 95,
                    format: "%.0f",
                    unit: "%"
                )
                .disabled(isExporting)
            }

            VStack(alignment: .leading, spacing: 6) {
                Text("Color Profile")
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(DarkroomTheme.textPrimary.opacity(0.9))

                DarkroomSegmentedPicker(
                    options: [
                        (ExportColorSpace.displayP3, "Display P3"),
                        (ExportColorSpace.sRGB, "sRGB"),
                    ],
                    selection: $selectedColorSpace
                )
                .disabled(isExporting)
            }
        }
    }

    /// Depth model used for the export depth map (shown when lens emulation is on and more than one
    /// choice is installed). The live preview keeps using S.
    @ViewBuilder
    private var exportDepthModelSection: some View {
        let choices = LensEmulationEngine.shared.depthModels.exportChoices
        if viewModel.lensSettings.isActive, choices.count > 1 {
            DarkroomSection(title: "Depth Resolution") {
                VStack(alignment: .leading, spacing: 8) {
                    DarkroomSegmentedPicker(
                        options: choices.map { ($0, $0.shortLabel) },
                        selection: Binding(
                            get: { viewModel.lensSettings.exportDepthVariant },
                            set: { newValue in
                                guard viewModel.lensSettings.exportDepthVariant != newValue else { return }
                                viewModel.lensSettings.exportDepthVariant = newValue
                                viewModel.lensSettings.persistDepthPreferences()
                            }
                        )
                    )
                    .disabled(isExporting)
                    Text(viewModel.lensSettings.exportDepthVariant.exportHint)
                        .font(DarkroomFont.note)
                        .foregroundStyle(DarkroomTheme.textMuted)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
    }

    @ViewBuilder
    private var additionalExportsSection: some View {
        if viewModel.lensSettings.isActive {
            DarkroomSection(title: "Additional Exports") {
                VStack(alignment: .leading, spacing: 8) {
                    DarkroomToggle(
                        title: "Depth Map Image",
                        isOn: $includeDepthMap
                    )
                    .disabled(isExporting)
                }
            }
        }
    }

    private var resolutionAndMemorySection: some View {
        DarkroomSection(title: "Resolution & Memory") {
            if canDownscale {
                DarkroomToggle(
                    title: "Auto Downscale High-Res (10–20 MP)",
                    isOn: $autoDownscaleHighRes
                )
                .disabled(isExporting)
            }

            DarkroomToggle(
                title: "Memory Safety Limit",
                isOn: $memorySafetyEnabled
            )
            .disabled(isExporting)
        }
    }

    private func noticeCard(_ notice: String) -> some View {
        HStack(alignment: .top, spacing: 8) {
            Image(systemName: "info.circle")
                .font(.system(size: 12))
                .foregroundStyle(DarkroomTheme.accent)
                .padding(.top, 1)
            Text(notice)
                .font(.system(size: 11.5))
                .foregroundStyle(DarkroomTheme.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(11)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(DarkroomTheme.card, in: RoundedRectangle(cornerRadius: 4, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 4, style: .continuous)
                .strokeBorder(DarkroomTheme.border, lineWidth: 0.5)
        )
    }

    // MARK: - Bottom Action Dock

    private var bottomActionDock: some View {
        VStack(spacing: 0) {
            Rectangle()
                .fill(DarkroomTheme.border)
                .frame(height: 0.5)

            VStack(spacing: 8) {
                Button {
                    DarkroomHaptics.detent()
                    viewModel.beginExport { await runSaveToPhotos() }
                } label: {
                    HStack(spacing: 7) {
                        if isExporting {
                            ProgressView()
                                .controlSize(.small)
                                .tint(.black)
                            Text("Exporting Full Resolution…")
                                .font(.system(size: 13.5, weight: .semibold))
                        } else {
                            Image(systemName: "square.and.arrow.down")
                                .font(.system(size: 13, weight: .semibold))
                            Text("Save to Photos")
                                .font(.system(size: 13.5, weight: .semibold))
                        }
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 12.5)
                    .background(
                        isExporting ? DarkroomTheme.accent.opacity(0.55) : DarkroomTheme.accent,
                        in: RoundedRectangle(cornerRadius: 4, style: .continuous)
                    )
                    .foregroundStyle(Color.black)
                }
                .buttonStyle(.plain)
                .disabled(isExporting || modelImportError != nil)

                Button {
                    DarkroomHaptics.tick()
                    viewModel.beginExport { await runShareExport() }
                } label: {
                    HStack(spacing: 7) {
                        Image(systemName: "square.and.arrow.up")
                            .font(.system(size: 12.5, weight: .medium))
                        Text("Share / Save to Files")
                            .font(.system(size: 13, weight: .medium))
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 10.5)
                    .background(
                        DarkroomTheme.card,
                        in: RoundedRectangle(cornerRadius: 4, style: .continuous)
                    )
                    .foregroundStyle(isExporting ? DarkroomTheme.textMuted : DarkroomTheme.textPrimary)
                    .overlay(
                        RoundedRectangle(cornerRadius: 4, style: .continuous)
                            .strokeBorder(DarkroomTheme.borderStrong, lineWidth: 0.5)
                    )
                }
                .buttonStyle(.plain)
                .disabled(isExporting || modelImportError != nil)
            }
            .padding(.horizontal, 16)
            .padding(.top, 12)
            .padding(.bottom, 14)
        }
        .background(DarkroomTheme.background)
    }

    // MARK: - Actions

    private var saveFailure: String {
        viewModel.pendingSave?.photoSaved == true
            ? String(localized: "Photo saved. Only the depth map failed.")
            : String(localized: "Could not save to Photos.")
    }

    private func runSaveToPhotos(retry: Bool = false) async {
        permissionDenied = false
        do {
            try await viewModel.exportAndSaveToPhotos(
                format: selectedFormat,
                colorSpace: selectedColorSpace,
                quality: quality,
                autoDownscaleHighRes: autoDownscaleHighRes,
                memorySafetyEnabled: memorySafetyEnabled,
                includeDepthMap: viewModel.lensSettings.isActive && includeDepthMap,
                retry: retry
            )
            DarkroomHaptics.detent()
            dismiss()
        } catch {
            if case ImageExporterError.photoLibraryPermissionDenied = error { permissionDenied = true }
            if !(error is CancellationError) {
                exportError = viewModel.pendingSave == nil ? EditorViewModel.userMessage(for: error) : saveFailure
            }
        }
    }

    private func runShareExport() async {
        permissionDenied = false
        do {
            let urls = try await viewModel.exportToTemporaryFile(
                format: selectedFormat,
                colorSpace: selectedColorSpace,
                quality: quality,
                autoDownscaleHighRes: autoDownscaleHighRes,
                memorySafetyEnabled: memorySafetyEnabled,
                includeDepthMap: viewModel.lensSettings.isActive && includeDepthMap
            )
            shareURLs = urls
            showShareSheet = true
        } catch {
            if !(error is CancellationError) {
                exportError = EditorViewModel.userMessage(for: error)
            }
        }
    }
}

// MARK: - Darkroom Instrument Circular Export Progress Overlay

/// Isolates high-frequency observation (`exportProgress`, `exportStageText`, `exportRemainingSeconds`,
/// `exportMemorySnapshot`) from `ExportSheetView.body` so the underlying settings `ScrollView` is never
/// re-evaluated on live 0.2s telemetry ticks.
private struct ExportProgressOverlayHost: View {
    let viewModel: EditorViewModel

    var body: some View {
        if viewModel.isExporting {
            ExportProgressOverlay(viewModel: viewModel)
                .transition(.opacity.animation(.easeInOut(duration: 0.2)))
        }
    }
}

private struct ExportLiveMemoryChartHost: View {
    let viewModel: EditorViewModel

    var body: some View {
        if let snapshot = viewModel.exportMemorySnapshot, !snapshot.samples.isEmpty {
            Rectangle()
                .fill(DarkroomTheme.border)
                .frame(height: 0.5)

            ExportMemoryChartView(snapshot: snapshot, chartHeight: 132)
        }
    }
}

private struct ExportProgressOverlay: View {
    let viewModel: EditorViewModel

    private var clampedProgress: Double {
        min(max(viewModel.exportProgress, 0.02), 1.0)
    }

    private var badge: String? {
        guard viewModel.lensSettings.isActive else { return nil }
        return "LAYERED · \(viewModel.lensSettings.exportDepthVariant.shortLabel)"
    }

    private var formattedRemainingTime: String? {
        if let rem = viewModel.exportRemainingSeconds {
            if rem >= 60 {
                let m = rem / 60
                let s = rem % 60
                return String(localized: "~\(m)m \(s)s left")
            }
            return String(localized: "~\(rem)s left")
        }
        if viewModel.exportProgress >= 0.15 && viewModel.exportProgress < 0.99 {
            return String(localized: "Finishing up…")
        }
        return nil
    }

    var body: some View {
        let cancelling = viewModel.exportPhase == .cancelling
        let stageText = cancelling ? String(localized: "Stopping after the current operation…") : viewModel.exportStageText
        ZStack {
            Color.black.opacity(0.76)
                .ignoresSafeArea()

            ViewThatFits(in: .vertical) {
                progressCard(stageText: stageText, cancelling: cancelling)
                ScrollView { progressCard(stageText: stageText, cancelling: cancelling) }
            }
        }
    }

    private func progressCard(stageText: String, cancelling: Bool) -> some View {
        VStack(spacing: 12) {
            ZStack {
                // Machined radial dial ticks around the progress ring
                Canvas { context, size in
                    let center = CGPoint(x: size.width * 0.5, y: size.height * 0.5)
                    let outerR = min(size.width, size.height) * 0.5
                    let ticks = 36
                    for i in 0..<ticks {
                        let angle = (Double(i) / Double(ticks)) * 2.0 * .pi - .pi * 0.5
                        let isMajor = (i % 3 == 0)
                        let innerR = outerR - (isMajor ? 4.5 : 2.5)
                        let p0 = CGPoint(
                            x: center.x + CGFloat(cos(angle)) * innerR,
                            y: center.y + CGFloat(sin(angle)) * innerR
                        )
                        let p1 = CGPoint(
                            x: center.x + CGFloat(cos(angle)) * outerR,
                            y: center.y + CGFloat(sin(angle)) * outerR
                        )
                        var path = Path()
                        path.move(to: p0)
                        path.addLine(to: p1)
                        context.stroke(
                            path,
                            with: .color(Color.white.opacity(isMajor ? 0.24 : 0.10)),
                            lineWidth: isMajor ? 1.0 : 0.65
                        )
                    }
                }
                .frame(width: 92, height: 92)

                // Subtle base track circle
                Circle()
                    .stroke(DarkroomTheme.borderStrong.opacity(0.65), lineWidth: 4.0)
                    .frame(width: 72, height: 72)

                // Determinate real-time progress arc
                Circle()
                    .trim(from: 0.0, to: clampedProgress)
                    .stroke(
                        DarkroomTheme.accent,
                        style: StrokeStyle(lineWidth: 4.0, lineCap: .round)
                    )
                    .frame(width: 72, height: 72)
                    .rotationEffect(.degrees(-90))
                    .animation(.easeInOut(duration: 0.25), value: clampedProgress)

                Text("\(Int((clampedProgress * 100).rounded()))%")
                    .font(.system(size: 16, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundStyle(DarkroomTheme.textPrimary)
            }

            VStack(spacing: 5) {
                if let badge {
                    Text(verbatim: badge)
                        .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                        .tracking(1.0)
                        .foregroundStyle(Color.black)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 2.5)
                        .background(DarkroomTheme.accent, in: RoundedRectangle(cornerRadius: 3, style: .continuous))
                }

                // Fixed two-line height keeps the ring and live memory graph steady.
                ZStack(alignment: .top) {
                    Text(verbatim: "\n")
                        .font(.system(size: 12, weight: .medium))
                        .hidden()
                    Text(stageText.isEmpty ? String(localized: "Exporting Full Resolution…") : stageText)
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(DarkroomTheme.textPrimary)
                        .multilineTextAlignment(.center)
                        .lineLimit(2)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .frame(maxWidth: .infinity)

                Text(formattedRemainingTime ?? " ")
                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundStyle(DarkroomTheme.accent)
                    .opacity(cancelling || formattedRemainingTime == nil ? 0 : 1)
            }

            Button {
                viewModel.cancelExport()
            } label: {
                Text(cancelling ? "Cancelling…" : "Cancel")
                    .font(DarkroomFont.action)
                    .frame(maxWidth: .infinity, minHeight: 40)
                    .background(DarkroomTheme.elevated, in: RoundedRectangle(cornerRadius: 7))
            }
            .tint(DarkroomTheme.textPrimary)
            .disabled(viewModel.exportPhase != .running)

            ExportLiveMemoryChartHost(viewModel: viewModel)
        }
        .padding(.horizontal, 18)
        .padding(.vertical, 18)
        .frame(maxWidth: 352)
        .background(
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .fill(DarkroomTheme.panel)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .strokeBorder(DarkroomTheme.borderStrong, lineWidth: 0.75)
        )
        .shadow(color: .black.opacity(0.65), radius: 24, y: 12)
    }
}

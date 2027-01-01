import OpticalBokehKit
import SwiftUI
import UIKit

extension LensStudioView {
    // MARK: - Controls Panel

    internal var controlsPanel: some View {
        ScrollViewReader { proxy in
            ScrollView {
                VStack(alignment: .leading, spacing: DarkroomTheme.Spacing.section) {
                    if studioVM.needsDepthModel {
                        if studioVM.draft.isActive {
                            Button("Lens off") { studioVM.selectLens(nil) }
                                .font(DarkroomFont.action)
                                .buttonStyle(.bordered)
                        }
                        depthModelImportSection
                    } else {
                        if let failure = studioVM.depthFailure {
                            depthErrorPanel(failure)
                                .id("depthFailure")
                        }
                        lensStripSection

                        if studioVM.draft.isActive {
                            apertureSection
                        } else {
                            disabledNotice
                        }
                        exportDepthSection
                        exportAIProcessingSection
                    }
                    installedDataSection
                }
                .padding(.horizontal, 16)
                .padding(.top, 14)
                .padding(.bottom, 22)
            }
            .scrollIndicators(.hidden)
            .onChange(of: studioVM.depthFailure) { _, failure in
                if failure != nil { proxy.scrollTo("depthFailure", anchor: .top) }
            }
        }
        .background(DarkroomTheme.panel)
    }

    private func depthErrorPanel(_ detail: String) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Label("Depth estimation failed", systemImage: "exclamationmark.triangle")
                    .font(DarkroomFont.action)
                Spacer()
                Button("Retry") { studioVM.start() }
                    .font(DarkroomFont.action)
                    .buttonStyle(.bordered)
                    .tint(DarkroomTheme.accent)
                    .disabled(studioVM.isImportingDepthModel)
            }
            Text(studioVM.depthFailureSummary)
            DisclosureGroup("Details") {
                Text(verbatim: detail)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.top, 6)
            }
        }
        .font(DarkroomFont.note)
        .foregroundStyle(DarkroomTheme.textPrimary)
        .padding(12)
        .background(DarkroomTheme.card, in: RoundedRectangle(cornerRadius: 7))
    }

    // MARK: - Depth Model Import

    private var depthModelStatus: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(verbatim: "Depth Pro 2 S")
                Spacer()
                Text(studioVM.depthModels.hasSmall ? String(localized: "Imported") : String(localized: "Not imported"))
            }
            HStack {
                Text(verbatim: "Depth Pro 2 H+")
                Spacer()
                Text(studioVM.depthModels.hasHuge ? String(localized: "Imported") : String(localized: "Not imported"))
            }
        }
        .font(DarkroomFont.note)
    }

    private var depthModelImportSection: some View {
        DarkroomSection(title: "Depth Model") {
            VStack(alignment: .leading, spacing: 10) {
                depthModelStatus
                Text("Import both Depth Pro 2 S and H+ to enable lens blur.")
                    .font(DarkroomFont.note)
                DisclosureGroup("Supported files") {
                    Text(verbatim: "depthpro2-s_w1.aar\ndepthpro2-h_t2_w8.aar")
                        .font(DarkroomFont.note.monospaced())
                        .textSelection(.enabled)
                }
                .font(DarkroomFont.note)
                .foregroundStyle(DarkroomTheme.textSecondary)

                Button {
                    DarkroomHaptics.tick()
                    showModelImporter = true
                } label: {
                    HStack(spacing: 8) {
                        if studioVM.isImportingDepthModel {
                            ProgressView()
                                .controlSize(.small)
                                .tint(DarkroomTheme.accent)
                            Text("Importing Model…")
                        } else {
                            Image(systemName: "square.and.arrow.down")
                            Text("Import Depth Model")
                        }
                    }
                    .font(.system(size: 12.5, weight: .semibold))
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 10)
                    .foregroundStyle(DarkroomTheme.accent)
                    .background(DarkroomTheme.accentMuted, in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 5, style: .continuous)
                            .strokeBorder(DarkroomTheme.accent.opacity(0.65), lineWidth: 0.6)
                    )
                }
                .buttonStyle(.plain)
                .disabled(studioVM.isImportingDepthModel)

                if studioVM.isImportingDepthModel {
                    Text(studioVM.depthModelImportStatus ?? String(localized: "Downloading from iCloud and copying. This can take a few minutes."))
                        .font(DarkroomFont.note)
                        .foregroundStyle(DarkroomTheme.textMuted)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
    }

    // MARK: - Export Depth Model

    @ViewBuilder
    private var exportDepthSection: some View {
        let choices = studioVM.exportDepthChoices
        if choices.count > 1 {
            DarkroomSection(title: "Export Depth") {
                VStack(alignment: .leading, spacing: DarkroomTheme.Spacing.label) {
                    DarkroomSegmentedPicker(
                        options: choices.map { ($0, $0.shortLabel) },
                        selection: Binding(
                            get: { studioVM.draft.exportDepthVariant },
                            set: { studioVM.setExportDepthVariant($0) }
                        )
                    )
                    Text(studioVM.draft.exportDepthVariant.exportHint)
                        .font(DarkroomFont.note)
                        .foregroundStyle(DarkroomTheme.textMuted)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
    }

    // MARK: - Export AI Models (LaMa)

    @ViewBuilder
    private var exportAIProcessingSection: some View {
        if !studioVM.hasInpaintModel {
            DarkroomSection(title: "Export AI Processing") {
                VStack(alignment: .leading, spacing: 10) {
                    Text(LensEmulationError.inpaintModelRequired.localizedDescription)
                        .font(.system(size: 11))
                        .foregroundStyle(DarkroomTheme.textMuted)
                    modelImportRow(title: "LaMa", buttonTitle: String(localized: "Import LaMa"))
                }
            }
        }
    }

    private func modelImportRow(title: String, buttonTitle: String) -> some View {
        HStack(spacing: 10) {
            Text(title)
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(DarkroomTheme.textPrimary)
            Spacer(minLength: 8)
            Button {
                DarkroomHaptics.tick()
                showModelImporter = true
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: "square.and.arrow.down")
                        .font(.system(size: 11, weight: .semibold))
                    Text(buttonTitle)
                        .font(.system(size: 11.5, weight: .semibold))
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .foregroundStyle(DarkroomTheme.accent)
                .background(DarkroomTheme.accentMuted, in: RoundedRectangle(cornerRadius: 4, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 4, style: .continuous)
                        .strokeBorder(DarkroomTheme.accent.opacity(0.6), lineWidth: 0.6)
                )
            }
            .buttonStyle(.plain)
            .disabled(studioVM.isImportingDepthModel)
        }
    }

    // MARK: - Installed Data

    private static let sizeFormatter: ByteCountFormatter = {
        let f = ByteCountFormatter()
        f.countStyle = .file
        return f
    }()

    /// Depth models and lens data imported from Files, with their sizes; each can be deleted.
    private var installedDataSection: some View {
        DarkroomSection(title: "Imported Data", isCollapsed: $isInstalledDataCollapsed) {
            VStack(alignment: .leading, spacing: 8) {
                if studioVM.installedItems.isEmpty {
                    Text("No imported files.")
                        .font(.system(size: 11))
                        .foregroundStyle(DarkroomTheme.textMuted)
                } else {
                    ForEach(studioVM.installedItems) { item in
                        HStack(spacing: 10) {
                            Image(systemName: {
                                if case .depthModel = item.kind { return "cube.transparent" }
                                if case .inpaintModel = item.kind { return "paintbrush" }
                                return "camera.aperture"
                            }())
                            .font(.system(size: 12))
                            .foregroundStyle(DarkroomTheme.textSecondary)
                            .frame(width: 16)
                            VStack(alignment: .leading, spacing: 1) {
                                Text(item.title)
                                    .font(.system(size: 11.5, weight: .medium))
                                    .foregroundStyle(DarkroomTheme.textPrimary)
                                    .lineLimit(2)
                                Text("\(item.detail) · \(Self.sizeFormatter.string(fromByteCount: item.bytes))")
                                    .font(.system(size: 9.5, design: .monospaced))
                                    .foregroundStyle(DarkroomTheme.textMuted)
                                    .lineLimit(1)
                            }
                            Spacer(minLength: 4)
                            Button(role: .destructive) {
                                DarkroomHaptics.tick()
                                pendingDeletion = item
                            } label: {
                                Image(systemName: "trash")
                                    .font(.system(size: 12))
                                    .foregroundStyle(.red.opacity(0.85))
                                    .padding(6)
                            }
                            .buttonStyle(.plain)
                            .disabled(studioVM.isImportingDepthModel || studioVM.isPreparingDepth)
                            .accessibilityLabel(Text("Delete"))
                        }
                    }
                    let total = studioVM.installedItems.reduce(Int64(0)) { $0 + $1.bytes }
                    Text("Total \(Self.sizeFormatter.string(fromByteCount: total))")
                        .font(.system(size: 9.5, design: .monospaced))
                        .foregroundStyle(DarkroomTheme.textMuted)
                }

                Button {
                    DarkroomHaptics.tick()
                    showModelImporter = true
                } label: {
                    Label("Import from Files…", systemImage: "square.and.arrow.down")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(DarkroomTheme.accent)
                }
                .buttonStyle(.plain)
                .disabled(studioVM.isImportingDepthModel)
            }
        }
        .confirmationDialog(
            Text("Delete \(pendingDeletion?.title ?? "")?"),
            isPresented: Binding(get: { pendingDeletion != nil }, set: { if !$0 { pendingDeletion = nil } }),
            titleVisibility: .visible,
            presenting: pendingDeletion
        ) { item in
            Button("Delete", role: .destructive) {
                studioVM.deleteInstalledItem(item)
                pendingDeletion = nil
            }
            Button("Cancel", role: .cancel) { pendingDeletion = nil }
        } message: { item in
            Text("\(item.detail) (\(Self.sizeFormatter.string(fromByteCount: item.bytes))) will be removed from this iPhone. You can import it again from Files.")
        }
    }

    // MARK: - Lens Selector Strip

    private var lensStripSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Lens")
                    .font(DarkroomFont.section)
                    .textCase(.uppercase)
                    .tracking(1.1)
                    .foregroundStyle(DarkroomTheme.textSecondary)
                Spacer()
                Text(String(format: "%.0fmm · f/%.2f", studioVM.exif.effectiveFocalLength35mmEquiv, studioVM.exif.fNumber))
                    .font(.system(size: 10, weight: .medium, design: .monospaced))
                    .foregroundStyle(DarkroomTheme.textMuted)
            }

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    lensCard(
                        brand: String(localized: "BYPASS"),
                        title: String(localized: "Off"),
                        tag: String(localized: "Native lens"),
                        stripe: DarkroomTheme.textMuted,
                        isSelected: !studioVM.draft.isActive
                    ) {
                        DarkroomHaptics.tick()
                        studioVM.selectLens(nil)
                    }

                    ForEach(studioVM.availableLenses) { entry in
                        lensCard(
                            brand: entry.brand,
                            title: entry.cardTitle,
                            tag: entry.tag,
                            stripe: entry.stripeRGB.map { rgb in
                                Color(red: Double(rgb >> 16) / 255,
                                      green: Double((rgb >> 8) & 255) / 255,
                                      blue: Double(rgb & 255) / 255)
                            } ?? DarkroomTheme.accent,
                            isSelected: studioVM.draft.selectedLensID == entry.id
                        ) {
                            DarkroomHaptics.tick()
                            studioVM.selectLens(entry.id)
                        }
                    }
                }
            }

            if studioVM.needsLensData || studioVM.isImportingDepthModel {
                lensDataRow
            }
        }
    }

    private var lensDataRow: some View {
        HStack(spacing: 8) {
            if studioVM.needsLensData {
                Text("No lens data. Import a lenspacks archive from Files.")
                    .font(.system(size: 10, weight: .medium))
                    .foregroundStyle(DarkroomTheme.textMuted)
                    .lineLimit(2)
            }
            Spacer()
            if studioVM.isImportingDepthModel {
                ProgressView().controlSize(.mini).tint(DarkroomTheme.accent)
                Text(studioVM.depthModelImportStatus ?? String(localized: "Importing…"))
                    .font(.system(size: 9.5))
                    .foregroundStyle(DarkroomTheme.textMuted)
                    .lineLimit(1)
            } else {
                Button {
                    DarkroomHaptics.tick()
                    showModelImporter = true
                } label: {
                    Label("Import Lens Data", systemImage: "square.and.arrow.down")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(DarkroomTheme.accent)
                }
                .buttonStyle(.plain)
            }
        }
    }

    private func lensCard(
        brand: String,
        title: String,
        tag: String,
        stripe: Color,
        isSelected: Bool,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            VStack(alignment: .leading, spacing: 5) {
                Rectangle()
                    .fill(isSelected ? stripe : stripe.opacity(0.45))
                    .frame(height: 2.5)

                VStack(alignment: .leading, spacing: 2) {
                    Text(brand)
                        .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                        .tracking(0.8)
                        .foregroundStyle(DarkroomTheme.textMuted)
                    Text(title)
                        .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
                        .foregroundStyle(isSelected ? DarkroomTheme.textPrimary : DarkroomTheme.textSecondary)
                        .lineLimit(1)
                        .fixedSize(horizontal: true, vertical: false)
                    Text(tag)
                        .font(.system(size: 9, weight: .regular, design: .monospaced))
                        .foregroundStyle(isSelected ? DarkroomTheme.accent : DarkroomTheme.textMuted)
                }
                .padding(.horizontal, 9)
                .padding(.bottom, 8)
                .padding(.top, 2)
            }
            .frame(minWidth: 108, alignment: .leading)
            .background(isSelected ? DarkroomTheme.elevated : DarkroomTheme.card, in: RoundedRectangle(cornerRadius: 5, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .strokeBorder(isSelected ? DarkroomTheme.accent.opacity(0.85) : DarkroomTheme.border, lineWidth: isSelected ? 1.0 : 0.6)
            )
        }
        .buttonStyle(.plain)
    }

    // MARK: - Aperture & Focus

    private var apertureSection: some View {
        let entry = studioVM.draft.selectedEntry
        let stops = entry?.apertureStops ?? LensCatalogEntry.standardStops(from: 1.738)

        return DarkroomSection(
            title: "Aperture",
            isModified: studioVM.draft.isOpticsCharacterModified,
            onReset: { studioVM.draft.resetOpticsCharacter() }
        ) {
            VStack(alignment: .leading, spacing: DarkroomTheme.Spacing.label) {
                // Mechanical F-stop click-stop buttons matching baked .lenspack aperture slices
                HStack(spacing: 5) {
                    ForEach(stops, id: \.self) { effectiveStop in
                        let active = abs(studioVM.draft.fNumber - effectiveStop) < 0.04
                        Button {
                            DarkroomHaptics.tick()
                            studioVM.draft.fNumber = effectiveStop
                        } label: {
                            Text(entry?.apertureLabel(effectiveStop) ?? LensCatalogEntry.formatFNumber(effectiveStop))
                                .font(.system(size: 11, weight: active ? .semibold : .medium, design: .monospaced))
                                .monospacedDigit()
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 8)
                                .background(
                                    active ? DarkroomTheme.accentMuted : DarkroomTheme.card,
                                    in: RoundedRectangle(cornerRadius: 4, style: .continuous)
                                )
                                .foregroundStyle(active ? DarkroomTheme.accent : DarkroomTheme.textSecondary)
                                .overlay(
                                    RoundedRectangle(cornerRadius: 4, style: .continuous)
                                        .strokeBorder(active ? DarkroomTheme.accent.opacity(0.65) : DarkroomTheme.border, lineWidth: 0.6)
                                )
                        }
                        .buttonStyle(.plain)
                    }
                }
                if entry?.showsEquivalentAperture != false {
                    Group {
                        if entry?.hasRealAperture == true {
                            Text("Full-frame equivalent \(LensCatalogEntry.formatFNumber(studioVM.draft.fNumber))")
                        } else {
                            Text("Full-frame equivalent")
                        }
                    }
                    .font(DarkroomFont.note)
                    .foregroundStyle(DarkroomTheme.textMuted)
                }
            }
            DarkroomSlider(
                title: "In-Focus Aberration",
                value: Binding(
                    get: { studioVM.draft.inFocusAberrationStrength },
                    set: { studioVM.draft.inFocusAberrationStrength = $0 }
                ),
                range: 0.0...1.0,
                defaultValue: 1.0,
                format: "%.2f"
            )
            DarkroomSlider(
                title: "Vignetting",
                value: Binding(
                    get: { studioVM.draft.vignettingStrength },
                    set: { studioVM.draft.vignettingStrength = $0 }
                ),
                range: 0.0...1.0,
                defaultValue: 1.0,
                format: "%.2f"
            )
            ExpertDisclosure(isModified: studioVM.draft.isOpticsExpertModified) {
                DarkroomSlider(
                    title: "Veiling Glare",
                    value: Binding(
                        get: { studioVM.draft.veilingGlareStrength },
                        set: { studioVM.draft.veilingGlareStrength = $0 }
                    ),
                    range: 0.0...1.5,
                    defaultValue: 1.0,
                    format: "%.2f"
                )
                DarkroomSlider(
                    title: "Highlight Bokeh Boost",
                    value: Binding(
                        get: { studioVM.draft.highlightBoostStrength },
                        set: { studioVM.draft.highlightBoostStrength = $0 }
                    ),
                    range: 0.0...1.5,
                    defaultValue: 0.0,
                    format: "%.2f"
                )
                DarkroomSlider(
                    title: "Glass Transmission Tint",
                    value: Binding(
                        get: { studioVM.draft.colorTransmissionStrength },
                        set: { studioVM.draft.colorTransmissionStrength = $0 }
                    ),
                    range: 0.0...1.0,
                    defaultValue: 1.0,
                    format: "%.2f"
                )
                DarkroomSlider(
                    title: "Radial Distortion",
                    value: Binding(
                        get: { studioVM.draft.distortionStrength },
                        set: { studioVM.draft.distortionStrength = $0 }
                    ),
                    range: 0.0...1.0,
                    defaultValue: 1.0,
                    format: "%.2f"
                )
                DarkroomToggle(
                    title: "玉ボケの描き直し（書き出しのみ）",
                    isOn: Binding(
                        get: { studioVM.draft.redrawHighlights },
                        set: { studioVM.draft.redrawHighlights = $0 }
                    )
                )
                DarkroomToggle(
                    title: "Subtract Native Lens Blur",
                    isOn: Binding(
                        get: { studioVM.draft.subtractSourceLensBlur },
                        set: { studioVM.draft.subtractSourceLensBlur = $0 }
                    )
                )
            }
        }
    }

    private var disabledNotice: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Lens emulation is off.")
                .font(.system(size: 12.5, weight: .medium))
                .foregroundStyle(DarkroomTheme.textPrimary)
            Text("Select a lens above to emulate physical optical bokeh in Linear Display P3 before film simulation.")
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
    }
}

import SwiftUI
import SpektrafilmCore

extension LookPreset {
    var filmSummary: ProfileSummary? {
        ProfileRepository.shared.filmSummaries.first { $0.stock == look.film }
    }

    var paperLabel: String {
        if scansFilm { return "SCAN" }
        guard let paper = ProfileRepository.shared.printSummaries.first(where: { $0.stock == look.print }) else { return look.print }
        return StockVisualStyle.brandAndShortName(for: paper).shortName.replacingOccurrences(of: "PROFESSIONAL ", with: "")
    }
}

struct PresetMenu: View {
    let viewModel: EditorViewModel
    @Binding var showing: Bool

    var body: some View {
        Button {
            DarkroomHaptics.tick()
            showing.toggle()
        } label: {
            Image(systemName: "square.stack")
                .font(.system(size: 14, weight: .regular))
                .foregroundStyle(viewModel.selectedPreset == nil ? DarkroomTheme.textSecondary : DarkroomTheme.accent)
                .frame(width: 44, height: 44)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel("Presets")
    }
}

@MainActor @Observable
final class PanelMotion {
    var height: CGFloat = 0
    var target: CGFloat = 0
    private var origin: CGFloat?
    var dragging: Bool { origin != nil }
    var moving: Bool { link != nil || dragging }
    private var link: CADisplayLink?
    private var start: CFTimeInterval = 0
    private var distance: CGFloat = 0
    private var speed: CGFloat = 0

    func drag(_ translation: CGFloat, limit: CGFloat, minimum: CGFloat = 0, from base: CGFloat? = nil) {
        if origin == nil {
            let current = moving ? height : (base ?? height)
            stop()
            origin = current
        }
        let value = (origin ?? height) - translation
        let edge = min(limit, max(minimum, value))
        let excess = value - edge
        height = edge + excess / (4 + abs(excess) / 24)
    }

    func stop() {
        link?.invalidate()
        link = nil
        origin = nil
    }

    func move(to end: CGFloat, velocity: CGFloat = 0) {
        stop()
        target = end
        distance = height - end
        guard abs(distance) > 0.25, !UIAccessibility.isReduceMotionEnabled else {
            height = end
            return
        }
        speed = min(abs(distance) * 22, max(-abs(distance) * 22, velocity))
        start = 0
        let display = CADisplayLink(target: self, selector: #selector(step))
        display.preferredFrameRateRange = CAFrameRateRange(minimum: 80, maximum: 120, preferred: 120)
        display.add(to: .main, forMode: .common)
        link = display
    }

    @objc private func step(_ display: CADisplayLink) {
        let now = display.targetTimestamp
        if start == 0 { start = now }
        let t = now - start
        // Critically damped spring with the release velocity as its initial slope.
        let delta = (distance + (speed + 22 * distance) * t) * exp(-22 * t)
        if abs(delta) < 0.25 {
            height = target
            stop()
        } else {
            height = target + delta
        }
    }
}

struct PresetPanel: View {
    let viewModel: EditorViewModel
    @Binding var showing: Bool
    @State private var saving = false
    @State private var motion = PanelMotion()
    private let low: CGFloat = 142

    var body: some View {
        let empty = viewModel.savedPresets.isEmpty
        GeometryReader { geometry in
            let high = empty ? low : min(geometry.size.height, max(low + 100, geometry.size.height * 0.68))
            let closed = -geometry.safeAreaInsets.bottom
            if showing || motion.moving {
                panel(high: high, bottom: geometry.safeAreaInsets.bottom)
            }
            Color.clear.allowsHitTesting(false)
                .onChange(of: showing) { _, open in
                    guard !motion.dragging else { return }
                    if open {
                        if !motion.moving { motion.height = closed }
                        motion.move(to: low)
                    } else if motion.target != closed {
                        motion.move(to: closed)
                    }
                }
        }
        .onDisappear { motion.stop() }
        .sheet(isPresented: $saving) { PresetForm(viewModel: viewModel) }
    }

    private func panel(high: CGFloat, bottom: CGFloat) -> some View {
        let progress = min(1, max(0, (motion.height - low) / max(1, high - low)))
        let managing = progress >= 0.5
        let cardsAlpha = min(1, max(0, (0.55 - progress) * 6))
        let listAlpha = min(1, max(0, (progress - 0.45) * 6))
        let swipe = DragGesture(minimumDistance: 4, coordinateSpace: .global)
            .onChanged { value in
                motion.drag(value.translation.height, limit: high)
                if !showing { showing = true }
            }
            .onEnded { value in
                let velocity = -value.velocity.height
                let projected = motion.height + velocity * 0.12
                if motion.target <= low && projected < low * 0.55 {
                    showing = false
                    motion.move(to: -bottom, velocity: velocity)
                } else {
                    motion.move(to: projected > (low + high) / 2 ? high : low, velocity: velocity)
                }
            }
        return ZStack(alignment: .bottom) {
            Color.black.opacity(0.35 * progress).ignoresSafeArea()
                .onTapGesture { motion.move(to: low) }
                .allowsHitTesting(progress > 0)
                .accessibilityHidden(true)
            VStack(spacing: 0) {
                VStack(spacing: 0) {
                    DarkroomGrabber()
                        .padding(.bottom, 10)
                    ZStack {
                        header(managing: false) { motion.move(to: high) }
                            .opacity(cardsAlpha).allowsHitTesting(!managing).accessibilityHidden(managing)
                        header(managing: true) { motion.move(to: low) }
                            .opacity(listAlpha).allowsHitTesting(managing).accessibilityHidden(!managing)
                    }
                }
                .contentShape(Rectangle())
                .simultaneousGesture(swipe)
                ZStack(alignment: .top) {
                    cards.opacity(cardsAlpha)
                        .allowsHitTesting(!managing).accessibilityHidden(managing)
                    if !viewModel.savedPresets.isEmpty {
                        PresetList(viewModel: viewModel, motion: motion, high: high, low: low)
                            .opacity(listAlpha).allowsHitTesting(managing).accessibilityHidden(!managing)
                    }
                }
                .padding(.top, 6)
                .frame(maxHeight: .infinity, alignment: .top)
                .contentShape(Rectangle())
                .simultaneousGesture(swipe, isEnabled: motion.target <= low)
            }
            .frame(height: high)
            .clipped()
            .background(alignment: .top) {
                UnevenRoundedRectangle(topLeadingRadius: 10, topTrailingRadius: 10)
                    .fill(DarkroomTheme.panel)
                    .frame(height: high + bottom + 24)
                    .shadow(color: .black.opacity(0.38), radius: 12, y: -3)
                    .ignoresSafeArea(edges: .horizontal)
            }
            .offset(y: high - motion.height)
            .accessibilityAddTraits(managing ? .isModal : [])
            .accessibilityAction(.escape) { showing = false }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottom)
        .coordinateSpace(name: "presetList")
        .onChange(of: high) { _, _ in
            if motion.target > low { motion.move(to: high) }
        }
    }

    private func header(managing: Bool, action: @escaping () -> Void) -> some View {
        HStack {
            Text(managing ? LocalizedStringKey("Manage Presets") : "Presets")
                .font(DarkroomFont.section).textCase(.uppercase).tracking(1.1)
            Spacer()
            if managing {
                Button("Done", action: action)
                    .font(DarkroomFont.action)
                    .foregroundStyle(DarkroomTheme.accent)
                    .frame(minWidth: 44, minHeight: 44)
            } else if !viewModel.savedPresets.isEmpty {
                Button(action: action) {
                    Image(systemName: "list.bullet").frame(width: 44, height: 44).contentShape(Rectangle())
                }
                .accessibilityLabel("Manage Presets")
            }
        }
        .frame(height: 44)
        .padding(.horizontal, 16)
        .foregroundStyle(DarkroomTheme.textSecondary)
        .buttonStyle(.plain)
    }

    private var cards: some View {
        let selected = viewModel.selectedPreset
        return ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                Button { saving = true } label: {
                    VStack(spacing: 5) {
                        Image(systemName: "plus")
                        Text("Save").font(.system(size: 12, weight: .medium))
                    }
                    .foregroundStyle(DarkroomTheme.textSecondary)
                    .frame(width: 106, height: 68)
                    .background(DarkroomTheme.card, in: RoundedRectangle(cornerRadius: 7))
                }
                .disabled(viewModel.bypassFilmSimulation)
                ForEach(viewModel.savedPresets) { preset in
                    if let film = preset.filmSummary {
                        let active = selected?.id == preset.id
                        StockCartridgeTile(preset: preset, summary: film, isSelected: active) {
                            DarkroomHaptics.detent()
                            viewModel.applyPreset(preset)
                        }
                        .accessibilityAddTraits(active ? .isSelected : [])
                    }
                }
            }
        }
        .frame(height: 68)
        .padding(.horizontal, 16)
        .buttonStyle(.plain)
    }
}

private struct PresetAction: ButtonStyle {
    @Environment(\.isEnabled) private var enabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(DarkroomFont.action)
            .foregroundStyle(enabled ? DarkroomTheme.accent : DarkroomTheme.textMuted)
            .frame(maxWidth: .infinity, minHeight: 44)
            .background(configuration.isPressed ? DarkroomTheme.elevated : DarkroomTheme.card,
                        in: RoundedRectangle(cornerRadius: 5))
            .opacity(enabled ? 1 : 0.55)
    }
}

private struct PresetForm: View {
    let viewModel: EditorViewModel
    var preset: LookPreset? = nil
    @Environment(\.dismiss) private var dismiss
    @State private var name = ""
    @State private var includeRAW = false
    @State private var suggestedID: UUID?
    @State private var confirming = false

    private var match: LookPreset? {
        let matches = viewModel.savedPresets.filter { $0.id != preset?.id && $0.hasName(name) }
        return matches.first { $0.id == suggestedID } ?? matches.first
    }

    var body: some View {
        let existing = match
        let suggestions = preset == nil && !viewModel.savedPresets.isEmpty
        VStack(spacing: 12) {
            TextField("Preset Name", text: $name)
                .textFieldStyle(.plain)
                .padding(.horizontal, 10)
                .frame(height: 44)
                .background(DarkroomTheme.card, in: RoundedRectangle(cornerRadius: 4))
            if suggestions {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(viewModel.savedPresets) { item in
                            let active = existing?.id == item.id
                            Button {
                                suggestedID = active ? nil : item.id
                                name = active ? "" : item.name
                            } label: {
                                Text(item.name).lineLimit(1).padding(.horizontal, 10).frame(height: 32)
                                    .foregroundStyle(active ? DarkroomTheme.accent : DarkroomTheme.textSecondary)
                                    .background(DarkroomTheme.card, in: Capsule())
                            }
                        }
                    }
                }
                .frame(height: 32)
                .onChange(of: existing?.id) { _, _ in includeRAW = existing?.look.raw != nil }
            }
            if preset == nil {
                DarkroomToggle(title: "Include RAW Settings", isOn: $includeRAW).frame(minHeight: 44)
            }
            HStack {
                Button("Cancel") { dismiss() }.frame(minHeight: 44)
                Spacer()
                Button(preset == nil && existing != nil ? LocalizedStringKey("Overwrite") : "Save") {
                    if preset == nil && existing != nil {
                        confirming = true
                        return
                    }
                    if let preset { viewModel.renamePreset(preset, name: name) }
                    else { viewModel.savePreset(name: name, includeRAW: includeRAW) }
                    dismiss()
                }
                .buttonStyle(PresetAction())
                .frame(width: 104)
                .disabled(name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || (preset != nil && existing != nil))
            }
        }
        .alert("Overwrite “\(existing?.name ?? "")”", isPresented: $confirming, presenting: existing) { item in
            Button("Overwrite", role: .destructive) {
                viewModel.overwritePreset(item, includeRAW: includeRAW)
                dismiss()
            }
            Button("Cancel", role: .cancel) {}
        }
        .onAppear { name = preset?.name ?? "" }
        .font(DarkroomFont.action)
        .foregroundStyle(DarkroomTheme.textPrimary)
        .tint(DarkroomTheme.accent)
        .padding(20)
        .presentationDetents([.height(suggestions ? 266 : (preset == nil ? 222 : 168))])
        .safeAreaInset(edge: .top, spacing: 0) { DarkroomGrabber() }
        .presentationDragIndicator(.hidden)
        .presentationCornerRadius(10)
        .presentationBackground(DarkroomTheme.panel)
        .preferredColorScheme(.dark)
    }
}

private struct PresetList: View {
    let viewModel: EditorViewModel
    let motion: PanelMotion
    let high: CGFloat
    let low: CGFloat
    @State private var editing: LookPreset?
    @State private var deleting: LookPreset?
    @State private var offset: CGFloat = 0
    @State private var width: CGFloat = 0
    @State private var pulling = false

    var body: some View {
        List {
            ForEach(viewModel.savedPresets) { preset in
                HStack(spacing: 0) {
                    if let film = preset.filmSummary {
                        Rectangle().fill(StockVisualStyle.stripeColor(for: film.stock, category: film.category))
                            .frame(width: 4, height: 44)
                        VStack(alignment: .leading, spacing: 4) {
                            Text(preset.name).lineLimit(2)
                            Text(StockVisualStyle.brandAndShortName(for: film).shortName + " · " + preset.paperLabel)
                                .font(.system(size: 9, design: .monospaced))
                                .foregroundStyle(DarkroomTheme.textMuted)
                                .lineLimit(1)
                        }.padding(.leading, 10)
                    }
                    Spacer()
                    Button { editing = preset } label: {
                        Image(systemName: "pencil").frame(width: 44, height: 44).contentShape(Rectangle())
                    }.accessibilityLabel("Rename")
                    Button { deleting = preset } label: {
                        Image(systemName: "trash").frame(width: 44, height: 44).contentShape(Rectangle())
                    }.accessibilityLabel("Delete")
                }
                .buttonStyle(.plain)
                .listRowBackground(DarkroomTheme.card)
                .listRowSeparatorTint(DarkroomTheme.border)
            }
            .onMove(perform: viewModel.movePresets)
        }
        .environment(\.editMode, .constant(.active))
        .listStyle(.plain)
        .onScrollGeometryChange(for: CGFloat.self) { geometry in
            geometry.contentOffset.y + geometry.contentInsets.top
        } action: { _, value in offset = value }
        .offset(y: min(0, offset))
        .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { width = $0 }
        .simultaneousGesture(DragGesture(minimumDistance: 6, coordinateSpace: .named("presetList"))
            .onChanged { value in
                guard value.startLocation.x < width - 48, offset <= 0, motion.target == high else { return }
                let pull = max(0, value.translation.height)
                guard pulling || pull > 0 else { return }
                pulling = true
                motion.drag(min(pull, (high - low) * 0.4), limit: high)
            }
            .onEnded { value in
                guard pulling else { return }
                pulling = false
                motion.move(to: value.predictedEndTranslation.height > 65 ? low : high,
                            velocity: -value.velocity.height)
            })
        .scrollContentBackground(.hidden)
        .font(DarkroomFont.action)
        .foregroundStyle(DarkroomTheme.textPrimary)
        .sheet(item: $editing) { PresetForm(viewModel: viewModel, preset: $0) }
        .alert("Delete “\(deleting?.name ?? "")”?", isPresented: Binding(
            get: { deleting != nil }, set: { if !$0 { deleting = nil } }
        ), presenting: deleting) { preset in
            Button("Delete", role: .destructive) { viewModel.deletePreset(preset) }
            Button("Cancel", role: .cancel) {}
        }
    }
}

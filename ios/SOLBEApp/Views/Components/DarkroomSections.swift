import Foundation
import SwiftUI

extension EnvironmentValues {
    @Entry var showAllAdjustments = false
}

struct HiddenAdjustmentsNotice: View {
    @AppStorage("showAllAdjustments") private var showAll = false

    var body: some View {
        HStack {
            Text("Hidden adjustments are modified")
                .foregroundStyle(DarkroomTheme.textSecondary)
            Spacer()
            Button("Show") {
                DarkroomHaptics.tick()
                showAll = true
            }
            .foregroundStyle(DarkroomTheme.accent)
        }
        .font(DarkroomFont.note)
    }
}

extension Animation {
    static func disclosure(reduceMotion: Bool) -> Animation? {
        reduceMotion ? nil : .easeInOut(duration: 0.2)
    }
}

private struct Folded: ViewModifier {
    let hidden: Bool
    @State private var keepContent = false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func body(content: Content) -> some View {
        VStack(spacing: 0) {
            if !hidden || keepContent {
                content.transition(.identity)
            }
        }
        .fixedSize(horizontal: false, vertical: true)
        .frame(height: hidden ? 0 : nil, alignment: .top)
        .padding(.horizontal, 16)
        .clipped()
        .padding(.horizontal, -16)
        .allowsHitTesting(!hidden)
        .accessibilityHidden(hidden)
        .task(id: hidden) {
            if hidden && keepContent && !reduceMotion {
                do { try await Task.sleep(for: .milliseconds(220)) } catch { return }
            }
            keepContent = !hidden
        }
    }
}

private extension View {
    func folded(_ hidden: Bool) -> some View {
        modifier(Folded(hidden: hidden))
    }
}

struct DarkroomSection<Content: View>: View {
    private typealias Gap = DarkroomTheme.Spacing
    let title: LocalizedStringKey
    var isModified: Bool = false
    var onReset: (() -> Void)? = nil
    var showTopDivider: Bool = true
    /// When set, the title row becomes a disclosure toggle that folds the content away.
    var isCollapsed: Binding<Bool>? = nil
    var enabled: Binding<Bool>? = nil
    @ViewBuilder let content: () -> Content

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        let hidden = isCollapsed?.wrappedValue ?? !(enabled?.wrappedValue ?? true)
        VStack(alignment: .leading, spacing: 0) {
            if showTopDivider {
                Rectangle()
                    .fill(DarkroomTheme.border)
                    .frame(height: 0.5)
                    .padding(.bottom, Gap.section)
            }

            HStack(spacing: Gap.actions) {
                if let isCollapsed {
                    Button {
                        DarkroomHaptics.tick()
                        withAnimation(.disclosure(reduceMotion: reduceMotion)) { isCollapsed.wrappedValue.toggle() }
                    } label: {
                        HStack(alignment: .firstTextBaseline, spacing: 6) {
                            Image(systemName: "chevron.right")
                                .font(.system(size: 9, weight: .semibold))
                                .rotationEffect(.degrees(isCollapsed.wrappedValue ? 0 : 90))
                            Text(title)
                                .font(DarkroomFont.section)
                                .textCase(.uppercase)
                                .tracking(1.1)
                            if isModified {
                                ModifiedDot()
                            }
                            Spacer(minLength: 0)
                        }
                        .frame(minHeight: Gap.tap)
                        .foregroundStyle(DarkroomTheme.textSecondary)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                } else {
                    Text(title)
                        .font(DarkroomFont.section)
                        .textCase(.uppercase)
                        .tracking(1.1)
                        .foregroundStyle(DarkroomTheme.textSecondary)
                }
                if isCollapsed == nil {
                    if isModified { ModifiedDot() }
                    Spacer(minLength: 0)
                }
                if isModified, let onReset {
                    Button {
                        DarkroomHaptics.detent()
                        withAnimation(.disclosure(reduceMotion: reduceMotion)) {
                            onReset()
                        }
                    } label: {
                        Image(systemName: "arrow.counterclockwise")
                            .font(.system(size: 14))
                            .foregroundStyle(DarkroomTheme.accent)
                            .frame(width: Gap.tap, height: Gap.tap)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Reset")
                    .transition(.opacity)
                }
                if let enabled {
                    DarkroomToggle(title: title, isOn: enabled, compact: true)
                }
            }
            .frame(height: Gap.titleHeight)

            VStack(alignment: .leading, spacing: Gap.slider) {
                content()
            }
            .padding(.top, Gap.heading)
            .padding(.bottom, Gap.item)
            .folded(hidden)
        }
        .padding(.bottom, hidden ? 0 : -Gap.section)
    }
}

struct DarkroomGrabber: View {
    var body: some View {
        Capsule()
            .fill(DarkroomTheme.textSecondary)
            .frame(width: 42, height: 4)
            .frame(maxWidth: .infinity, minHeight: 14)
    }
}

struct ModifiedDot: View {
    var body: some View {
        Circle().fill(DarkroomTheme.accent).frame(width: 5, height: 5)
            .accessibilityLabel("Modified")
    }
}

/// Minimal collapsible drawer for deep physical parameters.
struct ExpertDisclosure<Content: View>: View {
    private typealias Gap = DarkroomTheme.Spacing
    let isModified: Bool
    @State private var isExpanded = false
    @ViewBuilder let content: () -> Content

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button {
                DarkroomHaptics.tick()
                withAnimation(.disclosure(reduceMotion: reduceMotion)) {
                    isExpanded.toggle()
                }
            } label: {
                HStack(spacing: 6) {
                    Text("Expert")
                        .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
                        .textCase(.uppercase)
                        .tracking(1.0)
                        .foregroundStyle(isExpanded ? DarkroomTheme.accent : DarkroomTheme.textSecondary)
                    if isModified { ModifiedDot() }
                    Spacer()
                    Image(systemName: isExpanded ? "minus" : "plus")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(isExpanded ? DarkroomTheme.accent : DarkroomTheme.textSecondary)
                }
                .padding(.top, Gap.item)
                .frame(height: isExpanded ? Gap.expertOpen : Gap.expertClosed, alignment: .top)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            VStack(alignment: .leading, spacing: Gap.slider) {
                content()
            }
            .padding(.leading, Gap.expert)
            .overlay(alignment: .leading) {
                Rectangle()
                    .fill(DarkroomTheme.borderStrong)
                    .frame(width: 1)
            }
            .folded(!isExpanded)
        }
        .padding(.top, -Gap.slider)
        .padding(.bottom, isExpanded ? 0 : -Gap.item)
    }
}

import Foundation
import SwiftUI

/// Architectural hairline-separated section (zero card boxes, zero decorative header icons).
extension EnvironmentValues {
    @Entry var controlScroll: ScrollViewProxy? = nil
}

struct DarkroomSection<Content: View>: View {
    let title: LocalizedStringKey
    var systemImage: String? = nil
    var isModified: Bool = false
    var onReset: (() -> Void)? = nil
    var showTopDivider: Bool = true
    /// When set, the title row becomes a disclosure toggle that folds the content away.
    var isCollapsed: Binding<Bool>? = nil
    @ViewBuilder let content: () -> Content

    @Environment(\.controlScroll) private var controlScroll
    @State private var headerID = UUID()

    var body: some View {
        VStack(alignment: .leading, spacing: 11) {
            if showTopDivider {
                Rectangle()
                    .fill(DarkroomTheme.border)
                    .frame(height: 0.5)
                    .padding(.bottom, 2)
            }

            HStack(alignment: .firstTextBaseline, spacing: 8) {
                if let isCollapsed {
                    Button {
                        DarkroomHaptics.tick()
                        withAnimation(.easeOut(duration: 0.18)) { isCollapsed.wrappedValue.toggle() }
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
                        .frame(minHeight: 36)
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
                if isCollapsed == nil { Spacer() }
                if isModified, let onReset {
                    Button {
                        DarkroomHaptics.detent()
                        withAnimation(.easeOut(duration: 0.15)) {
                            onReset()
                        }
                    } label: {
                        Text("Reset")
                            .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
                            .tracking(0.4)
                            .foregroundStyle(DarkroomTheme.accent)
                    }
                    .buttonStyle(.plain)
                    .transition(.opacity)
                }
            }
            .id(headerID)
            .onChange(of: isCollapsed?.wrappedValue) { _, collapsed in
                if collapsed == false {
                    withAnimation { controlScroll?.scrollTo(headerID, anchor: .top) }
                }
            }

            if !(isCollapsed?.wrappedValue ?? false) {
                VStack(alignment: .leading, spacing: 13) {
                    content()
                }
            }
        }
        .padding(.bottom, 6)
    }
}

struct DarkroomGrabber: View {
    var body: some View {
        Capsule()
            .fill(DarkroomTheme.textSecondary)
            .frame(width: 42, height: 4)
            .frame(maxWidth: .infinity, minHeight: 24)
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
    let isModified: Bool
    @State private var isExpanded = false
    @ViewBuilder let content: () -> Content

    @Environment(\.controlScroll) private var controlScroll
    @State private var headerID = UUID()

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Button {
                DarkroomHaptics.tick()
                withAnimation(.easeInOut(duration: 0.2)) {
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
                .frame(minHeight: 38)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .id(headerID)
            .onChange(of: isExpanded) { _, expanded in
                if expanded {
                    withAnimation { controlScroll?.scrollTo(headerID, anchor: .top) }
                }
            }

            if isExpanded {
                VStack(alignment: .leading, spacing: 10) {
                    content()
                }
                .padding(.leading, 10)
                .overlay(alignment: .leading) {
                    Rectangle()
                        .fill(DarkroomTheme.borderStrong)
                        .frame(width: 1)
                }
                .transition(.opacity)
            }
        }
        .padding(.top, 2)
    }
}

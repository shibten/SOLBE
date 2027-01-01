import SwiftUI

enum DarkroomTab: String, CaseIterable, Identifiable {
    case proraw
    case film
    case effects
    case print
    case scanner

    var id: String { rawValue }

    var title: LocalizedStringKey {
        switch self {
        case .proraw: return "RAW"
        case .film: return "Film"
        case .effects: return "Effects"
        case .print: return "Print"
        case .scanner: return "Scanner"
        }
    }
}

struct ControlsDockView: View {
    @Bindable var viewModel: EditorViewModel
    @Binding var selectedTab: DarkroomTab

    var body: some View {
        VStack(spacing: 0) {
            ZStack {
                ForEach(DarkroomTab.allCases) { tab in
                    if visited.contains(tab) || tab == selectedTab {
                        panel(tab)
                            .opacity(tab == selectedTab ? 1 : 0)
                            .allowsHitTesting(tab == selectedTab)
                            .accessibilityHidden(tab != selectedTab)
                    }
                }
            }
            .onAppear { visited.insert(selectedTab) }
            .onChange(of: selectedTab) { _, tab in visited.insert(tab) }

            Rectangle()
                .fill(DarkroomTheme.border)
                .frame(height: 0.5)

            tabBar
        }
        .background(DarkroomTheme.panel)
    }

    @State private var visited: Set<DarkroomTab> = []
    @State private var returnToTop = false

    private func panel(_ tab: DarkroomTab) -> some View {
        ScrollViewReader { proxy in
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    if viewModel.bypassFilmSimulation && (tab == .effects || tab == .print || tab == .scanner) {
                        HStack(spacing: 8) {
                            Image(systemName: "film.stack")
                                .font(DarkroomFont.note)
                                .foregroundStyle(DarkroomTheme.textMuted)
                            Text("Film simulation is bypassed (None). Select a film stock to enable.")
                                .font(DarkroomFont.note)
                                .foregroundStyle(DarkroomTheme.textSecondary)
                        }
                        .padding(10)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(DarkroomTheme.card, in: RoundedRectangle(cornerRadius: 7, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 7, style: .continuous)
                                .strokeBorder(DarkroomTheme.border, lineWidth: 0.5)
                        )
                    }

                    Group {
                        switch tab {
                        case .proraw:
                            ProRAWTabView(viewModel: viewModel)
                        case .film:
                            FilmTabView(viewModel: viewModel)
                        case .effects:
                            EffectsTabView(viewModel: viewModel)
                        case .print:
                            PrintTabView(viewModel: viewModel)
                        case .scanner:
                            ScannerTabView(viewModel: viewModel)
                        }
                    }
                    .opacity(viewModel.bypassFilmSimulation && (tab == .effects || tab == .print || tab == .scanner) ? 0.45 : 1.0)
                    .allowsHitTesting(!(viewModel.bypassFilmSimulation && (tab == .effects || tab == .print || tab == .scanner)))
                }
                .padding(.horizontal, 16)
                .padding(.top, 14)
                .padding(.bottom, 18)
                .id(tab)
            }
            .scrollIndicators(.hidden)
            .onChange(of: returnToTop) {
                if tab == selectedTab { withAnimation { proxy.scrollTo(tab, anchor: .top) } }
            }
        }
    }

    private var tabBar: some View {
        HStack(spacing: 0) {
            ForEach(DarkroomTab.allCases) { tab in
                let isSelected = selectedTab == tab
                let isFilmBypassedTab = viewModel.bypassFilmSimulation && (tab == .effects || tab == .print || tab == .scanner)
                let isDimmed = isFilmBypassedTab && !isSelected
                Button {
                    guard selectedTab != tab else { returnToTop.toggle(); return }
                    DarkroomHaptics.tick()
                    withAnimation(.easeInOut(duration: 0.16)) {
                        selectedTab = tab
                    }
                } label: {
                    VStack(spacing: 6) {
                        Text(tab.title)
                            .font(.system(size: 12, weight: isSelected ? .semibold : .medium, design: .monospaced))
                            .textCase(.uppercase)
                            .tracking(0.8)
                            .lineLimit(1)
                            .minimumScaleFactor(0.75)
                            .foregroundStyle(isSelected ? DarkroomTheme.textPrimary : DarkroomTheme.textSecondary)
                            .opacity(isDimmed ? 0.72 : 1.0)

                        Rectangle()
                            .fill(isSelected ? DarkroomTheme.accent : Color.clear)
                            .frame(width: 26, height: 2)
                    }
                    .frame(maxWidth: .infinity)
                    .frame(minHeight: 44)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
        }
        .padding(.horizontal, 6)
        .background(DarkroomTheme.background)
    }
}

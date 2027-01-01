import SwiftUI
import SpektrafilmCore

// MARK: - Film Stock Visual Metadata

enum StockVisualStyle {
    static func stripeColor(for stock: String, category: StockCategory) -> Color {
        switch stock {
        case "kodak_portra_160":
            return Color(red: 0.90, green: 0.72, blue: 0.32)
        case "kodak_portra_400":
            return Color(red: 0.93, green: 0.67, blue: 0.16)
        case "kodak_portra_800", "kodak_portra_800_push1", "kodak_portra_800_push2":
            return Color(red: 0.90, green: 0.56, blue: 0.14)
        case "kodak_gold_200":
            return Color(red: 0.95, green: 0.68, blue: 0.12)
        case "kodak_ultramax_400":
            return Color(red: 0.92, green: 0.48, blue: 0.14)
        case "kodak_ektar_100":
            return Color(red: 0.86, green: 0.24, blue: 0.19)
        case "kodak_verita_200d":
            return Color(red: 0.85, green: 0.43, blue: 0.24)
        case "kodak_ektachrome_100":
            return Color(red: 0.24, green: 0.58, blue: 0.88)
        case "kodak_kodachrome_64":
            return Color(red: 0.82, green: 0.22, blue: 0.20)
        case "fujifilm_pro_400h":
            return Color(red: 0.16, green: 0.67, blue: 0.44)
        case "fujifilm_c200":
            return Color(red: 0.22, green: 0.62, blue: 0.34)
        case "fujifilm_xtra_400":
            return Color(red: 0.18, green: 0.58, blue: 0.48)
        case "fujifilm_velvia_100":
            return Color(red: 0.56, green: 0.33, blue: 0.84)
        case "fujifilm_provia_100f":
            return Color(red: 0.18, green: 0.64, blue: 0.66)
        case "kodak_vision3_50d", "kodak_vision3_250d":
            return Color(red: 0.78, green: 0.28, blue: 0.24)
        case "kodak_vision3_200t", "kodak_vision3_500t":
            return Color(red: 0.70, green: 0.20, blue: 0.28)
        case "kodak_2383", "kodak_2393":
            return Color(red: 0.72, green: 0.24, blue: 0.28)
        case "fujifilm_crystal_archive_typeii":
            return Color(red: 0.20, green: 0.62, blue: 0.46)
        default:
            switch category {
            case .negative: return Color(red: 0.90, green: 0.65, blue: 0.18)
            case .positive: return Color(red: 0.45, green: 0.52, blue: 0.85)
            case .cine:     return Color(red: 0.76, green: 0.25, blue: 0.26)
            case .print:    return Color(red: 0.76, green: 0.62, blue: 0.40)
            }
        }
    }

    static func brandAndShortName(for summary: ProfileSummary) -> (brand: String, shortName: String) {
        let full = summary.name
        if full.hasPrefix("Kodak ") {
            return ("KODAK", String(full.dropFirst(6)).uppercased())
        }
        if full.hasPrefix("Fujifilm ") {
            return ("FUJIFILM", String(full.dropFirst(9)).uppercased())
        }
        if full.hasPrefix("Fuji ") {
            return ("FUJI", String(full.dropFirst(5)).uppercased())
        }
        return (summary.category == .print ? "PAPER" : "FILM", full.uppercased())
    }

    static func microTag(for summary: ProfileSummary) -> String {
        switch summary.category {
        case .negative:
            return "NEG"
        case .positive:
            return "POS"
        case .cine:
            return "CINE"
        case .print:
            return summary.support == "film" ? "CINE PRINT" : "PAPER"
        }
    }
}

// MARK: - Horizontal Analog Film Stock Cartridge Strip

struct FilmStockStripView: View {
    @Binding var selectedStock: String

    @State private var categoryFilter: StockCategory? = nil

    private var filteredSummaries: [ProfileSummary] {
        let all = ProfileRepository.shared.filmSummaries
        guard let categoryFilter else { return all }
        return all.filter { $0.category == categoryFilter }
    }

    private let filterItems: [(category: StockCategory?, label: LocalizedStringKey)] = [
        (nil, "ALL"),
        (.negative, "NEG"),
        (.positive, "SLIDE"),
        (.cine, "CINE"),
    ]

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 12) {
                Text("Film Stock")
                    .font(DarkroomFont.section)
                    .textCase(.uppercase)
                    .tracking(1.1)
                    .foregroundStyle(DarkroomTheme.textSecondary)

                Spacer()

                HStack(spacing: 2) {
                    ForEach(Array(filterItems.enumerated()), id: \.offset) { _, item in
                        let active = categoryFilter == item.category
                        Button {
                            DarkroomHaptics.tick()
                            withAnimation(.easeOut(duration: 0.14)) {
                                categoryFilter = item.category
                            }
                        } label: {
                            Text(item.label)
                                .font(.system(size: 10.5, weight: active ? .semibold : .regular, design: .monospaced))
                                .tracking(0.5)
                                .foregroundStyle(active ? DarkroomTheme.textPrimary : DarkroomTheme.textMuted)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 3)
                                .background(
                                    active ? DarkroomTheme.elevated : Color.clear,
                                    in: RoundedRectangle(cornerRadius: 3, style: .continuous)
                                )
                        }
                        .buttonStyle(.plain)
                    }
                }
            }

            ScrollViewReader { proxy in
                ScrollView(.horizontal, showsIndicators: false) {
                    LazyHStack(spacing: 8) {
                        BypassFilmCartridgeTile(
                            isSelected: selectedStock == EditorViewModel.bypassFilmStockID
                        ) {
                            guard selectedStock != EditorViewModel.bypassFilmStockID else { return }
                            DarkroomHaptics.detent()
                            selectedStock = EditorViewModel.bypassFilmStockID
                        }
                        .id(EditorViewModel.bypassFilmStockID)

                        ForEach(filteredSummaries) { summary in
                            StockCartridgeTile(
                                summary: summary,
                                isSelected: summary.stock == selectedStock
                            ) {
                                guard selectedStock != summary.stock else { return }
                                DarkroomHaptics.detent()
                                selectedStock = summary.stock
                            }
                            .id(summary.stock)
                        }
                    }
                    .padding(.vertical, 2)
                }
                .onAppear {
                    proxy.scrollTo(selectedStock, anchor: .center)
                }
                .onChange(of: selectedStock) { _, newStock in
                    withAnimation(.easeInOut(duration: 0.24)) {
                        proxy.scrollTo(newStock, anchor: .center)
                    }
                }
            }
        }
    }
}

struct PrintPaperStripView: View {
    @Binding var selectedStock: String

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Print Paper")
                .font(DarkroomFont.section)
                .textCase(.uppercase)
                .tracking(1.1)
                .foregroundStyle(DarkroomTheme.textSecondary)

            ScrollViewReader { proxy in
                ScrollView(.horizontal, showsIndicators: false) {
                    LazyHStack(spacing: 8) {
                        ForEach(ProfileRepository.shared.printSummaries) { summary in
                            StockCartridgeTile(
                                summary: summary,
                                isSelected: summary.stock == selectedStock
                            ) {
                                guard selectedStock != summary.stock else { return }
                                DarkroomHaptics.detent()
                                selectedStock = summary.stock
                            }
                            .id(summary.stock)
                        }
                    }
                    .padding(.vertical, 2)
                }
                .onAppear {
                    proxy.scrollTo(selectedStock, anchor: .center)
                }
                .onChange(of: selectedStock) { _, newStock in
                    withAnimation(.easeInOut(duration: 0.24)) {
                        proxy.scrollTo(newStock, anchor: .center)
                    }
                }
            }
        }
    }
}

struct InstrumentStrip<ID: Hashable>: View {
    struct Option {
        let id: ID
        let title: LocalizedStringKey
        let tag: String
        let stripe: Color
    }

    let options: [Option]
    let bypassTag: String
    var bypassDisabled = false
    let selected: ID?
    let select: (ID?) -> Void

    var body: some View {
        ScrollViewReader { proxy in
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 7) {
                    card(nil)
                        .disabled(bypassDisabled)
                        .opacity(bypassDisabled ? 0.4 : 1)
                    ForEach(options, id: \.id) { option in
                        card(option)
                    }
                }
            }
            .onChange(of: selected, initial: true) { _, value in
                proxy.scrollTo(value)
            }
        }
    }

    private func card(_ option: Option?) -> some View {
        let active = selected == option?.id
        let stripe = option?.stripe ?? DarkroomTheme.textSecondary
        let shape = RoundedRectangle(cornerRadius: 7, style: .continuous)
        return Button {
            if !active { select(option?.id) }
        } label: {
            HStack(spacing: 8) {
                Rectangle()
                    .fill(stripe.opacity(active ? 1 : 0.65))
                    .frame(width: active ? 4.5 : 3.5)
                VStack(alignment: .leading, spacing: 4) {
                    Text(verbatim: option?.tag ?? bypassTag)
                        .font(.system(size: 8.5, weight: .medium, design: .monospaced))
                        .tracking(0.8)
                        .foregroundStyle(active ? stripe : DarkroomTheme.textSecondary)
                    Text(option?.title ?? "None")
                        .font(.system(size: option == nil ? 12 : 11.5, weight: active ? .semibold : .medium))
                        .foregroundStyle(DarkroomTheme.textPrimary.opacity(active ? 1 : 0.8))
                }
                .lineLimit(1)
                .fixedSize()
                .padding(.trailing, 10)
            }
            .frame(minWidth: option == nil ? 78 : 96, minHeight: 52, alignment: .leading)
            .background(active ? DarkroomTheme.elevated : DarkroomTheme.card)
            .clipShape(shape)
            .overlay(shape.strokeBorder(active ? Color.white.opacity(0.35) : DarkroomTheme.border,
                                        lineWidth: active ? 1 : 0.5))
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(active ? .isSelected : [])
        .id(option?.id)
    }
}

private struct BypassFilmCartridgeTile: View {
    let isSelected: Bool
    let action: () -> Void

    var body: some View {
        let stripe = isSelected ? DarkroomTheme.textSecondary : DarkroomTheme.textMuted

        Button(action: action) {
            HStack(spacing: 0) {
                Rectangle()
                    .fill(stripe.opacity(isSelected ? 0.95 : 0.55))
                    .frame(width: isSelected ? 4.5 : 3.5)

                VStack(alignment: .leading, spacing: 2) {
                    Text("BYPASS")
                        .font(.system(size: 8.5, weight: .medium, design: .monospaced))
                        .tracking(0.8)
                        .foregroundStyle(isSelected ? DarkroomTheme.textSecondary : DarkroomTheme.textMuted)
                        .lineLimit(1)

                    Text("None")
                        .font(.system(size: 12, weight: isSelected ? .semibold : .medium))
                        .foregroundStyle(isSelected ? DarkroomTheme.textPrimary : DarkroomTheme.textPrimary.opacity(0.75))
                        .lineLimit(1)

                    Spacer(minLength: 2)

                    Text(verbatim: "NO FILM")
                        .font(.system(size: 8.5, weight: .regular, design: .monospaced))
                        .tracking(0.5)
                        .foregroundStyle(isSelected ? DarkroomTheme.accent : DarkroomTheme.textMuted)
                        .lineLimit(1)
                }
                .padding(.horizontal, 9)
                .padding(.vertical, 7)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(width: isSelected ? 118 : 106, height: 68)
            .background(isSelected ? DarkroomTheme.elevated : DarkroomTheme.card)
            .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .strokeBorder(
                        isSelected ? Color.white.opacity(0.32) : DarkroomTheme.border,
                        lineWidth: isSelected ? 1.0 : 0.5
                    )
            )
            .animation(.easeOut(duration: 0.16), value: isSelected)
        }
        .buttonStyle(.plain)
    }
}

struct StockCartridgeTile: View {
    var preset: LookPreset? = nil
    let summary: ProfileSummary
    let isSelected: Bool
    let action: () -> Void

    var body: some View {
        let (brand, shortName) = StockVisualStyle.brandAndShortName(for: summary)
        let stripe = StockVisualStyle.stripeColor(for: summary.stock, category: summary.category)
        let micro = preset?.paperLabel ?? StockVisualStyle.microTag(for: summary)

        Button(action: action) {
            HStack(spacing: 0) {
                Rectangle()
                    .fill(stripe.opacity(isSelected ? 1.0 : 0.72))
                    .frame(width: isSelected ? 4.5 : 3.5)

                VStack(alignment: .leading, spacing: 2) {
                    Text(preset == nil ? brand : shortName)
                        .font(.system(size: 8.5, weight: .medium, design: .monospaced))
                        .tracking(0.8)
                        .foregroundStyle(isSelected ? DarkroomTheme.textSecondary : DarkroomTheme.textMuted)
                        .lineLimit(1)

                    Text(preset?.name ?? shortName)
                        .font(.system(size: 11.5, weight: isSelected ? .semibold : .medium))
                        .foregroundStyle(isSelected ? DarkroomTheme.textPrimary : DarkroomTheme.textPrimary.opacity(0.75))
                        .lineLimit(summary.category == .print ? 1 : 2)
                        .minimumScaleFactor(summary.category == .print ? 0.65 : 1)
                        .multilineTextAlignment(.leading)
                        .fixedSize(horizontal: false, vertical: true)

                    Spacer(minLength: 2)

                    HStack(spacing: 3) {
                        Text(micro).minimumScaleFactor(0.75)
                        if preset?.look.raw != nil { Text("RAW").fixedSize() }
                    }
                        .font(.system(size: 8.5, weight: .regular, design: .monospaced))
                        .tracking(0.5)
                        .foregroundStyle(isSelected ? stripe : DarkroomTheme.textMuted)
                        .lineLimit(1)
                }
                .padding(.horizontal, 9)
                .padding(.vertical, 7)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(width: summary.category == .print ? 168 : (preset != nil || isSelected ? 118 : 106), height: 68)
            .background {
                DensityTraces.stocks[summary.stock]
                    .padding(.leading, 26)
                    .padding(.trailing, 5)
                    .padding(.vertical, 9)
                    .mask(LinearGradient(colors: [.clear, .white.opacity(0.28), .white],
                                         startPoint: .leading, endPoint: .trailing))
                    .opacity(isSelected ? 0.68 : 0.44)
            }
            .background(isSelected ? DarkroomTheme.elevated : DarkroomTheme.card)
            .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .strokeBorder(
                        isSelected ? Color.white.opacity(0.32) : DarkroomTheme.border,
                        lineWidth: isSelected ? 1.0 : 0.5
                    )
            )
            .animation(.easeOut(duration: 0.16), value: isSelected)
        }
        .buttonStyle(.plain)
    }
}

import SwiftUI

struct DarkroomPickerRow<Selection: Hashable, Options: View>: View {
    let title: LocalizedStringKey
    @Binding var selection: Selection
    var showsProgress = false
    var fitSelection = false
    @ViewBuilder var options: () -> Options

    var body: some View {
        HStack(spacing: 8) {
            Text(title)
                .font(DarkroomFont.item)
                .foregroundStyle(DarkroomTheme.textPrimary)
            Spacer(minLength: 8)
            if showsProgress {
                ProgressView()
                    .controlSize(.mini)
                    .tint(DarkroomTheme.accent)
            }
            Picker(title, selection: $selection, content: options)
                .pickerStyle(.menu)
                .fixedSize(horizontal: fitSelection, vertical: false)
                .labelsHidden()
                .tint(DarkroomTheme.accent)
        }
        .padding(.vertical, DarkroomTheme.Spacing.rowInset)
    }
}

struct DarkroomToggle: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let title: LocalizedStringKey
    @Binding var isOn: Bool
    var compact = false

    var body: some View {
        Button {
            DarkroomHaptics.tick()
            withAnimation(.disclosure(reduceMotion: reduceMotion)) {
                isOn.toggle()
            }
        } label: {
            HStack(spacing: 12) {
                if !compact {
                    Text(title)
                        .font(DarkroomFont.item)
                        .foregroundStyle(DarkroomTheme.textPrimary)
                    Spacer()
                }
                ZStack(alignment: isOn ? .trailing : .leading) {
                    Rectangle()
                        .fill(isOn ? DarkroomTheme.accent : Color(white: 106.0 / 255))
                        .frame(width: 30, height: isOn ? 1.5 : 1)

                    let thumb = RoundedRectangle(cornerRadius: 2, style: .continuous)
                    thumb.fill(.black)
                        .blendMode(.destinationOut)
                        .overlay {
                            thumb.fill(isOn ? DarkroomTheme.accent : .clear)
                            thumb.strokeBorder(isOn ? DarkroomTheme.accent : DarkroomTheme.textSecondary, lineWidth: 1.25)
                        }
                        .frame(width: 9, height: 9)
                }
                .compositingGroup()
                .frame(width: compact ? DarkroomTheme.Spacing.tap : 38, height: 20, alignment: .trailing)
            }
            .frame(minHeight: compact ? DarkroomTheme.Spacing.tap : nil)
            .contentShape(Rectangle())
            .padding(.vertical, compact ? 0 : 3)
        }
        .buttonStyle(.plain)
        .padding(.vertical, compact ? 0 : DarkroomTheme.Spacing.rowInset)
        .accessibilityLabel(Text(title))
        .accessibilityAddTraits(.isToggle)
        .accessibilityValue(isOn ? "On" : "Off")
    }
}

/// Flat geometric segmented control for discrete technical choices (film format, LUT size).
struct DarkroomSegmentedPicker<Value: Hashable>: View {
    let options: [(value: Value, label: String)]
    @Binding var selection: Value

    var body: some View {
        HStack(spacing: 0) {
            ForEach(Array(options.enumerated()), id: \.offset) { index, item in
                let isSelected = item.value == selection
                Button {
                    guard item.value != selection else { return }
                    DarkroomHaptics.tick()
                    withAnimation(.easeOut(duration: 0.15)) {
                        selection = item.value
                    }
                } label: {
                    Text(item.label)
                        .font(.system(size: 11, weight: isSelected ? .semibold : .regular, design: .monospaced))
                        .foregroundStyle(isSelected ? DarkroomTheme.textPrimary : DarkroomTheme.textSecondary)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 7)
                        .background(isSelected ? DarkroomTheme.elevated : Color.clear)
                        .overlay(alignment: .bottom) {
                            if isSelected {
                                Rectangle()
                                    .fill(DarkroomTheme.accent)
                                    .frame(height: 1.5)
                            }
                        }
                }
                .buttonStyle(.plain)

                if index < options.count - 1 {
                    Rectangle()
                        .fill(DarkroomTheme.border)
                        .frame(width: 0.5)
                }
            }
        }
        .background(DarkroomTheme.card)
        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .strokeBorder(DarkroomTheme.border, lineWidth: 0.5)
        )
    }
}

import CoreGraphics
import Foundation
import SwiftUI
import UIKit

/// Lightweight shared haptic generator for tactile darkroom dial detents.
@MainActor
enum DarkroomHaptics {
    private static let tickGenerator = UISelectionFeedbackGenerator()
    private static let detentGenerator = UIImpactFeedbackGenerator(style: .light)

    static func tick() {
        tickGenerator.selectionChanged()
    }

    static func detent() {
        detentGenerator.impactOccurred(intensity: 0.65)
    }
}

/// Precision tick-mark ruler slider inspired by mechanical camera exposure dials.
/// Uses a UIKit horizontal-only pan recognizer so vertical ScrollView swipes pass straight
/// through without snagging, while horizontal drags scrub smoothly relative to the current value.
struct DarkroomSlider: View {
    struct PositionMapping {
        let positionForValue: (Double) -> Double
        let valueForPosition: (Double) -> Double
    }

    let title: LocalizedStringKey
    @Binding var value: Double
    let range: ClosedRange<Double>
    var step: Double? = nil
    var defaultValue: Double? = nil
    var format: String = "%.2f"
    var unit: String = ""
    var positionMapping: PositionMapping? = nil
    var linkedPadActive = false
    var onReset: (() -> Void)? = nil

    @Environment(\.isEnabled) private var isEnabled
    @State private var isDragging = false
    @State private var scrubAccumulator: Double = 0.0
    @State private var lastTickBucket: Int = -1

    private let tickCount = 41

    private var span: Double {
        max(range.upperBound - range.lowerBound, 1e-9)
    }

    private var scrubRange: ClosedRange<Double> {
        positionMapping == nil ? range : 0.0...1.0
    }

    private func normalizedPosition(for value: Double) -> Double {
        let linearPosition = (value - range.lowerBound) / span
        let position = positionMapping?.positionForValue(value) ?? linearPosition
        return min(max(position, 0.0), 1.0)
    }

    private var normalizedDefault: Double? {
        guard let defaultValue else { return nil }
        let n = (defaultValue - range.lowerBound) / span
        return (n >= -0.001 && n <= 1.001) ? normalizedPosition(for: defaultValue) : nil
    }

    private var isModified: Bool {
        guard let defaultValue else { return false }
        return abs(value - defaultValue) > 1e-6
    }

    private var formattedValue: String {
        let num = String(format: format, value)
        return unit.isEmpty ? num : "\(num) \(unit)"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(title)
                    .font(DarkroomFont.item)
                    .tracking(0.2)
                    .foregroundStyle(isDragging ? DarkroomTheme.textPrimary : DarkroomTheme.textPrimary.opacity(0.92))
                Spacer()
                Text(formattedValue)
                    .font(.system(size: 12, weight: isModified || isDragging || linkedPadActive ? .semibold : .regular, design: .monospaced))
                    .monospacedDigit()
                    .foregroundStyle(isModified || isDragging || linkedPadActive ? DarkroomTheme.accent : DarkroomTheme.textSecondary)
            }
            .contentShape(Rectangle())

            GeometryReader { geo in
                let width = max(geo.size.width, 1)
                let pad: CGFloat = 4
                let usable = max(width - pad * 2, 1)
                let needleX = pad + CGFloat(normalizedPosition(for: value)) * usable
                let defaultX = normalizedDefault.map { pad + CGFloat($0) * usable }

                ZStack {
                    // Graduated precision ruler ticks appear ONLY while scrubbing this slider,
                    // keeping idle stacked sliders calm and avoiding Canvas redraws on rest.
                    if isDragging || linkedPadActive {
                        Canvas { context, size in
                            let midY = size.height * 0.5
                            let minorHalfH: CGFloat = 3.5
                            let majorHalfH: CGFloat = 6.5
                            let activeStart = defaultX ?? pad
                            let activeMin = min(activeStart, needleX)
                            let activeMax = max(activeStart, needleX)

                            for i in 0..<tickCount {
                                let frac = CGFloat(i) / CGFloat(tickCount - 1)
                                let x = pad + frac * usable
                                let isMajor = (i % 5 == 0)
                                let halfH = isMajor ? majorHalfH : minorHalfH
                                let inActiveSpan = (x >= activeMin - 0.5 && x <= activeMax + 0.5) && (abs(needleX - activeStart) > 2)

                                var path = Path()
                                path.move(to: CGPoint(x: x, y: midY - halfH))
                                path.addLine(to: CGPoint(x: x, y: midY + halfH))

                                let color: Color
                                if inActiveSpan {
                                    color = DarkroomTheme.accent.opacity(isMajor ? 0.72 : 0.42)
                                } else {
                                    color = Color.white.opacity(isMajor ? 0.26 : 0.12)
                                }
                                context.stroke(path, with: .color(color), lineWidth: isMajor ? 1.0 : 0.75)
                            }
                        }
                        .transition(.opacity.animation(.easeOut(duration: 0.14)))
                    }

                    // Primary clean darkroom hairline track + default notch + machined needle
                    Canvas { context, size in
                        let midY = size.height * 0.5
                        let activeStart = defaultX ?? pad
                        let activeMin = min(activeStart, needleX)
                        let activeMax = max(activeStart, needleX)

                        // Base hairline groove
                        var track = Path()
                        track.move(to: CGPoint(x: pad, y: midY))
                        track.addLine(to: CGPoint(x: pad + usable, y: midY))
                        context.stroke(
                            track,
                            with: .color(Color.white.opacity(isDragging ? 0.10 : 0.16)),
                            lineWidth: 1.5
                        )

                        // Subtle instrument end-caps (rest state)
                        if !isDragging {
                            var caps = Path()
                            caps.move(to: CGPoint(x: pad, y: midY - 2.5))
                            caps.addLine(to: CGPoint(x: pad, y: midY + 2.5))
                            caps.move(to: CGPoint(x: pad + usable, y: midY - 2.5))
                            caps.addLine(to: CGPoint(x: pad + usable, y: midY + 2.5))
                            context.stroke(caps, with: .color(Color.white.opacity(0.22)), lineWidth: 0.75)
                        }

                        // Active span bar from default/origin to needle
                        if activeMax - activeMin > 1.0 {
                            var spanPath = Path()
                            spanPath.move(to: CGPoint(x: activeMin, y: midY))
                            spanPath.addLine(to: CGPoint(x: activeMax, y: midY))
                            context.stroke(
                                spanPath,
                                with: .color(
                                    (isModified || isDragging || linkedPadActive)
                                        ? DarkroomTheme.accent.opacity(isDragging ? 0.9 : 0.8)
                                        : Color.white.opacity(0.35)
                                ),
                                lineWidth: 2.0
                            )
                        }

                        // Default / zero reference notch
                        if let dx = defaultX {
                            var notch = Path()
                            notch.move(to: CGPoint(x: dx, y: midY - 4.0))
                            notch.addLine(to: CGPoint(x: dx, y: midY + 4.0))
                            context.stroke(
                                notch,
                                with: .color(Color.white.opacity(isModified ? 0.48 : 0.28)),
                                lineWidth: 1.0
                            )
                        }

                        // Machined vertical indicator needle
                        let needleW: CGFloat = isDragging ? 3.0 : 2.6
                        let needleHalfH: CGFloat = isDragging ? 8.5 : 6.5
                        let needleRect = CGRect(
                            x: needleX - needleW * 0.5,
                            y: midY - needleHalfH,
                            width: needleW,
                            height: needleHalfH * 2
                        )
                        if isDragging || linkedPadActive {
                            context.fill(
                                Path(roundedRect: needleRect.insetBy(dx: -2.5, dy: -1.5), cornerRadius: 2.5),
                                with: .color(DarkroomTheme.accent.opacity(0.24))
                            )
                        }
                        let needleColor: Color = (isModified || isDragging || linkedPadActive)
                            ? DarkroomTheme.accent
                            : Color(white: 0.84)
                        context.fill(
                            Path(roundedRect: needleRect, cornerRadius: 1.2),
                            with: .color(needleColor)
                        )
                    }
                }
            }
            .frame(height: 22)
        }
        .padding(.vertical, 2)
        .contentShape(Rectangle())
        .overlay {
            HorizontalScrubOverlay(
                isEnabled: isEnabled,
                onBegin: {
                    let position = normalizedPosition(for: value)
                    scrubAccumulator = positionMapping == nil
                        ? min(max(value, range.lowerBound), range.upperBound)
                        : position
                    lastTickBucket = Int((position * Double(tickCount - 1)).rounded())
                    isDragging = true
                },
                onIncrementalDelta: { deltaX, viewWidth in
                    let usable = max(viewWidth - 8.0, 1.0)
                    applyRelativeDelta(deltaX: deltaX, usable: usable)
                },
                onEnd: {
                    isDragging = false
                },
                onDoubleTap: {
                    resetToDefault()
                }
            )
        }
    }

    private func applyRelativeDelta(deltaX: CGFloat, usable: CGFloat) {
        let delta = Double(deltaX / usable) * (positionMapping == nil ? span : 1.0)
        let limits = scrubRange
        scrubAccumulator = min(max(scrubAccumulator + delta, limits.lowerBound), limits.upperBound)

        var candidate = positionMapping?.valueForPosition(scrubAccumulator) ?? scrubAccumulator
        if let step, step > 0 {
            candidate = (candidate / step).rounded() * step
            candidate = min(max(candidate, range.lowerBound), range.upperBound)
        }

        let bucket = Int((normalizedPosition(for: candidate) * Double(tickCount - 1)).rounded())
        if bucket != lastTickBucket {
            lastTickBucket = bucket
            if step != nil {
                DarkroomHaptics.tick()
            }
        }

        if abs(candidate - value) > 1e-9 {
            value = candidate
        }
    }

    private func resetToDefault() {
        guard let defaultValue else { return }
        DarkroomHaptics.detent()
        withAnimation(.easeOut(duration: 0.14)) {
            if let onReset { onReset() } else { value = defaultValue }
            scrubAccumulator = positionMapping == nil ? defaultValue : normalizedPosition(for: defaultValue)
        }
    }
}

/// UIKit-backed horizontal-only pan & double-tap overlay.
/// Failing in `gestureRecognizerShouldBegin` for vertical swipes lets enclosing `ScrollView`s
/// scroll immediately with zero snagging, while horizontal swipes scrub smoothly and relatively.
private struct HorizontalScrubOverlay: UIViewRepresentable {
    var isEnabled: Bool
    var onBegin: () -> Void
    var onIncrementalDelta: (CGFloat, CGFloat) -> Void
    var onEnd: () -> Void
    var onDoubleTap: () -> Void

    func makeCoordinator() -> Coordinator {
        Coordinator(
            onBegin: onBegin,
            onIncrementalDelta: onIncrementalDelta,
            onEnd: onEnd,
            onDoubleTap: onDoubleTap
        )
    }

    func makeUIView(context: Context) -> UIView {
        let view = UIView(frame: .zero)
        view.backgroundColor = .clear
        view.isMultipleTouchEnabled = false

        let pan = UIPanGestureRecognizer(
            target: context.coordinator,
            action: #selector(Coordinator.handlePan(_:))
        )
        pan.maximumNumberOfTouches = 1
        pan.delegate = context.coordinator
        view.addGestureRecognizer(pan)

        let doubleTap = UITapGestureRecognizer(
            target: context.coordinator,
            action: #selector(Coordinator.handleDoubleTap(_:))
        )
        doubleTap.numberOfTapsRequired = 2
        doubleTap.cancelsTouchesInView = false
        view.addGestureRecognizer(doubleTap)

        context.coordinator.panRecognizer = pan
        context.coordinator.doubleTapRecognizer = doubleTap
        return view
    }

    func updateUIView(_ uiView: UIView, context: Context) {
        context.coordinator.onBegin = onBegin
        context.coordinator.onIncrementalDelta = onIncrementalDelta
        context.coordinator.onEnd = onEnd
        context.coordinator.onDoubleTap = onDoubleTap
        uiView.isUserInteractionEnabled = isEnabled
        context.coordinator.panRecognizer?.isEnabled = isEnabled
        context.coordinator.doubleTapRecognizer?.isEnabled = isEnabled
    }

    final class Coordinator: NSObject, UIGestureRecognizerDelegate {
        var onBegin: () -> Void
        var onIncrementalDelta: (CGFloat, CGFloat) -> Void
        var onEnd: () -> Void
        var onDoubleTap: () -> Void
        weak var panRecognizer: UIPanGestureRecognizer?
        weak var doubleTapRecognizer: UITapGestureRecognizer?

        init(
            onBegin: @escaping () -> Void,
            onIncrementalDelta: @escaping (CGFloat, CGFloat) -> Void,
            onEnd: @escaping () -> Void,
            onDoubleTap: @escaping () -> Void
        ) {
            self.onBegin = onBegin
            self.onIncrementalDelta = onIncrementalDelta
            self.onEnd = onEnd
            self.onDoubleTap = onDoubleTap
        }

        func gestureRecognizerShouldBegin(_ gestureRecognizer: UIGestureRecognizer) -> Bool {
            guard let pan = gestureRecognizer as? UIPanGestureRecognizer,
                  let view = pan.view else {
                return true
            }
            let t = pan.translation(in: view)
            let dx = abs(t.x)
            let dy = abs(t.y)
            if dx > 0.5 || dy > 0.5 {
                return dx > dy * 1.15
            }
            let v = pan.velocity(in: view)
            return abs(v.x) > abs(v.y) * 1.15
        }

        @objc func handlePan(_ pan: UIPanGestureRecognizer) {
            guard let view = pan.view else { return }
            switch pan.state {
            case .began:
                pan.setTranslation(.zero, in: view)
                onBegin()
            case .changed:
                let dx = pan.translation(in: view).x
                pan.setTranslation(.zero, in: view)
                if abs(dx) > 0 {
                    onIncrementalDelta(dx, view.bounds.width)
                }
            case .ended, .cancelled, .failed:
                onEnd()
            default:
                break
            }
        }

        @objc func handleDoubleTap(_ tap: UITapGestureRecognizer) {
            if tap.state == .ended {
                onDoubleTap()
            }
        }
    }
}

struct DarkroomTripleSlider: View {
    let title: LocalizedStringKey
    @Binding var x: Double
    @Binding var y: Double
    @Binding var z: Double
    let labels: (LocalizedStringKey, LocalizedStringKey, LocalizedStringKey)
    let range: ClosedRange<Double>
    var defaultValues: (Double, Double, Double)? = nil
    var format: String = "%.2f"

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title)
                .font(DarkroomFont.section)
                .tracking(0.6)
                .textCase(.uppercase)
                .foregroundStyle(DarkroomTheme.textMuted)

            DarkroomSlider(
                title: labels.0,
                value: $x,
                range: range,
                defaultValue: defaultValues?.0,
                format: format
            )
            DarkroomSlider(
                title: labels.1,
                value: $y,
                range: range,
                defaultValue: defaultValues?.1,
                format: format
            )
            DarkroomSlider(
                title: labels.2,
                value: $z,
                range: range,
                defaultValue: defaultValues?.2,
                format: format
            )
        }
        .padding(.vertical, 2)
    }
}

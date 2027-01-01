import SwiftUI

struct PreviewCanvasView: View {
    @Bindable var viewModel: EditorViewModel
    @Binding var isFullscreen: Bool
    var resizing = false
    @Environment(\.displayScale) private var displayScale

    @State private var scale: CGFloat = 1.0
    @State private var lastScale: CGFloat = 1.0
    @State private var offset: CGSize = .zero
    @State private var lastOffset: CGSize = .zero
    @State private var isButtonHoldingOriginal: Bool = false
    @State private var isPinching: Bool = false
    @State private var isPanning: Bool = false
    @GestureState private var isCanvasLongPressing: Bool = false

    private var isShowingOriginal: Bool {
        viewModel.originalUIImage != nil
            && !isPinching
            && !isPanning
            && (isButtonHoldingOriginal || isCanvasLongPressing)
    }

    var body: some View {
        GeometryReader { geo in
            ZStack {
                DarkroomTheme.background

                if let displayImage = activeDisplayImage {
                    Image(uiImage: displayImage)
                        .resizable()
                        .aspectRatio(contentMode: .fit)
                        .scaleEffect(scale)
                        .offset(offset)
                        .frame(width: geo.size.width, height: geo.size.height)
                        .clipped()
                        // Keep the zoomed image's hit area inside the canvas so it never covers the top bar.
                        .contentShape(Rectangle())
                        .gesture(zoomAndPanGesture(in: geo.size))
                        .simultaneousGesture(canvasHoldOriginalGesture)
                        .simultaneousGesture(
                            SpatialTapGesture(count: 2)
                                .onEnded { tap in
                                    if scale > 1.02 {
                                        resetZoomAndPan(animated: true)
                                    } else {
                                        let size = geo.size
                                        let image = displayImage.size
                                        let fit = min(size.width / image.width, size.height / image.height)
                                        func shift(_ point: CGFloat, _ span: CGFloat, _ length: CGFloat) -> CGFloat {
                                            let bound = length * fit / 2
                                            return 2 * min(bound, max(-bound, span / 2 - point))
                                        }
                                        withAnimation(.easeOut(duration: 0.2)) {
                                            scale = 3
                                            lastScale = scale
                                            offset = CGSize(width: shift(tap.location.x, size.width, image.width),
                                                            height: shift(tap.location.y, size.height, image.height))
                                            lastOffset = offset
                                        }
                                    }
                                }
                        )
                } else {
                    emptyState
                }

                // Top-left & Top-right status overlays
                VStack {
                    HStack(alignment: .top) {
                        if isShowingOriginal {
                            DarkroomBadge(text: "Original", color: DarkroomTheme.accent)
                                .padding(10)
                        } else if viewModel.isDownloadingRAWResources {
                            DarkroomStatusPill(text: "Downloading RAW Model…")
                                .padding(10)
                        } else if viewModel.isDecodingRAW {
                            DarkroomStatusPill(text: viewModel.sourceKind.isRAW ? "Decoding RAW…" : "Preparing photo…")
                                .padding(10)
                        } else if viewModel.isApplyingLens {
                            DarkroomStatusPill(text: "Applying Lens…")
                                .padding(10)
                        } else if let statusText = viewModel.renderTimingLabel {
                            DarkroomTimingPill(text: statusText, isRendering: viewModel.isRendering)
                                .padding(10)
                        }

                        Spacer()

                        if viewModel.showHistogram && !isShowingOriginal {
                            HistogramView(data: viewModel.histogram)
                                .padding(10)
                        }
                    }

                    Spacer()

                    // Bottom control bar inside canvas
                    HStack(spacing: 8) {
                        if viewModel.originalUIImage != nil {
                            holdOriginalButton
                        }

                        Spacer()

                        if scale > 1.02 {
                            Button {
                                resetZoomAndPan(animated: true)
                            } label: {
                                Text("\(String(format: "%.1fx", scale))")
                                    .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                                    .monospacedDigit()
                                    .padding(.horizontal, 8)
                                    .padding(.vertical, 5)
                                    .background(Color.black.opacity(0.62), in: RoundedRectangle(cornerRadius: 4, style: .continuous))
                                    .foregroundStyle(DarkroomTheme.textPrimary)
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 4, style: .continuous)
                                            .strokeBorder(Color.white.opacity(0.16), lineWidth: 0.5)
                                    )
                            }
                            .buttonStyle(.plain)
                        }

                        Button {
                            DarkroomHaptics.tick()
                            withAnimation(.easeInOut(duration: 0.18)) {
                                viewModel.showHistogram.toggle()
                            }
                        } label: {
                            Image(systemName: "chart.bar.fill")
                                .font(.system(size: 11, weight: .medium))
                                .frame(width: 28, height: 26)
                                .background(
                                    viewModel.showHistogram ? DarkroomTheme.accentMuted : Color.black.opacity(0.62),
                                    in: RoundedRectangle(cornerRadius: 4, style: .continuous)
                                )
                                .foregroundStyle(viewModel.showHistogram ? DarkroomTheme.accent : DarkroomTheme.textPrimary)
                                .overlay(
                                    RoundedRectangle(cornerRadius: 4, style: .continuous)
                                        .strokeBorder(
                                            viewModel.showHistogram ? DarkroomTheme.accent.opacity(0.55) : Color.white.opacity(0.16),
                                            lineWidth: 0.5
                                        )
                                )
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("Histogram")

                        if viewModel.originalUIImage != nil {
                            fullscreenButton
                        }
                    }
                    .padding(.horizontal, 10)
                    .padding(.bottom, 10)
                }
            }
            .onChange(of: resizing ? nil : geo.size, initial: true) { _, size in
                if let size { viewModel.updatePreviewCanvas(size: size, displayScale: displayScale) }
            }
            .onChange(of: displayScale) { _, newScale in
                viewModel.updatePreviewCanvas(size: geo.size, displayScale: newScale)
            }
            .onChange(of: viewModel.sourceRevision) { _, _ in
                resetZoomAndPan(animated: false)
                isButtonHoldingOriginal = false
            }
        }
    }

    private var fullscreenButton: some View {
        Button {
            DarkroomHaptics.tick()
            withAnimation(.spring(response: 0.28, dampingFraction: 0.88)) {
                isFullscreen.toggle()
            }
        } label: {
            Image(systemName: isFullscreen
                  ? "arrow.down.right.and.arrow.up.left"
                  : "arrow.up.left.and.arrow.down.right")
                .font(.system(size: 11, weight: .medium))
                .frame(width: 28, height: 26)
                .background(
                    isFullscreen ? DarkroomTheme.accentMuted : Color.black.opacity(0.62),
                    in: RoundedRectangle(cornerRadius: 4, style: .continuous)
                )
                .foregroundStyle(isFullscreen ? DarkroomTheme.accent : DarkroomTheme.textPrimary)
                .overlay(
                    RoundedRectangle(cornerRadius: 4, style: .continuous)
                        .strokeBorder(
                            isFullscreen ? DarkroomTheme.accent.opacity(0.55) : Color.white.opacity(0.16),
                            lineWidth: 0.5
                        )
                )
        }
        .buttonStyle(.plain)
        .accessibilityLabel(isFullscreen ? "Exit Fullscreen" : "Fullscreen Preview")
    }

    private func resetZoomAndPan(animated: Bool) {
        let apply = {
            scale = 1.0
            lastScale = 1.0
            offset = .zero
            lastOffset = .zero
            isPinching = false
            isPanning = false
        }
        if animated {
            withAnimation(.spring(response: 0.26, dampingFraction: 0.85), apply)
        } else {
            apply()
        }
    }

    private var activeDisplayImage: UIImage? {
        if isShowingOriginal {
            return viewModel.originalUIImage ?? viewModel.renderedUIImage
        }
        return viewModel.renderedUIImage ?? viewModel.originalUIImage
    }

    private var holdOriginalButton: some View {
        Image(systemName: isShowingOriginal ? "eye.fill" : "eye")
            .font(.system(size: 11, weight: .medium))
            .frame(width: 28, height: 26)
            .background(
                isShowingOriginal ? DarkroomTheme.accent : Color.black.opacity(0.62),
                in: RoundedRectangle(cornerRadius: 4, style: .continuous)
            )
            .foregroundStyle(isShowingOriginal ? Color.black : DarkroomTheme.textPrimary)
            .overlay(
                RoundedRectangle(cornerRadius: 4, style: .continuous)
                    .strokeBorder(
                        isShowingOriginal ? DarkroomTheme.accent : Color.white.opacity(0.16),
                        lineWidth: 0.5
                    )
            )
            .contentShape(Rectangle())
            .accessibilityLabel("Hold for Original")
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { _ in
                        if !isButtonHoldingOriginal { isButtonHoldingOriginal = true }
                    }
                    .onEnded { _ in
                        isButtonHoldingOriginal = false
                    }
            )
    }

    private var emptyState: some View {
        VStack(spacing: 12) {
            if viewModel.isDecodingRAW || viewModel.isRendering {
                ProgressView()
                    .tint(DarkroomTheme.accent)
                Text("Rendering…")
                    .font(DarkroomFont.note)
                    .foregroundStyle(DarkroomTheme.textSecondary)
            } else {
                Image(systemName: "film.stack")
                    .font(.system(size: 38))
                    .foregroundStyle(DarkroomTheme.textMuted)
                Text("No Image Loaded")
                    .font(DarkroomFont.action)
                    .foregroundStyle(DarkroomTheme.textPrimary)
                Text("Import a ProRAW DNG, RAW, or photo to begin")
                    .font(DarkroomFont.note)
                    .foregroundStyle(DarkroomTheme.textSecondary)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 32)
            }
        }
    }

    /// Press-and-hold on the preview canvas shows the original image at any zoom level
    /// without flashing on taps, double-taps, pans, or pinches.
    private var canvasHoldOriginalGesture: some Gesture {
        LongPressGesture(minimumDuration: 0.22, maximumDistance: 10)
            .sequenced(before: DragGesture(minimumDistance: 0))
            .updating($isCanvasLongPressing) { value, state, _ in
                switch value {
                case .second(true, _):
                    state = true
                default:
                    state = false
                }
            }
    }

    private func zoomAndPanGesture(in size: CGSize) -> some Gesture {
        let magnify = MagnifyGesture()
            .onChanged { value in
                isPinching = true
                let next = lastScale * value.magnification
                scale = min(max(next, 1.0), 8.0)
            }
            .onEnded { _ in
                isPinching = false
                lastScale = scale
                if scale <= 1.01 {
                    withAnimation(.easeOut(duration: 0.15)) {
                        scale = 1.0
                        lastScale = 1.0
                        offset = .zero
                        lastOffset = .zero
                    }
                }
            }

        let drag = DragGesture(minimumDistance: 10)
            .onChanged { value in
                guard scale > 1.0, !isCanvasLongPressing else { return }
                isPanning = true
                let maxX = size.width * (scale - 1.0) * 0.5
                let maxY = size.height * (scale - 1.0) * 0.5
                offset = CGSize(
                    width: min(max(lastOffset.width + value.translation.width, -maxX), maxX),
                    height: min(max(lastOffset.height + value.translation.height, -maxY), maxY)
                )
            }
            .onEnded { _ in
                lastOffset = offset
                isPanning = false
            }

        return SimultaneousGesture(magnify, drag)
    }
}

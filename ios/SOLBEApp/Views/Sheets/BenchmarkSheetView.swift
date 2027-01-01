import CoreGraphics
import CoreML
import Foundation
import Metal
import OpticalBokehKit
import SpektrafilmCore
import SwiftUI
import UIKit

struct BenchmarkEntry: Identifiable, Sendable {
    let id = UUID()
    let category: String
    let title: String
    let detail: String
    let metric: String
    let note: String?
}

struct BenchmarkSheetView: View {
    @Environment(\.dismiss) private var dismiss
    @Bindable var viewModel: EditorViewModel

    @State private var includeHPlusANE = false
    @State private var includeMatMul = true
    @State private var includeComputePlan = true
    @State private var isRunning = false
    @State private var progressFraction: Double = 0.0
    @State private var currentStage: String = ""
    @State private var results: [BenchmarkEntry] = []
    @State private var errorMessage: String?
    @State private var copiedReport = false
    @State private var runTask: Task<Void, Never>?

    private var deviceModelCode: String {
        var sysinfo = utsname()
        uname(&sysinfo)
        return withUnsafePointer(to: &sysinfo.machine) {
            $0.withMemoryRebound(to: CChar.self, capacity: 1) { String(cString: $0) }
        }
    }

    private var gpuName: String {
        MetalSimulationBackend.shared.metalDevice?.name ?? MTLCreateSystemDefaultDevice()?.name ?? "Unknown GPU"
    }

    private var memoryGBText: String {
        String(format: "%.1f GB", Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824.0)
    }

    var body: some View {
        VStack(spacing: 0) {
            topBar

            Rectangle()
                .fill(DarkroomTheme.border)
                .frame(height: 0.5)

            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    deviceCard

                    if !viewModel.isExporting,
                       (viewModel.lastExportTelemetryLog != nil || viewModel.lastExportMemorySnapshot != nil) {
                        ExportBenchmarkLogCard(
                            log: viewModel.lastExportTelemetryLog,
                            memorySnapshot: viewModel.lastExportMemorySnapshot
                        )
                    }

                    optionsCard
                    if let error = LensEmulationEngine.shared.depthModels.importError {
                        Text(error.localizedDescription)
                            .font(DarkroomFont.note)
                    }

                    if isRunning || !currentStage.isEmpty {
                        progressCard
                    }

                    if let errorMessage {
                        Text(errorMessage)
                            .font(.system(size: 11.5))
                            .foregroundStyle(.red)
                            .padding(10)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(DarkroomTheme.card, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                    }

                    if !results.isEmpty {
                        resultsCard
                    }
                }
                .padding(16)
            }
            .scrollIndicators(.hidden)
            .background(DarkroomTheme.panel)

            bottomBar
        }
        .background(DarkroomTheme.background.ignoresSafeArea())
        .preferredColorScheme(.dark)
        .interactiveDismissDisabled(isRunning)
        .onDisappear {
            runTask?.cancel()
        }
    }

    private var topBar: some View {
        HStack {
            Text("Benchmark")
                .font(.system(size: 15, weight: .semibold))
                .foregroundStyle(DarkroomTheme.textPrimary)
            Spacer()
            if !results.isEmpty && !isRunning {
                Button {
                    UIPasteboard.general.string = markdownReport()
                    DarkroomHaptics.tick()
                    copiedReport = true
                    Task {
                        try? await Task.sleep(nanoseconds: 1_500_000_000)
                        copiedReport = false
                    }
                } label: {
                    Label(copiedReport ? "Copied" : "Copy Report", systemImage: copiedReport ? "checkmark" : "doc.on.doc")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(DarkroomTheme.accent)
                }
            }
            Button("Close") {
                runTask?.cancel()
                dismiss()
            }
            .font(.system(size: 13.5, weight: .medium))
            .foregroundStyle(DarkroomTheme.textSecondary)
            .disabled(isRunning)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 13)
        .background(DarkroomTheme.card)
    }

    private var deviceCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("DEVICE TELEMETRY")
                .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                .tracking(0.8)
                .foregroundStyle(DarkroomTheme.textMuted)

            telemetryRow("Hardware", "\(deviceModelCode) · \(memoryGBText)")
            telemetryRow("GPU", gpuName)
            telemetryRow("OS", ProcessInfo.processInfo.operatingSystemVersionString)
            if viewModel.nativeWidth > 0 && viewModel.nativeHeight > 0 {
                telemetryRow("Target Photo", "\(viewModel.nativeWidth)×\(viewModel.nativeHeight) (\(sourceKindLabel(viewModel.sourceKind)))")
            } else {
                telemetryRow("Target Photo", "Test Chart")
            }
        }
        .padding(12)
        .background(DarkroomTheme.card, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .strokeBorder(DarkroomTheme.border, lineWidth: 0.5)
        )
    }

    private func telemetryRow(_ key: String, _ value: String) -> some View {
        HStack {
            Text(key)
                .font(.system(size: 11, design: .monospaced))
                .foregroundStyle(DarkroomTheme.textMuted)
            Spacer()
            Text(value)
                .font(.system(size: 11, weight: .medium, design: .monospaced))
                .foregroundStyle(DarkroomTheme.textPrimary)
                .lineLimit(1)
        }
    }

    private var optionsCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("BENCHMARK OPTIONS")
                .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                .tracking(0.8)
                .foregroundStyle(DarkroomTheme.textMuted)

            DarkroomToggle(title: "Compare ANE (.all) on H+", isOn: $includeHPlusANE)
                .disabled(isRunning)

            DarkroomToggle(title: "GPU matmul (TensorOps vs MPSGraph)", isOn: $includeMatMul)
                .disabled(isRunning)

            DarkroomToggle(title: "H+ compute plan (cost per operator)", isOn: $includeComputePlan)
                .disabled(isRunning)
        }
        .padding(12)
        .background(DarkroomTheme.card, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .strokeBorder(DarkroomTheme.border, lineWidth: 0.5)
        )
    }

    private var progressCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            ProgressView(value: min(max(progressFraction, 0), 1))
                .tint(DarkroomTheme.accent)
            Text(currentStage)
                .font(.system(size: 11, design: .monospaced))
                .foregroundStyle(DarkroomTheme.textSecondary)
        }
        .padding(12)
        .background(DarkroomTheme.card, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
    }

    private var resultsCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("RESULTS")
                .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                .tracking(0.8)
                .foregroundStyle(DarkroomTheme.textMuted)

            ForEach(results) { row in
                VStack(alignment: .leading, spacing: 3) {
                    HStack(alignment: .firstTextBaseline) {
                        Text(row.category)
                            .font(.system(size: 9, weight: .semibold, design: .monospaced))
                            .foregroundStyle(DarkroomTheme.accent)
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1)
                            .background(DarkroomTheme.accentMuted, in: RoundedRectangle(cornerRadius: 3))
                        Text(row.title)
                            .font(.system(size: 12, weight: .semibold))
                            .foregroundStyle(DarkroomTheme.textPrimary)
                        Spacer()
                        Text(row.metric)
                            .font(.system(size: 12.5, weight: .bold, design: .monospaced))
                            .foregroundStyle(DarkroomTheme.textPrimary)
                    }
                    HStack {
                        Text(row.detail)
                            .font(.system(size: 10.5, design: .monospaced))
                            .foregroundStyle(DarkroomTheme.textSecondary)
                        Spacer()
                        if let note = row.note {
                            Text(note)
                                .font(.system(size: 10, design: .monospaced))
                                .foregroundStyle(DarkroomTheme.textMuted)
                        }
                    }
                }
                .padding(.vertical, 4)

                if row.id != results.last?.id {
                    Rectangle().fill(DarkroomTheme.border).frame(height: 0.5)
                }
            }
        }
        .padding(12)
        .background(DarkroomTheme.card, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .strokeBorder(DarkroomTheme.border, lineWidth: 0.5)
        )
    }

    private var bottomBar: some View {
        HStack {
            if isRunning {
                Button {
                    runTask?.cancel()
                } label: {
                    Text("Cancel")
                        .font(.system(size: 13.5, weight: .semibold))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 11)
                        .foregroundStyle(.red)
                        .background(DarkroomTheme.card, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                }
            } else {
                Button {
                    startBenchmark()
                } label: {
                    Text(results.isEmpty ? "Run Benchmark" : "Run Again")
                        .font(.system(size: 13.5, weight: .semibold))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 11)
                        .foregroundStyle(Color.black)
                        .background(DarkroomTheme.accent, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                }
            }
        }
        .padding(16)
        .background(DarkroomTheme.card)
    }

    private func startBenchmark() {
        guard !isRunning else { return }
        results = []
        errorMessage = nil
        isRunning = true
        progressFraction = 0.02
        currentStage = String(localized: "Preparing benchmark…")

        let source = viewModel.activeSource ?? SpektrafilmResourceLocator.sampleChartURL.map { ActiveImageSource.fileURL($0) }
        let rawParams = viewModel.proRAWParams
        var filmParams = viewModel.effectiveFilmParams
        filmParams.io.outputColorSpace = ExportColorSpace.displayP3.rawValue
        filmParams.io.outputCCTFEncoding = true
        filmParams.settings.previewMode = false
        filmParams.io.inputColorSpace = "Display P3"
        filmParams.io.inputCCTFDecoding = false
        let digestedFilmParams = ParamsBuilder.digestParams(filmParams, applyStocksSpecifics: false)
        let lensSettings = viewModel.lensSettings
        let exif = viewModel.opticalEXIF
        let runHPlusANE = includeHPlusANE
        let runMatMul = includeMatMul
        let runComputePlan = includeComputePlan

        runTask = Task {
            let idleWasDisabled = UIApplication.shared.isIdleTimerDisabled
            UIApplication.shared.isIdleTimerDisabled = true
            defer {
                UIApplication.shared.isIdleTimerDisabled = idleWasDisabled
                isRunning = false
            }

            do {
                guard let source else {
                    throw EditorError.sampleChartMissing
                }
                guard let gpuDevice = MetalSimulationBackend.shared.metalDevice ?? MTLCreateSystemDefaultDevice() else {
                    throw MetalEngineError.metalUnavailable
                }

                let benchOutcome: [BenchmarkEntry] = try await Task.detached(priority: .userInitiated) {
                    let prevCU = LensEmulationEngine.shared.depthComputeUnits
                    defer {
                        LensEmulationEngine.shared.setDepthComputeUnits(prevCU)
                        LensEmulationEngine.shared.unloadDepthModel()
                        LensEmulationEngine.shared.releaseTransientGPUCache()
                        MetalSimulationBackend.shared.releaseTransientResources()
                    }
                    MetalSimulationBackend.shared.releaseTransientResources()
                    LensEmulationEngine.shared.releaseTransientGPUCache()
                    LensEmulationEngine.shared.unloadDepthModel()

                    let update: @Sendable (Double, String) -> Void = { p, text in
                        Task { @MainActor in
                            progressFraction = p
                            currentStage = text
                        }
                    }
                    let appendRow: @Sendable (BenchmarkEntry) -> Void = { entry in
                        Task { @MainActor in
                            results.append(entry)
                        }
                    }

                    var rows: [BenchmarkEntry] = []
                    @inline(__always)
                    func record(_ entry: BenchmarkEntry) {
                        rows.append(entry)
                        appendRow(entry)
                    }

                    let tTotal0 = CFAbsoluteTimeGetCurrent()

                    // 0. GPU matmul (ViT-L linear layer shapes): Metal 4 TensorOps (GPU Neural Accelerators on
                    //    A19 / M5) vs MPSGraph GPU-only (what Core ML's GPU path uses) vs classic simdgroup_matrix.
                    //    TensorOps clearly faster than MPSGraph => custom kernels for the depth model can pay off.
                    if runMatMul {
                        update(0.02, String(localized: "Benchmarking GPU matmul (TensorOps vs MPSGraph)…"))
                        let mm = MatMulAcceleratorBench.run(device: gpuDevice) { label in
                            update(0.03, "MatMul · \(label)")
                        }
                        try Task.checkCancellation()
                        for r in mm {
                            if let ms = r.ms, let tf = r.tflops {
                                record(BenchmarkEntry(
                                    category: "MATMUL",
                                    title: "\(r.shape) · \(r.method)",
                                    detail: String(format: "%.2f ms/matmul · maxRelErr %.1e", ms, r.maxRelError ?? 0),
                                    metric: String(format: "%.2f TFLOPS", tf),
                                    note: nil
                                ))
                            } else {
                                record(BenchmarkEntry(
                                    category: "MATMUL",
                                    title: "\(r.shape) · \(r.method)",
                                    detail: r.error ?? "failed",
                                    metric: "ERR",
                                    note: "failed"
                                ))
                            }
                        }
                        // Attention at the H+ 2048 sequence length (12,293 tokens): FP32 (current export) vs FP16.
                        update(0.04, "MatMul · SDPA FP32 vs FP16…")
                        let att = MatMulAcceleratorBench.runAttention(device: gpuDevice)
                        try Task.checkCancellation()
                        for r in att {
                            record(BenchmarkEntry(
                                category: "SDPA",
                                title: "\(r.shape) · \(r.method)",
                                detail: r.ms.map { String(format: "%.1f ms · FP16 vs FP32 maxRelErr %@", $0,
                                                          r.maxRelError.map { String(format: "%.1e", $0) } ?? "-") }
                                    ?? (r.error ?? "failed"),
                                metric: r.tflops.map { String(format: "%.2f TFLOPS", $0) } ?? "ERR",
                                note: nil
                            ))
                        }
                        if att.count == 2, let f32 = att[0].tflops, let f16 = att[1].tflops, f32 > 0 {
                            // H+ 2048 attention is ~24.8 TFLOP: projected time at each rate.
                            record(BenchmarkEntry(
                                category: "SDPA",
                                title: "H+ attention 24.8 TFLOP · FP16 / FP32",
                                detail: String(format: "projected %.1f s (FP32) → %.1f s (FP16)", 24.8 / f32, 24.8 / f16),
                                metric: String(format: "%.2f×", f16 / f32),
                                note: nil
                            ))
                        }

                        // Per shape: best TensorOps vs MPSGraph GPU-only.
                        for shape in Set(mm.map(\.shape)).sorted() {
                            let rows = mm.filter { $0.shape == shape }
                            let bestTensor = rows.filter { $0.method.hasPrefix("TensorOps") }.compactMap(\.tflops).max()
                            let graphGPU = rows.first { $0.method.hasPrefix("MPSGraph") && $0.method.contains("GPU") }?.tflops
                            if let bt = bestTensor, let g = graphGPU, g > 0 {
                                record(BenchmarkEntry(
                                    category: "MATMUL",
                                    title: "\(shape) · TensorOps / MPSGraph",
                                    detail: String(format: "best TensorOps %.2f TF vs MPSGraph GPU %.2f TF", bt, g),
                                    metric: String(format: "%.2f×", bt / g),
                                    note: bt / g > 1.3 ? "Neural Accelerator 効果あり" : "差なし"
                                ))
                            }
                        }
                    }

                    // 1. Decode: GPU-Direct vs Legacy CPU ImageBuffer
                    update(0.06, String(localized: "Benchmarking RAW / photo decode…"))
                    try Task.checkCancellation()
                    let tDecGPU0 = CFAbsoluteTimeGetCurrent()
                    let texRes = try EditorViewModel.decodeToTexture(
                        source: source,
                        params: rawParams,
                        device: gpuDevice,
                        maxLongEdge: nil,
                        preferLatestDecoder: false
                    )
                    let gpuDecodeMs = (CFAbsoluteTimeGetCurrent() - tDecGPU0) * 1000.0
                    let srcTex = texRes.texture

                    let tDecCPU0 = CFAbsoluteTimeGetCurrent()
                    _ = try EditorViewModel.decode(
                        source: source,
                        params: rawParams,
                        maxLongEdge: nil,
                        preferLatestDecoder: false
                    )
                    let cpuDecodeMs = (CFAbsoluteTimeGetCurrent() - tDecCPU0) * 1000.0
                    let decSpeedup = cpuDecodeMs / max(gpuDecodeMs, 0.1)
                    record(BenchmarkEntry(
                        category: "DECODE",
                        title: "RAW / Photo Decode",
                        detail: "\(srcTex.width)×\(srcTex.height) · CPU \(Int(cpuDecodeMs)) ms → GPU-Direct \(Int(gpuDecodeMs)) ms",
                        metric: "\(Int(gpuDecodeMs)) ms",
                        note: String(format: "%.1f× faster", decSpeedup)
                    ))

                    // 2. Depth Pro 2 S (512px) GPU & ANE (.all)
                    let models = LensEmulationEngine.shared.depthModels
                    var benchDepthTex: MTLTexture?
                    if models.importError == nil,
                       let sCG = try? ProRAWDecoder.makeDepthSDRCGImage(fromSource: source, maxLongEdge: 1024) {
                        for (cuLabel, cu) in [("GPU", MLComputeUnits.cpuAndGPU), ("ANE (.all)", MLComputeUnits.all)] {
                            try Task.checkCancellation()
                            update(cu == .cpuAndGPU ? 0.18 : 0.25, "Depth Pro 2 S (\(cuLabel))…")
                            do {
                                LensEmulationEngine.shared.setDepthComputeUnits(cu)
                                let tCold = CFAbsoluteTimeGetCurrent()
                                let tex = try LensEmulationEngine.shared.estimateDepthTexture(
                                    from: sCG,
                                    focalLength35mmEquiv: exif.effectiveFocalLength35mmEquiv,
                                    variant: .small
                                )
                                let coldMs = (CFAbsoluteTimeGetCurrent() - tCold) * 1000.0
                                let tWarm = CFAbsoluteTimeGetCurrent()
                                let warmTex = try LensEmulationEngine.shared.estimateDepthTexture(
                                    from: sCG,
                                    focalLength35mmEquiv: exif.effectiveFocalLength35mmEquiv,
                                    variant: .small
                                )
                                let warmMs = (CFAbsoluteTimeGetCurrent() - tWarm) * 1000.0
                                if benchDepthTex == nil { benchDepthTex = warmTex }
                                record(BenchmarkEntry(
                                    category: "DEPTH S",
                                    title: "Depth S 512px (\(cuLabel))",
                                    detail: "load+1st \(Int(coldMs)) ms · \(tex.width)×\(tex.height)",
                                    metric: "\(Int(warmMs)) ms",
                                    note: "warm"
                                ))
                            } catch is CancellationError {
                                throw CancellationError()
                            } catch {
                                record(BenchmarkEntry(
                                    category: "DEPTH S",
                                    title: "Depth S 512px (\(cuLabel))",
                                    detail: error.localizedDescription,
                                    metric: "ERR",
                                    note: "failed"
                                ))
                            }
                        }
                        LensEmulationEngine.shared.unloadDepthModel()
                    }

                    // 3. Depth Pro 2 H+ tiers (only runs tiers actually present inside the model)
                    let hTiers = models.exportChoices.filter { $0 == .huge2048 }

                    let computeConfigs: [(String, MLComputeUnits)] = runHPlusANE
                        ? [("GPU", .cpuAndGPU), ("ANE (.all)", .all)]
                        : [("GPU", .cpuAndGPU)]

                    for (ci, (cuLabel, cu)) in computeConfigs.enumerated() {
                        LensEmulationEngine.shared.setDepthComputeUnits(cu)
                        for (ti, variant) in hTiers.enumerated() {
                            try Task.checkCancellation()
                            let frac = 0.32 + 0.34 * Double(ci * max(hTiers.count, 1) + ti) / Double(max(computeConfigs.count * hTiers.count, 1))
                            update(frac, "\(variant.shortLabel) (\(cuLabel))…")
                            let edge = EditorViewModel.depthInputLongEdge(for: variant)
                            if let hCG = try? ProRAWDecoder.makeDepthSDRCGImage(fromSource: source, maxLongEdge: edge) {
                                do {
                                    let t0 = CFAbsoluteTimeGetCurrent()
                                    let hTex = try LensEmulationEngine.shared.estimateDepthTexture(
                                        from: hCG,
                                        focalLength35mmEquiv: exif.effectiveFocalLength35mmEquiv,
                                        variant: variant
                                    )
                                    let elapsed = CFAbsoluteTimeGetCurrent() - t0
                                    benchDepthTex = hTex
                                    record(BenchmarkEntry(
                                        category: "DEPTH H+",
                                        title: "\(variant.shortLabel) (\(cuLabel))",
                                        detail: "\(hTex.width)×\(hTex.height)",
                                        metric: String(format: "%.2f s", elapsed),
                                        note: nil
                                    ))
                                } catch is CancellationError {
                                    throw CancellationError()
                                } catch {
                                    record(BenchmarkEntry(
                                        category: "DEPTH H+",
                                        title: "\(variant.shortLabel) (\(cuLabel))",
                                        detail: error.localizedDescription,
                                        metric: "ERR",
                                        note: "failed"
                                    ))
                                }
                            }
                        }
                        LensEmulationEngine.shared.unloadDepthModel()
                    }
                    LensEmulationEngine.shared.setDepthComputeUnits(.cpuAndGPU)

                    // 3b. H+ compute plan: Core ML's estimated cost per operator type and preferred device
                    //     (Xcode's Performance Report runs out of memory on this model on iPhone).
                    if runComputePlan, models.importError == nil, let hURL = LensEmulationEngine.shared.hugeDepthModelURL {
                        try Task.checkCancellation()
                        update(0.68, String(localized: "Analyzing H+ compute plan…"))
                        let aspect = Double(srcTex.width) / Double(max(srcTex.height, 1))
                        let fn = await DepthComputePlanReport.functionName(in: hURL, longSide: 2048, aspect: aspect)
                        do {
                            let rep = try await DepthComputePlanReport.analyze(compiledModelURL: hURL, functionName: fn)
                            record(BenchmarkEntry(
                                category: "PLAN H+",
                                title: "Compute plan \(rep.functionName ?? "main") (GPU)",
                                detail: String(format: "%d ops · plan load %.1f s · CPU ops %d", rep.operationCount,
                                               rep.loadSeconds, rep.cpuOperations.count),
                                metric: String(format: "CPU %.1f%%", rep.cpuCostShare * 100),
                                note: "estimated cost"
                            ))
                            for r in rep.rows.prefix(12) {
                                let dev = r.devices.sorted { $0.key < $1.key }.map { "\($0.key) \($0.value)" }
                                    .joined(separator: ", ")
                                record(BenchmarkEntry(
                                    category: "PLAN H+",
                                    title: "\(r.op) ×\(r.count)",
                                    detail: dev,
                                    metric: String(format: "%.1f%%", r.costShare * 100),
                                    note: nil
                                ))
                            }
                            for c in rep.cpuOperations {
                                record(BenchmarkEntry(category: "PLAN H+", title: "CPU fallback", detail: c,
                                                      metric: "CPU", note: nil))
                            }
                        } catch {
                            record(BenchmarkEntry(category: "PLAN H+", title: "Compute plan", detail: error.localizedDescription,
                                                  metric: "ERR", note: "failed"))
                        }
                    }

                    // 4. Layered Bokeh (GPU-Direct)
                    var filmInputTex = srcTex
                    if let firstLens = LensEmulationEngine.shared.availableCatalogEntries.first,
                       let depthTex = benchDepthTex {
                        try Task.checkCancellation()
                        update(0.72, String(localized: "Benchmarking Layered Bokeh (GPU-Direct)…"))
                        do {
                            var benchLens = lensSettings
                            if benchLens.selectedLensID == nil { benchLens.selectedLensID = firstLens.id }
                            let bokehRes = try LensEmulationEngine.shared.applyBokehToTexture(
                                sourceTexture: srcTex,
                                depthMetersTexture: depthTex,
                                settings: benchLens,
                                exif: exif,
                                quality: .layered
                            )
                            filmInputTex = bokehRes.texture
                            LensEmulationEngine.shared.releaseTransientGPUCache()
                            record(BenchmarkEntry(
                                category: "BOKEH",
                                title: "Layered Bokeh (GPU-Direct)",
                                detail: "\(filmInputTex.width)×\(filmInputTex.height) · zero readback",
                                metric: String(format: "%.2f s", bokehRes.elapsedSeconds),
                                note: firstLens.shortName
                            ))
                        } catch is CancellationError {
                            throw CancellationError()
                        } catch {
                            record(BenchmarkEntry(
                                category: "BOKEH",
                                title: "Layered Bokeh (GPU-Direct)",
                                detail: error.localizedDescription,
                                metric: "ERR",
                                note: "failed"
                            ))
                        }
                    }

                    // 5. Film Simulation (GPU-Direct)
                    try Task.checkCancellation()
                    update(0.84, String(localized: "Benchmarking Film Simulation (GPU-Direct)…"))
                    var encodeInputTex = filmInputTex
                    do {
                        let tFilm0 = CFAbsoluteTimeGetCurrent()
                        let simRes = try await MetalSimulationBackend.shared.simulateTexture(
                            inputTexture: filmInputTex,
                            params: digestedFilmParams
                        )
                        let filmSec = CFAbsoluteTimeGetCurrent() - tFilm0
                        encodeInputTex = simRes.texture
                        record(BenchmarkEntry(
                            category: "FILM",
                            title: "SOLBE (GPU-Direct)",
                            detail: "\(simRes.texture.width)×\(simRes.texture.height) · Display P3",
                            metric: String(format: "%.2f s", filmSec),
                            note: nil
                        ))
                    } catch is CancellationError {
                        throw CancellationError()
                    } catch {
                        record(BenchmarkEntry(
                            category: "FILM",
                            title: "SOLBE (GPU-Direct)",
                            detail: error.localizedDescription,
                            metric: "ERR",
                            note: "failed"
                        ))
                    }

                    // 6. Export Encode (HW HEIC & JPEG)
                    try Task.checkCancellation()
                    update(0.93, String(localized: "Benchmarking Hardware HEIC & JPEG Export…"))
                    do {
                        let tHeic0 = CFAbsoluteTimeGetCurrent()
                        let heicData = try ImageExporter.exportData(
                            texture: encodeInputTex,
                            device: gpuDevice,
                            options: ExportOptions(format: .heic, colorSpace: .displayP3, isDisplayEncoded: true, quality: 0.92, metadata: texRes.metadata)
                        )
                        let heicMs = (CFAbsoluteTimeGetCurrent() - tHeic0) * 1000.0

                        let tJpg0 = CFAbsoluteTimeGetCurrent()
                        let jpgData = try ImageExporter.exportData(
                            texture: encodeInputTex,
                            device: gpuDevice,
                            options: ExportOptions(format: .jpeg, colorSpace: .displayP3, isDisplayEncoded: true, quality: 0.94, metadata: texRes.metadata)
                        )
                        let jpgMs = (CFAbsoluteTimeGetCurrent() - tJpg0) * 1000.0
                        let mbHeic = Double(heicData.count) / 1_048_576.0
                        let mbJpg = Double(jpgData.count) / 1_048_576.0
                        record(BenchmarkEntry(
                            category: "ENCODE",
                            title: "HW Encode (HEIC / JPEG)",
                            detail: String(format: "HEIC %.1f MB (%.0f ms) · JPEG %.1f MB (%.0f ms)", mbHeic, heicMs, mbJpg, jpgMs),
                            metric: "\(Int(heicMs)) / \(Int(jpgMs)) ms",
                            note: "GPU zero-copy"
                        ))
                    } catch is CancellationError {
                        throw CancellationError()
                    } catch {
                        record(BenchmarkEntry(
                            category: "ENCODE",
                            title: "HW Encode (HEIC / JPEG)",
                            detail: error.localizedDescription,
                            metric: "ERR",
                            note: "failed"
                        ))
                    }
                    let totalSec = CFAbsoluteTimeGetCurrent() - tTotal0
                    record(BenchmarkEntry(
                        category: "TOTAL",
                        title: "Benchmark Suite Total",
                        detail: "All stages completed",
                        metric: String(format: "%.2f s", totalSec),
                        note: nil
                    ))
                    return rows
                }.value

                results = benchOutcome
                progressFraction = 1.0
                currentStage = String(localized: "Done")
            } catch is CancellationError {
                currentStage = String(localized: "Cancelled")
            } catch {
                errorMessage = EditorViewModel.userMessage(for: error)
                currentStage = ""
            }
        }
    }

    private func sourceKindLabel(_ kind: SourceImageKind) -> String {
        switch kind {
        case .sample: return "Sample"
        case .standard: return "Standard"
        case .bayerRAW: return "Bayer RAW"
        case .appleProRAW: return "ProRAW"
        }
    }

    private func markdownReport() -> String {
        var lines: [String] = [
            "### SOLBE On-Device Benchmark",
            "- Device: `\(deviceModelCode)` (\(memoryGBText)) · GPU: `\(gpuName)`",
            "- OS: `\(ProcessInfo.processInfo.operatingSystemVersionString)`",
            "",
            "| Stage | Metric | Detail |",
            "|---|---|---|",
        ]
        for r in results {
            let note = r.note.map { " (\($0))" } ?? ""
            lines.append("| \(r.category) · \(r.title) | **\(r.metric)**\(note) | \(r.detail) |")
        }
        return lines.joined(separator: "\n")
    }
}

// MARK: - Post-Export Benchmark Log & Memory Graph Card

private struct ExportBenchmarkLogCard: View {
    let log: String?
    let memorySnapshot: ExportMemoryTraceSnapshot?

    @State private var copiedTelemetry = false

    private var copyableText: String {
        log ?? memorySnapshot?.formattedStagePeaksLog() ?? ""
    }

    private var titleText: String {
        if let label = memorySnapshot?.pipelineLabel, !label.isEmpty {
            return String(localized: "Export log · \(label)")
        }
        return String(localized: "Last export log")
    }

    var body: some View {
        let text = copyableText
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text(titleText)
                    .font(.system(size: 10, weight: .semibold, design: .monospaced))
                    .textCase(.uppercase)
                    .tracking(0.8)
                    .foregroundStyle(DarkroomTheme.accent)
                Spacer()
                if !text.isEmpty {
                    Button {
                        DarkroomHaptics.tick()
                        UIPasteboard.general.string = text
                        copiedTelemetry = true
                        Task {
                            try? await Task.sleep(nanoseconds: 1_500_000_000)
                            copiedTelemetry = false
                        }
                    } label: {
                        Label(copiedTelemetry ? "Copied" : "Copy", systemImage: copiedTelemetry ? "checkmark" : "doc.on.doc")
                            .font(.system(size: 10, weight: .semibold, design: .monospaced))
                            .foregroundStyle(DarkroomTheme.accent)
                    }
                    .buttonStyle(.plain)
                }
            }

            if let snapshot = memorySnapshot, !snapshot.samples.isEmpty {
                ExportMemoryChartView(snapshot: snapshot, chartHeight: 144)
            }

            if !text.isEmpty {
                Text(text)
                    .font(.system(size: 9.5, design: .monospaced))
                    .foregroundStyle(DarkroomTheme.textSecondary)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            }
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

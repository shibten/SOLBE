import CoreGraphics
import CryptoKit
import Foundation
import ImageIO
import Metal
import OpticalBokehKit
import os
import Photos
import PhotosUI
import SpektrafilmCore
import SwiftUI
import UniformTypeIdentifiers

extension EditorViewModel {
    // MARK: - Full Resolution Export

    nonisolated static func exportFormatLabel(_ format: ExportFormat) -> String {
        switch format {
        case .heic: return "HEIC"
        case .jpeg: return "JPEG"
        case .tiff16: return "16-bit TIFF"
        case .png16: return "16-bit PNG"
        }
    }

    internal func updateExportProgress(_ value: Double, stage: String) {
        guard isExporting, value >= exportProgress else { return }
        exportProgress = min(value, 1.0)
        exportStageText = stage
    }

    internal func updateExportRemainingSeconds(_ remaining: Int?) {
        guard isExporting else { return }
        exportRemainingSeconds = remaining
    }

    func beginExport(_ action: @escaping @MainActor () async -> Void) {
        guard exportTask == nil, !isExporting else { return }
        exportTask = Task {
            defer { exportTask = nil }
            await action()
        }
    }

    func cancelExport() {
        guard exportPhase == .running, let exportTask else { return }
        exportPhase = .cancelling
        exportTask.cancel()
    }

    /// Holds `isExporting` for the whole export, including the Photos save / file write, so the sheet
    /// stays locked and a second full-resolution export cannot overlap.
    internal func withExportLock<T>(_ body: (ExportMemorySampler) async throws -> T) async throws -> T {
        guard !isExporting else {
            throw EditorError.exportAlreadyRunning
        }
        exportGeneration += 1
        let generation = exportGeneration
        let previousLog = lastExportTelemetryLog
        let previousSnapshot = lastExportMemorySnapshot
        exportPhase = .running
        exportProgress = 0.02
        exportStageText = String(localized: "Preparing Export…")
        exportRemainingSeconds = nil
        exportWentToBackground = false
        lastExportNotice = nil
        lastExportTelemetryLog = nil
        exportMemorySnapshot = nil
        lastExportMemorySnapshot = nil

        let pipelineLabel = lensSettings.isActive ? "V1" : "Film"
        let memorySampler = ExportMemorySampler(sampleIntervalSeconds: 0.10, publishIntervalSeconds: 0.20, maxSamples: 360)
        memorySampler.start(pipelineLabel: pipelineLabel, initialStage: ("Decode", .decode)) { [weak self] snapshot in
            Task { @MainActor [weak self] in
                guard let self, self.isExporting, self.exportGeneration == generation else { return }
                self.exportMemorySnapshot = snapshot
            }
        }

        // Long exports (Layered can take minutes): keep the screen from auto-locking, which would send the
        // app to the background and stop the GPU work or the Photos save.
        let idleTimerWasDisabled = UIApplication.shared.isIdleTimerDisabled
        UIApplication.shared.isIdleTimerDisabled = true
        defer {
            let finalSnapshot = memorySampler.stop()
            lastExportMemorySnapshot = finalSnapshot
            exportMemorySnapshot = nil
            let memLog = finalSnapshot.formattedStagePeaksLog()
            if !memLog.isEmpty {
                if let existing = lastExportTelemetryLog, !existing.isEmpty {
                    lastExportTelemetryLog = existing + "\n" + memLog
                } else {
                    lastExportTelemetryLog = memLog
                }
            }
            UIApplication.shared.isIdleTimerDisabled = idleTimerWasDisabled
            if exportPhase == .cancelling {
                lastExportTelemetryLog = previousLog
                lastExportMemorySnapshot = previousSnapshot
                lastExportNotice = nil
            }
            exportPhase = .idle
            exportProgress = 0.0
            exportStageText = ""
            exportRemainingSeconds = nil
            // The export cancelled any in-flight preview decode / render / depth prewarm, and size or
            // scene-phase changes were ignored while it ran: bring the preview back in step with the
            // current settings (otherwise a slider moved just before exporting stays unrendered).
            resyncPreviewAfterExport()
        }
        do {
            return try await body(memorySampler)
        } catch {
            if Task.isCancelled { throw CancellationError() }
            if exportWentToBackground, !(error is CancellationError) {
                throw EditorError.exportInterruptedByBackground
            }
            throw error
        }
    }

    nonisolated private static func resolveExportDepthTexture(
        sourceRevision: Int,
        reusableDepthKey: DepthCacheKey?,
        reusableDepthTex: MTLTexture?,
        variant: LensDepthVariant,
        focal35: Float,
        progressRange: ClosedRange<Double> = 0.08...0.48,
        timing: DepthExportTiming,
        source: ActiveImageSource,
        durationSession: ExportDurationEstimator.Session?,
        reportProgress: @escaping @Sendable (Double, String) -> Void
    ) throws -> MTLTexture {
        let targetDepthKey = DepthCacheKey(
            sourceRevision: sourceRevision,
            variant: variant
        )
        let engine = LensEmulationEngine.shared
        let predVariant = engine.backingDepthModel(for: variant)
        timing.identify(model: predVariant?.rawValue ?? "unknown", computeUnits: engine.depthComputeUnits)
        if let cachedTex = reusableDepthTex, reusableDepthKey == targetDepthKey {
            reportProgress(0.50, String(localized: "Reusing depth map from preview…"))
            timing.markPreviewReused(textureLabel: cachedTex.label)
            return cachedTex
        }
        let pLo = progressRange.lowerBound
        let pSpan = max(progressRange.upperBound - pLo, 0.05)
        reportProgress(pLo, String(localized: "Preparing depth input image…"))
        let tex: MTLTexture = try autoreleasepool {
            let depthCG = try DepthExportTiming.measure(timing, .input) {
                try ProRAWDecoder.makeDepthSDRCGImage(
                    fromSource: source, maxLongEdge: Self.depthInputLongEdge(for: variant)
                )
            }
            let predVariant = predVariant ?? .hugeDual
            let predTier = variant.resolutionTier
            let variantLabel = variant.shortLabel
            let depthStart = CFAbsoluteTimeGetCurrent()
            let depthTicker = DepthInferenceDurationPredictor.shared.startProgressTicker(
                variant: predVariant,
                resolutionTier: predTier,
                interval: 0.25
            ) { frac, _, _ in
                let p = pLo + frac * pSpan
                durationSession?.updateStageProgress(frac)
                reportProgress(p, String(localized: "Depth Pro 2 (\(variantLabel))…"))
            }
            defer {
                depthTicker.cancel()
                DepthExportTiming.measure(timing, .postprocess) { engine.unloadDepthModel() }
            }
            let estimated = try engine.estimateDepthTexture(
                from: depthCG,
                focalLength35mmEquiv: focal35,
                variant: variant,
                timing: timing
            )
            depthTicker.cancel()
            DepthInferenceDurationPredictor.shared.recordDuration(
                CFAbsoluteTimeGetCurrent() - depthStart,
                variant: predVariant,
                resolutionTier: predTier
            )
            return estimated
        }
        reportProgress(0.48, String(localized: "Depth map ready…"))
        return tex
    }

    nonisolated private static func exportBokehStageHandler(
        durationSession: ExportDurationEstimator.Session?,
        memorySampler: ExportMemorySampler? = nil,
        reportProgress: @escaping @Sendable (Double, String) -> Void
    ) -> @Sendable (BokehRenderStage) -> Void {
        { stage in
            switch stage {
            case .refiningDepth:
                memorySampler?.markStage("Bokeh", category: .bokeh)
                durationSession?.updateStageProgress(0.04)
                reportProgress(0.52, String(localized: "Lens: aligning depth edges to the image…"))
            case .fillingHiddenBackground:
                memorySampler?.markStage("CleanBG", category: .c4)
                durationSession?.updateStageProgress(0.10)
                reportProgress(0.55, String(localized: "Lens: rebuilding background hidden behind foreground…"))
            case .inpaintingHiddenBackground:
                memorySampler?.markStage("LaMa", category: .lama)
                durationSession?.updateStageProgress(0.18)
                reportProgress(0.56, String(localized: "Lens: filling the hidden background with LaMa…"))
            case .renderingBackground(let fraction):
                memorySampler?.markStage("Bokeh", category: .bokeh)
                durationSession?.updateStageProgress(0.20 + 0.72 * fraction)
                reportProgress(0.57 + 0.16 * fraction,
                               String(localized: "Lens: blurring with the lens PSF (\(Int((fraction * 100).rounded()))%)…"))
            case .renderingDepthLayer(let layer, let layerCount, let tile, let tileCount):
                memorySampler?.markStage("Layered", category: .layered)
                let frac = Double(tile * layerCount + layer) / Double(max(tileCount * layerCount, 1))
                durationSession?.updateStageProgress(0.22 + 0.70 * frac)
                reportProgress(0.57 + 0.16 * frac,
                               tileCount > 1
                                   ? String(localized: "Lens: scattering depth layer \(layer + 1)/\(layerCount) (area \(tile + 1)/\(tileCount))…")
                                   : String(localized: "Lens: scattering depth layer \(layer + 1)/\(layerCount)…"))
            case .opticalEffects:
                durationSession?.updateStageProgress(0.94)
                reportProgress(0.73, String(localized: "Lens: veiling glare and distortion…"))
            case .finished:
                durationSession?.updateStageProgress(0.98)
                reportProgress(0.74, String(localized: "Lens: finishing on the GPU…"))
            }
        }
    }

    nonisolated private static func exportFilmStageHandler(
        params: RuntimePhotoParams, longEdge: Int,
        lensActive: Bool,
        durationSession: ExportDurationEstimator.Session?,
        reportProgress: @escaping @Sendable (Double, String) -> Void
    ) -> @Sendable (FilmSimulationStage) -> Void {
        let filmBase = lensActive ? 0.76 : 0.15
        let filmSpan = lensActive ? 0.14 : 0.65
        let pixelSize = params.camera.filmFormatMM * 1000 / Double(longEdge)
        func hasDiffusion(_ filter: DiffusionFilterParams) -> Bool {
            Diffusion.resolveDiffusionFilterComponents(for: filter, pixelSizeUM: pixelSize)?.items.isEmpty == false
        }

        // Milliseconds measured on a 12 MP Portra 400 print. Renormalize over enabled passes.
        var steps: [(stage: FilmSimulationStage, ms: Double, text: String)] = [
            (.preparingLUTs, 15, String(localized: "Film: Preparing film")),
            (.exposingFilm, 18, String(localized: "Film: Exposing negative"))
        ]
        if hasDiffusion(params.camera.diffusionFilter) {
            steps.append((.diffusion(print: false, fraction: 0), 939, String(localized: "Film: Diffusing light")))
        }
        if params.filmRender.halation.active {
            steps.append((.halation, 479, String(localized: "Film: Adding halation")))
        }
        steps.append((.developingFilm, 228, String(localized: "Film: Developing negative")))
        let grain = params.filmRender.grain
        if grain.active, grain.agxParticleAreaUM2 > 0, !params.settings.useDyeCloudPreviewProxy {
            let count = grain.sublayersActive && !params.film.data.densityCurves.isEmpty
                ? DyeCloudGranularityCalibration.sublayerCount : 1
            let weights = [2865.0, 208, 172, 65, 53]
            for layer in 1...count {
                steps.append((.grain(layer: layer, count: count, fraction: 0), weights[layer - 1], String(localized: "Film: Adding grain")))
            }
            steps.append((.grainBlend, 378, String(localized: "Film: Blending grain")))
        }
        if params.io.scanFilm {
            steps.append((.scanningFilm, 154, String(localized: "Film: Scanning negative")))
        } else {
            steps.append((.exposingPrint, 166, String(localized: "Film: Exposing print")))
            if hasDiffusion(params.enlarger.diffusionFilter) {
                steps.append((.diffusion(print: true, fraction: 0), 939, String(localized: "Film: Diffusing print light")))
            }
            steps.append((.developingPrint, 9, String(localized: "Film: Developing print")))
            steps.append((.scanningPrint, 154, String(localized: "Film: Scanning print")))
        }
        steps.append((.finishingGPU, 1, String(localized: "Film: Finishing")))
        let plan = steps
        let total = plan.reduce(0) { $0 + $1.ms }
        return { stage in
            let key: FilmSimulationStage
            let part: Double
            switch stage {
            case let .diffusion(print, fraction):
                key = .diffusion(print: print, fraction: 0)
                part = fraction
            case let .grain(layer, count, fraction):
                key = .grain(layer: layer, count: count, fraction: 0)
                part = fraction
            default:
                key = stage
                part = 0
            }
            guard let index = plan.firstIndex(where: { $0.stage == key }) else { return }
            let step = plan[index]
            let elapsed = plan.prefix(index).reduce(0) { $0 + $1.ms } + part * step.ms
            let frac = elapsed / total
            let detail = part > 0 ? " · \(Int(part * 100))%" : ""
            let label = "\(step.text) \(index + 1)/\(plan.count)\(detail)"
            durationSession?.updateStageProgress(frac)
            reportProgress(filmBase + filmSpan * frac, label)
        }
    }

    nonisolated static func makeExportParams(
        _ params: RuntimePhotoParams, colorSpace: ExportColorSpace
    ) -> RuntimePhotoParams {
        var exportParams = params
        exportParams.io.outputColorSpace = colorSpace.rawValue
        exportParams.io.outputCCTFEncoding = true
        if exportParams.io.filmAspectRatio != nil {
            exportParams.io.crop = false
        }
        exportParams.settings.previewMode = false
        return ParamsBuilder.digestParams(exportParams, applyStocksSpecifics: false)
    }

    nonisolated static func renderAndEncodeGPU(
        input: MTLTexture,
        device: MTLDevice,
        params: RuntimePhotoParams,
        bypassFilm: Bool,
        lensActive: Bool,
        options: ExportOptions,
        targetDimensions: (width: Int, height: Int)? = nil,
        durationSession: ExportDurationEstimator.Session? = nil,
        isHighRes: Bool = false,
        memorySampler: ExportMemorySampler? = nil,
        reportProgress: @escaping @Sendable (Double, String) -> Void = { _, _ in }
    ) async throws -> (data: Data, width: Int, height: Int) {
        try Task.checkCancellation()
        let filmInput = try MetalSimulationBackend.shared.cropTexture(input, to: params.io.filmAspectRatio)
        let outputTexture: MTLTexture
        if bypassFilm {
            reportProgress(lensActive ? 0.80 : 0.45, String(localized: "Converting color profile…"))
            outputTexture = filmInput
        } else {
            var fullParams = params
            fullParams.io.inputColorSpace = ExportColorSpace.displayP3.rawValue
            fullParams.io.inputCCTFDecoding = false
            durationSession?.beginStage(.film(isHighRes: isHighRes))
            memorySampler?.markStage("Film", category: .film)
            let simulation = try await MetalSimulationBackend.shared.simulateTexture(
                inputTexture: filmInput,
                params: fullParams,
                stageHandler: Self.exportFilmStageHandler(
                    params: fullParams, longEdge: max(filmInput.width, filmInput.height),
                    lensActive: lensActive,
                    durationSession: durationSession,
                    reportProgress: reportProgress
                )
            )
            outputTexture = simulation.texture
        }
        try Task.checkCancellation()

        durationSession?.beginStage(.encode)
        memorySampler?.markStage("Encode", category: .encode)
        let width: Int
        let height: Int
        if let target = targetDimensions,
           (outputTexture.width > target.width || outputTexture.height > target.height) {
            width = target.width
            height = target.height
            reportProgress(lensActive ? 0.90 : 0.82, String(localized: "Resizing to \(width) × \(height)…"))
        } else {
            width = outputTexture.width
            height = outputTexture.height
        }
        let format = Self.exportFormatLabel(options.format)
        reportProgress(lensActive ? 0.92 : 0.88, String(localized: "Encoding \(format) (\(width) × \(height))…"))
        let data = try autoreleasepool {
            try ImageExporter.exportData(
                texture: outputTexture,
                device: device,
                targetDimensions: targetDimensions,
                isLinearDisplayP3: bypassFilm,
                options: options
            )
        }
        return (data, width, height)
    }

    internal func exportFullResolutionData(
        format: ExportFormat,
        colorSpace: ExportColorSpace,
        quality: Double,
        autoDownscaleHighRes: Bool = false,
        memorySafetyEnabled: Bool,
        includeDepthMap: Bool = false,
        memorySampler: ExportMemorySampler? = nil
    ) async throws -> ExportRenderOutput {
        guard let source = activeSource else {
            throw EditorError.noImageLoaded
        }

        let models = LensEmulationEngine.shared.depthModels
        if lensSettings.isActive, let error = models.importError { throw error }
        if lensSettings.isActive && DepthModelStore.installedInpaintModelURL == nil {
            throw LensEmulationError.inpaintModelRequired
        }

        // Stop any in-flight preview decode/render and free estimate cache so full-res export has maximum RAM.
        decodeTask?.cancel()
        decodeTask = nil
        renderTask?.cancel()
        depthPrewarmTask?.cancel()
        depthPrewarmTask = nil
        renderTask = nil
        isDecodingRAW = false
        isRendering = false
        isApplyingLens = false
        clearExportEstimateCache()

        let currentLensSettings = lensSettings
        let depthTiming = DepthExportTiming()
        defer {
            let lines = depthTiming.logLines
            if !lines.isEmpty {
                lastExportTelemetryLog = ([lastExportTelemetryLog].compactMap { $0 } + lines).joined(separator: "\n")
                let logger = Logger(subsystem: "com.spektrafilm.app", category: "DepthExport")
                for line in lines {
                    logger.notice("\(line, privacy: .public)")
                }
            }
        }
        let bypassFilm = bypassFilmSimulation
        let currentDecodeParams = effectiveProRAWParams(forBypass: bypassFilm)
        let dngApplier = rawProfileApplier(for: currentDecodeParams)
        let rawParams = dngApplier?.decodeParams(currentDecodeParams) ?? currentDecodeParams
        let currentOpticalEXIF = opticalEXIF
        let currentRevision = sourceRevision
        let reusableDepthKey = cachedDepthKey
        let reusableDepthTex = cachedDepthTexture
        let digestedExportParams = Self.makeExportParams(effectiveFilmParams, colorSpace: colorSpace)

        let nativeW = nativeWidth
        let nativeH = nativeHeight
        let nativeFilmFrame = digestedExportParams.io.filmFrameDimensions(width: nativeW, height: nativeH)
        let desiredDownscaledDimensions: (width: Int, height: Int)? = autoDownscaleHighRes
            ? ImageExporter.autoDownscaledDimensions(width: nativeFilmFrame.width, height: nativeFilmFrame.height)
            : nil
        let isRAWExport = sourceKind.isRAW
        let requestedDecoder = exportRAWDecoderVersion
        // Policy:
        // - Stacked RAW (ProRAW / LinearRaw DNG): default is RAW 8 for both preview and export.
        // - Non-stacked Bayer RAW: upgrades to RAW 9 on export only when a same-family RAW 9 decoder exists
        //   (never crosses from a camera-native profile such as "7" to generic "9.dng").
        // - Explicit user override in Photo Info (`decoderVersion != nil`) is respected for both.
        let wantsRAW9OnExport: Bool = {
            guard isRAWExport else { return false }
            if let explicit = currentDecodeParams.decoderVersion, !explicit.isEmpty {
                return ProRAWDecoder.isRAW9Version(explicit)
            }
            return isAutoRAW9ExportActive
        }()

        let generation = exportGeneration
        let reportProgress: @Sendable (Double, String) -> Void = { [weak self] value, stage in
            Task { @MainActor [weak self] in
                guard let self, self.exportGeneration == generation else { return }
                self.updateExportProgress(value, stage: stage)
            }
        }
        let reportRemaining: @Sendable (Int?) -> Void = { [weak self] rem in
            Task { @MainActor [weak self] in
                guard let self, self.exportGeneration == generation else { return }
                self.updateExportRemainingSeconds(rem)
            }
        }

        // Build ordered pipeline stages so remaining-time prediction spans the entire export.
        let isHighResExport = (nativeW * nativeH) > 16_000_000
        let targetVariant = models.exportVariant(for: currentLensSettings.exportDepthVariant)
        let willReuseDepth = currentLensSettings.isActive
            && reusableDepthTex != nil
            && reusableDepthKey == DepthCacheKey(
                sourceRevision: currentRevision,
                variant: targetVariant
            )
        let exportModel = LensEmulationEngine.shared.backingDepthModel(for: targetVariant)
        let retainedModel = currentLensSettings.isActive && !willReuseDepth ? exportModel : nil
        if retainedModel != .hugeDual { cancelExportDepthPreload() }
        let decodeStage: ExportDurationEstimator.Stage = .decode(isHighRes: isHighResExport)
        let depthStage: ExportDurationEstimator.Stage = .depth(
            variant: exportModel ?? .hugeDual,
            resolutionTier: targetVariant.resolutionTier
        )
        let bokehStage: ExportDurationEstimator.Stage = .bokeh(isHighRes: isHighResExport)
        let filmStage: ExportDurationEstimator.Stage = .film(isHighRes: isHighResExport)
        let encodeStage: ExportDurationEstimator.Stage = .encode

        var plannedStages: [ExportDurationEstimator.Stage] = [decodeStage]
        if currentLensSettings.isActive && !willReuseDepth { plannedStages.append(depthStage) }
        if currentLensSettings.isActive { plannedStages.append(bokehStage) }
        if !bypassFilm { plannedStages.append(filmStage) }
        plannedStages.append(encodeStage)

        let durationSession = ExportDurationEstimator.Session(stages: plannedStages, onUpdate: reportRemaining)
        var exportSucceeded = false
        defer { durationSession.finish(completed: exportSucceeded) }

        let output: ExportRenderOutput
        do {
            output = try await Self.runDetached {
                // Free preview textures / LUT caches BEFORE measuring available memory for the full-res pass.
                MetalSimulationBackend.shared.releaseTransientResources()
                LensEmulationEngine.shared.releaseTransientGPUCache()
                LensEmulationEngine.shared.unloadDepthModel(except: retainedModel)
                LensEmulationEngine.shared.trimLensPacks(keepingLensID: currentLensSettings.isActive ? currentLensSettings.selectedLensID : nil)
                defer {
                    MetalSimulationBackend.shared.releaseTransientResources()
                    LensEmulationEngine.shared.releaseTransientGPUCache()
                }

                let maxLongEdge = memorySafetyEnabled
                    ? Self.exportLongEdgeLimit(
                        nativeWidth: nativeW,
                        nativeHeight: nativeH,
                        lensActive: currentLensSettings.isActive
                    )
                    : nil

                var preferLatestDecoder = wantsRAW9OnExport
                if isRAWExport && wantsRAW9OnExport {
                    reportProgress(0.02, String(localized: "Checking RAW decoder resources…"))
                    do {
                        try await Self.downloadRAWResourcesIfNeeded(
                            source: source,
                            requestedDecoderVersion: currentDecodeParams.decoderVersion,
                            preferLatestDecoder: true
                        )
                    } catch is CancellationError {
                        throw CancellationError()
                    } catch {
                        preferLatestDecoder = false
                    }
                }

                try Task.checkCancellation()
                let metadata: ImageMetadata
                let outWidth: Int
                let outHeight: Int
                let data: Data
                var depthMapPNG: Data?

                let decoding = String(localized: "Decoding RAW at full resolution…")
                var decoder: String?
                func reportDecoder(_ version: String?) {
                    guard let version, isRAWExport else { return }
                    let label = ProRAWDecoder.displayName(forDecoderVersion: version)
                    decoder = label
                    reportProgress(0.04, String(localized: "Decoding RAW at full resolution (\(label))…"))
                }
                if isRAWExport && (preferLatestDecoder || !wantsRAW9OnExport), let requestedDecoder {
                    reportDecoder(requestedDecoder)
                } else {
                    reportProgress(0.04, isRAWExport ? decoding : String(localized: "Decoding Photo…"))
                }

                let gpuDevice: MTLDevice? = (!digestedExportParams.io.crop
                    && digestedExportParams.io.upscaleFactor == 1.0
                    && (bypassFilm || MetalSimulationBackend.shared.isMetalAvailable))
                    ? MetalSimulationBackend.shared.metalDevice
                    : nil

                if let gpuDevice {
                    // GPU-Direct zero-copy pipeline: RAW MTLTexture -> Bokeh MTLTexture -> Film MTLTexture -> HW Encode.
                    let (sourceTexture, sourceMetadata): (MTLTexture, ImageMetadata) = try autoreleasepool {
                        let decoded = try Self.decodeToTexture(
                            source: source,
                            params: rawParams,
                            device: gpuDevice,
                            maxLongEdge: maxLongEdge,
                            preferLatestDecoder: preferLatestDecoder
                        )
                        reportDecoder(decoded.decoderVersion)
                        guard let dngApplier, !dngApplier.isIdentity else { return (decoded.texture, decoded.metadata) }
                        let texture = try dngApplier.apply(to: decoded.texture, engine: MetalEngine(device: gpuDevice))
                        return (texture, decoded.metadata)
                    }
                    metadata = sourceMetadata
                    let filmInputTex: MTLTexture
                    if currentLensSettings.isActive {
                        defer {
                            LensEmulationEngine.shared.unloadDepthModel()
                            LensEmulationEngine.shared.releaseTransientGPUCache()
                        }
                        if !willReuseDepth {
                            durationSession.beginStage(depthStage)
                            memorySampler?.markStage("Depth", category: .depth)
                        }
                        try Task.checkCancellation()
                        var exportDepthTex: MTLTexture? = try Self.resolveExportDepthTexture(
                            sourceRevision: currentRevision,
                            reusableDepthKey: reusableDepthKey,
                            reusableDepthTex: reusableDepthTex,
                            variant: targetVariant,
                            focal35: currentOpticalEXIF.effectiveFocalLength35mmEquiv,
                            timing: depthTiming,
                            source: source,
                            durationSession: durationSession,
                            reportProgress: reportProgress
                        )
                        autoreleasepool {
                            LensEmulationEngine.shared.unloadDepthModel()
                        }
                        try Task.checkCancellation()

                        durationSession.beginStage(bokehStage)
                        memorySampler?.markStage("Bokeh", category: .bokeh)
                        reportProgress(0.50, String(localized: "Releasing depth model, starting optical bokeh…"))
                        let bokehResult: LensEmulationEngine.LensTextureResult
                        if let depthTex = exportDepthTex {
                            bokehResult = try LensEmulationEngine.shared.applyBokehToTexture(
                                sourceTexture: sourceTexture,
                                depthMetersTexture: depthTex,
                                settings: currentLensSettings,
                                exif: currentOpticalEXIF,
                                quality: .layered,
                                stageHandler: Self.exportBokehStageHandler(
                                    durationSession: durationSession,
                                    memorySampler: memorySampler,
                                    reportProgress: reportProgress
                                ),
                                captureDepthMap: includeDepthMap,
                                inpaintHiddenBackground: true
                            )
                        } else {
                            throw EditorError.photoDataUnavailable
                        }
                        exportDepthTex = nil
                        depthMapPNG = bokehResult.depthMapPNG
                        LensEmulationEngine.shared.releaseTransientGPUCache()
                        LensEmulationEngine.shared.trimLensPacks(keepingLensID: currentLensSettings.selectedLensID)
                        filmInputTex = bokehResult.texture
                    } else {
                        filmInputTex = sourceTexture
                    }

                    let encoded = try await Self.renderAndEncodeGPU(
                        input: filmInputTex,
                        device: gpuDevice,
                        params: digestedExportParams,
                        bypassFilm: bypassFilm,
                        lensActive: currentLensSettings.isActive,
                        options: ExportOptions(
                            format: format,
                            colorSpace: colorSpace,
                            isDisplayEncoded: !bypassFilm,
                            quality: quality,
                            metadata: metadata
                        ),
                        targetDimensions: desiredDownscaledDimensions,
                        durationSession: durationSession,
                        isHighRes: isHighResExport,
                        memorySampler: memorySampler,
                        reportProgress: reportProgress
                    )
                    data = encoded.data
                    outWidth = encoded.width
                    outHeight = encoded.height
                } else {
                    // CPU fallback path (only when crop / upscale / CPU-only backend is requested).
                    let finalBuffer: ImageBuffer
                    do {
                        var simulated: ImageBuffer?
                        do {
                            var decodedBuffer: ImageBuffer?
                            let decodedInputColorSpace: String
                            let decodedInputCCTF: Bool
                            do {
                                let decoded = try Self.decode(
                                    source: source,
                                    params: rawParams,
                                    maxLongEdge: maxLongEdge,
                                    preferLatestDecoder: preferLatestDecoder,
                                    rawInDisplayP3: dngApplier != nil
                                )
                                reportDecoder(decoded.decoderVersion)
                                metadata = decoded.metadata
                                decodedInputColorSpace = decoded.inputColorSpace
                                decodedInputCCTF = decoded.inputCCTFDecoding
                                decodedBuffer = try dngApplier?.apply(to: decoded.buffer) ?? decoded.buffer
                            }
                            var fullParams = digestedExportParams

                            var filmInput: ImageBuffer?
                            if currentLensSettings.isActive {
                                defer {
                                    LensEmulationEngine.shared.unloadDepthModel()
                                    LensEmulationEngine.shared.releaseTransientGPUCache()
                                }
                                guard let rawSourceBuffer = decodedBuffer else {
                                    throw EditorError.photoDataUnavailable
                                }
                                if !willReuseDepth {
                                    durationSession.beginStage(depthStage)
                                    memorySampler?.markStage("Depth", category: .depth)
                                }
                                try Task.checkCancellation()
                                var exportDepthTex: MTLTexture? = try Self.resolveExportDepthTexture(
                                    sourceRevision: currentRevision,
                                    reusableDepthKey: reusableDepthKey,
                                    reusableDepthTex: reusableDepthTex,
                                    variant: targetVariant,
                                    focal35: currentOpticalEXIF.effectiveFocalLength35mmEquiv,
                                    timing: depthTiming,
                                    source: source,
                                    durationSession: durationSession,
                                    reportProgress: reportProgress
                                )
                                autoreleasepool {
                                    LensEmulationEngine.shared.unloadDepthModel()
                                }
                                try Task.checkCancellation()

                                durationSession.beginStage(bokehStage)
                                memorySampler?.markStage("Bokeh", category: .bokeh)
                                reportProgress(0.50, String(localized: "Releasing depth model, uploading image to GPU…"))
                                let bokehResult: LensBufferResult
                                if let depthTex = exportDepthTex {
                                    bokehResult = try LensEmulationEngine.shared.applyBokehToBuffer(
                                        sourceBuffer: rawSourceBuffer,
                                        sourceColorSpace: decodedInputColorSpace,
                                        isCCTFEncoded: decodedInputCCTF,
                                        depthMetersTexture: depthTex,
                                        settings: currentLensSettings,
                                        exif: currentOpticalEXIF,
                                        quality: .layered,
                                        stageHandler: Self.exportBokehStageHandler(
                                            durationSession: durationSession,
                                            memorySampler: memorySampler,
                                            reportProgress: reportProgress
                                        ),
                                        captureDepthMap: includeDepthMap,
                                        inpaintHiddenBackground: true
                                    )
                                } else {
                                    throw EditorError.photoDataUnavailable
                                }
                                exportDepthTex = nil
                                depthMapPNG = bokehResult.depthMapPNG
                                LensEmulationEngine.shared.releaseTransientGPUCache()
                                LensEmulationEngine.shared.trimLensPacks(keepingLensID: currentLensSettings.selectedLensID)
                                decodedBuffer = nil

                                filmInput = bokehResult.buffer
                                fullParams.io.inputColorSpace = "Display P3"
                                fullParams.io.inputCCTFDecoding = false
                            } else {
                                filmInput = decodedBuffer
                                decodedBuffer = nil
                                fullParams.io.inputColorSpace = decodedInputColorSpace
                                fullParams.io.inputCCTFDecoding = decodedInputCCTF
                            }

                            guard let currentFilmInput = filmInput else {
                                throw EditorError.photoDataUnavailable
                            }
                            let framedInput = currentFilmInput.cropped(to: fullParams.io.filmAspectRatio)
                            filmInput = nil
                            try Task.checkCancellation()
                            if bypassFilm {
                                reportProgress(
                                    currentLensSettings.isActive ? 0.80 : 0.45,
                                    String(localized: "Converting color profile…")
                                )
                                let srcSpace = currentLensSettings.isActive ? "Display P3" : decodedInputColorSpace
                                let srcCCTF = currentLensSettings.isActive ? false : decodedInputCCTF
                                simulated = ImagePixelConverter.convertBufferForBypassDisplay(
                                    buffer: framedInput,
                                    sourceColorSpace: srcSpace,
                                    isSourceCCTFEncoded: srcCCTF,
                                    targetColorSpace: colorSpace.rawValue
                                )
                            } else {
                                durationSession.beginStage(filmStage)
                                memorySampler?.markStage("Film", category: .film)
                                simulated = try await MetalSimulationBackend.shared.simulate(
                                    image: framedInput,
                                    params: fullParams,
                                    stageHandler: Self.exportFilmStageHandler(
                                        params: fullParams, longEdge: max(framedInput.width, framedInput.height),
                                        lensActive: currentLensSettings.isActive,
                                        durationSession: durationSession,
                                        reportProgress: reportProgress
                                    )
                                ).image
                            }
                        }
                        try Task.checkCancellation()
                        durationSession.beginStage(encodeStage)
                        memorySampler?.markStage("Encode", category: .encode)
                        if let sim = simulated {
                            if let target = desiredDownscaledDimensions,
                               (sim.width > target.width || sim.height > target.height) {
                                reportProgress(currentLensSettings.isActive ? 0.90 : 0.82, String(localized: "Resizing to \(target.width) × \(target.height)…"))
                                finalBuffer = sim.downscaled(toWidth: target.width, height: target.height)
                            } else {
                                finalBuffer = sim
                            }
                        } else {
                            throw EditorError.photoDataUnavailable
                        }
                        simulated = nil
                    }
                    try Task.checkCancellation()

                    outWidth = finalBuffer.width
                    outHeight = finalBuffer.height
                    reportProgress(
                        currentLensSettings.isActive ? 0.92 : 0.88,
                        String(localized: "Encoding \(Self.exportFormatLabel(format)) (\(outWidth) × \(outHeight))…")
                    )
                    let options = ExportOptions(
                        format: format,
                        colorSpace: colorSpace,
                        isDisplayEncoded: true,
                        quality: quality,
                        metadata: metadata
                    )
                    data = try autoreleasepool {
                        try ImageExporter.exportData(buffer: finalBuffer, options: options)
                    }
                }
                return ExportRenderOutput(data: data, width: outWidth, height: outHeight, depthMapPNG: depthMapPNG, decoder: decoder)
            }
            try Task.checkCancellation()
            if let decoder = output.decoder { lastExportTelemetryLog = "Decoder: " + decoder }
            exportSucceeded = true
        } catch {
            if case MetalEngineError.backgroundExecutionNotPermitted = error {
                throw EditorError.exportInterruptedByBackground
            }
            if exportWentToBackground && !(error is CancellationError) {
                throw EditorError.exportInterruptedByBackground
            }
            throw error
        }

        let intendedW = desiredDownscaledDimensions?.width ?? nativeFilmFrame.width
        let intendedH = desiredDownscaledDimensions?.height ?? nativeFilmFrame.height
        if output.width < intendedW || output.height < intendedH {
            lastExportNotice = String(
                localized: "Export resolution was reduced to \(output.width) × \(output.height) to fit in available memory."
            )
        }
        if currentLensSettings.isActive {
            let settingsSHA = try LensEmulationEngine.edgeBandSettingsSHA(currentLensSettings)
            let resultSHA = SHA256.hash(data: output.data).map { String(format: "%02x", $0) }.joined()
            Logger(subsystem: "com.spektrafilm.app", category: "EdgeBandExport")
                .notice("entry=default settingsSHA256=\(settingsSHA, privacy: .public) outputSHA256=\(resultSHA, privacy: .public)")
        }
        return output
    }

    /// Returns nil to export at native size, or a reduced long edge when the estimated peak memory
    /// of a native-size export exceeds what the process may still allocate.
    nonisolated static func exportLongEdgeLimit(
        nativeWidth: Int,
        nativeHeight: Int,
        lensActive: Bool
    ) -> Int? {
        guard nativeWidth > 0, nativeHeight > 0 else { return nil }
        let band = lensActive ? OpticalBokehRenderer.edgeBandExportLongEdge(width: nativeWidth, height: nativeHeight) : nil
        let memory = memoryLimit(nativeWidth: nativeWidth, nativeHeight: nativeHeight, lensActive: lensActive)
        return [band, memory].compactMap { $0 }.min()
    }

    nonisolated private static func memoryLimit(nativeWidth: Int, nativeHeight: Int, lensActive: Bool) -> Int? {
        let available = Double(os_proc_available_memory())
        // 0 means the limit is unknown (e.g. simulator); do not reduce then.
        guard available > 0 else { return nil }
        var budget = available * 0.85
        // The LaMa inpainter (loaded only for lens exports) adds a fixed ~0.7 GB.
        if lensActive {
            budget -= Double(exportInpaintModelBytes)
        }
        let nativeLong = Double(max(nativeWidth, nativeHeight))
        let nativePixels = Double(nativeWidth) * Double(nativeHeight)
        let bpp = Double(lensActive ? exportBytesPerPixelWithLayeredLens : exportBytesPerPixel)

        func estimate(longEdge: Double) -> Double {
            let scale = min(1.0, longEdge / nativeLong)
            return nativePixels * scale * scale * bpp
        }

        if estimate(longEdge: nativeLong) <= budget {
            return nil
        }
        let candidates = reducedExportLongEdges.filter { Double($0) < nativeLong }
        guard let smallest = candidates.last else { return nil }
        return candidates.first { estimate(longEdge: Double($0)) <= budget } ?? smallest
    }

    func discardPendingSave() {
        pendingSave?.discard()
        pendingSave = nil
    }

    func exportAndSaveToPhotos(
        format: ExportFormat,
        colorSpace: ExportColorSpace,
        quality: Double,
        autoDownscaleHighRes: Bool = false,
        memorySafetyEnabled: Bool,
        includeDepthMap: Bool = false,
        retry: Bool = false
    ) async throws {
        try await withExportLock { memorySampler in
            if !retry {
                discardPendingSave()
                try await ImageExporter.requestAddPermission()
                try Task.checkCancellation()
                let output = try await exportFullResolutionData(
                    format: format,
                    colorSpace: colorSpace,
                    quality: quality,
                    autoDownscaleHighRes: autoDownscaleHighRes,
                    memorySafetyEnabled: memorySafetyEnabled,
                    includeDepthMap: includeDepthMap,
                    memorySampler: memorySampler
                )
                pendingSave = try await Self.runDetached(priority: .userInitiated) {
                    PendingPhotoSave(data: output.data, format: format, depth: output.depthMapPNG,
                                     url: ImportStagingStore.makeExportFileURL(format: format))
                }
            }
            if Task.isCancelled {
                if !retry { discardPendingSave() }
                throw CancellationError()
            }
            guard var pending = pendingSave else { throw EditorError.photoDataUnavailable }
            exportPhase = .saving
            memorySampler.markStage("Save", category: .save)
            updateExportProgress(0.97, stage: String(localized: "Saving to Photos…"))
            do {
                try await pending.save { try await ImageExporter.saveToPhotoLibrary(data: $0, format: $1) }
                pendingSave = nil
            } catch {
                pendingSave = pending
                throw error
            }
            updateExportProgress(1.0, stage: String(localized: "Done"))
        }
    }

    func exportToTemporaryFile(
        format: ExportFormat,
        colorSpace: ExportColorSpace,
        quality: Double,
        autoDownscaleHighRes: Bool = false,
        memorySafetyEnabled: Bool,
        includeDepthMap: Bool = false
    ) async throws -> [URL] {
        try await withExportLock { memorySampler in
            discardPendingSave()
            let output = try await exportFullResolutionData(
                format: format,
                colorSpace: colorSpace,
                quality: quality,
                autoDownscaleHighRes: autoDownscaleHighRes,
                memorySafetyEnabled: memorySafetyEnabled,
                includeDepthMap: includeDepthMap,
                memorySampler: memorySampler
            )
            memorySampler.markStage("Save", category: .save)
            updateExportProgress(0.97, stage: String(localized: "Preparing File…"))
            let urls = try await Self.runDetached(priority: .userInitiated) {
                try Task.checkCancellation()
                ImportStagingStore.purgeExports()
                let destURL = ImportStagingStore.makeExportFileURL(format: format)
                var written: [URL] = []
                do {
                    try output.data.write(to: destURL, options: .atomic)
                    written.append(destURL)
                    try Task.checkCancellation()
                    if let depthPNG = output.depthMapPNG {
                        let base = destURL.deletingPathExtension()
                        let depthURL = base.deletingLastPathComponent()
                            .appendingPathComponent(base.lastPathComponent + "_depth.png")
                        try depthPNG.write(to: depthURL, options: .atomic)
                        written.append(depthURL)
                    }
                    return written
                } catch {
                    for url in written { try? FileManager.default.removeItem(at: url) }
                    throw error
                }
            }
            if Task.isCancelled {
                for url in urls { try? FileManager.default.removeItem(at: url) }
                throw CancellationError()
            }
            updateExportProgress(1.0, stage: String(localized: "Done"))
            return urls
        }
    }

}

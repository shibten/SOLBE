import Foundation
import Metal
import Observation
import OpticalBokehKit
import SpektrafilmCore
import SwiftUI
import UIKit

@MainActor
@Observable
final class EditorViewModel {
    nonisolated static let minPreviewLongEdge = 1200
    nonisolated static let maxPreviewLongEdge = 2560
    /// Preview long-edge buckets; the preview is re-decoded only when the bucket changes.
    nonisolated static let previewLongEdgeBuckets = [1200, 1600, 2048, 2560]
    /// Reduced long edges tried, in order, when a full-resolution export does not fit in memory.
    nonisolated static let reducedExportLongEdges = [6048, 4032, 3024]
    /// Rough peak bytes per pixel of a full-resolution export (decode + Metal pipeline + encode).
    nonisolated static let exportBytesPerPixel = 110
    /// Layered adds a full-resolution accumulator, per-level colour/known/output textures (~35 B/px)
    /// full-resolution per-source PSF lookups (18 B/px) and the edge matte (10 B/px).
    nonisolated static let exportBytesPerPixelWithLayeredLens = 233
    /// Peak memory of the optional LaMa inpainter (FP16 weights + one 800 px tile in flight) during a Layered
    /// export: measured +516 MB footprint on Apple silicon (`.cpuAndGPU`, 2026-12-09), plus ~15% headroom.
    nonisolated static let exportInpaintModelBytes: Int64 = 600 << 20

    /// Sentinel film stock ID representing complete bypass of Spektrafilm simulation.
    nonisolated static let bypassFilmStockID = "__none__"

    var savedPresets: [LookPreset] = []
    var presetSelection = PresetSelection()

    var params: RuntimePhotoParams {
        didSet {
            if !suppressReactiveUpdates && oldValue != params {
                checkPresetSelection()
                if oldValue.io.filmAspectRatio != params.io.filmAspectRatio
                    || oldValue.camera.autoExposureMethod != params.camera.autoExposureMethod {
                    refreshFilmExposure(methodChanged: oldValue.camera.autoExposureMethod != params.camera.autoExposureMethod)
                }
                scheduleSimulation()
            }
            if oldValue.io.outputColorSpace != params.io.outputColorSpace,
               ExportColorSpace(rawValue: params.io.outputColorSpace) != nil {
                UserDefaults.standard.set(params.io.outputColorSpace, forKey: ExportPreferenceKeys.colorSpace)
            }
            if !suppressReactiveUpdates, !params.scanner.isBypassed,
               oldValue.scanner.isBypassed || oldValue.scanner.scannerModel != params.scanner.scannerModel {
                UserDefaults.standard.set(params.scanner.scannerModel.rawValue, forKey: FilmPreferenceKeys.scannerModel)
            }
        }
    }

    /// When true, bypasses Spektrafilm film/print/scanner simulation completely (RAW + optional Lens Bokeh only).
    var bypassFilmSimulation: Bool = false {
        didSet {
            if !suppressReactiveUpdates && oldValue != bypassFilmSimulation {
                checkPresetSelection()
                clearExportEstimateCache()
                if bypassChangesRAWDecode {
                    renderTask?.cancel()
                    scheduleRAWDecodeAndSimulate(immediate: true)
                } else {
                    scheduleSimulation(immediate: true)
                }
            }
        }
    }

    var proRAWParams: ProRAWDecodeParams {
        didSet {
            if !suppressReactiveUpdates && oldValue != proRAWParams {
                checkPresetSelection()
                if activeSource != nil { scheduleRAWDecodeAndSimulate() }
            }
        }
    }

    var sourceKind: SourceImageKind = .sample
    var isLocalToneMapSupported: Bool = false
    var hasUsableLocalToneMap: Bool {
        isLocalToneMapSupported || activeDNGProfile?.hasUsableGainTable == true
    }
    internal var activeDNGProfile: DNGSDRProfile?
    internal var supportsAppleBypass = false

    internal var usesAppleBypass: Bool { bypassFilmSimulation && supportsAppleBypass }
    private var bypassToneOverrides: RAWBypassToneOverrides?

    struct RAWBypassToneOverrides: Equatable, Sendable {
        var exposureEV: Double
        var localToneMapAmount: Double
        var boostAmount: Double
        var boostShadowAmount: Double
        var isGamutMappingEnabled: Bool
        var extendedDynamicRangeAmount: Double

        init(_ params: ProRAWDecodeParams) {
            exposureEV = params.exposureEV
            localToneMapAmount = params.localToneMapAmount
            boostAmount = params.boostAmount
            boostShadowAmount = params.boostShadowAmount
            isGamutMappingEnabled = params.isGamutMappingEnabled
            extendedDynamicRangeAmount = params.extendedDynamicRangeAmount
        }

        func applying(to params: ProRAWDecodeParams) -> ProRAWDecodeParams {
            var updated = params
            updated.exposureEV = exposureEV
            updated.localToneMapAmount = localToneMapAmount
            updated.boostAmount = boostAmount
            updated.boostShadowAmount = boostShadowAmount
            updated.isGamutMappingEnabled = isGamutMappingEnabled
            updated.extendedDynamicRangeAmount = extendedDynamicRangeAmount
            return updated
        }
    }

    nonisolated static func defaultProRAWParams(forBypass bypass: Bool, hasGainTable: Bool,
                                                supportsAppleBypass: Bool) -> ProRAWDecodeParams {
        ProRAWDecodeParams(
            localToneMapAmount: bypass && (hasGainTable || supportsAppleBypass) ? 1 : 0,
            boostAmount: bypass && !hasGainTable && supportsAppleBypass ? 1 : 0
        )
    }

    var activeProRAWDefaults: ProRAWDecodeParams {
        var defaults = Self.defaultProRAWParams(forBypass: bypassFilmSimulation,
                                                hasGainTable: activeDNGProfile?.hasUsableGainTable == true,
                                                supportsAppleBypass: supportsAppleBypass)
        if !bypassFilmSimulation { defaults.exposureEV = initialFilmEV }
        return defaults
    }

    func effectiveProRAWParams(forBypass bypass: Bool) -> ProRAWDecodeParams {
        guard bypass else { return proRAWParams }
        let tone = bypassToneOverrides ?? RAWBypassToneOverrides(Self.defaultProRAWParams(
            forBypass: true, hasGainTable: activeDNGProfile?.hasUsableGainTable == true,
            supportsAppleBypass: supportsAppleBypass
        ))
        return tone.applying(to: proRAWParams)
    }

    func rawProfileApplier(for params: ProRAWDecodeParams) -> DNGProfileApplier? {
        guard sourceKind.isRAW else { return nil }
        return DNGProfileApplier(profile: usesAppleBypass ? nil : activeDNGProfile,
                                 bypassFilm: bypassFilmSimulation, params: params)
    }

    var activeProRAWParams: ProRAWDecodeParams {
        get { effectiveProRAWParams(forBypass: bypassFilmSimulation) }
        set { updateRAWExposureControls(decodeParams: newValue, camera: params.camera, forBypass: bypassFilmSimulation) }
    }

    func clearRAWBypassToneOverrides() {
        bypassToneOverrides = nil
    }

    internal var bypassChangesRAWDecode: Bool { activeSource != nil }

    internal var effectiveFilmParams: RuntimePhotoParams {
        var effective = params
        // The displayed EV has already been applied at decode, even during auto tracking.
        effective.camera.autoExposure = false
        if sourceKind.isRAW {
            effective.filmRender.halation.boostEV = 0
        }
        return effective
    }

    nonisolated internal static func depthInputLongEdge(for variant: LensDepthVariant) -> Int {
        variant == .huge2048 ? 2176 : max(variant.resolutionTier ?? 1024, 2048)
    }
    @ObservationIgnored internal var previewDNGBase: PreviewDNGBase?
    @ObservationIgnored internal var decodedBypassFilm = false
    var asShotTemperature: Double = 5500.0
    var asShotTint: Double = 0.0

    let renderState = EditorRenderState()
    var levelEndpoints: ScannerLevelEndpoints?
    var originalUIImage: UIImage?
    var renderedUIImage: UIImage? {
        get { renderState.renderedUIImage }
        set { renderState.renderedUIImage = newValue }
    }
    var histogram: RGBHistogramData {
        get { renderState.histogram }
        set { renderState.histogram = newValue }
    }
    var showHistogram: Bool = false {
        didSet {
            if showHistogram && histogramNeedsRefresh, let cgImg = renderState.renderedUIImage?.cgImage {
                histogramNeedsRefresh = false
                histogramGeneration &+= 1
                let gen = histogramGeneration
                Task.detached(priority: .utility) { [weak self] in
                    let hist = ImagePixelConverter.computeHistogram(from: cgImg)
                    await MainActor.run { [weak self] in
                        guard let self, self.histogramGeneration == gen else { return }
                        self.renderState.histogram = hist
                    }
                }
            }
        }
    }
    @ObservationIgnored internal var histogramNeedsRefresh: Bool = false
    @ObservationIgnored internal var histogramGeneration: UInt64 = 0

    var isDownloadingRAWResources: Bool = false
    var isDecodingRAW: Bool = false
    var isApplyingLens: Bool {
        get { renderState.isApplyingLens }
        set { renderState.isApplyingLens = newValue }
    }
    var isRendering: Bool {
        get { renderState.isRendering }
        set { renderState.isRendering = newValue }
    }
    var renderTimingLabel: String? {
        get { renderState.renderTimingLabel }
        set { renderState.renderTimingLabel = newValue }
    }
    var errorMessage: String?

    var lensSettings: LensEmulationSettings = LensEmulationSettings.makeDefault() {
        didSet {
            if oldValue.exportDepthVariant != lensSettings.exportDepthVariant {
                cancelExportDepthPreload()
                scheduleExportDepthPreload()
            }
        }
    }
    var resolvedFocusDistanceMeters: Float? {
        get { renderState.resolvedFocusDistanceMeters }
        set { renderState.resolvedFocusDistanceMeters = newValue }
    }
    internal var opticalEXIF: OpticalEXIFMetadata = LensEmulationEngine.extractOpticalEXIF(from: nil)

    /// The editor owns the task through rendering, cancellation and the Photos commit.
    enum ExportPhase { case idle, running, cancelling, saving }
    var pendingSave: PendingPhotoSave?
    var exportPhase: ExportPhase = .idle
    var isExporting: Bool { exportPhase != .idle }
    @ObservationIgnored var exportTask: Task<Void, Never>?
    @ObservationIgnored var exportGeneration = 0
    /// Determinate export progress in `[0.0, 1.0]` updated live across RAW decode, depth tiles, bokeh, film & save.
    internal var exportProgress: Double = 0.0
    /// Localized stage label displayed inside the export progress circle overlay.
    internal var exportStageText: String = ""
    /// Estimated remaining seconds for the entire export (`nil` when finishing up or idle).
    internal var exportRemainingSeconds: Int? = nil
    /// Non-blocking note about the last successful export (for example a reduced resolution).
    var lastExportNotice: String?
    /// Formatted stage-timing & memory summary from the last export (viewable/copyable in ExportSheetView).
    var lastExportTelemetryLog: String?
    /// Live memory trace snapshot updated every ~200 ms while an export is running.
    var exportMemorySnapshot: ExportMemoryTraceSnapshot?
    /// Final memory trace snapshot retained after export finishes for the Benchmark Log card.
    var lastExportMemorySnapshot: ExportMemoryTraceSnapshot?

    var nativeWidth: Int = 0
    var nativeHeight: Int = 0
    internal var currentMetadata: ImageMetadata?
    internal var rawDecoderVersion: String?
    internal var supportedRAWDecoderVersions: [String] = []
    /// Identity of the image used for lens caches, including applied DNG profiles.
    internal var sourceRevision: Int = 0

    var rawDecoderVersionDisplayName: String? {
        rawDecoderVersion.map { ProRAWDecoder.displayName(forDecoderVersion: $0) }
    }

    /// True when Auto mode is active on a non-stacked Bayer RAW that supports a same-family RAW 9
    /// decoder (never crossing between camera-native profiles and generic `.dng` decoders).
    var isAutoRAW9ExportActive: Bool {
        guard sourceKind == .bayerRAW, proRAWParams.decoderVersion == nil else { return false }
        if #available(iOS 27.0, *) {
            return ProRAWDecoder.matchingRAW9Version(
                for: rawDecoderVersion,
                in: supportedRAWDecoderVersions
            ) != nil
        }
        return false
    }

    /// The RAW decoder version that will be used on full-resolution export.
    var exportRAWDecoderVersion: String? {
        guard sourceKind.isRAW else { return nil }
        if let explicit = proRAWParams.decoderVersion, !explicit.isEmpty {
            return explicit
        }
        if isAutoRAW9ExportActive,
           let matched9 = ProRAWDecoder.matchingRAW9Version(
               for: rawDecoderVersion,
               in: supportedRAWDecoderVersions
           ) {
            return matched9
        }
        return rawDecoderVersion
    }

    var rawDecoderBadgeDisplayName: String? {
        if isAutoRAW9ExportActive,
           let preview = rawDecoderVersion,
           let export = exportRAWDecoderVersion {
            let pClean = preview.replacingOccurrences(of: ".dng", with: "", options: .caseInsensitive)
            let eClean = export.replacingOccurrences(of: ".dng", with: "", options: .caseInsensitive)
            return "RAW \(pClean) → \(eClean)"
        }
        return rawDecoderVersionDisplayName
    }

    @ObservationIgnored internal var activeSource: ActiveImageSource?
    @ObservationIgnored internal var currentStagedImportURL: URL?
    @ObservationIgnored internal var previewInputBuffer: ImageBuffer?
    @ObservationIgnored internal var sourceInputColorSpace: String = "ITU-R BT.2020"
    @ObservationIgnored internal var sourceInputCCTFDecoding: Bool = false
    @ObservationIgnored internal var suppressReactiveUpdates: Bool = false
    @ObservationIgnored internal var decodeTask: Task<Void, Never>?
    @ObservationIgnored internal var renderTask: Task<Void, Never>?
    @ObservationIgnored internal var previewDecodeWork: Task<DecodedImageResult, Error>?
    @ObservationIgnored internal var loadGeneration = 0
    /// Generation of the import still in flight (nil when idle); keeps the busy indicator on.
    @ObservationIgnored internal var pendingLoadGeneration: Int?
    /// Identity of the committed image; preview re-decodes are matched against this, not the load generation.
    @ObservationIgnored internal var committedSourceID = 0
    /// Decode params that produced `previewInputBuffer`.
    @ObservationIgnored internal var decodedProRAWParams = ProRAWDecodeParams()
    @ObservationIgnored internal var allowLatestRAWDecoder = true
    @ObservationIgnored internal var previewLongEdge = EditorViewModel.minPreviewLongEdge
    @ObservationIgnored internal var decodedPreviewLongEdge = EditorViewModel.minPreviewLongEdge
    @ObservationIgnored internal var scenePhase: ScenePhase = .active
    @ObservationIgnored internal var exportWentToBackground = false
    @ObservationIgnored internal var needsRenderWhenActive = false
    @ObservationIgnored internal var cachedEstimateKey: ExportEstimateCacheKey?
    @ObservationIgnored internal var cachedEstimateBuffer: ImageBuffer?
    @ObservationIgnored internal var cachedPreviewBokehKey: PreviewBokehCacheKey?
    @ObservationIgnored internal var cachedPreviewBokehBuffer: ImageBuffer?
    @ObservationIgnored internal var cachedDepthKey: DepthCacheKey?
    @ObservationIgnored internal var cachedDepthTexture: MTLTexture?
    @ObservationIgnored internal var depthPrewarmTask: Task<Void, Never>?
    private(set) var isPreparingExportDepth = false
    @ObservationIgnored private var exportDepthPreload: Task<Void, Never>?
    @ObservationIgnored private var memoryWarningRevision: Int?
    @ObservationIgnored internal var cachedBaselineStockKey: String?
    @ObservationIgnored internal var cachedBaselineParams: RuntimePhotoParams?
    @ObservationIgnored internal var memoryWarningObserver: NSObjectProtocol?

    struct DepthCacheKey: Equatable, Sendable {
        let modelRevision = LensEmulationEngine.shared.depthModelRevision
        let sourceRevision: Int
        let variant: LensDepthVariant
    }

    internal struct PreviewDNGBase: Sendable {
        let params: ProRAWDecodeParams
        let longEdge: Int
        let preferLatestDecoder: Bool
        let decoded: DecodedImageResult
    }

    internal struct PreviewBokehCacheKey: Equatable {
        let resourceRevision = LensEmulationEngine.shared.bokehResourceRevision
        let sourceRevision: Int
        let proRAWParams: ProRAWDecodeParams
        let previewLongEdge: Int
        let lensRenderKey: LensEmulationSettings.RenderKey
    }

    struct LensStudioInputSnapshot: @unchecked Sendable {
        let previewBuffer: ImageBuffer
        let sourceColorSpace: String
        let isCCTFEncoded: Bool
        let originalImage: UIImage
        let source: ActiveImageSource
        let sourceRevision: Int
        let exif: OpticalEXIFMetadata
        let currentSettings: LensEmulationSettings
        let cachedDepthTexture: MTLTexture?
        let cachedDepthKey: DepthCacheKey?
    }

    internal struct ExportEstimateCacheKey: Equatable {
        let sourceRevision: Int
        let bypassFilmSimulation: Bool
        let params: RuntimePhotoParams
        let proRAWParams: ProRAWDecodeParams
        let lensRenderKey: LensEmulationSettings.RenderKey?
        let redrawHighlights: Bool
        let targetWidth: Int
        let targetHeight: Int
    }

    var fullResolutionLabel: String? {
        guard nativeWidth > 0 && nativeHeight > 0 else { return nil }
        return "\(nativeWidth) × \(nativeHeight)"
    }

    var defaultFilmAspectRatio: FilmAspectRatio? {
        FilmAspectRatio.closest(width: nativeWidth, height: nativeHeight)
    }

    var nativeFilmFrameDimensions: (width: Int, height: Int) {
        params.io.filmFrameDimensions(width: nativeWidth, height: nativeHeight)
    }

    var selectedFilmStock: String {
        get { bypassFilmSimulation ? Self.bypassFilmStockID : params.film.info.stock }
        set {
            if newValue == Self.bypassFilmStockID {
                guard !bypassFilmSimulation else { return }
                bypassFilmSimulation = true
                return
            }
            if newValue == params.film.info.stock {
                if bypassFilmSimulation {
                    bypassFilmSimulation = false
                }
                return
            }
            do {
                let newFilm = try ProfileRepository.shared.profile(named: newValue)
                var updated = params
                updated.film = newFilm
                if newFilm.isPositive != params.film.isPositive {
                    updated.setDigitalScan(newFilm.isPositive)
                }
                if !newFilm.isPositive,
                   let targetPrint = newFilm.info.targetPrint,
                   let targetProfile = ProfileRepository.shared.profileIfPresent(named: targetPrint) {
                    updated.print = targetProfile
                }
                updated = ParamsBuilder.digestParams(updated, applyStocksSpecifics: true)
                let needsRAWDecode = bypassFilmSimulation && bypassChangesRAWDecode
                suppressReactiveUpdates = true
                bypassFilmSimulation = false
                params = updated
                suppressReactiveUpdates = false
                checkPresetSelection()
                clearExportEstimateCache()
                if needsRAWDecode {
                    renderTask?.cancel()
                    scheduleRAWDecodeAndSimulate(immediate: true)
                } else {
                    scheduleSimulation(immediate: true)
                }
            } catch {
                errorMessage = Self.userMessage(for: error)
            }
        }
    }

    var selectedPrintStock: String {
        get { params.print.info.stock }
        set {
            guard newValue != params.print.info.stock else { return }
            do {
                let newPrint = try ProfileRepository.shared.profile(named: newValue)
                var updated = params
                updated.print = newPrint
                updated = ParamsBuilder.applyDatabaseNeutralPrintFilters(updated)
                params = updated
            } catch {
                errorMessage = Self.userMessage(for: error)
            }
        }
    }

    var enlargerIlluminant: String {
        get { params.enlarger.illuminant }
        set {
            guard newValue != params.enlarger.illuminant else { return }
            var updated = params
            updated.enlarger.illuminant = newValue
            updated = ParamsBuilder.applyDatabaseNeutralPrintFilters(updated)
            params = updated
        }
    }

    init() {
        self.params = Self.makeDefaultParams()
        self.proRAWParams = ProRAWDecodeParams()
        loadPresets()
        Task.detached(priority: .utility) {
            ImportStagingStore.purgeStaleStagedImports(olderThan: 24 * 60 * 60)
            ImportStagingStore.purgeExports()
        }
        memoryWarningObserver = NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.handleMemoryWarning()
            }
        }
    }

    func cancelExportDepthPreload(releaseAll: Bool = false) {
        isPreparingExportDepth = false
        exportDepthPreload?.cancel()
        exportDepthPreload = nil
        if releaseAll {
            depthPrewarmTask?.cancel()
            depthPrewarmTask = nil
            LensEmulationEngine.shared.unloadDepthModel()
        } else {
            LensEmulationEngine.shared.unloadHeavyDepthModel()
        }
    }

    /// Loads the H+ export slot once the photo's first preview is up, whether or not a lens is selected.
    func scheduleExportDepthPreload() {
        guard exportDepthPreload == nil, canPreloadExportDepth, scenePhase == .active,
              !isExporting, pendingLoadGeneration == nil, activeSource != nil else { return }
        exportDepthPreload = Task(priority: .utility) { [weak self] in
            try? await Task.sleep(for: .milliseconds(350))
            guard !Task.isCancelled else { return }
            await self?.depthPrewarmTask?.value
            guard let self, !Task.isCancelled else { return }
            defer { if !Task.isCancelled { self.exportDepthPreload = nil } }
            guard self.scenePhase == .active, self.canPreloadExportDepth, !self.isExporting,
                  !self.isRendering, !self.isDecodingRAW, self.renderedUIImage != nil,
                  self.nativeWidth > 0, self.nativeHeight > 0 else { return }
            let engine = LensEmulationEngine.shared
            let models = engine.depthModels
            guard models.importError == nil else { return }
            let variant = models.exportVariant(for: self.lensSettings.exportDepthVariant)
            let exportKey = DepthCacheKey(sourceRevision: self.sourceRevision, variant: variant)
            if self.cachedDepthTexture != nil, self.cachedDepthKey == exportKey {
                engine.unloadHeavyDepthModel()
                return
            }
            // Export estimates depth on the upright source before the film crop.
            let longEdge = Self.depthInputLongEdge(for: variant)
            let scale = min(1, Double(longEdge) / Double(max(self.nativeWidth, self.nativeHeight)))
            let width = Int((Double(self.nativeWidth) * scale).rounded())
            let height = Int((Double(self.nativeHeight) * scale).rounded())
            self.isPreparingExportDepth = true
            defer { if !Task.isCancelled { self.isPreparingExportDepth = false } }
            try? await Self.runDetached(priority: .utility) {
                try engine.preloadExportDepth(forWidth: width, height: height, variant: variant)
            }
        }
    }

    /// After a memory warning, a photo without a lens does not reload H+ on every slider render.
    private var canPreloadExportDepth: Bool {
        lensSettings.isActive || (hasOpticalEXIF && memoryWarningRevision != sourceRevision)
    }

    internal func handleMemoryWarning() {
        memoryWarningRevision = sourceRevision
        cancelExportDepthPreload(releaseAll: true)
        cachedEstimateKey = nil
        cachedEstimateBuffer = nil
        cachedPreviewBokehKey = nil
        cachedPreviewBokehBuffer = nil
        if !lensSettings.isActive {
            cachedDepthKey = nil
            cachedDepthTexture = nil
        }
        let keepLensID = lensSettings.isActive ? lensSettings.selectedLensID : nil
        Task.detached(priority: .utility) {
            MetalSimulationBackend.shared.releaseTransientResources()
            LensEmulationEngine.shared.releaseTransientGPUCache()
            LensEmulationEngine.shared.trimLensPacks(keepingLensID: keepLensID)
        }
    }

    /// Pre-computes the lightweight `S` (~52 MB) preview depth map in the background right after a photo
    /// finishes loading so opening Lens Studio hits `cachedDepthTexture` immediately (0 ms perceived wait).
    internal func schedulePreviewDepthPrewarm() {
        depthPrewarmTask?.cancel()
        depthPrewarmTask = nil
        guard !isExporting, scenePhase != .background,
              cachedDepthTexture == nil,
              LensEmulationEngine.shared.depthModels.importError == nil,
              let source = activeSource else { return }

        let rev = sourceRevision
        let key = DepthCacheKey(sourceRevision: rev, variant: .small)
        let focal35 = opticalEXIF.effectiveFocalLength35mmEquiv
        depthPrewarmTask = Task { [weak self] in
            // Let the initial film preview finish on GPU first so there is zero frame contention.
            try? await Task.sleep(nanoseconds: 150_000_000)
            guard !Task.isCancelled else { return }
            let tex = try? await Self.runDetached(priority: .utility) { () -> MTLTexture? in
                guard let cg = try? ProRAWDecoder.makeDepthSDRCGImage(
                    fromSource: source, maxLongEdge: Self.depthInputLongEdge(for: .small)
                ) else { return nil }
                return try? LensEmulationEngine.shared.estimateDepthTexture(
                    from: cg,
                    focalLength35mmEquiv: focal35,
                    variant: .small
                )
            }
            guard !Task.isCancelled, let tex, let self else { return }
            guard self.sourceRevision == rev, !self.isExporting, self.cachedDepthTexture == nil else { return }
            self.cachedDepthTexture = tex
            self.cachedDepthKey = key
        }
    }

    static func makeDefaultParams() -> RuntimePhotoParams {
        var p = (try? ParamsBuilder.createParams(
            filmProfile: "kodak_portra_400",
            printProfile: "kodak_portra_endura",
            digest: true,
            applyStocksSpecifics: true
        )) ?? RuntimePhotoParams(
            film: ProfileRepository.shared.filmProfiles[0],
            print: ProfileRepository.shared.printProfiles[0]
        )
        p.camera.autoExposure = false
        // Default sRGB; the export sheet remembers the user's last choice.
        p.io.outputColorSpace = UserDefaults.standard.string(forKey: ExportPreferenceKeys.colorSpace)
            ?? ExportColorSpace.sRGB.rawValue
        p.io.outputCCTFEncoding = true
        let chosenModel: ScannerModel
        if let savedScanner = UserDefaults.standard.string(forKey: FilmPreferenceKeys.scannerModel),
           let scannerModel = ScannerModel(rawValue: savedScanner) {
            chosenModel = scannerModel
        } else {
            chosenModel = .hs1800
        }
        p.scanner = ScannerParams(scannerModel: chosenModel)
        p.setDigitalScan(p.film.isPositive)
        Self.sanitize(&p)
        return p
    }

    /// Keeps params consistent with what the app can render and export: the Metal backend always
    /// samples the 3D LUTs, and export can only write the `ExportColorSpace` spaces.
    static func sanitize(_ p: inout RuntimePhotoParams) {
        p.settings.useEnlargerLUT = true
        p.settings.useScannerLUT = true
        if ExportColorSpace(rawValue: p.io.outputColorSpace) == nil {
            p.io.outputColorSpace = ExportColorSpace.sRGB.rawValue
        }
    }

    func resetParameters() {
        presetSelection = PresetSelection()
        let defaults = Self.makeDefaultParams()
        suppressReactiveUpdates = true
        var updated = defaults
        updated.io.inputColorSpace = sourceInputColorSpace
        updated.io.inputCCTFDecoding = sourceInputCCTFDecoding
        updated.io.filmAspectRatio = defaultFilmAspectRatio
        params = updated
        bypassFilmSimulation = false
        initialFilmEV = filmMeter?.ev(for: updated) ?? 0
        proRAWParams = ProRAWDecodeParams(exposureEV: initialFilmEV)
        clearRAWBypassToneOverrides()
        lensSettings = LensEmulationSettings.makeDefault()
        resolvedFocusDistanceMeters = nil
        cachedPreviewBokehKey = nil
        cachedPreviewBokehBuffer = nil
        suppressReactiveUpdates = false

        scheduleRAWDecodeAndSimulate(immediate: true)
    }

    // Meter the zero-EV Film input without None's tone mapping, boost or RGB tables. Changing
    // the crop or metering method never feeds an already exposed image back into AE.
    struct FilmMeter: Sendable {
        let image: ImageBuffer
        let space: String
        let aspect: FilmAspectRatio?

        func ev(for params: RuntimePhotoParams) -> Double {
            var meter = params
            meter.io.inputColorSpace = space
            meter.io.inputCCTFDecoding = false
            return AutoExposure.measureAutoExposureEV(image: image.cropped(to: params.io.filmAspectRatio),
                                                       params: meter)
        }
    }

    var filmMeter: FilmMeter?
    var initialFilmEV = 0.0
    var displayedRAWExposureEV: Double { activeProRAWParams.exposureEV }

    func refreshFilmExposure(methodChanged: Bool) {
        guard let filmMeter else { return }
        let wasDefault = proRAWParams.exposureEV == initialFilmEV
        initialFilmEV = filmMeter.ev(for: params)
        if (methodChanged && wasDefault) || (params.camera.autoExposure && !bypassFilmSimulation) {
            proRAWParams.exposureEV = initialFilmEV
        }
        if params.camera.autoExposure && bypassFilmSimulation {
            activeProRAWParams.exposureEV = initialFilmEV
        }
    }

    func setProRAWExposureEV(_ newValue: Double) {
        guard newValue.isFinite else { return }
        var decodeParams = activeProRAWParams
        decodeParams.exposureEV = newValue
        var camera = params.camera
        camera.autoExposure = false
        updateRAWExposureControls(decodeParams: decodeParams, camera: camera, forBypass: bypassFilmSimulation)
    }

    func setAutoExposure(_ enabled: Bool) {
        var decodeParams = activeProRAWParams
        if enabled { decodeParams.exposureEV = initialFilmEV }
        var camera = params.camera
        camera.autoExposure = enabled
        updateRAWExposureControls(decodeParams: decodeParams, camera: camera, forBypass: bypassFilmSimulation)
    }

    func updateRAWExposureControls(decodeParams: ProRAWDecodeParams, camera: CameraParams, forBypass: Bool = false) {
        let decodeChanged = effectiveProRAWParams(forBypass: forBypass) != decodeParams
        let cameraChanged = params.camera != camera
        guard decodeChanged || cameraChanged else { return }
        suppressReactiveUpdates = true
        if forBypass {
            bypassToneOverrides = RAWBypassToneOverrides(decodeParams)
            proRAWParams = RAWBypassToneOverrides(proRAWParams).applying(to: decodeParams)
        } else {
            proRAWParams = decodeParams
        }
        params.camera = camera
        suppressReactiveUpdates = false
        checkPresetSelection()
        if decodeChanged {
            renderTask?.cancel()
            scheduleRAWDecodeAndSimulate()
        } else {
            scheduleSimulation()
        }
    }

    func selectRAWDecoderVersion(_ version: String?) {
        guard sourceKind.isRAW else { return }
        let normalized = version?.trimmingCharacters(in: .whitespacesAndNewlines)
        let target = (normalized?.isEmpty == false) ? normalized : nil
        guard target != proRAWParams.decoderVersion else { return }

        suppressReactiveUpdates = true
        proRAWParams.decoderVersion = target
        suppressReactiveUpdates = false
        let needsRAW9 = target.map(ProRAWDecoder.isRAW9Version) ?? false
        scheduleRAWDecodeAndSimulate(immediate: true, ensureResources: needsRAW9)
    }


}

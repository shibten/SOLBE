import CoreGraphics
import Foundation
import Metal
import OpticalBokehKit
import SpektrafilmCore
import SwiftUI
import UIKit

@MainActor
@Observable
final class LensStudioViewModel {
    let snapshot: EditorViewModel.LensStudioInputSnapshot
    /// Lenses with installed lens data. Lens data is not bundled in the app: empty until
    /// `lenspacks_hc3.aar` has been imported.
    private(set) var availableLenses: [LensCatalogEntry]
    var needsLensData: Bool { availableLenses.isEmpty }
    private(set) var depthModels: DepthModelAvailability
    /// `true` when the optional LaMa inpainting model (`lama_w1`) is installed.
    private(set) var hasInpaintModel: Bool
    var needsDepthModel: Bool { depthModels.importError != nil }
    var isImportingDepthModel: Bool = false
    /// Lenses with imported high-resolution data (`LensPackStore`).
    var highResLensIDs: [String] = LensPackStore.installedLensIDs()
    /// Live status line while importing (iCloud download progress, extraction, verification).
    var depthModelImportStatus: String?

    var draft: LensEmulationSettings {
        didSet {
            guard !suppressUpdates, oldValue != draft else { return }
            handleDraftChange(oldValue: oldValue, newValue: draft)
        }
    }

    var renderedImage: UIImage?
    var depthOverlayImage: UIImage?
    private(set) var showDepthOverlay = false
    enum DepthStage { case preparing, estimating }
    private(set) var depthStage: DepthStage?
    private(set) var depthFailure: String?
    private(set) var previewModel = ""
    var isPreparingDepth: Bool { depthStage != nil }
    var hasDepth: Bool { currentDepthTexture != nil && !isPreparingDepth && depthFailure == nil }
    var canApply: Bool { !draft.isActive || (!needsDepthModel && hasDepth) }

    var depthFailureSummary: LocalizedStringKey {
        let detail = depthFailure?.lowercased() ?? ""
        if detail.contains("multi-function") || detail.contains("multifunction") {
            return "Core ML could not read this model’s multiple functions."
        }
        if detail.contains("memory") || detail.contains("メモリ") || detail.contains("allocation") {
            return "Not enough memory for depth estimation. Close other apps and retry."
        }
        return "Could not load the model or estimate depth. Check the model and retry."
    }
    var isRendering: Bool = false
    var resolvedFocusMeters: Float?
    var resolvedFocusMetersList: [Float] = []
    var isAddingFocusPoint: Bool = false
    var timingLabel: String?
    var errorMessage: String?

    @ObservationIgnored private var suppressUpdates = false
    @ObservationIgnored private var sourceLinearP3Texture: MTLTexture?
    private(set) var currentDepthTexture: MTLTexture?
    @ObservationIgnored private(set) var currentDepthKey: EditorViewModel.DepthCacheKey?
    @ObservationIgnored private var prepareTask: Task<Void, Never>?
    @ObservationIgnored private var renderTask: Task<Void, Never>?
    @ObservationIgnored private var activePreviewWork: Task<LensPreviewFrame, Error>?

    var originalImage: UIImage { snapshot.originalImage }
    var exif: OpticalEXIFMetadata { snapshot.exif }

    init(snapshot: EditorViewModel.LensStudioInputSnapshot) {
        self.snapshot = snapshot
        let lenses = LensEmulationEngine.shared.availableCatalogEntries
        let models = LensEmulationEngine.shared.depthModels
        let hasLaMa = DepthModelStore.installedInpaintModelURL != nil
        self.availableLenses = lenses
        self.depthModels = models
        self.hasInpaintModel = hasLaMa

        var initial = snapshot.currentSettings
        if initial.selectedLensID == nil,
           let bestMatch = LensCatalogEntry.closest(
               toFocalLength35mmEquiv: Double(snapshot.exif.effectiveFocalLength35mmEquiv),
               in: lenses
           ) {
            initial.selectedLensID = bestMatch.id
            initial.fNumber = Self.clampedFNumber(initial.fNumber, for: bestMatch)
        }
        initial.exportDepthVariant = models.exportVariant(for: initial.exportDepthVariant)
        self.draft = initial
        self.currentDepthTexture = snapshot.cachedDepthTexture
        self.currentDepthKey = snapshot.cachedDepthKey
        refreshInstalledItems()
    }

    /// Re-reads the installed lenses after an import and, if no lens was chosen yet, picks the one
    /// closest to the photo's focal length (as `init` does).
    private func refreshAvailableLenses() {
        let lenses = LensEmulationEngine.shared.availableCatalogEntries
        availableLenses = lenses
        guard draft.selectedLensID == nil,
              let bestMatch = LensCatalogEntry.closest(
                  toFocalLength35mmEquiv: Double(snapshot.exif.effectiveFocalLength35mmEquiv),
                  in: lenses
              ) else { return }
        var updated = draft
        updated.selectedLensID = bestMatch.id
        updated.fNumber = Self.clampedFNumber(updated.fNumber, for: bestMatch)
        suppressUpdates = true
        draft = updated
        suppressUpdates = false
    }

    var exportDepthChoices: [LensDepthVariant] { depthModels.exportChoices }

    func setExportDepthVariant(_ variant: LensDepthVariant) {
        guard exportDepthChoices.contains(variant), draft.exportDepthVariant != variant else { return }
        // Export-only setting: no preview re-render needed.
        suppressUpdates = true
        draft.exportDepthVariant = variant
        suppressUpdates = false
    }

    // MARK: - Installed data (imported from Files)

    struct InstalledItem: Identifiable, Equatable {
        enum Kind: Equatable { case depthModel(DepthPro2ModelVariant), inpaintModel, lensPack(String) }
        let kind: Kind
        let title: String
        let detail: String
        let bytes: Int64
        var id: String {
            switch kind {
            case .depthModel(let v): return "model.\(v.rawValue)"
            case .inpaintModel: return "model.\(DepthModelStore.inpaintModelName)"
            case .lensPack(let id): return "lens.\(id)"
            }
        }
    }

    /// Depth models and lens packs imported into Application Support, with their sizes.
    private(set) var installedItems: [InstalledItem] = []

    func refreshInstalledItems() {
        var items: [InstalledItem] = []
        for v in DepthModelStore.installedVariants() {
            items.append(InstalledItem(kind: .depthModel(v), title: v.displayName,
                                       detail: "\(v.rawValue).mlmodelc",
                                       bytes: DepthModelStore.installedSize(of: v)))
        }
        let hasLaMa = DepthModelStore.installedInpaintModelURL != nil
        hasInpaintModel = hasLaMa
        if hasLaMa {
            items.append(InstalledItem(kind: .inpaintModel,
                                       title: String(localized: "LaMa (hidden background fill)"),
                                       detail: "\(DepthModelStore.inpaintModelName).mlmodelc",
                                       bytes: DepthModelStore.installedInpaintModelSize()))
        }
        for id in LensPackStore.installedLensIDs() {
            let name = LensCatalogEntry.entry(for: id)?.fullName ?? id
            items.append(InstalledItem(kind: .lensPack(id), title: name, detail: "\(id).lenspack",
                                       bytes: LensPackStore.installedSize(id: id)))
        }
        installedItems = items
    }

    /// Deletes an imported depth model or lens pack and updates the studio (lens list, models, preview).
    func deleteInstalledItem(_ item: InstalledItem) {
        guard !isImportingDepthModel else { return }
        do {
            switch item.kind {
            case .depthModel(let v):
                LensEmulationEngine.shared.unloadDepthModel()
                try DepthModelStore.deleteModel(v)
                refreshDepthModels()
            case .inpaintModel:
                try DepthModelStore.deleteInpaintModel()
            case .lensPack(let id):
                try LensPackStore.delete(id: id)
                LensEmulationEngine.shared.reloadLensPacks()
                highResLensIDs = LensPackStore.installedLensIDs()
                availableLenses = LensEmulationEngine.shared.availableCatalogEntries
                if draft.selectedLensID == id {
                    selectLens(nil)
                }
            }
        } catch {
            errorMessage = DepthModelStore.describe(error)
        }
        refreshInstalledItems()
    }

    /// Installs a Depth Pro 2 model (`.aar` archive or `.mlmodelc`) picked in the Files app
    /// (e.g. from iCloud Drive) into the app container, then starts depth estimation with it.
    func importDepthModel(from urls: [URL]) {
        guard !isImportingDepthModel, !urls.isEmpty else { return }
        isImportingDepthModel = true
        depthModelImportStatus = nil
        let report: @Sendable (DepthModelStore.ImportProgress) -> Void = { [weak self] progress in
            let text = progress.localizedDescription
            Task { @MainActor [weak self] in
                guard let self, self.isImportingDepthModel else { return }
                self.depthModelImportStatus = text
            }
        }
        Task { [weak self] in
            do {
                let target = try await Task.detached(priority: .userInitiated) {
                    try await DepthModelStore.importModel(from: urls, progress: report)
                }.value
                guard let self else { return }
                defer { self.refreshInstalledItems() }
                if target == .inpaintModel {
                    // Used only when exporting; nothing to reload.
                    self.isImportingDepthModel = false
                    self.depthModelImportStatus = nil
                    return
                }
                if target == .lensPacks {
                    LensEmulationEngine.shared.reloadLensPacks()
                    self.highResLensIDs = LensPackStore.installedLensIDs()
                    self.refreshAvailableLenses()
                    self.isImportingDepthModel = false
                    self.depthModelImportStatus = nil
                    self.start()
                    return
                }
                self.refreshDepthModels()
                self.isImportingDepthModel = false
                self.depthModelImportStatus = nil
            } catch {
                guard let self else { return }
                self.isImportingDepthModel = false
                self.depthModelImportStatus = nil
                self.errorMessage = DepthModelStore.describe(error)
            }
        }
    }

    private func refreshDepthModels() {
        LensEmulationEngine.shared.reloadDepthModels()
        let models = LensEmulationEngine.shared.depthModels
        depthModels = models
        suppressUpdates = true
        draft.exportDepthVariant = models.exportVariant(for: draft.exportDepthVariant)
        suppressUpdates = false
        start()
    }

    func start() {
        prepareTask?.cancel()
        depthFailure = nil
        let variant = draft.previewDepthVariant
        previewModel = "DP2 S"
        let key = EditorViewModel.DepthCacheKey(sourceRevision: snapshot.sourceRevision, variant: variant)
        if needsDepthModel || currentDepthKey != key {
            renderTask?.cancel()
            activePreviewWork?.cancel()
            currentDepthKey = nil
            showDepthOverlay = false
            currentDepthTexture = nil
            depthOverlayImage = nil
            renderedImage = nil
            timingLabel = nil
            resolvedFocusMeters = nil
            resolvedFocusMetersList = []
            isAddingFocusPoint = false
            isRendering = false
        }
        depthStage = !needsDepthModel && currentDepthTexture == nil ? .preparing : nil
        guard !needsDepthModel else { return }
        prepareTask = Task { [weak self] in
            await self?.prepareSourceAndDepth(neededKey: key)
        }
    }

    func cancelTasks() {
        depthStage = nil
        isRendering = false
        prepareTask?.cancel()
        renderTask?.cancel()
        activePreviewWork?.cancel()
        Task.detached(priority: .utility) {
            LensEmulationEngine.shared.releaseTransientGPUCache()
        }
    }

    func setFocusPoint(_ uv: CGPoint) {
        draft.focusPoint = Self.clampedUV(uv)
    }

    func setFocusPoint(_ uv: CGPoint, at index: Int) {
        guard draft.focusPoints.indices.contains(index) else { return }
        var updated = draft
        updated.activeFocusIndex = index
        updated.focusPoints[index].point = Self.clampedUV(uv)
        draft = updated
    }

    func addFocusPoint(at uv: CGPoint) {
        guard draft.focusPoints.count < LensEmulationSettings.maxFocusPoints else {
            isAddingFocusPoint = false
            return
        }
        var updated = draft
        let clamped = Self.clampedUV(uv)
        updated.focusPoints.append(FocusPin(point: clamped))
        updated.activeFocusIndex = updated.focusPoints.count - 1
        if updated.focusPoints.count == 2 {
            updated.focusCombineMode = .splitFocus
        }
        isAddingFocusPoint = false
        resolvedFocusMeters = nil
        draft = updated
    }

    func selectFocusPoint(at index: Int) {
        guard draft.focusPoints.indices.contains(index) else { return }
        isAddingFocusPoint = false
        guard draft.activeFocusIndex != index else { return }
        if index < resolvedFocusMetersList.count {
            let v = resolvedFocusMetersList[index]
            resolvedFocusMeters = (v.isFinite && v > 0.01) ? v : nil
        } else {
            resolvedFocusMeters = nil
        }
        draft.activeFocusIndex = index
    }

    func removeFocusPoint(at index: Int) {
        guard draft.focusPoints.count > 1, draft.focusPoints.indices.contains(index) else { return }
        var updated = draft
        updated.focusPoints.remove(at: index)
        if updated.activeFocusIndex >= updated.focusPoints.count {
            updated.activeFocusIndex = updated.focusPoints.count - 1
        } else if index < updated.activeFocusIndex {
            updated.activeFocusIndex -= 1
        }
        if index < resolvedFocusMetersList.count {
            resolvedFocusMetersList.remove(at: index)
        }
        let newActive = updated.activeFocusIndex
        if newActive < resolvedFocusMetersList.count {
            let v = resolvedFocusMetersList[newActive]
            resolvedFocusMeters = (v.isFinite && v > 0.01) ? v : nil
        } else {
            resolvedFocusMeters = nil
        }
        draft = updated
    }

    func updateActiveFocusShift(_ shift: Double) {
        let idx = draft.clampedActiveFocusIndex
        guard draft.focusPoints.indices.contains(idx) else { return }
        let clamped = min(max(shift, -1.0), 1.0)
        draft.focusPoints[idx].distanceShift = abs(clamped) < 0.005 ? 0.0 : clamped
    }

    func updateActiveFocusBlurScale(_ scale: Double) {
        let idx = draft.clampedActiveFocusIndex
        guard draft.focusPoints.indices.contains(idx) else { return }
        let clamped = min(max(scale, 0.25), 2.0)
        draft.focusPoints[idx].blurScale = clamped
    }

    func setFocusCombineMode(_ mode: FocusCombineMode) {
        guard draft.focusCombineMode != mode else { return }
        draft.focusCombineMode = mode
    }

    func resetFocusPoints() {
        isAddingFocusPoint = false
        resolvedFocusMeters = nil
        resolvedFocusMetersList = []
        var updated = draft
        updated.resetFocusPoints()
        draft = updated
    }

    func effectiveFocusMeters(at index: Int) -> Float? {
        if index < resolvedFocusMetersList.count {
            let v = resolvedFocusMetersList[index]
            if v.isFinite && v > 0.01 { return v }
            return nil
        }
        if draft.focusPoints.count == 1, index == 0,
           let primary = resolvedFocusMeters, primary.isFinite && primary > 0.01 {
            return primary
        }
        return nil
    }

    private static func clampedUV(_ uv: CGPoint) -> CGPoint {
        CGPoint(
            x: min(max(uv.x, 0.01), 0.99),
            y: min(max(uv.y, 0.01), 0.99)
        )
    }

    func selectLens(_ id: String?) {
        guard draft.selectedLensID != id else { return }
        if let entry = LensCatalogEntry.entry(for: id) {
            let adjusted = Self.clampedFNumber(draft.fNumber, for: entry)
            if adjusted != draft.fNumber {
                suppressUpdates = true
                draft.fNumber = adjusted
                suppressUpdates = false
            }
        }
        draft.selectedLensID = id
    }

    private static func clampedFNumber(_ fNumber: Double, for entry: LensCatalogEntry) -> Double {
        if fNumber < entry.maxFNumber || abs(fNumber - entry.maxFNumber) < 0.04 {
            return entry.maxFNumber
        }
        return fNumber
    }

    func toggleDepthOverlay() {
        guard hasDepth else { return }
        showDepthOverlay.toggle()
        guard showDepthOverlay, depthOverlayImage == nil, let depthTex = currentDepthTexture else { return }
        Task { [weak self] in
            guard let self else { return }
            do {
                let overlay = try await Task.detached(priority: .userInitiated) {
                    try LensEmulationEngine.shared.makeDepthOverlayImage(from: depthTex)
                }.value
                if self.showDepthOverlay, self.currentDepthTexture === depthTex {
                    self.depthOverlayImage = overlay
                }
            } catch {
                if self.showDepthOverlay, self.currentDepthTexture === depthTex {
                    self.showDepthOverlay = false
                    self.errorMessage = error.localizedDescription
                }
            }
        }
    }

    // MARK: - Internal Pipeline

    private func handleDraftChange(oldValue: LensEmulationSettings, newValue: LensEmulationSettings) {
        if !newValue.isActive {
            showDepthOverlay = false
            renderTask?.cancel()
            activePreviewWork?.cancel()
            renderedImage = nil
            resolvedFocusMeters = nil
            resolvedFocusMetersList = []
            isAddingFocusPoint = false
            timingLabel = nil
            isRendering = false
            return
        }
        if oldValue.renderKey != newValue.renderKey {
            let isSplitBoth = (oldValue.focusPoints.count > 1)
                && (newValue.focusPoints.count > 1)
                && (oldValue.focusCombineMode == .splitFocus)
                && (newValue.focusCombineMode == .splitFocus)
            let activeChanged = !isSplitBoth && (oldValue.activeFocusIndex != newValue.activeFocusIndex)
            let geometryChanged = (oldValue.focusPoints.map(\.point) != newValue.focusPoints.map(\.point))
                || activeChanged
                || (oldValue.focusCombineMode != newValue.focusCombineMode)
            let immediate = (oldValue.selectedLensID != newValue.selectedLensID) || geometryChanged
            scheduleRender(immediate: immediate)
        }
    }

    private func prepareSourceAndDepth(neededKey: EditorViewModel.DepthCacheKey) async {
        let snap = snapshot
        let targetVariant = neededKey.variant
        do {
            // 1. Upload linear RAW preview buffer to GPU Linear Display P3 texture once
            if sourceLinearP3Texture == nil {
                let tex = try await Task.detached(priority: .userInitiated) {
                    try LensEmulationEngine.shared.uploadToLinearP3Texture(
                        buffer: snap.previewBuffer,
                        sourceColorSpace: snap.sourceColorSpace,
                        isCCTFEncoded: snap.isCCTFEncoded
                    )
                }.value
                guard !Task.isCancelled else { return }
                sourceLinearP3Texture = tex
            }

            // 2. Ensure metric depth map for current preview variant
            if currentDepthTexture == nil {
                depthStage = .estimating
                let focal35 = snap.exif.effectiveFocalLength35mmEquiv
                let depthTex = try await Task.detached(priority: .userInitiated) {
                    let cgImage = try ProRAWDecoder.makeDepthSDRCGImage(
                        fromSource: snap.source, maxLongEdge: EditorViewModel.depthInputLongEdge(for: targetVariant)
                    )
                    return try LensEmulationEngine.shared.estimateDepthTexture(
                        from: cgImage,
                        focalLength35mmEquiv: focal35,
                        variant: targetVariant
                    )
                }.value
                guard !Task.isCancelled else { return }
                currentDepthTexture = depthTex
                currentDepthKey = neededKey
                depthStage = nil
            }

            guard !Task.isCancelled else { return }
            if draft.isActive {
                scheduleRender(immediate: true)
            }
        } catch is CancellationError {
            if !Task.isCancelled { depthStage = nil }
        } catch {
            if !Task.isCancelled {
                depthStage = nil
                showDepthOverlay = false
                depthOverlayImage = nil
                depthFailure = error.localizedDescription
            }
        }
    }

    private func scheduleRender(immediate: Bool) {
        renderTask?.cancel()
        activePreviewWork?.cancel()
        guard draft.isActive,
              let srcTex = sourceLinearP3Texture,
              let depthTex = currentDepthTexture else {
            return
        }

        let capturedSettings = draft
        let capturedEXIF = exif

        renderTask = Task { [weak self] in
            if !immediate {
                try? await Task.sleep(nanoseconds: 35_000_000)
            }
            guard !Task.isCancelled, let self else { return }
            self.isRendering = true

            do {
                let fastWork = Task.detached(priority: .userInitiated) {
                    try LensEmulationEngine.shared.renderInteractivePreview(
                        sourceLinearP3Texture: srcTex,
                        depthMetersTexture: depthTex,
                        settings: capturedSettings,
                        exif: capturedEXIF,
                        quality: .interactive
                    )
                }
                self.activePreviewWork = fastWork
                let fastFrame = try await fastWork.value
                guard !Task.isCancelled else { return }
                self.applyFrame(fastFrame)

                // Settle refinement pass at balanced quality
                try? await Task.sleep(nanoseconds: 200_000_000)
                guard !Task.isCancelled else { return }

                let refinedWork = Task.detached(priority: .utility) {
                    try LensEmulationEngine.shared.renderInteractivePreview(
                        sourceLinearP3Texture: srcTex,
                        depthMetersTexture: depthTex,
                        settings: capturedSettings,
                        exif: capturedEXIF,
                        quality: .balanced
                    )
                }
                self.activePreviewWork = refinedWork
                let refinedFrame = try await refinedWork.value
                guard !Task.isCancelled else { return }
                self.applyFrame(refinedFrame)
                self.isRendering = false
            } catch is CancellationError {
                if !Task.isCancelled {
                    self.isRendering = false
                }
            } catch {
                if !Task.isCancelled {
                    self.isRendering = false
                    self.errorMessage = EditorViewModel.userMessage(for: error)
                }
            }
        }
    }

    private func applyFrame(_ frame: LensPreviewFrame) {
        renderedImage = frame.image
        if !frame.resolvedFocusMetersList.isEmpty {
            resolvedFocusMetersList = frame.resolvedFocusMetersList
        }
        let activeIdx = draft.clampedActiveFocusIndex
        if activeIdx < resolvedFocusMetersList.count {
            let v = resolvedFocusMetersList[activeIdx]
            resolvedFocusMeters = (v.isFinite && v > 0.01) ? v : nil
        } else if frame.resolvedFocusMeters.isFinite && frame.resolvedFocusMeters > 0.01 {
            resolvedFocusMeters = frame.resolvedFocusMeters
        }
        let ms = Int((frame.elapsedSeconds * 1000.0).rounded())
        let count = draft.focusPoints.count
        if let dist = resolvedFocusMeters {
            if count > 1 && draft.focusCombineMode == .splitFocus {
                timingLabel = String(format: "%d ms · %d pts · %.2f m", ms, count, dist)
            } else {
                timingLabel = String(format: "%d ms · %.2f m", ms, dist)
            }
        } else {
            timingLabel = "\(ms) ms"
        }
    }
}

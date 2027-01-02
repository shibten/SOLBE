import CoreGraphics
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
    // MARK: - Image Importing

    /// Starts a new import and returns its generation; any older, still-running load is superseded.
    internal func beginLoad() -> Int {
        cancelExportDepthPreload()
        loadGeneration &+= 1
        pendingLoadGeneration = loadGeneration
        isDecodingRAW = true
        return loadGeneration
    }

    /// Ends the current import (call only for the current generation).
    internal func finishLoad() {
        pendingLoadGeneration = nil
        isDownloadingRAWResources = false
        isDecodingRAW = false
    }

    /// After a failed import, make sure the preview of the still-committed image matches the current
    /// RAW params and preview size (a slider / size re-decode may have been cancelled by the import).
    internal func resyncPreviewAfterFailedLoad() {
        guard activeSource != nil else { return }
        if effectiveProRAWParams(forBypass: bypassFilmSimulation) != decodedProRAWParams || previewLongEdge != decodedPreviewLongEdge
            || (bypassChangesRAWDecode && bypassFilmSimulation != decodedBypassFilm) {
            scheduleRAWDecodeAndSimulate(immediate: true)
        } else if previewInputBuffer != nil {
            scheduleSimulation(immediate: true)
        }
    }

    /// After an export: re-run whatever preview work the export cancelled or suppressed.
    internal func resyncPreviewAfterExport() {
        guard activeSource != nil, pendingLoadGeneration == nil else { return }
        if scenePhase == .background {
            needsRenderWhenActive = true
            return
        }
        needsRenderWhenActive = false
        resyncPreviewAfterFailedLoad()
        schedulePreviewDepthPrewarm()
    }

    func loadSampleChart() async {
        let generation = beginLoad()
        guard let url = SpektrafilmResourceLocator.sampleChartURL else {
            finishLoad()
            errorMessage = Self.userMessage(for: EditorError.sampleChartMissing)
            return
        }
        await loadImage(from: .fileURL(url), isSample: true, generation: generation)
    }

    func importFromPhotosPicker(_ item: PhotosPickerItem) async {
        let generation = beginLoad()

        let types = item.supportedContentTypes
        let dngType = UTType("com.adobe.raw-image")
        let hasRawType = types.contains { type in
            type.conforms(to: .rawImage) || (dngType.map { type.conforms(to: $0) } ?? false)
        }

        // Load RAW / ProRAW DNG FileRepresentation FIRST so iOS does not silently transcode to JPEG.
        if hasRawType {
            if let dng = try? await item.loadTransferable(type: DNGFileTransferable.self) {
                await loadImage(from: .fileURL(dng.fileURL), isSample: false, generation: generation)
                return
            }
            if let raw = try? await item.loadTransferable(type: RawImageFileTransferable.self) {
                await loadImage(from: .fileURL(raw.fileURL), isSample: false, generation: generation)
                return
            }
        }

        // The picker may expose only a JPEG/HEIC even for RAW-only photos. Check the library for the RAW.
        if let identifier = item.itemIdentifier,
           let rawURL = await Self.fetchPairedRAW(localIdentifier: identifier) {
            await loadImage(from: .fileURL(rawURL), isSample: false, generation: generation)
            return
        }

        do {
            if let data = try await item.loadTransferable(type: Data.self) {
                let hint = types.first
                await loadImage(from: .data(data, hint), isSample: false, generation: generation)
            } else {
                guard generation == loadGeneration else { return }
                finishLoad()
                errorMessage = Self.userMessage(for: EditorError.photoDataUnavailable)
                resyncPreviewAfterFailedLoad()
            }
        } catch {
            guard generation == loadGeneration else { return }
            finishLoad()
            if !(error is CancellationError) {
                errorMessage = Self.userMessage(for: error)
            }
            resyncPreviewAfterFailedLoad()
        }
    }

    /// Copies the RAW resource of a Photos asset into staging, if there is one.
    /// The picker may hand over only a JPEG/HEIC, for RAW+JPEG pairs and for some RAW-only photos, so this asks for
    /// Photo Library access once. If access is refused the JPEG/HEIC is used.
    nonisolated static func fetchPairedRAW(localIdentifier: String) async -> URL? {
        var status = PHPhotoLibrary.authorizationStatus(for: .readWrite)
        if status == .notDetermined {
            status = await PHPhotoLibrary.requestAuthorization(for: .readWrite)
        }
        guard status == .authorized || status == .limited,
              let asset = PHAsset.fetchAssets(withLocalIdentifiers: [localIdentifier], options: nil).firstObject
        else { return nil }
        let raw = PHAssetResource.assetResources(for: asset).first { resource in
            UTType(resource.uniformTypeIdentifier)?.conforms(to: .rawImage) ?? false
        }
        guard let raw else { return nil }
        let ext = (raw.originalFilename as NSString).pathExtension
        let dest = ImportStagingStore.makeStagingURL(extension: ext.isEmpty ? "dng" : ext)
        let options = PHAssetResourceRequestOptions()
        options.isNetworkAccessAllowed = true
        do {
            try await PHAssetResourceManager.default().writeData(for: raw, toFile: dest, options: options)
            return dest
        } catch {
            try? FileManager.default.removeItem(at: dest)
            return nil
        }
    }

    func importFromFileURL(_ url: URL) async {
        let generation = beginLoad()
        errorMessage = nil

        let ext = url.pathExtension.isEmpty ? "img" : url.pathExtension
        let stagedURL = ImportStagingStore.makeStagingURL(extension: ext)
        do {
            // Copy off the main actor with file coordination (waits for iCloud downloads) while
            // holding security-scoped access for the whole read.
            try await Self.runDetached {
                let accessed = url.startAccessingSecurityScopedResource()
                defer {
                    if accessed { url.stopAccessingSecurityScopedResource() }
                }
                try Task.checkCancellation()
                var coordinationError: NSError?
                var copyError: Error?
                NSFileCoordinator(filePresenter: nil).coordinate(
                    readingItemAt: url,
                    options: [.withoutChanges],
                    error: &coordinationError
                ) { readURL in
                    do {
                        try FileManager.default.copyItem(at: readURL, to: stagedURL)
                        ImportStagingStore.markFresh(stagedURL)
                    } catch {
                        copyError = error
                    }
                }
                if let error = coordinationError ?? copyError {
                    throw error
                }
            }
        } catch {
            try? FileManager.default.removeItem(at: stagedURL)
            guard generation == loadGeneration else { return }
            finishLoad()
            if !(error is CancellationError) {
                errorMessage = Self.userMessage(for: error)
            }
            resyncPreviewAfterFailedLoad()
            return
        }
        await loadImage(from: .fileURL(stagedURL), isSample: false, generation: generation)
    }

    internal func loadImage(from source: ActiveImageSource, isSample: Bool, generation: Int) async {
        guard generation == loadGeneration else {
            discardStagedFile(of: source)
            return
        }
        decodeTask?.cancel()
        renderTask?.cancel()
        isDecodingRAW = true
        isRendering = false

        let meteringParams = params
        let maxLongEdge = previewLongEdge

        do {
            // Policy: initial preview always decodes with RAW 8 (`preferLatestDecoder: false`) for both
            // stacked RAW (ProRAW / LinearRaw) and Bayer RAW so import & interactive editing stay fast.
            let useLatestDecoder = false
            // Decode into locals; nothing committed until the decode has succeeded and is still current.
            let bypassFilm = bypassFilmSimulation
            let (decoded, profile, base, preview, appleBypassSupported, effectiveParams, meter, filmEV) = try await Self.runDetached {
                try Task.checkCancellation()
                let profile = isSample ? nil : Self.extractDNGProfile(source: source)
                let appleBypassSupported = !isSample && profile?.hasUsableGainTable != true
                    && (try? ProRAWDecoder.supportsAppleBypass(source: source)) == true
                let meter = try Self.makeFilmMeter(source: source, profile: profile)
                try Task.checkCancellation()
                var initial = meteringParams
                initial.io.filmAspectRatio = meter.aspect
                let filmEV = meter.ev(for: initial)
                var effectiveParams = Self.defaultProRAWParams(
                    forBypass: bypassFilm, hasGainTable: profile?.hasUsableGainTable == true,
                    supportsAppleBypass: appleBypassSupported
                )
                if !bypassFilm { effectiveParams.exposureEV = filmEV }
                let appleBypass = bypassFilm && appleBypassSupported
                let applier = (appleBypass ? nil : profile).map {
                    DNGProfileApplier(profile: $0, bypassFilm: bypassFilm,
                                      localToneMapAmount: effectiveParams.localToneMapAmount)
                }
                let decodeParams = applier?.decodeParams(effectiveParams) ?? effectiveParams
                let decoded = try Self.decode(
                    source: source,
                    params: decodeParams,
                    maxLongEdge: maxLongEdge,
                    preferLatestDecoder: useLatestDecoder,
                    rawInDisplayP3: applier != nil
                )
                let base = applier.map { _ in
                    PreviewDNGBase(params: decodeParams, longEdge: maxLongEdge,
                                   preferLatestDecoder: useLatestDecoder, decoded: decoded)
                }
                let preview = try applier?.apply(to: decoded.buffer) ?? decoded.buffer
                return (decoded, profile, base, preview, appleBypassSupported, effectiveParams, meter, filmEV)
            }
            guard generation == loadGeneration else {
                discardStagedFile(of: source)
                return
            }

            let origImage = try await Self.runDetached {
                ImagePixelConverter.makePreviewUIImage(
                    from: preview,
                    colorSpaceName: decoded.inputColorSpace,
                    isCCTFEncoded: decoded.inputCCTFDecoding
                )
            }
            guard generation == loadGeneration else {
                discardStagedFile(of: source)
                return
            }

            // Drop any slider-triggered decode for the previous image before committing.
            decodeTask?.cancel()
            decodeTask = nil
            depthPrewarmTask?.cancel()
            depthPrewarmTask = nil
            replaceStagedImportTracking(for: source)
            activeSource = source
            activeDNGProfile = profile
            supportsAppleBypass = appleBypassSupported
            previewDNGBase = base
            decodedBypassFilm = bypassFilm
            presetSelection = PresetSelection()
            committedSourceID &+= 1
            sourceRevision &+= 1

            suppressReactiveUpdates = true
            filmMeter = meter
            initialFilmEV = filmEV
            proRAWParams = ProRAWDecodeParams(exposureEV: filmEV)
            clearRAWBypassToneOverrides()
            sourceKind = isSample ? .sample : Self.mapKind(decoded.kind)
            isLocalToneMapSupported = isSample ? false : decoded.isLocalToneMapSupported
            asShotTemperature = decoded.asShotTemperature ?? 5500.0
            asShotTint = decoded.asShotTint ?? 0.0
            currentMetadata = decoded.metadata
            opticalEXIF = LensEmulationEngine.extractOpticalEXIF(from: decoded.metadata)
            lensSettings = LensEmulationSettings.makeDefault()
            resolvedFocusDistanceMeters = nil
            cachedPreviewBokehKey = nil
            cachedPreviewBokehBuffer = nil
            cachedDepthKey = nil
            cachedDepthTexture = nil
            rawDecoderVersion = isSample ? nil : decoded.decoderVersion
            supportedRAWDecoderVersions = isSample ? [] : decoded.supportedDecoderVersions
            nativeWidth = decoded.nativeWidth
            nativeHeight = decoded.nativeHeight
            params.io.filmAspectRatio = defaultFilmAspectRatio
            params.camera.autoExposure = false
            previewInputBuffer = preview
            decodedPreviewLongEdge = maxLongEdge
            decodedProRAWParams = effectiveParams
            allowLatestRAWDecoder = useLatestDecoder
            sourceInputColorSpace = decoded.inputColorSpace
            sourceInputCCTFDecoding = decoded.inputCCTFDecoding
            params.io.inputColorSpace = decoded.inputColorSpace
            params.io.inputCCTFDecoding = decoded.inputCCTFDecoding
            suppressReactiveUpdates = false

            originalUIImage = origImage
            finishLoad()
            // Always render the committed buffer right away (never keep the previous photo's render
            // on screen), then refine at the new size bucket if the canvas changed during the load.
            scheduleSimulation(immediate: true)
            if previewLongEdge != decodedPreviewLongEdge || (bypassChangesRAWDecode && bypassFilm != bypassFilmSimulation) {
                scheduleRAWDecodeAndSimulate()
            }
            schedulePreviewDepthPrewarm()
        } catch {
            discardStagedFile(of: source)
            // A superseded load stays silent and leaves the busy state to the newer load.
            guard generation == loadGeneration else { return }
            finishLoad()
            if !(error is CancellationError) {
                errorMessage = Self.userMessage(for: error)
            }
            // Keep the previous image: restart the decode/render that was cancelled for it.
            resyncPreviewAfterFailedLoad()
        }
    }

    /// Deletes a staged import copy that was never committed (failed or superseded load).
    internal func discardStagedFile(of source: ActiveImageSource) {
        guard case .fileURL(let url) = source,
              url != currentStagedImportURL,
              url.standardizedFileURL.path.hasPrefix(ImportStagingStore.stagingDirectoryURL().standardizedFileURL.path + "/")
        else { return }
        try? FileManager.default.removeItem(at: url)
    }

    internal func replaceStagedImportTracking(for newSource: ActiveImageSource) {
        let stagingDirPath = ImportStagingStore.stagingDirectoryURL().standardizedFileURL.path
        let newStagedURL: URL?
        if case .fileURL(let url) = newSource,
           url.standardizedFileURL.path.hasPrefix(stagingDirPath + "/") {
            newStagedURL = url
        } else {
            newStagedURL = nil
        }

        if let oldURL = currentStagedImportURL, oldURL != newStagedURL {
            try? FileManager.default.removeItem(at: oldURL)
        }
        currentStagedImportURL = newStagedURL
    }

}

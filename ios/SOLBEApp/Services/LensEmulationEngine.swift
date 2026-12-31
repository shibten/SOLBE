import CoreFoundation
import CoreGraphics
import CoreML
import CryptoKit
import Foundation
import Metal
import OpticalBokehKit
import SpektrafilmCore
import UIKit
import os

private struct BridgeConvertUniforms {
    var width: UInt32
    var height: UInt32
    var channels: UInt32
    var decodeSRGB: UInt32
    var row0: SIMD4<Float>
    var row1: SIMD4<Float>
    var row2: SIMD4<Float>
}

private struct DepthVizUniforms {
    var width: UInt32
    var height: UInt32
    var minInvDepth: Float
    var maxInvDepth: Float
}

/// Thread-safe, lazy Metal + Core ML bridge connecting `OpticalBokehKit` to `SpektrafilmCore`.
///
/// Color-space design:
/// - Input `ImageBuffer` (typically Linear BT.2020 from `ProRAWDecoder`) is converted to Linear Display P3
///   on-the-fly during the single GPU texture upload pass so pixels match `.lenspack` PSF & tint primaries.
/// - Output remains directly in **Linear Display P3** (no round-trip back to BT.2020!), since
///   `SpektrafilmCore` natively ingests `inputColorSpace = "Display P3"` with `inputCCTFDecoding = false`.
final class LensEmulationEngine: @unchecked Sendable {
    static let shared = LensEmulationEngine()

    private let lock = NSLock()
    /// Serializes interactive preview GPU submit + readback so rapid slider scrubbing never races on shared `_previewOutTex`/`_previewRGBABuf`.
    private let previewRenderLock = NSLock()
    private var _device: MTLDevice?
    private var _commandQueue: MTLCommandQueue?
    private var _renderer: OpticalBokehRenderer?
    private var _depthManager: DepthPro2ModelManager?
    private var depthRevision: UInt64 = 0
    private var previewRevision: UInt64 = 0

    var depthModelRevision: UInt64 {
        lock.lock()
        defer { lock.unlock() }
        return depthRevision
    }

    var bokehResourceRevision: UInt64 {
        lock.lock()
        defer { lock.unlock() }
        return previewRevision
    }

    private var _depthComputeUnits: MLComputeUnits = .cpuAndGPU
    private var _lensPacks: [String: LensPack] = [:]

    private var _uploadPipeline: MTLComputePipelineState?
    private var _downloadPipeline: MTLComputePipelineState?
    private var _displayRGBA8Pipeline: MTLComputePipelineState?
    private var _depthVizPipeline: MTLComputePipelineState?
    private var _previewOutTex: MTLTexture?
    private var _previewRGBABuf: MTLBuffer?

    private init() {}

    // MARK: - Bundled Resource Locations

    private var lensPacksDirectoryURL: URL? {
        Bundle.main.url(forResource: "LensPacks", withExtension: nil)
    }

    /// Imported models (`Application Support/CoreMLModels`) take priority; a bundled
    /// `CoreMLModels` folder is still honored for builds that ship the model.
    private var coreMLModelsDirectoryURL: URL? {
        let imported = DepthModelStore.installedModelsDirectory
        if !DepthModelStore.installedVariants().isEmpty {
            return imported
        }
        return Bundle.main.url(forResource: "CoreMLModels", withExtension: nil)
    }

    /// Drops the cached depth manager so a freshly imported model directory is picked up.
    func reloadDepthModels() {
        lock.lock()
        _depthManager?.unload()
        _depthManager = nil
        depthRevision &+= 1
        previewRevision &+= 1
        lock.unlock()
        tierCacheLock.lock()
        tierCache.removeAll()
        tierCacheLock.unlock()
    }

    var availableCatalogEntries: [LensCatalogEntry] {
        LensCatalogEntry.bundledCatalog.filter { lensPackURL(id: $0.id) != nil }
    }

    /// Imported lens data (`LensPackStore`). A bundled `LensPacks` folder is still honored as a fallback
    /// for builds that ship one (release builds do not).
    func lensPackURL(id: String) -> URL? {
        if let installed = LensPackStore.installedPackURL(id: id) { return installed }
        guard let dir = lensPacksDirectoryURL else { return nil }
        let url = dir.appendingPathComponent("\(id).lenspack")
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    /// Drops cached lens packs so freshly imported lens data is picked up.
    func reloadLensPacks() {
        lock.lock()
        previewRevision &+= 1
        _lensPacks.removeAll(keepingCapacity: false)
        lock.unlock()
    }

    private let tierCacheLock = NSLock()
    private var tierCache: [URL: (modified: Date?, size: Int64?, tiers: Set<Int>)] = [:]

    /// `resolutionTiers(ofModelAt:)` regex-scans the whole `model.mil` (several MB), and
    /// `depthModels` is read on every preview render and by views; cache the result
    /// until the model file is replaced (import / delete changes its path or modification date).
    private func cachedResolutionTiers(ofModelAt url: URL) -> Set<Int> {
        let milPath = url.appendingPathComponent("model.mil").path
        let attrs = try? FileManager.default.attributesOfItem(atPath: milPath)
        let modified = attrs?[.modificationDate] as? Date
        let size = (attrs?[.size] as? NSNumber)?.int64Value
        tierCacheLock.lock()
        if let cached = tierCache[url], cached.modified == modified, cached.size == size {
            tierCacheLock.unlock()
            return cached.tiers
        }
        tierCacheLock.unlock()
        let tiers = Set(DepthPro2Estimator.resolutionTiers(ofModelAt: url))
        tierCacheLock.lock()
        tierCache[url] = (modified, size, tiers)
        tierCacheLock.unlock()
        return tiers
    }

    /// Compiled H+ model used at the default export tier, for benchmark compute-plan reports.
    var hugeDepthModelURL: URL? {
        guard let dir = coreMLModelsDirectoryURL else { return nil }
        return backingDepthModel(for: .huge2048)?.resolveURL(in: dir)
    }

    private var installedDepthModels: [LensDepthVariant: DepthPro2ModelVariant] {
        guard let dir = coreMLModelsDirectoryURL else { return [:] }
        var models: [LensDepthVariant: DepthPro2ModelVariant] = [:]
        if DepthPro2ModelVariant.small.resolveURL(in: dir) != nil {
            models[.small] = .small
        }
        if let url = DepthPro2ModelVariant.hugeDual.resolveURL(in: dir) {
            let tiers = cachedResolutionTiers(ofModelAt: url)
            for choice in LensDepthVariant.allCases {
                guard let tier = choice.resolutionTier, tiers.contains(tier) else { continue }
                models[choice] = .hugeDual
            }
        }
        return models
    }

    var depthModels: DepthModelAvailability {
        let installed = installedDepthModels
        return DepthModelAvailability(variants: LensDepthVariant.allCases.filter { installed[$0] != nil })
    }

    func backingDepthModel(for variant: LensDepthVariant) -> DepthPro2ModelVariant? {
        installedDepthModels[variant]
    }

    // MARK: - Lazy Initialization

    private func ensureGPUCoreLocked() throws -> (MTLDevice, MTLCommandQueue, OpticalBokehRenderer) {
        if let dev = _device, let q = _commandQueue, let ren = _renderer {
            return (dev, q, ren)
        }
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else {
            throw LensEmulationError.metalUnavailable
        }
        let ren = try OpticalBokehRenderer(device: dev)
        _device = dev
        _commandQueue = q
        _renderer = ren
        return (dev, q, ren)
    }

    private func ensureBridgePipelinesLocked(device: MTLDevice) throws -> (
        upload: MTLComputePipelineState,
        download: MTLComputePipelineState,
        display: MTLComputePipelineState,
        depthViz: MTLComputePipelineState
    ) {
        if let u = _uploadPipeline, let d = _downloadPipeline, let disp = _displayRGBA8Pipeline, let dv = _depthVizPipeline {
            return (u, d, disp, dv)
        }
        let options = MTLCompileOptions()
        options.mathMode = .fast
        let library: MTLLibrary
        do {
            library = try device.makeLibrary(source: Self.bridgeMetalSource, options: options)
        } catch {
            throw LensEmulationError.shaderCompilationFailed(error.localizedDescription)
        }
        guard let fUpload = library.makeFunction(name: "uploadRGBBufferToLinearP3"),
              let fDownload = library.makeFunction(name: "downloadLinearP3ToRGBBuffer"),
              let fDisplay = library.makeFunction(name: "linearP3ToDisplayRGBA8"),
              let fDepth = library.makeFunction(name: "depthMetersToOverlayRGBA8") else {
            throw LensEmulationError.shaderCompilationFailed("Missing bridge kernel functions.")
        }
        do {
            let pUpload = try device.makeComputePipelineState(function: fUpload)
            let pDownload = try device.makeComputePipelineState(function: fDownload)
            let pDisplay = try device.makeComputePipelineState(function: fDisplay)
            let pDepth = try device.makeComputePipelineState(function: fDepth)
            _uploadPipeline = pUpload
            _downloadPipeline = pDownload
            _displayRGBA8Pipeline = pDisplay
            _depthVizPipeline = pDepth
            return (pUpload, pDownload, pDisplay, pDepth)
        } catch {
            throw LensEmulationError.shaderCompilationFailed(error.localizedDescription)
        }
    }

    private func ensureDepthManagerLocked(device: MTLDevice) throws -> DepthPro2ModelManager {
        if let existing = _depthManager {
            return existing
        }
        guard let modelsDir = coreMLModelsDirectoryURL else {
            throw LensEmulationError.missingBundledResources("CoreMLModels folder")
        }
        // `.cpuAndGPU` avoids multi-minute cold ANE compilation on first launch while running fast on Apple Silicon.
        let mgr = DepthPro2ModelManager(
            modelsDirectory: modelsDir,
            device: device,
            computeUnits: _depthComputeUnits
        )
        _depthManager = mgr
        return mgr
    }

    func lensPack(id: String) throws -> LensPack {
        lock.lock()
        defer { lock.unlock() }
        if let cached = _lensPacks[id] {
            return cached
        }
        let (device, _, _) = try ensureGPUCoreLocked()
        guard let url = lensPackURL(id: id) else {
            throw LensEmulationError.lensNotFound(id)
        }
        let pack = try LensPack.load(from: url, device: device)
        _lensPacks[id] = pack
        return pack
    }

    // MARK: - Memory Management

    func unloadDepthModel(except retained: DepthPro2ModelVariant? = nil) {
        guard let manager = lock.withLock({ _depthManager }) else { return }
        if let retained {
            for variant in DepthPro2ModelVariant.allCases where variant != retained {
                manager.unload(variant: variant)
            }
        } else {
            manager.unload()
        }
    }

    func unloadHeavyDepthModel() {
        let manager = lock.withLock { _depthManager }
        manager?.unloadHeavy()
    }

    /// Switches Core ML `computeUnits` on the depth manager (primarily used by the on-device Benchmark sheet).
    func setDepthComputeUnits(_ computeUnits: MLComputeUnits) {
        lock.lock()
        _depthComputeUnits = computeUnits
        let mgr = _depthManager
        lock.unlock()
        mgr?.setComputeUnits(computeUnits)
    }

    var depthComputeUnits: MLComputeUnits {
        lock.lock()
        let fallback = _depthComputeUnits
        let mgr = _depthManager
        lock.unlock()
        return mgr?.computeUnits ?? fallback
    }

    /// Releases pooled intermediate bokeh textures (e.g. after a 12MP/48MP export completes).
    func releaseTransientGPUCache() {
        lock.lock()
        let ren = _renderer
        _previewOutTex = nil
        _previewRGBABuf = nil
        lock.unlock()
        ren?.releaseCachedResources()
    }

    /// Releases non-essential cached lens packs under memory pressure (keeps only `keepingLensID` if provided).
    func trimLensPacks(keepingLensID: String?) {
        lock.lock()
        if let keep = keepingLensID, let pack = _lensPacks[keep] {
            _lensPacks = [keep: pack]
            pack.releaseActiveAtlas()
        } else {
            _lensPacks.removeAll(keepingCapacity: false)
        }
        lock.unlock()
    }

    // MARK: - EXIF Bridge

    static func extractOpticalEXIF(from metadata: ImageMetadata?) -> OpticalEXIFMetadata {
        guard let rawProps = metadata?.rawProperties, !rawProps.isEmpty else {
            return OpticalEXIFMetadata(
                cameraModel: "Unknown Camera",
                lensModel: "",
                physicalFocalLengthMM: 6.765,
                rawFocalLength35mmEquiv: nil,
                digitalZoomRatio: 1.0,
                effectiveFocalLength35mmEquiv: 24.0,
                fNumber: 1.78,
                effectiveSensorCropFactor: 24.0 / 6.765
            )
        }
        var bridged: [CFString: Any] = [:]
        bridged.reserveCapacity(rawProps.count)
        for (k, v) in rawProps {
            bridged[k as CFString] = v
        }
        return OpticalEXIFMetadata.extract(fromImageProperties: bridged)
    }

    // MARK: - Depth Estimation

    private func depthManager(for resolved: LensDepthVariant) throws -> DepthPro2ModelManager {
        if resolved == .huge2560 {
            let available = os_proc_available_memory()
            // Mac QA measured approximately 4.2 GiB peak for 2560. A zero budget means unknown.
            if available > 0, Double(available) < 4.2 * 1024 * 1024 * 1024 {
                throw LensEmulationError.insufficientDepthMemory
            }
        }
        return try lock.withLock {
            let (device, _, _) = try ensureGPUCoreLocked()
            return try ensureDepthManagerLocked(device: device)
        }
    }

    func preloadExportDepth(forWidth width: Int, height: Int, variant: LensDepthVariant) throws {
        if let error = depthModels.importError { throw error }
        guard backingDepthModel(for: variant) == .hugeDual else { return }
        try Task.checkCancellation()
        let manager = try depthManager(for: variant)
        try manager.preload(forWidth: width, height: height, resolutionTier: variant.resolutionTier)
    }

    func estimateDepthTexture(
        from cgImage: CGImage,
        focalLength35mmEquiv: Float,
        variant: LensDepthVariant,
        timing: DepthExportTiming? = nil,
        progressHandler: (@Sendable (Int, Int) -> Void)? = nil
    ) throws -> MTLTexture {
        if let error = depthModels.importError { throw error }
        guard let model = backingDepthModel(for: variant) else {
            throw BokehError.depthEstimatorUnavailable("No Depth Pro 2 model installed for \(variant.shortLabel)")
        }
        let mgr = try depthManager(for: variant)
        return try mgr.estimateDepthMetersTexture(
            from: cgImage,
            focalLength35mmEquiv: focalLength35mmEquiv,
            variant: model,
            resolutionTier: variant.resolutionTier,
            timing: timing,
            progressHandler: progressHandler
        )
    }

    // MARK: - Linear Display P3 Texture Upload & Visualization

    /// Uploads a Spektrafilm `ImageBuffer` into a GPU `.rgba16Float` texture in Linear Display P3.
    func uploadToLinearP3Texture(
        buffer: ImageBuffer,
        sourceColorSpace: String,
        isCCTFEncoded: Bool
    ) throws -> MTLTexture {
        let (device, queue, pipelines) = try acquireBridgeState()
        let width = buffer.width
        let height = buffer.height
        let channels = buffer.channels
        guard width > 0, height > 0, channels >= 3, !buffer.isEmpty else {
            throw LensEmulationError.allocationFailed("empty image buffer")
        }

        let srcByteCount = buffer.data.count * MemoryLayout<Float>.stride
        guard let srcBuf = buffer.data.withUnsafeBytes({ rawPtr in
            device.makeBuffer(bytes: rawPtr.baseAddress!, length: srcByteCount, options: .storageModeShared)
        }) else {
            throw LensEmulationError.allocationFailed("source RGB buffer \(srcByteCount) bytes")
        }

        let texDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float,
            width: width,
            height: height,
            mipmapped: false
        )
        texDesc.usage = [.shaderRead, .shaderWrite]
        texDesc.storageMode = .private
        guard let dstTex = device.makeTexture(descriptor: texDesc) else {
            throw LensEmulationError.allocationFailed("Linear P3 texture \(width)x\(height)")
        }
        dstTex.label = "LensBridge.SourceLinearP3"

        let mat: Mat3x3 = (sourceColorSpace == "Display P3")
            ? .identity
            : ColorSpace.rgbToRGBMatrix(from: sourceColorSpace, to: "Display P3")
        var uniforms = BridgeConvertUniforms(
            width: UInt32(width),
            height: UInt32(height),
            channels: UInt32(channels),
            decodeSRGB: isCCTFEncoded ? 1 : 0,
            row0: SIMD4<Float>(Float(mat.r0.x), Float(mat.r0.y), Float(mat.r0.z), 0),
            row1: SIMD4<Float>(Float(mat.r1.x), Float(mat.r1.y), Float(mat.r1.z), 0),
            row2: SIMD4<Float>(Float(mat.r2.x), Float(mat.r2.y), Float(mat.r2.z), 0)
        )

        guard let cb = queue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder() else {
            throw LensEmulationError.commandBufferFailed("Failed to create upload command buffer.")
        }
        enc.setComputePipelineState(pipelines.upload)
        enc.setBuffer(srcBuf, offset: 0, index: 0)
        enc.setBytes(&uniforms, length: MemoryLayout<BridgeConvertUniforms>.stride, index: 1)
        enc.setTexture(dstTex, index: 0)
        dispatch2D(encoder: enc, width: width, height: height)
        enc.endEncoding()

        cb.commit()
        cb.waitUntilCompleted()
        try checkCommandBufferStatus(cb)
        return dstTex
    }

    /// Renders a Lens Studio interactive preview directly from an already-uploaded Linear Display P3 texture.
    func renderInteractivePreview(
        sourceLinearP3Texture: MTLTexture,
        depthMetersTexture: MTLTexture,
        settings: LensEmulationSettings,
        exif: OpticalEXIFMetadata,
        quality: BokehQuality
    ) throws -> LensPreviewFrame {
        guard let lensID = settings.selectedLensID else {
            let t0 = CFAbsoluteTimeGetCurrent()
            let uiImage = try makeDisplayUIImage(fromLinearP3Texture: sourceLinearP3Texture)
            return LensPreviewFrame(
                image: uiImage,
                resolvedFocusMeters: 0,
                elapsedSeconds: CFAbsoluteTimeGetCurrent() - t0
            )
        }

        let t0 = CFAbsoluteTimeGetCurrent()
        let pack = try lensPack(id: lensID)
        let (device, queue, renderer, pipelines) = try acquireFullGPUState()
        let width = sourceLinearP3Texture.width
        let height = sourceLinearP3Texture.height

        let rgbaBytes = width * height * 4
        previewRenderLock.lock()
        defer { previewRenderLock.unlock() }

        let outTex: MTLTexture
        let rgbaBuf: MTLBuffer
        lock.lock()
        if let existingTex = _previewOutTex,
           existingTex.width == width,
           existingTex.height == height {
            outTex = existingTex
        } else {
            let outDesc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rgba16Float,
                width: width,
                height: height,
                mipmapped: false
            )
            outDesc.usage = [.shaderRead, .shaderWrite]
            outDesc.storageMode = .private
            guard let createdTex = device.makeTexture(descriptor: outDesc) else {
                lock.unlock()
                throw LensEmulationError.allocationFailed("preview output texture \(width)x\(height)")
            }
            _previewOutTex = createdTex
            outTex = createdTex
        }

        if let existingBuf = _previewRGBABuf, existingBuf.length >= rgbaBytes {
            rgbaBuf = existingBuf
        } else {
            guard let createdBuf = device.makeBuffer(length: rgbaBytes, options: .storageModeShared) else {
                lock.unlock()
                throw LensEmulationError.allocationFailed("preview RGBA8 buffer \(rgbaBytes) bytes")
            }
            _previewRGBABuf = createdBuf
            rgbaBuf = createdBuf
        }
        lock.unlock()

        guard let cb = queue.makeCommandBuffer() else {
            throw LensEmulationError.commandBufferFailed("Failed to create bokeh preview command buffer.")
        }

        let bokehParams = settings.makeBokehParameters(exif: exif, quality: quality)
        let encodeResult = try renderer.encode(
            commandBuffer: cb,
            sourceLinearTexture: sourceLinearP3Texture,
            depthMetersTexture: depthMetersTexture,
            lensPack: pack,
            parameters: bokehParams,
            destinationTexture: outTex
        )

        var uniforms = BridgeConvertUniforms(
            width: UInt32(width),
            height: UInt32(height),
            channels: 3,
            decodeSRGB: 0,
            row0: SIMD4<Float>(1, 0, 0, 0),
            row1: SIMD4<Float>(0, 1, 0, 0),
            row2: SIMD4<Float>(0, 0, 1, 0)
        )
        guard let enc = cb.makeComputeCommandEncoder() else {
            throw LensEmulationError.commandBufferFailed("Failed to create display encoder.")
        }
        enc.setComputePipelineState(pipelines.display)
        enc.setTexture(outTex, index: 0)
        enc.setBytes(&uniforms, length: MemoryLayout<BridgeConvertUniforms>.stride, index: 0)
        enc.setBuffer(rgbaBuf, offset: 0, index: 1)
        dispatch2D(encoder: enc, width: width, height: height)
        enc.endEncoding()

        cb.commit()
        cb.waitUntilCompleted()
        try checkCommandBufferStatus(cb)

        let data = Data(bytes: rgbaBuf.contents(), count: rgbaBytes)
        let uiImage = try Self.makeDisplayP3UIImage(fromRGBA8Data: data, width: width, height: height)
        return LensPreviewFrame(
            image: uiImage,
            resolvedFocusMeters: encodeResult.resolvedFocusMeters,
            resolvedFocusMetersList: encodeResult.resolvedFocusMetersList,
            elapsedSeconds: CFAbsoluteTimeGetCurrent() - t0
        )
    }

    struct LensTextureResult: @unchecked Sendable {
        let texture: MTLTexture
        let resolvedFocusMeters: Float
        var resolvedFocusMetersList: [Float] = []
        let elapsedSeconds: Double
        /// 16-bit grayscale PNG of the refined depth the bokeh used (only when requested).
        var depthMapPNG: Data? = nil
    }

    /// Shared GPU bokeh execution core for both `ImageBuffer` and GPU-direct `MTLTexture` callers.
    private func renderBokehTexture(
        sourceTexture: MTLTexture,
        depthMetersTexture: MTLTexture,
        pack: LensPack,
        settings: LensEmulationSettings,
        exif: OpticalEXIFMetadata,
        quality: BokehQuality,
        device: MTLDevice,
        queue: MTLCommandQueue,
        renderer: OpticalBokehRenderer,
        stageHandler: (@Sendable (BokehRenderStage) -> Void)?,
        captureDepthMap: Bool = false,
        inpaintHiddenBackground: Bool = false
    ) throws -> (texture: MTLTexture, resolvedFocusMeters: Float, resolvedFocusMetersList: [Float], depthMapPNG: Data?) {
        try autoreleasepool {
            let width = sourceTexture.width
            let height = sourceTexture.height
            let texDesc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rgba16Float,
                width: width,
                height: height,
                mipmapped: false
            )
            texDesc.usage = [.shaderRead, .shaderWrite]
            texDesc.storageMode = .private
            guard let dstTex = device.makeTexture(descriptor: texDesc) else {
                throw LensEmulationError.allocationFailed("Linear P3 destination texture \(width)x\(height)")
            }
            guard let cb = queue.makeCommandBuffer() else {
                throw LensEmulationError.commandBufferFailed("Failed to create bokeh command buffer.")
            }
            let bokehParams = settings.makeBokehParameters(exif: exif, quality: inpaintHiddenBackground ? .layered : quality)
            // Optional copy of the refined (signed CoC mm, depth m) map the lens simulation actually used.
            var depthCapture: MTLTexture?
            if captureDepthMap {
                let depthDesc = MTLTextureDescriptor.texture2DDescriptor(
                    pixelFormat: .rg16Float,
                    width: width,
                    height: height,
                    mipmapped: false
                )
                depthDesc.usage = [.shaderRead]
                depthDesc.storageMode = .shared
                guard let tex = device.makeTexture(descriptor: depthDesc) else {
                    throw LensEmulationError.allocationFailed("depth map texture \(width)x\(height)")
                }
                depthCapture = tex
            }
            let inpainter: (any CleanBackgroundInpainting)?
            if inpaintHiddenBackground {
                guard let url = DepthModelStore.installedInpaintModelURL else {
                    throw LensEmulationError.inpaintModelRequired
                }
                inpainter = LaMaInpainter(lazyModelURL: url, computeUnits: [.cpuAndGPU], releaseAfterInpaint: true)
            } else {
                inpainter = nil
            }
            let fill = CleanBackgroundFill(
                directionalInpainting: false, inpainter: inpainter, failOnInpaintingError: inpaintHiddenBackground
            )
            let encodeResult = try renderer.encode(
                commandBuffer: cb,
                sourceLinearTexture: sourceTexture,
                depthMetersTexture: depthMetersTexture,
                lensPack: pack,
                parameters: bokehParams,
                destinationTexture: dstTex,
                stageHandler: stageHandler,
                // Long exports (Layered) are committed in pieces so no command buffer trips the
                // GPU watchdog (kIOGPUCommandBufferCallbackErrorHang); the rendered pixels are identical.
                allowsCommandBufferSplitting: true,
                cleanBackgroundFill: fill,
                // Per encode as well: a preview encode on the shared renderer must not drop the export's depth map.
                refinedDepthOutput: depthCapture
            )
            let finalCB = encodeResult.commandBuffer
            finalCB.commit()
            finalCB.waitUntilCompleted()
            for committed in encodeResult.committedCommandBuffers {
                try checkCommandBufferStatus(committed)
            }
            try checkCommandBufferStatus(finalCB)
            if inpaintHiddenBackground, encodeResult.edgeBandMaskedPixels == nil {
                throw BokehError.pipelineCreationFailed("edgeBandV1: 必須の背景補完経路を確認できませんでした。")
            }
            if let maskedPixels = encodeResult.edgeBandMaskedPixels {
                let sha = try Self.edgeBandSettingsSHA(settings)
                let stages = encodeResult.edgeBandKernelNames.joined(separator: ",")
                Logger(subsystem: "com.spektrafilm.app", category: "EdgeBandExport")
                    .notice("method=edgeBandV1 kernels=\(stages, privacy: .public) settingsSHA256=\(sha, privacy: .public) maskPixels=\(maskedPixels) grid=\(width)x\(height)")
            }
            if width * height > 12_000_000 {
                renderer.releaseCachedResources()
            }
            let depthPNG = try depthCapture.map { try Self.encodeDepthMapPNG(fromCoCDepth: $0) }
            return (dstTex, encodeResult.resolvedFocusMeters, encodeResult.resolvedFocusMetersList, depthPNG)
        }
    }

    static func edgeBandSettingsSHA(_ settings: LensEmulationSettings) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        return SHA256.hash(data: try encoder.encode(settings)).map { String(format: "%02x", $0) }.joined()
    }

    /// Zero-copy GPU-direct bokeh pass accepting and returning a Linear Display P3 `.rgba16Float` `MTLTexture`.
    func applyBokehToTexture(
        sourceTexture: MTLTexture,
        depthMetersTexture: MTLTexture,
        settings: LensEmulationSettings,
        exif: OpticalEXIFMetadata,
        quality: BokehQuality,
        stageHandler: (@Sendable (BokehRenderStage) -> Void)? = nil,
        captureDepthMap: Bool = false,
        inpaintHiddenBackground: Bool = false
    ) throws -> LensTextureResult {
        guard let lensID = settings.selectedLensID else {
            return LensTextureResult(texture: sourceTexture, resolvedFocusMeters: 0, elapsedSeconds: 0)
        }
        let t0 = CFAbsoluteTimeGetCurrent()
        let pack = try lensPack(id: lensID)
        let (device, queue, renderer, _) = try acquireFullGPUState()
        let res = try renderBokehTexture(
            sourceTexture: sourceTexture,
            depthMetersTexture: depthMetersTexture,
            pack: pack,
            settings: settings,
            exif: exif,
            quality: quality,
            device: device,
            queue: queue,
            renderer: renderer,
            stageHandler: stageHandler,
            captureDepthMap: captureDepthMap,
            inpaintHiddenBackground: inpaintHiddenBackground
        )
        return LensTextureResult(
            texture: res.texture,
            resolvedFocusMeters: res.resolvedFocusMeters,
            resolvedFocusMetersList: res.resolvedFocusMetersList,
            elapsedSeconds: CFAbsoluteTimeGetCurrent() - t0,
            depthMapPNG: res.depthMapPNG
        )
    }

    /// Runs physical lens bokeh on an `ImageBuffer` and returns a **Linear Display P3** `ImageBuffer`
    /// ready to pass directly into `SpektrafilmCore` (`inputColorSpace = "Display P3"`, `inputCCTFDecoding = false`).
    func applyBokehToBuffer(
        sourceBuffer: ImageBuffer,
        sourceColorSpace: String,
        isCCTFEncoded: Bool,
        depthMetersTexture: MTLTexture,
        settings: LensEmulationSettings,
        exif: OpticalEXIFMetadata,
        quality: BokehQuality,
        stageHandler: (@Sendable (BokehRenderStage) -> Void)? = nil,
        captureDepthMap: Bool = false,
        inpaintHiddenBackground: Bool = false
    ) throws -> LensBufferResult {
        guard let lensID = settings.selectedLensID else {
            return LensBufferResult(buffer: sourceBuffer, resolvedFocusMeters: 0, elapsedSeconds: 0)
        }

        let t0 = CFAbsoluteTimeGetCurrent()
        let pack = try lensPack(id: lensID)
        let (device, queue, renderer, pipelines) = try acquireFullGPUState()
        let width = sourceBuffer.width
        let height = sourceBuffer.height
        let channels = sourceBuffer.channels
        guard width > 0, height > 0, channels >= 3, !sourceBuffer.isEmpty else {
            throw LensEmulationError.allocationFailed("empty source buffer")
        }

        let texDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float,
            width: width,
            height: height,
            mipmapped: false
        )
        texDesc.usage = [.shaderRead, .shaderWrite]
        texDesc.storageMode = .private
        var srcTex: MTLTexture? = device.makeTexture(descriptor: texDesc)
        guard srcTex != nil else {
            throw LensEmulationError.allocationFailed("Linear P3 source texture \(width)x\(height)")
        }

        let mat: Mat3x3 = (sourceColorSpace == "Display P3")
            ? .identity
            : ColorSpace.rgbToRGBMatrix(from: sourceColorSpace, to: "Display P3")
        var uniforms = BridgeConvertUniforms(
            width: UInt32(width),
            height: UInt32(height),
            channels: UInt32(channels),
            decodeSRGB: isCCTFEncoded ? 1 : 0,
            row0: SIMD4<Float>(Float(mat.r0.x), Float(mat.r0.y), Float(mat.r0.z), 0),
            row1: SIMD4<Float>(Float(mat.r1.x), Float(mat.r1.y), Float(mat.r1.z), 0),
            row2: SIMD4<Float>(Float(mat.r2.x), Float(mat.r2.y), Float(mat.r2.z), 0)
        )

        // Stage A: Upload & convert source buffer -> Linear Display P3 texture, then drop the 585MB srcBuf before allocating bokeh intermediates.
        let srcByteCount = sourceBuffer.data.count * MemoryLayout<Float>.stride
        try autoreleasepool {
            guard let uploadTarget = srcTex else {
                throw LensEmulationError.allocationFailed("Linear P3 source texture \(width)x\(height)")
            }
            guard let srcBuf = sourceBuffer.data.withUnsafeBytes({ rawPtr in
                device.makeBuffer(bytes: rawPtr.baseAddress!, length: srcByteCount, options: .storageModeShared)
            }) else {
                throw LensEmulationError.allocationFailed("upload buffer \(srcByteCount) bytes")
            }
            guard let cb = queue.makeCommandBuffer(),
                  let upEnc = cb.makeComputeCommandEncoder() else {
                throw LensEmulationError.commandBufferFailed("Failed to create upload command buffer.")
            }
            upEnc.setComputePipelineState(pipelines.upload)
            upEnc.setBuffer(srcBuf, offset: 0, index: 0)
            upEnc.setBytes(&uniforms, length: MemoryLayout<BridgeConvertUniforms>.stride, index: 1)
            upEnc.setTexture(uploadTarget, index: 0)
            dispatch2D(encoder: upEnc, width: width, height: height)
            upEnc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            try checkCommandBufferStatus(cb)
        }

        // Stage B: Physical optical bokeh simulation in Linear Display P3 HDR, then release srcTex & heavy intermediate pools.
        guard let uploadTarget = srcTex else {
            throw LensEmulationError.allocationFailed("Linear P3 source texture \(width)x\(height)")
        }
        var dstTex: MTLTexture?
        let resolvedFocusMeters: Float
        let resolvedFocusMetersList: [Float]
        let depthMapPNG: Data?
        do {
            let renderOut = try renderBokehTexture(
                sourceTexture: uploadTarget,
                depthMetersTexture: depthMetersTexture,
                pack: pack,
                settings: settings,
                exif: exif,
                quality: quality,
                device: device,
                queue: queue,
                renderer: renderer,
                stageHandler: stageHandler,
                captureDepthMap: captureDepthMap,
                inpaintHiddenBackground: inpaintHiddenBackground
            )
            dstTex = renderOut.texture
            resolvedFocusMeters = renderOut.resolvedFocusMeters
            resolvedFocusMetersList = renderOut.resolvedFocusMetersList
            depthMapPNG = renderOut.depthMapPNG
        }
        // Release 384 MB (48MP) source texture immediately before readback allocation.
        srcTex = nil

        // Stage C: Read back directly as Linear Display P3 Float32 RGB after releasing intermediate GPU memory.
        let dstFloatCount = width * height * 3
        let dstByteCount = dstFloatCount * MemoryLayout<Float>.stride
        let outData: [Float] = try autoreleasepool {
            guard let dstBuf = device.makeBuffer(length: dstByteCount, options: .storageModeShared) else {
                throw LensEmulationError.allocationFailed("readback buffer \(dstByteCount) bytes")
            }
            do {
                guard let bokehTarget = dstTex else {
                    throw LensEmulationError.allocationFailed("Linear P3 destination texture \(width)x\(height)")
                }
                guard let cb = queue.makeCommandBuffer(),
                      let downEnc = cb.makeComputeCommandEncoder() else {
                    throw LensEmulationError.commandBufferFailed("Failed to create download command buffer.")
                }
                downEnc.setComputePipelineState(pipelines.download)
                downEnc.setTexture(bokehTarget, index: 0)
                downEnc.setBytes(&uniforms, length: MemoryLayout<BridgeConvertUniforms>.stride, index: 0)
                downEnc.setBuffer(dstBuf, offset: 0, index: 1)
                dispatch2D(encoder: downEnc, width: width, height: height)
                downEnc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                try checkCommandBufferStatus(cb)
            }
            // Free 384 MB (48MP) destination texture BEFORE allocating 585 MB CPU Float32 output array.
            dstTex = nil

            let srcPtr = dstBuf.contents().bindMemory(to: Float.self, capacity: dstFloatCount)
            return [Float](unsafeUninitializedCapacity: dstFloatCount) { dstPtr, initializedCount in
                dstPtr.baseAddress!.update(from: srcPtr, count: dstFloatCount)
                initializedCount = dstFloatCount
            }
        }

        return LensBufferResult(
            buffer: ImageBuffer(width: width, height: height, channels: 3, data: outData),
            resolvedFocusMeters: resolvedFocusMeters,
            resolvedFocusMetersList: resolvedFocusMetersList,
            elapsedSeconds: CFAbsoluteTimeGetCurrent() - t0,
            depthMapPNG: depthMapPNG
        )
    }

    /// Generates a turbo-colored inverse-depth `UIImage` for the Depth Map overlay in Lens Studio.
    func makeDepthOverlayImage(from depthTexture: MTLTexture) throws -> UIImage {
        let (device, queue, pipelines) = try acquireBridgeState()
        let w = depthTexture.width
        let h = depthTexture.height
        guard w > 0, h > 0 else {
            throw LensEmulationError.allocationFailed("empty depth texture")
        }

        // Compute robust inverse-depth range (2nd..98th percentile via sparse subsampling)
        var depthVals = [Float](repeating: 1.0, count: w * h)
        depthTexture.getBytes(
            &depthVals,
            bytesPerRow: w * MemoryLayout<Float>.stride,
            from: MTLRegionMake2D(0, 0, w, h),
            mipmapLevel: 0
        )
        let step = max(1, (w * h) / 4096)
        var invSamples: [Float] = []
        invSamples.reserveCapacity(4096)
        var idx = 0
        while idx < depthVals.count {
            let d = depthVals[idx]
            if d.isFinite && d > 0.02 {
                invSamples.append(1.0 / d)
            }
            idx += step
        }
        invSamples.sort()
        let minInv: Float
        let maxInv: Float
        if invSamples.count >= 10 {
            minInv = invSamples[Int(Double(invSamples.count - 1) * 0.02)]
            maxInv = max(invSamples[Int(Double(invSamples.count - 1) * 0.98)], minInv + 0.05)
        } else {
            minInv = 0.05
            maxInv = 4.0
        }

        let rgbaBytes = w * h * 4
        guard let rgbaBuf = device.makeBuffer(length: rgbaBytes, options: .storageModeShared) else {
            throw LensEmulationError.allocationFailed("depth overlay buffer")
        }

        var uniforms = DepthVizUniforms(
            width: UInt32(w),
            height: UInt32(h),
            minInvDepth: minInv,
            maxInvDepth: maxInv
        )

        guard let cb = queue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder() else {
            throw LensEmulationError.commandBufferFailed("Failed to create depth overlay command buffer.")
        }
        enc.setComputePipelineState(pipelines.depthViz)
        enc.setTexture(depthTexture, index: 0)
        enc.setBytes(&uniforms, length: MemoryLayout<DepthVizUniforms>.stride, index: 0)
        enc.setBuffer(rgbaBuf, offset: 0, index: 1)
        dispatch2D(encoder: enc, width: w, height: h)
        enc.endEncoding()

        cb.commit()
        cb.waitUntilCompleted()
        try checkCommandBufferStatus(cb)

        let data = Data(bytes: rgbaBuf.contents(), count: rgbaBytes)
        return try Self.makeDisplayP3UIImage(fromRGBA8Data: data, width: w, height: h)
    }

    func makeDisplayUIImage(fromLinearP3Texture texture: MTLTexture) throws -> UIImage {
        let (device, queue, pipelines) = try acquireBridgeState()
        let width = texture.width
        let height = texture.height
        let rgbaBytes = width * height * 4
        guard let rgbaBuf = device.makeBuffer(length: rgbaBytes, options: .storageModeShared) else {
            throw LensEmulationError.allocationFailed("display RGBA8 buffer")
        }
        var uniforms = BridgeConvertUniforms(
            width: UInt32(width),
            height: UInt32(height),
            channels: 3,
            decodeSRGB: 0,
            row0: SIMD4<Float>(1, 0, 0, 0),
            row1: SIMD4<Float>(0, 1, 0, 0),
            row2: SIMD4<Float>(0, 0, 1, 0)
        )
        guard let cb = queue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder() else {
            throw LensEmulationError.commandBufferFailed("Failed to create display command buffer.")
        }
        enc.setComputePipelineState(pipelines.display)
        enc.setTexture(texture, index: 0)
        enc.setBytes(&uniforms, length: MemoryLayout<BridgeConvertUniforms>.stride, index: 0)
        enc.setBuffer(rgbaBuf, offset: 0, index: 1)
        dispatch2D(encoder: enc, width: width, height: height)
        enc.endEncoding()

        cb.commit()
        cb.waitUntilCompleted()
        try checkCommandBufferStatus(cb)

        let data = Data(bytes: rgbaBuf.contents(), count: rgbaBytes)
        return try Self.makeDisplayP3UIImage(fromRGBA8Data: data, width: width, height: height)
    }

    // MARK: - Helpers

    private func acquireBridgeState() throws -> (
        MTLDevice,
        MTLCommandQueue,
        (upload: MTLComputePipelineState, download: MTLComputePipelineState, display: MTLComputePipelineState, depthViz: MTLComputePipelineState)
    ) {
        lock.lock()
        defer { lock.unlock() }
        let (dev, queue, _) = try ensureGPUCoreLocked()
        let pipes = try ensureBridgePipelinesLocked(device: dev)
        return (dev, queue, pipes)
    }

    private func acquireFullGPUState() throws -> (
        MTLDevice,
        MTLCommandQueue,
        OpticalBokehRenderer,
        (upload: MTLComputePipelineState, download: MTLComputePipelineState, display: MTLComputePipelineState, depthViz: MTLComputePipelineState)
    ) {
        lock.lock()
        defer { lock.unlock() }
        let (dev, queue, ren) = try ensureGPUCoreLocked()
        let pipes = try ensureBridgePipelinesLocked(device: dev)
        return (dev, queue, ren, pipes)
    }

    private func dispatch2D(encoder: MTLComputeCommandEncoder, width: Int, height: Int) {
        let tg = MTLSize(width: 16, height: 16, depth: 1)
        let grid = MTLSize(width: width, height: height, depth: 1)
        encoder.dispatchThreads(grid, threadsPerThreadgroup: tg)
    }

    private func checkCommandBufferStatus(_ cb: MTLCommandBuffer) throws {
        if cb.status == .error, let err = cb.error {
            let ns = err as NSError
            if ns.domain == MTLCommandBufferErrorDomain && ns.code == MTLCommandBufferError.Code.notPermitted.rawValue {
                throw MetalEngineError.backgroundExecutionNotPermitted
            }
            throw LensEmulationError.commandBufferFailed(err.localizedDescription)
        }
    }

    private static func makeDisplayP3UIImage(fromRGBA8Data data: Data, width: Int, height: Int) throws -> UIImage {
        let cs = CGColorSpace(name: CGColorSpace.displayP3) ?? CGColorSpace(name: CGColorSpace.sRGB)!
        guard let provider = CGDataProvider(data: data as CFData) else {
            throw LensEmulationError.allocationFailed("CGDataProvider")
        }
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue)
            .union(.byteOrder32Big)
        guard let cgImage = CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: width * 4,
            space: cs,
            bitmapInfo: bitmapInfo,
            provider: provider,
            decode: nil,
            shouldInterpolate: true,
            intent: .defaultIntent
        ) else {
            throw LensEmulationError.allocationFailed("CGImage")
        }
        return UIImage(cgImage: cgImage)
    }
}

import Dispatch
import Foundation
@preconcurrency import Metal

/// Holds the currently open `MTLComputeCommandEncoder` so any early `throw` ends it once
/// instead of tripping Metal's unended-encoder abort on dealloc.
internal final class ComputeEncoderSlot {
    private(set) var current: MTLComputeCommandEncoder?
    init(_ encoder: MTLComputeCommandEncoder) { self.current = encoder }
    func end() {
        current?.endEncoding()
        current = nil
    }
    func replace(with encoder: MTLComputeCommandEncoder) {
        current = encoder
    }
    deinit {
        current?.endEncoding()
    }
}

/// High-performance, thread-safe Metal compute renderer for `.lenspack` v1/v2 physical optical simulation.
///
/// Designed to drop directly into a Linear Display P3 (`rgba16Float`, pre-tone-map) RAW developer pipeline.
/// Uses an automatic per-command-buffer resource pool so concurrent preview and export encodes never race.
public final class OpticalBokehRenderer: @unchecked Sendable {
    public let device: MTLDevice

    internal let resolveFocusPipeline: MTLComputePipelineState
    internal let bakePSFMetadataPipeline: MTLComputePipelineState
    internal let bakePSFAtlasPipeline: MTLComputePipelineState
    internal let coarseDepthPipeline: MTLComputePipelineState
    internal let refinedDepthCoCPipeline: MTLComputePipelineState
    internal let buildRawDepthTileMinPipeline: MTLComputePipelineState
    internal let dilateRawDepthTileMinHPipeline: MTLComputePipelineState
    internal let dilateRawDepthTileMinVPipeline: MTLComputePipelineState
    internal let ultraRefinedDepthCoCPipeline: MTLComputePipelineState
    internal let initCleanBgPipeline: MTLComputePipelineState
    internal let featherCleanBgValidityPipeline: MTLComputePipelineState
    internal let syncFeatheredCleanBgRGBPipeline: MTLComputePipelineState
    internal let pullCleanBgPipeline: MTLComputePipelineState
    internal let fillTopCleanBgPipeline: MTLComputePipelineState
    internal let pushCleanBgPipeline: MTLComputePipelineState
    internal let initBgStructureTensorPipeline: MTLComputePipelineState
    internal let pullBgTensorPipeline: MTLComputePipelineState
    internal let fillTopBgTensorPipeline: MTLComputePipelineState
    internal let pushBgTensorPipeline: MTLComputePipelineState
    internal let inpaintDirectionalCleanBgPipeline: MTLComputePipelineState
    internal let buildBgMipBasePipeline: MTLComputePipelineState
    internal let tileReducePipeline: MTLComputePipelineState
    internal let tileDilateHPipeline: MTLComputePipelineState
    internal let tileDilateVPipeline: MTLComputePipelineState
    internal let renderBokehPipeline: MTLComputePipelineState
    internal let glareDownsamplePipeline: MTLComputePipelineState
    internal let glareBlurPipeline: MTLComputePipelineState
    internal let glareDistortionPipeline: MTLComputePipelineState
    internal let bgSeedReadPipeline: MTLComputePipelineState
    internal let bgSeedMaskPipeline: MTLComputePipelineState
    internal let bgSeedTransferPipeline: MTLComputePipelineState
    private let highlightPipelines: HighlightRedraw.Pipelines
    internal let layeredPass: LayeredBokehPass
    internal let unmixUltraForegroundPipeline: MTLComputePipelineState
    internal let edgeMattePipeline: MTLComputePipelineState
    internal let prepareInpaintPipeline: MTLComputePipelineState
    internal let compositeInpaintPipeline: MTLComputePipelineState
    internal let prepareFgFillInpaintPipeline: MTLComputePipelineState
    internal let compositeFgFillInpaintPipeline: MTLComputePipelineState
    internal let fgFillTopPipeline: MTLComputePipelineState
    internal let fgFillPushPipeline: MTLComputePipelineState
    internal let clearSpecularStatePipeline: MTLComputePipelineState
    internal let estimateSpecularThresholdPipeline: MTLComputePipelineState
    internal let prepareSpecularIndirectPipeline: MTLComputePipelineState
    internal let stripExtractedSpecularPipeline: MTLComputePipelineState
    internal let extractBgSpecularPipeline: MTLComputePipelineState
    internal let extractFgSpecularPipeline: MTLComputePipelineState
    internal let binSpecularToTilesPipeline: MTLComputePipelineState
    internal let countSpecularTilesPipeline: MTLComputePipelineState
    internal let scanSpecularTilesPipeline: MTLComputePipelineState

    // Thread-safe byte-budgeted pool of reusable FrameResources
    private let lock = NSLock()
    private var idleResources: [FrameResources] = []
    private var poolEpoch: UInt64 = 0
    private var _lastResolvedFocusMeters: Float = 1.0
    private static let maxPooledBytes = 512 * 1024 * 1024

    /// The resolved focus plane distance (in meters) from the most recently completed command buffer.
    public var lastResolvedFocusMeters: Float {
        lock.lock()
        defer { lock.unlock() }
        return _lastResolvedFocusMeters
    }

    /// Releases pooled intermediate GPU textures (e.g. after a full-resolution export).
    /// Increments `poolEpoch` so any still-in-flight completion handler will drop its resources
    /// rather than resurrecting them into the pool after this call.
    public func releaseCachedResources() {
        lock.lock()
        poolEpoch &+= 1
        idleResources.removeAll(keepingCapacity: false)
        lock.unlock()
        layeredPass.releaseCachedResources()
    }

    public init(device: MTLDevice) throws {
        self.device = device
        let library = try Self.loadMetalLibrary(device: device)

        // Compile all compute pipelines concurrently across CPU cores while preserving strict init validation.
        let names = [
            "resolveFocusDistance",
            "bakeActiveFramePSFMetadata",
            "bakeActiveFramePSFAtlas",
            "computeCoarseRefinedDepth",
            "computeRefinedDepthAndCoC",
            "buildRawDepthTileMin",
            "dilateRawDepthTileMinH",
            "dilateRawDepthTileMinV",
            "computeUltraRefinedDepthAndCoC",
            "initCleanBackgroundLayer",
            "featherCleanBgValidity",
            "syncFeatheredCleanBgRGB",
            "pullCleanBackgroundLevel",
            "pullCleanBackgroundLevelRegion",
            "fillTopCleanBackgroundLevel",
            "pushCleanBackgroundLevel",
            "initBgStructureTensor",
            "pullBgTensorLevel",
            "fillTopBgTensorLevel",
            "pushBgTensorLevel",
            "inpaintDirectionalCleanBackground",
            "buildBackgroundMipBase",
            "buildTileCoCExtents",
            "dilateTileCoCExtentsH",
            "dilateTileCoCExtentsV",
            "renderPhysicalOpticalBokeh",
            "downsampleGlareSource",
            "blurGlareSeparable",
            "applyGlareAndDistortion",
            "unmixUltraForeground",
            "computeEdgeMatte",
            "readBgSeed", "maskBgSeedBand", "transferBgSeedBand",
            "prepareInpaintInput",
            "compositeInpaintFill",
            "fgFillTop",
            "fgFillPush",
            "clearSpecularState",
            "estimateSpecularThreshold",
            "prepareSpecularIndirectDispatch",
            "stripExtractedSpecular",
            "extractBgSpecularHighlights",
            "extractFgSpecularHighlights",
            "binSpecularToTiles",
            "countSpecularTiles",
            "scanSpecularTiles",
            // Layered pass kernels
            "layeredBuildSource",
            "layeredTileReduce",
            "layeredTileOccupancy",
            "layeredPrepareTaps",
            "layeredKernelMass",
            "layeredClearForegroundAccum",
            "layeredScatter",
            "layeredComposite",
            "layeredResolve",
            "layeredSnapshotSpecCoC",
            "layeredSpecularScatter",
            "layeredFgFillInit",
            "layeredFgFillPushRegion",
            "prepareFgFillInpaintInput",
            "compositeFgFillInpaint",
        ] + HighlightRedraw.Kernel.allCases.map(\.rawValue)

        final class PipelineCollector: @unchecked Sendable {
            let lock = NSLock()
            var map: [String: MTLComputePipelineState] = [:]
            var firstError: Error?
        }
        let collector = PipelineCollector()
        DispatchQueue.concurrentPerform(iterations: names.count) { idx in
            let name = names[idx]
            guard let fn = library.makeFunction(name: name) else {
                collector.lock.lock()
                if collector.firstError == nil {
                    collector.firstError = BokehError.pipelineCreationFailed("Missing compute kernel '\(name)'")
                }
                collector.lock.unlock()
                return
            }
            do {
                let pso = try device.makeComputePipelineState(function: fn)
                collector.lock.lock()
                collector.map[name] = pso
                collector.lock.unlock()
            } catch {
                collector.lock.lock()
                if collector.firstError == nil {
                    collector.firstError = BokehError.pipelineCreationFailed("\(name): \(error.localizedDescription)")
                }
                collector.lock.unlock()
            }
        }
        if let err = collector.firstError {
            throw err
        }
        let map = collector.map
        func req(_ name: String) throws -> MTLComputePipelineState {
            guard let p = map[name] else {
                throw BokehError.pipelineCreationFailed("Missing compute kernel '\(name)'")
            }
            return p
        }

        self.resolveFocusPipeline = try req("resolveFocusDistance")
        self.bakePSFMetadataPipeline = try req("bakeActiveFramePSFMetadata")
        self.bakePSFAtlasPipeline = try req("bakeActiveFramePSFAtlas")
        self.coarseDepthPipeline = try req("computeCoarseRefinedDepth")
        self.refinedDepthCoCPipeline = try req("computeRefinedDepthAndCoC")
        self.buildRawDepthTileMinPipeline = try req("buildRawDepthTileMin")
        self.dilateRawDepthTileMinHPipeline = try req("dilateRawDepthTileMinH")
        self.dilateRawDepthTileMinVPipeline = try req("dilateRawDepthTileMinV")
        self.ultraRefinedDepthCoCPipeline = try req("computeUltraRefinedDepthAndCoC")
        self.initCleanBgPipeline = try req("initCleanBackgroundLayer")
        self.featherCleanBgValidityPipeline = try req("featherCleanBgValidity")
        self.syncFeatheredCleanBgRGBPipeline = try req("syncFeatheredCleanBgRGB")
        self.pullCleanBgPipeline = try req("pullCleanBackgroundLevel")
        self.fillTopCleanBgPipeline = try req("fillTopCleanBackgroundLevel")
        self.pushCleanBgPipeline = try req("pushCleanBackgroundLevel")
        self.initBgStructureTensorPipeline = try req("initBgStructureTensor")
        self.pullBgTensorPipeline = try req("pullBgTensorLevel")
        self.fillTopBgTensorPipeline = try req("fillTopBgTensorLevel")
        self.pushBgTensorPipeline = try req("pushBgTensorLevel")
        self.inpaintDirectionalCleanBgPipeline = try req("inpaintDirectionalCleanBackground")
        self.buildBgMipBasePipeline = try req("buildBackgroundMipBase")
        self.tileReducePipeline = try req("buildTileCoCExtents")
        self.tileDilateHPipeline = try req("dilateTileCoCExtentsH")
        self.tileDilateVPipeline = try req("dilateTileCoCExtentsV")
        self.renderBokehPipeline = try req("renderPhysicalOpticalBokeh")
        self.glareDownsamplePipeline = try req("downsampleGlareSource")
        self.glareBlurPipeline = try req("blurGlareSeparable")
        self.glareDistortionPipeline = try req("applyGlareAndDistortion")
        highlightPipelines = try HighlightRedraw.Pipelines(make: req)
        self.layeredPass = try LayeredBokehPass(device: device, makePipeline: req)
        self.unmixUltraForegroundPipeline = try req("unmixUltraForeground")
        self.edgeMattePipeline = try req("computeEdgeMatte")
        self.bgSeedReadPipeline = try req("readBgSeed")
        self.bgSeedMaskPipeline = try req("maskBgSeedBand")
        self.bgSeedTransferPipeline = try req("transferBgSeedBand")
        self.prepareInpaintPipeline = try req("prepareInpaintInput")
        self.compositeInpaintPipeline = try req("compositeInpaintFill")
        self.prepareFgFillInpaintPipeline = try req("prepareFgFillInpaintInput")
        self.compositeFgFillInpaintPipeline = try req("compositeFgFillInpaint")
        self.fgFillTopPipeline = try req("fgFillTop")
        self.fgFillPushPipeline = try req("fgFillPush")
        self.clearSpecularStatePipeline = try req("clearSpecularState")
        self.estimateSpecularThresholdPipeline = try req("estimateSpecularThreshold")
        self.prepareSpecularIndirectPipeline = try req("prepareSpecularIndirectDispatch")
        self.stripExtractedSpecularPipeline = try req("stripExtractedSpecular")
        self.extractBgSpecularPipeline = try req("extractBgSpecularHighlights")
        self.extractFgSpecularPipeline = try req("extractFgSpecularHighlights")
        self.binSpecularToTilesPipeline = try req("binSpecularToTiles")
        self.countSpecularTilesPipeline = try req("countSpecularTiles")
        self.scanSpecularTilesPipeline = try req("scanSpecularTiles")
    }

    internal func threadgroupSize2D(
        for pipeline: MTLComputePipelineState,
        preferredWidth: Int = 16,
        preferredHeight: Int = 16
    ) -> MTLSize {
        let maxThreads = max(pipeline.maxTotalThreadsPerThreadgroup, 1)
        let tew = max(pipeline.threadExecutionWidth, 1)
        var w = min(preferredWidth, tew)
        if w < 1 { w = 1 }
        var h = min(preferredHeight, max(maxThreads / w, 1))
        if h < 1 { h = 1 }
        while w * h > maxThreads && w > 1 { w /= 2 }
        return MTLSize(width: max(w, 1), height: max(h, 1), depth: 1)
    }

    private static func loadMetalLibrary(device: MTLDevice) throws -> MTLLibrary {
        if let lib = try? device.makeDefaultLibrary(bundle: Bundle.appResources) {
            return lib
        }
        guard let metalURL = Bundle.appResources.url(
            forResource: "OpticalBokeh",
            withExtension: "metal",
            subdirectory: "Shaders"
        ) ?? Bundle.appResources.url(forResource: "OpticalBokeh", withExtension: "metal") else {
            throw BokehError.shaderLibraryCompilationFailed("OpticalBokeh.metal not found in module bundle")
        }
        let source = try String(contentsOf: metalURL, encoding: .utf8)
        let options = MTLCompileOptions()
        options.mathMode = .fast
        do {
            return try device.makeLibrary(source: source, options: options)
        } catch {
            throw BokehError.shaderLibraryCompilationFailed(error.localizedDescription)
        }
    }

    private func acquireResources(for key: FrameResources.Key) throws -> (FrameResources, UInt64) {
        lock.lock()
        let epoch = poolEpoch
        if let idx = idleResources.firstIndex(where: { $0.key == key }) {
            let res = idleResources.remove(at: idx)
            lock.unlock()
            return (res, epoch)
        }
        lock.unlock()
        return (try FrameResources(device: device, key: key), epoch)
    }

    private func releaseResources(_ res: FrameResources, focusBuffer: MTLBuffer, encodeEpoch: UInt64) {
        let resolvedFocus = focusBuffer.contents().assumingMemoryBound(to: Float.self).pointee
        lock.lock()
        if resolvedFocus.isFinite && resolvedFocus > 0.01 {
            _lastResolvedFocusMeters = resolvedFocus
        }
        if poolEpoch == encodeEpoch {
            let pixelCount = res.key.width * res.key.height
            let maxCount = (pixelCount > 4_000_000) ? 1 : 3
            // Keep within byte budget, evicting oldest entries first if needed.
            if res.estimatedBytes <= Self.maxPooledBytes {
                idleResources.append(res)
                while idleResources.count > maxCount ||
                      (idleResources.reduce(0) { $0 + $1.estimatedBytes } > Self.maxPooledBytes && idleResources.count > 1) {
                    idleResources.removeFirst()
                }
            }
        }
        lock.unlock()
    }

    /// Internal diagnostic hook for visual benchmark tests to inspect the refined `(cocMM, depthM)` map.
    private var _debugCoCDepthCopyTarget: MTLTexture?
    private var _debugForceLayeredTileGrid: (Int, Int)?
    private var _debugStageProfiler: GPUStageProfiler?
    /// Per-stage GPU timing for benchmarks: forces command-buffer splits at every labelled section.
    internal var debugStageProfiler: GPUStageProfiler? {
        get { lock.withLock { _debugStageProfiler } }
        set { lock.withLock { _debugStageProfiler = newValue } }
    }
    internal var debugForceLayeredTileGrid: (Int, Int)? {
        get { lock.lock(); defer { lock.unlock() }; return _debugForceLayeredTileGrid }
        set { lock.lock(); defer { lock.unlock() }; _debugForceLayeredTileGrid = newValue }
    }
    internal var debugCoCDepthCopyTarget: MTLTexture? {
        get { lock.withLock { _debugCoCDepthCopyTarget } }
        set { lock.withLock { _debugCoCDepthCopyTarget = newValue } }
    }
    /// Shader `depthRefineFlags` for a public refinement mode (see `kDepthRefine*` in the shader).
    static func depthRefineFlags(for mode: DepthRefinementMode) -> UInt32 {
        switch mode {
        case .off: return 1
        case .standard: return 0
        // JBU + weighted median (coarse 8, fine 16). Edge snapping (4) stays available for diagnosis only:
        // on top of the median it removed 0.2 % more halo pixels for +7-10 ms at 12MP.
        case .enhanced: return 2 | 8 | 16
        }
    }

    /// Internal diagnostic hook: raw `depthRefineFlags` bits overriding `BokehParameters.depthRefinement`
    /// (evaluation of the individual stages, e.g. `2` = texel-centred JBU only).
    private var _debugDepthRefineFlagsOverride: UInt32?
    internal var debugDepthRefineFlagsOverride: UInt32? {
        get { lock.withLock { _debugDepthRefineFlagsOverride } }
        set { lock.withLock { _debugDepthRefineFlagsOverride = newValue } }
    }

    /// Optional `.rg16Float` texture of the source size that receives the refined `(signed CoC mm, depth m)`
    /// map of every subsequent encode (e.g. to display the depth the lens simulation actually used).
    /// Set it to `nil` to stop the copy. When encodes may run concurrently on one renderer, pass the target to
    /// `encode(..., refinedDepthOutput:)` instead.
    public var refinedDepthOutputTarget: MTLTexture? {
        get { debugCoCDepthCopyTarget }
        set { debugCoCDepthCopyTarget = newValue }
    }

    /// Internal diagnostic hook: receives the coarse RGB-guided depth (`computeCoarseRefinedDepth`, metres, `.r32Float`).
    /// Only written when the coarse stage runs (bilateral stride >= 2).
    private var _debugCoarseDepthCopyTarget: MTLTexture?
    internal var debugCoarseDepthCopyTarget: MTLTexture? {
        get { lock.withLock { _debugCoarseDepthCopyTarget } }
        set { lock.withLock { _debugCoarseDepthCopyTarget = newValue } }
    }

    /// Internal diagnostic hook: receives the Layered clean background (`cleanBgRGB[0]`, the inpainted
    /// background behind foreground objects, `.rgba16Float` of the source size).
    /// EXPERIMENT: skip the structure-tensor directional inpainting of the clean background (keeps the
    /// isotropic Pull-Push fill), to measure its share of the dark specks seen through defocused edges.
    private var _cleanBackgroundInpainter: CleanBackgroundInpainting?
    /// Optional inpainter (e.g. `LaMaInpainter`) that refills the Layered clean background hidden behind
    /// foreground objects instead of the built-in directional inpainting. Used only by `.layered` encodes with
    /// `allowsCommandBufferSplitting: true`: the encode waits for the GPU once and runs the inpainter on the
    /// calling thread. Errors are not fatal (the built-in fill is kept; see `lastInpaintingError`).
    public var cleanBackgroundInpainter: CleanBackgroundInpainting? {
        get { lock.withLock { _cleanBackgroundInpainter } }
        set { lock.withLock { _cleanBackgroundInpainter = newValue } }
    }
    private var _lastInpaintingError: Error?
    /// The error of the last external inpainting attempt (`nil` after a successful one).
    public var lastInpaintingError: Error? {
        get { lock.withLock { _lastInpaintingError } }
        set { lock.withLock { _lastInpaintingError = newValue } }
    }


    private var _debugDisableEdgeMatte = false
    /// Internal diagnostic hook: skip Layered edge matting (`computeEdgeMatte`), i.e. assign every pixel wholly to its own bin.
    internal var debugDisableEdgeMatte: Bool { get { lock.withLock { _debugDisableEdgeMatte } } set { lock.withLock { _debugDisableEdgeMatte = newValue } } }
    private var _cleanBackgroundDirectionalInpainting = true
    /// When `true` (default), refines the Layered clean background behind foreground objects with
    /// structure-tensor directional inpainting after isotropic pull-push. Set to `false` to keep
    /// pull-push only (or pair pull-push with an external `cleanBackgroundInpainter` such as LaMa).
    public var cleanBackgroundDirectionalInpainting: Bool {
        get { lock.withLock { _cleanBackgroundDirectionalInpainting } }
        set { lock.withLock { _cleanBackgroundDirectionalInpainting = newValue } }
    }


    /// Internal diagnostic hook: receives the Layered clean background's `(CoC, depth, 1, valid)` map
    /// (`valid` < 1 marks pixels filled behind foreground), `.rgba16Float` of the source size.
    private var _debugCleanBgCDCopyTarget: MTLTexture?
    internal var debugCleanBgCDCopyTarget: MTLTexture? {
        get { lock.withLock { _debugCleanBgCDCopyTarget } }
        set { lock.withLock { _debugCleanBgCDCopyTarget = newValue } }
    }
    /// Internal diagnostic hook: replaces the Layered clean background RGB (level 0) with this texture after
    /// inpainting (to evaluate an external inpainter such as LaMa), `.rgba16Float` of the source size.
    private var _debugCleanBgOverride: MTLTexture?
    internal var debugCleanBgOverride: MTLTexture? {
        get { lock.withLock { _debugCleanBgOverride } }
        set { lock.withLock { _debugCleanBgOverride = newValue } }
    }

    private var _debugCleanBgCopyTarget: MTLTexture?
    internal var debugCleanBgCopyTarget: MTLTexture? {
        get { lock.withLock { _debugCleanBgCopyTarget } }
        set { lock.withLock { _debugCleanBgCopyTarget = newValue } }
    }

    /// Encodes the complete physical lens & bokeh pipeline into an existing `MTLCommandBuffer`.
    @discardableResult
    public func encode(
        commandBuffer initialCommandBuffer: MTLCommandBuffer,
        sourceLinearTexture: MTLTexture,
        depthMetersTexture: MTLTexture,
        lensPack: LensPack,
        parameters: BokehParameters,
        destinationTexture: MTLTexture,
        stageHandler: (@Sendable (BokehRenderStage) -> Void)? = nil,
        allowsCommandBufferSplitting: Bool = false,
        cleanBackgroundFill: CleanBackgroundFill? = nil,
        refinedDepthOutput: MTLTexture? = nil
    ) throws -> BokehEncodeResult {
        // Per-encode depth-map copy target (`.rg16Float`, source size); wins over the shared
        // `refinedDepthOutputTarget`, which a concurrent encode (e.g. a preview) may change at any time.
        let refinedDepthCopyTarget = refinedDepthOutput ?? debugCoCDepthCopyTarget
        // Snapshot once: the shared properties may be changed by another thread mid-encode.
        let fill = cleanBackgroundFill ?? CleanBackgroundFill(
            directionalInpainting: cleanBackgroundDirectionalInpainting,
            inpainter: cleanBackgroundInpainter
        )
        var commandBuffer = initialCommandBuffer
        let profiler = debugStageProfiler
        let allowsCommandBufferSplitting = allowsCommandBufferSplitting || profiler != nil
        let width = sourceLinearTexture.width
        let height = sourceLinearTexture.height
        guard width > 0, height > 0 else {
            throw BokehError.invalidInputTexture("Source texture has zero size")
        }
        guard destinationTexture.width == width, destinationTexture.height == height else {
            throw BokehError.invalidInputTexture(
                "Destination size (\(destinationTexture.width)x\(destinationTexture.height)) " +
                "must match source size (\(width)x\(height))"
            )
        }
        guard sourceLinearTexture !== destinationTexture else {
            throw BokehError.invalidInputTexture("Destination texture must not alias source texture")
        }

        let isLayered = (parameters.quality == .layered)
        let resMode: FrameResources.Mode = isLayered ? .layered : .standard

        let maxSide = max(width, height)
        let glareLongEdge = min(maxSide, isLayered ? 512 : 256)
        let glareScale = Float(glareLongEdge) / Float(maxSide)
        let glareW = max(Int((Float(width) * glareScale).rounded()), 16)
        let glareH = max(Int((Float(height) * glareScale).rounded()), 16)
        let numSlices = lensPack.numDefocus * lensPack.numField

        let resKey = FrameResources.Key(
            width: width,
            height: height,
            glareW: glareW,
            glareH: glareH,
            numSlices: numSlices,
            kernelSize: lensPack.kernelSize,
            mode: resMode
        )
        let (work, encodeEpoch) = try acquireResources(for: resKey)

        guard let focusMetersBuffer = device.makeBuffer(
            length: 8 * MemoryLayout<Float>.stride,
            options: .storageModeShared
        ) else {
            throw BokehError.textureAllocationFailed("OpticalBokeh.FocusMetersBuffer")
        }
        let focusPtr = focusMetersBuffer.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<8 { focusPtr[i] = 1.0 }
        let clampedMultiPoints = Array(parameters.multiFocusPoints.prefix(4))
        let multiPointCount = clampedMultiPoints.isEmpty ? 1 : clampedMultiPoints.count
        let encodeResult = BokehEncodeResult(
            focusMetersBuffer: focusMetersBuffer,
            focusPointCount: multiPointCount,
            commandBuffer: commandBuffer
        )

        defer {
            if isLayered && allowsCommandBufferSplitting {
                fill.inpainter?.releaseModel()
            }
            encodeResult.commandBuffer = commandBuffer
            profiler?.record(commandBuffer)
            commandBuffer.addCompletedHandler { [weak self] _ in
                self?.releaseResources(work, focusBuffer: focusMetersBuffer, encodeEpoch: encodeEpoch)
            }
        }

        func splitCommandBuffer() throws {
            guard let next = commandBuffer.commandQueue.makeCommandBuffer() else {
                throw BokehError.pipelineCreationFailed("Failed to create continuation MTLCommandBuffer")
            }
            next.label = initialCommandBuffer.label.map { "\($0) (cont.)" } ?? "OpticalBokehKit (cont.)"
            profiler?.record(commandBuffer)
            commandBuffer.commit()
            encodeResult.committedCommandBuffers.append(commandBuffer)
            commandBuffer = next
        }

        let effectiveF = max(parameters.fNumber, lensPack.maxFNumber)
        let (f0, f1, fBlend) = lensPack.fNumberLookup(for: effectiveF)
        let activeAtlas = try lensPack.activeAtlas(fIndex0: f0, fIndex1: fBlend > 1e-4 ? f1 : f0)
        let diagPx = hypot(Float(width), Float(height))
        let pxPerMM = diagPx / (2.0 * lensPack.imageCircleRadiusMM)

        let trueMaxPSFExtentMM = lensPack.maxPSFExtentMM(
            forMaxCoC: parameters.maxCoCRadiusMM,
            fIndex0: f0,
            fIndex1: f1,
            fBlend: fBlend
        )
        let maxSearchRadiusPx = max(trueMaxPSFExtentMM * pxPerMM * 1.08, 16.0)
        let maxTileDim = max(work.tileW, work.tileH, 2)
        let tileDilationRadius = UInt32(
            min(max(Int(ceil(maxSearchRadiusPx / 16.0)) + 2, 2), maxTileDim)
        )
        let depthMaxSide = max(depthMetersTexture.width, depthMetersTexture.height, 1)
        let bilateralStridePx = UInt32(
            min(max(Int((Float(maxSide) / Float(depthMaxSide)).rounded()), 1), 12)
        )

        let exportResScale: Float
        if parameters.quality == .export && maxSide > 2560 {
            exportResScale = min(max(Float(maxSide) / 2560.0, 1.0), 2.0)
        } else if isLayered && maxSide > 2560 {
            exportResScale = min(max(Float(maxSide) / 2560.0, 1.0), 1.5)
        } else {
            exportResScale = 1.0
        }
        let bgSampleCount = UInt32((Float(parameters.quality.sampleCount) * exportResScale).rounded())
        let fgSampleCount = UInt32((Float(parameters.quality.foregroundSampleCount) * exportResScale).rounded())

        let defocusArr = lensPack.manifest.atlas.defocusCoCRadiusMM
        let inFocusIdx = UInt32(
            defocusArr.enumerated().min(by: { abs($0.element) < abs($1.element) })?.offset ?? (defocusArr.count / 2)
        )

        let distLUT = lensPack.opticalCharacter.distortionLUTRadialScale
        let minLUT = distLUT.min() ?? 1.0
        let effMinScale = 1.0 + (minLUT - 1.0) * min(max(parameters.distortionStrength, 0.0), 1.0)
        let distortionEdgeZoom: Float = (effMinScale < 1.0) ? (1.0 / max(effMinScale, 0.85)) : 1.0

        let focusMode: UInt32
        let focusUV: SIMD2<Float>
        let focusDist: Float
        let activeFocusIdx: Int
        var focusUVs: [SIMD2<Float>] = Array(repeating: SIMD2<Float>(0.5, 0.5), count: 4)
        var focusDistanceScale = SIMD4<Float>(repeating: 1.0)
        var focusBlurScale = SIMD4<Float>(repeating: 1.0)

        if !clampedMultiPoints.isEmpty {
            focusMode = 1
            focusDist = 1.0
            activeFocusIdx = min(max(parameters.activeFocusIndex, 0), clampedMultiPoints.count - 1)
            for (idx, mp) in clampedMultiPoints.enumerated() {
                let u = mp.uv.x.isFinite ? Float(min(max(mp.uv.x, 0.0), 1.0)) : 0.5
                let v = mp.uv.y.isFinite ? Float(min(max(mp.uv.y, 0.0), 1.0)) : 0.5
                focusUVs[idx] = SIMD2<Float>(u, v)
                let shift = mp.distanceShift.isFinite ? min(max(mp.distanceShift, -1.0), 1.0) : 0.0
                focusDistanceScale[idx] = pow(2.0, shift * 0.5)
                let blur = mp.blurScale.isFinite ? min(max(mp.blurScale, 0.25), 2.0) : 1.0
                focusBlurScale[idx] = blur
            }
            focusUV = focusUVs[activeFocusIdx]
        } else {
            activeFocusIdx = 0
            switch parameters.focus {
            case .distanceMeters(let m):
                focusMode = 0
                focusUV = SIMD2<Float>(0.5, 0.5)
                focusDist = max(m, 0.05)
            case .normalizedPoint(let pt):
                focusMode = 1
                let u = pt.x.isFinite ? Float(min(max(pt.x, 0.0), 1.0)) : 0.5
                let v = pt.y.isFinite ? Float(min(max(pt.y, 0.0), 1.0)) : 0.5
                focusUV = SIMD2<Float>(u, v)
                focusUVs[0] = focusUV
                focusDist = 1.0
            }
        }

        let tint = lensPack.transmissionRGBP3
        var uniforms = BokehUniforms(
            imageSize: SIMD2<UInt32>(UInt32(width), UInt32(height)),
            tileGridSize: SIMD2<UInt32>(UInt32(work.tileW), UInt32(work.tileH)),
            glareSize: SIMD2<UInt32>(UInt32(glareW), UInt32(glareH)),
            focusMode: focusMode,
            focusUV: focusUV,
            focusDistanceMeters: focusDist,
            focalLengthMM: lensPack.focalLengthMM,
            fNumber: effectiveF,
            sourceFocalLengthMM: parameters.sourceFocalLength35mmEquiv,
            sourceFNumber: parameters.sourceFNumber,
            sourceSensorCropFactor: parameters.sourceSensorCropFactor,
            imageCircleRadiusMM: lensPack.imageCircleRadiusMM,
            pxPerMM: pxPerMM,
            inFocusDeadzoneMM: parameters.inFocusDeadzoneMM,
            maxCoCRadiusMM: parameters.maxCoCRadiusMM,
            depthEdgeSigma: parameters.depthEdgeSigma,
            inFocusAberrationStrength: parameters.inFocusAberrationStrength,
            vignettingStrength: parameters.vignettingStrength,
            veilingGlareStrength: parameters.veilingGlareStrength,
            veilingGlareFactor: lensPack.opticalCharacter.veilingGlareFactor,
            colorTransmissionStrength: parameters.colorTransmissionStrength,
            distortionStrength: parameters.distortionStrength,
            distortionEdgeZoom: distortionEdgeZoom,
            transmissionRGBP3: SIMD4<Float>(tint.x, tint.y, tint.z, 1.0),
            fBlend: fBlend,
            fIndex0: activeAtlas.fIndex0,
            fIndex1: activeAtlas.fIndex1,
            subtractSourceLensBlur: parameters.subtractSourceLensBlur ? 1 : 0,
            numFocus: UInt32(lensPack.numFocus),
            numF: UInt32(activeAtlas.numF),
            numDefocus: UInt32(lensPack.numDefocus),
            numField: UInt32(lensPack.numField),
            bgSampleCount: bgSampleCount,
            fgSampleCount: fgSampleCount,
            inFocusSampleCount: parameters.quality.inFocusSampleCount,
            inFocusDefocusIndex: inFocusIdx,
            distortionLUTCount: UInt32(distLUT.count),
            tileDilationRadius: tileDilationRadius,
            bilateralStridePx: bilateralStridePx,
            isUltraMode: isLayered ? 1 : 0,
            highlightBoostStrength: parameters.highlightBoostStrength,
            highlightBoostThreshold: parameters.highlightBoostThreshold,
            maxSearchRadiusPx: maxSearchRadiusPx,
            bgMipMaxLevel: Float(max(work.bgMipTex.mipmapLevelCount - 1, 0))
        )
        uniforms.depthRefineFlags = debugDepthRefineFlagsOverride ?? Self.depthRefineFlags(for: parameters.depthRefinement)
        uniforms.focusPointCount = UInt32(multiPointCount)
        uniforms.focusCombineMode = UInt32(parameters.focusCombineMode.rawValue)
        uniforms.activeFocusIndex = UInt32(activeFocusIdx)
        uniforms.focusUV0 = focusUVs[0]
        uniforms.focusUV1 = focusUVs[1]
        uniforms.focusUV2 = focusUVs[2]
        uniforms.focusUV3 = focusUVs[3]
        uniforms.focusDistanceScale = focusDistanceScale
        uniforms.focusBlurScale = focusBlurScale

        let progressEvent: MTLSharedEvent? = (stageHandler != nil) ? device.makeSharedEvent() : nil
        var progressValue: UInt64 = 0
        func markStageOn(_ cb: MTLCommandBuffer, _ stage: @escaping @Sendable () -> BokehRenderStage?) {
            guard let progressEvent, let stageHandler else { return }
            progressValue += 1
            progressEvent.notify(Self.progressListener, atValue: progressValue) { _, _ in
                if let s = stage() { stageHandler(s) }
            }
            cb.encodeSignalEvent(progressEvent, value: progressValue)
        }
        func markStage(_ stage: @escaping @Sendable () -> BokehRenderStage?) {
            markStageOn(commandBuffer, stage)
        }
        stageHandler?(.refiningDepth)
        profiler?.label = isLayered ? "focus+psfBake" : "depthRefine"

        guard let initialEnc = commandBuffer.makeComputeCommandEncoder() else {
            throw BokehError.pipelineCreationFailed("Failed to create MTLComputeCommandEncoder")
        }
        let encSlot = ComputeEncoderSlot(initialEnc)
        let enc = initialEnc
        enc.label = "OpticalBokehKit.Render"

        // Pass 1A: Resolve focus distance (1 thread)
        enc.setComputePipelineState(resolveFocusPipeline)
        enc.setTexture(depthMetersTexture, index: 0)
        enc.setBytes(&uniforms, length: MemoryLayout<BokehUniforms>.stride, index: 0)
        enc.setBuffer(focusMetersBuffer, offset: 0, index: 1)
        enc.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))

        // Pass 1B: Pre-bake active frame PSF metadata + 13x8 2D PSF atlas
        enc.setComputePipelineState(bakePSFMetadataPipeline)
        enc.setBytes(&uniforms, length: MemoryLayout<BokehUniforms>.stride, index: 0)
        enc.setBuffer(activeAtlas.halfExtentBuffer, offset: 0, index: 1)
        enc.setBuffer(activeAtlas.relativeFluxBuffer, offset: 0, index: 2)
        enc.setBuffer(lensPack.focusDistancesBuffer, offset: 0, index: 3)
        enc.setBuffer(focusMetersBuffer, offset: 0, index: 4)
        enc.setBuffer(work.activeHalfExtents, offset: 0, index: 5)
        enc.setBuffer(work.activeRelFlux, offset: 0, index: 6)
        enc.dispatchThreads(
            MTLSize(width: numSlices, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(numSlices, 64), height: 1, depth: 1)
        )

        enc.setComputePipelineState(bakePSFAtlasPipeline)
        enc.setTexture(activeAtlas.texture, index: 0)
        enc.setTexture(work.activePSFAtlas, index: 1)
        enc.setBytes(&uniforms, length: MemoryLayout<BokehUniforms>.stride, index: 0)
        enc.setBuffer(lensPack.focusDistancesBuffer, offset: 0, index: 1)
        enc.setBuffer(focusMetersBuffer, offset: 0, index: 2)
        enc.dispatchThreads(
            MTLSize(width: lensPack.kernelSize, height: lensPack.kernelSize, depth: numSlices),
            threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1)
        )

        let tg16 = MTLSize(width: 16, height: 16, depth: 1)
        let tgTile = MTLSize(width: 8, height: 8, depth: 1)
        var bgSeedBand: BgSeedBand?
        let redraw = try (isLayered ? parameters.highlightSource : nil).map {
            try HighlightRedraw(device: device, pipelines: highlightPipelines, source: sourceLinearTexture, optics: $0)
        }
        let seedUniforms = uniforms
        if isLayered {
            try encodeUltraDepthAndCleanBg(
                encSlot: encSlot,
                currentCommandBuffer: { commandBuffer },
                work: work,
                uniforms: &uniforms,
                lensPack: lensPack,
                sourceLinearTexture: sourceLinearTexture,
                depthMetersTexture: depthMetersTexture,
                focusMetersBuffer: focusMetersBuffer,
                directionalInpainting: fill.directionalInpainting,
                markStage: markStage,
                hasStageHandler: (stageHandler != nil),
                seedBand: parameters.subtractSourceLensBlur && fill.inpainter != nil
                    && fill.failOnInpaintingError && allowsCommandBufferSplitting ? { slot in
                        try self.prepareBgSeedBand(
                            encSlot: slot, work: work, focusBuffer: focusMetersBuffer,
                            uniforms: seedUniforms, commandBuffer: { commandBuffer },
                            split: splitCommandBuffer, committed: { encodeResult.committedCommandBuffers.last },
                            band: &bgSeedBand, timings: &encodeResult.bgSeedCommandBufferTimings
                        )
                    } : nil,
                section: profiler.map { profiler in
                    { label in
                        try splitCommandBuffer()
                        profiler.label = label
                        guard let e = commandBuffer.makeComputeCommandEncoder() else {
                            throw BokehError.pipelineCreationFailed("Failed to create MTLComputeCommandEncoder")
                        }
                        return e
                    }
                }
            )
            encSlot.end()
        } else {
            enc.setComputePipelineState(coarseDepthPipeline)
            enc.setTexture(sourceLinearTexture, index: 0)
            enc.setTexture(depthMetersTexture, index: 1)
            enc.setTexture(work.coarseDepth, index: 2)
            enc.setBytes(&uniforms, length: MemoryLayout<BokehUniforms>.stride, index: 0)
            enc.dispatchThreads(MTLSize(width: width, height: height, depth: 1), threadsPerThreadgroup: tg16)

            enc.setComputePipelineState(refinedDepthCoCPipeline)
            enc.setTexture(sourceLinearTexture, index: 0)
            enc.setTexture(work.coarseDepth, index: 1)
            enc.setTexture(work.cocDepth, index: 2)
            enc.setBytes(&uniforms, length: MemoryLayout<BokehUniforms>.stride, index: 0)
            enc.setBuffer(focusMetersBuffer, offset: 0, index: 1)
            // Full 16x16 threadgroups: the kernel's 20x20 threadgroup tile load assumes 256 threads.
            enc.dispatchThreadgroups(
                MTLSize(width: (width + 15) / 16, height: (height + 15) / 16, depth: 1),
                threadsPerThreadgroup: tg16
            )

            enc.setComputePipelineState(buildBgMipBasePipeline)
            enc.setTexture(sourceLinearTexture, index: 0)
            enc.setTexture(work.cocDepth, index: 1)
            enc.setTexture(work.bgMipTex, index: 2)
            enc.setTexture(work.fgMipTex, index: 3)
            enc.setBytes(&uniforms, length: MemoryLayout<BokehUniforms>.stride, index: 0)
            enc.dispatchThreads(
                MTLSize(width: work.bgMipTex.width, height: work.bgMipTex.height, depth: 1),
                threadsPerThreadgroup: tg16
            )
            encSlot.end()
            markStage { .renderingBackground(fraction: 0) }
        }

        // Hardware box-filter mipmap chains + blit back directionally inpainted Clean Background in Layered
        let needsMipGen = (!isLayered && work.bgMipTex.mipmapLevelCount > 1)
        let needsAtlasMips = (isLayered && work.activePSFAtlas.mipmapLevelCount > 1)
        let hasCleanBg = isLayered && work.ultraAccum != nil && work.cleanBgRGB.count >= 2
        let needsCleanBgBlit = hasCleanBg && fill.directionalInpainting
        let debugTarget = refinedDepthCopyTarget
        let debugCoarseTarget = (uniforms.bilateralStridePx >= 2 || (uniforms.depthRefineFlags & 1) != 0 || !isLayered)
            ? debugCoarseDepthCopyTarget : nil
        let debugCleanBg = hasCleanBg ? debugCleanBgCopyTarget : nil
        let debugCleanBgCD = hasCleanBg ? debugCleanBgCDCopyTarget : nil
        let debugCleanBgOv = hasCleanBg ? debugCleanBgOverride : nil
        let needsCleanBgDebug = debugCleanBg != nil || debugCleanBgCD != nil || debugCleanBgOv != nil
        if needsMipGen || needsAtlasMips || needsCleanBgBlit || needsCleanBgDebug || debugTarget != nil || debugCoarseTarget != nil {
            guard let blit = commandBuffer.makeBlitCommandEncoder() else {
                throw BokehError.pipelineCreationFailed("Failed to create MTLBlitCommandEncoder")
            }
            blit.label = "OpticalBokehKit.GenerateMipmaps"
            let fullSize = MTLSize(width: width, height: height, depth: 1)
            let zero = MTLOrigin(x: 0, y: 0, z: 0)
            if needsCleanBgBlit, let cdRefined = work.ultraAccum {
                blit.copy(from: work.bokehTemp, sourceSlice: 0, sourceLevel: 0, sourceOrigin: zero, sourceSize: fullSize,
                          to: work.cleanBgRGB[0], destinationSlice: 0, destinationLevel: 0, destinationOrigin: zero)
                blit.copy(from: cdRefined, sourceSlice: 0, sourceLevel: 0, sourceOrigin: zero, sourceSize: fullSize,
                          to: work.cleanBgCD[0], destinationSlice: 0, destinationLevel: 0, destinationOrigin: zero)
            }
            if hasCleanBg {
                if let debugCleanBg, debugCleanBg.width == width, debugCleanBg.height == height {
                    blit.copy(from: work.cleanBgRGB[0], sourceSlice: 0, sourceLevel: 0, sourceOrigin: zero, sourceSize: fullSize,
                              to: debugCleanBg, destinationSlice: 0, destinationLevel: 0, destinationOrigin: zero)
                }
                if let debugCleanBgCD, debugCleanBgCD.width == width, debugCleanBgCD.height == height,
                   debugCleanBgCD.pixelFormat == work.cleanBgCD[0].pixelFormat {
                    blit.copy(from: work.cleanBgCD[0], sourceSlice: 0, sourceLevel: 0, sourceOrigin: zero, sourceSize: fullSize,
                              to: debugCleanBgCD, destinationSlice: 0, destinationLevel: 0, destinationOrigin: zero)
                }
                if let debugCleanBgOv, debugCleanBgOv.width == width, debugCleanBgOv.height == height,
                   debugCleanBgOv.pixelFormat == work.cleanBgRGB[0].pixelFormat {
                    blit.copy(from: debugCleanBgOv, sourceSlice: 0, sourceLevel: 0, sourceOrigin: zero, sourceSize: fullSize,
                              to: work.cleanBgRGB[0], destinationSlice: 0, destinationLevel: 0, destinationOrigin: zero)
                }
            }
            if needsMipGen {
                blit.generateMipmaps(for: work.bgMipTex)
                blit.generateMipmaps(for: work.fgMipTex)
            }
            if needsAtlasMips {
                blit.generateMipmaps(for: work.activePSFAtlas)
            }
            if let debugTarget,
               debugTarget.width == width, debugTarget.height == height {
                blit.copy(
                    from: work.cocDepth,
                    sourceSlice: 0,
                    sourceLevel: 0,
                    sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                    sourceSize: MTLSize(width: width, height: height, depth: 1),
                    to: debugTarget,
                    destinationSlice: 0,
                    destinationLevel: 0,
                    destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
                )
            }
            if let debugCoarseTarget,
               debugCoarseTarget.width == width, debugCoarseTarget.height == height,
               debugCoarseTarget.pixelFormat == work.coarseDepth.pixelFormat {
                blit.copy(
                    from: work.coarseDepth, sourceSlice: 0, sourceLevel: 0,
                    sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                    sourceSize: MTLSize(width: width, height: height, depth: 1),
                    to: debugCoarseTarget, destinationSlice: 0, destinationLevel: 0,
                    destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
                )
            }
            blit.endEncoding()
        }

        // External inpainting of the clean background's holes (e.g. LaMa): GPU prepares a reduced sRGB input,
        // the CPU runs the model between two command buffers, and the result is composited into the holes.
        if isLayered, hasCleanBg, allowsCommandBufferSplitting, let inpainter = fill.inpainter {
            if fill.failOnInpaintingError {
                encodeResult.edgeBandMaskedPixels = bgSeedBand?.count ?? 0
                encodeResult.edgeBandKernelNames = bgSeedBand == nil
                    ? ["prepareInpaintInput", "compositeInpaintFill"]
                    : ["readBgSeed", "maskBgSeedBand", "prepareInpaintInput", "compositeInpaintFill", "transferBgSeedBand"]
            }
            try encodeExternalInpainting(
                inpainter: inpainter, failOnInpaintingError: fill.failOnInpaintingError, work: work, sourceLinearTexture: sourceLinearTexture,
                uniforms: uniforms, width: width, height: height, stageHandler: stageHandler,
                pureLaMa: bgSeedBand != nil,
                commandBuffer: { commandBuffer },
                splitAndWait: {
                    try splitCommandBuffer()
                    let committed = encodeResult.committedCommandBuffers.last
                    committed?.waitUntilCompleted()
                    return committed?.status == .completed
                }
            )
        }

        if let profiler {
            try splitCommandBuffer()
            profiler.label = isLayered ? "unmix+specularPrep" : "gather"
        }
        guard let initialEnc2 = commandBuffer.makeComputeCommandEncoder() else {
            throw BokehError.pipelineCreationFailed("Failed to create second MTLComputeCommandEncoder")
        }
        let enc2Slot = ComputeEncoderSlot(initialEnc2)
        var enc2 = initialEnc2
        func beginStage(_ stage: (@Sendable () -> BokehRenderStage?)?) throws {
            guard stageHandler != nil || allowsCommandBufferSplitting else { return }
            enc2Slot.end()
            if let stage { markStage(stage) }
            if allowsCommandBufferSplitting { try splitCommandBuffer() }
            guard let e = commandBuffer.makeComputeCommandEncoder() else {
                throw BokehError.pipelineCreationFailed("Failed to create MTLComputeCommandEncoder")
            }
            enc2Slot.replace(with: e)
            enc2 = e
        }

        let bandCount = (stageHandler != nil || allowsCommandBufferSplitting)
            ? max(1, min(24, (width * height + 999_999) / 1_000_000)) : 1
        let rowsPerBand = (((height + bandCount - 1) / bandCount) + 15) / 16 * 16
        let totalBands = (height + rowsPerBand - 1) / rowsPerBand

        func dispatchBands(
            rowOffsetIndex: Int,
            pipeline: MTLComputePipelineState,
            stage: @escaping @Sendable (Double) -> BokehRenderStage?,
            setup: (MTLComputeCommandEncoder) -> Void
        ) throws {
            let tg = threadgroupSize2D(for: pipeline)
            var row = 0
            var band = 0
            while row < height {
                if band > 0 {
                    let f = Double(band) / Double(totalBands)
                    try beginStage { stage(f) }
                }
                setup(enc2)
                var offset = UInt32(row)
                enc2.setBytes(&offset, length: MemoryLayout<UInt32>.stride, index: rowOffsetIndex)
                enc2.dispatchThreads(MTLSize(width: width, height: min(rowsPerBand, height - row), depth: 1),
                                     threadsPerThreadgroup: tg)
                row += rowsPerBand
                band += 1
            }
        }
        enc2.label = isLayered ? "OpticalBokehKit.Layered.Render" : "OpticalBokehKit.Standard.GatherAndComposite"

        if !isLayered {
            encodeTileExtentDilation(enc: enc2, work: work, uniforms: &uniforms, lensPack: lensPack,
                                     focusMetersBuffer: focusMetersBuffer)
        }

        let needsGlare = (lensPack.opticalCharacter.veilingGlareFactor * parameters.veilingGlareStrength) > 1e-5
        let needsPostPass = needsGlare || (parameters.distortionStrength > 1e-4)
        let gatherTarget = needsPostPass ? work.bokehTemp : destinationTexture

        if isLayered {
            let bins = LayeredBokehPass.makeBins(
                lensPack: lensPack, parameters: parameters, pxPerMM: pxPerMM,
                fIndex0: f0, fIndex1: f1, fBlend: fBlend,
                imageWidth: width, imageHeight: height
            )
            let fgSource = work.ultraAccum ?? work.bokehTemp
            // Edge matting of mixed pixels on the far side of steps towards a sharper surface.
            // Runs before `unmixUltraForeground` so `unmixUltraForeground` can safely record negative
            // outer foreground skirt CoC in unused (`<= 0`) `edgeMatteFar` pixels.
            guard let edgeMatte = work.edgeMatte, let edgeMatteFar = work.edgeMatteFar else {
                throw BokehError.textureAllocationFailed("OpticalBokeh.EdgeMatte")
            }
            var matteEnabled: UInt32 = debugDisableEdgeMatte ? 0 : 1
            enc2.setComputePipelineState(edgeMattePipeline)
            enc2.setTexture(sourceLinearTexture, index: 0)
            enc2.setTexture(work.cocDepth, index: 1)
            enc2.setTexture(edgeMatte, index: 2)
            enc2.setTexture(work.coarseDepth, index: 3)
            enc2.setTexture(edgeMatteFar, index: 4)
            enc2.setBytes(&uniforms, length: MemoryLayout<BokehUniforms>.stride, index: 0)
            enc2.setBytes(&matteEnabled, length: MemoryLayout<UInt32>.stride, index: 1)
            enc2.dispatchThreads(MTLSize(width: width, height: height, depth: 1), threadsPerThreadgroup: tg16)
            // Foreground Color Unmixing & Soft Optical Alpha Matting: separates mixed foreground/background
            // boundary colors (hair, foliage, fences) and recovers outer soft foreground skirts.
            enc2.setComputePipelineState(unmixUltraForegroundPipeline)
            enc2.setTexture(sourceLinearTexture, index: 0)
            enc2.setTexture(work.cocDepth, index: 1)
            enc2.setTexture(work.tileDilated, index: 2)
            enc2.setTexture(work.cleanBgRGB[0], index: 3)
            enc2.setTexture(fgSource, index: 4)
            enc2.setTexture(work.cleanBgCD[0], index: 5)
            enc2.setTexture(edgeMatteFar, index: 6)
            enc2.setBytes(&uniforms, length: MemoryLayout<BokehUniforms>.stride, index: 0)
            enc2.dispatchThreads(MTLSize(width: width, height: height, depth: 1), threadsPerThreadgroup: tg16)
            if let band = bgSeedBand {
                enc2.setComputePipelineState(bgSeedTransferPipeline)
                enc2.setTexture(sourceLinearTexture, index: 0)
                enc2.setTexture(fgSource, index: 1)
                enc2.setTexture(work.cocDepth, index: 2)
                enc2.setTexture(edgeMatteFar, index: 3)
                enc2.setTexture(edgeMatte, index: 4)
                enc2.setBuffer(band.entries, offset: 0, index: 0)
                enc2.dispatchThreads(MTLSize(width: width, height: height, depth: 1), threadsPerThreadgroup: tg16)
                // Release entries buffer reference before LayeredBokehPass; the command buffer retains it until completion.
                bgSeedBand = nil
            }
            var layeredSpecular: LayeredBokehPass.Specular?
            if let spec = work.specBuffers {
                let binCoC = spec.specBinCoC
                encodeClearSpecularState(enc: enc2, work: work, spec: spec)
                encodeEstimateSpecularThreshold(
                    enc: enc2,
                    sourceTex: sourceLinearTexture,
                    cocDepthTex: work.cocDepth,
                    spec: spec,
                    imageSize: uniforms.imageSize
                )
                encodeExtractBgSpecular(
                    enc: enc2, redrawScale: redraw?.sourceScale ?? 0,
                    cleanBgRGB: work.cleanBgRGB[0],
                    cleanBgCD: work.cleanBgCD[0],
                    uniforms: &uniforms,
                    lensPack: lensPack,
                    work: work,
                    spec: spec,
                    focusMetersBuffer: focusMetersBuffer,
                    width: width, height: height
                )
                encodeExtractFgSpecular(
                    enc: enc2,
                    fgSource: fgSource,
                    uniforms: &uniforms,
                    lensPack: lensPack,
                    work: work,
                    spec: spec,
                    focusMetersBuffer: focusMetersBuffer,
                    layeredCoC: 1,
                    width: width, height: height
                )
                encodePrepareSpecularIndirect(
                    enc: enc2,
                    spec: spec,
                    imageSize: uniforms.imageSize,
                    scatterTg: threadgroupSize2D(for: layeredPass.specularScatterPipeline)
                )

                var specTileGrid = SIMD2<UInt32>(UInt32(work.specTileW), UInt32(work.specTileH))
                encodeSpecularBinning(enc2, spec: spec, grid: &specTileGrid)

                layeredPass.encodeSnapshotSpecCoC(
                    enc: enc2, specCount: spec.specCount, specList: spec.specList,
                    binCoC: binCoC, specIndirect: spec.specIndirect
                )
                layeredSpecular = LayeredBokehPass.Specular(
                    count: spec.specCount, list: spec.specList, tileCount: spec.tileSpecCount,
                    tileIndices: spec.tileSpecIndices, tileGrid: specTileGrid,
                    binCoC: binCoC, specIndirect: spec.specIndirect
                )
            }
            if let redraw {
                enc2 = try redraw.solve(enc2, source: work.cleanBgRGB[0], depth: work.cleanBgCD[0],
                                        focus: focusMetersBuffer, uniforms: &uniforms,
                                        split: allowsCommandBufferSplitting ? {
                    try beginStage(nil)
                    return enc2
                } : nil)
            }
            var layeredUniforms = uniforms
            try layeredPass.encode(
                enc: enc2,
                currentCommandBuffer: { commandBuffer },
                bindUniforms: { e in
                    e.setBytes(&layeredUniforms, length: MemoryLayout<BokehUniforms>.stride, index: 0)
                },
                bins: bins,
                sourceLinearTexture: sourceLinearTexture,
                cocDepth: work.cocDepth,
                cleanBgRGB: work.cleanBgRGB[0],
                cleanBgCD: work.cleanBgCD[0],
                atlasWithMips: work.activePSFAtlas,
                defocusAxisBuffer: lensPack.defocusAxisBuffer,
                fieldAxisBuffer: lensPack.fieldAxisBuffer,
                activeHalfExtents: work.activeHalfExtents,
                activeRelFlux: work.activeRelFlux,
                destination: gatherTarget,
                reusableForegroundAccum: needsPostPass ? destinationTexture : work.bokehTemp,
                foregroundSource: fgSource,
                edgeMatte: edgeMatte,
                edgeMatteCoC: work.coarseDepth,
                edgeMatteFar: edgeMatteFar,
                fillPyramidRGB: work.cleanBgRGB,
                fillPyramidCD: work.cleanBgCD,
                specular: layeredSpecular,
                redraw: redraw,
                forceTileGrid: debugForceLayeredTileGrid,
                beginBin: { index, count in
                    try beginStage { .renderingDepthLayer(index: index, count: count) }
                    return enc2
                },
                betweenBands: allowsCommandBufferSplitting ? {
                    try beginStage(nil)
                    return enc2
                } : nil,
                section: profiler.map { profiler in
                    { label in
                        try beginStage(nil)
                        profiler.label = label
                        return enc2
                    }
                },
                inpaintMidForeground: (allowsCommandBufferSplitting ? fill.inpainter : nil).map { inpainter in
                    { _, fillRGB0, fillCD0, luPtr, luLen, probeOnly in
                        enc2Slot.end()
                        let ran = try self.encodeMidForegroundInpainting(
                            inpainter: inpainter,
                            failOnInpaintingError: fill.failOnInpaintingError,
                            work: work,
                            fillRGB0: fillRGB0,
                            fillCD0: fillCD0,
                            luPtr: luPtr,
                            luLen: luLen,
                            width: width,
                            height: height,
                            probeOnly: probeOnly,
                            commandBuffer: { commandBuffer },
                            splitAndWait: {
                                try splitCommandBuffer()
                                let committed = encodeResult.committedCommandBuffers.last
                                committed?.waitUntilCompleted()
                                return committed?.status == .completed
                            }
                        )
                        guard let nextEnc = commandBuffer.makeComputeCommandEncoder() else {
                            throw BokehError.pipelineCreationFailed("Failed to create MTLComputeCommandEncoder after mid-FG inpaint")
                        }
                        enc2Slot.replace(with: nextEnc)
                        enc2 = nextEnc
                        return (enc2, ran)
                    }
                }
            )
        } else {
            try dispatchBands(rowOffsetIndex: 5, pipeline: renderBokehPipeline,
                              stage: { .renderingBackground(fraction: $0) }) { e in
                e.setComputePipelineState(renderBokehPipeline)
                e.setTexture(sourceLinearTexture, index: 0)
                e.setTexture(work.cocDepth, index: 1)
                e.setTexture(work.tileDilated, index: 2)
                e.setTexture(work.activePSFAtlas, index: 3)
                e.setTexture(gatherTarget, index: 4)
                e.setTexture(work.bgMipTex, index: 5)
                e.setTexture(work.fgMipTex, index: 6)
                e.setBytes(&uniforms, length: MemoryLayout<BokehUniforms>.stride, index: 0)
                e.setBuffer(lensPack.defocusAxisBuffer, offset: 0, index: 1)
                e.setBuffer(lensPack.fieldAxisBuffer, offset: 0, index: 2)
                e.setBuffer(work.activeHalfExtents, offset: 0, index: 3)
                e.setBuffer(work.activeRelFlux, offset: 0, index: 4)
            }
        }

        // Pass 5 & 6: Canonical-Resolution Veiling Glare + Distortion LUT Composite
        if needsPostPass {
            try beginStage { .opticalEffects }
            profiler?.label = "glare+distortion"
            if needsGlare {
                enc2.setComputePipelineState(glareDownsamplePipeline)
                enc2.setTexture(work.bokehTemp, index: 0)
                enc2.setTexture(work.glareA, index: 1)
                enc2.setBytes(&uniforms, length: MemoryLayout<BokehUniforms>.stride, index: 0)
                enc2.dispatchThreads(MTLSize(width: glareW, height: glareH, depth: 1), threadsPerThreadgroup: tgTile)

                var horiz: UInt32 = 0
                enc2.setComputePipelineState(glareBlurPipeline)
                enc2.setTexture(work.glareA, index: 0)
                enc2.setTexture(work.glareB, index: 1)
                enc2.setBytes(&uniforms, length: MemoryLayout<BokehUniforms>.stride, index: 0)
                enc2.setBytes(&horiz, length: MemoryLayout<UInt32>.stride, index: 1)
                enc2.dispatchThreads(MTLSize(width: glareW, height: glareH, depth: 1), threadsPerThreadgroup: tgTile)

                var vert: UInt32 = 1
                enc2.setTexture(work.glareB, index: 0)
                enc2.setTexture(work.glareA, index: 1)
                enc2.setBytes(&vert, length: MemoryLayout<UInt32>.stride, index: 1)
                enc2.dispatchThreads(MTLSize(width: glareW, height: glareH, depth: 1), threadsPerThreadgroup: tgTile)
            }

            enc2.setComputePipelineState(glareDistortionPipeline)
            enc2.setTexture(work.bokehTemp, index: 0)
            enc2.setTexture(work.glareA, index: 1)
            enc2.setTexture(destinationTexture, index: 2)
            enc2.setBytes(&uniforms, length: MemoryLayout<BokehUniforms>.stride, index: 0)
            enc2.setBuffer(lensPack.distortionLUTBuffer, offset: 0, index: 1)
            enc2.dispatchThreads(MTLSize(width: width, height: height, depth: 1), threadsPerThreadgroup: tg16)
        }

        enc2Slot.end()
        markStage { .finished }
        return encodeResult
    }

    private static let progressListener = MTLSharedEventListener(
        dispatchQueue: DispatchQueue(label: "OpticalBokehKit.progress")
    )
}

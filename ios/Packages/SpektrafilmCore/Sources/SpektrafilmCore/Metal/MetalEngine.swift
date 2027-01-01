import Accelerate
import Foundation
import Metal
import simd

/// Manages Metal device, shader library loading (SwiftPM + Xcode `.app`), compute pipelines,
/// cached LUT textures for interactive preview, and memory-safe ping-pong execution.
public final class MetalEngine: @unchecked Sendable {
    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue
    public let library: MTLLibrary

    struct ShiftKey: Equatable {
        let layers: [DyeCloudGranularityCalibration.LayerCalibration]
        let cells: [Double]
        let pitch, size, cutoffSigmas, sizeMinMult, sizeMaxMult: Double
        let absorption: SIMD3<Double>
    }
    var shiftCache: (ShiftKey, [SIMD4<Float>])?
    internal let lock = NSLock()
    internal var pipelines: [String: MTLComputePipelineState] = [:]

    // Cached LUTs for interactive preview responsiveness
    internal var cachedTCKey: String?
    internal var cachedTCTexture: MTLTexture?
    internal var cachedTCTable: SpectralUpsampling.TCLookupTable?

    internal var cachedEnlargerKey: String?
    internal var cachedEnlargerTexture: MTLTexture?
    internal var cachedEnlargerMin = SIMD3<Double>.zero
    internal var cachedEnlargerMax = SIMD3<Double>.one
    internal var cachedBWPrintingCorrection: Double = 1.0
    internal var cachedLogRawPrintBlack: DoubleImage?
    internal var cachedLogRawPrintWhite: DoubleImage?

    internal var cachedScannerKey: String?
    internal var cachedScannerTexture: MTLTexture?
    internal var cachedScannerMin = SIMD3<Double>.zero
    internal var cachedScannerMax = SIMD3<Double>.one

    internal var cachedCMaxKey: String?
    internal var cachedCMaxTexture: MTLTexture?

    internal static let largeImagePixelThreshold = 12_000_000
    internal static let exponentialGaussianFit3: [(amplitude: Double, sigmaRatio: Double)] = [
        (0.1633, 0.5360),
        (0.6496, 1.5236),
        (0.1870, 2.7684),
    ]

    public init(device: MTLDevice? = MTLCreateSystemDefaultDevice()) throws {
        guard let dev = device, let queue = dev.makeCommandQueue() else {
            throw MetalEngineError.metalUnavailable
        }
        self.device = dev
        self.commandQueue = queue
        self.library = try Self.loadShaderLibrary(device: dev)
    }

    /// Loads compiled metallib from `Bundle.module` (Xcode `.app` / precompiled) or compiles
    /// `SpektrafilmShaders.metal` from source (SwiftPM tests on macOS).
    public static func loadShaderLibrary(device: MTLDevice) throws -> MTLLibrary {
        let bundle = SpektrafilmResourceLocator.bundle
        if let defaultLib = try? device.makeDefaultLibrary(bundle: bundle) {
            return defaultLib
        }
        if let mainDefault = device.makeDefaultLibrary(),
           mainDefault.functionNames.contains("filming_rgb_to_raw_hanatos2025") {
            return mainDefault
        }
        guard let shaderURL = SpektrafilmResourceLocator.url(
            forResource: "SpektrafilmShaders",
            withExtension: "metal",
            in: bundle
        ) else {
            throw MetalEngineError.shaderLibraryNotFound
        }
        let source = try String(contentsOf: shaderURL, encoding: .utf8)
        let options = MTLCompileOptions()
        options.fastMathEnabled = true
        do {
            return try device.makeLibrary(source: source, options: options)
        } catch {
            throw MetalEngineError.shaderCompilationFailed(error.localizedDescription)
        }
    }

    /// Frees everything the engine keeps between renders (cached LUT textures and tables) so
    /// memory drops after a full-resolution export. Per-render textures and staging buffers are
    /// dropped when `simulate` returns (the Metal driver frees their memory a few hundred ms
    /// later). Thread-safe; safe to call at any time (an in-flight render keeps its own
    /// references, and caches are rebuilt on the next render).
    public func releaseTransientResources() {
        clearCaches()
    }

    public func clearCaches() {
        lock.lock()
        defer { lock.unlock() }
        shiftCache = nil
        cachedTCKey = nil
        cachedTCTexture = nil
        cachedTCTable = nil
        cachedEnlargerKey = nil
        cachedEnlargerTexture = nil
        cachedBWPrintingCorrection = 1.0
        cachedLogRawPrintBlack = nil
        cachedLogRawPrintWhite = nil
        cachedScannerKey = nil
        cachedScannerTexture = nil
        cachedCMaxKey = nil
        cachedCMaxTexture = nil
    }

    internal func pipeline(named name: String) throws -> MTLComputePipelineState {
        lock.lock()
        if let existing = pipelines[name] {
            lock.unlock()
            return existing
        }
        lock.unlock()

        guard let fn = library.makeFunction(name: name) else {
            throw MetalEngineError.pipelineCreationFailed(name)
        }
        let state = try device.makeComputePipelineState(function: fn)

        lock.lock()
        pipelines[name] = state
        lock.unlock()
        return state
    }

    // MARK: - Full GPU Simulation Entry Point

    public func simulate(
        image: ImageBuffer,
        params: RuntimePhotoParams,
        grainSeedSalt: UInt32 = 0,
        checkCancellation: (() throws -> Void)? = nil,
        stageHandler: ((FilmSimulationStage) -> Void)? = nil
    ) throws -> SimulationResult {
        let w = image.width
        let h = image.height
        guard w > 0, h > 0, image.channels >= 3 else {
            return SimulationResult(
                image: image,
                timings: [:],
                totalElapsedTime: 0.0,
                backendName: "Metal GPU"
            )
        }
        let res = try executeSimulation(
            input: .buffer(image),
            outputToTexture: false,
            params: params,
            grainSeedSalt: grainSeedSalt,
            checkCancellation: checkCancellation,
            stageHandler: stageHandler
        )
        return SimulationResult(
            image: res.buffer!,
            timings: res.timings,
            totalElapsedTime: res.elapsed,
            backendName: "Metal GPU",
            autoExposureEV: res.autoExposureEV,
            levelEndpoints: res.levelEndpoints
        )
    }

    /// Zero-copy GPU-direct simulation accepting and returning an `MTLTexture` (Metal top-down layout)
    /// without transferring full-resolution frames through CPU memory.
    public func simulateTexture(
        inputTexture: MTLTexture,
        params: RuntimePhotoParams,
        grainSeedSalt: UInt32 = 0,
        checkCancellation: (() throws -> Void)? = nil,
        stageHandler: ((FilmSimulationStage) -> Void)? = nil
    ) throws -> (texture: MTLTexture, timings: [String: Double], totalElapsedTime: Double, levelEndpoints: ScannerLevelEndpoints?) {
        let w = inputTexture.width
        let h = inputTexture.height
        guard w > 0, h > 0 else {
            return (inputTexture, [:], 0.0, nil)
        }
        let res = try executeSimulation(
            input: .texture(inputTexture),
            outputToTexture: true,
            params: params,
            grainSeedSalt: grainSeedSalt,
            checkCancellation: checkCancellation,
            stageHandler: stageHandler
        )
        return (res.texture!, res.timings, res.elapsed, res.levelEndpoints)
    }

    private enum SimulationInputSource {
        case buffer(ImageBuffer)
        case texture(MTLTexture)

        var width: Int {
            switch self {
            case .buffer(let b): return b.width
            case .texture(let t): return t.width
            }
        }

        var height: Int {
            switch self {
            case .buffer(let b): return b.height
            case .texture(let t): return t.height
            }
        }
    }

    private func executeSimulation(
        input: SimulationInputSource,
        outputToTexture: Bool,
        params: RuntimePhotoParams,
        grainSeedSalt: UInt32,
        checkCancellation: (() throws -> Void)?,
        stageHandler: ((FilmSimulationStage) -> Void)?
    ) throws -> (buffer: ImageBuffer?, texture: MTLTexture?, timings: [String: Double], elapsed: Double, autoExposureEV: Double?, levelEndpoints: ScannerLevelEndpoints?) {
        let totalStart = CFAbsoluteTimeGetCurrent()
        var timings: [String: Double] = [:]

        try checkCancellation?()

        let w = input.width
        let h = input.height
        let isLargeImage = (w * h) > Self.largeImagePixelThreshold
        let workingFormat: MTLPixelFormat = isLargeImage ? .rgba16Float : .rgba32Float
        let lutSteps = min(max(params.settings.lutResolution, 17), 49)
        let pixelSizeUM = params.camera.filmFormatMM * 1000.0 / Double(max(w, h))

        // 1. Autoexposure (on <= 256px proxy, < 1ms)
        let tPre = CFAbsoluteTimeGetCurrent()
        var autoExposureEV: Double?
        if params.camera.autoExposure {
            switch input {
            case .buffer(let img):
                autoExposureEV = AutoExposure.measureAutoExposureEV(image: img, params: params)
            case .texture(let tex):
                autoExposureEV = AutoExposure.measureAutoExposureEV(
                    image: try makeAutoExposureProxy(texture: tex, maxSize: 256),
                    colorSpace: params.io.inputColorSpace,
                    applyCCTFDecoding: params.io.inputCCTFDecoding,
                    method: params.camera.autoExposureMethod
                )
            }
        }
        let autoExposureScale = pow(2.0, autoExposureEV ?? 0)
        timings["preprocess"] = CFAbsoluteTimeGetCurrent() - tPre

        try checkCancellation?()

        stageHandler?(.preparingLUTs)
        // 2. Prepare CPU-side services & cached LUTs (3D spectral LUTs baked on GPU in < 2ms)
        let tLUT = CFAbsoluteTimeGetCurrent()
        let enlargerService = EnlargerService(enlarger: params.enlarger)
        let colorRefService = ColorReferenceService(
            film: params.film,
            filmRender: params.filmRender,
            printProfile: params.print,
            printRender: params.printRender,
            scanner: params.scanner,
            ioParams: params.io
        )

        let effectiveSensitivity = computeEffectiveSensitivity(params: params)
        let tcLUTPair: (tex: MTLTexture, table: SpectralUpsampling.TCLookupTable)? = (params.settings.rgbToRawMethod == "hanatos2025")
            ? try getOrBuildTCLUTTexture(params: params, sensitivity: effectiveSensitivity)
            : nil
        let tcLUTTex = tcLUTPair?.tex

        // Configure ColorReferenceService cmyToLogXYZ + black/white refs
        let scanProfile = params.io.scanFilm ? params.film : params.print
        let scanIlluminant = Illuminants.standardIlluminant(scanProfile.info.viewingIlluminant)
        let cmfs = SpectralTables.shared.cmfsCIE1931_2Deg
        var scanNorm = 0.0
        var illuminantXYZ = SIMD3<Double>.zero
        for wl in 0..<min(scanIlluminant.count, cmfs.count) {
            let lw = scanIlluminant[wl]
            scanNorm += lw * cmfs[wl][1]
            illuminantXYZ.x += lw * cmfs[wl][0]
            illuminantXYZ.y += lw * cmfs[wl][1]
            illuminantXYZ.z += lw * cmfs[wl][2]
        }
        if scanNorm > 0.0 {
            illuminantXYZ /= scanNorm
        }
        let invScanNorm = scanNorm > 0.0 ? (1.0 / scanNorm) : 1.0
        let illuminantXY = ColorSpace.xyzToXY(illuminantXYZ)

        let cmyToLogXYZFn: (DoubleImage) -> DoubleImage = { cmyImg in
            let spectral = Develop.computeDensitySpectral(
                channelDensity: scanProfile.data.channelDensity,
                densityCMY: cmyImg,
                baseDensity: scanProfile.data.baseDensity
            )
            let light = Develop.densityToLight(
                spectralDensity: spectral,
                light: scanIlluminant,
                wavelengthCount: scanIlluminant.count
            )
            let nPix = cmyImg.pixelCount
            let wlCount = scanIlluminant.count
            var out = [Double](repeating: 0.0, count: nPix * 3)
            for p in 0..<nPix {
                let lBase = p * wlCount
                var x = 0.0, y = 0.0, z = 0.0
                for wl in 0..<wlCount {
                    let lv = light[lBase + wl]
                    x += lv * cmfs[wl][0]
                    y += lv * cmfs[wl][1]
                    z += lv * cmfs[wl][2]
                }
                let oBase = p * 3
                out[oBase] = log10(max(x * invScanNorm, 0.0) + 1e-10)
                out[oBase + 1] = log10(max(y * invScanNorm, 0.0) + 1e-10)
                out[oBase + 2] = log10(max(z * invScanNorm, 0.0) + 1e-10)
            }
            return DoubleImage(width: cmyImg.width, height: cmyImg.height, channels: 3, data: out)
        }
        colorRefService.cmyToLogXYZ = cmyToLogXYZFn

        let bwFilmingCorrection = colorRefService.blackWhiteFilmingExposureCorrection()

        // Enlarger spectral setup & GPU 3D LUT (only when !scanFilm)
        var enlargerLUTInfo: (tex: MTLTexture, min: SIMD3<Double>, max: SIMD3<Double>)?
        var bwPrintingCorrection = 1.0
        if !params.io.scanFilm {
            try checkCancellation?()
            let built = try getOrBuildEnlargerLUTTexture(
                params: params,
                steps: lutSteps,
                enlargerService: enlargerService,
                colorRefService: colorRefService,
                sensitivity: effectiveSensitivity,
                cachedTCLut: tcLUTPair?.table
            )
            enlargerLUTInfo = (built.tex, built.min, built.max)
            bwPrintingCorrection = built.bwPrintingCorrection
            colorRefService.logRawPrintBlack = built.logRawBlack
            colorRefService.logRawPrintWhite = built.logRawWhite
        }

        try checkCancellation?()

        let hasGlare = !params.io.scanFilm && params.printRender.glare.active && params.printRender.glare.percent > 0.0
        let algo = params.io.outputGamutCompress.algorithm
        let gpuSupportedGamut = (algo == "off" || algo == "aces_rgc" || algo == "oklch" || algo == "oklrab" || algo == "jzazbz" || algo == "cam16ucs")
        let isDigitalScan = params.io.scanFilm
        let digitalScanMidgraySpectralDensity: [Double]? = isDigitalScan && !params.film.isPositive
            ? simpleRGBToDensitySpectral(
                DoubleImage(width: 1, height: 1, channels: 3, data: [0.184, 0.184, 0.184]),
                params: params,
                sensitivity: effectiveSensitivity,
                cachedTCLut: tcLUTPair?.table
            )
            : nil
        let bakeRGBInScannerLUT = !isDigitalScan && !hasGlare && !gpuSupportedGamut

        // Digital endpoints are integrated in the scanner bands in runScanning.
        var levelEndpoints: ScannerLevelEndpoints?
        var bwParams = (apply: false, m: 1.0, q: 0.0)
        if !isDigitalScan {
            let ends = colorRefService.printEndpoints()
            levelEndpoints = ends
            let (m, q) = params.scanner.levelTransform(yWhite: ends.yWhite, yBlack: ends.yBlack)
            bwParams = (params.scanner.hasLevelCorrection, m, q)
        }

        let scannerLUTInfo = try getOrBuildScannerLUTTexture(
            params: params,
            steps: lutSteps,
            scanProfile: scanProfile,
            scanIlluminant: scanIlluminant,
            cmfs: cmfs,
            invScanNorm: invScanNorm,
            colorRefService: colorRefService,
            cmyToLogXYZFn: cmyToLogXYZFn,
            illuminantXY: illuminantXY,
            bakeRGBAndGamutInLUT: bakeRGBInScannerLUT
        )

        var cMaxTex: MTLTexture?
        if !bakeRGBInScannerLUT && (algo == "oklch" || algo == "oklrab" || algo == "jzazbz" || algo == "cam16ucs") {
            cMaxTex = try getOrBuildCMaxTexture(
                algorithm: algo,
                outputColorSpace: params.io.outputColorSpace
            )
        }

        timings["lut_setup"] = CFAbsoluteTimeGetCurrent() - tLUT

        try checkCancellation?()

        // 3. Allocate ping-pong textures + batched command submission inside autoreleasepool.
        // The output array is created only after the GPU work when returning an ImageBuffer.
        var resultBuffer: ImageBuffer?
        var resultTexture: MTLTexture?
        try autoreleasepool {
            let batch = CommandBatch(commandQueue: commandQueue)
            if let stageHandler {
                batch.onStage = { batch, stage in
                    if !params.settings.previewMode {
                        try checkCancellation?()
                        try batch.flush()
                        try checkCancellation?()
                    }
                    stageHandler(stage)
                }
            }
            let pool = TexturePool(device: device)
            defer {
                batch.cancelIfUncommitted()
                pool.releaseAll()
            }

            var texA: MTLTexture? = try makeTexture2D(width: w, height: h, format: workingFormat)
            var texB: MTLTexture? = try makeTexture2D(width: w, height: h, format: workingFormat)

            switch input {
            case .buffer(let img):
                try uploadRGBBuffer(img.data, to: texA!, width: w, height: h, batch: batch)
                if isLargeImage {
                    // Free the full-size upload staging copy before the spatial passes allocate scratch textures.
                    try batch.flush()
                }
            case .texture(let srcTex):
                try copyTexture(src: srcTex, dst: texA!, batch: batch)
            }

            // MARK: Filming Expose
            try checkCancellation?()
            stageHandler?(.exposingFilm)
            let tFilmExpose = CFAbsoluteTimeGetCurrent()
            try runFilmingExpose(
                texA: &texA!,
                texB: &texB!,
                params: params,
                effectiveSensitivity: effectiveSensitivity,
                tcLUTTex: tcLUTTex,
                autoExposureScale: autoExposureScale,
                bwFilmingCorrection: bwFilmingCorrection,
                pixelSizeUM: pixelSizeUM,
                width: w,
                height: h,
                format: workingFormat,
                batch: batch,
                pool: pool
            )
            if isLargeImage {
                try batch.flush()
                pool.releaseAll()
            }
            timings["filming.expose"] = CFAbsoluteTimeGetCurrent() - tFilmExpose

            // MARK: Filming Develop
            try checkCancellation?()
            try batch.begin(.developingFilm)
            let tFilmDev = CFAbsoluteTimeGetCurrent()
            try runFilmingDevelop(
                texA: &texA!,
                texB: &texB!,
                params: params,
                pixelSizeUM: pixelSizeUM,
                grainSeedSalt: grainSeedSalt,
                width: w,
                height: h,
                format: workingFormat,
                batch: batch,
                pool: pool
            )
            if isLargeImage {
                try batch.flush()
                pool.releaseAll()
            }
            timings["filming.develop"] = CFAbsoluteTimeGetCurrent() - tFilmDev

            // MARK: Printing (unless scanFilm)
            if !params.io.scanFilm, let eLUT = enlargerLUTInfo {
                try checkCancellation?()
                try batch.begin(.exposingPrint)
                let tPrintExpose = CFAbsoluteTimeGetCurrent()
                try runPrintingExpose(
                    texA: &texA!,
                    texB: &texB!,
                    params: params,
                    enlargerLUT: eLUT,
                    bwPrintingCorrection: bwPrintingCorrection,
                    pixelSizeUM: pixelSizeUM,
                    width: w,
                    height: h,
                    format: workingFormat,
                    batch: batch,
                    pool: pool
                )
                if isLargeImage {
                    try batch.flush()
                    pool.releaseAll()
                }
                timings["printing.expose"] = CFAbsoluteTimeGetCurrent() - tPrintExpose

                try checkCancellation?()
                try batch.begin(.developingPrint)
                let tPrintDev = CFAbsoluteTimeGetCurrent()
                try runPrintingDevelop(
                    texA: &texA!,
                    texB: &texB!,
                    params: params,
                    width: w,
                    height: h,
                    batch: batch
                )
                timings["printing.develop"] = CFAbsoluteTimeGetCurrent() - tPrintDev
            }

            // MARK: Scanning
            try checkCancellation?()
            try batch.begin(params.io.scanFilm ? .scanningFilm : .scanningPrint)
            let tScan = CFAbsoluteTimeGetCurrent()
            try runScanning(
                texA: &texA!,
                texB: &texB!,
                params: params,
                scannerLUT: scannerLUTInfo,
                bakeRGBInScannerLUT: bakeRGBInScannerLUT,
                hasGlare: hasGlare,
                bwParams: bwParams,
                levelEndpoints: &levelEndpoints,
                illuminantXYZ: illuminantXYZ,
                illuminantXY: illuminantXY,
                cMaxTex: cMaxTex,
                glareSeedSalt: grainSeedSalt &+ 1337,
                digitalScanMidgraySpectralDensity: digitalScanMidgraySpectralDensity,
                pixelSizeUM: pixelSizeUM,
                width: w,
                height: h,
                format: workingFormat,
                batch: batch,
                pool: pool
            )
            timings[params.io.scanFilm ? "scanning.scan_film" : "scanning.scan_print"] = CFAbsoluteTimeGetCurrent() - tScan

            // Check cancellation one last time before committing the batched GPU command buffer
            try checkCancellation?()

            // Single final commit & wait (and readback only if returning an ImageBuffer)
            let tExec = CFAbsoluteTimeGetCurrent()
            try batch.begin(.finishingGPU)
            if outputToTexture {
                try batch.flush()
                timings["gpu.flush"] = CFAbsoluteTimeGetCurrent() - tExec
                let finalTex = texA!
                pool.releaseAll()
                texA = nil
                texB = nil
                resultTexture = finalTex
            } else {
                let staging = try downloadRGBBuffer(from: texA!, width: w, height: h, batch: batch)
                timings["gpu.flush"] = CFAbsoluteTimeGetCurrent() - tExec

                // Release textures promptly after GPU completion, before the output copy below.
                pool.releaseAll()
                texA = nil
                texB = nil

                let count = w * h * 3
                let src = staging.contents().bindMemory(to: Float.self, capacity: count)
                let outputFloats = [Float](unsafeUninitializedCapacity: count) { dst, initialized in
                    dst.baseAddress!.update(from: src, count: count)
                    initialized = count
                }
                resultBuffer = ImageBuffer(width: w, height: h, channels: 3, data: outputFloats)
            }
        }

        let totalElapsed = CFAbsoluteTimeGetCurrent() - totalStart
        return (resultBuffer, resultTexture, timings, totalElapsed, autoExposureEV, levelEndpoints)
    }

}

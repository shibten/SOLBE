import Accelerate
import Foundation
import Metal
import simd

extension MetalEngine {
    // MARK: - Stage Implementations

    internal func runFilmingExpose(
        texA: inout MTLTexture,
        texB: inout MTLTexture,
        params: RuntimePhotoParams,
        effectiveSensitivity: [[Double]],
        tcLUTTex: MTLTexture?,
        autoExposureScale: Double,
        bwFilmingCorrection: Double,
        pixelSizeUM: Double,
        width: Int,
        height: Int,
        format: MTLPixelFormat,
        batch: CommandBatch,
        pool: TexturePool
    ) throws {
        let expCompScale = pow(2.0, params.camera.exposureCompensationEV)
        let cctfType = cctfCode(for: params.io.inputColorSpace)
        let applyDecode: UInt32 = params.io.inputCCTFDecoding ? 1 : 0

        if params.settings.rgbToRawMethod == "hanatos2025", let tcLUT = tcLUTTex {
            let illuXY = Illuminants.illuminantXY(params.film.info.referenceIlluminant)
            let mat = ColorSpace.rgbToXYZMatrix(
                colorSpace: params.io.inputColorSpace,
                illuminantXY: illuXY,
                transform: .cat16
            )
            var fParams = FilmingParamsGPU(
                matRow0: SIMD3<Float>(Float(mat.r0.x), Float(mat.r0.y), Float(mat.r0.z)),
                matRow1: SIMD3<Float>(Float(mat.r1.x), Float(mat.r1.y), Float(mat.r1.z)),
                matRow2: SIMD3<Float>(Float(mat.r2.x), Float(mat.r2.y), Float(mat.r2.z)),
                autoExposureScale: Float(autoExposureScale),
                exposureCompScale: Float(expCompScale),
                inputCCTFType: cctfType,
                applyCCTFDecoding: applyDecode
            )
            let pso = try pipeline(named: "filming_rgb_to_raw_hanatos2025")
            let src = texA
            let dst = texB
            try batch.encodeCompute { enc in
                enc.setComputePipelineState(pso)
                enc.setTexture(src, index: 0)
                enc.setTexture(tcLUT, index: 1)
                enc.setTexture(dst, index: 2)
                enc.setBytes(&fParams, length: MemoryLayout<FilmingParamsGPU>.stride, index: 0)
                dispatch2D(enc, pipeline: pso, width: width, height: height)
            }
        } else {
            let mat = computeMallett2019Matrix(
                sensitivity: effectiveSensitivity,
                inputColorSpace: params.io.inputColorSpace,
                referenceIlluminant: params.film.info.referenceIlluminant
            )
            var fParams = FilmingParamsGPU(
                matRow0: SIMD3<Float>(Float(mat.r0.x), Float(mat.r0.y), Float(mat.r0.z)),
                matRow1: SIMD3<Float>(Float(mat.r1.x), Float(mat.r1.y), Float(mat.r1.z)),
                matRow2: SIMD3<Float>(Float(mat.r2.x), Float(mat.r2.y), Float(mat.r2.z)),
                autoExposureScale: Float(autoExposureScale),
                exposureCompScale: Float(expCompScale),
                inputCCTFType: cctfType,
                applyCCTFDecoding: applyDecode
            )
            let pso = try pipeline(named: "filming_rgb_to_raw_mallett2019")
            let src = texA
            let dst = texB
            try batch.encodeCompute { enc in
                enc.setComputePipelineState(pso)
                enc.setTexture(src, index: 0)
                enc.setTexture(dst, index: 1)
                enc.setBytes(&fParams, length: MemoryLayout<FilmingParamsGPU>.stride, index: 0)
                dispatch2D(enc, pipeline: pso, width: width, height: height)
            }
        }
        swap(&texA, &texB)

        // Camera optical diffusion filter
        try applyDiffusionFilterGPU(
            texA: &texA,
            texB: &texB,
            diffusionFilter: params.camera.diffusionFilter,
            pixelSizeUM: pixelSizeUM,
            width: width,
            height: height,
            format: format,
            batch: batch,
            pool: pool
        )

        // Camera lens blur
        if params.camera.lensBlurUM > 0.0 {
            let sigma = params.camera.lensBlurUM / pixelSizeUM
            if sigma > 0.0 {
                try runGaussianBlur(
                    src: texA,
                    dst: texB,
                    sigma: SIMD3(repeating: sigma),
                    width: width,
                    height: height,
                    format: format,
                    batch: batch,
                    pool: pool
                )
                swap(&texA, &texB)
            }
        }

        // Highlight boost (independent of halation.active, matching CPU SimulationPipeline)
        if params.filmRender.halation.boostEV > 0.0 {
            let maxRaw = try reduceMaxRGB(tex: texA, width: width, height: height, batch: batch)
            if maxRaw > 0.0 {
                let rawX0 = min(max(0.184 * pow(2.0, params.filmRender.halation.protectEV), 0.0), maxRaw)
                if rawX0 < maxRaw {
                    let a = pow(28.0, 1.0 - params.filmRender.halation.boostRange)
                    let x0 = rawX0 / maxRaw
                    let denom = exp(a * (1.0 - x0)) - a * (1.0 - x0) - 1.0
                    if denom > 0.0 {
                        let k = (pow(2.0, params.filmRender.halation.boostEV) - 1.0) / denom
                        var bParams = BoostHighlightsParamsGPU(
                            invMaxRaw: Float(1.0 / maxRaw),
                            a: Float(a),
                            rawX0: Float(rawX0),
                            boostScale: Float(k * maxRaw)
                        )
                        let pso = try pipeline(named: "boost_highlights_kernel")
                        let src = texA
                        let dst = texB
                        try batch.encodeCompute { enc in
                            enc.setComputePipelineState(pso)
                            enc.setTexture(src, index: 0)
                            enc.setTexture(dst, index: 1)
                            enc.setBytes(&bParams, length: MemoryLayout<BoostHighlightsParamsGPU>.stride, index: 0)
                            dispatch2D(enc, pipeline: pso, width: width, height: height)
                        }
                        swap(&texA, &texB)
                    }
                }
            }
        }

        // Halation & in-emulsion scatter
        if params.filmRender.halation.active {
            try batch.begin(.halation)
            try applyHalationGPU(
                texA: &texA,
                texB: &texB,
                halation: params.filmRender.halation,
                pixelSizeUM: pixelSizeUM,
                width: width,
                height: height,
                format: format,
                batch: batch,
                pool: pool
            )
        }

        // Filming black/white exposure correction + log10(max(raw, 0) + 1e-10)
        var logParams = ScaleLogParamsGPU(
            scale: SIMD3<Float>(repeating: Float(bwFilmingCorrection)),
            bias: SIMD3<Float>(repeating: 0.0)
        )
        let logPso = try pipeline(named: "scale_and_log10_kernel")
        let src = texA
        let dst = texB
        try batch.encodeCompute { enc in
            enc.setComputePipelineState(logPso)
            enc.setTexture(src, index: 0)
            enc.setTexture(dst, index: 1)
            enc.setBytes(&logParams, length: MemoryLayout<ScaleLogParamsGPU>.stride, index: 0)
            dispatch2D(enc, pipeline: logPso, width: width, height: height)
        }
        swap(&texA, &texB)
    }

    internal func runFilmingDevelop(
        texA: inout MTLTexture,
        texB: inout MTLTexture,
        params: RuntimePhotoParams,
        pixelSizeUM: Double,
        grainSeedSalt: UInt32,
        width: Int,
        height: Int,
        format: MTLPixelFormat,
        batch: CommandBatch,
        pool: TexturePool
    ) throws {
        let minCol = NanMath.nanMinAxis0(params.film.data.densityCurves)
        let normalizedCurves = params.film.data.densityCurves.map { row in
            [row[0] - minCol.x, row[1] - minCol.y, row[2] - minCol.z]
        }
        let logExp = params.film.data.logExposure
        let gammaVec = SIMD3<Double>(repeating: params.filmRender.densityCurveGamma)

        // Keep logRaw in texLogRaw if DIR couplers are active
        var texLogRaw: MTLTexture? = nil
        if params.filmRender.dirCouplers.active {
            let lrTex = try pool.checkout(width: width, height: height, format: format)
            try copyTexture(src: texA, dst: lrTex, batch: batch)
            texLogRaw = lrTex
        }

        try runCurveInterp(
            src: texA,
            dst: texB,
            logExposure: logExp,
            densityCurves: normalizedCurves,
            gamma: gammaVec,
            width: width,
            height: height,
            batch: batch
        )
        swap(&texA, &texB)

        // DIR couplers
        if params.filmRender.dirCouplers.active, let logRawTex = texLogRaw {
            let dc = params.filmRender.dirCouplers
            let isPositive = params.film.isPositive
            var M = Couplers.computeDirCouplersMatrix(dc)
            M = Mat3x3(M.r0 * dc.amount, M.r1 * dc.amount, M.r2 * dc.amount)

            let curves0 = Couplers.computeDensityCurvesBeforeDirCouplers(
                densityCurves: normalizedCurves,
                logExposure: logExp,
                dirCouplersMatrix: M,
                positive: isPositive
            )
            let dMax = NanMath.nanMaxAxis0(normalizedCurves)

            var dirParams = DirCouplersShaderParamsGPU(
                densityMax: SIMD3<Float>(Float(dMax.x), Float(dMax.y), Float(dMax.z)),
                col0: SIMD3<Float>(Float(M.r0.x), Float(M.r1.x), Float(M.r2.x)),
                col1: SIMD3<Float>(Float(M.r0.y), Float(M.r1.y), Float(M.r2.y)),
                col2: SIMD3<Float>(Float(M.r0.z), Float(M.r1.z), Float(M.r2.z)),
                isPositive: isPositive ? 1 : 0
            )
            let corrPso = try pipeline(named: "dir_couplers_exposure_correction_kernel")
            let src = texA
            let dst = texB
            try batch.encodeCompute { enc in
                enc.setComputePipelineState(corrPso)
                enc.setTexture(src, index: 0)
                enc.setTexture(dst, index: 1)
                enc.setBytes(&dirParams, length: MemoryLayout<DirCouplersShaderParamsGPU>.stride, index: 0)
                dispatch2D(enc, pipeline: corrPso, width: width, height: height)
            }
            swap(&texA, &texB) // texA = raw correction

            if dc.diffusionSizeUM > 0.0 {
                let diffPx = dc.diffusionSizeUM / pixelSizeUM
                let tailPx = dc.diffusionTailUM / pixelSizeUM
                let wTail = dc.diffusionTailWeight

                if wTail > 0.0 && tailPx > 0.0 {
                    let texGaussOut = try pool.checkout(width: width, height: height, format: format)
                    let texExpOut = try pool.checkout(width: width, height: height, format: format)
                    try runGaussianBlur(
                        src: texA,
                        dst: texGaussOut,
                        sigma: SIMD3(repeating: diffPx),
                        width: width,
                        height: height,
                        format: format,
                        batch: batch,
                        pool: pool
                    )
                    try runExponentialBlurDirect(
                        src: texA,
                        dst: texExpOut,
                        decay: SIMD3(repeating: tailPx),
                        width: width,
                        height: height,
                        format: format,
                        batch: batch,
                        pool: pool
                    )
                    var bParams = BlendParamsGPU(
                        a: SIMD3<Float>(repeating: Float(1.0 - wTail)),
                        b: SIMD3<Float>(repeating: Float(wTail))
                    )
                    let blendPso = try pipeline(named: "blend_linear_2tex")
                    let outDst = texB
                    try batch.encodeCompute { enc in
                        enc.setComputePipelineState(blendPso)
                        enc.setTexture(texGaussOut, index: 0)
                        enc.setTexture(texExpOut, index: 1)
                        enc.setTexture(outDst, index: 2)
                        enc.setBytes(&bParams, length: MemoryLayout<BlendParamsGPU>.stride, index: 0)
                        dispatch2D(enc, pipeline: blendPso, width: width, height: height)
                    }
                    swap(&texA, &texB)
                    pool.checkin(texGaussOut)
                    pool.checkin(texExpOut)
                } else {
                    try runGaussianBlur(
                        src: texA,
                        dst: texB,
                        sigma: SIMD3(repeating: diffPx),
                        width: width,
                        height: height,
                        format: format,
                        batch: batch,
                        pool: pool
                    )
                    swap(&texA, &texB)
                }
            }

            try runDirCouplersApplyAndDevelop(
                logRawTex: logRawTex,
                corrTex: texA,
                dst: texB,
                logExposure: logExp,
                densityCurves0: curves0,
                gamma: gammaVec,
                width: width,
                height: height,
                batch: batch
            )
            swap(&texA, &texB)
            pool.checkin(logRawTex)
            texLogRaw = nil
        }

        // Film Grain
        if params.filmRender.grain.active {
            try applyGrainGPU(
                texA: &texA,
                texB: &texB,
                grain: params.filmRender.grain,
                dirCouplers: params.filmRender.dirCouplers,
                filmStock: params.film.info.stock,
                normalizedCurves: normalizedCurves,
                densityCurvesLayers: params.film.data.densityCurvesLayers,
                isPositive: params.film.isPositive,
                pixelSizeUM: pixelSizeUM,
                seedSalt: grainSeedSalt,
                receiver: grainReceiver(params),
                useDyeCloudPreviewProxy: params.settings.useDyeCloudPreviewProxy,
                width: width,
                height: height,
                format: format,
                batch: batch,
                pool: pool
            )
        }
    }

    internal func runPrintingExpose(
        texA: inout MTLTexture,
        texB: inout MTLTexture,
        params: RuntimePhotoParams,
        enlargerLUT: (tex: MTLTexture, min: SIMD3<Double>, max: SIMD3<Double>),
        bwPrintingCorrection: Double,
        pixelSizeUM: Double,
        width: Int,
        height: Int,
        format: MTLPixelFormat,
        batch: CommandBatch,
        pool: TexturePool
    ) throws {
        let span = SIMD3<Double>(
            max(enlargerLUT.max.x - enlargerLUT.min.x, 1e-6),
            max(enlargerLUT.max.y - enlargerLUT.min.y, 1e-6),
            max(enlargerLUT.max.z - enlargerLUT.min.z, 1e-6)
        )
        let hasDiffusion = params.enlarger.diffusionFilter.active
        let enlargerBlurPx = params.enlarger.effectiveFilmPlaneBlurUM(filmFormatMM: params.camera.filmFormatMM) / max(pixelSizeUM, 1e-6)
        let hasLensBlur = enlargerBlurPx > 0.0
        let fuseLog10 = !hasDiffusion && !hasLensBlur
        var eParams = EnlargerLUTParamsGPU(
            dataMin: SIMD3<Float>(Float(enlargerLUT.min.x), Float(enlargerLUT.min.y), Float(enlargerLUT.min.z)),
            invSpan: SIMD3<Float>(Float(1.0 / span.x), Float(1.0 / span.y), Float(1.0 / span.z)),
            postExposureScale: Float(params.enlarger.printExposure * bwPrintingCorrection),
            applyLog10: fuseLog10 ? 1 : 0
        )
        let pso = try pipeline(named: "enlarger_3d_lut_lookup")
        let src = texA
        let dst = texB
        try batch.encodeCompute { enc in
            enc.setComputePipelineState(pso)
            enc.setTexture(src, index: 0)
            enc.setTexture(enlargerLUT.tex, index: 1)
            enc.setTexture(dst, index: 2)
            enc.setBytes(&eParams, length: MemoryLayout<EnlargerLUTParamsGPU>.stride, index: 0)
            dispatch2D(enc, pipeline: pso, width: width, height: height)
        }
        swap(&texA, &texB)

        if !fuseLog10 {
            // Enlarger diffusion filter
            try applyDiffusionFilterGPU(
                texA: &texA,
                texB: &texB,
                diffusionFilter: params.enlarger.diffusionFilter,
                isPrint: true,
                pixelSizeUM: pixelSizeUM,
                width: width,
                height: height,
                format: format,
                batch: batch,
                pool: pool
            )

            // Stage 6 (option a): single enlarger lens blur on linear print exposure (no Jensen shift).
            if hasLensBlur {
                try runGaussianBlur(
                    src: texA,
                    dst: texB,
                    sigma: SIMD3(repeating: enlargerBlurPx),
                    width: width,
                    height: height,
                    format: format,
                    batch: batch,
                    pool: pool
                )
                swap(&texA, &texB)
            }

            var logParams = ScaleLogParamsGPU(scale: SIMD3<Float>(repeating: 1.0), bias: SIMD3<Float>(repeating: 0.0))
            let logPso = try pipeline(named: "scale_and_log10_kernel")
            let logSrc = texA
            let logDst = texB
            try batch.encodeCompute { enc in
                enc.setComputePipelineState(logPso)
                enc.setTexture(logSrc, index: 0)
                enc.setTexture(logDst, index: 1)
                enc.setBytes(&logParams, length: MemoryLayout<ScaleLogParamsGPU>.stride, index: 0)
                dispatch2D(enc, pipeline: logPso, width: width, height: height)
            }
            swap(&texA, &texB)
        }
    }

    internal func runPrintingDevelop(
        texA: inout MTLTexture,
        texB: inout MTLTexture,
        params: RuntimePhotoParams,
        width: Int,
        height: Int,
        batch: CommandBatch
    ) throws {
        let logExp = params.print.data.logExposure
        let morphedCurves = MorphCurves.applyPrintCurvesMorph(
            logExposure: logExp,
            densityCurvesModel: params.print.data.densityCurvesModel,
            morphParams: params.printRender.densityCurvesMorph,
            profileType: params.print.info.type
        )
        try runCurveInterp(
            src: texA,
            dst: texB,
            logExposure: logExp,
            densityCurves: morphedCurves,
            gamma: SIMD3<Double>(repeating: 1.0),
            width: width,
            height: height,
            batch: batch
        )
        swap(&texA, &texB)
    }

    internal func runScanning(
        texA: inout MTLTexture,
        texB: inout MTLTexture,
        params: RuntimePhotoParams,
        scannerLUT: (tex: MTLTexture, min: SIMD3<Double>, max: SIMD3<Double>),
        bakeRGBInScannerLUT: Bool,
        hasGlare: Bool,
        bwParams: (apply: Bool, m: Double, q: Double),
        levelEndpoints: inout ScannerLevelEndpoints?,
        illuminantXYZ: SIMD3<Double>,
        illuminantXY: SIMD2<Double>,
        cMaxTex: MTLTexture?,
        glareSeedSalt: UInt32,
        digitalScanMidgraySpectralDensity: [Double]? = nil,
        pixelSizeUM: Double,
        width: Int,
        height: Int,
        format: MTLPixelFormat,
        batch: CommandBatch,
        pool: TexturePool
    ) throws {
        let span = SIMD3<Double>(
            max(scannerLUT.max.x - scannerLUT.min.x, 1e-6),
            max(scannerLUT.max.y - scannerLUT.min.y, 1e-6),
            max(scannerLUT.max.z - scannerLUT.min.z, 1e-6)
        )
        var sParams = ScannerLUTParamsGPU(
            dataMin: SIMD3<Float>(Float(scannerLUT.min.x), Float(scannerLUT.min.y), Float(scannerLUT.min.z)),
            invSpan: SIMD3<Float>(Float(1.0 / span.x), Float(1.0 / span.y), Float(1.0 / span.z))
        )
        let lutPso = try pipeline(named: "scanner_3d_lut_lookup")
        let lutSrc = texA
        let lutDst = texB
        try batch.encodeCompute { enc in
            enc.setComputePipelineState(lutPso)
            enc.setTexture(lutSrc, index: 0)
            enc.setTexture(scannerLUT.tex, index: 1)
            enc.setTexture(lutDst, index: 2)
            enc.setBytes(&sParams, length: MemoryLayout<ScannerLUTParamsGPU>.stride, index: 0)
            dispatch2D(enc, pipeline: lutPso, width: width, height: height)
        }
        swap(&texA, &texB)

        let usmSigmaPx = params.scanner.unsharpMaskSigmaUM / max(pixelSizeUM, 1e-6)
        let usmAmount = params.scanner.unsharpMaskAmount
        let hasScannerBlur = params.scanner.lensBlurUM > 0.0
        let hasUSM = params.scanner.unsharpMaskEnabled && usmSigmaPx > 0.0 && usmAmount > 0.0
        let cctfType = params.io.outputCCTFEncoding ? cctfCode(for: params.io.outputColorSpace) : 0

        let digital = params.io.scanFilm
        if digital {
            let spec = ScannerProfileSpec.spec(for: params.scanner.scannerModel)
            // Convert log10(T) from scanner spectral LUT to linear T.
            var expParams = ScaleLogParamsGPU(scale: SIMD3<Float>(repeating: 1.0), bias: SIMD3<Float>(repeating: 0.0))
            let expPso = try pipeline(named: "pow10_kernel")
            let expSrc = texA
            let expDst = texB
            try batch.encodeCompute { enc in
                enc.setComputePipelineState(expPso)
                enc.setTexture(expSrc, index: 0)
                enc.setTexture(expDst, index: 1)
                enc.setBytes(&expParams, length: MemoryLayout<ScaleLogParamsGPU>.stride, index: 0)
                dispatch2D(enc, pipeline: expPso, width: width, height: height)
            }
            swap(&texA, &texB)

            // Stage 2: optical PSF on linear T, then native sampling and reconstruction.
            let effBlurUM = spec.effectiveOpticalBlurUM(
                lensBlurOverrideUM: params.scanner.lensBlurUM,
                filmFormatMM: params.camera.filmFormatMM
            )
            let effBlurPx = effBlurUM / max(pixelSizeUM, 1e-6)
            if effBlurPx > 0.05 {
                try runGaussianBlur(
                    src: texA,
                    dst: texB,
                    sigma: SIMD3(repeating: effBlurPx),
                    width: width,
                    height: height,
                    format: format,
                    batch: batch,
                    pool: pool
                )
                swap(&texA, &texB)
            }

            let pitch = spec.nativePitchUM(forFilmFormatMM: params.camera.filmFormatMM) / max(pixelSizeUM, 1e-6)
            for horizontal in [true, false] {
                let length = horizontal ? width : height
                guard let axis = ScannerSamplingAxis(length: length, pitchPixels: pitch, circular: spec.isCircularAperture) else { continue }
                let offsetBytes = axis.offsets.count * MemoryLayout<UInt32>.stride
                let tapBytes = axis.taps.count * MemoryLayout<SIMD2<Float>>.stride
                guard let offsets = device.makeBuffer(bytes: axis.offsets, length: offsetBytes, options: .storageModeShared),
                      let taps = device.makeBuffer(bytes: axis.taps, length: tapBytes, options: .storageModeShared) else {
                    throw MetalEngineError.bufferAllocationFailed(offsetBytes + tapBytes)
                }
                let pso = try pipeline(named: "scanner_sample_axis_kernel")
                let src = texA, dst = texB
                var direction: UInt32 = horizontal ? 0 : 1
                try batch.encodeCompute { enc in
                    enc.setComputePipelineState(pso)
                    enc.setTexture(src, index: 0)
                    enc.setTexture(dst, index: 1)
                    enc.setBuffer(offsets, offset: 0, index: 0)
                    enc.setBuffer(taps, offset: 0, index: 1)
                    enc.setBytes(&direction, length: MemoryLayout<UInt32>.stride, index: 2)
                    dispatch2D(enc, pipeline: pso, width: width, height: height)
                }
                swap(&texA, &texB)
            }

            // Stage 3 (negatives only): deterministic 256 px proxy auto-balance anchored to the stock's physical 18.4% midgray density.
            let midgraySpectral = digitalScanMidgraySpectralDensity ?? params.film.data.baseDensity
            let bdVec = params.film.isPositive ? SIMD3<Double>.zero : spec.spectralMidgrayReferenceDensity(
                midgraySpectralDensity: midgraySpectral,
                wavelengths: SpectralTables.shared.wavelengths
            )
            let invGamma = params.scanner.inverseGamma(film: params.film)
            var balanceGain = SIMD3<Double>(repeating: 1.0)
            var balanceOffset = SIMD3<Double>(repeating: 0.0)
            if !params.film.isPositive && spec.autoBalanceStrength > 0.0 {
                let maxSide = ScannerAutoBalance.proxyMaxSide
                let scale = min(1.0, Double(maxSide) / Double(max(max(width, height), 1)))
                let pW = max(1, Int((Double(width) * scale).rounded()))
                let pH = max(1, Int((Double(height) * scale).rounded()))
                let texProxy = try pool.checkout(width: pW, height: pH, format: .rgba32Float)
                defer { pool.checkin(texProxy) }
                let dsPso = try pipeline(named: "downsample_box_2d_kernel")
                let srcFull = texA
                try batch.encodeCompute { enc in
                    enc.setComputePipelineState(dsPso)
                    enc.setTexture(srcFull, index: 0)
                    enc.setTexture(texProxy, index: 1)
                    dispatch2D(enc, pipeline: dsPso, width: pW, height: pH)
                }
                // Read back via shared staging buffer (`texProxy` is `.private`).
                let stagingBuf = try downloadRGBBuffer(from: texProxy, width: pW, height: pH, batch: batch)
                let rawPtr = stagingBuf.contents().bindMemory(to: Float.self, capacity: pW * pH * 3)
                var linProxy = [Float](repeating: 0.0, count: pW * pH * 3)
                for i in 0..<(pW * pH) {
                    let b3 = i * 3
                    let t = SIMD3<Double>(Double(rawPtr[b3]), Double(rawPtr[b3 + 1]), Double(rawPtr[b3 + 2]))
                    let u = ScannerAutoBalance.transmittanceToUnbalancedLinear(
                        t,
                        baseDensity: bdVec,
                        spec: spec,
                        invGamma: invGamma,
                        isPositive: params.film.isPositive
                    )
                    linProxy[b3] = Float(u.x)
                    linProxy[b3 + 1] = Float(u.y)
                    linProxy[b3 + 2] = Float(u.z)
                }
                let computed = ScannerAutoBalance.computeGainOffset(
                    linearRGBProxy: linProxy,
                    channelCount: 3,
                    strength: spec.autoBalanceStrength
                )
                balanceGain = computed.gain
                balanceOffset = computed.offset
            }
            let tone = ScannerAutoBalance.resolvedToneCurveParams(
                spec: spec,
                toneContrast: params.scanner.toneContrast,
                isPositive: params.film.isPositive
            )
            let endpoints = spec.endpointDensities(film: params.film)
            let bwAdjusted = ScannerAutoBalance.applyBlackWhiteLevels(
                balanceGain: balanceGain,
                balanceOffset: balanceOffset,
                scanner: params.scanner,
                baseDensity: bdVec,
                filmBaseBandDensity: endpoints.base,
                filmMaxBandDensity: endpoints.maximum,
                spec: spec,
                invGamma: invGamma,
                isPositive: params.film.isPositive,
                toneGamma: tone.gamma,
                toneDMax: tone.dMax,
                toneStrength: tone.strength
            )
            levelEndpoints = bwAdjusted.endpoints

            let nrSigmaPx = params.scanner.chromaNRSigmaUM / max(pixelSizeUM, 1e-6)
            let hasNR = params.scanner.chromaNREnabled && params.scanner.chromaNRAmount > 0.0 && nrSigmaPx > 0.1
            let labColor = spec.usesLabColor(film: params.film)
            var invParams = DigitalScanInvertParamsGPU(
                baseDensity: SIMD3<Float>(Float(bdVec.x), Float(bdVec.y), Float(bdVec.z)),
                unmixRow0: SIMD3<Float>(Float(spec.fixedUnmixingRow0.x), Float(spec.fixedUnmixingRow0.y), Float(spec.fixedUnmixingRow0.z)),
                unmixRow1: SIMD3<Float>(Float(spec.fixedUnmixingRow1.x), Float(spec.fixedUnmixingRow1.y), Float(spec.fixedUnmixingRow1.z)),
                unmixRow2: SIMD3<Float>(Float(spec.fixedUnmixingRow2.x), Float(spec.fixedUnmixingRow2.y), Float(spec.fixedUnmixingRow2.z)),
                invGamma: SIMD3<Float>(Float(invGamma.x), Float(invGamma.y), Float(invGamma.z)),
                balanceGain: SIMD3<Float>(Float(balanceGain.x), Float(balanceGain.y), Float(balanceGain.z)),
                balanceOffset: SIMD3<Float>(Float(balanceOffset.x), Float(balanceOffset.y), Float(balanceOffset.z)),
                colorGain: SIMD3<Float>(ScannerAutoBalance.colorShiftGain(
                    enlarger: params.enlarger, spec: spec, invGamma: invGamma, isPositive: params.film.isPositive
                )),
                toneGamma: Float(tone.gamma),
                toneDMax: Float(tone.dMax),
                toneStrength: Float(tone.strength),
                bwScaleM: Float(bwAdjusted.scaleM),
                bwOffsetQ: Float(bwAdjusted.offsetQ),
                isPositive: params.film.isPositive ? 1 : 0,
                labDMaxScale: labColor ? Float(ScannerProfileSpec.labDMaxScale) : 0
            )
            let invPso = try pipeline(named: "digital_scan_invert_balance_kernel")
            let invSrc = texA
            let invDst = texB
            let rows = (labColor ? ScannerProfileSpec.labRows : spec.slideRows).map { SIMD3<Float>($0) }
            try batch.encodeCompute { enc in
                enc.setComputePipelineState(invPso)
                rows.withUnsafeBytes { bytes in
                    enc.setBytes(bytes.baseAddress!, length: bytes.count, index: 1)
                }
                enc.setTexture(invSrc, index: 0)
                enc.setTexture(invDst, index: 1)
                enc.setBytes(&invParams, length: MemoryLayout<DigitalScanInvertParamsGPU>.stride, index: 0)
                dispatch2D(enc, pipeline: invPso, width: width, height: height)
            }
            swap(&texA, &texB)

            // Stage 4: luminance-preserving chroma NR
            if hasNR {
                do {
                    let texBlurred = try pool.checkout(width: width, height: height, format: format)
                    defer { pool.checkin(texBlurred) }
                    try runGaussianBlur(
                        src: texA,
                        dst: texBlurred,
                        sigma: SIMD3(repeating: nrSigmaPx),
                        width: width,
                        height: height,
                        format: format,
                        batch: batch,
                        pool: pool
                    )
                    var nrParams = ChromaNRParamsGPU(amount: Float(params.scanner.chromaNRAmount))
                    let nrPso = try pipeline(named: "chroma_nr_kernel")
                    let nrSrc = texA
                    let nrDst = texB
                    try batch.encodeCompute { enc in
                        enc.setComputePipelineState(nrPso)
                        enc.setTexture(nrSrc, index: 0)
                        enc.setTexture(texBlurred, index: 1)
                        enc.setTexture(nrDst, index: 2)
                        enc.setBytes(&nrParams, length: MemoryLayout<ChromaNRParamsGPU>.stride, index: 0)
                        dispatch2D(enc, pipeline: nrPso, width: width, height: height)
                    }
                    swap(&texA, &texB)
                }
            }

            // Stage 4: luminance-only USM
            if hasUSM {
                let texBlurred = try pool.checkout(width: width, height: height, format: format)
                defer { pool.checkin(texBlurred) }
                try runGaussianBlur(
                    src: texA,
                    dst: texBlurred,
                    sigma: SIMD3(repeating: usmSigmaPx),
                    width: width,
                    height: height,
                    format: format,
                    batch: batch,
                    pool: pool
                )
                var amt = Float(usmAmount)
                let usmPso = try pipeline(named: "luma_unsharp_combine_kernel")
                let usmSrc = texA
                let usmDst = texB
                try batch.encodeCompute { enc in
                    enc.setComputePipelineState(usmPso)
                    enc.setTexture(usmSrc, index: 0)
                    enc.setTexture(texBlurred, index: 1)
                    enc.setTexture(usmDst, index: 2)
                    enc.setBytes(&amt, length: MemoryLayout<Float>.stride, index: 0)
                    dispatch2D(enc, pipeline: usmPso, width: width, height: height)
                }
                swap(&texA, &texB)
            }
        }

        if !bakeRGBInScannerLUT {
            var texGlare: MTLTexture? = nil
            if hasGlare {
                let gTex = try pool.checkout(width: width, height: height, format: .r32Float)
                let mean = params.printRender.glare.percent
                let std = params.printRender.glare.roughness * mean
                let sigma2 = mean > 0.0 ? log(1.0 + (std * std) / (mean * mean)) : 0.0
                let mu = mean > 0.0 ? (log(mean) - 0.5 * sigma2) : 0.0
                var gParams = MicroStructureParamsGPU(mu: Float(mu), sigma: Float(sqrt(sigma2)), seedSalt: glareSeedSalt)

                let glareGenPso = try pipeline(named: "glare_generate_field_kernel")
                try batch.encodeCompute { enc in
                    enc.setComputePipelineState(glareGenPso)
                    enc.setTexture(gTex, index: 0)
                    enc.setBytes(&gParams, length: MemoryLayout<MicroStructureParamsGPU>.stride, index: 0)
                    dispatch2D(enc, pipeline: glareGenPso, width: width, height: height)
                }

                if params.printRender.glare.blur > 0.0 {
                    let gBlur = try pool.checkout(width: width, height: height, format: .r32Float)
                    try runGaussianBlur(
                        src: gTex,
                        dst: gBlur,
                        sigma: SIMD3(repeating: params.printRender.glare.blur),
                        width: width,
                        height: height,
                        format: .r32Float,
                        batch: batch,
                        pool: pool
                    )
                    pool.checkin(gTex)
                    texGlare = gBlur
                } else {
                    texGlare = gTex
                }
            }

            let scanMat = digital
                ? ColorSpace.rgbToRGBMatrix(from: ScannerProfileSpec.workingColorSpace, to: params.io.outputColorSpace)
                : ColorSpace.xyzToRGBMatrix(
                    colorSpace: params.io.outputColorSpace,
                    illuminantXY: illuminantXY,
                    transform: .cat02
                )
            let outCS = ColorSpace.space(params.io.outputColorSpace)
            let gamutAlgoCode: UInt32
            switch params.io.outputGamutCompress.algorithm {
            case "aces_rgc": gamutAlgoCode = 1
            case "oklch": gamutAlgoCode = 2
            case "oklrab": gamutAlgoCode = 3
            case "jzazbz": gamutAlgoCode = 4
            case "cam16ucs": gamutAlgoCode = 5
            default: gamutAlgoCode = 0
            }
            let gpuGamut = GamutCompression.gpuOutputGamutParams(
                space: params.io.outputGamutCompress.algorithm,
                outputColorSpace: params.io.outputColorSpace
            )
            let lComp = params.io.outputGamutCompress.lightnessCompression
            let fuseCCTF = cctfType != 0 && (digital || (!hasScannerBlur && !hasUSM))
            let cam16Pow029Scale = pow(max(1.64 - pow(0.29, gpuGamut.cam16N), 0.0), 0.73)
            let cam16FL025 = pow(max(gpuGamut.cam16FL, 0.0), 0.25)
            var xyzParams = ScannerXYZToRGBParamsGPU(
                scanXyzToRgbRow0: SIMD3<Float>(Float(scanMat.r0.x), Float(scanMat.r0.y), Float(scanMat.r0.z)),
                scanXyzToRgbRow1: SIMD3<Float>(Float(scanMat.r1.x), Float(scanMat.r1.y), Float(scanMat.r1.z)),
                scanXyzToRgbRow2: SIMD3<Float>(Float(scanMat.r2.x), Float(scanMat.r2.y), Float(scanMat.r2.z)),
                csRgbToXyzRow0: SIMD3<Float>(Float(outCS.rgbToXYZ.r0.x), Float(outCS.rgbToXYZ.r0.y), Float(outCS.rgbToXYZ.r0.z)),
                csRgbToXyzRow1: SIMD3<Float>(Float(outCS.rgbToXYZ.r1.x), Float(outCS.rgbToXYZ.r1.y), Float(outCS.rgbToXYZ.r1.z)),
                csRgbToXyzRow2: SIMD3<Float>(Float(outCS.rgbToXYZ.r2.x), Float(outCS.rgbToXYZ.r2.y), Float(outCS.rgbToXYZ.r2.z)),
                csXyzToRgbRow0: SIMD3<Float>(Float(outCS.xyzToRGB.r0.x), Float(outCS.xyzToRGB.r0.y), Float(outCS.xyzToRGB.r0.z)),
                csXyzToRgbRow1: SIMD3<Float>(Float(outCS.xyzToRGB.r1.x), Float(outCS.xyzToRGB.r1.y), Float(outCS.xyzToRGB.r1.z)),
                csXyzToRgbRow2: SIMD3<Float>(Float(outCS.xyzToRGB.r2.x), Float(outCS.xyzToRGB.r2.y), Float(outCS.xyzToRGB.r2.z)),
                illuminantXYZ: SIMD3<Float>(Float(illuminantXYZ.x), Float(illuminantXYZ.y), Float(illuminantXYZ.z)),
                chromaKnee: SIMD3<Float>(
                    Float(params.io.outputGamutCompress.knee.x),
                    Float(params.io.outputGamutCompress.knee.y),
                    Float(params.io.outputGamutCompress.knee.z)
                ),
                lightnessKnee: lComp.map { SIMD3<Float>(Float($0.x), Float($0.y), Float($0.z)) } ?? SIMD3<Float>(0.7, 1.0, 2.2),
                cam16DRGB: SIMD3<Float>(Float(gpuGamut.cam16DRGB.x), Float(gpuGamut.cam16DRGB.y), Float(gpuGamut.cam16DRGB.z)),
                bwScaleM: Float(bwParams.m),
                bwOffsetQ: Float(bwParams.q),
                lightnessWhite: Float(gpuGamut.lightnessWhite),
                cMaxLMin: Float(gpuGamut.cMaxLMin),
                cMaxLMax: Float(gpuGamut.cMaxLMax),
                cam16FL: Float(gpuGamut.cam16FL),
                cam16NBB: Float(gpuGamut.cam16NBB),
                cam16Z: Float(gpuGamut.cam16Z),
                cam16AW: Float(gpuGamut.cam16AW),
                cam16N: Float(gpuGamut.cam16N),
                cam16Pow029Scale: Float(cam16Pow029Scale),
                cam16FL025: Float(cam16FL025),
                applyBWCorr: bwParams.apply ? 1 : 0,
                inputIsLogXYZ: digital ? 0 : 1,
                hasGlare: hasGlare ? 1 : 0,
                gamutAlgo: gamutAlgoCode,
                applyLightnessComp: lComp != nil ? 1 : 0,
                cctfType: fuseCCTF ? cctfType : 0
            )
            let dummyGlare = texGlare ?? texA
            let dummyCMax = cMaxTex ?? dummyGlare
            let xyzPso = try pipeline(named: "scanner_xyz_to_rgb_gamut_kernel")
            let xyzSrc = texA
            let xyzDst = texB
            try batch.encodeCompute { enc in
                enc.setComputePipelineState(xyzPso)
                enc.setTexture(xyzSrc, index: 0)
                enc.setTexture(dummyGlare, index: 1)
                enc.setTexture(dummyCMax, index: 2)
                enc.setTexture(xyzDst, index: 3)
                enc.setBytes(&xyzParams, length: MemoryLayout<ScannerXYZToRGBParamsGPU>.stride, index: 0)
                dispatch2D(enc, pipeline: xyzPso, width: width, height: height)
            }
            swap(&texA, &texB)
            if let g = texGlare {
                pool.checkin(g)
                texGlare = nil
            }
        }

        if digital { return }

        let scannerBlurPx = params.scanner.lensBlurUM / max(pixelSizeUM, 1e-6)

        // Scanner lens blur (print path)
        if hasScannerBlur && scannerBlurPx > 0.0 {
            try runGaussianBlur(
                src: texA,
                dst: texB,
                sigma: SIMD3(repeating: scannerBlurPx),
                width: width,
                height: height,
                format: format,
                batch: batch,
                pool: pool
            )
            swap(&texA, &texB)
        }

        // Unsharp mask
        if hasUSM {
            let texBlurred = try pool.checkout(width: width, height: height, format: format)
            try runGaussianBlur(
                src: texA,
                dst: texBlurred,
                sigma: SIMD3(repeating: usmSigmaPx),
                width: width,
                height: height,
                format: format,
                batch: batch,
                pool: pool
            )
            var amt = Float(usmAmount)
            let usmPso = try pipeline(named: "unsharp_combine_kernel")
            let usmSrc = texA
            let usmDst = texB
            try batch.encodeCompute { enc in
                enc.setComputePipelineState(usmPso)
                enc.setTexture(usmSrc, index: 0)
                enc.setTexture(texBlurred, index: 1)
                enc.setTexture(usmDst, index: 2)
                enc.setBytes(&amt, length: MemoryLayout<Float>.stride, index: 0)
                dispatch2D(enc, pipeline: usmPso, width: width, height: height)
            }
            swap(&texA, &texB)
            pool.checkin(texBlurred)
        }

        // CCTF encoding (if not already fused into scanner_xyz_to_rgb_gamut_kernel)
        let fusedCCTFAlready = !bakeRGBInScannerLUT && (cctfType != 0 && !hasScannerBlur && !hasUSM)
        if cctfType != 0 && !fusedCCTFAlready {
            var cctfCodeVar = cctfType
            let cctfPso = try pipeline(named: "apply_cctf_encode_kernel")
            let cctfSrc = texA
            let cctfDst = texB
            try batch.encodeCompute { enc in
                enc.setComputePipelineState(cctfPso)
                enc.setTexture(cctfSrc, index: 0)
                enc.setTexture(cctfDst, index: 1)
                enc.setBytes(&cctfCodeVar, length: MemoryLayout<UInt32>.stride, index: 0)
                dispatch2D(enc, pipeline: cctfPso, width: width, height: height)
            }
            swap(&texA, &texB)
        }
    }


    // MARK: - 1D Curve Buffer Helpers

    internal func buildCurveBuffers(
        logExposure: [Double],
        densityCurves: [[Double]]
    ) throws -> (xBuf: MTLBuffer, yBuf: MTLBuffer, counts: SIMD3<Int32>, offsets: SIMD3<Int32>) {
        var xFlat: [Float] = []
        var yFlat: [Float] = []
        var counts = SIMD3<Int32>(0, 0, 0)
        var offsets = SIMD3<Int32>(0, 0, 0)
        let k = min(logExposure.count, densityCurves.count)

        for c in 0..<3 {
            offsets[c] = Int32(xFlat.count)
            var count = 0
            for i in 0..<k {
                let xv = logExposure[i]
                let yv = densityCurves[i][c]
                if !xv.isNaN && !yv.isNaN {
                    xFlat.append(Float(xv))
                    yFlat.append(Float(yv))
                    count += 1
                }
            }
            counts[c] = Int32(count)
        }
        if xFlat.isEmpty { xFlat.append(0.0) }
        if yFlat.isEmpty { yFlat.append(0.0) }
        let xBytes = xFlat.count * MemoryLayout<Float>.stride
        let yBytes = yFlat.count * MemoryLayout<Float>.stride
        guard let xBuf = device.makeBuffer(bytes: xFlat, length: xBytes, options: .storageModeShared),
              let yBuf = device.makeBuffer(bytes: yFlat, length: yBytes, options: .storageModeShared) else {
            throw MetalEngineError.bufferAllocationFailed(xBytes + yBytes)
        }
        return (xBuf, yBuf, counts, offsets)
    }

    internal func runCurveInterp(
        src: MTLTexture,
        dst: MTLTexture,
        logExposure: [Double],
        densityCurves: [[Double]],
        gamma: SIMD3<Double>,
        width: Int,
        height: Int,
        batch: CommandBatch
    ) throws {
        let bufs = try buildCurveBuffers(logExposure: logExposure, densityCurves: densityCurves)
        batch.retain(bufs.xBuf)
        batch.retain(bufs.yBuf)
        var cParams = CurveInterpParamsGPU(
            counts: bufs.counts,
            offsets: bufs.offsets,
            gamma: SIMD3<Float>(Float(gamma.x), Float(gamma.y), Float(gamma.z))
        )
        let pso = try pipeline(named: "interp_exposure_to_density_kernel")
        try batch.encodeCompute { enc in
            enc.setComputePipelineState(pso)
            enc.setTexture(src, index: 0)
            enc.setTexture(dst, index: 1)
            enc.setBuffer(bufs.xBuf, offset: 0, index: 0)
            enc.setBuffer(bufs.yBuf, offset: 0, index: 1)
            enc.setBytes(&cParams, length: MemoryLayout<CurveInterpParamsGPU>.stride, index: 2)
            dispatch2D(enc, pipeline: pso, width: width, height: height)
        }
    }

    internal func runDirCouplersApplyAndDevelop(
        logRawTex: MTLTexture,
        corrTex: MTLTexture,
        dst: MTLTexture,
        logExposure: [Double],
        densityCurves0: [[Double]],
        gamma: SIMD3<Double>,
        width: Int,
        height: Int,
        batch: CommandBatch
    ) throws {
        let bufs = try buildCurveBuffers(logExposure: logExposure, densityCurves: densityCurves0)
        batch.retain(bufs.xBuf)
        batch.retain(bufs.yBuf)
        var cParams = CurveInterpParamsGPU(
            counts: bufs.counts,
            offsets: bufs.offsets,
            gamma: SIMD3<Float>(Float(gamma.x), Float(gamma.y), Float(gamma.z))
        )
        let pso = try pipeline(named: "dir_couplers_apply_and_develop_kernel")
        try batch.encodeCompute { enc in
            enc.setComputePipelineState(pso)
            enc.setTexture(logRawTex, index: 0)
            enc.setTexture(corrTex, index: 1)
            enc.setTexture(dst, index: 2)
            enc.setBuffer(bufs.xBuf, offset: 0, index: 0)
            enc.setBuffer(bufs.yBuf, offset: 0, index: 1)
            enc.setBytes(&cParams, length: MemoryLayout<CurveInterpParamsGPU>.stride, index: 2)
            dispatch2D(enc, pipeline: pso, width: width, height: height)
        }
    }

}

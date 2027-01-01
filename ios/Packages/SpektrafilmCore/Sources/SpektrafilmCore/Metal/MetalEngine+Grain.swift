import Foundation
import Metal
import simd

extension MetalEngine {
    struct GrainReceiver {
        var grid = Array(repeating: matrix_identity_float3x3, count: 64)
        var quadratic = Array(repeating: simd_float3x3(), count: 64)
        var absorption = SIMD3<Double>.one
    }

    func grainReceiver(_ params: RuntimePhotoParams) -> GrainReceiver {
        let film = params.film.data
        let weights: [[Double]]
        if params.io.scanFilm {
            let spec = ScannerProfileSpec.spec(for: params.scanner.scannerModel)
            weights = spec.spectralWeights(wavelengths: SpectralTables.shared.wavelengths).weights
        } else {
            let setup = computeEnlargerSpectralSetup(params: params, enlargerService: EnlargerService(enlarger: params.enlarger))
            weights = zip(setup.printIlluminant, setup.printSensitivity).map { light, row in row.map { $0 * light } }
        }
        var receiver = GrainReceiver()
        for index in 0..<64 {
            let d = SIMD3<Double>(Double(index % 4), Double(index / 4 % 4), Double(index / 16)) * 0.8
            var samples: [(SIMD3<Double>, SIMD3<Double>)] = []
            var j = simd_double3x3()
            var second = simd_double3x3()
            for i in weights.indices {
                let a = SIMD3<Double>(film.channelDensity[i])
                let t = pow(10, -film.baseDensity[i] - dot(d, a))
                let w = SIMD3<Double>(weights[i]) * t
                guard w.sum().isFinite, a.sum().isFinite else { continue }
                samples.append((a, w))
                for c in 0..<3 {
                    j[c] += w * a[c]
                    second[c] += w * a[c] * a[c]
                }
            }
            let norm = j[0] + j[1] + j[2]
            guard norm.min() > 0 else { continue }
            for c in 0..<3 {
                j[c] /= norm
                second[c] /= norm
            }
            guard abs(j.determinant) > 1e-6 else { continue }
            let m = j.inverse * second
            // Remaining within-band variance after the linear density correction.
            var residual = simd_double3x3()
            for (a, w) in samples {
                let r = a * a - a * m
                for c in 0..<3 { residual[c] += (w / norm) * (r[c] * r[c]) }
            }
            let q = j.inverse * residual
            for c in 0..<3 {
                receiver.quadratic[index][c] = SIMD3<Float>(q[c] * (0.5 * log(10.0)))
                receiver.grid[index][c] = SIMD3<Float>(m[c])
                if index == 21 {
                    receiver.absorption[c] = j[c][c] > 0 ? second[c][c] / j[c][c] : 0
                }
            }
        }
        return receiver
    }

    internal func applyGrainGPU(
        texA: inout MTLTexture,
        texB: inout MTLTexture,
        grain: GrainParams,
        dirCouplers: DirCouplersParams? = nil,
        filmStock: String,
        normalizedCurves: [[Double]],
        densityCurvesLayers: [[[Double]]],
        isPositive: Bool,
        pixelSizeUM: Double,
        seedSalt: UInt32,
        receiver: GrainReceiver = GrainReceiver(),
        useDyeCloudPreviewProxy: Bool = false,
        width: Int,
        height: Int,
        format: MTLPixelFormat,
        batch: CommandBatch,
        pool: TexturePool
    ) throws {
        if useDyeCloudPreviewProxy {
            try applyDyeCloudPreviewProxyGPU(
                texA: &texA,
                texB: &texB,
                grain: grain,
                dirCouplers: dirCouplers,
                filmStock: filmStock,
                normalizedCurves: normalizedCurves,
                densityCurvesLayers: densityCurvesLayers,
                isPositive: isPositive,
                pixelSizeUM: pixelSizeUM,
                seedSalt: seedSalt,
                receiver: receiver,
                width: width,
                height: height,
                batch: batch
            )
        } else {
            try applyDyeCloudGrainGPU(
                texA: &texA,
                texB: &texB,
                grain: grain,
                dirCouplers: dirCouplers,
                filmStock: filmStock,
                normalizedCurves: normalizedCurves,
                densityCurvesLayers: densityCurvesLayers,
                isPositive: isPositive,
                pixelSizeUM: pixelSizeUM,
                seedSalt: seedSalt,
                receiver: receiver,
                width: width,
                height: height,
                format: format,
                batch: batch,
                pool: pool
            )
        }
    }

    // MARK: - Dye Cloud Grain (R2 Physical Film-Plane Model)

    /// Places dye clouds individually on film-plane µm coordinates and integrates each
    /// cloud analytically over each pixel's physical footprint [x0, x1] x [y0, y1].
    /// Large images (>12 MP) are dispatched in horizontal strips with command-buffer flushes
    /// so 48 MP exports complete cleanly without GPU watchdog hangs.
    internal func applyDyeCloudGrainGPU(
        texA: inout MTLTexture,
        texB: inout MTLTexture,
        grain: GrainParams,
        dirCouplers: DirCouplersParams? = nil,
        filmStock: String,
        normalizedCurves: [[Double]],
        densityCurvesLayers: [[[Double]]],
        isPositive: Bool,
        pixelSizeUM: Double,
        seedSalt: UInt32,
        receiver: GrainReceiver = GrainReceiver(),
        sizeSigmaLnR: Double = DyeCloudGranularityCalibration.defaultCloudSizeSigmaLnR,
        width: Int,
        height: Int,
        format: MTLPixelFormat,
        batch: CommandBatch,
        pool: TexturePool
    ) throws {
        guard grain.agxParticleAreaUM2 > 0.0 else { return }

        let useSublayers = grain.sublayersActive && !normalizedCurves.isEmpty
        let layerCount = useSublayers ? DyeCloudGranularityCalibration.sublayerCount : 1
        let layerCellUM: [Double] = useSublayers
            ? DyeCloudGranularityCalibration.sublayerCellUM
            : DyeCloudGranularityCalibration.singleLayerCellUM
        let targetLambda = DyeCloudGranularityCalibration.defaultTargetCellLambda
        let cutoffSigmas: Double = DyeCloudGranularityCalibration.defaultCutoffSigmas
        let invErfCutoff = Float(0.5 / erf(cutoffSigmas / sqrt(2.0)))
        let sizeMinMult = sizeSigmaLnR > 0.0 ? DyeCloudGranularityCalibration.defaultCloudSizeMinMult : 1.0
        let sizeMaxMult = sizeSigmaLnR > 0.0 ? DyeCloudGranularityCalibration.defaultCloudSizeMaxMult : 1.0

        let calibration = DyeCloudGranularityCalibration.calibrate(
            stock: filmStock,
            grain: grain,
            normalizedCurves: normalizedCurves,
            densityCurvesLayers: densityCurvesLayers,
            isPositive: isPositive,
            layerCellUM: layerCellUM,
            targetCellLambda: targetLambda,
            dirCouplers: dirCouplers,
            sizeSigmaLnR: sizeSigmaLnR,
            sizeMinMult: sizeMinMult,
            sizeMaxMult: sizeMaxMult,
            pixelSizeUM: pixelSizeUM
        )
        guard calibration.varianceScale > 0.0
            || calibration.varianceScalePerChannel.x > 0.0
            || calibration.varianceScalePerChannel.y > 0.0
            || calibration.varianceScalePerChannel.z > 0.0 else { return }

        let isLargeImage = (width * height) > 12_000_000

        let expectedPso = try pipeline(named: "dye_cloud_expected_prep_kernel")
        let grainPso = try pipeline(named: "dye_cloud_grain_layer_kernel")
        let gaussPostDirPso = try pipeline(named: "dye_cloud_gauss_post_short_dir_kernel")

        // Explicit layers (pixelSizeUM <= 6·σ_l) accumulate pre-DIR δ into expCur and receive
        // shared spatial DIR. Gaussian-limit layers (pixelSizeUM > 6·σ_l) synthesize exact
        // post-short-DIR 5×5 FIR fluctuations into gaussCur and receive the long-range 50.74 µm
        // exponential tail once via IIR, avoiding border-straddling DC loss and coarse-DIR aliasing.
        var expCur: MTLTexture? = nil
        var expNxt: MTLTexture? = nil
        var expLayerCount = 0
        var gaussCur: MTLTexture? = nil
        var gaussNxt: MTLTexture? = nil
        var gaussLayerCount = 0
        defer {
            if let t = expCur { pool.checkin(t) }
            if let t = expNxt { pool.checkin(t) }
            if let t = gaussCur { pool.checkin(t) }
            if let t = gaussNxt { pool.checkin(t) }
        }

        let dirGammaF = Float(DyeCloudGranularityCalibration.defaultSpatialDirGamma)
        let dirTailWeightF = Float(DyeCloudGranularityCalibration.defaultSpatialDirTailWeight)
        let alphaKnots = DyeCloudGranularityCalibration.gaussianLimitDirAlphaKnots

        for sl in 0..<layerCount {
            try batch.begin(.grain(layer: sl + 1, count: layerCount, fraction: 0))
            let layerCal = calibration.layers[sl]
            let sigmaRGB = layerCal.sigmaUMRGB
            let maxLayerSigma = max(sigmaRGB.x, max(sigmaRGB.y, sigmaRGB.z))
            let cutoffUM = cutoffSigmas * maxLayerSigma
            let cellUM = layerCellUM[min(sl, layerCellUM.count - 1)]
            let capLo = SIMD3<Float>(Float(layerCal.capLo.x), Float(layerCal.capLo.y), Float(layerCal.capLo.z))
            let capWidth = SIMD3<Float>(Float(layerCal.capWidth.x), Float(layerCal.capWidth.y), Float(layerCal.capWidth.z))
            let cellLambda = SIMD3<Float>(Float(layerCal.cellLambda.x), Float(layerCal.cellLambda.y), Float(layerCal.cellLambda.z))
            let eventMass = SIMD3<Float>(Float(layerCal.eventMass.x), Float(layerCal.eventMass.y), Float(layerCal.eventMass.z))
            let expectedScale = SIMD3<Float>(Float(layerCal.expectedScale.x), Float(layerCal.expectedScale.y), Float(layerCal.expectedScale.z))

            let useGaussianLimit = pixelSizeUM > 6.0 * maxLayerSigma
            if useGaussianLimit {
                if gaussCur == nil {
                    gaussCur = try pool.checkout(width: width, height: height, format: format)
                    gaussNxt = try pool.checkout(width: width, height: height, format: format)
                }
                var firTaps: [Float] = []
                firTaps.reserveCapacity(3 * alphaKnots * 6)
                for ch in 0..<3 {
                    let s = sigmaRGB[ch]
                    var matchedCh: Int? = nil
                    for prev in 0..<ch where abs(sigmaRGB[prev] - s) < 1e-9 {
                        matchedCh = prev
                        break
                    }
                    if let prev = matchedCh {
                        let start = prev * alphaKnots * 6
                        firTaps.append(contentsOf: firTaps[start..<(start + alphaKnots * 6)])
                    } else {
                        let taps = DyeCloudGranularityCalibration.gaussianLimitPostShortDir5x5Taps(
                            sigmaUM: s,
                            pixelSizeUM: pixelSizeUM,
                            sizeSigmaLnR: sizeSigmaLnR,
                            sizeMinMult: sizeMinMult,
                            sizeMaxMult: sizeMaxMult,
                            knotCount: alphaKnots
                        )
                        firTaps.append(contentsOf: taps)
                    }
                }

                let srcClean = texA
                let accumIn = gaussCur!
                let accumOut = gaussNxt!
                var gpGauss = DyeCloudGaussPostDirParamsGPU(
                    capLo: capLo,
                    capWidth: capWidth,
                    calibratedVarianceDensity: SIMD3<Float>(
                        Float(max(layerCal.calibratedVarianceDensity.x, 0.0)),
                        Float(max(layerCal.calibratedVarianceDensity.y, 0.0)),
                        Float(max(layerCal.calibratedVarianceDensity.z, 0.0))
                    ),
                    dirGamma: dirGammaF,
                    binomialResidual: Float(DyeCloudGranularityCalibration.defaultBinomialResidual),
                    sublayerIndex: UInt32(sl),
                    isFirstLayer: gaussLayerCount == 0 ? 1 : 0,
                    knotCount: UInt32(alphaKnots),
                    seedSalt: seedSalt
                )
                try batch.encodeCompute { enc in
                    enc.setComputePipelineState(gaussPostDirPso)
                    enc.setTexture(srcClean, index: 0)
                    enc.setTexture(accumIn, index: 1)
                    enc.setTexture(accumOut, index: 2)
                    enc.setBytes(&gpGauss, length: MemoryLayout<DyeCloudGaussPostDirParamsGPU>.stride, index: 0)
                    enc.setBytes(firTaps, length: firTaps.count * MemoryLayout<Float>.stride, index: 1)
                    dispatch2D(enc, pipeline: gaussPostDirPso, width: width, height: height)
                }
                swap(&gaussCur, &gaussNxt)
                gaussLayerCount += 1
                if isLargeImage {
                    try batch.flush()
                }
                continue
            }

            if expCur == nil {
                expCur = try pool.checkout(width: width, height: height, format: format)
                expNxt = try pool.checkout(width: width, height: height, format: format)
            }

            let texExpRaw = try pool.checkout(width: width, height: height, format: format)
            var ep = DyeCloudExpectedParamsGPU(
                capLo: capLo,
                capWidth: capWidth,
                expectedScale: expectedScale
            )
            let srcClean = texA
            try batch.encodeCompute { enc in
                enc.setComputePipelineState(expectedPso)
                enc.setTexture(srcClean, index: 0)
                enc.setTexture(texExpRaw, index: 1)
                enc.setBytes(&ep, length: MemoryLayout<DyeCloudExpectedParamsGPU>.stride, index: 0)
                dispatch2D(enc, pipeline: expectedPso, width: width, height: height)
            }

            // Exact 1D separable FIR weights matching the actual placement kernel
            // (S^2-weighted truncated lognormal PSF * pixel-rect Box_p * bilinear Hat_p)
            // so mean density is strictly preserved across edges.
            var firWeights: [Float] = []
            var firRadii = SIMD3<Int32>(0, 0, 0)
            var firOffsets = SIMD3<Int32>(0, 0, 0)
            for c in 0..<3 {
                let s = sigmaRGB[c]
                var matched = false
                for prev in 0..<c where abs(sigmaRGB[prev] - s) < 1e-9 {
                    firRadii[c] = firRadii[prev]
                    firOffsets[c] = firOffsets[prev]
                    matched = true
                    break
                }
                if matched { continue }
                let (rad, w) = DyeCloudGranularityCalibration.expectedBlur1DFIRWeights(
                    sigmaUM: s,
                    pixelSizeUM: pixelSizeUM,
                    cutoffSigmas: cutoffSigmas,
                    sizeSigmaLnR: sizeSigmaLnR,
                    sizeMinMult: sizeMinMult,
                    sizeMaxMult: sizeMaxMult
                )
                firRadii[c] = Int32(rad)
                firOffsets[c] = Int32(firWeights.count)
                firWeights.append(contentsOf: w)
            }
            let texExpBlurred = try pool.checkout(width: width, height: height, format: format)
            try runSeparableFIR(
                src: texExpRaw,
                dst: texExpBlurred,
                weights: firWeights,
                radii: firRadii,
                offsets: firOffsets,
                width: width,
                height: height,
                format: format,
                batch: batch,
                pool: pool
            )
            pool.checkin(texExpRaw)
            if isLargeImage {
                try batch.flush()
            }

            let accumIn = expCur!
            let accumOut = expNxt!

            let layerStripHeight = DyeCloudGranularityCalibration.recommendedStripHeight(
                width: width,
                height: height,
                pixelSizeUM: pixelSizeUM,
                sigmaUM: maxLayerSigma,
                cutoffUM: cutoffUM,
                cellUM: cellUM,
                targetCellLambda: targetLambda,
                sizeMaxMult: sizeMaxMult
            )
            let flushEveryStrip = layerStripHeight < height

            var yOffset = 0
            while yOffset < height {
                if yOffset > 0 {
                    try batch.begin(.grain(layer: sl + 1, count: layerCount, fraction: Double(yOffset) / Double(height)))
                }
                let curStripHeight = min(layerStripHeight, height - yOffset)
                var gp = DyeCloudGrainParamsGPU(
                    capLo: capLo,
                    capWidth: capWidth,
                    cellLambda: cellLambda,
                    eventMass: eventMass,
                    sigmaUM: SIMD3<Float>(Float(sigmaRGB.x), Float(sigmaRGB.y), Float(sigmaRGB.z)),
                    pixelSizeUM: Float(pixelSizeUM),
                    cutoffSigmas: Float(cutoffSigmas),
                    cellUM: Float(cellUM),
                    invErfCutoff: invErfCutoff,
                    sizeSigmaLnR: Float(sizeSigmaLnR),
                    sizeMinMult: Float(sizeMinMult),
                    sizeMaxMult: Float(sizeMaxMult),
                    binomialResidual: Float(DyeCloudGranularityCalibration.defaultBinomialResidual),
                    sublayerIndex: UInt32(sl),
                    isFirstLayer: expLayerCount == 0 ? 1 : 0,
                    yOffset: UInt32(yOffset),
                    stripHeight: UInt32(curStripHeight),
                    seedSalt: seedSalt
                )
                try batch.encodeCompute { enc in
                    enc.setComputePipelineState(grainPso)
                    enc.setTexture(srcClean, index: 0)
                    enc.setTexture(texExpBlurred, index: 1)
                    enc.setTexture(accumIn, index: 2)
                    enc.setTexture(accumOut, index: 3)
                    enc.setBytes(&gp, length: MemoryLayout<DyeCloudGrainParamsGPU>.stride, index: 0)
                    dispatch2D(enc, pipeline: grainPso, width: width, height: curStripHeight)
                }
                yOffset += curStripHeight
                if flushEveryStrip || (isLargeImage && yOffset >= height) {
                    try batch.flush()
                }
            }

            pool.checkin(texExpBlurred)
            swap(&expCur, &expNxt)
            expLayerCount += 1
        }

        try batch.begin(.grainBlend)
        let tailLPx = max(DyeCloudGranularityCalibration.defaultSpatialDirTailUM / pixelSizeUM, 1e-6)
        let key = ShiftKey(layers: calibration.layers, cells: layerCellUM, pitch: pixelSizeUM,
                           size: sizeSigmaLnR, cutoffSigmas: cutoffSigmas,
                           sizeMinMult: sizeMinMult, sizeMaxMult: sizeMaxMult, absorption: receiver.absorption)
        let transShiftLUT: [SIMD4<Float>]
        if let cached = lock.withLock({ shiftCache }), cached.0 == key {
            transShiftLUT = cached.1
        } else {
            transShiftLUT = DyeCloudGranularityCalibration.buildExactTransmittanceShiftLUT(
                calibration: calibration, absorption: receiver.absorption,
                layerCellUM: layerCellUM, pixelSizeUM: pixelSizeUM,
                cutoffSigmas: cutoffSigmas, sizeSigmaLnR: sizeSigmaLnR,
                sizeMinMult: sizeMinMult, sizeMaxMult: sizeMaxMult
            )
            lock.withLock { shiftCache = (key, transShiftLUT) }
        }
        let shiftInvMaxD = Float(Double(transShiftLUT.count - 1) / DyeCloudGranularityCalibration.transmittanceShiftMaxD)
        var dirParams = DyeCloudSpatialDirParamsGPU(
            gamma: dirGammaF,
            tailWeight: dirTailWeightF,
            applyTransShift: 0,
            shiftInvMaxD: shiftInvMaxD
        )

        var baseForGauss: MTLTexture = texA
        var texExplicitOut: MTLTexture? = nil
        defer {
            if let t = texExplicitOut { pool.checkin(t) }
        }

        // Apply spatial DIR local inhibition once to the explicit-layer sum δ_exp in expCur:
        //   δ_out = δ − α(ΔD) · (K_L * δ),   K_L = 0.94·Gauss(σ_L) + 0.06·Exp_1Dsep(10·σ_L)
        if expLayerCount > 0, let texDeltaExp = expCur {
            let texDirGauss = try pool.checkout(width: width, height: height, format: format)
            let texDirExp = try pool.checkout(width: width, height: height, format: format)
            defer {
                pool.checkin(texDirGauss)
                pool.checkin(texDirExp)
            }

            let dirFIR = DyeCloudGranularityCalibration.spatialDirGaussianPixelWeights(pixelSizeUM: pixelSizeUM)
            try runSeparableFIR(
                src: texDeltaExp,
                dst: texDirGauss,
                weights: dirFIR.weights,
                radii: SIMD3<Int32>(repeating: Int32(dirFIR.radius)),
                offsets: SIMD3<Int32>(repeating: 0),
                width: width,
                height: height,
                format: format,
                batch: batch,
                pool: pool
            )
            try runExponentialBlurDirect(
                src: texDeltaExp,
                dst: texDirExp,
                decay: SIMD3(repeating: tailLPx),
                width: width,
                height: height,
                format: format,
                batch: batch,
                pool: pool
            )

            let dirPso = try pipeline(named: "dye_cloud_spatial_dir_apply_kernel")
            let srcClean = texA
            let dstOut: MTLTexture
            if gaussLayerCount > 0 {
                let tmp = try pool.checkout(width: width, height: height, format: format)
                texExplicitOut = tmp
                dstOut = tmp
            } else {
                dstOut = texB
            }
            dirParams.applyTransShift = (gaussLayerCount == 0) ? 1 : 0
            try batch.encodeCompute { enc in
                enc.setComputePipelineState(dirPso)
                enc.setTexture(srcClean, index: 0)
                enc.setTexture(texDeltaExp, index: 1)
                enc.setTexture(texDirGauss, index: 2)
                enc.setTexture(texDirExp, index: 3)
                enc.setTexture(dstOut, index: 4)
                enc.setBytes(&dirParams, length: MemoryLayout<DyeCloudSpatialDirParamsGPU>.stride, index: 0)
                enc.setBytes(receiver.grid, length: receiver.grid.count * MemoryLayout<simd_float3x3>.stride, index: 2)
                enc.setBytes(receiver.quadratic, length: receiver.quadratic.count * MemoryLayout<simd_float3x3>.stride, index: 3)
                enc.setBytes(transShiftLUT, length: transShiftLUT.count * MemoryLayout<SIMD4<Float>>.stride, index: 1)
                dispatch2D(enc, pipeline: dirPso, width: width, height: height)
            }
            baseForGauss = dstOut
        }

        // Apply the factored long-range 50.74 µm exponential DIR tail once to the summed
        // post-short-DIR Gaussian-limit layers in gaussCur and add onto baseForGauss -> texB.
        if gaussLayerCount > 0, let texDeltaGauss = gaussCur {
            let texGaussExp = try pool.checkout(width: width, height: height, format: format)
            defer { pool.checkin(texGaussExp) }

            try runExponentialBlurDirect(
                src: texDeltaGauss,
                dst: texGaussExp,
                decay: SIMD3(repeating: tailLPx),
                width: width,
                height: height,
                format: format,
                batch: batch,
                pool: pool
            )

            let tailPso = try pipeline(named: "dye_cloud_gauss_tail_apply_kernel")
            let srcClean = texA
            let baseTex = baseForGauss
            let dstOut = texB
            dirParams.applyTransShift = 1
            try batch.encodeCompute { enc in
                enc.setComputePipelineState(tailPso)
                enc.setTexture(srcClean, index: 0)
                enc.setTexture(baseTex, index: 1)
                enc.setTexture(texDeltaGauss, index: 2)
                enc.setTexture(texGaussExp, index: 3)
                enc.setTexture(dstOut, index: 4)
                enc.setBytes(&dirParams, length: MemoryLayout<DyeCloudSpatialDirParamsGPU>.stride, index: 0)
                enc.setBytes(receiver.grid, length: receiver.grid.count * MemoryLayout<simd_float3x3>.stride, index: 2)
                enc.setBytes(receiver.quadratic, length: receiver.quadratic.count * MemoryLayout<simd_float3x3>.stride, index: 3)
                enc.setBytes(transShiftLUT, length: transShiftLUT.count * MemoryLayout<SIMD4<Float>>.stride, index: 1)
                dispatch2D(enc, pipeline: tailPso, width: width, height: height)
            }
        }

        swap(&texA, &texB)
    }

    /// Single-pass interactive preview proxy for dye-cloud grain: evaluates the 5-layer
    /// Gaussian-approximation variance with square-pixel spatial DIR in one compute pass.
    internal func applyDyeCloudPreviewProxyGPU(
        texA: inout MTLTexture,
        texB: inout MTLTexture,
        grain: GrainParams,
        dirCouplers: DirCouplersParams? = nil,
        filmStock: String,
        normalizedCurves: [[Double]],
        densityCurvesLayers: [[[Double]]],
        isPositive: Bool,
        pixelSizeUM: Double,
        seedSalt: UInt32,
        receiver: GrainReceiver = GrainReceiver(),
        width: Int,
        height: Int,
        batch: CommandBatch
    ) throws {
        let plan = DyeCloudGranularityCalibration.makePreviewProxyPlan(
            stock: filmStock,
            grain: grain,
            normalizedCurves: normalizedCurves,
            densityCurvesLayers: densityCurvesLayers,
            isPositive: isPositive,
            pixelSizeUM: pixelSizeUM,
            dirCouplers: dirCouplers
        )
        guard plan.active, !plan.layers.isEmpty else { return }

        var proxyParams = Self.makePreviewProxyParamsGPU(plan: plan, seedSalt: seedSalt)
        let pso = try pipeline(named: "dye_cloud_preview_proxy_kernel")
        let src = texA
        let dst = texB
        try batch.encodeCompute { enc in
            enc.setComputePipelineState(pso)
            enc.setTexture(src, index: 0)
            enc.setTexture(dst, index: 1)
            enc.setBytes(receiver.grid, length: receiver.grid.count * MemoryLayout<simd_float3x3>.stride, index: 1)
            enc.setBytes(receiver.quadratic, length: receiver.quadratic.count * MemoryLayout<simd_float3x3>.stride, index: 2)
            enc.setBytes(&proxyParams, length: MemoryLayout<DyeCloudPreviewProxyParamsGPU>.stride, index: 0)
            dispatch2D(enc, pipeline: pso, width: width, height: height)
        }
        swap(&texA, &texB)
    }

    internal static func makePreviewProxyParamsGPU(
        plan: DyeCloudGranularityCalibration.PreviewProxyPlan,
        seedSalt: UInt32
    ) -> DyeCloudPreviewProxyParamsGPU {
        let layerCount = min(plan.layers.count, DyeCloudGranularityCalibration.sublayerCount)
        let emptyLayer = DyeCloudPreviewProxyLayerGPU(
            capLo: .zero,
            capWidth: .zero,
            varPerProb: .zero,
            c1Px: .zero,
            c2Px: .zero
        )
        var gpuLayers = [DyeCloudPreviewProxyLayerGPU](repeating: emptyLayer, count: DyeCloudGranularityCalibration.sublayerCount)
        for sl in 0..<layerCount {
            let lp = plan.layers[sl]
            gpuLayers[sl] = DyeCloudPreviewProxyLayerGPU(
                capLo: SIMD3<Float>(Float(lp.capLo.x), Float(lp.capLo.y), Float(lp.capLo.z)),
                capWidth: SIMD3<Float>(Float(lp.capWidth.x), Float(lp.capWidth.y), Float(lp.capWidth.z)),
                varPerProb: SIMD3<Float>(Float(lp.varPerProb.x), Float(lp.varPerProb.y), Float(lp.varPerProb.z)),
                c1Px: SIMD3<Float>(Float(lp.c1PxRGB.x), Float(lp.c1PxRGB.y), Float(lp.c1PxRGB.z)),
                c2Px: SIMD3<Float>(Float(lp.c2PxRGB.x), Float(lp.c2PxRGB.y), Float(lp.c2PxRGB.z))
            )
        }
        return DyeCloudPreviewProxyParamsGPU(
            layer0: gpuLayers[0],
            layer1: gpuLayers[1],
            layer2: gpuLayers[2],
            layer3: gpuLayers[3],
            layer4: gpuLayers[4],
            dirGamma: Float(plan.dirGamma),
            binomialResidual: Float(plan.binomialResidual),
            layerCount: UInt32(layerCount),
            seedSalt: seedSalt
        )
    }

    /// Executes `applyDyeCloudGrainGPU` on a uniform CMY optical-density patch and reads back
    /// the resulting film density map (OD units) for 48 µm circular-aperture RMS verification.
    internal func renderDyeCloudDensityPatch(
        profile: Profile,
        grain: GrainParams,
        dirCouplers: DirCouplersParams? = nil,
        receiver: GrainReceiver = GrainReceiver(),
        densityLevel: Float,
        pixelSizeUM: Double,
        width: Int,
        height: Int,
        seedSalt: UInt32 = 0,
        sizeSigmaLnR: Double = DyeCloudGranularityCalibration.defaultCloudSizeSigmaLnR
    ) throws -> ImageBuffer {
        let minCol = NanMath.nanMinAxis0(profile.data.densityCurves)
        let normalizedCurves = profile.data.densityCurves.map { row in
            [row[0] - minCol.x, row[1] - minCol.y, row[2] - minCol.z]
        }
        var uniformData = [Float](repeating: densityLevel, count: width * height * 3)
        var resultBuffer: ImageBuffer!
        try autoreleasepool {
            let batch = CommandBatch(commandQueue: commandQueue)
            let pool = TexturePool(device: device)
            defer {
                batch.cancelIfUncommitted()
                pool.releaseAll()
            }
            var texA = try makeTexture2D(width: width, height: height, format: .rgba32Float)
            var texB = try makeTexture2D(width: width, height: height, format: .rgba32Float)
            try uploadRGBBuffer(uniformData, to: texA, width: width, height: height, batch: batch)
            try applyDyeCloudGrainGPU(
                texA: &texA,
                texB: &texB,
                grain: grain,
                dirCouplers: dirCouplers,
                filmStock: profile.info.stock,
                normalizedCurves: normalizedCurves,
                densityCurvesLayers: profile.data.densityCurvesLayers,
                isPositive: profile.isPositive,
                pixelSizeUM: pixelSizeUM,
                seedSalt: seedSalt,
                receiver: receiver,
                sizeSigmaLnR: sizeSigmaLnR,
                width: width,
                height: height,
                format: .rgba32Float,
                batch: batch,
                pool: pool
            )
            let staging = try downloadRGBBuffer(from: texA, width: width, height: height, batch: batch)
            let count = width * height * 3
            let src = staging.contents().bindMemory(to: Float.self, capacity: count)
            let outputFloats = [Float](unsafeUninitializedCapacity: count) { dst, initialized in
                dst.baseAddress!.update(from: src, count: count)
                initialized = count
            }
            resultBuffer = ImageBuffer(width: width, height: height, channels: 3, data: outputFloats)
        }
        _ = uniformData.count
        return resultBuffer
    }

    /// Executes `applyDyeCloudGrainGPU` on a custom CMY optical-density buffer (e.g., step edge)
    /// for mean-preservation verification across density transitions.
    internal func renderDyeCloudCustomDensityPatch(
        profile: Profile,
        grain: GrainParams,
        dirCouplers: DirCouplersParams? = nil,
        densityData: [Float],
        pixelSizeUM: Double,
        width: Int,
        height: Int,
        seedSalt: UInt32 = 0,
        sizeSigmaLnR: Double = DyeCloudGranularityCalibration.defaultCloudSizeSigmaLnR
    ) throws -> ImageBuffer {
        let minCol = NanMath.nanMinAxis0(profile.data.densityCurves)
        let normalizedCurves = profile.data.densityCurves.map { row in
            [row[0] - minCol.x, row[1] - minCol.y, row[2] - minCol.z]
        }
        var resultBuffer: ImageBuffer!
        try autoreleasepool {
            let batch = CommandBatch(commandQueue: commandQueue)
            let pool = TexturePool(device: device)
            defer {
                batch.cancelIfUncommitted()
                pool.releaseAll()
            }
            var texA = try makeTexture2D(width: width, height: height, format: .rgba32Float)
            var texB = try makeTexture2D(width: width, height: height, format: .rgba32Float)
            try uploadRGBBuffer(densityData, to: texA, width: width, height: height, batch: batch)
            try applyDyeCloudGrainGPU(
                texA: &texA,
                texB: &texB,
                grain: grain,
                dirCouplers: dirCouplers,
                filmStock: profile.info.stock,
                normalizedCurves: normalizedCurves,
                densityCurvesLayers: profile.data.densityCurvesLayers,
                isPositive: profile.isPositive,
                pixelSizeUM: pixelSizeUM,
                seedSalt: seedSalt,
                sizeSigmaLnR: sizeSigmaLnR,
                width: width,
                height: height,
                format: .rgba32Float,
                batch: batch,
                pool: pool
            )
            let staging = try downloadRGBBuffer(from: texA, width: width, height: height, batch: batch)
            let count = width * height * 3
            let src = staging.contents().bindMemory(to: Float.self, capacity: count)
            let outputFloats = [Float](unsafeUninitializedCapacity: count) { dst, initialized in
                dst.baseAddress!.update(from: src, count: count)
                initialized = count
            }
            resultBuffer = ImageBuffer(width: width, height: height, channels: 3, data: outputFloats)
        }
        return resultBuffer
    }

    /// Executes the single-pass `applyDyeCloudPreviewProxyGPU` on a uniform CMY density patch
    /// for 1-pixel R/G/B RMS verification.
    internal func renderDyeCloudPreviewProxyPatch(
        profile: Profile,
        grain: GrainParams,
        dirCouplers: DirCouplersParams? = nil,
        receiver: GrainReceiver = GrainReceiver(),
        densityLevel: Float,
        pixelSizeUM: Double,
        width: Int,
        height: Int,
        seedSalt: UInt32 = 0
    ) throws -> ImageBuffer {
        let minCol = NanMath.nanMinAxis0(profile.data.densityCurves)
        let normalizedCurves = profile.data.densityCurves.map { row in
            [row[0] - minCol.x, row[1] - minCol.y, row[2] - minCol.z]
        }
        let uniformData = [Float](repeating: densityLevel, count: width * height * 3)
        var resultBuffer: ImageBuffer!
        try autoreleasepool {
            let batch = CommandBatch(commandQueue: commandQueue)
            defer { batch.cancelIfUncommitted() }
            var texA = try makeTexture2D(width: width, height: height, format: .rgba32Float)
            var texB = try makeTexture2D(width: width, height: height, format: .rgba32Float)
            try uploadRGBBuffer(uniformData, to: texA, width: width, height: height, batch: batch)
            try applyDyeCloudPreviewProxyGPU(
                texA: &texA,
                texB: &texB,
                grain: grain,
                dirCouplers: dirCouplers,
                filmStock: profile.info.stock,
                normalizedCurves: normalizedCurves,
                densityCurvesLayers: profile.data.densityCurvesLayers,
                isPositive: profile.isPositive,
                pixelSizeUM: pixelSizeUM,
                seedSalt: seedSalt,
                receiver: receiver,
                width: width,
                height: height,
                batch: batch
            )
            let staging = try downloadRGBBuffer(from: texA, width: width, height: height, batch: batch)
            let count = width * height * 3
            let src = staging.contents().bindMemory(to: Float.self, capacity: count)
            let outputFloats = [Float](unsafeUninitializedCapacity: count) { dst, initialized in
                dst.baseAddress!.update(from: src, count: count)
                initialized = count
            }
            resultBuffer = ImageBuffer(width: width, height: height, channels: 3, data: outputFloats)
        }
        return resultBuffer
    }
}

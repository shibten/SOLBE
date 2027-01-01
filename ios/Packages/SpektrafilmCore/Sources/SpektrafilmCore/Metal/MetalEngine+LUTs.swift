import Accelerate
import Foundation
import Metal
import simd

extension MetalEngine {
    // MARK: - Cached LUT Builders (GPU-Accelerated 3D LUT Baking)

    internal func buildSpectralLUT3DOnGPU(
        kernelName: String,
        steps: Int,
        dataMin: SIMD3<Double>,
        dataMax: SIMD3<Double>,
        channelDensity: [[Double]],
        baseDensity: [Double],
        illuminant: [Double],
        spectrumWeights: [[Double]],
        postScale: SIMD3<Double>,
        postBias: SIMD3<Double>
    ) throws -> MTLTexture {
        let wlCount = min(channelDensity.count, min(baseDensity.count, min(illuminant.count, spectrumWeights.count)))
        var cdBase = [SIMD4<Float>]()
        var weightedSpec = [SIMD4<Float>]()
        cdBase.reserveCapacity(wlCount)
        weightedSpec.reserveCapacity(wlCount)

        for wl in 0..<wlCount {
            let cd = channelDensity[wl]
            let bd = baseDensity[wl]
            let ill = illuminant[wl]
            let sw = spectrumWeights[wl]
            if cd.count < 3 || sw.count < 3 { continue }
            if cd[0].isNaN || cd[1].isNaN || cd[2].isNaN || bd.isNaN || ill.isNaN || sw[0].isNaN || sw[1].isNaN || sw[2].isNaN {
                continue
            }
            cdBase.append(SIMD4<Float>(Float(cd[0]), Float(cd[1]), Float(cd[2]), Float(bd)))
            weightedSpec.append(SIMD4<Float>(Float(ill * sw[0]), Float(ill * sw[1]), Float(ill * sw[2]), 0.0))
        }

        let validWlCount = cdBase.count
        if validWlCount == 0 {
            cdBase.append(.zero)
            weightedSpec.append(.zero)
        }

        let cdBytes = cdBase.count * MemoryLayout<SIMD4<Float>>.stride
        let wsBytes = weightedSpec.count * MemoryLayout<SIMD4<Float>>.stride
        guard let cdBuf = device.makeBuffer(bytes: cdBase, length: cdBytes, options: .storageModeShared),
              let wsBuf = device.makeBuffer(bytes: weightedSpec, length: wsBytes, options: .storageModeShared) else {
            throw MetalEngineError.bufferAllocationFailed(cdBytes + wsBytes)
        }

        let desc = MTLTextureDescriptor()
        desc.textureType = .type3D
        desc.pixelFormat = .rgba32Float
        desc.width = steps
        desc.height = steps
        desc.depth = steps
        desc.usage = [.shaderRead, .shaderWrite]
        desc.storageMode = .private
        guard let lutTex = device.makeTexture(descriptor: desc) else {
            throw MetalEngineError.textureAllocationFailed(steps, steps)
        }

        let denom = Double(max(steps - 1, 1))
        let delta = (dataMax - dataMin) / denom
        var lutParams = BuildLUT3DParamsGPU(
            dataMin: SIMD3<Float>(Float(dataMin.x), Float(dataMin.y), Float(dataMin.z)),
            stepDelta: SIMD3<Float>(Float(delta.x), Float(delta.y), Float(delta.z)),
            postScale: SIMD3<Float>(Float(postScale.x), Float(postScale.y), Float(postScale.z)),
            postBias: SIMD3<Float>(Float(postBias.x), Float(postBias.y), Float(postBias.z)),
            steps: UInt32(steps),
            wlCount: UInt32(validWlCount)
        )

        let pso = try pipeline(named: kernelName)
        guard let cmd = commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            throw MetalEngineError.commandBufferFailed("Failed to create command buffer for 3D LUT build")
        }
        enc.setComputePipelineState(pso)
        enc.setBuffer(cdBuf, offset: 0, index: 0)
        enc.setBuffer(wsBuf, offset: 0, index: 1)
        enc.setBytes(&lutParams, length: MemoryLayout<BuildLUT3DParamsGPU>.stride, index: 2)
        enc.setTexture(lutTex, index: 0)

        let tg = MTLSize(width: 4, height: 4, depth: 4)
        let groups = MTLSize(
            width: (steps + tg.width - 1) / tg.width,
            height: (steps + tg.height - 1) / tg.height,
            depth: (steps + tg.depth - 1) / tg.depth
        )
        enc.dispatchThreadgroups(groups, threadsPerThreadgroup: tg)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        if let err = cmd.error {
            throw MetalEngineError.fromCommandBufferError(err)
        }
        return lutTex
    }

    internal func getOrBuildTCLUTTexture(
        params: RuntimePhotoParams,
        sensitivity: [[Double]]
    ) throws -> (tex: MTLTexture, table: SpectralUpsampling.TCLookupTable) {
        let key = [
            params.film.info.stock,
            "\(params.camera.filterUV)",
            "\(params.camera.filterIR)",
            "\(params.settings.spectralGaussianBlur)",
            "\(params.settings.applyHanatos2025AdaptationWindow)",
            "\(params.settings.applyHanatos2025AdaptationSurface)",
            "\(params.io.inputGamutCompress)",
        ].joined(separator: "|")

        lock.lock()
        if cachedTCKey == key, let tex = cachedTCTexture, let tbl = cachedTCTable {
            lock.unlock()
            return (tex, tbl)
        }
        lock.unlock()

        let adaptation = params.film.hanatos2025Adaptation(
            spectralGaussianBlur: params.settings.spectralGaussianBlur,
            applyWindow: params.settings.applyHanatos2025AdaptationWindow,
            applySurface: params.settings.applyHanatos2025AdaptationSurface
        )
        let lut = SpectralUpsampling.computeHanatos2025TCLut(
            sensitivity: sensitivity,
            adaptation: adaptation,
            gamutCompress: params.io.inputGamutCompress
        )

        let w = lut.width
        let h = lut.height
        var rgba = [Float](repeating: 1.0, count: w * h * 4)
        for i in 0..<h {
            for j in 0..<w {
                let sBase = (i * w + j) * 3
                let dBase = (i * w + j) * 4
                rgba[dBase] = Float(lut.data[sBase])
                rgba[dBase + 1] = Float(lut.data[sBase + 1])
                rgba[dBase + 2] = Float(lut.data[sBase + 2])
            }
        }
        let tex = try makeTexture2D(width: w, height: h, format: .rgba32Float, storageMode: .shared)
        rgba.withUnsafeBytes { ptr in
            tex.replace(
                region: MTLRegionMake2D(0, 0, w, h),
                mipmapLevel: 0,
                withBytes: ptr.baseAddress!,
                bytesPerRow: w * 4 * MemoryLayout<Float>.stride
            )
        }

        lock.lock()
        cachedTCKey = key
        cachedTCTexture = tex
        cachedTCTable = lut
        lock.unlock()
        return (tex, lut)
    }

    internal func getOrBuildEnlargerLUTTexture(
        params: RuntimePhotoParams,
        steps: Int,
        enlargerService: EnlargerService,
        colorRefService: ColorReferenceService,
        sensitivity: [[Double]],
        cachedTCLut: SpectralUpsampling.TCLookupTable?
    ) throws -> (
        tex: MTLTexture,
        min: SIMD3<Double>,
        max: SIMD3<Double>,
        bwPrintingCorrection: Double,
        logRawBlack: DoubleImage?,
        logRawWhite: DoubleImage?
    ) {
        let lower = -params.filmRender.grain.densityMin
        let upper = NanMath.nanMaxAxis0(params.film.data.densityCurves)
        let pad = (upper - lower) * 0.5
        let dataMin = lower - pad
        let dataMax = upper + pad

        let key = [
            "steps:\(steps)",
            params.film.info.stock,
            params.print.info.stock,
            params.enlarger.illuminant,
            "\(params.enlarger.yFilterShift)",
            "\(params.enlarger.mFilterShift)",
            "\(params.enlarger.yFilterNeutral)",
            "\(params.enlarger.mFilterNeutral)",
            "\(params.enlarger.cFilterNeutral)",
            "\(params.enlarger.preflashExposure)",
            "\(params.enlarger.preflashYFilterShift)",
            "\(params.enlarger.preflashMFilterShift)",
            "\(params.enlarger.printExposureCompensation)",
            "\(params.enlarger.normalizePrintExposure)",
            "\(params.camera.exposureCompensationEV)",
            "\(params.filmRender.densityCurveGamma)",
            "\(dataMin)",
            "\(dataMax)",
            params.settings.rgbToRawMethod,
            "\(params.camera.filterUV)",
            "\(params.camera.filterIR)",
            "\(params.settings.spectralGaussianBlur)",
            "\(params.settings.applyHanatos2025AdaptationWindow)",
            "\(params.settings.applyHanatos2025AdaptationSurface)",
            "\(params.io.inputGamutCompress)",
            "\(params.scanner.autoLevels)",
            String(describing: params.scanner.blackLevelShift),
            String(describing: params.scanner.whiteLevelShift),
        ].joined(separator: "|")

        lock.lock()
        if cachedEnlargerKey == key, let tex = cachedEnlargerTexture {
            let bMin = cachedEnlargerMin
            let bMax = cachedEnlargerMax
            let bw = cachedBWPrintingCorrection
            let lrB = cachedLogRawPrintBlack
            let lrW = cachedLogRawPrintWhite
            lock.unlock()
            return (tex, bMin, bMax, bw, lrB, lrW)
        }
        lock.unlock()

        // Midgray balance for enlarger (reusing cachedTCLut so it takes < 0.1ms)
        let midgray = DoubleImage(width: 1, height: 1, channels: 3, data: [0.184, 0.184, 0.184])
        enlargerService.densitySpectralMidgray = simpleRGBToDensitySpectral(
            midgray,
            params: params,
            sensitivity: sensitivity,
            cachedTCLut: cachedTCLut
        )
        if params.enlarger.printExposureCompensation {
            let s = pow(2.0, params.camera.exposureCompensationEV)
            let midgrayComp = DoubleImage(width: 1, height: 1, channels: 3, data: [0.184 * s, 0.184 * s, 0.184 * s])
            enlargerService.densitySpectralMidgrayComp = simpleRGBToDensitySpectral(
                midgrayComp,
                params: params,
                sensitivity: sensitivity,
                cachedTCLut: cachedTCLut
            )
        }

        let setup = computeEnlargerSpectralSetup(params: params, enlargerService: enlargerService)
        let filmBlack = DoubleImage(
            width: 1,
            height: 1,
            channels: 3,
            data: [
                -params.filmRender.grain.densityMin.x,
                -params.filmRender.grain.densityMin.y,
                -params.filmRender.grain.densityMin.z,
            ]
        )
        let filmWhite = DoubleImage(width: 1, height: 1, channels: 3, data: [upper.x, upper.y, upper.z])
        let lrBlack = evaluateEnlargerSpectralCPU(filmBlack, setup: setup)
        let lrWhite = evaluateEnlargerSpectralCPU(filmWhite, setup: setup)
        colorRefService.logRawPrintBlack = lrBlack
        colorRefService.logRawPrintWhite = lrWhite
        let bwPrinting = colorRefService.blackWhitePrintingExposureCorrection()

        // Bake N^3 enlarger 3D LUT directly on GPU (< 1ms)
        let tex = try buildSpectralLUT3DOnGPU(
            kernelName: "build_enlarger_3d_lut_kernel",
            steps: 2 * steps - 1,
            dataMin: dataMin,
            dataMax: dataMax,
            channelDensity: setup.channelDensity,
            baseDensity: setup.baseDensity,
            illuminant: setup.printIlluminant,
            spectrumWeights: setup.printSensitivity,
            postScale: SIMD3<Double>(repeating: setup.expFactorMidgray),
            postBias: setup.rawPreflash
        )

        lock.lock()
        cachedEnlargerKey = key
        cachedEnlargerTexture = tex
        cachedEnlargerMin = dataMin
        cachedEnlargerMax = dataMax
        cachedBWPrintingCorrection = bwPrinting
        cachedLogRawPrintBlack = lrBlack
        cachedLogRawPrintWhite = lrWhite
        lock.unlock()
        return (tex, dataMin, dataMax, bwPrinting, lrBlack, lrWhite)
    }

    internal func getOrBuildScannerLUTTexture(
        params: RuntimePhotoParams,
        steps: Int,
        scanProfile: Profile,
        scanIlluminant: [Double],
        cmfs: [[Double]],
        invScanNorm: Double,
        colorRefService: ColorReferenceService,
        cmyToLogXYZFn: (DoubleImage) -> DoubleImage,
        illuminantXY: SIMD2<Double>,
        bakeRGBAndGamutInLUT: Bool
    ) throws -> (tex: MTLTexture, min: SIMD3<Double>, max: SIMD3<Double>) {
        let dataMin: SIMD3<Double>
        let dataMax: SIMD3<Double>
        if params.io.scanFilm {
            let lower = -params.filmRender.grain.densityMin
            let upper = NanMath.nanMaxAxis0(params.film.data.densityCurves)
            let pad = (upper - lower) * 0.5
            dataMin = lower - pad
            dataMax = upper + pad
        } else {
            dataMin = NanMath.nanMinAxis0(params.print.data.densityCurves)
            dataMax = NanMath.nanMaxAxis0(params.print.data.densityCurves)
        }

        let key: String
        if bakeRGBAndGamutInLUT {
            key = [
                "steps:\(steps)",
                "\(params.io.scanFilm)",
                params.film.info.stock,
                params.print.info.stock,
                "\(dataMin)",
                "\(dataMax)",
                "\(params.scanner.autoLevels)",
                String(describing: params.scanner.blackLevelShift),
                String(describing: params.scanner.whiteLevelShift),
                "\(params.enlarger.yFilterShift)",
                "\(params.enlarger.mFilterShift)",
                "\(params.enlarger.yFilterNeutral)",
                "\(params.enlarger.mFilterNeutral)",
                "\(params.enlarger.cFilterNeutral)",
                "\(params.enlarger.illuminant)",
                "\(params.enlarger.preflashExposure)",
                "\(params.enlarger.preflashYFilterShift)",
                "\(params.enlarger.preflashMFilterShift)",
                "\(params.enlarger.printExposureCompensation)",
                "\(params.enlarger.normalizePrintExposure)",
                "\(params.camera.exposureCompensationEV)",
                "\(params.filmRender.densityCurveGamma)",
                params.settings.rgbToRawMethod,
                "\(params.camera.filterUV)",
                "\(params.camera.filterIR)",
                "\(params.io.inputGamutCompress)",
                "true",
                params.io.outputColorSpace,
                "\(params.io.outputGamutCompress)",
            ].joined(separator: "|")
        } else {
            key = [
                "steps:\(steps)",
                "\(params.io.scanFilm)",
                params.scanner.scannerModel.rawValue,
                params.film.info.stock,
                params.print.info.stock,
                "\(dataMin)",
                "\(dataMax)",
                "log_xyz",
            ].joined(separator: "|")
        }

        lock.lock()
        if cachedScannerKey == key, let tex = cachedScannerTexture {
            let bMin = cachedScannerMin
            let bMax = cachedScannerMax
            lock.unlock()
            return (tex, bMin, bMax)
        }
        lock.unlock()

        let tex: MTLTexture
        if !bakeRGBAndGamutInLUT {
            let isDigitalScan = params.io.scanFilm
            let lutIllu: [Double]
            let lutWeights: [[Double]]
            let lutScale: SIMD3<Double>
            if isDigitalScan {
                let spec = ScannerProfileSpec.spec(for: params.scanner.scannerModel)
                let wls = SpectralTables.shared.wavelengths
                let spectral = spec.spectralWeights(wavelengths: wls)
                lutIllu = [Double](repeating: 1.0, count: wls.count)
                lutWeights = spectral.weights
                lutScale = spectral.invNorm
            } else {
                lutIllu = scanIlluminant
                lutWeights = cmfs
                lutScale = SIMD3<Double>(repeating: invScanNorm)
            }
            tex = try buildSpectralLUT3DOnGPU(
                kernelName: "build_scanner_3d_lut_kernel",
                steps: isDigitalScan ? 2 * steps - 1 : steps,
                dataMin: dataMin,
                dataMax: dataMax,
                channelDensity: scanProfile.data.channelDensity,
                baseDensity: scanProfile.data.baseDensity,
                illuminant: lutIllu,
                spectrumWeights: lutWeights,
                postScale: lutScale,
                postBias: .zero
            )
        } else {
            // Parallelized CPU 3D LUT evaluation for CPU-only gamut modes (jzazbz / cam16ucs without glare)
            let denom = Double(max(steps - 1, 1))
            let sliceLock = NSLock()
            var slices = [[Double]](repeating: [], count: steps)

            DispatchQueue.concurrentPerform(iterations: steps) { k in
                let zb = dataMin.z + (dataMax.z - dataMin.z) * Double(k) / denom
                var sliceGrid = [Double](repeating: 0.0, count: steps * steps * 3)
                for j in 0..<steps {
                    let yg = dataMin.y + (dataMax.y - dataMin.y) * Double(j) / denom
                    for i in 0..<steps {
                        let xr = dataMin.x + (dataMax.x - dataMin.x) * Double(i) / denom
                        let base = (j * steps + i) * 3
                        sliceGrid[base] = xr
                        sliceGrid[base + 1] = yg
                        sliceGrid[base + 2] = zb
                    }
                }
                let sliceImg = DoubleImage(width: steps, height: steps, channels: 3, data: sliceGrid)
                let logXYZ = cmyToLogXYZFn(sliceImg)
                let xyzData = logXYZ.data.map { pow(10.0, $0) }
                var xyzImg = DoubleImage(width: steps, height: steps, channels: 3, data: xyzData)
                xyzImg = colorRefService.blackWhiteXYZCorrection(xyzImg)
                let rgbRaw = ColorSpace.xyzToRGB(
                    xyzImg.data,
                    colorSpace: params.io.outputColorSpace,
                    illuminantXY: illuminantXY,
                    transform: .cat02,
                    applyCCTFEncoding: false
                )
                let compressed = GamutCompression.compressRGB(
                    rgbRaw,
                    spec: params.io.outputGamutCompress,
                    outputColorSpace: params.io.outputColorSpace
                )
                sliceLock.lock()
                slices[k] = compressed
                sliceLock.unlock()
            }

            var outData: [Double] = []
            outData.reserveCapacity(steps * steps * steps * 3)
            for k in 0..<steps {
                outData.append(contentsOf: slices[k])
            }
            tex = try uploadLUT3DTexture(data: outData, steps: steps)
        }

        lock.lock()
        cachedScannerKey = key
        cachedScannerTexture = tex
        cachedScannerMin = dataMin
        cachedScannerMax = dataMax
        lock.unlock()
        return (tex, dataMin, dataMax)
    }

    internal func getOrBuildCMaxTexture(algorithm: String, outputColorSpace: String) throws -> MTLTexture {
        let key = "\(algorithm)|\(outputColorSpace)"
        lock.lock()
        if cachedCMaxKey == key, let tex = cachedCMaxTexture {
            lock.unlock()
            return tex
        }
        lock.unlock()

        let grid = GamutCompression.outputCMaxTableFloat(
            space: algorithm,
            outputColorSpace: outputColorSpace
        )
        let tex = try makeTexture2D(width: grid.nH, height: grid.nL, format: .r32Float, storageMode: .shared)
        grid.values.withUnsafeBytes { ptr in
            tex.replace(
                region: MTLRegionMake2D(0, 0, grid.nH, grid.nL),
                mipmapLevel: 0,
                withBytes: ptr.baseAddress!,
                bytesPerRow: grid.nH * MemoryLayout<Float>.stride
            )
        }

        lock.lock()
        cachedCMaxKey = key
        cachedCMaxTexture = tex
        lock.unlock()
        return tex
    }

    // MARK: - Spectral Helpers

    internal struct EnlargerSpectralSetup {
        let channelDensity: [[Double]]
        let baseDensity: [Double]
        let printIlluminant: [Double]
        let printSensitivity: [[Double]]
        let expFactorMidgray: Double
        let rawPreflash: SIMD3<Double>
    }

    internal func computeEnlargerSpectralSetup(
        params: RuntimePhotoParams,
        enlargerService: EnlargerService
    ) -> EnlargerSpectralSetup {
        let printSens = params.print.data.logSensitivity.map { row in
            row.map { v in
                let val = pow(10.0, v)
                return val.isNaN ? 0.0 : val
            }
        }
        let sourceIllum = Illuminants.standardIlluminant(params.enlarger.illuminant)
        let printIllum = enlargerService.enlargerFilteredIlluminant(sourceIllum)
        let wlCount = sourceIllum.count

        func exposureFactor(_ densitySpectralMidgray: [Double]) -> Double {
            let light = Develop.densityToLight(spectralDensity: densitySpectralMidgray, light: printIllum, wavelengthCount: wlCount)
            var raw = SIMD3<Double>.zero
            for wl in 0..<wlCount {
                let lv = light[wl]
                raw.x += lv * printSens[wl][0]
                raw.y += lv * printSens[wl][1]
                raw.z += lv * printSens[wl][2]
            }
            let r = max(raw.x, 1e-10), g = max(raw.y, 1e-10), b = max(raw.z, 1e-10)
            let geomean = exp((log(r) + log(g) + log(b)) / 3.0)
            return 1.0 / geomean
        }

        let fMid = enlargerService.densitySpectralMidgray.map(exposureFactor) ?? 1.0
        let fComp = enlargerService.densitySpectralMidgrayComp.map(exposureFactor) ?? 1.0
        let expFactorMidgray: Double
        if params.enlarger.printExposureCompensation && !params.enlarger.normalizePrintExposure {
            expFactorMidgray = fComp / fMid
        } else if params.enlarger.normalizePrintExposure && params.enlarger.printExposureCompensation {
            expFactorMidgray = fComp
        } else if params.enlarger.normalizePrintExposure && !params.enlarger.printExposureCompensation {
            expFactorMidgray = fMid
        } else {
            expFactorMidgray = 1.0
        }

        var rawPreflash = SIMD3<Double>.zero
        if params.enlarger.preflashExposure > 0.0 {
            let preIllum = enlargerService.preflashFilteredIlluminant(sourceIllum)
            let lightPre = Develop.densityToLight(
                spectralDensity: params.film.data.baseDensity,
                light: preIllum,
                wavelengthCount: wlCount
            )
            for wl in 0..<wlCount {
                let lv = lightPre[wl]
                rawPreflash.x += lv * printSens[wl][0]
                rawPreflash.y += lv * printSens[wl][1]
                rawPreflash.z += lv * printSens[wl][2]
            }
            rawPreflash *= params.enlarger.preflashExposure
        }

        return EnlargerSpectralSetup(
            channelDensity: params.film.data.channelDensity,
            baseDensity: params.film.data.baseDensity,
            printIlluminant: printIllum,
            printSensitivity: printSens,
            expFactorMidgray: expFactorMidgray,
            rawPreflash: rawPreflash
        )
    }

    internal func evaluateEnlargerSpectralCPU(_ cmyFilm: DoubleImage, setup: EnlargerSpectralSetup) -> DoubleImage {
        let wlCount = setup.printIlluminant.count
        let spectral = Develop.computeDensitySpectral(
            channelDensity: setup.channelDensity,
            densityCMY: cmyFilm,
            baseDensity: setup.baseDensity
        )
        let light = Develop.densityToLight(spectralDensity: spectral, light: setup.printIlluminant, wavelengthCount: wlCount)
        let nPix = cmyFilm.pixelCount
        var out = [Double](repeating: 0.0, count: nPix * 3)
        for p in 0..<nPix {
            let lBase = p * wlCount
            var rx = 0.0, ry = 0.0, rz = 0.0
            for wl in 0..<wlCount {
                let lv = light[lBase + wl]
                rx += lv * setup.printSensitivity[wl][0]
                ry += lv * setup.printSensitivity[wl][1]
                rz += lv * setup.printSensitivity[wl][2]
            }
            rx = rx * setup.expFactorMidgray + setup.rawPreflash.x
            ry = ry * setup.expFactorMidgray + setup.rawPreflash.y
            rz = rz * setup.expFactorMidgray + setup.rawPreflash.z
            let oBase = p * 3
            out[oBase] = log10(max(rx, 0.0) + 1e-10)
            out[oBase + 1] = log10(max(ry, 0.0) + 1e-10)
            out[oBase + 2] = log10(max(rz, 0.0) + 1e-10)
        }
        return DoubleImage(width: cmyFilm.width, height: cmyFilm.height, channels: 3, data: out)
    }

    internal func computeEffectiveSensitivity(params: RuntimePhotoParams) -> [[Double]] {
        var sens = params.film.data.logSensitivity.map { row in
            row.map { v in
                let val = pow(10.0, v)
                return val.isNaN ? 0.0 : val
            }
        }
        if params.camera.filterUV.x > 0.0 || params.camera.filterIR.x > 0.0 {
            let illu = Illuminants.standardIlluminant(params.film.info.referenceIlluminant)
            let wl = SpectralTables.shared.wavelengths
            let ampUV = min(max(params.camera.filterUV.x, 0.0), 1.0)
            let wlUV = params.camera.filterUV.y
            let widthUV = params.camera.filterUV.z
            let ampIR = min(max(params.camera.filterIR.x, 0.0), 1.0)
            let wlIR = params.camera.filterIR.y
            let widthIR = params.camera.filterIR.z

            var bp = [Double](repeating: 1.0, count: wl.count)
            for i in 0..<wl.count {
                let fUV = 1.0 - ampUV + ampUV * (0.5 * erf((wl[i] - wlUV) / widthUV) + 0.5)
                let fIR = 1.0 - ampIR + ampIR * (0.5 * erf((wl[i] - wlIR) / (-widthIR)) + 0.5)
                bp[i] = fUV * fIR
            }
            var num = SIMD3<Double>.zero
            var den = SIMD3<Double>.zero
            for i in 0..<min(wl.count, sens.count) {
                for c in 0..<3 {
                    num[c] += sens[i][c] * bp[i] * illu[i]
                    den[c] += sens[i][c] * illu[i]
                }
            }
            let norm = SIMD3<Double>(
                den.x != 0.0 ? num.x / den.x : 1.0,
                den.y != 0.0 ? num.y / den.y : 1.0,
                den.z != 0.0 ? num.z / den.z : 1.0
            )
            for i in 0..<min(wl.count, sens.count) {
                for c in 0..<3 {
                    sens[i][c] *= bp[i] / norm[c]
                }
            }
        }
        return sens
    }

    internal func computeMallett2019Matrix(
        sensitivity: [[Double]],
        inputColorSpace: String,
        referenceIlluminant: String
    ) -> Mat3x3 {
        let illu = Illuminants.standardIlluminant(referenceIlluminant)
        let basis = SpectralTables.shared.mallett2019Basis
        let wlCount = min(illu.count, min(basis.count, sensitivity.count))

        var m0 = SIMD3<Double>.zero
        var m1 = SIMD3<Double>.zero
        var m2 = SIMD3<Double>.zero
        var midgrayG = 0.0

        for wl in 0..<wlCount {
            let iw = illu[wl]
            let b0 = basis[wl][0] * iw
            let b1 = basis[wl][1] * iw
            let b2 = basis[wl][2] * iw
            let s0 = sensitivity[wl][0]
            let s1 = sensitivity[wl][1]
            let s2 = sensitivity[wl][2]
            m0.x += b0 * s0; m0.y += b1 * s0; m0.z += b2 * s0
            m1.x += b0 * s1; m1.y += b1 * s1; m1.z += b2 * s1
            m2.x += b0 * s2; m2.y += b1 * s2; m2.z += b2 * s2
            midgrayG += iw * 0.184 * s1
        }
        let invMidG = midgrayG != 0.0 ? (1.0 / midgrayG) : 1.0
        let rawMatrix = Mat3x3(m0 * invMidG, m1 * invMidG, m2 * invMidG)
        let csToSRGB = ColorSpace.rgbToRGBMatrix(from: inputColorSpace, to: "sRGB", transform: .cat02)
        return rawMatrix.multiply(csToSRGB)
    }

    internal func simpleRGBToDensitySpectral(
        _ rgb: DoubleImage,
        params: RuntimePhotoParams,
        sensitivity: [[Double]],
        cachedTCLut: SpectralUpsampling.TCLookupTable? = nil
    ) -> [Double] {
        let raw: DoubleImage
        if params.settings.rgbToRawMethod == "hanatos2025" {
            let tcLut: SpectralUpsampling.TCLookupTable
            if let cachedTCLut {
                tcLut = cachedTCLut
            } else {
                let adaptation = params.film.hanatos2025Adaptation(
                    spectralGaussianBlur: params.settings.spectralGaussianBlur,
                    applyWindow: params.settings.applyHanatos2025AdaptationWindow,
                    applySurface: params.settings.applyHanatos2025AdaptationSurface
                )
                tcLut = SpectralUpsampling.computeHanatos2025TCLut(
                    sensitivity: sensitivity,
                    adaptation: adaptation,
                    gamutCompress: params.io.inputGamutCompress
                )
            }
            raw = SpectralUpsampling.rgbToRawHanatos2025(
                rgb,
                sensitivity: sensitivity,
                colorSpace: "sRGB",
                applyCCTFDecoding: false,
                referenceIlluminant: params.film.info.referenceIlluminant,
                tcLut: tcLut
            )
        } else {
            raw = SpectralUpsampling.rgbToRawMallett2019(
                rgb,
                sensitivity: sensitivity,
                colorSpace: "sRGB",
                applyCCTFDecoding: false,
                referenceIlluminant: params.film.info.referenceIlluminant
            )
        }
        let logRaw = DoubleImage(
            width: raw.width,
            height: raw.height,
            channels: 3,
            data: raw.data.map { log10($0 + 1e-10) }
        )
        let densityCMY = Develop.developSimple(
            logRaw: logRaw,
            logExposure: params.film.data.logExposure,
            densityCurves: params.film.data.densityCurves,
            gammaFactor: params.filmRender.densityCurveGamma
        )
        return Develop.computeDensitySpectral(
            channelDensity: params.film.data.channelDensity,
            densityCMY: densityCMY,
            baseDensity: params.film.data.baseDensity
        )
    }

}

import Foundation
import simd

// Compose aperture integration and reconstruction into one sparse filter per axis.
// The native frame spans the same field as the output. Only the sample count is rounded.
struct ScannerSamplingAxis {
    var offsets: [UInt32] = [0]
    var taps: [SIMD2<Float>] = [] // source index and weight, also consumed by Metal

    init?(length: Int, pitchPixels: Double, circular: Bool) {
        guard length > 1, pitchPixels > 0 else { return nil }
        let count = max(1, Int((Double(length) / pitchPixels).rounded()))
        guard count != length else { return nil }
        let step = Double(length) / Double(count)
        for x in 0..<length {
            var weights: [Int: Double] = [:]
            func add(_ index: Int, _ weight: Double) {
                weights[min(max(index, 0), length - 1), default: 0] += weight
            }
            func sample(_ cell: Int, _ weight: Double) {
                let left = Double(min(max(cell, 0), count - 1)) * step
                if circular {
                    // The drum spot has already been integrated in the optical PSF.
                    let center = left + (step - 1) / 2
                    if step < 1 {
                        add(Int(floor(left + step / 2)), weight)
                        return
                    }
                    let i = Int(floor(center))
                    let f = center - Double(i)
                    add(i, weight * (1 - f))
                    add(i + 1, weight * f)
                } else {
                    let right = left + step
                    for i in Int(floor(left))..<Int(ceil(right)) {
                        let overlap = min(right, Double(i + 1)) - max(left, Double(i))
                        add(i, weight * overlap / step)
                    }
                }
            }
            if step > 1 {
                // Reconstruct between the two native sample centers.
                let u = (Double(x) + 0.5) / step - 0.5
                let i = Int(floor(u))
                let f = u - Double(i)
                sample(i, 1 - f)
                sample(i + 1, f)
            } else {
                // Integrate all native cells covered by this coarser output pixel.
                let lo = Double(x), hi = lo + 1
                for i in Int(floor(lo / step))..<Int(ceil(hi / step)) {
                    let overlap = min(hi, Double(i + 1) * step) - max(lo, Double(i) * step)
                    if overlap > 0 { sample(i, overlap) }
                }
            }
            for i in weights.keys.sorted() {
                taps.append(SIMD2(Float(i), Float(weights[i]!)))
            }
            offsets.append(UInt32(taps.count))
        }
    }

    func apply(_ image: DoubleImage, horizontal: Bool) -> DoubleImage {
        var out = DoubleImage(width: image.width, height: image.height)
        for y in 0..<image.height {
            for x in 0..<image.width {
                let i = horizontal ? x : y
                let dst = (y * image.width + x) * 3
                var value = SIMD3<Double>.zero
                for j in Int(offsets[i])..<Int(offsets[i + 1]) {
                    let tap = taps[j]
                    let src = dst + (Int(tap.x) - i) * (horizontal ? 3 : image.width * 3)
                    value += SIMD3(image.data[src], image.data[src + 1], image.data[src + 2]) * Double(tap.y)
                }
                for ch in 0..<3 { out.data[dst + ch] = value[ch] }
            }
        }
        return out
    }
}

public final class ScanningStage {
    private(set) var levelEndpoints: ScannerLevelEndpoints?
    private let film: Profile
    private let filmRender: FilmRenderingParams
    private let printProfile: Profile
    private let printRender: PrintRenderingParams
    private let scanner: ScannerParams
    private let camera: CameraParams
    private let io: IOParams
    private let settings: SettingsParams
    private let lutService: SpectralLUTService
    private let enlargerService: EnlargerService?
    private let resizeService: ResizingService
    private let colorReferenceService: ColorReferenceService

    public let cmyToLogXYZ: (DoubleImage) -> DoubleImage

    public init(
        film: Profile,
        filmRender: FilmRenderingParams,
        printProfile: Profile,
        printRender: PrintRenderingParams,
        scanner: ScannerParams,
        camera: CameraParams,
        io: IOParams,
        settings: SettingsParams,
        lutService: SpectralLUTService,
        enlargerService: EnlargerService? = nil,
        resizeService: ResizingService,
        colorReferenceService: ColorReferenceService
    ) {
        self.film = film
        self.filmRender = filmRender
        self.printProfile = printProfile
        self.printRender = printRender
        self.scanner = scanner
        self.camera = camera
        self.io = io
        self.settings = settings
        self.lutService = lutService
        self.enlargerService = enlargerService
        self.resizeService = resizeService
        self.colorReferenceService = colorReferenceService

        let channelDensity = io.scanFilm ? film.data.channelDensity : printProfile.data.channelDensity
        let baseDensity = io.scanFilm ? film.data.baseDensity : printProfile.data.baseDensity
        let scanIlluName = io.scanFilm ? film.info.viewingIlluminant : printProfile.info.viewingIlluminant
        let scanIlluminant = Illuminants.standardIlluminant(scanIlluName)
        let cmfs = SpectralTables.shared.cmfsCIE1931_2Deg
        let wlCount = min(scanIlluminant.count, cmfs.count)

        var normalization = 0.0
        for wl in 0..<wlCount {
            normalization += scanIlluminant[wl] * cmfs[wl][1]
        }
        let invNorm = normalization != 0.0 ? (1.0 / normalization) : 1.0

        self.cmyToLogXYZ = { densityCMY in
            let n = densityCMY.pixelCount
            var out = [Double](repeating: 0.0, count: n * 3)
            for p in 0..<n {
                let base = p * 3
                let c = densityCMY.data[base]
                let m = densityCMY.data[base + 1]
                let y = densityCMY.data[base + 2]
                var X = 0.0, Y = 0.0, Z = 0.0
                for wl in 0..<wlCount {
                    let cd = channelDensity[wl]
                    let d = c * cd[0] + m * cd[1] + y * cd[2] + baseDensity[wl]
                    let light = pow(10.0, -d) * scanIlluminant[wl]
                    if !light.isNaN {
                        let cmf = cmfs[wl]
                        X += light * cmf[0]
                        Y += light * cmf[1]
                        Z += light * cmf[2]
                    }
                }
                out[base]     = log10(max(X * invNorm, 0.0) + 1e-10)
                out[base + 1] = log10(max(Y * invNorm, 0.0) + 1e-10)
                out[base + 2] = log10(max(Z * invNorm, 0.0) + 1e-10)
            }
            return DoubleImage(width: densityCMY.width, height: densityCMY.height, channels: 3, data: out)
        }

        colorReferenceService.cmyToLogXYZ = self.cmyToLogXYZ
    }

    public func scan(_ densityChannels: DoubleImage) -> DoubleImage {
        if io.scanFilm {
            return digitalScan(densityChannels)
        }
        levelEndpoints = colorReferenceService.printEndpoints()
        var rgb = densityToRGB(densityChannels, useLUT: settings.useScannerLUT)
        rgb = applyBlurAndUnsharp(rgb)
        if io.outputCCTFEncoding {
            CCTF.encodeBuffer(&rgb.data, colorSpace: io.outputColorSpace)
        }
        return rgb
    }

    static func balanceScan(
        _ v: SIMD3<Double>, tone: (gamma: Double, dMax: Double, strength: Double),
        scale: Double, offset: Double, labColor: Bool
    ) -> SIMD3<Double> {
        let f0 = ScannerAutoBalance.applyToneCurve(v, gamma: tone.gamma, dMax: tone.dMax, strength: tone.strength)
        let original = (f0 * scale + offset).clamped(lowerBound: .zero, upperBound: .init(repeating: 16))
        guard labColor else { return original }

        let luma = SIMD3(0.2126, 0.7152, 0.0722)
        let y = dot(original, luma)
        let m = ScannerProfileSpec.labRows
        let u = log10(simd_max(v, SIMD3(repeating: 1e-6)) / 0.184)
        let t = pow(SIMD3(repeating: 10.0), SIMD3(dot(m[3], u), dot(m[4], u), dot(m[5], u)))
        let w = 0.184 * simd_max(SIMD3(dot(m[0], t), dot(m[1], t), dot(m[2], t)), SIMD3(repeating: 1e-7))
        var f = ScannerAutoBalance.applyToneCurve(w, gamma: tone.gamma,
            dMax: tone.dMax * ScannerProfileSpec.labDMaxScale, strength: tone.strength)
        f *= dot(f0, luma) / max(dot(f, luma), 1e-9)
        var c = (f - dot(f, luma)) * max(scale, 0)
        let d = -c.min() / max(y, 1e-9)
        if d > 0.8 {
            c *= (0.8 + 0.2 * (1 - exp(-(d - 0.8) / 0.2))) / d
        }
        return (y + c).clamped(lowerBound: .zero, upperBound: .init(repeating: 16))
    }

    private func digitalScan(_ densityChannels: DoubleImage) -> DoubleImage {
        let spec = ScannerProfileSpec.spec(for: scanner.scannerModel)
        let wls = SpectralTables.shared.wavelengths
        let cd = film.data.channelDensity
        let bd = film.data.baseDensity
        let wlCount = min(wls.count, min(cd.count, bd.count))
        let spectral = spec.spectralWeights(wavelengths: wls)
        let wMat = spectral.weights
        let invNorm = spectral.invNorm

        let n = densityChannels.pixelCount
        var linT = [Double](repeating: 0.0, count: n * 3)
        for p in 0..<n {
            let b = p * 3
            let c = densityChannels.data[b]
            let m = densityChannels.data[b + 1]
            let y = densityChannels.data[b + 2]
            var acc = SIMD3<Double>.zero
            for wl in 0..<wlCount {
                let d = c * cd[wl][0] + m * cd[wl][1] + y * cd[wl][2] + bd[wl]
                let t = pow(10.0, -d)
                if t.isFinite {
                    acc.x += t * wMat[wl][0]
                    acc.y += t * wMat[wl][1]
                    acc.z += t * wMat[wl][2]
                }
            }
            linT[b] = max(acc.x * invNorm.x, 0.0)
            linT[b + 1] = max(acc.y * invNorm.y, 0.0)
            linT[b + 2] = max(acc.z * invNorm.z, 0.0)
        }
        var imgT = DoubleImage(width: densityChannels.width, height: densityChannels.height, channels: 3, data: linT)
        let effBlurUM = spec.effectiveOpticalBlurUM(
            lensBlurOverrideUM: scanner.lensBlurUM,
            filmFormatMM: camera.filmFormatMM
        )
        let effBlurPx = effBlurUM / max(resizeService.pixelSizeUM, 1e-6)
        if effBlurPx > 0.05 {
            imgT = Diffusion.applyGaussianBlurUM(imgT, sigmaUM: effBlurUM, pixelSizeUM: resizeService.pixelSizeUM)
        }

        let pitch = spec.nativePitchUM(forFilmFormatMM: camera.filmFormatMM) / max(resizeService.pixelSizeUM, 1e-6)
        for horizontal in [true, false] {
            let length = horizontal ? imgT.width : imgT.height
            if let axis = ScannerSamplingAxis(length: length, pitchPixels: pitch, circular: spec.isCircularAperture) {
                imgT = axis.apply(imgT, horizontal: horizontal)
            }
        }

        let bdVec = film.isPositive ? SIMD3<Double>.zero : spec.spectralMidgrayReferenceDensity(
            midgraySpectralDensity: enlargerService?.densitySpectralMidgray ?? bd,
            wavelengths: wls
        )
        let invGamma = scanner.inverseGamma(film: film)

        // Match GPU order: box-downsample linear T first, then apply nonlinear inversion on the proxy.
        var bal: (gain: SIMD3<Double>, offset: SIMD3<Double>) = (
            SIMD3<Double>(repeating: 1.0),
            SIMD3<Double>(repeating: 0.0)
        )
        if !film.isPositive && spec.autoBalanceStrength > 0.0 {
            let maxSide = ScannerAutoBalance.proxyMaxSide
            let scale = min(1.0, Double(maxSide) / Double(max(max(imgT.width, imgT.height), 1)))
            let pW = max(1, Int((Double(imgT.width) * scale).rounded()))
            let pH = max(1, Int((Double(imgT.height) * scale).rounded()))
            var proxy = [Float](repeating: 0.0, count: pW * pH * 3)
            for py in 0..<pH {
                let y0 = (py * imgT.height) / pH
                let y1 = max(y0 + 1, ((py + 1) * imgT.height) / pH)
                for px in 0..<pW {
                    let x0 = (px * imgT.width) / pW
                    let x1 = max(x0 + 1, ((px + 1) * imgT.width) / pW)
                    var acc = SIMD3<Double>.zero
                    var cnt = 0.0
                    for y in y0..<min(y1, imgT.height) {
                        for x in x0..<min(x1, imgT.width) {
                            let b = (y * imgT.width + x) * 3
                            acc.x += imgT.data[b]
                            acc.y += imgT.data[b + 1]
                            acc.z += imgT.data[b + 2]
                            cnt += 1.0
                        }
                    }
                    let invC = cnt > 0.0 ? (1.0 / cnt) : 1.0
                    let avgT = acc * invC
                    let u = ScannerAutoBalance.transmittanceToUnbalancedLinear(
                        avgT,
                        baseDensity: bdVec,
                        spec: spec,
                        invGamma: invGamma,
                        isPositive: film.isPositive
                    )
                    let pb = (py * pW + px) * 3
                    proxy[pb] = Float(u.x)
                    proxy[pb + 1] = Float(u.y)
                    proxy[pb + 2] = Float(u.z)
                }
            }
            bal = ScannerAutoBalance.computeGainOffset(
                linearRGBProxy: proxy,
                channelCount: 3,
                strength: spec.autoBalanceStrength
            )
        }
        let tone = ScannerAutoBalance.resolvedToneCurveParams(
            spec: spec,
            toneContrast: scanner.toneContrast,
            isPositive: film.isPositive
        )
        let endpoints = spec.endpointDensities(film: film)
        let bwAdjusted = ScannerAutoBalance.applyBlackWhiteLevels(
            balanceGain: bal.gain,
            balanceOffset: bal.offset,
            scanner: scanner,
            baseDensity: bdVec,
            filmBaseBandDensity: endpoints.base,
            filmMaxBandDensity: endpoints.maximum,
            spec: spec,
            invGamma: invGamma,
            isPositive: film.isPositive,
            toneGamma: tone.gamma,
            toneDMax: tone.dMax,
            toneStrength: tone.strength
        )
        levelEndpoints = bwAdjusted.endpoints

        let colorGain = enlargerService.map {
            ScannerAutoBalance.colorShiftGain(
                enlarger: $0.enlarger, spec: spec, invGamma: invGamma, isPositive: film.isPositive
            )
        } ?? SIMD3<Double>(repeating: 1.0)
        let labColor = spec.usesLabColor(film: film)
        var balanced = [Double](repeating: 0.0, count: n * 3)
        for p in 0..<n {
            let b = p * 3
            let u = ScannerAutoBalance.transmittanceToUnbalancedLinear(
                SIMD3<Double>(imgT.data[b], imgT.data[b + 1], imgT.data[b + 2]),
                baseDensity: bdVec,
                spec: spec,
                invGamma: invGamma,
                isPositive: film.isPositive
            )
            var rgb = SIMD3<Double>(
                max(u.x * bal.gain.x + bal.offset.x, 0.0),
                max(u.y * bal.gain.y + bal.offset.y, 0.0),
                max(u.z * bal.gain.z + bal.offset.z, 0.0)
            )
            rgb *= colorGain
            let result = Self.balanceScan(rgb, tone: tone, scale: bwAdjusted.scaleM,
                                          offset: bwAdjusted.offsetQ, labColor: labColor)
            balanced[b] = result.x
            balanced[b + 1] = result.y
            balanced[b + 2] = result.z
        }
        var out = DoubleImage(width: imgT.width, height: imgT.height, channels: 3, data: balanced)

        let nrSigmaPx = scanner.chromaNRSigmaUM / max(resizeService.pixelSizeUM, 1e-6)
        if scanner.chromaNREnabled && scanner.chromaNRAmount > 0.0 && nrSigmaPx > 0.1 {
            let blurred = Diffusion.applyGaussianBlurUM(out, sigmaUM: scanner.chromaNRSigmaUM, pixelSizeUM: resizeService.pixelSizeUM)
            let amt = min(max(scanner.chromaNRAmount, 0.0), 1.0)
            for p in 0..<n {
                let b = p * 3
                let yO = 0.2126 * out.data[b] + 0.7152 * out.data[b + 1] + 0.0722 * out.data[b + 2]
                let yB = 0.2126 * blurred.data[b] + 0.7152 * blurred.data[b + 1] + 0.0722 * blurred.data[b + 2]
                for c in 0..<3 {
                    let cO = out.data[b + c] - yO
                    let cB = blurred.data[b + c] - yB
                    out.data[b + c] = yO + cO + amt * (cB - cO)
                }
            }
        }
        if scanner.unsharpMaskEnabled && scanner.unsharpMaskAmount > 0.0 && scanner.unsharpMaskSigmaUM > 0.0 {
            let blurred = Diffusion.applyGaussianBlurUM(out, sigmaUM: scanner.unsharpMaskSigmaUM, pixelSizeUM: resizeService.pixelSizeUM)
            let amt = scanner.unsharpMaskAmount
            for p in 0..<n {
                let b = p * 3
                let yDetail = 0.2126 * (out.data[b] - blurred.data[b])
                    + 0.7152 * (out.data[b + 1] - blurred.data[b + 1])
                    + 0.0722 * (out.data[b + 2] - blurred.data[b + 2])
                out.data[b] += yDetail * amt
                out.data[b + 1] += yDetail * amt
                out.data[b + 2] += yDetail * amt
            }
        }
        let mapped = ColorSpace.rgbToRGB(out.data, from: ScannerProfileSpec.workingColorSpace, to: io.outputColorSpace)
        out.data = GamutCompression.compressRGB(
            mapped, spec: io.outputGamutCompress, outputColorSpace: io.outputColorSpace
        )
        if io.outputCCTFEncoding {
            CCTF.encodeBuffer(&out.data, colorSpace: io.outputColorSpace)
        }
        return out
    }

    private func densityToRGB(_ densityChannels: DoubleImage, useLUT: Bool) -> DoubleImage {
        let glare: GlareParams?
        let densityMin: SIMD3<Double>
        let densityMax: SIMD3<Double>
        let scanIlluName: String

        if io.scanFilm {
            glare = nil
            densityMin = -filmRender.grain.densityMin
            densityMax = NanMath.nanMaxAxis0(film.data.densityCurves)
            scanIlluName = film.info.viewingIlluminant
        } else {
            glare = printRender.glare
            densityMin = NanMath.nanMinAxis0(printProfile.data.densityCurves)
            densityMax = NanMath.nanMaxAxis0(printProfile.data.densityCurves)
            scanIlluName = printProfile.info.viewingIlluminant
        }

        let scanIlluminant = Illuminants.standardIlluminant(scanIlluName)
        let cmfs = SpectralTables.shared.cmfsCIE1931_2Deg
        let wlCount = min(scanIlluminant.count, cmfs.count)
        var normalization = 0.0
        var illuXYZ = SIMD3<Double>(0.0, 0.0, 0.0)
        for wl in 0..<wlCount {
            let sw = scanIlluminant[wl]
            normalization += sw * cmfs[wl][1]
            illuXYZ.x += sw * cmfs[wl][0]
            illuXYZ.y += sw * cmfs[wl][1]
            illuXYZ.z += sw * cmfs[wl][2]
        }
        if normalization != 0.0 { illuXYZ /= normalization }
        let illuminantXY = ColorSpace.xyzToXY(illuXYZ)

        let logXYZ = lutService.spectralComputeScanner(
            densityChannels,
            dataMin: densityMin,
            dataMax: densityMax,
            useLUT: useLUT,
            spectralCalculation: cmyToLogXYZ
        )
        var xyz = DoubleImage(
            width: logXYZ.width,
            height: logXYZ.height,
            channels: 3,
            data: logXYZ.data.map { pow(10.0, $0) }
        )
        xyz = colorReferenceService.blackWhiteXYZCorrection(xyz)
        xyz = Glare.addGlare(xyz, illuminantXYZ: illuXYZ, glare: glare)

        let rgbData = ColorSpace.xyzToRGB(
            xyz.data,
            colorSpace: io.outputColorSpace,
            illuminantXY: illuminantXY,
            transform: .cat02,
            applyCCTFEncoding: false
        )
        let compressed = GamutCompression.compressRGB(
            rgbData,
            spec: io.outputGamutCompress,
            outputColorSpace: io.outputColorSpace
        )
        return DoubleImage(width: xyz.width, height: xyz.height, channels: 3, data: compressed)
    }

    private func applyBlurAndUnsharp(_ rgb: DoubleImage) -> DoubleImage {
        var out = scanner.lensBlurUM > 0.0
            ? Diffusion.applyGaussianBlurUM(rgb, sigmaUM: scanner.lensBlurUM, pixelSizeUM: resizeService.pixelSizeUM)
            : rgb
        if scanner.unsharpMaskEnabled && scanner.unsharpMaskAmount > 0.0 && scanner.unsharpMaskSigmaUM > 0.0 {
            let sigmaPx = scanner.unsharpMaskSigmaUM / max(resizeService.pixelSizeUM, 1e-6)
            out = Diffusion.applyUnsharpMask(out, sigma: sigmaPx, amount: scanner.unsharpMaskAmount)
        }
        return out
    }
}

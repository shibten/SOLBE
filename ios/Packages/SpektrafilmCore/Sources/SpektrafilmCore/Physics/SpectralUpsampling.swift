import Foundation
import simd

extension SettingsParams {
    var usesTC: Bool { rgbToRawMethod == "hanatos2025" || rgbToRawMethod == "arctic2026beta04" }

    func adaptation(for film: Profile) -> Hanatos2025SensitivityAdaptation {
        var result = film.hanatos2025Adaptation(spectralGaussianBlur: spectralGaussianBlur,
                                                applyWindow: applyHanatos2025AdaptationWindow,
                                                applySurface: applyHanatos2025AdaptationSurface)
        result.arctic = rgbToRawMethod == "arctic2026beta04"
        return result
    }
}

extension Hanatos2025SensitivityAdaptation {
    var sceneIlluminant: String { arctic ? "D65" : referenceIlluminant }
}

/// Illuminant helper backing `standard_illuminant` from `spektrafilm.model.illuminants`.
public enum Illuminants {
    /// Returns the 81-element normalized illuminant spectrum matching `standard_illuminant(name)`.
    public static func standardIlluminant(_ name: String) -> [Double] {
        if let precomputed = SpectralTables.shared.illuminant(name) {
            return precomputed
        }
        if name.hasPrefix("BB"), let temp = Double(name.dropFirst(2)), temp > 0.0 {
            return blackbodySpectrum(temperature: temp)
        }
        return SpectralTables.shared.illuminant("D55") ?? [Double](repeating: 1.0, count: SpectralTables.shared.wavelengths.count)
    }

    public static func blackbodySpectrum(temperature: Double) -> [Double] {
        let wavelengths = SpectralTables.shared.wavelengths
        // CODATA c2 = h * c / k_B in m*K
        let c2 = 0.014387768775039337
        var values = [Double](repeating: 0.0, count: wavelengths.count)
        var sum = 0.0
        for i in 0..<wavelengths.count {
            let lam = wavelengths[i] * 1e-9
            let denom = exp(c2 / (lam * temperature)) - 1.0
            let v = 1.0 / (pow(lam, 5.0) * denom)
            values[i] = v
            sum += v
        }
        let norm = sum / Double(wavelengths.count)
        if norm > 0.0 {
            for i in 0..<values.count { values[i] /= norm }
        }
        return values
    }

    /// CIE xy chromaticity of an illuminant under the CIE 1931 2° standard observer.
    public static func illuminantXY(_ name: String) -> SIMD2<Double> {
        let illu = standardIlluminant(name)
        let cmfs = SpectralTables.shared.cmfsCIE1931_2Deg
        var xyz = SIMD3<Double>(0.0, 0.0, 0.0)
        for wl in 0..<min(illu.count, cmfs.count) {
            let v = illu[wl]
            xyz.x += v * cmfs[wl][0]
            xyz.y += v * cmfs[wl][1]
            xyz.z += v * cmfs[wl][2]
        }
        let sum = xyz.x + xyz.y + xyz.z
        return sum > 0.0 ? SIMD2(xyz.x / sum, xyz.y / sum) : SIMD2(0.3127, 0.3290)
    }
}

/// Spectral upsampling (`hanatos2025` and `mallett2019`) matching `spektrafilm.utils.spectral_upsampling`.
public enum SpectralUpsampling {

    @usableFromInline static let sqrt2Pi = sqrt(2.0 * Double.pi)
    private static let maxCorrectionStops = 2.0

    public struct TCLookupTable: Sendable, Equatable {
        public let width: Int
        public let height: Int
        /// Row-major `[i * width * 3 + j * 3 + ch]`.
        public let data: [Double]

        public init(width: Int, height: Int, data: [Double]) {
            self.width = width
            self.height = height
            self.data = data
        }
    }

    // MARK: - Sensitivity Adaptation Helpers

    @inlinable
    public static func radialMobiusWarpXY(_ xy: SIMD2<Double>, center: SIMD2<Double>, alpha: Double) -> SIMD2<Double> {
        let dVec = xy - center
        let d = hypot(dVec.x, dVec.y)
        let scale = 1.0 / (1.0 + alpha * d)
        return center + dVec * scale
    }

    @inlinable
    public static func hanikaSigmoid(_ z: Double, maxVal: Double) -> Double {
        let ratio = z / maxVal
        return z / sqrt(1.0 + ratio * ratio)
    }

    @inlinable
    public static func poly2dDeg4(tc: SIMD2<Double>, params: [Double], centerTC: SIMD2<Double>) -> Double {
        let x = tc.x - centerTC.x
        let y = tc.y - centerTC.y
        let x2 = x * x
        let y2 = y * y
        let xy = x * y
        let x3 = x2 * x
        let y3 = y2 * y
        return params[1] * x + params[2] * y + params[3] * x2 + params[4] * y2 + params[5] * xy
            + params[6] * x3 + params[7] * y3 + params[8] * (x2 * y) + params[9] * (x * y2)
            + params[10] * (x2 * x2) + params[11] * (y2 * y2) + params[12] * (x3 * y)
            + params[13] * (x2 * y2) + params[14] * (x * y3)
    }

    @inlinable
    public static func lockedLogisticRising(x: Double, mu: Double, sigma: Double, nu: Double) -> Double {
        let safeNu = max(nu, 1e-5)
        let s = 1.0 / (sigma * sqrt2Pi)
        let k = (2.0 * safeNu * s) / (1.0 - pow(2.0, -safeNu))
        let exponent = min(max(-k * (x - mu), -500.0), 500.0)
        let nuLog2 = safeNu * log(2.0)
        let logQ: Double = nuLog2 > 50.0
            ? nuLog2 + log1p(-exp(-nuLog2))
            : log(expm1(nuLog2))
        // logaddexp(0.0, logQ + exponent)
        let b = logQ + exponent
        let m = max(0.0, b)
        let logDenom = m + log(exp(-m) + exp(b - m))
        return exp(-(1.0 / safeNu) * logDenom)
    }

    /// Evaluates bandpass window `[wavelengthCount][3]`.
    public static func evalSpectralBandpassWindow(params: [Double], model: String? = nil) -> [[Double]] {
        let resolvedModel = model ?? (params.count >= 8 ? "logiflex8" : "erf4")
        let wavelengths = SpectralTables.shared.wavelengths

        if resolvedModel == "logiflex8" && params.count >= 8 {
            let cUVBase = params[0], sigmaUV = params[1], cIRBase = params[2], sigmaIR = params[3]
            let cUVB = params[4], cIRR = params[5], nuUV = params[6], nuIR = params[7]
            let cuv = [cUVBase, cUVBase, cUVB]
            let cir = [cIRR, cIRBase, cIRBase]
            return wavelengths.map { wl in
                (0..<3).map { ch in
                    let eUV = lockedLogisticRising(x: wl, mu: cuv[ch], sigma: sigmaUV, nu: nuUV)
                    let eIR = 1.0 - lockedLogisticRising(x: wl, mu: cir[ch], sigma: sigmaIR, nu: nuIR)
                    return eUV * eIR
                }
            }
        }

        // erf4
        let sqrt2 = sqrt(2.0)
        let cUV = params[0], sigmaUV = params[1], cIR = params[2], sigmaIR = params[3]
        return wavelengths.map { wl in
            let eUV = 0.5 * (1.0 + erf((wl - cUV) / (sigmaUV * sqrt2)))
            let eIR = 0.5 * (1.0 - erf((wl - cIR) / (sigmaIR * sqrt2)))
            let val = eUV * eIR
            return [val, val, val]
        }
    }

    /// Evaluates log2 exposure correction surface `[H * W * 3]`.
    public static func evalLogExposureCorrectionSurface(
        params: [[Double]],
        illuminantXY: SIMD2<Double>,
        width: Int,
        height: Int,
        model: String? = nil
    ) -> [Double] {
        let resolvedModel = model ?? ((params.first?.count ?? 0) >= 16 ? "poly4_warp_xy" : "poly4")
        let tcCenter = GamutCompression.tri2quad(illuminantXY)
        var surface = [Double](repeating: 0.0, count: height * width * 3)
        let hm1 = Double(max(height - 1, 1))
        let wm1 = Double(max(width - 1, 1))

        for i in 0..<height {
            let tx = Double(i) / hm1
            for j in 0..<width {
                let ty = Double(j) / wm1
                let tc = SIMD2(tx, ty)
                let baseIdx = (i * width + j) * 3
                if resolvedModel == "poly4_warp_xy" {
                    let xy = GamutCompression.quad2tri(tc)
                    for c in 0..<3 {
                        let polyParams = Array(params[c].dropLast())
                        let alpha = params[c].last ?? 0.0
                        let xyWarped = radialMobiusWarpXY(xy, center: illuminantXY, alpha: alpha)
                        let tcWarped = GamutCompression.tri2quad(xyWarped)
                        let raw = poly2dDeg4(tc: tcWarped, params: polyParams, centerTC: tcCenter)
                        surface[baseIdx + c] = hanikaSigmoid(raw, maxVal: maxCorrectionStops)
                    }
                } else {
                    for c in 0..<3 {
                        let raw = poly2dDeg4(tc: tc, params: params[c], centerTC: tcCenter)
                        surface[baseIdx + c] = hanikaSigmoid(raw, maxVal: maxCorrectionStops)
                    }
                }
            }
        }
        return surface
    }

    // MARK: - 1D Gaussian Blur along Wavelength Axis (scipy.ndimage.gaussian_filter, truncate=4.0, mode='reflect')

    private static func gaussianKernel1D(sigma: Double, truncate: Double = 4.0) -> ([Double], Int) {
        let radius = Int(truncate * sigma + 0.5)
        let size = 2 * radius + 1
        var kernel = [Double](repeating: 0.0, count: size)
        var total = 0.0
        for i in 0..<size {
            let x = Double(i - radius)
            let v = exp(-0.5 * (x / sigma) * (x / sigma))
            kernel[i] = v
            total += v
        }
        for i in 0..<size { kernel[i] /= total }
        return (kernel, radius)
    }

    @inline(__always)
    private static func reflectIndex(_ i: Int, _ n: Int) -> Int {
        if i >= 0 && i < n { return i }
        if i >= -n && i < 0 { return -i - 1 }
        if i >= n && i < 2 * n { return 2 * n - 1 - i }
        let period = 2 * n
        var r = i % period
        if r < 0 { r += period }
        if r >= n { r = period - 1 - r }
        return r
    }

    // MARK: - Hanatos 2025 TC LUT

    /// Builds the 2D `tc_lut` (`[width][height][3]`) for the given sensitivity (`[81][3]`),
    /// adaptation config, and optional input gamut compression.
    public static func computeHanatos2025TCLut(
        sensitivity: [[Double]],
        adaptation: Hanatos2025SensitivityAdaptation,
        gamutCompress: InputGamutCompressSpec? = nil
    ) -> TCLookupTable {
        let spectraLUT = adaptation.arctic ? SpectralTables.arcticSpectra : SpectralTables.shared.hanatos2025Spectra
        let w = spectraLUT.width
        let h = spectraLUT.height
        let wlCount = spectraLUT.channels
        let rawSpectra = spectraLUT.floatData

        // Apply optional window to sensitivity
        var effectiveSensitivity = sensitivity
        if adaptation.arctic {
            let light = Illuminants.standardIlluminant(adaptation.referenceIlluminant)
            for wl in 0..<wlCount {
                for c in 0..<3 { effectiveSensitivity[wl][c] *= light[wl] }
            }
        } else if adaptation.applyWindow && !adaptation.windowParams.isEmpty {
            let window = evalSpectralBandpassWindow(params: adaptation.windowParams)
            let illu = Illuminants.standardIlluminant(adaptation.referenceIlluminant)
            var num = SIMD3<Double>(0.0, 0.0, 0.0)
            var den = SIMD3<Double>(0.0, 0.0, 0.0)
            for wl in 0..<wlCount {
                let iw = illu[wl]
                for c in 0..<3 {
                    let s = sensitivity[wl][c]
                    num[c] += s * iw * window[wl][c]
                    den[c] += s * iw
                }
            }
            let norm = SIMD3(
                den.x != 0.0 ? num.x / den.x : 1.0,
                den.y != 0.0 ? num.y / den.y : 1.0,
                den.z != 0.0 ? num.z / den.z : 1.0
            )
            for wl in 0..<wlCount {
                for c in 0..<3 {
                    effectiveSensitivity[wl][c] = sensitivity[wl][c] * window[wl][c] / norm[c]
                }
            }
        }

        // Flatten sensitivity for inner loop: [wl * 3 + c]
        var flatSens = [Double](repeating: 0.0, count: wlCount * 3)
        for wl in 0..<wlCount {
            flatSens[wl * 3] = effectiveSensitivity[wl][0]
            flatSens[wl * 3 + 1] = effectiveSensitivity[wl][1]
            flatSens[wl * 3 + 2] = effectiveSensitivity[wl][2]
        }

        // Note: if spectralGaussianBlur > 0, convolving the spectra LUT along wavelength is linear,
        // so by adjoint symmetry we can blur the spectrum or blur `flatSens`? Wait: with reflect boundary
        // on spectra, blurring spectra directly is exact! Let's blur spectra directly when > 0.
        let useSpectralBlur = !adaptation.arctic && adaptation.spectralGaussianBlur > 0.0
        let (specKernel, specRadius) = useSpectralBlur
            ? gaussianKernel1D(sigma: adaptation.spectralGaussianBlur, truncate: 4.0)
            : ([1.0], 0)

        var rawLut = [Double](repeating: 0.0, count: w * h * 3)
        rawLut.withUnsafeMutableBufferPointer { lutBuf in
            rawSpectra.withUnsafeBufferPointer { specBuf in
                flatSens.withUnsafeBufferPointer { sensBuf in
                    specKernel.withUnsafeBufferPointer { kernBuf in
                        guard let rawOutPtr = lutBuf.baseAddress,
                              let rawSpecPtr = specBuf.baseAddress,
                              let rawSensPtr = sensBuf.baseAddress,
                              let rawKernPtr = kernBuf.baseAddress else { return }
                        nonisolated(unsafe) let outPtr = rawOutPtr
                        nonisolated(unsafe) let specPtr = rawSpecPtr
                        nonisolated(unsafe) let sensPtr = rawSensPtr
                        nonisolated(unsafe) let kernPtr = rawKernPtr

                        DispatchQueue.concurrentPerform(iterations: w) { i in
                            var blurredSlice = useSpectralBlur ? [Double](repeating: 0.0, count: wlCount) : []
                            for j in 0..<h {
                                let specBase = (i * h + j) * wlCount
                                var r = 0.0, g = 0.0, b = 0.0
                                if useSpectralBlur {
                                    for wl in 0..<wlCount {
                                        var acc = 0.0
                                        for k in -specRadius...specRadius {
                                            let idx = reflectIndex(wl + k, wlCount)
                                            acc += Double(specPtr[specBase + idx]) * kernPtr[k + specRadius]
                                        }
                                        blurredSlice[wl] = acc
                                    }
                                    for wl in 0..<wlCount {
                                        let sVal = blurredSlice[wl]
                                        let sb = wl * 3
                                        r += sVal * sensPtr[sb]
                                        g += sVal * sensPtr[sb + 1]
                                        b += sVal * sensPtr[sb + 2]
                                    }
                                } else {
                                    for wl in 0..<wlCount {
                                        let sVal = Double(specPtr[specBase + wl])
                                        let sb = wl * 3
                                        r += sVal * sensPtr[sb]
                                        g += sVal * sensPtr[sb + 1]
                                        b += sVal * sensPtr[sb + 2]
                                    }
                                }
                                let outBase = (i * h + j) * 3
                                outPtr[outBase] = r
                                outPtr[outBase + 1] = g
                                outPtr[outBase + 2] = b
                            }
                        }
                    }
                }
            }
        }

        if adaptation.arctic {
            var reference = adaptation
            reference.arctic = false
            reference.applyWindow = true
            reference.applySurface = true
            let target = computeHanatos2025TCLut(sensitivity: sensitivity, adaptation: reference)
            func white(_ lut: [Double], _ name: String) -> SIMD3<Double> {
                let xy = Illuminants.illuminantXY(name)
                let tc = GamutCompression.tri2quad(xy)
                return FastInterpLUT.sampleCubic2D(lut: lut, size: w, u: tc.x, v: tc.y) / xy.y
            }
            let scale = white(target.data, reference.sceneIlluminant) / white(rawLut, adaptation.sceneIlluminant)
            for i in rawLut.indices { rawLut[i] *= scale[i % 3] }
        } else if adaptation.applySurface && !adaptation.surfaceParams.isEmpty {
            let xyIllu = Illuminants.illuminantXY(adaptation.referenceIlluminant)
            let surface = evalLogExposureCorrectionSurface(
                params: adaptation.surfaceParams,
                illuminantXY: xyIllu,
                width: h,
                height: w
            )
            for idx in 0..<rawLut.count {
                rawLut[idx] *= pow(2.0, surface[idx])
            }
        }

        if let gc = gamutCompress, gc.active {
            let refXY = Illuminants.illuminantXY(adaptation.sceneIlluminant)
            rawLut = GamutCompression.remapTCLutForCompression(
                tcLut: rawLut,
                width: h,
                height: w,
                referenceIlluminantXY: refXY,
                spec: gc
            )
        }

        return TCLookupTable(width: w, height: h, data: rawLut)
    }

    // MARK: - RGB -> Raw (Hanatos 2025)

    public static func rgbToRawHanatos2025(
        _ image: DoubleImage,
        sensitivity: [[Double]],
        colorSpace: String,
        applyCCTFDecoding: Bool,
        referenceIlluminant: String,
        tcLut: TCLookupTable? = nil
    ) -> DoubleImage {
        let resolvedLut = tcLut ?? computeHanatos2025TCLut(
            sensitivity: sensitivity,
            adaptation: Hanatos2025SensitivityAdaptation(
                referenceIlluminant: referenceIlluminant,
                applyWindow: false,
                applySurface: false
            )
        )
        let illuXY = Illuminants.illuminantXY(referenceIlluminant)
        let rgbToXYZMat = ColorSpace.rgbToXYZMatrix(
            colorSpace: colorSpace,
            illuminantXY: illuXY,
            transform: .cat16
        )

        let n = image.pixelCount
        var out = [Double](repeating: 0.0, count: n * 3)
        let lutData = resolvedLut.data
        let lutSize = resolvedLut.width

        for p in 0..<n {
            let idx = p * 3
            var r = image.data[idx]
            var g = image.data[idx + 1]
            var b = image.data[idx + 2]
            if applyCCTFDecoding {
                (r, g, b) = CCTF.decodeRGB(r, g, b, colorSpace: colorSpace)
            }
            let xyz = rgbToXYZMat.multiply(SIMD3(r, g, b))
            var brightness = xyz.x + xyz.y + xyz.z
            let denom = max(brightness, 1e-10)
            let xy = SIMD2(xyz.x / denom, xyz.y / denom)
            let tc = GamutCompression.tri2quad(xy)
            if brightness.isNaN { brightness = 0.0 }
            let raw = FastInterpLUT.sampleCubic2D(lut: lutData, size: lutSize, u: tc.x, v: tc.y) * brightness
            out[idx] = raw.x
            out[idx + 1] = raw.y
            out[idx + 2] = raw.z
        }
        return DoubleImage(width: image.width, height: image.height, channels: 3, data: out)
    }

    // MARK: - RGB -> Raw (Mallett 2019)

    public static func rgbToRawMallett2019(
        _ image: DoubleImage,
        sensitivity: [[Double]],
        colorSpace: String = "sRGB",
        applyCCTFDecoding: Bool = true,
        referenceIlluminant: String = "D65"
    ) -> DoubleImage {
        let illu = Illuminants.standardIlluminant(referenceIlluminant)
        let basis = SpectralTables.shared.mallett2019Basis
        let wlCount = min(illu.count, min(basis.count, sensitivity.count))

        // Contract: M[rgb_in, ch_out] = sum_wl (basis[wl, rgb_in] * illu[wl] * sensitivity[wl, ch_out])
        // raw_midgray[m] = sum_wl (illu[wl] * 0.184 * sensitivity[wl, m])
        var m0 = SIMD3<Double>(0.0, 0.0, 0.0)
        var m1 = SIMD3<Double>(0.0, 0.0, 0.0)
        var m2 = SIMD3<Double>(0.0, 0.0, 0.0)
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
        let csToSRGB = ColorSpace.rgbToRGBMatrix(from: colorSpace, to: "sRGB", transform: .cat02)
        let combined = rawMatrix.multiply(csToSRGB)

        let n = image.pixelCount
        var out = [Double](repeating: 0.0, count: n * 3)
        for p in 0..<n {
            let idx = p * 3
            var r = image.data[idx]
            var g = image.data[idx + 1]
            var b = image.data[idx + 2]
            if applyCCTFDecoding {
                (r, g, b) = CCTF.decodeRGB(r, g, b, colorSpace: colorSpace)
            }
            let raw = combined.multiply(SIMD3(r, g, b))
            out[idx] = raw.x.isNaN ? 0.0 : raw.x
            out[idx + 1] = raw.y.isNaN ? 0.0 : raw.y
            out[idx + 2] = raw.z.isNaN ? 0.0 : raw.z
        }
        return DoubleImage(width: image.width, height: image.height, channels: 3, data: out)
    }
}

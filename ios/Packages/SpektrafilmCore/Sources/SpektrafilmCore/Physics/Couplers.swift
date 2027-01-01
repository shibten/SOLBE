import Foundation
import simd

/// DIR inhibitor couplers matching `spektrafilm.model.couplers`.
public enum Couplers {

    public static func computeDirCouplersMatrix(_ params: DirCouplersParams) -> Mat3x3 {
        let s = params.gammaSamelayerRGB * params.inhibitionSamelayer
        let iFactor = params.inhibitionInterlayer
        let r0 = SIMD3(s.x, params.gammaInterlayerRToGB.x * iFactor, params.gammaInterlayerRToGB.y * iFactor)
        let r1 = SIMD3(params.gammaInterlayerGToRB.x * iFactor, s.y, params.gammaInterlayerGToRB.y * iFactor)
        let r2 = SIMD3(params.gammaInterlayerBToRG.x * iFactor, params.gammaInterlayerBToRG.y * iFactor, s.z)
        return Mat3x3(r0, r1, r2)
    }

    public static func amountLimit(_ params: DirCouplersParams, curves: [[Double]], exposure: [Double],
                                   positive: Bool) -> Double {
        let m = computeDirCouplersMatrix(params)
        var peak = 0.0
        for i in 1..<curves.count {
            let a = curves[i - 1], b = curves[i]
            let delta = (b[0] - a[0]) * m.r0 + (b[1] - a[1]) * m.r1 + (b[2] - a[2]) * m.r2
            let slope = delta * ((positive ? -1.0 : 1.0) / (exposure[i] - exposure[i - 1]))
            peak = max(peak, slope.max())
        }
        return peak > 0 ? 0.8 / peak : .infinity
    }

    static func effectiveMatrix(_ params: DirCouplersParams) -> Mat3x3 {
        let m = computeDirCouplersMatrix(params)
        return Mat3x3(m.r0 * params.amount, m.r1 * params.amount, m.r2 * params.amount)
    }

    static func limited(_ params: DirCouplersParams, curves: [[Double]], exposure: [Double],
                        positive: Bool) -> DirCouplersParams {
        guard params.active else { return params }
        var result = params
        result.amount = min(params.amount, amountLimit(params, curves: curves, exposure: exposure, positive: positive))
        return result
    }

    public static func computeDensityCurvesBeforeDirCouplers(
        densityCurves: [[Double]],
        logExposure: [Double],
        dirCouplersMatrix M: Mat3x3,
        positive: Bool = false
    ) -> [[Double]] {
        let k = densityCurves.count
        let dMax = NanMath.nanMaxAxis0(densityCurves)

        // contract('jk, km->jm', density_curves_silver, M) -> M^T * silver[j]
        let mT = Mat3x3(
            SIMD3(M.r0.x, M.r1.x, M.r2.x),
            SIMD3(M.r0.y, M.r1.y, M.r2.y),
            SIMD3(M.r0.z, M.r1.z, M.r2.z)
        )

        var logExposure0 = [[Double]](repeating: [Double](repeating: 0.0, count: k), count: 3)
        for j in 0..<k {
            let d = SIMD3(densityCurves[j][0], densityCurves[j][1], densityCurves[j][2])
            let silver = positive ? (dMax - d) : d
            let corr = mT.multiply(silver)
            let le = logExposure[j]
            logExposure0[0][j] = le - corr.x
            logExposure0[1][j] = le - corr.y
            logExposure0[2][j] = le - corr.z
        }

        var corrected = densityCurves
        for c in 0..<3 {
            let fp = densityCurves.map { positive ? -$0[c] : $0[c] }
            let xp = logExposure0[c]
            for j in 0..<k {
                let val = FastInterp.interp1D(logExposure[j], xp: xp, fp: fp)
                corrected[j][c] = positive ? -val : val
            }
        }
        return corrected
    }

    public static func computeExposureCorrectionDirCouplers(
        logRaw: DoubleImage,
        densityCMY: DoubleImage,
        densityMax: SIMD3<Double>,
        dirCouplersMatrix M: Mat3x3,
        diffusionSizePixel: Double,
        diffusionTailSizePixel: Double = 0.0,
        diffusionExpTailWeight: Double = 0.0,
        highExposureCouplersShift: Double = 0.0,
        positive: Bool = false
    ) -> DoubleImage {
        let n = logRaw.pixelCount
        let mT = Mat3x3(
            SIMD3(M.r0.x, M.r1.x, M.r2.x),
            SIMD3(M.r0.y, M.r1.y, M.r2.y),
            SIMD3(M.r0.z, M.r1.z, M.r2.z)
        )

        var corrData = [Double](repeating: 0.0, count: n * 3)
        for p in 0..<n {
            let idx = p * 3
            let d = SIMD3(densityCMY.data[idx], densityCMY.data[idx + 1], densityCMY.data[idx + 2])
            var silver = positive ? (densityMax - d) : d
            if highExposureCouplersShift != 0.0 {
                silver += highExposureCouplersShift * (silver * silver)
            }
            let c = mT.multiply(silver)
            corrData[idx] = c.x
            corrData[idx + 1] = c.y
            corrData[idx + 2] = c.z
        }

        var corrImg = DoubleImage(width: logRaw.width, height: logRaw.height, channels: 3, data: corrData)
        if diffusionSizePixel > 0.0 {
            let gBlur = Diffusion.fastGaussianFilter(corrImg, sigma: diffusionSizePixel)
            let eBlur = Diffusion.fastExponentialFilter(corrImg, decayConstant: SIMD3(repeating: diffusionTailSizePixel))
            let wTail = diffusionExpTailWeight
            let wGauss = 1.0 - wTail
            for i in 0..<corrImg.data.count {
                corrImg.data[i] = wGauss * gBlur.data[i] + wTail * eBlur.data[i]
            }
        }

        var out = [Double](repeating: 0.0, count: n * 3)
        for i in 0..<out.count {
            out[i] = logRaw.data[i] - corrImg.data[i]
        }
        return DoubleImage(width: logRaw.width, height: logRaw.height, channels: 3, data: out)
    }

    public static func applyDensityCorrectionDirCouplers(
        densityCMY: DoubleImage,
        logRaw: DoubleImage,
        pixelSizeUM: Double,
        logExposure: [Double],
        densityCurves: [[Double]],
        dirCouplers: DirCouplersParams,
        profileType: String,
        gammaFactor: Double = 1.0
    ) -> DoubleImage {
        guard dirCouplers.active else { return densityCMY }
        let positive = (profileType == "positive")
        let couplersMatrix = effectiveMatrix(limited(dirCouplers, curves: densityCurves,
                                                      exposure: logExposure, positive: positive))

        let densityCurves0 = computeDensityCurvesBeforeDirCouplers(
            densityCurves: densityCurves,
            logExposure: logExposure,
            dirCouplersMatrix: couplersMatrix,
            positive: positive
        )
        let densityMax = NanMath.nanMaxAxis0(densityCurves)

        let diffSizePx: Double
        let diffTailPx: Double
        if dirCouplers.diffusionSizeUM > 0.0 {
            diffSizePx = dirCouplers.diffusionSizeUM / pixelSizeUM
            diffTailPx = dirCouplers.diffusionTailUM / pixelSizeUM
        } else {
            diffSizePx = 0.0
            diffTailPx = 0.0
        }

        let logRaw0 = computeExposureCorrectionDirCouplers(
            logRaw: logRaw,
            densityCMY: densityCMY,
            densityMax: densityMax,
            dirCouplersMatrix: couplersMatrix,
            diffusionSizePixel: diffSizePx,
            diffusionTailSizePixel: diffTailPx,
            diffusionExpTailWeight: dirCouplers.diffusionTailWeight,
            positive: positive
        )

        return DensityCurves.interpolateExposureToDensity(
            logRaw0,
            densityCurves: densityCurves0,
            logExposure: logExposure,
            gammaFactor: SIMD3(repeating: gammaFactor)
        )
    }
}

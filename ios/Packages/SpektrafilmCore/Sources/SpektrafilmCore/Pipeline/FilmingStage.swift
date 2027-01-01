import Foundation

// MARK: - Pipeline Stages

public final class FilmingStage {
    internal var autoExposureEV: Double?
    private let film: Profile
    private var filmRender: FilmRenderingParams
    private let camera: CameraParams
    private var io: IOParams
    private var settings: SettingsParams
    private let lutService: SpectralLUTService
    private let resizeService: ResizingService
    private let enlargerService: EnlargerService
    private let colorReferenceService: ColorReferenceService

    public init(
        film: Profile,
        filmRender: FilmRenderingParams,
        camera: CameraParams,
        io: IOParams,
        settings: SettingsParams,
        lutService: SpectralLUTService,
        resizeService: ResizingService,
        enlargerService: EnlargerService,
        colorReferenceService: ColorReferenceService
    ) {
        self.film = film
        self.filmRender = filmRender
        self.camera = camera
        self.io = io
        self.settings = settings
        self.lutService = lutService
        self.resizeService = resizeService
        self.enlargerService = enlargerService
        self.colorReferenceService = colorReferenceService

        let adaptation = settings.adaptation(for: film)
        lutService.setHanatos2025Adaptation(adaptation)
        lutService.setInputGamutCompress(io.inputGamutCompress)

        let (midgray, midgrayComp) = computeDensitySpectralMidgrayToBalancePrint()
        enlargerService.densitySpectralMidgray = midgray
        enlargerService.densitySpectralMidgrayComp = midgrayComp
    }

    public func autoExposure(_ image: DoubleImage) -> DoubleImage {
        autoExposureEV = nil
        guard camera.autoExposure else { return image }
        let preview = resizeService.smallPreview(image)
        let ev = AutoExposure.measureAutoExposureEV(
            image: preview,
            colorSpace: io.inputColorSpace,
            applyCCTFDecoding: io.inputCCTFDecoding,
            method: camera.autoExposureMethod
        )
        autoExposureEV = ev
        let gain = pow(2.0, ev)
        var out = image.data
        for i in 0..<out.count { out[i] *= gain }
        return DoubleImage(width: image.width, height: image.height, channels: image.channels, data: out)
    }

    public func expose(_ image: DoubleImage) throws -> DoubleImage {
        var raw = try rgbToFilmRaw(
            image,
            colorSpace: io.inputColorSpace,
            applyCCTFDecoding: io.inputCCTFDecoding
        )
        let gain = pow(2.0, camera.exposureCompensationEV)
        if gain != 1.0 {
            for i in 0..<raw.data.count { raw.data[i] *= gain }
        }
        raw = Diffusion.applyDiffusionFilterUM(
            raw,
            diffusionFilter: camera.diffusionFilter,
            pixelSizeUM: resizeService.pixelSizeUM
        )
        raw = Diffusion.applyGaussianBlurUM(
            raw,
            sigmaUM: camera.lensBlurUM,
            pixelSizeUM: resizeService.pixelSizeUM
        )
        raw = Diffusion.boostHighlights(
            raw,
            boostEV: filmRender.halation.boostEV,
            boostRange: filmRender.halation.boostRange,
            protectEV: filmRender.halation.protectEV
        )
        raw = Diffusion.applyHalationUM(
            raw,
            halation: filmRender.halation,
            pixelSizeUM: resizeService.pixelSizeUM
        )
        let bwCorr = colorReferenceService.blackWhiteFilmingExposureCorrection()
        var logData = [Double](repeating: 0.0, count: raw.data.count)
        for i in 0..<raw.data.count {
            let v = max(raw.data[i] * bwCorr, 0.0) + 1e-10
            logData[i] = log10(v)
        }
        return DoubleImage(width: raw.width, height: raw.height, channels: 3, data: logData)
    }

    public func develop(_ logRaw: DoubleImage) -> DoubleImage {
        Develop.develop(
            logRaw: logRaw,
            pixelSizeUM: resizeService.pixelSizeUM,
            logExposure: film.data.logExposure,
            densityCurves: film.data.densityCurves,
            densityCurvesLayers: film.data.densityCurvesLayers,
            dirCouplers: filmRender.dirCouplers,
            grain: filmRender.grain,
            profileType: film.info.type,
            gammaFactor: filmRender.densityCurveGamma
        )
    }

    // MARK: - Private

    private static func computeBandPassFilter(filterUV: SIMD3<Double>, filterIR: SIMD3<Double>) -> [Double] {
        let ampUV = min(max(filterUV.x, 0.0), 1.0)
        let wlUV = filterUV.y
        let widthUV = filterUV.z
        let ampIR = min(max(filterIR.x, 0.0), 1.0)
        let wlIR = filterIR.y
        let widthIR = filterIR.z

        return SpectralTables.shared.wavelengths.map { wl in
            let sUV = 0.5 * erf((wl - wlUV) / widthUV) + 0.5
            let sIR = 0.5 * erf((wl - wlIR) / (-widthIR)) + 0.5
            let fUV = (1.0 - ampUV) + ampUV * sUV
            let fIR = (1.0 - ampIR) + ampIR * sIR
            return fUV * fIR
        }
    }

    private func rgbToFilmRaw(
        _ rgb: DoubleImage,
        colorSpace: String = "sRGB",
        applyCCTFDecoding: Bool = false
    ) throws -> DoubleImage {
        var sensitivity = film.data.logSensitivity.map { row in
            row.map { val -> Double in
                let s = pow(10.0, val)
                return s.isNaN ? 0.0 : s
            }
        }

        if camera.filterUV.x > 0.0 || camera.filterIR.x > 0.0 {
            let illu = Illuminants.standardIlluminant(film.info.referenceIlluminant)
            let bp = Self.computeBandPassFilter(filterUV: camera.filterUV, filterIR: camera.filterIR)
            var num = SIMD3<Double>(0.0, 0.0, 0.0)
            var den = SIMD3<Double>(0.0, 0.0, 0.0)
            for wl in 0..<sensitivity.count {
                let iw = illu[wl]
                let bpw = bp[wl]
                for c in 0..<3 {
                    let s = sensitivity[wl][c]
                    num[c] += s * bpw * iw
                    den[c] += s * iw
                }
            }
            let norm = SIMD3(
                den.x != 0.0 ? num.x / den.x : 1.0,
                den.y != 0.0 ? num.y / den.y : 1.0,
                den.z != 0.0 ? num.z / den.z : 1.0
            )
            for wl in 0..<sensitivity.count {
                let bpw = bp[wl]
                for c in 0..<3 {
                    sensitivity[wl][c] *= bpw / norm[c]
                }
            }
        }

        switch settings.rgbToRawMethod {
        case _ where settings.usesTC:
            let tcLut = lutService.getFilmingTCLut(sensitivity: sensitivity)
            return SpectralUpsampling.rgbToRawHanatos2025(
                rgb,
                sensitivity: sensitivity,
                colorSpace: colorSpace,
                applyCCTFDecoding: applyCCTFDecoding,
                referenceIlluminant: settings.adaptation(for: film).sceneIlluminant,
                tcLut: tcLut
            )
        case "mallett2019":
            return SpectralUpsampling.rgbToRawMallett2019(
                rgb,
                sensitivity: sensitivity,
                colorSpace: colorSpace,
                applyCCTFDecoding: applyCCTFDecoding,
                referenceIlluminant: film.info.referenceIlluminant
            )
        default:
            throw SimulationPipelineError.unsupportedRGBToRawMethod(settings.rgbToRawMethod)
        }
    }

    private func computeDensitySpectralMidgrayToBalancePrint() -> ([Double], [Double]?) {
        let midgrayImg = DoubleImage(width: 1, height: 1, channels: 3, data: [0.184, 0.184, 0.184])
        let dMidgray = simpleRGBToDensitySpectral(midgrayImg)
        guard enlargerService.printExposureCompensation else {
            return (dMidgray, nil)
        }
        let gain = pow(2.0, camera.exposureCompensationEV)
        let compImg = DoubleImage(width: 1, height: 1, channels: 3, data: [0.184 * gain, 0.184 * gain, 0.184 * gain])
        let dMidgrayComp = simpleRGBToDensitySpectral(compImg)
        return (dMidgray, dMidgrayComp)
    }

    private func simpleRGBToDensitySpectral(_ rgb: DoubleImage) -> [Double] {
        let raw = (try? rgbToFilmRaw(rgb, colorSpace: "sRGB", applyCCTFDecoding: false)) ?? rgb
        let logRaw = DoubleImage(
            width: raw.width,
            height: raw.height,
            channels: 3,
            data: raw.data.map { log10($0 + 1e-10) }
        )
        let densityCMY = Develop.developSimple(
            logRaw: logRaw,
            logExposure: film.data.logExposure,
            densityCurves: film.data.densityCurves,
            gammaFactor: filmRender.densityCurveGamma
        )
        return Develop.computeDensitySpectral(
            channelDensity: film.data.channelDensity,
            densityCMY: densityCMY,
            baseDensity: film.data.baseDensity
        )
    }
}

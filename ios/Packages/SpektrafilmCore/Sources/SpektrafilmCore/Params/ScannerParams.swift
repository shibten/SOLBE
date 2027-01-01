import Foundation

public enum ScannerModel: String, Codable, Sendable, Equatable, CaseIterable, Identifiable {
    case hs1800 = "hs1800"
    case sp3000 = "sp3000"
    case flextightX5 = "flextight_x5"
    case drum = "drum"

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .hs1800: return "Noritsu HS-1800"
        case .sp3000: return "Fujifilm SP-3000"
        case .flextightX5: return "Hasselblad Flextight X5"
        case .drum: return "Drum Scanner"
        }
    }
}

/// Physical scanner profile specifications for digital scanning mode.
///
/// Estimation rule for `lensBlurUM`:
/// - For scanners with published USAF-1951 resolution `f` (lp/mm), total Gaussian PSF is derived
///   from MTF(f) = exp(-2π² σ_total² f²) = 0.18 (σ_total = 294.7 / f µm), and CCD aperture
///   `σ_ap = p / √12` (or circular drum `d / 4`) is subtracted in quadrature:
///     `lensBlurUM = sqrt(max(σ_total² - σ_ap², 0))`
/// - Exception: SP-3000 has no published USAF MTF; its value is inverse-fitted from
///   `sp3000_compare.md` (`0.70 px × 6.84 µm = 4.79 µm` total, minus `σ_ap = 1.97 µm` -> `4.36 µm`).
///
public struct ScannerProfileSpec: Sendable {
    // Unmixed and balanced channels use linear sRGB/D65 (the NR and USM luminance basis).
    static let workingColorSpace = "sRGB"

    func usesLabColor(film: Profile) -> Bool {
        !film.isPositive && !film.isBW && (model == .sp3000 || model == .hs1800)
    }

    static let labDMaxScale = 1.548543838890975
    // Buffer order: linear mixing (A), then log-domain mixing (B).
    static let labRows: [SIMD3<Double>] = [
        SIMD3(1.210729840871076, -0.17397059859968117, -0.036759242271394967),
        SIMD3(-0.06135606403030422, 0.861344212247172, 0.20001185178313233),
        SIMD3(0.016759146296913618, -0.1638154414515873, 1.1470562951546737),
        SIMD3(0.8786550170900356, 0.11836599612946476, 0.002978986780499706),
        SIMD3(0.3379498929114772, 0.6287101263347514, 0.0333399807537714),
        SIMD3(0.10837054440327415, 0.4760416582423758, 0.41558779735435003)
    ]

    public let model: ScannerModel
    public let nativePitch135UM: Double
    public let isCircularAperture: Bool
    public let lensBlurUM: Double
    public let spectralBandsNM: (r: SIMD2<Double>, g: SIMD2<Double>, b: SIMD2<Double>)
    /// Root-polynomial rows generated from spectralBandsNM by generate_slide_profiles.py.
    let slideRows: [SIMD3<Double>]
    /// Fixed per-scanner 3×3 unmixing matrix rows (row-normalized to preserve neutral gray; estimated from representative C-41 dye cross-talk, confidence: 低).
    public let fixedUnmixingRow0: SIMD3<Double>
    public let fixedUnmixingRow1: SIMD3<Double>
    public let fixedUnmixingRow2: SIMD3<Double>
    /// Output-referred negative S-curve midtone slope (print/lab emulation anchored at 18.4% midgray; 0 disables).
    /// Grounded in RA-4 print sensitometry (`γ_neg × γ_paper ≈ 1.3–1.55`) and Bartleson-Breneman / Hunt surround gamma.
    public let outputToneGamma: Double
    /// Asymptotic shadow reflection density ceiling `D_max` (OD) of the logistic output S-curve (RA-4 paper ≈ 2.1–2.3 OD).
    public let outputToneDMax: Double
    public let autoBalanceStrength: Double
    public let chromaNREnabled: Bool
    public let chromaNRAmount: Double
    public let chromaNRSigmaUM: Double
    public let unsharpMaskEnabled: Bool
    public let unsharpMaskSigmaUM: Double
    public let unsharpMaskAmount: Double
    public let sourceNote: String
    public let confidenceNote: String

    public func nativePitchUM(forFilmFormatMM formatMM: Double) -> Double {
        guard nativePitch135UM > 0.0 else { return 0.0 }
        guard formatMM > 35 else { return nativePitch135UM }
        switch model {
        // Estimate 120 carrier pitch from 56 mm across the frame, not the film roll length.
        case .hs1800: return 56_000 / 4824.0 // Noritsu HS-1800 brochure, 6×4.5 (4824×3533).
        case .sp3000: return 56_000 / 3637.0 // Brighton Film Lab SP-3000 FAQ, 6×6 large.
        case .flextightX5:
            // Flextight X1/X5 manual, original holders: 60×60–70 and 4×5 inch.
            return 25_400 / (formatMM >= 120 ? 2040.0 : 3200.0)
        case .drum: return nativePitch135UM
        }
    }

    public func apertureSigmaUM(forFilmFormatMM formatMM: Double) -> Double {
        let p = nativePitchUM(forFilmFormatMM: formatMM)
        guard p > 0.0 else { return 0.0 }
        return isCircularAperture ? (p / 4.0) : (p / sqrt(12.0))
    }

    public func effectiveOpticalBlurUM(lensBlurOverrideUM: Double, filmFormatMM: Double) -> Double {
        let lens = max(lensBlurOverrideUM, 0.0)
        // Square CCD apertures are integrated by ScannerSamplingAxis. Approximate the drum
        // spot by a Gaussian with the same second moment before point sampling.
        let ap = isCircularAperture ? apertureSigmaUM(forFilmFormatMM: filmFormatMM) : 0
        return sqrt(lens * lens + ap * ap)
    }

    /// Evaluates normalized Gaussian spectral band weights for R/G/B scanner channels across `wavelengths`.
    public func spectralWeights(wavelengths: [Double]) -> (weights: [[Double]], invNorm: SIMD3<Double>) {
        let bands = [spectralBandsNM.r, spectralBandsNM.g, spectralBandsNM.b]
        var wMat = [[Double]](repeating: [0.0, 0.0, 0.0], count: wavelengths.count)
        var norms = SIMD3<Double>.zero
        for (i, wl) in wavelengths.enumerated() {
            for ch in 0..<3 {
                let sigma = max(bands[ch].y / 2.354820045, 1.0)
                let z = (wl - bands[ch].x) / sigma
                let val = exp(-0.5 * z * z)
                wMat[i][ch] = val
                norms[ch] += val
            }
        }
        let invNorm = SIMD3<Double>(
            norms.x > 0.0 ? (1.0 / norms.x) : 1.0,
            norms.y > 0.0 ? (1.0 / norms.y) : 1.0,
            norms.z > 0.0 ? (1.0 / norms.z) : 1.0
        )
        return (wMat, invNorm)
    }

    /// Integrates spectral `baseDensity(λ)` (including the orange mask) through each scanner channel's band:
    /// `D_base,c = -log10(Σ_λ 10^(-baseDensity(λ)) · w_c(λ) / Σ_λ w_c(λ))`.
    public func spectralBaseDensity(baseDensity: [Double], wavelengths: [Double]) -> SIMD3<Double> {
        let wlCount = min(baseDensity.count, wavelengths.count)
        guard wlCount > 0 else { return .zero }
        let (wMat, invNorm) = spectralWeights(wavelengths: wavelengths)
        var acc = SIMD3<Double>.zero
        for i in 0..<wlCount {
            let bd = baseDensity[i]
            if bd.isNaN { continue }
            let t = pow(10.0, -bd)
            if t.isFinite {
                acc.x += t * wMat[i][0]
                acc.y += t * wMat[i][1]
                acc.z += t * wMat[i][2]
            }
        }
        return SIMD3<Double>(
            -log10(max(acc.x * invNorm.x, 1e-6)),
            -log10(max(acc.y * invNorm.y, 1e-6)),
            -log10(max(acc.z * invNorm.z, 1e-6))
        )
    }

    func endpointDensities(film: Profile) -> (base: SIMD3<Double>, maximum: SIMD3<Double>) {
        let wavelengths = SpectralTables.shared.wavelengths
        let base = film.data.baseDensity
        let dye = NanMath.nanMaxAxis0(film.data.densityCurves)
        let maximum = zip(base, film.data.channelDensity).map { d, row in
            d + dye.x * row[0] + dye.y * row[1] + dye.z * row[2]
        }
        return (spectralBaseDensity(baseDensity: base, wavelengths: wavelengths),
                spectralBaseDensity(baseDensity: maximum, wavelengths: wavelengths))
    }

    /// Computes the scanner's physical reference density `-log10(T_midgray)` from the film's
    /// 18.4% midgray spectral density `D_midgray(λ)` integrated through this scanner's RGB bands.
    public func spectralMidgrayReferenceDensity(midgraySpectralDensity: [Double], wavelengths: [Double]) -> SIMD3<Double> {
        spectralBaseDensity(baseDensity: midgraySpectralDensity, wavelengths: wavelengths)
    }

    public static func spec(for model: ScannerModel) -> ScannerProfileSpec {
        switch model {
        case .hs1800:
            return ScannerProfileSpec(
                model: .hs1800,
                nativePitch135UM: 5.32,
                isCircularAperture: false,
                lensBlurUM: 2.86,
                spectralBandsNM: (SIMD2(645.0, 20.0), SIMD2(540.0, 20.0), SIMD2(450.0, 20.0)),
                slideRows: [
                    SIMD3(0.4202116844496509, -0.05088497147433213, -0.02678989956665316),
                    SIMD3(-0.2762666137953386, 0.6295538534947666, -0.09770862949235523),
                    SIMD3(0.05136815379627002, -0.08359260373886444, 0.8250798736792295),
                    SIMD3(-2.1676829190772318, -0.152085819968674, -0.09223188812774602),
                    SIMD3(1.9348632551259333, -1.2987151856538608, -1.7154434229451827),
                    SIMD3(-0.015975209698815225, -0.12157402526458326, -0.4645999700514964),
                    SIMD3(1.7761421924422316, 0.31623127765493725, -0.05904356024834834),
                    SIMD3(-1.023371734303189, 0.7736675597359078, 1.1172163685989656),
                    SIMD3(0.1282883881609976, 0.0362068300555735, 0.24037144579275016),
                    SIMD3(1.7284829744939658, 0.09490797910700619, 0.07317227229269828),
                    SIMD3(-1.4104899751461983, 0.9136033166417012, 0.997154378806834),
                    SIMD3(-0.0834728209096338, 0.08942599570905031, 0.26760763036424784),
                    SIMD3(-0.09416371920907075, -0.08456541101657164, 0.007605861462271874),
                ],
                fixedUnmixingRow0: SIMD3( 1.028, -0.028,  0.000),
                fixedUnmixingRow1: SIMD3(-0.022,  1.050, -0.028),
                fixedUnmixingRow2: SIMD3( 0.000, -0.032,  1.032),
                outputToneGamma: 1.40,
                outputToneDMax: 2.20,
                autoBalanceStrength: 0.65,
                chromaNREnabled: false,
                chromaNRAmount: 0.0,
                chromaNRSigmaUM: 12.0,
                unsharpMaskEnabled: false,
                unsharpMaskSigmaUM: 4.0,
                unsharpMaskAmount: 0.0,
                sourceNote: "HS-1800 Brochure; FilmScanner.info (USAF 4600 ppi); EZ Controller DSA",
                confidenceNote: "Pitch: 高, USAF解像力: 高, lensBlurUM(MTF 0.18規則): 低, LED波長: 低, NR/USM既定OFF: 高"
            )
        case .sp3000:
            return ScannerProfileSpec(
                model: .sp3000,
                nativePitch135UM: 6.84,
                isCircularAperture: false,
                lensBlurUM: 4.36,
                spectralBandsNM: (SIMD2(645.0, 20.0), SIMD2(540.0, 20.0), SIMD2(450.0, 20.0)),
                slideRows: [
                    SIMD3(0.4202116844496509, -0.05088497147433213, -0.02678989956665316),
                    SIMD3(-0.2762666137953386, 0.6295538534947666, -0.09770862949235523),
                    SIMD3(0.05136815379627002, -0.08359260373886444, 0.8250798736792295),
                    SIMD3(-2.1676829190772318, -0.152085819968674, -0.09223188812774602),
                    SIMD3(1.9348632551259333, -1.2987151856538608, -1.7154434229451827),
                    SIMD3(-0.015975209698815225, -0.12157402526458326, -0.4645999700514964),
                    SIMD3(1.7761421924422316, 0.31623127765493725, -0.05904356024834834),
                    SIMD3(-1.023371734303189, 0.7736675597359078, 1.1172163685989656),
                    SIMD3(0.1282883881609976, 0.0362068300555735, 0.24037144579275016),
                    SIMD3(1.7284829744939658, 0.09490797910700619, 0.07317227229269828),
                    SIMD3(-1.4104899751461983, 0.9136033166417012, 0.997154378806834),
                    SIMD3(-0.0834728209096338, 0.08942599570905031, 0.26760763036424784),
                    SIMD3(-0.09416371920907075, -0.08456541101657164, 0.007605861462271874),
                ],
                fixedUnmixingRow0: SIMD3( 1.028, -0.028,  0.000),
                fixedUnmixingRow1: SIMD3(-0.022,  1.050, -0.028),
                fixedUnmixingRow2: SIMD3( 0.000, -0.032,  1.032),
                outputToneGamma: 1.55,
                outputToneDMax: 2.25,
                autoBalanceStrength: 0.85,
                chromaNREnabled: true,
                chromaNRAmount: 0.85,
                chromaNRSigmaUM: 17.0,
                unsharpMaskEnabled: true,
                unsharpMaskSigmaUM: 6.0,
                unsharpMaskAmount: 0.45,
                sourceNote: "SP-3000 Manual (manualshive p.35); FDi V4.5 EXIF 5108×3507; sp3000_compare.md",
                confidenceNote: "Pitch: 高, Grain Control存在: 中(FDi常時ON未確認), 強さ・波長・lensBlurUM(逆算): 低"
            )
        case .flextightX5:
            return ScannerProfileSpec(
                model: .flextightX5,
                nativePitch135UM: 35_000 / 8000.0, // X5 long edge, 8000 samples on the simulated 35 mm frame.
                isCircularAperture: false,
                lensBlurUM: 1.90,
                spectralBandsNM: (SIMD2(615.0, 70.0), SIMD2(535.0, 65.0), SIMD2(455.0, 60.0)),
                slideRows: [
                    SIMD3(0.9862204073343712, -0.09651365242123383, 0.02742962495754649),
                    SIMD3(-0.7383608833146815, 0.8733753720757054, -0.16849339031331606),
                    SIMD3(0.2798866320378278, -0.08822737696622092, 1.1059361461487216),
                    SIMD3(-3.14280589562346, -0.4714462306346936, 0.7478908783216631),
                    SIMD3(3.6810201613951397, -0.07465379167143893, -2.077390413769996),
                    SIMD3(0.4000214840102151, 0.07060362983440066, 0.2643744111346009),
                    SIMD3(2.362282156009917, 0.7124034430861786, -0.5303177980081852),
                    SIMD3(-2.0910543233192067, 0.03872467404216817, 1.0758519363188548),
                    SIMD3(-0.23894037709047006, -0.06730086971439375, -0.2203051263671052),
                    SIMD3(1.925122913174935, 0.10992343205346594, -0.3924072600103703),
                    SIMD3(-2.158236797134812, 0.04475811079061476, 1.19465529625552),
                    SIMD3(-0.29672867224858956, -0.0035888779509898605, -0.12909517618124988),
                    SIMD3(0.008334801498952174, -0.04709681857967707, 0.12079942852132199),
                ],
                fixedUnmixingRow0: SIMD3( 1.075, -0.075,  0.000),
                fixedUnmixingRow1: SIMD3(-0.060,  1.150, -0.090),
                fixedUnmixingRow2: SIMD3( 0.000, -0.110,  1.110),
                outputToneGamma: 1.25,
                outputToneDMax: 2.35,
                autoBalanceStrength: 0.35,
                chromaNREnabled: false,
                chromaNRAmount: 0.0,
                chromaNRSigmaUM: 8.0,
                unsharpMaskEnabled: false,
                unsharpMaskSigmaUM: 3.0,
                unsharpMaskAmount: 0.0,
                sourceNote: "X1/X5 Brochure; FilmScanner.info X5 (USAF 6900 ppi); flexdrum RE",
                confidenceNote: "Pitch: 高, USAF解像力: 高, KLI-8023: 中, lensBlurUM(MTF 0.18規則): 低, 分光波長: 低"
            )
        case .drum:
            return ScannerProfileSpec(
                model: .drum,
                nativePitch135UM: 10.0,
                isCircularAperture: true,
                lensBlurUM: 1.07,
                spectralBandsNM: (SIMD2(625.0, 60.0), SIMD2(535.0, 55.0), SIMD2(455.0, 50.0)),
                slideRows: [
                    SIMD3(0.782526724926596, -0.06379220989085363, -0.0011032859218891968),
                    SIMD3(-0.401869357190093, 0.8761667361918976, -0.12664471034285874),
                    SIMD3(0.2651786886456839, -0.08149122130673384, 1.0460774461394642),
                    SIMD3(-1.6435000716617612, 0.170619626278179, 0.5861427521360987),
                    SIMD3(4.023623269593539, -0.2805768696266545, -1.6492859805692257),
                    SIMD3(0.3617886113826556, -0.07093081435163745, -0.22275253059162803),
                    SIMD3(1.5139382714422833, 0.220498018872754, -0.4745772103685249),
                    SIMD3(-2.2715323754419305, 0.19159586214544522, 0.7887341079314965),
                    SIMD3(-0.18057894644446615, -0.005839804821140132, 0.07149195407054298),
                    SIMD3(1.2749199635950115, -0.13373680781406722, -0.2836289633822689),
                    SIMD3(-2.413293190479319, 0.15340746991919046, 1.0415843683084238),
                    SIMD3(-0.28983616080171437, 0.07415136971898108, 0.13353309831497065),
                    SIMD3(-0.06422705620554399, -0.046792311951908264, 0.11065872692145948),
                ],
                fixedUnmixingRow0: SIMD3( 1.062, -0.062,  0.000),
                fixedUnmixingRow1: SIMD3(-0.050,  1.125, -0.075),
                fixedUnmixingRow2: SIMD3( 0.000, -0.090,  1.090),
                outputToneGamma: 1.20,
                outputToneDMax: 2.45,
                autoBalanceStrength: 0.0,
                chromaNREnabled: false,
                chromaNRAmount: 0.0,
                chromaNRSigmaUM: 6.0,
                unsharpMaskEnabled: false,
                unsharpMaskSigmaUM: 2.5,
                unsharpMaskAmount: 0.0,
                sourceNote: "Tango XL / Aztek Premier specs; drumscanning.co.uk (10 µm aperture)",
                confidenceNote: "開口径10µm: 高, 色NRなし: 高, lensBlurUM(MTF 0.18規則): 低, PMT分光波長: 低"
            )
        }
    }
}

public struct ScannerLevelEndpoints: Sendable, Equatable {
    public let yWhite: Double
    public let yBlack: Double
}

public struct ScannerParams: Codable, Sendable, Equatable {
    public struct Optics: Codable, Sendable, Equatable {
        public var lensBlurUM: Double
        public var chromaNREnabled: Bool
        public var chromaNRAmount: Double
        public var chromaNRSigmaUM: Double
        public var unsharpMaskEnabled: Bool
        public var unsharpMaskSigmaUM: Double
        public var unsharpMaskAmount: Double
        /// Scanner profiles enable automatic black and white points.
        public var autoLevels: Bool

        public init(
            lensBlurUM: Double,
            chromaNREnabled: Bool,
            chromaNRAmount: Double,
            chromaNRSigmaUM: Double,
            unsharpMaskEnabled: Bool,
            unsharpMaskSigmaUM: Double,
            unsharpMaskAmount: Double,
            autoLevels: Bool
        ) {
            self.lensBlurUM = lensBlurUM
            self.chromaNREnabled = chromaNREnabled
            self.chromaNRAmount = chromaNRAmount
            self.chromaNRSigmaUM = chromaNRSigmaUM
            self.unsharpMaskEnabled = unsharpMaskEnabled
            self.unsharpMaskSigmaUM = unsharpMaskSigmaUM
            self.unsharpMaskAmount = unsharpMaskAmount
            self.autoLevels = autoLevels
        }

        enum CodingKeys: String, CodingKey {
            case lensBlurUM, chromaNREnabled, chromaNRAmount, chromaNRSigmaUM
            case unsharpMaskEnabled, unsharpMaskSigmaUM, unsharpMaskAmount
            case autoLevels = "auto_levels"
        }

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            lensBlurUM = try c.decode(Double.self, forKey: .lensBlurUM)
            chromaNREnabled = try c.decode(Bool.self, forKey: .chromaNREnabled)
            chromaNRAmount = try c.decode(Double.self, forKey: .chromaNRAmount)
            chromaNRSigmaUM = try c.decode(Double.self, forKey: .chromaNRSigmaUM)
            unsharpMaskEnabled = try c.decode(Bool.self, forKey: .unsharpMaskEnabled)
            unsharpMaskSigmaUM = try c.decode(Double.self, forKey: .unsharpMaskSigmaUM)
            unsharpMaskAmount = try c.decode(Double.self, forKey: .unsharpMaskAmount)
            autoLevels = try c.decodeIfPresent(Bool.self, forKey: .autoLevels) ?? false
        }
    }

    public var optics: Optics {
        get {
            Optics(
                lensBlurUM: lensBlurUM,
                chromaNREnabled: chromaNREnabled,
                chromaNRAmount: chromaNRAmount,
                chromaNRSigmaUM: chromaNRSigmaUM,
                unsharpMaskEnabled: unsharpMaskEnabled,
                unsharpMaskSigmaUM: unsharpMaskSigmaUM,
                unsharpMaskAmount: unsharpMaskAmount,
                autoLevels: autoLevels
            )
        }
        set {
            lensBlurUM = newValue.lensBlurUM
            chromaNREnabled = newValue.chromaNREnabled
            chromaNRAmount = newValue.chromaNRAmount
            chromaNRSigmaUM = newValue.chromaNRSigmaUM
            unsharpMaskEnabled = newValue.unsharpMaskEnabled
            unsharpMaskSigmaUM = newValue.unsharpMaskSigmaUM
            unsharpMaskAmount = newValue.unsharpMaskAmount
            autoLevels = newValue.autoLevels
        }
    }

    public var isBypassed: Bool { optics == ScannerParams().optics }

    public var scannerModel: ScannerModel
    public var lensBlurUM: Double
    public var autoLevels: Bool
    public var whiteLevelShift: Double? {
        didSet { if whiteLevelShift?.isFinite == false { whiteLevelShift = 0 } }
    }
    public var blackLevelShift: Double? {
        didSet { if blackLevelShift?.isFinite == false { blackLevelShift = 0 } }
    }
    /// Relative output tone-curve contrast strength (`0.0` = flat linear, `1.0` = scanner lab default, `1.5` = high contrast).
    public var toneContrast: Double
    /// Per-channel preference relative to standard development, retained across stocks and scanners.
    public var negativeGammaRatio = SIMD3<Double>(repeating: 1)
    public var chromaNREnabled: Bool
    public var chromaNRAmount: Double
    public var chromaNRSigmaUM: Double
    public var unsharpMaskEnabled: Bool
    public var unsharpMaskSigmaUM: Double
    public var unsharpMaskAmount: Double

    enum CodingKeys: String, CodingKey {
        case scannerModel = "scanner_model"
        case lensBlurUM = "lens_blur_um"
        case autoLevels = "auto_levels"
        case whiteLevelShift = "white_level_shift"
        case blackLevelShift = "black_level_shift"
        case negativeGammaRatio = "negative_gamma_ratio"
        case toneContrast = "tone_contrast"
        case chromaNREnabled = "chroma_nr_enabled"
        case chromaNRAmount = "chroma_nr_amount"
        case chromaNRSigmaUM = "chroma_nr_sigma_um"
        case unsharpMaskEnabled = "unsharp_mask_enabled"
        case unsharpMaskSigmaUM = "unsharp_mask_sigma_um"
        case unsharpMaskAmount = "unsharp_mask_amount"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let def = ScannerParams()
        let model = try c.decodeIfPresent(String.self, forKey: .scannerModel)
        self.scannerModel = model.flatMap(ScannerModel.init(rawValue:)) ?? .hs1800
        self.lensBlurUM = max(try c.decodeIfPresent(Double.self, forKey: .lensBlurUM) ?? def.lensBlurUM, 0.0)
        self.autoLevels = try c.decodeIfPresent(Bool.self, forKey: .autoLevels) ?? def.autoLevels
        let whiteLevelShift = try c.decodeIfPresent(Double.self, forKey: .whiteLevelShift)
        self.whiteLevelShift = whiteLevelShift?.isFinite == false ? 0 : whiteLevelShift
        let blackLevelShift = try c.decodeIfPresent(Double.self, forKey: .blackLevelShift)
        self.blackLevelShift = blackLevelShift?.isFinite == false ? 0 : blackLevelShift
        var ratio = (try? c.decode(SIMD3<Double>.self, forKey: .negativeGammaRatio)) ?? def.negativeGammaRatio
        for ch in 0..<3 where !ratio[ch].isFinite || ratio[ch] <= 0 { ratio[ch] = 1 }
        self.negativeGammaRatio = ratio
        self.toneContrast = min(max(try c.decodeIfPresent(Double.self, forKey: .toneContrast) ?? def.toneContrast, 0.0), 3.0)
        self.chromaNREnabled = try c.decodeIfPresent(Bool.self, forKey: .chromaNREnabled) ?? false
        self.chromaNRAmount = max(try c.decodeIfPresent(Double.self, forKey: .chromaNRAmount) ?? 0.0, 0.0)
        self.chromaNRSigmaUM = max(try c.decodeIfPresent(Double.self, forKey: .chromaNRSigmaUM) ?? def.chromaNRSigmaUM, 0.0)
        self.unsharpMaskEnabled = try c.decodeIfPresent(Bool.self, forKey: .unsharpMaskEnabled) ?? def.unsharpMaskEnabled
        self.unsharpMaskSigmaUM = max(try c.decodeIfPresent(Double.self, forKey: .unsharpMaskSigmaUM) ?? def.unsharpMaskSigmaUM, 0.0)
        self.unsharpMaskAmount = max(try c.decodeIfPresent(Double.self, forKey: .unsharpMaskAmount) ?? def.unsharpMaskAmount, 0.0)
    }

    private static let autoWhite = 0.98
    private static let autoBlack = 0.01

    // nil follows the scanner profile. Explicit zero always leaves the material endpoint alone.
    var hasLevelCorrection: Bool {
        (whiteLevelShift.map { $0 != 0 } ?? autoLevels) || (blackLevelShift.map { $0 != 0 } ?? autoLevels)
    }

    public func defaultLevelShifts(for ends: ScannerLevelEndpoints) -> (white: Double, black: Double) {
        guard autoLevels else { return (0, 0) }
        return (Self.autoWhite - CCTF.encodeSRGB(ends.yWhite), Self.autoBlack - CCTF.encodeSRGB(ends.yBlack))
    }

    func levelTransform(yWhite: Double, yBlack: Double) -> (m: Double, q: Double) {
        guard hasLevelCorrection else { return (1, 0) }
        func target(_ y: Double, auto: Double, shift: Double?) -> Double {
            guard let shift else { return autoLevels ? CCTF.decodeSRGB(auto) : y }
            return shift == 0 ? y : CCTF.decodeSRGB(CCTF.encodeSRGB(y) + shift)
        }
        let white = target(yWhite, auto: Self.autoWhite, shift: whiteLevelShift)
        let black = target(yBlack, auto: Self.autoBlack, shift: blackLevelShift)
        // Preserve the original automatic mapping, including its denominator.
        let m = (white - black) / (yWhite - yBlack + (autoLevels ? 1e-10 : 0))
        return (m, black - m * yBlack)
    }

    public static let negativeGammaRange = 0.20...1.00

    public func referenceGamma(film: Profile) -> SIMD3<Double> {
        let gamma = ScannerProfileSpec.negativeGamma[scannerModel]?[film.info.stock] ?? SIMD3(repeating: 1)
        return film.isBW ? SIMD3(repeating: gamma.y) : gamma
    }

    public func negativeGamma(film: Profile) -> SIMD3<Double> {
        let ratio = film.isBW ? SIMD3(repeating: negativeGammaRatio.y) : negativeGammaRatio
        var gamma = referenceGamma(film: film) * ratio
        let range = Self.negativeGammaRange
        for ch in 0..<3 { gamma[ch] = min(max(gamma[ch], range.lowerBound), range.upperBound) }
        return gamma
    }

    public mutating func setNegativeGamma(_ value: Double, channel: Int, film: Profile) {
        let range = Self.negativeGammaRange
        let actual = min(max(value, range.lowerBound), range.upperBound)
        let index = film.isBW ? 1 : channel
        negativeGammaRatio[index] = actual / referenceGamma(film: film)[index]
    }

    func inverseGamma(film: Profile) -> SIMD3<Double> {
        let one = SIMD3<Double>(repeating: 1)
        return film.isPositive ? one : one / negativeGamma(film: film)
    }

    public mutating func applyProfileDefaults(for model: ScannerModel) {
        let s = ScannerProfileSpec.spec(for: model)
        scannerModel = model
        lensBlurUM = s.lensBlurUM
        chromaNREnabled = s.chromaNREnabled
        chromaNRAmount = s.chromaNRAmount
        chromaNRSigmaUM = s.chromaNRSigmaUM
        unsharpMaskEnabled = s.unsharpMaskEnabled
        unsharpMaskSigmaUM = s.unsharpMaskSigmaUM
        unsharpMaskAmount = s.unsharpMaskAmount
        autoLevels = true
    }

    /// Neutral optics represent the print path without a scanner.
    public init(
        scannerModel: ScannerModel = .hs1800,
        lensBlurUM: Double = 0.0,
        autoLevels: Bool = false,
        whiteLevelShift: Double? = nil,
        blackLevelShift: Double? = nil,
        toneContrast: Double = 1.0,
        chromaNREnabled: Bool = false,
        chromaNRAmount: Double = 0.0,
        chromaNRSigmaUM: Double = ScannerProfileSpec.spec(for: .hs1800).chromaNRSigmaUM,
        unsharpMaskEnabled: Bool = false,
        unsharpMaskSigmaUM: Double = ScannerProfileSpec.spec(for: .hs1800).unsharpMaskSigmaUM,
        unsharpMaskAmount: Double = 0.0
    ) {
        self.scannerModel = scannerModel
        self.lensBlurUM = max(lensBlurUM, 0.0)
        self.autoLevels = autoLevels
        self.whiteLevelShift = whiteLevelShift?.isFinite == false ? 0 : whiteLevelShift
        self.blackLevelShift = blackLevelShift?.isFinite == false ? 0 : blackLevelShift
        self.toneContrast = min(max(toneContrast, 0.0), 3.0)
        self.chromaNREnabled = chromaNREnabled
        self.chromaNRAmount = max(chromaNRAmount, 0.0)
        self.chromaNRSigmaUM = max(chromaNRSigmaUM, 0.0)
        self.unsharpMaskEnabled = unsharpMaskEnabled
        self.unsharpMaskSigmaUM = max(unsharpMaskSigmaUM, 0.0)
        self.unsharpMaskAmount = max(unsharpMaskAmount, 0.0)
    }
}

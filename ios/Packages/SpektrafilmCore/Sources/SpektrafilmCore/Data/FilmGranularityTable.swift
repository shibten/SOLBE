import Foundation
import simd

/// Reference optical density condition under which a manufacturer's 48 µm diffuse RMS
/// granularity is measured.
public enum GranularityDensityReference: Equatable, Sendable {
    /// Net density above D-min (e.g. +1.0 OD above D-min).
    case aboveDMin(Double)
    /// Gross diffuse visual density including base+fog (e.g. gross 1.0 OD).
    case grossVisual(Double)

    /// Equivalent density coordinate in Spektrafilm's D-min-normalized CMY curve space.
    public func normalizedDensity(dMin: Double) -> Double {
        switch self {
        case .aboveDMin(let net):
            return net
        case .grossVisual(let gross):
            return max(gross - dMin, 0.0)
        }
    }
}

/// Provenance of a film stock's 48 µm RMS granularity value.
public enum GranularityDataSource: String, Equatable, Sendable {
    /// Exact scalar 48 µm diffuse RMS granularity published in the manufacturer datasheet.
    case publishedScalarRMS
    /// Digitized from the manufacturer datasheet's Status M 48 µm diffuse RMS granularity curves
    /// via axis-tick calibration and vector/pixel coordinate conversion at +1.0 OD above D-min.
    case digitizedCurveRMS
    /// Estimated from published Kodak Print Grain Index (PGI) using Kodak's published PGI-RMS
    /// log slope (Kane & Cookingham 1998 IS&T PICS Eq. 4: ΔPGI = 100.8·Δlog10(RMS)) anchored
    /// to same-speed/generation C-41 films with published 48 µm diffuse RMS.
    case estimatedFromPGI
    /// Estimated push-processed granularity derived from the base stock's estimated RMS and
    /// Kodak's published push/pull granularity shift (+10–12 units for Push 2 + underexposure).
    case estimatedPush
    /// Generic color-negative baseline fallback (RMS 4, 48 µm, +1.0 above D-min) for unknown stocks.
    case fallbackDefault
}

/// Provenance of per-channel `(R, G, B)` 48 µm diffuse RMS granularity values (`rms48UMRGB`).
public enum GranularityRGBSource: String, Equatable, Sendable {
    /// Digitized directly from official manufacturer Status M R/G/B granularity curves.
    case digitizedCurveRGB
    /// Estimated by splitting the stock's visual 48 µm RMS across R/G/B using the ISO-dependent
    /// Status M ratio regression from Kodak VISION3 50D / 200T / 250D / 500T (`R² = 0.93` on B/G),
    /// preserving the stock's exact CIE-Y visual 48 µm RMS.
    case estimatedFromCNegRegression
    /// Estimated by splitting the stock's published scalar visual 48 µm RMS across R/G/B using
    /// Kodak Ektachrome 100D 5294/7294 Status A R/G/B ratios (`H-1-5294 p.3`: R/G=1.484, B/G=2.252),
    /// preserving the stock's exact CIE-Y visual 48 µm RMS.
    case estimatedFromReversalCurve
    /// No per-channel breakdown (scalar visual RMS applied uniformly across R/G/B).
    case none
}

/// A single digitized point on a manufacturer's 48 µm diffuse RMS granularity curve
/// (`deltaD` = net Status M density above D-min, `rms48UM` = 1000×σ_D).
public struct GranularityCurvePoint: Equatable, Sendable {
    public let deltaD: Double
    public let rms48UM: Double

    public init(_ deltaD: Double, _ rms48UM: Double) {
        self.deltaD = deltaD
        self.rms48UM = rms48UM
    }
}

/// Digitized per-channel Status M 48 µm diffuse RMS granularity vs net density curves.
/// `b` is `nil` when omitted from the manufacturer datasheet (e.g., Kodak VISION3 200T H-1-5213 p.3).
public struct GranularityCurvesRGB: Equatable, Sendable {
    public let r: [GranularityCurvePoint]
    public let g: [GranularityCurvePoint]
    public let b: [GranularityCurvePoint]?

    public init(
        r: [GranularityCurvePoint],
        g: [GranularityCurvePoint],
        b: [GranularityCurvePoint]?
    ) {
        self.r = r
        self.g = g
        self.b = b
    }

    public func points(forChannel ch: Int) -> [GranularityCurvePoint]? {
        switch ch {
        case 0: return r
        case 1: return g
        case 2: return b
        default: return nil
        }
    }
}

/// Published (or explicitly documented fallback) granularity specification for a filming stock.
public struct FilmGranularitySpec: Equatable, Sendable {
    public let stock: String
    /// Visual 48 µm diffuse RMS granularity in standard 1000×σ_D units (e.g. 4 => 0.004 OD).
    /// For `.digitizedCurveRMS` stocks, this is the CIE-Y independent-layer visual combination
    /// `sqrt(sum_c (w_c * rms_c)^2)` of the digitized Status M channel values (R/G only for 200T).
    public let rms48UM: Double
    /// Optional per-channel Status M 48 µm diffuse RMS granularity `(R, G, B)` in 1000×σ_D units
    /// digitized from datasheet curves. A `.nan` component denotes a channel omitted from the
    /// published graph (Kodak H-1-5213 p.3 omits the B granularity curve for VISION3 200T).
    public let rms48UMRGB: SIMD3<Double>?
    /// Optional full-range digitized Status M 48 µm diffuse RMS vs net density curves `(ΔD, RMS)`.
    /// Populated for the 5 Kodak cinema stocks whose datasheets publish full granularity curves.
    public let rmsCurvesRGB: GranularityCurvesRGB?
    /// Combined reading uncertainty (±1000×σ_D) for `.digitizedCurveRMS` visual RMS, when applicable.
    public let readingUncertaintyRMS: Double?
    public let referenceDensity: GranularityDensityReference
    public let apertureDiameterUM: Double
    public let isDiffuse: Bool
    public let dataSource: GranularityDataSource
    /// Provenance of `rms48UMRGB` (official curve vs. empirical C-41/reversal ratio transfer).
    public let rgbDataSource: GranularityRGBSource
    /// Published Kodak Print Grain Index for 135 format, 4×6 print (4.4×), when applicable.
    public let publishedPGI135_4x6: String?
    /// One-line primary source citation (publication code, page, and URL).
    public let citation: String

    /// Target visual 48 µm diffuse RMS standard deviation in optical density (OD) units.
    public var targetRMSOD: Double { rms48UM * 0.001 }

    /// True when `rms48UM` is an estimated value rather than a manufacturer-published or curve-digitized RMS.
    public var isEstimated: Bool {
        dataSource == .estimatedFromPGI || dataSource == .estimatedPush
    }

    /// True when `rms48UM` is the generic fallback baseline for an unrecognized stock.
    public var isFallback: Bool {
        dataSource == .fallbackDefault
    }

    public init(
        stock: String,
        rms48UM: Double,
        rms48UMRGB: SIMD3<Double>? = nil,
        rmsCurvesRGB: GranularityCurvesRGB? = nil,
        readingUncertaintyRMS: Double? = nil,
        referenceDensity: GranularityDensityReference,
        apertureDiameterUM: Double = 48.0,
        isDiffuse: Bool = true,
        dataSource: GranularityDataSource,
        rgbDataSource: GranularityRGBSource = .none,
        publishedPGI135_4x6: String? = nil,
        citation: String
    ) {
        self.stock = stock
        self.rms48UM = rms48UM
        self.rms48UMRGB = rms48UMRGB
        self.rmsCurvesRGB = rmsCurvesRGB
        self.readingUncertaintyRMS = readingUncertaintyRMS
        self.referenceDensity = referenceDensity
        self.apertureDiameterUM = apertureDiameterUM
        self.isDiffuse = isDiffuse
        self.dataSource = dataSource
        self.rgbDataSource = rgbDataSource
        self.publishedPGI135_4x6 = publishedPGI135_4x6
        self.citation = citation
    }
}

/// Manufacturer-grounded 48 µm diffuse RMS granularity table for all 20 filming stocks
/// bundled in Spektrafilm.
///
/// Policy for stocks without a published scalar or curve RMS:
/// - Never fabricate or guess missing RMS values, and never apply unsourced PGI-to-RMS formulas
///   (Kodak E-58 explicitly states PGI replaces RMS with a different scale that cannot be compared).
/// - Kodak cinema stocks (VISION3 / VERITA) are digitized directly from their official p.3 Status M
///   Diffuse RMS Granularity curves via axis-tick calibration at +1.0 OD above each channel's D-min.
/// - Kodak still C-41 stocks publishing PGI only (even in legacy sheets such as E-190) explicitly
///   fall back to the published color-negative scalar baseline (RMS = 4 at 48 µm, +1.0 above D-min,
///   established by Fujicolor C200 / PRO 400H / Superia X-TRA 400).
public enum FilmGranularityTable {
    /// Published color-negative baseline (RMS 4 = 0.004 OD at 48 µm, +1.0 above D-min).
    public static let colorNegativeBaselineRMS: Double = 4.0

    public static let entries: [String: FilmGranularitySpec] = [
        // MARK: - Group 1: Published Scalar 48 µm Diffuse RMS (7 stocks)
        "fujifilm_c200": FilmGranularitySpec(
            stock: "fujifilm_c200",
            rms48UM: 4.0,
            rms48UMRGB: SIMD3<Double>(4.69, 5.27, 12.27),
            referenceDensity: .aboveDMin(1.0),
            dataSource: .publishedScalarRMS,
            rgbDataSource: .estimatedFromCNegRegression,
            citation: "Fujifilm AF3-0249E p.5 — https://asset.fujifilm.com/master/emea/files/2020-10/98c3d5087c253f51c132a5d46059f131/films_c200_datasheet_01.pdf"
        ),
        "fujifilm_pro_400h": FilmGranularitySpec(
            stock: "fujifilm_pro_400h",
            rms48UM: 4.0,
            rms48UMRGB: SIMD3<Double>(4.47, 5.26, 13.56),
            referenceDensity: .aboveDMin(1.0),
            dataSource: .publishedScalarRMS,
            rgbDataSource: .estimatedFromCNegRegression,
            citation: "Fujifilm AF3-176E p.7 — https://asset.fujifilm.com/master/emea/files/2020-10/a6cb96275e4957ddc7b3ca932b7755e5/films_pro-400h_datasheet_01.pdf"
        ),
        "fujifilm_xtra_400": FilmGranularitySpec(
            stock: "fujifilm_xtra_400",
            rms48UM: 4.0,
            rms48UMRGB: SIMD3<Double>(4.47, 5.26, 13.56),
            referenceDensity: .aboveDMin(1.0),
            dataSource: .publishedScalarRMS,
            rgbDataSource: .estimatedFromCNegRegression,
            citation: "Fujifilm AF3-0217E p.5 — https://asset.fujifilm.com/master/emea/files/2020-10/9a958fdcc6bd1442a06f71e134b811f6/films_superia-xtra400_datasheet_01.pdf"
        ),
        "fujifilm_provia_100f": FilmGranularitySpec(
            stock: "fujifilm_provia_100f",
            rms48UM: 8.0,
            rms48UMRGB: SIMD3<Double>(14.87, 10.02, 22.57),
            referenceDensity: .aboveDMin(1.0),
            dataSource: .publishedScalarRMS,
            rgbDataSource: .estimatedFromReversalCurve,
            citation: "Fujifilm AF3-036E p.5 — https://asset.fujifilm.com/master/emea/files/2020-10/2c27854d5609945fbe7e48afc61f815d/films_provia-100f_datasheet_01.pdf"
        ),
        "fujifilm_velvia_100": FilmGranularitySpec(
            stock: "fujifilm_velvia_100",
            rms48UM: 8.0,
            rms48UMRGB: SIMD3<Double>(14.87, 10.02, 22.57),
            referenceDensity: .grossVisual(1.0),
            dataSource: .publishedScalarRMS,
            rgbDataSource: .estimatedFromReversalCurve,
            citation: "Fujifilm AF3-202E p.8 — https://asset.fujifilm.com/master/emea/files/2020-10/2f3c7f90a0b0c6e605e84f98b7d489c2/films_velvia-100_datasheet_01.pdf"
        ),
        "kodak_ektachrome_100": FilmGranularitySpec(
            stock: "kodak_ektachrome_100",
            rms48UM: 8.0,
            rms48UMRGB: SIMD3<Double>(14.87, 10.02, 22.57),
            referenceDensity: .grossVisual(1.0),
            dataSource: .publishedScalarRMS,
            rgbDataSource: .estimatedFromReversalCurve,
            citation: "Kodak E-4000 p.3 — https://business.kodakmoments.com/sites/default/files/files/products/e4000_ektachrome_100.pdf"
        ),
        "kodak_kodachrome_64": FilmGranularitySpec(
            stock: "kodak_kodachrome_64",
            rms48UM: 10.0,
            rms48UMRGB: SIMD3<Double>(18.59, 12.52, 28.21),
            referenceDensity: .grossVisual(1.0),
            dataSource: .publishedScalarRMS,
            rgbDataSource: .estimatedFromReversalCurve,
            citation: "Kodak E-88 p.3 (cited in Conservation OnLine v24) — https://cool.culturalheritage.org/videopreservation/library/film_grain_resolution_and_perception_v24.pdf"
        ),

        // MARK: - Group 2: Digitized from Published Status M Diffuse RMS Curves (5 cine stocks)
        "kodak_vision3_50d": FilmGranularitySpec(
            stock: "kodak_vision3_50d",
            rms48UM: 3.46,
            rms48UMRGB: SIMD3<Double>(4.57, 4.56, 8.33),
            rmsCurvesRGB: GranularityCurvesRGB(
                r: [
                    .init(0.10, 6.39), .init(0.25, 5.73), .init(0.50, 4.76), .init(0.75, 4.54),
                    .init(1.00, 4.57), .init(1.25, 3.96), .init(1.50, 3.39), .init(1.75, 2.56),
                ],
                g: [
                    .init(0.10, 5.64), .init(0.25, 5.96), .init(0.50, 4.77), .init(0.75, 4.61),
                    .init(1.00, 4.56), .init(1.25, 4.65), .init(1.50, 4.81), .init(1.75, 4.32),
                ],
                b: [
                    .init(0.10, 11.72), .init(0.25, 10.38), .init(0.50, 10.27), .init(0.75, 9.28),
                    .init(1.00, 8.33), .init(1.25, 8.55), .init(1.50, 7.95), .init(1.75, 6.46),
                ]
            ),
            readingUncertaintyRMS: 0.13,
            referenceDensity: .aboveDMin(1.0),
            dataSource: .digitizedCurveRMS,
            rgbDataSource: .digitizedCurveRGB,
            citation: "Kodak H-1-5203 p.3 (Status M R=4.57±0.19, G=4.56±0.19, B=8.33±0.21 at +1.0 above D-min; full ΔD=0.10–1.75 curves digitized; visual=3.46±0.13) — https://www.kodak.com/content/products-brochures/Film/VISION3_50D_5203_TI-2657_Technical-Data_EN.pdf"
        ),
        "kodak_vision3_200t": FilmGranularitySpec(
            stock: "kodak_vision3_200t",
            rms48UM: 4.82,
            rms48UMRGB: SIMD3<Double>(5.20, 6.37, 15.39),
            rmsCurvesRGB: GranularityCurvesRGB(
                r: [
                    .init(0.10, 9.04), .init(0.25, 9.03), .init(0.50, 6.46), .init(0.75, 5.39),
                    .init(1.00, 5.20), .init(1.25, 5.31), .init(1.50, 4.97), .init(1.75, 4.30),
                ],
                g: [
                    .init(0.10, 8.90), .init(0.25, 9.19), .init(0.50, 7.71), .init(0.75, 6.69),
                    .init(1.00, 6.37), .init(1.25, 6.69), .init(1.50, 6.36), .init(1.75, 5.75),
                ],
                b: [
                    .init(0.10, 20.00), .init(0.25, 20.70), .init(0.50, 15.54), .init(0.75, 14.69),
                    .init(1.00, 15.39), .init(1.25, 15.94), .init(1.50, 15.36), .init(1.75, 13.90),
                ]
            ),
            readingUncertaintyRMS: 0.12,
            referenceDensity: .aboveDMin(1.0),
            dataSource: .digitizedCurveRMS,
            rgbDataSource: .digitizedCurveRGB,
            citation: "Kodak H-1-5213 p.3 (R/G) + H-1-5213t p.4 vector PDF (B recovered: Status M R=5.20, G=6.37, B=15.39 at +1.0 above D-min; full ΔD=0.10–1.75 R/G/B curves; visual=4.82±0.12) — https://www.kodak.com/content/products-brochures/Film/VISION3-200T-Color-Negative-Film-7213-TECHNICAL-DATA.pdf"
        ),
        "kodak_vision3_250d": FilmGranularitySpec(
            stock: "kodak_vision3_250d",
            rms48UM: 4.78,
            rms48UMRGB: SIMD3<Double>(5.39, 6.32, 14.34),
            rmsCurvesRGB: GranularityCurvesRGB(
                r: [
                    .init(0.10, 10.15), .init(0.25, 8.83), .init(0.50, 7.33), .init(0.75, 6.09),
                    .init(1.00, 5.39), .init(1.25, 5.16), .init(1.50, 4.58), .init(1.75, 4.21),
                ],
                g: [
                    .init(0.10, 9.81), .init(0.25, 9.55), .init(0.50, 7.98), .init(0.75, 6.52),
                    .init(1.00, 6.32), .init(1.25, 6.65), .init(1.50, 6.87), .init(1.75, 6.18),
                ],
                b: [
                    .init(0.10, 15.33), .init(0.25, 15.63), .init(0.50, 13.13), .init(0.75, 12.50),
                    .init(1.00, 14.34), .init(1.25, 13.37), .init(1.50, 12.10), .init(1.75, 10.12),
                ]
            ),
            readingUncertaintyRMS: 0.07,
            referenceDensity: .aboveDMin(1.0),
            dataSource: .digitizedCurveRMS,
            rgbDataSource: .digitizedCurveRGB,
            citation: "Kodak H-1-5207 p.3 (Status M R=5.39±0.09, G=6.32±0.11, B=14.34±0.24 at +1.0 above D-min; full ΔD=0.10–1.75 curves digitized; visual=4.78±0.07) — https://www.kodak.com/content/products-brochures/Film/VISION3-250D-Technical-Data-EN.pdf"
        ),
        "kodak_vision3_500t": FilmGranularitySpec(
            stock: "kodak_vision3_500t",
            rms48UM: 5.45,
            rms48UMRGB: SIMD3<Double>(6.39, 7.12, 19.26),
            rmsCurvesRGB: GranularityCurvesRGB(
                r: [
                    .init(0.25, 8.97), .init(0.50, 7.07), .init(0.75, 6.13), .init(1.00, 6.39),
                    .init(1.25, 6.03), .init(1.50, 5.67), .init(1.75, 5.12),
                ],
                g: [
                    .init(0.10, 9.42), .init(0.25, 10.23), .init(0.50, 9.47), .init(0.75, 8.22),
                    .init(1.00, 7.12), .init(1.25, 7.98), .init(1.50, 8.22), .init(1.75, 7.63),
                ],
                b: [
                    .init(0.10, 30.71), .init(0.25, 30.89), .init(0.50, 24.40), .init(0.75, 19.81),
                    .init(1.00, 19.26), .init(1.25, 20.17), .init(1.50, 19.94), .init(1.75, 15.90),
                ]
            ),
            readingUncertaintyRMS: 0.08,
            referenceDensity: .aboveDMin(1.0),
            dataSource: .digitizedCurveRMS,
            rgbDataSource: .digitizedCurveRGB,
            citation: "Kodak H-1-5219 p.3 (Status M R=6.39±0.11, G=7.12±0.12, B=19.26±0.33 at +1.0 above D-min; full ΔD=0.10–1.75 curves digitized; visual=5.45±0.08) — https://www.kodak.com/content/products-brochures/Film/VISION3_5219_7219_Technical-data.pdf"
        ),
        "kodak_verita_200d": FilmGranularitySpec(
            stock: "kodak_verita_200d",
            rms48UM: 5.21,
            rms48UMRGB: SIMD3<Double>(7.47, 6.69, 18.36),
            rmsCurvesRGB: GranularityCurvesRGB(
                r: [
                    .init(0.00, 7.36), .init(0.10, 12.23), .init(0.25, 13.81), .init(0.50, 11.45),
                    .init(0.75, 7.64), .init(1.00, 7.47), .init(1.25, 7.81), .init(1.50, 7.76),
                    .init(1.75, 7.24), .init(2.00, 6.85),
                ],
                g: [
                    .init(0.00, 5.97), .init(0.10, 9.39), .init(0.25, 9.49), .init(0.50, 8.04),
                    .init(0.75, 7.01), .init(1.00, 6.69), .init(1.25, 6.77), .init(1.50, 6.67),
                    .init(1.75, 6.20),
                ],
                b: [
                    .init(0.00, 9.17), .init(0.10, 16.32), .init(0.25, 19.21), .init(0.50, 20.07),
                    .init(0.75, 18.76), .init(1.00, 18.36), .init(1.25, 17.47), .init(1.50, 15.64),
                    .init(1.75, 14.40), .init(2.00, 13.50),
                ]
            ),
            readingUncertaintyRMS: 0.03,
            referenceDensity: .aboveDMin(1.0),
            dataSource: .digitizedCurveRMS,
            rgbDataSource: .digitizedCurveRGB,
            citation: "Kodak H-1-5206 p.3 vector PDF (Status M R=7.47±0.06, G=6.69±0.05, B=18.36±0.15 at +1.0 above D-min; full ΔD=0.00–2.00 vector curves digitized; visual=5.21±0.03) — https://www.kodak.com/content/pdfs/motion/KODAK-VERITA-200D-5206-7206-technical-information.pdf"
        ),

        // MARK: - Group 3: Estimated from Published PGI + Kodak Log-Slope (Kane 1998) & Same-Speed C-41 Anchors (8 still C-41 stocks)
        // Model: PGI(135, 4.4x) = A + 100.8 * log10(RMS_48um), slope 100.8 from Kane & Cookingham
        // (Eastman Kodak, IS&T PICS 1998, p.193 Eq. 4) + Kodak E-58 p.2; intercept A = -22.08 ± 1.49
        // anchored to Fujicolor PRO 160S/160C (RMS 3) ↔ Portra 160 (PGI 28), PRO 400H (RMS 4) ↔
        // Portra 400 (PGI 37), PRO 800Z (RMS 5) ↔ Portra 800 (PGI 48) (AF3-207U pp.29-31).
        "kodak_ektar_100": FilmGranularitySpec(
            stock: "kodak_ektar_100",
            rms48UM: 2.4,
            rms48UMRGB: SIMD3<Double>(2.94, 3.17, 6.58),
            readingUncertaintyRMS: 0.5,
            referenceDensity: .aboveDMin(1.0),
            dataSource: .estimatedFromPGI,
            rgbDataSource: .estimatedFromCNegRegression,
            publishedPGI135_4x6: "<25",
            citation: "Estimated (Priority 2+3): Kodak E-4046 p.3 8x10 PGI=38 => 4.4x~16 (-22 offset), Kane & Cookingham 1998 Eq.4 (100.8·log10) + Fuji PRO 160S/400H/800Z anchor (A=-22.08) => 2.4±0.5 — https://business.kodakmoments.com/sites/default/files/files/products/e4046_ektar_100.pdf | https://www.imaging.org/common/uploaded%20files/pdfs/Papers/1998/PICS-0-43/628.pdf"
        ),
        "kodak_portra_160": FilmGranularitySpec(
            stock: "kodak_portra_160",
            rms48UM: 3.1,
            rms48UMRGB: SIMD3<Double>(3.69, 4.09, 9.18),
            readingUncertaintyRMS: 0.5,
            referenceDensity: .aboveDMin(1.0),
            dataSource: .estimatedFromPGI,
            rgbDataSource: .estimatedFromCNegRegression,
            publishedPGI135_4x6: "28",
            citation: "Estimated (Priority 2+3): Kodak E-4051 p.3 PGI=28, Kane & Cookingham 1998 Eq.4 (100.8·log10) + Fuji PRO 160S (RMS 3)/400H/800Z anchor (A=-22.08) => 3.1±0.5 — https://business.kodakmoments.com/sites/default/files/files/resources/e4051_Portra_160.pdf | https://www.imaging.org/common/uploaded%20files/pdfs/Papers/1998/PICS-0-43/628.pdf"
        ),
        "kodak_portra_400": FilmGranularitySpec(
            stock: "kodak_portra_400",
            rms48UM: 3.9,
            rms48UMRGB: SIMD3<Double>(4.36, 5.13, 13.22),
            readingUncertaintyRMS: 0.6,
            referenceDensity: .aboveDMin(1.0),
            dataSource: .estimatedFromPGI,
            rgbDataSource: .estimatedFromCNegRegression,
            publishedPGI135_4x6: "37",
            citation: "Estimated (Priority 2+3): Kodak E-4050 p.3 PGI=37, Kane & Cookingham 1998 Eq.4 (100.8·log10) + Fuji PRO 160S/400H (RMS 4)/800Z anchor (A=-22.08) => 3.9±0.6 — https://kodakprofessional.com/sites/default/files/2025-07/e4050.pdf | https://www.imaging.org/common/uploaded%20files/pdfs/Papers/1998/PICS-0-43/628.pdf"
        ),
        "kodak_gold_200": FilmGranularitySpec(
            stock: "kodak_gold_200",
            rms48UM: 4.5,
            rms48UMRGB: SIMD3<Double>(5.27, 5.93, 13.80),
            readingUncertaintyRMS: 0.7,
            referenceDensity: .aboveDMin(1.0),
            dataSource: .estimatedFromPGI,
            rgbDataSource: .estimatedFromCNegRegression,
            publishedPGI135_4x6: "44",
            citation: "Estimated (Priority 2+3): Kodak E-7022 p.3 PGI=44, Kane & Cookingham 1998 Eq.4 (100.8·log10) + Fuji PRO 160S/400H/800Z anchor (A=-22.08) => 4.5±0.7 — https://kodakprofessional.com/sites/default/files/wysiwyg/pro/resources/E7022%20Gold%20tech%20sheet.pdf | https://www.imaging.org/common/uploaded%20files/pdfs/Papers/1998/PICS-0-43/628.pdf"
        ),
        "kodak_ultramax_400": FilmGranularitySpec(
            stock: "kodak_ultramax_400",
            rms48UM: 4.7,
            rms48UMRGB: SIMD3<Double>(5.25, 6.18, 15.94),
            readingUncertaintyRMS: 0.7,
            referenceDensity: .aboveDMin(1.0),
            dataSource: .estimatedFromPGI,
            rgbDataSource: .estimatedFromCNegRegression,
            publishedPGI135_4x6: "46",
            citation: "Estimated (Priority 2+3): Kodak E-7023 p.3 PGI=46, Kane & Cookingham 1998 Eq.4 (100.8·log10) + Fuji PRO 160S/400H/800Z anchor (A=-22.08) => 4.7±0.7 — https://kodakprofessional.com/sites/default/files/wysiwyg/KodakUltraMax400TechSheet-1.pdf | https://www.imaging.org/common/uploaded%20files/pdfs/Papers/1998/PICS-0-43/628.pdf"
        ),
        "kodak_portra_800": FilmGranularitySpec(
            stock: "kodak_portra_800",
            rms48UM: 5.0,
            rms48UMRGB: SIMD3<Double>(5.31, 6.55, 18.55),
            readingUncertaintyRMS: 0.8,
            referenceDensity: .aboveDMin(1.0),
            dataSource: .estimatedFromPGI,
            rgbDataSource: .estimatedFromCNegRegression,
            publishedPGI135_4x6: "48",
            citation: "Estimated (Priority 2+3): Kodak E-4040 p.3 PGI=48, Kane & Cookingham 1998 Eq.4 (100.8·log10) + Fuji PRO 160S/400H/800Z (RMS 5) anchor (A=-22.08) => 5.0±0.8 — https://business.kodakmoments.com/sites/default/files/files/products/e4040_portra_800.pdf | https://www.imaging.org/common/uploaded%20files/pdfs/Papers/1998/PICS-0-43/628.pdf"
        ),
        "kodak_portra_800_push1": FilmGranularitySpec(
            stock: "kodak_portra_800_push1",
            rms48UM: 5.6,
            rms48UMRGB: SIMD3<Double>(5.95, 7.33, 20.78),
            readingUncertaintyRMS: 1.0,
            referenceDensity: .aboveDMin(1.0),
            dataSource: .estimatedPush,
            rgbDataSource: .estimatedFromCNegRegression,
            citation: "Estimated (Priority 3): Portra 800 base 5.0 × 1.134 (+5.5 granularity units, half of Kodak Push/Pull +10-12 units via Kane 1998 100.8·log10 slope) => 5.6±1.0 — https://www.kodak.com/en/motion/page/push-pull-processing/ | https://business.kodakmoments.com/sites/default/files/files/products/e4040_portra_800.pdf"
        ),
        "kodak_portra_800_push2": FilmGranularitySpec(
            stock: "kodak_portra_800_push2",
            rms48UM: 6.4,
            rms48UMRGB: SIMD3<Double>(6.80, 8.38, 23.75),
            readingUncertaintyRMS: 1.2,
            referenceDensity: .aboveDMin(1.0),
            dataSource: .estimatedPush,
            rgbDataSource: .estimatedFromCNegRegression,
            citation: "Estimated (Priority 3): Portra 800 base 5.0 × 1.286 (+11 granularity units, midpoint of Kodak Push/Pull +10-12 units via Kane 1998 100.8·log10 slope; cf. Fujicolor Superia 1600 RMS 7) => 6.4±1.2 — https://www.kodak.com/en/motion/page/push-pull-processing/ | https://filmcolors.org/wp-content/uploads/2025/12/Fujicolor-Superia-1600_AF3-145E.pdf"
        ),
    ]

    /// Returns the granularity spec for `stock`, or the color-negative baseline fallback for unknown stocks.
    public static func spec(forStock stock: String) -> FilmGranularitySpec {
        if let found = entries[stock] {
            return found
        }
        return FilmGranularitySpec(
            stock: stock,
            rms48UM: colorNegativeBaselineRMS,
            referenceDensity: .aboveDMin(1.0),
            dataSource: .fallbackDefault,
            citation: "Fallback color-negative baseline (RMS 4, 48 µm, +1.0 above D-min)"
        )
    }
}

/// Exact analytical calibration of the R2 physical dye-cloud grain model against a stock's
/// 48 µm circular-aperture diffuse RMS granularity using:
/// 1. 5-layer shared emulsion structure grounded in Kodak US6447986B1 Example 5 (per-channel
///    coupler laydown fractions `f_coup`, per-channel crystal ECDs and area ratios `∝ ECD²`,
///    and cloud sizes `FWHM = √(ECD² + 1.4²)` µm),
/// 2. 1 crystal = 1 dye cloud with lognormal single-cloud size dispersion (Mees & James 1967
///    pp. 38–40; Shaw 1969 *Appl. Opt.* 8(12):2389) generating fixed packed-site binomial
///    residual `r = 0.245`,
/// 3. Density-dependent local spatial DIR inhibition `δ_out = δ − α(ΔD)·(K_L * δ)` with
///    `α = γΔD/(1 + γΔD)` (`γ = 2.110`) and `K_L = 0.94·Gauss(σ_L) + 0.06·Exp_1Dsep(10·σ_L)`
///    (`σ_L = 5.074 µm`), and
/// 4. Upstream `DirCouplersParams` same-layer self-inhibition coupling (`Couplers.swift`,
///    Barr, Thirtle & Vittum 1969; Kennel, Sehlin et al. 1982 *SMPTE J.* p. 923).
public enum DyeCloudGranularityCalibration {
    /// Standard CIE visual luminance weights (D50/sRGB Y) for visual diffuse density D_V = Σ w_c D_c.
    public static let visualWeights = SIMD3<Double>(0.2126, 0.7152, 0.0722)

    /// Neutral default AgX particle area in `GrainParams` (where target RMS equals the datasheet spec).
    public static let defaultAgxParticleAreaUM2: Double = 0.2

    /// Number of shared emulsion speed sublayers (FF, F, M, S, SS).
    public static let sublayerCount: Int = 5

    /// Candidate crystal count per spatial cell for 1-crystal-1-cloud Binomial thinning.
    /// `N = 1`: a cell holding `N > 1` uniformly placed crystals loses the binomial suppression
    /// below the cell width and over-states variance (+25 % at 12 µm/px box average).
    public static let defaultTargetCellLambda: Double = 1.0

    /// Fixed high-density (`p = 1`) packed-site binomial residual variance fraction `r = 0.245`,
    /// physically generated on the explicit GPU path by `defaultCloudSizeSigmaLnR = 0.2878`.
    public static let defaultBinomialResidual: Double = 0.245

    /// Per-cloud lognormal linear-radius dispersion σ_ln(r) = 0.5 · s_{log10 A} · ln(10) = 0.2878,
    /// grounded in Mees & James (1967 pp. 38–40) and Shaw (1969 *Appl. Opt.* 8(12):2389) silver
    /// halide area dispersion s_{log10 A} ∈ [0.2, 0.5] (midpoint-low 0.25 => linear diameter CV ≈ 30%).
    /// Its clamped-lognormal area moments yield `1 − M1²/M2 ≈ 0.248` (`r_48 ≈ 0.240–0.246`),
    /// directly realizing `defaultBinomialResidual = 0.245` without double-counting.
    public static let defaultCloudSizeSigmaLnR: Double = 0.2878

    /// Lower/upper clamps on the lognormal cloud radius multiplier s_k so per-cloud support stays bounded.
    public static let defaultCloudSizeMinMult: Double = 0.5
    public static let defaultCloudSizeMaxMult: Double = 1.75

    /// Oxidized developer diffusion FWHM (µm) added in quadrature with crystal ECD.
    public static let developerDiffusionFWHMUM: Double = 1.4

    /// Analytical 2nd-cumulant density shift ensuring transmittance-mean equality
    /// `E[10^(-(D_mean + δ + shift))] = 10^(-D_mean)` across all formats and channels.
    public static func transmittanceMeanDensityShift(varianceOD: Double) -> Double {
        guard varianceOD > 0.0 else { return 0.0 }
        return 0.5 * log(10.0) * varianceOD
    }

    /// Per-channel silver halide crystal ECD (µm) for the 5 sublayers (US6447986B1 Example 5;
    /// Yellow sorted in descending ECD order). Channels are (R/Cyan, G/Magenta, B/Yellow).
    public static let sublayerECDUM: [SIMD3<Double>] = [
        SIMD3<Double>(3.90, 2.90, 2.67),
        SIMD3<Double>(2.50, 1.86, 1.26),
        SIMD3<Double>(1.24, 1.01, 1.22),
        SIMD3<Double>(0.80, 0.47, 0.99),
        SIMD3<Double>(0.43, 0.53, 0.53),
    ]

    /// Per-channel single dye-cloud FWHM (µm): `FWHM_l,c = √(ECD_l,c² + 1.4²)`.
    public static let sublayerFWHMUMRGB: [SIMD3<Double>] = {
        let d2 = developerDiffusionFWHMUM * developerDiffusionFWHMUM
        return sublayerECDUM.map { ecd in
            SIMD3<Double>(
                sqrt(ecd.x * ecd.x + d2),
                sqrt(ecd.y * ecd.y + d2),
                sqrt(ecd.z * ecd.z + d2)
            )
        }
    }()

    /// Physical single dye-cloud FWHM (µm) when speed sublayers are disabled.
    public static let singleLayerFWHMUMRGB: [SIMD3<Double>] = [SIMD3<Double>(repeating: 2.0)]

    /// Per-channel sublayer capacity fractions `f_coup` from US6447986B1 Example 5 coupler laydowns:
    /// - Cyan (R): `[113, 113, 226, 223, 223]` normalized
    /// - Magenta (G): `[35, 35, 179, 141.5, 141.5]` normalized
    /// - Yellow (B): average of Cyan and Magenta
    public static let sublayerFractions: [SIMD3<Double>] = {
        let rawC: [Double] = [113.0, 113.0, 226.0, 223.0, 223.0]
        let rawM: [Double] = [35.0, 35.0, 179.0, 141.5, 141.5]
        let sumC = rawC.reduce(0.0, +)
        let sumM = rawM.reduce(0.0, +)
        return (0..<sublayerCount).map { i in
            let fc = rawC[i] / sumC
            let fm = rawM[i] / sumM
            return SIMD3<Double>(fc, fm, 0.5 * (fc + fm))
        }
    }()

    /// Per-channel single-crystal dye-mass area weights `∝ ECD²`, normalized per channel so
    /// `Σ_l f_l,c · w_l,c = 1` (preserving exact intra-channel `ECD²` ratios while keeping
    /// inter-channel balance controlled by `grain.agxParticleScale` for scalar-RMS stocks).
    public static let sublayerAreaWeights: [SIMD3<Double>] = {
        var sumFW = SIMD3<Double>.zero
        for i in 0..<sublayerCount {
            let e = sublayerECDUM[i]
            let f = sublayerFractions[i]
            sumFW += SIMD3<Double>(f.x * e.x * e.x, f.y * e.y * e.y, f.z * e.z * e.z)
        }
        return (0..<sublayerCount).map { i in
            let e = sublayerECDUM[i]
            return SIMD3<Double>(
                (e.x * e.x) / max(sumFW.x, 1e-12),
                (e.y * e.y) / max(sumFW.y, 1e-12),
                (e.z * e.z) / max(sumFW.z, 1e-12)
            )
        }
    }()

    /// Spatial cell widths (µm) for the 5 speed sublayers: one crystal site per cell, at the
    /// crystal density of 8 sites in a (~1.75× max channel FWHM)² cell.
    public static let sublayerCellUM: [Double] = [7.2, 5.0, 3.3, 3.0, 2.6].map { $0 / 8.0.squareRoot() }

    /// Spatial cell width (µm) when speed sublayers are disabled.
    public static let singleLayerCellUM: [Double] = [3.4 / 8.0.squareRoot()]

    /// Spatial DIR local grain inhibition parameters (fitted from 5 cinema stocks' 14 RMS curves):
    ///   δ_out = δ − α(ΔD) · (K_L * δ),   α(ΔD) = γΔD / (1 + γΔD)
    ///   K_L = (1 − w_tail)·Gauss(σ_L) + w_tail·Exp_1Dsep(10·σ_L)
    public static let defaultSpatialDirGamma: Double = 2.110
    public static let defaultSpatialDirSigmaUM: Double = 5.074
    public static let defaultSpatialDirTailWeight: Double = 0.06
    public static let defaultSpatialDirTailUM: Double = 10.0 * defaultSpatialDirSigmaUM

    /// Pixel-to-pixel 1D weights of the spatial-DIR Gaussian `h[n] = ∫ Λ(n − x) G_σ(x) dx`, where
    /// `Λ` is the unit triangle (box ⋆ box). Pixel values are box averages of the continuous
    /// fluctuation field, so this is the pixel-domain transfer of the continuous Gaussian; it stays
    /// correct when σ is below one pixel, where point-sampled taps collapse to a delta.
    public static func spatialDirGaussianPixelWeights(
        sigmaUM: Double = defaultSpatialDirSigmaUM,
        pixelSizeUM: Double
    ) -> (radius: Int, weights: [Float]) {
        let s = max(sigmaUM / max(pixelSizeUM, 1e-9), 1e-6)
        let radius = Int(ceil(4.0 * s)) + 1
        let steps = 64
        var row = [Double](repeating: 0.0, count: 2 * radius + 1)
        var total = 0.0
        for i in 0..<row.count {
            let n = Double(i - radius)
            var acc = 0.0
            for j in 0..<steps {
                let u = -1.0 + (Double(j) + 0.5) * (2.0 / Double(steps))
                let x = n - u
                acc += (1.0 - abs(u)) * exp(-0.5 * (x / s) * (x / s))
            }
            row[i] = acc
            total += acc
        }
        return (radius, row.map { Float($0 / max(total, 1e-300)) })
    }

    /// Number of uniform α ∈ [0, 1] knots for the Gaussian-limit 5×5 post-short-DIR FIR LUT.
    public static let gaussianLimitDirAlphaKnots: Int = 9

    /// Computes 8-fold symmetric 5×5 zero-phase FIR taps `(h00, h10, h11, h20, h21, h22)` across
    /// `knotCount` uniform knots `α ∈ [0, 1]` matching the exact 2D aliased post-short-DIR PSD of
    /// continuous lognormal dye clouds box-averaged onto pixels of width `pixelSizeUM`:
    ///
    ///   P_short(ω; α) = (1/p²) Σ_{m∈Z²} sinc²((ω + 2πm)/(2π)) · (1 − α(1 − w_e)·Ĝ_L((ω+2πm)/p))²
    ///                   · E[S⁴ |Ĝ_{σS}((ω+2πm)/p)|²]
    ///
    /// Factoring out the long-range 50.74 µm exponential tail (`1 − β(α)Ê`, applied once by IIR)
    /// keeps the short-range correlation length at `σ_L = 5.074 µm` so a 5×5 kernel reproduces the
    /// exact continuous-plane PSD, 1-px variance, neighbor correlation, and 48 µm RMS without
    /// border-straddling DC loss or coarse-grid DIR aliasing mismatch.
    /// Returns `knotCount * 6` floats in `[k * 6 + {0:h00, 1:h10, 2:h11, 3:h20, 4:h21, 5:h22}]`.
    public static func gaussianLimitPostShortDir5x5Taps(
        sigmaUM: Double,
        pixelSizeUM: Double,
        dirSigmaUM: Double = defaultSpatialDirSigmaUM,
        dirTailWeight: Double = defaultSpatialDirTailWeight,
        sizeSigmaLnR: Double = defaultCloudSizeSigmaLnR,
        sizeMinMult: Double = defaultCloudSizeMinMult,
        sizeMaxMult: Double = defaultCloudSizeMaxMult,
        knotCount: Int = gaussianLimitDirAlphaKnots
    ) -> [Float] {
        let kCount = max(knotCount, 2)
        guard pixelSizeUM > 1e-9 else {
            return [Float](repeating: 0.0, count: kCount * 6)
        }

        // Lognormal cloud-size quadrature matching lognormalSquarePixelTransfer
        var qW: [Double] = []
        var qS: [Double] = []
        if sizeSigmaLnR > 1e-9 {
            let nQ = 64
            let zLo = -5.0
            let zHi = 5.0
            let dz = (zHi - zLo) / Double(nQ)
            let halfVar = 0.5 * sizeSigmaLnR * sizeSigmaLnR
            let invSqrt2Pi = 1.0 / sqrt(2.0 * Double.pi)
            var wSum = 0.0
            qW.reserveCapacity(nQ)
            qS.reserveCapacity(nQ)
            for i in 0..<nQ {
                let z = zLo + (Double(i) + 0.5) * dz
                let w = exp(-0.5 * z * z) * invSqrt2Pi * dz
                let s = min(max(exp(sizeSigmaLnR * z - halfVar), sizeMinMult), sizeMaxMult)
                qW.append(w)
                qS.append(s)
                wSum += w
            }
            let invWSum = 1.0 / max(wSum, 1e-300)
            for i in 0..<nQ {
                let s = qS[i]
                qW[i] *= invWSum * (s * s * s * s)
            }
        } else {
            qW = [1.0]
            qS = [1.0]
        }

        // Exploit 4-fold symmetry on the [0...half]^2 quadrant of an N×N 2D DFT (N = 32).
        let nFFT = 32
        let half = nFFT / 2 // 16 -> 17 frequency samples per axis
        let nFreq = half + 1
        let mAlias = 5
        let nAlias = 2 * mAlias + 1
        let twoPi = 2.0 * Double.pi
        let invP = 1.0 / pixelSizeUM
        let invP2 = invP * invP
        let wShort = 1.0 - dirTailWeight

        var om = [Double](repeating: 0.0, count: nFreq)
        var mult = [Double](repeating: 2.0, count: nFreq)
        var cos1 = [Double](repeating: 0.0, count: nFreq)
        var cos2 = [Double](repeating: 0.0, count: nFreq)
        for i in 0..<nFreq {
            let w = Double(i) * (twoPi / Double(nFFT))
            om[i] = w
            cos1[i] = cos(w)
            cos2[i] = cos(2.0 * w)
        }
        mult[0] = 1.0
        mult[half] = 1.0

        // Precompute 1D sinc²(kp/2), short-DIR Gaussian, and cloud E4_s(i, m) tables.
        var box1D = [Double](repeating: 0.0, count: nFreq * nAlias)
        var gx1D = [Double](repeating: 0.0, count: nFreq * nAlias)
        var k2Table = [Double](repeating: 0.0, count: nFreq * nAlias)
        for i in 0..<nFreq {
            for mi in 0..<nAlias {
                let m = Double(mi - mAlias)
                let u = om[i] + twoPi * m
                let halfU = 0.5 * u
                let sincVal = abs(halfU) > 1e-12 ? (sin(halfU) / halfU) : 1.0
                let k = u * invP
                let idx = i * nAlias + mi
                box1D[idx] = sincVal * sincVal
                let kSigL = k * dirSigmaUM
                gx1D[idx] = exp(-0.5 * kSigL * kSigL)
                k2Table[idx] = k * k
            }
        }

        let nQ = qS.count
        var e4Table = [Double](repeating: 0.0, count: nQ * nFreq * nAlias)
        for si in 0..<nQ {
            let sig2 = (qS[si] * sigmaUM) * (qS[si] * sigmaUM)
            let baseS = si * nFreq * nAlias
            for idx in 0..<(nFreq * nAlias) {
                e4Table[baseS + idx] = exp(-k2Table[idx] * sig2)
            }
        }

        // Accumulate α-independent PSD quadratic coefficients: P(ω; α) = A0 − 2α·A1 + α²·A2.
        var a0 = [Double](repeating: 0.0, count: nFreq * nFreq)
        var a1 = [Double](repeating: 0.0, count: nFreq * nFreq)
        var a2 = [Double](repeating: 0.0, count: nFreq * nFreq)
        for mx in 0..<nAlias {
            for my in 0..<nAlias {
                var maxB = 0.0
                for ix in 0..<nFreq {
                    let bx = box1D[ix * nAlias + mx]
                    if bx > maxB { maxB = bx }
                }
                if maxB < 1e-12 { continue }
                for ix in 0..<nFreq {
                    let bx = box1D[ix * nAlias + mx]
                    if bx < 1e-12 { continue }
                    let gx = gx1D[ix * nAlias + mx]
                    let idxX = ix * nAlias + mx
                    for iy in 0..<nFreq {
                        let by = box1D[iy * nAlias + my]
                        let b2 = bx * by
                        if b2 < 1e-12 { continue }
                        let idxY = iy * nAlias + my
                        var mp = 0.0
                        for si in 0..<nQ {
                            let baseS = si * nFreq * nAlias
                            mp += qW[si] * e4Table[baseS + idxX] * e4Table[baseS + idxY]
                        }
                        let base = mp * b2 * invP2
                        let g2 = wShort * gx * gx1D[idxY]
                        let outIdx = ix * nFreq + iy
                        a0[outIdx] += base
                        a1[outIdx] += base * g2
                        a2[outIdx] += base * g2 * g2
                    }
                }
            }
        }

        let invN2 = 1.0 / Double(nFFT * nFFT)
        var out = [Float](repeating: 0.0, count: kCount * 6)
        for ki in 0..<kCount {
            let alpha = Double(ki) / Double(kCount - 1)
            var h00 = 0.0
            var h10 = 0.0
            var h11 = 0.0
            var h20 = 0.0
            var h21 = 0.0
            var h22 = 0.0
            for ix in 0..<nFreq {
                let mxW = mult[ix] * invN2
                let c1x = cos1[ix]
                let c2x = cos2[ix]
                let row = ix * nFreq
                for iy in 0..<nFreq {
                    let idx = row + iy
                    let pVal = max(a0[idx] - 2.0 * alpha * a1[idx] + alpha * alpha * a2[idx], 0.0)
                    let hw = sqrt(pVal) * mxW * mult[iy]
                    let c1y = cos1[iy]
                    let c2y = cos2[iy]
                    h00 += hw
                    h10 += hw * c1x
                    h11 += hw * c1x * c1y
                    h20 += hw * c2x
                    h21 += hw * c2x * c1y
                    h22 += hw * c2x * c2y
                }
            }
            let base = ki * 6
            out[base + 0] = Float(h00)
            out[base + 1] = Float(h10)
            out[base + 2] = Float(h11)
            out[base + 3] = Float(h20)
            out[base + 4] = Float(h21)
            out[base + 5] = Float(h22)
        }
        return out
    }

    /// Gaussian integration cutoff in units of σ. Raising from 3σ (edge step exp(-4.5) = 1.11e-2)
    /// to 4σ (edge step exp(-8.0) = 3.35e-4) suppresses separable box-edge diffraction power along
    /// kx = 0 and ky = 0 by >1,100×.
    public static let defaultCutoffSigmas: Double = 4.0

    /// Maximum expected candidate cloud evaluations per Metal command buffer (~80 Gops, ~50–100 ms
    /// on Apple A18/A19 Pro GPU) to prevent GPU watchdog hangs on 48 MP exports.
    public static let maxCandidatesPerCommandBuffer: Double = 1_500_000_000.0

    /// Computes per-channel relative local development gain κ_DIR,c = (1 + s_base,c) / (1 + s_eff,c)
    /// from `DirCouplersParams` (Spektrafilm `Couplers.swift` self-inhibition factor).
    public static func dirCouplerGranularityFactor(_ dirCouplers: DirCouplersParams?) -> SIMD3<Double> {
        guard let dir = dirCouplers else {
            return SIMD3<Double>(1.0, 1.0, 1.0)
        }
        let gammaBase = SIMD3<Double>(
            max(dir.gammaSamelayerRGB.x, 0.0),
            max(dir.gammaSamelayerRGB.y, 0.0),
            max(dir.gammaSamelayerRGB.z, 0.0)
        )
        let effScale = dir.active
            ? (max(dir.amount, 0.0) * max(dir.inhibitionSamelayer, 0.0))
            : 0.0
        return SIMD3<Double>(
            (1.0 + gammaBase.x) / (1.0 + gammaBase.x * effScale),
            (1.0 + gammaBase.y) / (1.0 + gammaBase.y * effScale),
            (1.0 + gammaBase.z) / (1.0 + gammaBase.z * effScale)
        )
    }

    /// Spatial DIR suppression weight `α(ΔD) = γΔD / (1 + γΔD)`.
    public static func dirAlpha(
        deltaD: Double,
        gamma: Double = defaultSpatialDirGamma
    ) -> Double {
        let d = max(deltaD, 0.0)
        let g = max(gamma, 0.0) * d
        return g / (1.0 + g)
    }

    /// Spatial DIR variance multiplier `m_dir = 1 − 2·c1·α + c2·α²`.
    public static func dirVarianceMultiplier(alpha: Double, c1: Double, c2: Double) -> Double {
        max(0.0, 1.0 - 2.0 * c1 * alpha + c2 * alpha * alpha)
    }

    /// Layer development probability `p_l = clip(ΔD − C_{l−1}, 0, cap_l) / cap_l` guaranteeing
    /// exact mean density conservation `Σ_l ΔD_l ≡ ΔD` for all `0 ≤ ΔD ≤ D_max`.
    public static func layerProbability(deltaD: Double, capLo: Double, capWidth: Double) -> Double {
        guard capWidth > 1e-9 else { return 0.0 }
        return min(max((deltaD - capLo) / capWidth, 0.0), 1.0)
    }

    /// Computes exact clamped-lognormal area moments M1 = E[s²] and M2 = E[s⁴] for a cloud
    /// radius multiplier s = clamp(exp(σ_ln(r)·Z - 0.5·σ_ln(r)²), sizeMinMult, sizeMaxMult).
    public static func lognormalCloudMoments(
        sizeSigmaLnR: Double = defaultCloudSizeSigmaLnR,
        sizeMinMult: Double = defaultCloudSizeMinMult,
        sizeMaxMult: Double = defaultCloudSizeMaxMult
    ) -> (m1: Double, m2: Double) {
        guard sizeSigmaLnR > 1e-9 else { return (1.0, 1.0) }
        let n = 64
        let zLo = -5.0
        let zHi = 5.0
        let dz = (zHi - zLo) / Double(n)
        let halfVar = 0.5 * sizeSigmaLnR * sizeSigmaLnR
        let invSqrt2Pi = 1.0 / sqrt(2.0 * Double.pi)
        var wSum = 0.0
        var m1 = 0.0
        var m2 = 0.0
        for i in 0..<n {
            let z = zLo + (Double(i) + 0.5) * dz
            let w = exp(-0.5 * z * z) * invSqrt2Pi * dz
            let s = min(max(exp(sizeSigmaLnR * z - halfVar), sizeMinMult), sizeMaxMult)
            let s2 = s * s
            wSum += w
            m1 += w * s2
            m2 += w * s2 * s2
        }
        return (m1 / wSum, m2 / wSum)
    }

    /// Exact packed-site binomial variance factor `p(1 - p) + r * p^2` combining Bernoulli
    /// development thinning with the fixed high-density (`p = 1`) residual fraction `r = 0.245`.
    public static func binomialVarianceFactor(
        prob: Double,
        residual: Double = defaultBinomialResidual
    ) -> Double {
        let p = min(max(prob, 0.0), 1.0)
        let r = min(max(residual, 0.0), 1.0)
        return p * (1.0 - p) + r * p * p
    }

    /// Parseval circular-aperture transfer `E[s⁴ · T_circ(s·σ, R)]` for 1-crystal-1-cloud
    /// lognormal dye clouds.
    public static func lognormalCircularTransfer(
        sigmaUM: Double,
        apertureRadiusUM: Double = 24.0,
        sizeSigmaLnR: Double = defaultCloudSizeSigmaLnR,
        sizeMinMult: Double = defaultCloudSizeMinMult,
        sizeMaxMult: Double = defaultCloudSizeMaxMult
    ) -> Double {
        guard sizeSigmaLnR > 1e-9 else {
            return circularApertureTransfer(sigmaUM: sigmaUM, apertureRadiusUM: apertureRadiusUM)
        }
        let n = 64
        let zLo = -5.0
        let zHi = 5.0
        let dz = (zHi - zLo) / Double(n)
        let halfVar = 0.5 * sizeSigmaLnR * sizeSigmaLnR
        let invSqrt2Pi = 1.0 / sqrt(2.0 * Double.pi)
        var wSum = 0.0
        var acc = 0.0
        for i in 0..<n {
            let z = zLo + (Double(i) + 0.5) * dz
            let w = exp(-0.5 * z * z) * invSqrt2Pi * dz
            let s = min(max(exp(sizeSigmaLnR * z - halfVar), sizeMinMult), sizeMaxMult)
            let s4 = s * s * s * s
            wSum += w
            acc += w * s4 * circularApertureTransfer(sigmaUM: s * sigmaUM, apertureRadiusUM: apertureRadiusUM)
        }
        return acc / wSum
    }

    /// Parseval 2D square-pixel transfer `E[s⁴ · T_rect(s·σ, p)]` for 1-crystal-1-cloud
    /// lognormal dye clouds.
    public static func lognormalSquarePixelTransfer(
        sigmaUM: Double,
        pixelSizeUM: Double,
        sizeSigmaLnR: Double = defaultCloudSizeSigmaLnR,
        sizeMinMult: Double = defaultCloudSizeMinMult,
        sizeMaxMult: Double = defaultCloudSizeMaxMult
    ) -> Double {
        guard sizeSigmaLnR > 1e-9 else {
            return squarePixelTransfer(sigmaUM: sigmaUM, pixelSizeUM: pixelSizeUM)
        }
        let n = 64
        let zLo = -5.0
        let zHi = 5.0
        let dz = (zHi - zLo) / Double(n)
        let halfVar = 0.5 * sizeSigmaLnR * sizeSigmaLnR
        let invSqrt2Pi = 1.0 / sqrt(2.0 * Double.pi)
        var wSum = 0.0
        var acc = 0.0
        for i in 0..<n {
            let z = zLo + (Double(i) + 0.5) * dz
            let w = exp(-0.5 * z * z) * invSqrt2Pi * dz
            let s = min(max(exp(sizeSigmaLnR * z - halfVar), sizeMinMult), sizeMaxMult)
            let s4 = s * s * s * s
            wSum += w
            acc += w * s4 * squarePixelTransfer(sigmaUM: s * sigmaUM, pixelSizeUM: pixelSizeUM)
        }
        return acc / wSum
    }

    /// Pure-Swift Abramowitz & Stegun (9.4.4 / 9.4.6) approximation of Bessel J1(x), max error < 1e-8.
    private static func besselJ1(_ x: Double) -> Double {
        let ax = abs(x)
        let sign = x < 0.0 ? -1.0 : 1.0
        if ax < 8.0 {
            let y = x * x
            let ans1 = x * (72362614232.0 + y * (-7895059235.0 + y * (242396853.1 + y * (-2972611.439 + y * (15704.48260 + y * (-30.16036606))))))
            let ans2 = 144725228442.0 + y * (2300535178.0 + y * (18583304.74 + y * (99447.43394 + y * (376.9991397 + y))))
            return ans1 / ans2
        } else {
            let z = 8.0 / ax
            let y = z * z
            let xx = ax - 2.356194491
            let ans1 = 1.0 + y * (0.183105e-2 + y * (-0.3516396496e-4 + y * (0.2457520174e-5 + y * (-0.240337019e-6))))
            let ans2 = 0.04687499995 + y * (-0.2002690873e-3 + y * (0.8449199096e-5 + y * (-0.88228987e-6 + y * 0.105787412e-6)))
            return sign * sqrt(0.636619772 / ax) * (cos(xx) * ans1 - z * sin(xx) * ans2)
        }
    }

    /// Computes spatial DIR transfer coefficients `(c1, c2)` for a dye cloud of standard deviation
    /// `sigmaUM` observed through a circular aperture of radius `apertureRadiusUM` (24 µm for 48 µm).
    public static func circularApertureDirCoefficients(
        sigmaUM: Double,
        apertureRadiusUM: Double = 24.0,
        dirSigmaUM: Double = defaultSpatialDirSigmaUM,
        dirTailWeight: Double = defaultSpatialDirTailWeight,
        dirTailUM: Double = defaultSpatialDirTailUM
    ) -> (c1: Double, c2: Double) {
        let nK = 512
        let kMin = 1e-5
        let kMax = 2.5
        let dk = (kMax - kMin) / Double(nK - 1)
        let nTh = 16
        let dTh = (0.5 * Double.pi) / Double(nTh)
        var cosTh = [Double](repeating: 0.0, count: nTh)
        var sinTh = [Double](repeating: 0.0, count: nTh)
        for ti in 0..<nTh {
            let th = (Double(ti) + 0.5) * dTh
            cosTh[ti] = cos(th)
            sinTh[ti] = sin(th)
        }
        let invNTh = 1.0 / Double(nTh)
        let wG = 1.0 - dirTailWeight
        let wE = dirTailWeight
        let sigL2 = dirSigmaUM * dirSigmaUM
        let tail2 = dirTailUM * dirTailUM
        let sig2 = sigmaUM * sigmaUM

        var den = 0.0
        var num1 = 0.0
        var num2 = 0.0
        for i in 0..<nK {
            let k = kMin + Double(i) * dk
            let trapW = (i == 0 || i == nK - 1) ? 0.5 : 1.0
            let kr = k * apertureRadiusUM
            let j1Ratio = kr > 1e-8 ? (2.0 * besselJ1(kr) / kr) : 1.0
            let k2 = k * k
            let wt = trapW * k * (j1Ratio * j1Ratio) * exp(-k2 * sig2)
            let gHat = exp(-0.5 * k2 * sigL2)
            var k1Acc = 0.0
            var k2Acc = 0.0
            for ti in 0..<nTh {
                let kx = k * cosTh[ti]
                let ky = k * sinTh[ti]
                let eHat = 1.0 / ((1.0 + kx * kx * tail2) * (1.0 + ky * ky * tail2))
                let kHat = wG * gHat + wE * eHat
                k1Acc += kHat
                k2Acc += kHat * kHat
            }
            den += wt
            num1 += wt * (k1Acc * invNTh)
            num2 += wt * (k2Acc * invNTh)
        }
        guard den > 1e-24 else { return (0.0, 0.0) }
        return (num1 / den, num2 / den)
    }

    /// Computes exact spatial DIR transfer coefficients `(c1, c2)` for a dye cloud of standard
    /// deviation `sigmaUM` integrated over a square pixel of width `pixelSizeUM`, exploiting
    /// 2D separability of `sinc(k_x p/2)²·sinc(k_y p/2)²`, `Gauss(σ_L)`, and `Exp_1Dsep(10·σ_L)`.
    public static func squarePixelDirCoefficients(
        sigmaUM: Double,
        pixelSizeUM: Double,
        dirSigmaUM: Double = defaultSpatialDirSigmaUM,
        dirTailWeight: Double = defaultSpatialDirTailWeight,
        dirTailUM: Double = defaultSpatialDirTailUM
    ) -> (c1: Double, c2: Double) {
        guard pixelSizeUM > 1e-9 else { return (0.0, 0.0) }
        let nK = 192
        let kMin = 1e-5
        let kMax = min(max(8.0 / max(pixelSizeUM, 1e-6), 6.0 / max(sigmaUM, 0.25)), 10.0)
        let dk = (kMax - kMin) / Double(nK - 1)
        let halfP = 0.5 * pixelSizeUM
        let sig2 = sigmaUM * sigmaUM
        let halfSigL2 = 0.5 * dirSigmaUM * dirSigmaUM
        let tail2 = dirTailUM * dirTailUM

        var iW = 0.0
        var iG = 0.0
        var iE = 0.0
        var iGG = 0.0
        var iEE = 0.0
        var iGE = 0.0

        for i in 0..<nK {
            let k = kMin + Double(i) * dk
            let trapW = (i == 0 || i == nK - 1) ? 0.5 : 1.0
            let u = k * halfP
            let sinc = u > 1e-8 ? (sin(u) / u) : 1.0
            let k2 = k * k
            let w1 = trapW * (sinc * sinc) * exp(-k2 * sig2)
            let g1 = exp(-k2 * halfSigL2)
            let e1 = 1.0 / (1.0 + k2 * tail2)
            iW += w1
            iG += w1 * g1
            iE += w1 * e1
            iGG += w1 * g1 * g1
            iEE += w1 * e1 * e1
            iGE += w1 * g1 * e1
        }

        let iW2 = iW * iW
        guard iW2 > 1e-24 else { return (0.0, 0.0) }
        let wG = 1.0 - dirTailWeight
        let wE = dirTailWeight
        let c1 = (wG * (iG * iG) + wE * (iE * iE)) / iW2
        let c2 = (wG * wG * (iGG * iGG) + 2.0 * wG * wE * (iGE * iGE) + wE * wE * (iEE * iEE)) / iW2
        return (c1, c2)
    }

    /// Computes a physical horizontal strip height (rows per command buffer) from the expected
    /// number of candidate cloud evaluations per row so each Metal command buffer stays within
    /// `maxCandidatesPerCommandBuffer`. Returns `height` for Gaussian-limit layers or small images.
    public static func recommendedStripHeight(
        width: Int,
        height: Int,
        pixelSizeUM: Double,
        sigmaUM: Double,
        cutoffUM: Double,
        cellUM: Double,
        targetCellLambda: Double = defaultTargetCellLambda,
        sizeMaxMult: Double = defaultCloudSizeMaxMult
    ) -> Int {
        guard width > 0, height > 0 else { return max(height, 1) }
        if pixelSizeUM > 6.0 * sigmaUM {
            return height
        }
        let searchRad = cutoffUM * max(sizeMaxMult, 1.0)
        let winUM = pixelSizeUM + 2.0 * searchRad
        let avgCells1D = winUM / max(cellUM, 1e-6) + 1.0
        let avgCellsPerPixel = avgCells1D * avgCells1D
        let nCrystals = max(1, Int(targetCellLambda.rounded()))
        let avgCandidatesPerPixel = 3.0 * avgCellsPerPixel * Double(nCrystals)
        let candidatesPerRow = Double(width) * avgCandidatesPerPixel
        if candidatesPerRow * Double(height) <= maxCandidatesPerCommandBuffer {
            return height
        }
        let rawRows = Int(floor(maxCandidatesPerCommandBuffer / max(candidatesPerRow, 1.0)))
        let aligned = (rawRows / 64) * 64
        return min(height, max(64, aligned))
    }

    public struct LayerCalibration: Equatable, Sendable {
        public let capLo: SIMD3<Double>
        public let capWidth: SIMD3<Double>
        public let cellLambda: SIMD3<Double>
        public let eventMass: SIMD3<Double>
        public let expectedScale: SIMD3<Double>
        public let calibratedVarianceDensity: SIMD3<Double>
        public let sigmaUMRGB: SIMD3<Double>
        public let c1CircularRGB: SIMD3<Double>
        public let c2CircularRGB: SIMD3<Double>
    }

    public struct Result: Equatable, Sendable {
        public let spec: FilmGranularitySpec
        public let targetRMS48OD: Double
        public let unscaledRMS48OD: Double
        public let varianceScale: Double
        public let varianceScalePerChannel: SIMD3<Double>
        public let dirCouplerFactor: SIMD3<Double>
        public let expectedMassMoment1: Double
        public let expectedMassMoment2: Double
        public let layers: [LayerCalibration]
    }

    /// Exponentially scaled modified Bessel function e^-x I_0(x) (Abramowitz & Stegun 9.8.1–9.8.2).
    public static func besselI0e(_ x: Double) -> Double {
        let ax = abs(x)
        if ax < 3.75 {
            let t = (ax / 3.75) * (ax / 3.75)
            let i0 = 1.0 + t * (3.5156229 + t * (3.0899424 + t * (1.2067492 + t * (0.2659732 + t * (0.0360768 + t * 0.0045813)))))
            return i0 * exp(-ax)
        } else {
            let t = 3.75 / ax
            let poly = 0.39894228 + t * (0.01328592 + t * (0.00225319 + t * (-0.00157565 + t * (0.00916281 + t * (-0.02057706 + t * (0.02635537 + t * (-0.01647633 + t * 0.00392377)))))))
            return poly / sqrt(ax)
        }
    }

    /// Exponentially scaled modified Bessel function e^-x I_1(x) (Abramowitz & Stegun 9.8.3–9.8.4).
    public static func besselI1e(_ x: Double) -> Double {
        let ax = abs(x)
        if ax < 3.75 {
            let t = (ax / 3.75) * (ax / 3.75)
            let i1 = ax * (0.5 + t * (0.87890594 + t * (0.51498869 + t * (0.15084934 + t * (0.02658733 + t * (0.00301532 + t * 0.00032411))))))
            return i1 * exp(-ax)
        } else {
            let t = 3.75 / ax
            let poly = 0.39894228 + t * (-0.03988024 + t * (-0.00362018 + t * (0.00163801 + t * (-0.01031555 + t * (0.02282967 + t * (-0.02895312 + t * (0.01787654 - t * 0.00420059)))))))
            return poly / sqrt(ax)
        }
    }

    /// Exact Parseval circular-aperture transfer integral T(σ, R) for a unit-area 2D Gaussian
    /// dye cloud of standard deviation `sigmaUM` observed through a circular aperture of radius
    /// `apertureRadiusUM` (24 µm for a 48 µm microdensitometer aperture):
    ///
    ///   T(σ, R) = (1 / πR²) · [1 - e^-x (I_0(x) + I_1(x))],   x = R² / (2σ²)
    public static func circularApertureTransfer(sigmaUM: Double, apertureRadiusUM: Double = 24.0) -> Double {
        guard apertureRadiusUM > 0.0 else { return 0.0 }
        let invArea = 1.0 / (Double.pi * apertureRadiusUM * apertureRadiusUM)
        guard sigmaUM > 1e-9 else { return invArea }
        let x = (apertureRadiusUM * apertureRadiusUM) / (2.0 * sigmaUM * sigmaUM)
        let factor = max(0.0, 1.0 - (besselI0e(x) + besselI1e(x)))
        return invArea * factor
    }

    /// Analytically calibrates per-layer `cellLambda`, `eventMass`, `expectedScale`, DIR-scaled
    /// `sigmaUMRGB`, and spatial DIR 48 µm coefficients so the 5-layer + spatial DIR dye-cloud
    /// model matches `FilmGranularityTable.spec(forStock:)` at its 48 µm reference density.
    public static func calibrate(
        stock: String,
        grain: GrainParams,
        normalizedCurves: [[Double]],
        densityCurvesLayers: [[[Double]]] = [],
        isPositive: Bool = false,
        layerSigmaUMRGB: [SIMD3<Double>]? = nil,
        layerCellUM: [Double]? = nil,
        targetCellLambda: Double = defaultTargetCellLambda,
        dirCouplers: DirCouplersParams? = nil,
        sizeSigmaLnR: Double = defaultCloudSizeSigmaLnR,
        sizeMinMult: Double = defaultCloudSizeMinMult,
        sizeMaxMult: Double = defaultCloudSizeMaxMult,
        pixelSizeUM: Double? = nil
    ) -> Result {
        _ = densityCurvesLayers
        _ = isPositive
        let spec = FilmGranularityTable.spec(forStock: stock)
        let useSublayers = grain.sublayersActive && !normalizedCurves.isEmpty
        let layerCount = useSublayers ? sublayerCount : 1
        let dMin = grain.densityMin
        let apertureRadiusUM = spec.apertureDiameterUM * 0.5

        let fwhmToSigma = 1.0 / sqrt(8.0 * log(2.0))
        let baseSigmas: [SIMD3<Double>] = layerSigmaUMRGB ?? (
            useSublayers
                ? sublayerFWHMUMRGB.map { $0 * fwhmToSigma }
                : singleLayerFWHMUMRGB.map { $0 * fwhmToSigma }
        )
        let cells: [Double] = layerCellUM ?? (useSublayers ? sublayerCellUM : singleLayerCellUM)

        let dirFactor = dirCouplerGranularityFactor(dirCouplers)
        let dirRadiusScale = SIMD3<Double>(sqrt(dirFactor.x), sqrt(dirFactor.y), sqrt(dirFactor.z))
        let moments = lognormalCloudMoments(
            sizeSigmaLnR: sizeSigmaLnR,
            sizeMinMult: sizeMinMult,
            sizeMaxMult: sizeMaxMult
        )

        let areaRatio = max(grain.agxParticleAreaUM2, 0.0) / defaultAgxParticleAreaUM2
        let areaScale = sqrt(areaRatio)
        let targetRMS48OD = spec.targetRMSOD * areaScale

        // Total characteristic curve D_max per channel (strictly preserves Σ_l ΔD_l ≡ ΔD).
        let rawMax = normalizedCurves.isEmpty
            ? SIMD3<Double>(1.0, 1.0, 1.0)
            : NanMath.nanMaxAxis0(normalizedCurves)
        let dMaxTotal = SIMD3<Double>(
            rawMax.x > 1e-6 ? rawMax.x : 1.0,
            rawMax.y > 1e-6 ? rawMax.y : 1.0,
            rawMax.z > 1e-6 ? rawMax.z : 1.0
        )

        var capLoLayers = [SIMD3<Double>](repeating: .zero, count: layerCount)
        var capWidthLayers = [SIMD3<Double>](repeating: .zero, count: layerCount)
        var layerSigmaRGB = [SIMD3<Double>](repeating: .zero, count: layerCount)
        var layerTransferRGB = [SIMD3<Double>](repeating: .zero, count: layerCount)
        var layerC1RGB = [SIMD3<Double>](repeating: .zero, count: layerCount)
        var layerC2RGB = [SIMD3<Double>](repeating: .zero, count: layerCount)
        var vRel = [SIMD3<Double>](repeating: .zero, count: layerCount)
        var v48RelCh = SIMD3<Double>.zero

        var cumCap = SIMD3<Double>.zero
        for sl in 0..<layerCount {
            let frac = useSublayers ? sublayerFractions[sl] : SIMD3<Double>(1.0, 1.0, 1.0)
            let areaW = useSublayers ? sublayerAreaWeights[sl] : SIMD3<Double>(1.0, 1.0, 1.0)
            let capW = SIMD3<Double>(frac.x * dMaxTotal.x, frac.y * dMaxTotal.y, frac.z * dMaxTotal.z)
            capLoLayers[sl] = cumCap
            capWidthLayers[sl] = capW
            cumCap += capW

            let baseS = baseSigmas[min(sl, baseSigmas.count - 1)]
            layerSigmaRGB[sl] = SIMD3<Double>(
                baseS.x * dirRadiusScale.x,
                baseS.y * dirRadiusScale.y,
                baseS.z * dirRadiusScale.z
            )

            for ch in 0..<3 {
                let s = layerSigmaRGB[sl][ch]
                let t48 = lognormalCircularTransfer(
                    sigmaUM: s,
                    apertureRadiusUM: apertureRadiusUM,
                    sizeSigmaLnR: sizeSigmaLnR,
                    sizeMinMult: sizeMinMult,
                    sizeMaxMult: sizeMaxMult
                )
                let (c1, c2) = circularApertureDirCoefficients(
                    sigmaUM: s,
                    apertureRadiusUM: apertureRadiusUM
                )
                layerTransferRGB[sl][ch] = t48
                layerC1RGB[sl][ch] = c1
                layerC2RGB[sl][ch] = c2

                let relArea = max(grain.agxParticleScale[ch] * areaW[ch], 1e-6)
                let vRelCh = capW[ch] * dMaxTotal[ch] * relArea
                vRel[sl][ch] = vRelCh

                let dRef = spec.referenceDensity.normalizedDensity(dMin: dMin[ch])
                let pRef = layerProbability(deltaD: dRef, capLo: capLoLayers[sl][ch], capWidth: capW[ch])
                let binomRef = binomialVarianceFactor(prob: pRef, residual: defaultBinomialResidual)
                let alphaRef = dirAlpha(deltaD: dRef)
                let mDirRef = dirVarianceMultiplier(alpha: alphaRef, c1: c1, c2: c2)
                v48RelCh[ch] += vRelCh * binomRef * t48 * mDirRef
            }
        }

        let w = visualWeights
        let v48RelVis = (w.x * w.x) * v48RelCh.x + (w.y * w.y) * v48RelCh.y + (w.z * w.z) * v48RelCh.z
        let unscaledRMS48OD = sqrt(max(v48RelVis, 0.0))

        let varianceScale: Double
        if targetRMS48OD > 0.0 && v48RelVis > 1e-24 {
            varianceScale = (targetRMS48OD * targetRMS48OD) / v48RelVis
        } else {
            varianceScale = 0.0
        }

        // Per-channel variance scaling: incorporates both digitized Status M channel RMS
        // and the DIR coupler self-inhibition factor κ_DIR,c² (1.0 identically at factory defaults).
        var varianceScalePerChannel = SIMD3<Double>(
            varianceScale * dirFactor.x * dirFactor.x,
            varianceScale * dirFactor.y * dirFactor.y,
            varianceScale * dirFactor.z * dirFactor.z
        )
        if let rgbRMS = spec.rms48UMRGB, areaScale > 0.0 {
            var perCh = SIMD3<Double>.zero
            for ch in 0..<3 {
                let chRMS = rgbRMS[ch]
                if chRMS.isFinite && chRMS > 0.0 && v48RelCh[ch] > 1e-24 {
                    let targetChOD = chRMS * 0.001 * areaScale * dirFactor[ch]
                    perCh[ch] = (targetChOD * targetChOD) / v48RelCh[ch]
                }
            }
            let fallbackScale = perCh.y > 0.0 ? perCh.y : varianceScale
            for ch in 0..<3 where !rgbRMS[ch].isFinite {
                let dirRatioSq = (dirFactor[ch] / max(dirFactor.y, 1e-6)) * (dirFactor[ch] / max(dirFactor.y, 1e-6))
                perCh[ch] = fallbackScale * dirRatioSq
            }
            varianceScalePerChannel = perCh
        }

        // When `pixelSizeUM` is known, account for the physical Beer-Lambert transmittance-aperture
        // variance inflation (`Var(-log10(<10^-D>_48um)) > Var(<D>_48um)` at large pixel σ_D, e.g. B channel)
        // so the ISO 5-2 / ANSI PH2.19 48 µm transmittance-averaged RMS matches the datasheet target.
        if let pUM = pixelSizeUM, pUM > 1e-6 {
            for ch in 0..<3 where varianceScalePerChannel[ch] > 0.0 && v48RelCh[ch] > 1e-24 {
                let dRefCh = spec.referenceDensity.normalizedDensity(dMin: dMin[ch])
                let targetVar48Ch = varianceScalePerChannel[ch] * v48RelCh[ch]
                var vCalCh = [Double](repeating: 0.0, count: layerCount)
                var capLoCh = [Double](repeating: 0.0, count: layerCount)
                var capWCh = [Double](repeating: 0.0, count: layerCount)
                var sigCh = [Double](repeating: 0.0, count: layerCount)
                for sl in 0..<layerCount {
                    vCalCh[sl] = varianceScalePerChannel[ch] * vRel[sl][ch]
                    capLoCh[sl] = capLoLayers[sl][ch]
                    capWCh[sl] = capWidthLayers[sl][ch]
                    sigCh[sl] = layerSigmaRGB[sl][ch]
                }
                let sOpt = transmittanceApertureVarianceScale(
                    vCal: vCalCh,
                    capLo: capLoCh,
                    capWidth: capWCh,
                    sigmaUM: sigCh,
                    dRef: dRefCh,
                    pixelSizeUM: pUM,
                    targetVar48: targetVar48Ch,
                    apertureRadiusUM: apertureRadiusUM,
                    sizeSigmaLnR: sizeSigmaLnR,
                    sizeMinMult: sizeMinMult,
                    sizeMaxMult: sizeMaxMult
                )
                varianceScalePerChannel[ch] *= sOpt
            }
        }

        let effLambda = Double(max(1, Int(targetCellLambda.rounded())))
        var layerResults: [LayerCalibration] = []
        layerResults.reserveCapacity(layerCount)

        for sl in 0..<layerCount {
            let cellUM = cells[min(sl, cells.count - 1)]
            let cellAreaUM2 = cellUM * cellUM
            var cLambda = SIMD3<Double>.zero
            var eMass = SIMD3<Double>.zero
            var eScale = SIMD3<Double>.zero
            var vCal = SIMD3<Double>.zero

            for ch in 0..<3 {
                let calVar = varianceScalePerChannel[ch] * vRel[sl][ch]
                vCal[ch] = calVar
                cLambda[ch] = effLambda
                if calVar > 0.0 {
                    // Var_48 = (N / cellAreaUM2) * [p(1-p) + r*p^2] * m0^2 * T_self * m_dir
                    // Set calVar = (N / cellAreaUM2) * m0^2
                    let mass = sqrt(calVar * cellAreaUM2 / effLambda)
                    eMass[ch] = mass
                    // E[cloudSum] = (N / cellAreaUM2) * p * mass * M1
                    eScale[ch] = (effLambda / cellAreaUM2) * mass * moments.m1
                }
            }

            layerResults.append(
                LayerCalibration(
                    capLo: capLoLayers[sl],
                    capWidth: capWidthLayers[sl],
                    cellLambda: cLambda,
                    eventMass: eMass,
                    expectedScale: eScale,
                    calibratedVarianceDensity: vCal,
                    sigmaUMRGB: layerSigmaRGB[sl],
                    c1CircularRGB: layerC1RGB[sl],
                    c2CircularRGB: layerC2RGB[sl]
                )
            )
        }

        return Result(
            spec: spec,
            targetRMS48OD: targetRMS48OD,
            unscaledRMS48OD: unscaledRMS48OD,
            varianceScale: varianceScale,
            varianceScalePerChannel: varianceScalePerChannel,
            dirCouplerFactor: dirFactor,
            expectedMassMoment1: moments.m1,
            expectedMassMoment2: moments.m2,
            layers: layerResults
        )
    }

    /// Exact 2D square-pixel Parseval transfer integral T_rect(σ, p) = [T_1D(σ, p)]² for a
    /// unit-area 2D Gaussian dye cloud of standard deviation `sigmaUM` averaged over a square
    /// pixel of width `pixelSizeUM`:
    ///
    ///   T_1D(σ, p) = (1 / p) · [erf(p / (2σ)) - (2σ / (√π · p)) · (1 - exp(-p² / (4σ²)))]
    public static func squarePixelTransfer(sigmaUM: Double, pixelSizeUM: Double) -> Double {
        guard pixelSizeUM > 0.0 else { return 0.0 }
        let invP = 1.0 / pixelSizeUM
        if sigmaUM <= 1e-9 {
            return invP * invP
        }
        let z = pixelSizeUM / (2.0 * sigmaUM)
        let t1D: Double
        if z < 1e-4 {
            t1D = (1.0 / (2.0 * sqrt(Double.pi) * sigmaUM)) * (1.0 - (z * z) / 6.0)
        } else {
            let term = (1.0 - exp(-z * z)) / (sqrt(Double.pi) * z)
            t1D = invP * max(0.0, erf(z) - term)
        }
        return t1D * t1D
    }

    // MARK: - Exact Expected-Value Blur Kernel & Single-Pass Preview Proxy Plan

    /// Computes the exact 1D separable FIR tap weights for `texExpRaw -> texExpBlurred` so that
    /// expected dye-cloud placement matches the actual stochastic placement kernel across density
    /// edges (mass-weighted truncated lognormal cloud PSF * pixel-rect integration Box_p *
    /// bilinear parent sampling Hat_p).
    public static func expectedBlur1DFIRWeights(
        sigmaUM: Double,
        pixelSizeUM: Double,
        cutoffSigmas: Double = defaultCutoffSigmas,
        sizeSigmaLnR: Double = defaultCloudSizeSigmaLnR,
        sizeMinMult: Double = defaultCloudSizeMinMult,
        sizeMaxMult: Double = defaultCloudSizeMaxMult
    ) -> (radius: Int, weights: [Float]) {
        guard pixelSizeUM > 1e-6 else {
            return (0, [1.0])
        }
        let hasSizeDist = sizeSigmaLnR > 1e-9
        let maxS = hasSizeDist ? max(sizeMaxMult, 1.0) : 1.0
        let maxReach = cutoffSigmas * max(sigmaUM, 0.0) * maxS + pixelSizeUM
        let rad = min(max(1, Int(ceil(maxReach / pixelSizeUM))), 48)

        let minEffSigma = max(sigmaUM * (hasSizeDist ? max(sizeMinMult, 0.25) : 1.0), 0.2)
        let fMax = max(3.0 / pixelSizeUM, 1.5 / minEffSigma)
        let nF = 160
        let df = fMax / Double(nF)

        // 1. Midpoint quadrature on [0, cutoffSigmas] for exact truncated 1D Gaussian FT
        let nU = 16
        let du = cutoffSigmas / Double(nU)
        var uPts = [Double](repeating: 0.0, count: nU)
        var wU = [Double](repeating: 0.0, count: nU)
        var wUSum = 0.0
        for i in 0..<nU {
            let u = (Double(i) + 0.5) * du
            let w = exp(-0.5 * u * u)
            uPts[i] = u
            wU[i] = w
            wUSum += w
        }
        for i in 0..<nU { wU[i] /= wUSum }

        // 2. Lognormal S^2 mass-weighted quadrature
        var sPts: [Double] = [1.0]
        var sMassWeights: [Double] = [1.0]
        if hasSizeDist {
            let nZ = 33
            let zLo = -4.5
            let zHi = 4.5
            let dz = (zHi - zLo) / Double(nZ - 1)
            let halfVar = 0.5 * sizeSigmaLnR * sizeSigmaLnR
            sPts = [Double](repeating: 1.0, count: nZ)
            sMassWeights = [Double](repeating: 0.0, count: nZ)
            var m1Sum = 0.0
            for i in 0..<nZ {
                let z = zLo + Double(i) * dz
                let w = exp(-0.5 * z * z)
                let s = min(max(exp(sizeSigmaLnR * z - halfVar), sizeMinMult), sizeMaxMult)
                let mw = w * s * s
                sPts[i] = s
                sMassWeights[i] = mw
                m1Sum += mw
            }
            for i in 0..<nZ { sMassWeights[i] /= max(m1Sum, 1e-18) }
        }

        // 3. Evaluate exact 1D frequency response K_hat(f) = g_mix_hat(f) * sinc(f*p)^3
        var kHat = [Double](repeating: 0.0, count: nF)
        var fVals = [Double](repeating: 0.0, count: nF)
        let twoPi = 2.0 * Double.pi
        for fi in 0..<nF {
            let f = (Double(fi) + 0.5) * df
            fVals[fi] = f
            let twoPiF = twoPi * f

            var gHat = 0.0
            if sigmaUM > 1e-9 {
                for si in 0..<sPts.count {
                    let sig = sigmaUM * sPts[si]
                    let argBase = twoPiF * sig
                    var truncCos = 0.0
                    for ui in 0..<nU {
                        truncCos += wU[ui] * cos(argBase * uPts[ui])
                    }
                    gHat += sMassWeights[si] * truncCos
                }
            } else {
                gHat = 1.0
            }

            let piFP = Double.pi * f * pixelSizeUM
            let sincFP = piFP > 1e-8 ? (sin(piFP) / piFP) : 1.0
            kHat[fi] = gHat * sincFP * sincFP * sincFP
        }

        // 4. Inverse cosine transform at integer pixel offsets k = 0...rad
        var wPos = [Double](repeating: 0.0, count: rad + 1)
        for k in 0...rad {
            let twoPiKP = twoPi * Double(k) * pixelSizeUM
            var acc = 0.0
            for fi in 0..<nF {
                acc += kHat[fi] * cos(twoPiKP * fVals[fi])
            }
            wPos[k] = max(2.0 * pixelSizeUM * acc * df, 0.0)
        }

        var wFull = [Double](repeating: 0.0, count: 2 * rad + 1)
        var total = 0.0
        for k in -rad...rad {
            let v = wPos[abs(k)]
            wFull[k + rad] = v
            total += v
        }
        guard total > 1e-12 else {
            return (0, [1.0])
        }
        let invTotal = 1.0 / total
        return (rad, wFull.map { Float($0 * invTotal) })
    }

    public struct PreviewProxyLayerPlan: Equatable, Sendable {
        public let capLo: SIMD3<Double>
        public let capWidth: SIMD3<Double>
        /// Exact 1-pixel variance scale `V_cal[sl][ch] * T_px(sigma[sl][ch], pixelSizeUM)`.
        public let varPerProb: SIMD3<Double>
        /// Square-pixel spatial DIR transfer coefficients `c1`, `c2`.
        public let c1PxRGB: SIMD3<Double>
        public let c2PxRGB: SIMD3<Double>
    }

    public struct PreviewProxyPlan: Equatable, Sendable {
        public let active: Bool
        public let layers: [PreviewProxyLayerPlan]
        public let dirGamma: Double
        public let binomialResidual: Double
    }

    /// Builds the 5-layer Gaussian-approximation variance plan for `dye_cloud_preview_proxy_kernel`.
    public static func makePreviewProxyPlan(
        stock: String,
        grain: GrainParams,
        normalizedCurves: [[Double]],
        densityCurvesLayers: [[[Double]]] = [],
        isPositive: Bool = false,
        pixelSizeUM: Double,
        targetCellLambda: Double = defaultTargetCellLambda,
        dirCouplers: DirCouplersParams? = nil
    ) -> PreviewProxyPlan {
        guard grain.agxParticleAreaUM2 > 0.0, pixelSizeUM > 0.0 else {
            return PreviewProxyPlan(
                active: false,
                layers: [],
                dirGamma: defaultSpatialDirGamma,
                binomialResidual: defaultBinomialResidual
            )
        }

        let cal = calibrate(
            stock: stock,
            grain: grain,
            normalizedCurves: normalizedCurves,
            densityCurvesLayers: densityCurvesLayers,
            isPositive: isPositive,
            targetCellLambda: targetCellLambda,
            dirCouplers: dirCouplers,
            pixelSizeUM: pixelSizeUM
        )
        if cal.varianceScale <= 0.0
            && cal.varianceScalePerChannel.x <= 0.0
            && cal.varianceScalePerChannel.y <= 0.0
            && cal.varianceScalePerChannel.z <= 0.0 {
            return PreviewProxyPlan(
                active: false,
                layers: [],
                dirGamma: defaultSpatialDirGamma,
                binomialResidual: defaultBinomialResidual
            )
        }

        var layerPlans: [PreviewProxyLayerPlan] = []
        layerPlans.reserveCapacity(cal.layers.count)

        for layer in cal.layers {
            var varPerProb = SIMD3<Double>.zero
            var c1PxRGB = SIMD3<Double>.zero
            var c2PxRGB = SIMD3<Double>.zero
            for ch in 0..<3 {
                let s = layer.sigmaUMRGB[ch]
                let tPx = lognormalSquarePixelTransfer(sigmaUM: s, pixelSizeUM: pixelSizeUM)
                let (c1, c2) = squarePixelDirCoefficients(sigmaUM: s, pixelSizeUM: pixelSizeUM)
                varPerProb[ch] = max(layer.calibratedVarianceDensity[ch] * tPx, 0.0)
                c1PxRGB[ch] = c1
                c2PxRGB[ch] = c2
            }
            layerPlans.append(
                PreviewProxyLayerPlan(
                    capLo: layer.capLo,
                    capWidth: layer.capWidth,
                    varPerProb: varPerProb,
                    c1PxRGB: c1PxRGB,
                    c2PxRGB: c2PxRGB
                )
            )
        }

        return PreviewProxyPlan(
            active: true,
            layers: layerPlans,
            dirGamma: defaultSpatialDirGamma,
            binomialResidual: defaultBinomialResidual
        )
    }

    /// Second antiderivative of the 1D Gaussian `N(x; 0, 2*s^2)` for closed-form
    /// pixel-box × Gaussian cloud autocorrelation `phi_1d(k; s, p)`.
    private static func boxGaussAntideriv(_ x: Double, sigma s: Double) -> Double {
        if s < 1e-9 { return 0.5 * abs(x) }
        let inv2s = 0.5 / s
        let t = x * inv2s
        return 0.5 * x * erf(t) + (s / sqrt(Double.pi)) * exp(-t * t)
    }

    /// Exact closed-form 1D autocorrelation of `Box(p) * Gauss(s)` at integer pixel lag `k`.
    private static func boxGaussAutoCorr1D(lag k: Int, sigma s: Double, pixelSizeUM p: Double) -> Double {
        let kp = Double(k) * p
        return (boxGaussAntideriv(kp + p, sigma: s) - 2.0 * boxGaussAntideriv(kp, sigma: s) + boxGaussAntideriv(kp - p, sigma: s)) / (p * p)
    }

    /// Solves for the Beer-Lambert transmittance-aperture variance multiplier `sOpt in (0, 1]`
    /// such that the 48 µm transmittance-averaged variance
    /// `s * Var_lin + (1/beta^2) * sum W_48(dx,dy) * (exp(beta^2 * s * C(dx,dy)) - 1 - beta^2 * s * C(dx,dy))`
    /// equals `targetVar48`.
    private static func transmittanceApertureVarianceScale(
        vCal: [Double],
        capLo: [Double],
        capWidth: [Double],
        sigmaUM: [Double],
        dRef: Double,
        pixelSizeUM p: Double,
        targetVar48: Double,
        apertureRadiusUM R: Double,
        sizeSigmaLnR: Double,
        sizeMinMult: Double,
        sizeMaxMult: Double
    ) -> Double {
        guard targetVar48 > 1e-24, p > 1e-6, R > 1e-6 else { return 1.0 }
        let beta = log(10.0)
        let beta2 = beta * beta
        let alpha = dirAlpha(deltaD: dRef)
        let aEff = (1.0 - defaultSpatialDirTailWeight) * alpha
        let dirSig = defaultSpatialDirSigmaUM
        let maxLag = min(Int(ceil(16.0 / p)) + 1, 10)
        let side = 2 * maxLag + 1

        let ghZ: [Double] = [
            -2.8569700138728056,
            -1.3556261799742659,
             0.0,
             1.3556261799742659,
             2.8569700138728056
        ]
        let ghW: [Double] = [
            0.011257411327720689,
            0.22207592200561264,
            0.5333333333333333,
            0.22207592200561264,
            0.011257411327720689
        ]
        let hasSizeDist = sizeSigmaLnR > 1e-9
        let halfVarLnR = 0.5 * sizeSigmaLnR * sizeSigmaLnR
        let sNodes: [Double] = hasSizeDist
            ? ghZ.map { min(max(exp(sizeSigmaLnR * $0 - halfVarLnR), sizeMinMult), sizeMaxMult) }
            : [1.0]
        let sWeights: [Double] = hasSizeDist ? ghW : [1.0]

        var cGrid = [Double](repeating: 0.0, count: side * side)
        var p0 = [Double](repeating: 0.0, count: side)
        var p1 = [Double](repeating: 0.0, count: side)
        var p2 = [Double](repeating: 0.0, count: side)

        for sl in 0..<vCal.count {
            let pRef = layerProbability(deltaD: dRef, capLo: capLo[sl], capWidth: capWidth[sl])
            let bf = binomialVarianceFactor(prob: pRef, residual: defaultBinomialResidual)
            let wLayer = vCal[sl] * bf
            guard wLayer > 1e-24 else { continue }
            for si in 0..<sNodes.count {
                let sMult = sNodes[si]
                let s0 = sigmaUM[sl] * sMult
                let s1 = sqrt(s0 * s0 + 0.5 * dirSig * dirSig)
                let s2 = sqrt(s0 * s0 + dirSig * dirSig)
                for idx in 0..<side {
                    let k = idx - maxLag
                    p0[idx] = boxGaussAutoCorr1D(lag: k, sigma: s0, pixelSizeUM: p)
                    p1[idx] = boxGaussAutoCorr1D(lag: k, sigma: s1, pixelSizeUM: p)
                    p2[idx] = boxGaussAutoCorr1D(lag: k, sigma: s2, pixelSizeUM: p)
                }
                let wt = wLayer * sWeights[si] * (sMult * sMult * sMult * sMult)
                for iy in 0..<side {
                    let rowBase = iy * side
                    let y0 = p0[iy]
                    let y1 = p1[iy]
                    let y2 = p2[iy]
                    for ix in 0..<side {
                        cGrid[rowBase + ix] += wt * (y0 * p0[ix] - 2.0 * aEff * y1 * p1[ix] + aEff * aEff * y2 * p2[ix])
                    }
                }
            }
        }

        let area = Double.pi * R * R
        let invArea2 = 1.0 / (area * area)
        let p2Area = p * p
        var wGrid = [Double](repeating: 0.0, count: side * side)
        for iy in 0..<side {
            let dy = Double(iy - maxLag)
            for ix in 0..<side {
                let dx = Double(ix - maxLag)
                let r = p * hypot(dx, dy)
                if r < 2.0 * R {
                    let t = r / (2.0 * R)
                    let overlap = 2.0 * R * R * acos(t) - 0.5 * r * sqrt(max(0.0, 4.0 * R * R - r * r))
                    wGrid[iy * side + ix] = overlap * invArea2 * p2Area
                }
            }
        }

        var lo = 0.0
        var hi = 1.0
        for _ in 0..<32 {
            let mid = 0.5 * (lo + hi)
            var extra = 0.0
            for idx in 0..<(side * side) {
                let w = wGrid[idx]
                if w <= 0.0 { continue }
                let x = beta2 * mid * cGrid[idx]
                let clampedX = min(max(x, -20.0), 20.0)
                extra += w * (exp(clampedX) - 1.0 - clampedX)
            }
            if mid * targetVar48 + extra / beta2 > targetVar48 {
                hi = mid
            } else {
                lo = mid
            }
        }
        return 0.5 * (lo + hi)
    }

    public static let transmittanceShiftLUTCount: Int = 241
    public static let transmittanceShiftMaxD: Double = 3.2

    /// Normalized log moment at the receiving dye absorption. Explicit layers integrate
    /// packed sites and expand the short-range DIR contribution through fourth order.
    public static func buildExactTransmittanceShiftLUT(
        calibration: Result,
        absorption: SIMD3<Double> = .one,
        layerCellUM: [Double],
        pixelSizeUM: Double,
        cutoffSigmas: Double = defaultCutoffSigmas,
        sizeSigmaLnR: Double = defaultCloudSizeSigmaLnR,
        sizeMinMult: Double = defaultCloudSizeMinMult,
        sizeMaxMult: Double = defaultCloudSizeMaxMult
    ) -> [SIMD4<Float>] {
        let count = transmittanceShiftLUTCount
        let maxD = transmittanceShiftMaxD
        var lut = [SIMD4<Float>](repeating: .zero, count: count)
        guard pixelSizeUM > 1e-6 else { return lut }

        let beta = log(10.0)
        let dirGamma = defaultSpatialDirGamma
        let binomResidual = defaultBinomialResidual
        let invErfCutoff = 0.5 / erf(cutoffSigmas / sqrt(2.0))
        let invPixelArea = 1.0 / max(pixelSizeUM * pixelSizeUM, 1e-12)

        let sizes = (0..<64).map { i -> (Double, Double) in
            let z = (Double(i) + 0.5) * (10.0 / 64) - 5
            let r = exp(sizeSigmaLnR * (z - 0.5 * sizeSigmaLnR))
            return (min(max(r, sizeMinMult), sizeMaxMult), exp(-0.5 * z * z))
        }
        let norm = sizes.reduce(0) { $0 + $1.1 }
        // Gauss-Legendre quadrature on a cell centred at zero.
        let nodes = [0.0, -0.2692346551, 0.2692346551, -0.453089923, 0.453089923]
        let weights = [0.2844444444, 0.2393143352, 0.2393143352, 0.1184634425, 0.1184634425]

        var accum = [[Double]](repeating: [Double](repeating: 0.0, count: count), count: 3)

        for (sl, layerCal) in calibration.layers.enumerated() {
            let sigmaRGB = layerCal.sigmaUMRGB
            let maxLayerSigma = max(sigmaRGB.x, max(sigmaRGB.y, sigmaRGB.z))
            let useGaussianLimit = pixelSizeUM > 6.0 * maxLayerSigma
            let cellUM = layerCellUM[min(sl, layerCellUM.count - 1)]

            for ch in 0..<3 {
                guard absorption[ch].isFinite, absorption[ch] > 0 else { continue }
                let s = sigmaRGB[ch]
                let capLo = layerCal.capLo[ch]
                let capWidth = max(layerCal.capWidth[ch], 1e-6)
                let (c1, c2) = squarePixelDirCoefficients(sigmaUM: s, pixelSizeUM: pixelSizeUM)

                if useGaussianLimit {
                    let vCal = max(layerCal.calibratedVarianceDensity[ch], 0.0)
                    guard vCal > 0.0 else { continue }
                    let tPx = lognormalSquarePixelTransfer(sigmaUM: s, pixelSizeUM: pixelSizeUM)
                    let varPerProb = vCal * tPx
                    for ki in 0..<count {
                        let dVal = maxD * Double(ki) / Double(count - 1)
                        let prob = min(max((dVal - capLo) / capWidth, 0.0), 1.0)
                        guard prob > 0.0 else { continue }
                        let bf = prob * (1.0 - prob) + binomResidual * prob * prob
                        let gD = dirGamma * dVal
                        let alpha = gD / (1.0 + gD)
                        let mDir = max(0.0, 1.0 - 2.0 * c1 * alpha + c2 * alpha * alpha)
                        accum[ch][ki] += 0.5 * beta * varPerProb * bf * mDir
                    }
                } else {
                    let eventMass = layerCal.eventMass[ch]
                    let nCrystals = Double(min(max(Int(layerCal.cellLambda[ch].rounded()), 1), 48))
                    guard eventMass > 0.0, s > 1e-6, cellUM > 1e-6 else { continue }

                    let fir = spatialDirGaussianPixelWeights(pixelSizeUM: pixelSizeUM)
                    let radius = 3.5 * hypot(defaultSpatialDirSigmaUM, s) + pixelSizeUM
                    let extent = Int(ceil(radius / cellUM))
                    let k = beta * absorption[ch]
                    var phaseMean = [Double](repeating: 0, count: count)
                    // Each axis stores the pixel integral and the same integral after spatial DIR blur.
                    func axis(_ phase: Double) -> [[SIMD2<Double>]] {
                        (-extent...extent).map { cell in
                            var samples = [SIMD2<Double>]()
                            for (r, _) in sizes {
                                let sigma = s * r
                                let cut = cutoffSigmas * sigma
                                let inv = 1 / (sqrt(2.0) * sigma)
                                for node in nodes {
                                    let d = (Double(cell) + phase + node) * cellUM
                                    var pair = SIMD2<Double>.zero
                                    for tap in -fir.radius...fir.radius {
                                        let x = d - Double(tap) * pixelSizeUM
                                        let lo = max(x - pixelSizeUM / 2, -cut)
                                        let hi = min(x + pixelSizeUM / 2, cut)
                                        if lo >= hi { continue }
                                        let v = (erf(hi * inv) - erf(lo * inv)) * invErfCutoff
                                        if tap == 0 { pair.x = v }
                                        pair.y += v * Double(fir.weights[tap + fir.radius])
                                    }
                                    samples.append(pair)
                                }
                            }
                            return samples
                        }
                    }
                    let axes = [axis(0.125), axis(0.375)]
                    // Reflection and axis exchange reduce 4×4 phases to three pairs.
                    for (px, py, weight) in [(0, 0, 0.25), (0, 1, 0.5), (1, 1, 0.25)] {
                        var logs = [Double](repeating: 0, count: count)
                        for x in axes[px] {
                            for y in axes[py] {
                                var mean = SIMD2<Double>.zero
                                var loss = 0.0
                                var moments = SIMD4<Double>.zero
                                for (si, size) in sizes.enumerated() {
                                    let mass = k * eventMass * size.0 * size.0 * invPixelArea
                                    for i in nodes.indices {
                                        let u = x[si * nodes.count + i] * mass
                                        for j in nodes.indices {
                                            let v = u * y[si * nodes.count + j]
                                            let q = size.1 / norm * weights[i] * weights[j]
                                            let t = exp(-v.x)
                                            mean += q * v
                                            loss += q * (1 - t)
                                            let b = v.y
                                            moments += (q * t * b) * SIMD4(1, b / 2, b*b / 6, b*b*b / 24)
                                        }
                                    }
                                }
                                for i in 0..<count {
                                    let d = maxD * Double(i) / Double(count - 1)
                                    let p = min(max((d - capLo) / capWidth, 0), 1)
                                    let h = (1 - defaultSpatialDirTailWeight) * dirGamma * d / (1 + dirGamma * d)
                                    let deficit = loss - h * (moments.x + h * (moments.y + h * (moments.z + h * moments.w)))
                                    logs[i] += nCrystals * (p * (mean.x - h * mean.y) + log1p(-p * deficit))
                                }
                            }
                        }
                        for i in 0..<count { phaseMean[i] += weight * exp(logs[i]) }
                    }
                    for i in 0..<count { accum[ch][i] += log(phaseMean[i]) / (k * absorption[ch]) }
                }
            }
        }

        for ki in 0..<count {
            lut[ki] = SIMD4<Float>(
                Float(accum[0][ki]),
                Float(accum[1][ki]),
                Float(accum[2][ki]),
                0.0
            )
        }
        return lut
    }
}

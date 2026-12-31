import CoreGraphics
import Foundation

/// How the low-resolution model depth is brought up to image resolution before the CoC is computed.
public enum DepthRefinementMode: String, Sendable, CaseIterable {
    /// No RGB guidance: the model depth is bilinearly upsampled (for comparison / diagnosis).
    case off
    /// RGB-guided super-resolution: strided joint bilateral + luma-guided local linear fit, then a 1 px
    /// bilateral with the foreground phantom-depth guard (the long-standing default).
    case standard
    /// Joint bilateral upsampling on depth texel centres (no texel-sized blocks) with a weighted median
    /// instead of a weighted mean in both the coarse and the 1 px stage: across a depth step each pixel takes
    /// one side, so the in-between depth halo on silhouettes is about halved (H+ 2048, Middlebury 12MP).
    case enhanced
}

/// Quality preset trading off sample count per pixel vs GPU frame time.
public enum BokehQuality: Sendable, CaseIterable {
    /// Interactive slider scrubbing (~64 BG / 48 FG samples/pixel).
    case interactive
    /// Balanced preview / real-time editing (~128 BG / 96 FG samples/pixel).
    case balanced
    /// Fast Standard export (~224 BG / 160 FG samples/pixel, single-pass gather).
    case export
    /// Physical Layered export: depth-layered exact PSF scatter with Core+Halo split,
    /// clean-background Pull-Push + directional inpainting, foreground color unmixing,
    /// and exposure-relative specular scatter.
    case layered

    public var sampleCount: UInt32 {
        switch self {
        case .interactive: return 64
        case .balanced: return 128
        case .export: return 224
        case .layered: return 448
        }
    }

    public var foregroundSampleCount: UInt32 {
        switch self {
        case .interactive: return 48
        case .balanced: return 96
        case .export: return 160
        case .layered: return 384
        }
    }

    public var inFocusSampleCount: UInt32 {
        switch self {
        case .interactive: return 32
        case .balanced: return 64
        case .export: return 128
        case .layered: return 256
        }
    }
}

/// Focus specification: either by explicit metric distance or by sampling the depth map at a UV point.
public enum FocusTarget: Sendable, Equatable {
    /// Explicit focus plane distance in meters (e.g. `0.35`).
    case distanceMeters(Float)
    /// Normalized image coordinate `(x, y)` in `[0, 1] x [0, 1]` where `(0, 0)` is top-left.
    case normalizedPoint(CGPoint)
}

/// How multiple focus points combine when rendering bokeh.
public enum FocusCombineMode: Int, Sendable, Equatable, CaseIterable, Encodable {
    /// Only the active focus point determines the sharp focal plane (quick rack-focus comparison).
    case activeOnly = 0
    /// All placed focus points stay sharp simultaneously (each pixel uses the nearest focus plane in CoC space).
    case splitFocus = 1
}

/// A single focus point with per-point plane shift and defocus scale.
public struct MultiFocusPoint: Sendable, Equatable {
    /// Normalized image coordinate `(x, y)` in `[0, 1] x [0, 1]` where `(0, 0)` is top-left.
    public var uv: CGPoint
    /// Fine focus plane shift in half-stop distance units `[-1, 1]` (`effectiveMeters = rawMeters * pow(2, shift * 0.5)`).
    public var distanceShift: Float
    /// Per-point defocus/CoC multiplier in `[0.25, 2.0]` (`1.0` = physical lens aperture, lower = deeper sharpness).
    public var blurScale: Float

    public init(uv: CGPoint, distanceShift: Float = 0.0, blurScale: Float = 1.0) {
        self.uv = uv
        self.distanceShift = distanceShift
        self.blurScale = blurScale
    }
}

/// Runtime parameters for lens and bokeh simulation.
public struct BokehParameters: Sendable, Equatable {
    /// Where the simulated lens is focused.
    public var focus: FocusTarget

    /// Optional multi-point focus configuration (up to 4 points). When empty, `focus` is used as a single point.
    public var multiFocusPoints: [MultiFocusPoint] = []
    /// Index of the active/primary focus point within `multiFocusPoints`.
    public var activeFocusIndex: Int = 0
    /// Whether only the active point or all placed points remain sharp.
    public var focusCombineMode: FocusCombineMode = .activeOnly

    /// Working aperture f-number (automatically clamped to `>= lensPack.maxFNumber`).
    public var fNumber: Float

    /// Source camera 35mm-equivalent focal length from EXIF (e.g. `24.0` for iPhone 17 Pro 1x).
    public var sourceFocalLength35mmEquiv: Float

    /// Source camera actual working f-number from EXIF (e.g. `1.78` for iPhone 17 Pro 1x).
    public var sourceFNumber: Float

    /// Source camera sensor crop factor relative to 35mm full-frame (`sourceFocalLength35mmEquiv / actualFocalLengthMM`).
    /// For iPhone 17 Pro 1x (`24 / 6.765`): `3.548`. For full-frame cameras: `1.0`. For APS-C: `1.5`.
    public var sourceSensorCropFactor: Float

    /// If `true`, subtracts the source smartphone lens's own physical blur in quadrature
    /// (`r_add = sqrt(max(r_sim^2 - r_src^2, 0))`) to prevent double-blurring on close-up shots.
    public var subtractSourceLensBlur: Bool


    /// Strength of in-focus optical aberrations (wide-open spherical halo, field curvature, off-axis coma,
    /// lateral chromatic aberration, and aperture diffraction sunstars) from `.lenspack` `defocus == 0` slice.
    /// `0.0` keeps the in-focus plane completely untouched; `1.0` applies full physical lens rendering.
    public var inFocusAberrationStrength: Float

    /// Strength of lens physical natural vignetting from `.lenspack` relative flux curve (`0.0 ... 1.0`).
    public var vignettingStrength: Float

    /// Strength of internal multi-bounce veiling glare (coating stray light bloom on highlights, `0.0 ... 1.5`).
    public var veilingGlareStrength: Float

    /// Strength of subtle physical glass spectral transmission tint (`0.0 ... 1.0`).
    public var colorTransmissionStrength: Float

    /// Strength of patent-verified geometric radial distortion LUT (`0.0 ... 1.0`, default `0.0` off).
    public var distortionStrength: Float

    /// Specular highlight recovery boost applied only to defocused bokeh samples (`0.0 ... 1.5`).
    /// Counteracts sensor highlight clipping (e.g. ProRAW max EDR ~1.27) so specular point-light
    /// bokeh balls retain luminous brilliance instead of turning muddy gray.
    public var highlightBoostStrength: Float

    /// Linear Display P3 luminance threshold above which defocused specular highlight boost activates (default `0.85`).
    public var highlightBoostThreshold: Float

    /// Circle-of-confusion deadzone in mm on 35mm full-frame sensor where subject stays on the in-focus plane.
    public var inFocusDeadzoneMM: Float

    /// Maximum physical CoC radius in mm clamped for GPU sampling bounds (default `3.0` mm: covers every
    /// bundled lens down to its minimum focus distance, e.g. Planar 85 at 1.0 m -> 2.82 mm).
    public var maxCoCRadiusMM: Float

    /// Joint bilateral depth upsampling edge sensitivity.
    public var depthEdgeSigma: Float

    /// RGB-guided depth super-resolution mode (default `.standard`).
    public var depthRefinement: DepthRefinementMode

    /// Quality preset controlling GPU ray/kernel sample count.
    public var quality: BokehQuality

    /// Source optics for layered highlight reconstruction. Nil preserves V1.
    public var highlightSource: OpticalEXIFMetadata? = nil

    public init(
        focus: FocusTarget = .normalizedPoint(CGPoint(x: 0.5, y: 0.5)),
        fNumber: Float = 1.4,
        sourceFocalLength35mmEquiv: Float = 24.0,
        sourceFNumber: Float = 1.78,
        sourceSensorCropFactor: Float = 3.548,
        subtractSourceLensBlur: Bool = true,
        inFocusAberrationStrength: Float = 0.25,
        vignettingStrength: Float = 0.45,
        veilingGlareStrength: Float = 0.70,
        colorTransmissionStrength: Float = 0.80,
        distortionStrength: Float = 0.0,
        highlightBoostStrength: Float = 0.0,
        highlightBoostThreshold: Float = 0.85,
        inFocusDeadzoneMM: Float = 0.012,
        maxCoCRadiusMM: Float = 3.0,
        depthEdgeSigma: Float = 0.08,
        depthRefinement: DepthRefinementMode = .standard,
        quality: BokehQuality = .balanced
    ) {
        self.focus = focus
        self.fNumber = fNumber
        self.sourceFocalLength35mmEquiv = sourceFocalLength35mmEquiv
        self.sourceFNumber = sourceFNumber
        self.sourceSensorCropFactor = sourceSensorCropFactor
        self.subtractSourceLensBlur = subtractSourceLensBlur
        self.inFocusAberrationStrength = inFocusAberrationStrength
        self.vignettingStrength = vignettingStrength
        self.veilingGlareStrength = veilingGlareStrength
        self.colorTransmissionStrength = colorTransmissionStrength
        self.distortionStrength = distortionStrength
        self.highlightBoostStrength = highlightBoostStrength
        self.highlightBoostThreshold = highlightBoostThreshold
        self.inFocusDeadzoneMM = inFocusDeadzoneMM
        self.maxCoCRadiusMM = maxCoCRadiusMM
        self.depthEdgeSigma = depthEdgeSigma
        self.depthRefinement = depthRefinement
        self.quality = quality
    }
}

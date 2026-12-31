import CoreGraphics
import Foundation
import OpticalBokehKit

/// A single focus pin with normalized image position and per-point optical adjustments.
struct FocusPin: Equatable, Sendable, Encodable, Identifiable {
    var id: UUID = UUID()
    var point: CGPoint
    /// Fine focus plane shift in half-stop units `[-1, 1]` (`effectiveMeters = rawMeters * pow(2, shift * 0.5)`).
    var distanceShift: Double = 0.0
    /// Per-point defocus multiplier `[0.25, 2.0]` (`1.0` = lens physical aperture, lower = deeper sharpness).
    var blurScale: Double = 1.0

    enum CodingKeys: String, CodingKey {
        case point, distanceShift, blurScale
    }

    static func == (lhs: FocusPin, rhs: FocusPin) -> Bool {
        lhs.point == rhs.point
            && lhs.distanceShift == rhs.distanceShift
            && lhs.blurScale == rhs.blurScale
    }
}

/// Non-destructive physical lens emulation settings inserted before film simulation in Linear Display P3 HDR.
struct LensEmulationSettings: Equatable, Sendable, Encodable {
    static let maxFocusPoints = 4

    var selectedLensID: String? = nil
    var focusPoints: [FocusPin] = [FocusPin(point: CGPoint(x: 0.5, y: 0.5))]
    var activeFocusIndex: Int = 0
    var focusCombineMode: FocusCombineMode = .splitFocus
    var fNumber: Double = 2.0
    var redrawHighlights = true
    var subtractSourceLensBlur: Bool = true
    var inFocusAberrationStrength: Double = 1.0
    var vignettingStrength: Double = 1.0
    var veilingGlareStrength: Double = 1.0
    var colorTransmissionStrength: Double = 1.0
    var distortionStrength: Double = 0.0
    var highlightBoostStrength: Double = 0.0

    let previewDepthVariant: LensDepthVariant = .small
    var exportDepthVariant: LensDepthVariant = .huge2048
    // Keep the V1 settings digest stable across UI and comparison exports.
    let exportDepthGrid = "1x1"
    let exportRenderMethod = "layered"

    /// Convenience access to the currently active focus pin's normalized UV coordinate.
    var focusPoint: CGPoint {
        get {
            guard !focusPoints.isEmpty else { return CGPoint(x: 0.5, y: 0.5) }
            let idx = min(max(activeFocusIndex, 0), focusPoints.count - 1)
            return focusPoints[idx].point
        }
        set {
            if focusPoints.isEmpty {
                focusPoints = [FocusPin(point: newValue)]
                activeFocusIndex = 0
            } else {
                let idx = min(max(activeFocusIndex, 0), focusPoints.count - 1)
                activeFocusIndex = idx
                focusPoints[idx].point = newValue
            }
        }
    }

    var clampedActiveFocusIndex: Int {
        guard !focusPoints.isEmpty else { return 0 }
        return min(max(activeFocusIndex, 0), focusPoints.count - 1)
    }

    var activeFocusPin: FocusPin {
        guard !focusPoints.isEmpty else { return FocusPin(point: CGPoint(x: 0.5, y: 0.5)) }
        return focusPoints[clampedActiveFocusIndex]
    }

    var isFocusModified: Bool {
        if focusPoints.count != 1 { return true }
        let p = focusPoints[0]
        return abs(p.point.x - 0.5) > 1e-3
            || abs(p.point.y - 0.5) > 1e-3
            || abs(p.distanceShift) > 1e-4
            || abs(p.blurScale - 1.0) > 1e-4
    }

    mutating func resetFocusPoints() {
        focusPoints = [FocusPin(point: CGPoint(x: 0.5, y: 0.5))]
        activeFocusIndex = 0
        focusCombineMode = .splitFocus
    }

    static func makeDefault() -> LensEmulationSettings {
        var s = LensEmulationSettings()
        let storedExport = UserDefaults.standard.string(forKey: LensPreferenceKeys.exportDepthVariant)
            .flatMap(LensDepthVariant.init(rawValue:)) ?? .huge2048
        s.exportDepthVariant = LensEmulationEngine.shared.depthModels.exportVariant(for: storedExport)
        return s
    }

    func persistDepthPreferences() {
        UserDefaults.standard.set(exportDepthVariant.rawValue, forKey: LensPreferenceKeys.exportDepthVariant)
    }

    var isActive: Bool {
        selectedLensID != nil
    }

    var selectedEntry: LensCatalogEntry? {
        LensCatalogEntry.entry(for: selectedLensID)
    }

    /// True if any advanced optical character control differs from physical defaults.
    var isOpticsCharacterModified: Bool {
        let def = LensEmulationSettings()
        return abs(inFocusAberrationStrength - def.inFocusAberrationStrength) > 1e-4
            || abs(vignettingStrength - def.vignettingStrength) > 1e-4
            || abs(veilingGlareStrength - def.veilingGlareStrength) > 1e-4
            || abs(colorTransmissionStrength - def.colorTransmissionStrength) > 1e-4
            || abs(distortionStrength - def.distortionStrength) > 1e-4
            || abs(highlightBoostStrength - def.highlightBoostStrength) > 1e-4
            || redrawHighlights != def.redrawHighlights
            || subtractSourceLensBlur != def.subtractSourceLensBlur
    }

    mutating func resetOpticsCharacter() {
        let def = LensEmulationSettings()
        inFocusAberrationStrength = def.inFocusAberrationStrength
        vignettingStrength = def.vignettingStrength
        veilingGlareStrength = def.veilingGlareStrength
        colorTransmissionStrength = def.colorTransmissionStrength
        distortionStrength = def.distortionStrength
        highlightBoostStrength = def.highlightBoostStrength
        redrawHighlights = def.redrawHighlights
        subtractSourceLensBlur = def.subtractSourceLensBlur
    }

    /// Quantized focus pin key for render caching and change detection.
    struct FocusPinKey: Equatable, Sendable {
        let x: Int
        let y: Int
        let distanceShift: Int
        let blurScale: Int
    }

    /// Subset of parameters affecting the preview bokeh image (excludes export-only settings).
    struct RenderKey: Equatable, Sendable {
        let selectedLensID: String?
        let focusPins: [FocusPinKey]
        let activeFocusIndex: Int
        let focusCombineMode: FocusCombineMode
        let fNumber: Int
        let subtractSourceLensBlur: Bool
        let inFocusAberration: Int
        let vignetting: Int
        let veilingGlare: Int
        let colorTransmission: Int
        let distortion: Int
        let highlightBoost: Int
        let previewDepthVariant: LensDepthVariant
    }

    var renderKey: RenderKey {
        RenderKey(
            selectedLensID: selectedLensID,
            focusPins: focusPoints.prefix(Self.maxFocusPoints).map {
                FocusPinKey(
                    x: Int(($0.point.x * 10_000).rounded()),
                    y: Int(($0.point.y * 10_000).rounded()),
                    distanceShift: Int(($0.distanceShift * 1_000).rounded()),
                    blurScale: Int(($0.blurScale * 1_000).rounded())
                )
            },
            activeFocusIndex: (focusPoints.count > 1 && focusCombineMode == .splitFocus) ? 0 : clampedActiveFocusIndex,
            focusCombineMode: focusPoints.count > 1 ? focusCombineMode : .activeOnly,
            fNumber: Int((fNumber * 100).rounded()),
            subtractSourceLensBlur: subtractSourceLensBlur,
            inFocusAberration: Int((inFocusAberrationStrength * 1000).rounded()),
            vignetting: Int((vignettingStrength * 1000).rounded()),
            veilingGlare: Int((veilingGlareStrength * 1000).rounded()),
            colorTransmission: Int((colorTransmissionStrength * 1000).rounded()),
            distortion: Int((distortionStrength * 1000).rounded()),
            highlightBoost: Int((highlightBoostStrength * 1000).rounded()),
            previewDepthVariant: previewDepthVariant
        )
    }

    func makeBokehParameters(exif: OpticalEXIFMetadata, quality: BokehQuality) -> BokehParameters {
        let safePins = focusPoints.isEmpty ? [FocusPin(point: CGPoint(x: 0.5, y: 0.5))] : Array(focusPoints.prefix(Self.maxFocusPoints))
        let safeActiveIdx = min(max(activeFocusIndex, 0), safePins.count - 1)
        var parameters = BokehParameters(
            focus: .normalizedPoint(safePins[safeActiveIdx].point),
            fNumber: Float(fNumber),
            sourceFocalLength35mmEquiv: exif.effectiveFocalLength35mmEquiv,
            sourceFNumber: exif.fNumber,
            sourceSensorCropFactor: exif.effectiveSensorCropFactor,
            subtractSourceLensBlur: subtractSourceLensBlur,
            inFocusAberrationStrength: Float(inFocusAberrationStrength),
            vignettingStrength: Float(vignettingStrength),
            veilingGlareStrength: Float(veilingGlareStrength),
            colorTransmissionStrength: Float(colorTransmissionStrength),
            distortionStrength: Float(distortionStrength),
            highlightBoostStrength: Float(highlightBoostStrength),
            // Weighted-median refinement: removes the in-between depth halo on H+ silhouettes.
            depthRefinement: .enhanced,
            quality: quality
        )
        parameters.multiFocusPoints = safePins.map {
            MultiFocusPoint(
                uv: $0.point,
                distanceShift: Float($0.distanceShift),
                blurScale: Float($0.blurScale)
            )
        }
        parameters.activeFocusIndex = safeActiveIdx
        parameters.focusCombineMode = safePins.count > 1 ? focusCombineMode : .activeOnly
        if quality == .layered && redrawHighlights {
            parameters.highlightSource = exif
        }
        return parameters
    }
}

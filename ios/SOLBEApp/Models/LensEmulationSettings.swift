import CoreGraphics
import Foundation
import OpticalBokehKit

/// Non-destructive physical lens emulation settings inserted before film simulation in Linear Display P3 HDR.
struct LensEmulationSettings: Equatable, Sendable, Encodable {
    var selectedLensID: String? = nil
    var focusPoint: CGPoint = CGPoint(x: 0.5, y: 0.5)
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
            || isOpticsExpertModified
    }

    var isOpticsExpertModified: Bool {
        let def = LensEmulationSettings()
        return abs(veilingGlareStrength - def.veilingGlareStrength) > 1e-4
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

    /// Subset of parameters affecting the preview bokeh image (excludes export-only settings).
    struct RenderKey: Equatable, Sendable {
        let selectedLensID: String?
        let focusX: Int
        let focusY: Int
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
            focusX: Int((focusPoint.x * 10_000).rounded()),
            focusY: Int((focusPoint.y * 10_000).rounded()),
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
        var parameters = BokehParameters(
            focus: .normalizedPoint(focusPoint),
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
        if quality == .layered && redrawHighlights {
            parameters.highlightSource = exif
        }
        return parameters
    }
}

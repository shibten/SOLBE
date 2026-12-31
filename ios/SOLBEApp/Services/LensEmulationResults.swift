import Foundation
import SpektrafilmCore
import UIKit

enum LensEmulationError: Error, LocalizedError {
    case metalUnavailable
    case insufficientDepthMemory
    case missingDepthModels(String)
    case inpaintModelRequired
    case missingBundledResources(String)
    case lensNotFound(String)
    case shaderCompilationFailed(String)
    case allocationFailed(String)
    case commandBufferFailed(String)

    var errorDescription: String? {
        switch self {
        case .insufficientDepthMemory:
            return String(localized: "Not enough memory for 2560 depth. Select 2048 and try again.")
        case .missingDepthModels(let names):
            return String(localized: "Import the missing Depth Pro 2 models: \(names).")
        case .inpaintModelRequired:
            return String(localized: "Import LaMa (lama_w1.aar) to use lens blur when exporting.")
        case .metalUnavailable:
            return String(localized: "Metal GPU is unavailable on this device.")
        case .missingBundledResources(let detail):
            return String(localized: "Optical assets could not be found: \(detail)")
        case .lensNotFound(let id):
            return String(localized: "Lens profile '\(id)' could not be loaded.")
        case .shaderCompilationFailed(let detail):
            return String(localized: "Failed to prepare optical bridge shaders: \(detail)")
        case .allocationFailed(let detail):
            return String(localized: "Not enough GPU memory for lens emulation (\(detail)).")
        case .commandBufferFailed(let detail):
            return detail
        }
    }
}

/// Output of applying physical lens bokeh to an `ImageBuffer` in Linear Display P3 HDR.
struct LensBufferResult: Sendable {
    /// Linear Display P3 Float32 RGB buffer (fed directly to `SpektrafilmCore` with `inputColorSpace = "Display P3"`, `inputCCTFDecoding = false`).
    let buffer: ImageBuffer
    let resolvedFocusMeters: Float
    var resolvedFocusMetersList: [Float] = []
    let elapsedSeconds: Double
    /// 16-bit grayscale PNG of the refined depth the bokeh used (only when requested).
    var depthMapPNG: Data? = nil
}

/// Output of rendering a fast interactive Lens Studio raw preview directly on GPU.
struct LensPreviewFrame: @unchecked Sendable {
    let image: UIImage
    let resolvedFocusMeters: Float
    var resolvedFocusMetersList: [Float] = []
    let elapsedSeconds: Double
}

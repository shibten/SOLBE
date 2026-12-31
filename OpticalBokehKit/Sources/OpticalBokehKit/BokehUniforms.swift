import Foundation
@preconcurrency import Metal
import simd

/// Exact mirror of `BokehUniforms` in `Shaders/OpticalBokeh.metal`.
internal struct BokehUniforms {
    var imageSize: SIMD2<UInt32>
    var tileGridSize: SIMD2<UInt32>

    var glareSize: SIMD2<UInt32>
    var focusMode: UInt32

    var focusUV: SIMD2<Float>
    var focusDistanceMeters: Float
    var focalLengthMM: Float

    var fNumber: Float
    var sourceFocalLengthMM: Float
    var sourceFNumber: Float
    var sourceSensorCropFactor: Float

    var imageCircleRadiusMM: Float
    var pxPerMM: Float
    var inFocusDeadzoneMM: Float
    var maxCoCRadiusMM: Float

    var depthEdgeSigma: Float
    var inFocusAberrationStrength: Float
    var vignettingStrength: Float
    var veilingGlareStrength: Float

    var veilingGlareFactor: Float
    var colorTransmissionStrength: Float
    var distortionStrength: Float
    var distortionEdgeZoom: Float

    var transmissionRGBP3: SIMD4<Float>

    var fBlend: Float
    var fIndex0: UInt32
    var fIndex1: UInt32
    var subtractSourceLensBlur: UInt32

    var numFocus: UInt32
    var numF: UInt32
    var numDefocus: UInt32
    var numField: UInt32

    var bgSampleCount: UInt32
    var fgSampleCount: UInt32
    var inFocusSampleCount: UInt32
    var inFocusDefocusIndex: UInt32

    var distortionLUTCount: UInt32
    var tileDilationRadius: UInt32
    var bilateralStridePx: UInt32
    var isUltraMode: UInt32 = 0

    var highlightBoostStrength: Float
    var highlightBoostThreshold: Float
    var maxSearchRadiusPx: Float
    var bgMipMaxLevel: Float

    /// `kDepthRefine*` bits in the shader: 1 = off (bilinear), 2 = texel-centred JBU, 4 = ramp snapping.
    var depthRefineFlags: UInt32 = 0
    var focusPointCount: UInt32 = 1
    var focusCombineMode: UInt32 = 0
    var activeFocusIndex: UInt32 = 0

    var focusUV0: SIMD2<Float> = SIMD2<Float>(0.5, 0.5)
    var focusUV1: SIMD2<Float> = SIMD2<Float>(0.5, 0.5)
    var focusUV2: SIMD2<Float> = SIMD2<Float>(0.5, 0.5)
    var focusUV3: SIMD2<Float> = SIMD2<Float>(0.5, 0.5)

    var focusDistanceScale: SIMD4<Float> = SIMD4<Float>(repeating: 1.0)
    var focusBlurScale: SIMD4<Float> = SIMD4<Float>(repeating: 1.0)
}

/// GPU-side progress of one `encode`, reported as each stage actually STARTS on the GPU
/// (via `MTLSharedEvent` signals between encoders). Delivered on a private serial queue.
public enum BokehRenderStage: Sendable, Equatable {
    /// Depth edge refinement against the image + signed CoC map (+ tile PSF extents)
    case refiningDepth
    /// `.layered`: rebuilding the background hidden behind foreground objects (Pull-Push + directional inpainting)
    case fillingHiddenBackground
    /// `.layered` with `cleanBackgroundInpainter`: the external inpainter (e.g. LaMa) is refilling that background
    case inpaintingHiddenBackground
    /// Standard single-pass lens blur gather; `fraction` of the image rows done
    case renderingBackground(fraction: Double)
    /// `.layered`: exact scatter of depth layer `index` of `count` (far -> near, 0-based) has started
    case renderingDepthLayer(index: Int, count: Int)
    /// Veiling glare + distortion
    case opticalEffects
    /// All GPU work of this encode has completed
    case finished
}

/// GPU timing for one command buffer produced during `prepareBgSeedBand`.
public struct BgSeedCommandBufferTiming: Sendable {
    public let label: String
    public let gpuMilliseconds: Double

    public init(label: String, gpuMilliseconds: Double) {
        self.label = label
        self.gpuMilliseconds = gpuMilliseconds
    }
}

/// Per-encode token holding a dedicated GPU result buffer for this command buffer's resolved focus distance.
/// Readable immediately after `commandBuffer.waitUntilCompleted()` without racing against completion handlers
/// or concurrent preview/export encodes.
public final class BokehEncodeResult: @unchecked Sendable {
    private let focusMetersBuffer: MTLBuffer
    private let focusPointCount: Int

    /// The command buffer to encode any follow-up work into, then commit and wait on. It is the caller's
    /// buffer unless `allowsCommandBufferSplitting` let the renderer commit it part-way and continue in new
    /// buffers from the same queue.
    public internal(set) var commandBuffer: MTLCommandBuffer
    /// Buffers the renderer already committed (in order) when it split the work. They finish before
    /// `commandBuffer`; check their `status` / `error` too.
    public internal(set) var committedCommandBuffers: [MTLCommandBuffer] = []

    /// Set by the V1 export only after geometry and required model prediction succeeded.
    public internal(set) var edgeBandMaskedPixels: Int?
    public internal(set) var edgeBandKernelNames: [String] = []
    /// Per-command-buffer GPU timings recorded by `prepareBgSeedBand` (in submission order).
    public internal(set) var bgSeedCommandBufferTimings: [BgSeedCommandBufferTiming] = []

    internal init(focusMetersBuffer: MTLBuffer, focusPointCount: Int = 1, commandBuffer: MTLCommandBuffer) {
        self.focusMetersBuffer = focusMetersBuffer
        self.focusPointCount = max(1, min(focusPointCount, 4))
        self.commandBuffer = commandBuffer
    }

    /// Metric focus plane distance (in meters) resolved by this specific `encode` call.
    /// Read after the associated `MTLCommandBuffer` has finished executing.
    public var resolvedFocusMeters: Float {
        let v = focusMetersBuffer.contents().assumingMemoryBound(to: Float.self).pointee
        return (v.isFinite && v > 0.01) ? v : 1.0
    }

    /// Effective metric focus distance (in meters) for each focus point slot `[0 ..< focusPointCount]`.
    public var resolvedFocusMetersList: [Float] {
        let ptr = focusMetersBuffer.contents().assumingMemoryBound(to: Float.self)
        return (0..<focusPointCount).map { idx in
            let v = ptr[1 + idx]
            return (v.isFinite && v > 0.01) ? v : 1.0
        }
    }
}

/// Mirrors `InpaintUniforms` in OpticalBokeh.metal.
struct InpaintUniforms {
    var fullSize: SIMD2<UInt32>
    var workSize: SIMD2<UInt32>
    var invScale: SIMD2<Float>
    var validThreshold: Float
    var dilatePx: UInt32
    var localMode: UInt32 = 0
}

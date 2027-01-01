import Accelerate
import Foundation
import Metal
import simd

public enum MetalEngineError: Error, LocalizedError {
    case metalUnavailable
    case shaderLibraryNotFound
    case shaderCompilationFailed(String)
    case pipelineCreationFailed(String)
    case textureAllocationFailed(Int, Int)
    case bufferAllocationFailed(Int)
    case commandBufferFailed(String)
    /// iOS refused GPU work because the app was not in the foreground
    /// (`MTLCommandBufferError.notPermitted`).
    case backgroundExecutionNotPermitted

    public var errorDescription: String? {
        switch self {
        case .metalUnavailable:
            return "Metal GPU device or command queue is unavailable."
        case .shaderLibraryNotFound:
            return "Could not locate SpektrafilmShaders.metal or compiled default Metal library."
        case .shaderCompilationFailed(let message):
            return "Failed to compile SpektrafilmShaders.metal: \(message)"
        case .pipelineCreationFailed(let fnName):
            return "Failed to create Metal compute pipeline for '\(fnName)'."
        case .textureAllocationFailed(let width, let height):
            return "Failed to allocate Metal texture (\(width)x\(height))."
        case .bufferAllocationFailed(let bytes):
            return "Failed to allocate Metal buffer (\(bytes) bytes)."
        case .commandBufferFailed(let detail):
            return "Metal command buffer execution failed: \(detail)"
        case .backgroundExecutionNotPermitted:
            return "Processing was interrupted because the app moved to the background. Keep the app open until it finishes."
        }
    }

    /// Maps a failed command buffer's error, keeping background-execution denial distinguishable.
    static func fromCommandBufferError(_ error: Error) -> MetalEngineError {
        let ns = error as NSError
        if ns.domain == MTLCommandBufferErrorDomain && ns.code == MTLCommandBufferError.Code.notPermitted.rawValue {
            return .backgroundExecutionNotPermitted
        }
        return .commandBufferFailed(error.localizedDescription)
    }
}


// MARK: - Metal Uniform Structs (matching SpektrafilmShaders.metal layouts)

internal struct DimensionsParamsGPU {
    var width: UInt32
    var height: UInt32
}

internal struct AutoExposureProxyParamsGPU {
    var srcWidth: UInt32
    var srcHeight: UInt32
    var dstWidth: UInt32
    var dstHeight: UInt32
    var scale: Float
}

internal struct FilmingParamsGPU {
    var matRow0: SIMD3<Float>
    var matRow1: SIMD3<Float>
    var matRow2: SIMD3<Float>
    var autoExposureScale: Float
    var exposureCompScale: Float
    var inputCCTFType: UInt32
    var applyCCTFDecoding: UInt32
}

internal struct BoostHighlightsParamsGPU {
    var invMaxRaw: Float
    var a: Float
    var rawX0: Float
    var boostScale: Float
}

internal struct GaussianPassParamsGPU {
    var radii: SIMD3<Int32>
    var offsets: SIMD3<Int32>
}

internal struct BlendParamsGPU {
    var a: SIMD3<Float>
    var b: SIMD3<Float>
}

internal struct Blend3ParamsGPU {
    var a: SIMD3<Float>
    var b: SIMD3<Float>
    var c: SIMD3<Float>
}

internal struct ScaleLogParamsGPU {
    var scale: SIMD3<Float>
    var bias: SIMD3<Float>
}

internal struct CurveInterpParamsGPU {
    var counts: SIMD3<Int32>
    var offsets: SIMD3<Int32>
    var gamma: SIMD3<Float>
}

internal struct DirCouplersShaderParamsGPU {
    var densityMax: SIMD3<Float>
    var col0: SIMD3<Float>
    var col1: SIMD3<Float>
    var col2: SIMD3<Float>
    var isPositive: UInt32
}

internal struct DyeCloudExpectedParamsGPU {
    var capLo: SIMD3<Float>
    var capWidth: SIMD3<Float>
    var expectedScale: SIMD3<Float>
}

internal struct DyeCloudGrainParamsGPU {
    var capLo: SIMD3<Float>
    var capWidth: SIMD3<Float>
    var cellLambda: SIMD3<Float>
    var eventMass: SIMD3<Float>
    var sigmaUM: SIMD3<Float>
    var pixelSizeUM: Float
    var cutoffSigmas: Float
    var cellUM: Float
    var invErfCutoff: Float
    var sizeSigmaLnR: Float
    var sizeMinMult: Float
    var sizeMaxMult: Float
    var binomialResidual: Float
    var sublayerIndex: UInt32
    var isFirstLayer: UInt32
    var yOffset: UInt32
    var stripHeight: UInt32
    var seedSalt: UInt32
}

internal struct DyeCloudGaussPostDirParamsGPU {
    var capLo: SIMD3<Float>
    var capWidth: SIMD3<Float>
    var calibratedVarianceDensity: SIMD3<Float>
    var dirGamma: Float
    var binomialResidual: Float
    var sublayerIndex: UInt32
    var isFirstLayer: UInt32
    var knotCount: UInt32
    var seedSalt: UInt32
    var _pad0: UInt32 = 0
    var _pad1: UInt32 = 0
}

internal struct DyeCloudSpatialDirParamsGPU {
    var gamma: Float
    var tailWeight: Float
    var applyTransShift: UInt32 = 0
    var shiftInvMaxD: Float = 0.0
}

internal struct DyeCloudPreviewProxyLayerGPU {
    var capLo: SIMD3<Float>
    var capWidth: SIMD3<Float>
    var varPerProb: SIMD3<Float>
    var c1Px: SIMD3<Float>
    var c2Px: SIMD3<Float>
}

internal struct DyeCloudPreviewProxyParamsGPU {
    var layer0: DyeCloudPreviewProxyLayerGPU
    var layer1: DyeCloudPreviewProxyLayerGPU
    var layer2: DyeCloudPreviewProxyLayerGPU
    var layer3: DyeCloudPreviewProxyLayerGPU
    var layer4: DyeCloudPreviewProxyLayerGPU
    var dirGamma: Float
    var binomialResidual: Float
    var layerCount: UInt32
    var seedSalt: UInt32
}

internal struct MicroStructureParamsGPU {
    var mu: Float
    var sigma: Float
    var seedSalt: UInt32
}

internal struct BuildLUT3DParamsGPU {
    var dataMin: SIMD3<Float>
    var stepDelta: SIMD3<Float>
    var postScale: SIMD3<Float>
    var postBias: SIMD3<Float>
    var steps: UInt32
    var wlCount: UInt32
}

internal struct EnlargerLUTParamsGPU {
    var dataMin: SIMD3<Float>
    var invSpan: SIMD3<Float>
    var postExposureScale: Float
    var applyLog10: UInt32
}

internal struct ScannerLUTParamsGPU {
    var dataMin: SIMD3<Float>
    var invSpan: SIMD3<Float>
}

internal struct DigitalScanInvertParamsGPU {
    var baseDensity: SIMD3<Float>
    var unmixRow0: SIMD3<Float>
    var unmixRow1: SIMD3<Float>
    var unmixRow2: SIMD3<Float>
    var invGamma: SIMD3<Float>
    var balanceGain: SIMD3<Float>
    var balanceOffset: SIMD3<Float>
    var colorGain: SIMD3<Float>
    var toneGamma: Float
    var toneDMax: Float
    var toneStrength: Float
    var bwScaleM: Float
    var bwOffsetQ: Float
    var isPositive: UInt32
    var labDMaxScale: Float = 0
}

internal struct ChromaNRParamsGPU {
    var amount: Float
}

internal struct ScannerXYZToRGBParamsGPU {
    var scanXyzToRgbRow0: SIMD3<Float>
    var scanXyzToRgbRow1: SIMD3<Float>
    var scanXyzToRgbRow2: SIMD3<Float>
    var csRgbToXyzRow0: SIMD3<Float>
    var csRgbToXyzRow1: SIMD3<Float>
    var csRgbToXyzRow2: SIMD3<Float>
    var csXyzToRgbRow0: SIMD3<Float>
    var csXyzToRgbRow1: SIMD3<Float>
    var csXyzToRgbRow2: SIMD3<Float>
    var illuminantXYZ: SIMD3<Float>
    var chromaKnee: SIMD3<Float>
    var lightnessKnee: SIMD3<Float>
    var cam16DRGB: SIMD3<Float>
    var bwScaleM: Float
    var bwOffsetQ: Float
    var lightnessWhite: Float
    var cMaxLMin: Float
    var cMaxLMax: Float
    var cam16FL: Float
    var cam16NBB: Float
    var cam16Z: Float
    var cam16AW: Float
    var cam16N: Float
    var cam16Pow029Scale: Float
    var cam16FL025: Float
    var applyBWCorr: UInt32
    var inputIsLogXYZ: UInt32
    var hasGlare: UInt32
    var gamutAlgo: UInt32
    var applyLightnessComp: UInt32
    var cctfType: UInt32
}


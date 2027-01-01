import Accelerate
import Foundation

public enum SpectralTablesError: Error, LocalizedError {
    case missingResource(String)
    case invalidBinaryHeader(String)
    case invalidBinaryPayloadSize(expected: Int, actual: Int)

    public var errorDescription: String? {
        switch self {
        case .missingResource(let name):
            return "Missing bundled spectral resource '\(name)'."
        case .invalidBinaryHeader(let detail):
            return "Invalid spectral LUT header: \(detail)"
        case .invalidBinaryPayloadSize(let expected, let actual):
            return "Invalid spectral LUT size: expected \(expected) bytes, got \(actual)."
        }
    }
}

/// RGB <-> XYZ conversion matrices and whitepoint metadata exported from `colour.RGB_COLOURSPACES`.
public struct ColorSpaceSpec: Codable, Sendable, Equatable {
    public let matrixRGBToXYZ: [[Double]]
    public let matrixXYZToRGB: [[Double]]
    public let whitepointXY: [Double]
    public let whitepointName: String

    enum CodingKeys: String, CodingKey {
        case matrixRGBToXYZ = "matrix_RGB_to_XYZ"
        case matrixXYZToRGB = "matrix_XYZ_to_RGB"
        case whitepointXY = "whitepoint_xy"
        case whitepointName = "whitepoint_name"
    }

    public init(
        matrixRGBToXYZ: [[Double]],
        matrixXYZToRGB: [[Double]],
        whitepointXY: [Double],
        whitepointName: String
    ) {
        self.matrixRGBToXYZ = matrixRGBToXYZ
        self.matrixXYZToRGB = matrixXYZToRGB
        self.whitepointXY = whitepointXY
        self.whitepointName = whitepointName
    }
}

/// Decoded Hanatos 2025 2D triangular-coordinate irradiance spectra LUT (`[width][height][channels]`).
public struct HanatosSpectraLUT: Sendable, Equatable {
    public let width: Int
    public let height: Int
    public let channels: Int
    /// Row-major `[i * height * channels + j * channels + wl]` Float32 values converted from Float16.
    public let floatData: [Float]

    public init(width: Int, height: Int, channels: Int, floatData: [Float]) {
        self.width = width
        self.height = height
        self.channels = channels
        self.floatData = floatData
    }

    @inlinable
    public func value(i: Int, j: Int, wavelengthIndex wl: Int) -> Double {
        Double(floatData[(i * height + j) * channels + wl])
    }

    @inlinable
    public func floatValue(i: Int, j: Int, wavelengthIndex wl: Int) -> Float {
        floatData[(i * height + j) * channels + wl]
    }

    public static func load(from url: URL, expectedMagic: String = "HS25") throws -> HanatosSpectraLUT {
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        guard data.count >= 16 else {
            throw SpectralTablesError.invalidBinaryHeader("file smaller than 16 bytes")
        }

        let magic = String(decoding: data[0..<4], as: UTF8.self)
        guard magic == expectedMagic else {
            throw SpectralTablesError.invalidBinaryHeader("expected magic \(expectedMagic), got \(magic)")
        }

        let width = Int(readUInt32LE(data, offset: 4))
        let height = Int(readUInt32LE(data, offset: 8))
        let channels = Int(readUInt32LE(data, offset: 12))

        guard (width, height, channels) == (192, 192, 81) else {
            throw SpectralTablesError.invalidBinaryHeader("unexpected dimensions")
        }
        let elementCount = width * height * channels
        let expectedBytes = 16 + elementCount * 2
        guard data.count == expectedBytes else {
            throw SpectralTablesError.invalidBinaryPayloadSize(expected: expectedBytes, actual: data.count)
        }

        var floats = [Float](repeating: 0, count: elementCount)
        let rowCount = width * height
        data.withUnsafeBytes { rawBuffer in
            let srcBase = rawBuffer.baseAddress!.advanced(by: 16)
            floats.withUnsafeMutableBytes { dstBuffer in
                var srcView = vImage_Buffer(
                    data: UnsafeMutableRawPointer(mutating: srcBase),
                    height: vImagePixelCount(rowCount),
                    width: vImagePixelCount(channels),
                    rowBytes: channels * MemoryLayout<UInt16>.stride
                )
                var dstView = vImage_Buffer(
                    data: dstBuffer.baseAddress!,
                    height: vImagePixelCount(rowCount),
                    width: vImagePixelCount(channels),
                    rowBytes: channels * MemoryLayout<Float>.stride
                )
                vImageConvert_Planar16FtoPlanarF(&srcView, &dstView, vImage_Flags(kvImageNoFlags))
            }
        }

        return HanatosSpectraLUT(width: width, height: height, channels: channels, floatData: floats)
    }

    private static func readUInt32LE(_ data: Data, offset: Int) -> UInt32 {
        let b0 = UInt32(data[offset])
        let b1 = UInt32(data[offset + 1]) << 8
        let b2 = UInt32(data[offset + 2]) << 16
        let b3 = UInt32(data[offset + 3]) << 24
        return b0 | b1 | b2 | b3
    }
}

private struct SpectralTablesJSONPayload: Codable {
    let wavelengths: [Double]
    let cmfsCIE1931_2Deg: [[Double]]
    let lmsStockmanSharpe2Deg: [[Double]]
    let mallett2019Basis: [[Double]]
    let illuminants: [String: [Double]]
    let colorSpaces: [String: ColorSpaceSpec]

    enum CodingKeys: String, CodingKey {
        case wavelengths
        case cmfsCIE1931_2Deg = "cmfs_cie1931_2deg"
        case lmsStockmanSharpe2Deg = "lms_stockman_sharpe_2deg"
        case mallett2019Basis = "mallett2019_basis"
        case illuminants
        case colorSpaces = "color_spaces"
    }
}

/// Bundled spectral observer tables, illuminants, RGB color space matrices, and Hanatos 2025 spectra LUT.
public final class SpectralTables: Sendable {
    public static let shared: SpectralTables = {
        do {
            return try SpectralTables(bundle: .module)
        } catch {
            fatalError("Failed to initialize Spektrafilm SpectralTables: \(error)")
        }
    }()

    public let wavelengths: [Double]
    public let cmfsCIE1931_2Deg: [[Double]]
    public let lmsStockmanSharpe2Deg: [[Double]]
    public let mallett2019Basis: [[Double]]
    public let illuminants: [String: [Double]]
    public let colorSpaces: [String: ColorSpaceSpec]
    static let arcticSpectra: HanatosSpectraLUT = {
        guard let url = SpektrafilmResourceLocator.url(forResource: "arctic2026beta04_spectra", withExtension: "bin", in: .module),
              let lut = try? HanatosSpectraLUT.load(from: url, expectedMagic: "AR04") else {
            fatalError("Missing or invalid Arctic reflectance table")
        }
        return lut
    }()

    public let hanatos2025Spectra: HanatosSpectraLUT

    public init(bundle: Bundle? = nil) throws {
        let resolvedBundle = bundle ?? .module
        guard let jsonURL = SpektrafilmResourceLocator.url(
            forResource: "spectral_tables",
            withExtension: "json",
            in: resolvedBundle
        ) else {
            throw SpectralTablesError.missingResource("spectral_tables.json")
        }

        guard let binURL = SpektrafilmResourceLocator.url(
            forResource: "hanatos2025_spectra",
            withExtension: "bin",
            in: resolvedBundle
        ) else {
            throw SpectralTablesError.missingResource("hanatos2025_spectra.bin")
        }

        let jsonData = try Data(contentsOf: jsonURL)
        let decoded = try JSONDecoder().decode(SpectralTablesJSONPayload.self, from: jsonData)

        self.wavelengths = decoded.wavelengths
        self.cmfsCIE1931_2Deg = decoded.cmfsCIE1931_2Deg
        self.lmsStockmanSharpe2Deg = decoded.lmsStockmanSharpe2Deg
        self.mallett2019Basis = decoded.mallett2019Basis
        self.illuminants = decoded.illuminants
        self.colorSpaces = decoded.colorSpaces
        self.hanatos2025Spectra = try HanatosSpectraLUT.load(from: binURL)
    }

    public func illuminant(_ name: String) -> [Double]? {
        illuminants[name]
    }

    public func colorSpace(_ name: String) -> ColorSpaceSpec? {
        colorSpaces[name]
    }
}

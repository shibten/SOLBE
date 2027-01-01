import CoreGraphics
import CoreImage
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers
#if canImport(Photos)
import Photos
#endif

public enum ImageExporterError: Error, LocalizedError {
    case emptyImage
    case unsupportedColorSpace
    case failedToCreateCGImage
    case failedToCreateDestination(String)
    case failedToFinalizeImage(String)
    case photoLibraryUnavailable
    case photoLibraryPermissionDenied

    public var errorDescription: String? {
        switch self {
        case .emptyImage:
            return "Cannot export an empty ImageBuffer."
        case .unsupportedColorSpace:
            return "Target export CGColorSpace could not be created."
        case .failedToCreateCGImage:
            return "Failed to construct CGImage from pixel buffer."
        case .failedToCreateDestination(let format):
            return "Failed to create CGImageDestination for format \(format)."
        case .failedToFinalizeImage(let format):
            return "Failed to finalize encoded image data for format \(format)."
        case .photoLibraryUnavailable:
            return "PHPhotoLibrary is unavailable on this platform."
        case .photoLibraryPermissionDenied:
            return "Photo Library add permission was denied."
        }
    }
}

public enum ExportFormat: String, CaseIterable, Codable, Sendable, Identifiable {
    case heic
    case jpeg
    case tiff16
    case png16

    public var id: String { rawValue }

    public var utType: UTType {
        switch self {
        case .heic: return .heic
        case .jpeg: return .jpeg
        case .tiff16: return .tiff
        case .png16: return .png
        }
    }

    public var fileExtension: String {
        switch self {
        case .heic: return "heic"
        case .jpeg: return "jpg"
        case .tiff16: return "tiff"
        case .png16: return "png"
        }
    }

    public var is16Bit: Bool {
        switch self {
        case .tiff16, .png16: return true
        case .heic, .jpeg: return false
        }
    }

    public var displayName: String {
        switch self {
        case .heic: return "HEIC"
        case .jpeg: return "JPEG"
        case .tiff16: return "TIFF (16-bit)"
        case .png16: return "PNG (16-bit)"
        }
    }
}

public enum ExportColorSpace: String, CaseIterable, Codable, Sendable, Identifiable {
    case displayP3 = "Display P3"
    case sRGB = "sRGB"

    public var id: String { rawValue }

    public var cgColorSpace: CGColorSpace? {
        switch self {
        case .displayP3:
            return CGColorSpace(name: CGColorSpace.displayP3)
        case .sRGB:
            return CGColorSpace(name: CGColorSpace.sRGB)
        }
    }
}

public struct ExportOptions: Sendable {
    public var format: ExportFormat
    public var colorSpace: ExportColorSpace
    /// Set `true` if `ImageBuffer` is already CCTF-encoded in `colorSpace`; `false` if linear.
    public var isDisplayEncoded: Bool
    /// Lossy quality for HEIC/JPEG in `[0.0, 1.0]`.
    public var quality: Double
    public var metadata: ImageMetadata?

    public init(
        format: ExportFormat = .jpeg,
        colorSpace: ExportColorSpace = .displayP3,
        isDisplayEncoded: Bool = true,
        quality: Double = 0.94,
        metadata: ImageMetadata? = nil
    ) {
        self.format = format
        self.colorSpace = colorSpace
        self.isDisplayEncoded = isDisplayEncoded
        self.quality = quality
        self.metadata = metadata
    }
}

/// Multi-format image exporter supporting HEIC, JPEG, 16-bit TIFF, and 16-bit PNG
/// with embedded ICC profiles, preserved EXIF/TIFF/GPS metadata, and Photo Library saving.
public enum ImageExporter {
    public static let softwareIdentifier = "SOLBE"
    /// High-resolution auto-downscale threshold (~20.5 MP); photos at or below 20 MP are kept as-is.
    public static let highResDownscaleThresholdPixels: Double = 20_500_000.0
    /// Above 36 MP, downscale by exact 1/2 per side (1/4 area) to land 40–80 MP photos in 10–20 MP.
    public static let highResHalfScaleThresholdPixels: Double = 36_000_000.0

    /// Returns cleanly scaled output dimensions targeting the 10–20 MP range using exact rational
    /// scale factors (`3/4` for 21–35 MP, `1/2` for 36 MP+), or `nil` when the image is already <= ~20 MP.
    public static func autoDownscaledDimensions(width: Int, height: Int) -> (width: Int, height: Int)? {
        guard width > 0, height > 0 else { return nil }
        let pixels = Double(width) * Double(height)
        guard pixels > highResDownscaleThresholdPixels else { return nil }
        let scale: Double = (pixels >= highResHalfScaleThresholdPixels) ? 0.5 : 0.75
        let outW = max(1, Int((Double(width) * scale).rounded()))
        let outH = max(1, Int((Double(height) * scale).rounded()))
        guard outW < width || outH < height else { return nil }
        return (outW, outH)
    }

    private static let exportCtxLock = NSLock()
    private static var exportCIContexts: [String: CIContext] = [:]

    private static func exportContext(for device: MTLDevice, colorSpace: CGColorSpace) -> CIContext {
        let key = "\(ObjectIdentifier(device).hashValue)_\(colorSpace.name as String? ?? "cs")"
        exportCtxLock.lock()
        defer { exportCtxLock.unlock() }
        if let existing = exportCIContexts[key] { return existing }
        let ctx = CIContext(
            mtlDevice: device,
            options: [
                .workingColorSpace: colorSpace,
                .outputColorSpace: colorSpace,
                .cacheIntermediates: false,
            ]
        )
        exportCIContexts[key] = ctx
        return ctx
    }

    /// Zero-copy GPU-direct hardware export from a Metal top-down `.rgba16Float` / `.rgba32Float` texture.
    /// Avoids all CPU Float32 arrays, CPU downscaling, and CPU 8/16-bit packing loops.
    public static func exportData(
        texture: MTLTexture,
        device: MTLDevice,
        targetDimensions: (width: Int, height: Int)? = nil,
        isLinearDisplayP3: Bool = false,
        options: ExportOptions
    ) throws -> Data {
        let texW = texture.width
        let texH = texture.height
        guard texW > 0, texH > 0 else {
            throw ImageExporterError.emptyImage
        }
        guard let dstCS = options.colorSpace.cgColorSpace else {
            throw ImageExporterError.unsupportedColorSpace
        }
        let srcCS: CGColorSpace
        if isLinearDisplayP3, let linP3 = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3) {
            srcCS = linP3
        } else {
            srcCS = dstCS
        }
        guard let rawCI = CIImage(mtlTexture: texture, options: [.colorSpace: srcCS]) else {
            throw ImageExporterError.failedToCreateCGImage
        }
        // Un-flip Metal top-down row 0 back into upright Core Image bottom-up layout.
        var ciOut = rawCI
            .transformed(by: CGAffineTransform(scaleX: 1, y: -1))
            .transformed(by: CGAffineTransform(translationX: 0, y: CGFloat(texH)))

        let outW: Int
        let outH: Int
        if let target = targetDimensions, (target.width < texW || target.height < texH),
           target.width > 0, target.height > 0 {
            outW = target.width
            outH = target.height
            let sx = Double(outW) / Double(texW)
            let sy = Double(outH) / Double(texH)
            // Resample an edge-clamped (infinite) image and crop afterwards: on the finite image the filter
            // taps beyond the border read transparent black, which darkens the outer 1-2 px of the export.
            let clamped = ciOut.clampedToExtent()
            let targetRect = CGRect(x: 0, y: 0, width: outW, height: outH)
            if let lanczos = CIFilter(name: "CILanczosScaleTransform") {
                lanczos.setValue(clamped, forKey: kCIInputImageKey)
                lanczos.setValue(sy, forKey: kCIInputScaleKey)
                lanczos.setValue(sx / sy, forKey: kCIInputAspectRatioKey)
                ciOut = (lanczos.outputImage ?? clamped.transformed(by: CGAffineTransform(scaleX: sx, y: sy)))
                    .cropped(to: targetRect)
            } else {
                ciOut = clamped.transformed(by: CGAffineTransform(scaleX: sx, y: sy)).cropped(to: targetRect)
            }
        } else {
            outW = texW
            outH = texH
        }

        let properties = buildDestinationProperties(width: outW, height: outH, options: options)
        let ctx = exportContext(for: device, colorSpace: dstCS)

        if !options.format.is16Bit {
            let ciWithProps = ciOut.settingProperties(properties)
            let clampedQuality = min(max(options.quality, 0.0), 1.0)
            let repOptions: [CIImageRepresentationOption: Any] = [
                kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: clampedQuality,
                kCGImageDestinationEmbedThumbnail as CIImageRepresentationOption: false,
            ]
            switch options.format {
            case .heic:
                if let encoded = ctx.heifRepresentation(
                    of: ciWithProps,
                    format: .RGBA8,
                    colorSpace: dstCS,
                    options: repOptions
                ) {
                    return encoded
                }
            case .jpeg:
                if let encoded = ctx.jpegRepresentation(
                    of: ciWithProps,
                    colorSpace: dstCS,
                    options: repOptions
                ) {
                    return encoded
                }
            case .tiff16, .png16:
                break
            }
        }

        let rect = CGRect(x: 0, y: 0, width: outW, height: outH)
        let format: CIFormat = options.format.is16Bit ? .RGBA16 : .RGBA8
        guard let cgImage = ctx.createCGImage(ciOut, from: rect, format: format, colorSpace: dstCS) else {
            throw ImageExporterError.failedToCreateCGImage
        }
        return try encodeCGImage(cgImage, properties: properties, format: options.format)
    }

    private static func encodeCGImage(
        _ cgImage: CGImage,
        properties: [String: Any],
        format: ExportFormat
    ) throws -> Data {
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(
            data,
            format.utType.identifier as CFString,
            1,
            nil
        ) else {
            throw ImageExporterError.failedToCreateDestination(format.rawValue)
        }
        CGImageDestinationAddImage(destination, cgImage, properties as CFDictionary)
        guard CGImageDestinationFinalize(destination) else {
            throw ImageExporterError.failedToFinalizeImage(format.rawValue)
        }
        return data as Data
    }

    public static func exportData(
        buffer: ImageBuffer,
        options: ExportOptions
    ) throws -> Data {
        guard !buffer.isEmpty, buffer.channels >= 3 else {
            throw ImageExporterError.emptyImage
        }
        guard let cgColorSpace = options.colorSpace.cgColorSpace else {
            throw ImageExporterError.unsupportedColorSpace
        }

        let cgImage = try makeCGImage(
            buffer: buffer,
            colorSpace: cgColorSpace,
            isDisplayEncoded: options.isDisplayEncoded,
            is16Bit: options.format.is16Bit
        )
        let properties = buildDestinationProperties(
            width: buffer.width,
            height: buffer.height,
            options: options
        )
        return try encodeCGImage(cgImage, properties: properties, format: options.format)
    }

    public static func exportFile(
        buffer: ImageBuffer,
        to url: URL,
        options: ExportOptions
    ) throws {
        let data = try exportData(buffer: buffer, options: options)
        try data.write(to: url, options: .atomic)
    }

    #if canImport(Photos)
    static func checkPermission(_ status: PHAuthorizationStatus) throws {
        guard status == .authorized || status == .limited else {
            throw ImageExporterError.photoLibraryPermissionDenied
        }
    }
    #endif

    public static func requestAddPermission() async throws {
        #if canImport(Photos)
        let status = PHPhotoLibrary.authorizationStatus(for: .addOnly)
        let resolvedStatus: PHAuthorizationStatus
        if status == .notDetermined {
            resolvedStatus = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
        } else {
            resolvedStatus = status
        }

        try checkPermission(resolvedStatus)
        #else
        throw ImageExporterError.photoLibraryUnavailable
        #endif
    }

    public static func saveToPhotoLibrary(
        data: Data,
        format: ExportFormat
    ) async throws {
        #if canImport(Photos)
        try await requestAddPermission()

        // `PHPhotosError.operationInterrupted` (3301) is transient (e.g. the Photos service was interrupted
        // under memory pressure right after a heavy export): retry a few times before giving up.
        let retryDelaysNs: [UInt64] = [500_000_000, 1_500_000_000, 3_000_000_000]
        var attempt = 0
        while true {
            do {
                try await PHPhotoLibrary.shared().performChanges {
                    let creationRequest = PHAssetCreationRequest.forAsset()
                    let resourceOptions = PHAssetResourceCreationOptions()
                    resourceOptions.uniformTypeIdentifier = format.utType.identifier
                    creationRequest.addResource(with: .photo, data: data, options: resourceOptions)
                }
                return
            } catch {
                let ns = error as NSError
                let interrupted = ns.domain == PHPhotosErrorDomain
                    && ns.code == PHPhotosError.Code.operationInterrupted.rawValue
                guard interrupted, attempt < retryDelaysNs.count else { throw error }
                try await Task.sleep(nanoseconds: retryDelaysNs[attempt])
                attempt += 1
            }
        }
        #else
        throw ImageExporterError.photoLibraryUnavailable
        #endif
    }

    // MARK: - CGImage Construction

    @inline(__always)
    private static func clampUnit(_ value: Float) -> Float {
        guard value.isFinite else { return 0.0 }
        return min(max(value, 0.0), 1.0)
    }

    @inline(__always)
    private static func encodeSRGBUnit(_ linear: Float) -> Float {
        guard linear.isFinite else { return 0.0 }
        if linear <= 0.0 { return 0.0 }
        if linear >= 1.0 { return 1.0 }
        if linear <= 0.0031308 {
            return 12.92 * linear
        }
        return 1.055 * powf(linear, 1.0 / 2.4) - 0.055
    }

    private static func makeCGImage(
        buffer: ImageBuffer,
        colorSpace: CGColorSpace,
        isDisplayEncoded: Bool,
        is16Bit: Bool
    ) throws -> CGImage {
        let width = buffer.width
        let height = buffer.height
        let channels = buffer.channels

        if is16Bit {
            let bytesPerRow = width * 3 * MemoryLayout<UInt16>.stride
            guard let rawData = NSMutableData(length: height * bytesPerRow) else {
                throw ImageExporterError.failedToCreateCGImage
            }
            nonisolated(unsafe) let dstBase = rawData.mutableBytes.assumingMemoryBound(to: UInt16.self)

            buffer.data.withUnsafeBufferPointer { srcBuf in
                guard let rawSrc = srcBuf.baseAddress else { return }
                nonisolated(unsafe) let srcBase = rawSrc
                DispatchQueue.concurrentPerform(iterations: height) { y in
                    let sRow = srcBase + y * width * channels
                    let dRow = dstBase + y * width * 3
                    if isDisplayEncoded {
                        for x in 0..<width {
                            let s = x * channels
                            let d = x * 3
                            dRow[d]     = UInt16((clampUnit(sRow[s])     * 65535.0).rounded())
                            dRow[d + 1] = UInt16((clampUnit(sRow[s + 1]) * 65535.0).rounded())
                            dRow[d + 2] = UInt16((clampUnit(sRow[s + 2]) * 65535.0).rounded())
                        }
                    } else {
                        for x in 0..<width {
                            let s = x * channels
                            let d = x * 3
                            dRow[d]     = UInt16((encodeSRGBUnit(sRow[s])     * 65535.0).rounded())
                            dRow[d + 1] = UInt16((encodeSRGBUnit(sRow[s + 1]) * 65535.0).rounded())
                            dRow[d + 2] = UInt16((encodeSRGBUnit(sRow[s + 2]) * 65535.0).rounded())
                        }
                    }
                }
            }

            guard let provider = CGDataProvider(data: rawData as CFData) else {
                throw ImageExporterError.failedToCreateCGImage
            }
            let host16Order: UInt32 = (CFByteOrderGetCurrent() == Int(CFByteOrderLittleEndian.rawValue))
                ? CGImageByteOrderInfo.order16Little.rawValue
                : CGImageByteOrderInfo.order16Big.rawValue
            let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue | host16Order)
            guard let cgImage = CGImage(
                width: width,
                height: height,
                bitsPerComponent: 16,
                bitsPerPixel: 48,
                bytesPerRow: bytesPerRow,
                space: colorSpace,
                bitmapInfo: bitmapInfo,
                provider: provider,
                decode: nil,
                shouldInterpolate: false,
                intent: .defaultIntent
            ) else {
                throw ImageExporterError.failedToCreateCGImage
            }
            return cgImage
        } else {
            let bytesPerRow = width * 4
            guard let rawData = NSMutableData(length: height * bytesPerRow) else {
                throw ImageExporterError.failedToCreateCGImage
            }
            nonisolated(unsafe) let dstBase = rawData.mutableBytes.assumingMemoryBound(to: UInt8.self)

            buffer.data.withUnsafeBufferPointer { srcBuf in
                guard let rawSrc = srcBuf.baseAddress else { return }
                nonisolated(unsafe) let srcBase = rawSrc
                DispatchQueue.concurrentPerform(iterations: height) { y in
                    let sRow = srcBase + y * width * channels
                    let dRow = dstBase + y * width * 4
                    if isDisplayEncoded {
                        for x in 0..<width {
                            let s = x * channels
                            let d = x * 4
                            dRow[d]     = UInt8((clampUnit(sRow[s])     * 255.0).rounded())
                            dRow[d + 1] = UInt8((clampUnit(sRow[s + 1]) * 255.0).rounded())
                            dRow[d + 2] = UInt8((clampUnit(sRow[s + 2]) * 255.0).rounded())
                            dRow[d + 3] = 255
                        }
                    } else {
                        for x in 0..<width {
                            let s = x * channels
                            let d = x * 4
                            dRow[d]     = UInt8((encodeSRGBUnit(sRow[s])     * 255.0).rounded())
                            dRow[d + 1] = UInt8((encodeSRGBUnit(sRow[s + 1]) * 255.0).rounded())
                            dRow[d + 2] = UInt8((encodeSRGBUnit(sRow[s + 2]) * 255.0).rounded())
                            dRow[d + 3] = 255
                        }
                    }
                }
            }

            guard let provider = CGDataProvider(data: rawData as CFData) else {
                throw ImageExporterError.failedToCreateCGImage
            }
            let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue)
                .union(.byteOrder32Big)
            guard let cgImage = CGImage(
                width: width,
                height: height,
                bitsPerComponent: 8,
                bitsPerPixel: 32,
                bytesPerRow: bytesPerRow,
                space: colorSpace,
                bitmapInfo: bitmapInfo,
                provider: provider,
                decode: nil,
                shouldInterpolate: false,
                intent: .defaultIntent
            ) else {
                throw ImageExporterError.failedToCreateCGImage
            }
            return cgImage
        }
    }

    // MARK: - Metadata Merging

    private static func buildDestinationProperties(
        width: Int,
        height: Int,
        options: ExportOptions
    ) -> [String: Any] {
        var props: [String: Any] = options.metadata?.rawProperties ?? [:]

        // Strip properties tied to the original RAW/container encoding.
        props.removeValue(forKey: kCGImagePropertyDNGDictionary as String)
        props.removeValue(forKey: kCGImagePropertyDepth as String)
        props.removeValue(forKey: kCGImagePropertyProfileName as String)
        props.removeValue(forKey: kCGImagePropertyColorModel as String)
        props.removeValue(forKey: kCGImagePropertyHasAlpha as String)

        // Pixels are already upright.
        props[kCGImagePropertyOrientation as String] = 1
        props[kCGImagePropertyPixelWidth as String] = width
        props[kCGImagePropertyPixelHeight as String] = height

        let nowString = exifTimestampString(from: Date())

        var tiff = (props[kCGImagePropertyTIFFDictionary as String] as? [String: Any]) ?? [:]
        // Drop tags describing how the source was encoded (e.g. DNG Compression=7,
        // PhotometricInterpretation=34892 LinearRaw, tiling); ImageIO writes container-correct values.
        for key in [
            kCGImagePropertyTIFFCompression,
            kCGImagePropertyTIFFPhotometricInterpretation,
            kCGImagePropertyTIFFTileWidth,
            kCGImagePropertyTIFFTileLength,
        ] {
            tiff.removeValue(forKey: key as String)
        }
        tiff[kCGImagePropertyTIFFOrientation as String] = 1
        tiff[kCGImagePropertyTIFFSoftware as String] = softwareIdentifier
        tiff[kCGImagePropertyTIFFDateTime as String] = nowString
        if options.format == .tiff16 {
            // LZW/ZIP lossless compression for 16-bit TIFF.
            tiff[kCGImagePropertyTIFFCompression as String] = 8 // Adobe Deflate (ZIP)
        }
        props[kCGImagePropertyTIFFDictionary as String] = tiff

        var exif = (props[kCGImagePropertyExifDictionary as String] as? [String: Any]) ?? [:]
        exif[kCGImagePropertyExifPixelXDimension as String] = width
        exif[kCGImagePropertyExifPixelYDimension as String] = height
        exif[kCGImagePropertyExifColorSpace as String] = (options.colorSpace == .sRGB) ? 1 : 65535
        props[kCGImagePropertyExifDictionary as String] = exif

        if !options.format.is16Bit {
            let clampedQuality = min(max(options.quality, 0.0), 1.0)
            props[kCGImageDestinationLossyCompressionQuality as String] = clampedQuality
        }

        if options.colorSpace.cgColorSpace != nil {
            props[kCGImageDestinationEmbedThumbnail as String] = false
        }

        return props
    }

    private static func exifTimestampString(from date: Date) -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyy:MM:dd HH:mm:ss"
        return formatter.string(from: date)
    }
}

public struct PendingPhotoSave: Sendable {
    private struct Item: Sendable {
        let url: URL
        let format: ExportFormat
        let fallback: Data?

        init(_ data: Data, _ format: ExportFormat, _ url: URL) {
            self.url = url
            self.format = format
            do {
                try data.write(to: url, options: .atomic)
                fallback = nil
            } catch {
                fallback = data
            }
        }
    }

    private var items: [Item]
    public private(set) var photoSaved = false
    public var shareItems: [Any] { items.map { item -> Any in
        if let data = item.fallback { return data }
        return item.url
    } }

    public init(data: Data, format: ExportFormat, depth: Data?, url: URL) {
        items = [Item(data, format, url)]
        if let depth {
            items.append(Item(depth, .png16, url.deletingPathExtension().appendingPathExtension("depth.png")))
        }
    }

    public func discard() {
        for item in items where item.fallback == nil { try? FileManager.default.removeItem(at: item.url) }
    }

    public mutating func save(using write: @Sendable (Data, ExportFormat) async throws -> Void) async throws {
        while let item = items.first {
            let data = try item.fallback ?? Data(contentsOf: item.url, options: .mappedIfSafe)
            try await write(data, item.format)
            photoSaved = true
            if item.fallback == nil { try? FileManager.default.removeItem(at: item.url) }
            items.removeFirst()
        }
    }
}

import Accelerate
import CoreGraphics
import CoreImage
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers

public enum ProRAWDecoderError: Error, LocalizedError {
    case unreadableSource
    case failedToCreateRAWFilter
    case failedToDecodeImage
    case missingColorSpace
    case emptyImageExtent

    public var errorDescription: String? {
        switch self {
        case .unreadableSource:
            return "Could not create image source from input URL or data."
        case .failedToCreateRAWFilter:
            return "Could not initialize CIRAWFilter for RAW image."
        case .failedToDecodeImage:
            return "Could not decode image pixels."
        case .missingColorSpace:
            return "Extended linear ITU-R BT.2020 CGColorSpace is unavailable."
        case .emptyImageExtent:
            return "Decoded CIImage has an empty extent."
        }
    }
}

/// Decodes Apple ProRAW DNGs, standard Bayer RAWs, and standard images (HEIC/JPEG/PNG/16-bit/32-bit TIFF)
/// into scene-referred linear Float32 `ImageBuffer`s or GPU `.rgba16Float` `MTLTexture`s while preserving EXIF/TIFF/GPS metadata.
public enum ProRAWDecoder {
    private static let linearRec2020ColorSpace: CGColorSpace? = CGColorSpace(name: CGColorSpace.extendedLinearITUR_2020)
    private static let linearDisplayP3ColorSpace: CGColorSpace? = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3)
    private static let ctxLock = NSLock()
    private static var linearP3Contexts: [ObjectIdentifier: CIContext] = [:]

    private static func linearP3Context(for device: MTLDevice) throws -> CIContext {
        guard let cs = linearDisplayP3ColorSpace else {
            throw ProRAWDecoderError.missingColorSpace
        }
        let key = ObjectIdentifier(device)
        ctxLock.lock()
        defer { ctxLock.unlock() }
        if let existing = linearP3Contexts[key] { return existing }
        let ctx = CIContext(
            mtlDevice: device,
            options: [
                .workingColorSpace: cs,
                .outputColorSpace: cs,
                .workingFormat: CIFormat.RGBAh,
                .cacheIntermediates: false,
            ]
        )
        linearP3Contexts[key] = ctx
        return ctx
    }

    /// Thread-safe shared CIContext backed by Metal when available, reused across decodes to avoid
    /// repeatedly allocating GPU/CoreImage pipeline caches.
    private static let linearRec2020BitmapContext = makeBitmapContext(colorSpace: linearRec2020ColorSpace)
    private static let linearP3BitmapContext = makeBitmapContext(colorSpace: linearDisplayP3ColorSpace)

    private static func makeBitmapContext(colorSpace: CGColorSpace?) -> CIContext? {
        guard let cs = colorSpace else { return nil }
        let options: [CIContextOption: Any] = [
            .workingColorSpace: cs,
            .outputColorSpace: cs,
            .workingFormat: CIFormat.RGBAf,
            .cacheIntermediates: false,
        ]
        if let device = MTLCreateSystemDefaultDevice() {
            return CIContext(mtlDevice: device, options: options)
        }
        return CIContext(options: options)
    }

    /// Target size of the RGBA Float32 scratch strip used by `renderToLinearRec2020Buffer` (~32 MB).
    static let renderStripTargetBytes = 32 * 1024 * 1024

    // MARK: - Inspection

    public static func inspect(url: URL) throws -> ImageInspectionResult {
        let sourceOptions: [CFString: Any] = [kCGImageSourceShouldCache: false]
        guard let source = CGImageSourceCreateWithURL(url as CFURL, sourceOptions as CFDictionary) else {
            throw ProRAWDecoderError.unreadableSource
        }
        let metadata = extractMetadata(from: source)
        let sourceUTType = cgSourceUTType(source, fallbackURL: url)

        if isRAWSource(utType: sourceUTType, metadata: metadata),
           let filter = CIRAWFilter(imageURL: url) {
            selectPreferredDecoderVersion(on: filter, preferLatestDecoder: false)
            let kind = classifyRAWKind(filter: filter, metadata: metadata)
            let (natW, natH) = rawNativeDimensions(filter: filter, metadata: metadata)
            return ImageInspectionResult(
                kind: kind,
                metadata: metadata,
                asShotTemperature: Double(filter.neutralTemperature),
                asShotTint: Double(filter.neutralTint),
                nativeWidth: natW,
                nativeHeight: natH,
                isLocalToneMapSupported: filter.isLocalToneMapSupported,
                decoderVersion: filter.decoderVersion.rawValue,
                supportedDecoderVersions: filter.supportedDecoderVersions.map(\.rawValue)
            )
        }

        let (natW, natH) = orientedDimensions(
            width: metadata.pixelWidth ?? 0,
            height: metadata.pixelHeight ?? 0,
            orientation: metadata.orientation
        )
        return ImageInspectionResult(
            kind: .standard,
            metadata: metadata,
            asShotTemperature: nil,
            asShotTint: nil,
            nativeWidth: natW,
            nativeHeight: natH,
            isLocalToneMapSupported: false
        )
    }

    public static func inspect(data: Data, utType: UTType? = nil) throws -> ImageInspectionResult {
        var sourceOptions: [CFString: Any] = [kCGImageSourceShouldCache: false]
        if let utType {
            sourceOptions[kCGImageSourceTypeIdentifierHint] = utType.identifier
        }
        guard let source = CGImageSourceCreateWithData(data as CFData, sourceOptions as CFDictionary) else {
            throw ProRAWDecoderError.unreadableSource
        }
        let metadata = extractMetadata(from: source)
        let sourceUTType = cgSourceUTType(source, explicitUTType: utType)

        if isRAWSource(utType: sourceUTType, metadata: metadata),
           let filter = CIRAWFilter(imageData: data, identifierHint: sourceUTType?.identifier) {
            selectPreferredDecoderVersion(on: filter, preferLatestDecoder: false)
            let kind = classifyRAWKind(filter: filter, metadata: metadata)
            let (natW, natH) = rawNativeDimensions(filter: filter, metadata: metadata)
            return ImageInspectionResult(
                kind: kind,
                metadata: metadata,
                asShotTemperature: Double(filter.neutralTemperature),
                asShotTint: Double(filter.neutralTint),
                nativeWidth: natW,
                nativeHeight: natH,
                isLocalToneMapSupported: filter.isLocalToneMapSupported,
                decoderVersion: filter.decoderVersion.rawValue,
                supportedDecoderVersions: filter.supportedDecoderVersions.map(\.rawValue)
            )
        }

        let (natW, natH) = orientedDimensions(
            width: metadata.pixelWidth ?? 0,
            height: metadata.pixelHeight ?? 0,
            orientation: metadata.orientation
        )
        return ImageInspectionResult(
            kind: .standard,
            metadata: metadata,
            asShotTemperature: nil,
            asShotTint: nil,
            nativeWidth: natW,
            nativeHeight: natH,
            isLocalToneMapSupported: false
        )
    }

    // MARK: - On-Demand RAW Resources & Decoder Version Formatting

    /// Formats a `CIRAWDecoderVersion` raw value (e.g. `"9.dng"`, `"9"`, `"8.dng"`) for UI display.
    public static func displayName(forDecoderVersion rawValue: String) -> String {
        let trimmed = rawValue.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed.lowercased() != "none" else {
            return "None"
        }
        if trimmed.lowercased().hasSuffix(".dng") {
            let base = String(trimmed.dropLast(4))
            return base.isEmpty ? "RAW (DNG)" : "RAW \(base) (DNG)"
        }
        return "RAW \(trimmed)"
    }

    /// Returns true if a decoder raw value string belongs to the generic `.dng` decoder family
    /// (as opposed to an Apple camera-native profile such as `"7"`, `"8"`, or `"9"`).
    public static func isDNGDecoderVersion(_ rawValue: String) -> Bool {
        rawValue.trimmingCharacters(in: .whitespacesAndNewlines).lowercased().hasSuffix(".dng")
    }

    /// Returns true if a decoder raw value string represents RAW 9 (`"9"` or `"9.dng"`).
    public static func isRAW9Version(_ rawValue: String) -> Bool {
        let raw = rawValue.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return raw == "9" || raw == "9.dng"
    }

    /// Returns the RAW 9 decoder version in `supportedVersions` that matches the decoder family
    /// (camera-native vs generic `.dng`) of `currentVersion`, or `nil` if none exists.
    /// Never crosses from a camera-native decoder (e.g. `"7"` on a Pentax DNG) to generic `"9.dng"`,
    /// which discards the camera-native color calibration and causes severe color shifts.
    public static func matchingRAW9Version(
        for currentVersion: String?,
        in supportedVersions: [String]
    ) -> String? {
        let raw9Versions = supportedVersions.filter { isRAW9Version($0) }
        guard !raw9Versions.isEmpty else { return nil }
        guard let current = currentVersion?.trimmingCharacters(in: .whitespacesAndNewlines),
              !current.isEmpty else {
            return raw9Versions.first
        }
        let prefersDNG = isDNGDecoderVersion(current)
        return raw9Versions.first { isDNGDecoderVersion($0) == prefersDNG }
    }

    /// Returns true if `version` is RAW 9 (`.version9` or `.version9DNG`).
    private static func isRAW9Version(_ version: CIRAWDecoderVersion) -> Bool {
        isRAW9Version(version.rawValue)
    }

    /// Selects RAW 8 (`.version8DNG` or `.version8`) in the same decoder family as `filter.decoderVersion`.
    /// Never crosses between camera-native profiles and generic `.dng` decoders.
    private static func selectRAW8VersionIfAvailable(on filter: CIRAWFilter) {
        let supported = filter.supportedDecoderVersions
        let prefersDNG = isDNGDecoderVersion(filter.decoderVersion.rawValue)
        if prefersDNG {
            if supported.contains(.version8DNG) {
                filter.decoderVersion = .version8DNG
            }
        } else {
            if supported.contains(.version8) {
                filter.decoderVersion = .version8
            }
        }
    }

    /// Applies an explicit `requestedDecoderVersion` if supported, or selects RAW 9
    /// (`.version9` or `.version9DNG`) in the same decoder family on iOS 27+ / macOS 27+
    /// when `preferLatestDecoder` is true.
    /// Never crosses from a camera-native profile (e.g. `"7"`) to generic `".dng"` (e.g. `"9.dng"`),
    /// because generic `.dng` decoders discard Apple's camera-specific color calibration.
    private static func selectPreferredDecoderVersion(
        on filter: CIRAWFilter,
        requestedVersion: String? = nil,
        preferLatestDecoder: Bool = true
    ) {
        let supported = filter.supportedDecoderVersions
        if let requested = requestedVersion?.trimmingCharacters(in: .whitespacesAndNewlines),
           !requested.isEmpty {
            let target = CIRAWDecoderVersion(rawValue: requested)
            if supported.contains(target) {
                if !preferLatestDecoder && isRAW9Version(target) {
                    if isRAW9Version(filter.decoderVersion) {
                        selectRAW8VersionIfAvailable(on: filter)
                    }
                    return
                }
                filter.decoderVersion = target
                return
            }
        }

        guard preferLatestDecoder else {
            if isRAW9Version(filter.decoderVersion) {
                selectRAW8VersionIfAvailable(on: filter)
            }
            return
        }
        if #available(iOS 27.0, macOS 27.0, *) {
            let prefersDNG = isDNGDecoderVersion(filter.decoderVersion.rawValue)
            if prefersDNG {
                if supported.contains(.version9DNG) {
                    filter.decoderVersion = .version9DNG
                }
            } else {
                if supported.contains(.version9) {
                    filter.decoderVersion = .version9
                }
            }
        }
    }

    /// Downloads any on-demand RAW demosaic / denoise resources required by `CIRAWFilter`
    /// on iOS 27+ / macOS 27+ (e.g. RAW 9 Core ML models). No-op for non-RAW images, RAW 8, or older OS versions.
    public static func downloadResourcesIfNeeded(
        url: URL,
        requestedDecoderVersion: String? = nil,
        preferLatestDecoder: Bool = true,
        timeout: TimeInterval = 45.0
    ) async throws {
        guard #available(iOS 27.0, macOS 27.0, *) else { return }
        let sourceOptions: [CFString: Any] = [kCGImageSourceShouldCache: false]
        guard let source = CGImageSourceCreateWithURL(url as CFURL, sourceOptions as CFDictionary) else {
            return
        }
        let metadata = extractMetadata(from: source)
        let sourceUTType = cgSourceUTType(source, fallbackURL: url)
        guard isRAWSource(utType: sourceUTType, metadata: metadata),
              let filter = CIRAWFilter(imageURL: url) else {
            return
        }
        selectPreferredDecoderVersion(
            on: filter,
            requestedVersion: requestedDecoderVersion,
            preferLatestDecoder: preferLatestDecoder
        )
        guard isRAW9Version(filter.decoderVersion) else { return }
        try await downloadResourcesIfNeeded(for: filter, timeout: timeout)
    }

    /// Downloads any on-demand RAW demosaic / denoise resources required by `CIRAWFilter`
    /// on iOS 27+ / macOS 27+ (e.g. RAW 9 Core ML models). No-op for non-RAW images, RAW 8, or older OS versions.
    public static func downloadResourcesIfNeeded(
        data: Data,
        utType: UTType? = nil,
        requestedDecoderVersion: String? = nil,
        preferLatestDecoder: Bool = true,
        timeout: TimeInterval = 45.0
    ) async throws {
        guard #available(iOS 27.0, macOS 27.0, *) else { return }
        var sourceOptions: [CFString: Any] = [kCGImageSourceShouldCache: false]
        if let utType {
            sourceOptions[kCGImageSourceTypeIdentifierHint] = utType.identifier
        }
        guard let source = CGImageSourceCreateWithData(data as CFData, sourceOptions as CFDictionary) else {
            return
        }
        let metadata = extractMetadata(from: source)
        let sourceUTType = cgSourceUTType(source, explicitUTType: utType)
        guard isRAWSource(utType: sourceUTType, metadata: metadata),
              let filter = CIRAWFilter(imageData: data, identifierHint: sourceUTType?.identifier) else {
            return
        }
        selectPreferredDecoderVersion(
            on: filter,
            requestedVersion: requestedDecoderVersion,
            preferLatestDecoder: preferLatestDecoder
        )
        guard isRAW9Version(filter.decoderVersion) else { return }
        try await downloadResourcesIfNeeded(for: filter, timeout: timeout)
    }

    private final class DownloadResourceState: @unchecked Sendable {
        let lock = NSLock()
        var progress: Progress?
        var isCancelled = false
        var hasResumed = false
    }

    @available(iOS 27.0, macOS 27.0, *)
    private static func downloadResourcesIfNeeded(
        for filter: CIRAWFilter,
        timeout: TimeInterval
    ) async throws {
        try Task.checkCancellation()
        let state = DownloadResourceState()
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
                let progress = filter.downloadResources(timeout: timeout) { error in
                    // Keep `filter` strongly retained until completion fires.
                    _ = filter
                    state.lock.lock()
                    let shouldResume = !state.hasResumed
                    state.hasResumed = true
                    let wasCancelled = state.isCancelled
                    state.lock.unlock()
                    guard shouldResume else { return }

                    if wasCancelled {
                        continuation.resume(throwing: CancellationError())
                    } else if let error {
                        continuation.resume(throwing: error)
                    } else {
                        continuation.resume(returning: ())
                    }
                }
                state.lock.lock()
                state.progress = progress
                let alreadyCancelled = state.isCancelled
                state.lock.unlock()
                if alreadyCancelled {
                    progress.cancel()
                }
            }
        } onCancel: {
            state.lock.lock()
            state.isCancelled = true
            let progress = state.progress
            state.lock.unlock()
            progress?.cancel()
        }
    }

    // MARK: - Decode

    public enum Source: Sendable {
        case fileURL(URL)
        case data(Data, UTType?)
    }

    public static func supportsAppleBypass(source: Source) throws -> Bool {
        switch source {
        case .fileURL(let url):
            let info = try inspect(url: url)
            return info.isLocalToneMapSupported || (info.kind != .standard &&
                (try? Data(contentsOf: url, options: .mappedIfSafe)).map(DNGProfileExtractor.hasEmbeddedToneCurve) == true)
        case .data(let data, let type):
            let info = try inspect(data: data, utType: type)
            return info.isLocalToneMapSupported ||
                (info.kind != .standard && DNGProfileExtractor.hasEmbeddedToneCurve(data: data))
        }
    }

    /// Upright 8-bit sRGB input for depth inference, using only the original photo.
    public static func makeDepthSDRCGImage(fromSource input: Source, maxLongEdge: Int) throws -> CGImage {
        try autoreleasepool {
            let options = [kCGImageSourceShouldCache: false] as CFDictionary
            let source: CGImageSource?
            switch input {
            case .fileURL(let url): source = CGImageSourceCreateWithURL(url as CFURL, options)
            case .data(let data, _): source = CGImageSourceCreateWithData(data as CFData, options)
            }
            guard let source, maxLongEdge > 0,
                  let srgb = CGColorSpace(name: CGColorSpace.sRGB),
                  let context = linearP3BitmapContext else {
                throw ProRAWDecoderError.unreadableSource
            }
            let metadata = extractMetadata(from: source)
            let type: UTType?
            switch input {
            case .fileURL(let url): type = cgSourceUTType(source, fallbackURL: url)
            case .data(_, let hint): type = cgSourceUTType(source, explicitUTType: hint)
            }
            let image: CIImage
            if isRAWSource(utType: type, metadata: metadata) {
                let filter: CIRAWFilter?
                let profile: DNGSDRProfile?
                switch input {
                case .fileURL(let url):
                    filter = CIRAWFilter(imageURL: url)
                    profile = DNGProfileExtractor.extract(url: url)
                case .data(let data, _):
                    filter = CIRAWFilter(imageData: data, identifierHint: type?.identifier)
                    profile = DNGProfileExtractor.extract(data: data)
                }
                guard let filter else { throw ProRAWDecoderError.failedToDecodeImage }
                let option2A = profile.flatMap { profile in
                    profile.hasUsableGainTable
                        ? DNGProfileApplier(profile: profile, bypassFilm: true, localToneMapAmount: 1) : nil
                }
                let params = option2A != nil ? ProRAWDecodeParams() : ProRAWDecodeParams(
                    localToneMapAmount: 1, boostAmount: 1, boostShadowAmount: 0.9, isGamutMappingEnabled: true
                )
                let prepared = try prepareRAWFilterCIImage(
                    filter, metadata: metadata, params: params, maxLongEdge: maxLongEdge,
                    preferLatestDecoder: false, purpose: .depth
                )
                if let option2A {
                    image = try depthProfileImage(prepared.image, applier: option2A)
                } else {
                    image = prepared.image
                }
            } else if max(metadata.pixelWidth ?? 0, metadata.pixelHeight ?? 0) > maxLongEdge,
                      let thumbnail = CGImageSourceCreateThumbnailAtIndex(source, 0, [
                          kCGImageSourceCreateThumbnailFromImageAlways: true,
                          kCGImageSourceCreateThumbnailWithTransform: true,
                          kCGImageSourceThumbnailMaxPixelSize: maxLongEdge
                      ] as CFDictionary) {
                image = CIImage(cgImage: thumbnail)
            } else {
                image = try prepareStandardCIImage(source: source, metadata: metadata, maxLongEdge: maxLongEdge).image
            }
            guard let result = context.createCGImage(image, from: image.extent.integral, format: .RGBA8, colorSpace: srgb) else {
                throw ProRAWDecoderError.failedToDecodeImage
            }
            return result
        }
    }

    private static let depthProfileEngine = try? MetalEngine()

    private static func depthProfileImage(_ image: CIImage, applier: DNGProfileApplier) throws -> CIImage {
        guard let p3 = linearDisplayP3ColorSpace else { throw ProRAWDecoderError.missingColorSpace }
        if let engine = depthProfileEngine {
            let linear = try renderToLinearDisplayP3Texture(image, device: engine.device)
            let profiled = try applier.apply(to: linear, engine: engine)
            guard let ciImage = CIImage(mtlTexture: profiled, options: [.colorSpace: p3]) else {
                throw ProRAWDecoderError.failedToDecodeImage
            }
            // The profile kernel uses top-down Metal rows. Core Image uses bottom-up coordinates.
            return ciImage.transformed(by: CGAffineTransform(scaleX: 1, y: -1))
                .transformed(by: CGAffineTransform(translationX: 0, y: CGFloat(profiled.height)))
        }
        let rgb = try applier.apply(to: renderToLinearRec2020Buffer(image, colorSpace: p3))
        let count = rgb.width * rgb.height
        var rgba = [SIMD4<Float>](repeating: .zero, count: count)
        for i in 0..<count {
            rgba[i] = SIMD4(rgb.data[i * 3], rgb.data[i * 3 + 1], rgb.data[i * 3 + 2], 1)
        }
        let rowBytes = rgb.width * MemoryLayout<SIMD4<Float>>.stride
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue)
            .union(.floatComponents).union(.byteOrder32Little)
        guard let provider = CGDataProvider(data: rgba.withUnsafeBytes { Data($0) } as CFData),
              let cgImage = CGImage(width: rgb.width, height: rgb.height, bitsPerComponent: 32,
                                    bitsPerPixel: 128, bytesPerRow: rowBytes, space: p3,
                                    bitmapInfo: bitmapInfo, provider: provider, decode: nil,
                                    shouldInterpolate: false, intent: .defaultIntent) else {
            throw ProRAWDecoderError.failedToDecodeImage
        }
        return CIImage(cgImage: cgImage)
    }


    public static func decode(
        url: URL,
        params: ProRAWDecodeParams = ProRAWDecodeParams(),
        maxLongEdge: Int? = nil,
        preferLatestDecoder: Bool = true,
        rawInDisplayP3: Bool = false,
        forMetering: Bool = false
    ) throws -> DecodedImageResult {
        let sourceOptions: [CFString: Any] = [kCGImageSourceShouldCache: false]
        guard let source = CGImageSourceCreateWithURL(url as CFURL, sourceOptions as CFDictionary) else {
            throw ProRAWDecoderError.unreadableSource
        }
        let metadata = extractMetadata(from: source)
        let sourceUTType = cgSourceUTType(source, fallbackURL: url)

        if isRAWSource(utType: sourceUTType, metadata: metadata),
           let filter = CIRAWFilter(imageURL: url) {
            return try decodeRAWFilter(
                filter,
                metadata: metadata,
                params: params,
                maxLongEdge: maxLongEdge,
                preferLatestDecoder: preferLatestDecoder,
                rawInDisplayP3: rawInDisplayP3,
                forMetering: forMetering
            )
        }

        return try decodeStandardImage(
            source: source,
            exposureEV: params.exposureEV,
            metadata: metadata,
            maxLongEdge: maxLongEdge
        )
    }

    public static func decode(
        data: Data,
        utType: UTType? = nil,
        params: ProRAWDecodeParams = ProRAWDecodeParams(),
        maxLongEdge: Int? = nil,
        preferLatestDecoder: Bool = true,
        rawInDisplayP3: Bool = false,
        forMetering: Bool = false
    ) throws -> DecodedImageResult {
        var sourceOptions: [CFString: Any] = [kCGImageSourceShouldCache: false]
        if let utType {
            sourceOptions[kCGImageSourceTypeIdentifierHint] = utType.identifier
        }
        guard let source = CGImageSourceCreateWithData(data as CFData, sourceOptions as CFDictionary) else {
            throw ProRAWDecoderError.unreadableSource
        }
        let metadata = extractMetadata(from: source)
        let sourceUTType = cgSourceUTType(source, explicitUTType: utType)

        if isRAWSource(utType: sourceUTType, metadata: metadata),
           let filter = CIRAWFilter(imageData: data, identifierHint: sourceUTType?.identifier) {
            return try decodeRAWFilter(
                filter,
                metadata: metadata,
                params: params,
                maxLongEdge: maxLongEdge,
                preferLatestDecoder: preferLatestDecoder,
                rawInDisplayP3: rawInDisplayP3,
                forMetering: forMetering
            )
        }

        return try decodeStandardImage(
            source: source,
            exposureEV: params.exposureEV,
            metadata: metadata,
            maxLongEdge: maxLongEdge
        )
    }

    /// Zero-copy GPU-direct decode from URL into a Linear Display P3 `.rgba16Float` `MTLTexture` (Metal top-down row order).
    public static func decodeToTexture(
        url: URL,
        params: ProRAWDecodeParams = ProRAWDecodeParams(),
        device: MTLDevice,
        maxLongEdge: Int? = nil,
        preferLatestDecoder: Bool = true
    ) throws -> DecodedTextureResult {
        let sourceOptions: [CFString: Any] = [kCGImageSourceShouldCache: false]
        guard let source = CGImageSourceCreateWithURL(url as CFURL, sourceOptions as CFDictionary) else {
            throw ProRAWDecoderError.unreadableSource
        }
        let metadata = extractMetadata(from: source)
        let sourceUTType = cgSourceUTType(source, fallbackURL: url)
        let rawFilter = isRAWSource(utType: sourceUTType, metadata: metadata) ? CIRAWFilter(imageURL: url) : nil
        return try renderPreparedToTextureResult(
            source: source,
            metadata: metadata,
            rawFilter: rawFilter,
            params: params,
            device: device,
            maxLongEdge: maxLongEdge,
            preferLatestDecoder: preferLatestDecoder
        )
    }

    /// Zero-copy GPU-direct decode from in-memory `Data` into a Linear Display P3 `.rgba16Float` `MTLTexture`.
    public static func decodeToTexture(
        data: Data,
        utType: UTType? = nil,
        params: ProRAWDecodeParams = ProRAWDecodeParams(),
        device: MTLDevice,
        maxLongEdge: Int? = nil,
        preferLatestDecoder: Bool = true
    ) throws -> DecodedTextureResult {
        var sourceOptions: [CFString: Any] = [kCGImageSourceShouldCache: false]
        if let utType {
            sourceOptions[kCGImageSourceTypeIdentifierHint] = utType.identifier
        }
        guard let source = CGImageSourceCreateWithData(data as CFData, sourceOptions as CFDictionary) else {
            throw ProRAWDecoderError.unreadableSource
        }
        let metadata = extractMetadata(from: source)
        let sourceUTType = cgSourceUTType(source, explicitUTType: utType)
        let rawFilter = isRAWSource(utType: sourceUTType, metadata: metadata)
            ? CIRAWFilter(imageData: data, identifierHint: sourceUTType?.identifier)
            : nil
        return try renderPreparedToTextureResult(
            source: source,
            metadata: metadata,
            rawFilter: rawFilter,
            params: params,
            device: device,
            maxLongEdge: maxLongEdge,
            preferLatestDecoder: preferLatestDecoder
        )
    }

    private static func renderPreparedToTextureResult(
        source: CGImageSource,
        metadata: ImageMetadata,
        rawFilter: CIRAWFilter?,
        params: ProRAWDecodeParams,
        device: MTLDevice,
        maxLongEdge: Int?,
        preferLatestDecoder: Bool
    ) throws -> DecodedTextureResult {
        if let filter = rawFilter {
            let prep = try prepareRAWFilterCIImage(
                filter,
                metadata: metadata,
                params: params,
                maxLongEdge: maxLongEdge,
                preferLatestDecoder: preferLatestDecoder
            )
            let tex = try renderToLinearDisplayP3Texture(prep.image, device: device)
            return DecodedTextureResult(
                texture: tex,
                kind: prep.kind,
                inputColorSpace: "Display P3",
                inputCCTFDecoding: false,
                metadata: metadata,
                asShotTemperature: prep.asShotTemp,
                asShotTint: prep.asShotTint,
                nativeWidth: prep.nativeW > 0 ? prep.nativeW : tex.width,
                nativeHeight: prep.nativeH > 0 ? prep.nativeH : tex.height,
                isLocalToneMapSupported: prep.isLocalToneMapSupported,
                decoderVersion: prep.decoderVersion,
                supportedDecoderVersions: prep.supportedVersions
            )
        }
        let prep = try prepareStandardCIImage(source: source, exposureEV: params.exposureEV,
                                              metadata: metadata, maxLongEdge: maxLongEdge)
        let tex = try renderToLinearDisplayP3Texture(prep.image, device: device)
        return DecodedTextureResult(
            texture: tex,
            kind: .standard,
            inputColorSpace: "Display P3",
            inputCCTFDecoding: false,
            metadata: metadata,
            nativeWidth: prep.nativeW,
            nativeHeight: prep.nativeH,
            isLocalToneMapSupported: false
        )
    }

    // MARK: - Private Decoding Paths

    struct PreparedCIImage {
        let image: CIImage
        let kind: DecodedImageKind
        let asShotTemp: Double
        let asShotTint: Double
        let nativeW: Int
        let nativeH: Int
        let isLocalToneMapSupported: Bool
        let decoderVersion: String
        let supportedVersions: [String]
    }

    enum DecodePurpose { case render, metering, depth }

    static func prepareRAWFilterCIImage(
        _ filter: CIRAWFilter,
        metadata: ImageMetadata,
        params: ProRAWDecodeParams,
        maxLongEdge: Int?,
        preferLatestDecoder: Bool = true,
        purpose: DecodePurpose = .render
    ) throws -> PreparedCIImage {
        selectPreferredDecoderVersion(
            on: filter,
            requestedVersion: params.decoderVersion,
            preferLatestDecoder: preferLatestDecoder
        )
        let asShotTemp = Double(filter.neutralTemperature)
        let asShotTint = Double(filter.neutralTint)
        let kind = classifyRAWKind(filter: filter, metadata: metadata)

        if filter.isLocalToneMapSupported {
            filter.localToneMapAmount = Float(params.localToneMapAmount)
        }
        filter.boostAmount = Float(params.boostAmount)
        filter.boostShadowAmount = Float(params.boostShadowAmount)
        // Default 0 rolls off / clips the output at SDR white; keep scene-linear headroom above 1.0.
        filter.extendedDynamicRangeAmount = Float(min(max(params.extendedDynamicRangeAmount, 0.0), 2.0))
        filter.isGamutMappingEnabled = params.isGamutMappingEnabled
        filter.exposure = Float(params.exposureEV)

        if let temp = params.temperature {
            filter.neutralTemperature = Float(temp)
        }
        if let tint = params.tint {
            filter.neutralTint = Float(tint)
        }

        let (resolvedNativeW, resolvedNativeH) = rawNativeDimensions(filter: filter, metadata: metadata)

        // On iOS 27, RAW 9's Neural Engine pipeline crops to the top-left quadrant when
        // `filter.scaleFactor < 1.0` is used for preview downscaling. Keep `scaleFactor = 1.0`
        // for RAW 9 and downscale the full-frame `CIImage` via `CILanczosScaleTransform` instead.
        let nativeLongEdge = max(resolvedNativeW, resolvedNativeH)
        let nativeScaleFactor: Float
        if let maxEdge = maxLongEdge, maxEdge > 0, nativeLongEdge > maxEdge {
            let scale = Float(Double(maxEdge) / Double(nativeLongEdge))
            nativeScaleFactor = max(0.01, min(1.0, scale))
        } else {
            nativeScaleFactor = 1.0
        }
        filter.scaleFactor = !isRAW9Version(filter.decoderVersion) ? nativeScaleFactor : 1.0

        func outputForCurrentDecoder() -> CIImage? {
            // Support may change when falling back to a different decoder version.
            if purpose != .depth {
                if filter.isLuminanceNoiseReductionSupported {
                    filter.luminanceNoiseReductionAmount = Float(params.luminanceNoiseReduction)
                }
                if filter.isColorNoiseReductionSupported {
                    filter.colorNoiseReductionAmount = Float(params.colorNoiseReduction)
                }
            }
            if purpose == .render {
                if filter.isSharpnessSupported { filter.sharpnessAmount = 0 }
                if filter.isDetailSupported { filter.detailAmount = 0 }
            }
            return filter.outputImage
        }

        var resolvedOutputImage = outputForCurrentDecoder()
        if resolvedOutputImage == nil {
            // If the newest decoder version (e.g. RAW 9 without downloaded on-demand models while offline)
            // fails to produce output, step back through supported versions from newest to oldest.
            let currentVersion = filter.decoderVersion
            for candidate in filter.supportedDecoderVersions.reversed() where candidate != currentVersion {
                filter.decoderVersion = candidate
                filter.scaleFactor = !isRAW9Version(candidate) ? nativeScaleFactor : 1.0
                if let candidateImage = outputForCurrentDecoder() {
                    resolvedOutputImage = candidateImage
                    break
                }
            }
        }

        guard var outputImage = resolvedOutputImage else {
            throw ProRAWDecoderError.failedToDecodeImage
        }

        if let maxEdge = maxLongEdge, maxEdge > 0 {
            let outExtent = outputImage.extent.integral
            let outLongEdge = max(Int(outExtent.width), Int(outExtent.height))
            if outLongEdge > maxEdge, outLongEdge > 0 {
                let scale = Double(maxEdge) / Double(outLongEdge)
                outputImage = scaleCIImage(outputImage, scale: scale)
            }
        }

        return PreparedCIImage(
            image: outputImage,
            kind: kind,
            asShotTemp: asShotTemp,
            asShotTint: asShotTint,
            nativeW: resolvedNativeW,
            nativeH: resolvedNativeH,
            isLocalToneMapSupported: filter.isLocalToneMapSupported,
            decoderVersion: filter.decoderVersion.rawValue,
            supportedVersions: filter.supportedDecoderVersions.map(\.rawValue)
        )
    }

    private static func decodeRAWFilter(
        _ filter: CIRAWFilter,
        metadata: ImageMetadata,
        params: ProRAWDecodeParams,
        maxLongEdge: Int?,
        preferLatestDecoder: Bool = true,
        rawInDisplayP3: Bool,
        forMetering: Bool
    ) throws -> DecodedImageResult {
        let prep = try prepareRAWFilterCIImage(
            filter,
            metadata: metadata,
            params: params,
            maxLongEdge: maxLongEdge,
            preferLatestDecoder: preferLatestDecoder,
            purpose: forMetering ? .metering : .render
        )
        let colorSpace = rawInDisplayP3 ? linearDisplayP3ColorSpace : linearRec2020ColorSpace
        let buffer = try renderToLinearRec2020Buffer(prep.image, colorSpace: colorSpace)
        return DecodedImageResult(
            buffer: buffer,
            kind: prep.kind,
            inputColorSpace: rawInDisplayP3 ? "Display P3" : "ITU-R BT.2020",
            inputCCTFDecoding: false,
            metadata: metadata,
            asShotTemperature: prep.asShotTemp,
            asShotTint: prep.asShotTint,
            nativeWidth: prep.nativeW > 0 ? prep.nativeW : buffer.width,
            nativeHeight: prep.nativeH > 0 ? prep.nativeH : buffer.height,
            isLocalToneMapSupported: prep.isLocalToneMapSupported,
            decoderVersion: prep.decoderVersion,
            supportedDecoderVersions: prep.supportedVersions
        )
    }

    /// Downscales to an exact integer size anchored at the origin.
    /// The input is edge-clamped first and the result cropped: resampling the finite image would read
    /// transparent black beyond the border (darkened outer pixels), and its fractional output extent,
    /// rounded outward by `extent.integral` at render time, left a half-covered (semi-transparent) last
    /// row / column.
    static func scaleCIImage(_ image: CIImage, scale: Double) -> CIImage {
        let src = image.extent
        guard src.width.isFinite, src.height.isFinite, src.width > 0, src.height > 0 else { return image }
        let outW = max(1, Int((Double(src.width) * scale).rounded()))
        let outH = max(1, Int((Double(src.height) * scale).rounded()))
        let sx = Double(outW) / Double(src.width)
        let sy = Double(outH) / Double(src.height)
        let clamped = image
            .transformed(by: CGAffineTransform(translationX: -src.minX, y: -src.minY))
            .clampedToExtent()
        let targetRect = CGRect(x: 0, y: 0, width: outW, height: outH)
        if let lanczos = CIFilter(name: "CILanczosScaleTransform") {
            lanczos.setValue(clamped, forKey: kCIInputImageKey)
            lanczos.setValue(sy, forKey: kCIInputScaleKey)
            lanczos.setValue(sx / sy, forKey: kCIInputAspectRatioKey)
            if let scaled = lanczos.outputImage {
                return scaled.cropped(to: targetRect)
            }
        }
        return clamped.transformed(by: CGAffineTransform(scaleX: sx, y: sy)).cropped(to: targetRect)
    }

    private static func prepareStandardCIImage(
        source: CGImageSource,
        exposureEV: Double = 0,
        metadata: ImageMetadata,
        maxLongEdge: Int?
    ) throws -> (image: CIImage, nativeW: Int, nativeH: Int) {
        let decodeOptions: [CFString: Any] = [
            kCGImageSourceShouldAllowFloat: true,
            kCGImageSourceShouldCache: false,
        ]
        guard let cgImage = CGImageSourceCreateImageAtIndex(source, 0, decodeOptions as CFDictionary) else {
            throw ProRAWDecoderError.failedToDecodeImage
        }

        var ciImage = CIImage(cgImage: cgImage)
        let cgOrientation = CGImagePropertyOrientation(rawValue: UInt32(metadata.orientation)) ?? .up
        if cgOrientation != .up {
            ciImage = ciImage.oriented(cgOrientation)
        }

        let nativeW = Int(ciImage.extent.width.rounded())
        let nativeH = Int(ciImage.extent.height.rounded())

        if let maxEdge = maxLongEdge, maxEdge > 0 {
            let longEdge = max(nativeW, nativeH)
            if longEdge > maxEdge, longEdge > 0 {
                let scale = Double(maxEdge) / Double(longEdge)
                ciImage = scaleCIImage(ciImage, scale: scale)
            }
        }
        // Both render targets use a linear working space. Standard images have no CIRAWFilter.
        if exposureEV != 0 {
            ciImage = ciImage.applyingFilter("CIExposureAdjust", parameters: [kCIInputEVKey: exposureEV])
        }
        return (ciImage, nativeW, nativeH)
    }

    private static func decodeStandardImage(
        source: CGImageSource,
        exposureEV: Double,
        metadata: ImageMetadata,
        maxLongEdge: Int?
    ) throws -> DecodedImageResult {
        let prep = try prepareStandardCIImage(source: source, exposureEV: exposureEV,
                                              metadata: metadata, maxLongEdge: maxLongEdge)
        let buffer = try renderToLinearRec2020Buffer(prep.image)
        return DecodedImageResult(
            buffer: buffer,
            kind: .standard,
            inputColorSpace: "ITU-R BT.2020",
            inputCCTFDecoding: false,
            metadata: metadata,
            asShotTemperature: nil,
            asShotTint: nil,
            nativeWidth: prep.nativeW,
            nativeHeight: prep.nativeH,
            isLocalToneMapSupported: false
        )
    }

    static func renderToLinearDisplayP3Texture(
        _ image: CIImage,
        device: MTLDevice
    ) throws -> MTLTexture {
        guard let targetCS = linearDisplayP3ColorSpace else {
            throw ProRAWDecoderError.missingColorSpace
        }
        let extent = image.extent.integral
        let width = Int(extent.width)
        let height = Int(extent.height)
        guard width > 0, height > 0 else {
            throw ProRAWDecoderError.emptyImageExtent
        }

        let normalized = image.transformed(
            by: CGAffineTransform(translationX: -extent.origin.x, y: -extent.origin.y)
        )
        let flippedForMetal = normalized
            .transformed(by: CGAffineTransform(scaleX: 1, y: -1))
            .transformed(by: CGAffineTransform(translationX: 0, y: CGFloat(height)))

        let texDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float,
            width: width,
            height: height,
            mipmapped: false
        )
        texDesc.usage = [.shaderRead, .shaderWrite]
        texDesc.storageMode = .shared
        guard let tex = device.makeTexture(descriptor: texDesc) else {
            throw ProRAWDecoderError.failedToDecodeImage
        }

        let ctx = try linearP3Context(for: device)
        let bounds = CGRect(x: 0, y: 0, width: width, height: height)
        // With `commandBuffer: nil` Core Image commits its own command buffer and returns before the GPU
        // has written the texture; the bokeh / film stages run on other command queues and could read a
        // partially written decode. Render into our own command buffer and wait for it to complete.
        guard let commandBuffer = try decodeCommandQueue(for: device).makeCommandBuffer() else {
            throw ProRAWDecoderError.failedToDecodeImage
        }
        commandBuffer.label = "ProRAWDecoder.renderToLinearDisplayP3Texture"
        autoreleasepool {
            ctx.render(
                flippedForMetal,
                to: tex,
                commandBuffer: commandBuffer,
                bounds: bounds,
                colorSpace: targetCS
            )
        }
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        if commandBuffer.status == .error {
            throw ProRAWDecoderError.failedToDecodeImage
        }
        return tex
    }

    private static var decodeCommandQueues: [ObjectIdentifier: MTLCommandQueue] = [:]

    private static func decodeCommandQueue(for device: MTLDevice) throws -> MTLCommandQueue {
        let key = ObjectIdentifier(device)
        ctxLock.lock()
        defer { ctxLock.unlock() }
        if let existing = decodeCommandQueues[key] { return existing }
        guard let queue = device.makeCommandQueue() else {
            throw ProRAWDecoderError.failedToDecodeImage
        }
        queue.label = "ProRAWDecoder.decode"
        decodeCommandQueues[key] = queue
        return queue
    }

    static func renderToLinearRec2020Buffer(
        _ image: CIImage,
        stripTargetBytes: Int = renderStripTargetBytes,
        colorSpace: CGColorSpace? = linearRec2020ColorSpace
    ) throws -> ImageBuffer {
        guard let targetCS = colorSpace else {
            throw ProRAWDecoderError.missingColorSpace
        }
        let extent = image.extent.integral
        let width = Int(extent.width)
        let height = Int(extent.height)
        guard width > 0, height > 0 else {
            throw ProRAWDecoderError.emptyImageExtent
        }

        let bitmapContext = targetCS == linearDisplayP3ColorSpace ? linearP3BitmapContext : linearRec2020BitmapContext
        guard let context = bitmapContext else { throw ProRAWDecoderError.missingColorSpace }
        let pixelCount = width * height
        let rowBytes = width * 4 * MemoryLayout<Float>.stride
        // Render in horizontal strips through a small RGBA scratch buffer and pack RGB straight into an
        // exact-capacity output array, so no pixelCount*4 allocation is ever made or left resident.
        let stripRows = max(1, min(height, stripTargetBytes / max(rowBytes, 1)))
        var scratch = [Float](repeating: 0, count: stripRows * width * 4)

        let buffer = [Float](unsafeUninitializedCapacity: pixelCount * 3) { out, initializedCount in
            guard let outBase = out.baseAddress else {
                initializedCount = 0
                return
            }
            var row = 0
            while row < height {
                let rows = min(stripRows, height - row)
                // Bitmap row 0 is the top of the image (CI maxY); CI coordinates grow upward.
                let stripBounds = CGRect(
                    x: extent.minX,
                    y: extent.maxY - CGFloat(row + rows),
                    width: CGFloat(width),
                    height: CGFloat(rows)
                )
                scratch.withUnsafeMutableBufferPointer { sbuf in
                    guard let sBase = sbuf.baseAddress else { return }
                    autoreleasepool {
                        context.render(
                            image,
                            toBitmap: sBase,
                            rowBytes: rowBytes,
                            bounds: stripBounds,
                            format: .RGBAf,
                            colorSpace: targetCS
                        )
                    }
                    let dst = outBase + row * width * 3
                    var srcBuf = vImage_Buffer(
                        data: UnsafeMutableRawPointer(sBase),
                        height: vImagePixelCount(rows),
                        width: vImagePixelCount(width),
                        rowBytes: rowBytes
                    )
                    var dstBuf = vImage_Buffer(
                        data: UnsafeMutableRawPointer(dst),
                        height: vImagePixelCount(rows),
                        width: vImagePixelCount(width),
                        rowBytes: width * 3 * MemoryLayout<Float>.stride
                    )
                    let err = vImageConvert_RGBAFFFFtoRGBFFF(&srcBuf, &dstBuf, vImage_Flags(kvImageNoFlags))
                    if err != kvImageNoError {
                        for i in 0..<(rows * width) {
                            let sIdx = i * 4
                            let dIdx = i * 3
                            dst[dIdx] = sBase[sIdx]
                            dst[dIdx + 1] = sBase[sIdx + 1]
                            dst[dIdx + 2] = sBase[sIdx + 2]
                        }
                    }
                }
                row += rows
            }
            initializedCount = pixelCount * 3
        }

        return ImageBuffer(width: width, height: height, channels: 3, data: buffer)
    }

    // MARK: - Helpers

    private static func extractMetadata(from source: CGImageSource) -> ImageMetadata {
        let props = (CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [String: Any]) ?? [:]
        return ImageMetadata(rawProperties: props)
    }

    private static func cgSourceUTType(
        _ source: CGImageSource,
        explicitUTType: UTType? = nil,
        fallbackURL: URL? = nil
    ) -> UTType? {
        if let typeStr = CGImageSourceGetType(source) as String?,
           let detected = UTType(typeStr) {
            return detected
        }
        if let explicitUTType {
            return explicitUTType
        }
        if let ext = fallbackURL?.pathExtension, !ext.isEmpty {
            return UTType(filenameExtension: ext)
        }
        return nil
    }

    private static func isRAWSource(utType: UTType?, metadata: ImageMetadata) -> Bool {
        if metadata.hasDNGDictionary {
            return true
        }
        guard let utType else { return false }
        if utType.conforms(to: .rawImage) {
            return true
        }
        if let dngType = UTType("com.adobe.raw-image"), utType.conforms(to: dngType) {
            return true
        }
        return false
    }

    /// Classifies a RAW source as `.bayerRAW` vs `.proRAW` (demosaiced/stacked LinearRaw).
    /// Explicit Bayer CFA DNGs (such as Adobe Project Indigo, which uses `PhotometricInterpretation == 32803`
    /// while embedding a DNG 1.7 `ProfileGainTableMap` so `isLocalToneMapSupported == true`) stay `.bayerRAW`.
    static func classifyRAWKind(
        isLocalToneMapSupported: Bool,
        metadata: ImageMetadata
    ) -> DecodedImageKind {
        if metadata.isBayerCFARAW {
            return .bayerRAW
        }
        if metadata.isStackedLinearRAW || isLocalToneMapSupported {
            return .proRAW
        }
        return .bayerRAW
    }

    private static func classifyRAWKind(filter: CIRAWFilter, metadata: ImageMetadata) -> DecodedImageKind {
        classifyRAWKind(isLocalToneMapSupported: filter.isLocalToneMapSupported, metadata: metadata)
    }

    /// Upright native size of a RAW. `CIRAWFilter.nativeSize` and ImageIO PixelWidth/PixelHeight are both
    /// unrotated sensor dimensions; never mix them per axis (that yields LxL for portrait shots).
    private static func rawNativeDimensions(filter: CIRAWFilter, metadata: ImageMetadata) -> (Int, Int) {
        let filterW = Int(filter.nativeSize.width.rounded())
        let filterH = Int(filter.nativeSize.height.rounded())
        let useFilter = filterW > 0 && filterH > 0
        return orientedDimensions(
            width: useFilter ? filterW : (metadata.pixelWidth ?? 0),
            height: useFilter ? filterH : (metadata.pixelHeight ?? 0),
            orientation: Int(filter.orientation.rawValue)
        )
    }

    static func orientedDimensions(width: Int, height: Int, orientation: Int) -> (Int, Int) {
        if (5...8).contains(orientation) {
            return (height, width)
        }
        return (width, height)
    }
}

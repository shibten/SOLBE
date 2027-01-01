import Foundation

public struct LookPreset: Codable, Equatable, Identifiable, Sendable {
    public let id: UUID
    public var name: String
    public let version: Int
    public let look: PhotoLook

    public init(id: UUID = UUID(), name: String, look: PhotoLook) {
        self.id = id
        self.name = name
        self.version = 1
        self.look = look
    }

    public func replacingLook(with current: PhotoLook) -> Self {
        Self(id: id, name: name, look: current)
    }

    public func hasName(_ candidate: String) -> Bool {
        name.trimmingCharacters(in: .whitespacesAndNewlines)
            .caseInsensitiveCompare(candidate.trimmingCharacters(in: .whitespacesAndNewlines)) == .orderedSame
    }

    public static let dusk = LookPreset(
        id: UUID(uuidString: "EC176902-12B6-431E-8E14-73FFB6D3D90D")!, name: "Dusk",
        look: PhotoLook(film: "kodak_portra_400", print: "kodak_supra_endura", overrides: [
            "enlarger": .object(["print_exposure": .number(1.4)]),
            "print_render": .object(["density_curves_morph": .object([
                "gamma_factor": .number(0.9)
            ])]),
            "film_render": .object(["dir_couplers": .object(["inhibition_interlayer": .number(1.2)])]),
            "scanner": .object(["black_level_shift": .number(0.03)]),
            "camera": .object(["diffusion_filter": .object([
                "active": .bool(true), "filter_family": .string("black_pro_mist")
            ])])
        ], raw: nil)
    )
}

public struct RAWLook: Codable, Equatable, Sendable {
    public let autoExposure: Bool
    private let adjustments: ProRAWDecodeParams

    public init(_ params: ProRAWDecodeParams, autoExposure: Bool, initialFilmEV: Double) {
        self.autoExposure = autoExposure
        var relative = params
        relative.decoderVersion = nil
        relative.exposureEV = autoExposure ? 0 : params.exposureEV - initialFilmEV
        adjustments = relative
    }

    public func apply(to current: ProRAWDecodeParams, initialFilmEV: Double, isRAW: Bool) -> ProRAWDecodeParams {
        var result = isRAW ? adjustments : current
        result.decoderVersion = current.decoderVersion
        result.exposureEV = initialFilmEV + (autoExposure ? 0 : adjustments.exposureEV)
        return result
    }

    fileprivate func matches(_ other: Self, isRAW: Bool) -> Bool {
        guard autoExposure == other.autoExposure,
              abs(adjustments.exposureEV - other.adjustments.exposureEV) < 1e-10 else { return false }
        var normalized = other.adjustments
        normalized.exposureEV = adjustments.exposureEV
        return !isRAW || normalized == adjustments
    }
}

public struct PhotoLook: Codable, Equatable, Sendable {
    public let film: String
    public let print: String
    var overrides: [String: LookValue]
    public fileprivate(set) var raw: RAWLook?

    public var currentOptions: Self {
        guard case .object(var options) = overrides["settings"] else { return self }
        for key in ["apply_hanatos2025_adaptation_window", "apply_hanatos2025_adaptation_surface",
                    "spectral_gaussian_blur", "lut_resolution"] {
            options.removeValue(forKey: key)
        }
        var result = self
        result.overrides["settings"] = options.isEmpty ? nil : .object(options)
        return result
    }

    public func matches(_ current: PhotoLook, isRAW: Bool) -> Bool {
        var candidate = current
        if raw == nil { candidate.raw = nil }
        if let raw, let other = candidate.raw {
            guard raw.matches(other, isRAW: isRAW) else { return false }
            candidate.raw = raw
        }
        return self == candidate
    }

    public static func baseline(film: Profile, print: Profile, illuminant: String? = nil) -> RuntimePhotoParams {
        var base = RuntimePhotoParams(film: film, print: print)
        base.setDigitalScan(film.isPositive)
        if let illuminant { base.enlarger.illuminant = illuminant }
        return ParamsBuilder.digestParams(base, applyStocksSpecifics: true)
    }

    public static func capture(_ params: RuntimePhotoParams, raw: RAWLook? = nil) throws -> Self {
        let base = baseline(film: params.film, print: params.print)
        var changes: [String: LookValue] = [:]
        func capture<T: Encodable & Equatable>(_ key: String, _ value: T, _ standard: T) throws {
            guard value != standard else { return }
            changes[key] = try LookValue.encode(value).difference(from: LookValue.encode(standard))
        }
        var camera = params.camera
        camera.autoExposure = base.camera.autoExposure
        camera.autoExposureMethod = base.camera.autoExposureMethod
        var scanner = params.scanner
        if !params.io.scanFilm && scanner.isBypassed { scanner.scannerModel = base.scanner.scannerModel }
        var io = base.io
        var settings = base.settings
        copyOptions(from: params.io, params.settings, to: &io, &settings)
        try capture("film_render", params.filmRender, base.filmRender)
        try capture("print_render", params.printRender, base.printRender)
        try capture("camera", camera, base.camera)
        try capture("enlarger", params.enlarger, base.enlarger)
        try capture("scanner", scanner, base.scanner)
        try capture("io", io, base.io)
        try capture("settings", settings, base.settings)
        return Self(film: params.film.info.stock, print: params.print.info.stock,
                    overrides: changes, raw: raw)
    }

    public func apply(to current: RuntimePhotoParams, film: Profile, print: Profile) throws -> RuntimePhotoParams {
        let base = Self.baseline(film: film, print: print)
        func merged<T: Codable>(_ key: String, _ standard: T) throws -> T {
            guard let patch = overrides[key] else { return standard }
            let value = try LookValue.encode(standard).overlay(patch)
            return try JSONDecoder().decode(T.self, from: JSONEncoder().encode(value))
        }
        var result = current
        result.film = film
        result.print = print
        result.filmRender = try merged("film_render", base.filmRender)
        result.printRender = try merged("print_render", base.printRender)
        result.camera = try merged("camera", base.camera)
        result.camera.autoExposure = current.camera.autoExposure
        result.camera.autoExposureMethod = current.camera.autoExposureMethod
        result.enlarger = try merged("enlarger", base.enlarger)
        if case .object(let scanner) = overrides["scanner"], let ratio = scanner["negative_gamma_ratio"] {
            _ = try JSONDecoder().decode(SIMD3<Double>.self, from: JSONEncoder().encode(ratio))
        }
        result.scanner = try merged("scanner", base.scanner)
        try Self.copyOptions(from: merged("io", base.io), merged("settings", base.settings),
                             to: &result.io, &result.settings)
        if !result.io.scanFilm && result.scanner.isBypassed {
            result.scanner.scannerModel = current.scanner.scannerModel
        }
        return result
    }

    private static func copyOptions(from source: IOParams, _ options: SettingsParams,
                                    to io: inout IOParams, _ settings: inout SettingsParams) {
        io.scanFilm = source.scanFilm
        io.inputGamutCompress = source.inputGamutCompress
        io.outputGamutCompress = source.outputGamutCompress
        settings.rgbToRawMethod = options.rgbToRawMethod
        settings.applyHanatos2025AdaptationWindow = true
        settings.applyHanatos2025AdaptationSurface = true
        settings.spectralGaussianBlur = 0
        settings.lutResolution = 17
    }
}

enum LookValue: Codable, Equatable, Sendable {
    case object([String: LookValue]), array([LookValue]), number(Double), bool(Bool), string(String), null

    static func encode(_ value: some Encodable) throws -> Self {
        try JSONDecoder().decode(Self.self, from: JSONEncoder().encode(value))
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if c.decodeNil() { self = .null }
        else if let v = try? c.decode(Double.self) { self = .number(v) }
        else if let v = try? c.decode(Bool.self) { self = .bool(v) }
        else if let v = try? c.decode(String.self) { self = .string(v) }
        else if let v = try? c.decode([Self].self) { self = .array(v) }
        else { self = .object(try c.decode([String: Self].self)) }
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.singleValueContainer()
        switch self {
        case .object(let v): try c.encode(v)
        case .array(let v): try c.encode(v)
        case .number(let v): try c.encode(v)
        case .bool(let v): try c.encode(v)
        case .string(let v): try c.encode(v)
        case .null: try c.encodeNil()
        }
    }

    func difference(from base: Self) -> Self? {
        guard self != base else { return nil }
        guard case .object(let fields) = self, case .object(let defaults) = base else { return self }
        var changes = fields
        for (key, value) in defaults {
            changes[key] = (fields[key] ?? .null).difference(from: value)
        }
        return .object(changes)
    }

    func overlay(_ patch: Self) -> Self {
        guard case .object(let fields) = self, case .object(let changes) = patch else { return patch }
        return .object(fields.merging(changes) { $0.overlay($1) })
    }
}

public struct PresetSelection: Sendable {
    public struct Original: Sendable {
        public let look: PhotoLook
        public let bypass: Bool
        public let raw: ProRAWDecodeParams
        public let auto: Bool

        public init(look: PhotoLook, bypass: Bool, raw: ProRAWDecodeParams, auto: Bool) {
            self.look = look
            self.bypass = bypass
            self.raw = raw
            self.auto = auto
        }
    }

    public private(set) var id: UUID?
    public private(set) var original: Original?

    public init() {}

    public mutating func select(_ next: UUID, before: Original) {
        if next == id {
            self = Self()
        } else {
            if id == nil { original = before }
            id = next
        }
    }

    public mutating func saved(_ next: UUID) { id = next }

    public mutating func deleted(_ removed: UUID) {
        if id == removed { self = Self() }
    }
}

extension LookPreset {
    public static func ordered(_ presets: [Self], ids: [String]) -> [Self] {
        var remaining = Dictionary(uniqueKeysWithValues: presets.map { ($0.id.uuidString, $0) })
        let known = ids.compactMap { remaining.removeValue(forKey: $0) }
        return known + remaining.values.sorted {
            let order = $0.name.localizedStandardCompare($1.name)
            return order == .orderedSame ? $0.id.uuidString < $1.id.uuidString : order == .orderedAscending
        }
    }

    public var scansFilm: Bool {
        if case .object(let io) = look.overrides["io"], case .bool(let scan) = io["scan_film"] { return scan }
        return ProfileRepository.shared.profileIfPresent(named: look.film)?.isPositive == true
    }
}

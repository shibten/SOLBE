import Foundation

/// Parametric CDF model of film or paper density curves.
public struct DensityCurvesModel: Codable, Sendable, Equatable {
    public var modelType: String
    /// Shape: `[nChannels][nLayers]`.
    public var centers: [[Double]]
    /// Shape: `[nChannels][nLayers]`.
    public var amplitudes: [[Double]]
    /// Shape: `[nChannels][nLayers]`.
    public var sigmas: [[Double]]

    public var nChannels: Int { centers.count }
    public var nLayers: Int { centers.first?.count ?? 0 }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case centers
        case amplitudes
        case sigmas
    }

    public init(
        modelType: String = "cdfs",
        centers: [[Double]] = [],
        amplitudes: [[Double]] = [],
        sigmas: [[Double]] = []
    ) {
        self.modelType = modelType
        self.centers = centers
        self.amplitudes = amplitudes
        self.sigmas = sigmas
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.modelType = try container.decodeIfPresent(String.self, forKey: .modelType) ?? "cdfs"
        let rawCenters = try container.decodeIfPresent([[Double?]].self, forKey: .centers) ?? []
        let rawAmplitudes = try container.decodeIfPresent([[Double?]].self, forKey: .amplitudes) ?? []
        let rawSigmas = try container.decodeIfPresent([[Double?]].self, forKey: .sigmas) ?? []
        self.centers = NaNCodec.decode2D(rawCenters)
        self.amplitudes = NaNCodec.decode2D(rawAmplitudes)
        self.sigmas = NaNCodec.decode2D(rawSigmas)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(modelType, forKey: .modelType)
        try container.encode(NaNCodec.encode2D(centers), forKey: .centers)
        try container.encode(NaNCodec.encode2D(amplitudes), forKey: .amplitudes)
        try container.encode(NaNCodec.encode2D(sigmas), forKey: .sigmas)
    }
}

/// Attribution and provenance metadata stored in each profile JSON.
public struct ProfileMetadata: Codable, Sendable, Equatable {
    public var version: String
    public var copyright: String
    public var created: String
    public var license: String
    public var citation: String
    public var datasource: String

    public init(
        version: String = "",
        copyright: String = "",
        created: String = "",
        license: String = "",
        citation: String = "",
        datasource: String = ""
    ) {
        self.version = version
        self.copyright = copyright
        self.created = created
        self.license = license
        self.citation = citation
        self.datasource = datasource
    }
}

/// Descriptive classification and physical settings of a film or print profile.
public struct ProfileInfo: Codable, Sendable, Equatable {
    public var stock: String
    public var name: String
    public var type: String
    public var support: String
    public var stage: String
    public var use: String
    public var antihalation: String
    public var targetPrint: String?
    public var channelModel: String
    public var densitometer: String
    public var logSensitivityDensityOverMin: Double
    public var referenceIlluminant: String
    public var viewingIlluminant: String

    enum CodingKeys: String, CodingKey {
        case stock
        case name
        case type
        case support
        case stage
        case use
        case antihalation
        case targetPrint = "target_print"
        case channelModel = "channel_model"
        case densitometer
        case logSensitivityDensityOverMin = "log_sensitivity_density_over_min"
        case referenceIlluminant = "reference_illuminant"
        case viewingIlluminant = "viewing_illuminant"
    }

    public init(
        stock: String = "",
        name: String = "",
        type: String = "negative",
        support: String = "film",
        stage: String = "filming",
        use: String = "still",
        antihalation: String = "weak",
        targetPrint: String? = nil,
        channelModel: String = "color",
        densitometer: String = "status_M",
        logSensitivityDensityOverMin: Double = 0.2,
        referenceIlluminant: String = "D55",
        viewingIlluminant: String = "D50"
    ) {
        self.stock = stock
        self.name = name
        self.type = type
        self.support = support
        self.stage = stage
        self.use = use
        self.antihalation = antihalation
        self.targetPrint = targetPrint
        self.channelModel = channelModel
        self.densitometer = densitometer
        self.logSensitivityDensityOverMin = logSensitivityDensityOverMin
        self.referenceIlluminant = referenceIlluminant
        self.viewingIlluminant = viewingIlluminant
    }
}

/// Sensitivity adaptation configuration extracted from a film profile.
public struct Hanatos2025SensitivityAdaptation: Sendable, Equatable {
    var arctic = false
    public var windowParams: [Double]
    public var surfaceParams: [[Double]]
    public var spectralGaussianBlur: Double
    public var referenceIlluminant: String
    public var applyWindow: Bool
    public var applySurface: Bool

    public init(
        windowParams: [Double] = [],
        surfaceParams: [[Double]] = [],
        spectralGaussianBlur: Double = 0.0,
        referenceIlluminant: String = "D55",
        applyWindow: Bool = true,
        applySurface: Bool = true
    ) {
        self.windowParams = windowParams
        self.surfaceParams = surfaceParams
        self.spectralGaussianBlur = spectralGaussianBlur
        self.referenceIlluminant = referenceIlluminant
        self.applyWindow = applyWindow
        self.applySurface = applySurface
    }
}

/// Measured and fitted spectral/sensitometric arrays for a film or print profile.
public struct ProfileData: Codable, Sendable, Equatable {
    public var wavelengths: [Double]
    public var logSensitivity: [[Double]]
    public var hanatos2025AdaptationWindowParams: [Double]
    public var hanatos2025AdaptationSurfaceParams: [[Double]]
    public var channelDensity: [[Double]]
    public var baseDensity: [Double]
    public var midscaleNeutralDensity: [Double]
    public var logExposure: [Double]
    public var densityCurves: [[Double]]
    public var densityCurvesLayers: [[[Double]]]
    public var densityCurvesModel: DensityCurvesModel

    enum CodingKeys: String, CodingKey {
        case wavelengths
        case logSensitivity = "log_sensitivity"
        case hanatos2025AdaptationWindowParams = "hanatos2025_adaptation_window_params"
        case hanatos2025AdaptationSurfaceParams = "hanatos2025_adaptation_surface_params"
        case channelDensity = "channel_density"
        case baseDensity = "base_density"
        case midscaleNeutralDensity = "midscale_neutral_density"
        case logExposure = "log_exposure"
        case densityCurves = "density_curves"
        case densityCurvesLayers = "density_curves_layers"
        case densityCurvesModel = "density_curves_model"
    }

    public init(
        wavelengths: [Double] = [],
        logSensitivity: [[Double]] = [],
        hanatos2025AdaptationWindowParams: [Double] = [],
        hanatos2025AdaptationSurfaceParams: [[Double]] = [],
        channelDensity: [[Double]] = [],
        baseDensity: [Double] = [],
        midscaleNeutralDensity: [Double] = [],
        logExposure: [Double] = [],
        densityCurves: [[Double]] = [],
        densityCurvesLayers: [[[Double]]] = [],
        densityCurvesModel: DensityCurvesModel = DensityCurvesModel()
    ) {
        self.wavelengths = wavelengths
        self.logSensitivity = logSensitivity
        self.hanatos2025AdaptationWindowParams = hanatos2025AdaptationWindowParams
        self.hanatos2025AdaptationSurfaceParams = hanatos2025AdaptationSurfaceParams
        self.channelDensity = channelDensity
        self.baseDensity = baseDensity
        self.midscaleNeutralDensity = midscaleNeutralDensity
        self.logExposure = logExposure
        self.densityCurves = densityCurves
        self.densityCurvesLayers = densityCurvesLayers
        self.densityCurvesModel = densityCurvesModel
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.wavelengths = NaNCodec.decode1D(try c.decodeIfPresent([Double?].self, forKey: .wavelengths) ?? [])
        self.logSensitivity = NaNCodec.decode2D(try c.decodeIfPresent([[Double?]].self, forKey: .logSensitivity) ?? [])
        self.hanatos2025AdaptationWindowParams = NaNCodec.decode1D(
            try c.decodeIfPresent([Double?].self, forKey: .hanatos2025AdaptationWindowParams) ?? []
        )
        self.hanatos2025AdaptationSurfaceParams = NaNCodec.decode2D(
            try c.decodeIfPresent([[Double?]].self, forKey: .hanatos2025AdaptationSurfaceParams) ?? []
        )
        self.channelDensity = NaNCodec.decode2D(try c.decodeIfPresent([[Double?]].self, forKey: .channelDensity) ?? [])
        self.baseDensity = NaNCodec.decode1D(try c.decodeIfPresent([Double?].self, forKey: .baseDensity) ?? [])
        self.midscaleNeutralDensity = NaNCodec.decode1D(
            try c.decodeIfPresent([Double?].self, forKey: .midscaleNeutralDensity) ?? []
        )
        self.logExposure = NaNCodec.decode1D(try c.decodeIfPresent([Double?].self, forKey: .logExposure) ?? [])
        self.densityCurves = NaNCodec.decode2D(try c.decodeIfPresent([[Double?]].self, forKey: .densityCurves) ?? [])
        self.densityCurvesLayers = NaNCodec.decode3D(
            try c.decodeIfPresent([[[Double?]]].self, forKey: .densityCurvesLayers) ?? []
        )
        self.densityCurvesModel = try c.decodeIfPresent(DensityCurvesModel.self, forKey: .densityCurvesModel)
            ?? DensityCurvesModel()
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(NaNCodec.encode1D(wavelengths), forKey: .wavelengths)
        try c.encode(NaNCodec.encode2D(logSensitivity), forKey: .logSensitivity)
        try c.encode(NaNCodec.encode1D(hanatos2025AdaptationWindowParams), forKey: .hanatos2025AdaptationWindowParams)
        try c.encode(NaNCodec.encode2D(hanatos2025AdaptationSurfaceParams), forKey: .hanatos2025AdaptationSurfaceParams)
        try c.encode(NaNCodec.encode2D(channelDensity), forKey: .channelDensity)
        try c.encode(NaNCodec.encode1D(baseDensity), forKey: .baseDensity)
        try c.encode(NaNCodec.encode1D(midscaleNeutralDensity), forKey: .midscaleNeutralDensity)
        try c.encode(NaNCodec.encode1D(logExposure), forKey: .logExposure)
        try c.encode(NaNCodec.encode2D(densityCurves), forKey: .densityCurves)
        try c.encode(NaNCodec.encode3D(densityCurvesLayers), forKey: .densityCurvesLayers)
        try c.encode(densityCurvesModel, forKey: .densityCurvesModel)
    }
}

/// Complete film or print stock profile matching `spektrafilm.profiles.io.Profile`.
public struct Profile: Codable, Sendable, Equatable, Identifiable {
    public var metadata: ProfileMetadata
    public var info: ProfileInfo
    public var data: ProfileData

    public var id: String { info.stock }

    public init(
        metadata: ProfileMetadata = ProfileMetadata(),
        info: ProfileInfo = ProfileInfo(),
        data: ProfileData = ProfileData()
    ) {
        self.metadata = metadata
        self.info = info
        self.data = data
    }

    public var isPositive: Bool { info.type == "positive" }
    public var isNegative: Bool { info.type == "negative" }
    public var isPaper: Bool { info.support == "paper" }
    public var isFilm: Bool { info.support == "film" }
    public var isColor: Bool { info.channelModel == "color" }
    public var isBW: Bool { info.channelModel == "bw" }
    public var isFilming: Bool { info.stage == "filming" }
    public var isPrinting: Bool { info.stage == "printing" }
    public var isStill: Bool { info.use == "still" }
    public var isCine: Bool { info.use == "cine" }

    public func hanatos2025Adaptation(
        spectralGaussianBlur: Double = 0.0,
        applyWindow: Bool = true,
        applySurface: Bool = true
    ) -> Hanatos2025SensitivityAdaptation {
        Hanatos2025SensitivityAdaptation(
            windowParams: data.hanatos2025AdaptationWindowParams,
            surfaceParams: data.hanatos2025AdaptationSurfaceParams,
            spectralGaussianBlur: spectralGaussianBlur,
            referenceIlluminant: info.referenceIlluminant,
            applyWindow: applyWindow,
            applySurface: applySurface
        )
    }
}

/// Helper converting JSON `null` <-> `Double.nan` so profiles round-trip identically to Python `_json_safe`.
enum NaNCodec {
    static func decode1D(_ raw: [Double?]) -> [Double] {
        raw.map { $0 ?? .nan }
    }

    static func decode2D(_ raw: [[Double?]]) -> [[Double]] {
        raw.map { $0.map { $0 ?? .nan } }
    }

    static func decode3D(_ raw: [[[Double?]]]) -> [[[Double]]] {
        raw.map { $0.map { $0.map { $0 ?? .nan } } }
    }

    static func encode1D(_ values: [Double]) -> [Double?] {
        values.map { $0.isNaN ? nil : $0 }
    }

    static func encode2D(_ values: [[Double]]) -> [[Double?]] {
        values.map { $0.map { $0.isNaN ? nil : $0 } }
    }

    static func encode3D(_ values: [[[Double]]]) -> [[[Double?]]] {
        values.map { $0.map { $0.map { $0.isNaN ? nil : $0 } } }
    }
}

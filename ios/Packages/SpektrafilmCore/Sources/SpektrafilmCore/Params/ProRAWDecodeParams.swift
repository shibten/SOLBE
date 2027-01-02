/// Scene-referred Apple ProRAW / Bayer RAW decoding parameters for `CIRAWFilter`.
/// Defaults disable Apple's tone mapping and boost to preserve true scene-linear irradiance.
public struct ProRAWDecodeParams: Codable, Sendable, Equatable {
    public static let defaultColorNoiseReduction = 0.5

    public var localToneMapAmount: Double
    public var boostAmount: Double
    public var boostShadowAmount: Double
    public var exposureEV: Double
    /// Override white balance temperature (Kelvin); `nil` uses camera As-Shot `neutralTemperature`.
    public var temperature: Double?
    /// Override white balance tint; `nil` uses camera As-Shot `neutralTint`.
    public var tint: Double?
    /// Post-profile adjustments in extended linear Display P3, shared across film modes.
    public var saturation: Double
    public var vibrance: Double
    public var isGamutMappingEnabled: Bool
    public var luminanceNoiseReduction: Double
    public var colorNoiseReduction: Double
    /// Optional explicit `CIRAWDecoderVersion.rawValue` (e.g. `"9.dng"`, `"8.dng"`).
    /// `nil` automatically selects the newest supported decoder (including opt-in RAW 9 on iOS 27+).
    public var decoderVersion: String?
    /// `CIRAWFilter.extendedDynamicRangeAmount` (0...2). 0 rolls off / clips highlights at SDR white;
    /// 2 keeps the full scene-linear headroom above 1.0 for the film model.
    public var extendedDynamicRangeAmount: Double {
        didSet { extendedDynamicRangeAmount = Self.clampEDR(extendedDynamicRangeAmount) }
    }

    public static let defaultExtendedDynamicRangeAmount: Double = 0.0

    public init(
        localToneMapAmount: Double = 0.0,
        boostAmount: Double = 0.0,
        boostShadowAmount: Double = 0.0,
        exposureEV: Double = 0.0,
        temperature: Double? = nil,
        tint: Double? = nil,
        saturation: Double = 1,
        vibrance: Double = 0,
        isGamutMappingEnabled: Bool = false,
        luminanceNoiseReduction: Double = 0.0,
        colorNoiseReduction: Double = ProRAWDecodeParams.defaultColorNoiseReduction,
        decoderVersion: String? = nil,
        extendedDynamicRangeAmount: Double = ProRAWDecodeParams.defaultExtendedDynamicRangeAmount
    ) {
        self.localToneMapAmount = localToneMapAmount
        self.boostAmount = boostAmount
        self.boostShadowAmount = boostShadowAmount
        self.exposureEV = exposureEV
        self.temperature = temperature
        self.tint = tint
        self.saturation = saturation
        self.vibrance = vibrance
        self.isGamutMappingEnabled = isGamutMappingEnabled
        self.luminanceNoiseReduction = luminanceNoiseReduction
        self.colorNoiseReduction = colorNoiseReduction
        self.decoderVersion = decoderVersion
        self.extendedDynamicRangeAmount = Self.clampEDR(extendedDynamicRangeAmount)
    }

    private enum CodingKeys: String, CodingKey {
        case localToneMapAmount, boostAmount, boostShadowAmount, exposureEV, temperature, tint, saturation, vibrance
        case isGamutMappingEnabled, decoderVersion, extendedDynamicRangeAmount
        case luminanceNoiseReduction = "noiseReduction"
        case colorNoiseReduction
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.localToneMapAmount = try c.decode(Double.self, forKey: .localToneMapAmount)
        self.boostAmount = try c.decode(Double.self, forKey: .boostAmount)
        self.boostShadowAmount = try c.decode(Double.self, forKey: .boostShadowAmount)
        self.exposureEV = try c.decode(Double.self, forKey: .exposureEV)
        self.temperature = try c.decodeIfPresent(Double.self, forKey: .temperature)
        self.tint = try c.decodeIfPresent(Double.self, forKey: .tint)
        self.saturation = try c.decodeIfPresent(Double.self, forKey: .saturation) ?? 1
        self.vibrance = try c.decodeIfPresent(Double.self, forKey: .vibrance) ?? 0
        self.isGamutMappingEnabled = try c.decode(Bool.self, forKey: .isGamutMappingEnabled)
        self.luminanceNoiseReduction = try c.decode(Double.self, forKey: .luminanceNoiseReduction)
        // A zero in a legacy preset represented the old default for both sliders.
        self.colorNoiseReduction = try c.decodeIfPresent(Double.self, forKey: .colorNoiseReduction)
            ?? (luminanceNoiseReduction == 0 ? Self.defaultColorNoiseReduction : luminanceNoiseReduction)
        self.decoderVersion = try c.decodeIfPresent(String.self, forKey: .decoderVersion)
        self.extendedDynamicRangeAmount = Self.clampEDR(
            try c.decode(Double.self, forKey: .extendedDynamicRangeAmount)
        )
    }

    private static func clampEDR(_ value: Double) -> Double {
        guard value.isFinite else { return defaultExtendedDynamicRangeAmount }
        return min(max(value, 0.0), 2.0)
    }
}

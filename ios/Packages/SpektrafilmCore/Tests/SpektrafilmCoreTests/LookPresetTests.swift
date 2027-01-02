import XCTest
@testable import SpektrafilmCore

final class LookPresetTests: XCTestCase {
    private func modified(_ stock: String, scan: Bool) throws -> RuntimePhotoParams {
        var p = try ParamsBuilder.createParams(filmProfile: stock)
        p.setDigitalScan(scan)
        p.filmRender.grain.microStructure = SIMD2(1.1, 2.3)
        p.filmRender.halation.active.toggle()
        p.filmRender.dirCouplers.inhibitionInterlayer = 1.7
        p.printRender.glare.percent = 2.1
        p.printRender.densityCurvesMorph.gammaFactor = 0.83
        p.camera.filterUV = SIMD3(1, 355, 9)
        p.camera.exposureCompensationEV = 1.2
        p.camera.diffusionFilter.haloSize = 1.4
        p.enlarger.printExposure = 2.3
        p.enlarger.diffusionFilter.active.toggle()
        p.scanner.applyProfileDefaults(for: .drum)
        p.scanner.whiteLevelShift = 0.02
        p.scanner.negativeGammaRatio = SIMD3(1.1, 1.2, 1.3)
        p.io.inputGamutCompress.knee = SIMD3(0.1, 1.2, 4)
        p.io.outputGamutCompress.lightnessCompression = nil
        p.settings.rgbToRawMethod = "test"
        return p
    }

    func testLegacyOptions() throws {
        var p = try modified("kodak_portra_400", scan: false)
        p.settings.lutResolution = 49
        p.settings.applyHanatos2025AdaptationSurface.toggle()
        p.settings.applyHanatos2025AdaptationWindow.toggle()
        p.settings.spectralGaussianBlur = 0.4
        var look = try PhotoLook.capture(p)
        look.overrides["settings"] = .object(["rgb_to_raw_method": .string("test"),
            "apply_hanatos2025_adaptation_surface": .bool(false), "apply_hanatos2025_adaptation_window": .bool(false),
            "spectral_gaussian_blur": .number(0.4), "lut_resolution": .number(49)])
        let loaded = try JSONDecoder().decode(PhotoLook.self, from: JSONEncoder().encode(look)).currentOptions
        let result = try loaded.apply(to: p, film: p.film, print: p.print)
        XCTAssertTrue(result.settings.applyHanatos2025AdaptationSurface && result.settings.applyHanatos2025AdaptationWindow)
        XCTAssertEqual(result.settings.spectralGaussianBlur, 0)
        XCTAssertEqual(result.settings.lutResolution, 17)
        XCTAssertEqual(try PhotoLook.capture(result), loaded)
    }

    func testRoundTrip() throws {
        for (stock, scan) in [("kodak_portra_400", false), ("kodak_portra_400", true), ("kodak_ektachrome_100", true)] {
            var expected = try modified(stock, scan: scan)
            let look = try PhotoLook.capture(expected)
            let saved = LookPreset(name: "Test", look: look)
            let loaded = try JSONDecoder().decode(LookPreset.self, from: JSONEncoder().encode(saved))
            XCTAssertEqual(loaded, saved)
            var current = try ParamsBuilder.createParams(printProfile: "kodak_supra_endura")
            current.io.crop = true
            current.io.inputColorSpace = "in"
            current.io.outputColorSpace = "out"
            current.camera.autoExposure = !expected.camera.autoExposure
            current.camera.autoExposureMethod = "other"
            current.settings.previewMaxSize = 123
            current.debug.printTimings = true
            current.taps.inject = "keep"
            let result = try loaded.look.apply(to: current, film: expected.film, print: expected.print)
            expected.io.crop = true
            expected.io.inputColorSpace = "in"
            expected.io.outputColorSpace = "out"
            expected.camera.autoExposure = current.camera.autoExposure
            expected.camera.autoExposureMethod = "other"
            expected.settings.previewMaxSize = 123
            expected.debug = current.debug
            expected.taps = current.taps
            XCTAssertTrue(result == expected, stock)
            XCTAssertEqual(try PhotoLook.capture(result), look)
        }
    }

    func testDuskPrintMorph() throws {
        let paper = try ProfileRepository.shared.profile(named: "kodak_supra_endura")
        func curves(_ active: Bool) -> [Double] {
            MorphCurves.applyPrintCurvesMorph(
                logExposure: paper.data.logExposure, densityCurvesModel: paper.data.densityCurvesModel,
                morphParams: PrintCurvesMorphParams(active: active, gammaFactor: 0.9),
                profileType: paper.info.type
            ).flatMap { $0 }
        }
        let on = curves(true), off = curves(false)
        XCTAssertEqual(on.count, off.count)
        let error = try XCTUnwrap(zip(on, off).map { abs($0 - $1) }.max())
        print("Dusk max density difference:", error)
        XCTAssertLessThanOrEqual(error, 1e-9)
    }

    func testDusk() throws {
        let look = LookPreset.dusk.look
        let p = try ParamsBuilder.initParams(filmProfile: look.film, printProfile: look.print)
        XCTAssertTrue(p.film.isFilming && p.print.isPrinting)
        let result = try look.apply(to: p, film: p.film, print: p.print)
        XCTAssertEqual(result.enlarger.printExposure, 1.4)
        XCTAssertFalse(result.printRender.densityCurvesMorph.active)
        XCTAssertEqual(result.printRender.densityCurvesMorph.gammaFactor, 0.9)
        XCTAssertEqual(result.filmRender.dirCouplers.inhibitionInterlayer, 1.2)
        XCTAssertEqual(result.scanner.blackLevelShift, 0.03)
        XCTAssertTrue(result.camera.diffusionFilter.active)
        XCTAssertEqual(result.camera.diffusionFilter.filterFamily, "black_pro_mist")
        XCTAssertEqual(result.camera.diffusionFilter.strength, 0.5)
        XCTAssertEqual(try PhotoLook.capture(result), look)
    }

    func testMissingUnknownAndInvalid() throws {
        var look = LookPreset.dusk.look
        var p = try ParamsBuilder.initParams(filmProfile: look.film, printProfile: look.print)
        p.enlarger.printExposure = 3
        look.overrides["enlarger"] = .object(["future": .bool(true)])
        XCTAssertEqual(try look.apply(to: p, film: p.film, print: p.print).enlarger.printExposure, 1)
        look.overrides["enlarger"] = .object(["print_exposure": .string("invalid")])
        XCTAssertThrowsError(try look.apply(to: p, film: p.film, print: p.print))
        XCTAssertEqual(p.enlarger.printExposure, 3)
    }

    func testHiddenScanner() throws {
        var p = try ParamsBuilder.createParams()
        p.scanner = ScannerParams(scannerModel: .drum)
        let look = try PhotoLook.capture(p)
        p.scanner.scannerModel = .sp3000
        XCTAssertEqual(try PhotoLook.capture(p), look)
        XCTAssertEqual(try look.apply(to: p, film: p.film, print: p.print).scanner.scannerModel, .sp3000)
        p.io.scanFilm = true
        let direct = try PhotoLook.capture(p)
        p.scanner.scannerModel = .drum
        XCTAssertEqual(try direct.apply(to: p, film: p.film, print: p.print).scanner.scannerModel, .sp3000)
    }

    func testRAWAndOverwrite() throws {
        let p = try ParamsBuilder.createParams()
        let source = ProRAWDecodeParams(localToneMapAmount: 0.2, boostAmount: 0.3, boostShadowAmount: 0.4,
                                        exposureEV: 1.25, saturation: 1.2, vibrance: 0.1, isGamutMappingEnabled: true,
                                        luminanceNoiseReduction: 0.7, colorNoiseReduction: 0.3, decoderVersion: "8.dng",
                                        extendedDynamicRangeAmount: 1.4)
        let raw = RAWLook(source, autoExposure: false, initialFilmEV: 1)
        let original = LookPreset(name: "RAW", look: try PhotoLook.capture(p, raw: raw))
        let data = try JSONEncoder().encode(original)
        XCTAssertFalse(String(decoding: data, as: UTF8.self).contains("decoderVersion"))
        let saved = try JSONDecoder().decode(LookPreset.self, from: data)
        let current = ProRAWDecodeParams(temperature: 4000, tint: 5, decoderVersion: "9.dng")
        var expected = source
        expected.exposureEV = -0.75
        expected.decoderVersion = current.decoderVersion
        let loaded = try XCTUnwrap(saved.look.raw)
        XCTAssertEqual(loaded.apply(to: current, initialFilmEV: -1, isRAW: true), expected)
        expected = current
        expected.exposureEV = -0.75
        XCTAssertEqual(loaded.apply(to: current, initialFilmEV: -1, isRAW: false), expected)
        let auto = RAWLook(source, autoExposure: true, initialFilmEV: 1)
        XCTAssertEqual(auto.apply(to: current, initialFilmEV: 2, isRAW: true).exposureEV, 2)
        let changed = try PhotoLook.capture(p, raw: auto)
        for preset in [saved, LookPreset.dusk] {
            let updated = preset.replacingLook(with: changed)
            XCTAssertEqual(updated.id, preset.id)
            XCTAssertEqual(updated.name, preset.name)
            XCTAssertEqual(updated.look.raw, auto)
            XCTAssertTrue(updated.look.matches(changed, isRAW: true))
        }
        XCTAssertNil(saved.replacingLook(with: LookPreset.dusk.look).look.raw)
        XCTAssertTrue(saved.hasName("  raw "))
        XCTAssertFalse(saved.hasName("Raw 2"))
        XCTAssertFalse(saved.look.matches(changed, isRAW: true))
    }

    func testNoiseReductionSavedBeforeSplit() throws {
        let data = try JSONEncoder().encode(ProRAWDecodeParams(luminanceNoiseReduction: 0.4, colorNoiseReduction: 0.9))
        var json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(json["noiseReduction"] as? Double, 0.4)
        json["colorNoiseReduction"] = nil
        let old = try JSONDecoder().decode(ProRAWDecodeParams.self, from: JSONSerialization.data(withJSONObject: json))
        XCTAssertEqual(old, ProRAWDecodeParams(luminanceNoiseReduction: 0.4, colorNoiseReduction: 0.4))

        json["noiseReduction"] = 0.0
        let untouched = try JSONDecoder().decode(ProRAWDecodeParams.self, from: JSONSerialization.data(withJSONObject: json))
        XCTAssertEqual(untouched, ProRAWDecodeParams())
        XCTAssertEqual(untouched.colorNoiseReduction, ProRAWDecodeParams.defaultColorNoiseReduction)

        let zero = ProRAWDecodeParams(colorNoiseReduction: 0)
        XCTAssertEqual(try JSONDecoder().decode(ProRAWDecodeParams.self, from: JSONEncoder().encode(zero)), zero)
    }

    func testCaptureTime() throws {
        var p = try modified("kodak_portra_400", scan: true)
        let start = ContinuousClock.now
        var count = 0
        for i in 0..<500 {
            p.enlarger.printExposure = Double(i) / 100
            count += try PhotoLook.capture(p).overrides.count
        }
        XCTAssertGreaterThan(count, 0)
        print("Mean capture:", (ContinuousClock.now - start) / 500)
    }
}

extension LookPresetTests {
    func testOrder() {
        let a = LookPreset(name: "A", look: LookPreset.dusk.look)
        let b = LookPreset(name: "B", look: a.look)
        let ids = [UUID().uuidString, LookPreset.dusk.id.uuidString, LookPreset.dusk.id.uuidString]
        XCTAssertEqual(LookPreset.ordered([b, .dusk, a], ids: ids), [.dusk, a, b])
    }

    func testSelection() {
        let a = UUID(), b = UUID()
        let start = PresetSelection.Original(look: LookPreset.dusk.look, bypass: true, raw: .init(), auto: true)
        let later = PresetSelection.Original(look: start.look, bypass: false, raw: .init(), auto: false)
        var selection = PresetSelection()
        selection.select(a, before: start)
        XCTAssertEqual(selection.id, a)
        selection.select(a, before: later)
        XCTAssertNil(selection.id)
        selection.select(a, before: start)
        selection.select(b, before: later)
        XCTAssertEqual(selection.id, b)
        XCTAssertEqual(selection.original?.bypass, true)
        selection.select(b, before: later)
        XCTAssertNil(selection.id)
        selection.select(a, before: start)
        selection = PresetSelection()
        selection.select(a, before: later)
        XCTAssertEqual(selection.original?.bypass, false)
        selection.select(a, before: later)
        XCTAssertNil(selection.id)
        selection.saved(a)
        XCTAssertNil(selection.original)
        selection.select(a, before: later)
        XCTAssertNil(selection.id)
        selection.saved(b)
        selection.deleted(a)
        XCTAssertEqual(selection.id, b)
        selection.deleted(b)
        XCTAssertNil(selection.id)
    }
}

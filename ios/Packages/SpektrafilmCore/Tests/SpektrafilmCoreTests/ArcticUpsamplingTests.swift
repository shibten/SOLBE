import XCTest
@testable import SpektrafilmCore

final class ArcticUpsamplingTests: XCTestCase {
    let colors: [Double] = [1,1,1, 0.184,0.184,0.184, 0.5,0.1,0.1, 0.1,0.4,0.1, 0.1,0.1,0.6,
                            0.7,0.5,0.1, 0.1,0.5,0.5, 0.45,0.3,0.22]

    func testSwitch() async throws {
        var p = try ParamsBuilder.createParams(filmProfile: "kodak_portra_400")
        p.io.inputColorSpace = "Display P3"
        p.io.inputCCTFDecoding = false
        p.camera.autoExposure = false
        p.filmRender.grain.active = false
        p.printRender.glare.active = false
        let input = ImageBuffer(width: 8, height: 1, channels: 3, data: colors.map(Float.init))
        let metal = MetalSimulationBackend.shared
        let first = try await metal.simulate(image: input, params: p)
        let baseline: [Float] = [
            0.8162058, 0.8201581, 0.8192149, 0.4607554, 0.4605179, 0.4604529,
            0.720051, 0.2295862, 0.2142147, 0.4031082, 0.5927653, 0.1787718,
            0.1570226, 0.4381222, 0.7592315, 0.8328322, 0.6346852, 0.2026062,
            0.34435, 0.7269679, 0.7443992, 0.716498, 0.5663642, 0.473662,
        ]
        for (a, b) in zip(first.image.data, baseline) { XCTAssertEqual(a, b, accuracy: 5e-3) }
        p.settings.rgbToRawMethod = "arctic2026beta04"
        let look = try PhotoLook.capture(p)
        let loaded = try JSONDecoder().decode(PhotoLook.self, from: JSONEncoder().encode(look))
        var original = p
        original.settings.rgbToRawMethod = "hanatos2025"
        XCTAssertEqual(try loaded.apply(to: original, film: p.film, print: p.print).settings.rgbToRawMethod, "arctic2026beta04")
        let cpu = try await SimulationPipeline(params: p).simulate(image: input, params: p)
        let gpu = try await metal.simulate(image: input, params: p)
        XCTAssertEqual(gpu.backendName, "Metal GPU")
        let diff = zip(cpu.image.data, gpu.image.data).map { abs($0 - $1) }.max()!
        print("parity", diff)
        XCTAssertLessThan(diff, 5e-3)
        XCTAssertNotEqual(first.image.data, gpu.image.data)
        let last = try await metal.simulate(image: input, params: original)
        XCTAssertEqual(first.image.data, last.image.data)
    }

    func testReference() throws {
        let expected: [String: [Double]] = [
            "kodak_portra_400": [5.504253,5.377399,4.988972,1.012783,0.989441,0.917971,3.077738,0.535291,0.55645,
                0.625122,1.946128,0.459009,0.787958,0.965184,3.003556,3.32269,2.356084,0.593965,
                1.099094,2.728218,2.313191,2.54457,1.526751,1.050311],
            "fujifilm_velvia_100": [5.563603,5.420387,5.364671,1.023703,0.997351,0.987099,3.436677,0.649479,0.549999,
                0.568579,2.031346,0.569088,0.892116,0.574891,3.160904,3.289898,2.904093,0.624613,
                1.160517,2.445046,2.624617,2.659148,1.627765,1.166904],
            "kodak_vision3_500t": [5.514977,5.42917,5.045477,1.014756,0.998967,0.928368,3.451186,0.616857,0.527976,
                0.568378,2.035859,0.59729,0.947113,0.633011,2.836246,3.282262,2.812836,0.64326,
                1.158132,2.517338,2.4706,2.647753,1.613644,1.118971]
        ]
        for (stock, target) in expected {
            let film = try ProfileRepository.shared.profile(named: stock)
            let sensitivity = film.data.logSensitivity.map { $0.map { $0.isNaN ? 0 : pow(10, $0) } }
            let service = SpectralLUTService()
            service.setInputGamutCompress(InputGamutCompressSpec(active: false))
            func raw(_ method: String) -> [Double] {
                let a = SettingsParams(rgbToRawMethod: method).adaptation(for: film)
                service.setHanatos2025Adaptation(a)
                let table = service.getFilmingTCLut(sensitivity: sensitivity)
                return SpectralUpsampling.rgbToRawHanatos2025(
                    DoubleImage(width: 8, height: 1, channels: 3, data: colors), sensitivity: sensitivity,
                    colorSpace: "Display P3", applyCCTFDecoding: false, referenceIlluminant: a.sceneIlluminant, tcLut: table).data
            }
            let prior = raw("hanatos2025")
            let actual = raw("arctic2026beta04")
            let diff = zip(actual, target).map { abs($0 / $1 - 1) }.max()!
            print(stock, diff, actual.prefix(6), prior.prefix(6))
            XCTAssertLessThanOrEqual(diff, 0.005)
            for i in 0..<6 { XCTAssertEqual(actual[i], prior[i], accuracy: 1e-8) }
            XCTAssertEqual(raw("hanatos2025"), prior)
        }
    }
}

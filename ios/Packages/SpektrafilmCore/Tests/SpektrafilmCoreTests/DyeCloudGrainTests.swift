import Accelerate
import Foundation
import Metal
import XCTest
@testable import SpektrafilmCore

final class DyeCloudGrainTests: XCTestCase {

    private func makeUniformImage(width: Int, height: Int, value: Float) -> ImageBuffer {
        let data = [Float](repeating: value, count: width * height * 3)
        return ImageBuffer(width: width, height: height, channels: 3, data: data)
    }

    private func makeBaseParams(
        filmFormatMM: Double = 16.0
    ) throws -> RuntimePhotoParams {
        var params = try ParamsBuilder.createParams(
            filmProfile: "kodak_portra_400",
            printProfile: "kodak_portra_endura"
        )
        params.io.inputColorSpace = "sRGB"
        params.io.inputCCTFDecoding = false
        params.io.outputColorSpace = "sRGB"
        params.io.outputCCTFEncoding = true
        params.camera.autoExposure = false
        params.camera.filmFormatMM = filmFormatMM
        params.filmRender.grain.active = true
        params.printRender.glare.active = false
        params.settings.useEnlargerLUT = true
        params.settings.useScannerLUT = true
        return ParamsBuilder.digestParams(params)
    }

    /// Computes luminance RMS inside a central ROI after smoothing with a physical Gaussian aperture
    /// of standard deviation `apertureSigmaUM` (µm), matching physical densitometer aperture evaluation.
    private func physicalApertureLuminanceRMS(
        _ buffer: ImageBuffer,
        pixelSizeUM: Double,
        apertureSigmaUM: Double
    ) -> Double {
        let w = buffer.width
        let h = buffer.height
        var lum = [Double](repeating: 0.0, count: w * h)
        for i in 0..<(w * h) {
            let b = i * 3
            lum[i] = 0.2126 * Double(buffer.data[b])
                + 0.7152 * Double(buffer.data[b + 1])
                + 0.0722 * Double(buffer.data[b + 2])
        }

        let sigmaPx = apertureSigmaUM / max(pixelSizeUM, 1e-6)
        let smoothed: [Double]
        if sigmaPx > 0.25 {
            let radius = max(1, Int(ceil(3.0 * sigmaPx)))
            var kernel = [Double](repeating: 0.0, count: 2 * radius + 1)
            var sumK = 0.0
            for k in -radius...radius {
                let v = exp(-0.5 * Double(k * k) / (sigmaPx * sigmaPx))
                kernel[k + radius] = v
                sumK += v
            }
            for i in 0..<kernel.count { kernel[i] /= sumK }

            var tmp = [Double](repeating: 0.0, count: w * h)
            for y in 0..<h {
                let row = y * w
                for x in 0..<w {
                    var acc = 0.0
                    for k in -radius...radius {
                        let sx = min(max(x + k, 0), w - 1)
                        acc += lum[row + sx] * kernel[k + radius]
                    }
                    tmp[row + x] = acc
                }
            }
            var out = [Double](repeating: 0.0, count: w * h)
            for y in 0..<h {
                let row = y * w
                for x in 0..<w {
                    var acc = 0.0
                    for k in -radius...radius {
                        let sy = min(max(y + k, 0), h - 1)
                        acc += tmp[sy * w + x] * kernel[k + radius]
                    }
                    out[row + x] = acc
                }
            }
            smoothed = out
        } else {
            smoothed = lum
        }

        let marginX = max(8, w / 8)
        let marginY = max(8, h / 8)
        var mean = 0.0
        var count = 0
        for y in marginY..<(h - marginY) {
            let row = y * w
            for x in marginX..<(w - marginX) {
                mean += smoothed[row + x]
                count += 1
            }
        }
        guard count > 0 else { return 0.0 }
        mean /= Double(count)

        var sumSq = 0.0
        for y in marginY..<(h - marginY) {
            let row = y * w
            for x in marginX..<(w - marginX) {
                let d = smoothed[row + x] - mean
                sumSq += d * d
            }
        }
        return sqrt(sumSq / Double(count))
    }

    func testScannerPitchPaperBlurAndSpectralBaseDensity() throws {
        let hs = ScannerProfileSpec.spec(for: .hs1800)
        XCTAssertEqual(hs.nativePitchUM(forFilmFormatMM: 35.0), 5.32, accuracy: 1e-6)
        XCTAssertEqual(hs.nativePitchUM(forFilmFormatMM: 16.0), 5.32, accuracy: 1e-6)
        XCTAssertEqual(hs.nativePitchUM(forFilmFormatMM: 60.0), 56_000.0 / 4824.0, accuracy: 1e-6)

        let drum = ScannerProfileSpec.spec(for: .drum)
        XCTAssertEqual(drum.nativePitchUM(forFilmFormatMM: 35.0), 10.0, accuracy: 1e-6)
        XCTAssertEqual(drum.apertureSigmaUM(forFilmFormatMM: 35.0), 2.50, accuracy: 1e-6)
        XCTAssertEqual(drum.apertureSigmaUM(forFilmFormatMM: 60.0), 2.50, accuracy: 1e-6)

        // Stage 6: paper-plane blur projected onto film plane via magnification M = printLongEdgeMM / filmFormatMM
        let enl = EnlargerParams(lensBlurUM: 3.0, paperBlurUM: 20.0, printLongEdgeMM: 150.0)
        let mag35 = 150.0 / 35.0
        XCTAssertEqual(
            enl.effectiveFilmPlaneBlurUM(filmFormatMM: 35.0),
            sqrt(3.0 * 3.0 + (20.0 / mag35) * (20.0 / mag35)),
            accuracy: 1e-9
        )

        // Stage 3: color negative orange mask must produce distinct per-channel base densities (B > G > R)
        let portra = try ProfileRepository.shared.profile(named: "kodak_portra_400")
        let bd = hs.spectralBaseDensity(baseDensity: portra.data.baseDensity, wavelengths: SpectralTables.shared.wavelengths)
        XCTAssertGreaterThan(bd.z, bd.y, "Orange mask base density must be higher in blue than green")
        XCTAssertGreaterThan(bd.y, bd.x, "Orange mask base density must be higher in green than red")
    }

    func testDigitalScanOutputColorSpacesPreserveXYZ() async throws {
        let metal = MetalSimulationBackend.shared
        let input = ImageBuffer(width: 32, height: 32, channels: 3,
                                data: Array(repeating: [Float(0.32), 0.17, 0.09], count: 32 * 32).flatMap { $0 })
        var p = try makeBaseParams(filmFormatMM: 35)
        p.filmRender.grain.active = false
        p.filmRender.halation.active = false
        p.io.outputGamutCompress.algorithm = "off"
        p.scanner.applyProfileDefaults(for: .sp3000)
        p.setDigitalScan(true)
        for gpu in [false, true] where !gpu || metal.isMetalAvailable {
            var xyz = [[Double]]()
            var rgb = [[Double]]()
            for space in ["sRGB", "Display P3"] {
                p.io.outputColorSpace = space
                let out: ImageBuffer
                if gpu {
                    out = try await metal.simulate(image: input, params: p).image
                } else {
                    out = try await SimulationPipeline(params: p).simulate(image: input, params: p).image
                }
                let b = (16 * out.width + 16) * 3
                let pixel = out.data[b..<(b + 3)].map { Double($0) }
                rgb.append(pixel)
                xyz.append(ColorSpace.rgbToXYZ(pixel, colorSpace: space, applyCCTFDecoding: true))
            }
            print("[Scan color] GPU=\(gpu) RGB=\(rgb) XYZ=\(xyz)")
            XCTAssertGreaterThan(abs(rgb[0][0] - rgb[1][0]), 0.002)
            for ch in 0..<3 { XCTAssertEqual(xyz[0][ch], xyz[1][ch], accuracy: 0.001) }
        }
    }

    func testDigitalScanNativeGridResolutionAndFormat() throws {
        let x5 = ScannerProfileSpec.spec(for: .flextightX5)
        let hs = ScannerProfileSpec.spec(for: .hs1800)
        let sp = ScannerProfileSpec.spec(for: .sp3000)
        XCTAssertEqual(x5.nativePitchUM(forFilmFormatMM: 35), 35_000.0 / 8000, accuracy: 1e-9)
        XCTAssertEqual(x5.nativePitchUM(forFilmFormatMM: 60), 25_400.0 / 3200, accuracy: 1e-9)
        XCTAssertEqual(sp.nativePitchUM(forFilmFormatMM: 60), 56_000.0 / 3637, accuracy: 1e-9)
        let width = 384
        var chart = DoubleImage(width: width, height: 1)
        for x in 0..<width {
            chart.data[3 * x] = 0.5 + 0.5 * sin(Double(x) * .pi / 3)
            chart.data[3 * x + 1] = 0.184
        }
        func rms(_ spec: ScannerProfileSpec) throws -> Double {
            let pitch = spec.nativePitchUM(forFilmFormatMM: 35)
            let axis = try XCTUnwrap(ScannerSamplingAxis(length: width, pitchPixels: pitch / 2.1875, circular: false))
            let out = axis.apply(chart, horizontal: true)
            var sum = 0.0
            for x in 0..<width {
                let d = out.data[3 * x] - 0.5
                sum += d * d
                XCTAssertEqual(out.data[3 * x + 1], 0.184, accuracy: 1e-7)
            }
            return sqrt(sum / Double(width))
        }
        let a = try rms(x5), b = try rms(hs)
        print("[Scan grid] X5 pitches=\(x5.nativePitch135UM),\(x5.nativePitchUM(forFilmFormatMM: 60)) µm RMS X5=\(a) HS=\(b)")
        XCTAssertGreaterThan(a, b + 0.03)
        XCTAssertEqual(a, 0.203538, accuracy: 1e-5)
    }

    func testScannerBypassesPrintOnlyWhenLeavingDigitalScan() throws {
        var p = try makeBaseParams()
        p.scanner = ScannerParams(scannerModel: .sp3000)
        let none = ScannerParams().optics
        XCTAssertTrue(p.scanner.isBypassed)
        p.setDigitalScan(true)
        XCTAssertTrue(p.scanner.autoLevels)
        p.scanner.whiteLevelShift = 0.08
        p.scanner.blackLevelShift = -0.03
        let defaults = p.scanner.optics
        XCTAssertNotEqual(defaults, none)
        p.scanner.lensBlurUM = 1.9
        let data = try JSONEncoder().encode(p.scanner)
        p.scanner = try JSONDecoder().decode(ScannerParams.self, from: data)
        XCTAssertEqual(p.scanner.lensBlurUM, 1.9)
        p.setDigitalScan(false)
        XCTAssertFalse(p.io.scanFilm)
        XCTAssertTrue(p.scanner.isBypassed)
        XCTAssertFalse(p.scanner.autoLevels)
        XCTAssertEqual(p.scanner.whiteLevelShift, 0.08)
        XCTAssertEqual(p.scanner.blackLevelShift, -0.03)
        XCTAssertEqual(p.scanner.optics, none)
        XCTAssertEqual(p.defaultScannerOptics, none)
        XCTAssertEqual(p.scanner.scannerModel, .sp3000)

        p.setDigitalScan(true)
        XCTAssertEqual(p.scanner.scannerModel, .sp3000)
        XCTAssertEqual(p.scanner.optics, defaults)
        XCTAssertEqual(p.scanner.whiteLevelShift, 0.08)
        XCTAssertEqual(p.scanner.blackLevelShift, -0.03)
        p.setDigitalScan(false)
        p.scanner.applyProfileDefaults(for: .sp3000)
        p.scanner.lensBlurUM = 1.9
        let selectedPrintScanner = p.scanner
        p.setDigitalScan(false)
        XCTAssertEqual(p.scanner, selectedPrintScanner)
    }

    func testScannerBypassesPrintAfterSlideToNegativeSwitch() throws {
        var p = try makeBaseParams()
        p.film = try ProfileRepository.shared.profile(named: "kodak_ektachrome_100")
        p.setDigitalScan(p.film.isPositive)
        XCTAssertFalse(p.scanner.isBypassed)
        p.film = try ProfileRepository.shared.profile(named: "kodak_portra_400")
        p.setDigitalScan(p.film.isPositive)
        p = ParamsBuilder.digestParams(p)
        XCTAssertFalse(p.io.scanFilm)
        XCTAssertTrue(p.scanner.isBypassed)
        XCTAssertEqual(p.scanner.optics, p.defaultScannerOptics)
    }

    func testDigitalScanEndpointsIntegrateDyeSpectra() throws {
        let spec = ScannerProfileSpec.spec(for: .flextightX5)
        let wavelengths = SpectralTables.shared.wavelengths
        let bands = [spec.spectralBandsNM.r, spec.spectralBandsNM.g, spec.spectralBandsNM.b]
        for stock in ["kodak_portra_400", "kodak_ektachrome_100"] {
            let film = try ProfileRepository.shared.profile(named: stock)
            let endpoints = spec.endpointDensities(film: film)
            let dye = NanMath.nanMaxAxis0(film.data.densityCurves)
            print("[Scan endpoints] \(stock) base=\(endpoints.base) max=\(endpoints.maximum)")
            for ch in 0..<3 {
                var norm = 0.0, clear = 0.0, dense = 0.0
                for (i, wl) in wavelengths.enumerated() {
                    let z = (wl - bands[ch].x) / bands[ch].y
                    let w = exp(-4 * log(2.0) * z * z)
                    norm += w
                    let base = pow(10.0, -film.data.baseDensity[i])
                    if base.isFinite { clear += w * base }
                    var t = base
                    for j in 0..<3 { t *= pow(10.0, -dye[j] * film.data.channelDensity[i][j]) }
                    if t.isFinite { dense += w * t }
                }
                XCTAssertEqual(endpoints.base[ch], -log10(clear / norm), accuracy: 1e-8)
                XCTAssertEqual(endpoints.maximum[ch], -log10(dense / norm), accuracy: 1e-8)
            }
        }
    }

    func testDigitalScanLabColorReferenceAndLuminance() {
        let cases: [[Double]] = [
            [0.231168,0.208016,0.185687,1.4,2.2,1,1.05,-0.004,0.25219442,0.22441027,0.20720452],
            [0.023838,0.043674,0.091251,1.55,2.25,1,1.05,-0.004,0.00261514,0.01730431,0.04351544],
            [0.255937,0.918949,0.788522,1.4,2.2,1,1.2,-0.02,0.3402999,0.83102506,0.90839091],
            [0.028255,0.033357,0.03812,1.55,2.25,0.5,0.9,0.01,0.02801165,0.0311293,0.03306053],
            [1.097778,0.478204,0.680039,1.4,2.2,0,1.05,-0.004,0.98501209,0.56220859,0.55703134],
            [0.020939,0.006379,0.037508,1.55,2.25,1,1.2,-0.02,0,0,0],
            [0.010675,0.00695,0.010005,1.4,2.2,1,1.05,-0.004,0.00579873,0.00357538,0.00397014],
            [0.238475,0.092594,0.169698,1.55,2.25,1,0.9,0.01,0.20394953,0.0819012,0.09119263],
            [0.009631,0.082899,0.009646,1.4,2.2,0.5,1.05,-0.004,0.00870643,0.0636406,0.03931473],
            [0.011061,0.00844,0.009207,1.55,2.25,0,-0.1,0.3,0.29909474,0.29909474,0.29909474],
            [0.826978,0.393808,0.832882,1.4,2.2,1,1.05,-0.004,0.63412224,0.50065402,0.54586716],
            [0.066549,1.062687,0.453305,1.55,2.25,1,1.05,-0.004,0.04728693,0.79504567,0.91512687],
            [1.101027,0.876486,0.610691,1.4,2.2,1,1.2,-0.02,0.8940556,0.82891059,0.76871477],
            [0.091576,0.05894,0.09735,1.55,2.25,0.5,0.9,0.01,0.071071,0.05266666,0.05918449],
            [0.135901,0.330264,0.028958,1.4,2.2,0,1.05,-0.004,0.20744627,0.31145129,0.13427283],
            [0.21446,0.239107,0.187687,1.55,2.25,1,1.2,-0.02,0.27185081,0.29244816,0.26431813],
            [0.027721,0.052065,0.060002,1.4,2.2,1,1.05,-0.004,0.00705584,0.02581284,0.03755093],
            [0.010978,0.057714,0.002765,1.55,2.25,1,0.9,0.01,0.0158838,0.03380603,0.01619725],
            [0.05,0.05,0.05,1.4,2.2,0.5,1.05,-0.004,0.0361511,0.0361511,0.0361511],
            [0,0.3,0.001,1.55,2.25,0,-0.1,0.3,0.27853678,0.27853678,0.27853678]
        ]
        let y = SIMD3(0.2126, 0.7152, 0.0722)
        for row in cases {
            let v = SIMD3(row[0], row[1], row[2])
            func result(_ enabled: Bool) -> SIMD3<Double> {
                ScanningStage.balanceScan(v, tone: (row[3], row[4], row[5]),
                    scale: row[6], offset: row[7], labColor: enabled)
            }
            let rgb = result(true)
            for i in 0..<3 { XCTAssertEqual(rgb[i], row[8+i], accuracy: 1e-6, "\(v)") }
            XCTAssertEqual((rgb * y).sum(), (result(false) * y).sum(), accuracy: 1e-9)
            if v.min() == v.max() { XCTAssertLessThan(rgb.max() - rgb.min(), 0.5 / 255) }
        }
    }

    private var labInput: ImageBuffer {
        ImageBuffer(width: 24, height: 24, channels: 3, data: (0..<576).flatMap { i -> [Float] in
            [0.05 + Float(i % 24) / 35, 0.22, 0.08 + Float(i / 24) / 40]
        })
    }

    func testDigitalScanLabColorParity() async throws {
        let metal = MetalSimulationBackend.shared
        try XCTSkipIf(!metal.isMetalAvailable, "Metal unavailable")
        for model in [ScannerModel.sp3000, .hs1800] {
            var base = try makeBaseParams(filmFormatMM: 35)
            base.io.scanFilm = true
            base.io.outputCCTFEncoding = false
            base.filmRender.grain.active = false
            base.scanner.applyProfileDefaults(for: model)
            for i in 0..<6 {
                var p = base
                switch i {
                case 1: p.scanner.toneContrast = 0
                case 2: p.scanner.toneContrast = 0.5
                case 3: p.scanner.toneContrast = 2
                case 4:
                    p.scanner.whiteLevelShift = 0.08
                    p.scanner.blackLevelShift = -0.03
                case 5:
                    p.enlarger.mFilterShift = -4
                    p.enlarger.yFilterShift = 7
                default: break
                }
                let cpu = try await SimulationPipeline(params: p).simulate(image: labInput, params: p).image.data
                let gpu = try await metal.simulate(image: labInput, params: p).image.data
                XCTAssertEqual(cpu.count, gpu.count)
                XCTAssertTrue(cpu.allSatisfy(\.isFinite) && gpu.allSatisfy(\.isFinite))
                let delta = try XCTUnwrap(zip(cpu, gpu).map { abs($0 - $1) }.max())
                print("Lab color \(model) case \(i) max error \(delta)")
                XCTAssertLessThan(delta, 5e-3)
            }
        }
    }

    func testDigitalScanLabColorExclusions() async throws {
        // Center pixels from the original linear scan, with NR, USM and gamut compression off.
        let cases: [(ScannerModel, String, SIMD3<Float>)] = [
            (.flextightX5, "negative", SIMD3(0.32505214, 0.19421573, 0.38141936)),
            (.drum, "negative", SIMD3(0.36441097, 0.18856163, 0.42101660)),
            (.hs1800, "slide", SIMD3(0.15324153, 0.00049275928, 0.00049275928)),
            (.sp3000, "bw", SIMD3(0.31630570, 0.18172769, 0.41211012)),
            (.hs1800, "paper", SIMD3(0.41490632, 0.25134972, 0.45589635))
        ]
        for (model, mode, expected) in cases {
            var p = try makeBaseParams(filmFormatMM: 35)
            p.io.scanFilm = mode != "paper"
            p.io.outputCCTFEncoding = false
            p.io.outputGamutCompress.algorithm = "off"
            p.filmRender.grain.active = false
            p.scanner.applyProfileDefaults(for: model)
            p.scanner.chromaNREnabled = false
            p.scanner.unsharpMaskEnabled = false
            if mode == "slide" { p.film = try ProfileRepository.shared.profile(named: "kodak_ektachrome_100") }
            if mode == "bw" { p.film.info.channelModel = "bw" }
            let cpu = try await SimulationPipeline(params: p).simulate(image: labInput, params: p).image.data
            let center = (12 * 24 + 12) * 3
            for i in 0..<3 { XCTAssertEqual(cpu[center + i].bitPattern, expected[i].bitPattern, mode) }
        }
    }

    func testDigitalScanAllModelsExportSmokeDeterminismAndGPUCPUParity() async throws {
        let metal = MetalSimulationBackend.shared
        try XCTSkipIf(!metal.isMetalAvailable, "Metal device unavailable")
        let w = 64, h = 64
        var grad = [Float](repeating: 0.0, count: w * h * 3)
        for y in 0..<h {
            let fy = Float(y) / Float(h - 1)
            for x in 0..<w {
                let fx = Float(x) / Float(w - 1)
                let b = (y * w + x) * 3
                grad[b] = 0.05 + 0.75 * fx
                grad[b + 1] = 0.05 + 0.70 * (0.5 * fx + 0.5 * fy)
                grad[b + 2] = 0.05 + 0.65 * fy
            }
        }
        let input = ImageBuffer(width: w, height: h, channels: 3, data: grad)
        for model in ScannerModel.allCases {
            var p = try makeBaseParams(filmFormatMM: 35.0)
            p.io.scanFilm = true
            p.scanner.applyProfileDefaults(for: model)
            let run1 = try await metal.simulate(image: input, params: p).image
            let run2 = try await metal.simulate(image: input, params: p).image
            XCTAssertEqual(run1.data, run2.data, "Digital scan determinism failed for \(model.rawValue)")
            XCTAssertTrue(run1.data.allSatisfy(\.isFinite), "Non-finite output for \(model.rawValue)")

            var noGrain = p
            noGrain.filmRender.grain.active = false
            let gpu = try await metal.simulate(image: input, params: noGrain).image
            let cpu = try await SimulationPipeline(params: noGrain).simulate(image: input, params: noGrain).image
            var maxDiff: Float = 0.0
            for i in 0..<gpu.data.count {
                maxDiff = max(maxDiff, abs(gpu.data[i] - cpu.data[i]))
            }
            XCTAssertLessThan(maxDiff, 5e-3, "Digital scan GPU vs CPU parity failed for \(model.rawValue): \(maxDiff)")
        }

        // Verify positive slide GPU vs CPU parity.
        var slideParams = try ParamsBuilder.createParams(
            filmProfile: "kodak_ektachrome_100",
            printProfile: "kodak_portra_endura"
        )
        slideParams.io.inputColorSpace = "sRGB"
        slideParams.io.inputCCTFDecoding = false
        slideParams.io.outputColorSpace = "sRGB"
        slideParams.io.outputCCTFEncoding = true
        slideParams.io.scanFilm = true
        slideParams.camera.autoExposure = false
        slideParams.filmRender.grain.active = false
        slideParams.scanner.applyProfileDefaults(for: .hs1800)
        slideParams = ParamsBuilder.digestParams(slideParams)
        let slideGPU = try await metal.simulate(image: input, params: slideParams).image
        let slideCPU = try await SimulationPipeline(params: slideParams).simulate(image: input, params: slideParams).image
        var slideMaxDiff: Float = 0.0
        for i in 0..<slideGPU.data.count {
            slideMaxDiff = max(slideMaxDiff, abs(slideGPU.data[i] - slideCPU.data[i]))
        }
        XCTAssertLessThan(slideMaxDiff, 5e-3, "Positive slide digital scan GPU vs CPU parity failed: \(slideMaxDiff)")

        // Exercise downsample_box_2d_kernel (dimension > proxyMaxSide = 256).
        let bw = 300, bh = 300
        var bigGrad = [Float](repeating: 0.0, count: bw * bh * 3)
        for y in 0..<bh {
            let fy = Float(y) / Float(bh - 1)
            for x in 0..<bw {
                let fx = Float(x) / Float(bw - 1)
                let b = (y * bw + x) * 3
                bigGrad[b] = 0.08 + 0.70 * fx
                bigGrad[b + 1] = 0.08 + 0.65 * (0.5 * fx + 0.5 * fy)
                bigGrad[b + 2] = 0.08 + 0.60 * fy
            }
        }
        let bigInput = ImageBuffer(width: bw, height: bh, channels: 3, data: bigGrad)
        var bigParams = try makeBaseParams(filmFormatMM: 35.0)
        bigParams.io.scanFilm = true
        bigParams.filmRender.grain.active = false
        bigParams.scanner.applyProfileDefaults(for: .hs1800)
        let bigGPU = try await metal.simulate(image: bigInput, params: bigParams).image
        let bigCPU = try await SimulationPipeline(params: bigParams).simulate(image: bigInput, params: bigParams).image
        var bigMaxDiff: Float = 0.0
        for i in 0..<bigGPU.data.count {
            bigMaxDiff = max(bigMaxDiff, abs(bigGPU.data[i] - bigCPU.data[i]))
        }
        XCTAssertLessThan(bigMaxDiff, 5e-3, "Downsampled proxy GPU vs CPU parity failed: \(bigMaxDiff)")
    }

    func testTransmittanceMeanDensityShiftFormula() throws {
        XCTAssertEqual(DyeCloudGranularityCalibration.transmittanceMeanDensityShift(varianceOD: 0.0), 0.0, accuracy: 1e-12)
        XCTAssertEqual(DyeCloudGranularityCalibration.transmittanceMeanDensityShift(varianceOD: -0.1), 0.0, accuracy: 1e-12)
        XCTAssertEqual(
            DyeCloudGranularityCalibration.transmittanceMeanDensityShift(varianceOD: 0.09),
            0.5 * log(10.0) * 0.09,
            accuracy: 1e-12
        )
    }

    func testDeterministicAutoBalanceMatchesBetweenCalls() throws {
        let proxy: [Float] = [0.1, 0.12, 0.08, 0.5, 0.55, 0.45, 0.9, 0.92, 0.85]
        let a = ScannerAutoBalance.computeGainOffset(linearRGBProxy: proxy, channelCount: 3, strength: 0.65)
        let b = ScannerAutoBalance.computeGainOffset(linearRGBProxy: proxy, channelCount: 3, strength: 0.65)
        XCTAssertEqual(a.gain, b.gain)
        XCTAssertEqual(a.offset, b.offset)
        XCTAssertEqual(a.offset, SIMD3<Double>(repeating: 0.0))
        // Overexposed proxy (mean ~0.43 > 0.184) pulls gain gently below 1.0 while preserving headroom.
        XCTAssertLessThan(a.gain.y, 1.0)
        XCTAssertGreaterThan(a.gain.y, 0.75)

        let underexposed: [Float] = [0.06, 0.06, 0.06, 0.09, 0.09, 0.09, 0.12, 0.12, 0.12]
        let uRes = ScannerAutoBalance.computeGainOffset(linearRGBProxy: underexposed, channelCount: 3, strength: 0.65)
        XCTAssertGreaterThan(uRes.gain.y, 1.0)

        let zeroStrength = ScannerAutoBalance.computeGainOffset(linearRGBProxy: proxy, channelCount: 3, strength: 0.0)
        XCTAssertEqual(zeroStrength.gain, SIMD3<Double>(repeating: 1.0))
        XCTAssertEqual(zeroStrength.offset, SIMD3<Double>(repeating: 0.0))

        // Properly exposed uniform midgray (0.184) yields identity gain/offset.
        let midgray: [Float] = [0.184, 0.184, 0.184, 0.184, 0.184, 0.184]
        let midRes = ScannerAutoBalance.computeGainOffset(linearRGBProxy: midgray, channelCount: 3, strength: 1.0)
        XCTAssertEqual(midRes.gain.x, 1.0, accuracy: 1e-5)
        XCTAssertEqual(midRes.gain.y, 1.0, accuracy: 1e-5)
        XCTAssertEqual(midRes.gain.z, 1.0, accuracy: 1e-5)
        XCTAssertEqual(midRes.offset, SIMD3<Double>(repeating: 0.0))

        // Symmetric grain noise around 0.184 must not trigger gain explosion.
        let noisyMid: [Float] = [
            0.15, 0.15, 0.15, 0.17, 0.17, 0.17, 0.184, 0.184, 0.184,
            0.20, 0.20, 0.20, 0.22, 0.22, 0.22
        ]
        let noisyRes = ScannerAutoBalance.computeGainOffset(linearRGBProxy: noisyMid, channelCount: 3, strength: 0.65)
        XCTAssertEqual(noisyRes.gain.y, 1.0, accuracy: 0.05)
        XCTAssertEqual(noisyRes.offset, SIMD3<Double>(repeating: 0.0))

        let withNonFinite: [Float] = [.nan, .infinity, -.infinity, 0.1, 0.12, 0.08, 0.9, 0.92, 0.85]
        let nfRes = ScannerAutoBalance.computeGainOffset(linearRGBProxy: withNonFinite, channelCount: 3, strength: 0.65)
        XCTAssertTrue(nfRes.gain.x.isFinite && nfRes.gain.y.isFinite && nfRes.gain.z.isFinite)
        XCTAssertTrue(nfRes.offset.x.isFinite && nfRes.offset.y.isFinite && nfRes.offset.z.isFinite)
    }

    func testDyeCloudRecipeRoundTrip() throws {
        let grain = GrainParams()
        let data = try JSONEncoder().encode(grain)
        let decoded = try JSONDecoder().decode(GrainParams.self, from: data)
        XCTAssertEqual(decoded.model, .dyeCloud)
        XCTAssertEqual(decoded, grain)
    }

    func testDyeCloudDeterminism() async throws {
        let metal = MetalSimulationBackend.shared
        try XCTSkipIf(!metal.isMetalAvailable, "Metal device unavailable")

        let input = makeUniformImage(width: 256, height: 256, value: 0.18)
        let params = try makeBaseParams(filmFormatMM: 16.0)

        let run1 = try await metal.simulate(image: input, params: params).image
        let run2 = try await metal.simulate(image: input, params: params).image

        var maxDiff: Float = 0.0
        for i in 0..<run1.data.count {
            XCTAssertTrue(run1.data[i].isFinite)
            maxDiff = max(maxDiff, abs(run1.data[i] - run2.data[i]))
        }
        XCTAssertEqual(maxDiff, 0.0, "Dye cloud grain must be bit-deterministic across runs")
    }

    func testDyeCloudResolutionInvarianceAndBrightHighlightGrain() async throws {
        let metal = MetalSimulationBackend.shared
        try XCTSkipIf(!metal.isMetalAvailable, "Metal device unavailable")
        let engine = try MetalEngine()

        // Resolution invariance is checked on the film density right after grain, with a 48 µm
        // circular aperture. The final sRGB output is not used: a near-black uniform patch sits on
        // the steep low end of the sRGB curve, where tiny mean shifts dominate the RMS.
        // 7.8125 µm/px: L0 explicit + L1–L4 Gaussian limit; 3.90625 µm/px: L0–L3 explicit.
        let profile = try ProfileRepository.shared.profile(named: "kodak_portra_400")
        let grain = GrainParams()
        for deltaD in [Float(0.25), Float(1.0)] {
            let patch78 = try engine.renderDyeCloudDensityPatch(
                profile: profile,
                grain: grain,
                densityLevel: deltaD,
                pixelSizeUM: 7.8125,
                width: 1024,
                height: 1024,
                seedSalt: 61
            )
            let patch39 = try engine.renderDyeCloudDensityPatch(
                profile: profile,
                grain: grain,
                densityLevel: deltaD,
                pixelSizeUM: 3.90625,
                width: 1024,
                height: 1024,
                seedSalt: 61
            )
            // Downsample the 3.90625 µm/px patch by exact 2×2 box average to 7.8125 µm/px so both
            // pitches are measured through the identical 29-pixel 48 µm aperture without binary-disk
            // area quantization bias (1770 vs 1846 µm²).
            let patch39At78 = downsample2x2Box(patch39)
            let rms78 = circular48umDensityStats(patch78, pixelSizeUM: 7.8125).channelRMS
            let rms39At78 = circular48umDensityStats(patch39At78, pixelSizeUM: 7.8125).channelRMS
            for ch in 0..<3 {
                XCTAssertGreaterThan(rms78[ch], 1e-4, "Dye cloud grain RMS must be non-zero")
                let relDiff = abs(rms78[ch] - rms39At78[ch]) / max(rms78[ch], rms39At78[ch])
                XCTAssertLessThanOrEqual(
                    relDiff,
                    0.05,
                    "48 µm grain RMS drift ΔD=\(deltaD) ch[\(ch)]: 7.81 µm/px \(rms78[ch]) vs 3.91->7.81 µm/px \(rms39At78[ch]) (\(relDiff * 100)% > 5%)"
                )
            }
        }

        let filmFormatMM = 4.0
        let params = try makeBaseParams(filmFormatMM: filmFormatMM)
        let pitchLow = filmFormatMM * 1000.0 / 512.0
        let apertureSigmaUM = 24.0

        // Bright uniform area must still retain visible grain (not collapsed to ~0 by saturation).
        let brightInput = makeUniformImage(width: 512, height: 512, value: 0.80)
        let brightOut = try await metal.simulate(image: brightInput, params: params).image
        let brightRMS = physicalApertureLuminanceRMS(brightOut, pixelSizeUM: pitchLow, apertureSigmaUM: apertureSigmaUM)
        XCTAssertGreaterThan(
            brightRMS,
            0.0005,
            "Bright uniform area should retain visible dye-cloud grain (got RMS \(brightRMS))"
        )
    }

    func testFilmGranularityTableCompletenessAndCitations() throws {
        let filmProfiles = ProfileRepository.shared.filmProfiles
        XCTAssertEqual(filmProfiles.count, 20, "Expected 20 bundled filming stocks")

        for profile in filmProfiles {
            let stock = profile.info.stock
            let spec = try XCTUnwrap(
                FilmGranularityTable.entries[stock],
                "Missing FilmGranularityTable entry for filming stock '\(stock)'"
            )
            XCTAssertEqual(spec.stock, stock)
            XCTAssertGreaterThan(spec.rms48UM, 0.0)
            XCTAssertEqual(spec.apertureDiameterUM, 48.0, accuracy: 1e-9)
            XCTAssertTrue(spec.isDiffuse)
            XCTAssertTrue(spec.citation.contains("https://"), "Citation for '\(stock)' must include source URL")
            let rgb = try XCTUnwrap(spec.rms48UMRGB, "Expected per-channel rms48UMRGB for '\(stock)'")
            XCTAssertTrue(rgb.x.isFinite && rgb.y.isFinite && rgb.z.isFinite)
            XCTAssertNotEqual(spec.rgbDataSource, .none)
            let w = DyeCloudGranularityCalibration.visualWeights
            let visComb = sqrt(
                (w.x * rgb.x) * (w.x * rgb.x)
                + (w.y * rgb.y) * (w.y * rgb.y)
                + (w.z * rgb.z) * (w.z * rgb.z)
            )
            XCTAssertEqual(visComb, spec.rms48UM, accuracy: 0.02, "CIE-Y combination of rms48UMRGB must preserve visual rms48UM for '\(stock)'")
        }

        // Verify published scalar RMS stocks (7 stocks)
        XCTAssertEqual(FilmGranularityTable.spec(forStock: "fujifilm_c200").rms48UM, 4.0, accuracy: 1e-9)
        XCTAssertFalse(FilmGranularityTable.spec(forStock: "fujifilm_c200").isFallback)
        XCTAssertEqual(FilmGranularityTable.spec(forStock: "fujifilm_pro_400h").rms48UM, 4.0, accuracy: 1e-9)
        XCTAssertFalse(FilmGranularityTable.spec(forStock: "fujifilm_pro_400h").isFallback)
        XCTAssertEqual(FilmGranularityTable.spec(forStock: "fujifilm_xtra_400").rms48UM, 4.0, accuracy: 1e-9)
        XCTAssertFalse(FilmGranularityTable.spec(forStock: "fujifilm_xtra_400").isFallback)
        XCTAssertEqual(FilmGranularityTable.spec(forStock: "fujifilm_provia_100f").rms48UM, 8.0, accuracy: 1e-9)
        XCTAssertFalse(FilmGranularityTable.spec(forStock: "fujifilm_provia_100f").isFallback)
        XCTAssertEqual(FilmGranularityTable.spec(forStock: "fujifilm_velvia_100").rms48UM, 8.0, accuracy: 1e-9)
        XCTAssertFalse(FilmGranularityTable.spec(forStock: "fujifilm_velvia_100").isFallback)
        XCTAssertEqual(FilmGranularityTable.spec(forStock: "kodak_ektachrome_100").rms48UM, 8.0, accuracy: 1e-9)
        XCTAssertFalse(FilmGranularityTable.spec(forStock: "kodak_ektachrome_100").isFallback)
        XCTAssertEqual(FilmGranularityTable.spec(forStock: "kodak_kodachrome_64").rms48UM, 10.0, accuracy: 1e-9)
        XCTAssertFalse(FilmGranularityTable.spec(forStock: "kodak_kodachrome_64").isFallback)

        // Verify digitized Status M RMS curve stocks (5 cine stocks)
        let vision50d = FilmGranularityTable.spec(forStock: "kodak_vision3_50d")
        XCTAssertEqual(vision50d.dataSource, .digitizedCurveRMS)
        XCTAssertFalse(vision50d.isFallback)
        XCTAssertEqual(vision50d.rms48UM, 3.46, accuracy: 1e-9)
        XCTAssertEqual(vision50d.rms48UMRGB?.x ?? 0.0, 4.57, accuracy: 1e-9)
        XCTAssertEqual(vision50d.rms48UMRGB?.y ?? 0.0, 4.56, accuracy: 1e-9)
        XCTAssertEqual(vision50d.rms48UMRGB?.z ?? 0.0, 8.33, accuracy: 1e-9)

        let vision200t = FilmGranularityTable.spec(forStock: "kodak_vision3_200t")
        XCTAssertEqual(vision200t.dataSource, .digitizedCurveRMS)
        XCTAssertFalse(vision200t.isFallback)
        XCTAssertEqual(vision200t.rms48UM, 4.82, accuracy: 1e-9)
        XCTAssertEqual(vision200t.rms48UMRGB?.x ?? 0.0, 5.20, accuracy: 1e-9)
        XCTAssertEqual(vision200t.rms48UMRGB?.y ?? 0.0, 6.37, accuracy: 1e-9)
        XCTAssertEqual(vision200t.rms48UMRGB?.z ?? 0.0, 15.39, accuracy: 1e-9)
        XCTAssertEqual(vision200t.rgbDataSource, .digitizedCurveRGB)

        let vision250d = FilmGranularityTable.spec(forStock: "kodak_vision3_250d")
        XCTAssertEqual(vision250d.dataSource, .digitizedCurveRMS)
        XCTAssertFalse(vision250d.isFallback)
        XCTAssertEqual(vision250d.rms48UM, 4.78, accuracy: 1e-9)

        let vision500t = FilmGranularityTable.spec(forStock: "kodak_vision3_500t")
        XCTAssertEqual(vision500t.dataSource, .digitizedCurveRMS)
        XCTAssertFalse(vision500t.isFallback)
        XCTAssertEqual(vision500t.rms48UM, 5.45, accuracy: 1e-9)

        let verita200d = FilmGranularityTable.spec(forStock: "kodak_verita_200d")
        XCTAssertEqual(verita200d.dataSource, .digitizedCurveRMS)
        XCTAssertFalse(verita200d.isFallback)
        XCTAssertEqual(verita200d.rms48UM, 5.21, accuracy: 1e-9)

        // Verify estimated provenance and strict PGI monotonicity for the 6 PGI-only still C-41 stocks
        let expectedPGIEstimates: [(String, Double)] = [
            ("kodak_ektar_100", 2.4),
            ("kodak_portra_160", 3.1),
            ("kodak_portra_400", 3.9),
            ("kodak_gold_200", 4.5),
            ("kodak_ultramax_400", 4.7),
            ("kodak_portra_800", 5.0),
        ]
        var prevRMS = 0.0
        for (pgiStock, expectedRMS) in expectedPGIEstimates {
            let s = FilmGranularityTable.spec(forStock: pgiStock)
            XCTAssertEqual(s.dataSource, .estimatedFromPGI)
            XCTAssertTrue(s.isEstimated)
            XCTAssertFalse(s.isFallback)
            XCTAssertEqual(s.rms48UM, expectedRMS, accuracy: 1e-9)
            XCTAssertGreaterThan(s.rms48UM, prevRMS, "PGI monotonicity violated at '\(pgiStock)'")
            prevRMS = s.rms48UM
        }

        // Verify estimated push-processed Portra 800 variants
        let p800Push1 = FilmGranularityTable.spec(forStock: "kodak_portra_800_push1")
        XCTAssertEqual(p800Push1.dataSource, .estimatedPush)
        XCTAssertTrue(p800Push1.isEstimated)
        XCTAssertFalse(p800Push1.isFallback)
        XCTAssertEqual(p800Push1.rms48UM, 5.6, accuracy: 1e-9)

        let p800Push2 = FilmGranularityTable.spec(forStock: "kodak_portra_800_push2")
        XCTAssertEqual(p800Push2.dataSource, .estimatedPush)
        XCTAssertTrue(p800Push2.isEstimated)
        XCTAssertFalse(p800Push2.isFallback)
        XCTAssertEqual(p800Push2.rms48UM, 6.4, accuracy: 1e-9)
        XCTAssertGreaterThan(p800Push1.rms48UM, prevRMS)
        XCTAssertGreaterThan(p800Push2.rms48UM, p800Push1.rms48UM)

        // Unknown stock still falls back to generic baseline RMS = 4
        let unknown = FilmGranularityTable.spec(forStock: "unknown_custom_stock")
        XCTAssertEqual(unknown.dataSource, .fallbackDefault)
        XCTAssertTrue(unknown.isFallback)
        XCTAssertFalse(unknown.isEstimated)
        XCTAssertEqual(unknown.rms48UM, 4.0, accuracy: 1e-9)
    }

    func testDyeCloudAnalyticalCalibrationAndCellLambdaInvariance() throws {
        // Selwyn limit: as sigma -> 0, T(sigma, 24 um) -> 1 / (pi * 24^2)
        let selwyn = 1.0 / (Double.pi * 24.0 * 24.0)
        XCTAssertEqual(
            DyeCloudGranularityCalibration.circularApertureTransfer(sigmaUM: 0.0, apertureRadiusUM: 24.0),
            selwyn,
            accuracy: 1e-12
        )
        let tMid = DyeCloudGranularityCalibration.circularApertureTransfer(sigmaUM: 4.246609, apertureRadiusUM: 24.0)
        XCTAssertEqual(tMid, 4.431606e-4, accuracy: 1e-8)

        let profile = try ProfileRepository.shared.profile(named: "fujifilm_provia_100f")
        let minCol = NanMath.nanMinAxis0(profile.data.densityCurves)
        let normalizedCurves = profile.data.densityCurves.map { [$0[0] - minCol.x, $0[1] - minCol.y, $0[2] - minCol.z] }
        var grain = GrainParams()

        let cal8 = DyeCloudGranularityCalibration.calibrate(
            stock: profile.info.stock,
            grain: grain,
            normalizedCurves: normalizedCurves,
            targetCellLambda: 8.0
        )
        let cal16 = DyeCloudGranularityCalibration.calibrate(
            stock: profile.info.stock,
            grain: grain,
            normalizedCurves: normalizedCurves,
            targetCellLambda: 16.0
        )
        let calFrac = DyeCloudGranularityCalibration.calibrate(
            stock: profile.info.stock,
            grain: grain,
            normalizedCurves: normalizedCurves,
            targetCellLambda: 8.3
        )

        XCTAssertEqual(cal8.layers.count, 5)
        XCTAssertEqual(cal16.targetRMS48OD, 0.008, accuracy: 1e-12)
        for sl in 0..<5 {
            for ch in 0..<3 {
                XCTAssertEqual(cal8.layers[sl].calibratedVarianceDensity[ch], cal16.layers[sl].calibratedVarianceDensity[ch], accuracy: 1e-12)
                XCTAssertEqual(calFrac.layers[sl].cellLambda[ch], 8.0, accuracy: 1e-12)
                XCTAssertEqual(calFrac.layers[sl].calibratedVarianceDensity[ch], cal8.layers[sl].calibratedVarianceDensity[ch], accuracy: 1e-12)
                XCTAssertEqual(calFrac.layers[sl].eventMass[ch], cal8.layers[sl].eventMass[ch], accuracy: 1e-12)
            }
        }

        // Exact mean density conservation: sum_l capWidth_l == dMaxTotal for all channels
        let dMax = NanMath.nanMaxAxis0(normalizedCurves)
        var sumCap = SIMD3<Double>.zero
        for layer in cal8.layers { sumCap += layer.capWidth }
        XCTAssertEqual(sumCap.x, dMax.x, accuracy: 1e-12)
        XCTAssertEqual(sumCap.y, dMax.y, accuracy: 1e-12)
        XCTAssertEqual(sumCap.z, dMax.z, accuracy: 1e-12)

        // Zero particle area cleanly disables grain
        grain.agxParticleAreaUM2 = 0.0
        let calZero = DyeCloudGranularityCalibration.calibrate(
            stock: profile.info.stock,
            grain: grain,
            normalizedCurves: normalizedCurves
        )
        XCTAssertEqual(calZero.varianceScale, 0.0, accuracy: 1e-15)
        XCTAssertEqual(calZero.varianceScalePerChannel.x, 0.0, accuracy: 1e-15)
        XCTAssertEqual(calZero.varianceScalePerChannel.y, 0.0, accuracy: 1e-15)
        XCTAssertEqual(calZero.varianceScalePerChannel.z, 0.0, accuracy: 1e-15)

        // Digitized Status M per-channel calibration: VISION3 500T and 200T (B recovered from
        // Kodak H-1-5213t p.4 vector PDF) both have distinct R/G/B variance scales.
        grain.agxParticleAreaUM2 = DyeCloudGranularityCalibration.defaultAgxParticleAreaUM2
        let v500t = try ProfileRepository.shared.profile(named: "kodak_vision3_500t")
        let v500tMin = NanMath.nanMinAxis0(v500t.data.densityCurves)
        let v500tNorm = v500t.data.densityCurves.map { [$0[0] - v500tMin.x, $0[1] - v500tMin.y, $0[2] - v500tMin.z] }
        let cal500t = DyeCloudGranularityCalibration.calibrate(
            stock: v500t.info.stock,
            grain: grain,
            normalizedCurves: v500tNorm
        )
        XCTAssertGreaterThan(cal500t.varianceScalePerChannel.x, 0.0)
        XCTAssertGreaterThan(cal500t.varianceScalePerChannel.y, 0.0)
        XCTAssertGreaterThan(cal500t.varianceScalePerChannel.z, 0.0)
        XCTAssertNotEqual(cal500t.varianceScalePerChannel.y, cal500t.varianceScalePerChannel.z)

        let v200t = try ProfileRepository.shared.profile(named: "kodak_vision3_200t")
        let v200tMin = NanMath.nanMinAxis0(v200t.data.densityCurves)
        let v200tNorm = v200t.data.densityCurves.map { [$0[0] - v200tMin.x, $0[1] - v200tMin.y, $0[2] - v200tMin.z] }
        let cal200t = DyeCloudGranularityCalibration.calibrate(
            stock: v200t.info.stock,
            grain: grain,
            normalizedCurves: v200tNorm
        )
        XCTAssertGreaterThan(cal200t.varianceScalePerChannel.x, 0.0)
        XCTAssertGreaterThan(cal200t.varianceScalePerChannel.y, 0.0)
        XCTAssertGreaterThan(cal200t.varianceScalePerChannel.z, cal200t.varianceScalePerChannel.y)
    }

    /// Exact 2×2 box-average downsampling of a 3-channel density patch.
    private func downsample2x2Box(_ buffer: ImageBuffer) -> ImageBuffer {
        let outW = buffer.width / 2
        let outH = buffer.height / 2
        var out = [Float](repeating: 0.0, count: outW * outH * 3)
        let inW = buffer.width
        for y in 0..<outH {
            let y0 = 2 * y
            let y1 = y0 + 1
            for x in 0..<outW {
                let x0 = 2 * x
                let x1 = x0 + 1
                let i00 = (y0 * inW + x0) * 3
                let i10 = (y0 * inW + x1) * 3
                let i01 = (y1 * inW + x0) * 3
                let i11 = (y1 * inW + x1) * 3
                let dst = (y * outW + x) * 3
                for c in 0..<3 {
                    out[dst + c] = 0.25 * (
                        buffer.data[i00 + c] + buffer.data[i10 + c]
                        + buffer.data[i01 + c] + buffer.data[i11 + c]
                    )
                }
            }
        }
        return ImageBuffer(width: outW, height: outH, channels: 3, data: out)
    }

    /// Computes mean and RMS of CIE-Y visual diffuse density and per-channel R/G/B density
    /// filtered through a physical circular microdensitometer aperture of diameter `diameterUM`
    /// (default 48 µm) by integrating linear transmittance `T = 10^(-D)` over the disk and taking
    /// `D_ap = -log10(mean(T))` per ISO 5-2 / ANSI PH2.19.
    private func circular48umDensityStats(
        _ densityPatch: ImageBuffer,
        pixelSizeUM: Double,
        diameterUM: Double = 48.0
    ) -> (mean: Double, rms: Double, channelRMS: SIMD3<Double>) {
        let w = densityPatch.width
        let h = densityPatch.height
        let weights = DyeCloudGranularityCalibration.visualWeights
        var tR = [Double](repeating: 0.0, count: w * h)
        var tG = [Double](repeating: 0.0, count: w * h)
        var tB = [Double](repeating: 0.0, count: w * h)
        for i in 0..<(w * h) {
            let b = i * 3
            tR[i] = pow(10.0, -Double(densityPatch.data[b]))
            tG[i] = pow(10.0, -Double(densityPatch.data[b + 1]))
            tB[i] = pow(10.0, -Double(densityPatch.data[b + 2]))
        }

        let radiusUM = 0.5 * diameterUM
        let radPx = Int(ceil(radiusUM / pixelSizeUM))
        var offsets: [(dx: Int, dy: Int)] = []
        for dy in -radPx...radPx {
            for dx in -radPx...radPx {
                let rx = Double(dx) * pixelSizeUM
                let ry = Double(dy) * pixelSizeUM
                if rx * rx + ry * ry <= radiusUM * radiusUM {
                    offsets.append((dx, dy))
                }
            }
        }
        let invCount = 1.0 / Double(max(offsets.count, 1))

        let margin = max(radPx + 8, 24)
        let cap = max(0, (w - 2 * margin) * (h - 2 * margin))
        var filteredVis: [Double] = []
        var filteredR: [Double] = []
        var filteredG: [Double] = []
        var filteredB: [Double] = []
        filteredVis.reserveCapacity(cap)
        filteredR.reserveCapacity(cap)
        filteredG.reserveCapacity(cap)
        filteredB.reserveCapacity(cap)
        for y in margin..<(h - margin) {
            for x in margin..<(w - margin) {
                var sumTR = 0.0
                var sumTG = 0.0
                var sumTB = 0.0
                for off in offsets {
                    let idx = (y + off.dy) * w + (x + off.dx)
                    sumTR += tR[idx]
                    sumTG += tG[idx]
                    sumTB += tB[idx]
                }
                let dR = -log10(max(sumTR * invCount, 1e-12))
                let dG = -log10(max(sumTG * invCount, 1e-12))
                let dB = -log10(max(sumTB * invCount, 1e-12))
                filteredR.append(dR)
                filteredG.append(dG)
                filteredB.append(dB)
                filteredVis.append(weights.x * dR + weights.y * dG + weights.z * dB)
            }
        }
        guard !filteredVis.isEmpty else { return (0.0, 0.0, .zero) }
        func stats(_ arr: [Double]) -> (mean: Double, rms: Double) {
            let m = arr.reduce(0.0, +) / Double(arr.count)
            let v = arr.reduce(0.0) { acc, val in
                let d = val - m
                return acc + d * d
            }
            return (m, sqrt(v / Double(arr.count)))
        }
        let sVis = stats(filteredVis)
        let sR = stats(filteredR)
        let sG = stats(filteredG)
        let sB = stats(filteredB)
        return (sVis.mean, sVis.rms, SIMD3<Double>(sR.rms, sG.rms, sB.rms))
    }

    func testDyeCloudPerStock48umRMSCalibration() throws {
        let metal = MetalSimulationBackend.shared
        try XCTSkipIf(!metal.isMetalAvailable, "Metal device unavailable")
        let engine = try MetalEngine()

        let stocksToVerify = [
            "fujifilm_pro_400h",       // Published scalar RMS = 4 (0.004 OD, negative, +1.0 above D-min)
            "fujifilm_provia_100f",    // Published scalar RMS = 8 (0.008 OD, positive, +1.0 above D-min)
            "kodak_kodachrome_64",     // Published scalar RMS = 10 (0.010 OD, positive, gross 1.0)
            "kodak_vision3_50d",       // Digitized Status M curves: R=4.57, G=4.56, B=8.33 (visual 3.46)
            "kodak_vision3_200t",      // Digitized Status M curves: R=5.20, G=6.37, B=15.39 (visual 4.82)
            "kodak_vision3_500t",      // Digitized Status M curves: R=6.39, G=7.12, B=19.26 (visual 5.45)
            "kodak_verita_200d",       // Digitized Status M vector curves: R=7.47, G=6.69, B=18.36 (visual 5.21)
            "kodak_ektar_100",         // Estimated from PGI (<25, 8x10=38): RMS = 2.4
            "kodak_portra_400",        // Estimated from PGI (37): RMS = 3.9
            "kodak_portra_800_push2",  // Estimated push +2: RMS = 6.4
        ]

        let grain = GrainParams()

        let pixelSizeUM = 6.0 // 512 px = 3072 µm patch (~64 aperture diameters across)
        for stock in stocksToVerify {
            let profile = try ProfileRepository.shared.profile(named: stock)
            let spec = FilmGranularityTable.spec(forStock: stock)
            let dRef = Float(spec.referenceDensity.normalizedDensity(dMin: grain.densityMin.y))

            let patch = try engine.renderDyeCloudDensityPatch(
                profile: profile,
                grain: grain,
                densityLevel: dRef,
                pixelSizeUM: pixelSizeUM,
                width: 512,
                height: 512,
                seedSalt: 42
            )
            let stats = circular48umDensityStats(patch, pixelSizeUM: pixelSizeUM)
            let targetRMS = spec.targetRMSOD
            let rgbStr: String
            if let rgbRMS = spec.rms48UMRGB {
                rgbStr = String(
                    format: "R=%.5f/%.5f G=%.5f/%.5f B=%.5f/%.5f",
                    stats.channelRMS.x, rgbRMS.x * 0.001,
                    stats.channelRMS.y, rgbRMS.y * 0.001,
                    stats.channelRMS.z, rgbRMS.z * 0.001
                )
            } else {
                rgbStr = "no-rgb-spec"
            }
            print(String(format: "[48umRMS] %-22s mean=%.5f/%.5f vis=%.5f/%.5f %@", (stock as NSString).utf8String!, stats.mean, Double(dRef), stats.rms, targetRMS, rgbStr))

            XCTAssertEqual(
                stats.mean,
                Double(dRef),
                accuracy: 0.002,
                "Mean density shifted for '\(stock)': got \(stats.mean), expected \(dRef)"
            )
            let relErr = abs(stats.rms - targetRMS) / targetRMS
            XCTAssertLessThanOrEqual(
                relErr,
                0.12,
                "48 µm circular-aperture visual RMS mismatch for '\(stock)': got \(stats.rms) OD, target \(targetRMS) OD (relErr \(relErr * 100)%)"
            )
            if let rgbRMS = spec.rms48UMRGB {
                for ch in 0..<3 where rgbRMS[ch].isFinite {
                    let targetChOD = rgbRMS[ch] * 0.001
                    let chRelErr = abs(stats.channelRMS[ch] - targetChOD) / targetChOD
                    XCTAssertLessThanOrEqual(
                        chRelErr,
                        0.12,
                        "48 µm circular-aperture Status M ch[\(ch)] RMS mismatch for '\(stock)': got \(stats.channelRMS[ch]) OD, target \(targetChOD) OD (relErr \(chRelErr * 100)%)"
                    )
                }
            }
        }
    }

    /// Verifies Selwyn's law S = σ(D)√(2A) remains nearly constant down to small scanning
    /// apertures (Higgins & Stultz 1959: 7.5–384 µm) both analytically and on a GPU density patch.
    func testDyeCloudSelwynLawAcrossSub48UMApertures() throws {
        let fwhmToSigma = 1.0 / sqrt(8.0 * log(2.0))
        let sigmas = DyeCloudGranularityCalibration.sublayerFWHMUMRGB.map { $0.y * fwhmToSigma }
        let layerWeights = (0..<5).map {
            DyeCloudGranularityCalibration.sublayerFractions[$0].y * DyeCloudGranularityCalibration.sublayerAreaWeights[$0].y
        }

        func analyticalSelwynRatio(diameterUM: Double) -> Double {
            let r = 0.5 * diameterUM
            var num = 0.0
            var den = 0.0
            for (sl, sigma) in sigmas.enumerated() {
                let w = layerWeights[sl]
                num += w * DyeCloudGranularityCalibration.circularApertureTransfer(sigmaUM: sigma, apertureRadiusUM: r)
                den += w * DyeCloudGranularityCalibration.circularApertureTransfer(sigmaUM: sigma, apertureRadiusUM: 24.0)
            }
            return sqrt(num / den) * (diameterUM / 48.0)
        }

        XCTAssertGreaterThanOrEqual(analyticalSelwynRatio(diameterUM: 7.5), 0.78)
        XCTAssertGreaterThanOrEqual(analyticalSelwynRatio(diameterUM: 12.0), 0.85)
        XCTAssertGreaterThanOrEqual(analyticalSelwynRatio(diameterUM: 24.0), 0.94)
        XCTAssertEqual(analyticalSelwynRatio(diameterUM: 48.0), 1.0, accuracy: 1e-12)

        let metal = MetalSimulationBackend.shared
        try XCTSkipIf(!metal.isMetalAvailable, "Metal device unavailable")
        let engine = try MetalEngine()

        let stock = "kodak_portra_400"
        let profile = try ProfileRepository.shared.profile(named: stock)
        let spec = FilmGranularityTable.spec(forStock: stock)
        let grain = GrainParams()
        let dRef = Float(spec.referenceDensity.normalizedDensity(dMin: grain.densityMin.y))

        let pixelSizeUM = 4.0
        let patch = try engine.renderDyeCloudDensityPatch(
            profile: profile,
            grain: grain,
            densityLevel: dRef,
            pixelSizeUM: pixelSizeUM,
            width: 512,
            height: 512,
            seedSalt: 101
        )

        let stats12 = circular48umDensityStats(patch, pixelSizeUM: pixelSizeUM, diameterUM: 12.0)
        let stats24 = circular48umDensityStats(patch, pixelSizeUM: pixelSizeUM, diameterUM: 24.0)
        let stats48 = circular48umDensityStats(patch, pixelSizeUM: pixelSizeUM, diameterUM: 48.0)

        let relErr48 = abs(stats48.rms - spec.targetRMSOD) / spec.targetRMSOD
        XCTAssertLessThanOrEqual(
            relErr48,
            0.15,
            "48 µm RMS mismatch at 4 µm/px: got \(stats48.rms), target \(spec.targetRMSOD)"
        )

        // With spatial DIR (σ_L = 5.074 µm), low-frequency (48 µm) fluctuations are suppressed
        // more strongly than high-frequency (12–24 µm) fluctuations (Konica 1993 high-frequency
        // retention), raising S(12 µm)/S(48 µm) to ~1.44 and S(24 µm)/S(48 µm) to ~1.18 at ΔD=1.0.
        let s12Over48 = (stats12.rms * 12.0) / max(stats48.rms * 48.0, 1e-12)
        let s24Over48 = (stats24.rms * 24.0) / max(stats48.rms * 48.0, 1e-12)
        XCTAssertGreaterThanOrEqual(s12Over48, 1.10, "Selwyn S(12 µm)/S(48 µm) too low: \(s12Over48)")
        XCTAssertLessThanOrEqual(s12Over48, 1.75, "Selwyn S(12 µm)/S(48 µm) too high: \(s12Over48)")
        XCTAssertGreaterThanOrEqual(s24Over48, 1.00, "Selwyn S(24 µm)/S(48 µm) too low: \(s24Over48)")
        XCTAssertLessThanOrEqual(s24Over48, 1.40, "Selwyn S(24 µm)/S(48 µm) too high: \(s24Over48)")
    }

    /// Verifies that the 2D power spectrum of a flat-field dye-cloud density patch at 4 µm/px
    /// is isotropic (axial/off-axis ratio near 1) and exhibits no spurious axial peaks from
    /// separable cutoff discontinuities or strip seams.
    func testDyeCloudFlatField2DPowerSpectrumIsotropyAndNoAxialPeaks() throws {
        let metal = MetalSimulationBackend.shared
        try XCTSkipIf(!metal.isMetalAvailable, "Metal device unavailable")
        let engine = try MetalEngine()

        let stock = "kodak_portra_400"
        let profile = try ProfileRepository.shared.profile(named: stock)
        let spec = FilmGranularityTable.spec(forStock: stock)
        let grain = GrainParams()
        let dRef = Float(spec.referenceDensity.normalizedDensity(dMin: grain.densityMin.y))

        let n = 256
        let log2N = vDSP_Length(8)
        let count = n * n
        guard let fftSetup = vDSP_create_fftsetupD(log2N, FFTRadix(kFFTRadix2)) else {
            XCTFail("Failed to create vDSP 2D FFT setup")
            return
        }
        defer { vDSP_destroy_fftsetupD(fftSetup) }

        var hann = [Double](repeating: 0.0, count: n)
        for i in 0..<n {
            hann[i] = 0.5 * (1.0 - cos(2.0 * Double.pi * Double(i) / Double(n - 1)))
        }

        let weights = DyeCloudGranularityCalibration.visualWeights
        let seeds: [UInt32] = [11, 23, 37, 53]
        var avgPower = [Double](repeating: 0.0, count: count)
        var re = [Double](repeating: 0.0, count: count)
        var im = [Double](repeating: 0.0, count: count)

        for seed in seeds {
            let patch = try engine.renderDyeCloudDensityPatch(
                profile: profile,
                grain: grain,
                densityLevel: dRef,
                pixelSizeUM: 4.0,
                width: n,
                height: n,
                seedSalt: seed
            )
            var mean = 0.0
            for i in 0..<count {
                let b = i * 3
                let v = weights.x * Double(patch.data[b])
                    + weights.y * Double(patch.data[b + 1])
                    + weights.z * Double(patch.data[b + 2])
                re[i] = v
                mean += v
            }
            mean /= Double(count)
            for y in 0..<n {
                let wy = hann[y]
                let row = y * n
                for x in 0..<n {
                    re[row + x] = (re[row + x] - mean) * wy * hann[x]
                    im[row + x] = 0.0
                }
            }
            re.withUnsafeMutableBufferPointer { rPtr in
                im.withUnsafeMutableBufferPointer { iPtr in
                    var split = DSPDoubleSplitComplex(realp: rPtr.baseAddress!, imagp: iPtr.baseAddress!)
                    vDSP_fft2d_zipD(fftSetup, &split, 1, 0, log2N, log2N, FFTDirection(kFFTDirection_Forward))
                }
            }
            for i in 0..<count {
                avgPower[i] += (re[i] * re[i] + im[i] * im[i]) / Double(seeds.count)
            }
        }

        var axialSum = 0.0
        var axialCount = 0
        var offAxisSum = 0.0
        var offAxisCount = 0

        let ringCount = 6 // [0.10, 0.40] in 0.05 cyc/px bands
        var ringAxialSum = [Double](repeating: 0.0, count: ringCount)
        var ringAxialCnt = [Int](repeating: 0, count: ringCount)
        var ringOffSum = [Double](repeating: 0.0, count: ringCount)
        var ringOffCnt = [Int](repeating: 0, count: ringCount)

        for ky in 0..<n {
            let fy = ky <= n / 2 ? ky : ky - n
            let row = ky * n
            for kx in 0..<n {
                let fx = kx <= n / 2 ? kx : kx - n
                let f = hypot(Double(fx), Double(fy)) / Double(n)
                guard f >= 0.05 && f <= 0.45 else { continue }
                let p = avgPower[row + kx]
                let isAxial = abs(fx) <= 1 || abs(fy) <= 1
                if isAxial {
                    axialSum += p
                    axialCount += 1
                } else {
                    offAxisSum += p
                    offAxisCount += 1
                }
                if f >= 0.10 && f < 0.40 {
                    let bin = min(ringCount - 1, Int((f - 0.10) / 0.05))
                    if isAxial {
                        ringAxialSum[bin] += p
                        ringAxialCnt[bin] += 1
                    } else {
                        ringOffSum[bin] += p
                        ringOffCnt[bin] += 1
                    }
                }
            }
        }

        let globalAxialRatio = (axialSum / Double(max(axialCount, 1))) / max(offAxisSum / Double(max(offAxisCount, 1)), 1e-30)
        XCTAssertGreaterThanOrEqual(globalAxialRatio, 0.65, "Global axial/off-axis PSD ratio too low: \(globalAxialRatio)")
        XCTAssertLessThanOrEqual(globalAxialRatio, 1.50, "Global axial/off-axis PSD ratio too high: \(globalAxialRatio)")

        var ringRatioSum = 0.0
        var validRings = 0
        for b in 0..<ringCount where ringAxialCnt[b] > 0 && ringOffCnt[b] > 0 {
            let rAx = ringAxialSum[b] / Double(ringAxialCnt[b])
            let rOff = ringOffSum[b] / Double(ringOffCnt[b])
            ringRatioSum += rAx / max(rOff, 1e-30)
            validRings += 1
        }
        let ringMatchedRatio = ringRatioSum / Double(max(validRings, 1))
        XCTAssertGreaterThanOrEqual(ringMatchedRatio, 0.70, "Ring-matched axial/off-axis PSD ratio too low: \(ringMatchedRatio)")
        XCTAssertLessThanOrEqual(ringMatchedRatio, 1.35, "Ring-matched axial/off-axis PSD ratio too high: \(ringMatchedRatio)")

        // Verify no individual axial bin spikes above its ring's off-axis baseline
        var maxAxialPeakRatio = 0.0
        for ky in 0..<n {
            let fy = ky <= n / 2 ? ky : ky - n
            let row = ky * n
            for kx in 0..<n {
                let fx = kx <= n / 2 ? kx : kx - n
                let isAxial = abs(fx) <= 1 || abs(fy) <= 1
                guard isAxial else { continue }
                let f = hypot(Double(fx), Double(fy)) / Double(n)
                guard f >= 0.10 && f < 0.40 else { continue }
                let bin = min(ringCount - 1, Int((f - 0.10) / 0.05))
                let baseline = ringOffSum[bin] / Double(max(ringOffCnt[bin], 1))
                let ratio = avgPower[row + kx] / max(baseline, 1e-30)
                maxAxialPeakRatio = max(maxAxialPeakRatio, ratio)
            }
        }
        XCTAssertLessThan(
            maxAxialPeakRatio,
            6.0,
            "Spurious axial PSD peak detected (max axial/ring-off-axis = \(maxAxialPeakRatio))"
        )
    }

    /// Verifies physical strip-height budgeting for 48 MP (8064×6048, 35 mm) with the
    /// 5-layer 1-crystal-1-cloud dye-cloud model keeps every Metal command buffer within
    /// `maxCandidatesPerCommandBuffer`.
    func testDyeCloudPhysicalStripHeightBudgetFor48MP() {
        let width = 8064
        let height = 6048
        let pixelSizeUM = 35_000.0 / Double(width)
        let fwhmToSigma = 1.0 / sqrt(8.0 * log(2.0))
        let fwhms = DyeCloudGranularityCalibration.sublayerFWHMUMRGB
        let cells = DyeCloudGranularityCalibration.sublayerCellUM
        let cutoffSigmas = DyeCloudGranularityCalibration.defaultCutoffSigmas
        let sizeMax = DyeCloudGranularityCalibration.defaultCloudSizeMaxMult
        let targetLam = DyeCloudGranularityCalibration.defaultTargetCellLambda

        let expectedHeights = [384, 320, 256, 256, height]
        for sl in 0..<5 {
            let maxFwhm = max(fwhms[sl].x, max(fwhms[sl].y, fwhms[sl].z))
            let sigmaUM = maxFwhm * fwhmToSigma
            let cutoffUM = cutoffSigmas * sigmaUM
            let h = DyeCloudGranularityCalibration.recommendedStripHeight(
                width: width,
                height: height,
                pixelSizeUM: pixelSizeUM,
                sigmaUM: sigmaUM,
                cutoffUM: cutoffUM,
                cellUM: cells[sl],
                targetCellLambda: targetLam,
                sizeMaxMult: sizeMax
            )
            XCTAssertEqual(h, expectedHeights[sl], "Unexpected 48 MP strip height for sublayer \(sl)")
            if pixelSizeUM <= 6.0 * sigmaUM {
                let searchRad = cutoffUM * sizeMax
                let winUM = pixelSizeUM + 2.0 * searchRad
                let avgCells1D = winUM / cells[sl] + 1.0
                let candsPerStrip = Double(width) * Double(h) * 3.0 * avgCells1D * avgCells1D * targetLam
                XCTAssertLessThanOrEqual(
                    candsPerStrip,
                    DyeCloudGranularityCalibration.maxCandidatesPerCommandBuffer,
                    "Sublayer \(sl) strip exceeded command-buffer candidate budget"
                )
            }
        }

        // Small image stays unsplit
        let maxFwhm0 = max(fwhms[0].x, max(fwhms[0].y, fwhms[0].z))
        let smallH = DyeCloudGranularityCalibration.recommendedStripHeight(
            width: 512,
            height: 512,
            pixelSizeUM: 4.0,
            sigmaUM: maxFwhm0 * fwhmToSigma,
            cutoffUM: cutoffSigmas * maxFwhm0 * fwhmToSigma,
            cellUM: cells[0]
        )
        XCTAssertEqual(smallH, 512)
    }

    /// Smoke-checks `squarePixelTransfer`, `squarePixelDirCoefficients`, and the single-pass
    /// 5-layer preview proxy kernel for finite, non-zero grain output.
    func testDyeCloudPreviewProxySmokeAndSquarePixelTransferLimits() throws {
        let tZeroSigma = DyeCloudGranularityCalibration.squarePixelTransfer(sigmaUM: 0.0, pixelSizeUM: 10.0)
        XCTAssertEqual(tZeroSigma, 0.01, accuracy: 1e-12)
        let tSmallPixel = DyeCloudGranularityCalibration.squarePixelTransfer(sigmaUM: 2.0, pixelSizeUM: 1e-4)
        XCTAssertEqual(tSmallPixel, 1.0 / (4.0 * Double.pi * 4.0), accuracy: 1e-5)

        let (c1Small, c2Small) = DyeCloudGranularityCalibration.squarePixelDirCoefficients(sigmaUM: 1.2, pixelSizeUM: 2.0)
        let (c1Large, c2Large) = DyeCloudGranularityCalibration.squarePixelDirCoefficients(sigmaUM: 1.2, pixelSizeUM: 16.0)
        XCTAssertGreaterThan(c1Large, c1Small)
        XCTAssertGreaterThan(c2Large, c2Small)
        XCTAssertLessThanOrEqual(c1Large, 1.0)
        XCTAssertLessThanOrEqual(c2Large, 1.0)

        let metal = MetalSimulationBackend.shared
        try XCTSkipIf(!metal.isMetalAvailable, "Metal device unavailable")
        let engine = try MetalEngine()

        let prof = try ProfileRepository.shared.profile(named: "kodak_portra_400")
        let grain = GrainParams()
        let proxyPatch = try engine.renderDyeCloudPreviewProxyPatch(
            profile: prof,
            grain: grain,
            densityLevel: 1.0,
            pixelSizeUM: 16_000.0 / 2048.0,
            width: 128,
            height: 128,
            seedSalt: 41
        )
        var sum = 0.0
        var sumSq = 0.0
        for v in proxyPatch.data {
            XCTAssertTrue(v.isFinite)
            sum += Double(v)
            sumSq += Double(v) * Double(v)
        }
        let n = Double(proxyPatch.data.count)
        let mean = sum / n
        let rms = sqrt(max(sumSq / n - mean * mean, 0.0))
        XCTAssertEqual(mean, 1.0, accuracy: 0.01)
        XCTAssertGreaterThan(rms, 1e-3)
    }

    /// Verifies that `DirCouplersParams` physically couples to dye-cloud size and 48 µm RMS
    /// granularity via Spektrafilm's same-layer self-inhibition factor (Barr et al. 1969;
    /// Kennel, Sehlin et al. 1982 SMPTE J. p. 923).
    func testDyeCloudDirCouplersReduceCloudSizeAndGranularity() throws {
        let paramsDefault = try makeBaseParams(filmFormatMM: 35.0)
        let dirFactory = paramsDefault.filmRender.dirCouplers
        var dirOff = dirFactory
        dirOff.active = false
        var dirStrong = dirFactory
        dirStrong.amount = 2.0

        // Independent analytical expectation from DirCouplersParams (without calling the
        // implementation helper for the expected ratio): k_ch = (1 + m_ref[ch]) / (1 + m_act[ch])
        // where m_ch = amount * ratioRGB[ch] * (1 / (1 + 2 * exp(-0.5 / sigma_inter^2))) approximately.
        let kFactory = DyeCloudGranularityCalibration.dirCouplerGranularityFactor(dirFactory)
        XCTAssertEqual(kFactory.x, 1.0, accuracy: 1e-12)
        XCTAssertEqual(kFactory.y, 1.0, accuracy: 1e-12)
        XCTAssertEqual(kFactory.z, 1.0, accuracy: 1e-12)
        let kOff = DyeCloudGranularityCalibration.dirCouplerGranularityFactor(dirOff)
        let kStrong = DyeCloudGranularityCalibration.dirCouplerGranularityFactor(dirStrong)
        XCTAssertGreaterThan(kOff.x, 1.25)
        XCTAssertGreaterThan(kOff.y, 1.25)
        XCTAssertGreaterThan(kOff.z, 1.20)
        XCTAssertGreaterThan(kOff.x, kOff.z)
        XCTAssertLessThan(kStrong.x, 0.90)
        XCTAssertLessThan(kStrong.y, 0.90)
        XCTAssertLessThan(kStrong.z, 0.90)

        let metal = MetalSimulationBackend.shared
        try XCTSkipIf(!metal.isMetalAvailable, "Metal device unavailable")
        let engine = try MetalEngine()

        let profile = try ProfileRepository.shared.profile(named: "kodak_portra_400")
        let spec = FilmGranularityTable.spec(forStock: "kodak_portra_400")
        let grain = GrainParams()
        let dRef = Float(spec.referenceDensity.normalizedDensity(dMin: grain.densityMin.y))
        let pixelSizeUM = 6.0

        let patchFactory = try engine.renderDyeCloudDensityPatch(
            profile: profile, grain: grain, dirCouplers: dirFactory,
            densityLevel: dRef, pixelSizeUM: pixelSizeUM, width: 512, height: 512, seedSalt: 55
        )
        let patchOff = try engine.renderDyeCloudDensityPatch(
            profile: profile, grain: grain, dirCouplers: dirOff,
            densityLevel: dRef, pixelSizeUM: pixelSizeUM, width: 512, height: 512, seedSalt: 55
        )
        let patchStrong = try engine.renderDyeCloudDensityPatch(
            profile: profile, grain: grain, dirCouplers: dirStrong,
            densityLevel: dRef, pixelSizeUM: pixelSizeUM, width: 512, height: 512, seedSalt: 55
        )

        let rmsFactory = circular48umDensityStats(patchFactory, pixelSizeUM: pixelSizeUM).rms
        let rmsOff = circular48umDensityStats(patchOff, pixelSizeUM: pixelSizeUM).rms
        let rmsStrong = circular48umDensityStats(patchStrong, pixelSizeUM: pixelSizeUM).rms

        XCTAssertGreaterThan(rmsOff, rmsFactory * 1.20, "Disabling DIR couplers should increase 48 µm RMS (factory=\(rmsFactory), off=\(rmsOff))")
        XCTAssertLessThan(rmsStrong, rmsFactory * 0.90, "Doubling DIR couplers should decrease 48 µm RMS (factory=\(rmsFactory), strong=\(rmsStrong))")

        // Also verify DIR couplers physically change cloud radius / spatial correlation length
        // at fine sampling (2 µm/px, clustering off so ACF directly measures individual cloud size).
        let fineOff = try engine.renderDyeCloudDensityPatch(
            profile: profile, grain: grain, dirCouplers: dirOff,
            densityLevel: dRef, pixelSizeUM: 2.0, width: 256, height: 256, seedSalt: 56
        )
        let fineStrong = try engine.renderDyeCloudDensityPatch(
            profile: profile, grain: grain, dirCouplers: dirStrong,
            densityLevel: dRef, pixelSizeUM: 2.0, width: 256, height: 256, seedSalt: 56
        )
        func lag1ACF(_ buf: ImageBuffer) -> Double {
            let w = buf.width, h = buf.height
            let weights = DyeCloudGranularityCalibration.visualWeights
            var vis = [Double](repeating: 0.0, count: w * h)
            var mean = 0.0
            for i in 0..<(w * h) {
                let b = i * 3
                let v = weights.x * Double(buf.data[b]) + weights.y * Double(buf.data[b + 1]) + weights.z * Double(buf.data[b + 2])
                vis[i] = v
                mean += v
            }
            mean /= Double(w * h)
            var varSum = 0.0
            for i in 0..<(w * h) { vis[i] -= mean; varSum += vis[i] * vis[i] }
            let variance = varSum / Double(w * h)
            guard variance > 1e-24 else { return 0.0 }
            var cov = 0.0, cnt = 0
            for y in 0..<(h - 1) {
                for x in 0..<(w - 1) {
                    let c = vis[y * w + x]
                    cov += c * vis[y * w + (x + 1)] + c * vis[(y + 1) * w + x]
                    cnt += 2
                }
            }
            return (cov / Double(cnt)) / variance
        }
        let acfOff = lag1ACF(fineOff)
        let acfStrong = lag1ACF(fineStrong)
        XCTAssertGreaterThan(
            acfOff,
            acfStrong + 0.03,
            "Disabling DIR couplers should increase cloud correlation length ACF(2 µm): off=\(acfOff), strong=\(acfStrong)"
        )
    }

    /// Verifies that the exact 1D separable expected-value FIR kernel preserves mean optical
    /// density across a sharp density step edge (0.25 -> 1.25 OD) without asymmetric bias.
    func testDyeCloudStepEdgePreservesMeanDensity() throws {
        // 1. CPU check on exact 1D FIR weights: normalized, symmetric, and strictly wider than
        //    the old unweighted Gaussian (sigma^2 + sigma_c_eff^2 + p^2/12) due to M2/M1 and Hat_p.
        let sigmaUM = 2.8 / sqrt(8.0 * log(2.0))
        let pUM = 3.0
        let (rad, w) = DyeCloudGranularityCalibration.expectedBlur1DFIRWeights(
            sigmaUM: sigmaUM,
            pixelSizeUM: pUM
        )
        XCTAssertEqual(w.count, 2 * rad + 1)
        let sumW = w.reduce(0.0) { $0 + Double($1) }
        XCTAssertEqual(sumW, 1.0, accuracy: 1e-5)
        for i in 0..<rad {
            XCTAssertEqual(Double(w[i]), Double(w[w.count - 1 - i]), accuracy: 1e-6)
        }
        var varFIR = 0.0
        for i in 0..<w.count {
            let dx = Double(i - rad) * pUM
            varFIR += dx * dx * Double(w[i])
        }
        let oldVar = sigmaUM * sigmaUM + (pUM * pUM) / 12.0
        XCTAssertGreaterThan(varFIR, oldVar * 1.15, "Expected-value FIR variance should include M2/M1 and Hat_p")

        // 2. GPU step-edge mean preservation check across 4 independent seeds
        let metal = MetalSimulationBackend.shared
        try XCTSkipIf(!metal.isMetalAvailable, "Metal device unavailable")
        let engine = try MetalEngine()

        let profile = try ProfileRepository.shared.profile(named: "kodak_portra_400")
        let grain = GrainParams()

        let width = 256
        let height = 256
        let dLeft: Float = 0.25
        let dRight: Float = 1.25
        var stepData = [Float](repeating: 0.0, count: width * height * 3)
        for y in 0..<height {
            for x in 0..<width {
                let v = (x < width / 2) ? dLeft : dRight
                let b = (y * width + x) * 3
                stepData[b] = v
                stepData[b + 1] = v
                stepData[b + 2] = v
            }
        }

        let seeds: [UInt32] = [101, 202, 303, 404]
        var leftTransSum = SIMD3<Double>.zero
        var rightTransSum = SIMD3<Double>.zero
        var leftEdgeTransSum = SIMD3<Double>.zero
        var rightEdgeTransSum = SIMD3<Double>.zero
        var leftAllCount = 0
        var rightAllCount = 0
        var leftEdgeCount = 0
        var rightEdgeCount = 0
        let mid = width / 2
        let margin = 12

        for seed in seeds {
            let out = try engine.renderDyeCloudCustomDensityPatch(
                profile: profile,
                grain: grain,
                densityData: stepData,
                pixelSizeUM: pUM,
                width: width,
                height: height,
                seedSalt: seed
            )
            for y in margin..<(height - margin) {
                for x in margin..<(width - margin) {
                    let b = (y * width + x) * 3
                    let t = SIMD3<Double>(
                        pow(10.0, -Double(out.data[b])),
                        pow(10.0, -Double(out.data[b + 1])),
                        pow(10.0, -Double(out.data[b + 2]))
                    )
                    if x < mid {
                        leftTransSum += t
                        leftAllCount += 1
                        if x >= mid - 6 {
                            leftEdgeTransSum += t
                            leftEdgeCount += 1
                        }
                    } else {
                        rightTransSum += t
                        rightAllCount += 1
                        if x < mid + 6 {
                            rightEdgeTransSum += t
                            rightEdgeCount += 1
                        }
                    }
                }
            }
        }

        for ch in 0..<3 {
            let leftMacroErr = -log10(max(leftTransSum[ch] / Double(leftAllCount), 1e-12)) - Double(dLeft)
            let rightMacroErr = -log10(max(rightTransSum[ch] / Double(rightAllCount), 1e-12)) - Double(dRight)
            let globalErrCh = 0.5 * (leftMacroErr + rightMacroErr)
            let leftEdgeErrCh = -log10(max(leftEdgeTransSum[ch] / Double(leftEdgeCount), 1e-12)) - Double(dLeft)
            let rightEdgeErrCh = -log10(max(rightEdgeTransSum[ch] / Double(rightEdgeCount), 1e-12)) - Double(dRight)
            XCTAssertLessThanOrEqual(abs(globalErrCh), 0.004, "Global step-edge mean bias ch[\(ch)] too large: \(globalErrCh) OD")
            XCTAssertLessThanOrEqual(abs(leftEdgeErrCh), 0.008, "Left edge-band mean bias ch[\(ch)] too large: \(leftEdgeErrCh) OD")
            XCTAssertLessThanOrEqual(abs(rightEdgeErrCh), 0.008, "Right edge-band mean bias ch[\(ch)] too large: \(rightEdgeErrCh) OD")
        }
    }

    /// All-Gaussian-limit resolution (12 µm/px > 6σ of every layer): the white-noise layers
    /// still pass through the shared spatial-DIR filter, so the 48 µm circular-aperture RMS must
    /// match the calibration's 48 µm analytic value Σ_l V_l·[p(1−p)+r p²]·T48_l·m_dir,48.
    func testDyeCloudGaussianLimitMatches48umAnalyticRMS() throws {
        let pixelSizeUM = 12.0 // > 6 * max(sigma_L0) = 10.56 µm -> all 5 layers in Gaussian limit

        let metal = MetalSimulationBackend.shared
        try XCTSkipIf(!metal.isMetalAvailable, "Metal device unavailable")
        let engine = try MetalEngine()

        let profile = try ProfileRepository.shared.profile(named: "kodak_portra_400")
        let dMinAxis = NanMath.nanMinAxis0(profile.data.densityCurves)
        let normalizedCurves = profile.data.densityCurves.map { [$0[0] - dMinAxis.x, $0[1] - dMinAxis.y, $0[2] - dMinAxis.z] }
        let grain = GrainParams()
        let cal = DyeCloudGranularityCalibration.calibrate(
            stock: profile.info.stock,
            grain: grain,
            normalizedCurves: normalizedCurves
        )

        for deltaD in [0.25, 1.00, 2.00] {
            var expectedChRMS = SIMD3<Double>.zero
            let alpha = DyeCloudGranularityCalibration.dirAlpha(deltaD: deltaD)
            for ch in 0..<3 {
                var varCh = 0.0
                for layer in cal.layers {
                    let p = DyeCloudGranularityCalibration.layerProbability(
                        deltaD: deltaD,
                        capLo: layer.capLo[ch],
                        capWidth: layer.capWidth[ch]
                    )
                    let binom = DyeCloudGranularityCalibration.binomialVarianceFactor(prob: p)
                    let t48 = DyeCloudGranularityCalibration.lognormalCircularTransfer(
                        sigmaUM: layer.sigmaUMRGB[ch]
                    )
                    let mDir = DyeCloudGranularityCalibration.dirVarianceMultiplier(
                        alpha: alpha,
                        c1: layer.c1CircularRGB[ch],
                        c2: layer.c2CircularRGB[ch]
                    )
                    varCh += layer.calibratedVarianceDensity[ch] * binom * t48 * mDir
                }
                expectedChRMS[ch] = sqrt(max(varCh, 0.0))
            }

            let patch = try engine.renderDyeCloudDensityPatch(
                profile: profile,
                grain: grain,
                densityLevel: Float(deltaD),
                pixelSizeUM: pixelSizeUM,
                width: 512,
                height: 512,
                seedSalt: 57
            )
            let measuredRMS = circular48umDensityStats(patch, pixelSizeUM: pixelSizeUM).channelRMS
            for ch in 0..<3 {
                // 48 µm disk on a 12 µm grid covers 13 px (1872 µm² vs π·24² = 1810 µm²) and the
                // σ_L = 5.07 µm DIR Gaussian is sub-pixel, so allow ±10% on RMS.
                let relErr = abs(measuredRMS[ch] - expectedChRMS[ch]) / max(expectedChRMS[ch], 1e-9)
                XCTAssertLessThanOrEqual(
                    relErr,
                    0.10,
                    "Gaussian-limit 48 µm RMS mismatch at ΔD=\(deltaD) ch[\(ch)]: measured=\(measuredRMS[ch]), expected=\(expectedChRMS[ch]), relErr=\(relErr)"
                )
            }
        }
    }

    /// Verifies that the Gaussian-limit 5×5 post-short-DIR FIR taps preserve both the exact
    /// 1-px variance (`T_px`) and the continuous DC variance (`M2 / p²`) at α = 0, and attenuate
    /// DC gain by `(1 − 0.94·α)` as α increases.
    func testDyeCloudGaussianLimitPostShortDir5x5TapsPreserveEnergyAndDC() {
        let sigmaUM = DyeCloudGranularityCalibration.sublayerFWHMUMRGB[0].x / sqrt(8.0 * log(2.0)) // L0 R (1.760 µm)
        let pixelSizeUM = 12.0
        let knots = DyeCloudGranularityCalibration.gaussianLimitDirAlphaKnots
        let taps = DyeCloudGranularityCalibration.gaussianLimitPostShortDir5x5Taps(
            sigmaUM: sigmaUM,
            pixelSizeUM: pixelSizeUM,
            knotCount: knots
        )
        XCTAssertEqual(taps.count, knots * 6)

        // α = 0 (knot 0): Σ h² == T_px and (Σ h)² == M2 / p² (no border-straddling DC deficit).
        let t0 = (0..<6).map { Double(taps[$0]) }
        let energy0 = t0[0] * t0[0] + 4.0 * t0[1] * t0[1] + 4.0 * t0[2] * t0[2]
            + 4.0 * t0[3] * t0[3] + 8.0 * t0[4] * t0[4] + 4.0 * t0[5] * t0[5]
        let dcGain0 = t0[0] + 4.0 * t0[1] + 4.0 * t0[2] + 4.0 * t0[3] + 8.0 * t0[4] + 4.0 * t0[5]
        let tPx = DyeCloudGranularityCalibration.lognormalSquarePixelTransfer(
            sigmaUM: sigmaUM,
            pixelSizeUM: pixelSizeUM
        )
        let m2 = DyeCloudGranularityCalibration.lognormalCloudMoments().m2
        let expectedDCVar0 = m2 / (pixelSizeUM * pixelSizeUM)
        XCTAssertEqual(energy0 / tPx, 1.0, accuracy: 0.005)
        XCTAssertEqual((dcGain0 * dcGain0) / expectedDCVar0, 1.0, accuracy: 0.005)

        // α = 0.5 (midpoint knot): DC gain scales by (1 − 0.94·0.5).
        let mid = (knots - 1) / 2
        let tMid = (0..<6).map { Double(taps[mid * 6 + $0]) }
        let dcGainMid = tMid[0] + 4.0 * tMid[1] + 4.0 * tMid[2] + 4.0 * tMid[3] + 8.0 * tMid[4] + 4.0 * tMid[5]
        let expectedRatio = 1.0 - 0.5 * (1.0 - DyeCloudGranularityCalibration.defaultSpatialDirTailWeight)
        XCTAssertEqual(dcGainMid / dcGain0, expectedRatio, accuracy: 0.01)
    }

    /// Verifies that the explicit 5-layer + spatial DIR dye-cloud path (`pixelSizeUM = 2.0`,
    /// 1024×1024) reproduces the physical ISO 5-2 / ANSI PH2.19 transmittance-integrated 48 µm
    /// circular-aperture `RMS(ΔD) / RMS(1.0)` curve shape within ±10% for both VISION3 250D
    /// and Portra 400 at ΔD ∈ {0.05, 0.25, 1.0, 2.0}.
    /// Reference ratios account for physical Beer-Lambert transmittance integration (`-log10(<10^-D>)`)
    /// under Beer-Lambert calibrated variance (notably positive-skew spike compression on B at ΔD=0.05,
    /// matching Kodak H-1-5207's published B-channel ratio 15.33/14.34 = 1.069 at ΔD=0.10).
    func testDyeCloud5LayerSpatialDir48umRMSCurveShape() throws {
        let metal = MetalSimulationBackend.shared
        try XCTSkipIf(!metal.isMetalAvailable, "Metal device unavailable")
        let engine = try MetalEngine()

        // ISO 5-2 transmittance-integrated 48 µm reference RMS(ΔD) / RMS(1.0) per channel (R, G, B),
        // from the independent 2D point-process reference (method B) in
        // `ios/Packages/SpektrafilmCore/Tools/rms_curve_expect_derivation.py` (no Swift/Metal code used).
        let testStocks: [(stock: String, refRatios: [(deltaD: Float, expectedRGB: SIMD3<Double>)])] = [
            (
                "kodak_vision3_250d",
                [
                    (0.05, SIMD3<Double>(1.39268, 1.44141, 1.13733)),
                    (0.25, SIMD3<Double>(1.35853, 1.32386, 1.12161)),
                    (1.00, SIMD3<Double>(1.00000, 1.00000, 1.00000)),
                    (2.00, SIMD3<Double>(0.80093, 0.83203, 0.92267)),
                ]
            ),
            (
                "kodak_portra_400",
                [
                    (0.05, SIMD3<Double>(1.32174, 1.45573, 1.09872)),
                    (0.25, SIMD3<Double>(1.22946, 1.31462, 1.11610)),
                    (1.00, SIMD3<Double>(1.00000, 1.00000, 1.00000)),
                    (2.00, SIMD3<Double>(0.80838, 0.82797, 0.94136)),
                ]
            ),
        ]

        let grain = GrainParams()
        let pixelSizeUM = 2.0
        let width = 1024
        let height = 1024
        let relTol = 0.10

        for entry in testStocks {
            let profile = try ProfileRepository.shared.profile(named: entry.stock)
            var measuredByDeltaD: [Float: SIMD3<Double>] = [:]
            for pt in entry.refRatios {
                let patch = try engine.renderDyeCloudDensityPatch(
                    profile: profile,
                    grain: grain,
                    densityLevel: pt.deltaD,
                    pixelSizeUM: pixelSizeUM,
                    width: width,
                    height: height,
                    seedSalt: 61
                )
                let stats = circular48umDensityStats(patch, pixelSizeUM: pixelSizeUM)
                measuredByDeltaD[pt.deltaD] = stats.channelRMS
            }

            let rmsAt1 = try XCTUnwrap(measuredByDeltaD[1.00])
            for pt in entry.refRatios where pt.deltaD != 1.00 {
                let rmsAtD = try XCTUnwrap(measuredByDeltaD[pt.deltaD])
                let r0 = rmsAtD.x / max(rmsAt1.x, 1e-12)
                let r1 = rmsAtD.y / max(rmsAt1.y, 1e-12)
                let r2 = rmsAtD.z / max(rmsAt1.z, 1e-12)
                print(String(
                    format: "[RMSCurve] %-18s dD=%.2f R=%.4f/%.4f G=%.4f/%.4f B=%.4f/%.4f",
                    (entry.stock as NSString).utf8String!, Double(pt.deltaD),
                    r0, pt.expectedRGB.x, r1, pt.expectedRGB.y, r2, pt.expectedRGB.z
                ))
                for ch in 0..<3 {
                    let measuredRatio = rmsAtD[ch] / max(rmsAt1[ch], 1e-12)
                    let expectedRatio = pt.expectedRGB[ch]
                    let relErr = abs(measuredRatio - expectedRatio) / max(expectedRatio, 1e-12)
                    XCTAssertLessThanOrEqual(
                        relErr,
                        relTol,
                        "\(entry.stock) ΔD=\(pt.deltaD) ch[\(ch)] RMS(ΔD)/RMS(1.0) mismatch: measured=\(measuredRatio), expected=\(expectedRatio), relErr=\(relErr * 100)%"
                    )
                }
            }
        }
    }

    func testSmallFormatScannerBandMeans() throws {
        try checkBandMeans(scan: true, density: 0.8)
    }

    func testSmallFormatOffGridBandMeans() throws {
        for density in [0.4, 1.2, 2.0] {
            try checkBandMeans(scan: true, density: density)
            try checkBandMeans(scan: false, density: density)
        }
    }

    private func checkBandMeans(scan: Bool, density: Double) throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let engine = try MetalEngine(device: device)
        var p = try makeBaseParams(filmFormatMM: 8)
        p.film = try ProfileRepository.shared.profile(named: "kodak_vision3_500t")
        p.io.scanFilm = scan
        p.scanner.applyProfileDefaults(for: .hs1800)
        let receiver = engine.grainReceiver(p)
        let film = p.film.data
        let weights: [[Double]]
        if scan {
            weights = ScannerProfileSpec.spec(for: .hs1800).spectralWeights(wavelengths: film.wavelengths).weights
        } else {
            let setup = engine.computeEnlargerSpectralSetup(params: p, enlargerService: EnlargerService(enlarger: p.enlarger))
            weights = zip(setup.printIlluminant, setup.printSensitivity).map { light, row in row.map { $0 * light } }
        }
        for edge in [4032.0, 2048.0] {
            let patch = edge == 4032
                ? try engine.renderDyeCloudDensityPatch(profile: p.film, grain: p.filmRender.grain, dirCouplers: p.filmRender.dirCouplers,
                    receiver: receiver, densityLevel: Float(density), pixelSizeUM: 8000 / edge, width: 512, height: 512)
                : try engine.renderDyeCloudPreviewProxyPatch(profile: p.film, grain: p.filmRender.grain, dirCouplers: p.filmRender.dirCouplers,
                    receiver: receiver, densityLevel: Float(density), pixelSizeUM: 8000 / edge, width: 512, height: 512)
            var actual = SIMD3<Double>.zero, reference = SIMD3<Double>.zero
            for i in weights.indices {
                let a = SIMD3<Double>(film.channelDensity[i])
                let w = SIMD3<Double>(weights[i]) * pow(10, -film.baseDensity[i])
                guard w.sum().isFinite, a.sum().isFinite else { continue }
                reference += w * pow(10, -density * a.sum())
                var sum = 0.0
                for j in stride(from: 0, to: patch.data.count, by: 3) {
                    let d = SIMD3<Double>(Double(patch.data[j]), Double(patch.data[j+1]), Double(patch.data[j+2]))
                    sum += pow(10, -(a * d).sum())
                }
                actual += w * (sum / Double(patch.width * patch.height))
            }
            for c in 0..<3 { XCTAssertEqual(actual[c] / reference[c], 1, accuracy: 0.005, "scan=\(scan) density=\(density) edge=\(edge) band=\(c)") }
        }
    }

    func testInvalidAbsorptionDisablesShift() throws {
        typealias G = DyeCloudGranularityCalibration
        let p = try makeBaseParams(filmFormatMM: 8)
        let curves = p.film.data.densityCurves
        let low = NanMath.nanMinAxis0(curves)
        let cal = G.calibrate(stock: p.film.info.stock, grain: p.filmRender.grain,
                              normalizedCurves: curves.map { [$0[0] - low.x, $0[1] - low.y, $0[2] - low.z] })
        for pitch in [8000.0 / 4032, 100.0] {
            for invalid in [SIMD3<Double>(0, -1, .nan), SIMD3<Double>(.infinity, -.infinity, 0)] {
                let lut = G.buildExactTransmittanceShiftLUT(calibration: cal, absorption: invalid,
                                                           layerCellUM: G.sublayerCellUM, pixelSizeUM: pitch)
                XCTAssertTrue(lut.allSatisfy { $0 == .zero })
            }
        }
    }

    /// Verifies that dye-cloud grain (both export and preview proxy) preserves neutral midgray
    /// mean output sRGB color within ±0.025 across 8 mm, 16 mm, and 35 mm film-plane pitches on
    /// Portra 400, VISION3 500T, and VERITA 200D under physical linear-transmittance imaging
    /// (both enlarger lens + paper blur print path and Noritsu HS-1800 digital scan path).
    func testDyeCloudSmallFormatMeanColorMatchesNoGrain() async throws {
        let metal = MetalSimulationBackend.shared
        try XCTSkipIf(!metal.isMetalAvailable, "Metal device unavailable")

        let size = 512
        let input = makeUniformImage(width: size, height: size, value: 0.184)
        // Match exact 4032-px 8 mm / 16 mm / 35 mm film-plane pitches (1.984 / 3.968 / 8.681 µm/px)
        let formatPitchesMM: [(label: String, formatMM: Double)] = [
            ("8mm",  Double(size) * (8.0 / 4032.0)),
            ("16mm", Double(size) * (16.0 / 4032.0)),
            ("35mm", Double(size) * (35.0 / 4032.0)),
        ]
        let stocks = ["kodak_portra_400", "kodak_vision3_500t", "kodak_verita_200d"]
        let srgbTol = 0.025

        func meanRGB(_ buf: ImageBuffer) -> SIMD3<Double> {
            let n = buf.width * buf.height
            var acc = SIMD3<Double>.zero
            for i in 0..<n {
                let b = i * 3
                acc.x += Double(buf.data[b])
                acc.y += Double(buf.data[b + 1])
                acc.z += Double(buf.data[b + 2])
            }
            return acc / Double(max(n, 1))
        }

        let imagingModes: [(label: String, configure: (inout RuntimePhotoParams) -> Void)] = [
            ("print", { p in
                p.io.scanFilm = false
                p.enlarger.lensBlurUM = 2.5
                p.enlarger.paperBlurUM = 20.0
                p.enlarger.printLongEdgeMM = 152.4
            }),
            ("digital-hs1800", { p in
                p.io.scanFilm = true
                p.scanner.applyProfileDefaults(for: .hs1800)
            }),
        ]

        for mode in imagingModes {
            for stock in stocks {
                for fp in formatPitchesMM {
                    var noGrainParams = try makeBaseParams(filmFormatMM: fp.formatMM)
                    noGrainParams.film = try ProfileRepository.shared.profile(named: stock)
                    mode.configure(&noGrainParams)
                    noGrainParams.filmRender.grain.active = false
                    let refMean = meanRGB(try await metal.simulate(image: input, params: noGrainParams).image)

                    for useProxy in [false, true] {
                        var params = noGrainParams
                        params.filmRender.grain.active = true
                        params.settings.useDyeCloudPreviewProxy = useProxy
                        let outMean = meanRGB(try await metal.simulate(image: input, params: params).image)
                        let modeLabel = "\(mode.label)/\(useProxy ? "preview-proxy" : "export")"
                        print(String(
                            format: "[SmallFmt] %-28s %-18s %-4s out=(%.4f,%.4f,%.4f) ref=(%.4f,%.4f,%.4f)",
                            (modeLabel as NSString).utf8String!, (stock as NSString).utf8String!, (fp.label as NSString).utf8String!,
                            outMean.x, outMean.y, outMean.z, refMean.x, refMean.y, refMean.z
                        ))
                        for ch in 0..<3 {
                            XCTAssertEqual(
                                outMean[ch],
                                refMean[ch],
                                accuracy: srgbTol,
                                "Small-format color shift for '\(stock)' \(fp.label) (\(modeLabel)) ch[\(ch)]: got \(outMean[ch]), ref \(refMean[ch])"
                            )
                        }
                    }
                }
            }
        }
    }

    func testDigitalScanNegativeGammaCalibration() throws {
        let repo = ProfileRepository.shared
        let negatives = repo.filmProfiles.filter { !$0.isPositive }
        for model in ScannerModel.allCases {
            let table = try XCTUnwrap(ScannerProfileSpec.negativeGamma[model])
            XCTAssertEqual(Set(table.keys), Set(negatives.map { $0.info.stock }))
            for gamma in table.values {
                for ch in 0..<3 { XCTAssertTrue(ScannerParams.negativeGammaRange.contains(gamma[ch])) }
            }
            XCTAssertEqual(table["kodak_portra_800_push1"], table["kodak_portra_800"])
            XCTAssertEqual(table["kodak_portra_800_push2"], table["kodak_portra_800"])
        }

        // Independent C1 fits from neg_gamma_compare_0101/gamma.csv. HS and SP share bands and matrix.
        let references: [(String, SIMD3<Double>, SIMD3<Double>, SIMD3<Double>)] = [
            ("kodak_portra_400", SIMD3(0.516493, 0.603524, 0.628896),
             SIMD3(0.406218, 0.498023, 0.574434), SIMD3(0.421771, 0.523407, 0.585196)),
            ("kodak_gold_200", SIMD3(0.532791, 0.607618, 0.645051),
             SIMD3(0.412565, 0.507516, 0.582076), SIMD3(0.430541, 0.531548, 0.593773)),
            ("fujifilm_pro_400h", SIMD3(0.488732, 0.586184, 0.648627),
             SIMD3(0.415065, 0.507706, 0.582743), SIMD3(0.424206, 0.526072, 0.596760))
        ]
        for (stock, lab, x5, drum) in references {
            var p = try ParamsBuilder.createParams(filmProfile: stock)
            for (model, expected) in [(ScannerModel.hs1800, lab), (.sp3000, lab), (.flextightX5, x5), (.drum, drum)] {
                p.scanner.applyProfileDefaults(for: model)
                let inv = p.scanner.inverseGamma(film: p.film)
                let c1 = try XCTUnwrap(ScannerProfileSpec.negativeGamma[model]?[stock])
                XCTAssertEqual(inv, SIMD3<Double>(repeating: 1) / c1)
                for ch in 0..<3 { XCTAssertEqual(1 / inv[ch], expected[ch], accuracy: 0.002) }
                var pushed = p
                pushed.filmRender.densityCurveGamma = 1.3
                pushed = ParamsBuilder.digestParams(pushed)
                XCTAssertEqual(pushed.scanner.inverseGamma(film: pushed.film), inv)
            }
        }
    }

    func testDigitalScanNegativeGammaEditing() throws {
        let old = Data(#"{"scanner_model":"hs1800","tone_contrast":0.8}"#.utf8)
        var scanner = try JSONDecoder().decode(ScannerParams.self, from: old)
        XCTAssertEqual(scanner.toneContrast, 0.8)
        XCTAssertEqual(scanner.negativeGammaRatio, SIMD3<Double>(repeating: 1))
        let film = try ProfileRepository.shared.profile(named: "kodak_portra_400")
        let spec = ScannerProfileSpec.spec(for: .hs1800)
        let original = scanner.inverseGamma(film: film)
        let base = scanner.referenceGamma(film: film)
        scanner.setNegativeGamma(base.x * 0.8, channel: 0, film: film)
        let saved = try JSONEncoder().encode(scanner)
        XCTAssertEqual(try JSONDecoder().decode(ScannerParams.self, from: saved), scanner)
        let edited = scanner.inverseGamma(film: film)
        for t in [0.25, 0.5, 0.75] {
            func invert(_ inv: SIMD3<Double>) -> SIMD3<Double> {
                ScannerAutoBalance.transmittanceToUnbalancedLinear(
                    SIMD3(repeating: t), baseDensity: SIMD3(repeating: -log10(0.5)),
                    spec: spec, invGamma: inv, isPositive: false
                )
            }
            let before = invert(original)
            let after = invert(edited)
            XCTAssertEqual(after.y, before.y)
            XCTAssertEqual(after.z, before.z)
            XCTAssertEqual(after.x, 0.184 * pow(before.x / 0.184, 1.25), accuracy: 1e-12)
            if t == 0.5 { XCTAssertEqual(after, SIMD3<Double>(repeating: 0.184)) }
        }
        scanner.applyProfileDefaults(for: .flextightX5)
        XCTAssertEqual(scanner.negativeGamma(film: film).x, 0.406217733 * 0.8, accuracy: 1e-8)
        let gold = try ProfileRepository.shared.profile(named: "kodak_gold_200")
        XCTAssertEqual(scanner.negativeGamma(film: gold).x, 0.412564530 * 0.8, accuracy: 1e-8)
        scanner.setNegativeGamma(scanner.referenceGamma(film: gold).x, channel: 0, film: gold)
        XCTAssertEqual(scanner.negativeGammaRatio.x, 1)
        scanner.negativeGammaRatio = SIMD3(0.1, 10, 1)
        XCTAssertEqual(scanner.negativeGamma(film: gold).x, 0.2)
        XCTAssertEqual(scanner.negativeGamma(film: gold).y, 1)
        var mono = film
        mono.info.channelModel = "bw"
        scanner.setNegativeGamma(0.55, channel: 1, film: mono)
        let gray = scanner.negativeGamma(film: mono)
        XCTAssertEqual(gray.x, 0.55, accuracy: 1e-12)
        XCTAssertEqual(gray.x, gray.y)
        XCTAssertEqual(gray.y, gray.z)
        let slide = try ProfileRepository.shared.profile(named: "kodak_ektachrome_100")
        XCTAssertEqual(scanner.inverseGamma(film: slide), SIMD3<Double>(repeating: 1))

        let decoder = JSONDecoder()
        decoder.nonConformingFloatDecodingStrategy = .convertFromString(
            positiveInfinity: "Inf", negativeInfinity: "-Inf", nan: "NaN"
        )
        let bad = Data(#"{"negative_gamma_ratio":[-1,0,"NaN"]}"#.utf8)
        let recovered = try decoder.decode(ScannerParams.self, from: bad)
        XCTAssertEqual(recovered.negativeGammaRatio, SIMD3<Double>(repeating: 1))
        let partial = Data(#"{"negative_gamma_ratio":[0.8,"Inf",1.1]}"#.utf8)
        let valid = try decoder.decode(ScannerParams.self, from: partial)
        XCTAssertEqual(valid.negativeGammaRatio, SIMD3<Double>(0.8, 1, 1.1))
    }

    func testDigitalScanNegativeGammaGrayWedge() async throws {
        var p = try makeBaseParams(filmFormatMM: 35)
        p.setDigitalScan(true)
        p.scanner.applyProfileDefaults(for: .drum) // No frame balance or shared endpoint remapping.
        p.scanner.autoLevels = false
        p.scanner.chromaNREnabled = false
        p.scanner.unsharpMaskEnabled = false
        p.filmRender.grain.active = false
        p.filmRender.halation.active = false
        p.io.outputGamutCompress.algorithm = "off"
        p = ParamsBuilder.digestParams(p)
        let width = 160
        let data = (0..<(width * 32 * 3)).map { i in
            Float(0.184 * pow(2.0, Double(i / 3 % width / 32 - 2)))
        }
        let input = ImageBuffer(width: width, height: 32, channels: 3, data: data)
        let metal = MetalSimulationBackend.shared
        var cpu = [Float]()
        for gpu in [false, true] where !gpu || metal.isMetalAvailable {
            func render(_ params: RuntimePhotoParams) async throws -> [Float] {
                if gpu { return try await metal.simulate(image: input, params: params).image.data }
                return try await SimulationPipeline(params: params).simulate(image: input, params: params).image.data
            }
            let baseline = try await render(p)
            var adjusted = p
            adjusted.scanner.negativeGammaRatio.x = 0.8
            let red = try await render(adjusted)
            if !gpu { cpu = red }
            for step in 0..<5 {
                let i = (16 * width + 32 * step + 16) * 3
                if gpu {
                    for ch in 0..<3 { XCTAssertEqual(red[i + ch], cpu[i + ch], accuracy: 0.015) }
                }
                let rgb = baseline[i..<(i + 3)]
                XCTAssertLessThan(rgb.max()! - rgb.min()!, 0.05)
                for ch in 1...2 { XCTAssertEqual(red[i + ch], baseline[i + ch], accuracy: 0.0002) }
                if step == 2 { XCTAssertEqual(red[i], baseline[i], accuracy: 0.005) }
                if step == 1 { XCTAssertLessThan(red[i], baseline[i] - 0.01) }
                if step == 3 { XCTAssertGreaterThan(red[i], baseline[i] + 0.01) }
            }
        }
    }

    func testDigitalScanPythonReferencesAndMetalLayout() throws {
        XCTAssertEqual(MemoryLayout<DigitalScanInvertParamsGPU>.offset(of: \.labDMaxScale), 152)
        XCTAssertEqual(MemoryLayout<DigitalScanInvertParamsGPU>.stride, 160)
        XCTAssertEqual(MemoryLayout<DigitalScanInvertParamsGPU>.offset(of: \.isPositive), 148)
        XCTAssertEqual(MemoryLayout<SIMD3<Float>>.stride, 16)
        let t = SIMD3<Double>(0.2, 0.35, 0.08)
        let hs = SIMD3<Double>(0.221302573426, 0.344096321063, 0.083171247956)
        let references: [(ScannerModel, SIMD3<Double>)] = [
            (.hs1800, hs), (.sp3000, hs),
            (.flextightX5, SIMD3(0.142687686638, 0.382874636410, 0.045016299914)),
            (.drum, SIMD3(0.180886308572, 0.368290816130, 0.057057000447))
        ]
        for (model, expected) in references {
            let spec = ScannerProfileSpec.spec(for: model)
            XCTAssertEqual(spec.slideRows.count, 13)
            let rgb = ScannerAutoBalance.transmittanceToUnbalancedLinear(
                t, baseDensity: .zero, spec: spec, invGamma: .zero, isPositive: true
            )
            for ch in 0..<3 { XCTAssertEqual(rgb[ch], expected[ch], accuracy: 1e-9) }
        }
        let spec = ScannerProfileSpec.spec(for: .hs1800)
        let portra = try ProfileRepository.shared.profile(named: "kodak_portra_400")
        let inv = ScannerParams().inverseGamma(film: portra)
        let negative = ScannerAutoBalance.transmittanceToUnbalancedLinear(
            t, baseDensity: SIMD3(repeating: 0.5), spec: spec, invGamma: inv, isPositive: false
        )
        // Portra 400 / HS-1800 C1 slopes replace the uniform 0.62 in this Python reference.
        let c1 = [0.460495971308, 0.142299328187, 1.764296547073]
        let dark = ScannerAutoBalance.transmittanceToUnbalancedLinear(
            SIMD3(3.41935144995e-5, 3.76788510074e-6, 2.85928415129e-5), baseDensity: .zero, spec: spec, invGamma: inv, isPositive: true
        )
        let shadow = [2.64856869389e-5, 3.97073950493e-6, 2.93356091575e-5]
        for ch in 0..<3 {
            XCTAssertEqual(negative[ch], c1[ch], accuracy: 1e-10)
            XCTAssertEqual(dark[ch], shadow[ch], accuracy: 1e-12)
        }
        let film = try ProfileRepository.shared.profile(named: "kodak_ektachrome_100")
        let ends = spec.endpointDensities(film: film)
        let levels = ScannerAutoBalance.applyBlackWhiteLevels(
            balanceGain: SIMD3(repeating: 1), balanceOffset: .zero,
            scanner: ScannerParams(autoLevels: true),
            baseDensity: .zero, filmBaseBandDensity: ends.base, filmMaxBandDensity: ends.maximum,
            spec: spec, invGamma: inv, isPositive: true
        )
        XCTAssertEqual(levels.scaleM, 1.16294788398, accuracy: 1e-8)
        XCTAssertEqual(levels.offsetQ, 0.000492759258, accuracy: 1e-9)
    }

    // Bypass the spectral LUT's nominal density range: Velvia at 125% Dmax, zero transmission, and a
    // saturated color with negative output under a color shift and black/white levels.
    func testDigitalScanMetalSlideShadows() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let pipeline = try MetalEngine(device: device).pipeline(named: "digital_scan_invert_balance_kernel")
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba32Float, width: 1, height: 1, mipmapped: false
        )
        desc.storageMode = .shared
        desc.usage = [.shaderRead, .shaderWrite]
        let src = try XCTUnwrap(device.makeTexture(descriptor: desc))
        let dst = try XCTUnwrap(device.makeTexture(descriptor: desc))
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let region = MTLRegionMake2D(0, 0, 1, 1)
        let one = MTLSize(width: 1, height: 1, depth: 1)
        let shift = SIMD3<Double>(1.2, 0.9, 1.1)
        let cases: [(t: SIMD3<Double>, gain: SIMD3<Double>, m: Double, q: Double, accuracy: Double)] = [
            (SIMD3(3.41935144995e-5, 3.76788510074e-6, 2.85928415129e-5), SIMD3(repeating: 1), 1, 0, 1e-9),
            (.zero, SIMD3(repeating: 1), 1, 0, 0),
            (SIMD3(0, 0.5, 0.5), SIMD3(repeating: 1), 1, 0, 1e-5),
            (SIMD3(0.8, 0.02, 0.01), shift, 1.16, 0.0005, 1e-5),
            (SIMD3(0.01, 0.6, 0.02), shift, 1.16, 0.0005, 1e-5),
        ]
        for model in [ScannerModel.hs1800, .flextightX5, .drum] {
            let spec = ScannerProfileSpec.spec(for: model)
            let rows = spec.slideRows.map { SIMD3<Float>($0) }
            for c in cases {
                var pixel = SIMD4<Float>(SIMD3<Float>(c.t), 1)
                src.replace(region: region, mipmapLevel: 0, withBytes: &pixel, bytesPerRow: 16)
                let command = try XCTUnwrap(queue.makeCommandBuffer())
                let enc = try XCTUnwrap(command.makeComputeCommandEncoder())
                enc.setComputePipelineState(pipeline)
                enc.setTexture(src, index: 0)
                enc.setTexture(dst, index: 1)
                var params = DigitalScanInvertParamsGPU(
                    baseDensity: .zero, unmixRow0: .zero, unmixRow1: .zero, unmixRow2: .zero,
                    invGamma: .zero, balanceGain: SIMD3(repeating: 1), balanceOffset: .zero,
                    colorGain: SIMD3<Float>(c.gain), toneGamma: 0, toneDMax: 0, toneStrength: 0,
                    bwScaleM: Float(c.m), bwOffsetQ: Float(c.q), isPositive: 1
                )
                enc.setBytes(&params, length: MemoryLayout<DigitalScanInvertParamsGPU>.stride, index: 0)
                rows.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: 1) }
                enc.dispatchThreadgroups(one, threadsPerThreadgroup: one)
                enc.endEncoding()
                command.commit()
                command.waitUntilCompleted()
                XCTAssertNil(command.error)
                dst.getBytes(&pixel, bytesPerRow: 16, from: region, mipmapLevel: 0)
                let rgb = ScannerAutoBalance.transmittanceToUnbalancedLinear(
                    c.t, baseDensity: .zero, spec: spec, invGamma: .zero, isPositive: true
                )
                for ch in 0..<3 {
                    let expected = max(max(rgb[ch], 0) * c.gain[ch] * c.m + c.q, 0)
                    XCTAssertEqual(Double(pixel[ch]), expected, accuracy: c.accuracy, "\(model) \(c.t) \(ch)")
                }
            }
        }
    }

    func testDigitalScanSlideIgnoresFrameBalance() async throws {
        var p = try makeBaseParams(filmFormatMM: 35)
        p.film = try ProfileRepository.shared.profile(named: "kodak_ektachrome_100")
        p.io.scanFilm = true
        p.filmRender.grain.active = false
        p.filmRender.halation.active = false
        p.scanner = ScannerParams(scannerModel: .hs1800)
        p = ParamsBuilder.digestParams(p)
        let uniform = makeUniformImage(width: 64, height: 64, value: 0.184)
        var split = uniform
        for i in 0..<(32 * 64) {
            split.data[i * 3] = 0.7
            split.data[i * 3 + 1] = 0.45
        }
        let metal = MetalSimulationBackend.shared
        var reference = [Float]()
        for image in [uniform, split] {
            let cpu = try await SimulationPipeline(params: p).simulate(image: image, params: p).image
            let start = (48 * 64 + 32) * 3
            if reference.isEmpty { reference = Array(cpu.data[start..<(start + 3)]) }
            for ch in 0..<3 { XCTAssertEqual(cpu.data[start + ch], reference[ch], accuracy: 1e-5) }
            if metal.isMetalAvailable {
                let gpu = try await metal.simulate(image: image, params: p).image
                for ch in 0..<3 { XCTAssertEqual(gpu.data[start + ch], reference[ch], accuracy: 5e-3) }
            }
        }
    }

    /// Negatives alone are anchored to the scanner's 18.4% reference.
    func testDigitalScanProperlyExposedMidgrayLandsAtMidgrayAllModels() async throws {
        let metal = MetalSimulationBackend.shared
        try XCTSkipIf(!metal.isMetalAvailable, "Metal device unavailable")

        let input = makeUniformImage(width: 64, height: 64, value: 0.184)
        let expectedSRGB = 0.4658 // sRGB_encode(0.184)
        let models: [ScannerModel] = [.hs1800, .sp3000, .flextightX5, .drum]
        let stocks = ["kodak_portra_400", "kodak_vision3_500t"]

        func meanRGB(_ buf: ImageBuffer) -> SIMD3<Double> {
            let n = buf.width * buf.height
            var acc = SIMD3<Double>.zero
            for i in 0..<n {
                let b = i * 3
                acc.x += Double(buf.data[b])
                acc.y += Double(buf.data[b + 1])
                acc.z += Double(buf.data[b + 2])
            }
            return acc / Double(max(n, 1))
        }

        for stock in stocks {
            for model in models {
                var params = try makeBaseParams(filmFormatMM: 35.0)
                params.film = try ProfileRepository.shared.profile(named: stock)
                params.filmRender.grain.active = false
                params.filmRender.halation.active = false
                params.io.scanFilm = true
                params.scanner.applyProfileDefaults(for: model)
                params = ParamsBuilder.digestParams(params)

                let gpuOut = try await metal.simulate(image: input, params: params).image
                let cpuOut = try await SimulationPipeline(params: params).simulate(image: input, params: params).image
                let gpuMean = meanRGB(gpuOut)
                let cpuMean = meanRGB(cpuOut)
                print("[MidgrayAll] \(stock) \(model.rawValue) GPU=(\(String(format: "%.4f,%.4f,%.4f", gpuMean.x, gpuMean.y, gpuMean.z))) CPU=(\(String(format: "%.4f,%.4f,%.4f", cpuMean.x, cpuMean.y, cpuMean.z)))")

                for ch in 0..<3 {
                    XCTAssertEqual(
                        gpuMean[ch],
                        expectedSRGB,
                        accuracy: 0.05,
                        "Digital scan midgray brightness drift for '\(stock)' \(model.rawValue) ch[\(ch)]: got \(gpuMean[ch]), expected ~\(expectedSRGB)"
                    )
                    XCTAssertEqual(
                        gpuMean[ch],
                        cpuMean[ch],
                        accuracy: 0.01,
                        "Digital scan midgray GPU/CPU mismatch for '\(stock)' \(model.rawValue) ch[\(ch)]: GPU=\(gpuMean[ch]), CPU=\(cpuMean[ch])"
                    )
                }
            }
        }
    }

    /// Verifies that a frame containing 95% midgray (0.184) + 5% bright highlights (input 4.0)
    /// keeps the midgray area at midgray (~0.466 sRGB, matching the print path) across all digital
    /// scanner models instead of darkening, and that raising input exposure (+1 EV) visibly brightens
    /// the digital scan output rather than being cancelled by auto-balance.
    func testDigitalScanHighlightsAndExposureControlPreserveMidgray() async throws {
        let metal = MetalSimulationBackend.shared
        try XCTSkipIf(!metal.isMetalAvailable, "Metal device unavailable")

        let w = 64
        let h = 64
        let totalPx = w * h
        let hlCount = totalPx / 20 // 5% bright specular highlights
        var data = [Float](repeating: 0.184, count: totalPx * 3)
        for i in 0..<hlCount {
            data[i * 3] = 4.0
            data[i * 3 + 1] = 4.0
            data[i * 3 + 2] = 4.0
        }
        let inputHL = ImageBuffer(width: w, height: h, channels: 3, data: data)

        func meanMidgrayRegion(_ buf: ImageBuffer) -> SIMD3<Double> {
            var acc = SIMD3<Double>.zero
            let start = hlCount + w // skip boundary row
            let cnt = max(totalPx - start, 1)
            for i in start..<totalPx {
                let b = i * 3
                acc.x += Double(buf.data[b])
                acc.y += Double(buf.data[b + 1])
                acc.z += Double(buf.data[b + 2])
            }
            return acc / Double(cnt)
        }

        var printParams = try makeBaseParams(filmFormatMM: 35.0)
        printParams.film = try ProfileRepository.shared.profile(named: "kodak_portra_400")
        printParams.camera.autoExposure = false
        printParams.camera.exposureCompensationEV = 0.0
        printParams.filmRender.grain.active = false
        printParams.filmRender.halation.active = false
        printParams.io.scanFilm = false
        printParams = ParamsBuilder.digestParams(printParams)
        let printMid = meanMidgrayRegion(try await metal.simulate(image: inputHL, params: printParams).image)
        print(String(format: "[HL+Exp] print ref midgray=(%.4f,%.4f,%.4f)", printMid.x, printMid.y, printMid.z))

        let expectedSRGB = 0.4658
        for model in [ScannerModel.hs1800, .sp3000, .flextightX5, .drum] {
            var params = printParams
            params.io.scanFilm = true
            params.scanner.applyProfileDefaults(for: model)
            params = ParamsBuilder.digestParams(params)
            let gpuOut = try await metal.simulate(image: inputHL, params: params).image
            let cpuOut = try await SimulationPipeline(params: params).simulate(image: inputHL, params: params).image
            let gpuMid = meanMidgrayRegion(gpuOut)
            let cpuMid = meanMidgrayRegion(cpuOut)
            print("[HL+Exp] \(model.rawValue) midgray GPU=(\(String(format: "%.4f,%.4f,%.4f", gpuMid.x, gpuMid.y, gpuMid.z))) CPU=(\(String(format: "%.4f,%.4f,%.4f", cpuMid.x, cpuMid.y, cpuMid.z)))")
            for ch in 0..<3 {
                XCTAssertEqual(
                    gpuMid[ch], expectedSRGB, accuracy: 0.05,
                    "Highlights darkened midgray on \(model.rawValue) ch[\(ch)]: got \(gpuMid[ch]), expected ~\(expectedSRGB)"
                )
                XCTAssertEqual(
                    gpuMid[ch], cpuMid[ch], accuracy: 0.015,
                    "Highlight scene GPU/CPU mismatch on \(model.rawValue) ch[\(ch)]"
                )
            }
        }

        // Verify +1 EV exposure lift (both input-scaled RAW-like exposure and camera EV) brightens
        // Digital Scan (HS-1800) comparably to the Print path when camera.autoExposure is off.
        var hsParams = printParams
        hsParams.io.scanFilm = true
        hsParams.scanner.applyProfileDefaults(for: .hs1800)
        hsParams = ParamsBuilder.digestParams(hsParams)

        let boostedData = data.map { $0 * 2.0 }
        let boostedInput = ImageBuffer(width: w, height: h, channels: 3, data: boostedData)

        let printBoostMid = meanMidgrayRegion(try await metal.simulate(image: boostedInput, params: printParams).image)
        let printDeltaSRGB = printBoostMid.y - printMid.y
        let printLinRatio = CCTF.decodeSRGB(printBoostMid.y) / max(CCTF.decodeSRGB(printMid.y), 1e-6)

        let hsBaseMid = meanMidgrayRegion(try await metal.simulate(image: inputHL, params: hsParams).image)
        let hsBoostMid = meanMidgrayRegion(try await metal.simulate(image: boostedInput, params: hsParams).image)
        let hsDeltaSRGB = hsBoostMid.y - hsBaseMid.y
        let hsLinRatio = CCTF.decodeSRGB(hsBoostMid.y) / max(CCTF.decodeSRGB(hsBaseMid.y), 1e-6)

        var hsCamEVParams = hsParams
        hsCamEVParams.camera.exposureCompensationEV = 1.0
        hsCamEVParams = ParamsBuilder.digestParams(hsCamEVParams)
        let hsCamEVMid = meanMidgrayRegion(try await metal.simulate(image: inputHL, params: hsCamEVParams).image)
        let hsCamEVLinRatio = CCTF.decodeSRGB(hsCamEVMid.y) / max(CCTF.decodeSRGB(hsBaseMid.y), 1e-6)

        print(String(
            format: "[HL+Exp] +1EV lift: print sRGB %.4f->%.4f (+%.4f, linRatio=%.3f) | HS-1800 input*2 %.4f->%.4f (+%.4f, linRatio=%.3f) | HS-1800 camEV+1 %.4f (linRatio=%.3f)",
            printMid.y, printBoostMid.y, printDeltaSRGB, printLinRatio,
            hsBaseMid.y, hsBoostMid.y, hsDeltaSRGB, hsLinRatio,
            hsCamEVMid.y, hsCamEVLinRatio
        ))
        XCTAssertGreaterThan(hsLinRatio, 1.45, "HS-1800 auto-balance suppressed +1 EV exposure lift too strongly (ratio=\(hsLinRatio))")
        XCTAssertEqual(hsDeltaSRGB, printDeltaSRGB, accuracy: 0.08, "Digital Scan +1 EV sRGB lift diverged too far from Print path (HS=\(hsDeltaSRGB), Print=\(printDeltaSRGB))")
        XCTAssertEqual(hsCamEVMid.y, hsBoostMid.y, accuracy: 0.01, "camera.exposureCompensationEV=+1 and 2x linear input should match on HS-1800")
    }

    func testBlackWhitePointCorrectionDefaultsAndShifts() throws {
        let w = 0.83
        let b = 0.002
        var scanner = try JSONDecoder().decode(ScannerParams.self, from: Data("{}".utf8))
        XCTAssertFalse(scanner.hasLevelCorrection)
        let off = scanner.levelTransform(yWhite: w, yBlack: b)
        XCTAssertEqual(off.m, 1)
        XCTAssertEqual(off.q, 0)

        var p = try makeBaseParams()
        p.film = try ProfileRepository.shared.profile(named: "kodak_ektachrome_100")
        p.io.scanFilm = true
        let reference = ColorReferenceService(
            film: p.film, filmRender: p.filmRender, printProfile: p.print,
            printRender: p.printRender, scanner: scanner, ioParams: p.io
        )
        XCTAssertEqual(reference.blackWhiteFilmingExposureCorrection(), 1)
        XCTAssertEqual(reference.blackWhitePrintingExposureCorrection(), 1)

        for shift in [-1e-9, 1e-9, -0.10, 0.15] {
            let white = ScannerParams(whiteLevelShift: shift).levelTransform(yWhite: w, yBlack: b)
            let black = ScannerParams(blackLevelShift: shift).levelTransform(yWhite: w, yBlack: b)
            XCTAssertEqual(white.m * b + white.q, b, accuracy: 1e-15)
            XCTAssertEqual(black.m * w + black.q, w, accuracy: 1e-15)
            XCTAssertEqual(white.m * w + white.q, CCTF.decodeSRGB(CCTF.encodeSRGB(w) + shift), accuracy: 1e-15)
            XCTAssertEqual(black.m * b + black.q, CCTF.decodeSRGB(CCTF.encodeSRGB(b) + shift), accuracy: 1e-15)
            if abs(shift) < 1e-8 {
                for transform in [white, black] {
                    XCTAssertEqual(transform.m, 1, accuracy: 1e-8)
                    XCTAssertEqual(transform.q, 0, accuracy: 1e-8)
                }
            }
        }

        scanner.applyProfileDefaults(for: .hs1800)
        XCTAssertTrue(scanner.autoLevels)
        let automatic = scanner.levelTransform(yWhite: w, yBlack: b)
        let m = (CCTF.decodeSRGB(0.98) - CCTF.decodeSRGB(0.01)) / (w - b + 1e-10)
        XCTAssertEqual(automatic.m, m)
        XCTAssertEqual(automatic.q, CCTF.decodeSRGB(0.01) - m * b)
        let ends = ScannerLevelEndpoints(yWhite: w, yBlack: b)
        let initial = scanner.defaultLevelShifts(for: ends)
        XCTAssertEqual(initial.white, 0.98 - CCTF.encodeSRGB(w))
        XCTAssertEqual(initial.black, 0.01 - CCTF.encodeSRGB(b))
        scanner.whiteLevelShift = initial.white
        let whiteOnly = scanner.levelTransform(yWhite: w, yBlack: b)
        XCTAssertEqual(whiteOnly.m, automatic.m, accuracy: 1e-15)
        XCTAssertEqual(whiteOnly.q, automatic.q, accuracy: 1e-15)
        scanner.blackLevelShift = initial.black
        let explicit = scanner.levelTransform(yWhite: w, yBlack: b)
        XCTAssertEqual(explicit.m, automatic.m, accuracy: 1e-15)
        XCTAssertEqual(explicit.q, automatic.q, accuracy: 1e-15)

        scanner.whiteLevelShift = nil
        scanner.blackLevelShift = -0.04
        let blackOnly = scanner.levelTransform(yWhite: w, yBlack: b)
        XCTAssertEqual(blackOnly.m * w + blackOnly.q, CCTF.decodeSRGB(0.98), accuracy: 1e-9)
        XCTAssertEqual(blackOnly.m * b + blackOnly.q, CCTF.decodeSRGB(CCTF.encodeSRGB(b) - 0.04), accuracy: 1e-15)
        let data = try JSONEncoder().encode(scanner)
        XCTAssertEqual(try JSONDecoder().decode(ScannerParams.self, from: data), scanner)

        for auto in [true, false] {
            scanner = ScannerParams(autoLevels: auto, whiteLevelShift: 0, blackLevelShift: 0)
            let zero = scanner.levelTransform(yWhite: w, yBlack: b)
            XCTAssertFalse(scanner.hasLevelCorrection)
            XCTAssertEqual(zero.m, 1)
            XCTAssertEqual(zero.q, 0)
            let encoded = try JSONEncoder().encode(scanner)
            XCTAssertEqual(try JSONDecoder().decode(ScannerParams.self, from: encoded), scanner)
        }
    }

    func testBlackWhitePointCorrectionDigitalScanAndPrint() async throws {
        let metal = MetalSimulationBackend.shared
        try XCTSkipIf(!metal.isMetalAvailable, "Metal device unavailable")

        // 64x64 ramp: top half dark shadow (0.01), bottom half bright gray (0.50)
        let w = 64
        let h = 64
        var ramp = [Float](repeating: 0.0, count: w * h * 3)
        for y in 0..<h {
            let v: Float = (y < h / 2) ? 0.01 : 0.50
            for x in 0..<w {
                let b = (y * w + x) * 3
                ramp[b] = v; ramp[b + 1] = v; ramp[b + 2] = v
            }
        }
        let input = ImageBuffer(width: w, height: h, channels: 3, data: ramp)

        func regionY(_ buf: ImageBuffer, topHalf: Bool) -> Double {
            let y0 = topHalf ? 4 : (h / 2 + 4)
            let y1 = topHalf ? (h / 2 - 4) : (h - 4)
            var acc = 0.0
            var cnt = 0
            for y in y0..<y1 {
                for x in 4..<(w - 4) {
                    let b = (y * w + x) * 3
                    acc += 0.2126 * Double(buf.data[b]) + 0.7152 * Double(buf.data[b + 1]) + 0.0722 * Double(buf.data[b + 2])
                    cnt += 1
                }
            }
            return acc / Double(max(cnt, 1))
        }

        let cases: [(label: String, stock: String, scanFilm: Bool)] = [
            ("digital-neg", "kodak_portra_400", true),
            ("digital-pos", "kodak_ektachrome_100", true),
            ("print-neg", "kodak_portra_400", false),
        ]

        for c in cases {
            var baseP = try makeBaseParams(filmFormatMM: 35.0)
            baseP.film = try ProfileRepository.shared.profile(named: c.stock)
            baseP.filmRender.grain.active = false
            baseP.filmRender.halation.active = false
            baseP.io.scanFilm = c.scanFilm
            if c.scanFilm {
                baseP.scanner.applyProfileDefaults(for: .hs1800)
            }
            baseP.scanner.whiteLevelShift = 0
            baseP.scanner.blackLevelShift = 0
            baseP = ParamsBuilder.digestParams(baseP)
            let result = try await metal.simulate(image: input, params: baseP)
            let ends = try XCTUnwrap(result.levelEndpoints)
            XCTAssertGreaterThan(ends.yWhite, ends.yBlack)
            let baseBuf = result.image
            let baseDark = regionY(baseBuf, topHalf: true)
            let baseBright = regionY(baseBuf, topHalf: false)

            var low = 0.0
            for (white, black) in [(-0.20, 0.0), (0.20, 0.0), (0.0, -0.10), (0.0, 0.15)] {
                var adjusted = baseP
                adjusted.scanner.whiteLevelShift = white
                adjusted.scanner.blackLevelShift = black
                adjusted = ParamsBuilder.digestParams(adjusted)
                let gpu = try await metal.simulate(image: input, params: adjusted).image
                let cpuResult = try await SimulationPipeline(params: adjusted).simulate(image: input, params: adjusted)
                let cpuEnds = try XCTUnwrap(cpuResult.levelEndpoints)
                XCTAssertGreaterThan(cpuEnds.yWhite, cpuEnds.yBlack)
                let cpu = cpuResult.image
                let shadows = black != 0
                let baseline = shadows ? baseDark : baseBright
                let value = regionY(gpu, topHalf: shadows)
                let label = "\(c.label) white=\(white) black=\(black)"
                XCTAssertEqual(value, regionY(cpu, topHalf: shadows), accuracy: 0.015, label)
                if (shadows ? black : white) > 0 {
                    XCTAssertGreaterThan(value, baseline, label)
                    XCTAssertGreaterThan(value - low, 0.04, label)
                } else {
                    low = value
                    XCTAssertLessThan(value, baseline, label)
                }
            }
        }
    }

    func testDigitalScanColorShiftsAfterLATD() async throws {
        let input = makeUniformImage(width: 64, height: 64, value: 0.184)
        let metal = MetalSimulationBackend.shared
        let spec = ScannerProfileSpec.spec(for: .hs1800)
        for stock in ["kodak_portra_400", "kodak_ektachrome_100"] {
            var p = try makeBaseParams(filmFormatMM: 35.0)
            p.film = try ProfileRepository.shared.profile(named: stock)
            p.filmRender.grain.active = false
            p.filmRender.halation.active = false
            p.io.scanFilm = true
            p.io.outputCCTFEncoding = false
            p.io.outputGamutCompress.algorithm = "off"
            p.scanner.applyProfileDefaults(for: .hs1800)
            p.scanner.autoLevels = false
            p.scanner.toneContrast = 0
            p.scanner.chromaNREnabled = false
            p.scanner.unsharpMaskEnabled = false
            p = ParamsBuilder.digestParams(p)

            let zeroGain = ScannerAutoBalance.colorShiftGain(
                enlarger: p.enlarger, spec: spec, invGamma: p.scanner.inverseGamma(film: p.film),
                isPositive: p.film.isPositive
            )
            XCTAssertEqual(zeroGain, SIMD3<Double>(repeating: 1.0))
            let expectedB = p.film.isPositive ? 0.1 : 0.1 * spec.fixedUnmixingRow2.z / 0.628896303
            let expectedG = p.film.isPositive ? 0.0 : 0.1 * spec.fixedUnmixingRow1.z / 0.603523569
            for gpu in [false, true] where !gpu || metal.isMetalAvailable {
                func render(_ params: RuntimePhotoParams) async throws -> [Float] {
                    if gpu {
                        return try await metal.simulate(image: input, params: params).image.data
                    }
                    return try await SimulationPipeline(params: params).simulate(image: input, params: params).image.data
                }

                let base = try await render(p)
                var shifted = p
                shifted.enlarger.yFilterShift = 10
                let gain = ScannerAutoBalance.colorShiftGain(
                    enlarger: shifted.enlarger, spec: spec, invGamma: p.scanner.inverseGamma(film: p.film),
                    isPositive: p.film.isPositive
                )
                XCTAssertEqual(gain.z, pow(10.0, expectedB), accuracy: 1e-5)
                XCTAssertEqual(gain.y, pow(10.0, expectedG), accuracy: 1e-5)
                let yellow = try await render(shifted)
                shifted.enlarger.yFilterShift = 0
                shifted.enlarger.mFilterShift = 0
                let reset = try await render(shifted)
                XCTAssertTrue(base.map(\.bitPattern) == reset.map(\.bitPattern), "\(stock) GPU=\(gpu)")

                let g = (32 * 64 + 32) * 3 + 1
                let b = g + 1
                XCTAssertGreaterThan(yellow[b] / yellow[g], base[b] / base[g])
                let tolerance = gpu ? 0.003 : 0.00001
                // Lab color mixes channels after the filter gain.
                XCTAssertEqual(Double(yellow[b] / base[b]), p.film.isPositive ? gain.z : 1.171263608, accuracy: tolerance)
                XCTAssertEqual(Double(yellow[g] / base[g]), p.film.isPositive ? gain.y : 1.023184308, accuracy: tolerance)
            }
        }
    }

    /// Verifies that the digital-scan negative output S-curve preserves 18.4% midgray (~0.466 sRGB),
    /// matches Print-path contrast across a -2..+2 EV exposure step wedge (deeper shadows and steeper
    /// midtone gradient than flat linear `toneContrast = 0`), orders scanner models by lab contrast
    /// (`sp3000 > hs1800 > flextightX5`), leaves reversal (positive) film untouched, and
    /// achieves GPU/CPU parity.
    func testDigitalScanNegativeOutputToneCurveMatchesPrintContrast() async throws {
        let metal = MetalSimulationBackend.shared
        try XCTSkipIf(!metal.isMetalAvailable, "Metal device unavailable")

        // 5 vertical stripes of 16x64 px (total 80x64): -2, -1, 0, +1, +2 EV around 0.184 midgray.
        let stripeW = 16
        let evs: [Double] = [-2.0, -1.0, 0.0, 1.0, 2.0]
        let w = stripeW * evs.count
        let h = 64
        var wedge = [Float](repeating: 0.0, count: w * h * 3)
        for y in 0..<h {
            for (sIdx, ev) in evs.enumerated() {
                let lin = Float(0.184 * pow(2.0, ev))
                for dx in 0..<stripeW {
                    let x = sIdx * stripeW + dx
                    let b = (y * w + x) * 3
                    wedge[b] = lin; wedge[b + 1] = lin; wedge[b + 2] = lin
                }
            }
        }
        let input = ImageBuffer(width: w, height: h, channels: 3, data: wedge)

        func stripeMeans(_ buf: ImageBuffer) -> [Double] {
            var res = [Double]()
            for sIdx in 0..<evs.count {
                let x0 = sIdx * stripeW + 4
                let x1 = (sIdx + 1) * stripeW - 4
                var acc = 0.0
                var cnt = 0
                for y in 4..<(h - 4) {
                    for x in x0..<x1 {
                        let b = (y * w + x) * 3
                        acc += 0.2126 * Double(buf.data[b]) + 0.7152 * Double(buf.data[b + 1]) + 0.0722 * Double(buf.data[b + 2])
                        cnt += 1
                    }
                }
                res.append(acc / Double(max(cnt, 1)))
            }
            return res
        }

        // Exact analytic midgray invariance check on ScannerAutoBalance.applyToneCurve
        let midOut = ScannerAutoBalance.applyToneCurve(
            SIMD3<Double>(repeating: 0.184),
            gamma: 1.55,
            dMax: 2.25,
            strength: 1.0
        )
        XCTAssertEqual(midOut.y, 0.184, accuracy: 1e-6, "applyToneCurve must preserve 0.184 midgray exactly")

        // Print path reference on kodak_portra_400
        var printP = try makeBaseParams(filmFormatMM: 35.0)
        printP.film = try ProfileRepository.shared.profile(named: "kodak_portra_400")
        printP.camera.autoExposure = false
        printP.camera.exposureCompensationEV = 0.0
        printP.filmRender.grain.active = false
        printP.filmRender.halation.active = false
        printP.io.scanFilm = false
        printP = ParamsBuilder.digestParams(printP)
        let printSteps = stripeMeans(try await metal.simulate(image: input, params: printP).image)
        let printSpan = printSteps[4] - printSteps[0]
        print("[ToneCurve] print-ref steps=\(printSteps.map { String(format: "%.4f", $0) }.joined(separator: ", ")) span=\(String(format: "%.4f", printSpan))")

        // Flat linear baseline (`toneContrast = 0.0`) on HS-1800
        var flatP = printP
        flatP.io.scanFilm = true
        flatP.scanner.applyProfileDefaults(for: .hs1800)
        flatP.scanner.autoLevels = false
        flatP.scanner.toneContrast = 0.0
        flatP = ParamsBuilder.digestParams(flatP)
        let flatSteps = stripeMeans(try await metal.simulate(image: input, params: flatP).image)
        let flatSpan = flatSteps[4] - flatSteps[0]
        print("[ToneCurve] hs1800-flat(0.0) steps=\(flatSteps.map { String(format: "%.4f", $0) }.joined(separator: ", ")) span=\(String(format: "%.4f", flatSpan))")

        var spansByModel: [ScannerModel: Double] = [:]
        var shadowByModel: [ScannerModel: Double] = [:]
        for model in [ScannerModel.sp3000, .hs1800, .flextightX5, .drum] {
            var p = printP
            p.io.scanFilm = true
            p.scanner.applyProfileDefaults(for: model)
            p.scanner.autoLevels = false
            p.scanner.toneContrast = 1.0
            p = ParamsBuilder.digestParams(p)
            let gpuBuf = try await metal.simulate(image: input, params: p).image
            let cpuBuf = try await SimulationPipeline(params: p).simulate(image: input, params: p).image
            let gpuSteps = stripeMeans(gpuBuf)
            let cpuSteps = stripeMeans(cpuBuf)
            let span = gpuSteps[4] - gpuSteps[0]
            spansByModel[model] = span
            shadowByModel[model] = gpuSteps[0]
            print("[ToneCurve] \(model.rawValue) GPU=\(gpuSteps.map { String(format: "%.4f", $0) }.joined(separator: ", ")) span=\(String(format: "%.4f", span)) CPU_mid=\(String(format: "%.4f", cpuSteps[2]))")

            // Midgray (0 EV, index 2) must stay at ~0.466 sRGB
            XCTAssertEqual(gpuSteps[2], 0.4658, accuracy: 0.05, "\(model.rawValue) midgray drifted: \(gpuSteps[2])")
            // GPU/CPU parity across all 5 steps
            for i in 0..<evs.count {
                XCTAssertEqual(gpuSteps[i], cpuSteps[i], accuracy: 0.015, "\(model.rawValue) GPU/CPU mismatch at step \(i)")
            }
        }

        // Lab scanners (HS-1800, SP-3000) must deepen -2 EV shadows toward the Print path. The S-curve
        // mainly lowers the black and rolls off the white, so the -2..+2 EV span changes little; the span
        // is only checked against the Print path.
        let hsSpan = spansByModel[.hs1800]!
        let spSpan = spansByModel[.sp3000]!
        let flexSpan = spansByModel[.flextightX5]!
        let drumSpan = spansByModel[.drum]!
        XCTAssertLessThan(shadowByModel[.hs1800]!, flatSteps[0] - 0.04, "HS-1800 S-curve did not deepen -2 EV shadows")
        XCTAssertEqual(hsSpan, printSpan, accuracy: 0.12, "HS-1800 contrast span diverged too far from Print path (hs=\(hsSpan), print=\(printSpan))")
        XCTAssertEqual(spSpan, printSpan, accuracy: 0.12, "SP-3000 contrast span diverged too far from Print path (sp=\(spSpan), print=\(printSpan))")
        XCTAssertGreaterThan(spSpan, hsSpan, "SP-3000 should have higher contrast than HS-1800")
        XCTAssertGreaterThan(hsSpan, flexSpan, "HS-1800 should have higher contrast than Flextight X5")
        // Flextight X5 vs Drum is not ordered: their γ (1.25 / 1.20) and D_max (2.35 / 2.45) trade off.
        _ = drumSpan

        // Verify toneContrast = 1.5 increases contrast further without moving 0 EV midgray
        var hiP = flatP
        hiP.scanner.toneContrast = 1.5
        hiP = ParamsBuilder.digestParams(hiP)
        let hiSteps = stripeMeans(try await metal.simulate(image: input, params: hiP).image)
        let hiSpan = hiSteps[4] - hiSteps[0]
        print("[ToneCurve] hs1800-high(1.5) steps=\(hiSteps.map { String(format: "%.4f", $0) }.joined(separator: ", ")) span=\(String(format: "%.4f", hiSpan))")
        XCTAssertGreaterThan(hiSpan, hsSpan, "toneContrast=1.5 should increase contrast over 1.0")
        XCTAssertEqual(hiSteps[2], flatSteps[2], accuracy: 0.005, "toneContrast should not shift 0 EV midgray")

        // Verify reversal (positive) film is unaffected by toneContrast (its own characteristic curve is the viewing tone)
        var pos0 = printP
        pos0.film = try ProfileRepository.shared.profile(named: "kodak_ektachrome_100")
        pos0.io.scanFilm = true
        pos0.scanner.applyProfileDefaults(for: .hs1800)
        pos0.scanner.autoLevels = false
        pos0.scanner.toneContrast = 0.0
        pos0 = ParamsBuilder.digestParams(pos0)
        var pos1 = pos0
        pos1.scanner.toneContrast = 1.0
        pos1 = ParamsBuilder.digestParams(pos1)
        let pos0Steps = stripeMeans(try await metal.simulate(image: input, params: pos0).image)
        let pos1Steps = stripeMeans(try await metal.simulate(image: input, params: pos1).image)
        print("[ToneCurve] reversal ektachrome100 c=0.0:\(pos0Steps.map { String(format: "%.4f", $0) }.joined(separator: ", ")) c=1.0:\(pos1Steps.map { String(format: "%.4f", $0) }.joined(separator: ", "))")
        for i in 0..<evs.count {
            XCTAssertEqual(pos0Steps[i], pos1Steps[i], accuracy: 0.002, "Reversal film should bypass negative output tone curve at step \(i)")
        }
    }
}

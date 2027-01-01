import CoreGraphics
import Foundation
import ImageIO
import XCTest
@testable import SpektrafilmCore

final class MetalParityTests: XCTestCase {

    private func makeGradientImage(width: Int, height: Int) -> ImageBuffer {
        var data = [Float](repeating: 0, count: width * height * 3)
        for y in 0..<height {
            let fy = Float(y) / Float(max(height - 1, 1))
            for x in 0..<width {
                let fx = Float(x) / Float(max(width - 1, 1))
                let idx = (y * width + x) * 3
                data[idx]     = 0.02 + 0.88 * fx
                data[idx + 1] = 0.03 + 0.78 * (0.5 * fx + 0.5 * fy)
                data[idx + 2] = 0.02 + 0.82 * fy
            }
        }
        return ImageBuffer(width: width, height: height, channels: 3, data: data)
    }

    private func loadSampleImageBuffer(maxSize: Int = 256) throws -> ImageBuffer {
        let url = try XCTUnwrap(SpektrafilmResourceLocator.sampleChartURL)
        let decoded = try ProRAWDecoder.decode(url: url, maxLongEdge: maxSize)
        return decoded.buffer
    }

    private func compareBuffers(_ a: ImageBuffer, _ b: ImageBuffer) -> (maxAbs: Float, meanAbs: Float) {
        precondition(a.width == b.width && a.height == b.height && a.channels == b.channels)
        var maxAbs: Float = 0
        var sumAbs: Double = 0
        for i in 0..<a.data.count {
            let diff = abs(a.data[i] - b.data[i])
            if diff > maxAbs { maxAbs = diff }
            sumAbs += Double(diff)
        }
        return (maxAbs, Float(sumAbs / Double(max(a.data.count, 1))))
    }

    func testMetalPrintPipelineParityPortraAndFuji() async throws {
        let metal = MetalSimulationBackend.shared
        try XCTSkipIf(!metal.isMetalAvailable, "Metal device unavailable")

        let input = makeGradientImage(width: 64, height: 64)
        let stockPairs: [(String, String)] = [
            ("kodak_portra_400", "kodak_portra_endura"),
            ("fujifilm_pro_400h", "fujifilm_crystal_archive_typeii"),
        ]

        for (film, printStock) in stockPairs {
            var params = try ParamsBuilder.createParams(filmProfile: film, printProfile: printStock)
            params.io.inputColorSpace = "sRGB"
            params.io.inputCCTFDecoding = false
            params.io.outputColorSpace = "Display P3"
            params.io.outputCCTFEncoding = true
            params.camera.autoExposure = false
            params.filmRender.grain.active = false
            params.printRender.glare.active = false
            params.settings.useEnlargerLUT = true
            params.settings.useScannerLUT = true
            params = ParamsBuilder.digestParams(params)

            let cpu = SimulationPipeline(params: params)
            let cpuResult = try await cpu.simulate(image: input, params: params)
            let gpuResult = try await metal.simulate(image: input, params: params)

            XCTAssertEqual(gpuResult.backendName, "Metal GPU")
            XCTAssertEqual(gpuResult.image.width, cpuResult.image.width)
            XCTAssertEqual(gpuResult.image.height, cpuResult.image.height)
            XCTAssertTrue(gpuResult.image.data.allSatisfy(\.isFinite))

            let stats = compareBuffers(gpuResult.image, cpuResult.image)
            print(String(format: "[MetalParity] %@+%@: maxAbs=%.3e meanAbs=%.3e (GPU=%.1fms CPU=%.1fms)",
                         film, printStock, stats.maxAbs, stats.meanAbs,
                         gpuResult.totalElapsedTime * 1000.0, cpuResult.totalElapsedTime * 1000.0))
            XCTAssertLessThan(stats.maxAbs, 5e-3, "\(film)+\(printStock) max GPU vs CPU error exceeded 5e-3")
        }
    }

    func testLimitedCouplers() async throws {
        let metal = MetalSimulationBackend.shared
        try XCTSkipIf(!metal.isMetalAvailable)
        let image = makeGradientImage(width: 64, height: 64)
        for stock in ["kodak_portra_400", "fujifilm_velvia_100"] {
            var p = try ParamsBuilder.createParams(filmProfile: stock)
            p.io.scanFilm = true
            p.camera.autoExposure = false
            p.filmRender.grain.active = false
            p.filmRender.dirCouplers.amount = 2
            p.filmRender.dirCouplers.inhibitionInterlayer = 2
            let cpu = try await SimulationPipeline(params: p).simulate(image: image, params: p)
            let gpu = try await metal.simulate(image: image, params: p)
            XCTAssertLessThan(compareBuffers(gpu.image, cpu.image).maxAbs, 5e-3)
        }
    }

    func testMetalScanFilmAndSpatialEffectsParity() async throws {
        let metal = MetalSimulationBackend.shared
        try XCTSkipIf(!metal.isMetalAvailable, "Metal device unavailable")

        let input = makeGradientImage(width: 64, height: 64)

        // 1. scan_film positive slide (Kodak Ektachrome 100) with halation + DIR couplers
        var scanParams = try ParamsBuilder.createParams(filmProfile: "kodak_ektachrome_100", printProfile: "kodak_portra_endura")
        scanParams.io.inputColorSpace = "sRGB"
        scanParams.io.inputCCTFDecoding = false
        scanParams.io.scanFilm = true
        scanParams.camera.autoExposure = false
        scanParams.filmRender.grain.active = false
        scanParams.filmRender.halation.active = true
        scanParams.filmRender.dirCouplers.active = true
        scanParams = ParamsBuilder.digestParams(scanParams)

        let cpuScan = try await SimulationPipeline(params: scanParams).simulate(image: input, params: scanParams)
        let gpuScan = try await metal.simulate(image: input, params: scanParams)
        let scanStats = compareBuffers(gpuScan.image, cpuScan.image)
        print(String(format: "[MetalParity] scan_film E100: maxAbs=%.3e meanAbs=%.3e", scanStats.maxAbs, scanStats.meanAbs))
        XCTAssertLessThan(scanStats.maxAbs, 5e-3, "scan_film GPU vs CPU error exceeded 5e-3")

        // 2. Mallett2019 + optical diffusion filter + oklch gamut compression
        var diffParams = try ParamsBuilder.createParams()
        diffParams.io.inputColorSpace = "sRGB"
        diffParams.io.inputCCTFDecoding = false
        diffParams.settings.rgbToRawMethod = "mallett2019"
        diffParams.camera.autoExposure = false
        diffParams.camera.diffusionFilter = DiffusionFilterParams(active: true, filterFamily: "black_pro_mist", strength: 0.5)
        diffParams.filmRender.grain.active = false
        diffParams.printRender.glare.active = false
        diffParams.settings.useEnlargerLUT = true
        diffParams.settings.useScannerLUT = true
        diffParams = ParamsBuilder.digestParams(diffParams)

        let cpuDiff = try await SimulationPipeline(params: diffParams).simulate(image: input, params: diffParams)
        let gpuDiff = try await metal.simulate(image: input, params: diffParams)
        let diffStats = compareBuffers(gpuDiff.image, cpuDiff.image)
        print(String(format: "[MetalParity] mallett2019+diffusion: maxAbs=%.3e meanAbs=%.3e", diffStats.maxAbs, diffStats.meanAbs))
        XCTAssertLessThan(diffStats.maxAbs, 5e-3, "mallett2019+diffusion GPU vs CPU error exceeded 5e-3")
    }

    func testMetalSampleChartParityAndPerformanceTiming() async throws {
        let metal = MetalSimulationBackend.shared
        try XCTSkipIf(!metal.isMetalAvailable, "Metal device unavailable")

        let input = try loadSampleImageBuffer(maxSize: 256)
        var params = try ParamsBuilder.createParams(filmProfile: "kodak_portra_400", printProfile: "kodak_portra_endura")
        params.io.inputColorSpace = "ITU-R BT.2020"
        params.io.inputCCTFDecoding = false
        params.io.outputColorSpace = "Display P3"
        params.io.outputCCTFEncoding = true
        params.camera.autoExposure = false
        params.filmRender.grain.active = false
        params.printRender.glare.active = false
        params.settings.useEnlargerLUT = true
        params.settings.useScannerLUT = true
        params = ParamsBuilder.digestParams(params)

        // Warm up GPU LUT cache & pipelines
        _ = try await metal.simulate(image: input, params: params)
        let gpuResult = try await metal.simulate(image: input, params: params)
        let cpuResult = try await SimulationPipeline(params: params).simulate(image: input, params: params)

        let stats = compareBuffers(gpuResult.image, cpuResult.image)
        print(String(
            format: "[MetalPerf] sample_chart %dx%d: maxAbs=%.3e meanAbs=%.3e | warm GPU=%.1fms vs CPU=%.1fms (%.1fx speedup)",
            input.width, input.height, stats.maxAbs, stats.meanAbs,
            gpuResult.totalElapsedTime * 1000.0,
            cpuResult.totalElapsedTime * 1000.0,
            cpuResult.totalElapsedTime / max(gpuResult.totalElapsedTime, 1e-6)
        ))
        XCTAssertLessThan(stats.maxAbs, 5e-3, "sample_chart GPU vs CPU max error exceeded 5e-3")
        XCTAssertLessThan(gpuResult.totalElapsedTime, cpuResult.totalElapsedTime, "Warm Metal GPU should outperform CPU")
    }

    func testMetalDeterministicGrain() async throws {
        let metal = MetalSimulationBackend(grainSeedSalt: 77)
        try XCTSkipIf(!metal.isMetalAvailable, "Metal device unavailable")

        let input = makeGradientImage(width: 48, height: 48)
        var params = try ParamsBuilder.createParams()
        params.io.inputColorSpace = "sRGB"
        params.camera.autoExposure = false
        params.filmRender.grain.active = true
        params = ParamsBuilder.digestParams(params)

        let run1 = try await metal.simulate(image: input, params: params)
        let run2 = try await metal.simulate(image: input, params: params)
        XCTAssertEqual(run1.image.data, run2.image.data, "Metal GPU grain with fixed seed salt should be deterministic")

        let otherSaltBackend = MetalSimulationBackend(grainSeedSalt: 999)
        let run3 = try await otherSaltBackend.simulate(image: input, params: params)
        XCTAssertNotEqual(run1.image.data, run3.image.data, "Different seed salts should vary grain pattern")
    }

    func testMetalEnlargerLensBlurParity() async throws {
        let metal = MetalSimulationBackend.shared
        try XCTSkipIf(!metal.isMetalAvailable, "Metal device unavailable")

        // High-contrast vertical bar so enlarger lensBlur produces a strong, measurable edge blur
        let w = 64, h = 64
        var data = [Float](repeating: 0.04, count: w * h * 3)
        for y in 16..<48 {
            for x in 24..<40 {
                let idx = (y * w + x) * 3
                data[idx] = 0.85
                data[idx + 1] = 0.82
                data[idx + 2] = 0.78
            }
        }
        let input = ImageBuffer(width: w, height: h, channels: 3, data: data)

        var sharpParams = try ParamsBuilder.createParams(filmProfile: "kodak_portra_400", printProfile: "kodak_portra_endura")
        sharpParams.io.inputColorSpace = "sRGB"
        sharpParams.io.inputCCTFDecoding = false
        sharpParams.camera.autoExposure = false
        let pixelSizeUM = 35_000.0 / 6048.0
        sharpParams.camera.filmFormatMM = Double(w) * (35.0 / 6048.0)
        sharpParams.filmRender.grain.active = false
        sharpParams.filmRender.halation.active = false
        sharpParams.printRender.glare.active = false
        sharpParams.enlarger.lensBlurUM = 0.0
        sharpParams.settings.useEnlargerLUT = true
        sharpParams.settings.useScannerLUT = true
        sharpParams = ParamsBuilder.digestParams(sharpParams)

        var blurredParams = sharpParams
        blurredParams.enlarger.lensBlurUM = 3.0 * pixelSizeUM

        let gpuSharp = try await metal.simulate(image: input, params: sharpParams)
        let gpuBlurred = try await metal.simulate(image: input, params: blurredParams)
        let cpuBlurred = try await SimulationPipeline(params: blurredParams).simulate(image: input, params: blurredParams)

        let blurEffect = compareBuffers(gpuSharp.image, gpuBlurred.image)
        let parity = compareBuffers(gpuBlurred.image, cpuBlurred.image)
        print(String(format: "[MetalLensBlur] effectMaxDiff=%.3e | GPU vs CPU maxAbs=%.3e meanAbs=%.3e",
                     blurEffect.maxAbs, parity.maxAbs, parity.meanAbs))
        XCTAssertGreaterThan(blurEffect.maxAbs, 0.05, "A three-pixel enlarger blur must visibly blur the printed image on GPU")
        XCTAssertLessThan(parity.maxAbs, 5e-3, "enlarger.lensBlurUM GPU vs CPU error exceeded 5e-3")
    }

    func testMetalGPU3DLUTResolutions17And33ParityAndTiming() async throws {
        let metal = MetalSimulationBackend()
        try XCTSkipIf(!metal.isMetalAvailable, "Metal device unavailable")

        let input = makeGradientImage(width: 64, height: 64)

        for lutRes in [17, 33] {
            metal.clearCaches()
            var params = try ParamsBuilder.createParams(filmProfile: "kodak_portra_400", printProfile: "kodak_portra_endura")
            params.io.inputColorSpace = "sRGB"
            params.io.inputCCTFDecoding = false
            params.io.outputColorSpace = "Display P3"
            params.camera.autoExposure = false
            params.filmRender.grain.active = false
            params.printRender.glare.active = false
            params.settings.useEnlargerLUT = true
            params.settings.useScannerLUT = true
            params.settings.lutResolution = lutRes
            params = ParamsBuilder.digestParams(params)

            // Cold run builds TC + 3D LUTs on GPU
            let gpuCold = try await metal.simulate(image: input, params: params)
            // Change print exposure slightly to force enlarger 3D LUT rebuild while keeping TC LUT cached
            var rebuildParams = params
            rebuildParams.enlarger.yFilterShift = 10.0
            let gpuRebuild = try await metal.simulate(image: input, params: rebuildParams)
            let cpuResult = try await SimulationPipeline(params: params).simulate(image: input, params: params)

            let parity = compareBuffers(gpuCold.image, cpuResult.image)
            let lutSetupMs = (gpuRebuild.timings["lut_setup"] ?? gpuRebuild.totalElapsedTime) * 1000.0
            print(String(
                format: "[Metal3DLUT res=%d] GPU vs CPU maxAbs=%.3e meanAbs=%.3e | cold=%.1fms rebuildTotal=%.1fms lut_setup=%.2fms",
                lutRes, parity.maxAbs, parity.meanAbs,
                gpuCold.totalElapsedTime * 1000.0,
                gpuRebuild.totalElapsedTime * 1000.0,
                lutSetupMs
            ))
            XCTAssertLessThan(parity.maxAbs, 5e-3, "GPU 3D LUT res=\(lutRes) exceeded 5e-3 vs CPU")
            XCTAssertLessThan(gpuRebuild.totalElapsedTime, 2.0, "GPU 3D LUT res=\(lutRes) rebuild took too long")
        }
    }

    func testMetalPositiveSlideFilmsScanFilmParity() async throws {
        let metal = MetalSimulationBackend.shared
        try XCTSkipIf(!metal.isMetalAvailable, "Metal device unavailable")

        let input = makeGradientImage(width: 48, height: 48)
        for slideStock in ["kodak_ektachrome_100", "fujifilm_velvia_100"] {
            var params = try ParamsBuilder.createParams(filmProfile: slideStock, printProfile: "kodak_portra_endura")
            XCTAssertTrue(params.film.isPositive, "\(slideStock) should be a positive slide stock")
            params.io.inputColorSpace = "sRGB"
            params.io.inputCCTFDecoding = false
            params.io.scanFilm = true
            params.camera.autoExposure = false
            params.filmRender.grain.active = false
            params.printRender.glare.active = false
            params.settings.useScannerLUT = true
            params = ParamsBuilder.digestParams(params)

            let cpuResult = try await SimulationPipeline(params: params).simulate(image: input, params: params)
            let gpuResult = try await metal.simulate(image: input, params: params)
            let parity = compareBuffers(gpuResult.image, cpuResult.image)
            print(String(format: "[MetalSlide] %@ (scanFilm=true): maxAbs=%.3e meanAbs=%.3e",
                         slideStock, parity.maxAbs, parity.meanAbs))
            XCTAssertLessThan(parity.maxAbs, 5e-3, "\(slideStock) scanFilm=true GPU vs CPU error exceeded 5e-3")

            // Verify positive tone polarity (bright corner > dark corner, never inverted)
            let darkPx = gpuResult.image.pixel(x: 0, y: 0)
            let brightPx = gpuResult.image.pixel(x: 47, y: 47)
            let darkLuma = 0.2126 * darkPx.x + 0.7152 * darkPx.y + 0.0722 * darkPx.z
            let brightLuma = 0.2126 * brightPx.x + 0.7152 * brightPx.y + 0.0722 * brightPx.z
            XCTAssertGreaterThan(brightLuma, darkLuma + 0.2, "\(slideStock) positive slide output should not be inverted")
        }
    }

    func testMetalConcurrentAndCancelledStressTest() async throws {
        let metal = MetalSimulationBackend()
        try XCTSkipIf(!metal.isMetalAvailable, "Metal device unavailable")

        let input = makeGradientImage(width: 64, height: 64)
        var params = try ParamsBuilder.createParams()
        params.io.inputColorSpace = "sRGB"
        params.camera.autoExposure = false
        params.filmRender.grain.active = false
        params.printRender.glare.active = false
        params = ParamsBuilder.digestParams(params)

        // 1. Concurrent stress test: 6 parallel tasks serialized by AsyncSerialGate must all match bit-for-bit
        let results: [SimulationResult] = try await withThrowingTaskGroup(of: SimulationResult.self) { group in
            for _ in 0..<6 {
                group.addTask {
                    try await metal.simulate(image: input, params: params)
                }
            }
            var collected: [SimulationResult] = []
            for try await r in group {
                collected.append(r)
            }
            return collected
        }
        XCTAssertEqual(results.count, 6)
        for r in results.dropFirst() {
            XCTAssertEqual(r.image.data, results[0].image.data, "Concurrent Metal simulations must be race-free and bit-identical")
        }

        // 2. Cooperative cancellation: pre-cancelled task throws CancellationError cleanly
        let cancelledTask = Task { () -> SimulationResult in
            try Task.checkCancellation()
            return try await metal.simulate(image: input, params: params)
        }
        cancelledTask.cancel()
        do {
            _ = try await cancelledTask.value
            XCTFail("Expected CancellationError for cancelled task")
        } catch is CancellationError {
            // Expected
        }

        // 3. Cancel queued task while another GPU simulation is in flight, then ensure backend stays healthy
        let bigInput = makeGradientImage(width: 256, height: 256)
        let blocker = Task {
            try await metal.simulate(image: bigInput, params: params)
        }
        let queued = Task {
            try await metal.simulate(image: bigInput, params: params)
        }
        queued.cancel()
        _ = try await blocker.value
        do {
            _ = try await queued.value
            // If queued happened to execute before cancel took effect, that's also non-crashing; otherwise CancellationError
        } catch is CancellationError {
            // Expected clean cancellation
        }

        // Verify backend still runs cleanly after cancellation
        let postCancel = try await metal.simulate(image: input, params: params)
        XCTAssertEqual(postCancel.image.data, results[0].image.data)
    }

    func testMetalJzAzBzAndCAM16UCSGamutCompressionParityAndNoCPUFallback() async throws {
        let metal = MetalSimulationBackend.shared
        try XCTSkipIf(!metal.isMetalAvailable, "Metal device unavailable")

        let input = makeGradientImage(width: 48, height: 48)
        for algo in ["jzazbz", "cam16ucs"] {
            var params = try ParamsBuilder.createParams(filmProfile: "kodak_portra_400", printProfile: "kodak_portra_endura")
            params.io.inputColorSpace = "sRGB"
            params.io.inputCCTFDecoding = false
            params.io.outputColorSpace = "Display P3"
            params.io.outputGamutCompress.algorithm = algo
            params.camera.autoExposure = false
            params.filmRender.grain.active = false
            params.printRender.glare.active = false
            params.settings.useEnlargerLUT = true
            params.settings.useScannerLUT = true
            params = ParamsBuilder.digestParams(params)

            let cpuResult = try await SimulationPipeline(params: params).simulate(image: input, params: params)
            let gpuResult = try await metal.simulate(image: input, params: params)

            XCTAssertEqual(gpuResult.backendName, "Metal GPU")
            XCTAssertTrue(gpuResult.image.data.allSatisfy(\.isFinite))
            let parity = compareBuffers(gpuResult.image, cpuResult.image)
            print(String(format: "[MetalGamut %@] GPU vs CPU maxAbs=%.3e meanAbs=%.3e", algo, parity.maxAbs, parity.meanAbs))
            XCTAssertLessThan(parity.maxAbs, 5e-3, "\(algo) GPU vs CPU error exceeded 5e-3")

            // With glare active, GPU must still run on Metal (no CPU fallback) and remain finite.
            var glareParams = params
            glareParams.printRender.glare.active = true
            glareParams.printRender.glare.percent = 0.03
            let gpuGlare = try await metal.simulate(image: input, params: glareParams)
            XCTAssertEqual(gpuGlare.backendName, "Metal GPU", "\(algo) with glare must stay on Metal GPU")
            XCTAssertTrue(gpuGlare.image.data.allSatisfy(\.isFinite))
        }
    }

    func testDegenerateReinhardKneeAndBoostHighlightsWithoutHalationStayFiniteAndMatchCPU() async throws {
        let metal = MetalSimulationBackend.shared
        try XCTSkipIf(!metal.isMetalAvailable, "Metal device unavailable")

        let input = makeGradientImage(width: 32, height: 32)
        var params = try ParamsBuilder.createParams()
        params.io.inputColorSpace = "sRGB"
        params.io.inputCCTFDecoding = false
        params.camera.autoExposure = false
        params.filmRender.grain.active = false
        params.printRender.glare.active = false
        params.filmRender.halation.active = false
        params.filmRender.halation.boostEV = 1.5
        params.io.outputGamutCompress.algorithm = "oklch"
        params.io.outputGamutCompress.knee = SIMD3(0.8, 0.5, 6.0) // threshold > limit
        params.io.outputGamutCompress.lightnessCompression = SIMD3(0.7, 0.5, 2.2) // threshold > limit
        params.settings.useEnlargerLUT = true
        params.settings.useScannerLUT = true
        params = ParamsBuilder.digestParams(params)

        let cpuResult = try await SimulationPipeline(params: params).simulate(image: input, params: params)
        let gpuResult = try await metal.simulate(image: input, params: params)

        XCTAssertTrue(cpuResult.image.data.allSatisfy(\.isFinite), "CPU output must stay finite when threshold >= limit")
        XCTAssertTrue(gpuResult.image.data.allSatisfy(\.isFinite), "GPU output must stay finite when threshold >= limit")
        let parity = compareBuffers(gpuResult.image, cpuResult.image)
        XCTAssertLessThan(parity.maxAbs, 5e-3, "boostHighlights without halation + degenerate knee must match CPU")
    }
}

import XCTest
@testable import SpektrafilmCore

final class HiddenAdjustmentsTests: XCTestCase {
    func testDefaultsAndPads() throws {
        let repo = ProfileRepository.shared
        func clean(_ p: RuntimePhotoParams, _ base: RuntimePhotoParams) {
            XCTAssertFalse(p.hasHiddenFilmChanges(from: base))
            XCTAssertFalse(p.hasHiddenEffectsChanges(from: base))
            XCTAssertFalse(p.hasHiddenPrintChanges(from: base))
            XCTAssertFalse(p.hasHiddenScannerChanges(from: base))
        }
        for film in repo.filmProfiles {
            for paper in repo.printProfiles {
                let p = PhotoLook.baseline(film: film, print: paper)
                clean(p, p)
            }
        }
        let look = LookPreset.dusk.look
        let film = try repo.profile(named: look.film)
        let paper = try repo.profile(named: look.print)
        let base = PhotoLook.baseline(film: film, print: paper)
        var p = try look.apply(to: base, film: film, print: paper)
        clean(p, base)
        p.enlarger.yFilterShift += 1
        p.enlarger.mFilterShift += 1
        p.printRender.densityCurvesMorph.gammaFactorFast += 0.1
        p.printRender.densityCurvesMorph.gammaFactorSlow += 0.1
        p.scanner.negativeGammaRatio.x += 0.1
        p.filmRender.dirCouplers.amount += 0.1
        p.filmRender.halation.scatterSpatialScale += 0.1
        p.camera.diffusionFilter.spatialScale += 0.1
        p.scanner.chromaNREnabled = true
        p.scanner.chromaNRAmount = 0.4
        p.scanner.unsharpMaskEnabled = true
        p.scanner.unsharpMaskAmount = 0.6
        clean(p, base)
        for model in ScannerModel.allCases {
            p.scanner.applyProfileDefaults(for: model)
            clean(p, base)
        }
    }

    func testIndividualChanges() throws {
        func check<P>(_ original: P, _ changed: (P, P) -> Bool, _ edits: [(inout P) -> Void], line: UInt = #line) {
            XCTAssertFalse(changed(original, original), line: line)
            for (i, edit) in edits.enumerated() {
                var p = original
                edit(&p)
                XCTAssertTrue(changed(p, original), "edit \(i)", line: line)
            }
        }
        let base = try ParamsBuilder.createParams(filmProfile: "kodak_portra_400")
        check(ProRAWDecodeParams(), { $0.hasHiddenRAWChanges(from: $1) }, [
            { $0.boostAmount += 0.1 },
            { $0.boostShadowAmount += 0.1 },
            { $0.extendedDynamicRangeAmount += 0.1 },
            { $0.isGamutMappingEnabled.toggle() },
        ])
        check(base, { $0.hasHiddenFilmChanges(from: $1) }, [
            { $0.camera.lensBlurUM += 0.1 },
            { $0.camera.filterUV.x += 0.1 },
            { $0.camera.filterIR.x += 0.1 },
            { $0.settings.rgbToRawMethod = "arctic2026beta04" },
            { $0.io.inputGamutCompress.knee.x += 0.1 },
        ])
        check(base, { $0.hasHiddenEffectsChanges(from: $1) }, [
            { $0.filmRender.grain.sublayersActive.toggle() },
            { $0.filmRender.halation.halationSpatialScale += 0.1 },
            { $0.filmRender.halation.boostEV += 0.1 },
            { $0.filmRender.halation.boostRange += 0.1 },
            { $0.filmRender.halation.protectEV += 0.1 },
            { $0.filmRender.halation.scatterCoreUM.x += 0.1 },
            { $0.filmRender.halation.scatterTailUM.x += 0.1 },
            { $0.filmRender.halation.halationFirstSigmaUM.x += 0.1 },
            { $0.filmRender.halation.halationNBounces += 1 },
            { $0.filmRender.halation.halationBounceDecay += 0.1 },
            { $0.filmRender.halation.halationRenormalize.toggle() },
            { $0.filmRender.dirCouplers.inhibitionSamelayer += 0.1 },
            { $0.filmRender.dirCouplers.gammaSamelayerRGB.x += 0.1 },
            { $0.filmRender.dirCouplers.diffusionSizeUM += 0.1 },
            { $0.filmRender.dirCouplers.diffusionTailUM += 0.1 },
            { $0.filmRender.dirCouplers.diffusionTailWeight += 0.1 },
            { $0.camera.diffusionFilter.haloWarmth += 0.1 },
            { $0.camera.diffusionFilter.coreIntensity += 0.1 },
            { $0.camera.diffusionFilter.coreSize += 0.1 },
            { $0.camera.diffusionFilter.haloIntensity += 0.1 },
            { $0.camera.diffusionFilter.haloSize += 0.1 },
            { $0.camera.diffusionFilter.bloomIntensity += 0.1 },
            { $0.camera.diffusionFilter.bloomSize += 0.1 },
        ])
        check(base, { $0.hasHiddenPrintChanges(from: $1) }, [
            { $0.settings.neutralPrintFiltersFromDatabase.toggle() },
            { $0.enlarger.illuminant = "D65" },
            { $0.enlarger.cFilterNeutral += 0.1 },
            { $0.enlarger.mFilterNeutral += 0.1 },
            { $0.enlarger.yFilterNeutral += 0.1 },
            { $0.enlarger.printExposureCompensation.toggle() },
            { $0.enlarger.normalizePrintExposure.toggle() },
            { $0.enlarger.preflashYFilterShift += 0.1 },
            { $0.enlarger.preflashMFilterShift += 0.1 },
            { $0.enlarger.lensBlurUM += 0.1 },
            { $0.enlarger.paperBlurUM += 0.1 },
            { $0.enlarger.diffusionFilter.active.toggle() },
            { $0.enlarger.diffusionFilter.filterFamily = "test" },
            { $0.enlarger.diffusionFilter.strength += 0.1 },
            { $0.enlarger.diffusionFilter.spatialScale += 0.1 },
            { $0.enlarger.diffusionFilter.haloWarmth += 0.1 },
            { $0.printRender.densityCurvesMorph.active.toggle() },
            { $0.printRender.densityCurvesMorph.gammaFactorRed += 0.1 },
            { $0.printRender.densityCurvesMorph.gammaFactorGreen += 0.1 },
            { $0.printRender.densityCurvesMorph.gammaFactorBlue += 0.1 },
            { $0.printRender.densityCurvesMorph.developerExhaustion += 0.1 },
            { $0.printRender.glare.active.toggle() },
            { $0.printRender.glare.percent += 0.1 },
            { $0.printRender.glare.roughness += 0.1 },
            { $0.printRender.glare.blur += 0.1 },
        ])
        check(base, { $0.hasHiddenScannerChanges(from: $1) }, [
            { $0.scanner.chromaNRSigmaUM += 0.1 },
            { $0.scanner.unsharpMaskSigmaUM += 0.1 },
            { $0.scanner.lensBlurUM += 0.1 },
            { $0.io.outputGamutCompress.knee.x += 0.1 },
        ])
    }
}

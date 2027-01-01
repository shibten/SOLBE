public extension ProRAWDecodeParams {
    func hasHiddenRAWChanges(from base: Self) -> Bool {
        return boostAmount != base.boostAmount
            || boostShadowAmount != base.boostShadowAmount
            || extendedDynamicRangeAmount != base.extendedDynamicRangeAmount
            || isGamutMappingEnabled != base.isGamutMappingEnabled
    }
}

public extension RuntimePhotoParams {
    func hasHiddenFilmChanges(from base: Self) -> Bool {
        return camera.lensBlurUM != base.camera.lensBlurUM
            || camera.filterUV != base.camera.filterUV
            || camera.filterIR != base.camera.filterIR
            || settings.rgbToRawMethod != base.settings.rgbToRawMethod
            || io.inputGamutCompress != base.io.inputGamutCompress
    }

    func hasHiddenEffectsChanges(from base: Self) -> Bool {
        return filmRender.grain.sublayersActive != base.filmRender.grain.sublayersActive
            || filmRender.halation.halationSpatialScale != base.filmRender.halation.halationSpatialScale
            || filmRender.halation.boostEV != base.filmRender.halation.boostEV
            || filmRender.halation.boostRange != base.filmRender.halation.boostRange
            || filmRender.halation.protectEV != base.filmRender.halation.protectEV
            || filmRender.halation.scatterCoreUM != base.filmRender.halation.scatterCoreUM
            || filmRender.halation.scatterTailUM != base.filmRender.halation.scatterTailUM
            || filmRender.halation.halationFirstSigmaUM != base.filmRender.halation.halationFirstSigmaUM
            || filmRender.halation.halationNBounces != base.filmRender.halation.halationNBounces
            || filmRender.halation.halationBounceDecay != base.filmRender.halation.halationBounceDecay
            || filmRender.halation.halationRenormalize != base.filmRender.halation.halationRenormalize
            || filmRender.dirCouplers.inhibitionSamelayer != base.filmRender.dirCouplers.inhibitionSamelayer
            || filmRender.dirCouplers.gammaSamelayerRGB != base.filmRender.dirCouplers.gammaSamelayerRGB
            || filmRender.dirCouplers.diffusionSizeUM != base.filmRender.dirCouplers.diffusionSizeUM
            || filmRender.dirCouplers.diffusionTailUM != base.filmRender.dirCouplers.diffusionTailUM
            || filmRender.dirCouplers.diffusionTailWeight != base.filmRender.dirCouplers.diffusionTailWeight
            || camera.diffusionFilter.haloWarmth != base.camera.diffusionFilter.haloWarmth
            || camera.diffusionFilter.coreIntensity != base.camera.diffusionFilter.coreIntensity
            || camera.diffusionFilter.coreSize != base.camera.diffusionFilter.coreSize
            || camera.diffusionFilter.haloIntensity != base.camera.diffusionFilter.haloIntensity
            || camera.diffusionFilter.haloSize != base.camera.diffusionFilter.haloSize
            || camera.diffusionFilter.bloomIntensity != base.camera.diffusionFilter.bloomIntensity
            || camera.diffusionFilter.bloomSize != base.camera.diffusionFilter.bloomSize
    }

    func hasHiddenPrintChanges(from base: Self) -> Bool {
        return settings.neutralPrintFiltersFromDatabase != base.settings.neutralPrintFiltersFromDatabase
            || enlarger.illuminant != EnlargerParams().illuminant
            || enlarger.cFilterNeutral != base.enlarger.cFilterNeutral
            || enlarger.mFilterNeutral != base.enlarger.mFilterNeutral
            || enlarger.yFilterNeutral != base.enlarger.yFilterNeutral
            || enlarger.printExposureCompensation != base.enlarger.printExposureCompensation
            || enlarger.normalizePrintExposure != base.enlarger.normalizePrintExposure
            || enlarger.preflashYFilterShift != base.enlarger.preflashYFilterShift
            || enlarger.preflashMFilterShift != base.enlarger.preflashMFilterShift
            || enlarger.lensBlurUM != base.enlarger.lensBlurUM
            || enlarger.paperBlurUM != base.enlarger.paperBlurUM
            || enlarger.diffusionFilter != base.enlarger.diffusionFilter
            || printRender.densityCurvesMorph.active != base.printRender.densityCurvesMorph.active
            || printRender.densityCurvesMorph.gammaFactorRed != base.printRender.densityCurvesMorph.gammaFactorRed
            || printRender.densityCurvesMorph.gammaFactorGreen != base.printRender.densityCurvesMorph.gammaFactorGreen
            || printRender.densityCurvesMorph.gammaFactorBlue != base.printRender.densityCurvesMorph.gammaFactorBlue
            || printRender.densityCurvesMorph.developerExhaustion != base.printRender.densityCurvesMorph.developerExhaustion
            || printRender.glare != base.printRender.glare
    }

    func hasHiddenScannerChanges(from base: Self) -> Bool {
        let optics = !io.scanFilm && !scanner.autoLevels ? ScannerParams().optics : defaultScannerOptics
        return scanner.chromaNRSigmaUM != optics.chromaNRSigmaUM
            || scanner.unsharpMaskSigmaUM != optics.unsharpMaskSigmaUM
            || scanner.lensBlurUM != optics.lensBlurUM
            || io.outputGamutCompress != base.io.outputGamutCompress
    }
}

import CoreGraphics
import Foundation
import ImageIO
import Metal
import OpticalBokehKit
import os
import Photos
import PhotosUI
import SpektrafilmCore
import SwiftUI
import UniformTypeIdentifiers

extension EditorViewModel {
    // MARK: - Section & Tab Modification Tracking + Per-Section Reset

    /// Stock-aware default baseline for the currently selected film/print/enlarger illuminant.
    internal func baselineParamsForCurrentStocks() -> RuntimePhotoParams {
        let key = "\(params.film.info.stock)|\(params.print.info.stock)|\(params.film.isPositive)|\(params.enlarger.illuminant)"
        if cachedBaselineStockKey == key, let cached = cachedBaselineParams {
            return cached
        }
        let base = PhotoLook.baseline(film: params.film, print: params.print, illuminant: params.enlarger.illuminant)
        cachedBaselineStockKey = key
        cachedBaselineParams = base
        return base
    }

    // ProRAW sections
    var isProRAWExpertModified: Bool {
        if params.camera.autoExposure || params.camera.autoExposureMethod != CameraParams().autoExposureMethod { return true }
        let def = activeProRAWDefaults
        let proRAWParams = activeProRAWParams
        return proRAWParams.localToneMapAmount != def.localToneMapAmount
            || proRAWParams.saturation != def.saturation
            || proRAWParams.vibrance != def.vibrance
            || proRAWParams.colorNoiseReduction != def.colorNoiseReduction
            || proRAWParams.luminanceNoiseReduction != def.luminanceNoiseReduction
            || proRAWParams.hasHiddenRAWChanges(from: def)
    }

    var isProRAWToneAndWhiteBalanceModified: Bool {
        let def = activeProRAWDefaults
        let proRAWParams = activeProRAWParams
        return isProRAWExpertModified || proRAWParams.exposureEV != def.exposureEV
            || proRAWParams.temperature != nil
            || proRAWParams.tint != nil
    }

    func resetProRAWToneAndWhiteBalanceSection() {
        params.camera.autoExposureMethod = CameraParams().autoExposureMethod
        let def = activeProRAWDefaults
        var updated = activeProRAWParams
        updated.colorNoiseReduction = def.colorNoiseReduction
        updated.luminanceNoiseReduction = def.luminanceNoiseReduction
        updated.isGamutMappingEnabled = def.isGamutMappingEnabled
        updated.localToneMapAmount = def.localToneMapAmount
        updated.boostAmount = def.boostAmount
        updated.boostShadowAmount = def.boostShadowAmount
        updated.extendedDynamicRangeAmount = def.extendedDynamicRangeAmount
        updated.exposureEV = def.exposureEV
        updated.temperature = nil
        updated.tint = nil
        updated.saturation = def.saturation
        updated.vibrance = def.vibrance
        var camera = params.camera
        camera.autoExposure = false
        updateRAWExposureControls(decodeParams: updated, camera: camera, forBypass: bypassFilmSimulation)
    }

    // Film sections
    var isFilmExposureModified: Bool {
        let defCam = CameraParams()
        return params.camera.exposureCompensationEV != defCam.exposureCompensationEV
            || params.camera.filmFormatMM != defCam.filmFormatMM
            || params.io.filmAspectRatio != defaultFilmAspectRatio
            || params.filmRender.densityCurveGamma != 1.0
    }

    var isFilmOpticsModified: Bool {
        let defCam = CameraParams()
        let defSettings = SettingsParams()
        return params.camera.lensBlurUM != defCam.lensBlurUM
            || params.settings.rgbToRawMethod != defSettings.rgbToRawMethod
    }

    func resetFilmExposureSection() {
        let defCam = CameraParams()
        var updated = params
        updated.camera.exposureCompensationEV = defCam.exposureCompensationEV
        updated.camera.filmFormatMM = defCam.filmFormatMM
        updated.io.filmAspectRatio = defaultFilmAspectRatio
        updated.filmRender.densityCurveGamma = 1.0
        params = updated
    }

    func resetFilmOpticsSection() {
        let defCam = CameraParams()
        let defSettings = SettingsParams()
        var updated = params
        updated.camera.lensBlurUM = defCam.lensBlurUM
        updated.settings.rgbToRawMethod = defSettings.rgbToRawMethod
        params = updated
    }

    // Effects sections
    var isGrainModified: Bool {
        let grain = params.filmRender.grain
        let base = baselineParamsForCurrentStocks().filmRender.grain
        return grain.active != base.active || grain.agxParticleAreaUM2 != base.agxParticleAreaUM2 || isGrainExpertModified
    }

    var isGrainExpertModified: Bool {
        params.filmRender.grain.sublayersActive != baselineParamsForCurrentStocks().filmRender.grain.sublayersActive
    }

    var isHalationModified: Bool {
        let value = params.filmRender.halation
        let base = baselineParamsForCurrentStocks().filmRender.halation
        return value.active != base.active || value.halationAmount != base.halationAmount
            || value.scatterAmount != base.scatterAmount || isHalationExpertModified
    }

    var isHalationExpertModified: Bool {
        var value = params.filmRender.halation
        let base = baselineParamsForCurrentStocks().filmRender.halation
        value.halationAmount = base.halationAmount
        value.scatterAmount = base.scatterAmount
        value.active = base.active
        value.scatterTailWeight = base.scatterTailWeight
        value.halationStrength = base.halationStrength
        return value != base
    }

    var isDirCouplersModified: Bool {
        let value = params.filmRender.dirCouplers
        let base = baselineParamsForCurrentStocks().filmRender.dirCouplers
        return value.active != base.active || value.amount != base.amount
            || value.inhibitionInterlayer != base.inhibitionInterlayer || isDirCouplersExpertModified
    }

    var isDirCouplersExpertModified: Bool {
        var value = params.filmRender.dirCouplers
        let base = baselineParamsForCurrentStocks().filmRender.dirCouplers
        value.inhibitionInterlayer = base.inhibitionInterlayer
        value.active = base.active
        value.gammaInterlayerRToGB = base.gammaInterlayerRToGB
        value.gammaInterlayerGToRB = base.gammaInterlayerGToRB
        value.gammaInterlayerBToRG = base.gammaInterlayerBToRG
        return value != base
    }

    var isCameraDiffusionModified: Bool {
        params.camera.diffusionFilter != DiffusionFilterParams()
    }

    var isCameraDiffusionExpertModified: Bool {
        var value = params.camera.diffusionFilter
        let base = DiffusionFilterParams()
        value.active = base.active
        value.strength = base.strength
        value.filterFamily = base.filterFamily
        return value != base
    }

    func resetGrainSection() {
        var updated = params
        let defaults = baselineParamsForCurrentStocks().filmRender.grain
        updated.filmRender.grain.active = defaults.active
        updated.filmRender.grain.agxParticleAreaUM2 = defaults.agxParticleAreaUM2
        updated.filmRender.grain.sublayersActive = defaults.sublayersActive
        params = updated
    }

    func resetHalationSection() {
        var updated = params
        updated.filmRender.halation = baselineParamsForCurrentStocks().filmRender.halation
        params = updated
    }

    func resetDirCouplersSection() {
        var updated = params
        updated.filmRender.dirCouplers = baselineParamsForCurrentStocks().filmRender.dirCouplers
        params = updated
    }

    func resetCameraDiffusionSection() {
        var updated = params
        updated.camera.diffusionFilter = DiffusionFilterParams()
        params = updated
    }

    // Print sections
    var isPrintFiltrationModified: Bool {
        params.enlarger.yFilterShift != 0 || params.enlarger.mFilterShift != 0 || isPrintFiltrationExpertModified
    }

    var isPrintFiltrationExpertModified: Bool {
        let base = baselineParamsForCurrentStocks()
        return params.enlarger.illuminant != EnlargerParams().illuminant
            || params.settings.neutralPrintFiltersFromDatabase != true
            || params.enlarger.cFilterNeutral != base.enlarger.cFilterNeutral
            || params.enlarger.mFilterNeutral != base.enlarger.mFilterNeutral
            || params.enlarger.yFilterNeutral != base.enlarger.yFilterNeutral
    }

    var isPrintExposureModified: Bool {
        let def = EnlargerParams()
        return params.enlarger.printExposure != def.printExposure
            || params.printRender.densityCurvesMorph.gammaFactor != 1.0
            || params.printRender.densityCurvesMorph.gammaFactorFast != 1.0
            || params.printRender.densityCurvesMorph.gammaFactorSlow != 1.0
            || isPrintExposureExpertModified
    }

    var isPrintExposureExpertModified: Bool {
        let def = EnlargerParams()
        var morph = params.printRender.densityCurvesMorph
        let base = baselineParamsForCurrentStocks().printRender.densityCurvesMorph
        morph.gammaFactor = base.gammaFactor
        morph.gammaFactorFast = base.gammaFactorFast
        morph.gammaFactorSlow = base.gammaFactorSlow
        return isPrintPreflashModified || morph != base || params.enlarger.printExposureCompensation != def.printExposureCompensation
            || params.enlarger.normalizePrintExposure != def.normalizePrintExposure
    }

    var isPrintPreflashModified: Bool {
        params.enlarger.preflashExposure != 0.0
            || params.enlarger.preflashYFilterShift != 0.0
            || params.enlarger.preflashMFilterShift != 0.0
    }

    var isPrintGlareModified: Bool {
        params.printRender.glare != baselineParamsForCurrentStocks().printRender.glare
    }

    var isEnlargerModified: Bool {
        params.enlarger.diffusionFilter != DiffusionFilterParams() || isEnlargerExpertModified
    }

    var isEnlargerExpertModified: Bool {
        var filter = params.enlarger.diffusionFilter
        let base = DiffusionFilterParams()
        filter.active = base.active
        filter.filterFamily = base.filterFamily
        filter.strength = base.strength
        return filter != base
            || params.enlarger.lensBlurUM != EnlargerParams.referenceLensBlurUM
            || params.enlarger.paperBlurUM != EnlargerParams.referencePaperBlurUM
    }

    func resetPrintFiltrationSection() {
        var updated = params
        updated.enlarger.yFilterShift = 0.0
        updated.enlarger.mFilterShift = 0.0
        updated.enlarger.illuminant = EnlargerParams().illuminant
        updated.settings.neutralPrintFiltersFromDatabase = true
        let defaults = EnlargerParams()
        updated.enlarger.cFilterNeutral = defaults.cFilterNeutral
        updated.enlarger.mFilterNeutral = defaults.mFilterNeutral
        updated.enlarger.yFilterNeutral = defaults.yFilterNeutral
        updated = ParamsBuilder.applyDatabaseNeutralPrintFilters(updated)
        params = updated
    }

    func resetPrintExposureSection() {
        let def = EnlargerParams()
        var updated = params
        updated.enlarger.printExposure = def.printExposure
        updated.printRender.densityCurvesMorph = baselineParamsForCurrentStocks().printRender.densityCurvesMorph
        updated.enlarger.printExposureCompensation = def.printExposureCompensation
        updated.enlarger.normalizePrintExposure = def.normalizePrintExposure
        updated.enlarger.preflashExposure = 0.0
        updated.enlarger.preflashYFilterShift = 0.0
        updated.enlarger.preflashMFilterShift = 0.0
        params = updated
    }

    func resetPrintGlareSection() {
        params.printRender.glare = baselineParamsForCurrentStocks().printRender.glare
    }

    func resetEnlargerSection() {
        var updated = params
        updated.enlarger.diffusionFilter = DiffusionFilterParams()
        updated.enlarger.lensBlurUM = EnlargerParams.referenceLensBlurUM
        updated.enlarger.paperBlurUM = EnlargerParams.referencePaperBlurUM
        params = updated
    }

    // Scanner sections
    var isScannerColorModified: Bool {
        params.enlarger.yFilterShift != 0 || params.enlarger.mFilterShift != 0
            || isScannerColorExpertModified
    }

    var isScannerColorExpertModified: Bool {
        params.film.isNegative && params.scanner.negativeGammaRatio != SIMD3<Double>(repeating: 1)
    }

    func resetScannerColorSection() {
        var updated = params
        updated.enlarger.yFilterShift = 0
        updated.enlarger.mFilterShift = 0
        if updated.film.isNegative { updated.scanner.negativeGammaRatio = SIMD3(repeating: 1) }
        params = updated
    }

    var isScannerToneModified: Bool {
        let def = ScannerParams()
        return isScannerOpticsModified
            || params.scanner.whiteLevelShift != def.whiteLevelShift
            || params.scanner.blackLevelShift != def.blackLevelShift
            || params.scanner.toneContrast != def.toneContrast
    }

    var isScannerOpticsModified: Bool {
        params.scanner.optics != params.defaultScannerOptics
    }

    var isScannerGamutModified: Bool {
        params.io.outputGamutCompress != OutputGamutCompressSpec()
    }

    func resetScannerToneSection() {
        let def = ScannerParams()
        var updated = params
        let defOptics = updated.defaultScannerOptics
        updated.scanner.optics = defOptics
        updated.scanner.whiteLevelShift = def.whiteLevelShift
        updated.scanner.blackLevelShift = def.blackLevelShift
        updated.scanner.toneContrast = def.toneContrast
        params = updated
    }

    func resetScannerGamutSection() {
        var updated = params
        updated.io.outputGamutCompress = OutputGamutCompressSpec()
        params = updated
    }

}

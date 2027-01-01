import XCTest
@testable import SpektrafilmCore

final class CouplerLimitTests: XCTestCase {
    func testNeutral() {
        for film in ProfileRepository.shared.filmProfiles {
            let x = film.data.logExposure
            let d = film.data.densityCurves
            let minimum = NanMath.nanMinAxis0(d)
            let curves = d.map { [$0[0] - minimum.x, $0[1] - minimum.y, $0[2] - minimum.z] }
            var dc = PhotoLook.baseline(film: film, print: ProfileRepository.shared.printProfiles[0]).filmRender.dirCouplers
            for inter in film.info.stock == "kodak_portra_400" ? [1.0, 1.2] : [1.0] {
                dc.inhibitionInterlayer = inter
                let m = Couplers.computeDirCouplersMatrix(dc)
                let actual = Couplers.effectiveMatrix(Couplers.limited(dc, curves: curves, exposure: x, positive: film.isPositive))
                for (a, b) in [(m.r0, actual.r0), (m.r1, actual.r1), (m.r2, actual.r2)] {
                    for c in 0..<3 { XCTAssertEqual((a[c] * dc.amount).bitPattern, b[c].bitPattern, film.info.stock) }
                }
            }
            dc.inhibitionInterlayer = 1
            dc.active = true
            dc.diffusionSizeUM = 0
            for gamma in [0.4, 0.7, 1.0, 1.5, 2.0] {
                let limit = Couplers.amountLimit(dc, curves: curves, exposure: x, positive: film.isPositive)
                let values = x.map { $0 / gamma }
                let raw = DoubleImage(width: x.count, height: 1, channels: 3, data: values.flatMap { [$0, $0, $0] })
                let base = DensityCurves.interpolateExposureToDensity(raw, densityCurves: curves, logExposure: x,
                                                                     gammaFactor: SIMD3(repeating: gamma))
                func render(_ amount: Double) -> [Double] {
                    dc.amount = amount
                    return Couplers.applyDensityCorrectionDirCouplers(
                        densityCMY: base, logRaw: raw, pixelSizeUM: 1, logExposure: x, densityCurves: curves,
                        dirCouplers: dc, profileType: film.isPositive ? "positive" : "negative", gammaFactor: gamma).data
                }
                let capped = render(limit)
                func error(_ other: [Double]) -> Double { zip(capped, other).map { abs($0 - $1) }.max()! }
                XCTAssertLessThan(error(render(limit.nextDown)), 1e-10, film.info.stock)
                XCTAssertEqual(capped, render(limit * 10))
                if gamma == 1 { XCTAssertLessThanOrEqual(error(base.data), 0.02, film.info.stock) }
                let m = Couplers.effectiveMatrix(Couplers.limited(dc, curves: curves, exposure: x, positive: film.isPositive))
                for i in 1..<x.count {
                    let a = curves[i - 1], b = curves[i]
                    let delta = (b[0] - a[0]) * m.r0 + (b[1] - a[1]) * m.r1 + (b[2] - a[2]) * m.r2
                    XCTAssertLessThan((film.isPositive ? -delta : delta).max(), x[i] - x[i - 1])
                }
            }
        }
    }
}

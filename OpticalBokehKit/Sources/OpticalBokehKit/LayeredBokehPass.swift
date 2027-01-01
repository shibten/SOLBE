import Foundation
@preconcurrency import Metal

/// Exact mirror of `LayerUniforms` in `Shaders/OpticalBokeh.metal` (112 bytes).
private struct LayerUniforms {
    var levelSize: SIMD2<UInt32>
    var levelShift: UInt32
    var windowRadius: Int32

    var aThis: Float
    var bThis: Float
    var aNext: Float
    var bNext: Float

    var cThis: Float
    var cMemberHi: Float
    var levelScale: Float
    var cMemberLo: Float

    var sourceIsCleanBg: UInt32
    var isFirstComposite: UInt32
    var rowOffset: UInt32 = 0
    var fgFilled: UInt32 = 0

    var splitMode: UInt32 = 0
    var rCoreInnerPx: Float = 0
    var rCoreOuterPx: Float = 0
    var haloScale: Float = 1

    var tileOrigin: SIMD2<UInt32> = .zero
    var tileSize: SIMD2<UInt32> = .zero

    var minKnownFraction: Float = LayeredBokehPass.defaultMinKnownFraction
    var lpad0: Float = 0
    var lpad1: Float = 0
    var lpad2: Float = 0
}

/// Exact mirror of `TileResolveParams` in `Shaders/OpticalBokeh.metal` (32 bytes).
private struct TileResolveParams {
    var tileOrigin: SIMD2<UInt32>
    var writeOffset: SIMD2<UInt32>
    var writeSize: SIMD2<UInt32>
    var pad: SIMD2<UInt32> = .zero
}

/// Exact mirror of `PullRegionParams` in `Shaders/OpticalBokeh.metal` (32 bytes).
private struct PullRegionParams {
    var coarseOrigin: SIMD2<UInt32>
    var coarseSize: SIMD2<UInt32>
    var fineOrigin: SIMD2<UInt32>
    var fullFineSize: SIMD2<UInt32>
}

/// Exact mirror of `PushRegionParams` in `Shaders/OpticalBokeh.metal` (32 bytes).
private struct PushRegionParams {
    var regionOrigin: SIMD2<UInt32>
    var fineOrigin: SIMD2<UInt32>
    var fullFineSize: SIMD2<UInt32>
    var pad: SIMD2<UInt32> = .zero
}

/// `BokehQuality.layered`: depth-binned exact scatter, composited far-to-near.
///
/// The signed-CoC axis is cut into geometric bins. Each bin is scattered densely with every pixel's
/// own lens PSF at the resolution where that PSF spans about `maxKernelRadiusPx` texels, then the
/// bins are composited back-to-front. See the "LAYERED MODE" section of `OpticalBokeh.metal`.
final class LayeredBokehPass: @unchecked Sendable {
    /// Floor of the scatter's known-mass normaliser as a share of the PSF mass (`layeredScatter`):
    /// defaults to 0 now that `layeredFgFillInit`/`layeredBuildSource` propagate true background (`bgKnown`)
    /// under occluders structurally, without fading thin wires. Kept for diagnostic override (`DIAG_MIN_KNOWN`).
    static let defaultMinKnownFraction: Float = 0.0
    /// Diagnostic override of `defaultMinKnownFraction` (0 restores the unfloored normalisation).
    var minKnownFraction: Float = LayeredBokehPass.defaultMinKnownFraction
    /// Diagnostic: hidden-content fill of foreground bins under nearer occluders (`layeredFgFillInit`).
    var debugForegroundFillEnabled = true

    /// Point lights split off the bin sources (Ultra's specular extraction, filled by the renderer): each
    /// entry is scattered at full resolution with its exact PSF, weighted by the bins' hat weights and
    /// normalised by the bin's known mask exactly like the diffuse members.
    struct Specular {
        var count: MTLBuffer
        var list: MTLBuffer
        var tileCount: MTLBuffer
        var tileIndices: MTLBuffer
        var tileGrid: SIMD2<UInt32>
        /// Per-entry CoC that picks the depth bin.
        var binCoC: MTLBuffer
        /// Indirect dispatch buffer populated by `prepareSpecularIndirectDispatch`.
        var specIndirect: MTLBuffer?
    }

    /// Working textures of one resolution level, reused by every bin on that level.
    private final class Level {
        let width: Int
        let height: Int
        let color: MTLTexture      // premultiplied member colour + member weight
        let known: MTLTexture      // known weight + PSF CoC
        let out: MTLTexture        // blurred premultiplied colour + alpha (or halo sumB/sumM in splitMode==2)
        let norm: MTLTexture       // blurred known mask N (normalises the full-resolution specular split)
        let rawOccupancy: MTLTexture
        let occupancy: MTLTexture  // 16x16 tile occupancy, dilated by the scatter window
        private var _haloAux: MTLTexture?

        /// Lazily allocated `.rgba16Float` texture for Halo partial sums `(sumMrgb, acc)` at coarse levels (~6 MB on 12MP).
        func haloAux(device: MTLDevice) throws -> MTLTexture {
            if let t = _haloAux { return t }
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: width, height: height, mipmapped: false)
            d.usage = [.shaderRead, .shaderWrite]
            d.storageMode = .private
            guard let t = device.makeTexture(descriptor: d) else {
                throw BokehError.textureAllocationFailed("OpticalBokeh.Layered.HaloAux (\(width)x\(height))")
            }
            t.label = "OpticalBokeh.Layered.HaloAux"
            _haloAux = t
            return t
        }

        init(device: MTLDevice, width: Int, height: Int, level: Int) throws {
            self.width = width
            self.height = height
            func make(_ format: MTLPixelFormat, _ w: Int, _ h: Int, _ label: String) throws -> MTLTexture {
                let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: w, height: h, mipmapped: false)
                d.usage = [.shaderRead, .shaderWrite]
                d.storageMode = .private
                guard let t = device.makeTexture(descriptor: d) else {
                    throw BokehError.textureAllocationFailed("\(label) (\(w)x\(h))")
                }
                t.label = label
                return t
            }
            let tw = (width + 15) / 16
            let th = (height + 15) / 16
            color = try make(.rgba16Float, width, height, "OpticalBokeh.Layered.Color.L\(level)")
            known = try make(.rg16Float, width, height, "OpticalBokeh.Layered.Known.L\(level)")
            out = try make(.rgba16Float, width, height, "OpticalBokeh.Layered.Out.L\(level)")
            norm = try make(.r16Float, width, height, "OpticalBokeh.Layered.Norm.L\(level)")
            rawOccupancy = try make(.r16Float, tw, th, "OpticalBokeh.Layered.RawOcc.L\(level)")
            occupancy = try make(.r16Float, tw, th, "OpticalBokeh.Layered.Occupancy.L\(level)")
        }
    }

    private final class Resources: @unchecked Sendable {
        static let maxFieldNodes = 256
        let width: Int
        let height: Int
        let accum: MTLTexture
        /// Per-source PSF lookups of the current bin (`layeredPrepareTaps`), level-sized region at the top left.
        let tapDesc: MTLTexture
        let tapIdx: MTLTexture
        /// Per-field-node discrete mass of the current bin's PSF over its scatter window (`layeredKernelMass`).
        let kernelMass: MTLBuffer
        var levels: [Int: Level] = [:]

        init(device: MTLDevice, width: Int, height: Int) throws {
            self.width = width
            self.height = height
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: width, height: height, mipmapped: false)
            d.usage = [.shaderRead, .shaderWrite]
            d.storageMode = .private
            guard let t = device.makeTexture(descriptor: d) else {
                throw BokehError.textureAllocationFailed("OpticalBokeh.Layered.Accum (\(width)x\(height))")
            }
            t.label = "OpticalBokeh.Layered.Accum"
            accum = t
            func make(_ format: MTLPixelFormat, _ label: String) throws -> MTLTexture {
                let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: false)
                d.usage = [.shaderRead, .shaderWrite]
                d.storageMode = .private
                guard let t = device.makeTexture(descriptor: d) else {
                    throw BokehError.textureAllocationFailed("\(label) (\(width)x\(height))")
                }
                t.label = label
                return t
            }
            tapDesc = try make(.rgba16Float, "OpticalBokeh.Layered.TapDesc")
            tapIdx = try make(.rg8Uint, "OpticalBokeh.Layered.TapIdx")
            guard let km = device.makeBuffer(length: Self.maxFieldNodes * MemoryLayout<Float>.stride, options: .storageModePrivate) else {
                throw BokehError.textureAllocationFailed("OpticalBokeh.Layered.KernelMass")
            }
            km.label = "OpticalBokeh.Layered.KernelMass"
            kernelMass = km
        }

        func level(_ l: Int, device: MTLDevice) throws -> Level {
            if let existing = levels[l] { return existing }
            let s = 1 << l
            let lvl = try Level(device: device, width: (width + s - 1) / s, height: (height + s - 1) / s, level: l)
            levels[l] = lvl
            return lvl
        }
    }

    /// A bin runs at the coarsest level whose texel is still at most `1 / texelsPerMinRadius` of the
    /// smallest blur radius among its members, so reduced resolution never softens anything that is
    /// not already blurred much more. Bins touching the focus plane therefore always run at full res.
    static let texelsPerMinRadius: Float = 6.0
    /// Upper bound on scatter taps in one compute dispatch (worst case, before per-texel culling).
    static let maxTapsPerDispatch: Double = 4.0e8
    /// With `betweenBands`, a new command buffer is started once this much scatter work has been encoded.
    static let maxTapsPerCommandBuffer: Double = 4 * maxTapsPerDispatch
    /// Ratio between neighbouring bin centres on the |CoC| axis.
    static let binRatio: Float = 1.5
    /// |CoC| of the first bin centre next to the focus plane, in full-resolution pixels.
    static let firstBinRadiusPx: Float = 0.75

    private let device: MTLDevice
    private let buildSourcePipeline: MTLComputePipelineState
    private let tileReducePipeline: MTLComputePipelineState
    private let occupancyPipeline: MTLComputePipelineState
    private let prepareTapsPipeline: MTLComputePipelineState
    private let scatterPipeline: MTLComputePipelineState
    private let kernelMassPipeline: MTLComputePipelineState
    private let clearForegroundAccumPipeline: MTLComputePipelineState
    private let compositePipeline: MTLComputePipelineState
    private let resolvePipeline: MTLComputePipelineState
    private let snapshotSpecCoCPipeline: MTLComputePipelineState
    internal let specularScatterPipeline: MTLComputePipelineState
    private let prepareSpecIndirectPipeline: MTLComputePipelineState
    private let fgFillInitPipeline: MTLComputePipelineState
    private let fillPullPipeline: MTLComputePipelineState
    private let fillPullRegionPipeline: MTLComputePipelineState
    private let fillTopPipeline: MTLComputePipelineState
    private let fillPushRegionPipeline: MTLComputePipelineState
    /// `fgFillTop` / `layeredFgFillPushRegion` take Ultra's layer bounds; `[0]` (no boundaries) selects layer 0 = everything.
    private let fillBounds: MTLBuffer

    private let lock = NSLock()
    private var idle: [Resources] = []
    private var poolEpoch: UInt64 = 0

    init(device: MTLDevice, makePipeline: (String) throws -> MTLComputePipelineState) throws {
        assert(MemoryLayout<LayerUniforms>.stride == 112, "LayerUniforms Swift/Metal ABI mismatch")
        assert(MemoryLayout<PullRegionParams>.stride == 32, "PullRegionParams Swift/Metal ABI mismatch")
        assert(MemoryLayout<PushRegionParams>.stride == 32, "PushRegionParams Swift/Metal ABI mismatch")
        self.device = device
        buildSourcePipeline = try makePipeline("layeredBuildSource")
        tileReducePipeline = try makePipeline("layeredTileReduce")
        occupancyPipeline = try makePipeline("layeredTileOccupancy")
        prepareTapsPipeline = try makePipeline("layeredPrepareTaps")
        scatterPipeline = try makePipeline("layeredScatter")
        kernelMassPipeline = try makePipeline("layeredKernelMass")
        clearForegroundAccumPipeline = try makePipeline("layeredClearForegroundAccum")
        compositePipeline = try makePipeline("layeredComposite")
        resolvePipeline = try makePipeline("layeredResolve")
        snapshotSpecCoCPipeline = try makePipeline("layeredSnapshotSpecCoC")
        specularScatterPipeline = try makePipeline("layeredSpecularScatter")
        prepareSpecIndirectPipeline = try makePipeline("prepareSpecularIndirectDispatch")
        fgFillInitPipeline = try makePipeline("layeredFgFillInit")
        fillPullPipeline = try makePipeline("pullCleanBackgroundLevel")
        fillPullRegionPipeline = try makePipeline("pullCleanBackgroundLevelRegion")
        fillTopPipeline = try makePipeline("fgFillTop")
        fillPushRegionPipeline = try makePipeline("layeredFgFillPushRegion")
        var zeroBounds: [Float] = [0, 0, 0, 0]
        guard let fb = device.makeBuffer(bytes: &zeroBounds, length: 16, options: .storageModeShared) else {
            throw BokehError.textureAllocationFailed("layered fill bounds")
        }
        fillBounds = fb
    }

    func releaseCachedResources() {
        lock.lock()
        poolEpoch &+= 1
        idle.removeAll(keepingCapacity: false)
        lock.unlock()
    }

    // MARK: - Encoding

    /// Copies each specular entry's CoC into `binCoC`.
    func encodeSnapshotSpecCoC(
        enc: MTLComputeCommandEncoder,
        specCount: MTLBuffer,
        specList: MTLBuffer,
        binCoC: MTLBuffer,
        specIndirect: MTLBuffer? = nil
    ) {
        enc.setComputePipelineState(snapshotSpecCoCPipeline)
        enc.setBuffer(specCount, offset: 0, index: 0)
        enc.setBuffer(specList, offset: 0, index: 1)
        enc.setBuffer(binCoC, offset: 0, index: 2)
        let tg = MTLSize(width: 256, height: 1, depth: 1)
        if let specIndirect {
            enc.dispatchThreadgroups(indirectBuffer: specIndirect, indirectBufferOffset: 0, threadsPerThreadgroup: tg)
        } else {
            enc.dispatchThreads(MTLSize(width: 262144, height: 1, depth: 1), threadsPerThreadgroup: tg)
        }
    }

    /// Encodes every layered pass into `enc`. `bindUniforms` binds the frame's `BokehUniforms` at buffer index 0.
    /// `beginBin(layer, tile, tileCount)`, if given, is called before each depth bin and returns the encoder to continue
    /// with (the renderer ends the current encoder there to signal GPU progress, and may move on to a new
    /// command buffer). `betweenBands`, if given, does the same between the scatter bands of one bin, so a long
    /// render never sits in a single command buffer. `currentCommandBuffer` returns the buffer in use.
    /// Pull-push fill of colour and CoC of this-or-farther foreground into the pixels of nearer occluders.
    private func encodeForegroundFill(
        enc: MTLComputeCommandEncoder, lu: inout LayerUniforms, source: MTLTexture, cocDepth: MTLTexture,
        rgb: [MTLTexture], cd: [MTLTexture], fullGrid: MTLSize,
        readRegion: (origin: SIMD2<Int>, size: SIMD2<Int>),
        tileLocalLevel0: Bool = false,
        bindUniforms: (MTLComputeCommandEncoder) -> Void
    ) {
        let luLength = MemoryLayout<LayerUniforms>.stride
        let pullParamsLength = MemoryLayout<PullRegionParams>.stride
        let pushParamsLength = MemoryLayout<PushRegionParams>.stride
        func tg(_ w: Int, _ h: Int, _ m: Int) -> MTLSize { MTLSize(width: min(w, m), height: min(h, m), depth: 1) }
        func tg(_ t: MTLTexture, _ m: Int) -> MTLSize { tg(t.width, t.height, m) }
        func grid(_ t: MTLTexture) -> MTLSize { MTLSize(width: t.width, height: t.height, depth: 1) }
        var layer: UInt32 = 0
        let count = rgb.count

        func dispatchInit(origin: SIMD2<UInt32>, size: MTLSize) {
            var srcOrigin = origin
            enc.setComputePipelineState(fgFillInitPipeline)
            enc.setTexture(source, index: 0)
            enc.setTexture(cocDepth, index: 1)
            enc.setTexture(rgb[0], index: 2)
            enc.setTexture(cd[0], index: 3)
            bindUniforms(enc)
            enc.setBytes(&lu, length: luLength, index: 1)
            enc.setBytes(&srcOrigin, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 2)
            enc.dispatchThreads(size, threadsPerThreadgroup: tg(size.width, size.height, 16))
        }

        if tileLocalLevel0 {
            // Populate full-image level 1 (`rgb[1]`/`cd[1]`) in chunks that fit inside the tile-sized
            // level-0 scratch (`rgb[0]`/`cd[0]`), keeping the coarse pyramid bit-identical to full-res.
            let w1 = rgb[1].width
            let h1 = rgb[1].height
            let stepX = max((rgb[0].width - 2) / 2, 1)
            let stepY = max((rgb[0].height - 2) / 2, 1)
            var cy0 = 0
            while cy0 < h1 {
                let cy1 = min(cy0 + stepY, h1)
                let fy0 = max(2 * cy0 - 1, 0)
                let fy1 = min(2 * cy1 + 1, fullGrid.height)
                var cx0 = 0
                while cx0 < w1 {
                    let cx1 = min(cx0 + stepX, w1)
                    let fx0 = max(2 * cx0 - 1, 0)
                    let fx1 = min(2 * cx1 + 1, fullGrid.width)
                    dispatchInit(origin: SIMD2<UInt32>(UInt32(fx0), UInt32(fy0)),
                                 size: MTLSize(width: fx1 - fx0, height: fy1 - fy0, depth: 1))
                    var rp = PullRegionParams(
                        coarseOrigin: SIMD2<UInt32>(UInt32(cx0), UInt32(cy0)),
                        coarseSize: SIMD2<UInt32>(UInt32(cx1 - cx0), UInt32(cy1 - cy0)),
                        fineOrigin: SIMD2<UInt32>(UInt32(fx0), UInt32(fy0)),
                        fullFineSize: SIMD2<UInt32>(UInt32(fullGrid.width), UInt32(fullGrid.height))
                    )
                    enc.setComputePipelineState(fillPullRegionPipeline)
                    enc.setTexture(rgb[0], index: 0)
                    enc.setTexture(cd[0], index: 1)
                    enc.setTexture(rgb[1], index: 2)
                    enc.setTexture(cd[1], index: 3)
                    enc.setBytes(&rp, length: pullParamsLength, index: 0)
                    enc.dispatchThreads(MTLSize(width: cx1 - cx0, height: cy1 - cy0, depth: 1),
                                        threadsPerThreadgroup: tg(cx1 - cx0, cy1 - cy0, 16))
                    cx0 = cx1
                }
                cy0 = cy1
            }
            if count > 2 {
                enc.setComputePipelineState(fillPullPipeline)
                for l in 1..<(count - 1) {
                    enc.setTexture(rgb[l], index: 0)
                    enc.setTexture(cd[l], index: 1)
                    enc.setTexture(rgb[l + 1], index: 2)
                    enc.setTexture(cd[l + 1], index: 3)
                    enc.dispatchThreads(grid(rgb[l + 1]), threadsPerThreadgroup: tg(rgb[l + 1], 16))
                }
            }
        } else {
            dispatchInit(origin: .zero, size: fullGrid)
            enc.setComputePipelineState(fillPullPipeline)
            for l in 0..<(count - 1) {
                enc.setTexture(rgb[l], index: 0)
                enc.setTexture(cd[l], index: 1)
                enc.setTexture(rgb[l + 1], index: 2)
                enc.setTexture(cd[l + 1], index: 3)
                enc.dispatchThreads(grid(rgb[l + 1]), threadsPerThreadgroup: tg(rgb[l + 1], 16))
            }
        }
        enc.setComputePipelineState(fillTopPipeline)
        enc.setTexture(rgb[count - 1], index: 0)
        enc.setTexture(cd[count - 1], index: 1)
        bindUniforms(enc)
        enc.setBuffer(fillBounds, offset: 0, index: 1)
        enc.setBytes(&layer, length: 4, index: 2)
        enc.dispatchThreads(grid(rgb[count - 1]), threadsPerThreadgroup: tg(rgb[count - 1], 8))
        // Push only the footprint of the level-0 region the caller reads (`layeredBuildSource` stays
        // inside the tile): level l needs level l+1 wherever its bilinear upsample samples, so each
        // coarser rectangle is the finer one halved plus a 2-texel margin. Texels outside are never read.
        var rects = [(x0: Int, y0: Int, x1: Int, y1: Int)](repeating: (0, 0, 0, 0), count: count)
        rects[0] = (max(readRegion.origin.x, 0), max(readRegion.origin.y, 0),
                    min(readRegion.origin.x + readRegion.size.x, fullGrid.width),
                    min(readRegion.origin.y + readRegion.size.y, fullGrid.height))
        for l in 1..<count {
            let f = rects[l - 1]
            rects[l] = (max(f.x0 / 2 - 2, 0), max(f.y0 / 2 - 2, 0),
                        min((f.x1 + 1) / 2 + 2, rgb[l].width), min((f.y1 + 1) / 2 + 2, rgb[l].height))
        }
        let pushStop = tileLocalLevel0 ? 1 : 0
        if count - 2 >= pushStop {
            enc.setComputePipelineState(fillPushRegionPipeline)
            for l in stride(from: count - 2, through: pushStop, by: -1) {
                let r = rects[l]
                guard r.x1 > r.x0, r.y1 > r.y0 else { continue }
                var rp = PushRegionParams(
                    regionOrigin: SIMD2<UInt32>(UInt32(r.x0), UInt32(r.y0)),
                    fineOrigin: .zero,
                    fullFineSize: SIMD2<UInt32>(UInt32(rgb[l].width), UInt32(rgb[l].height))
                )
                enc.setTexture(rgb[l + 1], index: 0)
                enc.setTexture(cd[l + 1], index: 1)
                enc.setTexture(rgb[l], index: 2)
                enc.setTexture(cd[l], index: 3)
                bindUniforms(enc)
                enc.setBuffer(fillBounds, offset: 0, index: 1)
                enc.setBytes(&layer, length: 4, index: 2)
                enc.setBytes(&rp, length: pushParamsLength, index: 3)
                enc.dispatchThreads(MTLSize(width: r.x1 - r.x0, height: r.y1 - r.y0, depth: 1),
                                    threadsPerThreadgroup: tg(rgb[l], 16))
            }
        }
        if tileLocalLevel0 {
            let r0 = rects[0]
            if r0.x1 > r0.x0, r0.y1 > r0.y0 {
                let w0 = r0.x1 - r0.x0
                let h0 = r0.y1 - r0.y0
                let origin0 = SIMD2<UInt32>(UInt32(r0.x0), UInt32(r0.y0))
                dispatchInit(origin: origin0, size: MTLSize(width: w0, height: h0, depth: 1))
                var rp = PushRegionParams(
                    regionOrigin: origin0,
                    fineOrigin: origin0,
                    fullFineSize: SIMD2<UInt32>(UInt32(fullGrid.width), UInt32(fullGrid.height))
                )
                enc.setComputePipelineState(fillPushRegionPipeline)
                enc.setTexture(rgb[1], index: 0)
                enc.setTexture(cd[1], index: 1)
                enc.setTexture(rgb[0], index: 2)
                enc.setTexture(cd[0], index: 3)
                bindUniforms(enc)
                enc.setBuffer(fillBounds, offset: 0, index: 1)
                enc.setBytes(&layer, length: 4, index: 2)
                enc.setBytes(&rp, length: pushParamsLength, index: 3)
                enc.dispatchThreads(MTLSize(width: w0, height: h0, depth: 1),
                                    threadsPerThreadgroup: tg(w0, h0, 16))
            }
        }
    }

    func encode(
        enc initialEncoder: MTLComputeCommandEncoder,
        currentCommandBuffer: () -> MTLCommandBuffer,
        bindUniforms: (MTLComputeCommandEncoder) -> Void,
        bins: [Bin],
        sourceLinearTexture: MTLTexture,
        cocDepth: MTLTexture,
        cleanBgRGB: MTLTexture,
        cleanBgCD: MTLTexture,
        atlasWithMips: MTLTexture,
        defocusAxisBuffer: MTLBuffer,
        fieldAxisBuffer: MTLBuffer,
        activeHalfExtents: MTLBuffer,
        activeRelFlux: MTLBuffer,
        destination: MTLTexture,
        reusableForegroundAccum: MTLTexture? = nil,
        foregroundSource: MTLTexture? = nil,
        edgeMatte: MTLTexture,
        edgeMatteCoC: MTLTexture,
        edgeMatteFar: MTLTexture,
        fillPyramidRGB: [MTLTexture] = [],
        fillPyramidCD: [MTLTexture] = [],
        specular: Specular? = nil,
        redraw: HighlightRedraw? = nil,
        forceTileGrid: (Int, Int)? = nil,
        beginBin: ((Int, Int, Int) throws -> MTLComputeCommandEncoder)? = nil,
        betweenBands: (() throws -> MTLComputeCommandEncoder)? = nil,
        section: ((String) throws -> MTLComputeCommandEncoder)? = nil,
        inpaintMidForeground: ((MTLComputeCommandEncoder, MTLTexture, MTLTexture, UnsafeRawPointer, Int, Bool) throws -> (MTLComputeCommandEncoder, Bool))? = nil
    ) throws {
        var enc = initialEncoder
        // Benchmark-only: starts a separately timed command buffer for the named section.
        func mark(_ label: @autoclosure () -> String) throws {
            if let section { enc = try section(label()) }
        }
        let width = sourceLinearTexture.width
        let height = sourceLinearTexture.height

        struct TilePlan {
            let origin: SIMD2<UInt32>
            let size: SIMD2<UInt32>
            let writeOffset: SIMD2<UInt32>
            let writeSize: SIMD2<UInt32>
        }

        // Automatically tile images larger than 16 MP (e.g. 24MP / 48MP iPhone ProRAW) with
        // overlapping PSF halo padding while keeping tile count low on high-RAM devices (e.g. 2x2 on 48MP)
        // so full-frame foreground fill passes and halo overlap stay minimal.
        let isUltraHighRes = width * height > 16_000_000
        let highRAM = ProcessInfo.processInfo.physicalMemory >= 7_000_000_000
        let tileThresholdPixels = 16_000_000
        let maxPaddedTilePixels = highRAM ? 22_000_000 : 14_000_000
        let maxBinRadiusPx = bins.map { $0.windowRadius * (1 << $0.level) }.max() ?? 64
        let tilePad = min(max(maxBinRadiusPx + 16, 64), highRAM ? 448 : 384)

        let (cols, rows): (Int, Int) = {
            if let fg = forceTileGrid, fg.0 >= 1, fg.1 >= 1 {
                return fg
            }
            guard width * height > tileThresholdPixels else { return (1, 1) }
            var c = 2
            var r = 2
            while ((width + c - 1) / c + 2 * tilePad) * ((height + r - 1) / r + 2 * tilePad) > maxPaddedTilePixels {
                if (width / c) >= (height / r) { c += 1 } else { r += 1 }
                if c >= 6 && r >= 6 { break }
            }
            return (c, r)
        }()

        var tiles: [TilePlan] = []
        if cols == 1 && rows == 1 {
            tiles.append(TilePlan(
                origin: .zero,
                size: SIMD2<UInt32>(UInt32(width), UInt32(height)),
                writeOffset: .zero,
                writeSize: SIMD2<UInt32>(UInt32(width), UInt32(height))
            ))
        } else {
            for ty in 0..<rows {
                let iy0 = ty * height / rows
                let iy1 = (ty + 1) * height / rows
                let oy = max(0, (iy0 - tilePad) & ~63) // 64px aligned -> zero mip phase shift up to level 6
                let ey = min(height, iy1 + tilePad)
                for tx in 0..<cols {
                    let ix0 = tx * width / cols
                    let ix1 = (tx + 1) * width / cols
                    let ox = max(0, (ix0 - tilePad) & ~63)
                    let ex = min(width, ix1 + tilePad)
                    tiles.append(TilePlan(
                        origin: SIMD2<UInt32>(UInt32(ox), UInt32(oy)),
                        size: SIMD2<UInt32>(UInt32(ex - ox), UInt32(ey - oy)),
                        writeOffset: SIMD2<UInt32>(UInt32(ix0 - ox), UInt32(iy0 - oy)),
                        writeSize: SIMD2<UInt32>(UInt32(ix1 - ix0), UInt32(iy1 - iy0))
                    ))
                }
            }
        }

        let allocW = tiles.map { Int($0.size.x) }.max() ?? width
        let allocH = tiles.map { Int($0.size.y) }.max() ?? height

        lock.lock()
        let encodeEpoch = poolEpoch
        let pooled = idle.firstIndex(where: { $0.width == allocW && $0.height == allocH }).map { idle.remove(at: $0) }
        lock.unlock()
        let res = try pooled ?? Resources(device: device, width: allocW, height: allocH)
        // Back to the pool when the last command buffer of this render completes (unless cache was purged).
        defer {
            currentCommandBuffer().addCompletedHandler { [weak self] _ in
                guard let self else { return }
                self.lock.lock()
                if self.poolEpoch == encodeEpoch {
                    let maxKeep = (res.width * res.height > 4_000_000) ? 1 : 2
                    self.idle.append(res)
                    while self.idle.count > maxKeep {
                        self.idle.removeFirst()
                    }
                }
                self.lock.unlock()
            }
        }

        let tg16 = MTLSize(width: 16, height: 16, depth: 1)
        let tg8 = MTLSize(width: 8, height: 8, depth: 1)
        let fullImageGrid = MTLSize(width: width, height: height, depth: 1)
        // Field nodes of the PSF atlas (the shader ignores entries past `u.numField`).
        let fieldNodeCount = fieldAxisBuffer.length / MemoryLayout<Float>.stride

        // Subsequent tiles still read the background surfaces.
        var activeFillRGB = fillPyramidRGB
        var activeFillCD = fillPyramidCD
        let needsFgFillAny = bins.contains { !$0.sourceIsCleanBg && $0.aThis > -1e29 }
        let useTileLocalFgFill = tiles.count > 1 && needsFgFillAny
            && fillPyramidRGB.count >= 2 && fillPyramidCD.count >= 2
        if useTileLocalFgFill {
            let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: allocW, height: allocH, mipmapped: false)
            desc.usage = [.shaderRead, .shaderWrite]
            desc.storageMode = .private
            guard let fRGB0 = device.makeTexture(descriptor: desc),
                  let fCD0 = device.makeTexture(descriptor: desc) else {
                throw BokehError.textureAllocationFailed("Layered tiled FG fill level-0 scratch")
            }
            activeFillRGB[0] = fRGB0
            activeFillCD[0] = fCD0
        }

        let hasForeground = bins.contains { !$0.sourceIsCleanBg }
        let order = hasForeground
            ? bins.indices.filter { bins[$0].sourceIsCleanBg } + bins.indices.filter { !bins[$0].sourceIsCleanBg }.reversed()
            : Array(bins.indices)
        let foregroundAccum: MTLTexture
        if hasForeground {
            if let reused = reusableForegroundAccum,
               reused !== destination,
               reused !== res.accum,
               reused.pixelFormat == .rgba16Float,
               reused.usage.contains(.shaderRead),
               reused.usage.contains(.shaderWrite),
               reused.width >= res.width,
               reused.height >= res.height {
                foregroundAccum = reused
            } else {
                let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: res.width, height: res.height, mipmapped: false)
                desc.storageMode = .private
                desc.usage = [.shaderRead, .shaderWrite]
                guard let texture = device.makeTexture(descriptor: desc) else {
                    throw BokehError.textureAllocationFailed("Layered foreground accum")
                }
                foregroundAccum = texture
            }
        } else {
            foregroundAccum = res.accum
        }
        var hasForegroundFlag: UInt32 = hasForeground ? 1 : 0
        let canFillFG = debugForegroundFillEnabled
            && fillPyramidRGB.count >= 2
            && fillPyramidRGB.count == fillPyramidCD.count
            && fillPyramidRGB[0].width == width && fillPyramidRGB[0].height == height

        var tapsSinceSplit: Double = 0
        // Every mid-foreground bin with enough occluded surface gets the inpainter (not just the first), so
        // neighbouring bins are filled alike; capped per frame because each run waits for the GPU and costs
        // ~1 s on device. Target bins are selected in far-to-near order before foreground bins run near-to-far.
        let maxMidFgLaMaRuns = 3
        let maxMidFgLaMaAttempts = 8
        var midFgLaMaBins: Set<Int> = []
        var midFgLaMaSelected = false
        let luLength = MemoryLayout<LayerUniforms>.stride
        for (tileIndex, tile) in tiles.enumerated() {
            let tileW = Int(tile.size.x)
            let tileH = Int(tile.size.y)
            let tileGrid = MTLSize(width: tileW, height: tileH, depth: 1)
            let specTGW = min(16, specularScatterPipeline.threadExecutionWidth)
            let specTGH = max(1, min(16, specularScatterPipeline.maxTotalThreadsPerThreadgroup / max(specTGW, 1)))
            let specTG = MTLSize(width: specTGW, height: specTGH, depth: 1)

            for (ordinal, index) in order.enumerated() {
                let bin = bins[index]
                let isForeground = hasForeground && !bin.sourceIsCleanBg
                let compositingAccum = isForeground ? foregroundAccum : res.accum
                if let beginBin {
                    enc = try beginBin(ordinal, tileIndex, tiles.count)
                    tapsSinceSplit = 0
                }
                if ordinal == 0, tiles.count > 1, let specular, let specIndirect = specular.specIndirect {
                    var tileSizeCopy = tile.size
                    var scatterTgVec = SIMD2<UInt32>(UInt32(max(specTG.width, 1)), UInt32(max(specTG.height, 1)))
                    enc.setComputePipelineState(prepareSpecIndirectPipeline)
                    enc.setBuffer(specular.count, offset: 0, index: 0)
                    enc.setBuffer(specIndirect, offset: 0, index: 1)
                    enc.setBytes(&tileSizeCopy, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 2)
                    enc.setBytes(&scatterTgVec, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 3)
                    enc.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
                }
                if isForeground && (ordinal == 0 || bins[order[ordinal - 1]].sourceIsCleanBg) {
                    if !midFgLaMaSelected && tiles.count == 1 && canFillFG, let inpaintMidForeground {
                        midFgLaMaSelected = true
                        var midFgLaMaRuns = 0
                        var midFgLaMaAttempts = 0
                        for fgIndex in bins.indices {
                            guard midFgLaMaRuns < maxMidFgLaMaRuns && midFgLaMaAttempts < maxMidFgLaMaAttempts else { break }
                            let fgBin = bins[fgIndex]
                            guard !fgBin.sourceIsCleanBg && fgBin.aThis > -1e29 && fgBin.cThis <= -0.04 else { continue }
                            let fgShift = fgBin.level
                            let fgS = 1 << fgShift
                            let fgTileLvlW = max((tileW + fgS - 1) / fgS, 1)
                            let fgTileLvlH = max((tileH + fgS - 1) / fgS, 1)
                            var probeLU = LayerUniforms(
                                levelSize: SIMD2<UInt32>(UInt32(fgTileLvlW), UInt32(fgTileLvlH)),
                                levelShift: UInt32(fgShift),
                                windowRadius: Int32(fgBin.windowRadius),
                                aThis: fgBin.aThis, bThis: fgBin.bThis, aNext: fgBin.aNext, bNext: fgBin.bNext,
                                cThis: fgBin.cThis, cMemberHi: fgBin.cMemberHi,
                                levelScale: Float(fgS), cMemberLo: fgBin.cMemberLo,
                                sourceIsCleanBg: 0,
                                isFirstComposite: fgIndex == 0 ? 1 : 0,
                                tileOrigin: tile.origin,
                                tileSize: tile.size,
                                minKnownFraction: minKnownFraction
                            )
                            probeLU.fgFilled = 1
                            encodeForegroundFill(enc: enc, lu: &probeLU, source: foregroundSource ?? sourceLinearTexture,
                                                 cocDepth: cocDepth, rgb: activeFillRGB, cd: activeFillCD,
                                                 fullGrid: fullImageGrid,
                                                 readRegion: (SIMD2<Int>(Int(tile.origin.x), Int(tile.origin.y)),
                                                              SIMD2<Int>(tileW, tileH)),
                                                 bindUniforms: bindUniforms)
                            midFgLaMaAttempts += 1
                            let (newEnc, hasHoles) = try inpaintMidForeground(enc, activeFillRGB[0], activeFillCD[0], &probeLU, luLength, true)
                            enc = newEnc
                            if hasHoles {
                                midFgLaMaBins.insert(fgIndex)
                                midFgLaMaRuns += 1
                            }
                        }
                    }
                    enc.setComputePipelineState(clearForegroundAccumPipeline)
                    enc.setTexture(foregroundAccum, index: 0)
                    enc.dispatchThreads(tileGrid, threadsPerThreadgroup: tg16)
                }
                let lvl = try res.level(bin.level, device: device)
                let binTag = "t\(tileIndex) b\(index) L\(bin.level) r\(bin.windowRadius)\(bin.sourceIsCleanBg ? " bg" : " fg")"
                let shift = bin.level
                let s = 1 << shift
                let tileLvlW = max((tileW + s - 1) / s, 1)
                let tileLvlH = max((tileH + s - 1) / s, 1)
                var lu = LayerUniforms(
                    levelSize: SIMD2<UInt32>(UInt32(tileLvlW), UInt32(tileLvlH)),
                    levelShift: UInt32(shift),
                    windowRadius: Int32(bin.windowRadius),
                    aThis: bin.aThis, bThis: bin.bThis, aNext: bin.aNext, bNext: bin.bNext,
                    cThis: bin.cThis, cMemberHi: bin.cMemberHi,
                    levelScale: Float(s), cMemberLo: bin.cMemberLo,
                    sourceIsCleanBg: bin.sourceIsCleanBg ? 1 : 0,
                    isFirstComposite: index == 0 ? 1 : 0,
                    tileOrigin: tile.origin,
                    tileSize: tile.size,
                    minKnownFraction: minKnownFraction
                )

                // Foreground bins that can have nearer occluders: hidden-content fill. The pyramid is the
                // clean-background one, free once the last background bin (which reads it) has been built.
                let fillFG = canFillFG && !bin.sourceIsCleanBg && bin.aThis > -1e29
                if fillFG {
                    try mark("\(binTag) | fgFill")
                    lu.fgFilled = useTileLocalFgFill ? 2 : 1
                    encodeForegroundFill(enc: enc, lu: &lu, source: foregroundSource ?? sourceLinearTexture,
                                         cocDepth: cocDepth, rgb: activeFillRGB, cd: activeFillCD,
                                         fullGrid: fullImageGrid,
                                         readRegion: (SIMD2<Int>(Int(tile.origin.x), Int(tile.origin.y)),
                                                      SIMD2<Int>(tileW, tileH)),
                                         tileLocalLevel0: useTileLocalFgFill,
                                         bindUniforms: bindUniforms)
                    if tiles.count == 1 && midFgLaMaBins.contains(index),
                       let inpaintMidForeground {
                        let (newEnc, _) = try inpaintMidForeground(enc, activeFillRGB[0], activeFillCD[0], &lu, luLength, false)
                        enc = newEnc
                    }
                }

                // Core+Halo PSF split for near-focus high-res bins whose outer coma/aberration halo is wide:
                //   Pass A (Halo): 1/4 resolution (level + 2), smoothstep(rCoreInner, rCoreOuter, r) -> ~6 MB scratch
                //   Pass B (Core): native bin level, radius <= rCoreOuter, bilinearly adds Halo & divides in-place.
                let coreRadiusTexels = isUltraHighRes ? 12 : 16
                let haloLevelIdx = bin.level + 2
                let useCoreHaloSplit = (bin.windowRadius > (coreRadiusTexels + 6)) && (haloLevelIdx <= 6) && (tileLvlW >= 32) && (tileLvlH >= 32)

                func encodeLevelPrep(
                    _ enc: MTLComputeCommandEncoder,
                    targetLvl: Level,
                    activeW: Int,
                    activeH: Int,
                    uniforms luVal: inout LayerUniforms
                ) {
                    let grid = MTLSize(width: activeW, height: activeH, depth: 1)
                    enc.setComputePipelineState(buildSourcePipeline)
                    enc.setTexture(foregroundSource ?? sourceLinearTexture, index: 0)
                    enc.setTexture(cocDepth, index: 1)
                    enc.setTexture(cleanBgRGB, index: 2)
                    enc.setTexture(cleanBgCD, index: 3)
                    enc.setTexture(targetLvl.color, index: 4)
                    enc.setTexture(targetLvl.known, index: 5)
                    enc.setTexture(fillFG ? activeFillRGB[0] : cleanBgRGB, index: 6)
                    enc.setTexture(fillFG ? activeFillCD[0] : cleanBgCD, index: 7)
                    enc.setTexture(edgeMatte, index: 8)
                    enc.setTexture(edgeMatteCoC, index: 9)
                    enc.setTexture(edgeMatteFar, index: 10)
                    bindUniforms(enc)
                    enc.setBytes(&luVal, length: luLength, index: 1)
                    enc.dispatchThreads(grid, threadsPerThreadgroup: tg16)

                    enc.setComputePipelineState(tileReducePipeline)
                    enc.setTexture(targetLvl.color, index: 0)
                    enc.setTexture(targetLvl.rawOccupancy, index: 1)
                    enc.setBytes(&luVal, length: luLength, index: 1)
                    enc.dispatchThreads(grid, threadsPerThreadgroup: tg16)

                    let occW = max((activeW + 15) / 16, 1)
                    let occH = max((activeH + 15) / 16, 1)
                    enc.setComputePipelineState(occupancyPipeline)
                    enc.setTexture(targetLvl.rawOccupancy, index: 0)
                    enc.setTexture(targetLvl.occupancy, index: 1)
                    enc.setBytes(&luVal, length: luLength, index: 1)
                    enc.dispatchThreads(
                        MTLSize(width: occW, height: occH, depth: 1),
                        threadsPerThreadgroup: tg8
                    )

                    enc.setComputePipelineState(prepareTapsPipeline)
                    enc.setTexture(targetLvl.color, index: 0)
                    enc.setTexture(targetLvl.known, index: 1)
                    enc.setTexture(res.tapDesc, index: 2)
                    enc.setTexture(res.tapIdx, index: 3)
                    bindUniforms(enc)
                    enc.setBytes(&luVal, length: luLength, index: 1)
                    enc.setBuffer(defocusAxisBuffer, offset: 0, index: 2)
                    enc.setBuffer(fieldAxisBuffer, offset: 0, index: 3)
                    enc.setBuffer(activeHalfExtents, offset: 0, index: 4)
                    enc.dispatchThreads(grid, threadsPerThreadgroup: tg16)
                }

                // Discrete PSF mass of this bin per field node (see `layeredKernelMass`); the halo pass
                // writes it and the core pass adds its own part, so it must run in that order.
                func encodeKernelMass(_ enc: MTLComputeCommandEncoder, uniforms luVal: inout LayerUniforms) {
                    let nodes = min(fieldNodeCount, Resources.maxFieldNodes)
                    guard nodes > 0 else { return }
                    enc.setComputePipelineState(kernelMassPipeline)
                    enc.setTexture(atlasWithMips, index: 0)
                    bindUniforms(enc)
                    enc.setBytes(&luVal, length: luLength, index: 1)
                    enc.setBuffer(defocusAxisBuffer, offset: 0, index: 2)
                    enc.setBuffer(fieldAxisBuffer, offset: 0, index: 3)
                    enc.setBuffer(activeHalfExtents, offset: 0, index: 4)
                    enc.setBuffer(res.kernelMass, offset: 0, index: 5)
                    enc.dispatchThreadgroups(MTLSize(width: nodes, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                }

                func dispatchScatterBands(
                    targetLvl: Level,
                    activeW: Int,
                    activeH: Int,
                    outTex: MTLTexture,
                    normOrAuxTex: MTLTexture,
                    haloIn1: MTLTexture,
                    haloIn2: MTLTexture,
                    windowR: Int,
                    uniforms luVal: inout LayerUniforms
                ) throws {
                    func bindScatter(_ e: MTLComputeCommandEncoder) {
                        e.setComputePipelineState(scatterPipeline)
                        e.setTexture(targetLvl.color, index: 0)
                        e.setTexture(targetLvl.known, index: 1)
                        e.setTexture(targetLvl.occupancy, index: 2)
                        e.setTexture(atlasWithMips, index: 3)
                        e.setTexture(outTex, index: 4)
                        e.setTexture(normOrAuxTex, index: 5)
                        e.setTexture(res.tapDesc, index: 6)
                        e.setTexture(res.tapIdx, index: 7)
                        e.setTexture(haloIn1, index: 8)
                        e.setTexture(haloIn2, index: 9)
                        bindUniforms(e)
                        e.setBuffer(defocusAxisBuffer, offset: 0, index: 2)
                        e.setBuffer(fieldAxisBuffer, offset: 0, index: 3)
                        e.setBuffer(activeHalfExtents, offset: 0, index: 4)
                        e.setBuffer(res.kernelMass, offset: 0, index: 5)
                    }
                    bindScatter(enc)
                    let tapsPerTexel = Double.pi * Double(windowR * windowR)
                    let rowsPerBand = min(max(Int(Self.maxTapsPerDispatch / max(tapsPerTexel * Double(activeW), 1.0)) / 16 * 16, 16), activeH)
                    var row = 0
                    while row < activeH {
                        let rows = min(rowsPerBand, activeH - row)
                        let bandTaps = tapsPerTexel * Double(rows * activeW)
                        if let betweenBands, tapsSinceSplit > 0, tapsSinceSplit + bandTaps > Self.maxTapsPerCommandBuffer {
                            enc = try betweenBands()
                            bindScatter(enc)
                            tapsSinceSplit = 0
                        }
                        tapsSinceSplit += bandTaps
                        luVal.rowOffset = UInt32(row)
                        enc.setBytes(&luVal, length: luLength, index: 1)
                        enc.dispatchThreads(MTLSize(width: activeW, height: rows, depth: 1), threadsPerThreadgroup: tg16)
                        row += rows
                    }
                    luVal.rowOffset = 0
                }

                if useCoreHaloSplit {
                    let haloLvl = try res.level(haloLevelIdx, device: device)
                    let haloAuxTex = try haloLvl.haloAux(device: device)
                    let haloS = 1 << haloLevelIdx
                    let haloW = max((tileW + haloS - 1) / haloS, 1)
                    let haloH = max((tileH + haloS - 1) / haloS, 1)
                    let levelScaleF = Float(s)
                    let haloScaleF = Float(haloS)
                    let rCoreOuterPx = Float(coreRadiusTexels) * levelScaleF
                    let rCoreInnerPx = rCoreOuterPx * 0.5
                    let haloWindowR = max(Int(ceil(Float(bin.windowRadius) / 4.0)) + 1, 1)

                    // Phase A: Low-res Halo pass (splitMode = 2)
                    var luHalo = lu
                    luHalo.levelSize = SIMD2<UInt32>(UInt32(haloW), UInt32(haloH))
                    luHalo.levelShift = UInt32(haloLevelIdx)
                    luHalo.windowRadius = Int32(haloWindowR)
                    luHalo.levelScale = haloScaleF
                    luHalo.splitMode = 2
                    luHalo.rCoreInnerPx = rCoreInnerPx
                    luHalo.rCoreOuterPx = rCoreOuterPx
                    luHalo.haloScale = haloScaleF

                    try mark("\(binTag) | prep")
                    encodeLevelPrep(enc, targetLvl: haloLvl, activeW: haloW, activeH: haloH, uniforms: &luHalo)
                    encodeKernelMass(enc, uniforms: &luHalo)
                    try mark("\(binTag) | scatter.halo")
                    try dispatchScatterBands(
                        targetLvl: haloLvl,
                        activeW: haloW,
                        activeH: haloH,
                        outTex: haloLvl.out,
                        normOrAuxTex: haloAuxTex,
                        haloIn1: haloLvl.color,
                        haloIn2: haloLvl.known,
                        windowR: haloWindowR,
                        uniforms: &luHalo
                    )

                    // Phase B: Full-res Core pass + bilinear Halo combine (splitMode = 1)
                    let coreWindowR = min(bin.windowRadius, coreRadiusTexels + 1)
                    lu.windowRadius = Int32(coreWindowR)
                    lu.splitMode = 1
                    lu.rCoreInnerPx = rCoreInnerPx
                    lu.rCoreOuterPx = rCoreOuterPx
                    lu.haloScale = haloScaleF

                    try mark("\(binTag) | prep")
                    encodeLevelPrep(enc, targetLvl: lvl, activeW: tileLvlW, activeH: tileLvlH, uniforms: &lu)
                    encodeKernelMass(enc, uniforms: &lu)
                    try mark("\(binTag) | scatter.core")
                    try dispatchScatterBands(
                        targetLvl: lvl,
                        activeW: tileLvlW,
                        activeH: tileLvlH,
                        outTex: lvl.out,
                        normOrAuxTex: lvl.norm,
                        haloIn1: haloLvl.out,
                        haloIn2: haloAuxTex,
                        windowR: coreWindowR,
                        uniforms: &lu
                    )
                } else {
                    try mark("\(binTag) | prep")
                    encodeLevelPrep(enc, targetLvl: lvl, activeW: tileLvlW, activeH: tileLvlH, uniforms: &lu)
                    encodeKernelMass(enc, uniforms: &lu)
                    try mark("\(binTag) | scatter")
                    try dispatchScatterBands(
                        targetLvl: lvl,
                        activeW: tileLvlW,
                        activeH: tileLvlH,
                        outTex: lvl.out,
                        normOrAuxTex: lvl.norm,
                        haloIn1: lvl.color,
                        haloIn2: lvl.known,
                        windowR: bin.windowRadius,
                        uniforms: &lu
                    )
                }

                if !isForeground {
                    try mark("\(binTag) | composite")
                    enc.setComputePipelineState(compositePipeline)
                    enc.setTexture(lvl.out, index: 0)
                    enc.setTexture(compositingAccum, index: 1)
                    bindUniforms(enc)
                    enc.setBytes(&lu, length: luLength, index: 1)
                    enc.dispatchThreads(tileGrid, threadsPerThreadgroup: tg16)
                }

                if let redraw, !isForeground {
                    enc = try redraw.composite(
                        enc, atlas: atlasWithMips, accum: compositingAccum, layer: lvl.out,
                        defocus: defocusAxisBuffer, field: fieldAxisBuffer, extents: activeHalfExtents,
                        tile: tileGrid, origin: tile.origin, radiusOverDiagonal: bin.radiusOverDiagonal,
                        betweenBands: betweenBands
                    ) { encoder in
                        bindUniforms(encoder)
                        encoder.setBytes(&lu, length: luLength, index: 1)
                    }
                }
                if let specular {
                    try mark("\(binTag) | specular")
                    var grid = specular.tileGrid
                    enc.setComputePipelineState(specularScatterPipeline)
                    enc.setTexture(atlasWithMips, index: 0)
                    enc.setTexture(compositingAccum, index: 1)
                    enc.setTexture(lvl.norm, index: 2)
                    enc.setTexture(lvl.out, index: 3)
                    bindUniforms(enc)
                    enc.setBytes(&lu, length: luLength, index: 1)
                    enc.setBuffer(defocusAxisBuffer, offset: 0, index: 2)
                    enc.setBuffer(fieldAxisBuffer, offset: 0, index: 3)
                    enc.setBuffer(activeHalfExtents, offset: 0, index: 4)
                    enc.setBuffer(specular.list, offset: 0, index: 5)
                    enc.setBuffer(specular.tileCount, offset: 0, index: 6)
                    enc.setBuffer(specular.tileIndices, offset: 0, index: 7)
                    enc.setBytes(&grid, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 8)
                    enc.setBuffer(specular.binCoC, offset: 0, index: 9)
                    if let specIndirect = specular.specIndirect {
                        enc.dispatchThreadgroups(indirectBuffer: specIndirect, indirectBufferOffset: 32, threadsPerThreadgroup: specTG)
                    } else {
                        enc.dispatchThreads(tileGrid, threadsPerThreadgroup: specTG)
                    }
                }

                if isForeground {
                    try mark("\(binTag) | composite")
                    enc.setComputePipelineState(compositePipeline)
                    enc.setTexture(lvl.out, index: 0)
                    enc.setTexture(compositingAccum, index: 1)
                    bindUniforms(enc)
                    enc.setBytes(&lu, length: luLength, index: 1)
                    enc.dispatchThreads(tileGrid, threadsPerThreadgroup: tg16)
                }
            }

            try mark("t\(tileIndex) | resolve")
            var resolveParams = TileResolveParams(
                tileOrigin: tile.origin,
                writeOffset: tile.writeOffset,
                writeSize: tile.writeSize
            )
            enc.setComputePipelineState(resolvePipeline)
            enc.setTexture(res.accum, index: 0)
            enc.setTexture(sourceLinearTexture, index: 1)
            enc.setTexture(destination, index: 2)
            enc.setTexture(foregroundAccum, index: 3)
            enc.setBytes(&hasForegroundFlag, length: MemoryLayout<UInt32>.stride, index: 4)
            bindUniforms(enc)
            enc.setBuffer(fieldAxisBuffer, offset: 0, index: 1)
            enc.setBuffer(activeRelFlux, offset: 0, index: 2)
            enc.setBytes(&resolveParams, length: MemoryLayout<TileResolveParams>.stride, index: 3)
            enc.dispatchThreads(
                MTLSize(width: Int(tile.writeSize.x), height: Int(tile.writeSize.y), depth: 1),
                threadsPerThreadgroup: tg16
            )
        }
    }
}

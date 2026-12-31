#include <metal_stdlib>
using namespace metal;

// Must match Swift `BokehUniforms` layout identically (16-byte aligned).
struct BokehUniforms {
    uint2  imageSize;
    uint2  tileGridSize;

    uint2  glareSize;
    uint   focusMode;             // 0 = explicit meters, 1 = sample depth at focusUV

    float2 focusUV;               // Normalized [0,1]x[0,1] focus point
    float  focusDistanceMeters;   // Used when focusMode == 0
    float  focalLengthMM;         // Simulated lens EFL (mm)

    float  fNumber;               // Working f-number (>= maxFNumber)
    float  sourceFocalLengthMM;   // Source camera effective 35mm-equiv focal length (e.g. 24mm, 48mm, 100mm)
    float  sourceFNumber;         // Source camera actual f-number (e.g. 1.78)
    float  sourceSensorCropFactor;// Source camera effective crop factor (e.g. 3.55, 7.10, 1.0)

    float  imageCircleRadiusMM;   // Full-frame image circle radius (21.633mm)
    float  pxPerMM;               // diag_px / (2 * imageCircleRadiusMM)
    float  inFocusDeadzoneMM;     // Sharpness deadzone (default 0.018mm)
    float  maxCoCRadiusMM;        // Clamp on physical CoC radius (mm)

    float  depthEdgeSigma;        // Joint bilateral edge sigma
    float  inFocusAberrationStrength; // 0..1 (wide-open spherical halo / field curvature / coma)
    float  vignettingStrength;    // 0..1
    float  veilingGlareStrength;  // 0..1.5

    float  veilingGlareFactor;    // Empirical multi-bounce reflectance approximation
    float  colorTransmissionStrength; // 0..1
    float  distortionStrength;    // 0..1 (default 0.0)
    float  distortionEdgeZoom;    // Auto zoom >= 1.0 preventing black corners on barrel/pincushion

    float4 transmissionRGBP3;     // .rgb = lens glass Linear Display P3 transmission tint, .w = unused

    float  fBlend;                // Blend factor between f0 and f1 in [0, 1]
    uint   fIndex0;
    uint   fIndex1;
    uint   subtractSourceLensBlur;// 0 = off, 1 = subtract source lens CoC + boundary

    uint   numFocus;              // 1 (v1), 2 (v2: close & infinity) or 3 (v3: close, middle, infinity)
    uint   numF;                  // e.g. 5
    uint   numDefocus;            // e.g. 13
    uint   numField;              // e.g. 8

    uint   bgSampleCount;         // 64 / 128 / 224
    uint   fgSampleCount;         // 48 / 96 / 160
    uint   inFocusSampleCount;    // 24 / 36 / 48
    uint   inFocusDefocusIndex;   // Index of coc == 0.0 in defocusAxis

    uint   distortionLUTCount;    // e.g. 16
    uint   tileDilationRadius;    // Resolution-scaled tile dilation radius (e.g. 6..36)
    uint   bilateralStridePx;     // Coarse bilateral stride matching src/depth ratio (e.g. 2..8)
    uint   isUltraMode;           // 0 = standard/balanced/export, 1 = pure-physics Ultra mode

    float  highlightBoostStrength;  // Specular highlight recovery for defocused bokeh (0..1.5)
    float  highlightBoostThreshold; // Linear luminance threshold for specular boost (default 0.85)
    float  maxSearchRadiusPx;       // Resolution-independent max bokeh gather radius (px)
    float  bgMipMaxLevel;           // Highest valid mip level of half-res `bgMipTex`

    uint   depthRefineFlags;        // kDepthRefine* bits (0 = standard RGB-guided refinement)
    uint   focusPointCount;         // 1..4 active focus points
    uint   focusCombineMode;        // 0 = active point only, 1 = split focus (all points sharp)
    uint   activeFocusIndex;        // 0..<focusPointCount

    float2 focusUV0;
    float2 focusUV1;
    float2 focusUV2;
    float2 focusUV3;

    float4 focusDistanceScale;      // per-point distance multiplier (>= 0.05)
    float4 focusBlurScale;          // per-point CoC multiplier (0.25..2.0)
};

// `depthRefineFlags` bits.
constant uint kDepthRefineOff  = 1u; // no RGB guidance: bilinear model depth straight into the CoC
constant uint kDepthRefineJBU  = 2u; // coarse stage: joint bilateral upsampling with taps on depth texel centres
constant uint kDepthRefineSnap = 4u; // fine stage: snap mid-ramp depths to the near / far side by colour
constant uint kDepthRefineMedian = 8u;      // coarse JBU stage: weighted median instead of weighted mean
constant uint kDepthRefineMedianFine = 16u; // fine 1px bilateral: weighted median instead of weighted mean

// Weighted median of n values (n <= 25): the value whose weight below it is < half the total and whose weight
// at or below it reaches half. A median always returns one of the inputs, so across a depth step it picks one
// side instead of the mixed in-between depth a weighted mean produces (the halo on sharp silhouettes).
inline float weightedMedian25(thread const float* v, thread const float* w, int n) {
    float total = 0.0f;
    for (int i = 0; i < n; ++i) total += w[i];
    float half_ = 0.5f * total;
    float best = v[0];
    for (int i = 0; i < n; ++i) {
        float below = 0.0f, weightAtMost = 0.0f;
        for (int j = 0; j < n; ++j) {
            below += (v[j] < v[i]) ? w[j] : 0.0f;
            weightAtMost += (v[j] <= v[i]) ? w[j] : 0.0f;
        }
        if (below < half_ && weightAtMost >= half_) { best = v[i]; break; }
    }
    return best;
}

constant float kGoldenCos = -0.737368878078320f;
constant float kGoldenSin =  0.675490294261524f;
constant float kPi = 3.141592653589793f;
constant float3 kP3Luma = float3(0.2289746f, 0.6917385f, 0.0792869f);

inline float2 rotateGolden(float2 dir) {
    return float2(dir.x * kGoldenCos - dir.y * kGoldenSin,
                  dir.x * kGoldenSin + dir.y * kGoldenCos);
}

inline float2 hash2dPCG(uint2 p) {
    uint2 v = p * 1664525u + 1013904223u;
    v.x += v.y * 1664525u;
    v.y += v.x * 1664525u;
    v ^= (v >> 16u);
    v.x += v.y * 1664525u;
    v.y += v.x * 1664525u;
    v ^= (v >> 16u);
    return float2(v & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

inline void computeFocusBracket(
    constant float* focusDistancesM,
    uint numFocus,
    float effectiveFocusM,
    thread uint& foc0,
    thread uint& foc1,
    thread float& tFoc
) {
    if (numFocus <= 1) {
        foc0 = 0; foc1 = 0; tFoc = 0.0f;
        return;
    }
    // Linear interpolation in diopter space (1/d) matches helicoid extension. Planes are sorted near -> far.
    float invCur = 1.0f / max(effectiveFocusM, 0.2f);
    foc0 = 0; foc1 = 0; tFoc = 0.0f;
    float invPrev = 1.0f / max(focusDistancesM[0], 0.2f);
    if (invCur >= invPrev) return;  // nearer than the closest plane
    for (uint i = 1; i < numFocus; ++i) {
        float inv = 1.0f / max(focusDistancesM[i], 0.2f);
        if (invCur >= inv || i == numFocus - 1) {
            foc0 = i - 1;
            foc1 = i;
            tFoc = clamp((invPrev - invCur) / max(invPrev - inv, 1e-5f), 0.0f, 1.0f);
            return;
        }
        invPrev = inv;
    }
}

inline void findAxisBracket(
    constant float* axis,
    uint count,
    float value,
    thread uint& idx0,
    thread uint& idx1,
    thread float& t
) {
    if (count <= 1 || value <= axis[0]) {
        idx0 = 0; idx1 = 0; t = 0.0f;
        return;
    }
    uint last = count - 1;
    if (value >= axis[last]) {
        idx0 = last; idx1 = last; t = 0.0f;
        return;
    }
    uint lo = 0;
    uint hi = last;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) >> 1;
        if (value <= axis[mid]) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    idx0 = lo;
    idx1 = lo + 1u;
    t = (value - axis[lo]) / max(axis[lo + 1u] - axis[lo], 1e-6f);
}

// Perceptual log-luma + gamma-luma + normalized chroma descriptor for crisp edge locking
// (preserves both bright-vs-dark edges and dark-on-dark twilight pole/fence edges).
inline float4 edgeDescriptor(float3 rgb) {
    float lum = dot(rgb, kP3Luma);
    float logL = log2(lum + 1e-4f);
    // Extra linear highlight term above 0.5 + stronger chroma weight prevent backlit skin/edges
    // from snapping to clipped neutral-white background highlights in weighted-median refinement.
    float gammaL = pow(clamp(lum, 0.0f, 4.0f), 0.45f) * 3.5f + max(lum - 0.5f, 0.0f) * 2.0f;
    float invSum = 1.0f / (rgb.r + rgb.g + rgb.b + 1e-3f);
    float cr = (rgb.r - rgb.g) * invSum;
    float cb = (rgb.b - 0.5f * (rgb.r + rgb.g)) * invSum;
    return float4(logL, gammaL, cr * 6.0f, cb * 6.0f);
}

// Specular highlight recovery smoothly gated by defocus magnitude (consistent across center & loop samples)
inline float3 boostSpecularBokehAdaptive(float3 col, float absCoC, float effThresh, constant BokehUniforms& u) {
    if (u.highlightBoostStrength <= 1e-4f) return col;
    float defocusGate = smoothstep(0.02f, 0.06f, absCoC);
    if (defocusGate <= 1e-4f) return col;
    float lum = dot(col, kP3Luma);
    if (lum <= effThresh) return col;
    float excess = lum - effThresh;
    // Smooth quadratic expansion clamped to 8x to prevent extreme fireflies
    float gain = min(1.0f + u.highlightBoostStrength * defocusGate * excess * excess * 6.0f, 8.0f);
    return col * gain;
}

inline float3 boostSpecularBokeh(float3 col, float absCoC, constant BokehUniforms& u) {
    return boostSpecularBokehAdaptive(col, absCoC, u.highlightBoostThreshold, u);
}

inline float rawSourceBlurMM(float fgDepthM, float bgDepthM, constant BokehUniforms& u) {
    if (u.sourceSensorCropFactor <= 0.2f || u.sourceFNumber <= 0.5f) return 0.0f;
    float fSrcReal = u.sourceFocalLengthMM / u.sourceSensorCropFactor;
    float sReal = max(bgDepthM * 1000.0f, fSrcReal * 1.5f);
    float dReal = max(fgDepthM * 1000.0f, fSrcReal * 1.2f);
    // Express source blur in the simulated lens's sensor-mm coordinates (1.0 for 35mm FF, ~0.656 for APS-C)
    // so both quadrature subtraction against `cocMM` and `* u.pxPerMM` match across sensor formats.
    float sensorScale = clamp(u.imageCircleRadiusMM / 21.6333f, 0.25f, 2.0f);
    return u.sourceSensorCropFactor * sensorScale
        * (fSrcReal * fSrcReal / (2.0f * u.sourceFNumber * (sReal - fSrcReal)))
        * abs((dReal - sReal) / dReal);
}

inline bool hasSourceBlurBoundary(constant BokehUniforms& u) {
    return u.subtractSourceLensBlur != 0u;
}

inline float boundarySourceBlurMM(float fgDepthM, float bgDepthM, constant BokehUniforms& u) {
    if (!hasSourceBlurBoundary(u)) return 0.0f;
    return rawSourceBlurMM(fgDepthM, bgDepthM, u);
}

inline float estimateSourceBlurMM(float fgDepthM, float bgDepthM, constant BokehUniforms& u) {
    if (u.subtractSourceLensBlur != 1u) return 0.0f;
    return rawSourceBlurMM(fgDepthM, bgDepthM, u);
}

// Shared Part C: Natural vignetting + glass spectral transmission tint
inline float3 applyLensVignettingAndTint(
    float3 rgb,
    constant float* activeRelFlux,
    uint h0, uint h1, float th,
    constant BokehUniforms& u
) {
    if (u.vignettingStrength > 1e-4f) {
        uint dOff = u.inFocusDefocusIndex * u.numField;
        float flux = clamp(mix(activeRelFlux[dOff + h0], activeRelFlux[dOff + h1], th), 0.12f, 1.0f);
        rgb *= pow(flux, u.vignettingStrength);
    }
    if (u.colorTransmissionStrength > 1e-4f) {
        float3 tint = mix(float3(1.0f), u.transmissionRGBP3.rgb, clamp(u.colorTransmissionStrength, 0.0f, 1.0f));
        rgb *= tint;
    }
    return rgb;
}

// Exact physical PSF half-extent (mm) matching `sampleActivePSF` (including extrapolation past baked bounds)
inline float psfHalfExtentMM(
    constant float* defocusAxis,
    constant float* activeHalfExtents,
    constant BokehUniforms& u,
    uint h0, uint h1, float th,
    float cocMM
) {
    float cMin = defocusAxis[0];
    float cMax = defocusAxis[u.numDefocus - 1];
    float cClamped = clamp(cocMM, cMin, cMax);
    float extraScale = (abs(cocMM) > abs(cClamped) && abs(cClamped) > 1e-5f)
        ? (abs(cocMM) / abs(cClamped))
        : 1.0f;

    uint d0, d1;
    float td;
    findAxisBracket(defocusAxis, u.numDefocus, cClamped, d0, d1, td);

    float e0 = mix(activeHalfExtents[d0 * u.numField + h0], activeHalfExtents[d0 * u.numField + h1], th);
    float halfExtMM = (d1 != d0 && td > 1e-4f)
        ? mix(e0, mix(activeHalfExtents[d1 * u.numField + h0], activeHalfExtents[d1 * u.numField + h1], th), td)
        : e0;
    return max(halfExtMM * extraScale, 0.0f);
}

// ============================================================================
// Kernel 1A: Resolve Focus Plane Distance (3x3 median over ~5x5 depth texels per focus point)
// Layout: outFocusMeters[0] = active/primary effective distance, [1..4] = per-point effective distances.
// ============================================================================
inline float sampleFocusDepthMedian(texture2d<float, access::sample> depthTex, float2 targetUV) {
    constexpr sampler nearestClamp(coord::normalized, address::clamp_to_edge, filter::nearest);
    float2 texel = 1.0f / float2(max(depthTex.get_width(), 1u), max(depthTex.get_height(), 1u));
    float vals[9];
    int idx = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float2 uv = clamp(targetUV + float2(dx, dy) * (texel * 1.5f), float2(0.0f), float2(1.0f));
            vals[idx++] = max(depthTex.sample(nearestClamp, uv).r, 0.05f);
        }
    }
    // Partial selection sort for true median (index 4 of 9)
    for (int i = 0; i <= 4; ++i) {
        int minIdx = i;
        for (int j = i + 1; j < 9; ++j) {
            if (vals[j] < vals[minIdx]) minIdx = j;
        }
        float tmp = vals[i];
        vals[i] = vals[minIdx];
        vals[minIdx] = tmp;
    }
    return vals[4];
}

kernel void resolveFocusDistance(
    texture2d<float, access::sample> depthTex [[texture(0)]],
    constant BokehUniforms& u                 [[buffer(0)]],
    device float* outFocusMeters              [[buffer(1)]],
    uint tid                                  [[thread_position_in_grid]]
) {
    if (tid != 0) return;
    if (u.focusMode == 0) {
        float d = max(u.focusDistanceMeters, 0.05f);
        outFocusMeters[0] = d;
        outFocusMeters[1] = d;
        outFocusMeters[2] = d;
        outFocusMeters[3] = d;
        outFocusMeters[4] = d;
        return;
    }
    uint count = clamp(u.focusPointCount, 1u, 4u);
    float2 uvs[4] = {
        (u.focusPointCount == 0u) ? u.focusUV : u.focusUV0,
        u.focusUV1,
        u.focusUV2,
        u.focusUV3
    };
    float firstEff = 1.0f;
    for (uint k = 0u; k < 4u; ++k) {
        if (k < count) {
            float rawD = sampleFocusDepthMedian(depthTex, uvs[k]);
            float effD = max(rawD * max(u.focusDistanceScale[k], 0.05f), 0.05f);
            outFocusMeters[1u + k] = effD;
            if (k == 0u) firstEff = effD;
        } else {
            outFocusMeters[1u + k] = firstEff;
        }
    }
    uint activeIdx = (u.focusCombineMode == 1u && count > 1u) ? 0u : min(u.activeFocusIndex, count - 1u);
    outFocusMeters[0] = outFocusMeters[1u + activeIdx];
}

// ============================================================================
// Kernel 1B: Pre-bake Active Frame 2D PSF Atlas (Focus x F-Stop -> 13x8 slices)
// Runs once per frame (<0.15ms), cutting Pass 4 texture & buffer fetches by ~4x-8x!
// ============================================================================
kernel void bakeActiveFramePSFMetadata(
    constant BokehUniforms& u              [[buffer(0)]],
    device const float* fullHalfExtents    [[buffer(1)]],
    device const float* fullRelFlux        [[buffer(2)]],
    constant float* focusDistancesM        [[buffer(3)]],
    constant float* focusMetersBuf         [[buffer(4)]],
    device float* activeHalfExtents        [[buffer(5)]],
    device float* activeRelFlux            [[buffer(6)]],
    uint sliceIdx                          [[thread_position_in_grid]]
) {
    uint totalSlices = u.numDefocus * u.numField;
    if (sliceIdx >= totalSlices) return;

    float focusM = (u.focusCombineMode == 1u && u.focusPointCount > 1u)
        ? max(focusMetersBuf[1u], 0.05f)
        : max(focusMetersBuf[0], 0.05f);
    float scaleK = clamp(u.focalLengthMM / max(u.sourceFocalLengthMM, 10.0f), 0.25f, 6.0f);
    float effFocusM = focusM * scaleK;
    uint foc0, foc1;
    float tFoc;
    computeFocusBracket(focusDistancesM, u.numFocus, effFocusM, foc0, foc1, tFoc);

    uint strideF = totalSlices;
    uint strideFocus = u.numF * strideF;

    auto blendF = [&](uint foc, device const float* buf) -> float {
        float v0 = buf[foc * strideFocus + u.fIndex0 * strideF + sliceIdx];
        if (u.fIndex1 == u.fIndex0 || u.fBlend < 1e-4f) return v0;
        float v1 = buf[foc * strideFocus + u.fIndex1 * strideF + sliceIdx];
        return mix(v0, v1, u.fBlend);
    };

    float he0 = blendF(foc0, fullHalfExtents);
    float rf0 = blendF(foc0, fullRelFlux);
    if (foc1 != foc0 && tFoc > 1e-4f) {
        activeHalfExtents[sliceIdx] = mix(he0, blendF(foc1, fullHalfExtents), tFoc);
        activeRelFlux[sliceIdx]     = mix(rf0, blendF(foc1, fullRelFlux), tFoc);
    } else {
        activeHalfExtents[sliceIdx] = he0;
        activeRelFlux[sliceIdx]     = rf0;
    }
}

kernel void bakeActiveFramePSFAtlas(
    texture2d_array<half, access::read>  fullAtlas   [[texture(0)]],
    texture2d_array<half, access::write> activeAtlas [[texture(1)]],
    constant BokehUniforms& u                        [[buffer(0)]],
    constant float* focusDistancesM                  [[buffer(1)]],
    constant float* focusMetersBuf                   [[buffer(2)]],
    uint3 gid                                        [[thread_position_in_grid]]
) {
    uint totalSlices = u.numDefocus * u.numField;
    if (gid.x >= activeAtlas.get_width() || gid.y >= activeAtlas.get_height() || gid.z >= totalSlices) return;

    float focusM = (u.focusCombineMode == 1u && u.focusPointCount > 1u)
        ? max(focusMetersBuf[1u], 0.05f)
        : max(focusMetersBuf[0], 0.05f);
    float scaleK = clamp(u.focalLengthMM / max(u.sourceFocalLengthMM, 10.0f), 0.25f, 6.0f);
    float effFocusM = focusM * scaleK;
    uint foc0, foc1;
    float tFoc;
    computeFocusBracket(focusDistancesM, u.numFocus, effFocusM, foc0, foc1, tFoc);

    uint strideF = totalSlices;
    uint strideFocus = u.numF * strideF;
    uint2 xy = gid.xy;
    uint sliceIdx = gid.z;

    auto readF = [&](uint foc) -> float4 {
        float4 v0 = float4(fullAtlas.read(xy, foc * strideFocus + u.fIndex0 * strideF + sliceIdx));
        if (u.fIndex1 == u.fIndex0 || u.fBlend < 1e-4f) return v0;
        float4 v1 = float4(fullAtlas.read(xy, foc * strideFocus + u.fIndex1 * strideF + sliceIdx));
        return mix(v0, v1, u.fBlend);
    };

    float4 outVal = readF(foc0);
    if (foc1 != foc0 && tFoc > 1e-4f) {
        outVal = mix(outVal, readF(foc1), tFoc);
    }
    activeAtlas.write(half4(outVal), xy, sliceIdx);
}

// ============================================================================
// Kernel 2A: Coarse Scale-Adaptive Inverse-Depth Joint Bilateral Upsample
// Uses nearest raw-depth taps + inverse-depth (diopter) averaging so far background
// pixels (e.g. 50m sky) NEVER inflate foreground/pole/fence depths via flying pixels.
// ============================================================================
kernel void computeCoarseRefinedDepth(
    texture2d<half, access::read>    srcLinearTex   [[texture(0)]],
    texture2d<float, access::sample> rawDepthTex    [[texture(1)]],
    texture2d<float, access::write>  coarseDepthTex [[texture(2)]],
    constant BokehUniforms& u                       [[buffer(0)]],
    uint2 gid                                       [[thread_position_in_grid]]
) {
    if (gid.x >= u.imageSize.x || gid.y >= u.imageSize.y) return;

    if ((u.depthRefineFlags & kDepthRefineOff) != 0u) {
        // Refinement off: plain bilinear upsampling of the model depth (metres), no RGB guidance.
        int2 dSize = int2(rawDepthTex.get_width(), rawDepthTex.get_height());
        float2 uD = (float2(gid) + 0.5f) * float2(dSize) / float2(u.imageSize) - 0.5f;
        int2 q0 = int2(floor(uD));
        float2 t = uD - float2(q0);
        int2 lo = clamp(q0, int2(0), dSize - int2(1));
        int2 hi = clamp(q0 + int2(1), int2(0), dSize - int2(1));
        float d00 = rawDepthTex.read(uint2(lo.x, lo.y)).r, d10 = rawDepthTex.read(uint2(hi.x, lo.y)).r;
        float d01 = rawDepthTex.read(uint2(lo.x, hi.y)).r, d11 = rawDepthTex.read(uint2(hi.x, hi.y)).r;
        float dB = mix(mix(d00, d10, t.x), mix(d01, d11, t.x), t.y);
        coarseDepthTex.write(float4(max(dB, 0.05f), 0.0f, 0.0f, 1.0f), gid);
        return;
    }

    // Nearest tap prevents bilinear pre-mixing of foreground & far-background depths across sharp silhouettes
    constexpr sampler nearestClamp(coord::normalized, address::clamp_to_edge, filter::nearest);
    float2 invSize = 1.0f / float2(u.imageSize);
    float2 uvCenter = (float2(gid) + 0.5f) * invSize;

    float3 c0 = max(float3(srcLinearTex.read(gid).rgb), float3(0.0f));
    float4 d0 = edgeDescriptor(c0);

    float invTwoSigmaR2 = 0.5f / max(u.depthEdgeSigma * u.depthEdgeSigma * 8.5f, 1e-4f);
    int stride = max(int(u.bilateralStridePx), 1);
    int2 maxCoord = int2(u.imageSize) - int2(1);

    float luma0 = dot(c0, kP3Luma);
    float sumInvD = 0.0f;
    float sumI = 0.0f;
    float sumII = 0.0f;
    float sumID = 0.0f;
    float sumW = 0.0f;
    float minInvD = 1e6f;
    float maxInvD = 0.0f;

    if ((u.depthRefineFlags & kDepthRefineJBU) != 0u) {
        // Joint bilateral upsampling (Kopf et al. 2007): one tap per depth texel around this pixel, read
        // exactly at the texel, weighted by the continuous distance from this pixel to the texel centre and
        // by the colour of the image pixel at that centre. The legacy loop below places taps at integer
        // pixel offsets and reads the nearest texel, so every pixel inside a texel sees the same taps with
        // the same weights and the output steps in texel-sized blocks (8 px at 12MP with a 512 px model).
        int2 dSize = int2(rawDepthTex.get_width(), rawDepthTex.get_height());
        float2 ratio = float2(u.imageSize) / float2(dSize);
        float2 uD = (float2(gid) + 0.5f) / ratio - 0.5f;
        int2 base = int2(floor(uD + 0.5f));
        float mV[25], mW[25];
        int mN = 0;
        for (int dy = -2; dy <= 2; ++dy) {
            for (int dx = -2; dx <= 2; ++dx) {
                int2 q = clamp(base + int2(dx, dy), int2(0), dSize - int2(1));
                float2 dq = float2(q) - uD;
                int2 p = clamp(int2(round((float2(q) + 0.5f) * ratio - 0.5f)), int2(0), maxCoord);
                float3 cp = max(float3(srcLinearTex.read(uint2(p)).rgb), float3(0.0f));
                float4 diff = edgeDescriptor(cp) - d0;
                float w = exp(-0.24f * dot(dq, dq) - dot(diff, diff) * invTwoSigmaR2);
                float invD = 1.0f / max(rawDepthTex.read(uint2(q)).r, 0.05f);
                float lum = dot(cp, kP3Luma);
                sumInvD += invD * w;
                sumI += lum * w;
                sumII += lum * lum * w;
                sumID += lum * invD * w;
                sumW += w;
                minInvD = min(minInvD, invD);
                maxInvD = max(maxInvD, invD);
                mV[mN] = invD; mW[mN] = w; ++mN;
            }
        }
        if ((u.depthRefineFlags & kDepthRefineMedian) != 0u && sumW > 1e-6f) {
            // No luma linear fit here: it re-mixes the two sides along the ramp the median just removed.
            float invMed = weightedMedian25(mV, mW, mN);
            coarseDepthTex.write(float4(1.0f / max(invMed, 1e-4f), 0.0f, 0.0f, 1.0f), gid);
            return;
        }
    } else {
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            int2 p = clamp(int2(gid) + int2(dx * stride, dy * stride), int2(0), maxCoord);
            float3 cp = max(float3(srcLinearTex.read(uint2(p)).rgb), float3(0.0f));
            float4 diff = edgeDescriptor(cp) - d0;
            float wSpatial = exp(-0.24f * float(dx * dx + dy * dy));
            float wRange = exp(-dot(diff, diff) * invTwoSigmaR2);
            float w = wSpatial * wRange;
            float2 uv = (float2(p) + 0.5f) * invSize;
            float dp = max(rawDepthTex.sample(nearestClamp, uv).r, 0.05f);
            float invD = 1.0f / dp;
            float lum = dot(cp, kP3Luma);
            sumInvD += invD * w;
            sumI += lum * w;
            sumII += lum * lum * w;
            sumID += lum * invD * w;
            sumW += w;
            minInvD = min(minInvD, invD);
            maxInvD = max(maxInvD, invD);
        }
    }
    }

    float fallbackD = max(rawDepthTex.sample(nearestClamp, uvCenter).r, 0.05f);
    float invDepth = (sumW > 1e-6f) ? (sumInvD / sumW) : (1.0f / fallbackD);
    if (sumW > 1e-5f) {
        float meanI = sumI / sumW;
        float varI = max(sumII / sumW - meanI * meanI, 0.0f);
        float covID = (sumID / sumW) - meanI * invDepth;
        float a = clamp(covID / (varI + 0.0025f), -2.0f, 2.0f);
        float guidedInvD = clamp(invDepth + a * (luma0 - meanI), minInvD, maxInvD);
        float guideMix = smoothstep(0.0005f, 0.004f, varI);
        invDepth = mix(invDepth, guidedInvD, guideMix);
    }
    float depthM = 1.0f / max(invDepth, 1e-4f);
    coarseDepthTex.write(float4(depthM, 0.0f, 0.0f, 1.0f), gid);
}

inline float rawSignedCoCMM(float depthM, float focusM, constant BokehUniforms& u) {
    float fMM = u.focalLengthMM;
    float scaleK = clamp(fMM / max(u.sourceFocalLengthMM, 10.0f), 0.25f, 6.0f);
    float sMM = max(focusM * 1000.0f * scaleK, fMM * 1.45f);
    float dMM = max(depthM * 1000.0f * scaleK, fMM * 1.15f);
    return (fMM * fMM / (2.0f * u.fNumber * (sMM - fMM))) * ((dMM - sMM) / dMM);
}

// Signed physical CoC (mm) of a refined depth: thin-lens CoC, source lens blur removed in quadrature,
// in-focus deadzone. Identical to the tail of the refinement kernels (used by the refinement-off path).
struct EffectiveFocusSample {
    float focusM;
    float blurScale;
    float rawCoC;
};

inline EffectiveFocusSample resolveEffectiveFocus(
    float depthM,
    constant BokehUniforms& u,
    constant float* focusMetersBuf
) {
    uint count = clamp(u.focusPointCount, 1u, 4u);
    uint activeIdx = min(u.activeFocusIndex, count - 1u);
    if (u.focusCombineMode == 0u || count <= 1u) {
        float fm = max(focusMetersBuf[0], 0.05f);
        float bs = clamp(u.focusBlurScale[activeIdx], 0.25f, 2.0f);
        return EffectiveFocusSample{ fm, bs, rawSignedCoCMM(depthM, fm, u) * bs };
    }
    float bestFM = max(focusMetersBuf[1u], 0.05f);
    float bestBS = clamp(u.focusBlurScale[0], 0.25f, 2.0f);
    float bestCoC = rawSignedCoCMM(depthM, bestFM, u) * bestBS;
    float bestAbs = abs(bestCoC);
    for (uint k = 1u; k < count; ++k) {
        float fm = max(focusMetersBuf[1u + k], 0.05f);
        float bs = clamp(u.focusBlurScale[k], 0.25f, 2.0f);
        float c = rawSignedCoCMM(depthM, fm, u) * bs;
        float ac = abs(c);
        if (ac < bestAbs) {
            bestAbs = ac;
            bestFM = fm;
            bestBS = bs;
            bestCoC = c;
        }
    }
    return EffectiveFocusSample{ bestFM, bestBS, bestCoC };
}

inline float finalizeRefinedCoCMM(
    float depthM,
    EffectiveFocusSample ef,
    constant BokehUniforms& u
) {
    float cocMM = ef.rawCoC;
    float rPhone35 = estimateSourceBlurMM(depthM, ef.focusM, u) * ef.blurScale;
    if (rPhone35 > 0.0f) {
        float c2 = cocMM * cocMM - rPhone35 * rPhone35;
        cocMM = (c2 > 0.0f) ? copysign(sqrt(c2), cocMM) : 0.0f;
    }
    float absCoC = abs(cocMM);
    float dz = max(u.inFocusDeadzoneMM, 0.0f);
    if (absCoC <= dz) return 0.0f;
    float excess = absCoC - dz;
    float recover = smoothstep(0.0f, max(dz * 4.0f, 0.045f), excess);
    return copysign(min(excess + dz * recover, u.maxCoCRadiusMM), cocMM);
}

// `kDepthRefineSnap`: the depth model draws every depth edge as a soft ramp 2-3 model texels wide
// (16-24 px at 12MP with a 512 px model, 4-6 px with 2048 px), and the bilateral stages keep it because the
// ramp pixels themselves sit on both colours. Probe 16 points (8 directions at R/2 and R, R = 3 texels):
// when they span a real depth step and this pixel lies inside the step (not on either side), move it to
// the side whose probes match its colour. Ambiguous colour keeps the ramp (blend by the colour margin),
// so low-contrast silhouettes do not flicker; a thin structure (wire) has no near probes and is kept.
template <typename DepthTex>
inline float snapDepthAcrossEdge(
    texture2d<half, access::read> srcLinearTex,
    DepthTex depthTex,
    constant BokehUniforms& u,
    int2 gid,
    int2 maxCoord,
    float4 d0,
    float depthM
) {
    float R = clamp(3.0f * float(max(u.bilateralStridePx, 1u)), 4.0f, 48.0f);
    const float2 kDirs[8] = {
        float2(1.0f, 0.0f), float2(-1.0f, 0.0f), float2(0.0f, 1.0f), float2(0.0f, -1.0f),
        float2(0.7071f, 0.7071f), float2(-0.7071f, 0.7071f), float2(0.7071f, -0.7071f), float2(-0.7071f, -0.7071f)
    };
    float pd[16];
    int2 pp[16];
    float nearD = depthM, farD = depthM;
    for (int i = 0; i < 16; ++i) {
        float r = (i < 8) ? (0.5f * R) : R;
        pp[i] = clamp(gid + int2(round(kDirs[i & 7] * r)), int2(0), maxCoord);
        pd[i] = max(depthTex.read(uint2(pp[i])).r, 0.05f);
        nearD = min(nearD, pd[i]);
        farD = max(farD, pd[i]);
    }
    if (farD < nearD * 1.12f) return depthM;
    float invNear = 1.0f / nearD, invFar = 1.0f / farD, invC = 1.0f / depthM;
    float t = (invC - invFar) / max(invNear - invFar, 1e-6f);
    if (t < 0.08f || t > 0.92f) return depthM;

    float nearCut = mix(invFar, invNear, 0.75f);
    float farCut = mix(invFar, invNear, 0.25f);
    float nearAff = 0.0f, nearInv = 0.0f, nearW = 0.0f;
    float farAff = 0.0f, farInv = 0.0f, farW = 0.0f;
    for (int i = 0; i < 16; ++i) {
        float invD = 1.0f / pd[i];
        bool isNear = invD >= nearCut;
        bool isFar = invD <= farCut;
        if (!isNear && !isFar) continue;
        float3 cp = max(float3(srcLinearTex.read(uint2(pp[i])).rgb), float3(0.0f));
        float4 diff = edgeDescriptor(cp) - d0;
        float aff = exp(-dot(diff, diff) * 0.14f);
        if (isNear) { nearAff += aff; nearInv += invD; nearW += 1.0f; }
        else        { farAff += aff;  farInv += invD;  farW += 1.0f; }
    }
    if (nearW < 1.0f || farW < 1.0f) return depthM;
    // Mean affinity per probe, so a side is not favoured for having more probes.
    float nA = nearAff / nearW, fA = farAff / farW;
    float pNear = nA / max(nA + fA, 1e-6f);
    float margin = abs(pNear - 0.5f) * 2.0f;
    float w = smoothstep(0.25f, 0.60f, margin);
    float invTarget = (pNear >= 0.5f) ? (nearInv / nearW) : (farInv / farW);
    return 1.0f / max(mix(invC, invTarget, w), 1e-4f);
}

// ============================================================================
// Kernel 2B: Fine 1px Edge-Locking Inverse-Depth Bilateral + Signed Physical CoC
// ============================================================================
kernel void computeRefinedDepthAndCoC(
    texture2d<half, access::read>   srcLinearTex   [[texture(0)]],
    texture2d<float, access::read>  coarseDepthTex [[texture(1)]],
    texture2d<half, access::write>  cocDepthTex    [[texture(2)]],
    constant BokehUniforms& u                      [[buffer(0)]],
    constant float* focusMetersBuf                 [[buffer(1)]],
    uint2 gid                                      [[thread_position_in_grid]],
    uint2 lid                                      [[thread_position_in_threadgroup]],
    uint2 tgId                                     [[threadgroup_position_in_grid]]
) {
    int2 maxCoord = int2(u.imageSize) - int2(1);
    uint2 tgOrigin = tgId * 16u;
    uint lIdx = lid.y * 16u + lid.x;

    threadgroup float4 sDesc[400];
    threadgroup float  sDepth[400];
    threadgroup half   sLum[400];
    for (uint t = lIdx; t < 400u; t += 256u) {
        int tx = int(t % 20u) - 2;
        int ty = int(t / 20u) - 2;
        int2 p = clamp(int2(tgOrigin) + int2(tx, ty), int2(0), maxCoord);
        float3 cp = max(float3(srcLinearTex.read(uint2(p)).rgb), float3(0.0f));
        sDesc[t] = edgeDescriptor(cp);
        sDepth[t] = max(coarseDepthTex.read(uint2(p)).r, 0.05f);
        sLum[t] = half(min(dot(cp, kP3Luma), 65000.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gid.x >= u.imageSize.x || gid.y >= u.imageSize.y) return;

    uint cRow = (lid.y + 2u) * 20u + (lid.x + 2u);
    float4 d0 = sDesc[cRow];
    float lum0 = float(sLum[cRow]);
    float fallbackD = sDepth[cRow];

    if ((u.depthRefineFlags & kDepthRefineOff) != 0u) {
        EffectiveFocusSample efOff = resolveEffectiveFocus(fallbackD, u, focusMetersBuf);
        cocDepthTex.write(half4(half(finalizeRefinedCoCMM(fallbackD, efOff, u)), half(fallbackD), 0.0h, 1.0h), gid);
        return;
    }

    float invTwoSigmaR2 = 0.5f / max(u.depthEdgeSigma * u.depthEdgeSigma * 6.5f, 1e-4f);

    float sumInvD = 0.0f;
    float sumW = 0.0f;
    float minD = 1e6f;
    float maxD = 0.0f;
    half  dArr[25];
    half  dist2Arr[25];
    half  lumArr[25];
    int   kIdx = 0;
    float fV[25], fW[25];

    for (int dy = -2; dy <= 2; ++dy) {
        uint rowOff = uint(int(lid.y) + 2 + dy) * 20u + uint(int(lid.x) + 2);
        for (int dx = -2; dx <= 2; ++dx) {
            uint sIdx = uint(int(rowOff) + dx);
            float4 diff = sDesc[sIdx] - d0;
            float dist2 = dot(diff, diff);
            float w = exp(-0.26f * float(dx * dx + dy * dy) - dist2 * invTwoSigmaR2);
            float dp = sDepth[sIdx];
            sumInvD += (1.0f / dp) * w;
            sumW += w;
            minD = min(minD, dp);
            maxD = max(maxD, dp);
            dArr[kIdx] = half(min(dp, 65000.0f));
            dist2Arr[kIdx] = half(min(dist2, 65000.0f));
            lumArr[kIdx] = sLum[sIdx];
            fV[kIdx] = 1.0f / dp; fW[kIdx] = w;
            kIdx++;
        }
    }

    float invDepth = (sumW > 1e-6f) ? (sumInvD / sumW) : (1.0f / fallbackD);
    if ((u.depthRefineFlags & kDepthRefineMedianFine) != 0u && sumW > 1e-6f) invDepth = weightedMedian25(fV, fW, 25);
    float depthM = 1.0f / max(invDepth, 1e-4f);
    float focusM = max(focusMetersBuf[0], 0.05f);
    if ((u.depthRefineFlags & kDepthRefineSnap) != 0u) {
        depthM = snapDepthAcrossEdge(srcLinearTex, coarseDepthTex, u, int2(gid), maxCoord, d0, depthM);
    }

    // Strictly scoped CoC-space phantom-depth elimination across detached foreground silhouettes:
    // Run single-plane phantom snap only when focusing on a single plane; in Split Focus mode,
    // per-pixel CoC resolves against the nearest active focus plane so silhouettes do not shift by active chip.
    if (u.focusCombineMode == 0u || u.focusPointCount <= 1u) {
        float outerMinD = minD;
        float outerMaxD = maxD;
        float cocSpan5 = rawSignedCoCMM(maxD, focusM, u) - rawSignedCoCMM(minD, focusM, u);
        const int2 kOuter[12] = {
            int2(-4, 0), int2(4, 0), int2(0, -4), int2(0, 4),
            int2(-3, -3), int2(3, -3), int2(-3, 3), int2(3, 3),
            int2(-7, 0), int2(7, 0), int2(0, -7), int2(0, 7)
        };
        if (cocSpan5 > 0.12f) {
            for (int oi = 0; oi < 12; ++oi) {
                int2 op = clamp(int2(gid) + kOuter[oi], int2(0), maxCoord);
                float od = max(coarseDepthTex.read(uint2(op)).r, 0.05f);
                outerMinD = min(outerMinD, od);
                outerMaxD = max(outerMaxD, od);
            }
        }
        float cocNear = rawSignedCoCMM(outerMinD, focusM, u);
        float cocFar  = rawSignedCoCMM(outerMaxD, focusM, u);
        if (cocNear < -0.10f && cocFar > -0.02f && (cocFar - cocNear) > 0.35f) {
            float invNear = 1.0f / outerMinD;
            float invFar  = 1.0f / outerMaxD;
            float invMid  = 1.0f / depthM;
            float gapHi = mix(invFar, invNear, 0.74f);
            float gapLo = mix(invFar, invNear, 0.08f);
            if (invMid < gapHi && invMid > gapLo) {
                float nearInvCut = mix(invFar, invNear, 0.68f);
                float farInvCut  = mix(invFar, invNear, 0.25f);
                float nearAff = 0.0f, nearInvSum = 0.0f;
                float farAff  = 0.0f, farInvSum  = 0.0f;
                float farLumSum = 0.0f, farCount = 0.0f;
                for (int i = 0; i < 25; ++i) {
                    float d = float(dArr[i]);
                    float invD = 1.0f / d;
                    float d2 = float(dist2Arr[i]);
                    float aff = exp(-d2 * 0.14f);
                    if (invD >= nearInvCut) {
                        nearAff += aff;
                        nearInvSum += invD * aff;
                    } else if (invD <= farInvCut) {
                        farAff += aff;
                        farInvSum += invD * aff;
                        farLumSum += float(lumArr[i]);
                        farCount += 1.0f;
                    }
                }
                if (nearAff <= 1e-6f || farAff <= 1e-6f) {
                    for (int oi = 0; oi < 12; ++oi) {
                        int2 op = clamp(int2(gid) + kOuter[oi], int2(0), maxCoord);
                        float d = max(coarseDepthTex.read(uint2(op)).r, 0.05f);
                        float invD = 1.0f / d;
                        float3 cp = max(float3(srcLinearTex.read(uint2(op)).rgb), float3(0.0f));
                        float4 diff = edgeDescriptor(cp) - d0;
                        float aff = exp(-dot(diff, diff) * 0.14f);
                        if (invD >= nearInvCut) {
                            nearAff += aff;
                            nearInvSum += invD * aff;
                        } else if (invD <= farInvCut) {
                            farAff += aff;
                            farInvSum += invD * aff;
                            farLumSum += dot(cp, kP3Luma);
                            farCount += 1.0f;
                        }
                    }
                }
                if (nearAff > 1e-6f && farAff > 1e-6f && farCount > 0.0f) {
                    float dNear = nearAff / max(nearInvSum, 1e-6f);
                    float dFar  = farAff  / max(farInvSum, 1e-6f);
                    float farMeanLum = farLumSum / farCount;
                    float nearBias = (lum0 < farMeanLum * 0.72f) ? 1.65f : 1.0f;
                    depthM = (nearAff * nearBias >= farAff) ? dNear : dFar;
                }
            }
        }

        if (cocNear < -0.10f && cocFar > -0.02f && (cocFar - cocNear) > 0.35f
            && rawSignedCoCMM(depthM, focusM, u) > mix(cocNear, cocFar, 0.5f)) {
            depthM = max(depthM, min(outerMaxD, focusM));
        }
    }

    EffectiveFocusSample ef = resolveEffectiveFocus(depthM, u, focusMetersBuf);
    float cocMM = finalizeRefinedCoCMM(depthM, ef, u);

    cocDepthTex.write(half4(half(cocMM), half(depthM), half(0.0h), half(1.0h)), gid);
}

// ============================================================================
// Kernel 2C: Build Half-Res Premultiplied Background-Only Mipmap Base
// Stores only defocused background pixels (coc > 0) with alpha = 1.0 and zeroes out
// in-focus & foreground pixels (alpha = 0.0). Hardware mipmap generation then averages
// tiny point lights smoothly across the sample footprint with ZERO foreground bleed!
// ============================================================================
kernel void buildBackgroundMipBase(
    texture2d<half, access::read>  srcLinearTex [[texture(0)]],
    texture2d<half, access::read>  cocDepthTex  [[texture(1)]],
    texture2d<half, access::write> bgMipBaseTex [[texture(2)]],
    texture2d<half, access::write> fgMipBaseTex [[texture(3)]],
    constant BokehUniforms& u                   [[buffer(0)]],
    uint2 gid                                   [[thread_position_in_grid]]
) {
    uint dstW = bgMipBaseTex.get_width();
    uint dstH = bgMipBaseTex.get_height();
    if (gid.x >= dstW || gid.y >= dstH) return;

    uint2 base = gid * 2u;
    uint2 maxP = u.imageSize - uint2(1u);
    float3 bgSumRGB = float3(0.0f);
    float  bgSumA = 0.0f;
    float3 fgSumRGB = float3(0.0f);
    float  fgSumA = 0.0f;

    for (uint sy = 0; sy < 2u; ++sy) {
        for (uint sx = 0; sx < 2u; ++sx) {
            uint2 p = min(base + uint2(sx, sy), maxP);
            float coc = float(cocDepthTex.read(p).r);
            if (coc > 1e-4f) {
                float3 rgb = max(float3(srcLinearTex.read(p).rgb), float3(0.0f));
                // Apply specular highlight boost BEFORE mipmap downsampling so small 2x2-3x3
                // clipped point lights retain their boosted energy across large bokeh footprints.
                rgb = boostSpecularBokeh(rgb, coc, u);
                bgSumRGB += rgb;
                bgSumA += 1.0f;
            } else if (coc < -1e-4f) {
                float3 rgb = max(float3(srcLinearTex.read(p).rgb), float3(0.0f));
                rgb = boostSpecularBokeh(rgb, -coc, u);
                fgSumRGB += rgb;
                fgSumA += 1.0f;
            }
        }
    }
    bgMipBaseTex.write(half4(half3(bgSumRGB * 0.25f), half(bgSumA * 0.25f)), gid);
    fgMipBaseTex.write(half4(half3(fgSumRGB * 0.25f), half(fgSumA * 0.25f)), gid);
}

// ============================================================================
// Kernel 3A & 3B: Per-Tile (16x16) True PSF Extent Reduction & Separable H+V Dilation
// Uses actual `.lenspack` `activeHalfExtents` (capturing 1.2x-3.0x corner coma & foreground spread)
// and separable H+V passes with exact tile-interval distance (no 36-tile cap at 48MP!).
// Tile channels: .x = minCoC (<0 if FG), .y = maxFgExtentMM, .z = maxBgExtentMM, .w = minFgDepth
// ============================================================================
kernel void buildTileCoCExtents(
    texture2d<half, access::read>  cocDepthTex       [[texture(0)]],
    texture2d<half, access::write> tileRawTex        [[texture(1)]],
    constant BokehUniforms& u                        [[buffer(0)]],
    constant float* defocusAxis                      [[buffer(1)]],
    constant float* fieldAxis                        [[buffer(2)]],
    constant float* activeHalfExtents                [[buffer(3)]],
    constant float* focusMetersBuf                   [[buffer(4)]],
    uint2 tid                                        [[thread_position_in_grid]]
) {
    if (tid.x >= u.tileGridSize.x || tid.y >= u.tileGridSize.y) return;

    uint2 base = tid * 16u;
    uint2 end = min(base + 16u, u.imageSize);

    // Conservative max field height among the 4 tile corners so corner coma PSF extent is never underestimated
    float2 imgF = float2(u.imageSize);
    float2 imgMid = imgF * 0.5f;
    float halfDiagPx = max(0.5f * length(imgF), 1.0f);
    float2 bF = float2(base);
    float2 eF = float2(end);
    float maxCornerDist = max(
        max(length(float2(bF.x, bF.y) - imgMid), length(float2(eF.x, bF.y) - imgMid)),
        max(length(float2(bF.x, eF.y) - imgMid), length(float2(eF.x, eF.y) - imgMid))
    );
    float tileFieldNorm = clamp(maxCornerDist / halfDiagPx, 0.0f, 1.0f);
    uint h0, h1;
    float th;
    findAxisBracket(fieldAxis, u.numField, tileFieldNorm, h0, h1, th);

    float minCoC = 0.0f;
    float maxFgExtentMM = 0.0f;
    float maxBgExtentMM = 0.0f;
    float minDepth = 1e4f;

    for (uint y = base.y; y < end.y; ++y) {
        for (uint x = base.x; x < end.x; ++x) {
            float2 cd = float2(cocDepthTex.read(uint2(x, y)).rg);
            if (cd.x < -1e-4f) {
                float cocForExt = cd.x;
                if (u.isUltraMode != 0) {
                    // Ultra silhouette coverage uses full simulated optical CoC (r_sim, un-subtracted)
                    // so tile search radius always reaches the full semi-transparent foreground veil.
                    float rawSim = max(resolveEffectiveFocus(max(cd.y, 0.05f), u, focusMetersBuf).rawCoC, -u.maxCoCRadiusMM);
                    cocForExt = min(cd.x, rawSim);
                }
                minCoC = min(minCoC, cd.x);
                minDepth = min(minDepth, cd.y);
                float ext = psfHalfExtentMM(defocusAxis, activeHalfExtents, u, h0, h1, th, cocForExt);
                maxFgExtentMM = max(maxFgExtentMM, ext);
            } else if (cd.x > 1e-4f) {
                float ext = psfHalfExtentMM(defocusAxis, activeHalfExtents, u, h0, h1, th, cd.x);
                maxBgExtentMM = max(maxBgExtentMM, ext);
            }
        }
    }
    tileRawTex.write(half4(half(minCoC), half(maxFgExtentMM), half(maxBgExtentMM), half(minDepth)), tid);
}

kernel void dilateTileCoCExtentsH(
    texture2d<half, access::read>  tileRawTex      [[texture(0)]],
    texture2d<half, access::write> tileDilatedHTex [[texture(1)]],
    constant BokehUniforms& u                      [[buffer(0)]],
    uint2 tid                                      [[thread_position_in_grid]]
) {
    if (tid.x >= u.tileGridSize.x || tid.y >= u.tileGridSize.y) return;

    int maxTileR = max(int(u.tileDilationRadius), 2);
    int maxX = int(u.tileGridSize.x) - 1;

    float minCoC = 0.0f;
    float maxFgExt = 0.0f;
    float maxBgExt = 0.0f;
    float minFgDepth = 1e4f;

    for (int dx = -maxTileR; dx <= maxTileR; ++dx) {
        int qx = int(tid.x) + dx;
        if (qx < 0 || qx > maxX) continue;
        float4 t = float4(tileRawTex.read(uint2(uint(qx), tid.y)));
        // Exact horizontal edge-to-edge distance between 16px tile intervals
        float distPx = float(max(abs(dx) - 1, 0)) * 16.0f;
        float fgReachPx = t.y * u.pxPerMM * 1.06f;
        float bgReachPx = t.z * u.pxPerMM * 1.06f;
        if (t.x < -1e-4f && fgReachPx >= distPx) {
            minCoC = min(minCoC, t.x);
            maxFgExt = max(maxFgExt, t.y);
            minFgDepth = min(minFgDepth, t.w);
        }
        if (bgReachPx >= distPx) {
            maxBgExt = max(maxBgExt, t.z);
        }
    }
    tileDilatedHTex.write(half4(half(minCoC), half(maxFgExt), half(maxBgExt), half(minFgDepth)), tid);
}

kernel void dilateTileCoCExtentsV(
    texture2d<half, access::read>  tileDilatedHTex [[texture(0)]],
    texture2d<half, access::write> tileDilatedTex  [[texture(1)]],
    constant BokehUniforms& u                      [[buffer(0)]],
    uint2 tid                                      [[thread_position_in_grid]]
) {
    if (tid.x >= u.tileGridSize.x || tid.y >= u.tileGridSize.y) return;

    int maxTileR = max(int(u.tileDilationRadius), 2);
    int maxY = int(u.tileGridSize.y) - 1;

    float minCoC = 0.0f;
    float maxFgExt = 0.0f;
    float maxBgExt = 0.0f;
    float minFgDepth = 1e4f;

    for (int dy = -maxTileR; dy <= maxTileR; ++dy) {
        int qy = int(tid.y) + dy;
        if (qy < 0 || qy > maxY) continue;
        float4 t = float4(tileDilatedHTex.read(uint2(tid.x, uint(qy))));
        // Exact vertical edge-to-edge distance between 16px tile intervals
        float distPx = float(max(abs(dy) - 1, 0)) * 16.0f;
        float fgReachPx = t.y * u.pxPerMM * 1.06f;
        float bgReachPx = t.z * u.pxPerMM * 1.06f;
        if (t.x < -1e-4f && fgReachPx >= distPx) {
            minCoC = min(minCoC, t.x);
            maxFgExt = max(maxFgExt, t.y);
            minFgDepth = min(minFgDepth, t.w);
        }
        if (bgReachPx >= distPx) {
            maxBgExt = max(maxBgExt, t.z);
        }
    }
    tileDilatedTex.write(half4(half(minCoC), half(maxFgExt), half(maxBgExt), half(minFgDepth)), tid);
}

// ============================================================================
// Fast Active 2D PSF Sampling (Pre-blended Focus x F-Number, Pre-bracketed Field)
// ============================================================================
inline float4 sampleActiveAtlas(
    texture2d_array<half, access::sample> activeAtlas,
    sampler psfSampler,
    uint numField,
    uint d0, uint d1, float td,
    uint h0, uint h1, float th,
    float2 uv
) {
    float4 s00 = float4(activeAtlas.sample(psfSampler, uv, d0 * numField + h0));
    float4 r0 = (h1 != h0 && th > 1e-4f)
        ? mix(s00, float4(activeAtlas.sample(psfSampler, uv, d0 * numField + h1)), th)
        : s00;
    if (d1 != d0 && td > 1e-4f) {
        float4 s10 = float4(activeAtlas.sample(psfSampler, uv, d1 * numField + h0));
        float4 r1 = (h1 != h0 && th > 1e-4f)
            ? mix(s10, float4(activeAtlas.sample(psfSampler, uv, d1 * numField + h1)), th)
            : s10;
        return mix(r0, r1, td);
    }
    return r0;
}

inline float4 sampleActivePSF(
    texture2d_array<half, access::sample> activeAtlas,
    constant float* defocusAxis,
    constant float* activeHalfExtents,
    constant BokehUniforms& u,
    uint h0, uint h1, float th,
    float cocMM,
    float2 radialUnit,
    float2 scatterVecPx,
    thread float& outPsfRadiusPx
) {
    float cMin = defocusAxis[0];
    float cMax = defocusAxis[u.numDefocus - 1];
    float cClamped = clamp(cocMM, cMin, cMax);
    float extraScale = (abs(cocMM) > abs(cClamped) && abs(cClamped) > 1e-5f)
        ? (abs(cocMM) / abs(cClamped))
        : 1.0f;

    uint d0, d1;
    float td;
    findAxisBracket(defocusAxis, u.numDefocus, cClamped, d0, d1, td);

    float e0 = mix(activeHalfExtents[d0 * u.numField + h0], activeHalfExtents[d0 * u.numField + h1], th);
    float halfExtMM = (d1 != d0 && td > 1e-4f)
        ? mix(e0, mix(activeHalfExtents[d1 * u.numField + h0], activeHalfExtents[d1 * u.numField + h1], th), td)
        : e0;
    halfExtMM *= extraScale;

    float rPx = max(halfExtMM * u.pxPerMM, 0.5f);
    outPsfRadiusPx = rPx;

    float rBound = rPx * 1.4143f;
    if (abs(scatterVecPx.x) > rBound || abs(scatterVecPx.y) > rBound) {
        return float4(0.0f);
    }

    float invR = 1.0f / rPx;
    float uRad = ( scatterVecPx.x * radialUnit.x + scatterVecPx.y * radialUnit.y) * invR;
    float uTan = (-scatterVecPx.x * radialUnit.y + scatterVecPx.y * radialUnit.x) * invR;
    if (abs(uRad) > 1.0f || abs(uTan) > 1.0f) {
        return float4(0.0f);
    }

    float2 uv = float2(uTan * 0.5f + 0.5f, uRad * 0.5f + 0.5f);
    constexpr sampler psfSampler(coord::normalized, address::clamp_to_zero, filter::linear);
    return sampleActiveAtlas(activeAtlas, psfSampler, u.numField, d0, d1, td, h0, h1, th, uv);
}

// ============================================================================
// Kernel 4: Full Physical Lens & Bokeh Gather (Nearest CoC + Active PSF + Highlight Boost)
// ============================================================================
kernel void renderPhysicalOpticalBokeh(
    texture2d<half, access::sample>       srcLinearTex   [[texture(0)]],
    texture2d<half, access::sample>       cocDepthTex    [[texture(1)]],
    texture2d<half, access::read>         tileDilatedTex [[texture(2)]],
    texture2d_array<half, access::sample> activeAtlas    [[texture(3)]],
    texture2d<half, access::write>        dstLinearTex   [[texture(4)]],
    texture2d<half, access::sample>       bgMipTex       [[texture(5)]],
    texture2d<half, access::sample>       fgMipTex       [[texture(6)]],
    constant BokehUniforms& u                            [[buffer(0)]],
    constant float* defocusAxis                          [[buffer(1)]],
    constant float* fieldAxis                            [[buffer(2)]],
    constant float* activeHalfExtents                    [[buffer(3)]],
    constant float* activeRelFlux                        [[buffer(4)]],
    constant uint& rowOffset                             [[buffer(5)]],
    uint2 tid                                            [[thread_position_in_grid]]
) {
    // Dispatched in horizontal bands (rowOffset) so long gathers report progress between bands
    uint2 gid = uint2(tid.x, tid.y + rowOffset);
    if (gid.x >= u.imageSize.x || gid.y >= u.imageSize.y) return;

    constexpr sampler linClamp(coord::normalized, address::clamp_to_edge, filter::linear);
    constexpr sampler mipClamp(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);
    // Nearest-neighbor sampler for CoC & depth prevents artificial mid-CoC edge halos!
    constexpr sampler nearestClamp(coord::normalized, address::clamp_to_edge, filter::nearest);
    constexpr sampler psfSampler(coord::normalized, address::clamp_to_zero, filter::linear);

    float2 imgF = float2(u.imageSize);
    float2 invImg = 1.0f / imgF;
    float2 centerPx = float2(gid) + 0.5f;
    float2 centerUV = centerPx * invImg;
    float2 imgMid = imgF * 0.5f;
    float  halfDiagPx = 0.5f * length(imgF);
    float  invHalfDiag = 1.0f / max(halfDiagPx, 1.0f);
    float  atlasW = float(activeAtlas.get_width());

    float3 centerColor = max(float3(srcLinearTex.sample(linClamp, centerUV).rgb), float3(0.0f));
    float2 centerCD = float2(cocDepthTex.sample(nearestClamp, centerUV).rg);
    float  cocP = centerCD.x;
    float  depthP = centerCD.y;
    float  invDepthP = 1.0f / max(depthP, 0.05f);

    uint2 tileCoord = min(gid / 16u, u.tileGridSize - 1u);
    float4 tileInfo = float4(tileDilatedTex.read(tileCoord));
    float tileMinCoC = tileInfo.x;

    float2 relCenter = centerPx - imgMid;
    float  distCenter = length(relCenter);
    float  fieldNormP = clamp(distCenter * invHalfDiag, 0.0f, 1.0f);
    float2 radialUnitP = (distCenter > 1e-3f) ? (relCenter / distCenter) : float2(0.0f, 1.0f);

    // Precompute field bracket ONCE per pixel (invariant across all gather samples!)
    uint h0, h1;
    float th;
    findAxisBracket(fieldAxis, u.numField, fieldNormP, h0, h1, th);

    float2 rand2 = hash2dPCG(gid);
    float angleJitter = rand2.x * (2.0f * kPi);
    float radialJitter = 0.15f + 0.70f * rand2.y;
    float maxR = max(u.maxSearchRadiusPx, 16.0f);

    // ------------------------------------------------------------------------
    // PART A: In-Focus Optical Character, Background Bokeh Gather,
    //         OR Behind-Foreground Disocclusion Gather (for translucent thin foregrounds)
    // ------------------------------------------------------------------------
    float3 bgResult = centerColor;
    float  disoccFactor = 0.0f;

    if (cocP < -1e-4f) {
        float selfFgR = psfHalfExtentMM(defocusAxis, activeHalfExtents, u, h0, h1, th, cocP) * u.pxPerMM * 1.06f;
        float maxLocalDisoccR = max(u.pxPerMM * 0.95f, 28.0f);
        float disoccR = clamp(max(selfFgR * 0.72f, 8.0f), 8.0f, min(maxR, maxLocalDisoccR));
        uint nDis = min(u.bgSampleCount, 64u);
        float invNDis = 1.0f / float(nDis);
        float3 disRGB = float3(0.0f);
        float disW = 0.0f;
        float disTotalW = 0.0f;
        float theta0 = angleJitter + 0.52359878f;
        float2 rotDir = float2(cos(theta0), sin(theta0));

        for (uint i = 0; i < nDis; ++i) {
            float2 curDir = rotDir;
            rotDir = rotateGolden(rotDir);
            float rFrac = (float(i) + 0.5f) * invNDis;
            float2 offsetPx = curDir * (rFrac * disoccR);
            float2 qPx = centerPx + offsetPx;
            if (qPx.x < 0.0f || qPx.x >= imgF.x || qPx.y < 0.0f || qPx.y >= imgF.y) continue;
            float2 qUV = qPx * invImg;

            float wDist = exp(-5.0f * rFrac * rFrac);
            disTotalW += wDist;

            float2 qCD = float2(cocDepthTex.sample(nearestClamp, qUV).rg);
            float cocQ = qCD.x;
            float depthQ = qCD.y;
            if (depthQ <= depthP + 0.11f * max(depthP, 0.05f)) continue;
            if (cocQ < -1e-4f && depthQ < depthP * 1.25f) continue;

            float3 qCol;
            if (cocQ > 1e-4f) {
                float bgBlurPx = cocQ * u.pxPerMM * 0.35f;
                float bgMipLvl = clamp(log2(max(bgBlurPx, 1.0f)) - 1.0f, 0.0f, u.bgMipMaxLevel);
                float4 mv = float4(bgMipTex.sample(mipClamp, qUV, level(bgMipLvl)));
                qCol = (mv.a > 0.05f)
                    ? max(mv.rgb / mv.a, float3(0.0f))
                    : max(float3(srcLinearTex.sample(linClamp, qUV).rgb), float3(0.0f));
            } else if (cocQ < -1e-4f) {
                float midBlurPx = (-cocQ) * u.pxPerMM * 0.35f;
                float midMipLvl = clamp(log2(max(midBlurPx, 1.0f)) - 1.0f, 0.0f, u.bgMipMaxLevel);
                float4 mv = float4(fgMipTex.sample(mipClamp, qUV, level(midMipLvl)));
                qCol = (mv.a > 0.05f)
                    ? max(mv.rgb / mv.a, float3(0.0f))
                    : max(float3(srcLinearTex.sample(linClamp, qUV).rgb), float3(0.0f));
            } else {
                qCol = max(float3(srcLinearTex.sample(linClamp, qUV).rgb), float3(0.0f));
            }
            disRGB += qCol * wDist;
            disW += wDist;
        }
        if (disW > 1e-5f && disTotalW > 1e-5f) {
            bgResult = disRGB / disW;
            disoccFactor = smoothstep(0.015f, 0.120f, disW / disTotalW);
        }
    } else if (abs(cocP) < 1e-4f) {
        if (u.inFocusAberrationStrength > 1e-3f) {
            uint dIF = u.inFocusDefocusIndex;
            float heIF = mix(activeHalfExtents[dIF * u.numField + h0], activeHalfExtents[dIF * u.numField + h1], th);
            float rInFocus = max(heIF * u.pxPerMM, 0.5f);

            if (rInFocus > 0.85f) {
                float invRInFocus = 1.0f / rInFocus;
                float maxInFocusR = max(u.pxPerMM * 0.25f, 10.0f);
                float searchR = clamp(rInFocus * 1.05f, 1.0f, maxInFocusR);
                float4 selfPSF = sampleActiveAtlas(activeAtlas, psfSampler, u.numField, dIF, dIF, 0.0f, h0, h1, th, float2(0.5f, 0.5f));

                float3 accRGB = centerColor * selfPSF.rgb;
                float3 accW   = selfPSF.rgb;
                uint nIF = u.inFocusSampleCount;
                float invNIF = 1.0f / float(nIF);
                float areaScaleIF = (2.5f * kPi * searchR * searchR) * invNIF;
                float2 rotDir = float2(cos(angleJitter), sin(angleJitter));

                for (uint i = 0; i < nIF; ++i) {
                    float2 curDir = rotDir;
                    rotDir = rotateGolden(rotDir);
                    if ((i & 127u) == 127u) rotDir = normalize(rotDir);

                    float uRand = (float(i) + radialJitter) * invNIF;
                    float s = sqrt(uRand);
                    float rFrac = uRand * sqrt(s);
                    float dArea = areaScaleIF * (uRand * s);
                    float2 offsetPx = curDir * (rFrac * searchR);
                    float2 qPx = centerPx + offsetPx;
                    if (qPx.x < 0.0f || qPx.x >= imgF.x || qPx.y < 0.0f || qPx.y >= imgF.y) continue;
                    float2 qUV = qPx * invImg;

                    float2 qCD = float2(cocDepthTex.sample(nearestClamp, qUV).rg);
                    float cocQ = qCD.x;
                    float depthQ = qCD.y;
                    if (abs(cocQ) > 0.08f) continue;
                    if (abs(depthQ - depthP) > 0.12f * max(depthP, 0.05f)) continue;

                    float2 sVec = -offsetPx;
                    float uRad = ( sVec.x * radialUnitP.x + sVec.y * radialUnitP.y) * invRInFocus;
                    float uTan = (-sVec.x * radialUnitP.y + sVec.y * radialUnitP.x) * invRInFocus;
                    if (abs(uRad) > 1.0f || abs(uTan) > 1.0f) continue;

                    float2 puv = float2(uTan * 0.5f + 0.5f, uRad * 0.5f + 0.5f);
                    float4 psfVal = sampleActiveAtlas(activeAtlas, psfSampler, u.numField, dIF, dIF, 0.0f, h0, h1, th, puv);
                    if (psfVal.a < 1e-6f) continue;

                    float3 wRGB = psfVal.rgb * dArea;
                    float3 qCol = max(float3(srcLinearTex.sample(linClamp, qUV).rgb), float3(0.0f));
                    accRGB += qCol * wRGB;
                    accW   += wRGB;
                }
                float3 aberrated = float3(
                    (accW.r > 1e-7f) ? (accRGB.r / accW.r) : centerColor.r,
                    (accW.g > 1e-7f) ? (accRGB.g / accW.g) : centerColor.g,
                    (accW.b > 1e-7f) ? (accRGB.b / accW.b) : centerColor.b
                );
                bgResult = mix(centerColor, aberrated, clamp(u.inFocusAberrationStrength, 0.0f, 1.0f));
            }
        }
    } else if (cocP > 1e-4f) {
        float rPsfSelf = 1.0f;
        float4 selfPSF = sampleActivePSF(
            activeAtlas, defocusAxis, activeHalfExtents, u,
            h0, h1, th, cocP, radialUnitP, float2(0.0f), rPsfSelf
        );
        float bgSearchR = clamp(rPsfSelf * 1.08f, 1.25f, maxR);

        float3 accumRGB = float3(0.0f);
        float3 accumW   = float3(0.0f);
        float selfScale = 1.0f / max(rPsfSelf * rPsfSelf, 1.0f);
        float3 selfColBoost = boostSpecularBokeh(centerColor, cocP, u);
        accumRGB += selfColBoost * selfPSF.rgb * selfScale;
        accumW   += selfPSF.rgb * selfScale;

        float bgRadiusBoost = clamp(bgSearchR / 48.0f, 1.0f, 2.0f);
        uint nSamples = max(u.bgSampleCount, uint(round(float(u.bgSampleCount) * bgRadiusBoost)));
        float invN = 1.0f / float(nSamples);
        float bgWarp = mix(1.25f, 0.72f, smoothstep(0.015f, 0.160f, cocP));
        float bgAreaPrefactor = (2.0f * kPi * bgWarp * bgSearchR * bgSearchR) * invN;

        float pxPerMM055 = u.pxPerMM * 0.55f;
        float maxPhysicalMip = log2(max(cocP * pxPerMM055, 1.0f));
        float cocTol = max(0.055f, cocP * 0.35f);
        float cocTolLo = cocTol * 0.45f;
        float cocTolHi = cocTol * 1.45f;
        float selfSoftTrans = smoothstep(0.030f, 0.160f, cocP) * 0.65f;
        float frontOccDenom = max(cocP * 0.55f, 0.03f);
        float mipMaxCap = u.bgMipMaxLevel + 1.0f;
        const float kLog2_120 = 0.2630344058f; // log2(1.20f)
        float2 rotDir = float2(cos(angleJitter), sin(angleJitter));

        for (uint i = 0; i < nSamples; ++i) {
            float2 curDir = rotDir;
            rotDir = rotateGolden(rotDir);
            if ((i & 127u) == 127u) rotDir = normalize(rotDir);

            float uRand = (float(i) + radialJitter) * invN;
            float rFrac = pow(uRand, bgWarp);
            float dAreaPx2 = bgAreaPrefactor * ((rFrac * rFrac) / uRand);
            float2 offsetPx = curDir * (rFrac * bgSearchR);
            float2 qPx = centerPx + offsetPx;
            if (qPx.x < 0.0f || qPx.x >= imgF.x || qPx.y < 0.0f || qPx.y >= imgF.y) continue;
            float2 qUV = qPx * invImg;

            float2 qCD = float2(cocDepthTex.sample(nearestClamp, qUV).rg);
            float cocQ = qCD.x;
            float depthQ = qCD.y;

            float depthDiff = depthQ - depthP;
            float relAbsDepth = abs(depthDiff) * invDepthP;
            float sameSurface = 1.0f - smoothstep(0.030f, 0.120f, relAbsDepth);

            float occWeight = 0.0f;
            float cocEff = cocQ;

            if (depthDiff >= 0.0f) {
                if (cocQ <= 1e-4f) {
                    if (sameSurface <= 1e-4f) continue;
                    occWeight = sameSurface;
                    cocEff = cocP;
                } else {
                    float cocBehindExcess = max(cocQ - cocP, 0.0f);
                    float behindOcc = 1.0f - smoothstep(cocTolLo, cocTolHi, cocBehindExcess);
                    float matchW = max(behindOcc, sameSurface);
                    occWeight = max(matchW, selfSoftTrans);
                    cocEff = mix(cocP, cocQ, matchW);
                }
            } else {
                if (cocQ <= 1e-4f) {
                    if (sameSurface <= 1e-4f) continue;
                    occWeight = sameSurface;
                    cocEff = mix(cocQ, cocP, sameSurface);
                } else {
                    float frontOcc = smoothstep(0.0f, frontOccDenom, cocQ);
                    occWeight = max(frontOcc, sameSurface);
                }
            }

            if (occWeight < 1e-4f) continue;

            float2 relQ = qPx - imgMid;
            float distQ2 = dot(relQ, relQ);
            float distQ = sqrt(distQ2);
            float fieldNormQ = clamp(distQ * invHalfDiag, 0.0f, 1.0f);
            float2 radialUnitQ = (distQ > 1e-3f) ? (relQ / distQ) : float2(0.0f, 1.0f);
            uint hQ0, hQ1;
            float thQ;
            findAxisBracket(fieldAxis, u.numField, fieldNormQ, hQ0, hQ1, thQ);

            float rPsfQ = 1.0f;
            float4 psfQ = sampleActivePSF(
                activeAtlas, defocusAxis, activeHalfExtents, u,
                hQ0, hQ1, thQ, cocEff, radialUnitQ, -offsetPx, rPsfQ
            );
            if (psfQ.a < 1e-6f) continue;

            float effAreaDenom = max(rPsfQ * rPsfQ, 1.0f);
            if (depthDiff < 0.0f && rPsfQ < rPsfSelf) {
                effAreaDenom = max(effAreaDenom, dAreaPx2 * 2.5f);
            }
            float invArea = dAreaPx2 / effAreaDenom;
            float3 wRGB = psfQ.rgb * (occWeight * invArea);

            float3 qColor;
            float localDesiredMip = min(
                clamp(0.5f * log2(max(dAreaPx2, 1.0f)) + kLog2_120, 0.0f, mipMaxCap),
                maxPhysicalMip
            );
            float qMaxMip = log2(max(cocQ * pxPerMM055, 1.0f));
            float effBgMip = min(localDesiredMip, qMaxMip);
            if (cocQ > 1e-4f && effBgMip > 0.15f) {
                float mipLvl = clamp(effBgMip - 1.0f, 0.0f, u.bgMipMaxLevel);
                float4 mv = float4(bgMipTex.sample(mipClamp, qUV, level(mipLvl)));
                if (mv.a > 0.05f) {
                    float3 mipRGB = max(mv.rgb / mv.a, float3(0.0f));
                    if (effBgMip >= 1.0f) {
                        qColor = mipRGB;
                    } else {
                        float3 fullRGB = boostSpecularBokeh(
                            max(float3(srcLinearTex.sample(linClamp, qUV).rgb), float3(0.0f)),
                            cocQ, u
                        );
                        qColor = mix(fullRGB, mipRGB, effBgMip);
                    }
                } else {
                    qColor = boostSpecularBokeh(
                        max(float3(srcLinearTex.sample(linClamp, qUV).rgb), float3(0.0f)),
                        cocQ, u
                    );
                }
            } else {
                qColor = boostSpecularBokeh(
                    max(float3(srcLinearTex.sample(linClamp, qUV).rgb), float3(0.0f)),
                    cocQ, u
                );
            }
            accumRGB += qColor * wRGB;
            accumW   += wRGB;
        }

        float3 gatheredBG = float3(
            (accumW.r > 1e-7f) ? (accumRGB.r / accumW.r) : centerColor.r,
            (accumW.g > 1e-7f) ? (accumRGB.g / accumW.g) : centerColor.g,
            (accumW.b > 1e-7f) ? (accumRGB.b / accumW.b) : centerColor.b
        );
        float minMix = clamp(u.inFocusAberrationStrength, 0.0f, 1.0f);
        float defocusBlend = mix(minMix, 1.0f, smoothstep(0.0f, 0.140f, cocP));
        bgResult = mix(centerColor, gatheredBG, defocusBlend);
    }

    // ------------------------------------------------------------------------
    // PART B: Foreground Semi-Transparent Over Bokeh Layer
    // ------------------------------------------------------------------------
    float3 finalRGB = bgResult;

    if (tileMinCoC < -1e-4f) {
        float tileFgR = tileInfo.y * u.pxPerMM * 1.06f;
        float selfFgR = (cocP < -1e-4f)
            ? (psfHalfExtentMM(defocusAxis, activeHalfExtents, u, h0, h1, th, cocP) * u.pxPerMM * 1.06f)
            : 0.0f;
        float effectiveTileFgR = tileFgR;
        if (cocP < -1e-4f) {
            float closerRatio = (depthP - tileInfo.w) * invDepthP;
            float hasCloserFG = smoothstep(0.14f, 0.30f, closerRatio);
            effectiveTileFgR = mix(selfFgR * 1.25f, tileFgR, hasCloserFG);
        }
        float fgSearchR = clamp(max(effectiveTileFgR, selfFgR), 1.5f, maxR);

        float fgRadiusBoost = clamp(fgSearchR / 20.0f, 1.0f, 2.0f);
        uint nFg = max(u.fgSampleCount, uint(round(float(u.fgSampleCount) * fgRadiusBoost)));
        float invNFg = 1.0f / float(nFg);
        const float kWarpP = 1.15f;
        float areaPrefactor = (2.0f * kPi * kWarpP * fgSearchR * fgSearchR) * invNFg;
        float mipMaxCap = u.bgMipMaxLevel + 1.0f;
        const float kLog2_175 = 0.8073549221f; // log2(1.75f)
        float thetaFg0 = angleJitter + 1.04719755f;
        float2 rotDir = float2(cos(thetaFg0), sin(thetaFg0));

        float3 fgColorAccum = float3(0.0f);
        float3 fgWeightAccum = float3(0.0f);
        float  fgCoverageAccum = 0.0f;
        float3 nearFgColorAccum = float3(0.0f);
        float3 nearFgWeightAccum = float3(0.0f);
        float  nearFgCoverageAccum = 0.0f;
        float2 fgOffsetAccum = float2(0.0f);
        float  fgOffsetDistSum = 0.0f;
        float  minFgDistPx = 1e6f;
        float  nearFgCoC = 0.0f;
        float  nearFgDepth = depthP;

        if (cocP < -1e-4f) {
            float selfR = 1.0f;
            float4 selfFG = sampleActivePSF(
                activeAtlas, defocusAxis, activeHalfExtents, u,
                h0, h1, th, cocP, radialUnitP, float2(0.0f), selfR
            );
            float tpp = atlasW / (2.0f * max(selfR, 0.5f));
            float w0 = tpp * tpp;
            float3 cBoost = boostSpecularBokeh(centerColor, -cocP, u);
            fgColorAccum += cBoost * selfFG.rgb * w0;
            fgWeightAccum += selfFG.rgb * w0;
            fgCoverageAccum += selfFG.a * w0;
        }

        for (uint i = 0; i < nFg; ++i) {
            float2 curDir = rotDir;
            rotDir = rotateGolden(rotDir);
            if ((i & 127u) == 127u) rotDir = normalize(rotDir);

            float uRand = (float(i) + radialJitter) * invNFg;
            float rFrac = pow(uRand, kWarpP);
            float dAreaPx2 = areaPrefactor * ((rFrac * rFrac) / uRand);

            float2 offsetPx = curDir * (rFrac * fgSearchR);
            float2 qPx = centerPx + offsetPx;
            float2 qUV = clamp(qPx, float2(0.5f), imgF - 0.5f) * invImg;

            float2 qCD = float2(cocDepthTex.sample(nearestClamp, qUV).rg);
            float cocQ = qCD.x;
            float depthQ = qCD.y;
            float relAbsFg = abs(depthQ - depthP) * invDepthP;
            float sameFgSurface = (cocP < -1e-4f) ? (1.0f - smoothstep(0.030f, 0.120f, relAbsFg)) : 0.0f;

            float cocEffFg = cocQ;
            float fgSampleScale = 1.0f;
            if (cocQ >= -1e-4f) {
                if (sameFgSurface <= 1e-4f || cocQ > 1e-4f) continue;
                cocEffFg = cocP;
                fgSampleScale = sameFgSurface;
            } else if (cocP < -1e-4f) {
                float fgRelBehind = (depthQ - depthP) * invDepthP;
                float fgLayerOcc = 1.0f - smoothstep(0.14f, 0.38f, fgRelBehind);
                if (fgLayerOcc <= 1e-4f) continue;
                fgSampleScale *= fgLayerOcc;
            } else {
                float fgT_Q = smoothstep(0.0f, 0.200f, -cocQ);
                fgSampleScale *= fgT_Q;
                if (fgSampleScale <= 1e-4f) continue;

                if (depthQ < depthP * 0.88f) {
                    float dPx = rFrac * fgSearchR;
                    if (dPx < minFgDistPx) {
                        minFgDistPx = dPx;
                        nearFgCoC = -cocQ;
                        nearFgDepth = depthQ;
                    }
                }
            }

            float2 relQ = qPx - imgMid;
            float distQ = length(relQ);
            float fieldNormQ = clamp(distQ * invHalfDiag, 0.0f, 1.0f);
            float2 radialUnitQ = (distQ > 1e-3f) ? (relQ / distQ) : float2(0.0f, 1.0f);
            uint hQ0, hQ1;
            float thQ;
            findAxisBracket(fieldAxis, u.numField, fieldNormQ, hQ0, hQ1, thQ);

            float rPsfQ = 1.0f;
            float4 psfQ = sampleActivePSF(
                activeAtlas, defocusAxis, activeHalfExtents, u,
                hQ0, hQ1, thQ, cocEffFg, radialUnitQ, -offsetPx, rPsfQ
            );
            if (psfQ.a < 1e-6f) continue;

            float texelsPerPx = atlasW / (2.0f * max(rPsfQ, 0.75f));
            float densityScale = min(texelsPerPx * texelsPerPx * dAreaPx2, 0.5f / max(psfQ.a, 1e-4f)) * fgSampleScale;

            float3 wRGB = psfQ.rgb * densityScale;
            float3 qColor;
            float fgDesiredMip = clamp(0.5f * log2(max(dAreaPx2, 1.0f)) + kLog2_175, 0.0f, mipMaxCap);
            float fgMaxMip = log2(max(rPsfQ * 0.55f, 1.0f));
            float effFgMip = min(fgDesiredMip, fgMaxMip);
            if (cocQ < -1e-4f && effFgMip > 0.15f) {
                float mipLvl = clamp(effFgMip - 1.0f, 0.0f, u.bgMipMaxLevel);
                float4 mv = float4(fgMipTex.sample(mipClamp, qUV, level(mipLvl)));
                if (mv.a > 0.05f) {
                    float3 mipRGB = max(mv.rgb / mv.a, float3(0.0f));
                    if (effFgMip >= 1.0f) {
                        qColor = mipRGB;
                    } else {
                        float3 fullRGB = boostSpecularBokeh(
                            max(float3(srcLinearTex.sample(linClamp, qUV).rgb), float3(0.0f)),
                            max(-cocQ, 0.0f), u
                        );
                        qColor = mix(fullRGB, mipRGB, effFgMip);
                    }
                } else {
                    qColor = boostSpecularBokeh(
                        max(float3(srcLinearTex.sample(linClamp, qUV).rgb), float3(0.0f)),
                        max(-cocQ, 0.0f), u
                    );
                }
            } else {
                qColor = boostSpecularBokeh(
                    max(float3(srcLinearTex.sample(linClamp, qUV).rgb), float3(0.0f)),
                    max(-cocQ, 0.0f), u
                );
            }
            float covTerm = psfQ.a * densityScale;
            float closerFgFrac = (cocP < -1e-4f && cocQ < -1e-4f)
                ? (smoothstep(0.16f, 0.36f, (depthP - depthQ) * invDepthP)
                    * smoothstep(0.06f, 0.18f, (-cocQ) - (-cocP)))
                : 0.0f;
            float selfFgFrac = 1.0f - closerFgFrac;
            if (selfFgFrac > 1e-4f) {
                fgColorAccum += qColor * wRGB * selfFgFrac;
                fgWeightAccum += wRGB * selfFgFrac;
                fgCoverageAccum += covTerm * selfFgFrac;
            }
            if (closerFgFrac > 1e-4f) {
                nearFgColorAccum += qColor * wRGB * closerFgFrac;
                nearFgWeightAccum += wRGB * closerFgFrac;
                nearFgCoverageAccum += covTerm * closerFgFrac;
            }
            if (cocP >= -1e-4f && depthQ < depthP * 0.88f) {
                fgOffsetAccum += offsetPx * covTerm;
                fgOffsetDistSum += (rFrac * fgSearchR) * covTerm;
            }
        }

        float fgAlpha = clamp(fgCoverageAccum, 0.0f, 1.0f);
        if ((fgWeightAccum.r + fgWeightAccum.g + fgWeightAccum.b) > 1e-7f) {
            float3 fgNormRGB = float3(
                (fgWeightAccum.r > 1e-7f) ? (fgColorAccum.r / fgWeightAccum.r) : centerColor.r,
                (fgWeightAccum.g > 1e-7f) ? (fgColorAccum.g / fgWeightAccum.g) : centerColor.g,
                (fgWeightAccum.b > 1e-7f) ? (fgColorAccum.b / fgWeightAccum.b) : centerColor.b
            );
            if (cocP < -1e-4f) {
                float minMix = clamp(u.inFocusAberrationStrength, 0.0f, 1.0f);
                float fgT = smoothstep(0.0f, 0.200f, -cocP);
                float fgBlurBlend = mix(minMix, 1.0f, smoothstep(0.0f, 0.140f, -cocP));
                float3 fgSurfaceRGB = mix(centerColor, fgNormRGB, fgBlurBlend);

                float bgReveal = disoccFactor * fgT;
                float3 fgBgBase = mix(fgSurfaceRGB, bgResult, bgReveal);
                finalRGB = mix(fgBgBase, fgSurfaceRGB, fgAlpha);

                float nearAlpha = clamp(nearFgCoverageAccum, 0.0f, 1.0f);
                if (nearAlpha > 1e-4f && (nearFgWeightAccum.r + nearFgWeightAccum.g + nearFgWeightAccum.b) > 1e-7f) {
                    float3 nearRGB = float3(
                        (nearFgWeightAccum.r > 1e-7f) ? (nearFgColorAccum.r / nearFgWeightAccum.r) : finalRGB.r,
                        (nearFgWeightAccum.g > 1e-7f) ? (nearFgColorAccum.g / nearFgWeightAccum.g) : finalRGB.g,
                        (nearFgWeightAccum.b > 1e-7f) ? (nearFgColorAccum.b / nearFgWeightAccum.b) : finalRGB.b
                    );
                    finalRGB = mix(finalRGB, nearRGB, nearAlpha);
                }
            } else if (fgAlpha > 1e-4f) {
                float3 cleanBG = bgResult;
                if (fgAlpha > 0.12f && nearFgCoC > 0.05f && fgOffsetDistSum > 1e-4f) {
                    float dirLen = length(fgOffsetAccum);
                    float dirConf = smoothstep(0.20f, 0.55f, dirLen / fgOffsetDistSum);
                    float rSrcPx = rawSourceBlurMM(nearFgDepth, depthP, u) * u.pxPerMM;
                    float fringeR = clamp(rSrcPx * 1.6f + 2.0f, 2.0f, 10.0f);
                    if (minFgDistPx < fringeR && dirConf > 1e-3f && dirLen > 1e-4f) {
                        float2 awayDir = -(fgOffsetAccum / dirLen);
                        float2 perpDir = float2(-awayDir.y, awayDir.x);
                        float3 cleanSum = float3(0.0f);
                        float  cleanW = 0.0f;
                        const float kSteps[5] = { 1.0f, 1.35f, 1.35f, 1.75f, 1.75f };
                        const float kPerp[5]  = { 0.0f, 0.40f, -0.40f, 0.30f, -0.30f };
                        for (int t = 0; t < 5; ++t) {
                            float2 sPx = centerPx + (awayDir * kSteps[t] + perpDir * kPerp[t]) * fringeR;
                            if (sPx.x < 0.0f || sPx.x >= imgF.x || sPx.y < 0.0f || sPx.y >= imgF.y) continue;
                            float2 sUV = sPx * invImg;
                            float2 sCD = float2(cocDepthTex.sample(nearestClamp, sUV).rg);
                            if (sCD.x < -1e-4f) continue;
                            if (abs(sCD.y - depthP) > 0.18f * max(depthP, 0.05f)) continue;
                            float3 sCol;
                            if (sCD.x > 1e-4f) {
                                float bgBlurPx = sCD.x * u.pxPerMM * 0.65f;
                                float bgMipLvl = clamp(log2(max(bgBlurPx, 1.0f)) - 1.0f, 0.0f, u.bgMipMaxLevel);
                                float4 mv = float4(bgMipTex.sample(mipClamp, sUV, level(bgMipLvl)));
                                sCol = (mv.a > 0.05f)
                                    ? max(mv.rgb / mv.a, float3(0.0f))
                                    : max(float3(srcLinearTex.sample(linClamp, sUV).rgb), float3(0.0f));
                            } else {
                                sCol = max(float3(srcLinearTex.sample(linClamp, sUV).rgb), float3(0.0f));
                            }
                            cleanSum += sCol;
                            cleanW += 1.0f;
                        }
                        if (cleanW > 0.0f) {
                            float3 candBG = cleanSum / cleanW;
                            float3 fgToCand = candBG - fgNormRGB;
                            float  span2 = dot(fgToCand, fgToCand);
                            if (span2 > 1e-3f) {
                                float proj = dot(bgResult - fgNormRGB, fgToCand) / span2;
                                float contamFactor = smoothstep(0.95f, 0.60f, proj) * smoothstep(-0.15f, 0.10f, proj);
                                float fringeBlend = (1.0f - smoothstep(0.0f, fringeR, minFgDistPx))
                                    * smoothstep(0.05f, 0.16f, nearFgCoC)
                                    * dirConf
                                    * contamFactor;
                                cleanBG = mix(bgResult, candBG, fringeBlend);
                            }
                        }
                    }
                }
                finalRGB = mix(cleanBG, fgNormRGB, fgAlpha);
            }
        }
    }

    // ------------------------------------------------------------------------
    // PART C: Natural Vignetting + Glass Spectral Transmission Tint
    // ------------------------------------------------------------------------
    finalRGB = applyLensVignettingAndTint(finalRGB, activeRelFlux, h0, h1, th, u);

    dstLinearTex.write(half4(half3(max(finalRGB, float3(0.0f))), half(1.0h)), gid);
}

// ============================================================================
// Kernel 5A & 5B: Resolution-Independent Veiling Glare (Fixed 256px Long-Edge Map)
// ============================================================================
kernel void downsampleGlareSource(
    texture2d<half, access::sample> bokehTex    [[texture(0)]],
    texture2d<half, access::write>  glareDstTex [[texture(1)]],
    constant BokehUniforms& u                   [[buffer(0)]],
    uint2 gid                                   [[thread_position_in_grid]]
) {
    if (gid.x >= u.glareSize.x || gid.y >= u.glareSize.y) return;
    constexpr sampler linClamp(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 invG = 1.0f / float2(u.glareSize);
    float2 baseUV = float2(gid) * invG;

    // 4x4 stratified box filter across the cell to prevent specular aliasing at 12MP/48MP
    float3 sumC = float3(0.0f);
    for (int sy = 0; sy < 4; ++sy) {
        for (int sx = 0; sx < 4; ++sx) {
            float2 uv = baseUV + (float2(float(sx) + 0.5f, float(sy) + 0.5f) * 0.25f) * invG;
            sumC += max(float3(bokehTex.sample(linClamp, uv).rgb), float3(0.0f));
        }
    }
    float3 c = sumC * (1.0f / 16.0f);
    glareDstTex.write(half4(half3(c), half(1.0h)), gid);
}

kernel void blurGlareSeparable(
    texture2d<half, access::sample> srcTex [[texture(0)]],
    texture2d<half, access::write>  dstTex [[texture(1)]],
    constant BokehUniforms& u              [[buffer(0)]],
    constant uint& isVertical              [[buffer(1)]],
    uint2 gid                              [[thread_position_in_grid]]
) {
    if (gid.x >= u.glareSize.x || gid.y >= u.glareSize.y) return;
    constexpr sampler linClamp(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 invG = 1.0f / float2(u.glareSize);
    float2 uv = (float2(gid) + 0.5f) * invG;
    float2 stepDir = (isVertical == 0) ? float2(invG.x, 0.0f) : float2(0.0f, invG.y);

    // Wide Gaussian on canonical glare map (256px standard / 512px Ultra) -> exact angular halo at any resolution
    float glareScaleRatio = float(max(u.glareSize.x, u.glareSize.y)) / 256.0f;
    int halfTaps = (u.isUltraMode != 0) ? 24 : 12;
    float sigmaTaps = 5.5f * glareScaleRatio;
    float invTwoSigma2 = 0.5f / max(sigmaTaps * sigmaTaps, 1.0f);
    float3 sumC = float3(0.0f);
    float sumW = 0.0f;
    for (int k = -halfTaps; k <= halfTaps; ++k) {
        float fk = float(k);
        float w = exp(-(fk * fk) * invTwoSigma2);
        float3 s = max(float3(srcTex.sample(linClamp, uv + stepDir * (fk * 1.35f)).rgb), float3(0.0f));
        sumC += s * w;
        sumW += w;
    }
    dstTex.write(half4(half3(sumC / max(sumW, 1e-6f)), half(1.0h)), gid);
}

// ============================================================================
// Kernel 6: Radial Distortion LUT Warp + Energy-Conserving Veiling Glare Composite
// ============================================================================
kernel void applyGlareAndDistortion(
    texture2d<half, access::sample> bokehTex      [[texture(0)]],
    texture2d<half, access::sample> glareTex      [[texture(1)]],
    texture2d<half, access::write>  dstLinearTex  [[texture(2)]],
    constant BokehUniforms& u                     [[buffer(0)]],
    constant float* distortionLUT                 [[buffer(1)]],
    uint2 gid                                     [[thread_position_in_grid]]
) {
    if (gid.x >= u.imageSize.x || gid.y >= u.imageSize.y) return;
    constexpr sampler linClamp(coord::normalized, address::clamp_to_edge, filter::linear);

    float2 imgF = float2(u.imageSize);
    float2 invImg = 1.0f / imgF;
    float2 centerPx = float2(gid) + 0.5f;
    float2 uv = centerPx * invImg;

    float2 sampleUV = uv;
    if (u.distortionStrength > 1e-4f && u.distortionLUTCount >= 2) {
        float2 mid = imgF * 0.5f;
        float2 rel = (centerPx - mid) / max(u.distortionEdgeZoom, 1.0f);
        float halfDiag = 0.5f * length(imgF);
        float hNorm = clamp(length(rel) / max(halfDiag, 1.0f), 0.0f, 1.0f);

        float fIdx = hNorm * float(u.distortionLUTCount - 1);
        uint i0 = min(uint(floor(fIdx)), u.distortionLUTCount - 1);
        uint i1 = min(i0 + 1, u.distortionLUTCount - 1);
        float frac = fIdx - float(i0);
        float lutScale = mix(distortionLUT[i0], distortionLUT[i1], frac);
        float effScale = mix(1.0f, lutScale, clamp(u.distortionStrength, 0.0f, 1.0f));
        float2 warpedPx = mid + rel / max(effScale, 0.85f);
        sampleUV = clamp(warpedPx * invImg, float2(0.0f), float2(1.0f));
    }

    float3 col = max(float3(bokehTex.sample(linClamp, sampleUV).rgb), float3(0.0f));

    // Energy-conserving linear scatter mix: (1 - g) * direct + g * scattered_glare
    float glareMix = clamp(u.veilingGlareFactor * u.veilingGlareStrength, 0.0f, 0.25f);
    if (glareMix > 1e-5f) {
        float3 glare = max(float3(glareTex.sample(linClamp, sampleUV).rgb), float3(0.0f));
        col = mix(col, glare, glareMix);
    }

    dstLinearTex.write(half4(half3(max(col, float3(0.0f))), half(1.0h)), gid);
}

// ============================================================================
// ULTRA MODE — Pure-Physics Full-Pipeline Kernels (Stages 2 & 3)
// Simpler, cleaner, and closer to exact thin-lens optical physics when paired
// with DepthPro2-L Tiled 3x3 (~1:1 depth) and ultra sample counts.
// ============================================================================

// Ultra Stage 2 Prepass: 16x16 tile minimum depth + +/-4-tile (+/-64px) separable dilation
// reusing work.tileRaw / work.tileDilatedH / work.tileDilated (0 extra VRAM). Used only to
// gate entry into the wide source-blur ramp probe (`extWide`) without 14px early cutoff.
kernel void buildRawDepthTileMin(
    texture2d<float, access::sample> depthTex   [[texture(0)]],
    texture2d<half, access::write>   tileRawTex [[texture(1)]],
    constant BokehUniforms& u                   [[buffer(0)]],
    uint2 tid                                   [[thread_position_in_grid]]
) {
    if (tid.x >= u.tileGridSize.x || tid.y >= u.tileGridSize.y) return;
    constexpr sampler nearestClamp(coord::normalized, address::clamp_to_edge, filter::nearest);
    float2 invSize = 1.0f / float2(u.imageSize);
    uint2 base = tid * 16u;
    uint2 end = min(base + 16u, u.imageSize);
    float minD = 65000.0f;
    for (uint y = base.y; y < end.y; ++y) {
        for (uint x = base.x; x < end.x; ++x) {
            float d = max(depthTex.sample(nearestClamp, (float2(x, y) + 0.5f) * invSize).r, 0.05f);
            minD = min(minD, d);
        }
    }
    tileRawTex.write(half4(half(min(minD, 65000.0f)), 0.0h, 0.0h, 1.0h), tid);
}

kernel void dilateRawDepthTileMinH(
    texture2d<half, access::read>  tileRawTex      [[texture(0)]],
    texture2d<half, access::write> tileDilatedHTex [[texture(1)]],
    constant BokehUniforms& u                      [[buffer(0)]],
    uint2 tid                                      [[thread_position_in_grid]]
) {
    if (tid.x >= u.tileGridSize.x || tid.y >= u.tileGridSize.y) return;
    int maxX = int(u.tileGridSize.x) - 1;
    float minD = 65000.0f;
    for (int dx = -4; dx <= 4; ++dx) {
        int qx = clamp(int(tid.x) + dx, 0, maxX);
        minD = min(minD, float(tileRawTex.read(uint2(uint(qx), tid.y)).r));
    }
    tileDilatedHTex.write(half4(half(minD), 0.0h, 0.0h, 1.0h), tid);
}

kernel void dilateRawDepthTileMinV(
    texture2d<half, access::read>  tileDilatedHTex [[texture(0)]],
    texture2d<half, access::write> tileDilatedTex  [[texture(1)]],
    constant BokehUniforms& u                      [[buffer(0)]],
    uint2 tid                                      [[thread_position_in_grid]]
) {
    if (tid.x >= u.tileGridSize.x || tid.y >= u.tileGridSize.y) return;
    int maxY = int(u.tileGridSize.y) - 1;
    float minD = 65000.0f;
    for (int dy = -4; dy <= 4; ++dy) {
        int qy = clamp(int(tid.y) + dy, 0, maxY);
        minD = min(minD, float(tileDilatedHTex.read(uint2(tid.x, uint(qy))).r));
    }
    tileDilatedTex.write(half4(half(minD), 0.0h, 0.0h, 1.0h), tid);
}

// Ultra Stage 2: Single-pass crisp 5x5 inverse-depth Joint Bilateral + adaptive
// blurred-FG bilateral relaxation + minimal CoC-space phantom-depth guard.
kernel void computeUltraRefinedDepthAndCoC(
    texture2d<half, access::read>    srcLinearTex       [[texture(0)]],
    texture2d<float, access::sample> depthTex           [[texture(1)]],
    texture2d<half, access::write>   cocDepthTex        [[texture(2)]],
    texture2d<half, access::read>    rawDepthTileMinTex [[texture(3)]],
    constant BokehUniforms& u                           [[buffer(0)]],
    constant float* focusMetersBuf                      [[buffer(1)]],
    uint2 gid                                           [[thread_position_in_grid]],
    uint2 lid                                           [[thread_position_in_threadgroup]],
    uint2 tgId                                          [[threadgroup_position_in_grid]]
) {
    constexpr sampler nearestClamp(coord::normalized, address::clamp_to_edge, filter::nearest);
    float2 invSize = 1.0f / float2(u.imageSize);
    int2 maxCoord = int2(u.imageSize) - int2(1);
    uint2 tgOrigin = tgId * 16u;
    uint lIdx = lid.y * 16u + lid.x;

    threadgroup float4 sDesc[400];
    threadgroup float  sDepth[400];
    for (uint t = lIdx; t < 400u; t += 256u) {
        int tx = int(t % 20u) - 2;
        int ty = int(t / 20u) - 2;
        int2 p = clamp(int2(tgOrigin) + int2(tx, ty), int2(0), maxCoord);
        float3 cp = max(float3(srcLinearTex.read(uint2(p)).rgb), float3(0.0f));
        sDesc[t] = edgeDescriptor(cp);
        sDepth[t] = max(depthTex.sample(nearestClamp, (float2(p) + 0.5f) * invSize).r, 0.05f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gid.x >= u.imageSize.x || gid.y >= u.imageSize.y) return;

    float focusM = max(focusMetersBuf[0], 0.05f);
    uint cRow = (lid.y + 2u) * 20u + (lid.x + 2u);
    float4 d0 = sDesc[cRow];
    float fallbackD = sDepth[cRow];

    if ((u.depthRefineFlags & kDepthRefineOff) != 0u) {
        EffectiveFocusSample efOff = resolveEffectiveFocus(fallbackD, u, focusMetersBuf);
        cocDepthTex.write(half4(half(finalizeRefinedCoCMM(fallbackD, efOff, u)), half(fallbackD), 0.0h, 1.0h), gid);
        return;
    }

    // Adaptive bilateral edge-snapping relaxation for already-blurred foregrounds over sharp backgrounds:
    float dL = sDepth[cRow - 2u];
    float dR = sDepth[cRow + 2u];
    float dU = sDepth[cRow - 40u];
    float dD = sDepth[cRow + 40u];
    float rawMinD = min(fallbackD, min(min(dL, dR), min(dU, dD)));
    float rawMaxD = max(fallbackD, max(max(dL, dR), max(dU, dD)));
    float preRSrcPx = boundarySourceBlurMM(rawMinD, max(rawMaxD, focusM), u) * u.pxPerMM;
    float fgBlurRelax = smoothstep(1.5f, 6.5f, preRSrcPx)
                      * smoothstep(1.10f, 1.25f, rawMaxD / max(rawMinD, 0.05f));

    float baseInvTwoSigmaR2 = 0.5f / max(u.depthEdgeSigma * u.depthEdgeSigma * 6.5f, 1e-4f);
    float invTwoSigmaR2 = baseInvTwoSigmaR2 * mix(1.0f, 0.14f, fgBlurRelax);

    float sumInvD = 0.0f;
    float sumW = 0.0f;
    float minD = 1e6f;
    float maxD = 0.0f;
    half  dArr[25];
    half  dist2Arr[25];
    int   kIdx = 0;
    float fV[25], fW[25];

    for (int dy = -2; dy <= 2; ++dy) {
        uint rowOff = uint(int(lid.y) + 2 + dy) * 20u + uint(int(lid.x) + 2);
        for (int dx = -2; dx <= 2; ++dx) {
            uint sIdx = uint(int(rowOff) + dx);
            float4 diff = sDesc[sIdx] - d0;
            float dist2 = dot(diff, diff);
            float w = exp(-0.26f * float(dx * dx + dy * dy) - dist2 * invTwoSigmaR2);
            float dp = sDepth[sIdx];
            sumInvD += (1.0f / dp) * w;
            sumW += w;
            minD = min(minD, dp);
            maxD = max(maxD, dp);
            dArr[kIdx] = half(min(dp, 65000.0f));
            dist2Arr[kIdx] = half(min(dist2, 65000.0f));
            fV[kIdx] = 1.0f / dp; fW[kIdx] = w;
            kIdx++;
        }
    }

    float invDepth = (sumW > 1e-6f) ? (sumInvD / sumW) : (1.0f / fallbackD);
    if ((u.depthRefineFlags & kDepthRefineMedianFine) != 0u && sumW > 1e-6f) invDepth = weightedMedian25(fV, fW, 25);
    float depthM = 1.0f / max(invDepth, 1e-4f);
    if ((u.depthRefineFlags & kDepthRefineSnap) != 0u) {
        depthM = snapDepthAcrossEdge(srcLinearTex, depthTex, u, int2(gid), maxCoord, d0, depthM);
    }

    // Minimal CoC-space phantom-depth guard: fires across large detached FG/BG (or near-FG/mid-FG) jumps
    // where optical/neural transition ramps (5-25px on close smartphone foregrounds) create floating
    // mid-air depth ramp pixels whose shrunken CoC cuts short the foreground PSF spread.
    float outerMinD = minD;
    float outerMaxD = maxD;
    const int2 kOuter[12] = {
        int2(-4, 0), int2(4, 0), int2(0, -4), int2(0, 4),
        int2(-3, -3), int2(3, -3), int2(-3, 3), int2(3, 3),
        int2(-7, 0), int2(7, 0), int2(0, -7), int2(0, 7)
    };
    float localCoCSpan = rawSignedCoCMM(maxD, focusM, u) - rawSignedCoCMM(minD, focusM, u);
    bool hasSrcBlur = hasSourceBlurBoundary(u);
    float outerTrigger = hasSrcBlur ? 0.05f : 0.12f;
    bool origTriggerOuter = (localCoCSpan > outerTrigger);
    bool wideBlurRamp = (preRSrcPx >= 1.2f) && (rawSignedCoCMM(rawMinD, focusM, u) < -0.055f);
    int rWide = (hasSrcBlur && wideBlurRamp)
        ? clamp(int(round(max(preRSrcPx * 2.2f, u.pxPerMM * 0.24f))), 12, 28)
        : 0;
    int rWideMid = 0;
    bool sandwichedRamp = false;
    const int2 kWideDirs[8] = {
        int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1),
        int2(-1, -1), int2(1, -1), int2(-1, 1), int2(1, 1)
    };
    const float2 kWideUnit[8] = {
        float2(-1.0f, 0.0f), float2(1.0f, 0.0f), float2(0.0f, -1.0f), float2(0.0f, 1.0f),
        float2(-0.7071f, -0.7071f), float2(0.7071f, -0.7071f), float2(-0.7071f, 0.7071f), float2(0.7071f, 0.7071f)
    };
    // Exact original path (unchanged for every pixel that does not enter `sandwichedRamp`).
    float kOuterMinD = minD;
    float kOuterMaxD = maxD;
    bool kOuterSampled = false;
    if (origTriggerOuter) {
        for (int oi = 0; oi < 12; ++oi) {
            int2 op = clamp(int2(gid) + kOuter[oi], int2(0), maxCoord);
            float od = max(depthTex.sample(nearestClamp, (float2(op) + 0.5f) * invSize).r, 0.05f);
            outerMinD = min(outerMinD, od);
            outerMaxD = max(outerMaxD, od);
        }
        kOuterMinD = outerMinD;
        kOuterMaxD = outerMaxD;
        kOuterSampled = true;
        if (rWide > 0) {
            int rWideDiag = int(round(float(rWide) * 0.7071f));
            for (int wi = 0; wi < 8; ++wi) {
                int step = (wi < 4) ? rWide : rWideDiag;
                int2 op = clamp(int2(gid) + kWideDirs[wi] * step, int2(0), maxCoord);
                float od = max(depthTex.sample(nearestClamp, (float2(op) + 0.5f) * invSize).r, 0.05f);
                outerMinD = min(outerMinD, od);
                outerMaxD = max(outerMaxD, od);
            }
        }
    }
    // Extended wide source-blur ramp check (hasSrcBlur only). Uses temporary candidates so pixels
    // failing `sandwichedRamp` keep the exact original `outerMinD/outerMaxD/rWide/wideBlurRamp`.
    if (hasSrcBlur && (origTriggerOuter || localCoCSpan > 0.012f || (minD < focusM * 0.92f && maxD > minD * 1.04f))) {
        if (!kOuterSampled) {
            for (int oi = 0; oi < 12; ++oi) {
                int2 op = clamp(int2(gid) + kOuter[oi], int2(0), maxCoord);
                float od = max(depthTex.sample(nearestClamp, (float2(op) + 0.5f) * invSize).r, 0.05f);
                kOuterMinD = min(kOuterMinD, od);
                kOuterMaxD = max(kOuterMaxD, od);
            }
        }
        float candMinD = min(kOuterMinD, outerMinD);
        float candMaxD = max(kOuterMaxD, outerMaxD);
        float span7 = rawSignedCoCMM(kOuterMaxD, focusM, u) - rawSignedCoCMM(kOuterMinD, focusM, u);
        if (kOuterMinD < focusM * 0.90f && (kOuterMaxD > kOuterMinD * 1.12f || span7 > 0.025f)) {
            for (int wi = 0; wi < 8; ++wi) {
                int step14 = (wi < 4) ? 14 : 10;
                int2 op = clamp(int2(gid) + kWideDirs[wi] * step14, int2(0), maxCoord);
                float od = max(depthTex.sample(nearestClamp, (float2(op) + 0.5f) * invSize).r, 0.05f);
                candMinD = min(candMinD, od);
                candMaxD = max(candMaxD, od);
            }
        }
        float tileMinD = max(float(rawDepthTileMinTex.read(min(gid / 16u, u.tileGridSize - 1u)).r), 0.05f);
        float gateMinD = min(candMinD, tileMinD);
        float wideRSrcPx = boundarySourceBlurMM(gateMinD, max(candMaxD, focusM), u) * u.pxPerMM;
        bool extWide = wideBlurRamp || ((wideRSrcPx >= 1.2f) && (rawSignedCoCMM(gateMinD, focusM, u) < -0.055f));
        if (extWide) {
            int extRWide = clamp(int(round(max(wideRSrcPx * 2.2f, u.pxPerMM * 0.24f))), 14, 64);
            int extRWideMid = (extRWide >= 24) ? max(14, extRWide / 2) : 0;
            float minNearDist = (kOuterMinD < depthM * 0.72f) ? 7.0f : 1e6f;
            float2 nearDirSum = float2(0.0f);
            float2 farDirSum = float2(0.0f);
            int rings[2] = { extRWideMid, extRWide };
            for (int ri = 0; ri < 2; ++ri) {
                int rCur = rings[ri];
                if (rCur <= 0) continue;
                int rCurDiag = int(round(float(rCur) * 0.7071f));
                for (int wi = 0; wi < 8; ++wi) {
                    int step = (wi < 4) ? rCur : rCurDiag;
                    int2 op = clamp(int2(gid) + kWideDirs[wi] * step, int2(0), maxCoord);
                    float od = max(depthTex.sample(nearestClamp, (float2(op) + 0.5f) * invSize).r, 0.05f);
                    candMinD = min(candMinD, od);
                    candMaxD = max(candMaxD, od);
                    if (od < depthM * 0.72f && rawSignedCoCMM(od, focusM, u) < -0.055f) {
                        minNearDist = min(minNearDist, float(step));
                        nearDirSum += kWideUnit[wi];
                    } else if (od > depthM * 1.12f || rawSignedCoCMM(od, focusM, u) >= -0.02f) {
                        farDirSum += kWideUnit[wi];
                    }
                }
            }
            for (int wi = 0; wi < 8; ++wi) {
                int step7 = (wi < 4) ? 7 : 5;
                int2 op = clamp(int2(gid) + kWideDirs[wi] * step7, int2(0), maxCoord);
                float od = max(depthTex.sample(nearestClamp, (float2(op) + 0.5f) * invSize).r, 0.05f);
                if (od < depthM * 0.72f && rawSignedCoCMM(od, focusM, u) < -0.055f) {
                    minNearDist = min(minNearDist, float(step7));
                    nearDirSum += kWideUnit[wi];
                } else if (od > depthM * 1.12f || rawSignedCoCMM(od, focusM, u) >= -0.02f) {
                    farDirSum += kWideUnit[wi];
                }
            }
            float finalRSrcPx = boundarySourceBlurMM(candMinD, max(candMaxD, focusM), u) * u.pxPerMM;
            float nLen = length(nearDirSum);
            float fLen = length(farDirSum);
            bool oppositeSides = (nLen > 0.5f) && (fLen > 0.5f) && (dot(nearDirSum / nLen, farDirSum / fLen) < -0.20f);
            bool withinBlurReach = (minNearDist <= finalRSrcPx * 2.4f + 4.0f);
            bool strictlyBetween = (depthM > candMinD * 1.15f) && (depthM < candMaxD * 0.92f);
            sandwichedRamp = oppositeSides && withinBlurReach && strictlyBetween;
            if (sandwichedRamp) {
                outerMinD = min(outerMinD, candMinD);
                outerMaxD = max(outerMaxD, candMaxD);
                rWide = max(rWide, extRWide);
                rWideMid = extRWideMid;
            }
        }
    }
    float cocNear = rawSignedCoCMM(outerMinD, focusM, u);
    float cocFar  = rawSignedCoCMM(outerMaxD, focusM, u);
    float cocRawP = rawSignedCoCMM(depthM, focusM, u);
    bool hasDetachedJump = (u.focusCombineMode == 0u || u.focusPointCount <= 1u)
        && (cocNear < -0.055f)
        && (((cocFar - cocNear) > 0.20f)
            || ((cocFar - cocNear) > 0.12f && outerMaxD > outerMinD * 1.28f))
        && ((cocFar > -0.02f) || (outerMaxD > outerMinD * 1.28f));
    if (hasDetachedJump) {
        float nearCocCut = hasSrcBlur
            ? mix(cocNear, cocFar, 0.22f)
            : (cocNear * 0.55f);
        float farCocCut  = (hasSrcBlur && sandwichedRamp && cocRawP < -0.02f)
            ? max(mix(cocNear, cocFar, 0.96f), cocFar - 0.015f)
            : mix(cocNear, cocFar, 0.78f);
        float farGapCut  = (hasSrcBlur && sandwichedRamp) ? mix(cocNear, cocFar, 0.985f) : mix(cocNear, cocFar, 0.90f);
        if (cocRawP > nearCocCut && cocRawP < farGapCut) {
            float affScale = mix(0.16f, 0.055f, fgBlurRelax);
            float nearAff = 0.0f, nearInvSum = 0.0f;
            float farAff  = 0.0f, farInvSum  = 0.0f;
            float midSameAff = 0.0f;
            for (int i = 0; i < 25; ++i) {
                float d = float(dArr[i]);
                float c = rawSignedCoCMM(d, focusM, u);
                float invD = 1.0f / d;
                float aff = exp(-float(dist2Arr[i]) * affScale);
                if (c <= nearCocCut) { nearAff += aff; nearInvSum += invD * aff; }
                else if (c >= farCocCut) { farAff += aff; farInvSum += invD * aff; }
                else if (abs(c - cocRawP) <= 0.045f) { midSameAff += aff; }
            }
            float nearAff5x5 = nearAff;
            float farAff5x5  = farAff;
            if (nearAff <= 1e-6f || farAff <= 1e-6f) {
                for (int oi = 0; oi < 12; ++oi) {
                    int2 op = clamp(int2(gid) + kOuter[oi], int2(0), maxCoord);
                    float d = max(depthTex.sample(nearestClamp, (float2(op) + 0.5f) * invSize).r, 0.05f);
                    float c = rawSignedCoCMM(d, focusM, u);
                    float invD = 1.0f / d;
                    float3 cp = max(float3(srcLinearTex.read(uint2(op)).rgb), float3(0.0f));
                    float4 diff = edgeDescriptor(cp) - d0;
                    float aff = exp(-dot(diff, diff) * affScale);
                    if (c <= nearCocCut) { nearAff += aff; nearInvSum += invD * aff; }
                    else if (c >= farCocCut) { farAff += aff; farInvSum += invD * aff; }
                }
            }
            if (rWide > 0 && (nearAff <= 1e-6f || farAff <= 1e-6f)) {
                int rings[2] = { rWideMid, rWide };
                for (int ri = 0; ri < 2; ++ri) {
                    int rCur = rings[ri];
                    if (rCur <= 0) continue;
                    int rCurDiag = int(round(float(rCur) * 0.7071f));
                    for (int wi = 0; wi < 8; ++wi) {
                        int step = (wi < 4) ? rCur : rCurDiag;
                        int2 op = clamp(int2(gid) + kWideDirs[wi] * step, int2(0), maxCoord);
                        float d = max(depthTex.sample(nearestClamp, (float2(op) + 0.5f) * invSize).r, 0.05f);
                        float c = rawSignedCoCMM(d, focusM, u);
                        float invD = 1.0f / d;
                        float3 cp = max(float3(srcLinearTex.read(uint2(op)).rgb), float3(0.0f));
                        float4 diff = edgeDescriptor(cp) - d0;
                        float aff = exp(-dot(diff, diff) * affScale);
                        if (c <= nearCocCut) { nearAff += aff; nearInvSum += invD * aff; }
                        else if (c >= farCocCut) { farAff += aff; farInvSum += invD * aff; }
                    }
                }
            }
            // Do not let a distant near-foreground cable (7..48px away) pull an independent mid-depth
            // thin wire sitting directly beside the sky (`nearAff5x5 == 0`), unless the pixel is on a
            // genuine source-blurred close foreground ramp (`wideBlurRamp` or `sandwichedRamp`), nor pull
            // a 3-layer wire junction whose 5x5 support belongs predominantly to its own mid-depth band.
            bool origAllowPhantomSnap = (nearAff5x5 > 1e-6f) || (farAff5x5 <= 1e-6f && wideBlurRamp);
            bool allowPhantomSnap = origAllowPhantomSnap || (hasSrcBlur && sandwichedRamp);
            bool allowNearSnap = origAllowPhantomSnap && !(nearAff5x5 > 1e-6f && farAff5x5 > 1e-6f && midSameAff > nearAff5x5);
            if (allowPhantomSnap && nearAff > 1e-6f && farAff > 1e-6f) {
                float dNear = nearAff / max(nearInvSum, 1e-6f);
                float dFar  = farAff  / max(farInvSum, 1e-6f);
                // Guard against noisy per-pixel binary coin-flips on low-contrast or source-blurred
                // foreground silhouettes (e.g. beige sofa over beige floor): fall back smoothly to the
                // noise-free DepthPro2 diopter midpoint whenever color separation is ambiguous or blurred.
                float colorProb = nearAff / max(nearAff + farAff, 1e-6f);
                float colorMargin = abs(colorProb - 0.5f) * 2.0f;
                float invNear = 1.0f / max(dNear, 0.05f);
                float invFar  = 1.0f / max(dFar,  0.05f);
                float depthT  = clamp((1.0f / max(depthM, 0.05f) - invFar) / max(invNear - invFar, 1e-4f), 0.0f, 1.0f);
                float effRelax = fgBlurRelax;
                float colorWeight = smoothstep(0.18f, 0.55f, colorMargin) * (1.0f - 0.75f * effRelax);
                float nearScore = mix(depthT, colorProb, colorWeight);
                if (nearScore >= 0.50f) {
                    if (allowNearSnap) { depthM = dNear; }
                } else {
                    depthM = dFar;
                }
            }
        }
    }

    // Far-side no-cross rule: a pixel blended across a detached-foreground edge that lies on the far
    // half of the jump must not land in front of the focus plane when the surface behind it is at or
    // behind focus. Otherwise it is classified as a sharp, opaque near-focus occluder and draws a
    // 1-2 px line through the foreground's blur (the guard above leaves the last part of the gap
    // next to the far side untouched).
    if ((u.focusCombineMode == 0u || u.focusPointCount <= 1u)
        && cocNear < -0.055f && cocFar > -0.02f
        && (((cocFar - cocNear) > 0.20f) || ((cocFar - cocNear) > 0.12f && outerMaxD > outerMinD * 1.28f))
        && rawSignedCoCMM(depthM, focusM, u) > mix(cocNear, cocFar, 0.5f)) {
        depthM = max(depthM, min(outerMaxD, focusM));
    }

    EffectiveFocusSample ef = resolveEffectiveFocus(depthM, u, focusMetersBuf);
    float cocMM = finalizeRefinedCoCMM(depthM, ef, u);
    // Option B1: sub-pixel foreground blur (< 1.0 px) is optically in-focus; classify it on
    // the background side so it goes through clean-background hollowing/LaMa instead of FG bin 0.
    if (hasSourceBlurBoundary(u) && cocMM < 0.0f && (-cocMM * u.pxPerMM) < 1.0f) {
        cocMM = 0.0f;
    }

    cocDepthTex.write(half4(half(cocMM), half(depthM), half(0.0h), half(1.0h)), gid);
}

// Ultra Stage 3 — Pass 2U-Init: Hollow out foreground pixels (`coc < 0`) and smoothly
// attenuate only genuinely source-lens-smeared fringe pixels outside detached foregrounds.
// Stores premultiplied `(rgb * valid, valid)` and diopter-space `(coc * valid, invDepth * valid, valid, 0)`.
kernel void initCleanBackgroundLayer(
    texture2d<half, access::read>  srcLinearTex   [[texture(0)]],
    texture2d<half, access::read>  cocDepthTex    [[texture(1)]],
    texture2d<half, access::read>  tileDilatedTex [[texture(2)]],
    texture2d<half, access::write> cleanBgRGB0    [[texture(3)]],
    texture2d<half, access::write> cleanBgCD0     [[texture(4)]],
    constant BokehUniforms& u                     [[buffer(0)]],
    uint2 gid                                     [[thread_position_in_grid]]
) {
    if (gid.x >= u.imageSize.x || gid.y >= u.imageSize.y) return;

    float2 cd = float2(cocDepthTex.read(gid).rg);
    float cocP = cd.x;
    float depthP = max(cd.y, 0.05f);

    if (cocP < -1e-4f) {
        cleanBgRGB0.write(half4(0.0h), gid);
        cleanBgCD0.write(half4(0.0h), gid);
        return;
    }

    float3 centerColor = max(float3(srcLinearTex.read(gid).rgb), float3(0.0f));
    float valid = 1.0f;
    bool unmixAccepted = false;

    uint2 tileCoord = min(gid / 16u, u.tileGridSize - 1u);
    float4 tileInfo = float4(tileDilatedTex.read(tileCoord));
    if (hasSourceBlurBoundary(u) && tileInfo.x < -0.05f && tileInfo.w < depthP * 0.88f) {
        int2 maxCoord = int2(u.imageSize) - int2(1);
        float maxFringeCap = clamp(u.pxPerMM * 0.38f, 12.0f, 44.0f);
        float estRSrcPx = rawSourceBlurMM(max(tileInfo.w, 0.05f), depthP, u) * u.pxPerMM;
        float probeMaxR = clamp(estRSrcPx * 2.0f + 2.5f, 6.0f, maxFringeCap);

        float minFgDist = 1e6f;
        float nearFgCoC = 0.0f;
        float nearFgDepth = 1e6f;
        int2  nearFgCoord = int2(gid);
        float2 dirSum = float2(0.0f);
        float  dirCount = 0.0f;

        // 40-tap resolution-adaptive probe (8 directions x 5 rings so 1.5..probeMaxR has no blind gap at 12MP/48MP)
        const float2 kDirs8[8] = {
            float2(1.0f, 0.0f), float2(-1.0f, 0.0f), float2(0.0f, 1.0f), float2(0.0f, -1.0f),
            float2(0.7071f, 0.7071f), float2(-0.7071f, 0.7071f), float2(0.7071f, -0.7071f), float2(-0.7071f, -0.7071f)
        };
        float kRadii[5] = {
            1.5f,
            min(3.5f, mix(1.5f, probeMaxR, 0.25f)),
            min(max(6.0f, probeMaxR * 0.30f), probeMaxR * 0.75f),
            min(max(10.0f, probeMaxR * 0.62f), probeMaxR * 0.90f),
            probeMaxR
        };
        float prevFgRad = 0.0f;
        for (int ri = 0; ri < 5; ++ri) {
            float rad = kRadii[ri];
            for (int di = 0; di < 8; ++di) {
                int2 q = clamp(int2(round(float2(gid) + kDirs8[di] * rad)), int2(0), maxCoord);
                float2 qcd = float2(cocDepthTex.read(uint2(q)).rg);
                if (qcd.x < -0.05f && qcd.y < depthP * 0.88f) {
                    float qDepth = max(qcd.y, 0.05f);
                    float qRSrcPx = rawSourceBlurMM(qDepth, depthP, u) * u.pxPerMM;
                    // Condition C: only accept foreground probes whose source blur actually reaches gid.
                    if (rad <= clamp(qRSrcPx * 1.8f + 2.5f, 3.5f, maxFringeCap)) {
                        dirSum += kDirs8[di];
                        dirCount += 1.0f;
                        // Keep true minimum distance to reaching foreground edge separate from shallowest depth.
                        if (rad < minFgDist) {
                            minFgDist = rad;
                            prevFgRad = (ri > 0) ? kRadii[ri - 1] : 0.0f;
                        }
                        if (qDepth < nearFgDepth) {
                            nearFgDepth = qDepth;
                            nearFgCoC = -qcd.x;
                            nearFgCoord = q;
                        }
                    }
                }
            }
        }

        if (dirCount > 0.0f && nearFgDepth < depthP) {
            float rSrcPx = rawSourceBlurMM(nearFgDepth, depthP, u) * u.pxPerMM;
            float fringeR = clamp(rSrcPx * 2.35f + 3.00f, 3.5f, maxFringeCap);
            float dirLen = length(dirSum);
            float dirConf = smoothstep(0.18f, 0.48f, dirLen / dirCount);

            if (minFgDist < fringeR && dirConf > 1e-3f && dirLen > 1e-4f) {
                float2 towardFg = dirSum / dirLen;
                float2 awayDir = -towardFg;
                // 3-step binary refinement along towardFg removes ring quantization so inner-rim
                // feathering produces a smooth, continuous ramp instead of concentric steps.
                float loD = prevFgRad;
                float hiD = minFgDist;
                for (int bi = 0; bi < 3; ++bi) {
                    float midD = 0.5f * (loD + hiD);
                    int2 bq = clamp(int2(round(float2(gid) + towardFg * midD)), int2(0), maxCoord);
                    float2 bcd = float2(cocDepthTex.read(uint2(bq)).rg);
                    if (bcd.x < -0.05f && bcd.y < depthP * 0.88f) {
                        float bRSrcPx = rawSourceBlurMM(max(bcd.y, 0.05f), depthP, u) * u.pxPerMM;
                        if (midD <= clamp(bRSrcPx * 1.8f + 2.5f, 3.5f, maxFringeCap)) {
                            hiD = midD;
                        } else {
                            loD = midD;
                        }
                    } else {
                        loD = midD;
                    }
                }
                float exactFgDist = hiD;

                float3 cleanSum = float3(0.0f);
                float  cleanW = 0.0f;
                const float kMult[3] = { 1.15f, 1.55f, 2.00f };
                for (int t = 0; t < 3; ++t) {
                    int2 s = clamp(int2(round(float2(gid) + awayDir * (fringeR * kMult[t]))), int2(0), maxCoord);
                    float2 scd = float2(cocDepthTex.read(uint2(s)).rg);
                    if (scd.x < -1e-4f) continue;
                    if (abs(scd.y - depthP) > 0.18f * depthP) continue;
                    cleanSum += max(float3(srcLinearTex.read(uint2(s)).rgb), float3(0.0f));
                    cleanW += 1.0f;
                }
                if (cleanW > 0.0f) {
                    float3 candBG = cleanSum / cleanW;
                    // Step slightly inward from nearFgCoord along towardFg to sample cleaner interior FG color
                    float3 fgSum = max(float3(srcLinearTex.read(uint2(nearFgCoord)).rgb), float3(0.0f)) * 0.35f;
                    float  fgW = 0.35f;
                    const float kInMult[2] = { 0.55f, 1.05f };
                    for (int t = 0; t < 2; ++t) {
                        int2 fs = clamp(int2(round(float2(nearFgCoord) + towardFg * max(2.0f, fringeR * kInMult[t]))), int2(0), maxCoord);
                        float2 fcd = float2(cocDepthTex.read(uint2(fs)).rg);
                        if (fcd.x < -0.04f && fcd.y <= nearFgDepth * 1.16f && fcd.y >= nearFgDepth * 0.65f) {
                            fgSum += max(float3(srcLinearTex.read(uint2(fs)).rgb), float3(0.0f));
                            fgW += 1.0f;
                        }
                    }
                    float3 fgCol = fgSum / fgW;

                    // Plan AB-1: In the source-blur skirt (alpha < 0.45), recover background via
                    // (obs - alpha * fgCol) / (1 - alpha) with color-consistency verification
                    // instead of hollowing out high-contrast structures (pillars, cables).
                    bool fallbackHollow = true;
                    if (rSrcPx >= 1.5f && nearFgCoC > 0.04f) {
                        float rDisk = clamp(rSrcPx * 1.15f, 2.0f, maxFringeCap);
                        const float2 kDisk16[16] = {
                            float2( 0.17678f,  0.00000f), float2(-0.22554f,  0.20676f),
                            float2( 0.03457f, -0.39379f), float2( 0.33757f,  0.32372f),
                            float2(-0.52562f, -0.07067f), float2( 0.42278f, -0.40633f),
                            float2(-0.07105f,  0.63354f), float2(-0.42646f, -0.53564f),
                            float2( 0.72858f,  0.02521f), float2(-0.59445f,  0.49006f),
                            float2( 0.12925f, -0.80044f), float2( 0.49101f,  0.69297f),
                            float2(-0.88121f,  0.00000f), float2( 0.75215f, -0.53874f),
                            float2(-0.20079f,  0.93191f), float2(-0.54251f, -0.81948f)
                        };
                        float fgHits = 0.0f;
                        for (int di = 0; di < 16; ++di) {
                            int2 dq = clamp(int2(round(float2(gid) + kDisk16[di] * rDisk)), int2(0), maxCoord);
                            float2 dcd = float2(cocDepthTex.read(uint2(dq)).rg);
                            if (dcd.x < -0.05f && dcd.y < depthP * 0.88f) fgHits += 1.0f;
                        }
                        float alphaDisk = fgHits * (1.0f / 16.0f);
                        float uG = clamp(exactFgDist / max(rSrcPx, 1.0f), 0.0f, 1.0f);
                        float alphaGeom = (acos(uG) - uG * sqrt(max(1.0f - uG * uG, 0.0f))) * (1.0f / kPi);
                        float alpha = clamp(max(alphaDisk, alphaGeom), 0.0f, 1.0f);

                        if (alpha >= 0.45f) {
                            valid = 0.0f;
                            fallbackHollow = false;
                        } else {
                            float3 unmixed = centerColor;
                            bool noUnderflow = true;
                            if (alpha > 0.02f) {
                                float3 rawUnmix = (centerColor - alpha * fgCol) / max(1.0f - alpha, 0.55f);
                                unmixed = max(rawUnmix, float3(0.0f));
                                noUnderflow = min(rawUnmix.r, min(rawUnmix.g, rawUnmix.b)) >= -0.04f;
                            }

                            float sFg  = fgCol.r + fgCol.g + fgCol.b + 0.05f;
                            float2 cFg = float2(fgCol.r - fgCol.g, fgCol.b - 0.5f * (fgCol.r + fgCol.g)) / sFg;
                            float sUnm  = unmixed.r + unmixed.g + unmixed.b + 0.05f;
                            float2 cUnm = float2(unmixed.r - unmixed.g, unmixed.b - 0.5f * (unmixed.r + unmixed.g)) / sUnm;
                            float sBg  = candBG.r + candBG.g + candBG.b + 0.05f;
                            float2 cBg = float2(candBG.r - candBG.g, candBG.b - 0.5f * (candBG.r + candBG.g)) / sBg;

                            float cFgLen = length(cFg);
                            float unmixConf = 0.0f;
                            if (noUnderflow) {
                                if (cFgLen > 0.05f) {
                                    float2 fgAxis = cFg / cFgLen;
                                    float fgAlign = dot(cUnm, fgAxis);
                                    float bgAlign = dot(cBg, fgAxis);
                                    float alignHi = min(max(0.080f, bgAlign + 0.035f), 0.085f);
                                    float alignLo = alignHi - 0.025f;
                                    unmixConf = 1.0f - smoothstep(alignLo, alignHi, fgAlign);
                                } else {
                                    float uLum = dot(unmixed, float3(0.2126f, 0.7152f, 0.0722f));
                                    float bLum = dot(candBG, float3(0.2126f, 0.7152f, 0.0722f));
                                    unmixConf = 1.0f - smoothstep(max(bLum * 1.7f, 0.20f), max(bLum * 2.2f, 0.25f), uLum);
                                }
                                unmixConf *= (1.0f - smoothstep(0.36f, 0.45f, alpha));
                            }

                            if (unmixConf > 0.02f) {
                                centerColor = unmixed;
                                valid = unmixConf;
                                unmixAccepted = (unmixConf >= 0.45f);
                                fallbackHollow = false;
                            } else {
                                valid = 0.0f;
                                fallbackHollow = false;
                            }
                        }
                    }

                    if (fallbackHollow) {
                        float3 fgToCand = candBG - fgCol;
                        float span2 = dot(fgToCand, fgToCand);
                        float lumScale = max(max(dot(fgCol, float3(0.2126f, 0.7152f, 0.0722f)),
                                                 dot(candBG, float3(0.2126f, 0.7152f, 0.0722f))), 0.03f);
                        float relContrast = sqrt(span2) / lumScale;
                        if (relContrast > 0.08f && span2 > 1e-5f) {
                            float proj = dot(centerColor - fgCol, fgToCand) / span2;
                            float projClamped = clamp(proj, 0.0f, 1.0f);
                            float3 predI = mix(fgCol, candBG, projClamped);
                            float perpErr = length(centerColor - predI) / max(sqrt(span2), 0.02f);
                            float lineConf = exp(-perpErr * perpErr * 5.0f);
                            float contrastConf = smoothstep(0.08f, 0.28f, relContrast);
                            float contam = smoothstep(0.96f, 0.72f, proj) * smoothstep(-0.65f, -0.25f, proj);
                            float distMask = 1.0f - smoothstep(fringeR * 0.55f, fringeR * 1.05f, exactFgDist);
                            float cocMask = smoothstep(0.04f, 0.14f, nearFgCoC);
                            float rawHollow = contam * distMask * cocMask * dirConf * lineConf * contrastConf;
                            valid = 1.0f - smoothstep(0.06f, 0.48f, rawHollow);
                        }
                    }
                } else {
                    // Narrow gap where awayDir cannot find clean background at depthP:
                    // treat as a hole instead of passing through contaminated foreground smear.
                    float distMask = 1.0f - smoothstep(fringeR * 0.55f, fringeR * 1.05f, exactFgDist);
                    float cocMask = smoothstep(0.04f, 0.14f, nearFgCoC);
                    float blurGate = smoothstep(1.2f, 3.0f, rSrcPx);
                    float holeHollow = distMask * cocMask * blurGate * dirConf;
                    valid = min(valid, 1.0f - smoothstep(0.06f, 0.48f, holeHollow));
                }
                // Physical inner-rim feather for close source-blurred foregrounds (skipped when AB-1
                // unmixing cleanly recovered the background pixel).
                if (!unmixAccepted) {
                    float innerRimR = clamp(rSrcPx * 0.45f + 1.5f, 1.5f, min(10.0f, maxFringeCap * 0.35f));
                    float innerBlurGate = smoothstep(1.5f, 3.5f, rSrcPx) * smoothstep(0.06f, 0.14f, nearFgCoC) * dirConf;
                    if (exactFgDist < innerRimR && innerBlurGate > 1e-3f) {
                        float innerHollow = (1.0f - smoothstep(innerRimR * 0.35f, innerRimR, exactFgDist)) * innerBlurGate;
                        valid = min(valid, 1.0f - innerHollow);
                    }
                }
            }
        }
    }

    float invD = 1.0f / depthP;
    cleanBgRGB0.write(half4(half3(centerColor * valid), half(valid)), gid);
    cleanBgCD0.write(half4(half(cocP * valid), half(invD * valid), half(valid), half(unmixAccepted ? 1.0h : 0.0h)), gid);
}

// Ultra Stage 3 — Pass 2U-Feather: Smoothly ramps `valid` (0 -> 1) over an outer band proportional
// to `rSrcPx` outside hollowed source-blurred foreground fringes so `compositeInpaintFill` never
// leaves a 1-px chromatic contour line in `cleanBg` (and thin isolated `valid=1` islands inside
// the blur skirt are absorbed). Strictly gated to close source-blurred foregrounds (`rSrcPx > 2 px`)
// so in-focus object edges (e.g. shelf, wall art) are never eroded.
kernel void featherCleanBgValidity(
    texture2d<half, access::read>       cleanBgRGB0    [[texture(0)]],
    texture2d<half, access::read>       cocDepthTex    [[texture(1)]],
    texture2d<half, access::read>       tileDilatedTex [[texture(2)]],
    texture2d<half, access::read_write> cleanBgCD0     [[texture(3)]],
    constant BokehUniforms& u                          [[buffer(0)]],
    uint2 gid                                          [[thread_position_in_grid]]
) {
    if (gid.x >= u.imageSize.x || gid.y >= u.imageSize.y) return;
    float4 cdSelf = float4(cleanBgCD0.read(gid));
    bool wasUnmixed = (cdSelf.a > 0.5f);
    if (wasUnmixed) {
        cleanBgCD0.write(half4(half3(cdSelf.rgb), half(0.0h)), gid);
    }
    if (!hasSourceBlurBoundary(u)) return;

    float oldValid = clamp(float(cleanBgRGB0.read(gid).a), 0.0f, 1.0f);
    if (oldValid <= 0.01f) return;

    float2 cd = float2(cocDepthTex.read(gid).rg);
    float cocP = cd.x;
    if (cocP < -1e-4f) return;
    float depthP = max(cd.y, 0.05f);

    uint2 tileCoord = min(gid / 16u, u.tileGridSize - 1u);
    float4 tileInfo = float4(tileDilatedTex.read(tileCoord));
    if (tileInfo.x >= -0.05f || tileInfo.w >= depthP * 0.88f) return;

    float estRSrcPx = rawSourceBlurMM(max(tileInfo.w, 0.05f), depthP, u) * u.pxPerMM;
    float blurGate = smoothstep(2.0f, 5.0f, estRSrcPx);
    if (blurGate <= 1e-3f) return;

    float rampR = wasUnmixed
        ? (clamp(estRSrcPx * 0.20f, 2.0f, 4.0f) * blurGate)
        : (clamp(estRSrcPx * 0.90f, 3.0f, 20.0f) * blurGate);
    int2 maxCoord = int2(u.imageSize) - int2(1);

    const float2 kDirs8[8] = {
        float2(1.0f, 0.0f), float2(-1.0f, 0.0f), float2(0.0f, 1.0f), float2(0.0f, -1.0f),
        float2(0.7071f, 0.7071f), float2(-0.7071f, 0.7071f), float2(0.7071f, -0.7071f), float2(-0.7071f, -0.7071f)
    };
    float kRadii[4] = {
        min(1.5f, rampR * 0.25f),
        rampR * 0.35f,
        rampR * 0.68f,
        rampR
    };

    float minHoleDist = 1e6f;
    float prevRad = 0.0f;
    float2 dirSum = float2(0.0f);
    float2 bestDir = float2(0.0f);
    for (int ri = 0; ri < 4; ++ri) {
        float rad = kRadii[ri];
        for (int di = 0; di < 8; ++di) {
            int2 q = clamp(int2(round(float2(gid) + kDirs8[di] * rad)), int2(0), maxCoord);
            float qValid = float(cleanBgRGB0.read(uint2(q)).a);
            if (qValid < 0.5f) {
                float2 qcd = float2(cocDepthTex.read(uint2(q)).rg);
                bool isBlurredFg = (qcd.x < -0.05f && qcd.y < depthP * 0.88f &&
                                    rawSourceBlurMM(max(qcd.y, 0.05f), depthP, u) * u.pxPerMM >= 2.0f);
                bool isSameDepthFringe = (qcd.x >= -1e-4f && abs(qcd.y - depthP) <= 0.25f * depthP);
                if (isBlurredFg || isSameDepthFringe) {
                    dirSum += kDirs8[di];
                    if (rad < minHoleDist) {
                        minHoleDist = rad;
                        prevRad = (ri > 0) ? kRadii[ri - 1] : 0.0f;
                        bestDir = kDirs8[di];
                    }
                }
            }
        }
    }

    if (minHoleDist >= rampR) return;

    float dirLen = length(dirSum);
    float2 towardHole = (dirLen > 0.25f) ? (dirSum / dirLen) : bestDir;
    float loD = prevRad;
    float hiD = minHoleDist;
    for (int bi = 0; bi < 3; ++bi) {
        float midD = 0.5f * (loD + hiD);
        int2 bq = clamp(int2(round(float2(gid) + towardHole * midD)), int2(0), maxCoord);
        float bValid = float(cleanBgRGB0.read(uint2(bq)).a);
        if (bValid < 0.5f) {
            float2 bcd = float2(cocDepthTex.read(uint2(bq)).rg);
            bool isBlurredFg = (bcd.x < -0.05f && bcd.y < depthP * 0.88f &&
                                rawSourceBlurMM(max(bcd.y, 0.05f), depthP, u) * u.pxPerMM >= 2.0f);
            bool isSameDepthFringe = (bcd.x >= -1e-4f && abs(bcd.y - depthP) <= 0.25f * depthP);
            if (isBlurredFg || isSameDepthFringe) {
                hiD = midD;
            } else {
                loD = midD;
            }
        } else {
            loD = midD;
        }
    }

    // Protect high-contrast background structures (pillars, cables) from feather erosion.
    float4 cSelf = float4(cleanBgRGB0.read(gid));
    float3 rgbSelf = (cSelf.a > 1e-4f) ? max(cSelf.rgb / cSelf.a, float3(0.0f)) : float3(0.0f);
    float lumSelf = dot(rgbSelf, float3(0.2126f, 0.7152f, 0.0722f));
    float minLum = lumSelf;
    float maxLum = lumSelf;
    for (int dy = -2; dy <= 2; dy += 2) {
        for (int dx = -2; dx <= 2; dx += 2) {
            if (dx == 0 && dy == 0) continue;
            int2 nq = clamp(int2(gid) + int2(dx, dy), int2(0), maxCoord);
            float4 nc = float4(cleanBgRGB0.read(uint2(nq)));
            if (nc.a > 0.5f) {
                float nLum = dot(max(nc.rgb / nc.a, float3(0.0f)), float3(0.2126f, 0.7152f, 0.0722f));
                minLum = min(minLum, nLum);
                maxLum = max(maxLum, nLum);
            }
        }
    }
    float relRange = (maxLum - minLum) / max(lumSelf, 0.08f);
    float structProtect = smoothstep(0.25f, 0.55f, relRange);

    float isoFactor = 1.0f;
    if (wasUnmixed) {
        float vSum = 0.0f;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                int2 nq = clamp(int2(gid) + int2(dx, dy), int2(0), maxCoord);
                vSum += clamp(float(cleanBgRGB0.read(uint2(nq)).a), 0.0f, 1.0f);
            }
        }
        isoFactor = smoothstep(0.30f, 0.72f, vSum * (1.0f / 9.0f));
    }
    float rampValid = mix(smoothstep(0.0f, rampR, hiD), 1.0f, structProtect);
    float newValid = min(oldValid, rampValid) * isoFactor;
    if (newValid < oldValid - 1e-4f) {
        float invD = 1.0f / depthP;
        cleanBgCD0.write(half4(half(cocP * newValid), half(invD * newValid), half(newValid), half(0.0h)), gid);
    }
}

kernel void syncFeatheredCleanBgRGB(
    texture2d<half, access::read>       srcLinearTex [[texture(0)]],
    texture2d<half, access::read>       cleanBgCD0   [[texture(1)]],
    texture2d<half, access::read_write> cleanBgRGB0  [[texture(2)]],
    constant BokehUniforms& u                        [[buffer(0)]],
    uint2 gid                                        [[thread_position_in_grid]]
) {
    if (gid.x >= u.imageSize.x || gid.y >= u.imageSize.y) return;
    float newValid = clamp(float(cleanBgCD0.read(gid).b), 0.0f, 1.0f);
    float4 cur = float4(cleanBgRGB0.read(gid));
    float oldValid = clamp(cur.a, 0.0f, 1.0f);
    if (abs(newValid - oldValid) <= 1e-4f) return;
    float3 baseRGB = (oldValid > 1e-4f)
        ? max(cur.rgb / oldValid, float3(0.0f))
        : max(float3(srcLinearTex.read(gid).rgb), float3(0.0f));
    cleanBgRGB0.write(half4(half3(baseRGB * newValid), half(newValid)), gid);
}

// Ultra Stage 3 — Pass 2U-Pull: 4x4 B-spline [1,3,3,1] premultiplied downsample
kernel void pullCleanBackgroundLevel(
    texture2d<half, access::read>  fineRGB   [[texture(0)]],
    texture2d<half, access::read>  fineCD    [[texture(1)]],
    texture2d<half, access::write> coarseRGB [[texture(2)]],
    texture2d<half, access::write> coarseCD  [[texture(3)]],
    uint2 gid                                [[thread_position_in_grid]]
) {
    uint dstW = coarseRGB.get_width();
    uint dstH = coarseRGB.get_height();
    if (gid.x >= dstW || gid.y >= dstH) return;

    int2 maxF = int2(fineRGB.get_width() - 1, fineRGB.get_height() - 1);
    int2 base = int2(gid) * 2 - int2(1);
    const float kW[4] = { 1.0f, 3.0f, 3.0f, 1.0f };

    float3 sumRGB = float3(0.0f);
    float3 sumCD  = float3(0.0f); // .x = r, .y = g, .z = a (carries cocSimMM for FG layers, 0 for BG)
    float  sumA   = 0.0f;
    float  sumK   = 0.0f;

    for (int dy = 0; dy < 4; ++dy) {
        float wy = kW[dy];
        int fy = clamp(base.y + dy, 0, maxF.y);
        for (int dx = 0; dx < 4; ++dx) {
            float k = wy * kW[dx];
            int fx = clamp(base.x + dx, 0, maxF.x);
            float4 r = float4(fineRGB.read(uint2(uint(fx), uint(fy))));
            float4 c = float4(fineCD.read(uint2(uint(fx), uint(fy))));
            // Suppress HDR specular point-light outliers (lum > 1.15) during hole-fill pull so a
            // bright light touching a foreground silhouette never smears a fake glowing floodlight
            // across the entire occluded hole behind the foreground (original unoccluded pixels stay
            // 100% exact on push!). Normal SDR diffuse surfaces (lum <= 1.15) have hdrW == 1.0.
            float unpremulLum = (r.a > 1e-4f)
                ? dot(max(r.rgb, float3(0.0f)) / r.a, float3(0.2126f, 0.7152f, 0.0722f))
                : 0.0f;
            float hdrW = 1.0f / (1.0f + 8.0f * max(unpremulLum - 1.15f, 0.0f));
            float kw = k * hdrW;
            sumRGB += r.rgb * kw;
            sumCD  += float3(c.r, c.g, c.a) * kw;
            sumA   += r.a * kw;
            sumK   += kw;
        }
    }

    if (sumA > 1e-6f) {
        float outA = clamp(sumA / max(sumK, 1.0f), 0.0f, 1.0f);
        float scale = outA / sumA;
        coarseRGB.write(half4(half3(sumRGB * scale), half(outA)), gid);
        coarseCD.write(half4(half(sumCD.x * scale), half(sumCD.y * scale), half(outA), half(sumCD.z * scale)), gid);
    } else {
        coarseRGB.write(half4(0.0h), gid);
        coarseCD.write(half4(0.0h), gid);
    }
}

struct PullRegionParams {
    uint2 coarseOrigin;
    uint2 coarseSize;
    uint2 fineOrigin;
    uint2 fullFineSize;
};

// Windowed variant of `pullCleanBackgroundLevel`: reads `fineRGB`/`fineCD` at local coordinates
// shifted by `rp.fineOrigin` (for a tile-sized level-0 scratch) and writes `coarseRGB`/`coarseCD`
// at `[rp.coarseOrigin, rp.coarseOrigin + rp.coarseSize)` with full-image boundary clamping.
kernel void pullCleanBackgroundLevelRegion(
    texture2d<half, access::read>  fineRGB   [[texture(0)]],
    texture2d<half, access::read>  fineCD    [[texture(1)]],
    texture2d<half, access::write> coarseRGB [[texture(2)]],
    texture2d<half, access::write> coarseCD  [[texture(3)]],
    constant PullRegionParams&     rp        [[buffer(0)]],
    uint2 tid                                [[thread_position_in_grid]]
) {
    if (tid.x >= rp.coarseSize.x || tid.y >= rp.coarseSize.y) return;
    uint2 gid = tid + rp.coarseOrigin;
    uint dstW = coarseRGB.get_width();
    uint dstH = coarseRGB.get_height();
    if (gid.x >= dstW || gid.y >= dstH) return;

    int2 maxF = int2(rp.fullFineSize) - int2(1);
    int2 fOff = int2(rp.fineOrigin);
    int2 maxLocal = int2(fineRGB.get_width() - 1, fineRGB.get_height() - 1);
    int2 base = int2(gid) * 2 - int2(1);
    const float kW[4] = { 1.0f, 3.0f, 3.0f, 1.0f };

    float3 sumRGB = float3(0.0f);
    float3 sumCD  = float3(0.0f);
    float  sumA   = 0.0f;
    float  sumK   = 0.0f;

    for (int dy = 0; dy < 4; ++dy) {
        float wy = kW[dy];
        int fy = clamp(clamp(base.y + dy, 0, maxF.y) - fOff.y, 0, maxLocal.y);
        for (int dx = 0; dx < 4; ++dx) {
            float k = wy * kW[dx];
            int fx = clamp(clamp(base.x + dx, 0, maxF.x) - fOff.x, 0, maxLocal.x);
            float4 r = float4(fineRGB.read(uint2(uint(fx), uint(fy))));
            float4 c = float4(fineCD.read(uint2(uint(fx), uint(fy))));
            float unpremulLum = (r.a > 1e-4f)
                ? dot(max(r.rgb, float3(0.0f)) / r.a, float3(0.2126f, 0.7152f, 0.0722f))
                : 0.0f;
            float hdrW = 1.0f / (1.0f + 8.0f * max(unpremulLum - 1.15f, 0.0f));
            float kw = k * hdrW;
            sumRGB += r.rgb * kw;
            sumCD  += float3(c.r, c.g, c.a) * kw;
            sumA   += r.a * kw;
            sumK   += kw;
        }
    }

    if (sumA > 1e-6f) {
        float outA = clamp(sumA / max(sumK, 1.0f), 0.0f, 1.0f);
        float scale = outA / sumA;
        coarseRGB.write(half4(half3(sumRGB * scale), half(outA)), gid);
        coarseCD.write(half4(half(sumCD.x * scale), half(sumCD.y * scale), half(outA), half(sumCD.z * scale)), gid);
    } else {
        coarseRGB.write(half4(0.0h), gid);
        coarseCD.write(half4(0.0h), gid);
    }
}

// Ultra Stage 3 — Pass 2U-Top: Normalize top pyramid level (<= 8x8, single threadgroup)
// and fill any remaining empty texels from nearest valid top-level texels.
kernel void fillTopCleanBackgroundLevel(
    texture2d<half, access::read_write> topRGB [[texture(0)]],
    texture2d<half, access::read_write> topCD  [[texture(1)]],
    uint2 gid                                  [[thread_position_in_grid]]
) {
    uint w = topRGB.get_width();
    uint h = topRGB.get_height();
    bool inBounds = (gid.x < w && gid.y < h);

    threadgroup float4 sRGB[64];
    threadgroup float4 sCD[64];
    uint idx = gid.y * w + gid.x;
    if (inBounds && idx < 64u) {
        sRGB[idx] = float4(topRGB.read(gid));
        sCD[idx]  = float4(topCD.read(gid));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!inBounds || idx >= 64u) return;

    float4 myR = sRGB[idx];
    float4 myC = sCD[idx];
    float3 outRGB = float3(0.0f);
    float2 outCD  = float2(0.0f, 0.5f);

    if (myR.a > 1e-5f) {
        outRGB = myR.rgb / myR.a;
        outCD  = myC.rg  / myR.a;
    } else {
        float3 accRGB = float3(0.0f);
        float2 accCD  = float2(0.0f);
        float  accW   = 0.0f;
        uint total = min(w * h, 64u);
        for (uint i = 0; i < total; ++i) {
            float a = sRGB[i].a;
            if (a <= 1e-5f) continue;
            float2 p = float2(float(i % w), float(i / w));
            float2 d = p - float2(gid);
            float wDist = exp(-dot(d, d) * 0.25f);
            accRGB += sRGB[i].rgb * wDist;
            accCD  += sCD[i].rg   * wDist;
            accW   += a * wDist;
        }
        if (accW > 1e-6f) {
            outRGB = accRGB / accW;
            outCD  = accCD  / accW;
        }
    }

    topRGB.write(half4(half3(max(outRGB, float3(0.0f))), half(1.0h)), gid);
    topCD.write(half4(half(max(outCD.x, 0.0f)), half(max(outCD.y, 0.01f)), half(1.0h), half(0.0h)), gid);
}

// Ultra Stage 3 — Pass 2U-Push: Hardware bilinear upsample fills `(1 - fineA)` holes
// while leaving `fineA == 1.0` background pixels 100% bit-exact untouched!
// Preserves original pixel validity `a` in `fineCD.a` for downstream directional inpainting.
kernel void pushCleanBackgroundLevel(
    texture2d<half, access::sample>     coarseRGB [[texture(0)]],
    texture2d<half, access::sample>     coarseCD  [[texture(1)]],
    texture2d<half, access::read_write> fineRGB   [[texture(2)]],
    texture2d<half, access::read_write> fineCD    [[texture(3)]],
    uint2 gid                                     [[thread_position_in_grid]]
) {
    uint w = fineRGB.get_width();
    uint h = fineRGB.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float4 fR = float4(fineRGB.read(gid));
    float4 fC = float4(fineCD.read(gid));
    float a = clamp(fR.a, 0.0f, 1.0f);

    if (a >= 0.9999f) {
        fineRGB.write(half4(half3(max(fR.rgb, float3(0.0f))), half(1.0h)), gid);
        fineCD.write(half4(half(max(fC.r, 0.0f)), half(max(fC.g, 0.01f)), half(1.0h), half(1.0h)), gid);
        return;
    }

    constexpr sampler linClamp(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float3 cRGB = max(float3(coarseRGB.sample(linClamp, uv).rgb), float3(0.0f));
    float2 cCD  = float2(coarseCD.sample(linClamp, uv).rg);

    float3 outRGB = max(fR.rgb + (1.0f - a) * cRGB, float3(0.0f));
    float2 outCD  = fC.rg + (1.0f - a) * cCD;
    fineRGB.write(half4(half3(outRGB), half(1.0h)), gid);
    fineCD.write(half4(half(max(outCD.x, 0.0f)), half(max(outCD.y, 0.01f)), half(1.0h), half(a)), gid);
}

// ============================================================================
// ULTRA STAGE 3 — STRUCTURE-AWARE DIRECTIONAL BACKGROUND INPAINTING
// ============================================================================
// Reinforces isotropic Pull-Push behind detached foregrounds by propagating the
// sign-invariant Di Zenzo color structure tensor J = (Jxx, Jyy, Jxy) from clean
// background regions into occluded holes via multi-scale Pull-Push, then performing
// bidirectional isophote ray-continuation along the dominant background edge tangent.
// Preserves sharp straight architectural lines (walls, window frames, horizons) behind
// translucent blurred foregrounds while leaving skies, foliage, and valid pixels untouched.

inline float3 perceptualLogRGB(float3 rgb) {
    return log2(1.0f + max(rgb, float3(0.0f)) * 8.0f) * 0.315f;
}

// Pass 2U-DirA: Compute Di Zenzo color structure tensor (Jxx, Jyy, Jxy, hasTensor)
// strictly on clean interior background pixels whose 3x3 neighborhood is 100% valid
// (so the foreground silhouette itself never injects false edge tangents).
kernel void initBgStructureTensor(
    texture2d<half, access::read>  cleanBgRGB0 [[texture(0)]],
    texture2d<half, access::read>  cleanBgCD0  [[texture(1)]],
    texture2d<half, access::write> tensorTex0  [[texture(2)]],
    uint2 gid                                  [[thread_position_in_grid]]
) {
    uint w = cleanBgRGB0.get_width();
    uint h = cleanBgRGB0.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float vCenter = float(cleanBgCD0.read(gid).a);
    if (vCenter < 0.98f || gid.x == 0u || gid.y == 0u || gid.x + 1u >= w || gid.y + 1u >= h) {
        tensorTex0.write(half4(0.0h), gid);
        return;
    }

    int2 p = int2(gid);
    uint2 coords[9];
    int idx = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            uint2 q = uint2(p + int2(dx, dy));
            if (float(cleanBgCD0.read(q).a) < 0.98f) {
                tensorTex0.write(half4(0.0h), gid);
                return;
            }
            coords[idx++] = q;
        }
    }
    float3 c[9];
    for (int i = 0; i < 9; ++i) {
        c[i] = perceptualLogRGB(float3(cleanBgRGB0.read(coords[i]).rgb));
    }

    // Scharr 3x3 rotational-isotropy derivative kernel ([3, 10, 3] / 32)
    float3 gx = (3.0f * (c[2] - c[0]) + 10.0f * (c[5] - c[3]) + 3.0f * (c[8] - c[6])) * (1.0f / 32.0f);
    float3 gy = (3.0f * (c[6] - c[0]) + 10.0f * (c[7] - c[1]) + 3.0f * (c[8] - c[2])) * (1.0f / 32.0f);

    // Soft-cap extreme HDR point-light gradients so a single hot pixel cannot hijack a 32px tile
    float gMag2 = dot(gx, gx) + dot(gy, gy);
    if (gMag2 > 1.44f) {
        float sc = 1.2f / sqrt(gMag2);
        gx *= sc;
        gy *= sc;
    }

    const float3 kChanW = float3(0.30f, 0.50f, 0.20f);
    float Jxx = dot(gx * gx, kChanW);
    float Jyy = dot(gy * gy, kChanW);
    float Jxy = dot(gx * gy, kChanW);
    // Boost storage scale x8 in half-precision so subtle shadow edges keep full fp16 dynamic range
    tensorTex0.write(half4(half(Jxx * 8.0f), half(Jyy * 8.0f), half(Jxy * 8.0f), half(1.0h)), gid);
}

// Pass 2U-DirPull: 4x4 B-spline [1,3,3,1] premultiplied downsample of structure tensor
kernel void pullBgTensorLevel(
    texture2d<half, access::read>  fineT   [[texture(0)]],
    texture2d<half, access::write> coarseT [[texture(1)]],
    uint2 gid                              [[thread_position_in_grid]]
) {
    uint dstW = coarseT.get_width();
    uint dstH = coarseT.get_height();
    if (gid.x >= dstW || gid.y >= dstH) return;

    int2 maxF = int2(fineT.get_width() - 1, fineT.get_height() - 1);
    int2 base = int2(gid) * 2 - int2(1);
    const float kW[4] = { 1.0f, 3.0f, 3.0f, 1.0f };

    float3 sumJ = float3(0.0f);
    float  sumA = 0.0f;
    float  sumK = 0.0f;

    for (int dy = 0; dy < 4; ++dy) {
        float wy = kW[dy];
        int fy = clamp(base.y + dy, 0, maxF.y);
        for (int dx = 0; dx < 4; ++dx) {
            float k = wy * kW[dx];
            int fx = clamp(base.x + dx, 0, maxF.x);
            float4 t = float4(fineT.read(uint2(uint(fx), uint(fy))));
            sumJ += t.rgb * k;
            sumA += t.a * k;
            sumK += k;
        }
    }

    if (sumA > 1e-6f) {
        float outA = clamp(sumA / max(sumK, 1.0f), 0.0f, 1.0f);
        float scale = outA / sumA;
        coarseT.write(half4(half3(sumJ * scale), half(outA)), gid);
    } else {
        coarseT.write(half4(0.0h), gid);
    }
}

// Pass 2U-DirTop: Normalize coarsest tensor level (<= 8x8)
kernel void fillTopBgTensorLevel(
    texture2d<half, access::read_write> topT [[texture(0)]],
    uint2 gid                                [[thread_position_in_grid]]
) {
    uint w = topT.get_width();
    uint h = topT.get_height();
    bool inBounds = (gid.x < w && gid.y < h);

    threadgroup float4 sT[64];
    uint idx = gid.y * w + gid.x;
    if (inBounds && idx < 64u) {
        sT[idx] = float4(topT.read(gid));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!inBounds || idx >= 64u) return;

    float4 myT = sT[idx];
    float3 outJ = float3(0.0f);
    if (myT.a > 1e-5f) {
        outJ = myT.rgb / myT.a;
    } else {
        float3 accJ = float3(0.0f);
        float  accW = 0.0f;
        uint total = min(w * h, 64u);
        for (uint i = 0; i < total; ++i) {
            float a = sT[i].a;
            if (a <= 1e-5f) continue;
            float2 p = float2(float(i % w), float(i / w));
            float2 d = p - float2(gid);
            float wd = exp(-dot(d, d) * 0.25f);
            accJ += sT[i].rgb * wd;
            accW += a * wd;
        }
        if (accW > 1e-6f) outJ = accJ / accW;
    }
    topT.write(half4(half3(outJ), half(1.0h)), gid);
}

// Pass 2U-DirPush: Propagate coarse multi-scale structure tensor into occluded holes
kernel void pushBgTensorLevel(
    texture2d<half, access::sample>     coarseT [[texture(0)]],
    texture2d<half, access::read_write> fineT   [[texture(1)]],
    uint2 gid                                   [[thread_position_in_grid]]
) {
    uint w = fineT.get_width();
    uint h = fineT.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float4 fT = float4(fineT.read(gid));
    float a = clamp(fT.a, 0.0f, 1.0f);
    if (a >= 0.9999f) {
        fineT.write(half4(half3(fT.rgb), half(1.0h)), gid);
        return;
    }

    constexpr sampler linClamp(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
    float3 cJ = float3(coarseT.sample(linClamp, uv).rgb);
    fineT.write(half4(half3(fT.rgb + (1.0f - a) * cJ), half(1.0h)), gid);
}

inline bool marchIsophoteRay(
    texture2d<half, access::sample> isoBgRGB,
    texture2d<half, access::sample> isoBgCD,
    float2 startPx,
    float2 dir,
    float maxRayDist,
    float2 imgF,
    float2 invImg,
    thread float3& outRGB,
    thread float2& outCD,
    thread float&  outDist
) {
    constexpr sampler nearestClamp(coord::normalized, address::clamp_to_edge, filter::nearest);
    constexpr sampler linClamp(coord::normalized, address::clamp_to_edge, filter::linear);

    const int kSteps = 22;
    float prevDist = 0.0f;
    for (int s = 0; s < kSteps; ++s) {
        float t = float(s + 1) / float(kSteps);
        float dist = mix(1.5f * float(s + 1), maxRayDist * t * t, t);
        float2 p = startPx + dir * dist;
        if (p.x < 1.0f || p.y < 1.0f || p.x >= imgF.x - 1.0f || p.y >= imgF.y - 1.0f) {
            return false;
        }
        float v = float(isoBgCD.sample(nearestClamp, p * invImg).a);
        if (v >= 0.95f) {
            // Single midpoint refinement to locate the hole entrance within ~1-2px
            float hitDist = dist;
            if (dist - prevDist > 2.0f) {
                float midD = 0.5f * (prevDist + dist);
                float2 midP = startPx + dir * midD;
                if (float(isoBgCD.sample(nearestClamp, midP * invImg).a) >= 0.95f) {
                    hitDist = midD;
                }
            }
            // Anti-aliased 3-tap read stepping strictly DEEPER along the isophote (never perpendicular!)
            float3 rgbSum = float3(0.0f);
            float2 cdSum  = float2(0.0f);
            float  wSum   = 0.0f;
            const float kTapOff[3] = { 0.5f, 2.0f, 3.8f };
            const float kTapW[3]   = { 0.50f, 0.35f, 0.15f };
            for (int ti = 0; ti < 3; ++ti) {
                float2 sp = clamp(startPx + dir * (hitDist + kTapOff[ti]), float2(0.5f), imgF - 0.5f);
                float2 suv = sp * invImg;
                float4 scd = float4(isoBgCD.sample(nearestClamp, suv));
                if (scd.a < 0.95f) continue;
                // First tap uses nearestClamp to guarantee zero bilinear bleed from adjacent hole texel;
                // deeper taps safely use linClamp for smooth anti-aliased straight-line sampling.
                float3 srgb = (ti == 0)
                    ? max(float3(isoBgRGB.sample(nearestClamp, suv).rgb), float3(0.0f))
                    : max(float3(isoBgRGB.sample(linClamp, suv).rgb), float3(0.0f));
                float w = kTapW[ti];
                rgbSum += srgb * w;
                cdSum  += scd.rg * w;
                wSum   += w;
            }
            if (wSum > 1e-4f) {
                float3 candRGB = rgbSum / wSum;
                if (dot(candRGB, float3(0.2126f, 0.7152f, 0.0722f)) > 1.5f) {
                    return false;
                }
                outRGB  = candRGB;
                outCD   = cdSum  / wSum;
                outDist = hitDist;
                return true;
            }
            return false;
        }
        prevDist = dist;
    }
    return false;
}

// Pass 2U-DirInpaint: Bidirectional isophote continuation for occluded holes along dominant
// background edge tangents. Writes refined RGB -> `outBgRGB` (bokehTemp) and refined CD ->
// `outBgCD` (ultraAccum, thread-private read-then-write at `gid` only: zero data races).
kernel void inpaintDirectionalCleanBackground(
    texture2d<half, access::sample>     isoBgRGB   [[texture(0)]],
    texture2d<half, access::sample>     isoBgCD    [[texture(1)]],
    texture2d<half, access::read_write> tensorToCD [[texture(2)]],
    texture2d<half, access::write>      outBgRGB   [[texture(3)]],
    constant BokehUniforms& u                      [[buffer(0)]],
    uint2 gid                                      [[thread_position_in_grid]]
) {
    if (gid.x >= u.imageSize.x || gid.y >= u.imageSize.y) return;

    constexpr sampler nearestClamp(coord::normalized, address::clamp_to_edge, filter::nearest);
    constexpr sampler linClamp(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 imgF = float2(u.imageSize);
    float2 invImg = 1.0f / imgF;
    float2 centerPx = float2(gid) + 0.5f;
    float2 centerUV = centerPx * invImg;

    float3 isoRGB = max(float3(isoBgRGB.sample(nearestClamp, centerUV).rgb), float3(0.0f));
    float4 isoCD4 = float4(isoBgCD.sample(nearestClamp, centerUV));
    float  origValid = clamp(isoCD4.a, 0.0f, 1.0f);

    // Valid untouched background pixels pass through 100% bit-exact!
    if (origValid >= 0.98f) {
        outBgRGB.write(half4(half3(isoRGB), half(1.0h)), gid);
        tensorToCD.write(half4(half(max(isoCD4.r, 0.0f)), half(max(isoCD4.g, 0.01f)), half(1.0h), half(origValid)), gid);
        return;
    }

    // Read propagated structure tensor at `gid` (only own texel -> zero cross-thread race)
    float3 Jscaled = float3(tensorToCD.read(gid).rgb);
    float Jxx = max(Jscaled.x * 0.125f, 0.0f);
    float Jyy = max(Jscaled.y * 0.125f, 0.0f);
    float Jxy = Jscaled.z * 0.125f;

    float tr = Jxx + Jyy;
    float diff = Jxx - Jyy;
    float disc = sqrt(max(diff * diff + 4.0f * Jxy * Jxy, 0.0f));
    float lam1 = 0.5f * (tr + disc);
    float lam2 = max(0.5f * (tr - disc), 0.0f);

    // Coherence measures directional straightness; edgeEnergy ignores flat skies & faint sensor noise
    float coherence = (lam1 > 1e-6f) ? ((lam1 - lam2) / (lam1 + lam2 + 1e-5f)) : 0.0f;
    float edgeEnergy = smoothstep(0.010f, 0.055f, sqrt(lam1));
    float dirStrength = coherence * coherence * edgeEnergy;

    float3 finalRGB = isoRGB;
    float2 finalCD  = isoCD4.rg;
    float maxRayDist = clamp(u.pxPerMM * 0.95f, 44.0f, 120.0f);
    float holeFrac = clamp(1.0f - origValid, 0.0f, 1.0f);

    if (dirStrength > 0.04f) {
        // Major eigenvector = gradient normal; minor eigenvector = isophote tangent (along the edge!)
        float2 gradDir = (abs(Jxy) > 1e-7f)
            ? normalize(float2(lam1 - Jyy, Jxy))
            : ((Jxx >= Jyy) ? float2(1.0f, 0.0f) : float2(0.0f, 1.0f));
        float2 tangent = float2(-gradDir.y, gradDir.x);

        float3 rgbPos = float3(0.0f), rgbNeg = float3(0.0f);
        float2 cdPos  = float2(0.0f), cdNeg  = float2(0.0f);
        float  distPos = maxRayDist,  distNeg = maxRayDist;

        bool hitPos = marchIsophoteRay(isoBgRGB, isoBgCD, centerPx,  tangent, maxRayDist, imgF, invImg, rgbPos, cdPos, distPos);
        bool hitNeg = marchIsophoteRay(isoBgRGB, isoBgCD, centerPx, -tangent, maxRayDist, imgF, invImg, rgbNeg, cdNeg, distNeg);

        if (hitPos && hitNeg) {
            float wPos = 1.0f / (distPos + 2.0f);
            float wNeg = 1.0f / (distNeg + 2.0f);
            float invWSum = 1.0f / (wPos + wNeg);
            float3 dirRGB = (rgbPos * wPos + rgbNeg * wNeg) * invWSum;
            float2 dirCD  = (cdPos  * wPos + cdNeg  * wNeg) * invWSum;

            float minDist = min(distPos, distNeg);
            // High confidence when both endpoints agree (continuous straight line across hole);
            // at hidden T-junctions/corners, keep sharp near entrance and gracefully soften mid-hole.
            float endDiff = length(perceptualLogRGB(rgbPos) - perceptualLogRGB(rgbNeg));
            float endAgree = 1.0f - smoothstep(0.14f, 0.55f, endDiff);
            float nearEntrance = exp(-minDist / max(maxRayDist * 0.25f, 10.0f));
            float endConf = mix(0.35f + 0.65f * nearEntrance, 1.0f, endAgree);
            float distConf = 1.0f - smoothstep(maxRayDist * 0.65f, maxRayDist, minDist);

            float blend = clamp(holeFrac * dirStrength * endConf * distConf, 0.0f, 1.0f);
            finalRGB = mix(isoRGB, dirRGB, blend);
            finalCD  = mix(isoCD4.rg, dirCD, blend);
        } else if (hitPos || hitNeg) {
            // One-sided continuation (e.g. giant foreground touching frame border):
            // keeps horizons/walls straight inside the translucent foreground skirt, then
            // decays smoothly back to isotropic Pull-Push deep inside opaque foregrounds.
            float3 hitRGB  = hitPos ? rgbPos  : rgbNeg;
            float2 hitCD   = hitPos ? cdPos   : cdNeg;
            float  hitDist = hitPos ? distPos : distNeg;
            float  oneSideConf = 0.88f * exp(-hitDist / max(maxRayDist * 0.42f, 18.0f));
            float  blend = clamp(holeFrac * dirStrength * oneSideConf, 0.0f, 1.0f);
            finalRGB = mix(isoRGB, hitRGB, blend);
            finalCD  = mix(isoCD4.rg, hitCD, blend);
        }
    }

    // v3 Pillar 2B: 4-axis opposite-boundary 5-tap perpendicular patch-consistency completion.
    // Preserves crisp background textures (book spines, tiles, fence slats) across occluded gaps
    // whenever BOTH opposite hole entrances agree across a 5-tap perpendicular strip.
    {
        const float2 kAxes4[4] = {
            float2(1.0f, 0.0f),
            float2(0.0f, 1.0f),
            float2(0.70710678f,  0.70710678f),
            float2(0.70710678f, -0.70710678f)
        };
        float  bestPatchErr = 1e6f;
        float3 bestRGB = finalRGB;
        float2 bestCD  = finalCD;
        float  bestMinDist = maxRayDist;

        for (int ai = 0; ai < 4; ++ai) {
            float2 ax = kAxes4[ai];
            float2 perp = float2(-ax.y, ax.x);
            float3 rP = float3(0.0f), rN = float3(0.0f);
            float2 cP = float2(0.0f), cN = float2(0.0f);
            float  dP = maxRayDist,   dN = maxRayDist;
            bool hP = marchIsophoteRay(isoBgRGB, isoBgCD, centerPx,  ax, maxRayDist, imgF, invImg, rP, cP, dP);
            bool hN = marchIsophoteRay(isoBgRGB, isoBgCD, centerPx, -ax, maxRayDist, imgF, invImg, rN, cN, dN);
            if (!(hP && hN)) continue;

            float2 pP = clamp(centerPx + ax * (dP + 0.5f), float2(0.5f), imgF - 0.5f);
            float2 pN = clamp(centerPx - ax * (dN + 0.5f), float2(0.5f), imgF - 0.5f);

            float errSum = 0.0f;
            int validPairs = 0;
            for (int ti = -2; ti <= 2; ++ti) {
                float2 off = perp * (float(ti) * 2.0f);
                float2 spP = clamp(pP + off, float2(0.5f), imgF - 0.5f) * invImg;
                float2 spN = clamp(pN + off, float2(0.5f), imgF - 0.5f) * invImg;
                if (float(isoBgCD.sample(nearestClamp, spP).a) < 0.95f) continue;
                if (float(isoBgCD.sample(nearestClamp, spN).a) < 0.95f) continue;
                float3 colP = max(float3(isoBgRGB.sample(nearestClamp, spP).rgb), float3(0.0f));
                float3 colN = max(float3(isoBgRGB.sample(nearestClamp, spN).rgb), float3(0.0f));
                errSum += length(perceptualLogRGB(colP) - perceptualLogRGB(colN));
                validPairs++;
            }
            if (validPairs < 3) continue;
            float patchErr = errSum / float(validPairs);
            if (patchErr < bestPatchErr) {
                bestPatchErr = patchErr;
                float wP = 1.0f / (dP + 2.0f);
                float wN = 1.0f / (dN + 2.0f);
                float invWSum = 1.0f / (wP + wN);
                float2 pPSafe = clamp(centerPx + ax * (dP + 1.0f), float2(0.5f), imgF - 0.5f);
                float2 pNSafe = clamp(centerPx - ax * (dN + 1.0f), float2(0.5f), imgF - 0.5f);
                float3 sP = max(float3(isoBgRGB.sample(linClamp, pPSafe * invImg).rgb), float3(0.0f));
                float3 sN = max(float3(isoBgRGB.sample(linClamp, pNSafe * invImg).rgb), float3(0.0f));
                bestRGB = (sP * wP + sN * wN) * invWSum;
                bestCD  = (cP * wP + cN * wN) * invWSum;
                bestMinDist = min(dP, dN);
            }
        }

        if (bestPatchErr < 1e5f) {
            float patchAgree = 1.0f - smoothstep(0.08f, 0.28f, bestPatchErr);
            float distConf = 1.0f - smoothstep(maxRayDist * 0.65f, maxRayDist, bestMinDist);
            float pBlend = clamp(holeFrac * patchAgree * distConf, 0.0f, 1.0f);
            if (patchAgree > 0.15f) {
                finalRGB = mix(finalRGB, bestRGB, pBlend);
                finalCD  = mix(finalCD,  bestCD,  pBlend);
            }
        }
    }

    outBgRGB.write(half4(half3(max(finalRGB, float3(0.0f))), half(1.0h)), gid);
    tensorToCD.write(half4(half(max(finalCD.x, 0.0f)), half(max(finalCD.y, 0.01f)), half(1.0h), half(origValid)), gid);
}

// ============================================================================
// LAYERED MODE — exact scatter per depth layer, composited far-to-near
// ============================================================================
// One rule replaces the per-sample occlusion heuristics of the gather kernels:
//
//   1. The signed-CoC axis is cut into bins (near -> far). Every pixel belongs to at most two
//      neighbouring bins with hat weights `m_k` (a partition of unity), so receding surfaces
//      never show bin seams.
//   2. Each bin is blurred by *scattering*: pixel Q spreads `m_k(Q) * colour(Q)` through its own
//      lens PSF (its own CoC and field position). Evaluated densely over a square window, so the
//      result is deterministic and noise-free. Large-blur bins run at a reduced resolution where
//      their PSF still spans as many pixels as the baked 64x64 kernel resolves.
//   3. Hidden content is "unknown", not "empty": besides the member sum `M` we blur the mask `n_k`
//      of pixels at-or-behind the bin (`N`). `alpha = M / N`, `colour = B / M`. Pixels in front of
//      the bin and pixels outside the image simply do not vote.
//   4. Bins are composited far-to-near with the `over` operator.
//
// Bins behind the focus plane (CoC >= 0) read the Pull-Push clean background, so what a blurred
// foreground reveals is filled; foreground bins (CoC < 0) read the original image. In both, sparse
// point lights are pulled out beforehand and scattered at full resolution per bin (specular split,
// see `layeredSpecularScatter`), so coarse bins never soften or lose them.

struct LayerUniforms {
    uint2 levelSize;        // layer texture size at this bin's resolution level
    uint  levelShift;       // L: one layer texel covers (1 << L)^2 full-res pixels
    int   windowRadius;     // scatter window half-size in layer texels

    float aThis;            // n_k(coc)      = ramp(aThis, bThis, coc)
    float bThis;
    float aNext;            // n_{k+1}(coc)  = ramp(aNext, bNext, coc);  m_k = n_k - n_{k+1}
    float bNext;

    float cThis;            // PSF CoC (mm) used for at-or-behind pixels that are not members
    float cMemberHi;        // pixels with coc <= cMemberHi use their own CoC
    float levelScale;       // float(1 << L)
    float cMemberLo;

    uint  sourceIsCleanBg;  // 1: read Pull-Push clean background, 0: read original image
    uint  isFirstComposite; // 1: farthest bin, initialises the accumulator
    uint  rowOffset;        // scatter is dispatched in horizontal bands (keeps each dispatch short)
    uint  fgFilled;         // 1: full-res hidden-content fill (fillRGB0/fillCD0), 2: tile-local fill (indexed by p - tileOrigin)

    uint  splitMode;        // 0: single-pass, 1: core+combine (reads haloOut1/2), 2: halo-only (low-res)
    float rCoreInnerPx;     // inner radius of smoothstep core/halo split (full-res px)
    float rCoreOuterPx;     // outer radius of smoothstep core/halo split (full-res px)
    float haloScale;        // float(1 << haloLevel) for UV mapping into haloOut1/2

    uint2 tileOrigin;       // padded tile top-left in full-image px (64px-aligned; (0,0) when untiled)
    uint2 tileSize;         // padded tile dimensions in full-image px (u.imageSize when untiled)

    float minKnownFraction; // floor of the known-mass normaliser (share of kernel mass), see layeredScatter
    float lpad0;
    float lpad1;
    float lpad2;
};

struct TileResolveParams {
    uint2 tileOrigin;       // padded tile top-left in full-image px
    uint2 writeOffset;      // interior write start relative to tileOrigin
    uint2 writeSize;        // interior write dimensions
    uint2 pad;
};

constant float kLayerFgEps = 1e-4f;

inline float layerRamp(float a, float b, float x) {
    return clamp((x - a) / max(b - a, 1e-12f), 0.0f, 1.0f);
}

inline float2 layerInterval(constant LayerUniforms& lu, float coc) {
    return float2(layerRamp(lu.aNext, lu.bNext, coc), layerRamp(lu.aThis, lu.bThis, coc));
}

// Scatter weight of source pixel Q onto a layer texel at `scatterVecPx` (full-res px, P - Q).
// Returns PSF density per layer texel (rgb chromatic, a = coverage); integrates to ~1 over P.
// Defocus-axis part of a layered PSF lookup: depends only on the CoC, so a bin-constant CoC is set up
// once per thread instead of once per tap.
struct LayerPSFDefocus {
    uint d0;
    uint d1;
    float td;
    float extraScale;
};

inline LayerPSFDefocus layeredPSFDefocus(constant float* defocusAxis, constant BokehUniforms& u, float cocMM) {
    float cMin = defocusAxis[0];
    float cMax = defocusAxis[u.numDefocus - 1];
    float cClamped = clamp(cocMM, cMin, cMax);
    LayerPSFDefocus df;
    df.extraScale = (abs(cocMM) > abs(cClamped) && abs(cClamped) > 1e-5f)
        ? (abs(cocMM) / abs(cClamped))
        : 1.0f;
    findAxisBracket(defocusAxis, u.numDefocus, cClamped, df.d0, df.d1, df.td);
    return df;
}

// PSF half-extent (full-res px) of a source with field bracket (h0, h1, th) and defocus lookup `df`.
inline float layeredPSFRadius(
    constant float* activeHalfExtents,
    constant BokehUniforms& u,
    uint h0, uint h1, float th,
    LayerPSFDefocus df,
    float levelScale
) {
    uint d0 = df.d0;
    uint d1 = df.d1;
    float td = df.td;
    float e0 = mix(activeHalfExtents[d0 * u.numField + h0], activeHalfExtents[d0 * u.numField + h1], th);
    float halfExtMM = (d1 != d0 && td > 1e-4f)
        ? mix(e0, mix(activeHalfExtents[d1 * u.numField + h0], activeHalfExtents[d1 * u.numField + h1], th), td)
        : e0;
    // Never narrower than one layer texel, so every source keeps its full energy.
    return max(halfExtMM * df.extraScale * u.pxPerMM, 0.5f * levelScale);
}

// PSF density of one tap, given the source's lookups (field h0/h1/th, defocus d0/d1/td) and radius rPx.
inline float4 layeredPSFTap(
    texture2d_array<half, access::sample> atlasMip,
    constant BokehUniforms& u,
    uint h0, uint h1, float th,
    uint d0, uint d1, float td,
    float rPx,
    float kernelHalf,
    float maxMip,
    float2 radialUnit,
    float2 scatterVecPx,
    float levelScale
) {
    if (abs(scatterVecPx.x) > rPx * 1.4143f || abs(scatterVecPx.y) > rPx * 1.4143f) {
        return float4(0.0f);
    }

    float invR = 1.0f / rPx;
    float uRad = ( scatterVecPx.x * radialUnit.x + scatterVecPx.y * radialUnit.y) * invR;
    float uTan = (-scatterVecPx.x * radialUnit.y + scatterVecPx.y * radialUnit.x) * invR;
    if (abs(uRad) > 1.0f || abs(uTan) > 1.0f) {
        return float4(0.0f);
    }

    float texelsPerLayerPx = kernelHalf * levelScale * invR;
    float lod = clamp(log2(max(texelsPerLayerPx, 1.0f)), 0.0f, maxMip);

    constexpr sampler psfMip(coord::normalized, address::clamp_to_zero, filter::linear, mip_filter::linear);
    float2 uv = float2(uTan * 0.5f + 0.5f, uRad * 0.5f + 0.5f);

    float4 s00 = float4(atlasMip.sample(psfMip, uv, d0 * u.numField + h0, level(lod)));
    float4 r0 = (h1 != h0 && th > 1e-4f)
        ? mix(s00, float4(atlasMip.sample(psfMip, uv, d0 * u.numField + h1, level(lod))), th)
        : s00;
    float4 v = r0;
    if (d1 != d0 && td > 1e-4f) {
        float4 s10 = float4(atlasMip.sample(psfMip, uv, d1 * u.numField + h0, level(lod)));
        float4 r1 = (h1 != h0 && th > 1e-4f)
            ? mix(s10, float4(atlasMip.sample(psfMip, uv, d1 * u.numField + h1, level(lod))), th)
            : s10;
        v = mix(r0, r1, td);
    }
    return max(v, float4(0.0f)) * (texelsPerLayerPx * texelsPerLayerPx);
}

// Layered Pass 1: per-bin source at the bin's resolution level.
//   layerColor = (sum m * colour, sum m) / count      (premultiplied members)
//   layerKnown = (sum n / count, member-weighted mean CoC)
// Layered edge matting (Pass 2L-Matte): a visible pixel behind or at the focus plane (CoC >= 0) that lies
// on the far side of a depth step towards a SHARPER surface often holds a colour mixed from both surfaces
// (anti-aliased / optically soft edge). Assigning that pixel wholly to the blurred far bin erases the near
// surface's soft edge and leaves a hard staircase following the depth model's texel grid. Instead, estimate
// the near surface colour F and the far colour B from the neighbourhood and the coverage alpha of F from
// where the pixel colour lies on the F-B line; `layeredBuildSource` then splits the pixel into alpha of F at
// the near CoC and (1 - alpha) of the unmixed remainder at the pixel's own CoC (matting).
// Writes `matteTex` = (F.rgb, alpha) and `matteCoCTex` = near CoC (mm); alpha = 0 leaves the pixel as is.
// For intermediate-CoC pixels on a cross-focus step from a defocused foreground to a defocused background,
// also writes the far CoC (mm) to `matteFarTex` so `layeredBuildSource` splits them into foreground (alpha,
// near CoC) and background (rest, far CoC) with no sharp in-focus share.
kernel void computeEdgeMatte(
    texture2d<half, access::read>   srcLinearTex [[texture(0)]],
    texture2d<half, access::read>   cocDepthTex  [[texture(1)]],
    texture2d<half, access::write>  matteTex     [[texture(2)]],
    texture2d<float, access::write> matteCoCTex  [[texture(3)]],
    texture2d<half, access::write>  matteFarTex  [[texture(4)]],
    constant BokehUniforms& u                    [[buffer(0)]],
    constant uint& enabled                       [[buffer(1)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    if (gid.x >= u.imageSize.x || gid.y >= u.imageSize.y) return;
    float cP = float(cocDepthTex.read(gid).r);
    matteCoCTex.write(float4(cP, 0.0f, 0.0f, 0.0f), gid);
    matteTex.write(half4(0.0h), gid);
    matteFarTex.write(half4(0.0h), gid);
    if (enabled == 0u) return;
    // Front mode: an intermediate-CoC pixel on a step from a defocused FOREGROUND to a defocused
    // background is split into the foreground (alpha, near CoC) and the background (rest, far CoC), so
    // no in-focus share is drawn there.
    bool frontMode = abs(cP) * u.pxPerMM < 6.0f;
    if (cP < 0.0f && !frontMode) return;

    const int2 kDirs8[8] = {
        int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1),
        int2(1, 1), int2(-1, 1), int2(1, -1), int2(-1, -1)
    };
    int2 maxCoord = int2(u.imageSize) - int2(1);
    float cTap[32];
    float cMin = cP, cMax = cP;
    for (int r = 1; r <= 4; ++r) {
        for (int d = 0; d < 8; ++d) {
            int2 q = clamp(int2(gid) + kDirs8[d] * r, int2(0), maxCoord);
            float c = float(cocDepthTex.read(uint2(q)).r);
            cTap[(r - 1) * 8 + d] = c;
            cMin = min(cMin, c);
            cMax = max(cMax, c);
        }
    }
    float range = cMax - cMin;
    bool front = frontMode && cMin * u.pxPerMM < -8.0f && cMax * u.pxPerMM > 8.0f;
    if (!front) {
        if (cP < 0.0f) return;
        // Only a real blur step towards a sharper surface; a nearer surface that is itself a blurred
        // foreground (CoC well below zero) is matted by `unmixUltraForeground` instead.
        if (range * u.pxPerMM < 4.0f || cMin * u.pxPerMM < -3.0f) return;
        // Already drawn at the near surface's CoC (within a pixel of blur): nothing to split.
        if ((cP - cMin) * u.pxPerMM < 1.0f) return;
    }

    float nearCut = cMin + 0.15f * range;
    float farCut = cMax - 0.15f * range;
    float3 sumB = float3(0.0f);
    float nB = 0.0f, sumCF = 0.0f;
    for (int i = (front ? 0 : 8); i < 32; ++i) { // far colour from radius 2..4 (past the mixed pixels)
        if (cTap[i] < farCut) continue;
        int2 q = clamp(int2(gid) + kDirs8[i & 7] * (i / 8 + 1), int2(0), maxCoord);
        sumB += max(float3(srcLinearTex.read(uint2(q)).rgb), float3(0.0f));
        sumCF += cTap[i];
        nB += 1.0f;
    }
    if (nB < (front ? 1.0f : 2.0f)) return;
    float3 B = sumB / nB;
    float cFar = sumCF / nB;
    // Near colour: the purest near-surface tap, i.e. the one farthest in colour from B (taps next to the
    // edge are themselves mixed and would bias alpha upwards).
    float3 F = float3(0.0f);
    float bestD = -1.0f, cN = cMin;
    bool nearAdjacent = false;                  // mixed pixels only touch the near surface (<= 2 px)
    for (int i = 0; i < 32; ++i) {
        if (cTap[i] > nearCut) continue;
        if (i < 16) nearAdjacent = true;
        int2 q = clamp(int2(gid) + kDirs8[i & 7] * (i / 8 + 1), int2(0), maxCoord);
        float3 c = max(float3(srcLinearTex.read(uint2(q)).rgb), float3(0.0f));
        float dd = length(c - B);
        if (dd > bestD) { bestD = dd; F = c; cN = cTap[i]; }
    }
    if (bestD < 0.0f || !nearAdjacent) return;

    const float3 kLumaW = float3(0.2126f, 0.7152f, 0.0722f);
    float3 dFB = F - B;
    float sep = length(dFB);
    float relSep = sep / max(max(dot(F, kLumaW), dot(B, kLumaW)), 0.02f);
    float3 I = max(float3(srcLinearTex.read(gid).rgb), float3(0.0f));
    if (front) {
        // Every share goes to one of the two defocused sides. A colour off the F-B segment is a real
        // in-focus object between them and is left alone.
        float tF = (sep > 1e-5f) ? dot(I - B, dFB) / (sep * sep) : 0.5f;
        float tcF = clamp(tF, 0.0f, 1.0f);
        if (sep > 1e-5f && length(I - (B + tcF * dFB)) > 0.4f * sep) return;
        float aF = (relSep < 0.12f) ? (tcF >= 0.5f ? 1.0f : 0.0f) : tcF;
        if (aF >= 0.97f) { F = I; aF = 1.0f; }
        matteTex.write(half4(half3(F), half(aF)), gid);
        matteCoCTex.write(float4(cN, 0.0f, 0.0f, 0.0f), gid);
        matteFarTex.write(half4(half(cFar), 0.0h, 0.0h, 0.0h), gid);
        return;
    }
    if (relSep < 0.12f) return;                  // no colour contrast: nothing to unmix (and no visible step)
    float invFB2 = 1.0f / max(dot(dFB, dFB), 1e-8f);
    // Dead zone from the far surface's own texture: a darker/brighter texel of a textured background is
    // not a mixture with the near surface. Spread of the far taps along the F-B axis.
    float varT = 0.0f;
    for (int i = 8; i < 32; ++i) {
        if (cTap[i] < farCut) continue;
        int2 q = clamp(int2(gid) + kDirs8[i & 7] * (i / 8 + 1), int2(0), maxCoord);
        float tq = dot(max(float3(srcLinearTex.read(uint2(q)).rgb), float3(0.0f)) - B, dFB) * invFB2;
        varT += tq * tq;
    }
    float dz = min(2.5f * sqrt(varT / nB) + 0.03f, 0.5f);
    float t = dot(I - B, dFB) * invFB2;
    float3 proj = B + clamp(t, 0.0f, 1.0f) * dFB;
    float perpErr = length(I - proj) / max(sep, 1e-5f);
    float conf = smoothstep(0.12f, 0.25f, relSep) * (1.0f - smoothstep(0.15f, 0.40f, perpErr));
    float tc = clamp(t, 0.0f, 1.0f);
    if (tc >= 0.5f && conf >= 0.5f) {
        // Mostly the near surface: draw the whole pixel at the near CoC with its own (anti-aliased) colour,
        // like the mixed pixels the depth already assigns to the near side.
        matteTex.write(half4(half3(I), 1.0h), gid);
        matteCoCTex.write(float4(cN, 0.0f, 0.0f, 0.0f), gid);
        return;
    }
    float alpha = clamp((tc - dz) / (1.0f - dz), 0.0f, 1.0f) * conf;
    if (alpha < 0.03f) return;
    matteTex.write(half4(half3(F), half(alpha)), gid);
    matteCoCTex.write(float4(cN, 0.0f, 0.0f, 0.0f), gid);
}

// External clean-background inpainting (`OpticalBokehRenderer.cleanBackgroundInpainter`, e.g. LaMa).
// Holes = clean-background pixels filled behind foreground (`valid` < threshold), grown by `dilatePx` so the
// foreground's mixed rim is replaced too.
struct InpaintUniforms {
    uint2  fullSize;
    uint2  workSize;
    float2 invScale;        // full-res pixels per working pixel (x, y)
    float  validThreshold;
    uint   dilatePx;
    uint   localMode;
};

// Reversible C1 HDR soft-knee compression for 8-bit sRGB inpainters (LaMa):
// Linear values in [0, k] pass through untouched (standard sRGB distribution);
// HDR values > k (bright skies / highlights in RAW) compress smoothly into (k, 1)
// so bright skies behind defocused foregrounds do not darken to 1.0 after 8-bit round-trip.
constant float kInpaintHDRKnee  = 0.75f;
constant float kInpaintHDRScale = 0.25f; // == 1 - kInpaintHDRKnee -> C1 slope = 1.0 at knee

inline float inpaintCompressHDR(float x) {
    x = max(x, 0.0f);
    if (x <= kInpaintHDRKnee) return x;
    float t = x - kInpaintHDRKnee;
    return kInpaintHDRKnee + (1.0f - kInpaintHDRKnee) * (t / (t + kInpaintHDRScale));
}

inline float inpaintExpandHDR(float y) {
    y = clamp(y, 0.0f, 1.0f);
    if (y <= kInpaintHDRKnee) return y;
    float u = y - kInpaintHDRKnee;
    float head = 1.0f - kInpaintHDRKnee;
    return kInpaintHDRKnee + kInpaintHDRScale * (u / max(head - u, 0.015f));
}

// Max-channel HDR compression/expansion preserves RGB chromaticity ratios so tiny 8-bit
// per-channel fluctuations from LaMa near 1.0 are never amplified into rainbow blotches.
inline float3 inpaintCompressHDRRGB(float3 c) {
    c = max(c, float3(0.0f));
    float m = max(c.r, max(c.g, c.b));
    return (m > 1e-4f) ? (c * (inpaintCompressHDR(m) / m)) : c;
}

inline float3 inpaintExpandHDRRGB(float3 c) {
    c = max(c, float3(0.0f));
    float m = max(c.r, max(c.g, c.b));
    return (m > 1e-4f) ? (c * (inpaintExpandHDR(m) / m)) : c;
}

inline float inpaintSRGBTransfer(float x) {
    x = clamp(x, 0.0f, 1.0f);
    return (x <= 0.0031308f) ? (12.92f * x) : (1.055f * pow(x, 1.0f / 2.4f) - 0.055f);
}

inline float3 inpaintSRGBEncodeRGB(float3 c) {
    float3 comp = inpaintCompressHDRRGB(c);
    return float3(inpaintSRGBTransfer(comp.r), inpaintSRGBTransfer(comp.g), inpaintSRGBTransfer(comp.b));
}

// Computes local source-lens-blur-adaptive dilation radius (px) for external inpainting (LaMa).
// Ensures LaMa's hole mask swallows the source lens's foreground bokeh skirt (`1.45 * rSrcPx`) so
// LaMa never sees brown/tinted foreground bleed around the hole and never hallucinates the foreground
// silhouette inside the clean background. Strictly zero extra dilation when `subtractSourceLensBlur == 0`.
inline float inpaintAdaptiveDilatePx(
    uint2 fullCoord,
    texture2d<half, access::read> cleanBgCD0,
    texture2d<half, access::read> tileDilatedTex,
    constant InpaintUniforms& p,
    constant BokehUniforms& u
) {
    float baseD = float(p.dilatePx);
    if (!hasSourceBlurBoundary(u)) return baseD;
    uint2 tc = min(fullCoord / 16u, u.tileGridSize - 1u);
    float4 ti = float4(tileDilatedTex.read(tc));
    if (ti.x >= -0.05f || ti.w >= 100.0f) return baseD;
    float invD = float(cleanBgCD0.read(fullCoord).g);
    float bgD = (invD > 1e-3f) ? (1.0f / invD) : max(ti.w * 2.5f, 1.0f);
    if (ti.w >= bgD * 0.88f) return baseD;
    float rSrcPx = rawSourceBlurMM(max(ti.w, 0.05f), bgD, u) * u.pxPerMM;
    float extraD = clamp(rSrcPx * 1.35f, 0.0f, 22.0f);
    return max(baseD, ceil(extraD));
}

// Box-downsamples the source to the working size as sRGB BGRA8 with holes zeroed, plus a 0/255 hole mask.
kernel void prepareInpaintInput(
    texture2d<half, access::read> srcLinearTex   [[texture(0)]],
    texture2d<half, access::read> cleanBgCD0     [[texture(1)]],
    texture2d<half, access::read> tileDilatedTex [[texture(2)]],
    device uchar4* bgraOut                       [[buffer(0)]],
    device uchar*  maskOut                       [[buffer(1)]],
    constant InpaintUniforms& p                  [[buffer(2)]],
    constant BokehUniforms& u                    [[buffer(3)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    if (gid.x >= p.workSize.x || gid.y >= p.workSize.y) return;
    int2 maxC = int2(p.fullSize) - int2(1);
    int x0 = int(floor(float(gid.x) * p.invScale.x));
    int y0 = int(floor(float(gid.y) * p.invScale.y));
    int x1 = max(int(floor(float(gid.x + 1u) * p.invScale.x)), x0 + 1);
    int y1 = max(int(floor(float(gid.y + 1u) * p.invScale.y)), y0 + 1);
    uint2 centerFull = uint2(clamp(int2((x0 + x1) / 2, (y0 + y1) / 2), int2(0), maxC));
    float dAdapt = p.localMode ? 0.0f : inpaintAdaptiveDilatePx(centerFull, cleanBgCD0, tileDilatedTex, p, u);
    int dBase = int(p.dilatePx);
    float3 sum = float3(0.0f);
    float n = 0.0f;
    bool hole = false;
    // Exact box interior + base dilation
    for (int y = y0 - dBase; y < y1 + dBase; ++y) {
        for (int x = x0 - dBase; x < x1 + dBase; ++x) {
            uint2 q = uint2(clamp(int2(x, y), int2(0), maxC));
            if (float(cleanBgCD0.read(q).a) < p.validThreshold) hole = true;
            if (x >= x0 && x < x1 && y >= y0 && y < y1) {
                sum += max(float3(srcLinearTex.read(q).rgb), float3(0.0f));
                n += 1.0f;
            }
        }
    }
    // Fast circular 8-direction probe for extra source-blur skirt dilation (`dAdapt > dBase`)
    if (!hole && dAdapt > float(dBase) + 0.5f) {
        const float2 kDirs8[8] = {
            float2(1.0f, 0.0f), float2(-1.0f, 0.0f), float2(0.0f, 1.0f), float2(0.0f, -1.0f),
            float2(0.7071f, 0.7071f), float2(-0.7071f, 0.7071f), float2(0.7071f, -0.7071f), float2(-0.7071f, -0.7071f)
        };
        const float kFracs[3] = { 0.55f, 0.80f, 1.0f };
        for (int ri = 0; ri < 3 && !hole; ++ri) {
            float rad = max(float(dBase) + 1.0f, dAdapt * kFracs[ri]);
            for (int di = 0; di < 8; ++di) {
                int2 q = clamp(int2(round(float2(centerFull) + kDirs8[di] * rad)), int2(0), maxC);
                if (float(cleanBgCD0.read(uint2(q)).a) < p.validThreshold) {
                    hole = true;
                    break;
                }
            }
        }
    }
    uint idx = gid.y * p.workSize.x + gid.x;
    float3 c = sum / max(n, 1.0f);
    float3 s = inpaintSRGBEncodeRGB(c);
    uchar3 b = uchar3(round(s * 255.0f));
    bgraOut[idx] = hole ? uchar4(0, 0, 0, 255) : uchar4(b.b, b.g, b.r, 255);
    maskOut[idx] = hole ? uchar(255) : uchar(0);
}

// Writes the (bilinearly upsampled, sRGB-decoded, HDR-expanded) inpainted image into the clean
// background's holes, smoothly feathering across partial-validity fringe pixels while leaving
// clean visible background pixels (`valid >= validThreshold`) 100% full-resolution untouched.
kernel void compositeInpaintFill(
    texture2d<half, access::read>       cleanBgCD0     [[texture(0)]],
    texture2d<float, access::sample>    fillTex        [[texture(1)]],
    texture2d<half, access::read_write> cleanBgRGB0    [[texture(2)]],
    texture2d<half, access::read>       tileDilatedTex [[texture(3)]],
    texture2d<half, access::read>       source        [[texture(4)]],
    constant InpaintUniforms& p                        [[buffer(0)]],
    constant BokehUniforms& u                          [[buffer(1)]],
    uint2 gid                                          [[thread_position_in_grid]]
) {
    if (gid.x >= p.fullSize.x || gid.y >= p.fullSize.y) return;
    if (p.localMode == 1u) {
        // Pull-Push uses continuous c_B. LaMa sees the binary box mask, but
        // contributes only to its original, unexpanded support.
        float4 bf = float4(source.read(gid));
        float3 pp = float3(cleanBgRGB0.read(gid).rgb);
        float3 semantic = bf.rgb;
        if (bf.a < 0.5f) {
            constexpr sampler linearClamp(coord::normalized, address::clamp_to_edge, filter::linear);
            float2 uv = (float2(gid) + 0.5f) / float2(p.fullSize);
            float3 fill = inpaintExpandHDRRGB(fillTex.sample(linearClamp, uv).rgb);
            semantic = mix(bf.rgb, fill, saturate(1.0f - 2.0f * bf.a));
        }
        float error = dot(abs(pp - bf.rgb), float3(1.0f/3.0f));
        float sigma = 0.01f + 0.1f * dot(bf.rgb, float3(1.0f/3.0f));
        float detail = error * error / (error * error + sigma * sigma);
        cleanBgRGB0.write(half4(half3(mix(pp, semantic, detail)), 1.0h), gid);
        return;
    }
    float origValid = clamp(float(cleanBgCD0.read(gid).a), 0.0f, 1.0f);
    if (p.localMode == 2u && origValid < 0.98f) origValid = 0.0f;
    // Leave clean visible background & in-focus subject pixels (`origValid >= validThreshold`) 100% untouched:
    // `initCleanBackgroundLayer` already feathered genuinely contaminated fringe pixels into `origValid < 1`.
    // Overwriting `origValid == 1` pixels across `featherR` bit into adjacent in-focus subjects (e.g. heel).
    if (origValid >= p.validThreshold) return;
    float fillW = clamp((p.validThreshold - origValid) / max(p.validThreshold, 1e-4f), 0.0f, 1.0f);
    if (fillW <= 1e-4f) return;

    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5f) / float2(p.fullSize);
    float3 c = fillTex.sample(lin, uv).rgb;     // `.bgra8Unorm_srgb`: decoded to linear before filtering
    float3 lamaRGB = inpaintExpandHDRRGB(c);
    if (fillW >= 0.999f) {
        cleanBgRGB0.write(half4(half3(lamaRGB), 1.0h), gid);
    } else {
        float3 origRGB = max(float3(cleanBgRGB0.read(gid).rgb), float3(0.0f));
        cleanBgRGB0.write(half4(half3(mix(origRGB, lamaRGB, fillW)), 1.0h), gid);
    }
}

kernel void layeredBuildSource(
    texture2d<half, access::read>  srcLinearTex [[texture(0)]],
    texture2d<half, access::read>  cocDepthTex  [[texture(1)]],
    texture2d<half, access::read>  cleanBgRGB0  [[texture(2)]],
    texture2d<half, access::read>  cleanBgCD0   [[texture(3)]],
    texture2d<half, access::write> layerColor   [[texture(4)]],
    texture2d<half, access::write> layerKnown   [[texture(5)]],
    texture2d<half, access::read>  fillRGB0     [[texture(6)]],
    texture2d<half, access::read>  fillCD0      [[texture(7)]],
    texture2d<half, access::read>  matteTex     [[texture(8)]],
    texture2d<float, access::read> matteCoCTex  [[texture(9)]],
    texture2d<half, access::read>  matteFarTex  [[texture(10)]],
    constant BokehUniforms& u                   [[buffer(0)]],
    constant LayerUniforms& lu                  [[buffer(1)]],
    uint2 gid                                   [[thread_position_in_grid]]
) {
    if (gid.x >= lu.levelSize.x || gid.y >= lu.levelSize.y) return;

    uint s = 1u << lu.levelShift;
    uint2 base = lu.tileOrigin + gid * s;
    uint2 tileEnd = min(lu.tileOrigin + lu.tileSize, u.imageSize);
    bool clean = (lu.sourceIsCleanBg != 0);
    bool filled = !clean && (lu.fgFilled != 0);

    float3 sumRGB = float3(0.0f);
    float sumM = 0.0f, sumN = 0.0f, sumNC = 0.0f, count = 0.0f;

    for (uint sy = 0; sy < s; ++sy) {
        uint py = base.y + sy;
        if (py >= tileEnd.y) break;
        for (uint sx = 0; sx < s; ++sx) {
            uint px = base.x + sx;
            if (px >= tileEnd.x) break;
            uint2 p = uint2(px, py);
            count += 1.0f;

            float coc = clean ? max(float(cleanBgCD0.read(p).r), 0.0f) : float(cocDepthTex.read(p).r);
            // Front-mode edge matte: alpha of the foreground colour at the foreground CoC (foreground bins),
            // the rest at the background CoC (clean bins); nothing at the pixel's own in-focus CoC.
            float cFarM = float(matteFarTex.read(p).r);
            float4 fgOverride = float4(-1.0f);
            if (cFarM > 0.0f) {
                float4 mt = float4(matteTex.read(p));
                float a = clamp(mt.a, 0.0f, 1.0f);
                if (clean) {
                    if (a >= 0.97f) continue;
                    float3 colP = max(float3(cleanBgRGB0.read(p).rgb), float3(0.0f));
                    float3 colB = max((colP - a * max(mt.rgb, float3(0.0f))) / (1.0f - a), float3(0.0f));
                    float w = 1.0f - a;
                    float nPart = layerRamp(lu.aThis, lu.bThis, cFarM);
                    if (nPart > 0.0f) {
                        float mPart = max(nPart - layerRamp(lu.aNext, lu.bNext, cFarM), 0.0f);
                        sumN += w * nPart;
                        if (mPart > 0.0f) {
                            float ccPart = (cFarM <= lu.cMemberHi) ? max(cFarM, lu.cMemberLo) : lu.cThis;
                            sumNC  += w * mPart * ccPart;
                            sumRGB += w * mPart * boostSpecularBokeh(colB, abs(ccPart), u);
                            sumM   += w * mPart;
                        }
                    }
                    continue;
                }
                coc = matteCoCTex.read(p).r;
                fgOverride = float4(max(mt.rgb, float3(0.0f)), a);
            } else if (!clean && cFarM < -1e-4f) {
                // Outer soft foreground skirt recovered by `unmixUltraForeground`: route to foreground
                // bins at the nearest foreground CoC while keeping `cleanBgRGB0` untouched for background.
                coc = cFarM;
            }
            // Edge matting (`computeEdgeMatte`): split a mixed edge pixel into alpha of the sharper near
            // surface colour at the near CoC and the unmixed remainder at its own CoC.
            if (clean) {
                float4 mt = float4(matteTex.read(p));
                if (mt.a > 0.0f) {
                    float a = clamp(mt.a, 0.0f, 1.0f);
                    float cNear = max(matteCoCTex.read(p).r, 0.0f);
                    float3 colP = max(float3(cleanBgRGB0.read(p).rgb), float3(0.0f));
                    float3 colF = max(mt.rgb, float3(0.0f));
                    float3 colB = (a < 0.97f) ? max((colP - a * colF) / (1.0f - a), float3(0.0f)) : colP;
                    for (int part = 0; part < 2; ++part) {
                        float w = (part == 0) ? a : (1.0f - a);
                        float cPart = (part == 0) ? cNear : coc;
                        float nPart = layerRamp(lu.aThis, lu.bThis, cPart);
                        if (w <= 0.0f || nPart <= 0.0f) continue;
                        float mPart = max(nPart - layerRamp(lu.aNext, lu.bNext, cPart), 0.0f);
                        sumN += w * nPart;
                        if (mPart > 0.0f) {
                            float ccPart = (cPart <= lu.cMemberHi) ? max(cPart, lu.cMemberLo) : lu.cThis;
                            float3 colPart = (part == 0) ? colF : colB;
                            sumNC  += w * mPart * ccPart;
                            sumRGB += w * mPart * boostSpecularBokeh(colPart, abs(ccPart), u);
                            sumM   += w * mPart;
                        }
                    }
                    continue;
                }
            }
            float nThis = layerRamp(lu.aThis, lu.bThis, coc);

            // Foreground bin: the share of this pixel covered by a NEARER occluder hides this bin's
            // content. Read it from the hidden-content fill (pull-push of this-or-farther foreground,
            // `layeredFgFillInit`), so the bin continues underneath the occluder and its semi-transparent
            // defocused edge reveals this bin instead of whatever lies behind all foreground. Without it
            // the bin ends one PSF radius inside the occluder, a hard step seen through the edge.
            // Only pixels entirely nearer than the bin's ramp are occluders: inside the ramp the rest of
            // the pixel belongs to the adjacent nearer bin (the same surface split between two bins) and
            // must stay unknown, as before, or a split object would lose opacity.
            if (filled && nThis <= 0.0f) {
                const float occ = 1.0f;
                uint2 fillCoord = (lu.fgFilled == 2u) ? (p - lu.tileOrigin) : p;
                float4 fcd = float4(fillCD0.read(fillCoord));
                float fgw = clamp(fcd.g, 0.0f, 1.0f);
                float bgw = clamp(fcd.a, 0.0f, 1.0f);
                // Use the fill where supported by solid foreground (centered near the 0.50 half-plane
                // boundary so mid-FG surfaces continue cleanly up to adjacent edges under nearer occluders,
                // while thin wires surrounded by background stay below 0.35 and fade to `bgKnown`).
                float g = smoothstep(0.35f, 0.70f, fgw);
                float bgKnown = occ * (1.0f - g) * smoothstep(0.50f, 0.85f, bgw);
                float mf = 0.0f, cf = 0.0f;
                if (g > 0.0f) {
                    cf = fcd.r / fgw;
                    mf = max(layerRamp(lu.aThis, lu.bThis, cf) - layerRamp(lu.aNext, lu.bNext, cf), 0.0f);
                }
                // Only filled MEMBERS of this bin are added (to M and N alike). Filled farther content
                // stays unknown like the occluder itself: counting it as known would thin this bin next
                // to every nearer neighbour, e.g. across a continuous surface split between bins.
                float mm = occ * g * mf;
                sumN += mm + bgKnown;
                if (mm > 0.0f) {
                    float ccf = (cf <= lu.cMemberHi) ? max(cf, lu.cMemberLo) : lu.cThis;
                    float3 colf = max(float3(fillRGB0.read(fillCoord).rgb), float3(0.0f)) / fgw;
                    sumNC  += mm * ccf;
                    sumRGB += mm * boostSpecularBokeh(colf, abs(ccf), u);
                    sumM   += mm;
                }
            }
            if (nThis <= 0.0f) continue;
            float m = max(nThis - layerRamp(lu.aNext, lu.bNext, coc), 0.0f);
            float cc = (coc <= lu.cMemberHi) ? max(coc, lu.cMemberLo) : lu.cThis;

            sumN  += nThis;
            if (m > 0.0f) {
                if (clean) {
                    float3 col = max(float3(cleanBgRGB0.read(p).rgb), float3(0.0f));
                    sumNC  += m * cc;
                    sumRGB += m * boostSpecularBokeh(col, abs(cc), u);
                    sumM   += m;
                } else {
                    // Use unmixed foreground RGB + soft optical alpha from `unmixUltraForeground`
                    // so boundary pixels (hair, leaves, fences) carry zero background color bleed.
                    float4 fgS = (fgOverride.a >= 0.0f) ? fgOverride : float4(srcLinearTex.read(p));
                    float fgAlpha = clamp(fgS.a, 0.0f, 1.0f);
                    float mEff = m * fgAlpha;
                    if (mEff > 0.0f) {
                        float3 col = max(fgS.rgb, float3(0.0f));
                        sumNC  += mEff * cc;
                        sumRGB += mEff * boostSpecularBokeh(col, abs(cc), u);
                        sumM   += mEff;
                    }
                }
            }
        }
    }

    float inv = 1.0f / max(count, 1.0f);
    float ccMean = (sumM > 1e-6f) ? (sumNC / sumM) : lu.cThis;
    layerColor.write(half4(half3(sumRGB * inv), half(sumM * inv)), gid);
    layerKnown.write(half4(half(sumN * inv), half(ccMean), 0.0h, 0.0h), gid);
}

// Layered Pass 2a & 2a-dilate: 2-pass fast 16x16 tile occupancy
// Pass A: threadgroup-collaborative reduce of 16x16 texels (1 read/texel total) into raw tile occupancy.
// Pass B: dilate raw tile occupancy by `ceil(windowRadius / 16)` tiles (tens of reads vs thousands).
kernel void layeredTileReduce(
    texture2d<half, access::read>  layerColor [[texture(0)]],
    texture2d<half, access::write> rawOcc     [[texture(1)]],
    constant LayerUniforms& lu                [[buffer(1)]],
    uint2 gid                                 [[thread_position_in_grid]],
    uint2 lid                                 [[thread_position_in_threadgroup]],
    uint2 tgId                                [[threadgroup_position_in_grid]]
) {
    threadgroup uint anyMember;
    if (lid.x == 0u && lid.y == 0u) anyMember = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gid.x < lu.levelSize.x && gid.y < lu.levelSize.y) {
        if (float(layerColor.read(gid).a) > 0.0f) {
            atomic_store_explicit((threadgroup atomic_uint*)&anyMember, 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid.x == 0u && lid.y == 0u) {
        uint tw = (lu.levelSize.x + 15u) / 16u;
        uint th = (lu.levelSize.y + 15u) / 16u;
        if (tgId.x < tw && tgId.y < th) {
            rawOcc.write(half4(half(anyMember != 0u ? 1.0f : 0.0f), 0.0h, 0.0h, 0.0h), tgId);
        }
    }
}

kernel void layeredTileOccupancy(
    texture2d<half, access::read>  rawOcc     [[texture(0)]],
    texture2d<half, access::write> occupancy  [[texture(1)]],
    constant LayerUniforms& lu                [[buffer(1)]],
    uint2 gid                                 [[thread_position_in_grid]]
) {
    uint tw = (lu.levelSize.x + 15u) / 16u;
    uint th = (lu.levelSize.y + 15u) / 16u;
    if (gid.x >= tw || gid.y >= th) return;

    int tr = (lu.windowRadius + 15) / 16;
    int tx0 = max(int(gid.x) - tr, 0);
    int ty0 = max(int(gid.y) - tr, 0);
    int tx1 = min(int(gid.x) + tr, int(tw) - 1);
    int ty1 = min(int(gid.y) + tr, int(th) - 1);

    float found = 0.0f;
    for (int y = ty0; y <= ty1 && found < 0.5f; ++y) {
        for (int x = tx0; x <= tx1; ++x) {
            if (float(rawOcc.read(uint2(x, y)).r) > 0.5f) { found = 1.0f; break; }
        }
    }
    occupancy.write(half4(half(found), 0.0h, 0.0h, 0.0h), gid);
}

// Layered Pass 2b: per-source lookups of one bin, so the dense scatter does not redo them for every tap:
//   tapDesc = (field t, defocus t, member PSF radius px, nominal-K PSF radius px),  tapIdx = (field i0, defocus i0)
kernel void layeredPrepareTaps(
    texture2d<half, access::read>   layerColor [[texture(0)]],
    texture2d<half, access::read>   layerKnown [[texture(1)]],
    texture2d<float, access::write> tapDesc    [[texture(2)]],
    texture2d<uint, access::write>  tapIdx     [[texture(3)]],
    constant BokehUniforms& u                  [[buffer(0)]],
    constant LayerUniforms& lu                 [[buffer(1)]],
    constant float* defocusAxis                [[buffer(2)]],
    constant float* fieldAxis                  [[buffer(3)]],
    constant float* activeHalfExtents          [[buffer(4)]],
    uint2 gid                                  [[thread_position_in_grid]]
) {
    if (gid.x >= lu.levelSize.x || gid.y >= lu.levelSize.y) return;
    float scale = lu.levelScale;
    float2 imgMid = float2(u.imageSize) * 0.5f;
    float halfDiagPx = 0.5f * length(float2(u.imageSize));

    float2 relQ = float2(lu.tileOrigin) + (float2(gid) + 0.5f) * scale - imgMid;
    float distQ = length(relQ);
    uint h0, h1;
    float th;
    findAxisBracket(fieldAxis, u.numField, clamp(distQ / max(halfDiagPx, 1.0f), 0.0f, 1.0f), h0, h1, th);

    float rPxK = layeredPSFRadius(activeHalfExtents, u, h0, h1, th, layeredPSFDefocus(defocusAxis, u, lu.cThis), scale);
    uint d0 = 0;
    float td = 0.0f;
    float rPx = 0.0f;
    if (float(layerColor.read(gid).a) > 0.0f) {
        LayerPSFDefocus df = layeredPSFDefocus(defocusAxis, u, float(layerKnown.read(gid).g));
        d0 = df.d0;
        td = df.td;
        rPx = layeredPSFRadius(activeHalfExtents, u, h0, h1, th, df, scale);
    }
    tapDesc.write(float4(th, td, rPx, rPxK), gid);
    tapIdx.write(uint4(h0, d0, 0u, 0u), gid);
}

// Layered Pass 2c: discrete mass of the bin's own PSF over the scatter window, per field node.
// `layeredScatter` recovers the known non-member mass N as the complement `mass - acc` instead of
// summing it tap by tap. Assuming `mass == 1` is wrong for small blurs: the sampled PSF of a ~3-5 px
// radius integrates to a few percent less (or more) than 1, so the interior of a solid surface reads as
// partly "known empty", its alpha drops below 1, and everything farther leaks through within the
// farther layer's blur radius (bright band inside the edge of a slightly defocused near object).
// One threadgroup per field node evaluates exactly the taps the scatter would (same window, split
// weights, centre term) at an interior texel. splitMode 2 (halo) writes, splitMode 1 (core) adds, so
// the core pass reads the combined mass of both passes; splitMode 0 writes.
constant uint kLayerMassThreads = 256;

kernel void layeredKernelMass(
    texture2d_array<half, access::sample> atlasMip [[texture(0)]],
    constant BokehUniforms& u                      [[buffer(0)]],
    constant LayerUniforms& lu                     [[buffer(1)]],
    constant float* defocusAxis                    [[buffer(2)]],
    constant float* fieldAxis                      [[buffer(3)]],
    constant float* activeHalfExtents              [[buffer(4)]],
    device float* kernelMass                       [[buffer(5)]],
    uint h                                         [[threadgroup_position_in_grid]],
    uint lid                                       [[thread_index_in_threadgroup]]
) {
    if (h >= u.numField) return;
    threadgroup float partial[kLayerMassThreads];

    float scale = lu.levelScale;
    float kernelHalf = 0.5f * float(atlasMip.get_width());
    float maxMip = float(atlasMip.get_num_mip_levels() - 1);
    float aberration = clamp(u.inFocusAberrationStrength, 0.0f, 1.0f);
    float sensorScale = clamp(u.imageCircleRadiusMM / 21.6333f, 0.25f, 2.0f);
    float sigmaKA = mix(aberration, 1.0f, smoothstep(0.0f, 0.080f * sensorScale, abs(lu.cThis)));
    LayerPSFDefocus dfK = layeredPSFDefocus(defocusAxis, u, lu.cThis);
    float rPxK = layeredPSFRadius(activeHalfExtents, u, h, h, 0.0f, dfK, scale);
    float2 radialUnit = float2(0.0f, 1.0f);

    int w = max(lu.windowRadius, 0);
    if (lu.splitMode == 1u) w = min(w, int(ceil(lu.rCoreOuterPx / scale)) + 1);
    int side = 2 * w + 1;
    int total = side * side;
    int w2 = w * w;

    float sum = 0.0f;
    for (int i = int(lid); i < total; i += int(kLayerMassThreads)) {
        int dx = i % side - w;
        int dy = i / side - w;
        int d2 = dx * dx + dy * dy;
        if (d2 > w2) continue;
        float wSplit = 1.0f;
        if (lu.splitMode != 0u) {
            float sm = smoothstep(lu.rCoreInnerPx, lu.rCoreOuterPx, sqrt(float(d2)) * scale);
            wSplit = (lu.splitMode == 2u) ? sm : (1.0f - sm);
            if (wSplit <= 1e-5f) continue;
        }
        float kA = sigmaKA * layeredPSFTap(
            atlasMip, u, h, h, 0.0f, dfK.d0, dfK.d1, dfK.td,
            rPxK, kernelHalf, maxMip, radialUnit, float2(-dx, -dy) * scale, scale
        ).a * wSplit;
        if (dx == 0 && dy == 0 && lu.splitMode != 2u) kA += 1.0f - sigmaKA;
        sum += kA;
    }
    partial[lid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = kLayerMassThreads / 2u; stride > 0u; stride >>= 1) {
        if (lid < stride) partial[lid] += partial[lid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        kernelMass[h] = (lu.splitMode == 1u) ? (kernelMass[h] + partial[0]) : partial[0];
    }
}

// Layered Pass 3: dense scatter of one bin (evaluated as a gather with each source's own PSF).
// Supports single-pass (`splitMode == 0`) and exact Core+Halo split (`splitMode == 2` low-res halo,
// followed by `splitMode == 1` full-res core combined with bilinearly sampled halo).
kernel void layeredScatter(
    texture2d<half, access::read>         layerColor [[texture(0)]],
    texture2d<half, access::read>         layerKnown [[texture(1)]],
    texture2d<half, access::read>         occupancy  [[texture(2)]],
    texture2d_array<half, access::sample> atlasMip   [[texture(3)]],
    texture2d<half, access::write>        layerOut   [[texture(4)]],
    texture2d<half, access::write>        layerNorm  [[texture(5)]],
    texture2d<float, access::read>        tapDesc    [[texture(6)]],
    texture2d<uint, access::read>         tapIdx     [[texture(7)]],
    texture2d<half, access::sample>       haloOut1   [[texture(8)]],
    texture2d<half, access::sample>       haloOut2   [[texture(9)]],
    constant BokehUniforms& u                        [[buffer(0)]],
    constant LayerUniforms& lu                       [[buffer(1)]],
    constant float* defocusAxis                      [[buffer(2)]],
    constant float* fieldAxis                        [[buffer(3)]],
    constant float* activeHalfExtents                [[buffer(4)]],
    device const float* kernelMass                   [[buffer(5)]],
    uint2 tid                                        [[thread_position_in_grid]]
) {
    uint2 gid = uint2(tid.x, tid.y + lu.rowOffset);
    if (gid.x >= lu.levelSize.x || gid.y >= lu.levelSize.y) return;

    float scale = lu.levelScale;
    bool qForeground = (lu.sourceIsCleanBg == 0u && lu.splitMode != 2u);
    float qMass = 1.0f;
    if (qForeground) {
        float2 rel = float2(lu.tileOrigin) + (float2(gid) + 0.5f) * scale - 0.5f * float2(u.imageSize);
        float f = clamp(length(rel) / max(0.5f * length(float2(u.imageSize)), 1.0f), 0.0f, 1.0f);
        uint h0, h1;
        float th;
        findAxisBracket(fieldAxis, u.numField, f, h0, h1, th);
        float mass = mix(kernelMass[h0], kernelMass[h1], th);
        qMass = (mass > 0.25f && mass < 4.0f) ? mass : 1.0f;
    }
    bool hasOcc = (float(occupancy.read(gid / 16u).r) >= 0.5f);

    float3 sumB = float3(0.0f);
    float3 sumMrgb = float3(0.0f);
    float sumM = 0.0f;
    float acc = 0.0f;
    float sumKnownSelf = 0.0f;

    if (lu.splitMode == 1u) {
        constexpr sampler linClamp(coord::normalized, address::clamp_to_edge, filter::linear);
        float haloS = max(lu.haloScale, 1.0f);
        float2 haloTexSize = float2(haloOut1.get_width(), haloOut1.get_height());
        float2 haloValidSize = ceil(float2(lu.tileSize) / haloS);
        float2 haloTexel = clamp((float2(gid) + 0.5f) * scale / haloS, float2(0.5f), max(haloValidSize - 0.5f, float2(0.5f)));
        float2 haloUV = haloTexel / haloTexSize;
        float4 h1 = float4(haloOut1.sample(linClamp, haloUV));
        float4 h2 = float4(haloOut2.sample(linClamp, haloUV));
        sumB    = max(h1.rgb, float3(0.0f));
        sumM    = max(h1.a, 0.0f);
        sumMrgb = max(h2.rgb, float3(0.0f));
        acc     = max(h2.a, 0.0f);
        if (!hasOcc && sumM <= 1e-6f) {
            layerOut.write(half4(0.0h), gid);
            layerNorm.write(half4(half(qForeground ? qMass : 0.0f), 0.0h, 0.0h, 0.0h), gid);
            return;
        }
    } else if (!hasOcc) {
        layerOut.write(half4(0.0h), gid);
        layerNorm.write(half4(half(qForeground ? qMass : 0.0f), 0.0h, 0.0h, 0.0h), gid);
        return;
    }

    float2 imgMid = float2(u.imageSize) * 0.5f;
    float halfDiagPx = 0.5f * length(float2(u.imageSize));
    float invHalfDiag = 1.0f / max(halfDiagPx, 1.0f);
    float kernelHalf = 0.5f * float(atlasMip.get_width());
    float maxMip = float(atlasMip.get_num_mip_levels() - 1);
    float aberration = clamp(u.inFocusAberrationStrength, 0.0f, 1.0f);

    int2 p = int2(gid);
    int2 lim = int2(lu.levelSize) - int2(1);
    int w = lu.windowRadius;
    bool needCoreScan = hasOcc || (lu.splitMode == 1u && sumM > 1e-6f);
    if (needCoreScan) {
        float2 pPx = float2(lu.tileOrigin) + (float2(gid) + 0.5f) * scale;
        float fieldP = length(pPx - imgMid) * invHalfDiag;
        float fieldSpan = float(w) * scale * invHalfDiag;
        float localExtMM = 0.0f;
        for (int fi = -1; fi <= 1; ++fi) {
            float fN = clamp(fieldP + float(fi) * fieldSpan, 0.0f, 1.0f);
            uint fh0, fh1;
            float fth;
            findAxisBracket(fieldAxis, u.numField, fN, fh0, fh1, fth);
            localExtMM = max(localExtMM, psfHalfExtentMM(defocusAxis, activeHalfExtents, u, fh0, fh1, fth, lu.cMemberLo));
            localExtMM = max(localExtMM, psfHalfExtentMM(defocusAxis, activeHalfExtents, u, fh0, fh1, fth, lu.cMemberHi));
            localExtMM = max(localExtMM, psfHalfExtentMM(defocusAxis, activeHalfExtents, u, fh0, fh1, fth, lu.cThis));
            for (uint di = 0; di < u.numDefocus; ++di) {
                float cNode = defocusAxis[di];
                if (cNode > lu.cMemberLo && cNode < lu.cMemberHi) {
                    float nodeExt = mix(activeHalfExtents[di * u.numField + fh0],
                                        activeHalfExtents[di * u.numField + fh1], fth);
                    localExtMM = max(localExtMM, nodeExt);
                }
            }
        }
        int wLocal = int(ceil(localExtMM * u.pxPerMM * 1.15f / scale)) + 1;
        w = min(w, max(wLocal, 1));
    }

    // Halo pass early-out when local PSF fits entirely inside the core radius
    if (lu.splitMode == 2u && float(w) * scale <= lu.rCoreInnerPx) {
        layerOut.write(half4(0.0h), gid);
        layerNorm.write(half4(0.0h), gid);
        return;
    }
    if (lu.splitMode == 1u) {
        w = min(w, int(ceil(lu.rCoreOuterPx / scale)) + 1);
    }
    int w2 = w * w;

    // Extend foreground samples across true frame edges in both core and halo.
    // Only the source lookup clamps. The tap keeps its full PSF offset.
    int2 lo = int2(0), hi = lim;
    if (lu.sourceIsCleanBg == 0u) {
        lo -= select(int2(0), int2(w), lu.tileOrigin == uint2(0));
        hi += select(int2(0), int2(w), lu.tileOrigin + lu.tileSize == u.imageSize);
    }

    // Core and halo use the same known-mass convention before their sums are combined.
    bool direct = lu.splitMode == 0u && w <= 6;
    float sensorScale = clamp(u.imageCircleRadiusMM / 21.6333f, 0.25f, 2.0f);
    float sigmaKA = mix(aberration, 1.0f, smoothstep(0.0f, 0.080f * sensorScale, abs(lu.cThis)));
    LayerPSFDefocus dfK = layeredPSFDefocus(defocusAxis, u, lu.cThis);

    // Integer squared radii bracketing the core/halo smoothstep (in texels of this level): below
    // `d2Inner` the smoothstep is exactly 0, at or above `d2Outer` exactly 1, so taps there skip the
    // sqrt/smoothstep (and the halo pass skips the zero-weight centre outright). Bit-identical.
    float invScale2 = 1.0f / (scale * scale);
    int d2Inner = (lu.splitMode != 0u) ? int(floor(lu.rCoreInnerPx * lu.rCoreInnerPx * invScale2)) - 1 : 0;
    int d2Outer = (lu.splitMode != 0u) ? int(ceil(lu.rCoreOuterPx * lu.rCoreOuterPx * invScale2)) + 1 : 0;

    if (needCoreScan) {
        for (int dy = -w; dy <= w; ++dy) {
            int qy = p.y + dy;
            bool rowInside = (qy >= lo.y && qy <= hi.y);
            // Exact integer bound of the disc row (|dx| <= dxMax  <=>  dx*dx + dy*dy <= w2).
            int rem = w2 - dy * dy;
            int dxMax = int(sqrt(float(rem)));
            while (dxMax * dxMax > rem) --dxMax;
            while ((dxMax + 1) * (dxMax + 1) <= rem) ++dxMax;
            for (int dx = -dxMax; dx <= dxMax; ++dx) {
                int d2 = dx * dx + dy * dy;

                float wSplit = 1.0f;
                if (lu.splitMode != 0u) {
                    float s;
                    if (d2 < d2Inner) {
                        s = 0.0f;
                    } else if (d2 >= d2Outer) {
                        s = 1.0f;
                    } else {
                        float rFullPx = sqrt(float(d2)) * scale;
                        s = smoothstep(lu.rCoreInnerPx, lu.rCoreOuterPx, rFullPx);
                    }
                    wSplit = (lu.splitMode == 2u) ? s : (1.0f - s);
                    if (wSplit <= 1e-5f) continue;
                }

                int qx = p.x + dx;
                bool inside = rowInside && (qx >= lo.x && qx <= hi.x);
                float4 c = float4(0.0f);
                float2 kn = float2(0.0f);
                uint2 q = uint2(clamp(int2(qx, qy), int2(0), lim));
                if (inside) {
                    c = float4(layerColor.read(q));
                    kn = float2(layerKnown.read(q).rg);
                }
                bool member = inside && (c.a > 0.0f);
                float rest = inside ? clamp(kn.x - c.a, 0.0f, 1.0f) : 0.0f;
                float need = direct ? rest : (1.0f - rest);
                bool wantK = need > 1e-4f;
                if (!member && !wantK) continue;

                bool isCenter = (dx == 0 && dy == 0) && (lu.splitMode != 2u);
                float cc = kn.y;
                float sigma = mix(aberration, 1.0f, smoothstep(0.0f, 0.140f * sensorScale, abs(cc)));
                float sigmaA = mix(aberration, 1.0f, smoothstep(0.0f, 0.080f * sensorScale, abs(cc)));
                bool evalM = member;
                bool evalK = wantK;

                float2 radialUnitQ = float2(0.0f, 1.0f);
                uint h0 = 0, h1 = 0;
                float th = 0.0f;
                float4 desc = float4(0.0f);
                uint dm0 = 0;
                if (evalM || evalK) {
                    float2 relQ = float2(lu.tileOrigin) + (float2(qx, qy) + 0.5f) * scale - imgMid;
                    float distQ2 = dot(relQ, relQ);
                    radialUnitQ = (distQ2 > 1e-6f) ? (relQ * rsqrt(distQ2)) : float2(0.0f, 1.0f);
                    if (inside) {
                        desc = tapDesc.read(q);
                        uint2 idx = tapIdx.read(q).xy;
                        th = desc.x;
                        h0 = idx.x;
                        h1 = (th > 0.0f) ? (h0 + 1u) : h0;
                        dm0 = idx.y;
                    } else {
                        float fieldNorm = clamp(sqrt(distQ2) * invHalfDiag, 0.0f, 1.0f);
                        findAxisBracket(fieldAxis, u.numField, fieldNorm, h0, h1, th);
                        desc.w = layeredPSFRadius(activeHalfExtents, u, h0, h1, th, dfK, scale);
                    }
                }
                float2 scatterVec = float2(-dx, -dy) * scale;

                float unscaledTapA = -1.0f;
                if (member) {
                    float4 wgt = float4(0.0f);
                    if (evalM) {
                        float td = desc.y;
                        float4 tapVal = layeredPSFTap(
                            atlasMip, u, h0, h1, th, dm0, (td > 0.0f) ? (dm0 + 1u) : dm0, td,
                            desc.z, kernelHalf, maxMip, radialUnitQ, scatterVec, scale
                        );
                        unscaledTapA = tapVal.a;
                        wgt = float4(sigma * tapVal.rgb, sigmaA * tapVal.a) * wSplit;
                    }
                    if (isCenter) wgt += float4(float3(1.0f - sigma), 1.0f - sigmaA);

                    sumB    += c.rgb * wgt.rgb;
                    sumMrgb += c.a * wgt.rgb;
                    sumM    += c.a * wgt.a;
                    sumKnownSelf += rest * wgt.a;
                }
                if (wantK) {
                    float kA = 0.0f;
                    if (evalK) {
                        if (unscaledTapA >= 0.0f && dm0 == dfK.d0 && abs(desc.y - dfK.td) < 1e-4f && abs(desc.z - desc.w) < 1e-3f) {
                            kA = sigmaKA * unscaledTapA * wSplit;
                        } else {
                            kA = sigmaKA * layeredPSFTap(
                                atlasMip, u, h0, h1, th, dfK.d0, dfK.d1, dfK.td,
                                desc.w, kernelHalf, maxMip, radialUnitQ, scatterVec, scale
                            ).a * wSplit;
                        }
                    }
                    if (isCenter) kA += 1.0f - sigmaKA;
                    acc += need * kA;
                }
            }
        }
    }

    if (lu.splitMode == 2u) {
        // Halo-only pass: store raw partial sums for bilinear combination in the full-res Core pass.
        layerOut.write(half4(half3(max(sumB, float3(0.0f))), half(max(sumM, 0.0f))), gid);
        layerNorm.write(half4(half3(max(sumMrgb, float3(0.0f))), half(max(acc, 0.0f))), gid);
        return;
    }

    float sumN = sumM;
    float kMass = 1.0f;
    if (!qForeground && sumM > 0.0f) {
        const float kSumTolerance = 0.015f;
        float2 pPxM = float2(lu.tileOrigin) + (float2(gid) + 0.5f) * scale;
        uint mh0, mh1;
        float mth;
        findAxisBracket(fieldAxis, u.numField, clamp(length(pPxM - imgMid) * invHalfDiag, 0.0f, 1.0f), mh0, mh1, mth);
        kMass = mix(kernelMass[mh0], kernelMass[mh1], mth);
        kMass = (kMass > 0.25f && kMass < 4.0f) ? kMass : 1.0f;
        if (direct) {
            sumN += acc;
        } else {
            // Known non-member mass = (discrete PSF mass over the window) - (mass of members + unknown),
            // with the mass taken from `layeredKernelMass` at this texel's field height (not 1).
            // Floor by `sumKnownSelf` (exact known non-member share of semi-transparent member pixels)
            // so `kSumTolerance` never collapses `sumN` down to `sumM` and amplifies tiny alpha to 1.0.
            float knownNonMember = max(kMass * (1.0f - kSumTolerance) - acc, 0.0f) / (1.0f - kSumTolerance);
            sumN += max(knownNonMember, sumKnownSelf);
        }
    }

    // Foreground bins normalise by the full discrete PSF mass `qMass`; background / in-focus bins keep
    // occlusion-aware `sumN` normalisation.
    float sumNFloor = (lu.sourceIsCleanBg == 0u) ? (lu.minKnownFraction * kMass) : 0.0f;
    float denomN = qForeground ? qMass : max(sumN, sumNFloor);
    float alpha = ((qForeground ? qMass : sumN) > 1e-6f) ? clamp(sumM / denomN, 0.0f, 1.0f) : 0.0f;
    float3 col = float3(
        (sumMrgb.r > 1e-7f) ? (sumB.r / sumMrgb.r) : 0.0f,
        (sumMrgb.g > 1e-7f) ? (sumB.g / sumMrgb.g) : 0.0f,
        (sumMrgb.b > 1e-7f) ? (sumB.b / sumMrgb.b) : 0.0f
    );
    float3 premulMono = max(col, float3(0.0f)) * alpha;
    // Preserve per-channel axial chromatic aberration (LoCA) on defocused silhouette fringes
    // where R/G/B PSF extents diverge, while keeping interior opaque regions strictly neutral.
    float3 premulChroma = ((qForeground ? qMass : sumN) > 1e-6f) ? max(sumB / denomN, float3(0.0f)) : float3(0.0f);
    float locaSilhouette = smoothstep(0.06f, 0.16f, abs(lu.cThis))
                         * (1.0f - smoothstep(0.92f, 0.995f, alpha));
    float3 premulOut = mix(premulMono, premulChroma, locaSilhouette);
    layerOut.write(half4(half3(premulOut), half(alpha)), gid);
    layerNorm.write(half4(half(qForeground ? denomN : sumN), 0.0h, 0.0h, 0.0h), gid);
}

inline float4 layeredReadLayer(texture2d<half, access::sample> layerOut, constant LayerUniforms& lu, uint2 p) {
    if (lu.levelShift == 0u) return float4(layerOut.read(p));
    constexpr sampler linClamp(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 texel = clamp((float2(p) + 0.5f) / lu.levelScale, float2(0.5f),
                         max(float2(lu.levelSize) - 0.5f, float2(0.5f)));
    return float4(layerOut.sample(linClamp, texel / float2(layerOut.get_width(), layerOut.get_height())));
}

kernel void layeredClearForegroundAccum(
    texture2d<half, access::write> fg [[texture(0)]],
    uint2 p [[thread_position_in_grid]]
) {
    if (p.x >= fg.get_width() || p.y >= fg.get_height()) return;
    fg.write(half4(0.0h), p);
}

// Layered Pass 4: accumulate background bins far-to-near (`over`, premultiplied) and foreground bins
// near-to-far by transmittance consumption.
kernel void layeredComposite(
    texture2d<half, access::sample>     layerOut [[texture(0)]],
    texture2d<half, access::read_write> accum    [[texture(1)]],
    constant BokehUniforms& u                    [[buffer(0)]],
    constant LayerUniforms& lu                   [[buffer(1)]],
    uint2 gid                                    [[thread_position_in_grid]]
) {
    if (gid.x >= lu.tileSize.x || gid.y >= lu.tileSize.y) return;

    constexpr sampler linClamp(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 layerTexSize = float2(layerOut.get_width(), layerOut.get_height());
    float2 layerTexel = clamp((float2(gid) + 0.5f) / lu.levelScale, float2(0.5f), max(float2(lu.levelSize) - 0.5f, float2(0.5f)));
    float2 uv = layerTexel / layerTexSize;
    float4 layer = (lu.levelShift == 0)
        ? float4(layerOut.read(gid))
        : float4(layerOut.sample(linClamp, uv));

    if (lu.sourceIsCleanBg == 0u) {
        float4 prev = float4(accum.read(gid));
        float rem = max(1.0f - prev.a, 0.0f);
        if (layer.a > 0.0f && rem > 0.0f) {
            float take = min(layer.a, rem);
            prev.rgb += layer.rgb * (take / layer.a);
            prev.a = min(prev.a + take, 1.0f);
            accum.write(half4(prev), gid);
        }
        return;
    }
    if (lu.isFirstComposite != 0) {
        accum.write(half4(layer), gid);
        return;
    }
    if (layer.a <= 0.0f) return;
    float4 prev = float4(accum.read(gid));
    accum.write(half4(layer + (1.0f - layer.a) * prev), gid);
}

// Layered Pass 5: combine foreground over background (when present), un-premultiply, then natural
// vignetting + glass transmission tint.
kernel void layeredResolve(
    texture2d<half, access::read>  accum        [[texture(0)]],
    texture2d<half, access::read>  srcLinearTex [[texture(1)]],
    texture2d<half, access::write> dstLinearTex [[texture(2)]],
    texture2d<half, access::read>  fgAccum      [[texture(3)]],
    constant uint& hasForeground                [[buffer(4)]],
    constant BokehUniforms& u                   [[buffer(0)]],
    constant float* fieldAxis                   [[buffer(1)]],
    constant float* activeRelFlux               [[buffer(2)]],
    constant TileResolveParams& rp              [[buffer(3)]],
    uint2 tid                                   [[thread_position_in_grid]]
) {
    if (tid.x >= rp.writeSize.x || tid.y >= rp.writeSize.y) return;
    uint2 localGid = rp.writeOffset + tid;
    uint2 fullGid  = rp.tileOrigin + localGid;
    if (fullGid.x >= u.imageSize.x || fullGid.y >= u.imageSize.y) return;

    float4 acc = float4(accum.read(localGid));
    if (hasForeground != 0u) {
        float4 fg = float4(fgAccum.read(localGid));
        acc = fg + (1.0f - fg.a) * acc;
    }
    float3 finalRGB = (acc.a > 1e-3f)
        ? (acc.rgb / acc.a)
        : max(float3(srcLinearTex.read(fullGid).rgb), float3(0.0f));

    if (u.vignettingStrength > 1e-4f || u.colorTransmissionStrength > 1e-4f) {
        uint h0 = 0, h1 = 0;
        float th = 0.0f;
        if (u.vignettingStrength > 1e-4f) {
            float2 rel = (float2(fullGid) + 0.5f) - float2(u.imageSize) * 0.5f;
            float fieldNorm = clamp(length(rel) / max(0.5f * length(float2(u.imageSize)), 1.0f), 0.0f, 1.0f);
            findAxisBracket(fieldAxis, u.numField, fieldNorm, h0, h1, th);
        }
        finalRGB = applyLensVignettingAndTint(finalRGB, activeRelFlux, h0, h1, th, u);
    }
    dstLinearTex.write(half4(half3(max(finalRGB, float3(0.0f))), half(1.0h)), fullGid);
}

// ============================================================================
// ULTRA — FOREGROUND COLOR UNMIXING & SOFT OPTICAL ALPHA MATTING
// ============================================================================
// Source smartphone lenses already softly blur close foreground silhouettes by r_src_px,
// optically premixing boundary pixels as I = alpha * F + (1 - alpha) * B.
// Running right after Pull-Push completes `cleanBgRGB0` (= B), this pass:
//   1. Inside detached FG boundaries: estimates soft optical alpha and strips background
//      contamination via regularized MAP unmixing toward clean interior foreground F_int
//      (explosion-proof, zero division-by-zero, exposure-invariant, protects thin wires).
//   2. Outside detached FG boundaries (only where `initCleanBackgroundLayer` stripped a
//      verified foreground fringe so I != B): recovers the matching outer soft foreground
//      skirt (F_int, alpha_skirt) to conserve optical mass integral(alpha) across the edge.
// Writes `(F_unmixed.rgb, fgAlpha)` into `unmixedFgTex` (reusing `bokehTemp`) and effective
// foreground CoC in mm into `fgEffCoCTex` (reusing `coarseDepth`) — zero extra VRAM.

// (estimateSourceBlurMM is defined above computeUltraRefinedDepthAndCoC)

inline float sampleCleanFgInterior(
    texture2d<half, access::read> srcLinearTex,
    texture2d<half, access::read> cocDepthTex,
    float2 originPx,
    float fgDepthM,
    float2 inwardDir,
    float mixR,
    int2 maxCoord,
    thread float3& outColor,
    thread float&  outStd
) {
    float2 tanDir = float2(-inwardDir.y, inwardDir.x);
    float2 rayDirs[3] = {
        inwardDir,
        normalize(inwardDir * 0.85f + tanDir * 0.52f),
        normalize(inwardDir * 0.85f - tanDir * 0.52f)
    };
    float steps[4] = {
        max(1.5f, mixR * 0.45f),
        max(2.5f, mixR * 0.85f),
        max(4.0f, mixR * 1.30f),
        max(5.5f, mixR * 1.80f)
    };
    int nbrStep = (mixR < 3.5f) ? 1 : 2;
    const int2 kOrtho[4] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1) };

    float3 sumRGB = float3(0.0f);
    float3 sumRGB2 = float3(0.0f);
    float sumW = 0.0f;

    for (int ri = 0; ri < 3; ++ri) {
        float rayWeight = (ri == 0) ? 1.0f : 0.65f;
        for (int si = 0; si < 4; ++si) {
            float dist = steps[si];
            int2 p = clamp(int2(round(originPx + rayDirs[ri] * dist)), int2(0), maxCoord);
            float2 pcd = float2(cocDepthTex.read(uint2(p)).rg);
            if (pcd.x >= -1e-4f || pcd.y > fgDepthM * 1.15f || pcd.y < fgDepthM * 0.65f) continue;

            // Score local interiorness so thin wires pick their clean centerline, never opposite edge
            float insideCnt = 0.0f;
            for (int ni = 0; ni < 4; ++ni) {
                int2 nb = clamp(p + kOrtho[ni] * nbrStep, int2(0), maxCoord);
                float2 ncd = float2(cocDepthTex.read(uint2(nb)).rg);
                if (ncd.x < -1e-4f && ncd.y <= fgDepthM * 1.15f && ncd.y >= fgDepthM * 0.65f) {
                    insideCnt += 0.25f;
                }
            }
            float w = rayWeight * (0.12f + insideCnt * insideCnt) * exp(-dist / max(mixR * 1.35f, 2.5f));
            float3 sc = max(float3(srcLinearTex.read(uint2(p)).rgb), float3(0.0f));
            sumRGB  += sc * w;
            sumRGB2 += (sc * sc) * w;
            sumW    += w;
        }
    }

    if (sumW > 1e-5f) {
        outColor = sumRGB / sumW;
        float3 varC = max(sumRGB2 / sumW - outColor * outColor, float3(0.0f));
        outStd = sqrt(varC.r + varC.g + varC.b);
    } else {
        outColor = float3(0.0f);
        outStd = 1.0f;
    }
    return sumW;
}

kernel void unmixUltraForeground(
    texture2d<half, access::read>       srcLinearTex   [[texture(0)]],
    texture2d<half, access::read>       cocDepthTex    [[texture(1)]],
    texture2d<half, access::read>       tileDilatedTex [[texture(2)]],
    texture2d<half, access::read>       cleanBgRGB0    [[texture(3)]],
    texture2d<half, access::write>      unmixedFgTex   [[texture(4)]],
    texture2d<half, access::read>       cleanBgCD0     [[texture(5)]],
    texture2d<half, access::read_write> edgeMatteFar   [[texture(6)]],
    constant BokehUniforms& u                          [[buffer(0)]],
    uint2 gid                                          [[thread_position_in_grid]]
) {
    if (gid.x >= u.imageSize.x || gid.y >= u.imageSize.y) return;

    float3 I = max(float3(srcLinearTex.read(gid).rgb), float3(0.0f));
    float2 cdP = float2(cocDepthTex.read(gid).rg);
    float cocP = cdP.x;
    float depthP = max(cdP.y, 0.05f);

    if (!hasSourceBlurBoundary(u)) {
        float3 fOut = I;
        float alphaOut = (cocP < -1e-4f) ? 1.0f : 0.0f;
        if (cocP < -1e-4f) {
            int2 maxCoord0 = int2(u.imageSize) - int2(1);
            const int2 kDirs8[8] = {
                int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1),
                int2(1, 1), int2(-1, 1), int2(1, -1), int2(-1, -1)
            };
            bool hasBgRim = false;
            float2 bgDirSum = float2(0.0f);
            for (int ri = 1; ri <= 2; ++ri) {
                for (int di = 0; di < 8; ++di) {
                    int2 q = clamp(int2(gid) + kDirs8[di] * ri, int2(0), maxCoord0);
                    float2 qcd = float2(cocDepthTex.read(uint2(q)).rg);
                    if (qcd.x >= -1e-4f && qcd.y >= depthP * 1.25f) {
                        hasBgRim = true;
                        bgDirSum += normalize(float2(kDirs8[di]));
                    }
                }
            }
            if (hasBgRim) {
                float2 inward = (length(bgDirSum) > 1e-4f) ? (-normalize(bgDirSum)) : float2(0.0f);
                float3 sumF = float3(0.0f);
                float3 sumF2 = float3(0.0f);
                float wF = 0.0f;
                for (int ri = 2; ri <= 3; ++ri) {
                    for (int di = 0; di < 8; ++di) {
                        float2 dir = normalize(float2(kDirs8[di]));
                        float dirW = (length(inward) > 0.5f) ? max(dot(dir, inward), 0.1f) : 1.0f;
                        int2 s = clamp(int2(gid) + kDirs8[di] * ri, int2(0), maxCoord0);
                        float2 scd = float2(cocDepthTex.read(uint2(s)).rg);
                        if (scd.x < -1e-4f && abs(scd.y - depthP) < 0.12f * depthP) {
                            float3 sc = max(float3(srcLinearTex.read(uint2(s)).rgb), float3(0.0f));
                            sumF  += sc * dirW;
                            sumF2 += (sc * sc) * dirW;
                            wF    += dirW;
                        }
                    }
                }
                if (wF > 0.5f) {
                    float3 F_int = sumF / wF;
                    float3 varF = max(sumF2 / wF - F_int * F_int, float3(0.0f));
                    float fgStd = sqrt(varF.r + varF.g + varF.b);
                    float3 B = max(float3(cleanBgRGB0.read(gid).rgb), float3(0.0f));
                    float3 dFB = F_int - B;
                    float sep = length(dFB);
                    if (sep > 0.12f && fgStd < 0.25f * sep) {
                        float t = dot(I - B, dFB) / max(dot(dFB, dFB), 1e-5f);
                        float3 proj = B + clamp(t, 0.0f, 1.0f) * dFB;
                        float perpErr = length(I - proj) / sep;
                        float conf = smoothstep(0.12f, 0.28f, sep)
                                   * (1.0f - smoothstep(0.06f, 0.18f, perpErr))
                                   * smoothstep(0.95f, 0.20f, t);
                        if (t > 0.05f && t < 0.92f && conf > 0.05f) {
                            alphaOut = mix(1.0f, clamp(t, 0.08f, 1.0f), conf * 0.85f);
                            fOut     = mix(I, F_int, conf * 0.85f);
                        }
                    }
                }
            }
        }
        unmixedFgTex.write(half4(half3(max(fOut, float3(0.0f))), half(alphaOut)), gid);
        return;
    }

    uint2 tileCoord = min(gid / 16u, u.tileGridSize - 1u);
    float4 tileInfo = float4(tileDilatedTex.read(tileCoord));
    if (tileInfo.x >= -1e-4f) {
        unmixedFgTex.write(half4(half3(I), 0.0h), gid);
        return;
    }

    int2 maxCoord = int2(u.imageSize) - int2(1);
    float maxMixCap = clamp(u.pxPerMM * 0.38f, 12.0f, 44.0f);
    const float3 kLumaW = float3(0.2126f, 0.7152f, 0.0722f);
    const float2 kDirs8[8] = {
        float2(1.0f, 0.0f), float2(-1.0f, 0.0f), float2(0.0f, 1.0f), float2(0.0f, -1.0f),
        float2(0.7071f, 0.7071f), float2(-0.7071f, 0.7071f), float2(0.7071f, -0.7071f), float2(-0.7071f, -0.7071f)
    };

    // ------------------------------------------------------------------------
    // CASE A: Inside the foreground depth mask (cocP < 0)
    // ------------------------------------------------------------------------
    if (cocP < -1e-4f) {
        float3 fOut = I;
        float alphaOut = 1.0f;

        // Upper-bound probe radius for finding a detached farther OR detached closer foreground surface
        float estRSrcFar = boundarySourceBlurMM(depthP, depthP * 2.5f, u) * u.pxPerMM;
        float estRSrcNear = (tileInfo.w > 0.05f && tileInfo.w < depthP * 0.82f)
            ? (boundarySourceBlurMM(tileInfo.w, depthP, u) * u.pxPerMM)
            : 0.0f;
        float probeMaxR = clamp(max(estRSrcFar, estRSrcNear) * 2.1f + 2.8f, 6.0f, maxMixCap);
        float kRadii[4] = {
            1.5f,
            max(3.2f, probeMaxR * 0.28f),
            max(6.5f, probeMaxR * 0.60f),
            probeMaxR
        };

        float minFarDist = 1e6f;
        float farDepth = depthP;
        float2 farDirSum = float2(0.0f);
        float farCount = 0.0f;
        float farIsBgCount = 0.0f;
        float farIsFgCount = 0.0f;

        float minNearDist = 1e6f;
        float nearDepth = depthP;
        int2  nearCoord = int2(gid);
        float2 nearDirSum = float2(0.0f);
        float nearCount = 0.0f;

        for (int ri = 0; ri < 4; ++ri) {
            float rad = kRadii[ri];
            for (int di = 0; di < 8; ++di) {
                int2 q = clamp(int2(round(float2(gid) + kDirs8[di] * rad)), int2(0), maxCoord);
                float2 qcd = float2(cocDepthTex.read(uint2(q)).rg);
                bool isDetachedFar = (qcd.y > depthP * 1.12f) || (qcd.x >= -1e-4f && qcd.y > depthP * 1.06f);
                if (isDetachedFar) {
                    farDirSum += kDirs8[di];
                    farCount += 1.0f;
                    if (qcd.x >= -1e-4f) farIsBgCount += 1.0f;
                    else farIsFgCount += 1.0f;
                    if (rad < minFarDist) {
                        minFarDist = rad;
                        farDepth = max(qcd.y, depthP * 1.06f);
                    }
                }
                bool isDetachedCloser = (qcd.x < -0.05f && qcd.y < depthP * 0.80f);
                if (isDetachedCloser) {
                    nearDirSum += kDirs8[di];
                    nearCount += 1.0f;
                    if (rad < minNearDist) {
                        minNearDist = rad;
                        nearDepth = max(qcd.y, 0.05f);
                        nearCoord = q;
                    }
                }
            }
        }

        // First: if P is a deeper foreground pixel (e.g. floor or mid-FG) sitting immediately outside a
        // detached CLOSER foreground (e.g. sofa or bag), strip the source lens's foreground smear BEFORE
        // layer splitting / in-layer compositing so P is never double-darkened or double-brightened!
        bool cleanedCloserSmear = false;
        if (nearCount > 0.0f) {
            float rSrcNearMM = boundarySourceBlurMM(nearDepth, depthP, u);
            float rSrcNearPx = rSrcNearMM * u.pxPerMM;
            float fringeR = clamp(rSrcNearPx * 2.35f + 3.00f, 3.5f, maxMixCap);
            float nDirLen = length(nearDirSum);
            float nDirConf = smoothstep(0.18f, 0.48f, nDirLen / nearCount);
            if (minNearDist < fringeR && nDirConf > 1e-3f && nDirLen > 1e-4f) {
                float2 towardNear = nearDirSum / nDirLen;
                float2 awayDir = -towardNear;
                float3 selfSum = float3(0.0f);
                float  awayDepthSum = 0.0f;
                float  awayCocSum = 0.0f;
                float  selfW = 0.0f;
                const float kMult[3] = { 1.15f, 1.55f, 2.00f };
                for (int t = 0; t < 3; ++t) {
                    int2 s = clamp(int2(round(float2(gid) + awayDir * (fringeR * kMult[t]))), int2(0), maxCoord);
                    float2 scd = float2(cocDepthTex.read(uint2(s)).rg);
                    if (scd.x >= -1e-4f) continue;
                    if (scd.y < depthP * 0.88f || scd.y > depthP * 1.38f) continue;
                    selfSum += max(float3(srcLinearTex.read(uint2(s)).rgb), float3(0.0f));
                    awayDepthSum += max(scd.y, 0.05f);
                    awayCocSum += scd.x * u.pxPerMM;
                    selfW += 1.0f;
                }
                if (selfW > 0.0f) {
                    float3 candSelf = selfSum / selfW;
                    float awayDepth = awayDepthSum / selfW;
                    float awayCocPx = awayCocSum / selfW;
                    float distMask = 1.0f - smoothstep(fringeR * 0.55f, fringeR * 1.05f, minNearDist);

                    // (a) Flying depth-ramp pixel pulled closer toward the nearer object
                    float depthRamp = smoothstep(1.08f, 1.24f, awayDepth / max(depthP, 0.05f))
                                    * smoothstep(0.8f, 3.0f, awayCocPx - cocP * u.pxPerMM);

                    // (b) Color-line source-blur contamination from the closer foreground
                    float colorContam = 0.0f;
                    float3 nearSum = max(float3(srcLinearTex.read(uint2(nearCoord)).rgb), float3(0.0f)) * 0.35f;
                    float  nearW = 0.35f;
                    const float kInMult[2] = { 0.55f, 1.05f };
                    for (int t = 0; t < 2; ++t) {
                        int2 fs = clamp(int2(round(float2(nearCoord) + towardNear * max(2.0f, fringeR * kInMult[t]))), int2(0), maxCoord);
                        float2 fcd = float2(cocDepthTex.read(uint2(fs)).rg);
                        if (fcd.x < -0.04f && fcd.y <= nearDepth * 1.16f && fcd.y >= nearDepth * 0.65f) {
                            nearSum += max(float3(srcLinearTex.read(uint2(fs)).rgb), float3(0.0f));
                            nearW += 1.0f;
                        }
                    }
                    float3 nearCol = nearSum / nearW;
                    float3 nearToSelf = candSelf - nearCol;
                    float span2 = dot(nearToSelf, nearToSelf);
                    float lumScale = max(max(dot(nearCol, kLumaW), dot(candSelf, kLumaW)), 0.03f);
                    float relContrast = sqrt(span2) / lumScale;
                    if (relContrast > 0.08f && span2 > 1e-5f) {
                        float proj = dot(I - nearCol, nearToSelf) / span2;
                        float3 predI = mix(nearCol, candSelf, clamp(proj, 0.0f, 1.0f));
                        float perpErr = length(I - predI) / max(sqrt(span2), 0.02f);
                        float lineConf = exp(-perpErr * perpErr * 5.0f);
                        float contrastConf = smoothstep(0.08f, 0.28f, relContrast);
                        float contam = smoothstep(0.95f, 0.68f, proj) * smoothstep(-0.18f, 0.05f, proj);
                        colorContam = contam * lineConf * contrastConf;
                    }

                    float rawClean = max(depthRamp, colorContam) * distMask * nDirConf;
                    float cleanW = smoothstep(0.06f, 0.46f, rawClean);
                    if (cleanW > 1e-3f) {
                        fOut = mix(I, candSelf, cleanW);
                        cleanedCloserSmear = true;
                    }
                }
            }
        }

        if (!cleanedCloserSmear && farCount > 0.0f) {
            float rSrcMM = boundarySourceBlurMM(depthP, farDepth, u);
            float rSrcPx = rSrcMM * u.pxPerMM;
            float mixR = clamp(rSrcPx * 2.00f + 2.50f, 2.50f, maxMixCap);
            float dirLen = length(farDirSum);
            float dirConf = smoothstep(0.18f, 0.52f, dirLen / farCount);

            if (minFarDist < mixR && dirConf > 1e-3f && dirLen > 1e-4f) {
                float2 farDir = farDirSum / dirLen;
                float2 inwardDir = -farDir;

                // Behind-surface color B: Pull-Push clean background for FG-over-BG,
                // or sampled clean deeper foreground for near-FG-over-mid-FG.
                float3 B = max(float3(cleanBgRGB0.read(gid).rgb), float3(0.0f));
                bool hasB = true;
                if (farIsFgCount > farIsBgCount) {
                    float3 midSum = float3(0.0f);
                    float midW = 0.0f;
                    const float kMidMult[3] = { 1.05f, 1.45f, 1.90f };
                    for (int t = 0; t < 3; ++t) {
                        int2 ms = clamp(int2(round(float2(gid) + farDir * max(2.0f, mixR * kMidMult[t]))), int2(0), maxCoord);
                        float2 mcd = float2(cocDepthTex.read(uint2(ms)).rg);
                        if (mcd.y > depthP * 1.12f && abs(mcd.y - farDepth) <= 0.20f * farDepth) {
                            midSum += max(float3(srcLinearTex.read(uint2(ms)).rgb), float3(0.0f));
                            midW += 1.0f;
                        }
                    }
                    if (midW > 0.0f) {
                        B = midSum / midW;
                    } else {
                        hasB = false;
                    }
                }

                float3 F_int = float3(0.0f);
                float fgIntStd = 0.0f;
                float fgIntW = sampleCleanFgInterior(srcLinearTex, cocDepthTex, float2(gid), depthP, inwardDir, mixR, maxCoord, F_int, fgIntStd);
                float fgIntConf = smoothstep(0.25f, 0.90f, fgIntW);

                if (hasB && fgIntConf > 1e-3f) {
                    float3 dFB = F_int - B;
                    float span2 = dot(dFB, dFB);
                    float span = sqrt(span2);
                    float lumScale = max(max(dot(F_int, kLumaW), dot(B, kLumaW)), 0.03f);
                    float relContrast = span / lumScale;
                    float contrastConf = smoothstep(0.10f, 0.34f, relContrast);
                    // Protect striped/highly-textured foregrounds from averaging toward F_int
                    float uniformConf = 1.0f - smoothstep(0.18f, 0.48f, fgIntStd / max(span, 0.02f));

                    if (contrastConf > 1e-3f && uniformConf > 1e-3f && span2 > 1e-5f) {
                        float alphaProj = dot(I - B, dFB) / span2;
                        if (alphaProj < 0.98f) {
                            float alphaClamped = clamp(alphaProj, 0.0f, 1.0f);
                            float3 predI = mix(B, F_int, alphaClamped);
                            float perpErr = length(I - predI) / max(span, 0.02f);
                            float lineConf = exp(-perpErr * perpErr * 6.0f);
                            float overshootConf = smoothstep(-0.35f, -0.05f, alphaProj);
                            float bandW = 1.0f - smoothstep(mixR * 0.35f, mixR, minFarDist);
                            float cocMask = smoothstep(0.015f, 0.075f, -cocP + rSrcMM);

                            float unmixConf = clamp(contrastConf * uniformConf * lineConf * overshootConf * bandW * dirConf * cocMask * fgIntConf, 0.0f, 1.0f);
                            if (unmixConf > 1e-3f) {
                                // Regularized MAP Color Unmixing: explosion-proof as alpha -> 0
                                float a = alphaClamped;
                                const float lambda = 0.16f;
                                float3 fMap = (a * (I - (1.0f - a) * B) + lambda * F_int) / (a * a + lambda);
                                float3 absDiff = abs(dFB);
                                float3 loBound = max(min(I, F_int) - 0.12f * absDiff, float3(0.0f));
                                float3 hiBound = max(I, F_int) + 0.15f * absDiff;
                                fMap = clamp(fMap, loBound, hiBound);

                                fOut = mix(I, fMap, unmixConf);
                                // Trim ONLY genuinely over-expanded rim pixels on uniform foregrounds
                                float rimGate = 1.0f - smoothstep(1.5f, max(3.0f, mixR * 0.45f), minFarDist);
                                float trimmedMask = smoothstep(0.06f, 0.28f, alphaClamped);
                                alphaOut = mix(1.0f, trimmedMask, unmixConf * rimGate);
                            }
                        }
                    }
                }
            }
        }

        unmixedFgTex.write(half4(half3(max(fOut, float3(0.0f))), half(clamp(alphaOut, 0.0f, 1.0f))), gid);
        return;
    }

    // Outside foreground mask (`cocP >= -1e-4f`): by default write clean inpainted background color
    // with alpha = 0 so Layer-k Pull-Push never synthesizes a darkened ghost layer.
    // When source-lens blur subtraction is active, check whether a detached defocused foreground
    // boundary bled an outer soft foreground skirt onto this pixel (`I = a*F + (1-a)*B`): if verified
    // by `cleanBgCD0` and color-line projection, recover `(F_int, alphaSkirt)` and store `nearFgCoC < 0`
    // in `edgeMatteFar` so `layeredBuildSource` routes only the soft skirt to foreground bins.
    float3 bgClean = max(float3(cleanBgRGB0.read(gid).rgb), float3(0.0f));
    float cFarExisting = float(edgeMatteFar.read(gid).r);
    if (cFarExisting <= 0.0f && u.sourceSensorCropFactor > 0.2f && u.sourceFNumber > 0.5f) {
        float4 bgCD = float4(cleanBgCD0.read(gid));
        // Only consider pixels near a foreground occluder (cleanBg validity reduced or adjacent FG)
        int2 maxCoord = int2(u.imageSize) - int2(1);
        const float2 kDirs8[8] = {
            float2(1.0f, 0.0f), float2(-1.0f, 0.0f), float2(0.0f, 1.0f), float2(0.0f, -1.0f),
            float2(0.7071f, 0.7071f), float2(-0.7071f, 0.7071f), float2(0.7071f, -0.7071f), float2(-0.7071f, -0.7071f)
        };
        const float kSkirtR[3] = { 1.5f, 3.5f, 6.5f };
        float minFgDist = 1e6f;
        float nearFgDepth = depthP;
        float nearFgCoC = 0.0f;
        float2 fgDirSum = float2(0.0f);
        float fgHitCount = 0.0f;
        for (int ri = 0; ri < 3; ++ri) {
            float rad = kSkirtR[ri];
            for (int di = 0; di < 8; ++di) {
                int2 q = clamp(int2(round(float2(gid) + kDirs8[di] * rad)), int2(0), maxCoord);
                float2 qcd = float2(cocDepthTex.read(uint2(q)).rg);
                if (qcd.x < -0.04f && qcd.y < depthP * 0.85f) {
                    fgDirSum += kDirs8[di];
                    fgHitCount += 1.0f;
                    if (rad < minFgDist) {
                        minFgDist = rad;
                        nearFgDepth = max(qcd.y, 0.05f);
                        nearFgCoC = qcd.x;
                    }
                }
            }
        }
        if (fgHitCount > 0.0f) {
            float rSrcPx = estimateSourceBlurMM(nearFgDepth, depthP, u) * u.pxPerMM;
            float skirtR = clamp(rSrcPx * 1.15f + 1.5f, 2.0f, 7.5f);
            float dirLen = length(fgDirSum);
            float dirConf = smoothstep(0.25f, 0.55f, dirLen / fgHitCount);
            if (minFgDist < skirtR && dirConf > 1e-3f && dirLen > 1e-4f && bgCD.a < 0.995f) {
                float2 intoFg = fgDirSum / dirLen;
                float3 fgIntSum = float3(0.0f);
                float fgIntW = 0.0f;
                float baseStep = max(minFgDist + 2.0f, rSrcPx * 0.75f + 2.0f);
                for (int si = 0; si < 3; ++si) {
                    float stepPx = baseStep + float(si) * 2.0f;
                    int2 qf = clamp(int2(round(float2(gid) + intoFg * stepPx)), int2(0), maxCoord);
                    float2 qfcd = float2(cocDepthTex.read(uint2(qf)).rg);
                    if (qfcd.x < -0.04f && abs(qfcd.y - nearFgDepth) < nearFgDepth * 0.25f) {
                        fgIntSum += max(float3(srcLinearTex.read(uint2(qf)).rgb), float3(0.0f));
                        fgIntW += 1.0f;
                    }
                }
                if (fgIntW >= 1.5f) {
                    float3 F_int = fgIntSum / fgIntW;
                    float3 diffFB = F_int - bgClean;
                    float fbSq = dot(diffFB, diffFB);
                    if (fbSq > 0.015f) {
                        float alphaRaw = dot(I - bgClean, diffFB) / fbSq;
                        float3 recon = bgClean + clamp(alphaRaw, 0.0f, 1.0f) * diffFB;
                        float3 resid = I - recon;
                        float residRatio = dot(resid, resid) / max(fbSq, 1e-4f);
                        float lineConf = 1.0f - smoothstep(0.04f, 0.14f, residRatio);
                        float distGate = 1.0f - smoothstep(1.0f, skirtR, minFgDist);
                        float alphaSkirt = clamp(alphaRaw, 0.0f, 0.85f) * lineConf * dirConf * distGate;
                        if (alphaSkirt > 0.03f) {
                            unmixedFgTex.write(half4(half3(F_int), half(alphaSkirt)), gid);
                            edgeMatteFar.write(half4(half(nearFgCoC), 0.0h, 0.0h, 0.0h), gid);
                            return;
                        }
                    }
                }
            }
        }
    }
    unmixedFgTex.write(half4(half3(bgClean), 0.0h), gid);
}


inline bool fgLayerInterval(device const float* bounds, uint k, thread float& lo, thread float& hi) {
    uint nB = uint(bounds[0]);
    if (k > nB) return false;
    hi = (k == 0) ? 0.0f : bounds[k];
    lo = (k == nB) ? -1e30f : bounds[k + 1];
    return true;
}

kernel void fgFillTop(
    texture2d<half, access::read_write> topRGB [[texture(0)]],
    texture2d<half, access::read_write> topCD  [[texture(1)]],
    constant BokehUniforms& u                  [[buffer(0)]],
    device const float* bounds                 [[buffer(1)]],
    constant uint& layerIndex                  [[buffer(2)]],
    uint2 gid                                  [[thread_position_in_grid]]
) {
    uint w = topRGB.get_width(), h = topRGB.get_height();
    bool inBounds = (gid.x < w && gid.y < h);
    uint idx = gid.y * w + gid.x;

    // Stage all top-level texels into threadgroup memory before writing so SIMDgroups never race.
    threadgroup float4 sRGB[64];
    threadgroup float4 sCD[64];
    if (inBounds && idx < 64u) {
        sRGB[idx] = float4(topRGB.read(gid));
        sCD[idx]  = float4(topCD.read(gid));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!inBounds || idx >= 64u) return;

    float lo, hi;
    if (!fgLayerInterval(bounds, layerIndex, lo, hi)) return;
    float3 accRGB = float3(0.0f);
    float accCAdd = 0.0f, accMask = 0.0f, accCSim = 0.0f, accW = 0.0f;
    uint total = min(w * h, 64u);
    for (uint i = 0u; i < total; ++i) {
        float4 r = sRGB[i];
        if (r.a <= 1e-5f) continue;
        float2 p = float2(float(i % w), float(i / w));
        float2 d = p - float2(gid);
        float wd = exp(-dot(d, d) * 0.25f);
        float4 cd = sCD[i];
        accRGB  += r.rgb * wd;
        accCAdd += cd.r * wd;
        accMask += cd.g * wd;
        accCSim += cd.a * wd;
        accW    += r.a * wd;
    }
    float3 outRGB = (accW > 1e-6f) ? accRGB / accW : float3(0.0f);
    float outCAdd = (accW > 1e-6f) ? accCAdd / accW : 0.0f;
    float outMask = (accW > 1e-6f) ? clamp(accMask / accW, 0.0f, 1.0f) : 0.0f;
    float outCSim = (accW > 1e-6f) ? accCSim / accW : 0.0f;
    topRGB.write(half4(half3(max(outRGB, float3(0.0f))), 1.0h), gid);
    topCD.write(half4(half(outCAdd), half(outMask), 1.0h, half(outCSim)), gid);
}

// Fills (1 - a) of each fine texel from the bilinear-upsampled coarser level; no clamping of the signed CoC.
kernel void fgFillPush(
    texture2d<half, access::sample>     coarseRGB [[texture(0)]],
    texture2d<half, access::sample>     coarseCD  [[texture(1)]],
    texture2d<half, access::read_write> fineRGB   [[texture(2)]],
    texture2d<half, access::read_write> fineCD    [[texture(3)]],
    constant BokehUniforms& u                     [[buffer(0)]],
    device const float* bounds                    [[buffer(1)]],
    constant uint& layerIndex                     [[buffer(2)]],
    uint2 gid                                     [[thread_position_in_grid]]
) {
    uint w = fineRGB.get_width(), h = fineRGB.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float lo, hi;
    if (!fgLayerInterval(bounds, layerIndex, lo, hi)) return;
    float4 fR = float4(fineRGB.read(gid));
    float4 fCD = float4(fineCD.read(gid));
    float a = clamp(fR.a, 0.0f, 1.0f);
    if (a < 0.9999f) {
        constexpr sampler linClamp(coord::normalized, address::clamp_to_edge, filter::linear);
        float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
        fR.rgb += (1.0f - a) * max(float3(coarseRGB.sample(linClamp, uv).rgb), float3(0.0f));
        float4 cCD = float4(coarseCD.sample(linClamp, uv));
        fCD.r += (1.0f - a) * cCD.r;
        fCD.g += (1.0f - a) * cCD.g;
        fCD.a += (1.0f - a) * cCD.a;
    }
    fineRGB.write(half4(half3(max(fR.rgb, float3(0.0f))), 1.0h), gid);
    fineCD.write(half4(half(fCD.r), half(clamp(fCD.g, 0.0f, 1.0f)), 1.0h, half(fCD.a)), gid);
}

struct PushRegionParams {
    uint2 regionOrigin;
    uint2 fineOrigin;
    uint2 fullFineSize;
    uint2 pad;
};

// `fgFillPush` restricted to a texel rectangle of the fine level (`rp.regionOrigin` + grid). The layered
// hidden-content fill only reads level 0 inside the current tile, so each push level only needs the
// tile's footprint (plus the bilinear margin the finer level samples); the result there is bit-identical.
// When `fineRGB`/`fineCD` is a tile-sized level-0 scratch, `rp.fineOrigin` shifts texture reads/writes
// while `gid` and `rp.fullFineSize` keep coarse UV sampling bit-identical to the full-image pyramid.
kernel void layeredFgFillPushRegion(
    texture2d<half, access::sample>     coarseRGB    [[texture(0)]],
    texture2d<half, access::sample>     coarseCD     [[texture(1)]],
    texture2d<half, access::read_write> fineRGB      [[texture(2)]],
    texture2d<half, access::read_write> fineCD       [[texture(3)]],
    constant BokehUniforms& u                        [[buffer(0)]],
    device const float* bounds                       [[buffer(1)]],
    constant uint& layerIndex                        [[buffer(2)]],
    constant PushRegionParams& rp                    [[buffer(3)]],
    uint2 tid                                        [[thread_position_in_grid]]
) {
    uint2 gid = tid + rp.regionOrigin;
    if (gid.x >= rp.fullFineSize.x || gid.y >= rp.fullFineSize.y) return;
    uint2 fineCoord = gid - rp.fineOrigin;
    if (fineCoord.x >= fineRGB.get_width() || fineCoord.y >= fineRGB.get_height()) return;
    float lo, hi;
    if (!fgLayerInterval(bounds, layerIndex, lo, hi)) return;
    float4 fR = float4(fineRGB.read(fineCoord));
    float4 fCD = float4(fineCD.read(fineCoord));
    float a = clamp(fR.a, 0.0f, 1.0f);
    if (a < 0.9999f) {
        constexpr sampler linClamp(coord::normalized, address::clamp_to_edge, filter::linear);
        float2 uv = (float2(gid) + 0.5f) / float2(float(rp.fullFineSize.x), float(rp.fullFineSize.y));
        fR.rgb += (1.0f - a) * max(float3(coarseRGB.sample(linClamp, uv).rgb), float3(0.0f));
        float4 cCD = float4(coarseCD.sample(linClamp, uv));
        fCD.r += (1.0f - a) * cCD.r;
        fCD.g += (1.0f - a) * cCD.g;
        fCD.a += (1.0f - a) * cCD.a;
    }
    fineRGB.write(half4(half3(max(fR.rgb, float3(0.0f))), 1.0h), fineCoord);
    fineCD.write(half4(half(fCD.r), half(clamp(fCD.g, 0.0f, 1.0f)), 1.0h, half(fCD.a)), fineCoord);
}

// Gather one foreground layer (members: filled cocAdd in (lo, hi]) and composite it OVER `accum`.
// Uses full physical simulated CoC (`cocSimMM`) for silhouette opacity & translucent veil so
// already-blurred smartphone foregrounds exhibit physically matching semi-transparent edge width,
// while keeping interior opaque foreground texture at `cocAddMM` (zero double-blurring!).
inline float4 sampleActivePSFBracket(
    texture2d_array<half, access::sample> activeAtlas,
    constant BokehUniforms& u,
    uint h0, uint h1, float th,
    uint d0, uint d1, float td,
    float rPx,
    float2 radialUnit,
    float2 scatterVecPx
) {
    float rBound = rPx * 1.4143f;
    if (abs(scatterVecPx.x) > rBound || abs(scatterVecPx.y) > rBound) {
        return float4(0.0f);
    }
    float invR = 1.0f / rPx;
    float uRad = ( scatterVecPx.x * radialUnit.x + scatterVecPx.y * radialUnit.y) * invR;
    float uTan = (-scatterVecPx.x * radialUnit.y + scatterVecPx.y * radialUnit.x) * invR;
    if (abs(uRad) > 1.0f || abs(uTan) > 1.0f) {
        return float4(0.0f);
    }
    float2 uv = float2(uTan * 0.5f + 0.5f, uRad * 0.5f + 0.5f);
    constexpr sampler psfSampler(coord::normalized, address::clamp_to_zero, filter::linear);
    return sampleActiveAtlas(activeAtlas, psfSampler, u.numField, d0, d1, td, h0, h1, th, uv);
}

// ============================================================================
// v3 PILLAR 1: HYBRID SPECULAR-SPLIT EXACT TILED SCATTER
// ============================================================================
// Splits sparse high-contrast specular / point-light highlights (`I = I_base + I_spec`)
// out of the diffuse mipmap gather and scatters `I_spec` deterministically at full Mip-0
// resolution through the exact lens PSF (zero mipmap rim blur, zero Monte Carlo noise,
// exact energy conservation, razor-sharp bokeh rim + exact axial chromatic aberration LoCA).

constant uint kMaxSpecularEntries = 262144u;
constant uint kSpecTileSize = 32u;

// `tileSpecData` layout (numTiles = grid.x * grid.y):
//   [0, n) entry count of each tile   [n, 2n) list offset   [2n, 3n) fill cursor   [3n, 4n) stored count
// stored < count only when the whole index buffer is full (the tile's list is then incomplete).
inline uint specTileBase(device const uint* tileSpecData, uint2 grid, uint tileIdx) {
    return tileSpecData[grid.x * grid.y + tileIdx];
}
inline uint specTileStored(device const uint* tileSpecData, uint2 grid, uint tileIdx) {
    return tileSpecData[3u * grid.x * grid.y + tileIdx];
}
inline bool specTileOverflowed(device const uint* tileSpecData, uint2 grid, uint tileIdx) {
    return specTileStored(tileSpecData, grid, tileIdx) < tileSpecData[tileIdx];
}

struct SpecularEntry {
    float2 posPx;      // (x + 0.5, y + 0.5)
    float  cocMM;      // signed physical CoC (mm): > 0 BG, < 0 FG
    float  depthM;     // metric depth (m)
    float4 energy;     // xyz = excess Linear Display P3 specular energy, w = rPsfPx (half-extent in px)
    float2 radialUnit; // precomputed normalized radial vector at source position
    uint   h0;         // precomputed field bracket index
    float  th;         // precomputed field bracket interpolation fraction
    float4 baseColAlpha; // stripped base color + alpha for race-free 2-pass specular removal (64B total)
};

kernel void clearSpecularState(
    device atomic_uint* specCount     [[buffer(0)]],
    device atomic_uint* tileSpecCount [[buffer(1)]],
    constant uint& numTiles           [[buffer(2)]],
    uint tid                          [[thread_position_in_grid]]
) {
    if (tid == 0u) {
        atomic_store_explicit(&specCount[0], 0u, memory_order_relaxed);
    }
    if (tid < numTiles) {
        atomic_store_explicit(&tileSpecCount[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&tileSpecCount[3u * numTiles + tid], 0u, memory_order_relaxed);
    }
}

// Populates 3 MTLDispatchThreadgroupsIndirectArguments slots (16 bytes each = 48 bytes total):
//   slot 0 (offset 0):  entry dispatches (TG=256)
//   slot 1 (offset 16): scanSpecularTiles (1 TG when total > 0, else 0)
//   slot 2 (offset 32): full-image scatter dispatches (TG=scatterTg, 0x0x1 when total == 0)
kernel void prepareSpecularIndirectDispatch(
    device const uint* specCount [[buffer(0)]],
    device uint* indirectArgs    [[buffer(1)]],
    constant uint2& imageSize    [[buffer(2)]],
    constant uint2& scatterTg    [[buffer(3)]],
    uint tid                     [[thread_position_in_grid]]
) {
    if (tid != 0u) return;
    uint total = min(specCount[0], kMaxSpecularEntries);
    // Slot 0: per-entry dispatches (width = ceil(total / 256))
    indirectArgs[0] = (total + 255u) / 256u;
    indirectArgs[1] = 1u;
    indirectArgs[2] = 1u;
    // Slot 1: scanSpecularTiles
    indirectArgs[4] = (total > 0u) ? 1u : 0u;
    indirectArgs[5] = 1u;
    indirectArgs[6] = 1u;
    // Slot 2: full-screen scatter (uses exact dispatch threadgroup size)
    if (total > 0u) {
        uint tgX = max(scatterTg.x, 1u);
        uint tgY = max(scatterTg.y, 1u);
        indirectArgs[8]  = (imageSize.x + tgX - 1u) / tgX;
        indirectArgs[9]  = (imageSize.y + tgY - 1u) / tgY;
        indirectArgs[10] = 1u;
    } else {
        indirectArgs[8]  = 0u;
        indirectArgs[9]  = 0u;
        indirectArgs[10] = 1u;
    }
}

// Pass 2 of race-free specular extraction: writes stripped baseColAlpha back to each extracted pixel.
// Dispatched indirectly via specIndirect slot 0 (0 threadgroups when specCount == 0).
kernel void stripExtractedSpecular(
    texture2d<half, access::write> targetTex [[texture(0)]],
    device const uint* specCount             [[buffer(0)]],
    device const SpecularEntry* specList     [[buffer(1)]],
    constant uint& isForeground              [[buffer(2)]],
    uint tid                                 [[thread_position_in_grid]]
) {
    uint total = min(specCount[0], kMaxSpecularEntries);
    if (tid >= total) return;
    SpecularEntry e = specList[tid];
    bool entryIsFg = (e.cocMM < 0.0f);
    if (entryIsFg != (isForeground != 0u)) return;
    uint2 p = uint2(e.posPx);
    if (p.x < targetTex.get_width() && p.y < targetTex.get_height()) {
        targetTex.write(half4(e.baseColAlpha), p);
    }
}

// Estimates exposure-invariant specular extraction thresholds from a 64x48 luminance grid:
//   specParams.x = minPeakC  (scales down on darkly exposed RAWs so dim point lights are still extracted)
//   specParams.y = minExcess (also raised deterministically when >48k bright sparkles would overflow 65536)
kernel void estimateSpecularThreshold(
    texture2d<half, access::read> srcTex      [[texture(0)]],
    texture2d<half, access::read> cocDepthTex [[texture(1)]],
    device float4* specParams                 [[buffer(0)]],
    constant uint2& imageSize                 [[buffer(1)]],
    uint tid                                  [[thread_position_in_threadgroup]]
) {
    // 64 log-luminance bins spanning [2^-8 (0.0039), 2^4 (16.0)] -> bin = (log2(v) + 8) * 5.333
    threadgroup atomic_uint lumHist[64];
    threadgroup atomic_uint peakHist[64];
    if (tid < 64u) {
        atomic_store_explicit(&lumHist[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&peakHist[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 256 threads x 48 samples = 12,288 samples (128x96 uniform grid across the frame)
    const uint kGridW = 128u;
    const uint kGridH = 96u;
    const uint kTotal = kGridW * kGridH;
    int2 maxC = int2(imageSize) - int2(1);

    for (uint s = tid; s < kTotal; s += 256u) {
        uint gx = s % kGridW;
        uint gy = s / kGridW;
        uint px = min((gx * imageSize.x + imageSize.x / 2u) / kGridW, imageSize.x - 1u);
        uint py = min((gy * imageSize.y + imageSize.y / 2u) / kGridH, imageSize.y - 1u);
        float3 col = max(float3(srcTex.read(uint2(px, py)).rgb), float3(0.0f));
        float lum = dot(col, float3(0.2126f, 0.7152f, 0.0722f));
        float lBinF = (log2(max(lum, 0.0039f)) + 8.0f) * (63.0f / 12.0f);
        uint lBin = uint(clamp(int(lBinF), 0, 63));
        atomic_fetch_add_explicit(&lumHist[lBin], 1u, memory_order_relaxed);

        // Only count genuinely defocused sparkle peaks into peakHist so sharp in-focus highlights
        // never raise minExcess and suppress defocused bokeh speculars (especially at 48MP).
        float coc = float(cocDepthTex.read(uint2(px, py)).r);
        if (abs(coc) >= 0.045f) {
            float3 ring = float3(0.0f);
            ring = max(ring, max(float3(srcTex.read(uint2(clamp(int2(px + 6, py), int2(0), maxC))).rgb), float3(0.0f)));
            ring = max(ring, max(float3(srcTex.read(uint2(clamp(int2(px - 6, py), int2(0), maxC))).rgb), float3(0.0f)));
            ring = max(ring, max(float3(srcTex.read(uint2(clamp(int2(px, py + 6), int2(0), maxC))).rgb), float3(0.0f)));
            ring = max(ring, max(float3(srcTex.read(uint2(clamp(int2(px, py - 6), int2(0), maxC))).rgb), float3(0.0f)));
            float3 baseCol = min(col, ring);
            float baseLum = dot(baseCol, float3(0.2126f, 0.7152f, 0.0722f));
            float3 exc = max(col - baseCol, float3(0.0f));
            float exMax = max(exc.r, max(exc.g, exc.b));
            if (exMax > baseLum * 2.0f && exMax > 0.10f) {
                float pBinF = (log2(max(exMax, 0.0039f)) + 8.0f) * (63.0f / 12.0f);
                uint pBin = uint(clamp(int(pBinF), 0, 63));
                atomic_fetch_add_explicit(&peakHist[pBin], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        // 75th percentile scene luminance for exposure-invariant baseline
        uint target75 = (kTotal * 75u) / 100u;
        uint acc = 0u;
        uint b75 = 32u;
        for (uint b = 0u; b < 64u; ++b) {
            acc += atomic_load_explicit(&lumHist[b], memory_order_relaxed);
            if (acc >= target75) { b75 = b; break; }
        }
        float refLum = exp2((float(b75) + 0.5f) * (12.0f / 63.0f) - 8.0f);
        float minPeakC  = clamp(refLum * 1.8f, 0.12f, 0.45f);
        float minExcess = clamp(refLum * 3.4f, 0.22f, 0.85f);

        // Deterministic brightest-first cap: if estimated specular count exceeds 48,000, raise minExcess
        // so the brightest ~48,000 peaks are selected deterministically without overflowing 65,536.
        float totalPx = max(float(imageSize.x) * float(imageSize.y), 1.0f);
        float maxFrac = 48000.0f / totalPx;
        uint maxSampleHits = max(uint(floor(maxFrac * float(kTotal))), 1u);
        uint highAcc = 0u;
        for (int b = 63; b >= 0; --b) {
            highAcc += atomic_load_explicit(&peakHist[b], memory_order_relaxed);
            if (highAcc > maxSampleHits) {
                float capExcess = exp2((float(b) + 1.0f) * (12.0f / 63.0f) - 8.0f);
                minExcess = max(minExcess, capExcess);
                break;
            }
        }
        specParams[0] = float4(minPeakC, minExcess, refLum, 0.0f);
    }
}

// Extract sparse defocused background specular peaks from `cleanBgRGB0` (read-only; stripped in pass 2).
inline float ntGate(float radius, float diagonal) {
    float r = radius * (5040.0f / diagonal);
    return smoothstep(3.0f, 6.0f, r) * (1 - smoothstep(60.0f, 68.0f, r));
}

kernel void extractBgSpecularHighlights(
    texture2d<half, access::read>       cleanBgRGB0 [[texture(0)]],
    texture2d<half, access::read>       cleanBgCD0  [[texture(1)]],
    constant BokehUniforms& u                       [[buffer(0)]],
    constant float* defocusAxis                     [[buffer(1)]],
    constant float* fieldAxis                       [[buffer(2)]],
    constant float* activeHalfExtents               [[buffer(3)]],
    device atomic_uint* specCount                   [[buffer(4)]],
    device SpecularEntry* specList                  [[buffer(5)]],
    constant float* focusMetersBuf                  [[buffer(6)]],
    device const float4* specParams                 [[buffer(7)]],
    constant float& redrawScale [[buffer(8)]],
    uint2 gid                                       [[thread_position_in_grid]]
) {
    if (gid.x >= u.imageSize.x || gid.y >= u.imageSize.y) return;
    float2 cd = float2(cleanBgCD0.read(gid).rg);
    float bgCoc = cd.x;
    if (bgCoc < 0.045f) return;
    float bgDepth = 1.0f / max(cd.y, 0.01f);
    EffectiveFocusSample ef = resolveEffectiveFocus(bgDepth, u, focusMetersBuf);
    float focusM = ef.focusM;
    float rSrcPx = estimateSourceBlurMM(bgDepth, focusM, u) * u.pxPerMM;

    float4 sp = specParams[0];
    float minPeakC = (sp.x > 1e-4f) ? sp.x : 0.45f;
    float minExcess = (sp.y > 1e-4f) ? sp.y : 0.85f;

    float3 centerColor = max(float3(cleanBgRGB0.read(gid).rgb), float3(0.0f));
    float cMax = max(centerColor.r, max(centerColor.g, centerColor.b));
    if (cMax < minPeakC) return;

    int2 maxCoord = int2(u.imageSize) - int2(1);
    const int2 kDirs8[8] = {
        int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1),
        int2(1, 1), int2(-1, 1), int2(1, -1), int2(-1, -1)
    };
    int rOuter = clamp(int(round(max(12.0f, u.pxPerMM * 0.22f) + rSrcPx * 1.4f)), 12, 28);
    int rOuterDiag = int(round(float(rOuter) * 0.7071f));
    float3 maxRing6 = float3(0.0f);
    // Outer ring uses the plain maximum: the 3rd-largest variant (`thirdLargest8f`) let a bright
    // background edge pass as a specular peak and regressed GT S9 (MAE 0.00418 -> 0.00426) and the
    // Layered 2x2 tile parity.
    float3 maxRingOuter = float3(0.0f);
    for (int di = 0; di < 8; ++di) {
        int step6 = (di < 4) ? 6 : 4;
        int2 q6 = clamp(int2(gid) + kDirs8[di] * step6, int2(0), maxCoord);
        maxRing6 = max(maxRing6, max(float3(cleanBgRGB0.read(uint2(q6)).rgb), float3(0.0f)));

        int stepOut = (di < 4) ? rOuter : rOuterDiag;
        int2 qOut = clamp(int2(gid) + kDirs8[di] * stepOut, int2(0), maxCoord);
        maxRingOuter = max(maxRingOuter, max(float3(cleanBgRGB0.read(uint2(qOut)).rgb), float3(0.0f)));
    }
    float3 maxRing = min(maxRing6, maxRingOuter);

    float3 baseCol = min(centerColor, maxRing);
    float3 excess = max(centerColor - baseCol, float3(0.0f));
    float exMax = max(excess.r, max(excess.g, excess.b));
    float baseLum = dot(baseCol, float3(0.2126f, 0.7152f, 0.0722f));
    if (exMax <= max(minExcess, baseLum * 2.0f)) return;

    float share = ntGate(redrawScale * (1 / focusM - cd.y), length(float2(u.imageSize)));
    if (share == 1) return;
    if (share > 0) {
        excess *= 1 - share;
        baseCol = centerColor - excess;
    }
    uint idx = atomic_fetch_add_explicit(&specCount[0], 1u, memory_order_relaxed);
    if (idx >= kMaxSpecularEntries) return;

    float2 imgF = float2(u.imageSize);
    float2 centerPx = float2(gid) + 0.5f;
    float2 relQ = centerPx - imgF * 0.5f;
    float distQ = length(relQ);
    float2 radialUnitQ = (distQ > 1e-3f) ? (relQ / distQ) : float2(0.0f, 1.0f);
    float fieldNorm = clamp(distQ / max(0.5f * length(imgF), 1.0f), 0.0f, 1.0f);
    uint h0, h1;
    float th;
    findAxisBracket(fieldAxis, u.numField, fieldNorm, h0, h1, th);
    float cocScatterBound = (u.subtractSourceLensBlur == 1u)
        ? clamp(ef.rawCoC, bgCoc, u.maxCoCRadiusMM)
        : bgCoc;
    float rPsfPx = clamp(max(psfHalfExtentMM(defocusAxis, activeHalfExtents, u, h0, h1, th, cocScatterBound) * u.pxPerMM,
                             rSrcPx + 2.0f),
                         1.0f, max(u.maxSearchRadiusPx, 16.0f));

    float effBoostThresh = min(u.highlightBoostThreshold, max(0.35f, minPeakC * 1.15f));
    float3 boostedTotal = boostSpecularBokehAdaptive(centerColor, bgCoc, effBoostThresh, u);
    float3 boostedBase  = boostSpecularBokehAdaptive(baseCol, bgCoc, effBoostThresh, u);
    float3 specEnergy   = max(boostedTotal - boostedBase, excess);

    SpecularEntry e;
    e.posPx = centerPx;
    e.cocMM = bgCoc;
    e.depthM = bgDepth;
    e.energy = float4(specEnergy, rPsfPx);
    e.radialUnit = radialUnitQ;
    e.h0 = h0;
    e.th = th;
    e.baseColAlpha = float4(baseCol, 1.0f);
    specList[idx] = e;
}

// Extract sparse defocused foreground specular peaks from `unmixedFgTex` (read-only; stripped in pass 2).
kernel void extractFgSpecularHighlights(
    texture2d<half, access::read>       unmixedFgTex [[texture(0)]],
    texture2d<half, access::read>       cocDepthTex  [[texture(1)]],
    constant BokehUniforms& u                        [[buffer(0)]],
    constant float* defocusAxis                      [[buffer(1)]],
    constant float* fieldAxis                        [[buffer(2)]],
    constant float* activeHalfExtents                [[buffer(3)]],
    constant float* focusMetersBuf                   [[buffer(4)]],
    device atomic_uint* specCount                    [[buffer(5)]],
    device SpecularEntry* specList                   [[buffer(6)]],
    constant uint& layeredCoC                        [[buffer(7)]],
    device const float4* specParams                  [[buffer(8)]],
    uint2 gid                                        [[thread_position_in_grid]]
) {
    if (gid.x >= u.imageSize.x || gid.y >= u.imageSize.y) return;
    float2 cd = float2(cocDepthTex.read(gid).rg);
    float fgCoc = cd.x;
    if (fgCoc > -0.045f) return;
    float fgDepth = max(cd.y, 0.05f);
    EffectiveFocusSample ef = resolveEffectiveFocus(fgDepth, u, focusMetersBuf);
    float focusM = ef.focusM;
    float rSrcPx = estimateSourceBlurMM(fgDepth, focusM, u) * u.pxPerMM;

    float4 sp = specParams[0];
    float minPeakC = (sp.x > 1e-4f) ? sp.x : 0.45f;
    float minExcess = (sp.y > 1e-4f) ? sp.y : 0.85f;

    float4 fgSample = float4(unmixedFgTex.read(gid));
    float3 centerColor = max(fgSample.rgb, float3(0.0f));
    float fgMask = clamp(fgSample.a, 0.0f, 1.0f);
    if (fgMask <= 0.05f) return;
    float cMax = max(centerColor.r, max(centerColor.g, centerColor.b));
    if (cMax < minPeakC) return;

    int2 maxCoord = int2(u.imageSize) - int2(1);
    const int2 kDirs8[8] = {
        int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1),
        int2(1, 1), int2(-1, 1), int2(1, -1), int2(-1, -1)
    };
    int rOuter = clamp(int(round(max(12.0f, u.pxPerMM * 0.22f) + rSrcPx * 1.4f)), 12, 28);
    int rOuterDiag = int(round(float(rOuter) * 0.7071f));
    float3 maxRing6 = float3(0.0f);
    float3 maxRingOuter = float3(0.0f);   // plain maximum (see extractBgSpecularHighlights)
    for (int di = 0; di < 8; ++di) {
        int step6 = (di < 4) ? 6 : 4;
        int2 q6 = clamp(int2(gid) + kDirs8[di] * step6, int2(0), maxCoord);
        maxRing6 = max(maxRing6, max(float3(unmixedFgTex.read(uint2(q6)).rgb), float3(0.0f)));

        int stepOut = (di < 4) ? rOuter : rOuterDiag;
        int2 qOut = clamp(int2(gid) + kDirs8[di] * stepOut, int2(0), maxCoord);
        maxRingOuter = max(maxRingOuter, max(float3(unmixedFgTex.read(uint2(qOut)).rgb), float3(0.0f)));
    }
    float3 maxRing = min(maxRing6, maxRingOuter);

    float3 baseCol = min(centerColor, maxRing);
    float3 excess = max(centerColor - baseCol, float3(0.0f));
    float exMax = max(excess.r, max(excess.g, excess.b));
    float baseLum = dot(baseCol, float3(0.2126f, 0.7152f, 0.0722f));
    if (exMax <= max(minExcess, baseLum * 2.0f)) return;

    uint idx = atomic_fetch_add_explicit(&specCount[0], 1u, memory_order_relaxed);
    if (idx >= kMaxSpecularEntries) return;

    float rawSim = ef.rawCoC;
    float cSim = min(fgCoc, clamp(rawSim, -u.maxCoCRadiusMM, 0.0f));
    float cBall = (layeredCoC != 0u) ? fgCoc : cSim;

    float2 imgF = float2(u.imageSize);
    float2 centerPx = float2(gid) + 0.5f;
    float2 relQ = centerPx - imgF * 0.5f;
    float distQ = length(relQ);
    float2 radialUnitQ = (distQ > 1e-3f) ? (relQ / distQ) : float2(0.0f, 1.0f);
    float fieldNorm = clamp(distQ / max(0.5f * length(imgF), 1.0f), 0.0f, 1.0f);
    uint h0, h1;
    float th;
    findAxisBracket(fieldAxis, u.numField, fieldNorm, h0, h1, th);
    float rPsfPx = clamp(max(psfHalfExtentMM(defocusAxis, activeHalfExtents, u, h0, h1, th, cSim) * u.pxPerMM,
                             rSrcPx + 2.0f),
                         1.0f, max(u.maxSearchRadiusPx, 16.0f));

    float effBoostThresh = min(u.highlightBoostThreshold, max(0.35f, minPeakC * 1.15f));
    float3 boostedTotal = boostSpecularBokehAdaptive(centerColor, -cBall, effBoostThresh, u);
    float3 boostedBase  = boostSpecularBokehAdaptive(baseCol, -cBall, effBoostThresh, u);
    float3 specEnergy   = max(boostedTotal - boostedBase, excess) * fgMask;

    SpecularEntry e;
    e.posPx = centerPx;
    e.cocMM = cBall;
    e.depthM = fgDepth;
    e.energy = float4(specEnergy, rPsfPx);
    e.radialUnit = radialUnitQ;
    e.h0 = h0;
    e.th = th;
    e.baseColAlpha = float4(baseCol, fgMask);
    specList[idx] = e;
}

// Bin every extracted specular entry into all overlapped 32x32 screen tiles.
// Tile lists of the specular entries, in three passes:
//   countSpecularTiles (entries per tile) -> scanSpecularTiles (offsets) -> binSpecularToTiles (fill).
inline void specFootprintTiles(SpecularEntry e, uint2 grid, thread int& tx0, thread int& ty0, thread int& tx1, thread int& ty1) {
    float r = e.energy.w * 1.4143f + 1.0f;
    tx0 = max(int(floor((e.posPx.x - r) / float(kSpecTileSize))), 0);
    ty0 = max(int(floor((e.posPx.y - r) / float(kSpecTileSize))), 0);
    tx1 = min(int(floor((e.posPx.x + r) / float(kSpecTileSize))), int(grid.x) - 1);
    ty1 = min(int(floor((e.posPx.y + r) / float(kSpecTileSize))), int(grid.y) - 1);
}

kernel void countSpecularTiles(
    device const uint* specCount       [[buffer(0)]],
    device const SpecularEntry* list   [[buffer(1)]],
    device atomic_uint* tileSpecData   [[buffer(2)]],
    constant uint2& specTileGrid       [[buffer(4)]],
    uint tid                           [[thread_position_in_grid]]
) {
    uint total = min(specCount[0], kMaxSpecularEntries);
    if (tid >= total) return;
    int tx0, ty0, tx1, ty1;
    specFootprintTiles(list[tid], specTileGrid, tx0, ty0, tx1, ty1);
    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            atomic_fetch_add_explicit(&tileSpecData[uint(ty) * specTileGrid.x + uint(tx)], 1u, memory_order_relaxed);
        }
    }
}

// One threadgroup: exclusive prefix sum of the tile counts into list offsets.
kernel void scanSpecularTiles(
    device uint* tileSpecData          [[buffer(0)]],
    constant uint2& specTileGrid       [[buffer(1)]],
    constant uint& capacity            [[buffer(2)]],
    uint lid                           [[thread_index_in_threadgroup]],
    uint tgSize                        [[threads_per_threadgroup]]
) {
    threadgroup uint partial[1024];
    uint n = specTileGrid.x * specTileGrid.y;
    uint chunk = (n + tgSize - 1u) / tgSize;
    uint b = min(lid * chunk, n);
    uint e = min(b + chunk, n);
    uint sum = 0u;
    for (uint i = b; i < e; ++i) sum += tileSpecData[i];
    partial[lid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 1u; off < tgSize; off <<= 1u) {
        uint v = (lid >= off) ? partial[lid - off] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        partial[lid] += v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint run = partial[lid] - sum;
    for (uint i = b; i < e; ++i) {
        uint c = tileSpecData[i];
        tileSpecData[n + i] = run;
        tileSpecData[2u * n + i] = 0u;
        tileSpecData[3u * n + i] = (run >= capacity) ? 0u : min(c, capacity - run);
        run += c;
    }
}

kernel void binSpecularToTiles(
    device const uint* specCount       [[buffer(0)]],
    device const SpecularEntry* list   [[buffer(1)]],
    device atomic_uint* tileSpecData   [[buffer(2)]],
    device uint* tileSpecIndices       [[buffer(3)]],
    constant uint2& specTileGrid       [[buffer(4)]],
    uint tid                           [[thread_position_in_grid]]
) {
    uint total = min(specCount[0], kMaxSpecularEntries);
    if (tid >= total) return;
    uint n = specTileGrid.x * specTileGrid.y;
    int tx0, ty0, tx1, ty1;
    specFootprintTiles(list[tid], specTileGrid, tx0, ty0, tx1, ty1);
    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            uint tileIdx = uint(ty) * specTileGrid.x + uint(tx);
            uint slot = atomic_fetch_add_explicit(&tileSpecData[2u * n + tileIdx], 1u, memory_order_relaxed);
            uint stored = atomic_load_explicit(&tileSpecData[3u * n + tileIdx], memory_order_relaxed);
            if (slot < stored) {
                uint base = atomic_load_explicit(&tileSpecData[n + tileIdx], memory_order_relaxed);
                tileSpecIndices[base + slot] = tid;
            }
        }
    }
}

// ============================================================================
// LAYERED — SPECULAR SPLIT (point lights of each depth bin scattered at full resolution)
// ============================================================================
// Layered specular split, step 0: writable copy of the image for the foreground bins, (I, 1) on
// foreground pixels and (I, 0) elsewhere, so foreground point lights can be pulled out in place
// (`extractFgSpecularHighlights` with `layeredCoC = 1`).
// Layered foreground hidden-content fill, level 0 of the pull-push pyramid for one foreground bin:
// seeds are this-or-farther pixels (n_k); foreground ones carry colour and CoC, background ones only
// block (weight without foreground share), so holes surrounded by background stay transparent.
//   fillRGB0 = (rgb * n * fg, n),  fillCD0 = (coc * n * fg, n * fg, n, 0)
// `pullCleanBackgroundLevel` / `fgFillTop` / `fgFillPush` (shared with Ultra) complete the pyramid.
kernel void layeredFgFillInit(
    texture2d<half, access::read>  fgSource    [[texture(0)]],
    texture2d<half, access::read>  cocDepthTex [[texture(1)]],
    texture2d<half, access::write> fillRGB0    [[texture(2)]],
    texture2d<half, access::write> fillCD0     [[texture(3)]],
    constant BokehUniforms& u                  [[buffer(0)]],
    constant LayerUniforms& lu                 [[buffer(1)]],
    constant uint2& srcOrigin                  [[buffer(2)]],
    uint2 tid                                  [[thread_position_in_grid]]
) {
    uint2 gid = tid + srcOrigin;
    if (gid.x >= u.imageSize.x || gid.y >= u.imageSize.y) return;
    if (tid.x >= fillRGB0.get_width() || tid.y >= fillRGB0.get_height()) return;
    float coc = float(cocDepthTex.read(gid).r);
    float4 fgS = float4(fgSource.read(gid));
    float fgAlpha = clamp(fgS.a, 0.0f, 1.0f);
    float n = layerRamp(lu.aThis, lu.bThis, coc);
    // Binary seed weight so a mid-foreground surface split across two bins (0 < n < 1) votes with
    // equal weight against adjacent background/in-focus blocking seeds (n == 1); `layeredBuildSource`
    // still recomputes the exact bin membership `mf` from the propagated `coc`.
    float seedN = (n > 0.0f) ? 1.0f : 0.0f;
    float w = (coc < -kLayerFgEps) ? (seedN * fgAlpha) : 0.0f;
    // Seeds near a nearer occluder (8 directions, 1..maxRimR px):
    //  * detached occluder (depth jump): the seed is a mixed / flying-ramp pixel at the jump and becomes
    //    a hole, so only solid surface continues underneath the occluder (takes precedence over `attached`
    //    so a 1-2 px depth transition ramp never turns a detached boundary into a blocking wall);
    //  * attached occluder (CoC changes smoothly, e.g. a box's front face continuing into its top face):
    //    this surface does not continue behind it, so the seed only blocks (known, no foreground).
    if (w > 0.0f) {
        int2 maxCoord = int2(u.imageSize) - int2(1);
        const float2 kDirs8[8] = {
            float2(1.0f, 0.0f), float2(-1.0f, 0.0f), float2(0.0f, 1.0f), float2(0.0f, -1.0f),
            float2(0.7071f, 0.7071f), float2(-0.7071f, 0.7071f), float2(0.7071f, -0.7071f), float2(-0.7071f, -0.7071f)
        };
        float maxRimR = 6.0f;
        if (hasSourceBlurBoundary(u)) {
            float depthP = max(float(cocDepthTex.read(gid).g), 0.05f);
            maxRimR = clamp(max(6.0f, rawSourceBlurMM(depthP * 0.55f, depthP, u) * u.pxPerMM * 1.35f + 2.0f), 6.0f, 12.0f);
        }
        const float kRadii[4] = { 1.0f, maxRimR * 0.35f, maxRimR * 0.68f, maxRimR };
        bool attached = false, detached = false;
        for (int ri = 0; ri < 4; ++ri) {
            for (int di = 0; di < 8; ++di) {
                int2 q = clamp(int2(round(float2(gid) + kDirs8[di] * kRadii[ri])), int2(0), maxCoord);
                float cq = float(cocDepthTex.read(uint2(q)).r);
                if (layerRamp(lu.aThis, lu.bThis, cq) > 0.0f) continue;
                float jumpPx = (coc - cq) * u.pxPerMM;
                if (jumpPx >= max(4.0f, 1.25f * kRadii[ri])) detached = true; else attached = true;
            }
        }
        if (detached) {
            seedN = 0.0f;
            w = 0.0f;
        } else if (attached) {
            w = 0.0f;
        }
    }
    float3 rgb = max(fgS.rgb, float3(0.0f));
    float bg = (coc >= -kLayerFgEps) ? seedN : 0.0f;
    fillRGB0.write(half4(half3(rgb * w), half(seedN)), tid);
    fillCD0.write(half4(half(coc * w), half(w), half(seedN), half(bg)), tid);
}

// Prepares working-resolution sRGB BGRA8 + binary hole mask for optional LaMa inpainting of a
// mid-foreground bin's hidden-content fill (occluded behind a nearer foreground object).
kernel void prepareFgFillInpaintInput(
    texture2d<half, access::read> fillRGB0    [[texture(0)]],
    texture2d<half, access::read> fillCD0     [[texture(1)]],
    texture2d<half, access::read> cocDepthTex [[texture(2)]],
    device uchar4* bgraOut                    [[buffer(0)]],
    device uchar*  maskOut                    [[buffer(1)]],
    constant InpaintUniforms& p               [[buffer(2)]],
    constant LayerUniforms& lu                [[buffer(3)]],
    uint2 gid                                 [[thread_position_in_grid]]
) {
    if (gid.x >= p.workSize.x || gid.y >= p.workSize.y) return;
    int2 maxC = int2(p.fullSize) - int2(1);
    int x0 = int(floor(float(gid.x) * p.invScale.x));
    int y0 = int(floor(float(gid.y) * p.invScale.y));
    int x1 = max(int(floor(float(gid.x + 1u) * p.invScale.x)), x0 + 1);
    int y1 = max(int(floor(float(gid.y + 1u) * p.invScale.y)), y0 + 1);
    int d = int(p.dilatePx);
    float3 sum = float3(0.0f);
    float n = 0.0f;
    bool hole = false;
    for (int y = y0 - d; y < y1 + d; ++y) {
        for (int x = x0 - d; x < x1 + d; ++x) {
            uint2 q = uint2(clamp(int2(x, y), int2(0), maxC));
            float cq = float(cocDepthTex.read(q).r);
            float nThis = layerRamp(lu.aThis, lu.bThis, cq);
            float fgw = clamp(float(fillCD0.read(q).g), 0.0f, 1.0f);
            if (nThis <= 0.0f && fgw > 0.45f) hole = true;
            if (x >= x0 && x < x1 && y >= y0 && y < y1) {
                // Un-premultiply the bin's pull-push colour wherever it reached (also weakly, outside the
                // bin's own surface) so LaMa sees this bin's colours around the hole, not black.
                if (fgw > 1e-3f) {
                    sum += max(float3(fillRGB0.read(q).rgb), float3(0.0f)) / fgw;
                    n += 1.0f;
                }
            }
        }
    }
    uint idx = gid.y * p.workSize.x + gid.x;
    // No bin colour at all here: let LaMa synthesise it as well (254 = context-only hole, never composited
    // and not counted as a hole by the caller) rather than conditioning the fill on black.
    bool unknown = !hole && n < 0.5f;
    float3 c = sum / max(n, 1.0f);
    float3 s = inpaintSRGBEncodeRGB(c);
    uchar3 b = uchar3(round(s * 255.0f));
    bgraOut[idx] = (hole || unknown) ? uchar4(0, 0, 0, 255) : uchar4(b.b, b.g, b.r, 255);
    maskOut[idx] = hole ? uchar(255) : (unknown ? uchar(254) : uchar(0));
}

// Composites the LaMa-inpainted mid-foreground fill back into `fillRGB0` (preserving `fgw`
// premultiplication) only on occluded pixels backed by this foreground bin.
kernel void compositeFgFillInpaint(
    texture2d<half, access::read>       fillCD0     [[texture(0)]],
    texture2d<half, access::read>       cocDepthTex [[texture(1)]],
    texture2d<float, access::sample>    fillTex     [[texture(2)]],
    texture2d<half, access::read_write> fillRGB0    [[texture(3)]],
    constant InpaintUniforms& p                     [[buffer(0)]],
    constant LayerUniforms& lu                      [[buffer(1)]],
    uint2 gid                                       [[thread_position_in_grid]]
) {
    if (gid.x >= p.fullSize.x || gid.y >= p.fullSize.y) return;
    float coc = float(cocDepthTex.read(gid).r);
    if (layerRamp(lu.aThis, lu.bThis, coc) > 0.0f) return;
    float4 fcd = float4(fillCD0.read(gid));
    float fgw = clamp(fcd.g, 0.0f, 1.0f);
    if (fgw <= 0.45f) return;

    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5f) / float2(p.fullSize);
    float3 c = fillTex.sample(lin, uv).rgb;
    float3 lamaRGB = inpaintExpandHDRRGB(c);
    float blendW = smoothstep(0.45f, 0.70f, fgw);
    float3 origRGB = max(float3(fillRGB0.read(gid).rgb), float3(0.0f)) / fgw;
    float3 outRGB = mix(origRGB, lamaRGB, blendW);
    fillRGB0.write(half4(half3(outRGB * fgw), half(fcd.b)), gid);
}

// Layered specular split, step 1: remember each entry's depth-bin CoC (`cocMM` is the scatter CoC; kept
// separate so the bin choice never depends on it).
kernel void layeredSnapshotSpecCoC(
    device const uint* specCount         [[buffer(0)]],
    device const SpecularEntry* specList [[buffer(1)]],
    device float* binCoC                 [[buffer(2)]],
    uint tid                             [[thread_position_in_grid]]
) {
    uint total = min(specCount[0], kMaxSpecularEntries);
    if (tid >= total) return;
    binCoC[tid] = specList[tid].cocMM;
}

// Layered specular split, step 2 (after each bin's composite): point lights extracted from the bin's
// source are scattered at full resolution with their exact PSF and the bin's hat weight m_k. Like the
// diffuse members (premultiplied colour = B / N) they are divided by the bin's known mask N, then added
// to the accumulator as part of the bin's layer; nearer bins composite over them afterwards. Without
// the 1 / N a surface split between two neighbouring bins would lose energy to its own `over`.
kernel void layeredSpecularScatter(
    texture2d_array<half, access::sample> activeAtlas [[texture(0)]],
    texture2d<half, access::read_write>   accum       [[texture(1)]],
    texture2d<half, access::sample>       layerNorm   [[texture(2)]],
    texture2d<half, access::sample>       layerOut    [[texture(3)]],
    constant BokehUniforms& u                         [[buffer(0)]],
    constant LayerUniforms& lu                        [[buffer(1)]],
    constant float* defocusAxis                       [[buffer(2)]],
    constant float* fieldAxis                         [[buffer(3)]],
    constant float* activeHalfExtents                 [[buffer(4)]],
    device const SpecularEntry* specList              [[buffer(5)]],
    device const uint* tileSpecCount                  [[buffer(6)]],
    device const uint* tileSpecIndices                [[buffer(7)]],
    constant uint2& specTileGrid                      [[buffer(8)]],
    device const float* binCoC                        [[buffer(9)]],
    uint2 gid                                         [[thread_position_in_grid]]
) {
    if (gid.x >= lu.tileSize.x || gid.y >= lu.tileSize.y) return;
    uint2 fullGid = lu.tileOrigin + gid;
    if (fullGid.x >= u.imageSize.x || fullGid.y >= u.imageSize.y) return;
    uint tileIdx = (fullGid.y / kSpecTileSize) * specTileGrid.x + (fullGid.x / kSpecTileSize);
    uint cnt = specTileStored(tileSpecCount, specTileGrid, tileIdx);
    if (cnt == 0u) return;

    bool clean = (lu.sourceIsCleanBg != 0);
    float atlasW = float(activeAtlas.get_width());
    float2 centerPx = float2(fullGid) + 0.5f;
    float aberration = clamp(u.inFocusAberrationStrength, 0.0f, 1.0f);

    float3 specSum = float3(0.0f);
    float specMass = 0.0f;   // the entries' own kernel mass here (what they would add to the bin's known mass N)
    uint baseOffset = specTileBase(tileSpecCount, specTileGrid, tileIdx);
    for (uint i = 0u; i < cnt; ++i) {
        uint idx = tileSpecIndices[baseOffset + i];
        float cBin = binCoC[idx];
        SpecularEntry e = specList[idx];
        if ((cBin >= 0.0f) != clean) continue;
        float2 interval = layerInterval(lu, cBin);
        float m = max(interval.y - interval.x, 0.0f);
        if (m <= 0.0f) continue;

        float2 offsetPx = e.posPx - centerPx;
        float rBound = e.energy.w * 1.4143f;
        if (abs(offsetPx.x) > rBound || abs(offsetPx.y) > rBound) continue;

        uint hQ0 = e.h0;
        float thQ = e.th;
        uint hQ1 = (thQ > 0.0f) ? (hQ0 + 1u) : hQ0;

        float sigma = mix(aberration, 1.0f, smoothstep(0.0f, 0.140f, abs(e.cocMM)));
        float3 w = float3(0.0f);
        if (sigma > 1e-3f) {
            float rPsfQ = 1.0f;
            float4 psfQ = sampleActivePSF(activeAtlas, defocusAxis, activeHalfExtents, u,
                                          hQ0, hQ1, thQ, e.cocMM, e.radialUnit, -offsetPx, rPsfQ);
            float tppQ = atlasW / (2.0f * max(rPsfQ, 0.5f));
            w = sigma * max(psfQ.rgb, float3(0.0f)) * (tppQ * tppQ);
        }
        if (all(abs(offsetPx) < 0.5f)) w += float3(1.0f - sigma);
        specSum += m * e.energy.rgb * w;
        specMass += m * (w.r + w.g + w.b) * (1.0f / 3.0f);
    }

    if ((specSum.r + specSum.g + specSum.b) <= 1e-7f) return;
    constexpr sampler linClamp(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 normTexSize = float2(layerNorm.get_width(), layerNorm.get_height());
    float2 normTexel = clamp((float2(gid) + 0.5f) / lu.levelScale, float2(0.5f), max(float2(lu.levelSize) - 0.5f, float2(0.5f)));
    float2 uv = normTexel / normTexSize;
    float nrm = (lu.levelShift == 0) ? float(layerNorm.read(gid).r) : float(layerNorm.sample(linClamp, uv).r);
    // A visible entry is itself part of the bin's known mass, so normally `nrm >= specMass` and the
    // division is exact (split bins included). Where the bin is nearly hidden behind a nearer surface
    // `nrm` can fall below the entries' own mass and `specSum / nrm` blew up 50x-900x with a cliff at the
    // old 1e-3 cutoff; flooring at `specMass` caps the result at the entries' own energy, continuously.
    // (A fixed floor of 0.25 lost point-light energy on split bins: GT S2 0.927 -> 0.847.)
    float safeNrm = max(nrm, max(specMass, 1e-6f));
    float4 prev = float4(accum.read(gid));
    // Specular light belongs to the same foreground layer, so it follows the diffuse layer's
    // transmittance-consumption rule min(1, rem / alpha). Where diffuse layerA is near 0,
    // floor alpha with the point light's own coverage (specMass / safeNrm) to avoid a threshold cliff.
    if (!clean) {
        float rem = max(1.0f - prev.a, 0.0f);
        float layerA = layeredReadLayer(layerOut, lu, gid).a;
        float effA = max(layerA, specMass / safeNrm);
        float scale = (effA > 0.0f) ? min(1.0f, rem / effA) : 0.0f;
        specSum *= scale;
    }
    accum.write(half4(half3(max(prev.rgb + specSum / safeNrm, float3(0.0f))), half(prev.a)), gid);
}

// Snapshot the same refined CoC and feathered validity used by the bg_seed reference.
kernel void readBgSeed(
    texture2d<half, access::read> backgroundCD [[texture(0)]],
    texture2d<half, access::read> cocDepth [[texture(1)]],
    device half4* seeds [[buffer(0)]], uint2 p [[thread_position_in_grid]]
) {
    if (p.x >= cocDepth.get_width() || p.y >= cocDepth.get_height()) return;
    seeds[p.y * cocDepth.get_width() + p.x] = half4(cocDepth.read(p).rg, backgroundCD.read(p).b, 0.0h);
}

kernel void maskBgSeedBand(
    texture2d<half, access::write> backgroundCD [[texture(0)]],
    texture2d<half, access::write> backgroundRGB [[texture(1)]],
    device const half4* band [[buffer(0)]], uint2 p [[thread_position_in_grid]]
) {
    if (p.x >= backgroundCD.get_width() || p.y >= backgroundCD.get_height()) return;
    if (band[p.y * backgroundCD.get_width() + p.x].w > 0.0h) {
        backgroundCD.write(half4(0.0h), p);
        backgroundRGB.write(half4(0.0h), p);
    }
}

kernel void transferBgSeedBand(
    texture2d<half, access::read> source [[texture(0)]],
    texture2d<half, access::read_write> foreground [[texture(1)]],
    texture2d<half, access::write> cocDepth [[texture(2)]],
    texture2d<half, access::write> far [[texture(3)]],
    texture2d<half, access::write> matte [[texture(4)]],
    device const half4* band [[buffer(0)]], uint2 p [[thread_position_in_grid]]
) {
    if (p.x >= source.get_width() || p.y >= source.get_height()) return;
    float4 entry = float4(band[p.y * source.get_width() + p.x]);
    if (entry.w <= 0.0f) return;
    float4 f = float4(foreground.read(p));
    float a = saturate(f.a);
    float3 I = max(float3(source.read(p).rgb), 0.0f);
    float3 P = min(a * max(f.rgb, 0.0f), I);
    float3 moved = P + entry.z * (I - P);
    float alpha = a + entry.z * (1.0f - a);
    foreground.write(half4(half3(moved / max(alpha, 1e-5f)), half(alpha)), p);
    cocDepth.write(half4(entry.x, entry.y, 0.0h, 0.0h), p);
    far.write(half4(0.0h), p);
    matte.write(half4(0.0h), p);
}

// Experimental export. The source operator uses a different normalized disk at each cell.
// S and its transpose visit the same pairs, including the clipped pupil and image boundary.
struct NTCell {
    float4 x;       // mean RGB, signed defocus in cells
    float4 optics;  // radius in cells, signed clipping direction, inverse disk mass
    float4 y;       // background-subtracted input, V1 bin CoC
    float4 penalty; // L1, target CoC
    float4 e;
    float4 z;       // extrapolated RGB, grid and surface support
    float4 model;
    float4 ratio;
};

inline float ntDisk(float4 optics, float2 offset) {
    float r = optics.x;
    float v = length(optics.yz);
    float cut = (1.06f - 0.868f * v) * r + dot(offset, optics.yz) / max(v, 1e-6f);
    return saturate(r + 0.5f - length(offset)) * mix(1.0f, saturate(cut + 0.5f), smoothstep(0.0f, 0.07f, v));
}

// Compare signed target defocus in source-cell units.
inline float ntSurface(float a, float b) {
    return 1 - smoothstep(0.5f, 1.5f, abs(a - b));
}

kernel void ntInput(texture2d<half, access::read> src [[texture(0)]],
                    texture2d<half, access::read> depth [[texture(1)]],
                    constant BokehUniforms& u [[buffer(0)]], device NTCell* cells [[buffer(1)]],
                      constant uint2& grid [[buffer(4)]],
                    constant float* focusMetersBuf [[buffer(2)]], constant float4& cfg [[buffer(3)]],
                    uint2 p [[thread_position_in_grid]]) {
    uint pitch = grid.x;
    uint2 size = (u.imageSize + pitch - 1) / pitch;
    uint2 center = min(p * pitch + pitch / 2, u.imageSize - 1);
    float2 cd = 0;
    float lo = INFINITY, hi = -INFINITY;
    float units = u.pxPerMM / float(pitch);
    for (uint j = 0; j < pitch; ++j)
        for (uint i = 0; i < pitch; ++i) {
            float2 sample = float2(depth.read(min(p * pitch + uint2(i,j), u.imageSize - 1)).rg);
            cd += sample;
            lo = min(lo, sample.x);
            hi = max(hi, sample.x);
        }
    cd /= float(pitch * pitch);
    cd.y = 1 / max(cd.y, 0.01f);
    EffectiveFocusSample ef = resolveEffectiveFocus(cd.y, u, focusMetersBuf);
    float focus = ef.focusM;
    float signedRadius = cfg.x * (1.0f / max(focus, 0.05f) - 1.0f / max(cd.y, 0.05f)) / float(pitch);
    float r = abs(signedRadius);
    float2 axis = cfg.yz;
    float2 v = (float2(center) / float2(u.imageSize) * 2 - 1) * axis;
    float4 optics = float4(clamp(r, 0.5f, 8.0f), v, 0);
    float mass = 0;
    for (int j = -8; j <= 8; ++j)
        for (int i = -8; i <= 8; ++i)
            mass += ntDisk(optics, float2(i, j));
    optics.w = 1 / mass;
    float3 sum = 0, noise = 0;
    for (uint j = 0; j < pitch; ++j) {
        for (uint i = 0; i < pitch; i += 2) {
            uint2 q = min(p * pitch + uint2(i, j), u.imageSize - 1);
            float3 a = float3(src.read(q).rgb), b = float3(src.read(min(q + uint2(1,0), u.imageSize - 1)).rgb);
            sum += a + b;
            noise += abs(a - b);
        }
    }
    NTCell c = {};
    c.x = float4(sum / float(pitch * pitch), cd.x * units);
    c.optics = optics;
    c.y.w = cd.x;
    c.penalty = float4(noise * (0.12f * 0.88623f / float(pitch * pitch / 2)), clamp(ef.rawCoC, -u.maxCoCRadiusMM, u.maxCoCRadiusMM));
    // Only background sources fade in. Foreground visibility uses a different coverage than the scatter grid.
    float px = signedRadius * pitch * (5040.0f / length(float2(u.imageSize)));
    // Keep a support margin beyond the 8..12 px handoff for the two fits.
    c.z.w = grid.y != 0 ? 1 - smoothstep(12.0f, 14.0f, px) : smoothstep(6.0f, 8.0f, px);
    c.z.w *= smoothstep(1.0f, 3.0f, px) * (1 - smoothstep(68.0f, 72.0f, px));
    c.z.w *= ntSurface(lo * units, hi * units);
    c.e.w = c.z.w;
    cells[p.y * size.x + p.x] = c;
}

kernel void ntBackground(constant BokehUniforms& u [[buffer(0)]], device NTCell* cells [[buffer(1)]],
                      constant uint& pitch [[buffer(4)]],
                         uint2 gid [[thread_position_in_grid]]) {
    int2 p = int2(gid);
    int2 size = int2((u.imageSize + pitch - 1) / pitch);
    device NTCell& c = cells[p.y * size.x + p.x];
    float3 bg = c.x.rgb;
    float support = 1;
    int radius = int(ceil(1.8f * c.optics.x));
    for (int j = -radius; j <= radius; ++j)
        for (int i = -radius; i <= radius; ++i) {
            int2 q = clamp(p + int2(i,j), 0, size - 1);
            float blend = saturate(1.8f * c.optics.x + 1 - float(max(abs(i), abs(j))));
            float4 x = cells[q.y * size.x + q.x].x;
            float same = ntSurface(c.x.w, x.w) * cells[q.y * size.x + q.x].z.w;
            bg = min(bg, mix(c.x.rgb, x.rgb, blend * same));
            support = min(support, 1 - blend * (1 - same));
        }
    c.y.rgb = c.x.rgb - bg;
    c.e.w *= support;
}

kernel void ntForward(constant BokehUniforms& u [[buffer(0)]], device NTCell* cells [[buffer(1)]],
                      constant uint2& grid [[buffer(4)]],
                      constant float4& cfg [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    uint pitch = grid.x;
    int2 p = int2(gid);
    int2 size = int2((u.imageSize + pitch - 1) / pitch);
    device NTCell& c = cells[p.y * size.x + p.x];
    if (c.z.w == 0) return;
    int span = grid.y != 0 ? 4 : 8;
    float4 sum = 0;
    for (int j = max(0,p.y-span); j <= min(size.y-1,p.y+span); ++j)
        for (int i = max(0,p.x-span); i <= min(size.x-1,p.x+span); ++i) {
            device NTCell& q = cells[j * size.x + i];
            float4 o = q.optics;
            float w = ntDisk(o, float2(p - int2(i,j))) * o.w
                    * ntSurface(cells[p.y * size.x + p.x].x.w, q.x.w);
            float3 value = cfg.w == -1 ? q.e.rgb * (q.e.w / 0.85f) : q.z.rgb * q.z.w;
            sum += float4(value, 1) * w;
        }
    c.model = cfg.w == -1 ? sum : float4(c.y.rgb - sum.rgb, sum.w);
}

inline float4 ntTranspose(device NTCell* cells, int2 size, int2 p, bool ratio) {
    float4 o = cells[p.y * size.x + p.x].optics;
    int r = int(ceil(o.x));
    float4 sum = 0;
    for (int j = max(0,p.y-r); j <= min(size.y-1,p.y+r); ++j)
        for (int i = max(0,p.x-r); i <= min(size.x-1,p.x+r); ++i) {
            device NTCell& q = cells[j * size.x + i];
            sum += (ratio ? q.ratio : q.model) * (ntDisk(o, float2(int2(i,j)-p))
                    * ntSurface(cells[p.y * size.x + p.x].x.w, q.x.w));
        }
    return sum * o.w;
}

kernel void ntAdjoint(constant BokehUniforms& u [[buffer(0)]], device NTCell* cells [[buffer(1)]],
                      constant uint& pitch [[buffer(4)]],
                      constant float4& cfg [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    int2 p = int2(gid);
    int2 size = int2((u.imageSize + pitch - 1) / pitch);
    device NTCell& c = cells[p.y * size.x + p.x];
    if (c.z.w == 0) return;
    float4 grad = ntTranspose(cells, size, p, false);
    if (cfg.w == -2) {
        c.ratio = max(grad, 0.0f);
        return;
    }
    // Diagonal majorizer S^T S 1 keeps the step bounded when radii vary.
    float3 next = max(c.z.rgb + (grad.rgb - c.penalty.rgb) / max(grad.w, 1.0f), 0.0f);
    c.z.rgb = next + cfg.w * (next - c.e.rgb);
    c.e.rgb = next;
}

kernel void ntPenalty(constant BokehUniforms& u [[buffer(0)]], device NTCell* cells [[buffer(1)]],
                      constant uint& pitch [[buffer(4)]],
                      uint2 gid [[thread_position_in_grid]]) {
    int2 p = int2(gid);
    int2 size = int2((u.imageSize + pitch - 1) / pitch);
    device NTCell& c = cells[p.y * size.x + p.x];
    float3 peak = 0;
    float r = 2 * c.optics.x;
    int k = int(ceil(r));
    for (int j = max(0,p.y-k); j <= min(size.y-1,p.y+k); ++j)
        for (int i = max(0,p.x-k); i <= min(size.x-1,p.x+k); ++i)
            peak = max(peak, cells[j * size.x + i].ratio.rgb * ntSurface(c.x.w, cells[j * size.x + i].x.w) * saturate(r - length(float2(int2(i,j)-p)) + 1));
    c.penalty.rgb += 0.15f * peak;
}

kernel void ntSubtract(texture2d<half, access::read_write> src [[texture(0)]],
                       texture2d<half, access::read> depth [[texture(1)]],
                       constant BokehUniforms& u [[buffer(0)]], device NTCell* coarse [[buffer(1)]],
                       constant float& focus [[buffer(2)]], constant float4& cfg [[buffer(3)]],
                       constant uint& pitch [[buffer(4)]], device NTCell* fine [[buffer(5)]],
                       uint2 p [[thread_position_in_grid]]) {
    uint step = pitch / 2;
    uint2 size = (u.imageSize + pitch - 1) / pitch;
    uint2 small = (u.imageSize + step - 1) / step;
    device NTCell& c = coarse[p.y * size.x + p.x];
    float3 used = 0;
    float diag = length(float2(u.imageSize));
    for (uint k = 0; k < 4; ++k) {
        uint2 child = 2 * p + uint2(k % 2, k / 2);
        if (any(child >= small)) continue;
        device NTCell& f = fine[child.y * small.x + child.x];
        float3 part = 0;
        for (uint j = 0; j < step; ++j)
            for (uint i = 0; i < step; ++i) {
                uint2 q = child * step + uint2(i,j);
                if (any(q >= u.imageSize)) continue;
                float2 cd = float2(depth.read(q).rg);
                float r = cfg.x * (1 / max(focus, 0.05f) - cd.y);
                float z = cd.x * u.pxPerMM / float(step);
                float a = ntGate(r, diag) * smoothstep(0.0f, 1.0f, z);
                if (a == 0) continue;
                float t = smoothstep(8.0f, 12.0f, r * (5040.0f / diag));
                float4 x = float4(src.read(q));
                float3 color = max(x.rgb, 0.0f);
                float3 left = min(color, f.model.rgb) * (a * (1-t) * ntSurface(f.x.w, z));
                float3 right = min(color, c.model.rgb) * (a * t * ntSurface(c.x.w, z * 0.5f));
                src.write(half4(float4(max(x.rgb - (left + right), 0.0f), x.a)), q);
                part += left;
                used += right;
            }
        f.ratio = float4(part / max(f.model.rgb, 1e-12f), 0);
    }
    c.ratio = float4(used / max(c.model.rgb, 1e-12f), 0);
}

kernel void ntEnergy(constant BokehUniforms& u [[buffer(0)]], device NTCell* cells [[buffer(1)]],
                      constant uint& pitch [[buffer(4)]],
                     uint2 gid [[thread_position_in_grid]]) {
    int2 p = int2(gid);
    int2 size = int2((u.imageSize + pitch - 1) / pitch);
    device NTCell& c = cells[p.y * size.x + p.x];
    c.e.rgb *= ntTranspose(cells, size, p, true).rgb * (c.e.w / 0.85f);
}

kernel void ntClear(constant BokehUniforms& u [[buffer(0)]], device atomic_float* light [[buffer(6)]],
                    constant uint4& band [[buffer(7)]], constant uint4& bounds [[buffer(8)]],
                    device atomic_uint* active [[buffer(9)]], uint2 gid [[thread_position_in_grid]]) {
    uint2 p = bounds.xy + gid;
    uint blocksX = (bounds.z - bounds.x + 31) / 32;
    if (all((gid % 32u) == 0u))
        atomic_store_explicit(active + (gid.y / 32) * blocksX + gid.x / 32, 0u, memory_order_relaxed);
    uint at = 6 * (p.y * ((u.imageSize.x + band.x - 1) / band.x) + p.x);
    for (uint k = 0; k < 6; ++k) atomic_store_explicit(light + at + k, 0.0f, memory_order_relaxed);
}

kernel void ntScatter(texture2d_array<half, access::sample> atlas [[texture(0)]],
                      constant BokehUniforms& u [[buffer(0)]], constant LayerUniforms& lu [[buffer(1)]],
                      constant float* defocus [[buffer(2)]], constant float* field [[buffer(3)]],
                      constant float* extents [[buffer(4)]], device const NTCell* cells [[buffer(5)]],
                      device atomic_float* light [[buffer(6)]], constant uint4& band [[buffer(7)]],
                      constant uint4& bounds [[buffer(8)]], device atomic_uint* active [[buffer(9)]], uint2 gid [[thread_position_in_grid]]) {
    uint2 p = gid + uint2(0, band.y);
    uint pitch = band.z;
    float stepPx = float(band.x);
    device const NTCell& c = cells[p.y * ((u.imageSize.x + pitch - 1) / pitch) + p.x];
    if (c.y.w < 0 || (band.w != 0 && !any(c.e.rgb > 0))) return;
    float2 interval = layerInterval(lu, c.y.w);
    float m = max(interval.y - interval.x, 0.0f);
    if (m == 0) return;
    float2 pos = float2(p * pitch + pitch / 2);
    float2 rel = pos - float2(u.imageSize) * 0.5f;
    float2 radial = length(rel) > 0 ? normalize(rel) : float2(0,1);
    uint h0, h1;
    float th;
    findAxisBracket(field, u.numField, saturate(2 * length(rel) / length(float2(u.imageSize))), h0, h1, th);
    float coc = c.penalty.w;
    float bound = 1.415f * psfHalfExtentMM(defocus, extents, u, h0, h1, th, coc) * u.pxPerMM;
    int2 size = int2((u.imageSize + band.x - 1) / band.x);
    int2 lo = max(int2(floor((pos - bound) / stepPx)), int2(bounds.xy));
    int2 hi = min(int2(ceil((pos + bound) / stepPx)), int2(bounds.zw));
    if (any(hi <= lo)) return;
    // A 4-tap composite can read mass up to three samples from an energy tap.
    // Mark that halo before dropping any denominator-only work.
    int halo = band.w != 0 ? 3 : 0;
    int2 first = (max(lo - halo, int2(bounds.xy)) - int2(bounds.xy)) / 32;
    int2 last = (min(hi + halo, int2(bounds.zw)) - 1 - int2(bounds.xy)) / 32;
    uint blocksX = (bounds.z - bounds.x + 31) / 32;
    bool needed = false;
    for (int y = first.y; y <= last.y && !needed; ++y)
        for (int x = first.x; x <= last.x; ++x) {
            device atomic_uint* block = active + y * blocksX + x;
            if (band.w != 0) atomic_store_explicit(block, 1u, memory_order_relaxed);
            else if (atomic_load_explicit(block, memory_order_relaxed)) { needed = true; break; }
        }
    if (!needed) return;
    for (int j = lo.y; j < hi.y; ++j)
        for (int i = lo.x; i < hi.x; ++i) {
            float radius;
            float2 offset = float2(i,j) * stepPx + 0.5f * stepPx - pos;
            float3 psf = sampleActivePSF(atlas, defocus, extents, u, h0, h1, th, coc, radial, offset, radius).rgb;
            float scale = float(atlas.get_width()) / (2 * radius);
            float3 weight = max(psf, 0.0f) * (m * scale * scale);
            uint at = 6 * (j * size.x + i);
            float area = float(min(pitch, u.imageSize.x - p.x*pitch) * min(pitch, u.imageSize.y - p.y*pitch));
            for (uint k = 0; k < 3; ++k) {
                if (weight[k] <= 0) continue;
                if (c.e[k] > 0) atomic_fetch_add_explicit(light + at + k, c.e[k] * weight[k], memory_order_relaxed);
                atomic_fetch_add_explicit(light + at + 3 + k, area * weight[k], memory_order_relaxed);
            }
        }
}

// Match the diffuse layer's colour normalisation on the redraw grid. Every member
// contributes area, even where the solver took no light from the source.
// Integrate the same linear basis over the source cell for both energy and mass.
inline float4 ntSingleBox(float f) {
    float a = 0.5f * (1 - f) * (1 - f);
    float b = 0.5f * f * f;
    return float4(a, 1 - a - b, b, 0);
}

inline float4 ntBox(float f) {
    float a = 0.25f * (1 - f) * (1 - f);
    float b = 0.25f * f * f;
    return float4(a, 0.5f - b, 0.5f - a, b);
}

kernel void ntComposite(texture2d<half, access::read_write> accum [[texture(1)]],
                        texture2d<half, access::sample> layer [[texture(2)]],
                        constant BokehUniforms& u [[buffer(0)]], constant LayerUniforms& lu [[buffer(1)]],
                        device const packed_float3* light [[buffer(6)]], constant uint4& band [[buffer(7)]],
                        uint2 p [[thread_position_in_grid]]) {
    int2 size = int2((u.imageSize + band.x - 1) / band.x);
    float2 t = (float2(lu.tileOrigin + p) + 0.5f) / float(band.x) - 0.5f;
    bool single = band.x == band.z;
    if (single) t += 0.5f;
    int2 base = int2(floor(t)) - 1;
    float4 wx = single ? ntSingleBox(fract(t.x)) : ntBox(fract(t.x));
    float4 wy = single ? ntSingleBox(fract(t.y)) : ntBox(fract(t.y));
    float3 energy = 0, mass = 0;
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 4; ++i) {
            int2 q = clamp(base + int2(i,j), 0, size - 1);
            int k = 2 * (q.y * size.x + q.x);
            float w = wx[i] * wy[j];
            energy += float3(light[k]) * w;
            mass += float3(light[k+1]) * w;
        }
    float3 rgb = energy / max(mass, 1e-7f);
    if (all(rgb == 0)) return;
    float4 prev = float4(accum.read(p));
    float alpha = layeredReadLayer(layer, lu, p).a;
    accum.write(half4(float4(prev.rgb + rgb * alpha, prev.a)), p);
}

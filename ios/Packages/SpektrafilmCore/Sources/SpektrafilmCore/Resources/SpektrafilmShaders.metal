#include <metal_stdlib>
using namespace metal;

// MARK: - Math & Color Space Helpers

inline float spow_f(float a, float p) {
    if (a == 0.0f) return 0.0f;
    float s = (a > 0.0f) ? 1.0f : -1.0f;
    return s * pow(fabs(a), p);
}

// cctfType: 0 = linear, 1 = sRGB / Display P3, 2 = ProPhoto RGB, 3 = ITU-R BT.2020
inline float encode_cctf_scalar(float v, uint cctfType) {
    if (cctfType == 1u) {
        if (v <= 0.0031308f) return v * 12.92f;
        return 1.055f * spow_f(v, 1.0f / 2.4f) - 0.055f;
    } else if (cctfType == 2u) {
        constexpr float et = 0.001953125f; // 1/512
        if (v < et) return v * 16.0f;
        return spow_f(v, 1.0f / 1.8f);
    } else if (cctfType == 3u) {
        constexpr float alpha = 1.099f;
        constexpr float beta = 0.018f;
        if (v < beta) return v * 4.5f;
        return alpha * spow_f(v, 0.45f) - (alpha - 1.0f);
    }
    return v;
}

inline float decode_cctf_scalar(float v, uint cctfType) {
    if (cctfType == 1u) {
        constexpr float thresh = 0.0031308f * 12.92f;
        if (v <= thresh) return v / 12.92f;
        return spow_f((v + 0.055f) / 1.055f, 2.4f);
    } else if (cctfType == 2u) {
        constexpr float thresh = 0.03125f; // 16 / 512
        if (v < thresh) return v / 16.0f;
        return spow_f(v, 1.8f);
    } else if (cctfType == 3u) {
        constexpr float alpha = 1.099f;
        constexpr float thresh = 1.099f * 0.16420718f - 0.099f; // 1.099 * 0.018^0.45 - 0.099
        if (v < thresh) return v / 4.5f;
        return spow_f((v + (alpha - 1.0f)) / alpha, 1.0f / 0.45f);
    }
    return v;
}

inline float3 encode_cctf3(float3 v, uint cctfType) {
    if (cctfType == 0u) return v;
    return float3(
        encode_cctf_scalar(v.x, cctfType),
        encode_cctf_scalar(v.y, cctfType),
        encode_cctf_scalar(v.z, cctfType)
    );
}

inline float3 decode_cctf3(float3 v, uint cctfType) {
    if (cctfType == 0u) return v;
    return float3(
        decode_cctf_scalar(v.x, cctfType),
        decode_cctf_scalar(v.y, cctfType),
        decode_cctf_scalar(v.z, cctfType)
    );
}

inline int reflect_index(int i, int n) {
    if (n <= 1) return 0;
    if (i >= 0 && i < n) return i;
    if (i >= -n && i < 0) return -i - 1;
    if (i >= n && i < 2 * n) return 2 * n - 1 - i;
    int period = 2 * n;
    i = i % period;
    if (i < 0) i += period;
    if (i >= n) i = period - 1 - i;
    return i;
}

inline int safe_lut_index(int idx, int L) {
    if (idx < 0) return -idx;
    if (idx >= L) return 2 * (L - 1) - idx;
    return idx;
}

inline float mitchell_weight(float t) {
    constexpr float B = 1.0f / 3.0f;
    constexpr float C = 1.0f / 3.0f;
    float x = fabs(t);
    if (x < 1.0f) {
        float x2 = x * x;
        float x3 = x2 * x;
        return (1.0f / 6.0f) * ((12.0f - 9.0f * B - 6.0f * C) * x3 + (-18.0f + 12.0f * B + 6.0f * C) * x2 + (6.0f - 2.0f * B));
    } else if (x < 2.0f) {
        float x2 = x * x;
        float x3 = x2 * x;
        return (1.0f / 6.0f) * ((-B - 6.0f * C) * x3 + (6.0f * B + 30.0f * C) * x2 + (-12.0f * B - 48.0f * C) * x + (8.0f * B + 24.0f * C));
    }
    return 0.0f;
}

inline float3 sample_2d_lut_cubic(texture2d<float, access::read> lut, float u, float v) {
    int L = int(lut.get_width());
    if (L < 2) {
        return lut.read(uint2(0, 0)).xyz;
    }
    float scale = float(L - 1);
    float x = clamp(u * scale, 0.0f, scale);
    float y = clamp(v * scale, 0.0f, scale);

    int xBase = (x >= scale) ? (L - 2) : int(floor(x));
    int yBase = (y >= scale) ? (L - 2) : int(floor(y));
    float xFrac = x - float(xBase);
    float yFrac = y - float(yBase);

    float wx[4] = {
        mitchell_weight(xFrac + 1.0f),
        mitchell_weight(xFrac),
        mitchell_weight(xFrac - 1.0f),
        mitchell_weight(xFrac - 2.0f)
    };
    float wy[4] = {
        mitchell_weight(yFrac + 1.0f),
        mitchell_weight(yFrac),
        mitchell_weight(yFrac - 1.0f),
        mitchell_weight(yFrac - 2.0f)
    };

    float3 out = float3(0.0f);
    float weightSum = 0.0f;
    for (int i = 0; i < 4; ++i) {
        int xi = safe_lut_index(xBase - 1 + i, L);
        for (int j = 0; j < 4; ++j) {
            int yj = safe_lut_index(yBase - 1 + j, L);
            float w = wx[i] * wy[j];
            weightSum += w;
            // Texture stores x = j (column), y = i (row) or vice versa; we upload [i * L + j] with width=L(j), height=L(i).
            out += w * lut.read(uint2(uint(yj), uint(xi))).xyz;
        }
    }
    if (weightSum != 0.0f) {
        out /= weightSum;
    }
    return out;
}

inline float3 pchip_1d(float3 p0, float3 p1, float3 p2, float3 p3, float t, bool atStart, bool atEnd) {
    float3 d1 = p2 - p1;
    float3 d0 = atStart ? d1 : (p1 - p0);
    float3 d2 = atEnd ? d1 : (p3 - p2);

    float3 m1 = atStart
        ? (0.5f * (3.0f * d1 - d2))
        : select(float3(0.0f), (2.0f * d0 * d1) / (d0 + d1), (d0 * d1) > 0.0f);
    float3 m2 = atEnd
        ? (0.5f * (3.0f * d1 - d0))
        : select(float3(0.0f), (2.0f * d1 * d2) / (d1 + d2), (d1 * d2) > 0.0f);

    if (atStart) {
        m1 = select(m1, float3(0.0f), (m1 * d1) <= 0.0f);
        m1 = select(m1, 3.0f * d1, fabs(m1) > 3.0f * fabs(d1));
    }
    if (atEnd) {
        m2 = select(m2, float3(0.0f), (m2 * d1) <= 0.0f);
        m2 = select(m2, 3.0f * d1, fabs(m2) > 3.0f * fabs(d1));
    }

    float t2 = t * t;
    float t3 = t2 * t;
    return (2.0f * t3 - 3.0f * t2 + 1.0f) * p1
         + (t3 - 2.0f * t2 + t) * m1
         + (-2.0f * t3 + 3.0f * t2) * p2
         + (t3 - t2) * m2;
}

inline float3 sample_3d_lut_trilinear(texture3d<float, access::read> lut, float3 uvw) {
    int sx = int(lut.get_width());
    int sy = int(lut.get_height());
    int sz = int(lut.get_depth());
    if (sx < 4 || sy < 4 || sz < 4) {
        float3 c = clamp(uvw, 0.0f, 1.0f) * float3(float(sx - 1), float(sy - 1), float(sz - 1));
        int x0 = min(int(floor(c.x)), sx - 1);
        int y0 = min(int(floor(c.y)), sy - 1);
        int z0 = min(int(floor(c.z)), sz - 1);
        int x1 = min(x0 + 1, sx - 1);
        int y1 = min(y0 + 1, sy - 1);
        int z1 = min(z0 + 1, sz - 1);
        float3 f = c - float3(float(x0), float(y0), float(z0));
        float3 c00 = mix(lut.read(uint3(x0, y0, z0)).xyz, lut.read(uint3(x1, y0, z0)).xyz, f.x);
        float3 c10 = mix(lut.read(uint3(x0, y1, z0)).xyz, lut.read(uint3(x1, y1, z0)).xyz, f.x);
        float3 c01 = mix(lut.read(uint3(x0, y0, z1)).xyz, lut.read(uint3(x1, y0, z1)).xyz, f.x);
        float3 c11 = mix(lut.read(uint3(x0, y1, z1)).xyz, lut.read(uint3(x1, y1, z1)).xyz, f.x);
        return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
    }

    // Monotone tricubic PCHIP interpolation matching CPU FastInterpLUT.preparePchipLUT3D
    float3 c = clamp(uvw, 0.0f, 1.0f) * float3(float(sx - 1), float(sy - 1), float(sz - 1));
    int x1 = min(int(floor(c.x)), sx - 2);
    int y1 = min(int(floor(c.y)), sy - 2);
    int z1 = min(int(floor(c.z)), sz - 2);
    float fx = c.x - float(x1);
    float fy = c.y - float(y1);
    float fz = c.z - float(z1);

    int xs[4] = { max(x1 - 1, 0), x1, x1 + 1, min(x1 + 2, sx - 1) };
    int ys[4] = { max(y1 - 1, 0), y1, y1 + 1, min(y1 + 2, sy - 1) };
    int zs[4] = { max(z1 - 1, 0), z1, z1 + 1, min(z1 + 2, sz - 1) };

    bool xStart = (x1 == 0), xEnd = (x1 == sx - 2);
    bool yStart = (y1 == 0), yEnd = (y1 == sy - 2);
    bool zStart = (z1 == 0), zEnd = (z1 == sz - 2);

    float3 vz[4];
    for (int kz = 0; kz < 4; ++kz) {
        uint uz = uint(zs[kz]);
        float3 vy[4];
        for (int ky = 0; ky < 4; ++ky) {
            uint uy = uint(ys[ky]);
            float3 p0 = lut.read(uint3(uint(xs[0]), uy, uz)).xyz;
            float3 p1 = lut.read(uint3(uint(xs[1]), uy, uz)).xyz;
            float3 p2 = lut.read(uint3(uint(xs[2]), uy, uz)).xyz;
            float3 p3 = lut.read(uint3(uint(xs[3]), uy, uz)).xyz;
            vy[ky] = pchip_1d(p0, p1, p2, p3, fx, xStart, xEnd);
        }
        vz[kz] = pchip_1d(vy[0], vy[1], vy[2], vy[3], fy, yStart, yEnd);
    }
    return pchip_1d(vz[0], vz[1], vz[2], vz[3], fz, zStart, zEnd);
}

// MARK: - Counter-Based Deterministic RNG (PCG / Hash)

inline uint pcg_hash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

inline uint rng_init(uint x, uint y, uint ch, uint sub, uint salt) {
    uint h = pcg_hash(x ^ 0x9E3779B9u);
    h = pcg_hash(h ^ (y * 0x85EBCA6Bu));
    h = pcg_hash(h ^ ((ch + 1u) * 0xC2B2AE35u));
    h = pcg_hash(h ^ ((sub + 1u) * 0x27D4EB2Fu));
    h = pcg_hash(h ^ salt);
    return h | 1u;
}

inline float rng_uniform(thread uint& state) {
    state = pcg_hash(state);
    // Avoid exact 0.0 and 1.0 for log / Box-Muller safety
    return (float(state >> 8u) + 0.5f) * (1.0f / 16777216.0f);
}

inline float rng_normal(thread uint& state) {
    float u1 = max(rng_uniform(state), 1e-7f);
    float u2 = rng_uniform(state);
    return sqrt(-2.0f * log(u1)) * cos(6.28318530718f * u2);
}

// MARK: - Pack / Unpack

struct DimensionsParams {
    uint width;
    uint height;
};

kernel void pack_rgb_to_rgba32f(
    device const float* src [[buffer(0)]],
    texture2d<float, access::write> dst [[texture(0)]],
    constant DimensionsParams& dims [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= dims.width || gid.y >= dims.height) return;
    uint idx = (gid.y * dims.width + gid.x) * 3u;
    dst.write(float4(src[idx], src[idx + 1u], src[idx + 2u], 1.0f), gid);
}

kernel void unpack_rgba32f_to_rgb(
    texture2d<float, access::read> src [[texture(0)]],
    device float* dst [[buffer(1)]],
    constant DimensionsParams& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= dims.width || gid.y >= dims.height) return;
    float4 c = src.read(gid);
    uint idx = (gid.y * dims.width + gid.x) * 3u;
    dst[idx] = c.x;
    dst[idx + 1u] = c.y;
    dst[idx + 2u] = c.z;
}

kernel void copy_texture_rgba(
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    constant DimensionsParams& dims [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= dims.width || gid.y >= dims.height) return;
    float4 c = src.read(gid);
    dst.write(float4(c.xyz, 1.0f), gid);
}

struct AutoExposureProxyParams {
    uint srcWidth;
    uint srcHeight;
    uint dstWidth;
    uint dstHeight;
    float scale;
};

kernel void sample_autoexposure_proxy(
    texture2d<float, access::read> src [[texture(0)]],
    device float* dst [[buffer(0)]],
    constant AutoExposureProxyParams& params [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.dstWidth || gid.y >= params.dstHeight) return;
    uint sx = min(params.srcWidth - 1u, uint(floor((float(gid.x) + 0.5f) / params.scale)));
    uint sy = min(params.srcHeight - 1u, uint(floor((float(gid.y) + 0.5f) / params.scale)));
    float4 c = src.read(uint2(sx, sy));
    uint idx = (gid.y * params.dstWidth + gid.x) * 3u;
    dst[idx] = c.x;
    dst[idx + 1u] = c.y;
    dst[idx + 2u] = c.z;
}

// MARK: - Stage 1: Filming RGB -> Raw

struct FilmingParams {
    float3 matRow0;
    float3 matRow1;
    float3 matRow2;
    float autoExposureScale;
    float exposureCompScale;
    uint inputCCTFType;
    uint applyCCTFDecoding;
};

kernel void filming_rgb_to_raw_hanatos2025(
    texture2d<float, access::read> texIn [[texture(0)]],
    texture2d<float, access::read> tcLUT [[texture(1)]],
    texture2d<float, access::write> texOut [[texture(2)]],
    constant FilmingParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= texOut.get_width() || gid.y >= texOut.get_height()) return;

    float3 rgb = texIn.read(gid).xyz * params.autoExposureScale;
    if (params.applyCCTFDecoding != 0u) {
        rgb = decode_cctf3(rgb, params.inputCCTFType);
    }

    float3 xyz = float3(
        dot(params.matRow0, rgb),
        dot(params.matRow1, rgb),
        dot(params.matRow2, rgb)
    );
    float b = xyz.x + xyz.y + xyz.z;
    float safeB = max(b, 1e-10f);
    float tx = xyz.x / safeB;
    float ty = xyz.y / safeB;

    float qy = clamp(ty / max(1.0f - tx, 1e-10f), 0.0f, 1.0f);
    float qx = clamp((1.0f - tx) * (1.0f - tx), 0.0f, 1.0f);

    float3 tcRaw = sample_2d_lut_cubic(tcLUT, qx, qy);
    float3 raw = tcRaw * b * params.exposureCompScale;
    texOut.write(float4(raw, 1.0f), gid);
}

kernel void filming_rgb_to_raw_mallett2019(
    texture2d<float, access::read> texIn [[texture(0)]],
    texture2d<float, access::write> texOut [[texture(1)]],
    constant FilmingParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= texOut.get_width() || gid.y >= texOut.get_height()) return;

    float3 rgb = texIn.read(gid).xyz * params.autoExposureScale;
    if (params.applyCCTFDecoding != 0u) {
        rgb = decode_cctf3(rgb, params.inputCCTFType);
    }

    float3 raw = float3(
        dot(params.matRow0, rgb),
        dot(params.matRow1, rgb),
        dot(params.matRow2, rgb)
    ) * params.exposureCompScale;
    texOut.write(float4(raw, 1.0f), gid);
}

// MARK: - Stage 2: Max Reduction & Boost Highlights

kernel void reduce_max_rgb(
    texture2d<float, access::read> texIn [[texture(0)]],
    device float* partialMax [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tgCount [[threadgroups_per_grid]]
) {
    threadgroup float sdata[256];
    uint localIdx = tid.y * 16u + tid.x;
    float val = 0.0f;
    if (gid.x < texIn.get_width() && gid.y < texIn.get_height()) {
        float3 c = texIn.read(gid).xyz;
        val = max(c.x, max(c.y, c.z));
    }
    sdata[localIdx] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (localIdx < s) {
            sdata[localIdx] = max(sdata[localIdx], sdata[localIdx + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (localIdx == 0u) {
        partialMax[tgid.y * tgCount.x + tgid.x] = sdata[0];
    }
}

struct BoostHighlightsParams {
    float invMaxRaw;
    float a;
    float rawX0;
    float boostScale;
};

kernel void boost_highlights_kernel(
    texture2d<float, access::read> texIn [[texture(0)]],
    texture2d<float, access::write> texOut [[texture(1)]],
    constant BoostHighlightsParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= texOut.get_width() || gid.y >= texOut.get_height()) return;
    float3 x = texIn.read(gid).xyz;
    float3 y;
    for (int c = 0; c < 3; ++c) {
        float xv = x[c];
        if (xv <= p.rawX0) {
            y[c] = xv;
        } else {
            float dx = (xv - p.rawX0) * p.invMaxRaw;
            float b = p.boostScale * (exp(p.a * dx) - p.a * dx - 1.0f);
            y[c] = min(xv + b, 65000.0f);
        }
    }
    texOut.write(float4(y, 1.0f), gid);
}

// MARK: - Separable Gaussian Blur & Pyramid Helpers

struct GaussianPassParams {
    int3 radii;
    int3 offsets;
};

kernel void gaussian_blur_1d_h(
    texture2d<float, access::read> texIn [[texture(0)]],
    texture2d<float, access::write> texOut [[texture(1)]],
    device const float* weights [[buffer(0)]],
    constant GaussianPassParams& p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = int(texOut.get_width());
    int h = int(texOut.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    float3 acc = float3(0.0f);
    int rMax = max(p.radii.x, max(p.radii.y, p.radii.z));
    if (rMax <= 0) {
        texOut.write(texIn.read(gid), gid);
        return;
    }

    // Fast path when all 3 channels share the same radius & offset
    if (p.radii.x == p.radii.y && p.radii.y == p.radii.z && p.offsets.x == p.offsets.y && p.offsets.y == p.offsets.z) {
        int rad = p.radii.x;
        int off = p.offsets.x;
        for (int k = -rad; k <= rad; ++k) {
            int xx = reflect_index(int(gid.x) + k, w);
            acc += texIn.read(uint2(uint(xx), gid.y)).xyz * weights[off + k + rad];
        }
    } else {
        for (int c = 0; c < 3; ++c) {
            int rad = p.radii[c];
            if (rad <= 0) {
                acc[c] = texIn.read(gid)[c];
            } else {
                int off = p.offsets[c];
                float sum = 0.0f;
                for (int k = -rad; k <= rad; ++k) {
                    int xx = reflect_index(int(gid.x) + k, w);
                    sum += texIn.read(uint2(uint(xx), gid.y))[c] * weights[off + k + rad];
                }
                acc[c] = sum;
            }
        }
    }
    texOut.write(float4(acc, 1.0f), gid);
}

kernel void gaussian_blur_1d_v(
    texture2d<float, access::read> texIn [[texture(0)]],
    texture2d<float, access::write> texOut [[texture(1)]],
    device const float* weights [[buffer(0)]],
    constant GaussianPassParams& p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = int(texOut.get_width());
    int h = int(texOut.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    float3 acc = float3(0.0f);
    int rMax = max(p.radii.x, max(p.radii.y, p.radii.z));
    if (rMax <= 0) {
        texOut.write(texIn.read(gid), gid);
        return;
    }

    if (p.radii.x == p.radii.y && p.radii.y == p.radii.z && p.offsets.x == p.offsets.y && p.offsets.y == p.offsets.z) {
        int rad = p.radii.x;
        int off = p.offsets.x;
        for (int k = -rad; k <= rad; ++k) {
            int yy = reflect_index(int(gid.y) + k, h);
            acc += texIn.read(uint2(gid.x, uint(yy))).xyz * weights[off + k + rad];
        }
    } else {
        for (int c = 0; c < 3; ++c) {
            int rad = p.radii[c];
            if (rad <= 0) {
                acc[c] = texIn.read(gid)[c];
            } else {
                int off = p.offsets[c];
                float sum = 0.0f;
                for (int k = -rad; k <= rad; ++k) {
                    int yy = reflect_index(int(gid.y) + k, h);
                    sum += texIn.read(uint2(gid.x, uint(yy)))[c] * weights[off + k + rad];
                }
                acc[c] = sum;
            }
        }
    }
    texOut.write(float4(acc, 1.0f), gid);
}

// Separable FIR with clamp-to-edge boundaries. Used by the dye-cloud expected-density blur so its
// edge extension matches the cloud placement, which samples density with sample_bilinear_clamp.
kernel void fir_1d_clamp_h(
    texture2d<float, access::read> texIn [[texture(0)]],
    texture2d<float, access::write> texOut [[texture(1)]],
    device const float* weights [[buffer(0)]],
    constant GaussianPassParams& p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = int(texOut.get_width());
    int h = int(texOut.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;
    float3 acc = texIn.read(gid).xyz;
    for (int c = 0; c < 3; ++c) {
        int rad = p.radii[c];
        if (rad <= 0) continue;
        int off = p.offsets[c];
        float sum = 0.0f;
        for (int k = -rad; k <= rad; ++k) {
            int xx = clamp(int(gid.x) + k, 0, w - 1);
            sum += texIn.read(uint2(uint(xx), gid.y))[c] * weights[off + k + rad];
        }
        acc[c] = sum;
    }
    texOut.write(float4(acc, 1.0f), gid);
}

kernel void fir_1d_clamp_v(
    texture2d<float, access::read> texIn [[texture(0)]],
    texture2d<float, access::write> texOut [[texture(1)]],
    device const float* weights [[buffer(0)]],
    constant GaussianPassParams& p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = int(texOut.get_width());
    int h = int(texOut.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;
    float3 acc = texIn.read(gid).xyz;
    for (int c = 0; c < 3; ++c) {
        int rad = p.radii[c];
        if (rad <= 0) continue;
        int off = p.offsets[c];
        float sum = 0.0f;
        for (int k = -rad; k <= rad; ++k) {
            int yy = clamp(int(gid.y) + k, 0, h - 1);
            sum += texIn.read(uint2(gid.x, uint(yy)))[c] * weights[off + k + rad];
        }
        acc[c] = sum;
    }
    texOut.write(float4(acc, 1.0f), gid);
}

kernel void downsample_2x_box(
    texture2d<float, access::read> texSrc [[texture(0)]],
    texture2d<float, access::write> texDst [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint dstW = texDst.get_width();
    uint dstH = texDst.get_height();
    if (gid.x >= dstW || gid.y >= dstH) return;

    int srcW = int(texSrc.get_width());
    int srcH = int(texSrc.get_height());
    int x0 = min(int(gid.x) * 2, srcW - 1);
    int y0 = min(int(gid.y) * 2, srcH - 1);
    int x1 = min(x0 + 1, srcW - 1);
    int y1 = min(y0 + 1, srcH - 1);

    float4 s = 0.25f * (
        texSrc.read(uint2(uint(x0), uint(y0))) +
        texSrc.read(uint2(uint(x1), uint(y0))) +
        texSrc.read(uint2(uint(x0), uint(y1))) +
        texSrc.read(uint2(uint(x1), uint(y1)))
    );
    texDst.write(s, gid);
}

kernel void upsample_bilinear(
    texture2d<float, access::read> texSrc [[texture(0)]],
    texture2d<float, access::write> texDst [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint dstW = texDst.get_width();
    uint dstH = texDst.get_height();
    if (gid.x >= dstW || gid.y >= dstH) return;

    int srcW = int(texSrc.get_width());
    int srcH = int(texSrc.get_height());
    float u = (float(gid.x) + 0.5f) * (float(srcW) / float(dstW)) - 0.5f;
    float v = (float(gid.y) + 0.5f) * (float(srcH) / float(dstH)) - 0.5f;

    int x0 = clamp(int(floor(u)), 0, srcW - 1);
    int y0 = clamp(int(floor(v)), 0, srcH - 1);
    int x1 = clamp(x0 + 1, 0, srcW - 1);
    int y1 = clamp(y0 + 1, 0, srcH - 1);
    float fx = clamp(u - float(x0), 0.0f, 1.0f);
    float fy = clamp(v - float(y0), 0.0f, 1.0f);

    float4 c00 = texSrc.read(uint2(uint(x0), uint(y0)));
    float4 c10 = texSrc.read(uint2(uint(x1), uint(y0)));
    float4 c01 = texSrc.read(uint2(uint(x0), uint(y1)));
    float4 c11 = texSrc.read(uint2(uint(x1), uint(y1)));
    float4 val = mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
    texDst.write(val, gid);
}

// MARK: - Texture Blend / Math Kernels

struct BlendParams {
    float3 a;
    float3 b;
};

struct Blend3Params {
    float3 a;
    float3 b;
    float3 c;
};

kernel void blend_linear_2tex(
    texture2d<float, access::read> texA [[texture(0)]],
    texture2d<float, access::read> texB [[texture(1)]],
    texture2d<float, access::write> texOut [[texture(2)]],
    constant BlendParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= texOut.get_width() || gid.y >= texOut.get_height()) return;
    float3 out = float3(0.0f);
    if (any(p.a != 0.0f)) {
        out += p.a * texA.read(gid).xyz;
    }
    if (any(p.b != 0.0f)) {
        out += p.b * texB.read(gid).xyz;
    }
    texOut.write(float4(out, 1.0f), gid);
}

kernel void blend_linear_3tex(
    texture2d<float, access::read> texA [[texture(0)]],
    texture2d<float, access::read> texB [[texture(1)]],
    texture2d<float, access::read> texC [[texture(2)]],
    texture2d<float, access::write> texOut [[texture(3)]],
    constant Blend3Params& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= texOut.get_width() || gid.y >= texOut.get_height()) return;
    float3 va = texA.read(gid).xyz;
    float3 vb = texB.read(gid).xyz;
    float3 vc = texC.read(gid).xyz;
    texOut.write(float4(p.a * va + p.b * vb + p.c * vc, 1.0f), gid);
}

struct ScaleLogParams {
    float3 scale;
    float3 bias;
};

kernel void scale_and_log10_kernel(
    texture2d<float, access::read> texIn [[texture(0)]],
    texture2d<float, access::write> texOut [[texture(1)]],
    constant ScaleLogParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= texOut.get_width() || gid.y >= texOut.get_height()) return;
    float3 raw = max(texIn.read(gid).xyz * p.scale + p.bias, 0.0f);
    texOut.write(float4(log10(raw + 1e-10f), 1.0f), gid);
}

kernel void unsharp_combine_kernel(
    texture2d<float, access::read> texOrig [[texture(0)]],
    texture2d<float, access::read> texBlur [[texture(1)]],
    texture2d<float, access::write> texOut [[texture(2)]],
    constant float& amount [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= texOut.get_width() || gid.y >= texOut.get_height()) return;
    float3 orig = texOrig.read(gid).xyz;
    float3 blur = texBlur.read(gid).xyz;
    texOut.write(float4(orig + amount * (orig - blur), 1.0f), gid);
}

// MARK: - Stage 5: Density Curve Interpolation, DIR Couplers & Film Grain

struct CurveInterpParams {
    int3 counts;
    int3 offsets;
    float3 gamma;
};

// Evaluates 1D linear interpolation with right-biased binary search matching np.interp / fast_interp
inline float interp1d_buf(float x, device const float* xs, device const float* ys, int count) {
    if (count <= 0) return 0.0f;
    if (count == 1) return ys[0];
    if (x <= xs[0]) return ys[0];
    if (x >= xs[count - 1]) return ys[count - 1];
    int lo = 0;
    int hi = count;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (xs[mid] <= x) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    int low = lo - 1;
    float dx = xs[low + 1] - xs[low];
    float t = (dx != 0.0f) ? ((x - xs[low]) / dx) : 0.0f;
    return ys[low] + t * (ys[low + 1] - ys[low]);
}

kernel void interp_exposure_to_density_kernel(
    texture2d<float, access::read> texLogRaw [[texture(0)]],
    texture2d<float, access::write> texDensity [[texture(1)]],
    device const float* xAxis [[buffer(0)]],
    device const float* yVals [[buffer(1)]],
    constant CurveInterpParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= texDensity.get_width() || gid.y >= texDensity.get_height()) return;
    float3 lr = texLogRaw.read(gid).xyz;
    float3 out = float3(
        interp1d_buf(lr.x * p.gamma.x, xAxis + p.offsets.x, yVals + p.offsets.x, p.counts.x),
        interp1d_buf(lr.y * p.gamma.y, xAxis + p.offsets.y, yVals + p.offsets.y, p.counts.y),
        interp1d_buf(lr.z * p.gamma.z, xAxis + p.offsets.z, yVals + p.offsets.z, p.counts.z)
    );
    texDensity.write(float4(out, 1.0f), gid);
}

struct DirCouplersShaderParams {
    float3 densityMax;
    // Columns of couplers_matrix (since contract('ijk,km->ijm', d, M) dots d with column m)
    float3 col0;
    float3 col1;
    float3 col2;
    uint isPositive;
};

kernel void dir_couplers_exposure_correction_kernel(
    texture2d<float, access::read> texDensity [[texture(0)]],
    texture2d<float, access::write> texCorrection [[texture(1)]],
    constant DirCouplersShaderParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= texCorrection.get_width() || gid.y >= texCorrection.get_height()) return;
    float3 d = texDensity.read(gid).xyz;
    float3 silver = (p.isPositive != 0u) ? (p.densityMax - d) : d;
    float3 corr = float3(dot(silver, p.col0), dot(silver, p.col1), dot(silver, p.col2));
    texCorrection.write(float4(corr, 1.0f), gid);
}

kernel void dir_couplers_apply_and_develop_kernel(
    texture2d<float, access::read> texLogRaw [[texture(0)]],
    texture2d<float, access::read> texCorrection [[texture(1)]],
    texture2d<float, access::write> texDensityOut [[texture(2)]],
    device const float* xAxis [[buffer(0)]],
    device const float* yVals0 [[buffer(1)]],
    constant CurveInterpParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= texDensityOut.get_width() || gid.y >= texDensityOut.get_height()) return;
    float3 lr0 = texLogRaw.read(gid).xyz - texCorrection.read(gid).xyz;
    float3 out = float3(
        interp1d_buf(lr0.x * p.gamma.x, xAxis + p.offsets.x, yVals0 + p.offsets.x, p.counts.x),
        interp1d_buf(lr0.y * p.gamma.y, xAxis + p.offsets.y, yVals0 + p.offsets.y, p.counts.y),
        interp1d_buf(lr0.z * p.gamma.z, xAxis + p.offsets.z, yVals0 + p.offsets.z, p.counts.z)
    );
    texDensityOut.write(float4(out, 1.0f), gid);
}

struct MicroStructureParams {
    float mu;
    float sigma;
    uint seedSalt;
};

// MARK: - Dye Cloud Grain (R2 Physical Film-Plane Placement & Pixel-Rect Integration)

inline float erf_approx(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float y = 1.0f - poly * exp(-ax * ax);
    return sign * y;
}

inline float3 sample_bilinear_clamp(
    texture2d<float, access::read> tex,
    float2 coord,
    uint width,
    uint height
) {
    float maxX = float(width - 1u);
    float maxY = float(height - 1u);
    float x = clamp(coord.x, 0.0f, maxX);
    float y = clamp(coord.y, 0.0f, maxY);
    uint x0 = uint(floor(x));
    uint y0 = uint(floor(y));
    uint x1 = min(x0 + 1u, width - 1u);
    uint y1 = min(y0 + 1u, height - 1u);
    float fx = x - float(x0);
    float fy = y - float(y0);
    float3 c00 = tex.read(uint2(x0, y0)).xyz;
    float3 c10 = tex.read(uint2(x1, y0)).xyz;
    float3 c01 = tex.read(uint2(x0, y1)).xyz;
    float3 c11 = tex.read(uint2(x1, y1)).xyz;
    float3 c0 = mix(c00, c10, fx);
    float3 c1 = mix(c01, c11, fx);
    return mix(c0, c1, fy);
}

inline float dye_cloud_layer_prob(
    float deltaD,
    float capLo,
    float capWidth
) {
    if (capWidth <= 1e-6f) return 0.0f;
    return clamp((deltaD - capLo) / capWidth, 0.0f, 1.0f);
}

struct DyeCloudExpectedParams {
    float3 capLo;
    float3 capWidth;
    float3 expectedScale;
};

kernel void dye_cloud_expected_prep_kernel(
    texture2d<float, access::read> texDensityCMY [[texture(0)]],
    texture2d<float, access::write> texExpectedOut [[texture(1)]],
    constant DyeCloudExpectedParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= texExpectedOut.get_width() || gid.y >= texExpectedOut.get_height()) return;
    float3 dCMY = texDensityCMY.read(gid).xyz;
    float3 out = float3(0.0f);
    for (uint ch = 0u; ch < 3u; ++ch) {
        float prob = dye_cloud_layer_prob(dCMY[ch], p.capLo[ch], p.capWidth[ch]);
        // Fixed-count Binomial thinning preserves E[count] = N * prob identically.
        out[ch] = p.expectedScale[ch] * prob;
    }
    texExpectedOut.write(float4(out, 1.0f), gid);
}

struct DyeCloudGrainParams {
    float3 capLo;
    float3 capWidth;
    float3 cellLambda;
    float3 eventMass;
    float3 sigmaUM;
    float pixelSizeUM;
    float cutoffSigmas;
    float cellUM;
    float invErfCutoff;
    float sizeSigmaLnR;
    float sizeMinMult;
    float sizeMaxMult;
    float binomialResidual;
    uint sublayerIndex;
    uint isFirstLayer;
    uint yOffset;
    uint stripHeight;
    uint seedSalt;
};

kernel void dye_cloud_grain_layer_kernel(
    texture2d<float, access::read> texDensityCMY [[texture(0)]],
    texture2d<float, access::read> texExpectedBlurred [[texture(1)]],
    texture2d<float, access::read> texAccumIn [[texture(2)]],
    texture2d<float, access::write> texAccumOut [[texture(3)]],
    constant DyeCloudGrainParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint width = texAccumOut.get_width();
    uint height = texAccumOut.get_height();
    if (gid.x >= width || gid.y >= p.stripHeight) return;
    uint py = gid.y + p.yOffset;
    if (py >= height) return;
    uint2 pix = uint2(gid.x, py);

    // Accumulates only the zero-mean fluctuation δ; spatial DIR and the mean are added afterwards.
    float3 baseAccum = (p.isFirstLayer != 0u) ? float3(0.0f) : texAccumIn.read(pix).xyz;
    float pixelAreaUM2 = p.pixelSizeUM * p.pixelSizeUM;
    float invPixelArea = 1.0f / max(pixelAreaUM2, 1e-12f);
    float maxSigmaUM = max(p.sigmaUM.x, max(p.sigmaUM.y, p.sigmaUM.z));

    float x0 = float(pix.x) * p.pixelSizeUM;
    float x1 = x0 + p.pixelSizeUM;
    float y0 = float(pix.y) * p.pixelSizeUM;
    float y1 = y0 + p.pixelSizeUM;
    float invPixelSize = 1.0f / max(p.pixelSizeUM, 1e-6f);
    float searchRad = p.cutoffSigmas * maxSigmaUM * max(p.sizeMaxMult, 1.0f);
    float halfVarLnR = 0.5f * p.sizeSigmaLnR * p.sizeSigmaLnR;

    int bxMin = int(floor((x0 - searchRad) / p.cellUM));
    int bxMax = int(floor((x1 + searchRad) / p.cellUM));
    int byMin = int(floor((y0 - searchRad) / p.cellUM));
    int byMax = int(floor((y1 + searchRad) / p.cellUM));

    float3 cloudSum = float3(0.0f);

    for (int by = byMin; by <= byMax; ++by) {
        for (int bx = bxMin; bx <= bxMax; ++bx) {
            uint cellKeyX = uint(bx + 1048576);
            uint cellKeyY = uint(by + 1048576);
            for (uint ch = 0u; ch < 3u; ++ch) {
                uint baseRng = rng_init(cellKeyX, cellKeyY, ch, p.sublayerIndex, p.seedSalt);
                int nCrystals = min(max(int(rint(p.cellLambda[ch])), 1), 48);
                float chSigma = p.sigmaUM[ch];
                float chMaxCut = p.cutoffSigmas * chSigma * max(p.sizeMaxMult, 1.0f);
                float chAcc = 0.0f;

                for (int ip = 0; ip < nCrystals; ++ip) {
                    uint rng = pcg_hash(baseRng ^ (uint(ip + 1) * 0x9E3779B9u));
                    float ex = (float(bx) + rng_uniform(rng)) * p.cellUM;
                    float ey = (float(by) + rng_uniform(rng)) * p.cellUM;
                    float uAccept = rng_uniform(rng);

                    if (ex < x0 - chMaxCut || ex > x1 + chMaxCut ||
                        ey < y0 - chMaxCut || ey > y1 + chMaxCut) {
                        continue;
                    }

                    float2 sampleCoord = float2(ex * invPixelSize - 0.5f, ey * invPixelSize - 0.5f);
                    float3 dSample = sample_bilinear_clamp(texDensityCMY, sampleCoord, width, height);
                    float prob = dye_cloud_layer_prob(dSample[ch], p.capLo[ch], p.capWidth[ch]);
                    if (uAccept >= prob) {
                        continue;
                    }

                    float sMult = 1.0f;
                    if (p.sizeSigmaLnR > 0.0f) {
                        uint sizeRng = (pcg_hash(rng) ^ 0xA5A5A5A5u) | 1u;
                        float z = rng_normal(sizeRng);
                        sMult = clamp(exp(p.sizeSigmaLnR * z - halfVarLnR), p.sizeMinMult, p.sizeMaxMult);
                    }

                    float sigK = chSigma * sMult;
                    float cutK = p.cutoffSigmas * sigK;

                    if (ex < x0 - cutK || ex > x1 + cutK ||
                        ey < y0 - cutK || ey > y1 + cutK) {
                        continue;
                    }

                    float ax0 = max(x0 - ex, -cutK);
                    float ax1 = min(x1 - ex, cutK);
                    float ay0 = max(y0 - ey, -cutK);
                    float ay1 = min(y1 - ey, cutK);
                    if (ax1 <= ax0 || ay1 <= ay0) {
                        continue;
                    }

                    float invSqrt2SigK = 0.7071067811865475f / max(sigK, 1e-6f);
                    float ix = (erf_approx(ax1 * invSqrt2SigK) - erf_approx(ax0 * invSqrt2SigK)) * p.invErfCutoff;
                    float iy = (erf_approx(ay1 * invSqrt2SigK) - erf_approx(ay0 * invSqrt2SigK)) * p.invErfCutoff;
                    chAcc += p.eventMass[ch] * (sMult * sMult) * (ix * iy * invPixelArea);
                }
                cloudSum[ch] += chAcc;
            }
        }
    }

    float3 expected = texExpectedBlurred.read(pix).xyz;
    float3 noise = cloudSum - expected;
    texAccumOut.write(float4(baseAccum + noise, 1.0f), pix);
}

struct DyeCloudGaussPostDirParams {
    float3 capLo;
    float3 capWidth;
    float3 calibratedVarianceDensity;
    float dirGamma;
    float binomialResidual;
    uint sublayerIndex;
    uint isFirstLayer;
    uint knotCount;
    uint seedSalt;
    uint _pad0;
    uint _pad1;
};

inline uint dye_cloud_5x5_sym_index(int adx, int ady) {
    int hi = max(adx, ady);
    int lo = min(adx, ady);
    if (hi == 0) return 0u;
    if (hi == 1) return (lo == 0) ? 1u : 2u;
    if (lo == 0) return 3u;
    return (lo == 1) ? 4u : 5u;
}

kernel void dye_cloud_gauss_post_short_dir_kernel(
    texture2d<float, access::read> texDensityCMY [[texture(0)]],
    texture2d<float, access::read> texAccumIn [[texture(1)]],
    texture2d<float, access::write> texAccumOut [[texture(2)]],
    constant DyeCloudGaussPostDirParams& p [[buffer(0)]],
    constant float* firTaps [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint width = texAccumOut.get_width();
    uint height = texAccumOut.get_height();
    if (gid.x >= width || gid.y >= height) return;

    float3 dCMYPix = texDensityCMY.read(gid).xyz;
    float3 baseAccum = (p.isFirstLayer != 0u) ? float3(0.0f) : texAccumIn.read(gid).xyz;
    float3 noise = float3(0.0f);
    uint kMax = max(p.knotCount, 2u) - 1u;
    int maxX = int(width) - 1;
    int maxY = int(height) - 1;

    for (uint ch = 0u; ch < 3u; ++ch) {
        float vCal = p.calibratedVarianceDensity[ch];
        if (vCal <= 0.0f) continue;

        float gD = p.dirGamma * max(dCMYPix[ch], 0.0f);
        float alpha = gD / (1.0f + gD);
        float fIdx = clamp(alpha, 0.0f, 1.0f) * float(kMax);
        uint k0 = min(uint(floor(fIdx)), kMax - 1u);
        uint k1 = k0 + 1u;
        float frac = fIdx - float(k0);
        uint base0 = (ch * p.knotCount + k0) * 6u;
        uint base1 = (ch * p.knotCount + k1) * 6u;

        float taps[6];
        for (uint ti = 0u; ti < 6u; ++ti) {
            taps[ti] = mix(firTaps[base0 + ti], firTaps[base1 + ti], frac);
        }

        float acc = 0.0f;
        for (int dy = -2; dy <= 2; ++dy) {
            int sy = int(gid.y) + dy;
            uint ny = uint(clamp(sy, 0, maxY));
            uint seedY = uint(sy + 1048576);
            int ady = abs(dy);
            for (int dx = -2; dx <= 2; ++dx) {
                int sx = int(gid.x) + dx;
                uint nx = uint(clamp(sx, 0, maxX));
                uint seedX = uint(sx + 1048576);
                float dN = texDensityCMY.read(uint2(nx, ny)).xyz[ch];
                float prob = dye_cloud_layer_prob(dN, p.capLo[ch], p.capWidth[ch]);
                float bf = prob * (1.0f - prob) + p.binomialResidual * prob * prob;
                float stdN = sqrt(max(vCal * bf, 0.0f));
                if (stdN <= 0.0f) continue;
                uint rng = rng_init(seedX, seedY, ch, p.sublayerIndex + 100u, p.seedSalt);
                float w = rng_normal(rng);
                acc += taps[dye_cloud_5x5_sym_index(abs(dx), ady)] * stdN * w;
            }
        }
        noise[ch] = acc;
    }

    texAccumOut.write(float4(baseAccum + noise, 1.0f), gid);
}

struct DyeCloudSpatialDirParams {
    float gamma;
    float tailWeight;
    uint applyTransShift;
    float shiftInvMaxD;
};

struct DyeCloudPreviewProxyLayer {
    float3 capLo;
    float3 capWidth;
    float3 varPerProb;
    float3 c1Px;
    float3 c2Px;
};

struct DyeCloudPreviewProxyParams {
    DyeCloudPreviewProxyLayer layer0;
    DyeCloudPreviewProxyLayer layer1;
    DyeCloudPreviewProxyLayer layer2;
    DyeCloudPreviewProxyLayer layer3;
    DyeCloudPreviewProxyLayer layer4;
    float dirGamma;
    float binomialResidual;
    uint layerCount;
    uint seedSalt;
};

inline float3 receiver_shift(float3 d, float3 shift, constant float3x3* grid, constant float3x3* quadratic) {
    float3 pos = clamp(d / 0.8f, 0.0f, 3.0f);
    uint3 i = min(uint3(pos), 2u);
    float3 f = pos - float3(i);
    uint p = i.x + 4u * i.y + 16u * i.z;
    float3 result = 0.0f;
    for (uint n = 0; n < 8; ++n) {
        uint3 bit = (uint3(n) >> uint3(0, 1, 2)) & 1u;
        float3 w = mix(1.0f - f, f, float3(bit));
        uint k = p + bit.x + 4u * bit.y + 16u * bit.z;
        result += (w.x * w.y * w.z) * (grid[k] * shift + quadratic[k] * (shift * shift));
    }
    return result;
}

// Exact 241-knot per-channel transmittance-preserving density shift LUT lookup.
inline float3 dye_cloud_lookup_trans_shift(
    float3 dCMY,
    constant float4* transShiftLUT,
    float shiftInvMaxD
) {
    float3 shift = float3(0.0f);
    for (uint ch = 0u; ch < 3u; ++ch) {
        float fIdx = clamp(max(dCMY[ch], 0.0f) * shiftInvMaxD, 0.0f, 240.0f);
        uint i0 = min(uint(floor(fIdx)), 239u);
        uint i1 = i0 + 1u;
        float frac = fIdx - float(i0);
        shift[ch] = mix(transShiftLUT[i0][ch], transShiftLUT[i1][ch], frac);
    }
    return shift;
}

kernel void dye_cloud_spatial_dir_apply_kernel(
    texture2d<float, access::read> texDensityCMY [[texture(0)]],
    texture2d<float, access::read> texDelta [[texture(1)]],
    texture2d<float, access::read> texDirGauss [[texture(2)]],
    texture2d<float, access::read> texDirExp [[texture(3)]],
    texture2d<float, access::write> texOut [[texture(4)]],
    constant DyeCloudSpatialDirParams& p [[buffer(0)]],
    constant float4* transShiftLUT [[buffer(1)]],
    constant float3x3* grid [[buffer(2)]],
    constant float3x3* quadratic [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= texOut.get_width() || gid.y >= texOut.get_height()) return;
    float3 dCMY = texDensityCMY.read(gid).xyz;
    float3 delta = texDelta.read(gid).xyz;
    float3 blurG = texDirGauss.read(gid).xyz;
    float3 blurE = texDirExp.read(gid).xyz;
    float3 kDelta = mix(blurG, blurE, p.tailWeight);
    float3 posD = max(dCMY, float3(0.0f));
    float3 gD = p.gamma * posD;
    float3 alpha = gD / (1.0f + gD);
    float3 deltaOut = delta - alpha * kDelta;
    float3 shift = (p.applyTransShift != 0u) ? receiver_shift(dCMY, dye_cloud_lookup_trans_shift(dCMY, transShiftLUT, p.shiftInvMaxD), grid, quadratic) : float3(0.0f);
    texOut.write(float4(dCMY + deltaOut + shift, 1.0f), gid);
}

kernel void dye_cloud_gauss_tail_apply_kernel(
    texture2d<float, access::read> texDensityCMY [[texture(0)]],
    texture2d<float, access::read> texBase [[texture(1)]],
    texture2d<float, access::read> texDeltaGauss [[texture(2)]],
    texture2d<float, access::read> texGaussExp [[texture(3)]],
    texture2d<float, access::write> texOut [[texture(4)]],
    constant DyeCloudSpatialDirParams& p [[buffer(0)]],
    constant float4* transShiftLUT [[buffer(1)]],
    constant float3x3* grid [[buffer(2)]],
    constant float3x3* quadratic [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= texOut.get_width() || gid.y >= texOut.get_height()) return;
    float3 dCMY = texDensityCMY.read(gid).xyz;
    float3 baseVal = texBase.read(gid).xyz;
    float3 deltaG = texDeltaGauss.read(gid).xyz;
    float3 blurE = texGaussExp.read(gid).xyz;
    float3 posD = max(dCMY, float3(0.0f));
    float3 gD = p.gamma * posD;
    float3 alpha = gD / (1.0f + gD);
    float3 beta = (p.tailWeight * alpha) / max(1.0f - (1.0f - p.tailWeight) * alpha, 1e-5f);
    float3 deltaOut = deltaG - beta * blurE;
    float3 shift = (p.applyTransShift != 0u) ? receiver_shift(dCMY, dye_cloud_lookup_trans_shift(dCMY, transShiftLUT, p.shiftInvMaxD), grid, quadratic) : float3(0.0f);
    texOut.write(float4(baseVal + deltaOut + shift, 1.0f), gid);
}

kernel void dye_cloud_preview_proxy_kernel(
    texture2d<float, access::read> texDensityCMY [[texture(0)]],
    texture2d<float, access::write> texGrainOut [[texture(1)]],
    constant DyeCloudPreviewProxyParams& p [[buffer(0)]],
    constant float3x3* grid [[buffer(1)]],
    constant float3x3* quadratic [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= texGrainOut.get_width() || gid.y >= texGrainOut.get_height()) return;
    float3 dCMY = texDensityCMY.read(gid).xyz;
    DyeCloudPreviewProxyLayer layers[5] = { p.layer0, p.layer1, p.layer2, p.layer3, p.layer4 };
    uint nLayers = min(p.layerCount, 5u);
    float3 out = dCMY;
    float3 shift;

    for (uint ch = 0u; ch < 3u; ++ch) {
        float gD = p.dirGamma * max(dCMY[ch], 0.0f);
        float alpha = gD / (1.0f + gD);
        float totalVar = 0.0f;
        for (uint sl = 0u; sl < nLayers; ++sl) {
            DyeCloudPreviewProxyLayer L = layers[sl];
            float prob = dye_cloud_layer_prob(dCMY[ch], L.capLo[ch], L.capWidth[ch]);
            float binomFactor = prob * (1.0f - prob) + p.binomialResidual * prob * prob;
            float mDir = max(0.0f, 1.0f - 2.0f * L.c1Px[ch] * alpha + L.c2Px[ch] * alpha * alpha);
            totalVar += L.varPerProb[ch] * binomFactor * mDir;
        }
        uint rng = rng_init(gid.x, gid.y, ch, 200u, p.seedSalt);
        shift[ch] = 1.151292546497023f * max(totalVar, 0.0f);
        out[ch] = dCMY[ch] + sqrt(max(totalVar, 0.0f)) * rng_normal(rng);
    }

    texGrainOut.write(float4(out + receiver_shift(dCMY, shift, grid, quadratic), 1.0f), gid);
}

// MARK: - Stage 6: Enlarger 3D LUT Build & Lookup

struct BuildLUT3DParams {
    float3 dataMin;
    float3 stepDelta;
    float3 postScale;
    float3 postBias;
    uint steps;
    uint wlCount;
};

inline float3 evaluate_spectral_lut_voxel(
    uint3 gid,
    device const float4* channelDensityBase,
    device const float4* weightedSpectrum,
    constant BuildLUT3DParams& p
) {
    float3 cmy = p.dataMin + float3(float(gid.x), float(gid.y), float(gid.z)) * p.stepDelta;
    float3 acc = float3(0.0f);
    for (uint wl = 0u; wl < p.wlCount; ++wl) {
        float4 cd = channelDensityBase[wl];
        float d = dot(cmy, cd.xyz) + cd.w;
        float trans = exp2(-d * 3.3219280948873623f);
        if (isfinite(trans)) {
            acc += trans * weightedSpectrum[wl].xyz;
        }
    }
    float3 val = max(acc * p.postScale + p.postBias, float3(0.0f));
    return log10(val + 1e-10f);
}

kernel void build_enlarger_3d_lut_kernel(
    device const float4* channelDensityBase [[buffer(0)]],
    device const float4* weightedSpectrum [[buffer(1)]],
    constant BuildLUT3DParams& p [[buffer(2)]],
    texture3d<float, access::write> lutOut [[texture(0)]],
    uint3 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.steps || gid.y >= p.steps || gid.z >= p.steps) return;
    float3 logRaw = evaluate_spectral_lut_voxel(gid, channelDensityBase, weightedSpectrum, p);
    lutOut.write(float4(logRaw, 1.0f), gid);
}

kernel void build_scanner_3d_lut_kernel(
    device const float4* channelDensityBase [[buffer(0)]],
    device const float4* weightedSpectrum [[buffer(1)]],
    constant BuildLUT3DParams& p [[buffer(2)]],
    texture3d<float, access::write> lutOut [[texture(0)]],
    uint3 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.steps || gid.y >= p.steps || gid.z >= p.steps) return;
    float3 logXYZ = evaluate_spectral_lut_voxel(gid, channelDensityBase, weightedSpectrum, p);
    lutOut.write(float4(logXYZ, 1.0f), gid);
}

struct EnlargerLUTParams {
    float3 dataMin;
    float3 invSpan;
    float postExposureScale;
    uint applyLog10;
};

kernel void enlarger_3d_lut_lookup(
    texture2d<float, access::read> texFilmCMY [[texture(0)]],
    texture3d<float, access::read> enlargerLUT [[texture(1)]],
    texture2d<float, access::write> texRawOut [[texture(2)]],
    constant EnlargerLUTParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= texRawOut.get_width() || gid.y >= texRawOut.get_height()) return;
    float3 cmy = texFilmCMY.read(gid).xyz;
    float3 uvw = (cmy - p.dataMin) * p.invSpan;
    float3 logRaw = sample_3d_lut_trilinear(enlargerLUT, uvw);
    float3 raw = min(exp2(logRaw * 3.3219280948873623f) * p.postExposureScale, float3(65000.0f));
    if (p.applyLog10 != 0u) {
        raw = log10(max(raw, 0.0f) + 1e-10f);
    }
    texRawOut.write(float4(raw, 1.0f), gid);
}

// MARK: - Stage 7: Scanner 3D LUT Lookup, Glare, XYZ->RGB, Output Gamut Compression, CCTF

struct ScannerLUTParams {
    float3 dataMin;
    float3 invSpan;
};

kernel void scanner_3d_lut_lookup(
    texture2d<float, access::read> texCMY [[texture(0)]],
    texture3d<float, access::read> scannerLUT [[texture(1)]],
    texture2d<float, access::write> texOut [[texture(2)]],
    constant ScannerLUTParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= texOut.get_width() || gid.y >= texOut.get_height()) return;
    float3 cmy = texCMY.read(gid).xyz;
    float3 uvw = (cmy - p.dataMin) * p.invSpan;
    float3 val = sample_3d_lut_trilinear(scannerLUT, uvw);
    texOut.write(float4(val, 1.0f), gid);
}

// MARK: - Digital Scan Inversion, Deterministic Balance Proxy, Chroma NR & Luma USM

kernel void pow10_kernel(
    texture2d<float, access::read> texIn [[texture(0)]],
    texture2d<float, access::write> texOut [[texture(1)]],
    constant ScaleLogParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= texOut.get_width() || gid.y >= texOut.get_height()) return;
    float3 v = texIn.read(gid).xyz;
    float3 t = exp2(clamp(v, float3(-10.0f), float3(6.0f)) * 3.3219280948873623f) * p.scale + p.bias;
    texOut.write(float4(max(t, float3(0.0f)), 1.0f), gid);
}

kernel void downsample_box_2d_kernel(
    texture2d<float, access::read> texSrc [[texture(0)]],
    texture2d<float, access::write> texDst [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint dstW = texDst.get_width();
    uint dstH = texDst.get_height();
    if (gid.x >= dstW || gid.y >= dstH) return;
    uint srcW = texSrc.get_width();
    uint srcH = texSrc.get_height();
    uint x0 = (gid.x * srcW) / dstW;
    uint x1 = max(x0 + 1u, ((gid.x + 1u) * srcW) / dstW);
    uint y0 = (gid.y * srcH) / dstH;
    uint y1 = max(y0 + 1u, ((gid.y + 1u) * srcH) / dstH);
    float3 acc = float3(0.0f);
    uint count = 0u;
    for (uint y = y0; y < min(y1, srcH); ++y) {
        for (uint x = x0; x < min(x1, srcW); ++x) {
            acc += texSrc.read(uint2(x, y)).xyz;
            count += 1u;
        }
    }
    float3 avg = (count > 0u) ? (acc / float(count)) : float3(0.0f);
    texDst.write(float4(avg, 1.0f), gid);
}

kernel void scanner_sample_axis_kernel(
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    device const uint* offsets [[buffer(0)]],
    device const float2* taps [[buffer(1)]],
    constant uint& axis [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
    uint i = gid[axis];
    float3 value = 0.0f;
    for (uint j = offsets[i]; j < offsets[i + 1]; ++j) {
        uint2 pos = gid;
        pos[axis] = uint(taps[j].x);
        value += src.read(pos).xyz * taps[j].y;
    }
    dst.write(float4(value, 1.0f), gid);
}

struct DigitalScanInvertParams {
    float3 baseDensity;
    float3 unmixRow0;
    float3 unmixRow1;
    float3 unmixRow2;
    float3 invGamma;
    float3 balanceGain;
    float3 balanceOffset;
    float3 colorGain;
    float toneGamma;
    float toneDMax;
    float toneStrength;
    float bwScaleM;
    float bwOffsetQ;
    uint isPositive;
    float labDMaxScale;
};

inline float3 apply_scanner_tone_curve(float3 rgb, float gamma, float dMax, float strength) {
    const float midgray = 0.184f;
    const float dMid = 0.7351821769904635f; // -log10(0.184)
    float safeDMax = max(dMax, dMid + 0.25f);
    float ratioMinusOne = (safeDMax / dMid) - 1.0f;
    float k = gamma / (dMid * (1.0f - dMid / safeDMax));
    float s = clamp(strength, 0.0f, 1.0f);
    float3 v = max(rgb, float3(0.0f));
    float3 u = log10(max(v, float3(1e-6f)) / midgray);
    float3 ku = clamp(k * u, float3(-30.0f), float3(30.0f));
    float3 d = safeDMax / (1.0f + ratioMinusOne * exp(ku));
    float3 curved = exp2(-d * 3.3219280948873623f);
    return mix(v, curved, s);
}

// Fast math leaves pow(0, 1/3) undefined, so zero transmission is handled explicitly.
static inline float slide_cbrt(float x) {
    return x > 0.0f ? pow(x, 1.0f / 3.0f) : 0.0f;
}

kernel void digital_scan_invert_balance_kernel(
    texture2d<float, access::read> texLinearT [[texture(0)]],
    texture2d<float, access::write> texOut [[texture(1)]],
    constant DigitalScanInvertParams& p [[buffer(0)]],
    constant float3* m [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= texOut.get_width() || gid.y >= texOut.get_height()) return;
    float3 linRGB;
    if (p.isPositive != 0u) {
        float3 t = max(texLinearT.read(gid).xyz, float3(0.0f));
        float r = t.x, g = t.y, b = t.z;
        float3 rgb = m[0]*r + m[1]*g + m[2]*b;
        rgb += m[3]*sqrt(r*g) + m[4]*sqrt(g*b) + m[5]*sqrt(r*b);
        rgb += m[6]*slide_cbrt(r*g*g) + m[7]*slide_cbrt(g*b*b) + m[8]*slide_cbrt(r*b*b);
        rgb += m[9]*slide_cbrt(g*r*r) + m[10]*slide_cbrt(b*g*g) + m[11]*slide_cbrt(b*r*r);
        rgb += m[12]*slide_cbrt(r*g*b);
        linRGB = max(rgb, float3(0.0f)) * p.colorGain;
    } else {
        float3 T = max(texLinearT.read(gid).xyz, float3(1e-5f));
        float3 d = -log10(T) - p.baseDensity;
        float3 dUnmixed = float3(
            dot(p.unmixRow0, d),
            dot(p.unmixRow1, d),
            dot(p.unmixRow2, d)
        );
        float3 logE = dUnmixed * p.invGamma;
        float3 posLin = 0.184f * exp2(clamp(logE, float3(-6.0f), float3(6.0f)) * 3.3219280948873623f);
        linRGB = max(posLin * p.balanceGain + p.balanceOffset, float3(0.0f)) * p.colorGain;
        float3 v = linRGB;
        if (p.toneGamma > 0.0f && p.toneStrength > 0.0f) {
            linRGB = apply_scanner_tone_curve(linRGB, p.toneGamma, p.toneDMax, p.toneStrength);
        }
        if (p.labDMaxScale > 0.0f) {
            const float3 luma = float3(0.2126f, 0.7152f, 0.0722f);
            float y = dot(clamp(linRGB * p.bwScaleM + p.bwOffsetQ, 0.0f, 16.0f), luma);
            float3 u = log10(max(v, 1e-6f) / 0.184f);
            float3 t = exp2(float3(dot(m[3], u), dot(m[4], u), dot(m[5], u)) * 3.3219281f);
            float3 f = 0.184f * max(float3(dot(m[0], t), dot(m[1], t), dot(m[2], t)), 1e-7f);
            if (p.toneStrength > 0.0f) {
                f = apply_scanner_tone_curve(f, p.toneGamma, p.toneDMax * p.labDMaxScale, p.toneStrength);
            }
            f *= dot(linRGB, luma) / max(dot(f, luma), 1e-9f);
            float3 c = (f - dot(f, luma)) * max(p.bwScaleM, 0.0f);
            float d = -min(c.x, min(c.y, c.z)) / max(y, 1e-9f);
            if (d > 0.8f) {
                c *= (0.8f + 0.2f * (1.0f - exp(-(d - 0.8f) / 0.2f))) / d;
            }
            texOut.write(float4(clamp(y + c, 0.0f, 16.0f), 1.0f), gid);
            return;
        }
    }
    linRGB = clamp(linRGB * p.bwScaleM + float3(p.bwOffsetQ), float3(0.0f), float3(16.0f));
    texOut.write(float4(linRGB, 1.0f), gid);
}

struct ChromaNRParams {
    float amount;
};

kernel void chroma_nr_kernel(
    texture2d<float, access::read> texOrig [[texture(0)]],
    texture2d<float, access::read> texBlur [[texture(1)]],
    texture2d<float, access::write> texOut [[texture(2)]],
    constant ChromaNRParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= texOut.get_width() || gid.y >= texOut.get_height()) return;
    float3 orig = texOrig.read(gid).xyz;
    float3 blur = texBlur.read(gid).xyz;
    const float3 lumaW = float3(0.2126f, 0.7152f, 0.0722f);
    float yOrig = dot(orig, lumaW);
    float yBlur = dot(blur, lumaW);
    float3 cOrig = orig - float3(yOrig);
    float3 cBlur = blur - float3(yBlur);
    float3 cOut = mix(cOrig, cBlur, clamp(p.amount, 0.0f, 1.0f));
    texOut.write(float4(float3(yOrig) + cOut, 1.0f), gid);
}

kernel void luma_unsharp_combine_kernel(
    texture2d<float, access::read> texOrig [[texture(0)]],
    texture2d<float, access::read> texBlur [[texture(1)]],
    texture2d<float, access::write> texOut [[texture(2)]],
    constant float& amount [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= texOut.get_width() || gid.y >= texOut.get_height()) return;
    float3 orig = texOrig.read(gid).xyz;
    float3 blur = texBlur.read(gid).xyz;
    const float3 lumaW = float3(0.2126f, 0.7152f, 0.0722f);
    float yDetail = dot(orig - blur, lumaW);
    texOut.write(float4(orig + float3(yDetail * amount), 1.0f), gid);
}

kernel void glare_generate_field_kernel(
    texture2d<float, access::write> texGlare [[texture(0)]],
    constant MicroStructureParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= texGlare.get_width() || gid.y >= texGlare.get_height()) return;
    uint rng = rng_init(gid.x, gid.y, 0u, 77u, p.seedSalt);
    float z = rng_normal(rng);
    float g = exp(p.mu + p.sigma * z);
    texGlare.write(float4(g, g, g, 1.0f), gid);
}

inline float reinhard_knee_f(float d, float threshold, float limit, float power) {
    if (limit <= threshold + 1e-6f) return min(d, limit);
    if (d <= threshold) return d;
    float scale = limit - threshold;
    float x = (d - threshold) / scale;
    float safePower = max(power, 1e-4f);
    float y = x / pow(1.0f + pow(x, safePower), 1.0f / safePower);
    return threshold + scale * y;
}

inline float3 xyz_to_oklab_f(float3 xyz) {
    float l =  0.8189330101f * xyz.x + 0.3618667424f * xyz.y - 0.1288597137f * xyz.z;
    float m =  0.0329845436f * xyz.x + 0.9293118715f * xyz.y + 0.0361456387f * xyz.z;
    float s =  0.0482003018f * xyz.x + 0.2643662691f * xyz.y + 0.6338517070f * xyz.z;
    float l_ = spow_f(l, 1.0f / 3.0f);
    float m_ = spow_f(m, 1.0f / 3.0f);
    float s_ = spow_f(s, 1.0f / 3.0f);
    return float3(
        0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_,
        1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_,
        0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_
    );
}

inline float3 oklab_to_xyz_f(float3 lab) {
    float l_ = lab.x + 0.3963377774f * lab.y + 0.2158037573f * lab.z;
    float m_ = lab.x - 0.1055613458f * lab.y - 0.0638541728f * lab.z;
    float s_ = lab.x - 0.0894841775f * lab.y - 1.2914855480f * lab.z;
    float l = l_ * l_ * l_;
    float m = m_ * m_ * m_;
    float s = s_ * s_ * s_;
    return float3(
         1.2270138511f * l - 0.5577999807f * m + 0.2812561490f * s,
        -0.0405801784f * l + 1.1122568696f * m - 0.0716766787f * s,
        -0.0763812845f * l - 0.4214819784f * m + 1.5861632204f * s
    );
}

inline float oklab_L_to_oklrab_Lr_f(float L) {
    constexpr float k1 = 0.206f;
    constexpr float k2 = 0.03f;
    constexpr float k3 = (1.0f + k1) / (1.0f + k2);
    float t = k3 * L - k1;
    return 0.5f * (t + sqrt(max(t * t + 4.0f * k2 * k3 * L, 0.0f)));
}

inline float lookup_c_max(texture2d<float, access::read> cMaxTex, float L, float h, float lMin, float lMax) {
    int nH = int(cMaxTex.get_width());
    int nL = int(cMaxTex.get_height());
    constexpr float twoPi = 6.28318530718f;
    constexpr float pi = 3.14159265359f;

    float clampedL = clamp(L, lMin, lMax);
    float lIdx = (clampedL - lMin) / max(lMax - lMin, 1e-6f) * float(nL - 1);
    int lLo = clamp(int(floor(lIdx)), 0, nL - 2);
    int lHi = lLo + 1;
    float lFrac = lIdx - float(lLo);

    float hStep = twoPi / float(nH);
    float hIdx = (h + pi) / hStep;
    int hLo = int(floor(hIdx)) % nH;
    if (hLo < 0) hLo += nH;
    int hHi = (hLo + 1) % nH;
    float hFrac = hIdx - floor(hIdx);

    float v00 = cMaxTex.read(uint2(uint(hLo), uint(lLo))).x;
    float v01 = cMaxTex.read(uint2(uint(hHi), uint(lLo))).x;
    float v10 = cMaxTex.read(uint2(uint(hLo), uint(lHi))).x;
    float v11 = cMaxTex.read(uint2(uint(hHi), uint(lHi))).x;
    return mix(mix(v00, v01, hFrac), mix(v10, v11, hFrac), lFrac);
}

inline float pq_encode_jz_f(float c) {
    constexpr float c1 = 0.8359375f;
    constexpr float c2 = 18.8515625f;
    constexpr float c3 = 18.6875f;
    constexpr float m1 = 0.1593017578125f;
    constexpr float m2 = 134.034375f;
    float yp = spow_f(c / 10000.0f, m1);
    return spow_f((c1 + c2 * yp) / (1.0f + c3 * yp), m2);
}

inline float pq_decode_jz_f(float n) {
    constexpr float c1 = 0.8359375f;
    constexpr float c2 = 18.8515625f;
    constexpr float c3 = 18.6875f;
    constexpr float invM1 = 1.0f / 0.1593017578125f;
    constexpr float invM2 = 1.0f / 134.034375f;
    float vp = spow_f(n, invM2);
    float num = max(0.0f, vp - c1);
    float den = max(c2 - c3 * vp, 1e-12f);
    float l = spow_f(num / den, invM1);
    return 10000.0f * l;
}

inline float3 xyz_to_jzazbz_f(float3 xyzAbs) {
    constexpr float b = 1.15f;
    constexpr float g = 0.66f;
    constexpr float d = -0.56f;
    constexpr float d0 = 1.6295499532821566e-11f;
    float xp = b * xyzAbs.x - (b - 1.0f) * xyzAbs.z;
    float yp = g * xyzAbs.y - (g - 1.0f) * xyzAbs.x;
    float l =  0.41478972f * xp + 0.579999f * yp + 0.014648f * xyzAbs.z;
    float m = -0.20151f    * xp + 1.120649f * yp + 0.0531008f * xyzAbs.z;
    float s = -0.0166008f  * xp + 0.2648f   * yp + 0.6684799f * xyzAbs.z;
    float lp = pq_encode_jz_f(l);
    float mp = pq_encode_jz_f(m);
    float sp = pq_encode_jz_f(s);
    float iz = 0.5f * lp + 0.5f * mp;
    float az = 3.524f * lp - 4.066708f * mp + 0.542708f * sp;
    float bz = 0.199076f * lp + 1.096799f * mp - 1.295875f * sp;
    float jz = ((1.0f + d) * iz) / max(1.0f + d * iz, 1e-9f) - d0;
    return float3(jz, az, bz);
}

inline float3 jzazbz_to_xyz_f(float3 jab) {
    constexpr float b = 1.15f;
    constexpr float g = 0.66f;
    constexpr float d = -0.56f;
    constexpr float d0 = 1.6295499532821566e-11f;
    float jzD0 = jab.x + d0;
    float iz = jzD0 / max(1.0f + d - d * jzD0, 1e-9f);
    float lp = iz + 0.1386050433f * jab.y + 0.0580473162f * jab.z;
    float mp = iz - 0.1386050433f * jab.y - 0.0580473162f * jab.z;
    float sp = iz - 0.0960192420f * jab.y - 0.8118918961f * jab.z;
    float l = pq_decode_jz_f(lp);
    float m = pq_decode_jz_f(mp);
    float s = pq_decode_jz_f(sp);
    float xp =  1.9242264358f * l - 1.0047923126f * m + 0.0376514040f * s;
    float yp =  0.3503167621f * l + 0.7264811939f * m - 0.0653844229f * s;
    float zp = -0.0909828110f * l - 0.3127282905f * m + 1.5227665613f * s;
    float x = (xp + (b - 1.0f) * zp) / b;
    float y = (yp + (g - 1.0f) * x) / g;
    return float3(x, y, zp);
}

inline float cam16_compress_fwd_scalar(float v, float fL) {
    float s = (v > 0.0f) ? 1.0f : ((v < 0.0f) ? -1.0f : 0.0f);
    float flv = spow_f(fL * fabs(v) / 100.0f, 0.42f);
    return (400.0f * s * flv) / (27.13f + flv) + 0.1f;
}

inline float cam16_compress_inv_scalar(float v, float fL) {
    float vm = v - 0.1f;
    float s = (vm > 0.0f) ? 1.0f : ((vm < 0.0f) ? -1.0f : 0.0f);
    float av = min(fabs(vm), 399.999f);
    return s * (100.0f / fL) * spow_f((27.13f * av) / (400.0f - av), 1.0f / 0.42f);
}

inline float3 xyz_to_cam16ucs_f(
    float3 xyzUnit,
    float3 dRGB,
    float fL,
    float nBB,
    float zVal,
    float aW,
    float nVal,
    float pow029Scale,
    float fL025
) {
    constexpr float c1 = 0.007f;
    constexpr float c2 = 0.0228f;
    constexpr float camC = 0.69f;
    float3 xyz = xyzUnit * 100.0f;
    float3 rgb = float3(
         0.401288f * xyz.x + 0.650173f * xyz.y - 0.051461f * xyz.z,
        -0.250268f * xyz.x + 1.204414f * xyz.y + 0.045854f * xyz.z,
        -0.002079f * xyz.x + 0.048952f * xyz.y + 0.953127f * xyz.z
    );
    float3 rgbC = dRGB * rgb;
    float3 rgbA = float3(
        cam16_compress_fwd_scalar(rgbC.x, fL),
        cam16_compress_fwd_scalar(rgbC.y, fL),
        cam16_compress_fwd_scalar(rgbC.z, fL)
    );
    float a = rgbA.x - (12.0f / 11.0f) * rgbA.y + (1.0f / 11.0f) * rgbA.z;
    float b = (rgbA.x + rgbA.y - 2.0f * rgbA.z) / 9.0f;
    float hRad = atan2(b, a);
    if (hRad < 0.0f) hRad += 6.28318530718f;
    float eT = 0.25f * (cos(2.0f + hRad) + 3.8f);
    float aStim = (2.0f * rgbA.x + rgbA.y + 0.05f * rgbA.z - 0.305f) * nBB;
    float J = 100.0f * spow_f(aStim / aW, camC * zVal);
    float denomT = rgbA.x + rgbA.y + (21.0f / 20.0f) * rgbA.z;
    float abMag = sqrt(a * a + b * b);
    float t = (fabs(denomT) > 1e-12f)
        ? ((50000.0f / 13.0f) * nBB) * (eT * abMag / denomT)
        : 0.0f;
    float C = spow_f(t, 0.9f) * spow_f(J / 100.0f, 0.5f) * pow029Scale;
    float M = C * fL025;
    float jp = ((1.0f + 100.0f * c1) * J) / (1.0f + c1 * J);
    float mp = (1.0f / c2) * log(1.0f + c2 * M);
    float invAb = (abMag > 1e-12f) ? (mp / abMag) : 0.0f;
    return float3(jp, a * invAb, b * invAb);
}

inline float3 cam16ucs_to_xyz_f(
    float3 jab,
    float3 dRGB,
    float fL,
    float nBB,
    float zVal,
    float aW,
    float nVal,
    float pow029Scale,
    float fL025
) {
    constexpr float c1 = 0.007f;
    constexpr float c2 = 0.0228f;
    constexpr float camC = 0.69f;
    float jp = jab.x;
    float ap = jab.y;
    float bp = jab.z;
    float J = jp / max(1.0f + c1 * (100.0f - jp), 1e-9f);
    float mp = length(float2(ap, bp));
    float M = (exp(c2 * mp) - 1.0f) / c2;
    float hRad = atan2(bp, ap);
    if (hRad < 0.0f) hRad += 6.28318530718f;
    float C = M / fL025;
    float jPrime = max(J, 1e-7f);
    float t = spow_f(C / (sqrt(jPrime / 100.0f) * pow029Scale), 1.0f / 0.9f);
    float eT = 0.25f * (cos(2.0f + hRad) + 3.8f);
    float A = aW * spow_f(J / 100.0f, 1.0f / (camC * zVal));
    float p2 = A / nBB + 0.305f;
    constexpr float p3 = 21.0f / 20.0f;
    float invMp = (mp > 1e-12f) ? (1.0f / mp) : 0.0f;
    float cosHr = (mp > 1e-12f) ? (ap * invMp) : 1.0f;
    float sinHr = (mp > 1e-12f) ? (bp * invMp) : 0.0f;
    float numVal = p2 * (2.0f + p3) * (460.0f / 1403.0f);
    float a = 0.0f;
    float b = 0.0f;
    if (fabs(t) > 1e-7f) {
        float p1 = ((50000.0f / 13.0f) * nBB * eT) / t;
        if (fabs(sinHr) >= fabs(cosHr)) {
            float p4 = p1 / sinHr;
            float cosOverSin = cosHr / sinHr;
            b = numVal / (p4 + (2.0f + p3) * (220.0f / 1403.0f) * cosOverSin - (27.0f / 1403.0f) + p3 * (6300.0f / 1403.0f));
            a = b * cosOverSin;
        } else {
            float p5 = p1 / cosHr;
            float sinOverCos = sinHr / cosHr;
            a = numVal / (p5 + (2.0f + p3) * (220.0f / 1403.0f) - ((27.0f / 1403.0f) - p3 * (6300.0f / 1403.0f)) * sinOverCos);
            b = a * sinOverCos;
        }
    }
    constexpr float inv1403 = 1.0f / 1403.0f;
    float3 rgbA = float3(
        (460.0f * p2 + 451.0f * a + 288.0f * b) * inv1403,
        (460.0f * p2 - 891.0f * a - 261.0f * b) * inv1403,
        (460.0f * p2 - 220.0f * a - 6300.0f * b) * inv1403
    );
    float3 rgbC = float3(
        cam16_compress_inv_scalar(rgbA.x, fL),
        cam16_compress_inv_scalar(rgbA.y, fL),
        cam16_compress_inv_scalar(rgbA.z, fL)
    );
    float3 rgb = rgbC / dRGB;
    float3 xyz100 = float3(
         1.8620678551f * rgb.x - 1.0112546305f * rgb.y + 0.1491867754f * rgb.z,
         0.3875265432f * rgb.x + 0.6214474419f * rgb.y - 0.0089739852f * rgb.z,
        -0.0158414988f * rgb.x - 0.0341229380f * rgb.y + 1.0499644369f * rgb.z
    );
    return xyz100 / 100.0f;
}

struct ScannerXYZToRGBParams {
    float3 scanXyzToRgbRow0;
    float3 scanXyzToRgbRow1;
    float3 scanXyzToRgbRow2;
    float3 csRgbToXyzRow0;
    float3 csRgbToXyzRow1;
    float3 csRgbToXyzRow2;
    float3 csXyzToRgbRow0;
    float3 csXyzToRgbRow1;
    float3 csXyzToRgbRow2;
    float3 illuminantXYZ;
    float3 chromaKnee;
    float3 lightnessKnee;
    float3 cam16DRGB;
    float bwScaleM;
    float bwOffsetQ;
    float lightnessWhite;
    float cMaxLMin;
    float cMaxLMax;
    float cam16FL;
    float cam16NBB;
    float cam16Z;
    float cam16AW;
    float cam16N;
    float cam16Pow029Scale;
    float cam16FL025;
    uint applyBWCorr;
    uint inputIsLogXYZ;
    uint hasGlare;
    // gamutAlgo: 0=off, 1=aces_rgc, 2=oklch, 3=oklrab, 4=jzazbz, 5=cam16ucs
    uint gamutAlgo;
    uint applyLightnessComp;
    uint cctfType;
};

kernel void scanner_xyz_to_rgb_gamut_kernel(
    texture2d<float, access::read> texXYZ [[texture(0)]],
    texture2d<float, access::read> texGlare [[texture(1)]],
    texture2d<float, access::read> cMaxTex [[texture(2)]],
    texture2d<float, access::write> texRGBOut [[texture(3)]],
    constant ScannerXYZToRGBParams& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= texRGBOut.get_width() || gid.y >= texRGBOut.get_height()) return;
    float3 xyz = texXYZ.read(gid).xyz;
    if (p.inputIsLogXYZ != 0u) {
        xyz = exp2(xyz * 3.3219280948873623f);
    }
    if (p.applyBWCorr != 0u) {
        float y = xyz.y;
        float yCorr = clamp(p.bwScaleM * y + p.bwOffsetQ, 0.0f, 1.0f);
        xyz *= yCorr / (y + 1e-10f);
    }
    if (p.hasGlare != 0u) {
        float g = texGlare.read(gid).x / 100.0f;
        xyz += g * p.illuminantXYZ;
    }

    float3 rgb = float3(
        dot(p.scanXyzToRgbRow0, xyz),
        dot(p.scanXyzToRgbRow1, xyz),
        dot(p.scanXyzToRgbRow2, xyz)
    );

    if (p.gamutAlgo == 1u) {
        // aces_rgc
        float ach = max(rgb.x, max(rgb.y, rgb.z));
        if (ach > 1e-12f) {
            float dr = reinhard_knee_f((ach - rgb.x) / ach, p.chromaKnee.x, p.chromaKnee.y, p.chromaKnee.z);
            float dg = reinhard_knee_f((ach - rgb.y) / ach, p.chromaKnee.x, p.chromaKnee.y, p.chromaKnee.z);
            float db = reinhard_knee_f((ach - rgb.z) / ach, p.chromaKnee.x, p.chromaKnee.y, p.chromaKnee.z);
            rgb = ach * float3(1.0f - dr, 1.0f - dg, 1.0f - db);
        }
    } else if (p.gamutAlgo == 2u || p.gamutAlgo == 3u) {
        // oklch (2) or oklrab (3)
        float3 xyzCS = float3(
            dot(p.csRgbToXyzRow0, rgb),
            dot(p.csRgbToXyzRow1, rgb),
            dot(p.csRgbToXyzRow2, rgb)
        );
        float3 lab = xyz_to_oklab_f(xyzCS);
        float L = lab.x;
        if (p.applyLightnessComp != 0u) {
            L = reinhard_knee_f(L, p.lightnessKnee.x, p.lightnessKnee.y, p.lightnessKnee.z);
        }
        float lookupL = (p.gamutAlgo == 3u) ? oklab_L_to_oklrab_Lr_f(L) : L;
        float C = length(float2(lab.y, lab.z));
        float h = atan2(lab.z, lab.y);
        float cMax = max(lookup_c_max(cMaxTex, lookupL, h, p.cMaxLMin, p.cMaxLMax), 1e-9f);
        float dComp = reinhard_knee_f(C / cMax, p.chromaKnee.x, p.chromaKnee.y, p.chromaKnee.z);
        float scaleC = (C > 1e-12f) ? ((dComp * cMax) / C) : 0.0f;
        float3 xyzNew = oklab_to_xyz_f(float3(L, lab.y * scaleC, lab.z * scaleC));
        rgb = float3(
            dot(p.csXyzToRgbRow0, xyzNew),
            dot(p.csXyzToRgbRow1, xyzNew),
            dot(p.csXyzToRgbRow2, xyzNew)
        );
    } else if (p.gamutAlgo == 4u) {
        // jzazbz
        float3 xyzCS = float3(
            dot(p.csRgbToXyzRow0, rgb),
            dot(p.csRgbToXyzRow1, rgb),
            dot(p.csRgbToXyzRow2, rgb)
        );
        float3 jab = xyz_to_jzazbz_f(xyzCS * 100.0f);
        float jz = jab.x;
        if (p.applyLightnessComp != 0u) {
            float lNorm = jz / max(p.lightnessWhite, 1e-9f);
            jz = reinhard_knee_f(lNorm, p.lightnessKnee.x, p.lightnessKnee.y, p.lightnessKnee.z) * p.lightnessWhite;
        }
        float C = length(float2(jab.y, jab.z));
        float h = atan2(jab.z, jab.y);
        float cMax = max(lookup_c_max(cMaxTex, jz, h, p.cMaxLMin, p.cMaxLMax), 1e-9f);
        float dComp = reinhard_knee_f(C / cMax, p.chromaKnee.x, p.chromaKnee.y, p.chromaKnee.z);
        float scaleC = (C > 1e-12f) ? ((dComp * cMax) / C) : 0.0f;
        float3 xyzNew = jzazbz_to_xyz_f(float3(jz, jab.y * scaleC, jab.z * scaleC)) / 100.0f;
        rgb = float3(
            dot(p.csXyzToRgbRow0, xyzNew),
            dot(p.csXyzToRgbRow1, xyzNew),
            dot(p.csXyzToRgbRow2, xyzNew)
        );
    } else if (p.gamutAlgo == 5u) {
        // cam16ucs
        float3 xyzCS = float3(
            dot(p.csRgbToXyzRow0, rgb),
            dot(p.csRgbToXyzRow1, rgb),
            dot(p.csRgbToXyzRow2, rgb)
        );
        float3 jab = xyz_to_cam16ucs_f(
            xyzCS, p.cam16DRGB, p.cam16FL, p.cam16NBB, p.cam16Z, p.cam16AW, p.cam16N,
            p.cam16Pow029Scale, p.cam16FL025
        );
        float jp = jab.x;
        if (p.applyLightnessComp != 0u) {
            float lNorm = jp / max(p.lightnessWhite, 1e-9f);
            jp = reinhard_knee_f(lNorm, p.lightnessKnee.x, p.lightnessKnee.y, p.lightnessKnee.z) * p.lightnessWhite;
        }
        float C = length(float2(jab.y, jab.z));
        float h = atan2(jab.z, jab.y);
        float cMax = max(lookup_c_max(cMaxTex, jp, h, p.cMaxLMin, p.cMaxLMax), 1e-9f);
        float dComp = reinhard_knee_f(C / cMax, p.chromaKnee.x, p.chromaKnee.y, p.chromaKnee.z);
        float scaleC = (C > 1e-12f) ? ((dComp * cMax) / C) : 0.0f;
        float3 xyzNew = cam16ucs_to_xyz_f(
            float3(jp, jab.y * scaleC, jab.z * scaleC),
            p.cam16DRGB, p.cam16FL, p.cam16NBB, p.cam16Z, p.cam16AW, p.cam16N,
            p.cam16Pow029Scale, p.cam16FL025
        );
        rgb = float3(
            dot(p.csXyzToRgbRow0, xyzNew),
            dot(p.csXyzToRgbRow1, xyzNew),
            dot(p.csXyzToRgbRow2, xyzNew)
        );
    }

    if (p.cctfType != 0u) {
        rgb = encode_cctf3(rgb, p.cctfType);
    }
    texRGBOut.write(float4(rgb, 1.0f), gid);
}

kernel void apply_cctf_encode_kernel(
    texture2d<float, access::read> texIn [[texture(0)]],
    texture2d<float, access::write> texOut [[texture(1)]],
    constant uint& cctfType [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= texOut.get_width() || gid.y >= texOut.get_height()) return;
    float3 rgb = texIn.read(gid).xyz;
    texOut.write(float4(encode_cctf3(rgb, cctfType), 1.0f), gid);
}

// DNG 1.7 SDR profile. Buffer layout is shared with DNGProfileApplier.
struct DNGInterpolation {
    uint3 low;
    uint3 high;
    float3 fraction;
};

inline DNGInterpolation dng_interpolation(float3 position, uint3 size) {
    float3 q = clamp(position, 0.0f, float3(size - 1u));
    uint3 low = clamp(uint3(q), uint3(0u), size - 1u);
    uint3 high = clamp(low + 1u, uint3(0u), size - 1u);
    return {low, high, clamp(q - float3(low), 0.0f, 1.0f)};
}

inline float dng_gain_row(device const float *samples, uint3 size, DNGInterpolation p,
                          uint y, uint z) {
    return mix(samples[(y * size.x + p.low.x) * size.z + z],
               samples[(y * size.x + p.high.x) * size.z + z], p.fraction.x);
}

inline float dng_gain_slice(device const float *samples, uint3 size, DNGInterpolation p, uint z) {
    return mix(dng_gain_row(samples, size, p, p.low.y, z),
               dng_gain_row(samples, size, p, p.high.y, z), p.fraction.y);
}

inline float dng_mask(device const uchar *mask, uint4 shape, uint2 offset, float2 position) {
    float2 point = position * float2(shape.zw) - float2(offset);
    if (any(point < 0.0f) || any(point >= float2(shape.xy))) return 0.0f;
    DNGInterpolation p = dng_interpolation(float3(point - 0.5f, 0.0f), uint3(shape.xy, 1u));
    float top = mix(float(mask[p.low.y * shape.x + p.low.x]),
                    float(mask[p.low.y * shape.x + p.high.x]), p.fraction.x);
    float bottom = mix(float(mask[p.high.y * shape.x + p.low.x]),
                       float(mask[p.high.y * shape.x + p.high.x]), p.fraction.x);
    return mix(top, bottom, p.fraction.y) / 255.0f;
}

inline float3 dng_rgb_row(device const float *table, uint divisions, DNGInterpolation p,
                          uint r, uint g) {
    uint base = (r * divisions + g) * divisions;
    return mix(float3(table[(base + p.low.z) * 3u], table[(base + p.low.z) * 3u + 1u],
                      table[(base + p.low.z) * 3u + 2u]),
               float3(table[(base + p.high.z) * 3u], table[(base + p.high.z) * 3u + 1u],
                      table[(base + p.high.z) * 3u + 2u]), p.fraction.z);
}

inline float3 dng_rgb_slice(device const float *table, uint divisions, DNGInterpolation p, uint r) {
    return mix(dng_rgb_row(table, divisions, p, r, p.low.y),
               dng_rgb_row(table, divisions, p, r, p.high.y), p.fraction.y);
}

inline float3 dng_rgb_transform(device const float *table, uint divisions, bool extend, float3 rgb) {
    float3 bounded = clamp(rgb, 0.0f, 1.0f);
    float3 encoded = pow(bounded, float3(1.0f / 2.2f));
    DNGInterpolation p = dng_interpolation(encoded * float(divisions - 1u), uint3(divisions));
    float3 value = mix(dng_rgb_slice(table, divisions, p, p.low.x),
                       dng_rgb_slice(table, divisions, p, p.high.x), p.fraction.x);
    float3 linear = pow(value, float3(2.2f));
    return extend ? linear + (rgb - bounded) : linear;
}

inline float3 dng_finite_half_range(float3 rgb) {
    bool3 finite = (as_type<uint3>(rgb) & 0x7f800000u) != 0x7f800000u;
    return clamp(select(float3(0.0f), rgb, finite), -65504.0f, 65504.0f);
}

inline float3 raw_adjust_color(float3 value, float2 color) {
    float3 rgb = dng_finite_half_range(value);
    if (color.x == 1.0f && color.y == 0.0f) return rgb;
    float peak = max(rgb.x, max(rgb.y, rgb.z));
    float low = min(rgb.x, min(rgb.y, rgb.z));
    float chroma = clamp((peak - low) / max(peak, 1e-4f), 0.0f, 1.0f);
    float gain = color.x * max(0.0f, 1.0f + color.y * (1.0f - chroma));
    float gray = dot(rgb, float3(0.22897f, 0.69174f, 0.07929f));
    return dng_finite_half_range(gray + (rgb - gray) * gain);
}

kernel void apply_dng_sdr_profile(texture2d<float, access::read> input [[texture(0)]],
                                  texture2d<float, access::write> output [[texture(1)]],
                                  constant float4 *geometry [[buffer(0)]],
                                  constant uint4 *settings [[buffer(1)]],
                                  device const float *samples [[buffer(2)]],
                                  device const uchar *masks [[buffer(3)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    uint2 size = uint2(input.get_width(), input.get_height());
    if (any(gid >= size)) return;
    float4 pixel = input.read(gid);
    float2 uv = (float2(gid) + 0.5f) / float2(size);
    float2 position = geometry[0].xy + uv.x * geometry[0].zw + uv.y * geometry[1].xy;
    float3 rgb = float3x3(geometry[5].xyz, geometry[6].xyz, geometry[7].xyz) * pixel.rgb;
    uint3 gainSize = settings[0].xyz;
    uint count = settings[0].w;
    float multiplier = 1.0f;
    if (gainSize.z != 0u) {
        float t = dot(rgb, geometry[3].xyz) + geometry[3].w * min(rgb.x, min(rgb.y, rgb.z))
                  + geometry[4].x * max(rgb.x, max(rgb.y, rgb.z));
        if ((as_type<uint>(t) & 0x7f800000u) != 0x7f800000u) {
            float2 xy = (position - geometry[2].xy) / geometry[2].zw;
            float index = pow(clamp(t, 0.0f, 1.0f), geometry[1].w) * float(gainSize.z);
            DNGInterpolation p = dng_interpolation(float3(xy, index), gainSize);
            float gain = mix(dng_gain_slice(samples, gainSize, p, p.low.z),
                             dng_gain_slice(samples, gainSize, p, p.high.z), p.fraction.z);
            float g = (1.0f - geometry[1].z) + geometry[1].z * gain;
            if ((as_type<uint>(g) & 0x7f800000u) != 0x7f800000u) multiplier = g;
        }
    }
    if (count == 0u) {
        output.write(float4(raw_adjust_color(pixel.rgb * multiplier, geometry[4].yz), pixel.a), gid);
        return;
    }
    rgb *= multiplier;
    float total = 0.0f;
    for (uint i = 0; i < count; ++i) {
        uint k = 2u + i * 3u;
        uint4 shape = settings[k + 1u];
        if (shape.x != 0u)
            total += dng_mask(masks + settings[k].w, shape, settings[k + 2u].xy, position);
    }
    float background = 1.0f - min(total, 1.0f);
    bool sequential = settings[1].x != 0u;
    bool identityBackground = !sequential && settings[1].y == 0u;
    float3 sum = identityBackground ? background * rgb : float3(0.0f);
    float weightSum = identityBackground ? background : 0.0f;
    for (uint i = 0; i < count; ++i) {
        uint k = 2u + i * 3u;
        uint4 table = settings[k];
        uint4 shape = settings[k + 1u];
        float weight = shape.x == 0u ? background :
            dng_mask(masks + table.w, shape, settings[k + 2u].xy, position);
        if (weight <= 0.0f) continue;
        float3 transformed = dng_rgb_transform(samples + table.x, table.y, table.z != 0u, rgb);
        if (sequential) rgb += weight * (transformed - rgb);
        else {
            sum += weight * transformed;
            weightSum += weight;
        }
    }
    if (!sequential && weightSum > 0.0f) rgb = sum / weightSum;
    rgb = float3x3(geometry[8].xyz, geometry[9].xyz, geometry[10].xyz) * rgb;
    output.write(float4(raw_adjust_color(rgb, geometry[4].yz), pixel.a), gid);
}

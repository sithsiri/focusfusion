#include <metal_stdlib>
using namespace metal;

struct WarpParams {
    uint width;
    uint height;
    uint sliceIndex;
    float m00;
    float m01;
    float m02;
    float m10;
    float m11;
    float m12;
};

struct FocusParams {
    uint width;
    uint height;
    uint sliceIndex;
    uint focusOperator; // 0 = modified_laplacian, 1 = tenengrad
    int laplacianStep;
};

struct BoxFilterParams {
    uint width;
    uint height;
    int radius;
};

struct GuidedParams {
    uint width;
    uint height;
    uint sliceIndex;
    float eps;
};

struct BilateralParams {
    uint width;
    uint height;
    uint sliceIndex;
    int radius;
    float invTwoSigmaSpaceSq;
    float invTwoSigmaColorSq;
};

struct WtaParams {
    uint width;
    uint height;
    uint sliceCount;
    float noiseFloor;
    float boundaryConfidenceScale;
    float lensPositions[24];
};

struct RefinePackParams {
    uint width;
    uint height;
    float minWeight;
    float uMin;
    float uMax;
};

struct LutEvalParams {
    uint workWidth;
    uint workHeight;
    uint outWidth;
    uint outHeight;
    float a;
    float b;
    float c;
    float uMin;
    float uMax;
    float minDiopter;
    float maxDiopter;
};

inline int reflect101(int idx, int len) {
    if (len <= 1) {
        return 0;
    }
    int x = idx;
    while (x < 0 || x >= len) {
        if (x < 0) {
            x = -x;
        }
        if (x >= len) {
            x = 2 * len - 2 - x;
        }
    }
    return x;
}

kernel void warpLumaToSlice(
    texture2d_array<float, access::sample> srcLuma [[texture(0)]],
    texture2d_array<half, access::write> dstStack [[texture(1)]],
    constant WarpParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    constexpr sampler s(coord::pixel, address::clamp_to_edge, filter::linear);
    float fx = float(gid.x);
    float fy = float(gid.y);
    float sx = params.m00 * fx + params.m01 * fy + params.m02 + 0.5f;
    float sy = params.m10 * fx + params.m11 * fy + params.m12 + 0.5f;
    float luma = srcLuma.sample(s, float2(sx, sy), params.sliceIndex).r;
    dstStack.write(half4(half(luma), 0.0h, 0.0h, 1.0h), gid, params.sliceIndex);
}

kernel void computeFocusSlice(
    texture2d_array<half, access::read> alignedStack [[texture(0)]],
    texture2d_array<float, access::write> rawVolume [[texture(1)]],
    constant FocusParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    int w = int(params.width);
    int h = int(params.height);
    int x = int(gid.x);
    int y = int(gid.y);
    uint k = params.sliceIndex;

    float score = 0.0f;
    if (params.focusOperator == 0) {
        int s = max(1, params.laplacianStep);
        int xm = max(0, x - s);
        int xp = min(w - 1, x + s);
        int ym = max(0, y - s);
        int yp = min(h - 1, y + s);

        float c = float(alignedStack.read(uint2(x, y), k).r);
        float l = float(alignedStack.read(uint2(xm, y), k).r);
        float r = float(alignedStack.read(uint2(xp, y), k).r);
        float u = float(alignedStack.read(uint2(x, ym), k).r);
        float d = float(alignedStack.read(uint2(x, yp), k).r);

        score = fabs(2.0f * c - l - r) + fabs(2.0f * c - u - d);
    } else {
        int xm = reflect101(x - 1, w);
        int xp = reflect101(x + 1, w);
        int ym = reflect101(y - 1, h);
        int yp = reflect101(y + 1, h);

        float tl = float(alignedStack.read(uint2(xm, ym), k).r);
        float tc = float(alignedStack.read(uint2(x, ym), k).r);
        float tr = float(alignedStack.read(uint2(xp, ym), k).r);
        float ml = float(alignedStack.read(uint2(xm, y), k).r);
        float mr = float(alignedStack.read(uint2(xp, y), k).r);
        float bl = float(alignedStack.read(uint2(xm, yp), k).r);
        float bc = float(alignedStack.read(uint2(x, yp), k).r);
        float br = float(alignedStack.read(uint2(xp, yp), k).r);

        float gx = 0.25f * ((tr + 2.0f * mr + br) - (tl + 2.0f * ml + bl));
        float gy = 0.25f * ((bl + 2.0f * bc + br) - (tl + 2.0f * tc + tr));
        score = gx * gx + gy * gy;
    }

    rawVolume.write(float4(score, 0.0f, 0.0f, 1.0f), gid, k);
}

kernel void boxFilterHorizRG32F(
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    constant BoxFilterParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    int w = int(params.width);
    int y = int(gid.y);
    int r = params.radius;
    float invCount = 1.0f / float(2 * r + 1);
    float2 sum = float2(0.0f);
    for (int dx = -r; dx <= r; ++dx) {
        int sx = reflect101(int(gid.x) + dx, w);
        sum += src.read(uint2(sx, y)).xy;
    }
    dst.write(float4(sum * invCount, 0.0f, 1.0f), gid);
}

kernel void boxFilterVertRG32F(
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    constant BoxFilterParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    int h = int(params.height);
    int x = int(gid.x);
    int r = params.radius;
    float invCount = 1.0f / float(2 * r + 1);
    float2 sum = float2(0.0f);
    for (int dy = -r; dy <= r; ++dy) {
        int sy = reflect101(int(gid.y) + dy, h);
        sum += src.read(uint2(x, sy)).xy;
    }
    dst.write(float4(sum * invCount, 0.0f, 1.0f), gid);
}

kernel void guidedPackGuideSq(
    texture2d<float, access::read> guide [[texture(0)]],
    texture2d<float, access::write> packed [[texture(1)]],
    constant GuidedParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    float g = guide.read(gid).r;
    packed.write(float4(g, g * g, 0.0f, 1.0f), gid);
}

kernel void guidedFinalizeGuideStats(
    texture2d<float, access::read> meanG_GG [[texture(0)]],
    texture2d<float, access::write> outStats [[texture(1)]],
    constant GuidedParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    float2 m = meanG_GG.read(gid).xy;
    float varG = max(m.y - m.x * m.x, 0.0f);
    outStats.write(float4(m.x, varG, 0.0f, 1.0f), gid);
}

kernel void guidedPackSliceGP(
    texture2d<float, access::read> guide [[texture(0)]],
    texture2d_array<float, access::read> rawVolume [[texture(1)]],
    texture2d<float, access::write> packed [[texture(2)]],
    constant GuidedParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    float g = guide.read(gid).r;
    float p = float(rawVolume.read(gid, params.sliceIndex).r);
    packed.write(float4(p, g * p, 0.0f, 1.0f), gid);
}

kernel void guidedComputeAB(
    texture2d<float, access::read> guideStats [[texture(0)]],
    texture2d<float, access::read> meanP_GP [[texture(1)]],
    texture2d<float, access::write> outAB [[texture(2)]],
    constant GuidedParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    float2 gs = guideStats.read(gid).xy; // (meanG, varG)
    float2 mp = meanP_GP.read(gid).xy;   // (meanP, meanGP)
    float covGP = mp.y - gs.x * mp.x;
    float a = covGP / (gs.y + params.eps);
    float b = mp.x - a * gs.x;
    outAB.write(float4(a, b, 0.0f, 1.0f), gid);
}

kernel void guidedApplyABToSlice(
    texture2d<float, access::read> guide [[texture(0)]],
    texture2d<float, access::read> meanAB [[texture(1)]],
    texture2d_array<float, access::write> filteredVolume [[texture(2)]],
    constant GuidedParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    float g = guide.read(gid).r;
    float2 ab = meanAB.read(gid).xy;
    float q = max(ab.x * g + ab.y, 0.0f);
    filteredVolume.write(float4(q, 0.0f, 0.0f, 1.0f), gid, params.sliceIndex);
}

kernel void jointBilateralSlice(
    texture2d<float, access::read> guide [[texture(0)]],
    texture2d_array<float, access::read> rawVolume [[texture(1)]],
    texture2d_array<float, access::write> filteredVolume [[texture(2)]],
    constant BilateralParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    int w = int(params.width);
    int h = int(params.height);
    int r = params.radius;
    float g0 = guide.read(gid).r;

    float accum = 0.0f;
    float wSum = 0.0f;
    for (int dy = -r; dy <= r; ++dy) {
        int sy = reflect101(int(gid.y) + dy, h);
        for (int dx = -r; dx <= r; ++dx) {
            int sx = reflect101(int(gid.x) + dx, w);
            float distSq = float(dx * dx + dy * dy);
            float gn = guide.read(uint2(sx, sy)).r;
            float dg = gn - g0;
            float wt = exp(distSq * params.invTwoSigmaSpaceSq + dg * dg * params.invTwoSigmaColorSq);
            float p = float(rawVolume.read(uint2(sx, sy), params.sliceIndex).r);
            accum += wt * p;
            wSum += wt;
        }
    }
    float q = max(accum / max(wSum, 1e-8f), 0.0f);
    filteredVolume.write(float4(q, 0.0f, 0.0f, 1.0f), gid, params.sliceIndex);
}

kernel void wtaQuadraticPeak(
    texture2d_array<float, access::read> filteredVolume [[texture(0)]],
    texture2d<float, access::write> lensPositionMap [[texture(1)]],
    texture2d<float, access::write> confidenceMap [[texture(2)]],
    constant WtaParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    uint n = min(params.sliceCount, 24u);
    float vals[24];
    uint bestIdx = 0;
    float bestVal = -1.0f;

    for (uint k = 0; k < n; ++k) {
        float v = float(filteredVolume.read(gid, k).r);
        vals[k] = v;
        if (v > bestVal) {
            bestVal = v;
            bestIdx = k;
        }
    }

    bool isBoundary = (bestIdx == 0) || (bestIdx + 1 >= n);
    float delta = 0.0f;
    if (!isBoundary) {
        float ym = vals[bestIdx - 1];
        float y0 = vals[bestIdx];
        float yp = vals[bestIdx + 1];
        float denom = ym - 2.0f * y0 + yp;
        if (denom < -1e-12f) {
            delta = clamp(0.5f * (ym - yp) / denom, -0.5f, 0.5f);
        }
    }

    float contIdx = clamp(float(bestIdx) + delta, 0.0f, float(n - 1));
    uint lo = min(uint(floor(contIdx)), n - 1);
    uint hi = min(lo + 1, n - 1);
    float frac = contIdx - float(lo);
    float u = mix(params.lensPositions[lo], params.lensPositions[hi], frac);

    // Insertion sort for stack median over N <= 24
    for (uint i = 1; i < n; ++i) {
        float key = vals[i];
        int j = int(i) - 1;
        while (j >= 0 && vals[j] > key) {
            vals[j + 1] = vals[j];
            j--;
        }
        vals[j + 1] = key;
    }
    float medianVal = (n % 2 == 1) ? vals[n / 2] : 0.5f * (vals[n / 2 - 1] + vals[n / 2]);

    float contrast = clamp((bestVal - medianVal) / (bestVal + medianVal + 1e-6f), 0.0f, 1.0f);
    float magTerm = bestVal / (bestVal + params.noiseFloor);
    float bScale = isBoundary ? params.boundaryConfidenceScale : 1.0f;
    float conf = clamp(contrast * magTerm * bScale, 0.0f, 1.0f);

    lensPositionMap.write(float4(u, 0.0f, 0.0f, 1.0f), gid);
    confidenceMap.write(float4(conf, 0.0f, 0.0f, 1.0f), gid);
}

kernel void packWeightedLens(
    texture2d<float, access::read> lensMap [[texture(0)]],
    texture2d<float, access::read> confMap [[texture(1)]],
    texture2d<float, access::write> outWU [[texture(2)]],
    constant RefinePackParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    float u = lensMap.read(gid).r;
    float confidence = clamp(confMap.read(gid).r, 0.0f, 1.0f);
    float w = max(confidence * confidence * confidence, params.minWeight);
    outWU.write(float4(w * u, w, 0.0f, 1.0f), gid);
}

kernel void guidedPackRG(
    texture2d<float, access::read> guide [[texture(0)]],
    texture2d<float, access::read> srcRG [[texture(1)]],
    texture2d<float, access::write> outCh0 [[texture(2)]],
    texture2d<float, access::write> outCh1 [[texture(3)]],
    constant GuidedParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    float g = guide.read(gid).r;
    float2 v = srcRG.read(gid).xy;
    outCh0.write(float4(v.x, g * v.x, 0.0f, 1.0f), gid);
    outCh1.write(float4(v.y, g * v.y, 0.0f, 1.0f), gid);
}

kernel void unpackRefinedLens(
    texture2d<float, access::read> guide [[texture(0)]],
    texture2d<float, access::read> ab0 [[texture(1)]],
    texture2d<float, access::read> ab1 [[texture(2)]],
    texture2d<float, access::write> outLens [[texture(3)]],
    constant RefinePackParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    float g = guide.read(gid).r;
    float2 f0 = ab0.read(gid).xy;
    float2 f1 = ab1.read(gid).xy;
    float num = max(f0.x * g + f0.y, 0.0f);
    float den = max(f1.x * g + f1.y, 1e-5f);
    float u = clamp(num / den, params.uMin, params.uMax);
    outLens.write(float4(u, 0.0f, 0.0f, 1.0f), gid);
}

kernel void evaluateLutWorking(
    texture2d<float, access::read> lensMap [[texture(0)]],
    texture2d<float, access::write> depthWorking [[texture(1)]],
    constant LutEvalParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.workWidth || gid.y >= params.workHeight) {
        return;
    }
    float u = clamp(lensMap.read(gid).r, params.uMin, params.uMax);
    float invD = params.a * u + params.b + params.c * u * u;
    float clampedInvD = clamp(invD, params.minDiopter, params.maxDiopter);
    float d = 1.0f / clampedInvD;
    depthWorking.write(float4(d, 0.0f, 0.0f, 1.0f), gid);
}

kernel void upsampleDepthToFloatBuffer(
    texture2d<float, access::sample> depthWorking [[texture(0)]],
    device float* outDepthBuffer [[buffer(1)]],
    constant LutEvalParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.outWidth || gid.y >= params.outHeight) {
        return;
    }
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = float2(
        (float(gid.x) + 0.5f) / float(params.outWidth),
        (float(gid.y) + 0.5f) / float(params.outHeight)
    );
    float d = depthWorking.sample(s, uv).r;
    outDepthBuffer[gid.y * params.outWidth + gid.x] = d;
}

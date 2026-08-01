#ifndef ALLOW_INCLUDES
#define ALLOW_INCLUDES
#extension GL_ARB_shading_language_include : enable
#endif
#include "constants.h"

const mat3 BT2020toLMS = mat3( //
    0.3592, -0.1922, 0.0070,   //
    0.6976, 1.1004, 0.0749,    //
    -0.0358, 0.0755, 0.8434    //
);
//const mat3 LMStoBT2020 = inverse(BT2020toLMS);
const mat3 LMStoBT2020 = mat3(                                                //
    2.0701800566956135096, 0.36498825003265747974, -0.049595542238932107896,  //
    -1.3264568761030210255, 0.68046736285223514102, -0.049421161186757487412, //
    0.20661600684785517081, -0.045421753075853231409, 1.1879959417328034394   //
);

// const mat3 ICtCpPQ = transpose(mat3(
//     2048.0, 2048.0, 0.0,
//     6610.0, -13613.0, 7003.0,
//     17933.0, -17390.0, -543.0
// ) / 4096.0);
const mat3 ICtCpPQ = mat3(                //
    0.5, 1.61376953125, 4.378173828125,   //
    0.5, -3.323486328125, -4.24560546875, //
    0.0, 1.709716796875, -0.132568359375  //
);
//const mat3 ICtCpPQInv = inverse(ICtCpPQ);
const mat3 ICtCpPQInv = mat3(                                                //
    1.0, 1.0, 1.0,                                                           //
    0.0086090370379327566, -0.0086090370379327566, 0.560031335710679118,     //
    0.11102962500302595656, -0.11102962500302595656, -0.32062717498731885185 //
);

// unused for now
// const mat3 ICtCpHLG = transpose(mat3(
//     2048.0, 2048.0, 0.0,
//     3625.0, -7465.0, 3840.0,
//     9500.0, -9212.0, -288.0
// ) / 4096.0);
// const mat3 ICtCpHLGInv = inverse(ICtCpHLG);

// Bounds the signal to the destination's peak without touching the low end.
//
// The intermediate this runs in is extended-range: a colour outside the destination primaries is
// represented by a negative component, and BT.2020 content in a BT.709 work buffer is full of
// them - BT.2020 red is (1.6605, -0.1246, -0.0182) there. Clamping to 0 zeroes those, flattening
// every colour outside the work buffer's primaries onto their hull. Only the high end needs
// bounding here; anything out of gamut is resolved when the colour is converted into the output
// primaries and encoded.
vec4 limitToPeak(vec4 color, float dstMaxLuminance) {
    return vec4(min(color.rgb, vec3(dstMaxLuminance)), color[3]);
}

// ITU-R BT.2390-11 section 5.4.1 electro-optical transfer function adjustment.
//
// Operates on PQ code values, which is what the standard is defined in and what ICtCp's intensity
// channel already is, so no conversion out of PQ is needed. Identity below the knee, then a
// Hermite spline that lands exactly on the display's peak. The spline is C1 continuous, which the
// knee it replaces was not - a slope discontinuity on a 10 bit PQ signal shows up as a contour.
//
// params: source black, source peak, display black, display peak, all as PQ code values.
float eetf(float pq, vec4 params) {
    float span = params[1] - params[0];
    if (span <= 0.0)
        return pq;

    float e1     = (pq - params[0]) / span;
    float maxLum = (params[3] - params[0]) / span;
    float minLum = (params[2] - params[0]) / span;
    float ks     = 1.5 * maxLum - 0.5; // knee start

    float e2 = e1;
    if (e1 > ks && ks < 1.0) {
        float t  = (e1 - ks) / (1.0 - ks);
        float t2 = t * t;
        float t3 = t2 * t;
        e2       = (2.0 * t3 - 3.0 * t2 + 1.0) * ks + (t3 - 2.0 * t2 + t) * (1.0 - ks) + (-2.0 * t3 + 3.0 * t2) * maxLum;
    }

    // Lift the black point to the display's, so shadow detail is not crushed into a floor the
    // panel cannot reach below anyway.
    float e3 = e2 + minLum * pow(max(1.0 - e2, 0.0), 4.0);

    return e3 * span + params[0];
}

vec4 tonemap(vec4 color, mat3 dstXYZ, float maxLuminance, float dstMaxLuminance, vec4 eetfParams, int tonemapMode) {
    // The source already fits inside the display's range, so there is nothing to compress and
    // nothing to bound: no pixel can exceed a peak the content itself does not reach.
    if (maxLuminance < dstMaxLuminance * 1.01)
        return color;

    // tonemap = clamp: clip highlights instead of rolling them off.
    if (tonemapMode == 2)
        return limitToPeak(color, dstMaxLuminance);

    mat3  toLMS   = BT2020toLMS * dstXYZ;
    mat3  fromLMS = inverse(dstXYZ) * LMStoBT2020;

    vec3  lms   = fromLinear(vec4((toLMS * color.rgb) / HDR_MAX_LUMINANCE, 1.0), CM_TRANSFER_FUNCTION_ST2084_PQ).rgb;
    vec3  ICtCp = ICtCpPQ * lms;

    float intensity = ICtCp[0];

#if USE_ALT_TONEMAP
    // The older knee curve, kept as tonemap = limited. Works in absolute luminance rather than
    // PQ, so it needs the round trip out of and back into the encoding.
    float E         = pow(clamp(intensity, 0.0, 1.0), PQ_INV_M2);
    float luminance = pow((max(E - PQ_C1, 0.0)) / (PQ_C2 - PQ_C3 * E), PQ_INV_M1) * HDR_MAX_LUMINANCE;

    // suggested by LionHeartP
    float newLuminance = luminance;
    float kneeRatio    = clamp(dstMaxLuminance / maxLuminance, 0.5, 0.85);
    float knee         = dstMaxLuminance * kneeRatio;
    if (luminance > knee) {
        float alpha  = (maxLuminance - dstMaxLuminance) / ((maxLuminance - knee) * (dstMaxLuminance - knee));
        newLuminance = knee + (luminance - knee) / (1.0 + alpha * (luminance - knee));
    }

    E           = pow(clamp(newLuminance / HDR_MAX_LUMINANCE, 0.0, 1.0), PQ_M1);
    ICtCp[0]    = pow((PQ_C1 + PQ_C2 * E) / (1.0 + PQ_C3 * E), PQ_M2);
#else
    ICtCp[0] = eetf(intensity, eetfParams);
#endif

    // BT.2390 section 5.4.2: lowering intensity while holding Ct and Cp fixed leaves the colour
    // more saturated relative to its own brightness than it started. Scale chroma by how much the
    // intensity actually moved, or tone mapped highlights read as oversaturated.
    ICtCp.yz *= min(intensity > 0.0 ? ICtCp[0] / intensity : 1.0, 1.0);

    color = vec4(fromLMS * toLinear(vec4(ICtCpPQInv * ICtCp, 1.0), CM_TRANSFER_FUNCTION_ST2084_PQ).rgb * HDR_MAX_LUMINANCE, color[3]);

    return limitToPeak(color, dstMaxLuminance);
}

// Gamut mapping. Tone mapping compresses *luminance* into a range the destination can reach;
// gamut mapping brings *colours* inside the primaries it can make. Neither substitutes for the
// other.

// A bounded, strictly increasing roll-off, applied per component. Identity at or below the knee;
// above it the curve approaches 1.0 without ever reaching it, so distinct inputs keep distinct
// outputs where clipping would collapse them onto the ceiling.
//
// `headroom` is floored rather than being exactly 1.0 - knee: at knee = 1.0 the quotient would be
// 0.0/0.0, which is NaN, not the 0.0 the algebra says.
vec3 gamutRolloff(vec3 v, float knee) {
    float headroom = max(1.0 - knee, 1e-6);
    vec3  excess   = max(v - vec3(knee), vec3(0.0));
    return min(v, vec3(knee)) + headroom * (excess / (excess + headroom));
}

// Brings a colour inside the unit cube without clipping it, anchored on its peak channel.
//
//   peak = max(r, g, b);  d = (peak - c) / peak;  out = peak - peak * rolloff(d, knee)
//
// Each channel is described by how far *below* the peak it sits, as a fraction of the peak, and
// that distance is what gets rolled off. Three properties follow:
//
//   d == 0 for the peak channel, so the peak is never reduced and rolloff(d) <= d gives out >= c
//     componentwise: the result is never darker than the clip it replaces, in any channel.
//
//   d > 1 exactly when the channel is negative, i.e. exactly when the colour is outside the
//     destination primaries, so the roll-off engages on little else for a knee close to 1.
//
//   d <= knee leaves the channel bit-identical, and knee = 1.0 reproduces clipping exactly.
//
// Not hue-preserving: an in-gamut colour near the destination boundary picks up a little of the
// other two channels.
vec3 gamutCompress(vec3 color, float knee) {
    float peak = max(color.r, max(color.g, color.b));

    // Written as a negated comparison so a NaN arriving from upstream leaves here as black
    // rather than propagating. At or below the destination's black there is no colour left to
    // preserve and no peak to anchor on; clipping is the only answer and agrees with what the
    // unsigned capture buffer would do anyway.
    if (!(peak > 1e-6))
        return vec3(0.0);

    vec3 distanceBelowPeak = (vec3(peak) - color) / peak;

    // The clamp bounds the result to the cube: a peak above 1.0 is a *range* problem rather
    // than a gamut one - the colour is brighter than the destination's white - and there is
    // nothing for a gamut mapping to do about it.
    return clamp(vec3(peak) - peak * gamutRolloff(distanceBelowPeak, knee), 0.0, 1.0);
}

// The same, for a colour in absolute nits bounded by `range`: normalise into the unit cube the
// encoding is about to use, compress there, and put it back.
//
// A knee of 1.0 means "do nothing", which is what the caller passes when the source primaries
// already fit inside the destination's. With nothing able to fall outside, compressing would
// only desaturate an ordinary screenshot for no benefit.
vec3 gamutCompressNit(vec3 color, vec2 range, float knee) {
    if (knee >= 1.0)
        return color;

    float scale = range[1] - range[0];
    if (scale <= 0.0)
        return color;

    return gamutCompress((color - range[0]) / scale, knee) * scale + range[0];
}

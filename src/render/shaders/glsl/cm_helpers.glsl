#ifndef ALLOW_INCLUDES
#define ALLOW_INCLUDES
#extension GL_ARB_shading_language_include : enable
#endif
#ifndef CM_HELPERS_GLSL
#define CM_HELPERS_GLSL

#include "defines.h"
#include "constants.h"

#if USE_SDR_MOD
vec4 saturate(vec4 color, mat3 primaries, float saturation) {
    if (saturation == 1.0)
        return color;
    // The luminance weights are the second *row* of the RGB->XYZ matrix. mat3 is column-major in
    // GLSL, so that is primaries[0][1], primaries[1][1], primaries[2][1] - primaries[1] would be
    // the green primary's XYZ, whose components sum to 1.19 and would brighten as well as
    // desaturate.
    vec3  brightness = vec3(primaries[0][1], primaries[1][1], primaries[2][1]);
    float Y          = dot(color.rgb, brightness);
    return vec4(mix(vec3(Y), color.rgb, saturation), color[3]);
}
#endif

vec3 applyIcc3DLut(vec3 linearRgb01, highp sampler3D iccLut3D, float iccLutSize) {
    vec3 x = clamp(linearRgb01, 0.0, 1.0);

    // Map [0..1] to texel centers to avoid edge issues
    float N     = iccLutSize;
    vec3  coord = (x * (N - 1.0) + 0.5) / N;

    return texture(iccLut3D, coord).rgb;
}

vec3 xy2xyz(vec2 xy) {
    if (xy.y == 0.0)
        return vec3(0.0, 0.0, 0.0);

    return vec3(xy.x / xy.y, 1.0, (1.0 - xy.x - xy.y) / xy.y);
}

// The primary source for these transfer functions is https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.1361-0-199802-W!!PDF-E.pdf
vec3 tfInvPQ(vec3 color) {
    vec3 E = pow(clamp(color.rgb, vec3(0.0), vec3(1.0)), vec3(PQ_INV_M2));
    return pow((max(E - PQ_C1, vec3(0.0))) / (PQ_C2 - PQ_C3 * E), vec3(PQ_INV_M1));
}

vec3 tfInvHLG(vec3 color) {
    bvec3 isLow = lessThanEqual(color.rgb, vec3(HLG_E_CUT));
    vec3  lo    = color.rgb * color.rgb / 3.0;
    vec3  hi    = (exp((color.rgb - HLG_C) / HLG_A) + HLG_B) / 12.0;
    return mix(hi, lo, isLow);
}

// Many transfer functions (including sRGB) follow the same pattern: a linear
// segment for small values and a power function for larger values. The
// following function implements this pattern from which sRGB, BT.1886, and
// others can be derived by plugging in the right constants.
vec3 tfInvLinPow(vec3 color, float gamma, float thres, float scale, float alpha) {
    bvec3 isLow = lessThanEqual(color.rgb, vec3(thres * scale));
    vec3  lo    = color.rgb / scale;
    vec3  hi    = pow((color.rgb + alpha - 1.0) / alpha, vec3(gamma));
    return mix(hi, lo, isLow);
}

vec3 tfInvSRGB(vec3 color) {
    return tfInvLinPow(color, SRGB_POW, SRGB_CUT, SRGB_SCALE, SRGB_ALPHA);
}

vec3 tfInvExtSRGB(vec3 color) {
    // EXT sRGB is the sRGB transfer function mirrored around 0.
    return sign(color) * tfInvSRGB(abs(color));
}

vec3 tfInvBT1886(vec3 color) {
    return tfInvLinPow(color, BT1886_POW, BT1886_CUT, BT1886_SCALE, BT1886_ALPHA);
}

vec3 tfInvXVYCC(vec3 color) {
    // The inverse transfer function for XVYCC is the BT1886 transfer function mirrored around 0,
    // same as what EXT sRGB is to sRGB.
    return sign(color) * tfInvBT1886(abs(color));
}

vec3 tfInvST240(vec3 color) {
    return tfInvLinPow(color, ST240_POW, ST240_CUT, ST240_SCALE, ST240_ALPHA);
}

// Forward transfer functions corresponding to the inverse functions above.
vec3 tfPQ(vec3 color) {
    vec3 E = pow(clamp(color.rgb, vec3(0.0), vec3(1.0)), vec3(PQ_M1));
    return pow((vec3(PQ_C1) + PQ_C2 * E) / (vec3(1.0) + PQ_C3 * E), vec3(PQ_M2));
}

vec3 tfHLG(vec3 color) {
    bvec3 isLow = lessThanEqual(color.rgb, vec3(HLG_D_CUT));
    vec3  lo    = sqrt(max(color.rgb, vec3(0.0)) * 3.0);
    vec3  hi    = HLG_A * log(max(12.0 * color.rgb - HLG_B, vec3(0.0001))) + HLG_C;
    return mix(hi, lo, isLow);
}

vec3 tfLinPow(vec3 color, float gamma, float thres, float scale, float alpha) {
    bvec3 isLow = lessThanEqual(color.rgb, vec3(thres));
    vec3  lo    = color.rgb * scale;
    vec3  hi    = pow(color.rgb, vec3(1.0 / gamma)) * alpha - (alpha - 1.0);
    return mix(hi, lo, isLow);
}

vec3 tfSRGB(vec3 color) {
    return tfLinPow(color, SRGB_POW, SRGB_CUT, SRGB_SCALE, SRGB_ALPHA);
}

vec3 tfExtSRGB(vec3 color) {
    // EXT sRGB is the sRGB transfer function mirrored around 0.
    return sign(color) * tfSRGB(abs(color));
}

vec3 tfBT1886(vec3 color) {
    return tfLinPow(color, BT1886_POW, BT1886_CUT, BT1886_SCALE, BT1886_ALPHA);
}

vec3 tfXVYCC(vec3 color) {
    // The transfer function for XVYCC is the BT1886 transfer function mirrored around 0,
    // same as what EXT sRGB is to sRGB.
    return sign(color) * tfBT1886(abs(color));
}

vec3 tfST240(vec3 color) {
    return tfLinPow(color, ST240_POW, ST240_CUT, ST240_SCALE, ST240_ALPHA);
}

vec3 toLinearRGB(vec3 color, int tf) {
    switch (tf) {
        case CM_TRANSFER_FUNCTION_LINEAR: return color;
        case CM_TRANSFER_FUNCTION_EXT_LINEAR: return color;
        case CM_TRANSFER_FUNCTION_ST2084_PQ: return tfInvPQ(color);
        case CM_TRANSFER_FUNCTION_GAMMA22: return pow(max(color, vec3(0.0)), vec3(2.2));
        case CM_TRANSFER_FUNCTION_GAMMA28: return pow(max(color, vec3(0.0)), vec3(2.8));
        case CM_TRANSFER_FUNCTION_HLG: return tfInvHLG(color);
        case CM_TRANSFER_FUNCTION_EXT_SRGB: return tfInvExtSRGB(color);
        case CM_TRANSFER_FUNCTION_BT1886: return tfInvBT1886(color);
        case CM_TRANSFER_FUNCTION_ST240: return tfInvST240(color);
        case CM_TRANSFER_FUNCTION_LOG_100: return mix(exp((color - 1.0) * 2.0 * log(10.0)), vec3(0.0), lessThanEqual(color, vec3(0.0)));
        case CM_TRANSFER_FUNCTION_LOG_316: return mix(exp((color - 1.0) * 2.5 * log(10.0)), vec3(0.0), lessThanEqual(color, vec3(0.0)));
        case CM_TRANSFER_FUNCTION_XVYCC: return tfInvXVYCC(color);
        case CM_TRANSFER_FUNCTION_ST428: return pow(max(color, vec3(0.0)), vec3(ST428_POW)) * ST428_SCALE;
        case CM_TRANSFER_FUNCTION_SRGB:
        default: return tfInvSRGB(color);
    }
}

vec4 toLinear(vec4 color, int tf) {
    if (tf == CM_TRANSFER_FUNCTION_EXT_LINEAR)
        return color;

    color.rgb /= max(color.a, 0.001);
    color.rgb = toLinearRGB(color.rgb, tf);
    color.rgb *= color.a;
    return color;
}

vec4 toNit(vec4 color, vec2 range) {
    color.rgb = color.rgb * (range[1] - range[0]) + range[0];
    return color;
}

vec3 fromLinearRGB(vec3 color, int tf) {
    switch (tf) {
        case CM_TRANSFER_FUNCTION_EXT_LINEAR: return color;
        case CM_TRANSFER_FUNCTION_ST2084_PQ: return tfPQ(color);
        case CM_TRANSFER_FUNCTION_GAMMA22: return pow(max(color, vec3(0.0)), vec3(1.0 / 2.2));
        case CM_TRANSFER_FUNCTION_GAMMA28: return pow(max(color, vec3(0.0)), vec3(1.0 / 2.8));
        case CM_TRANSFER_FUNCTION_HLG: return tfHLG(color);
        case CM_TRANSFER_FUNCTION_EXT_SRGB: return tfExtSRGB(color);
        case CM_TRANSFER_FUNCTION_BT1886: return tfBT1886(color);
        case CM_TRANSFER_FUNCTION_ST240: return tfST240(color);
        case CM_TRANSFER_FUNCTION_LOG_100: return mix(1.0 + log(color) / log(10.0) / 2.0, vec3(0.0), lessThanEqual(color, vec3(0.01)));
        case CM_TRANSFER_FUNCTION_LOG_316: return mix(1.0 + log(color) / log(10.0) / 2.5, vec3(0.0), lessThanEqual(color, vec3(sqrt(10.0) / 1000.0)));
        case CM_TRANSFER_FUNCTION_XVYCC: return tfXVYCC(color);
        case CM_TRANSFER_FUNCTION_ST428: return pow(max(color, vec3(0.0)) / ST428_SCALE, vec3(1.0 / ST428_POW));
        case CM_TRANSFER_FUNCTION_SRGB:
        default: return tfSRGB(color);
    }
}

vec4 fromLinear(vec4 color, int tf) {
    if (tf == CM_TRANSFER_FUNCTION_EXT_LINEAR || tf == CM_TRANSFER_FUNCTION_LINEAR)
        return color;

    color.rgb /= max(color.a, 0.001);
    color.rgb = fromLinearRGB(color.rgb, tf);
    color.rgb *= color.a;
    return color;
}

vec4 fromLinearNit(vec4 color, int tf, vec2 range) {
    if (tf == CM_TRANSFER_FUNCTION_LINEAR)
        return color;

    color.rgb = (color.rgb - range[0] * color.a) / (range[1] - range[0]); // @gulafaran
    color.rgb /= max(color.a, 0.001);
    color.rgb = fromLinearRGB(color.rgb, tf);
    color.rgb *= color.a;
    return color;
}

// Needed by the display path and, when capturing, by the mirror: an HDR source has to be tone
// mapped into the copy's SDR range rather than clipped into it.
#if USE_TONEMAP || USE_MIRROR
#include "tonemap.glsl"
#endif

#if USE_MIRROR
vec4[2]
#else
vec4
#endif
    doColorManagement(vec4 pixColor, float additionalAlpha, int srcTF, int dstTF, mat3 convertMatrix, vec2 srcTFRange, vec2 dstTFRange
#if USE_ICC
                      ,
                      highp sampler3D iccLut3D, float iccLutSize
#else
#if USE_TONEMAP || USE_SDR_MOD || USE_MIRROR
                       ,
                       mat3 dstxyz
#endif
#if USE_TONEMAP
                       ,
                       float maxLuminance, float dstMaxLuminance, float dstRefLuminance, float srcRefLuminance, vec4 eetfParams, int tonemapMode
#endif
#if USE_SDR_MOD
                       ,
                       float sdrSaturation, float sdrBrightnessMultiplier
#endif
#if USE_MIRROR
                       ,
                       vec2 mirrorAnchor, float mirrorGamutKnee
#endif
#if USE_CLIENT_CTM
                       ,
                       mat3 clientCTM
#endif
#endif
    ) {
    float sourceAlpha = pixColor.a;
    float finalAlpha  = sourceAlpha * additionalAlpha;

    pixColor.rgb /= max(sourceAlpha, 0.001);
    pixColor.rgb = toLinearRGB(pixColor.rgb, srcTF);

#if USE_ICC
    pixColor.rgb = applyIcc3DLut(pixColor.rgb, iccLut3D, iccLutSize);
    pixColor.a   = finalAlpha;
    pixColor.rgb *= pixColor.a;
#else
    pixColor.rgb = convertMatrix * pixColor.rgb;
    if (srcTF != CM_TRANSFER_FUNCTION_LINEAR)
        pixColor = toNit(pixColor, srcTFRange);

    // Everything from here to the premultiply operates on unpremultiplied absolute light, which
    // is the only space in which any of it means what it says.
    //
    // Tone mapping a premultiplied colour maps a translucent surface as though it were dimmer,
    // landing it on a different part of the curve than the same colour at full opacity. And a
    // brightness multiplier or a saturation mix applied after the destination encoding is not a
    // brightness or saturation change at all: against PQ, a factor of two on the code value is
    // roughly a factor of sixty on the light.
#if USE_TONEMAP
    pixColor = tonemap(pixColor, dstxyz, maxLuminance, dstMaxLuminance, dstRefLuminance, srcRefLuminance, eetfParams, tonemapMode);
#endif

#if USE_MIRROR
    // Taken before the SDR appearance controls below. This copy is what screen sharing and
    // screenshots consume, and sdrbrightness/sdrsaturation are adjustments for showing SDR
    // content on an HDR panel, not properties of the content itself.
    vec4 mirrorColor = pixColor;

    // One curve for every surface, derived from the output rather than the source. The copy
    // used to give each surface its own luminance mapping - SDR sources round-tripped their own
    // range while HDR sources were tone mapped from their declared peak - so two surfaces
    // emitting the same light captured as different pixels, and the two curves even crossed:
    // measured on hardware, 81 cd/m2 captured as code 170 through an SDR surface and 186
    // through a PQ one, while 203 captured as 255 and 212. wp-color-management-v1 requires the
    // opposite ("an input signal level of reference_lum ... should produce the same output
    // level"), and the display path already delivers it; the capture must too. See F-34.
    //
    // pixColor is display-anchored absolute nits here, identically for every source - that part
    // was always shared. The curve is linear up to the output's reference white, which lands at
    // mirrorAnchor[1] of the capture range, and the existing Reinhard roll-off carries
    // everything between reference and the output's peak into the headroom above it. On an
    // output with no headroom the knee is 1.0 and the curve is the identity ramp, so SDR-output
    // captures are byte-identical to what they always were.
    //
    // Per channel, deliberately: monotone, cheap, and the same operation for every pixel of
    // every surface. Bright saturated HDR colour trades some hue accuracy for that consistency;
    // the gamut compression below still handles what falls outside the primaries.
    mirrorColor.rgb = gamutRolloff(mirrorColor.rgb / mirrorAnchor[0] * mirrorAnchor[1], mirrorAnchor[1]) * SDR_MAX_LUMINANCE;
    vec2 mirrorRange = vec2(SDR_MIN_LUMINANCE, SDR_MAX_LUMINANCE);

    // The copy goes into an unsigned buffer, so anything outside its range is lost. Colours
    // outside the work buffer's primaries arrive here as *negative* components - the buffer is
    // extended range, and BT.2020 red is (1.66, -0.125, -0.018) in a BT.709 basis. Clipping
    // would land every one of them on the hull, making Display P3 red and BT.2020 red the same
    // pixel: not dimmed, but indistinguishable. Compress instead. See F-33.
    //
    // Anchored on the peak channel, not on the achromatic axis: see gamutCompress(). The
    // destination's luminance weights are deliberately not passed in - compressing toward equal
    // luminance is what made the first attempt darker than the clip it replaced.
    //
    // Unpremultiplied, like the tone mapping above and for the same reason: compressing a
    // translucent surface as though it were dimmer puts it on a different part of the curve.
    mirrorColor.rgb = gamutCompressNit(mirrorColor.rgb, mirrorRange, mirrorGamutKnee);

    mirrorColor.a = finalAlpha;
    mirrorColor.rgb *= mirrorColor.a;
    mirrorColor = fromLinearNit(mirrorColor, CM_TRANSFER_FUNCTION_SRGB, mirrorRange);
#endif

#if USE_SDR_MOD
    pixColor = saturate(pixColor, dstxyz, sdrSaturation);
    pixColor.rgb *= sdrBrightnessMultiplier;
#endif

#if USE_CLIENT_CTM
    // hyprland-ctm-control-v1's matrix - night light and similar - applied here rather than
    // pushed to the connector's KMS CTM property.
    //
    // The KMS property multiplies the *encoded* scanout signal, and Hyprland never programs a
    // DEGAMMA_LUT, so on a PQ output the matrix lands on PQ code values. That is not a colour
    // transform: an intended 0.70 blue gain delivers 44% of it at 5 nits and 21% at 400, an
    // error that worsens with brightness. Here the light is already linear, so it is. See F-13.
    //
    // Deliberately *after* the mirror copy taken above. The KMS CTM is applied at scanout,
    // downstream of the mirror framebuffer, so it has never appeared in screenshots, screen
    // shares or a mirrored second monitor. Moving it in front of that copy would silently start
    // baking night-light tint into every capture, which is a behaviour change nobody asked for.
    //
    // pixColor is unpremultiplied linear light in the destination primaries here, carried in
    // nits. A matrix is a linear operator, so the nit scaling passes straight through it and the
    // result is the same as applying it to a 0-1 normalised triple.
    //
    // Applied to the light *above the display's black floor*, not to the raw nit value. The
    // encoding on the way out subtracts dstTFRange[0] again, so applying the matrix to the raw
    // value makes the whole transform affine: a constant of range0 * (M*white - white) / span is
    // added to every pixel. For a warming matrix that constant is negative in G and B, and at
    // the dark end it clamps - on a gamma-2.2 output with the 0.2 cd/m2 default floor, a code-8
    // neutral grey came out (8, 2, 0), red, where the connector route gives (8, 5, 3). Black is
    // the display's residual glow; a colour transform cannot tint it and should not try.
    pixColor.rgb = vec3(dstTFRange[0]) + clientCTM * (pixColor.rgb - vec3(dstTFRange[0]));
#endif

    pixColor.a = finalAlpha;
    pixColor.rgb *= pixColor.a;
    pixColor = fromLinearNit(pixColor, dstTF, dstTFRange);
#endif

#if USE_MIRROR
    vec4[2] pixColors;
    pixColors[0] = pixColor;
    pixColors[1] = mirrorColor;
    return pixColors;
#else
    return pixColor;
#endif
}

#endif

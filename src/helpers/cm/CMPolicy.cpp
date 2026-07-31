#include "CMPolicy.hpp"

#include <algorithm>
#include <cmath>

using namespace NColorManagement;
using namespace Render;

// Is this an SDR source headed for an HDR target?
//
// An EXT_LINEAR target is the internal fp16 work buffer, which is only an HDR target when the
// monitor behind it is; that is why the monitor's transfer function has to be an input rather
// than something read from the renderer.
static bool isSDR2HDR(const SImageDescription& src, const SImageDescription& dst, eTransferFunction monitorTF) {
    // might be too strict
    return (src.transferFunction == CM_TRANSFER_FUNCTION_SRGB || src.transferFunction == CM_TRANSFER_FUNCTION_GAMMA22) &&
        (dst.transferFunction == CM_TRANSFER_FUNCTION_ST2084_PQ || dst.transferFunction == CM_TRANSFER_FUNCTION_HLG ||
         (dst.transferFunction == CM_TRANSFER_FUNCTION_EXT_LINEAR && monitorTF == CM_TRANSFER_FUNCTION_ST2084_PQ));
}

// The peak luminance the tone mapper should compress from, in cd/m2.
//
// Prefer what the content actually contains over what it was mastered on, and either over the
// ceiling of the encoding:
//
//   maxCLL                  the brightest pixel the content declares
//   masteringLuminances.max the display it was graded on
//   luminances.max          only when the client actually set it
//   a plausible default     otherwise
//
// The last case is the one that matters. A PQ description whose client never called
// set_luminances carries max = 10000, which is the ceiling of ST 2084 rather than a property of
// the content, and every real HDR stream is graded far below it. Compressing from 10000 to a
// 400 cd/m2 display puts the tone curve's knee near 24 cd/m2 and crushes the mid-tones of
// content that never needed compressing at all.
//
// maxCLL and the mastering luminances were parsed and stored but never consulted before this.
static float sourcePeakLuminance(const SImageDescription& src) {
    if (src.maxCLL > 0)
        return src.maxCLL;

    if (src.masteringLuminances.max > 0)
        return src.masteringLuminances.max;

    if (src.luminancesExplicit && src.luminances.max > 0)
        return src.luminances.max;

    const bool IS_HDR_TF = src.transferFunction == CM_TRANSFER_FUNCTION_ST2084_PQ || src.transferFunction == CM_TRANSFER_FUNCTION_HLG;
    if (IS_HDR_TF)
        return std::min(sc<float>(src.luminances.max), sc<float>(DEFAULT_UNKNOWN_HDR_PEAK));

    // SDR encodings do not have this problem: their luminances.max is a real, small number.
    return src.luminances.max > 0 ? src.luminances.max : src.luminances.reference;
}

// SMPTE ST 2084 inverse EOTF: absolute luminance in cd/m2 to a PQ code value.
//
// Duplicated here rather than reaching into the shared conversion helpers because those operate
// on RGBAColor and this needs a scalar; the constants are the spec's and are checked against the
// shader's own implementation by the conformance tests.
static float pqFromNits(float nits) {
    constexpr double M1 = 0.1593017578125, M2 = 78.84375, C1 = 0.8359375, C2 = 18.8515625, C3 = 18.6875;

    const double     Y = std::clamp(sc<double>(nits) / 10000.0, 0.0, 1.0);
    const double     E = std::pow(Y, M1);
    return sc<float>(std::pow((C1 + C2 * E) / (1.0 + C3 * E), M2));
}

// How to interpret the source's transfer function.
//
// A surface that declared an image description is taken at its word, except that gamma22force
// overrides even that. An untagged surface gets whatever render:cm_sdr_eotf says, because it
// never told us anything and the config is the only evidence available.
static eTransferFunction resolveSourceTF(const SCMPolicyInputs& inputs) {
    const auto& SRC = inputs.src->value();

    if (!inputs.srcIsSurface || (SRC.transferFunction != CM_TRANSFER_FUNCTION_GAMMA22 && SRC.transferFunction != CM_TRANSFER_FUNCTION_SRGB))
        return SRC.transferFunction;

    if (inputs.srcIsTaggedSurface) {
        if (inputs.sdrEOTF == NTransferFunction::TF_FORCED_GAMMA22 && SRC.transferFunction == CM_TRANSFER_FUNCTION_SRGB)
            return CM_TRANSFER_FUNCTION_GAMMA22;
        return SRC.transferFunction;
    }

    switch (inputs.sdrEOTF) {
        case NTransferFunction::TF_SRGB: return CM_TRANSFER_FUNCTION_SRGB;
        case NTransferFunction::TF_GAMMA22:
        case NTransferFunction::TF_FORCED_GAMMA22: return CM_TRANSFER_FUNCTION_GAMMA22;
        default: return SRC.transferFunction;
    }
}

SColorMatrix NColorManagement::conjugateMatrix(const SColorMatrix& matrix, const SColorMatrix& toBasis) {
    // Non-const: CMatrix3::mat() is not a const member.
    auto toB   = Hyprgraphics::CMatrix3(toBasis);
    auto fromB = toB.invert();

    // Inverted rather than derived from the reverse primaries conversion so that it is exactly
    // the inverse of the matrix used on the left, not merely a matrix that ought to agree with
    // it. With both computed independently a disagreement would show up as a small tint that
    // nothing measures.
    auto result = toB * Hyprgraphics::CMatrix3(matrix) * fromB;
    return result.mat();
}

SColorMatrix NColorManagement::clientCTMInPrimaries(const SColorMatrix& ctm, const WP<const CPrimaries>& dstPrimaries) {
    if (!dstPrimaries || dstPrimaries->value() == CLIENT_CTM_PRIMARIES)
        return ctm;

    // The same conversion computeCMSettings() puts in convertMatrix, from the same cache: the
    // canonical basis into the destination's. Deliberately not read off convertMatrix itself,
    // which is source-to-destination and whose source is only incidentally BT.709.
    auto toDst = CPrimaries::from(CLIENT_CTM_PRIMARIES)->convertMatrix(dstPrimaries);
    return conjugateMatrix(ctm, toDst.mat());
}

SCMSettings NColorManagement::computeCMSettings(const SCMPolicyInputs& inputs) {
    const auto& SRC = inputs.src->value();
    const auto& DST = inputs.dst->value();

    const bool  NEEDS_SDR_MOD = inputs.modifySDR && isSDR2HDR(SRC, DST, inputs.monitorTF);

    // Used for both directions now. The HDR -> SDR path used to compress from the transfer
    // function's ceiling instead, which meant HDR video in a window on an SDR desktop was tone
    // mapped as though it peaked at 10000 cd/m2 no matter what it actually contained.
    const float MAX_LUMINANCE     = sourcePeakLuminance(SRC);
    const auto  DST_MAX_LUMINANCE = DST.luminances.max > 0 ? DST.luminances.max : 10000;

    // Non-const: CMatrix3::mat() is not a const member.
    auto       matrix = inputs.src->getPrimaries()->convertMatrix(inputs.dst->getPrimaries());
    auto       toXYZ  = inputs.dst->getPrimaries()->value().toXYZ();

    const bool NEEDS_MOD = NEEDS_SDR_MOD && ((inputs.sdrSaturation > 0 && inputs.sdrSaturation != 1.0F) || (inputs.sdrBrightness > 0 && inputs.sdrBrightness != 1.0F));

    // Resolve the SDR luminance overrides.
    //
    // A negative config value means "auto". When SDR content is being promoted into an HDR
    // target, auto means match the destination rather than fall back to the transfer function's
    // own defaults, because those defaults describe a 1996 reference CRT and say nothing about
    // the display in front of the user:
    //
    //   white -> the destination's reference luminance, so the desktop and HDR content share a
    //            diffuse white. The old 80 cd/m2 default sat 2.54x below the 203 cd/m2 BT.2408
    //            puts HDR reference white at, which is why the desktop visibly dimmed the moment
    //            HDR engaged.
    //   black -> the destination's black. The old 0.2 cd/m2 default is an LCD-era floor; on a
    //            panel whose black is zero it lifts SDR black to PQ code 21 of 255.
    //
    // Outside the SDR -> HDR path nothing is overridden, exactly as before.
    const float SDR_MIN = !NEEDS_SDR_MOD ? -1.F : (inputs.sdrMinLuminance >= 0 ? inputs.sdrMinLuminance : DST.luminances.min);
    const int   SDR_MAX = !NEEDS_SDR_MOD ? -1 : (inputs.sdrMaxLuminance >= 0 ? inputs.sdrMaxLuminance : sc<int>(DST.luminances.reference));

    // The shader re-tests this against the value it is handed, so the decision here has to be
    // made on the same number. Deciding on the unscaled peak and uploading the scaled one lets
    // the two disagree: when they do, SH_FEAT_TONEMAP is not compiled at all and nothing bounds
    // the result to the display's range.
    const float SCALED_MAX_LUMINANCE = MAX_LUMINANCE * DST.luminances.reference / SRC.luminances.reference;
    const bool  NEEDS_TONEMAP        = SCALED_MAX_LUMINANCE >= DST_MAX_LUMINANCE * 1.01;

    // Gamut compression for the capture copy, and whether it should run at all.
    //
    // The columns of convertMatrix are the source primaries expressed in the destination's, so
    // a negative element says exactly "this source primary is outside the destination gamut".
    // If none is negative the source triangle sits inside the destination's, no colour can fall
    // outside, and clipping is already a no-op - so compressing would only desaturate the
    // screenshot for nothing. Measured: with the knee applied unconditionally, an ordinary
    // BT.709 red captured as (244, 45, 45) instead of (255, 0, 0), in every screenshot, whether
    // or not any wide-gamut content was on screen.
    //
    // The knee is high because sRGB's toe magnifies small leaks: a colour on the gamut boundary
    // has to stay very nearly on it, or a couple of percent of linear light in the other two
    // channels shows up as a visibly washed-out primary. 0.95 leaves the inner 95% of the
    // distance to the boundary untouched and still separates BT.709, P3 and BT.2020 red into
    // clearly distinct pixels.
    // DISABLED 2026-07-31, after measuring it on hardware. Compressing chroma toward the
    // achromatic axis at constant luminance darkens saturated colours badly, because a saturated
    // primary's luminance is inherently low - red's is 0.21 - so pulling its chroma in drags it
    // toward a dark grey. Measured through the real shader, BT.2020 red at equal luminance came
    // out at R = 0.46 with blue leaked to 0.19, against 1.0 for clipping. It preserves luminance
    // and destroys apparent brightness, which is backwards for exactly the content it exists to
    // help.
    //
    // Clipping is still wrong for the reasons in F-33; this particular replacement was worse. A
    // correct one has to work in a space where lightness is not luminance, which is what every
    // real implementation does and what the ICtCp machinery in tonemap.glsl was already for.
    // The plumbing and the disabled tests are kept for that.
    static constexpr float GAMUT_COMPRESS_KNEE = 0.95F;
    (void)GAMUT_COMPRESS_KNEE;

    // Kept for the replacement: the columns of convertMatrix are the source primaries expressed
    // in the destination's, so a negative element says exactly "this source primary is outside
    // the destination gamut". Any correct gamut mapping still wants this gate, so that ordinary
    // in-gamut content is provably untouched.
    const auto& CONVERT      = matrix.mat();
    const bool  SRC_FITS_DST = std::ranges::all_of(
        CONVERT, [](const auto& row) { return std::ranges::all_of(row, [](const double V) { return V >= -1e-6; }); });
    (void)SRC_FITS_DST;

    return SCMSettings{
        .sourceTF        = resolveSourceTF(inputs),
        .targetTF        = DST.transferFunction,
        .srcTFRange      = {.min = SRC.getTFMinLuminance(SDR_MIN), .max = SRC.getTFMaxLuminance(SDR_MAX)},
        .dstTFRange      = {.min = DST.getTFMinLuminance(SDR_MIN), .max = DST.getTFMaxLuminance(SDR_MAX)},
        .srcRefLuminance = SRC.luminances.reference,
        .dstRefLuminance = DST.luminances.reference,
        .convertMatrix   = matrix.mat(),

        .needsTonemap     = inputs.tonemapMode != 0 && NEEDS_TONEMAP,
        .tonemapMode      = inputs.tonemapMode,
        .maxLuminance     = NEEDS_TONEMAP && inputs.tonemapMode == 2 ? sc<float>(DST_MAX_LUMINANCE) : SCALED_MAX_LUMINANCE,
        .dstMaxLuminance  = sc<float>(DST_MAX_LUMINANCE),
        .dstPrimaries2XYZ = toXYZ.mat(),
        .eetfParams       = {pqFromNits(SRC.getTFMinLuminance(SDR_MIN)), pqFromNits(SCALED_MAX_LUMINANCE), pqFromNits(DST.getTFMinLuminance(SDR_MIN)),
                             pqFromNits(sc<float>(DST_MAX_LUMINANCE))},
        // The capture copy always targets SDR, whatever the display is doing, so it needs its own
        // curve: the source's range compressed into the fixed range the copy is encoded in.
        .mirrorSrcPeak           = MAX_LUMINANCE,
        .mirrorEetfParams        = {pqFromNits(SRC.getTFMinLuminance(-1)), pqFromNits(MAX_LUMINANCE), pqFromNits(SDR_MIN_LUMINANCE), pqFromNits(SDR_MAX_LUMINANCE)},
        .mirrorGamutKnee         = 1.F, // disabled, see above
        .needsSDRmod             = NEEDS_MOD,
        .sdrSaturation           = NEEDS_SDR_MOD && inputs.sdrSaturation > 0 ? inputs.sdrSaturation : 1.0F,
        .sdrBrightnessMultiplier = NEEDS_SDR_MOD && inputs.sdrBrightness > 0 ? inputs.sdrBrightness : 1.0F,
    };
}

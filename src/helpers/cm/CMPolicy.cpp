#include "CMPolicy.hpp"

#include <algorithm>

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

static bool isHDR2SDR(const SImageDescription& src, const SImageDescription& dst) {
    // might be too strict
    return (src.transferFunction == CM_TRANSFER_FUNCTION_ST2084_PQ || src.transferFunction == CM_TRANSFER_FUNCTION_HLG) &&
        (dst.transferFunction == CM_TRANSFER_FUNCTION_SRGB || dst.transferFunction == CM_TRANSFER_FUNCTION_GAMMA22);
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

SCMSettings NColorManagement::computeCMSettings(const SCMPolicyInputs& inputs) {
    const auto& SRC = inputs.src->value();
    const auto& DST = inputs.dst->value();

    const bool  NEEDS_SDR_MOD = inputs.modifySDR && isSDR2HDR(SRC, DST, inputs.monitorTF);
    const bool  NEEDS_HDR_MOD = !NEEDS_SDR_MOD && isHDR2SDR(SRC, DST);

    const float MAX_LUMINANCE     = NEEDS_HDR_MOD ? SRC.getTFMaxLuminance(-1) : (SRC.luminances.max > 0 ? SRC.luminances.max : SRC.luminances.reference);
    const auto  DST_MAX_LUMINANCE = DST.luminances.max > 0 ? DST.luminances.max : 10000;

    // Non-const: CMatrix3::mat() is not a const member.
    auto       matrix = inputs.src->getPrimaries()->convertMatrix(inputs.dst->getPrimaries());
    auto       toXYZ  = inputs.dst->getPrimaries()->value().toXYZ();

    const bool NEEDS_MOD = NEEDS_SDR_MOD && ((inputs.sdrSaturation > 0 && inputs.sdrSaturation != 1.0F) || (inputs.sdrBrightness > 0 && inputs.sdrBrightness != 1.0F));

    // The shader re-tests this against the value it is handed, so the decision here has to be
    // made on the same number. Deciding on the unscaled peak and uploading the scaled one lets
    // the two disagree: when they do, SH_FEAT_TONEMAP is not compiled at all and nothing bounds
    // the result to the display's range.
    const float SCALED_MAX_LUMINANCE = MAX_LUMINANCE * DST.luminances.reference / SRC.luminances.reference;
    const bool  NEEDS_TONEMAP        = SCALED_MAX_LUMINANCE >= DST_MAX_LUMINANCE * 1.01;

    return SCMSettings{
        .sourceTF        = resolveSourceTF(inputs),
        .targetTF        = DST.transferFunction,
        .srcTFRange      = {.min = SRC.getTFMinLuminance(NEEDS_SDR_MOD ? inputs.sdrMinLuminance : -1), .max = SRC.getTFMaxLuminance(NEEDS_SDR_MOD ? inputs.sdrMaxLuminance : -1)},
        .dstTFRange      = {.min = DST.getTFMinLuminance(NEEDS_SDR_MOD ? inputs.sdrMinLuminance : -1), .max = DST.getTFMaxLuminance(NEEDS_SDR_MOD ? inputs.sdrMaxLuminance : -1)},
        .srcRefLuminance = SRC.luminances.reference,
        .dstRefLuminance = DST.luminances.reference,
        .convertMatrix   = matrix.mat(),

        .needsTonemap            = inputs.tonemapMode != 0 && NEEDS_TONEMAP,
        .tonemapMode             = inputs.tonemapMode,
        .maxLuminance            = NEEDS_TONEMAP && inputs.tonemapMode == 2 ? sc<float>(DST_MAX_LUMINANCE) : SCALED_MAX_LUMINANCE,
        .dstMaxLuminance         = sc<float>(DST_MAX_LUMINANCE),
        .dstPrimaries2XYZ        = toXYZ.mat(),
        .needsSDRmod             = NEEDS_MOD,
        .sdrSaturation           = NEEDS_SDR_MOD && inputs.sdrSaturation > 0 ? inputs.sdrSaturation : 1.0F,
        .sdrBrightnessMultiplier = NEEDS_SDR_MOD && inputs.sdrBrightness > 0 ? inputs.sdrBrightness : 1.0F,
    };
}

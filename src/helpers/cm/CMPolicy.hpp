#pragma once

#include "ColorManagement.hpp"
#include "../TransferFunction.hpp"
#include "../../render/types.hpp"

namespace NColorManagement {
    // The peak to assume for HDR content that never declared one. 10000 cd/m2 is the ceiling of
    // ST 2084, not a plausible mastering peak - essentially all real PQ content is graded at
    // 1000 or 4000 - and assuming the ceiling makes the tone curve compress content that did not
    // need it. See sourcePeakLuminance().
    inline constexpr uint32_t DEFAULT_UNKNOWN_HDR_PEAK = 1000;

    // Everything the policy needs to decide how one image description converts into another.
    // Gathered by IHyprRenderer::getCMSettings.
    struct SCMPolicyInputs {
        PImageDescription src;
        PImageDescription dst;

        // The configured interpretation of untagged SDR content, from render:cm_sdr_eotf.
        NTransferFunction::eTF sdrEOTF = NTransferFunction::TF_DEFAULT;

        // Whether the source is a surface that declared its own image description. Untagged
        // surfaces get sdrEOTF applied instead of being taken at face value.
        bool srcIsTaggedSurface = false;

        // Whether the source is a surface at all. Only surfaces are subject to sdrEOTF and to
        // per-window tone mapping rules; internally generated content is not.
        bool srcIsSurface = false;

        // Whether SDR content may be remapped on its way into an HDR target.
        bool modifySDR = false;

        // Monitor SDR luminance range, in cd/m2. Negative means "use the transfer function's
        // own default".
        float sdrMinLuminance = -1.F;
        int   sdrMaxLuminance = -1;

        // Monitor SDR appearance controls. Values <= 0 mean unset.
        float sdrSaturation = 1.F;
        float sdrBrightness = 1.F;

        // Per-window tone mapping mode: 0 off, 1 default, 2 clamp, 3 knee.
        int tonemapMode = 1;

        // The monitor's own transfer function. Needed because an EXT_LINEAR target is only an
        // HDR target when the monitor behind it is; the work buffer alone cannot say.
        eTransferFunction monitorTF = CM_TRANSFER_FUNCTION_SRGB;
    };

    // Decides how to convert between two image descriptions. Pure: no globals, no singletons.
    Render::SCMSettings computeCMSettings(const SCMPolicyInputs& inputs);

    // A 3x3 in the convention SCMSettings uses throughout: row-major, m[row][column], so that
    // m * v is sum_c m[row][c] * v[c]. The GL uploads transpose; nothing here does.
    using SColorMatrix = std::array<std::array<double, 3>, 3>;

    // The colour space hyprland-ctm-control-v1's set_ctm_for_output_precise defines its elements
    // in: linear light, BT.709 primaries. Fixed by the protocol and carried in no request
    // argument, which is the whole point - nine numbers that mean the same thing on every output.
    inline const SPCPRimaries& CLIENT_CTM_PRIMARIES = NColorPrimaries::BT709;

    // TO_BASIS * MATRIX * TO_BASIS^-1: re-express a linear transform so it has the same effect in
    // another RGB basis. Preserves the transform exactly, luminance included - do not renormalise.
    SColorMatrix conjugateMatrix(const SColorMatrix& matrix, const SColorMatrix& toBasis);

    // A client CTM from set_ctm_for_output_precise, re-expressed in the primaries the shader
    // composites in - i.e. the destination primaries of the pass that applies it, because the
    // shader applies it after convertMatrix.
    //
    // Without this, a BT.709 matrix is evaluated in whatever basis the output uses.
    //
    // Returned unchanged when the destination is already the canonical basis, so the common case is
    // exact.
    SColorMatrix clientCTMInPrimaries(const SColorMatrix& ctm, const WP<const CPrimaries>& dstPrimaries);
}

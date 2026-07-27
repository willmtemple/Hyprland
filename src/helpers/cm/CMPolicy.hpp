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

    // Everything the colour management policy needs in order to decide how one image description
    // should be converted into another.
    //
    // Passed explicitly rather than read from the renderer, the monitor and the config so that
    // the decision - which is where every luminance and tone mapping question is actually
    // settled - can be reasoned about and tested on its own. The renderer gathers these; see
    // IHyprRenderer::getCMSettings.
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
}

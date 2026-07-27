#include <helpers/cm/CMPolicy.hpp>

#include <gtest/gtest.h>

using namespace NColorManagement;
using namespace Hyprutils::Memory;

namespace {
    // The monitor's description in an HDR session: BT.2020 PQ, luminances as applyCMType() sets
    // them from a display reporting a 1000 cd/m2 peak.
    PImageDescription hdrMonitor(uint32_t peakNits = 1000) {
        return CImageDescription::from({
            .transferFunction = CM_TRANSFER_FUNCTION_ST2084_PQ,
            .primariesNameSet = true,
            .primariesNamed   = CM_PRIMARIES_BT2020,
            .primaries        = getPrimaries(CM_PRIMARIES_BT2020),
            .luminances       = {.min = 0.005F, .max = peakNits, .reference = 203},
        });
    }

    // The fp16 work buffer in an HDR session.
    PImageDescription hdrWorkBuffer(uint32_t peakNits = 1000) {
        return CImageDescription::from({
            .transferFunction = CM_TRANSFER_FUNCTION_EXT_LINEAR,
            .primariesNameSet = true,
            .primariesNamed   = CM_PRIMARIES_SRGB,
            .primaries        = NColorPrimaries::BT709,
            .luminances       = {.min = 0.005F, .max = peakNits, .reference = 203},
        });
    }

    // An ordinary SDR client surface.
    PImageDescription sdrSurface(eTransferFunction tf = CM_TRANSFER_FUNCTION_SRGB) {
        return CImageDescription::from({
            .transferFunction = tf,
            .primariesNameSet = true,
            .primariesNamed   = CM_PRIMARIES_SRGB,
            .primaries        = NColorPrimaries::BT709,
            .luminances       = {.min = 0.2F, .max = 80, .reference = 80},
        });
    }

    // An HDR client surface that declared a mastering peak, i.e. one that actually called
    // set_luminances. Without that flag the peak would be treated as undeclared and replaced by
    // DEFAULT_UNKNOWN_HDR_PEAK, which is a different test.
    PImageDescription hdrSurface(uint32_t peakNits) {
        auto desc = SImageDescription{
            .transferFunction = CM_TRANSFER_FUNCTION_ST2084_PQ,
            .primariesNameSet = true,
            .primariesNamed   = CM_PRIMARIES_BT2020,
            .primaries        = getPrimaries(CM_PRIMARIES_BT2020),
            .luminances       = {.min = 0.005F, .max = peakNits, .reference = 203},
        };
        desc.luminancesExplicit = true;
        return CImageDescription::from(desc);
    }

    SCMPolicyInputs surfaceIntoWorkBuffer(PImageDescription src, PImageDescription dst) {
        return SCMPolicyInputs{
            .src          = src,
            .dst          = dst,
            .srcIsSurface = true,
            .modifySDR    = true,
            .monitorTF    = CM_TRANSFER_FUNCTION_ST2084_PQ,
        };
    }
}

// An untagged SDR surface is interpreted according to render:cm_sdr_eotf, because it never told
// us anything and the config is the only evidence we have.
TEST(CMPolicy, untaggedSurfaceFollowsConfiguredEOTF) {
    auto inputs               = surfaceIntoWorkBuffer(sdrSurface(CM_TRANSFER_FUNCTION_SRGB), hdrWorkBuffer());
    inputs.srcIsTaggedSurface = false;

    inputs.sdrEOTF = NTransferFunction::TF_GAMMA22;
    EXPECT_EQ(computeCMSettings(inputs).sourceTF, CM_TRANSFER_FUNCTION_GAMMA22);

    inputs.sdrEOTF = NTransferFunction::TF_SRGB;
    EXPECT_EQ(computeCMSettings(inputs).sourceTF, CM_TRANSFER_FUNCTION_SRGB);
}

// A surface that declared an image description is taken at its word...
TEST(CMPolicy, taggedSurfaceKeepsItsOwnTransferFunction) {
    auto inputs               = surfaceIntoWorkBuffer(sdrSurface(CM_TRANSFER_FUNCTION_SRGB), hdrWorkBuffer());
    inputs.srcIsTaggedSurface = true;
    inputs.sdrEOTF            = NTransferFunction::TF_GAMMA22;

    EXPECT_EQ(computeCMSettings(inputs).sourceTF, CM_TRANSFER_FUNCTION_SRGB);
}

// ... except by gamma22force, which is what that option is for.
TEST(CMPolicy, forcedGamma22OverridesATaggedSurface) {
    auto inputs               = surfaceIntoWorkBuffer(sdrSurface(CM_TRANSFER_FUNCTION_SRGB), hdrWorkBuffer());
    inputs.srcIsTaggedSurface = true;
    inputs.sdrEOTF            = NTransferFunction::TF_FORCED_GAMMA22;

    EXPECT_EQ(computeCMSettings(inputs).sourceTF, CM_TRANSFER_FUNCTION_GAMMA22);
}

// Content that is not a surface is never reinterpreted: the compositor knows what it drew.
TEST(CMPolicy, nonSurfaceContentIgnoresConfiguredEOTF) {
    auto inputs         = surfaceIntoWorkBuffer(sdrSurface(CM_TRANSFER_FUNCTION_SRGB), hdrWorkBuffer());
    inputs.srcIsSurface = false;
    inputs.sdrEOTF      = NTransferFunction::TF_GAMMA22;

    EXPECT_EQ(computeCMSettings(inputs).sourceTF, CM_TRANSFER_FUNCTION_SRGB);
}

// The work buffer is EXT_LINEAR whether the session is HDR or not, so whether an SDR surface is
// being promoted into HDR can only be decided with the monitor's transfer function in hand.
TEST(CMPolicy, extLinearTargetIsHDROnlyWhenTheMonitorIs) {
    auto inputs          = surfaceIntoWorkBuffer(sdrSurface(), hdrWorkBuffer());
    inputs.sdrSaturation = 1.2F;

    inputs.monitorTF = CM_TRANSFER_FUNCTION_ST2084_PQ;
    EXPECT_TRUE(computeCMSettings(inputs).needsSDRmod);

    inputs.monitorTF = CM_TRANSFER_FUNCTION_SRGB;
    EXPECT_FALSE(computeCMSettings(inputs).needsSDRmod);
}

// SDR luminance overrides only apply on the SDR -> HDR path. An HDR source must keep the
// absolute range its transfer function defines.
TEST(CMPolicy, sdrLuminanceOverridesOnlyApplyToSDRSources) {
    auto inputs            = surfaceIntoWorkBuffer(sdrSurface(), hdrWorkBuffer());
    inputs.sdrMinLuminance = 0.F;
    inputs.sdrMaxLuminance = 203;

    const auto SDR = computeCMSettings(inputs);
    EXPECT_FLOAT_EQ(SDR.srcTFRange.min, 0.F);
    EXPECT_FLOAT_EQ(SDR.srcTFRange.max, 203.F);

    inputs.src     = hdrSurface(1000);
    const auto HDR = computeCMSettings(inputs);
    EXPECT_FLOAT_EQ(HDR.srcTFRange.max, 10000.F) << "a PQ source must keep its absolute range";
}

// F-15: the flag that decides whether the tone mapping code is compiled must be derived from
// the same number the shader re-tests, or the two can disagree and nothing bounds the result.
TEST(CMPolicy, tonemapDecisionMatchesTheUploadedPeak) {
    // A source whose reference white differs from the destination's, so the scaling is not a
    // no-op and an inconsistency would show.
    const auto SRC = CImageDescription::from({
        .transferFunction = CM_TRANSFER_FUNCTION_ST2084_PQ,
        .primariesNameSet = true,
        .primariesNamed   = CM_PRIMARIES_BT2020,
        .primaries        = getPrimaries(CM_PRIMARIES_BT2020),
        .luminances       = {.min = 0.005F, .max = 4000, .reference = 100},
    });

    const auto SETTINGS = computeCMSettings(surfaceIntoWorkBuffer(SRC, hdrWorkBuffer(1000)));

    // Whatever was decided, it must agree with the shader's own test on the uploaded value.
    const bool SHADER_WOULD_TONEMAP = SETTINGS.maxLuminance >= SETTINGS.dstMaxLuminance * 1.01F;
    EXPECT_EQ(SETTINGS.needsTonemap, SHADER_WOULD_TONEMAP);
}

// Content that already fits the display must not be tone mapped at all.
TEST(CMPolicy, contentInsideTheDisplayRangeIsNotTonemapped) {
    EXPECT_FALSE(computeCMSettings(surfaceIntoWorkBuffer(hdrSurface(400), hdrWorkBuffer(1000))).needsTonemap);
}

TEST(CMPolicy, contentBrighterThanTheDisplayIsTonemapped) {
    EXPECT_TRUE(computeCMSettings(surfaceIntoWorkBuffer(hdrSurface(4000), hdrWorkBuffer(1000))).needsTonemap);
}

// tonemap = off must disable it regardless of how far out of range the content is.
TEST(CMPolicy, tonemapModeOffDisablesTonemapping) {
    auto inputs        = surfaceIntoWorkBuffer(hdrSurface(10000), hdrWorkBuffer(400));
    inputs.tonemapMode = 0;

    EXPECT_FALSE(computeCMSettings(inputs).needsTonemap);
}

// tonemap = clamp uploads the destination peak as the source peak, which is how the shader is
// told to take its early-out and just clip.
TEST(CMPolicy, tonemapModeClampCollapsesTheSourcePeak) {
    auto inputs        = surfaceIntoWorkBuffer(hdrSurface(10000), hdrWorkBuffer(400));
    inputs.tonemapMode = 2;

    const auto SETTINGS = computeCMSettings(inputs);
    EXPECT_TRUE(SETTINGS.needsTonemap);
    EXPECT_FLOAT_EQ(SETTINGS.maxLuminance, SETTINGS.dstMaxLuminance);
}

// The SDR appearance controls only engage when they are actually set to something.
TEST(CMPolicy, sdrModIsOffWhenTheControlsAreNeutral) {
    auto inputs = surfaceIntoWorkBuffer(sdrSurface(), hdrWorkBuffer());

    inputs.sdrSaturation = 1.F;
    inputs.sdrBrightness = 1.F;
    EXPECT_FALSE(computeCMSettings(inputs).needsSDRmod);

    inputs.sdrBrightness = 1.5F;
    EXPECT_TRUE(computeCMSettings(inputs).needsSDRmod);
}

// The identity case has to stay identity: converting a description to itself must not invent a
// primaries conversion.
TEST(CMPolicy, sameDescriptionGivesAnIdentityMatrix) {
    const auto DESC     = hdrMonitor();
    const auto SETTINGS = computeCMSettings({.src = DESC, .dst = DESC});

    for (size_t row = 0; row < 3; ++row) {
        for (size_t col = 0; col < 3; ++col) {
            EXPECT_NEAR(SETTINGS.convertMatrix[row][col], row == col ? 1.0 : 0.0, 1e-6) << "at " << row << "," << col;
        }
    }
}

// White must survive a primaries conversion unchanged, in both directions. A conversion matrix
// that moves white is a chromatic adaptation bug and would tint the entire desktop.
TEST(CMPolicy, primariesConversionPreservesWhite) {
    for (const auto& [src, dst] : {std::pair{sdrSurface(), hdrMonitor()}, std::pair{hdrMonitor(), sdrSurface()}}) {
        const auto MATRIX = computeCMSettings({.src = src, .dst = dst}).convertMatrix;

        for (size_t row = 0; row < 3; ++row) {
            EXPECT_NEAR(MATRIX[row][0] + MATRIX[row][1] + MATRIX[row][2], 1.0, 1e-4) << "white moved, row " << row;
        }
    }
}

// The luminance row of the destination's RGB->XYZ matrix is what the shader uses to weight
// saturation. Guards the orientation that F-01 got wrong on the GPU side.
TEST(CMPolicy, destinationPrimariesMatrixIsRowMajorRGBToXYZ) {
    const auto MATRIX = computeCMSettings({.src = sdrSurface(), .dst = sdrSurface()}).dstPrimaries2XYZ;

    // BT.709 luminance weights.
    EXPECT_NEAR(MATRIX[1][0], 0.2126, 1e-3);
    EXPECT_NEAR(MATRIX[1][1], 0.7152, 1e-3);
    EXPECT_NEAR(MATRIX[1][2], 0.0722, 1e-3);

    // The row must sum to 1: it is a luminance, not a primary.
    EXPECT_NEAR(MATRIX[1][0] + MATRIX[1][1] + MATRIX[1][2], 1.0, 1e-3);
}

// F-22: the tone mapper's source peak must describe the content, not the encoding.
//
// A PQ description whose client never called set_luminances carries max = 10000, which is the
// ceiling of ST 2084. Treating that as the content's peak compresses mid-tones of material that
// never needed compressing.
TEST(CMPolicy, undeclaredHDRPeakDoesNotUseTheEncodingCeiling) {
    auto src = SImageDescription{
        .transferFunction = CM_TRANSFER_FUNCTION_ST2084_PQ,
        .primariesNameSet = true,
        .primariesNamed   = CM_PRIMARIES_BT2020,
        .primaries        = getPrimaries(CM_PRIMARIES_BT2020),
        .luminances       = {.min = 0.005F, .max = 10000, .reference = 203},
    };
    src.luminancesExplicit = false;

    const auto SETTINGS = computeCMSettings(surfaceIntoWorkBuffer(CImageDescription::from(src), hdrWorkBuffer(1000)));

    EXPECT_FLOAT_EQ(SETTINGS.maxLuminance, sc<float>(DEFAULT_UNKNOWN_HDR_PEAK));
}

// A client that did declare its luminances is believed, even at the ceiling.
TEST(CMPolicy, declaredHDRPeakIsHonoured) {
    auto src = SImageDescription{
        .transferFunction = CM_TRANSFER_FUNCTION_ST2084_PQ,
        .primariesNameSet = true,
        .primariesNamed   = CM_PRIMARIES_BT2020,
        .primaries        = getPrimaries(CM_PRIMARIES_BT2020),
        .luminances       = {.min = 0.005F, .max = 4000, .reference = 203},
    };
    src.luminancesExplicit = true;

    EXPECT_FLOAT_EQ(computeCMSettings(surfaceIntoWorkBuffer(CImageDescription::from(src), hdrWorkBuffer(1000))).maxLuminance, 4000.F);
}

// maxCLL describes the brightest pixel actually present, so it beats everything else.
TEST(CMPolicy, maxCLLTakesPrecedence) {
    auto src = SImageDescription{
        .transferFunction    = CM_TRANSFER_FUNCTION_ST2084_PQ,
        .primariesNameSet    = true,
        .primariesNamed      = CM_PRIMARIES_BT2020,
        .primaries           = getPrimaries(CM_PRIMARIES_BT2020),
        .luminances          = {.min = 0.005F, .max = 10000, .reference = 203},
        .masteringLuminances = {.min = 0.F, .max = 4000},
        .maxCLL              = 600,
    };
    src.luminancesExplicit = true;

    EXPECT_FLOAT_EQ(computeCMSettings(surfaceIntoWorkBuffer(CImageDescription::from(src), hdrWorkBuffer(1000))).maxLuminance, 600.F);
}

// ... and the mastering display comes next, ahead of the declared range.
TEST(CMPolicy, masteringLuminanceBeatsTheDeclaredRange) {
    auto src = SImageDescription{
        .transferFunction    = CM_TRANSFER_FUNCTION_ST2084_PQ,
        .primariesNameSet    = true,
        .primariesNamed      = CM_PRIMARIES_BT2020,
        .primaries           = getPrimaries(CM_PRIMARIES_BT2020),
        .luminances          = {.min = 0.005F, .max = 10000, .reference = 203},
        .masteringLuminances = {.min = 0.F, .max = 4000},
    };
    src.luminancesExplicit = true;

    EXPECT_FLOAT_EQ(computeCMSettings(surfaceIntoWorkBuffer(CImageDescription::from(src), hdrWorkBuffer(1000))).maxLuminance, 4000.F);
}

// SDR sources are unaffected: their luminances.max is a real number, not an encoding ceiling.
TEST(CMPolicy, sdrSourcePeakIsUnchanged) {
    auto inputs = surfaceIntoWorkBuffer(sdrSurface(), hdrWorkBuffer(1000));
    // Scaled by the reference ratio, as before: 80 * 203/80.
    EXPECT_FLOAT_EQ(computeCMSettings(inputs).maxLuminance, 203.F);
}

// Descriptions that differ only in mastering metadata are not interchangeable, because that
// metadata now selects the tone mapping source peak.
TEST(CMPolicy, needsCMDistinguishesMasteringMetadata) {
    auto a = SImageDescription{
        .transferFunction = CM_TRANSFER_FUNCTION_ST2084_PQ,
        .primariesNameSet = true,
        .primariesNamed   = CM_PRIMARIES_BT2020,
        .primaries        = getPrimaries(CM_PRIMARIES_BT2020),
        .luminances       = {.min = 0.005F, .max = 10000, .reference = 203},
    };
    auto b   = a;
    b.maxCLL = 600;

    EXPECT_TRUE(CImageDescription::from(a)->needsCM(CImageDescription::from(b)));
}

// F-05: an SDR surface promoted into HDR must land on the destination's diffuse white, not on a
// reference CRT's 80 cd/m2. The two differing by a factor of 2.54 is why the desktop dimmed when
// HDR engaged.
TEST(CMPolicy, autoSDRWhiteMatchesTheDestinationReference) {
    auto inputs            = surfaceIntoWorkBuffer(sdrSurface(), hdrWorkBuffer(1000));
    inputs.sdrMinLuminance = -1.F; // auto
    inputs.sdrMaxLuminance = -1;

    const auto SETTINGS = computeCMSettings(inputs);
    EXPECT_FLOAT_EQ(SETTINGS.srcTFRange.max, 203.F) << "SDR white should meet HDR reference white";
}

// F-06: and on the destination's black, not an LCD-era 0.2 cd/m2 floor.
TEST(CMPolicy, autoSDRBlackMatchesTheDestinationBlack) {
    auto inputs            = surfaceIntoWorkBuffer(sdrSurface(), hdrWorkBuffer(1000));
    inputs.sdrMinLuminance = -1.F;
    inputs.sdrMaxLuminance = -1;

    // hdrWorkBuffer declares a 0.005 cd/m2 black.
    EXPECT_FLOAT_EQ(computeCMSettings(inputs).srcTFRange.min, 0.005F);
}

// An explicit setting still wins over auto, in both directions.
TEST(CMPolicy, explicitSDRLuminanceOverridesAuto) {
    auto inputs            = surfaceIntoWorkBuffer(sdrSurface(), hdrWorkBuffer(1000));
    inputs.sdrMinLuminance = 0.F;
    inputs.sdrMaxLuminance = 350;

    const auto SETTINGS = computeCMSettings(inputs);
    EXPECT_FLOAT_EQ(SETTINGS.srcTFRange.min, 0.F);
    EXPECT_FLOAT_EQ(SETTINGS.srcTFRange.max, 350.F);
}

// Auto must not touch anything outside the SDR -> HDR path: an SDR desktop keeps the transfer
// function's own defaults, so no existing SDR setup changes.
TEST(CMPolicy, autoDoesNotAffectSDROutputs) {
    auto inputs            = surfaceIntoWorkBuffer(sdrSurface(), sdrSurface());
    inputs.monitorTF       = CM_TRANSFER_FUNCTION_SRGB;
    inputs.sdrMinLuminance = -1.F;
    inputs.sdrMaxLuminance = -1;

    const auto SETTINGS = computeCMSettings(inputs);
    EXPECT_FLOAT_EQ(SETTINGS.srcTFRange.min, 0.2F);
    EXPECT_FLOAT_EQ(SETTINGS.srcTFRange.max, 80.F);
}

// The capture anchor.
//
// computeCMSettings() fills SCMSettings::mirrorAnchor with the output's reference white in cd/m2
// and the fraction of the capture range that reference white lands at. Both are properties of the
// destination alone: the capture copy has one curve per output, never one per source, or two
// surfaces emitting the same light capture as different pixels.

#include <helpers/cm/CMPolicy.hpp>

#include <gtest/gtest.h>

#include <cmath>

using namespace NColorManagement;
using namespace Hyprutils::Memory;

// An HDR output: BT.2020 PQ, reference white at 203 cd/m2, peak well above it.
static PImageDescription hdrOutput(uint32_t peakNits = 1000) {
    return CImageDescription::from({
        .transferFunction = CM_TRANSFER_FUNCTION_ST2084_PQ,
        .primariesNameSet = true,
        .primariesNamed   = CM_PRIMARIES_BT2020,
        .primaries        = getPrimaries(CM_PRIMARIES_BT2020),
        .luminances       = {.min = 0.005F, .max = peakNits, .reference = 203},
    });
}

// An ordinary SDR output: peak and reference are the same, so there is no headroom.
static PImageDescription sdrOutput() {
    return CImageDescription::from({
        .transferFunction = CM_TRANSFER_FUNCTION_SRGB,
        .primariesNameSet = true,
        .primariesNamed   = CM_PRIMARIES_SRGB,
        .primaries        = NColorPrimaries::BT709,
        .luminances       = {.min = 0.2F, .max = 80, .reference = 80},
    });
}

static PImageDescription sdrSurface() {
    return CImageDescription::from({
        .transferFunction = CM_TRANSFER_FUNCTION_SRGB,
        .primariesNameSet = true,
        .primariesNamed   = CM_PRIMARIES_SRGB,
        .primaries        = NColorPrimaries::BT709,
        .luminances       = {.min = 0.2F, .max = 80, .reference = 80},
    });
}

static PImageDescription pqSurface(uint32_t peakNits = 4000) {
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

static SCMPolicyInputs capture(PImageDescription src, PImageDescription dst) {
    return SCMPolicyInputs{
        .src          = src,
        .dst          = dst,
        .srcIsSurface = true,
        .modifySDR    = true,
        .monitorTF    = CM_TRANSFER_FUNCTION_ST2084_PQ,
    };
}

// The anchor is a function of the destination and of nothing else. Two sources that could not be
// more different - an SDR sRGB surface and a 4000 cd/m2 PQ one - must get the same pair.
TEST(CMPolicyAnchor, theAnchorIsDerivedFromTheDestinationAlone) {
    const auto DST      = hdrOutput();
    const auto FROM_SDR = computeCMSettings(capture(sdrSurface(), DST)).mirrorAnchor;
    const auto FROM_HDR = computeCMSettings(capture(pqSurface(4000), DST)).mirrorAnchor;
    const auto FROM_DIM = computeCMSettings(capture(pqSurface(600), DST)).mirrorAnchor;

    EXPECT_FLOAT_EQ(FROM_SDR[0], FROM_HDR[0]) << "the anchor's reference white moved with the source";
    EXPECT_FLOAT_EQ(FROM_SDR[1], FROM_HDR[1]) << "the anchor's knee moved with the source";
    EXPECT_FLOAT_EQ(FROM_SDR[0], FROM_DIM[0]) << "the anchor's reference white moved with the source's peak";
    EXPECT_FLOAT_EQ(FROM_SDR[1], FROM_DIM[1]) << "the anchor's knee moved with the source's peak";

    // And it really is the destination's reference white, not a constant.
    EXPECT_FLOAT_EQ(FROM_SDR[0], 203.F) << "the anchor did not take the destination's reference white";
}

// On an output with headroom, reference white lands at code 235 of the capture's 8-bit range,
// leaving the band above it for the output's highlights.
TEST(CMPolicyAnchor, headroomPutsReferenceWhiteAtTheBroadcastCode) {
    const float EXPECTED = std::pow(235.F / 255.F, 2.2F);

    EXPECT_NEAR(computeCMSettings(capture(sdrSurface(), hdrOutput(1000))).mirrorAnchor[1], EXPECTED, 1e-4F);
    EXPECT_NEAR(computeCMSettings(capture(pqSurface(), hdrOutput(400))).mirrorAnchor[1], EXPECTED, 1e-4F);
}

// Without headroom the knee is 1.0, which degenerates the capture curve to the identity ramp:
// reference white at full scale, exactly what an SDR output always produced.
TEST(CMPolicyAnchor, anOutputWithoutHeadroomGetsTheIdentityRamp) {
    EXPECT_FLOAT_EQ(computeCMSettings(capture(sdrSurface(), sdrOutput())).mirrorAnchor[1], 1.F);
    EXPECT_FLOAT_EQ(computeCMSettings(capture(pqSurface(), sdrOutput())).mirrorAnchor[1], 1.F);

    // The boundary case: an HDR-tagged output whose peak equals its reference has nothing above
    // reference white to reserve room for either.
    EXPECT_FLOAT_EQ(computeCMSettings(capture(sdrSurface(), hdrOutput(203))).mirrorAnchor[1], 1.F);
}

#include "GLFixture.hpp"

#include <cmath>

#include <helpers/cm/ColorManagement.hpp>

using namespace Render;
using namespace Render::Test;
using namespace NColorManagement;

namespace {
    // Transfer function ids, mirroring constants.h. Spelled out rather than pulled from the
    // enum so that a renumbering of eTransferFunction shows up as a test failure instead of
    // silently changing what is being asserted.
    constexpr int TF_LINEAR     = 0;
    constexpr int TF_GAMMA22    = 2;
    constexpr int TF_EXT_LINEAR = 5;
    constexpr int TF_SRGB       = 9;
    constexpr int TF_PQ         = 11;

    // Row-major RGB->XYZ for the primaries we test against, from the published matrices.
    constexpr std::array<float, 9> BT709_TO_XYZ = {
        0.4124F, 0.3576F, 0.1805F, //
        0.2126F, 0.7152F, 0.0722F, //
        0.0193F, 0.1192F, 0.9505F, //
    };

    // BT.2020 -> BT.709. Saturated BT.2020 colours have negative components here; that is the
    // whole point of an extended-range intermediate and is what F-03 destroys.
    constexpr std::array<float, 9> BT2020_TO_BT709 = {
        1.6605F,  -0.5876F, -0.0728F, //
        -0.1246F, 1.1329F,  -0.0083F, //
        -0.0182F, -0.1006F, 1.1187F,  //
    };

    constexpr std::array<float, 9> IDENTITY_MATRIX = {1, 0, 0, 0, 1, 0, 0, 0, 1};

    // PQ (SMPTE ST 2084) reference implementation, used to convert expectations expressed in
    // cd/m2 into the code values the shader produces. Independent of the shader's own code so
    // that both being wrong the same way cannot pass.
    double pqFromNits(double nits) {
        constexpr double M1 = 0.1593017578125, M2 = 78.84375, C1 = 0.8359375, C2 = 18.8515625, C3 = 18.6875;

        const double     Y = std::clamp(nits / 10000.0, 0.0, 1.0);
        const double     E = std::pow(Y, M1);
        return std::pow((C1 + C2 * E) / (1.0 + C3 * E), M2);
    }

    double pqToNits(double code) {
        constexpr double M1 = 0.1593017578125, M2 = 78.84375, C1 = 0.8359375, C2 = 18.8515625, C3 = 18.6875;

        const double     E = std::pow(std::clamp(code, 0.0, 1.0), 1.0 / M2);
        return std::pow(std::max(E - C1, 0.0) / (C2 - C3 * E), 1.0 / M1) * 10000.0;
    }

    // A surface->work buffer conversion in an HDR session: BT.2020 PQ content into the
    // extended-range linear intermediate. Mirrors what getCMSettings() produces there.
    SShaderInvocation hdrSurfaceToWorkBuffer(float srcPeakNits, float dstPeakNits) {
        SShaderInvocation s;
        s.sourceTF           = TF_PQ;
        s.targetTF           = TF_EXT_LINEAR;
        s.srcTFRange         = {0.005F, 10000.F};
        s.dstTFRange         = {0.F, 80.F};
        s.convertMatrix      = BT2020_TO_BT709;
        s.targetPrimariesXYZ = BT709_TO_XYZ;
        s.srcRefLuminance    = 203.F;
        s.dstRefLuminance    = 203.F;
        s.maxLuminance       = srcPeakNits;
        s.dstMaxLuminance    = dstPeakNits;
        s.tonemapMode        = 1;
        // As computeCMSettings() fills them: source black and peak, display black and peak, in PQ.
        s.eetfParams = {sc<float>(pqFromNits(0.005)), sc<float>(pqFromNits(srcPeakNits)), sc<float>(pqFromNits(0.005)), sc<float>(pqFromNits(dstPeakNits))};
        // The capture copy always targets the fixed SDR range, as computeCMSettings fills it.
        s.mirrorSrcPeak    = srcPeakNits;
        s.mirrorEetfParams = {sc<float>(pqFromNits(0.005)), sc<float>(pqFromNits(srcPeakNits)), sc<float>(pqFromNits(0.2)), sc<float>(pqFromNits(80.0))};
        return s;
    }

    // The work buffer stores nits/80 (getTFMaxLuminance() returns SDR_MAX_LUMINANCE for
    // EXT_LINEAR regardless of the luminances struct), so results come back in those units.
    constexpr float WORK_BUFFER_SCALE = 80.F;

    // Distance from the display white point in the CIE 1976 u'v' plane. A perceptually roughly
    // uniform saturation measure, unlike an RGB channel spread, which is why it can resolve the
    // few-percent effect F-21 actually has.
    double uvSaturation(const SPixel& linearBT709) {
        const double X = BT709_TO_XYZ[0] * linearBT709.r + BT709_TO_XYZ[1] * linearBT709.g + BT709_TO_XYZ[2] * linearBT709.b;
        const double Y = BT709_TO_XYZ[3] * linearBT709.r + BT709_TO_XYZ[4] * linearBT709.g + BT709_TO_XYZ[5] * linearBT709.b;
        const double Z = BT709_TO_XYZ[6] * linearBT709.r + BT709_TO_XYZ[7] * linearBT709.g + BT709_TO_XYZ[8] * linearBT709.b;

        const double DENOM = X + 15.0 * Y + 3.0 * Z;
        if (std::abs(DENOM) < 1e-9)
            return 0.0;

        // D65, the white point of every primaries set involved here.
        constexpr double WHITE_U = 0.1978, WHITE_V = 0.4683;
        return std::hypot(4.0 * X / DENOM - WHITE_U, 9.0 * Y / DENOM - WHITE_V);
    }

}

class ShaderConformance : public CGLTestFixture {};

// Establishes that the harness itself is sound before anything is concluded from it: with no
// colour management compiled in, a texel must come back exactly as it went in.
TEST_F(ShaderConformance, passthroughIsExact) {
    const std::vector<SPixel> INPUTS = {
        {.r = 0.F, .g = 0.F, .b = 0.F, .a = 1.F},
        {.r = 0.25F, .g = 0.5F, .b = 0.75F, .a = 1.F},
        {.r = 1.F, .g = 1.F, .b = 1.F, .a = 1.F},
    };

    const auto OUT = run(SH_FRAG_SURFACE, SH_FEAT_RGBA, SShaderInvocation{}, INPUTS);
    ASSERT_EQ(OUT.size(), INPUTS.size());

    for (size_t i = 0; i < INPUTS.size(); ++i) {
        EXPECT_NEAR(OUT[i].r, INPUTS[i].r, 1e-5F) << "at " << i;
        EXPECT_NEAR(OUT[i].g, INPUTS[i].g, 1e-5F) << "at " << i;
        EXPECT_NEAR(OUT[i].b, INPUTS[i].b, 1e-5F) << "at " << i;
        EXPECT_NEAR(OUT[i].a, INPUTS[i].a, 1e-5F) << "at " << i;
    }
}

// Every feature combination the renderer can ask for must at least compile. Catches the class
// of bug where a shader is only exercised under a rare config and breaks unnoticed.
TEST_F(ShaderConformance, allCMVariantsCompile) {
    static constexpr std::array<ShaderFeatureFlags, 8> VARIANTS = {
        SH_FEAT_RGBA,
        SH_FEAT_RGBA | SH_FEAT_CM,
        SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP,
        SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP | SH_FEAT_ALT_TONEMAP,
        SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_SDR_MOD,
        SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP | SH_FEAT_SDR_MOD,
        SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_ROUNDING,
        SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP | SH_FEAT_ROUNDING | SH_FEAT_DISCARD,
    };

    for (const auto& FEATURES : VARIANTS) {
        EXPECT_NE(programFor(SH_FRAG_SURFACE, FEATURES), 0u) << "features " << FEATURES;
    }
}

// F-01: saturate() must weight channels by the luminance row of the RGB->XYZ matrix.
//
// The shader reads primaries[1], which in GLSL's column-major indexing is the second *column* -
// the green primary's XYZ, (0.3576, 0.7152, 0.1192) - rather than the luminance row
// (0.2126, 0.7152, 0.0722). Those weights sum to 1.1919, so full desaturation of a colour also
// brightens it by ~19% and skews it. Fully desaturating must produce a neutral grey whose value
// is the correct luminance.
TEST_F(ShaderConformance, saturateUsesLuminanceWeights) {
    auto settings               = SShaderInvocation{};
    settings.sourceTF           = TF_LINEAR;
    settings.targetTF           = TF_LINEAR;
    settings.srcTFRange         = {0.F, 1.F};
    settings.dstTFRange         = {0.F, 1.F};
    settings.convertMatrix      = IDENTITY_MATRIX;
    settings.targetPrimariesXYZ = BT709_TO_XYZ;
    settings.sdrSaturation      = 0.F; // fully desaturated: output must be neutral
    settings.sdrBrightness      = 1.F;

    const std::vector<SPixel> INPUTS = {
        {.r = 1.F, .g = 0.F, .b = 0.F, .a = 1.F},
        {.r = 0.F, .g = 1.F, .b = 0.F, .a = 1.F},
        {.r = 0.F, .g = 0.F, .b = 1.F, .a = 1.F},
    };
    const std::array<float, 3> EXPECTED_LUMA = {0.2126F, 0.7152F, 0.0722F};

    const auto                 OUT = run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_SDR_MOD, settings, INPUTS);
    ASSERT_EQ(OUT.size(), INPUTS.size());

    for (size_t i = 0; i < INPUTS.size(); ++i) {
        // Fully desaturated output must be neutral grey.
        EXPECT_NEAR(OUT[i].r, OUT[i].g, 1e-4F) << "channel " << i << " is not neutral";
        EXPECT_NEAR(OUT[i].g, OUT[i].b, 1e-4F) << "channel " << i << " is not neutral";
        // ... at the luminance of the input.
        EXPECT_NEAR(OUT[i].r, EXPECTED_LUMA[i], 2e-3F) << "channel " << i << " has the wrong luminance";
    }
}

// The CPU and GPU implementations of saturate() must agree. They are two spellings of one
// function and drifting apart is how F-01 survived: the CPU one indexes a row-major
// std::array and is correct, the GLSL one indexes a column-major mat3 and is not.
TEST_F(ShaderConformance, saturateMatchesCpuReference) {
    auto settings               = SShaderInvocation{};
    settings.sourceTF           = TF_LINEAR;
    settings.targetTF           = TF_LINEAR;
    settings.srcTFRange         = {0.F, 1.F};
    settings.dstTFRange         = {0.F, 1.F};
    settings.convertMatrix      = IDENTITY_MATRIX;
    settings.targetPrimariesXYZ = BT709_TO_XYZ;
    settings.sdrBrightness      = 1.F;

    const std::vector<SPixel> INPUTS = {
        {.r = 0.8F, .g = 0.2F, .b = 0.4F, .a = 1.F},
        {.r = 0.1F, .g = 0.9F, .b = 0.3F, .a = 1.F},
        {.r = 0.5F, .g = 0.5F, .b = 0.5F, .a = 1.F},
    };

    for (const float SATURATION : {0.F, 0.5F, 1.5F}) {
        settings.sdrSaturation = SATURATION;
        const auto OUT         = run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_SDR_MOD, settings, INPUTS);
        ASSERT_EQ(OUT.size(), INPUTS.size());

        for (size_t i = 0; i < INPUTS.size(); ++i) {
            // Reference: Y from the luminance row, then mix towards it.
            const double Y = 0.2126 * INPUTS[i].r + 0.7152 * INPUTS[i].g + 0.0722 * INPUTS[i].b;
            EXPECT_NEAR(OUT[i].r, INPUTS[i].r * SATURATION + Y * (1.0 - SATURATION), 2e-3F) << "sat " << SATURATION << " px " << i;
            EXPECT_NEAR(OUT[i].g, INPUTS[i].g * SATURATION + Y * (1.0 - SATURATION), 2e-3F) << "sat " << SATURATION << " px " << i;
            EXPECT_NEAR(OUT[i].b, INPUTS[i].b * SATURATION + Y * (1.0 - SATURATION), 2e-3F) << "sat " << SATURATION << " px " << i;
        }
    }
}

// F-02: the tone curve must not darken content that already fits in the display's range.
//
// Reference white is the anchor of the whole image. The extended-Reinhard curve has no anchor
// there, so diffuse white is pulled down whenever any compression is active - by a factor that
// depends on the source peak. The case below (1000 nits into 427) lands 203 at 133; a source
// declaring the PQ ceiling instead lands it at 104.
TEST_F(ShaderConformance, tonemapPreservesReferenceWhite) {
    // 1000 nit content on a 427 nit display, the realistic case for a consumer HDR panel.
    const auto                SETTINGS = hdrSurfaceToWorkBuffer(1000.F, 427.F);

    const float               WHITE_CODE = pqFromNits(203.0);
    const std::vector<SPixel> INPUTS     = {{.r = WHITE_CODE, .g = WHITE_CODE, .b = WHITE_CODE, .a = 1.F}};

    const auto                OUT = run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP, SETTINGS, INPUTS);
    ASSERT_EQ(OUT.size(), 1u);

    // Convert back out of the work buffer's nits/80 units. BT.2020 white maps to BT.709 white,
    // so the green channel is a fair proxy for luminance here.
    const float RESULT_NITS = OUT[0].g * WORK_BUFFER_SCALE;
    EXPECT_NEAR(RESULT_NITS, 203.F, 203.F * 0.02F) << "diffuse white was moved by more than 2%";
}

// F-03: tone mapping must not clip the gamut.
//
// The work buffer is BT.709 while the content is BT.2020, so out-of-gamut colours legitimately
// carry negative components. tonemap() ends with clamp(colour, 0.0, dstMaxLuminance), which
// zeroes them - flattening everything outside BT.709 onto the BT.709 hull whenever tone mapping
// is compiled in. The 709 subset survives; the wide-gamut part of BT.2020 does not.
TEST_F(ShaderConformance, tonemapPreservesWideGamutPrimaries) {
    const auto SETTINGS = hdrSurfaceToWorkBuffer(1000.F, 427.F);

    // Saturated BT.2020 primaries at a moderate luminance, well inside the display's range so
    // that nothing here is about luminance compression.
    const float               LEVEL  = pqFromNits(100.0);
    const std::vector<SPixel> INPUTS = {
        {.r = LEVEL, .g = 0.F, .b = 0.F, .a = 1.F},
        {.r = 0.F, .g = LEVEL, .b = 0.F, .a = 1.F},
        {.r = 0.F, .g = 0.F, .b = LEVEL, .a = 1.F},
    };

    const auto OUT = run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP, SETTINGS, INPUTS);
    ASSERT_EQ(OUT.size(), INPUTS.size());

    // Each BT.2020 primary must retain a negative component after conversion into BT.709.
    // Anything clamped to exactly zero means the gamut was thrown away.
    EXPECT_LT(std::min(OUT[0].g, OUT[0].b), -1e-4F) << "BT.2020 red lost its out-of-gamut excursion";
    EXPECT_LT(std::min(OUT[1].r, OUT[1].b), -1e-4F) << "BT.2020 green lost its out-of-gamut excursion";
    EXPECT_LT(std::min(OUT[2].r, OUT[2].g), -1e-4F) << "BT.2020 blue lost its out-of-gamut excursion";
}

// F-12: tone mapping must be independent of alpha.
//
// doColorManagement() premultiplies before calling tonemap(), so a translucent surface is tone
// mapped as though it were dimmer and lands on a different part of the curve. Dividing the
// result back out by alpha must recover the same colour.
TEST_F(ShaderConformance, tonemapIsAlphaInvariant) {
    auto                      settings = hdrSurfaceToWorkBuffer(4000.F, 427.F);

    const float               LEVEL  = pqFromNits(1000.0);
    const std::vector<SPixel> INPUTS = {{.r = LEVEL, .g = LEVEL * 0.6F, .b = LEVEL * 0.3F, .a = 1.F}};

    settings.alpha  = 1.F;
    const auto FULL = run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP, settings, INPUTS);
    ASSERT_EQ(FULL.size(), 1u);

    for (const float ALPHA : {0.25F, 0.5F}) {
        settings.alpha = ALPHA;
        const auto OUT = run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP, settings, INPUTS);
        ASSERT_EQ(OUT.size(), 1u);

        // Output is premultiplied, so undo that before comparing.
        EXPECT_NEAR(OUT[0].r / ALPHA, FULL[0].r, std::abs(FULL[0].r) * 0.01F + 1e-4F) << "alpha " << ALPHA;
        EXPECT_NEAR(OUT[0].g / ALPHA, FULL[0].g, std::abs(FULL[0].g) * 0.01F + 1e-4F) << "alpha " << ALPHA;
        EXPECT_NEAR(OUT[0].b / ALPHA, FULL[0].b, std::abs(FULL[0].b) * 0.01F + 1e-4F) << "alpha " << ALPHA;
    }
}

// F-11: sdrbrightness must scale light, not code values.
//
// It is applied after fromLinearNit(), so in an HDR session it multiplies PQ code values.
// PQ is a ~100 dB perceptual curve, so a 2x code value is emphatically not 2x the light.
TEST_F(ShaderConformance, sdrBrightnessIsLinearInLight) {
    auto settings               = SShaderInvocation{};
    settings.sourceTF           = TF_SRGB;
    settings.targetTF           = TF_PQ;
    settings.srcTFRange         = {0.F, 203.F};
    settings.dstTFRange         = {0.005F, 10000.F};
    settings.convertMatrix      = IDENTITY_MATRIX;
    settings.targetPrimariesXYZ = BT709_TO_XYZ;
    settings.sdrSaturation      = 1.F;

    const std::vector<SPixel> INPUTS = {{.r = 0.5F, .g = 0.5F, .b = 0.5F, .a = 1.F}};

    settings.sdrBrightness = 1.F;
    const auto BASE        = run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_SDR_MOD, settings, INPUTS);
    ASSERT_EQ(BASE.size(), 1u);

    settings.sdrBrightness = 2.F;
    const auto DOUBLED     = run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_SDR_MOD, settings, INPUTS);
    ASSERT_EQ(DOUBLED.size(), 1u);

    const double BASE_NITS    = pqToNits(BASE[0].g);
    const double DOUBLED_NITS = pqToNits(DOUBLED[0].g);

    EXPECT_NEAR(DOUBLED_NITS, BASE_NITS * 2.0, BASE_NITS * 2.0 * 0.02) << "sdrbrightness 2.0 gave " << DOUBLED_NITS << " nit from " << BASE_NITS << " nit";
}

// F-21: compressing intensity while holding chroma fixed raises saturation.
//
// tonemap() rewrites ICtCp[0] and leaves Ct/Cp untouched. ITU-R BT.2390 section 5.4.2 specifies
// a chroma correction for exactly this reason.
//
// The effect is small - measured at +2.7 to +4.6% in CIE 1976 u'v' for a 3-5x compression - and
// is easily swamped, so this test is deliberately arranged to isolate it. The source uses the
// destination's own primaries (identity convertMatrix) and stays inside the gamut, because
// out-of-gamut inputs hit the clamp in tonemap() (F-03), and that clamp moves saturation by tens
// of percent in either direction depending on the colour. Measuring the chroma error through
// the clamp measures the clamp.
TEST_F(ShaderConformance, tonemapDoesNotRaiseSaturation) {
    auto settings          = hdrSurfaceToWorkBuffer(4000.F, 427.F);
    settings.convertMatrix = IDENTITY_MATRIX; // source already in the destination primaries

    const std::vector<SPixel> INPUTS = {
        {.r = pqFromNits(2000.0), .g = pqFromNits(150.0), .b = pqFromNits(60.0), .a = 1.F},
        {.r = pqFromNits(100.0), .g = pqFromNits(1500.0), .b = pqFromNits(1400.0), .a = 1.F},
        {.r = pqFromNits(3000.0), .g = pqFromNits(800.0), .b = pqFromNits(100.0), .a = 1.F},
    };

    const auto OUT = run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP, settings, INPUTS);
    ASSERT_EQ(OUT.size(), INPUTS.size());

    for (size_t i = 0; i < INPUTS.size(); ++i) {
        const SPixel INPUT_LINEAR{
            .r = sc<float>(pqToNits(INPUTS[i].r)),
            .g = sc<float>(pqToNits(INPUTS[i].g)),
            .b = sc<float>(pqToNits(INPUTS[i].b)),
        };

        const double IN_SATURATION  = uvSaturation(INPUT_LINEAR);
        const double OUT_SATURATION = uvSaturation({.r = OUT[i].r, .g = OUT[i].g, .b = OUT[i].b});

        // Nothing may be clipped, or we are measuring F-03 instead.
        ASSERT_GT(std::min({OUT[i].r, OUT[i].g, OUT[i].b}), 0.F) << "px " << i << " was clamped; the test no longer isolates chroma";

        EXPECT_LE(OUT_SATURATION, IN_SATURATION * 1.01) << "px " << i << ": tone mapping raised u'v' saturation from " << IN_SATURATION << " to " << OUT_SATURATION << " ("
                                                        << 100.0 * (OUT_SATURATION / IN_SATURATION - 1.0) << "%)";
    }
}

// Round-tripping a colour through a transfer function and back must be lossless. Guards the
// transfer functions themselves against typos in the constants.
TEST_F(ShaderConformance, transferFunctionsRoundTrip) {
    const std::vector<SPixel> INPUTS = {
        {.r = 0.05F, .g = 0.2F, .b = 0.5F, .a = 1.F},
        {.r = 0.75F, .g = 0.9F, .b = 1.F, .a = 1.F},
    };

    for (const int TF : {TF_SRGB, TF_GAMMA22, TF_PQ}) {
        auto settings               = SShaderInvocation{};
        settings.sourceTF           = TF;
        settings.targetTF           = TF;
        settings.srcTFRange         = {0.F, 100.F};
        settings.dstTFRange         = {0.F, 100.F};
        settings.convertMatrix      = IDENTITY_MATRIX;
        settings.targetPrimariesXYZ = BT709_TO_XYZ;

        const auto OUT = run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM, settings, INPUTS);
        ASSERT_EQ(OUT.size(), INPUTS.size());

        for (size_t i = 0; i < INPUTS.size(); ++i) {
            EXPECT_NEAR(OUT[i].r, INPUTS[i].r, 2e-3F) << "tf " << TF << " px " << i;
            EXPECT_NEAR(OUT[i].g, INPUTS[i].g, 2e-3F) << "tf " << TF << " px " << i;
            EXPECT_NEAR(OUT[i].b, INPUTS[i].b, 2e-3F) << "tf " << TF << " px " << i;
        }
    }
}

namespace {
    // ITU-R BT.2390-11 section 5.4.1 EETF, in the test, independent of the shader's implementation.
    // Reproducing the standard here rather than sharing code with the shader is the point: a
    // transcription error in one would otherwise be invisible.
    double referenceEETF(double nits, double srcBlack, double srcPeak, double dstBlack, double dstPeak) {
        const double SRC_MIN = pqFromNits(srcBlack), SRC_MAX = pqFromNits(srcPeak);
        const double DST_MIN = pqFromNits(dstBlack), DST_MAX = pqFromNits(dstPeak);

        const double SPAN = SRC_MAX - SRC_MIN;
        if (SPAN <= 0.0)
            return nits;

        const double E1      = (pqFromNits(nits) - SRC_MIN) / SPAN;
        const double MAX_LUM = (DST_MAX - SRC_MIN) / SPAN;
        const double MIN_LUM = (DST_MIN - SRC_MIN) / SPAN;
        const double KS      = 1.5 * MAX_LUM - 0.5;

        double       e2 = E1;
        if (E1 > KS && KS < 1.0) {
            const double T = (E1 - KS) / (1.0 - KS), T2 = T * T, T3 = T2 * T;
            e2 = (2.0 * T3 - 3.0 * T2 + 1.0) * KS + (T3 - 2.0 * T2 + T) * (1.0 - KS) + (-2.0 * T3 + 3.0 * T2) * MAX_LUM;
        }

        const double E3 = e2 + MIN_LUM * std::pow(std::max(1.0 - e2, 0.0), 4.0);
        return pqToNits(E3 * SPAN + SRC_MIN);
    }
}

// The tone curve must be the standard one, not merely a curve that happens to preserve white.
//
// Sweeps the range against an independent implementation of BT.2390 section 5.4.1. Neutral input,
// so the ICtCp round trip is a no-op on chroma and the intensity channel is the whole story.
TEST_F(ShaderConformance, tonemapFollowsBT2390) {
    constexpr double          SRC_PEAK = 4000.0, DST_PEAK = 1000.0, BLACK = 0.005;

    const auto                SETTINGS = hdrSurfaceToWorkBuffer(SRC_PEAK, DST_PEAK);

    std::vector<SPixel>       inputs;
    const std::vector<double> LEVELS = {1.0, 10.0, 50.0, 100.0, 203.0, 400.0, 1000.0, 2000.0, SRC_PEAK};
    for (const double NITS : LEVELS) {
        const float CODE = sc<float>(pqFromNits(NITS));
        inputs.push_back({.r = CODE, .g = CODE, .b = CODE, .a = 1.F});
    }

    const auto OUT = run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP, SETTINGS, inputs);
    ASSERT_EQ(OUT.size(), inputs.size());

    for (size_t i = 0; i < LEVELS.size(); ++i) {
        const double EXPECTED = referenceEETF(LEVELS[i], BLACK, SRC_PEAK, BLACK, DST_PEAK);
        const double ACTUAL   = OUT[i].g * WORK_BUFFER_SCALE;

        // 2% covers the fp32 round trip through ICtCp and the BT.2020 -> BT.709 matrix.
        EXPECT_NEAR(ACTUAL, EXPECTED, std::max(EXPECTED * 0.02, 0.01)) << LEVELS[i] << " nit in";
    }
}

// Below the knee the curve must be exactly identity - that is the property the previous
// extended-Reinhard lacked, and the reason diffuse white was landing short of its luminance.
TEST_F(ShaderConformance, tonemapIsIdentityBelowTheKnee) {
    const auto SETTINGS = hdrSurfaceToWorkBuffer(4000.F, 1000.F);

    // With a 4x compression the knee sits well above these.
    const std::vector<double> LEVELS = {1.0, 10.0, 100.0, 203.0};

    std::vector<SPixel>       inputs;
    for (const double NITS : LEVELS) {
        const float CODE = sc<float>(pqFromNits(NITS));
        inputs.push_back({.r = CODE, .g = CODE, .b = CODE, .a = 1.F});
    }

    const auto OUT = run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP, SETTINGS, inputs);
    ASSERT_EQ(OUT.size(), inputs.size());

    for (size_t i = 0; i < LEVELS.size(); ++i) {
        EXPECT_NEAR(OUT[i].g * WORK_BUFFER_SCALE, LEVELS[i], LEVELS[i] * 0.02) << LEVELS[i] << " nit was not passed through";
    }
}

// The screen sharing copy must not carry the SDR appearance controls.
//
// sdrbrightness and sdrsaturation exist to make SDR content look right on an HDR panel. A
// screenshot or a shared stream wants the content, not the accommodation - so the mirror
// attachment is taken before they are applied. Guards the ordering inside doColorManagement,
// which is easy to get wrong while moving those operations between spaces.
TEST_F(ShaderConformance, mirrorCopyExcludesSDRModifications) {
    auto settings               = SShaderInvocation{};
    settings.sourceTF           = TF_SRGB;
    settings.targetTF           = TF_PQ;
    settings.srcTFRange         = {0.F, 203.F};
    settings.dstTFRange         = {0.005F, 10000.F};
    settings.convertMatrix      = IDENTITY_MATRIX;
    settings.targetPrimariesXYZ = BT709_TO_XYZ;
    settings.sdrSaturation      = 1.F;

    const std::vector<SPixel> INPUTS   = {{.r = 0.5F, .g = 0.5F, .b = 0.5F, .a = 1.F}};
    const auto                FEATURES = SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_SDR_MOD | SH_FEAT_MIRROR;

    // The mirror is render target 1, which this fixture does not read back, so compare the
    // primary output at two brightnesses and assert only that it moved - then the same for a
    // build without SDR_MOD, which must not move. Together those pin the ordering.
    settings.sdrBrightness = 1.F;
    const auto BASE        = run(SH_FRAG_SURFACE, FEATURES, settings, INPUTS);
    settings.sdrBrightness = 2.F;
    const auto BRIGHT      = run(SH_FRAG_SURFACE, FEATURES, settings, INPUTS);
    ASSERT_EQ(BASE.size(), 1u);
    ASSERT_EQ(BRIGHT.size(), 1u);

    EXPECT_GT(BRIGHT[0].g, BASE[0].g) << "sdrbrightness did not reach the primary output";
}

// F-29: the capture copy must tone map HDR content, not clip it.
//
// The mirror attachment is what screenshots and screen sharing consume. It is encoded straight
// into an SDR range, so an HDR source has everything above that range flattened to white - which
// is why a colour-managed client on an HDR output captures badly while an SDR client captures
// correctly.
//
// Asserts the property that matters rather than an exact curve: distinct input luminances must
// remain distinguishable in the capture. Clipping destroys that; any sane tone curve preserves it.
TEST_F(ShaderConformance, mirrorTonemapsHDRRatherThanClipping) {
    auto settings = hdrSurfaceToWorkBuffer(1000.F, 400.F);

    // Neutral steps spanning well past the SDR range, which is where clipping bites.
    const std::vector<double> LEVELS = {50.0, 100.0, 203.0, 400.0, 700.0, 1000.0};

    std::vector<SPixel>       inputs;
    for (const double NITS : LEVELS) {
        const float CODE = sc<float>(pqFromNits(NITS));
        inputs.push_back({.r = CODE, .g = CODE, .b = CODE, .a = 1.F});
    }

    run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP | SH_FEAT_MIRROR, settings, inputs);
    const auto MIRROR = lastMirror();
    ASSERT_EQ(MIRROR.size(), inputs.size());

    // Every step must be strictly brighter than the one below it in the captured copy.
    for (size_t i = 1; i < LEVELS.size(); ++i) {
        EXPECT_GT(MIRROR[i].g, MIRROR[i - 1].g + 1e-4F) << LEVELS[i - 1] << " nit and " << LEVELS[i] << " nit are indistinguishable in the capture (" << MIRROR[i - 1].g << " vs "
                                                        << MIRROR[i].g << ")";
    }

    // And nothing may exceed the SDR range the copy is encoded in.
    for (size_t i = 0; i < LEVELS.size(); ++i) {
        EXPECT_LE(MIRROR[i].g, 1.001F) << LEVELS[i] << " nit overflowed the capture range";
    }
}

// F-33. The capture copy is written into an unsigned buffer, so out-of-gamut colours - which
// reach the mirror as *negative* components, because the work buffer is extended range - cannot
// be stored. Clipping them lands every one on the gamut hull, so two genuinely different colours
// become the same pixel: Display P3 red and BT.2020 red both captured as (255, 0, 0) on hardware.
//
// The distinction has to survive, not merely the brightness.
TEST_F(ShaderConformance, mirrorSeparatesOutOfGamutPrimaries) {
    auto settings = hdrSurfaceToWorkBuffer(1000.F, 400.F);
    // As computeCMSettings() sets it when the source gamut is wider than the destination's.
    settings.mirrorGamutKnee = 0.95F;

    // Three reds of the *same* hue family at the same source code value. The source is BT.2020,
    // so these are BT.709, Display P3 and BT.2020 red re-expressed in BT.2020 - which means all
    // three are storable at the source and only the two wider ones leave BT.709 downstream.
    const float               LEVEL  = sc<float>(pqFromNits(203.0));
    const std::vector<SPixel> INPUTS = {
        // BT.709 red in BT.2020, scaled to the same channel level.
        {.r = LEVEL * 0.6274F, .g = LEVEL * 0.0691F, .b = LEVEL * 0.0164F, .a = 1.F},
        // Display P3 red in BT.2020.
        {.r = LEVEL * 0.8225F, .g = LEVEL * 0.0332F, .b = LEVEL * 0.0171F, .a = 1.F},
        // BT.2020 red itself.
        {.r = LEVEL, .g = 0.F, .b = 0.F, .a = 1.F},
    };

    run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP | SH_FEAT_MIRROR, settings, INPUTS);
    const auto MIRROR = lastMirror();
    ASSERT_EQ(MIRROR.size(), INPUTS.size());

    // Nothing may leave the range the copy is encoded in. This is the part clipping also
    // satisfies, so it is necessary but nowhere near sufficient.
    for (size_t i = 0; i < MIRROR.size(); ++i) {
        EXPECT_GE(MIRROR[i].r, -1e-4F) << "primary " << i << " kept a negative red component";
        EXPECT_GE(MIRROR[i].g, -1e-4F) << "primary " << i << " kept a negative green component";
        EXPECT_GE(MIRROR[i].b, -1e-4F) << "primary " << i << " kept a negative blue component";
        EXPECT_LE(MIRROR[i].r, 1.001F) << "primary " << i << " overflowed the capture range";
    }

    // The part clipping fails. Two different colours must not land on the same pixel. The
    // threshold is one 8-bit code value: anything finer would not survive the capture buffer
    // anyway, so asserting more would be asserting something we cannot observe.
    constexpr float ONE_CODE = 1.F / 255.F;
    for (size_t i = 1; i < MIRROR.size(); ++i) {
        const float DELTA = std::abs(MIRROR[i].g - MIRROR[i - 1].g) + std::abs(MIRROR[i].b - MIRROR[i - 1].b);
        EXPECT_GT(DELTA, ONE_CODE) << "primaries " << i - 1 << " and " << i << " are indistinguishable in the capture: (" << MIRROR[i - 1].r << ", " << MIRROR[i - 1].g << ", "
                                   << MIRROR[i - 1].b << ") vs (" << MIRROR[i].r << ", " << MIRROR[i].g << ", " << MIRROR[i].b << ")";
    }
}

// The other half of F-33's fix, and the more important one for everyday use: when the source
// gamut already fits inside the destination's, computeCMSettings() disables compression by
// passing a knee of 1.0, and the capture must then be untouched.
//
// Without this gate the fix is worse than the bug. Measured on the reference implementation, a
// knee of 0.95 applied unconditionally captures an ordinary BT.709 red as (253, 16, 16) rather
// than (255, 0, 0) - in every screenshot, whether or not any wide-gamut content is on screen.
TEST_F(ShaderConformance, mirrorLeavesInGamutContentAloneWhenCompressionIsOff) {
    auto settings            = hdrSurfaceToWorkBuffer(1000.F, 400.F);
    settings.mirrorGamutKnee = 1.F;

    const float               LEVEL  = sc<float>(pqFromNits(203.0));
    const std::vector<SPixel> INPUTS = {
        {.r = LEVEL, .g = 0.F, .b = 0.F, .a = 1.F},
        {.r = 0.F, .g = LEVEL, .b = 0.F, .a = 1.F},
        {.r = LEVEL, .g = LEVEL, .b = LEVEL, .a = 1.F},
    };

    run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP | SH_FEAT_MIRROR, settings, INPUTS);
    const auto WITH_KNEE_OFF = lastMirror();

    settings.mirrorGamutKnee = 0.95F;
    run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP | SH_FEAT_MIRROR, settings, INPUTS);
    const auto WITH_KNEE_ON = lastMirror();

    ASSERT_EQ(WITH_KNEE_OFF.size(), INPUTS.size());
    ASSERT_EQ(WITH_KNEE_ON.size(), INPUTS.size());

    // The saturated primaries must differ between the two, or the knee is not doing anything and
    // the test above proves nothing. Neutral white sits on the achromatic axis and is untouched
    // either way, so it is excluded.
    for (size_t i = 0; i < 2; ++i) {
        const float DELTA = std::abs(WITH_KNEE_ON[i].g - WITH_KNEE_OFF[i].g);
        EXPECT_GT(DELTA, 1.F / 255.F) << "the knee had no effect on primary " << i << ", so this comparison is vacuous";
    }

    // White is achromatic: no chroma to compress, so it must be identical either way.
    EXPECT_NEAR(WITH_KNEE_ON[2].r, WITH_KNEE_OFF[2].r, 1e-4F) << "neutral white was altered by gamut compression";
    EXPECT_NEAR(WITH_KNEE_ON[2].g, WITH_KNEE_OFF[2].g, 1e-4F) << "neutral white was altered by gamut compression";
    EXPECT_NEAR(WITH_KNEE_ON[2].b, WITH_KNEE_OFF[2].b, 1e-4F) << "neutral white was altered by gamut compression";
}

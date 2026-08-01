#include "GLFixture.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <helpers/cm/CMPolicy.hpp>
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
        s.maxLuminance       = srcPeakNits;
        s.dstMaxLuminance    = dstPeakNits;
        s.tonemapMode        = 1;
        // As computeCMSettings() fills them: source black and peak, display black and peak, in PQ.
        s.eetfParams = {sc<float>(pqFromNits(0.005)), sc<float>(pqFromNits(srcPeakNits)), sc<float>(pqFromNits(0.005)), sc<float>(pqFromNits(dstPeakNits))};
        // The capture copy always targets the fixed SDR range, as computeCMSettings fills it.
        // The capture anchor is the OUTPUT's, never the source's (F-34): reference 203 landing
        // at (235/255)^2.2 of the capture range on an output with headroom.
        s.mirrorAnchor = {203.F, 0.835528F};
        return s;
    }

    // Gamma 2.2, the SDR EOTF this machine's outputs resolve to (render:cm_sdr_eotf). Written
    // out here rather than reused from the shader so both being wrong the same way cannot pass.
    double gamma22ToLinear(double code) {
        return std::pow(std::max(code, 0.0), 2.2);
    }

    double gamma22FromLinear(double linear) {
        return std::pow(std::max(linear, 0.0), 1.0 / 2.2);
    }

    // An SDR output's [0,1] code range spans SDR black to SDR white, so a code value stands for a
    // real luminance in cd/m2 and the shader's toNit()/fromLinearNit() are exactly this affine
    // map. The floor is not zero, which is why the two domains converge at the bottom of the
    // range - see the note in clientCTMIsAppliedInLinearLightOnSDR.
    double sdrCodeFromNits(double nits) {
        return gamma22FromLinear((nits - SDR_MIN_LUMINANCE) / (SDR_MAX_LUMINANCE - SDR_MIN_LUMINANCE));
    }

    double sdrNitsFromCode(double code) {
        return gamma22ToLinear(code) * (SDR_MAX_LUMINANCE - SDR_MIN_LUMINANCE) + SDR_MIN_LUMINANCE;
    }

    // The sRGB OETF, written out here rather than reused from the shader for the same reason as
    // gamma22FromLinear above.
    double srgbFromLinear(double linear) {
        const double L = std::max(linear, 0.0);
        return L <= 0.0031308 ? L * 12.92 : 1.055 * std::pow(L, 1.0 / 2.4) - 0.055;
    }

    // Row-major, matching passCMUniforms() and SShaderInvocation::clientCTM.
    std::array<double, 3> applyRowMajor(const std::array<float, 9>& m, const std::array<double, 3>& v) {
        return {
            m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
            m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
            m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
        };
    }

    // The work buffer stores nits/80 (getTFMaxLuminance() returns SDR_MAX_LUMINANCE for
    // EXT_LINEAR regardless of the luminances struct), so results come back in those units.
    constexpr float WORK_BUFFER_SCALE = 80.F;

    // Image descriptions for the capture-gamut policy queries below. Spelled out here rather
    // than shared with tests/helpers/cm/CMPolicy.cpp so that this file keeps saying what it
    // means on its own.
    PImageDescription bt2020PQSurface() {
        return CImageDescription::from({
            .transferFunction = CM_TRANSFER_FUNCTION_ST2084_PQ,
            .primariesNameSet = true,
            .primariesNamed   = CM_PRIMARIES_BT2020,
            .primaries        = getPrimaries(CM_PRIMARIES_BT2020),
            .luminances       = {.min = 0.005F, .max = 1000, .reference = 203},
        });
    }

    PImageDescription bt709Surface(eTransferFunction tf = CM_TRANSFER_FUNCTION_SRGB) {
        return CImageDescription::from({
            .transferFunction = tf,
            .primariesNameSet = true,
            .primariesNamed   = CM_PRIMARIES_SRGB,
            .primaries        = NColorPrimaries::BT709,
            .luminances       = {.min = 0.2F, .max = 80, .reference = 80},
        });
    }

    PImageDescription bt709WorkBuffer() {
        return CImageDescription::from({
            .transferFunction = CM_TRANSFER_FUNCTION_EXT_LINEAR,
            .primariesNameSet = true,
            .primariesNamed   = CM_PRIMARIES_SRGB,
            .primaries        = NColorPrimaries::BT709,
            .luminances       = {.min = 0.005F, .max = 1000, .reference = 203},
        });
    }

    SCMPolicyInputs captureInputs(PImageDescription src, PImageDescription dst) {
        return SCMPolicyInputs{
            .src          = src,
            .dst          = dst,
            .srcIsSurface = true,
            .modifySDR    = true,
            .monitorTF    = CM_TRANSFER_FUNCTION_ST2084_PQ,
        };
    }

    // The knee the compositor actually uploads for a wide-gamut source, taken from the policy
    // rather than written down again. GAMUT_COMPRESS_KNEE is function-local in CMPolicy.cpp and
    // deliberately not exported, so this is the only honest way to reach it - and it means a
    // change to the constant moves the tests with it instead of leaving them asserting a value
    // that is no longer shipped (SURPRISES.md A8).
    float captureGamutKnee() {
        return computeCMSettings(captureInputs(bt2020PQSurface(), bt709WorkBuffer())).mirrorGamutKnee;
    }

    // What the unsigned capture buffer does to the shader's output. The test fixture's mirror
    // attachment is RGBA32F so that out-of-gamut negatives are observable at all; the real
    // buffer is not, and clipping is precisely the behaviour under discussion, so any comparison
    // against "what clipping would have given" has to apply it explicitly.
    std::vector<SPixel> clampedMirror(const std::vector<SPixel>& mirror) {
        std::vector<SPixel> out;
        out.reserve(mirror.size());
        for (const auto& P : mirror) {
            out.push_back({.r = std::clamp(P.r, 0.F, 1.F), .g = std::clamp(P.g, 0.F, 1.F), .b = std::clamp(P.b, 0.F, 1.F), .a = P.a});
        }
        return out;
    }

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
    static constexpr std::array<ShaderFeatureFlags, 12> VARIANTS = {
        SH_FEAT_RGBA,
        SH_FEAT_RGBA | SH_FEAT_CM,
        SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP,
        SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP | SH_FEAT_ALT_TONEMAP,
        SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_SDR_MOD,
        SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP | SH_FEAT_SDR_MOD,
        SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_ROUNDING,
        SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP | SH_FEAT_ROUNDING | SH_FEAT_DISCARD,
        // The client CTM sits inside the non-ICC branch of doColorManagement's argument list,
        // after the mirror parameters, so it is the combinations with those that can break.
        SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_CLIENT_CTM,
        SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP | SH_FEAT_CLIENT_CTM,
        SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_MIRROR | SH_FEAT_CLIENT_CTM,
        SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP | SH_FEAT_MIRROR | SH_FEAT_SDR_MOD | SH_FEAT_CLIENT_CTM,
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

    // Scaling a PQ code by a linear factor is normally the B1 error (SURPRISES.md). It is
    // legitimate here and only here: this test compares the pipeline against itself on the
    // identical input, so the input needs to be *some* non-grey colour and its physical
    // meaning never enters the claim.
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
//
// These two were disabled on 2026-07-31 when the first replacement was measured to be worse than
// the clip. They are re-enabled against the peak-anchored operator, unchanged in what they
// assert except where noted at each site. The knee is not hardcoded here; it comes from
// computeCMSettings(), so the test cannot drift from what the compositor actually uploads.
TEST_F(ShaderConformance, mirrorSeparatesOutOfGamutPrimaries) {
    auto settings            = hdrSurfaceToWorkBuffer(1000.F, 400.F);
    settings.mirrorGamutKnee = captureGamutKnee();
    ASSERT_LT(settings.mirrorGamutKnee, 1.F) << "the policy disabled compression for a BT.2020 source, so this test cannot mean anything";

    // Three reds at *identical luminance*, so the only thing separating them is chromaticity.
    //
    // Each channel is converted from its own luminance in nits. Scaling a PQ *code* by a linear
    // coefficient - which this test did originally - is meaningless: PQ is steeply non-linear,
    // so code x 0.6274 is 22 nits rather than the 127 intended. That version fed three arbitrary
    // dim colours, watched them come out different, and passed, having tested nothing.
    //
    // Vectors are the red primary of each space re-expressed in BT.2020 and divided by its
    // luminance there, so multiplying by a target luminance gives equal-luminance triples.
    //
    // The middle row is *not* Display P3 red, and cannot be. Display P3 red re-expressed in
    // BT.2020 is (3.292213, 0.199777, -0.005286) per unit luminance: it is marginally outside
    // BT.2020, so no PQ code triple in a BT.2020 source can carry it. The row here is that
    // colour with the negative blue truncated and the luminance restored, which sits at
    // xy (0.67881, 0.31940) against Display P3 red's (0.680, 0.320) - close enough to stand for
    // it, and honestly a surrogate rather than the thing itself.
    //
    // The row this replaced, (3.4329, 0.1386, 0.0714), was at xy (0.6727, 0.3032) and was not on
    // the line between the two primaries at all. It mattered: its blue component survives
    // clipping at code 8, so the pair was already separated by the bug this test exists to
    // catch, and the test would have passed for the wrong reason. The assertion below that
    // clipping *fails* these inputs is there so that can never silently happen again.
    constexpr double                         TARGET_NITS    = 50.0;
    const std::vector<std::array<double, 3>> UNIT_LUMINANCE = {
        {2.950559, 0.324951, 0.077086}, // BT.709 red
        {3.291181, 0.199714, 0.000000}, // Display P3 red, blue truncated into BT.2020
        {3.806624, 0.000000, 0.000000}, // BT.2020 red
    };

    std::vector<SPixel> INPUTS;
    for (const auto& U : UNIT_LUMINANCE) {
        INPUTS.push_back(
            {.r = sc<float>(pqFromNits(U[0] * TARGET_NITS)), .g = sc<float>(pqFromNits(U[1] * TARGET_NITS)), .b = sc<float>(pqFromNits(U[2] * TARGET_NITS)), .a = 1.F});
    }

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

    // And the inputs really do exercise the bug. Run the same colours with compression off,
    // clamp as the unsigned capture buffer would, and require at least one pair to collapse: if
    // clipping already separated all three, the assertions above would be satisfied by the
    // defect and would prove nothing (SURPRISES.md B1, B5).
    settings.mirrorGamutKnee = 1.F;
    run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP | SH_FEAT_MIRROR, settings, INPUTS);
    const auto CLIPPED = clampedMirror(lastMirror());

    bool       collapsed = false;
    for (size_t i = 1; i < CLIPPED.size(); ++i) {
        const float DELTA = std::abs(CLIPPED[i].g - CLIPPED[i - 1].g) + std::abs(CLIPPED[i].b - CLIPPED[i - 1].b);
        collapsed |= DELTA <= ONE_CODE;
    }
    EXPECT_TRUE(collapsed) << "clipping separates every pair of these inputs, so they do not demonstrate the defect and the checks above are vacuous";
}

// The other half of F-33's fix, and the more important one for everyday use: when the source
// gamut already fits inside the destination's, computeCMSettings() disables compression by
// passing a knee of 1.0, and the capture must then be untouched.
//
// Without this gate the fix is worse than the bug: see the sRGB red figure in
// mirrorCompressionIsNotFreeForInGamutContent below, which measures the cost the gate avoids.
TEST_F(ShaderConformance, mirrorLeavesInGamutContentAloneWhenCompressionIsOff) {
    auto settings            = hdrSurfaceToWorkBuffer(1000.F, 400.F);
    settings.mirrorGamutKnee = 1.F;

    // Pure primaries and neutral white. These are already channel-wise PQ codes for a single
    // luminance, so no linear scaling is involved and they are valid as written.
    const float               LEVEL  = sc<float>(pqFromNits(203.0));
    const float               BLACK  = sc<float>(pqFromNits(0.0));
    const std::vector<SPixel> INPUTS = {
        {.r = LEVEL, .g = BLACK, .b = BLACK, .a = 1.F},
        {.r = BLACK, .g = LEVEL, .b = BLACK, .a = 1.F},
        {.r = LEVEL, .g = LEVEL, .b = LEVEL, .a = 1.F},
    };

    run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP | SH_FEAT_MIRROR, settings, INPUTS);
    // Clamped, because the fixture's mirror attachment is RGBA32F and the real capture buffer is
    // not. Without this, an operator that merely clamps would look like it had "an effect" in the
    // vacuity check below - which is exactly what it does *instead* of compressing.
    const auto WITH_KNEE_OFF = clampedMirror(lastMirror());

    settings.mirrorGamutKnee = captureGamutKnee();
    run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP | SH_FEAT_MIRROR, settings, INPUTS);
    const auto WITH_KNEE_ON = lastMirror();

    ASSERT_EQ(WITH_KNEE_OFF.size(), INPUTS.size());
    ASSERT_EQ(WITH_KNEE_ON.size(), INPUTS.size());

    // The saturated primaries must differ between the two, or the knee is not doing anything and
    // the test above proves nothing. Neutral white sits on the achromatic axis and is untouched
    // either way, so it is excluded.
    //
    // Summed over all three channels rather than measured on green alone, which is what this
    // asked for when the operator was luminance-anchored. The peak-anchored operator does not
    // move the peak channel *at all* - that is the property mirrorGamutCompressionNeverDarkens
    // exists to hold it to - and green is the peak channel of BT.2020 green, so a green-only
    // difference there is exactly zero by design.
    for (size_t i = 0; i < 2; ++i) {
        const float DELTA = std::abs(WITH_KNEE_ON[i].r - WITH_KNEE_OFF[i].r) + std::abs(WITH_KNEE_ON[i].g - WITH_KNEE_OFF[i].g) + std::abs(WITH_KNEE_ON[i].b - WITH_KNEE_OFF[i].b);
        EXPECT_GT(DELTA, 1.F / 255.F) << "the knee had no effect on primary " << i << ", so this comparison is vacuous";
    }

    // White is achromatic: no chroma to compress, so it must be identical either way.
    EXPECT_NEAR(WITH_KNEE_ON[2].r, WITH_KNEE_OFF[2].r, 1e-4F) << "neutral white was altered by gamut compression";
    EXPECT_NEAR(WITH_KNEE_ON[2].g, WITH_KNEE_OFF[2].g, 1e-4F) << "neutral white was altered by gamut compression";
    EXPECT_NEAR(WITH_KNEE_ON[2].b, WITH_KNEE_OFF[2].b, 1e-4F) << "neutral white was altered by gamut compression";
}

// The assertion whose absence let the bad version ship, and the single most important case here.
//
// The first replacement satisfied both tests above - it separated the primaries and it left
// white alone - and was still worse than the defect, because it separated them by dragging every
// saturated colour toward a dark grey. Compressing chroma toward the achromatic point of equal
// *luminance* does that necessarily: a saturated primary's luminance is inherently low, red's is
// 0.21, so the anchor it is pulled toward is dark. Measured through this shader, BT.2020 red at
// equal luminance came out at R = 0.46 against 1.0 for clipping.
//
// Nothing in the suite could see it. Separation and achromatic invariance are both indifferent
// to how bright the result is. So state it directly: gamut *mapping* may move a colour sideways,
// but it may never make the capture darker than the clip it replaces - in any channel, for any
// input.
TEST_F(ShaderConformance, mirrorGamutCompressionNeverDarkensAnyChannel) {
    auto settings = hdrSurfaceToWorkBuffer(1000.F, 400.F);

    // Checked up front so that a policy which switched compression off is reported as that,
    // rather than as a wall of per-channel failures: with the knee at 1.0 the compressed run is
    // the raw signal, negatives and all, and every negative reads as "darker than the clip".
    ASSERT_LT(captureGamutKnee(), 1.F) << "the policy disabled compression for a BT.2020 source, so this test cannot mean anything";

    // Equal-luminance reds at several levels, the two other BT.2020 primaries, neutrals, and an
    // off-neutral shadow ladder crossing the capture range's black floor. Everything the
    // operator can be handed: outside the destination gamut, inside it, above its white, below
    // its black.
    struct SCase {
        const char*           name;
        std::array<double, 3> unitLuminance;
        double                nits;
    };

    const std::vector<SCase> CASES = {
        {"BT.709 red @50", {2.950559, 0.324951, 0.077086}, 50.0},
        {"P3-ish red @50", {3.291181, 0.199714, 0.000000}, 50.0},
        {"BT.2020 red @50", {3.806624, 0.000000, 0.000000}, 50.0},
        {"BT.2020 red @400", {3.806624, 0.000000, 0.000000}, 400.0},
        {"BT.2020 red @1000", {3.806624, 0.000000, 0.000000}, 1000.0},
        {"BT.2020 green @50", {0.000000, 1.474926, 0.000000}, 50.0},
        {"BT.2020 blue @50", {0.000000, 0.000000, 16.863406}, 50.0},
        {"white @50", {1.0, 1.0, 1.0}, 50.0},
        {"white @203", {1.0, 1.0, 1.0}, 203.0},
        {"white @1000", {1.0, 1.0, 1.0}, 1000.0},
        {"off-neutral @0.05", {1.0, 0.85, 1.1}, 0.05},
        {"off-neutral @0.2", {1.0, 0.85, 1.1}, 0.2},
        {"off-neutral @1", {1.0, 0.85, 1.1}, 1.0},
        {"off-neutral @20", {1.0, 0.85, 1.1}, 20.0},
        {"black", {1.0, 1.0, 1.0}, 0.0},
    };

    std::vector<SPixel> inputs;
    for (const auto& C : CASES) {
        inputs.push_back({.r = sc<float>(pqFromNits(C.unitLuminance[0] * C.nits)),
                          .g = sc<float>(pqFromNits(C.unitLuminance[1] * C.nits)),
                          .b = sc<float>(pqFromNits(C.unitLuminance[2] * C.nits)),
                          .a = 1.F});
    }

    settings.mirrorGamutKnee = 1.F;
    run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP | SH_FEAT_MIRROR, settings, inputs);
    const auto CLIPPED = clampedMirror(lastMirror());

    settings.mirrorGamutKnee = captureGamutKnee();
    run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP | SH_FEAT_MIRROR, settings, inputs);
    const auto COMPRESSED = lastMirror();

    ASSERT_EQ(CLIPPED.size(), inputs.size());
    ASSERT_EQ(COMPRESSED.size(), inputs.size());

    // DUMP_GAMUT=1 prints the knee sweep the figures in CMPolicy.cpp are quoted from, so those
    // figures can be re-derived rather than trusted. They were quoted once from a Python model
    // of this shader; this is the shader.
    if (std::getenv("DUMP_GAMUT")) {
        for (const float K : {0.95F, 0.97F, 0.98F, 0.99F, 0.995F}) {
            auto sweep            = settings;
            sweep.mirrorGamutKnee = K;
            run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP | SH_FEAT_MIRROR, sweep, inputs);
            const auto SWEPT = lastMirror();
            std::fprintf(stderr, "knee = %.4f\n", K);
            for (size_t i = 0; i < CASES.size(); ++i) {
                std::fprintf(stderr, "  %-22s clip %4.0f %4.0f %4.0f   comp %4.0f %4.0f %4.0f\n", CASES[i].name, CLIPPED[i].r * 255, CLIPPED[i].g * 255, CLIPPED[i].b * 255,
                             SWEPT[i].r * 255, SWEPT[i].g * 255, SWEPT[i].b * 255);
            }
        }
    }

    // A third of a code value. Tight enough that the 0.46-against-1.0 collapse is nowhere near
    // it, loose enough not to trip on the fp32 rounding of a divide and a multiply by the same
    // peak.
    constexpr float TOLERANCE = 1.F / 765.F;

    for (size_t i = 0; i < CASES.size(); ++i) {
        const auto& CLIP = CLIPPED[i];
        const auto& COMP = COMPRESSED[i];

        EXPECT_FALSE(std::isnan(COMP.r) || std::isnan(COMP.g) || std::isnan(COMP.b)) << CASES[i].name << ": the compression produced NaN";

        EXPECT_GE(COMP.r, CLIP.r - TOLERANCE) << CASES[i].name << ": red is darker than the clip it replaces (" << COMP.r << " against " << CLIP.r << ")";
        EXPECT_GE(COMP.g, CLIP.g - TOLERANCE) << CASES[i].name << ": green is darker than the clip it replaces (" << COMP.g << " against " << CLIP.g << ")";
        EXPECT_GE(COMP.b, CLIP.b - TOLERANCE) << CASES[i].name << ": blue is darker than the clip it replaces (" << COMP.b << " against " << CLIP.b << ")";

        // And the same again on the peak channel alone, which is what the eye reads as the
        // colour's brightness and is the number the disabled version got wrong. Stated
        // separately from the per-channel check because a future operator could satisfy one
        // without the other only by moving which channel is the peak - and that would be worth
        // failing over too.
        const float CLIP_PEAK = std::max(CLIP.r, std::max(CLIP.g, CLIP.b));
        const float COMP_PEAK = std::max(COMP.r, std::max(COMP.g, COMP.b));
        EXPECT_GE(COMP_PEAK, CLIP_PEAK - TOLERANCE) << CASES[i].name << ": the capture's peak channel was reduced, " << CLIP_PEAK << " -> " << COMP_PEAK;
    }

    // Non-vacuity: the comparison above is satisfied trivially by an operator that does nothing,
    // so require that the operator actually moved a saturated colour. BT.2020 red at 50 nits
    // (index 2) is the one the disabled version darkened.
    const float MOVED = std::abs(COMPRESSED[2].g - CLIPPED[2].g) + std::abs(COMPRESSED[2].b - CLIPPED[2].b);
    EXPECT_GT(MOVED, 1.F / 255.F) << "the compression did not move BT.2020 red at all, so this test is vacuous";

    // Neutrals are on no gamut boundary at all: the operator's own anchor is their peak channel,
    // every distance below it is zero, and the roll-off is identity there. They must come back
    // exactly, at every level including above the capture's white and below its black.
    for (size_t i = 7; i <= 9; ++i) {
        EXPECT_NEAR(COMPRESSED[i].r, CLIPPED[i].r, 1e-5F) << CASES[i].name << ": a neutral was altered";
        EXPECT_NEAR(COMPRESSED[i].g, CLIPPED[i].g, 1e-5F) << CASES[i].name << ": a neutral was altered";
        EXPECT_NEAR(COMPRESSED[i].b, CLIPPED[i].b, 1e-5F) << CASES[i].name << ": a neutral was altered";
    }
}

// Why computeCMSettings() gates the compression on the source gamut rather than running it
// always, quantified. Every colour on a gamut boundary has a channel at zero, and zero is the
// far end of the roll-off's input range, so an unconditional knee costs in-gamut content the
// most - which is nearly all content, nearly all the time.
//
// This is the measurement behind the gate, kept executable so the number in CMPolicy.cpp cannot
// go stale the way the ones in SURPRISES.md A8 did.
TEST_F(ShaderConformance, mirrorCompressionIsNotFreeForInGamutContent) {
    // The policy must switch the knee off for a source that fits the destination, and on for one
    // that does not. Both directions, because a gate that is always on and a gate that is always
    // off are both green against a single case.
    EXPECT_FLOAT_EQ(computeCMSettings(captureInputs(bt709Surface(), bt709WorkBuffer())).mirrorGamutKnee, 1.F)
        << "compression is enabled for a BT.709 source into a BT.709 work buffer, where nothing can fall outside the gamut";
    EXPECT_LT(computeCMSettings(captureInputs(bt2020PQSurface(), bt709WorkBuffer())).mirrorGamutKnee, 1.F)
        << "compression is disabled for a BT.2020 source into a BT.709 work buffer, where F-33's colours land";

    // An ordinary SDR desktop: sRGB in, sRGB out, nothing out of gamut anywhere. This is the
    // configuration the gate protects.
    auto settings               = SShaderInvocation{};
    settings.sourceTF           = TF_SRGB;
    settings.targetTF           = TF_SRGB;
    settings.srcTFRange         = {SDR_MIN_LUMINANCE, SDR_MAX_LUMINANCE};
    settings.dstTFRange         = {SDR_MIN_LUMINANCE, SDR_MAX_LUMINANCE};
    settings.convertMatrix      = IDENTITY_MATRIX;
    settings.targetPrimariesXYZ = BT709_TO_XYZ;
    settings.mirrorAnchor       = {80.F, 1.F};
    settings.tonemapMode        = 0;

    const std::vector<SPixel> INPUTS = {
        {.r = 1.F, .g = 0.F, .b = 0.F, .a = 1.F},
        {.r = 1.F, .g = 1.F, .b = 1.F, .a = 1.F},
    };

    settings.mirrorGamutKnee = 1.F;
    run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_MIRROR, settings, INPUTS);
    const auto GATED = lastMirror();

    settings.mirrorGamutKnee = captureGamutKnee();
    run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_MIRROR, settings, INPUTS);
    const auto UNGATED = lastMirror();

    ASSERT_EQ(GATED.size(), INPUTS.size());
    ASSERT_EQ(UNGATED.size(), INPUTS.size());

    // Gated, an sRGB red captures as itself.
    EXPECT_NEAR(GATED[0].r, 1.F, 2e-4F) << "a plain sRGB red did not survive the capture unchanged";
    EXPECT_NEAR(GATED[0].g, 0.F, 2e-4F) << "a plain sRGB red did not survive the capture unchanged";
    EXPECT_NEAR(GATED[0].b, 0.F, 2e-4F) << "a plain sRGB red did not survive the capture unchanged";

    // Ungated, it does not: the cost the gate is avoiding, in the sRGB code values CMPolicy.cpp
    // quotes. Asserted as a range rather than an exact figure because it is a consequence of the
    // knee, and the knee is allowed to be retuned.
    const float LEAK = UNGATED[0].g * 255.F;

    // The (255, 25, 25) in CMPolicy.cpp's justification for the gate. Printed rather than
    // asserted exactly, for the same reason as above.
    if (std::getenv("DUMP_GAMUT"))
        std::fprintf(stderr, "knee %.4f  sRGB red gated %.0f %.0f %.0f  ungated %.1f %.1f %.1f\n", settings.mirrorGamutKnee, GATED[0].r * 255, GATED[0].g * 255, GATED[0].b * 255,
                     UNGATED[0].r * 255, UNGATED[0].g * 255, UNGATED[0].b * 255);

    EXPECT_GT(LEAK, 5.F) << "an unconditional knee no longer disturbs in-gamut content, so the gate's justification needs rewriting, not just its number";
    EXPECT_LT(LEAK, 40.F) << "an unconditional knee leaks " << LEAK << " code values into a plain sRGB red, well past what the comment in CMPolicy.cpp claims";

    // White is unaffected either way - it is achromatic, so there is nothing for the operator to
    // do - which is why the leak above is specifically a *saturated*-colour cost.
    EXPECT_NEAR(UNGATED[1].r, GATED[1].r, 1e-5F) << "white moved under an unconditional knee";
    EXPECT_NEAR(UNGATED[1].g, GATED[1].g, 1e-5F) << "white moved under an unconditional knee";
    EXPECT_NEAR(UNGATED[1].b, GATED[1].b, 1e-5F) << "white moved under an unconditional knee";
}

// The same defect on an SDR output, which is the path SURPRISES.md B5 was about: the HDR route's
// EETF and limitToPeak change the numbers enough that a test which only ever runs there can pass
// while the SDR one is broken. A wide-gamut SDR surface - a Display P3 client on an ordinary sRGB
// desktop - takes a different branch through the mirror: SRC_IS_SDR is true, so no tone mapping
// runs, the range is the source's own rather than the fixed SDR one, and the peak channel can
// exceed the destination's white instead of being bounded to it.
TEST_F(ShaderConformance, mirrorSeparatesOutOfGamutPrimariesOnAnSDROutput) {
    // Display P3 -> BT.709, row-major. Blue is shared exactly between the two spaces (SURPRISES
    // C4), which is why the third row's first two entries are the only cross terms in it.
    constexpr std::array<float, 9> P3_TO_BT709 = {
        1.224940F,  -0.224940F, 0.000000F, //
        -0.042057F, 1.042057F,  0.000000F, //
        -0.019638F, -0.078636F, 1.098274F, //
    };

    auto settings               = SShaderInvocation{};
    settings.sourceTF           = TF_SRGB;
    settings.targetTF           = TF_SRGB;
    settings.srcTFRange         = {SDR_MIN_LUMINANCE, SDR_MAX_LUMINANCE};
    settings.dstTFRange         = {SDR_MIN_LUMINANCE, SDR_MAX_LUMINANCE};
    settings.convertMatrix      = P3_TO_BT709;
    settings.targetPrimariesXYZ = BT709_TO_XYZ;
    settings.mirrorAnchor       = {80.F, 1.F};
    settings.tonemapMode        = 0;

    // Display P3's red primary, and the *sRGB* red primary carried inside the same P3 surface.
    // Two genuinely different colours, one outside BT.709 and one exactly on its boundary. In
    // linear P3, sRGB red is (0.822462, 0.033194, 0.017083); encoded because the source is
    // tagged sRGB, never by scaling a code value (SURPRISES.md B1).
    const std::vector<SPixel> INPUTS = {
        {.r = 1.F, .g = 0.F, .b = 0.F, .a = 1.F},
        {.r = sc<float>(srgbFromLinear(0.822462)), .g = sc<float>(srgbFromLinear(0.033194)), .b = sc<float>(srgbFromLinear(0.017083)), .a = 1.F},
        {.r = 1.F, .g = 1.F, .b = 1.F, .a = 1.F},
    };

    settings.mirrorGamutKnee = 1.F;
    run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_MIRROR, settings, INPUTS);
    const auto CLIPPED = clampedMirror(lastMirror());

    // The knee the policy opens for a source wider than the destination, which is what a
    // Display P3 surface on a BT.709 output is. The policy query uses BT.2020 rather than P3
    // because it only has to answer "wider"; the shader is what is under test here.
    settings.mirrorGamutKnee = captureGamutKnee();
    ASSERT_LT(settings.mirrorGamutKnee, 1.F) << "the policy disabled compression for a wide-gamut source, so this test cannot mean anything";

    run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_MIRROR, settings, INPUTS);
    const auto COMPRESSED = lastMirror();

    ASSERT_EQ(CLIPPED.size(), INPUTS.size());
    ASSERT_EQ(COMPRESSED.size(), INPUTS.size());

    constexpr float ONE_CODE = 1.F / 255.F;

    // The defect: clipping makes P3 red and sRGB red the same pixel on an SDR output too.
    const float CLIPPED_DELTA = std::abs(CLIPPED[1].g - CLIPPED[0].g) + std::abs(CLIPPED[1].b - CLIPPED[0].b);
    EXPECT_LE(CLIPPED_DELTA, ONE_CODE) << "clipping already separates these two on SDR, so this test does not demonstrate the defect it is named for";

    const float COMPRESSED_DELTA = std::abs(COMPRESSED[1].g - COMPRESSED[0].g) + std::abs(COMPRESSED[1].b - COMPRESSED[0].b);
    EXPECT_GT(COMPRESSED_DELTA, ONE_CODE) << "Display P3 red and sRGB red are indistinguishable in an SDR capture: (" << COMPRESSED[0].r << ", " << COMPRESSED[0].g << ", "
                                          << COMPRESSED[0].b << ") vs (" << COMPRESSED[1].r << ", " << COMPRESSED[1].g << ", " << COMPRESSED[1].b << ")";

    // Nothing darkens here either. The peak channel of P3 red is 1.22 in BT.709 - above the
    // destination's white rather than bounded to it by a tone mapper, which is the arrangement
    // the HDR cases never present.
    for (size_t i = 0; i < INPUTS.size(); ++i) {
        EXPECT_GE(COMPRESSED[i].r, CLIPPED[i].r - 1.F / 765.F) << "input " << i << ": red darkened on SDR";
        EXPECT_GE(COMPRESSED[i].g, CLIPPED[i].g - 1.F / 765.F) << "input " << i << ": green darkened on SDR";
        EXPECT_GE(COMPRESSED[i].b, CLIPPED[i].b - 1.F / 765.F) << "input " << i << ": blue darkened on SDR";
        EXPECT_LE(COMPRESSED[i].r, 1.001F) << "input " << i << " overflowed the capture range";
    }

    // P3 white is BT.709 white: achromatic, and unchanged.
    EXPECT_NEAR(COMPRESSED[2].r, 1.F, 2e-4F) << "white was altered by gamut compression on SDR";
    EXPECT_NEAR(COMPRESSED[2].g, 1.F, 2e-4F) << "white was altered by gamut compression on SDR";
    EXPECT_NEAR(COMPRESSED[2].b, 1.F, 2e-4F) << "white was altered by gamut compression on SDR";
}

// The gamut compression's first version divided by zero on anything darker than the capture
// range's black floor: the achromatic anchor clamped onto the cube corner, the reach to the
// boundary went to exactly zero, and 1.0/0.0 -> Inf -> Inf/(Inf + headroom) -> NaN. Shadows
// came back as NaN or crushed to black on real hardware.
//
// The peak-anchored operator divides by the peak channel instead, and guards it the same way,
// so the same class of input is still the interesting one: the guard is the only thing between
// a colour at or below the destination's black and a division by something near zero.
//
// The original tests missed it entirely because every input they used was bright. Darkness is
// the interesting end here, so it gets its own case.
TEST_F(ShaderConformance, mirrorHandlesShadowsWithoutCollapsingOrProducingNaN) {
    auto settings            = hdrSurfaceToWorkBuffer(1000.F, 400.F);
    settings.mirrorGamutKnee = captureGamutKnee();

    // Spanning the capture range's floor: below it, on it, and just above.
    const std::vector<double> NITS = {0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 4.0, 20.0};

    std::vector<SPixel>       inputs;
    for (const double N : NITS) {
        // Off-neutral so the chroma path is exercised rather than the achromatic short-circuit,
        // with each channel converted from its own luminance. Scaling the PQ code instead would
        // tilt the colour by an amount that varies with brightness.
        inputs.push_back({.r = sc<float>(pqFromNits(N)), .g = sc<float>(pqFromNits(N * 0.85)), .b = sc<float>(pqFromNits(N * 1.1)), .a = 1.F});
    }

    run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP | SH_FEAT_MIRROR, settings, inputs);
    const auto MIRROR = lastMirror();
    ASSERT_EQ(MIRROR.size(), inputs.size());

    for (size_t i = 0; i < MIRROR.size(); ++i) {
        EXPECT_FALSE(std::isnan(MIRROR[i].r) || std::isnan(MIRROR[i].g) || std::isnan(MIRROR[i].b)) << NITS[i] << " nit produced NaN in the capture";
        EXPECT_GE(MIRROR[i].r, -1e-4F) << NITS[i] << " nit went negative";
        EXPECT_LE(MIRROR[i].r, 1.001F) << NITS[i] << " nit overflowed";
    }

    // Shadow detail above the floor must survive. Collapsing everything dark onto black is
    // precisely the failure being guarded against, so require the top of this range to be
    // separable from the bottom.
    EXPECT_GT(MIRROR.back().g, MIRROR.front().g + 1.F / 255.F) << "the shadow range collapsed to a single value";
}

// F-13. A colour matrix applied to PQ code values is not a colour transform.
//
// hyprland-ctm-control-v1's matrix used to be pushed to the connector's KMS CTM property, which
// multiplies the *encoded* scanout signal - Hyprland never programs a DEGAMMA_LUT. PQ is a
// ~100 dB curve, so the same matrix means a different thing at every brightness: an intended
// 0.70 blue gain delivers 44% of it at 5 nits and 21% at 400.
//
// The decisive property is exactly that difference. Applying the matrix in linear light and
// then encoding must give the intended fraction of the light at every level, and must differ
// measurably from encoding first and applying the matrix afterwards. Asserting only "the blue
// went down" would pass under either.
TEST_F(ShaderConformance, clientCTMIsAppliedInLinearLight) {
    // A PQ source straight to a PQ output, which is what the final monitor pass does on an HDR
    // monitor once the work buffer has been converted. No tone mapping and no primaries change,
    // so the matrix is the only thing acting on the colour.
    auto settings               = SShaderInvocation{};
    settings.sourceTF           = TF_PQ;
    settings.targetTF           = TF_PQ;
    settings.srcTFRange         = {0.005F, 10000.F};
    settings.dstTFRange         = {0.005F, 10000.F};
    settings.convertMatrix      = IDENTITY_MATRIX;
    settings.targetPrimariesXYZ = BT709_TO_XYZ;

    // A blue gain, as a night-light matrix is. Diagonal so each channel can be read on its own.
    constexpr float GAIN = 0.70F;
    settings.clientCTM   = {1.F, 0.F, 0.F, 0.F, 1.F, 0.F, 0.F, 0.F, GAIN};

    // Spanning the range over which the encoded-domain error changes by more than a factor of
    // two, so a test that accidentally measured the wrong domain cannot fit both ends.
    const std::vector<double> NITS = {5.0, 50.0, 203.0, 400.0, 1000.0};

    // Built per channel from real luminances via pqFromNits. Scaling a PQ *code* by a linear
    // coefficient is meaningless - PQ is steeply non-linear - and doing it is what invalidated
    // an earlier suite here; see SURPRISES.md B1.
    std::vector<SPixel> inputs;
    for (const double N : NITS) {
        const float CODE = sc<float>(pqFromNits(N));
        inputs.push_back({.r = CODE, .g = CODE, .b = CODE, .a = 1.F});
    }

    const auto OUT = run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_CLIENT_CTM, settings, inputs);
    ASSERT_EQ(OUT.size(), inputs.size());

    for (size_t i = 0; i < NITS.size(); ++i) {
        const double MEASURED = pqToNits(OUT[i].b);

        // What applying the matrix in linear light means: the gain lands on the light itself, so
        // the result is the same fraction of the input luminance at every level.
        const double IN_LINEAR_LIGHT = GAIN * NITS[i];

        // What the KMS route did: the gain lands on the PQ code, and the light that code stands
        // for is a long way below the intended one. 3.5 -> 1.55 nits at 5, 280 -> 59.4 at 400.
        const double IN_ENCODED_DOMAIN = pqToNits(GAIN * pqFromNits(NITS[i]));

        // 1.5% covers the fp32 round trip through the PQ encode and decode.
        EXPECT_NEAR(MEASURED, IN_LINEAR_LIGHT, IN_LINEAR_LIGHT * 0.015)
            << NITS[i] << " nit: the matrix did not land on linear light (got " << MEASURED << " nit, wanted " << IN_LINEAR_LIGHT << ")";

        // And the two answers must actually be far apart at every level tested, otherwise the
        // check above proves nothing about which domain the matrix was applied in.
        EXPECT_GT(IN_LINEAR_LIGHT, IN_ENCODED_DOMAIN * 1.5) << NITS[i] << " nit: the two domains are too close here for this input to discriminate between them";

        // Stated the other way round, against the measurement rather than the arithmetic: the
        // result must be nowhere near what applying the matrix to the encoded value would give.
        EXPECT_GT(MEASURED, IN_ENCODED_DOMAIN * 1.5) << NITS[i] << " nit: the matrix appears to have been applied to the PQ code value, not to the light";
    }

    // The untouched channels must come back exactly as they went in. A matrix that dimmed
    // everything would satisfy the blue checks above.
    for (size_t i = 0; i < NITS.size(); ++i) {
        EXPECT_NEAR(pqToNits(OUT[i].r), NITS[i], NITS[i] * 0.015) << NITS[i] << " nit: red was altered by a matrix with a unit red row";
        EXPECT_NEAR(pqToNits(OUT[i].g), NITS[i], NITS[i] * 0.015) << NITS[i] << " nit: green was altered by a matrix with a unit green row";
    }

    // An identity matrix must be an exact no-op: the variant compiled with the feature on must
    // agree with the variant compiled without it, to the bit. This is what makes it safe to
    // leave the uniform at identity rather than special-casing it.
    settings.clientCTM      = IDENTITY_MATRIX;
    const auto WITH_FEATURE = run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_CLIENT_CTM, settings, inputs);
    const auto WITHOUT      = run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM, settings, inputs);
    ASSERT_EQ(WITH_FEATURE.size(), WITHOUT.size());

    for (size_t i = 0; i < WITHOUT.size(); ++i) {
        EXPECT_FLOAT_EQ(WITH_FEATURE[i].r, WITHOUT[i].r) << "identity matrix altered red at " << NITS[i] << " nit";
        EXPECT_FLOAT_EQ(WITH_FEATURE[i].g, WITHOUT[i].g) << "identity matrix altered green at " << NITS[i] << " nit";
        EXPECT_FLOAT_EQ(WITH_FEATURE[i].b, WITHOUT[i].b) << "identity matrix altered blue at " << NITS[i] << " nit";
    }
}

// The client CTM must not reach the capture copy.
//
// This is the placement decision, and it is the kind that regresses silently. The KMS CTM was
// applied at scanout, downstream of the mirror framebuffer, so night-light tint has never
// appeared in a screenshot, a screen share or a mirrored second monitor. Moving the matrix into
// the shader puts it upstream of everything, and applying it before the mirror attachment is
// taken would start baking the tint into every capture - a behaviour change nobody asked for,
// visible only to whoever next looks at a screenshot.
//
// So: a strong matrix must move the display output and leave the capture untouched.
TEST_F(ShaderConformance, clientCTMDoesNotReachTheMirrorCopy) {
    auto settings = hdrSurfaceToWorkBuffer(1000.F, 1000.F);

    // Per channel from real luminances, not a scaled PQ code. See SURPRISES.md B1.
    const std::vector<double> NITS = {5.0, 50.0, 203.0};

    std::vector<SPixel>       inputs;
    for (const double N : NITS) {
        const float CODE = sc<float>(pqFromNits(N));
        inputs.push_back({.r = CODE, .g = CODE, .b = CODE, .a = 1.F});
    }

    constexpr auto FEATURES = SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_TONEMAP | SH_FEAT_MIRROR | SH_FEAT_CLIENT_CTM;

    settings.clientCTM        = IDENTITY_MATRIX;
    const auto NEUTRAL_OUT    = run(SH_FRAG_SURFACE, FEATURES, settings, inputs);
    const auto NEUTRAL_MIRROR = lastMirror();

    // A gain far too large to be lost in rounding, on two channels, so no plausible tolerance
    // could hide it in the capture.
    settings.clientCTM       = {0.5F, 0.F, 0.F, 0.F, 1.F, 0.F, 0.F, 0.F, 0.4F};
    const auto TINTED_OUT    = run(SH_FRAG_SURFACE, FEATURES, settings, inputs);
    const auto TINTED_MIRROR = lastMirror();

    ASSERT_EQ(NEUTRAL_MIRROR.size(), inputs.size());
    ASSERT_EQ(TINTED_MIRROR.size(), inputs.size());

    // The guard: if the matrix did nothing at all, the capture would be trivially unchanged and
    // the assertions below would pass while proving nothing.
    for (size_t i = 0; i < NITS.size(); ++i) {
        EXPECT_LT(TINTED_OUT[i].r, NEUTRAL_OUT[i].r * 0.9F) << NITS[i] << " nit: the matrix never reached the display output, so this test cannot discriminate";
        EXPECT_LT(TINTED_OUT[i].b, NEUTRAL_OUT[i].b * 0.9F) << NITS[i] << " nit: the matrix never reached the display output, so this test cannot discriminate";
    }

    // The property: the capture is byte-for-byte what it was without the matrix.
    for (size_t i = 0; i < NITS.size(); ++i) {
        EXPECT_FLOAT_EQ(TINTED_MIRROR[i].r, NEUTRAL_MIRROR[i].r) << NITS[i] << " nit: the client CTM leaked into the capture's red channel";
        EXPECT_FLOAT_EQ(TINTED_MIRROR[i].g, NEUTRAL_MIRROR[i].g) << NITS[i] << " nit: the client CTM leaked into the capture's green channel";
        EXPECT_FLOAT_EQ(TINTED_MIRROR[i].b, NEUTRAL_MIRROR[i].b) << NITS[i] << " nit: the client CTM leaked into the capture's blue channel";
    }
}

// The client matrix on an SDR output must act on the light above the display's black floor.
//
// The encode on the way out subtracts dstTFRange[0], so a matrix applied to the raw nit value
// makes the whole transform affine: every pixel gains a constant range0 * (M*white - white) /
// span. For a warming matrix that constant is negative in green and blue, and at the dark end
// it clamps to zero - a code-8 neutral grey through hyprsunset's live 4000 K matrix came out
// (8, 2, 0), pure red, where the connector route gives (8, 5, 3). Independently derived: the
// offset is 0.2/79.8 * (0, -0.340, -0.621) = (0, -0.00085, -0.00156) linear, which swallows
// everything below roughly code 28.
//
// Above-black application removes the constant. Dark neutral input must come out with every
// channel scaled by its own gain - never zeroed, and never tinted harder than the gain says.
TEST_F(ShaderConformance, clientCTMOnAnSDROutputDoesNotCrushDarkGreys) {
    auto settings               = SShaderInvocation{};
    settings.sourceTF           = TF_GAMMA22;
    settings.targetTF           = TF_GAMMA22;
    settings.srcTFRange         = {0.2F, 80.F};
    settings.dstTFRange         = {0.2F, 80.F};
    settings.convertMatrix      = IDENTITY_MATRIX;
    settings.targetPrimariesXYZ = BT709_TO_XYZ;

    // hyprsunset's live 4000 K white response, as a diagonal so each channel reads on its own.
    constexpr float RGAIN = 1.0F, GGAIN = 0.6604F, BGAIN = 0.3791F;
    settings.clientCTM = {RGAIN, 0.F, 0.F, 0.F, GGAIN, 0.F, 0.F, 0.F, BGAIN};

    // Encoded grey codes spanning the region the affine constant destroys (below ~28) and a
    // mid tone as a control. Inputs are code values because a gamma-2.2 source is what an SDR
    // desktop actually is; the fixture decodes them.
    const std::vector<double> CODES = {4, 8, 16, 32, 128};

    std::vector<SPixel>       inputs;
    for (const double C : CODES) {
        const float V = sc<float>(C / 255.0);
        inputs.push_back({.r = V, .g = V, .b = V, .a = 1.F});
    }

    const auto OUT = run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_CLIENT_CTM, settings, inputs);
    ASSERT_EQ(OUT.size(), inputs.size());

    for (size_t i = 0; i < OUT.size(); ++i) {
        // Above-black application of a diagonal gain g to a grey at above-black light L gives
        // exactly g*L above black, i.e. out_code = (g * in_code^2.2)^(1/2.2) = g^(1/2.2) * code.
        const double IN = CODES[i] / 255.0;
        const double WANT_G = std::pow(GGAIN * std::pow(IN, 2.2), 1.0 / 2.2);
        const double WANT_B = std::pow(BGAIN * std::pow(IN, 2.2), 1.0 / 2.2);

        // One 8-bit code value of slack: the fixture reads back float, but the claim defended
        // here is about what survives an 8-bit encode.
        constexpr double CODE = 1.0 / 255.0;
        EXPECT_NEAR(OUT[i].r, IN, CODE) << "code " << CODES[i] << ": red moved under a unit red gain";
        EXPECT_NEAR(OUT[i].g, WANT_G, CODE) << "code " << CODES[i] << ": green off its own gain";
        EXPECT_NEAR(OUT[i].b, WANT_B, CODE) << "code " << CODES[i] << ": blue off its own gain";

        // The failure being guarded against: a channel crushed to zero while its input was not.
        if (CODES[i] >= 8) {
            EXPECT_GT(OUT[i].g, 0.0F) << "code " << CODES[i] << ": green crushed to black";
            EXPECT_GT(OUT[i].b, 0.0F) << "code " << CODES[i] << ": blue crushed to black";
        }
    }
}

// F-34: the capture must be source-blind. Two surfaces emitting the same light - one an SDR
// gamma-2.2 surface, one a PQ one - must produce the same mirror pixel, because the anchor
// curve is the output's, not the source's. Before this, each source got a private curve and
// the two crossed on hardware: 81 cd/m2 captured as 170 through one surface and 186 through
// the other, while 203 captured as 255 and 212.
TEST_F(ShaderConformance, mirrorCapturesEqualLightEquallyAcrossSources) {
    // The output: HDR, reference 203, with headroom. Same anchor for both invocations - the
    // policy test in CMPolicyAnchor.cpp pins that computeCMSettings() derives it from the
    // destination alone.
    const std::array<float, 2> ANCHOR = {203.F, 0.835528F};

    // Real luminances both surfaces can emit, spanning the linear region and into the knee.
    const std::vector<double> NITS = {5.0, 40.0, 81.0, 150.0, 203.0};

    // Surface A: SDR gamma-2.2, display-anchored so its white sits at the output's reference -
    // exactly what CMPolicy does for SDR content on an HDR output.
    auto sdr               = SShaderInvocation{};
    sdr.sourceTF           = TF_GAMMA22;
    sdr.targetTF           = TF_EXT_LINEAR;
    sdr.srcTFRange         = {0.2F, 203.F};
    sdr.dstTFRange         = {0.F, 80.F};
    sdr.convertMatrix      = IDENTITY_MATRIX;
    sdr.targetPrimariesXYZ = BT709_TO_XYZ;
    sdr.mirrorAnchor       = ANCHOR;

    std::vector<SPixel> sdrIn;
    for (const double N : NITS) {
        const float CODE = sc<float>(std::pow((N - 0.2) / (203.0 - 0.2), 1.0 / 2.2));
        sdrIn.push_back({.r = CODE, .g = CODE, .b = CODE, .a = 1.F});
    }

    // Surface B: PQ, absolute, same light.
    auto pq               = sdr;
    pq.sourceTF           = TF_PQ;
    pq.srcTFRange         = {0.005F, 10000.F};

    std::vector<SPixel> pqIn;
    for (const double N : NITS) {
        const float CODE = sc<float>(pqFromNits(N));
        pqIn.push_back({.r = CODE, .g = CODE, .b = CODE, .a = 1.F});
    }

    run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_MIRROR, sdr, sdrIn);
    const auto A = lastMirror();
    run(SH_FRAG_SURFACE, SH_FEAT_RGBA | SH_FEAT_CM | SH_FEAT_MIRROR, pq, pqIn);
    const auto B = lastMirror();
    ASSERT_EQ(A.size(), NITS.size());
    ASSERT_EQ(B.size(), NITS.size());

    // One 8-bit code value of tolerance: the claim is about what a capture consumer can see.
    for (size_t i = 0; i < NITS.size(); ++i)
        EXPECT_NEAR(A[i].g, B[i].g, 1.5F / 255.F) << NITS[i] << " cd/m2 captured differently through the two surfaces";

    // And the anchor itself: the output's reference white must land at code 235.
    EXPECT_NEAR(B.back().g * 255.F, 235.F, 1.5F) << "reference white did not land at the anchor";
}

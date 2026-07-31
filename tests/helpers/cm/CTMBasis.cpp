// The basis a client CTM is evaluated in.
//
// hyprland-ctm-control-v1's set_ctm_for_output_precise defines its nine elements in linear light,
// in BT.709 primaries. The shader applies them after convertMatrix, i.e. in the *destination*
// primaries - so on a BT.2020 output a BT.709 matrix is evaluated in the wrong space unless it is
// conjugated first. hyprsunset's -t 4000 matrix landed at roughly 3300 K and below the Planckian
// locus that way, against the 4000 K it asks for.
//
// Every expected value below was computed independently in numpy from the published chromaticity
// coordinates, not read out of this implementation.

#include <helpers/cm/CMPolicy.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cmath>

using namespace NColorManagement;

namespace {
    // hyprsunset's own matrix for -t 4000, the same one tests/render/ShaderConformance.cpp uses.
    // Deliberately not diagonal and not symmetric: a Bradford chromatic adaptation. A symmetric
    // matrix would not notice a conjugation done in the wrong direction, and a diagonal one would
    // not notice a transpose.
    constexpr SColorMatrix HYPRSUNSET_4000K = {{
        {0.814570, 0.166035, 0.019395},
        {-0.008046, 0.663320, 0.005130},
        {-0.008015, -0.025909, 0.413022},
    }};

    constexpr SColorMatrix IDENTITY = {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};

    // BT.709 -> BT.2020 conjugate of the above, from numpy:
    //   C = inv(toXYZ(BT2020)) @ toXYZ(BT709)   (shared D65 white, so no adaptation)
    //   C @ M @ inv(C)
    constexpr SColorMatrix HYPRSUNSET_4000K_IN_BT2020 = {{
        {0.8030267261, 0.0624373764, -0.0041804743},
        {0.0034665950, 0.6739203929, 0.0032858877},
        {-0.0023726084, 0.0024418761, 0.4139648811},
    }};

    // The same, into Display P3.
    constexpr SColorMatrix HYPRSUNSET_4000K_IN_DISPLAY_P3 = {{
        {0.8078752201, 0.1133140240, 0.0185195507},
        {-0.0037205807, 0.6692430050, 0.0061541929},
        {-0.0011535031, -0.0025697979, 0.4137937750},
    }};

    std::array<double, 3> applyMat(const SColorMatrix& m, const std::array<double, 3>& v) {
        return {
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
        };
    }

    SColorMatrix toXYZ(ePrimaries p) {
        auto mat = CPrimaries::from(p)->toXYZ();
        return mat.mat();
    }

    SColorMatrix convert(ePrimaries from, ePrimaries to) {
        auto mat = CPrimaries::from(from)->convertMatrix(CPrimaries::from(to));
        return mat.mat();
    }

    struct SChromaticity {
        double x = 0, y = 0, Y = 0;
    };

    SChromaticity chromaticity(const std::array<double, 3>& xyz) {
        const double SUM = xyz[0] + xyz[1] + xyz[2];
        return {.x = xyz[0] / SUM, .y = xyz[1] / SUM, .Y = xyz[1]};
    }

    // A spread of colours, not just white. White only exercises each row's sum, so a wrong
    // conjugation that happens to preserve row sums would slip past a white-only check.
    const std::vector<std::array<double, 3>> TEST_COLOURS = {
        {1.0, 1.0, 1.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, {0.5, 0.5, 0.5}, {0.9, 0.2, 0.35}, {0.05, 0.7, 0.4},
    };
}

// The identity case, which the whole design rests on: a client's nine numbers must arrive
// untouched when the output already composites in the basis they were written in. Not "identity
// to within a rounding error" - exactly identity, because an SDR BT.709 output is the common case
// and a matrix that came back 1e-16 different every frame would be a change nobody asked for.
TEST(CTMBasis, srgbDestinationIsExactlyTheIdentity) {
    const auto RESULT = clientCTMInPrimaries(HYPRSUNSET_4000K, CPrimaries::from(CM_PRIMARIES_SRGB));

    for (size_t r = 0; r < 3; ++r) {
        for (size_t c = 0; c < 3; ++c) {
            EXPECT_EQ(RESULT[r][c], HYPRSUNSET_4000K[r][c]) << "element [" << r << "][" << c << "] was altered on a BT.709 destination";
        }
    }

    // And the same through the raw conjugation, with the conversion spelled out as the identity.
    const auto RAW = conjugateMatrix(HYPRSUNSET_4000K, IDENTITY);
    for (size_t r = 0; r < 3; ++r) {
        for (size_t c = 0; c < 3; ++c) {
            EXPECT_EQ(RAW[r][c], HYPRSUNSET_4000K[r][c]) << "conjugating by the identity altered element [" << r << "][" << c << "]";
        }
    }

    // The conversion the production path would have used, had the short circuit not fired, is
    // identity to within a rounding error but not exactly. This is why the short circuit exists;
    // if this ever becomes exact the assertion above stops proving anything about it.
    const auto SRGB_TO_SRGB = convert(CM_PRIMARIES_SRGB, CM_PRIMARIES_SRGB);
    for (size_t r = 0; r < 3; ++r) {
        for (size_t c = 0; c < 3; ++c) {
            EXPECT_NEAR(SRGB_TO_SRGB[r][c], IDENTITY[r][c], 1e-12) << "BT.709 -> BT.709 is not a conversion at all";
        }
    }
}

// A destination whose primaries went away - a monitor unplugged between the matrix being read and
// the pass running - must return the matrix rather than dereference nothing. Leaving it in the
// canonical basis is the least wrong answer available and matches what happens on a BT.709 output.
TEST(CTMBasis, aMissingDestinationLeavesTheMatrixAlone) {
    const auto RESULT = clientCTMInPrimaries(HYPRSUNSET_4000K, WP<const CPrimaries>{});

    for (size_t r = 0; r < 3; ++r) {
        for (size_t c = 0; c < 3; ++c) {
            EXPECT_EQ(RESULT[r][c], HYPRSUNSET_4000K[r][c]) << "element [" << r << "][" << c << "]";
        }
    }
}

// An untinted client must stay untinted whatever the output's primaries are.
TEST(CTMBasis, anIdentityCTMSurvivesConjugation) {
    for (const auto P : {CM_PRIMARIES_BT2020, CM_PRIMARIES_DISPLAY_P3, CM_PRIMARIES_ADOBE_RGB}) {
        const auto RESULT = clientCTMInPrimaries(IDENTITY, CPrimaries::from(P));
        for (size_t r = 0; r < 3; ++r) {
            for (size_t c = 0; c < 3; ++c) {
                EXPECT_NEAR(RESULT[r][c], IDENTITY[r][c], 1e-12) << "primaries " << sc<int>(P) << ": element [" << r << "][" << c << "]";
            }
        }
    }
}

// Against numbers computed elsewhere, so that a conjugation done in the wrong direction, a
// transpose, or the wrong conversion matrix is caught by value and not only by property.
TEST(CTMBasis, matchesAnIndependentlyComputedConjugate) {
    const auto IN_BT2020 = clientCTMInPrimaries(HYPRSUNSET_4000K, CPrimaries::from(CM_PRIMARIES_BT2020));
    for (size_t r = 0; r < 3; ++r) {
        for (size_t c = 0; c < 3; ++c) {
            EXPECT_NEAR(IN_BT2020[r][c], HYPRSUNSET_4000K_IN_BT2020[r][c], 1e-9) << "BT.2020 element [" << r << "][" << c << "]";
        }
    }

    const auto IN_P3 = clientCTMInPrimaries(HYPRSUNSET_4000K, CPrimaries::from(CM_PRIMARIES_DISPLAY_P3));
    for (size_t r = 0; r < 3; ++r) {
        for (size_t c = 0; c < 3; ++c) {
            EXPECT_NEAR(IN_P3[r][c], HYPRSUNSET_4000K_IN_DISPLAY_P3[r][c], 1e-9) << "Display P3 element [" << r << "][" << c << "]";
        }
    }

    // C * M * C^-1 is not C^-1 * M * C. Asserting they differ keeps the check above from being
    // satisfiable by an implementation that got the direction backwards and happened to be
    // compared against a symmetric answer.
    const auto BACKWARDS = conjugateMatrix(HYPRSUNSET_4000K, convert(CM_PRIMARIES_BT2020, CM_PRIMARIES_SRGB));
    bool       differs   = false;
    for (size_t r = 0; r < 3; ++r) {
        for (size_t c = 0; c < 3; ++c) {
            differs = differs || std::abs(BACKWARDS[r][c] - IN_BT2020[r][c]) > 1e-6;
        }
    }
    EXPECT_TRUE(differs) << "conjugating the other way round gives the same answer, so this test cannot see the direction";
}

// The property the protocol actually promises: the same nine numbers produce the same light on
// every output. Stated in XYZ, which is where "the same light" means something, and checked over
// a spread of colours rather than white alone.
TEST(CTMBasis, theTransformIsTheSameLightInEveryBasis) {
    const auto XYZ_709 = toXYZ(CM_PRIMARIES_SRGB);

    for (const auto DST : {CM_PRIMARIES_BT2020, CM_PRIMARIES_DISPLAY_P3, CM_PRIMARIES_ADOBE_RGB}) {
        const auto XYZ_DST   = toXYZ(DST);
        const auto TO_DST    = convert(CM_PRIMARIES_SRGB, DST);
        const auto CONJUGATE = clientCTMInPrimaries(HYPRSUNSET_4000K, CPrimaries::from(DST));

        for (const auto& COLOUR : TEST_COLOURS) {
            // What the client asked for: the matrix applied to the colour, in BT.709.
            const auto WANTED = applyMat(XYZ_709, applyMat(HYPRSUNSET_4000K, COLOUR));

            // What the output produces: the same colour carried into the output's basis, then
            // the conjugated matrix applied there.
            const auto GOT = applyMat(XYZ_DST, applyMat(CONJUGATE, applyMat(TO_DST, COLOUR)));

            for (size_t i = 0; i < 3; ++i) {
                EXPECT_NEAR(GOT[i], WANTED[i], 1e-12) << "primaries " << sc<int>(DST) << ", colour (" << COLOUR[0] << ", " << COLOUR[1] << ", " << COLOUR[2] << "): XYZ component "
                                                      << i;
            }
        }
    }
}

// The failure this exists to remove, stated as the number the user sees.
//
// hyprsunset asks for 4000 K: xy (0.37981, 0.37735) at Y 0.71231, which is on the Planckian
// locus. Applied unconjugated in BT.2020 the same nine numbers give xy (0.40842, 0.37583) at
// Y 0.73293 - warmer, brighter, and below the locus, i.e. carrying a magenta cast that no colour
// temperature can account for.
TEST(CTMBasis, conjugationCorrectsTheChromaticityOnABT2020Output) {
    const std::array<double, 3> WHITE     = {1.0, 1.0, 1.0};
    const auto                  XYZ_709   = toXYZ(CM_PRIMARIES_SRGB);
    const auto                  XYZ_2020  = toXYZ(CM_PRIMARIES_BT2020);
    const auto                  TO_2020   = convert(CM_PRIMARIES_SRGB, CM_PRIMARIES_BT2020);
    const auto                  CONJUGATE = clientCTMInPrimaries(HYPRSUNSET_4000K, CPrimaries::from(CM_PRIMARIES_BT2020));

    const auto                  ASKED = chromaticity(applyMat(XYZ_709, applyMat(HYPRSUNSET_4000K, WHITE)));
    EXPECT_NEAR(ASKED.x, 0.379815, 1e-5) << "the reference itself moved; the numbers below describe hyprsunset -t 4000";
    EXPECT_NEAR(ASKED.y, 0.377349, 1e-5);
    EXPECT_NEAR(ASKED.Y, 0.712307, 1e-5);

    // The bug: the elements applied as they arrive, in a basis they were not written in.
    const auto NAIVE = chromaticity(applyMat(XYZ_2020, applyMat(HYPRSUNSET_4000K, applyMat(TO_2020, WHITE))));
    EXPECT_NEAR(NAIVE.x, 0.408417, 1e-5) << "the unconjugated route no longer misses; this test can no longer see the bug";
    EXPECT_NEAR(NAIVE.y, 0.375830, 1e-5);
    EXPECT_NEAR(NAIVE.Y, 0.732934, 1e-5);
    EXPECT_GT(std::abs(NAIVE.x - ASKED.x), 0.02) << "the two routes are too close here to tell apart";

    // The fix.
    const auto FIXED = chromaticity(applyMat(XYZ_2020, applyMat(CONJUGATE, applyMat(TO_2020, WHITE))));
    EXPECT_NEAR(FIXED.x, ASKED.x, 1e-9) << "white did not land where the client asked (got x " << FIXED.x << ", wanted " << ASKED.x << ")";
    EXPECT_NEAR(FIXED.y, ASKED.y, 1e-9) << "white did not land where the client asked (got y " << FIXED.y << ", wanted " << ASKED.y << ")";
    EXPECT_NEAR(FIXED.Y, ASKED.Y, 1e-9) << "luminance was not preserved across the basis change (got " << FIXED.Y << ", wanted " << ASKED.Y << ")";
}

// Conjugation moves coordinates, not light, so it can carry an in-gamut BT.709 colour outside the
// destination's unit cube - the protocol says so explicitly. Recorded here because it is the cost
// of the fixed canonical basis and it should not be discovered by surprise later.
TEST(CTMBasis, theResultMayLeaveTheDestinationUnitCube) {
    const auto CONJUGATE = clientCTMInPrimaries(HYPRSUNSET_4000K, CPrimaries::from(CM_PRIMARIES_BT2020));

    double     lowest = 0.0;
    for (const auto& COLOUR : {std::array<double, 3>{1, 0, 0}, std::array<double, 3>{0, 1, 0}, std::array<double, 3>{0, 0, 1}, std::array<double, 3>{1, 1, 1}}) {
        const auto OUT = applyMat(CONJUGATE, COLOUR);
        for (const double V : OUT) {
            lowest = std::min(lowest, V);
        }
    }

    EXPECT_LT(lowest, 0.0) << "no BT.2020 primary comes out negative any more; the note in the protocol about out-of-range results may be stale";
    EXPECT_GT(lowest, -0.01) << "the excursion is far larger than the -0.0042 measured for this matrix";
}

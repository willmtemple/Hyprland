#include <gtest/gtest.h>

#include <algorithm>
#include <string>

#include <render/OpenGL.hpp>

using namespace Render::GL;

// hyprland-ctm-control-v1 hands the compositor one matrix per output, and exactly one of two
// places may apply it: the connector's KMS CTM property, or the colour management shader. Which
// one is not a preference - the connector multiplies the *encoded* scanout signal, the shader
// multiplies light, and they give different colours.
//
// The decision is spread over three call sites in two files, none of which a test can construct
// the world for: CMonitor::appliesClientCTMInShader() needs a monitor, a config manager and a GL
// context; CHyprOpenGLImpl::end() and renderToFBInternal() need all of that plus a bound
// framebuffer. Before this file the three files holding them were executed by 0.00% of the suite,
// and reverting the routing left 312/312 green (SURPRISES.md B6).
//
// So the decisions were lifted out into pure functions and these tests drive those. What that
// buys and what it does not:
//
//   * it does buy the whole state machine - every branch, and the combinations across the three
//     sites that no single site can see;
//   * it does not buy the state-gathering in the callers. If appliesClientCTMInShader() reads the
//     wrong monitor flag into SClientCTMRouting, nothing here notices. Those lines are six field
//     initialisers and they remain uncovered.

// ------------------------------------------------------------------------------------------
// Which route owns the matrix.
// ------------------------------------------------------------------------------------------

namespace {
    // A working configuration on an ordinary SDR output: a client is holding a matrix, colour
    // management is on and supported, no fullscreen connector conversion, no ICC profile.
    SClientCTMRouting liveClientMatrix() {
        return {
            .matrixIsIdentity = false,
            .linearSemantics  = true,
            .cmEnabled        = true,
            .cmSupported      = true,
            .noShaderCM       = false,
            .iccProfile       = false,
        };
    }
}

// The change this file exists for. There is no inHDR() input any more, and there is no test for
// whether a colour management pass would otherwise run: an SDR output with nothing to convert
// still gets the matrix in the shader, and chooseFinalBlit() below is what makes that pass exist.
//
// Reinstating either of the two removed conditions makes this fail. With `if (!inHDR()) return
// false;` back, an SDR monitor answers false and keeps the connector route that delivers ~2650 K
// for a 4000 K request. With the old final line `return workBufferImageDescription()->needsCM(...)`
// back, an SDR output answers false for the same reason - the work buffer *is* the monitor's
// description there, so needsCM() is false.
TEST(ClientCTMRouting, theShaderOwnsTheMatrixOnAnOrdinarySDROutput) {
    EXPECT_TRUE(clientCTMBelongsInShader(liveClientMatrix()));
}

// A matrix from the original set_ctm_for_output has no defined space, and its clients tuned
// their numbers against the connector route. It must keep that route even when every other
// condition for the shader is met - rerouting it changes those clients' colour on upgrade day.
TEST(ClientCTMRouting, aLegacyRequestsMatrixStaysOnTheConnector) {
    auto legacy            = liveClientMatrix();
    legacy.linearSemantics = false;
    EXPECT_FALSE(clientCTMBelongsInShader(legacy));
}

TEST(ClientCTMRouting, anIdentityMatrixStaysOnTheConnector) {
    auto routing             = liveClientMatrix();
    routing.matrixIsIdentity = true;

    // Not a correctness question - identity is a no-op on either route. It is the gate that keeps
    // an idle desktop on the cheap path, so nothing below it may be reached without a client.
    EXPECT_FALSE(clientCTMBelongsInShader(routing));
}

TEST(ClientCTMRouting, theConnectorKeepsItWhenNoShaderCanRun) {
    // render:cm_enabled = 0, or a build/driver where the CM shaders did not compile. There is no
    // linear-light stage to put the matrix in, so the connector is the only route there is.
    auto disabled      = liveClientMatrix();
    disabled.cmEnabled = false;
    EXPECT_FALSE(clientCTMBelongsInShader(disabled));

    auto unsupported        = liveClientMatrix();
    unsupported.cmSupported = false;
    EXPECT_FALSE(clientCTMBelongsInShader(unsupported));
}

TEST(ClientCTMRouting, theConnectorKeepsItWhileItCarriesAFullscreenConversion) {
    // m_noShaderCTM: the connector is carrying a primaries conversion for a fullscreen surface,
    // optionally premultiplied by the client's matrix, precisely so that direct scanout survives.
    // Claiming the shader owns the matrix here would apply it twice, or lose it entirely.
    auto routing       = liveClientMatrix();
    routing.noShaderCM = true;
    EXPECT_FALSE(clientCTMBelongsInShader(routing));
}

TEST(ClientCTMRouting, theConnectorKeepsItUnderAnICCProfile) {
    // The conversion is a 3D LUT and the shader takes the USE_ICC branch, which has no
    // linear-light stage to apply a matrix in.
    auto routing       = liveClientMatrix();
    routing.iccProfile = true;
    EXPECT_FALSE(clientCTMBelongsInShader(routing));
}

TEST(ClientCTMRouting, everyRefusalOutranksALiveMatrix) {
    // Exhaustive over the four refusal flags, since any one of them alone must win. Cheap to do
    // properly and it is the shape of bug - one condition moved below another - that reading the
    // function does not catch.
    for (int mask = 1; mask < 16; ++mask) {
        auto routing             = liveClientMatrix();
        routing.matrixIsIdentity = (mask & 1) != 0;
        routing.cmEnabled        = (mask & 2) == 0;
        routing.noShaderCM       = (mask & 4) != 0;
        routing.iccProfile       = (mask & 8) != 0;

        EXPECT_FALSE(clientCTMBelongsInShader(routing)) << "refusal mask " << mask << " did not keep the matrix on the connector";
    }
}

// ------------------------------------------------------------------------------------------
// Making a pass exist for it to land in.
// ------------------------------------------------------------------------------------------

// This is the half the previous attempt got wrong and the half no HDR test can reach. On an HDR
// output the work buffer is linear and the monitor is PQ, so the descriptions differ, a colour
// management pass runs anyway and forcing it on is invisible. On an SDR output they are the same
// object: nothing differs, end() blits straight out, and the matrix has nowhere to go while
// handleFullscreenSettings() has already released the connector.
TEST(ClientCTMRouting, anSDROutputWithNothingToConvertStillGetsAPass) {
    const auto BLIT = chooseFinalBlit({
        .descriptionsDiffer   = false,
        .appliesClientCTM     = true,
        .hasFinalScreenShader = false,
        .normalRenderMode     = true,
    });

    // The two assertions are separate failures on purpose. Route says a shader runs at all;
    // forceCM says that pass owns the matrix and is kept off the short-circuit below. Dropping
    // either one turns night light off rather than mistinting it.
    EXPECT_EQ(BLIT.route, FINAL_BLIT_SINGLE) << "the composited frame was blitted straight out, so no shader saw the client matrix";
    EXPECT_TRUE(BLIT.forceCM) << "the pass ran but was not marked as the owner of the client matrix";
}

TEST(ClientCTMRouting, anIdleSDROutputStillTakesTheStraightBlit) {
    // The cost of the change, stated as a test: with no client matrix an SDR output must keep the
    // blit it had. If this fails, every SDR desktop pays for a full-screen decode/encode it does
    // not need.
    const auto BLIT = chooseFinalBlit({
        .descriptionsDiffer   = false,
        .appliesClientCTM     = false,
        .hasFinalScreenShader = false,
        .normalRenderMode     = true,
    });

    EXPECT_EQ(BLIT.route, FINAL_BLIT_PRIMITIVE);
    EXPECT_FALSE(BLIT.forceCM);
}

TEST(ClientCTMRouting, anHDROutputConvertsWhetherOrNotAClientMatrixIsSet) {
    for (const bool CTM : {false, true}) {
        const auto BLIT = chooseFinalBlit({
            .descriptionsDiffer   = true,
            .appliesClientCTM     = CTM,
            .hasFinalScreenShader = false,
            .normalRenderMode     = true,
        });

        EXPECT_EQ(BLIT.route, FINAL_BLIT_SINGLE) << "client matrix " << CTM;
        EXPECT_TRUE(BLIT.forceCM) << "client matrix " << CTM;
    }
}

TEST(ClientCTMRouting, aScreenShaderAloneDoesNotForceColourManagement) {
    // decoration:screen_shader with nothing to convert and no client matrix. This is the one route
    // where forceCM must stay false: the texture is already in the monitor's description, and the
    // short-circuit that runs the screen shader and blits is exactly the right thing to do.
    const auto BLIT = chooseFinalBlit({
        .descriptionsDiffer   = false,
        .appliesClientCTM     = false,
        .hasFinalScreenShader = true,
        .normalRenderMode     = true,
    });

    EXPECT_EQ(BLIT.route, FINAL_BLIT_SINGLE);
    EXPECT_FALSE(BLIT.forceCM) << "a plain screen shader was pushed through a colour management pass it does not need";
}

TEST(ClientCTMRouting, aScreenShaderPlusAClientMatrixSplitsIntoTwoPasses) {
    const auto BLIT = chooseFinalBlit({
        .descriptionsDiffer   = false,
        .appliesClientCTM     = true,
        .hasFinalScreenShader = true,
        .normalRenderMode     = true,
    });

    // Pass one converts and carries the matrix; pass two runs the screen shader over the result.
    // forceCM belongs to pass one only - see clientCTMIsAppliedByExactlyOnePass below, which is
    // where the double-tint is actually ruled out.
    EXPECT_EQ(BLIT.route, FINAL_BLIT_TWO_PASS);
    EXPECT_TRUE(BLIT.forceCM);
}

TEST(ClientCTMRouting, aCaptureBufferNeverGetsTheClientMatrix) {
    // Not RENDER_MODE_NORMAL: this is a render into a capture buffer, where the copy is
    // deliberately taken upstream of the client matrix and there is no connector to disagree
    // with. It must stay a straight blit no matter what else is true.
    for (const bool DIFFER : {false, true}) {
        for (const bool SHADER : {false, true}) {
            const auto BLIT = chooseFinalBlit({
                .descriptionsDiffer   = DIFFER,
                .appliesClientCTM     = true,
                .hasFinalScreenShader = SHADER,
                .normalRenderMode     = false,
            });

            EXPECT_EQ(BLIT.route, FINAL_BLIT_PRIMITIVE) << "differ " << DIFFER << " shader " << SHADER;
            EXPECT_FALSE(BLIT.forceCM) << "differ " << DIFFER << " shader " << SHADER;
        }
    }
}

// ------------------------------------------------------------------------------------------
// What one draw call then does about it.
// ------------------------------------------------------------------------------------------

namespace {
    // The final work-buffer-to-monitor pass on an SDR output that has nothing to convert, marked
    // by end() as the owner of the client matrix.
    SColorPassInputs forcedFinalPass() {
        return {
            .cmEnabled               = true,
            .cmSupported             = true,
            .monitorDoesNoShaderCM   = false,
            .descriptionsNeedCM      = false,
            .finalMonitorCM          = true,
            .forceCM                 = true,
            .monitorAppliesClientCTM = true,
        };
    }
}

TEST(ClientCTMRouting, aForcedFinalPassColourManagesAndTints) {
    const auto PASS = chooseColorPass(forcedFinalPass());

    // Both halves matter and they are different bugs. Without colourManage the draw takes the
    // no-CM shader variant and the matrix is never uploaded; without applyClientCTM the pass runs
    // a conversion that is a no-op and the matrix is still dropped.
    EXPECT_TRUE(PASS.colorManage) << "matching descriptions skipped colour management even though a client matrix had to be applied";
    EXPECT_TRUE(PASS.applyClientCTM);
}

TEST(ClientCTMRouting, matchingDescriptionsWithNoMatrixStillSkipColourManagement) {
    auto inputs                    = forcedFinalPass();
    inputs.monitorAppliesClientCTM = false;

    const auto PASS = chooseColorPass(inputs);

    EXPECT_FALSE(PASS.colorManage) << "a pass with nothing to convert and no matrix was pushed through the colour management shader anyway";
    EXPECT_FALSE(PASS.applyClientCTM);
}

TEST(ClientCTMRouting, clientCTMIsAppliedByExactlyOnePass) {
    // The double-tint check. end()'s two-pass route issues two draws with finalMonitorCM set and
    // only marks the first. Keying on finalMonitorCM alone - which is what the code did before
    // forceCM existed - would apply the matrix in both.
    auto passTwo    = forcedFinalPass();
    passTwo.forceCM = false;

    const auto SECOND = chooseColorPass(passTwo);
    EXPECT_FALSE(SECOND.applyClientCTM) << "the second pass of the screen-shader route would tint an already-tinted image";

    // And a surface being composited into the work buffer. The matrix is a property of the whole
    // output, so applying it here would apply it once per window.
    auto surface               = forcedFinalPass();
    surface.finalMonitorCM     = false;
    surface.descriptionsNeedCM = true;

    const auto SURFACE = chooseColorPass(surface);
    EXPECT_TRUE(SURFACE.colorManage);
    EXPECT_FALSE(SURFACE.applyClientCTM) << "a per-surface draw applied the output's client matrix";
}

TEST(ClientCTMRouting, aConnectorConversionOutranksEverything) {
    // m_noShaderCTM: the CM shader is deliberately not running so that direct scanout survives.
    // Nothing may reintroduce it, including a forced pass.
    auto inputs                  = forcedFinalPass();
    inputs.monitorDoesNoShaderCM = true;
    inputs.descriptionsNeedCM    = true;

    const auto PASS = chooseColorPass(inputs);
    EXPECT_FALSE(PASS.colorManage);
    EXPECT_FALSE(PASS.applyClientCTM);
}

TEST(ClientCTMRouting, colourManagementBeingOffOutranksEverything) {
    for (const bool ENABLED : {false, true}) {
        auto inputs        = forcedFinalPass();
        inputs.cmEnabled   = ENABLED;
        inputs.cmSupported = !ENABLED;

        const auto PASS = chooseColorPass(inputs);
        EXPECT_FALSE(PASS.colorManage) << "enabled " << ENABLED;
        EXPECT_FALSE(PASS.applyClientCTM) << "enabled " << ENABLED;
    }
}

// ------------------------------------------------------------------------------------------
// The short-circuit that would have swallowed the whole thing.
// ------------------------------------------------------------------------------------------

// SURPRISES.md C8's second half, and the reason "just delete the inHDR() check" was worse than a
// no-op. renderTextureInternal() has a fast path for "this texture is already in the monitor's
// image description, so run the screen shader and blit" - which skips renderToFBInternal() and
// with it every scrap of colour management. The ids are equal on an SDR output and never equal on
// an HDR one, because needsCM() and id-equality are mutually exclusive. So this branch is
// unreachable from any HDR test, and taking it with the connector already at identity does not
// mistint the screen, it turns night light off.
TEST(ClientCTMRouting, theForcedPassIsKeptOffTheScreenShaderShortCircuit) {
    EXPECT_FALSE(blitsStraightToOutput(/* applyFinalShader */ true, /* forceCM */ true, /* descriptionIdsMatch */ true))
        << "the pass carrying the client matrix was diverted to the screen-shader blit, which does no colour management at all";
}

TEST(ClientCTMRouting, theShortCircuitStillFiresWhenThereIsNothingToDo) {
    // The other side of it: with no matrix to carry, this path is a real saving and must survive.
    EXPECT_TRUE(blitsStraightToOutput(true, false, true));

    // And the pre-existing conditions are unchanged.
    EXPECT_FALSE(blitsStraightToOutput(false, false, true)) << "the screen shader is blocked for this frame";
    EXPECT_FALSE(blitsStraightToOutput(true, false, false)) << "the texture is not in the monitor's image description";
}

// ------------------------------------------------------------------------------------------
// Saying out loud what the shader route cannot cover.
// ------------------------------------------------------------------------------------------

// Moving the matrix off the connector moves it off everything the connector covered that the
// compositor does not draw. None of these can be fixed from the renderer, and AGENTS.md forbids
// changing what an existing option does silently, so handleFullscreenSettings() logs whichever
// of them apply. These tests pin the wording to the conditions rather than the prose.
TEST(ClientCTMRouting, nothingIsSaidWhenNothingIsAffected) {
    EXPECT_EQ(describeShaderCTMCaveats({}), "");
}

TEST(ClientCTMRouting, eachCaveatIsNamedWithTheOptionThatCausesIt) {
    // R1: direct scanout bypasses the compositor entirely, so a scanned-out fullscreen surface
    // gets no tint. The connector used to apply it.
    EXPECT_NE(describeShaderCTMCaveats({.scanout = SCANOUT_CAVEAT_ENABLED}).find("render:direct_scanout = enable"), std::string::npos);

    // R2: the other direction of the same trade - scanout is given up so the tint survives.
    EXPECT_NE(describeShaderCTMCaveats({.scanout = SCANOUT_CAVEAT_AUTO}).find("render:direct_scanout = auto"), std::string::npos);

    // R3: the KMS CTM was a CRTC property applied after plane blending, so it reached the cursor
    // plane. A shader cannot: the cursor buffer never enters end().
    EXPECT_NE(describeShaderCTMCaveats({.hardwareCursor = true}).find("cursor"), std::string::npos);

    // R4: the screen shader now runs downstream of the tint instead of upstream of it.
    EXPECT_NE(describeShaderCTMCaveats({.screenShader = true}).find("decoration:screen_shader"), std::string::npos);
}

TEST(ClientCTMRouting, theTwoScanoutModesAreNeverBothReported) {
    // The two are one option's values and pull in opposite directions, so a message naming both
    // would be wrong whichever one is set. This began as an assertion that the function guarded
    // against it, and it failed - correctly. The field was two independent booleans and the
    // function faithfully reported whatever it was handed, with the invariant living only in the
    // caller's ternary. It is an enum now, so the state cannot be built and what is left to check
    // is that each value produces exactly one of the two sentences, and that disable produces none.
    EXPECT_EQ(describeShaderCTMCaveats({.scanout = SCANOUT_CAVEAT_NONE}), "");

    for (const auto MODE : {SCANOUT_CAVEAT_ENABLED, SCANOUT_CAVEAT_AUTO}) {
        const auto ONE = describeShaderCTMCaveats({.scanout = MODE});
        EXPECT_TRUE(ONE.find("= enable") == std::string::npos || ONE.find("= auto") == std::string::npos) << "both direct_scanout modes were reported at once: " << ONE;
        EXPECT_EQ(std::count(ONE.begin(), ONE.end(), ';'), 0) << "one caveat should be one sentence: " << ONE;
    }
}

TEST(ClientCTMRouting, everyApplicableCaveatIsReported) {
    // A user with all of them set has to be told all of them; reporting only the first would be
    // the same silent-change failure in a smaller costume.
    const auto ALL = describeShaderCTMCaveats({
        .scanout        = SCANOUT_CAVEAT_ENABLED,
        .hardwareCursor = true,
        .screenShader   = true,
    });

    EXPECT_NE(ALL.find("render:direct_scanout = enable"), std::string::npos);
    EXPECT_NE(ALL.find("cursor"), std::string::npos);
    EXPECT_NE(ALL.find("decoration:screen_shader"), std::string::npos);
    EXPECT_EQ(std::count(ALL.begin(), ALL.end(), ';'), 2) << "expected three caveats separated by two semicolons: " << ALL;
}

// ------------------------------------------------------------------------------------------
// The three sites together.
// ------------------------------------------------------------------------------------------

// Each function above is correct in isolation and the bug this change exists to fix lives between
// them: the predicate says "shader", the connector is released on the strength of that, and then
// the pass does not run or gets short-circuited away. These walk the whole chain for the two
// output shapes on this machine, and the SDR one is the case that was broken.
namespace {
    // Follows one frame from the routing decision to whether the matrix reaches the shader.
    bool matrixReachesTheShader(bool descriptionsDiffer, bool descriptionIdsMatch, bool hasScreenShader) {
        const bool SHADER_ROUTE = clientCTMBelongsInShader(liveClientMatrix());
        if (!SHADER_ROUTE)
            return false; // the connector keeps it; not this route's problem

        const auto BLIT = chooseFinalBlit({
            .descriptionsDiffer   = descriptionsDiffer,
            .appliesClientCTM     = SHADER_ROUTE,
            .hasFinalScreenShader = hasScreenShader,
            .normalRenderMode     = true,
        });

        if (BLIT.route == FINAL_BLIT_PRIMITIVE)
            return false; // blitted straight out, no shader ran

        // renderTextureInternal() for the pass end() marked.
        if (blitsStraightToOutput(/* applyFinalShader */ true, BLIT.forceCM, descriptionIdsMatch))
            return false; // diverted to the screen-shader blit, which does no colour management

        return chooseColorPass({
                                   .cmEnabled               = true,
                                   .cmSupported             = true,
                                   .monitorDoesNoShaderCM   = false,
                                   .descriptionsNeedCM      = descriptionsDiffer,
                                   .finalMonitorCM          = true,
                                   .forceCM                 = BLIT.forceCM,
                                   .monitorAppliesClientCTM = SHADER_ROUTE,
                               })
            .applyClientCTM;
    }
}

TEST(ClientCTMRouting, theMatrixSurvivesTheWholeChainOnAnSDROutput) {
    // The work buffer is the monitor's own image description, so the descriptions do not differ
    // and their ids are equal - both of the conditions that used to drop the matrix.
    EXPECT_TRUE(matrixReachesTheShader(/* descriptionsDiffer */ false, /* descriptionIdsMatch */ true, /* hasScreenShader */ false));
    EXPECT_TRUE(matrixReachesTheShader(false, true, /* hasScreenShader */ true));
}

TEST(ClientCTMRouting, theMatrixSurvivesTheWholeChainOnAnHDROutput) {
    // Regression cover for the route that already worked: the work buffer is linear and the
    // monitor is PQ, so the descriptions differ and their ids cannot be equal.
    EXPECT_TRUE(matrixReachesTheShader(/* descriptionsDiffer */ true, /* descriptionIdsMatch */ false, /* hasScreenShader */ false));
    EXPECT_TRUE(matrixReachesTheShader(true, false, /* hasScreenShader */ true));
}

// ------------------------------------------------------------------------------------------
// Which producer assembles the capture copy (F-36).
// ------------------------------------------------------------------------------------------

// The defect this section exists for: an HDR output at fully-default SDR settings took the
// end-of-frame copy, which anchors reference white at 255 instead of the shader fork's 235.
// The selector chose by "are SDR overrides active" - a criterion unrelated to what actually
// invalidates the shortcut, which is the anchor not being the identity ramp.
TEST(MirrorProducer, headroomAloneForcesTheFrameRidingMirror) {
    EXPECT_TRUE(mirrorRidesTheFrame({
        .captureActive   = true,
        .captureHeadroom = true,
    }));
}

TEST(MirrorProducer, anSDROutputKeepsTheCopyShortcut) {
    // No headroom: the anchor is the identity ramp and the plain conversion is equivalent, so
    // the cheaper path stays.
    EXPECT_FALSE(mirrorRidesTheFrame({
        .captureActive   = true,
        .captureHeadroom = false,
    }));
}

TEST(MirrorProducer, headroomWithoutCaptureRidesNothing) {
    // Nothing consumes the mirror; producing one would be pure cost.
    EXPECT_FALSE(mirrorRidesTheFrame({
        .captureActive   = false,
        .captureHeadroom = true,
    }));
}

TEST(MirrorProducer, sdrModsKeepTheirPreAnchorBehaviour) {
    EXPECT_TRUE(mirrorRidesTheFrame({.captureActive = true, .sdrModsActive = true, .hdrTransfer = true}));
    EXPECT_TRUE(mirrorRidesTheFrame({.eagerMode = true, .sdrModsActive = true, .hdrTransfer = true}));
    EXPECT_FALSE(mirrorRidesTheFrame({.captureActive = true, .sdrModsActive = true, .hdrTransfer = false}));
    EXPECT_TRUE(mirrorRidesTheFrame({.forcedOn = true}));
}

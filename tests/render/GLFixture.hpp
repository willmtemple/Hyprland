#pragma once

#include <array>
#include <string>
#include <vector>

#include <EGL/egl.h>
#include <GLES3/gl3.h>
#include <gtest/gtest.h>

#include <render/ShaderLoader.hpp>

namespace Render::Test {
    // An RGBA colour as the shaders see it: linear floats, no clamping to [0,1].
    // Values outside that range are meaningful here - an extended-range work buffer holds
    // negative components for colours outside its primaries, and that is exactly what several
    // of these tests are about.
    struct SPixel {
        float r = 0.F, g = 0.F, b = 0.F, a = 1.F;
    };

    // Everything doColorManagement() needs, in the order the shader takes it. Mirrors
    // Render::SCMSettings but is spelled out independently so a change to the renderer's
    // struct cannot silently change what the tests believe they are asserting.
    struct SShaderInvocation {
        int                  sourceTF = 0;
        int                  targetTF = 0;
        std::array<float, 2> srcTFRange{0.F, 1.F};
        std::array<float, 2> dstTFRange{0.F, 1.F};
        std::array<float, 9> convertMatrix{1, 0, 0, 0, 1, 0, 0, 0, 1};
        std::array<float, 9> targetPrimariesXYZ{1, 0, 0, 0, 1, 0, 0, 0, 1};
        float                srcRefLuminance = 0.F;
        float                dstRefLuminance = 0.F;
        float                maxLuminance    = 0.F;
        float                dstMaxLuminance = 0.F;
        // srcBlack, srcPeak, dstBlack, dstPeak as PQ code values. Defaults to the full range so a
        // test that does not care about tone mapping is unaffected.
        std::array<float, 4> eetfParams{0.F, 1.F, 0.F, 1.F};
        // As above, for the capture copy, which always targets SDR.
        // Output reference white in cd/m2 and its landing fraction in the capture range. One
        // pair per output; the fixture defaults to an SDR output's identity ramp.
        std::array<float, 2> mirrorAnchor{80.F, 1.F};
        // 1.0 disables gamut compression, which is what computeCMSettings() sets whenever the
        // source primaries already fit inside the destination's.
        float mirrorGamutKnee = 1.F;
        int   tonemapMode     = 1;
        float sdrSaturation   = 1.F;
        float sdrBrightness   = 1.F;
        float alpha           = 1.F;
        // hyprland-ctm-control-v1's matrix, row-major as passCMUniforms() uploads it. Identity
        // unless a test sets it, so SH_FEAT_CLIENT_CTM is a no-op by default.
        std::array<float, 9> clientCTM{1, 0, 0, 0, 1, 0, 0, 0, 1};
    };

    // A headless GLES 3.0 context over surfaceless EGL, so the real shader sources can be
    // compiled and executed without a display server, a DRM device or a window.
    //
    // Tests skip rather than fail when no EGL device is available: a machine with no GPU and no
    // software rasteriser cannot answer these questions, and reporting that as a failure would
    // train people to ignore the suite. Set LIBGL_ALWAYS_SOFTWARE=1 to force llvmpipe.
    class CGLTestFixture : public ::testing::Test {
      public:
        void SetUp() override;
        void TearDown() override;

        // Runs one fragment shader variant over the given inputs and reads back the results.
        // Each input pixel is an independent invocation; the shader runs at full float
        // precision into an RGBA32F target so readback is not the thing under test.
        std::vector<SPixel> run(Render::ePreparedFragmentShader frag, Render::ShaderFeatureFlags features, const SShaderInvocation& settings, const std::vector<SPixel>& inputs);

        // The second render target, which SH_FEAT_MIRROR writes: the unmodified copy screen
        // sharing and screenshots consume. Populated by the last run() when the feature was set.
        const std::vector<SPixel>& lastMirror() const {
            return m_lastMirror;
        }

        static bool available();

      protected:
        // Compiled and cached per (shader, features) so a test sweeping many inputs does not
        // pay for compilation each time.
        GLuint programFor(Render::ePreparedFragmentShader frag, Render::ShaderFeatureFlags features);

      private:
        void                                                         makeTarget(size_t width);

        std::vector<SPixel>                                          m_lastMirror;

        void*                                                        m_display = nullptr;
        void*                                                        m_context = nullptr;
        GLuint                                                       m_fbo = 0, m_targetTex = 0, m_mirrorTex = 0, m_inputTex = 0, m_vao = 0, m_vbo = 0;
        size_t                                                       m_targetWidth = 0;

        std::map<std::pair<int, Render::ShaderFeatureFlags>, GLuint> m_programs;
        UP<Render::CShaderLoader>                                    m_loader;
    };
}

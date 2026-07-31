#pragma once

#include <array>
#include <glslang/Include/glslang_c_interface.h>
#include <string>
#include <vector>
#include <map>
#include "../helpers/memory/Memory.hpp"

namespace Render {
    enum ePreparedFragmentShaderFeature : uint16_t {
        SH_FEAT_UNKNOWN = 0, // all features just in case

        SH_FEAT_RGBA            = (1 << 0),  // RGBA/RGBX texture sampling
        SH_FEAT_DISCARD         = (1 << 1),  // RGBA/RGBX texture sampling
        SH_FEAT_TINT            = (1 << 2),  // uniforms: tint; condition: applyTint
        SH_FEAT_ROUNDING        = (1 << 3),  // uniforms: radius, roundingPower, topLeft, fullSize; condition: radius > 0
        SH_FEAT_CM              = (1 << 4),  // uniforms: srcTFRange, dstTFRange, srcRefLuminance, convertMatrix; condition: !skipCM
        SH_FEAT_TONEMAP         = (1 << 5),  // uniforms: maxLuminance, dstMaxLuminance, dstRefLuminance; condition: maxLuminance < dstMaxLuminance * 1.01
        SH_FEAT_SDR_MOD         = (1 << 6),  // uniforms: sdrSaturation, sdrBrightnessMultiplier; condition: SDR <-> HDR && (sdrSaturation != 1 || sdrBrightnessMultiplier != 1)
        SH_FEAT_BLUR            = (1 << 7),  // condition: render:use_shader_blur_blend
        SH_FEAT_ICC             = (1 << 8),  //
        SH_FEAT_MIRROR          = (1 << 9),  // condition: mirror or screenshare
        SH_FEAT_MOTION_BLUR     = (1 << 10), // condition: decoration:motion_blur:enabled
        SH_FEAT_BLUR_ALPHA_MASK = (1 << 11), // condition: transformed-window shader blur blend
        SH_FEAT_BLUR_MATTE      = (1 << 12), // condition: transformed-window blur matte
        SH_FEAT_ALT_TONEMAP     = (1 << 13), // condition: tonemapMode == 3
        SH_FEAT_CLIENT_CTM      = (1 << 14), // uniforms: clientCTM; condition: CMonitor::appliesClientCTMInShader() && final monitor CM pass

        // uniforms: targetPrimariesXYZ; condition: SH_FEAT_TONEMAP || SH_FEAT_SDR_MOD
    };

    using ShaderFeatureFlags = uint16_t;

    enum ePreparedFragmentShader : uint8_t {
        SH_FRAG_QUAD = 0,
        SH_FRAG_PASSTHRURGBA,
        SH_FRAG_MATTE,
        SH_FRAG_EXT,
        SH_FRAG_BLUR1,
        SH_FRAG_BLUR2,
        SH_FRAG_BLURPREPARE,
        SH_FRAG_BLURFINISH,
        SH_FRAG_SHADOW,
        SH_FRAG_INNER_GLOW,
        SH_FRAG_SURFACE,
        SH_FRAG_BORDER1,
        SH_FRAG_GLITCH,

        SH_FRAG_LAST,
    };

    // The GLSL sources every shader may #include, and the fragment shader for each
    // ePreparedFragmentShader. Declared here rather than in the renderer because FRAG_SHADERS is
    // indexed by the enum above and must stay in step with it, and because the conformance tests
    // build the same shaders outside the renderer.
    extern const std::vector<std::string>              SHADER_INCLUDES;
    extern const std::array<std::string, SH_FRAG_LAST> FRAG_SHADERS;

    class CShaderLoader {
      public:
        CShaderLoader(const std::vector<std::string> includes, const std::array<std::string, SH_FRAG_LAST>& frags, const std::string shaderPath = "");
        ~CShaderLoader();

        void        include(const std::string& filename);
        std::string process(const std::string& filename);
        std::string process(const std::string& filename, const std::map<std::string, std::string>& defines);

        std::string getVariantSource(ePreparedFragmentShader frag, ShaderFeatureFlags features);

        // The #define block a feature set expands to. Public so that callers building shader
        // sources outside the renderer's variant cache (the conformance tests) get the same
        // block the renderer would, rather than duplicating the flag table.
        static std::string                        getDefines(ShaderFeatureFlags features);

        const std::map<std::string, std::string>& includes();

        std::vector<glsl_include_result_t*>       m_includeResults;

      private:
        std::string loadShader(const std::string& filename);
        std::string processSource(const std::string& source, glslang_stage_t stage = GLSLANG_STAGE_FRAGMENT);

        //
        std::string                                                         m_shaderPath;
        std::array<std::string, SH_FRAG_LAST>                               m_fragFiles;
        std::array<std::map<ShaderFeatureFlags, std::string>, SH_FRAG_LAST> m_fragVariants;
        std::map<std::string, std::string>                                  m_includes;

        std::string                                                         m_overrideDefines;
        glsl_include_callbacks_t                                            m_callbacks;
    };

    inline UP<CShaderLoader> g_pShaderLoader;
}

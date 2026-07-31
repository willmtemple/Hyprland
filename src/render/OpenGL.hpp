#pragma once

#include "../defines.hpp"
#include "../output/Monitor.hpp"
#include "../helpers/Color.hpp"
#include "../helpers/time/Timer.hpp"
#include "../helpers/math/Math.hpp"
#include "../helpers/Format.hpp"
#include "../helpers/DeformableMesh.hpp"
#include "../helpers/sync/SyncTimeline.hpp"
#include <GLES3/gl32.h>
#include <cstdint>
#include <list>
#include <string>
#include <stack>
#include <map>

#include <cairo/cairo.h>

#include "render/SyncFDManager.hpp"
#include "types.hpp"
#include "Shader.hpp"
#include "Texture.hpp"
#include "Framebuffer.hpp"
#include "Renderbuffer.hpp"
#include "../desktop/DesktopTypes.hpp"
#include "pass/Pass.hpp"

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES2/gl2ext.h>
#include <aquamarine/buffer/Buffer.hpp>
#include <hyprutils/os/FileDescriptor.hpp>
#include <hyprgraphics/resource/resources/ImageResource.hpp>

#include "../debug/TracyDefines.hpp"
#include "../protocols/core/Compositor.hpp"
#include "ShaderLoader.hpp"
#include "gl/GLFramebuffer.hpp"
#include "gl/GLRenderbuffer.hpp"
#include "pass/TexPassElement.hpp"

#define GLFB(ifb) dc<CGLFramebuffer*>(ifb.get())

struct gbm_device;
namespace Render {
    class IHyprRenderer;
}
namespace Config {
    class CGradientValueData;
}

namespace Render::GL {

    // ---------------------------------------------------------------------------------------
    // Where a client's colour matrix is applied.
    //
    // hyprland-ctm-control-v1 hands the compositor one 3x3 matrix per output. There are exactly
    // two places it can be applied and they are not equivalent:
    //
    //   * the connector's KMS CTM property, which multiplies the *encoded* scanout signal, and
    //   * the colour management shader, which multiplies light.
    //
    // Exactly one of them may carry it, or the matrix is applied twice. The choice is spread
    // over three files - CMonitor::appliesClientCTMInShader() decides, handleFullscreenSettings()
    // programs the connector on the strength of that decision, and end() has to make a shader
    // pass exist for it to land in - so the decisions themselves live here, free of monitor, GL
    // and config state, where they can be tested. The callers gather the state and act on the
    // answer; these functions only answer.
    //
    // The reason this is worth separating out: on a plain SDR output the final colour management
    // pass does not otherwise run at all (the work buffer already carries the monitor's own image
    // description, so there is nothing to convert), and the short-circuit in renderTextureInternal
    // skips renderToFBInternal entirely for the same reason. Getting either wrong does not tint
    // the screen slightly incorrectly - it turns night light off while the connector sits at
    // identity. See SURPRISES.md C8.
    // ---------------------------------------------------------------------------------------

    struct SClientCTMRouting {
        bool matrixIsIdentity = true;  // no client matrix, or one that does nothing
        // set_ctm_for_output_precise declares its elements linear light in BT.709, which is the
        // only thing the shader route can correctly apply. A matrix from the original request
        // has no defined space and its clients calibrated against the connector, so it keeps the
        // connector no matter what else is true.
        bool linearSemantics  = false;
        bool cmEnabled        = false; // render:cm_enabled
        bool cmSupported      = false; // the colour management shaders compiled
        bool noShaderCM       = false; // CMonitor::m_noShaderCTM: the connector carries a conversion
        bool iccProfile       = false; // the output's conversion is a 3D LUT, with no linear stage
    };

    // True when the shader owns the matrix and the connector must be left at identity.
    bool clientCTMBelongsInShader(const SClientCTMRouting& routing);

    // ---------------------------------------------------------------------------------------
    // Which producer assembles the capture copy. Two exist: the mirror texture riding the
    // frame as a second render target, written by the anchored USE_MIRROR shader fork, and
    // saveBufferForMirror()'s end-of-frame render of the work buffer through the ordinary CM
    // path. The copy is only equivalent when the capture anchor is the identity ramp; on an
    // output with headroom the anchored encode always differs from a plain conversion, and
    // taking the shortcut there shipped reference white at 255 instead of 235 (F-36). The
    // selector went untested while both producers were: the shader was proven right and the
    // code deciding whether it runs was not, which is the dead-code-conjugation failure one
    // level up.
    // ---------------------------------------------------------------------------------------

    struct SMirrorProducer {
        bool forcedOn         = false; // render:keep_unmodified_copy == 1
        bool eagerMode        = false; // render:keep_unmodified_copy == 2
        bool captureActive    = false; // a screenshare/mirror consumer exists
        bool captureHeadroom  = false; // the capture anchor is not the identity ramp
        bool sdrModsActive    = false; // sdrbrightness/saturation/luminance overrides in effect
        bool hdrTransfer      = false; // output TF is PQ or HLG (the mods path's precondition)
    };

    // True: the mirror rides the frame (MRT, anchored). False: the end-of-frame copy is
    // permitted, which is only sound when a plain conversion equals the anchored one.
    bool mirrorRidesTheFrame(const SMirrorProducer& p);

    enum eFinalBlit : uint8_t {
        FINAL_BLIT_PRIMITIVE = 0, // straight blit, no shader at all
        FINAL_BLIT_SINGLE,        // one pass into the output
        FINAL_BLIT_TWO_PASS,      // convert into a work buffer, then run the screen shader on it
    };

    struct SFinalBlitInputs {
        bool descriptionsDiffer   = false; // work buffer is not already in the monitor's description
        bool appliesClientCTM     = false; // clientCTMBelongsInShader() said yes for this monitor
        bool hasFinalScreenShader = false; // decoration:screen_shader, or the crash glitch shader
        bool normalRenderMode     = true;  // false while rendering into a capture buffer
    };

    struct SFinalBlit {
        eFinalBlit route = FINAL_BLIT_PRIMITIVE;
        // Marks the one pass that owns the client matrix. Also keeps that pass off the
        // screen-shader short-circuit below, which would otherwise skip all colour management.
        bool forceCM = false;
    };

    // What end() does with the composited work buffer.
    SFinalBlit chooseFinalBlit(const SFinalBlitInputs& inputs);

    struct SColorPassInputs {
        bool cmEnabled               = false; // render:cm_enabled
        bool cmSupported             = false;
        bool monitorDoesNoShaderCM   = false; // CMonitor::doesNoShaderCM()
        bool descriptionsNeedCM      = false; // source->needsCM(target)
        bool finalMonitorCM          = false; // this draw is the work buffer -> monitor pass
        bool forceCM                 = false; // SFinalBlit::forceCM, as set by end()
        bool monitorAppliesClientCTM = false;
    };

    struct SColorPass {
        bool colorManage    = false; // run doColorManagement() at all
        bool applyClientCTM = false;
    };

    // What one draw call does about colour, in renderToFBInternal().
    SColorPass chooseColorPass(const SColorPassInputs& inputs);

    // renderTextureInternal()'s "the texture is already in the monitor's description, so just run
    // the screen shader and blit" path. It bypasses renderToFBInternal() and with it every scrap
    // of colour management, which is correct only when there is nothing left to do.
    bool blitsStraightToOutput(bool applyFinalShader, bool forceCM, bool descriptionIdsMatch);

    // render:direct_scanout's two non-disabled values pull in opposite directions once the shader
    // owns the matrix, and they are one option, so they are one field: two independent booleans
    // would admit a state the caller cannot produce and a message that names both.
    enum eScanoutCaveat : uint8_t {
        SCANOUT_CAVEAT_NONE = 0, // = disable, so nothing bypasses the compositor
        SCANOUT_CAVEAT_ENABLED,  // = enable: scanout wins and a scanned-out surface loses the tint
        SCANOUT_CAVEAT_AUTO,     // = auto: the tint wins and scanout is given up while it is set
    };

    // Things the shader route cannot cover that the connector's CTM did. Each is a real change
    // to what an existing option does, so each has to be said out loud rather than discovered.
    struct SShaderCTMCaveats {
        eScanoutCaveat scanout        = SCANOUT_CAVEAT_NONE;
        bool           hardwareCursor = false; // the cursor is on a plane the compositor does not draw
        bool           screenShader   = false; // decoration:screen_shader is set
    };

    // One sentence per applicable caveat, semicolon separated. Empty when there are none.
    std::string describeShaderCTMCaveats(const SShaderCTMCaveats& caveats);

    struct SVertex {
        float x, y; // position
        float u, v; // uv
    };

    constexpr std::array<SVertex, 4> fullVerts = {{
        {0.0f, 0.0f, 0.0f, 0.0f}, // top-left
        {0.0f, 1.0f, 0.0f, 1.0f}, // bottom-left
        {1.0f, 0.0f, 1.0f, 0.0f}, // top-right
        {1.0f, 1.0f, 1.0f, 1.0f}, // bottom-right
    }};

    inline const float               fanVertsFull[] = {-1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f};

    enum eMonitorRenderFBs : uint8_t {
        FB_MONITOR_RENDER_MAIN    = 0,
        FB_MONITOR_RENDER_CURRENT = 1,
        FB_MONITOR_RENDER_OUT     = 2,
    };

    enum eMonitorExtraRenderFBs : uint8_t {
        FB_MONITOR_RENDER_EXTRA_OFFLOAD = 0,
        FB_MONITOR_RENDER_EXTRA_MIRROR,
        FB_MONITOR_RENDER_EXTRA_MIRROR_SWAP,
        FB_MONITOR_RENDER_EXTRA_OFF_MAIN,
        FB_MONITOR_RENDER_EXTRA_MONITOR_MIRROR,
        FB_MONITOR_RENDER_EXTRA_BLUR,
    };

    struct SFragShaderDesc {
        Render::ePreparedFragmentShader id;
        const char*                     file;
    };

    struct SPreparedShaders {
        std::string                                                                         TEXVERTSRC;
        std::string                                                                         TEXVERTSRC320;
        std::array<std::map<Render::ShaderFeatureFlags, SP<CShader>>, Render::SH_FRAG_LAST> fragVariants;
    };

    struct SCurrentRenderData {
        PHLMONITORREF            pMonitor;
        Mat3x3                   projection;
        Mat3x3                   savedProjection;
        Mat3x3                   monitorProjection;

        SP<IFramebuffer>         currentFB = nullptr; // current rendering to
        SP<IFramebuffer>         mainFB    = nullptr; // main to render to
        SP<IFramebuffer>         outFB     = nullptr; // out to render to (if offloaded, etc)

        CRegion                  damage;
        CRegion                  finalDamage; // damage used for final off -> main

        Render::SRenderModifData renderModif;
        float                    mouseZoomFactor            = 1.f;
        bool                     mouseZoomUseMouse          = true; // true by default
        bool                     useNearestNeighbor         = false;
        bool                     blockScreenShader          = false;
        bool                     simplePass                 = false;
        bool                     transformDamage            = true;
        bool                     noSimplify                 = false;
        bool                     renderingTransformedSource = false;

        Vector2D                 primarySurfaceUVTopLeft     = Vector2D(-1, -1);
        Vector2D                 primarySurfaceUVBottomRight = Vector2D(-1, -1);

        CBox                     clipBox = {}; // scaled coordinates
        CRegion                  clipRegion;

        uint32_t                 discardMode    = DISCARD_OPAQUE;
        float                    discardOpacity = 0.f;

        PHLLSREF                 currentLS;
        PHLWINDOWREF             currentWindow;
        WP<CWLSurfaceResource>   surface;
    };

    class CEGLSync : public ISyncFDManager {
      public:
        static UP<CEGLSync> create();
        ~CEGLSync() override;

        bool isValid() override;

      private:
        CEGLSync() : ISyncFDManager() {};

        EGLSyncKHR m_sync = EGL_NO_SYNC_KHR;

        friend class CHyprOpenGLImpl;
    };

    class CHyprOpenGLImpl {
      public:
        CHyprOpenGLImpl();
        ~CHyprOpenGLImpl();

        struct SRectRenderData {
            const CRegion* damage        = nullptr;
            int            round         = 0;
            float          roundingPower = 2.F;
            bool           blur          = false;
            float          blurA         = 1.F;
            bool           xray          = false;
        };

        struct STextureRenderData {
            bool                   blur           = false;
            bool                   forceBlurBlend = false;
            float                  blurA = 1.F, overallA = 1.F;
            bool                   blockBlurOptimization = false;
            SP<ITexture>           blurredBG;
            SP<ITexture>           blurAlphaMatte;

            const CRegion*         damage        = nullptr;
            SP<CWLSurfaceResource> surface       = nullptr;
            float                  a             = 1.F;
            int                    round         = 0;
            float                  roundingPower = 2.F;
            bool                   discardActive = false;
            bool                   allowCustomUV = false;
            bool                   allowDim      = true;
            bool                   noAA          = false; // unused
            uint8_t                wrapX = WRAP_CLAMP_TO_EDGE, wrapY = WRAP_CLAMP_TO_EDGE;
            bool                   cmBackToSRGB   = false;
            bool                   finalMonitorCM = false;
            // Take the colour management path even when the source and destination image
            // descriptions match, and never short-circuit to the final screen shader. Set by
            // end() for the pass that has to carry a client's CTM: on an SDR output the work
            // buffer is usually already in the monitor's description, so nothing else would make
            // the pass run and the matrix would be silently dropped.
            bool            forceCM = false;

            uint8_t         discardMode    = DISCARD_OPAQUE;
            float           discardOpacity = 0.f;

            CRegion         clipRegion;
            PHLLSREF        currentLS;

            Vector2D        primarySurfaceUVTopLeft     = Vector2D(-1, -1);
            Vector2D        primarySurfaceUVBottomRight = Vector2D(-1, -1);

            SMotionBlurData motionBlur;
        };

        struct SBorderRenderData {
            int   round         = 0;
            float roundingPower = 2.F;
            int   borderSize    = 1;
            float a             = 1.0;
            int   outerRound    = -1; /* use round */
        };

        void makeEGLCurrent();
        void begin(PHLMONITOR, const CRegion& damage, SP<IFramebuffer> fb = nullptr, std::optional<CRegion> finalDamage = {});
        void beginSimple(PHLMONITOR, const CRegion& damage, SP<IRenderbuffer> rb = nullptr, SP<IFramebuffer> fb = nullptr);
        void end();

        void renderRect(const CBox&, const CHyprColor&, SRectRenderData data);
        void renderTexture(SP<ITexture>, const CBox&, STextureRenderData data);
        void renderTextureMesh(SP<ITexture>, const CBox&, const std::vector<SMeshRenderVertex>& vertices, STextureRenderData data);
        void renderRoundedShadow(const CBox&, int round, float roundingPower, int range, const Config::CGradientValueData& color, float a = 1.0);
        void renderRoundedShadow(const CBox&, int round, float roundingPower, int range, const Config::CGradientValueData& grad1, const Config::CGradientValueData& grad2,
                                 float lerp, float a = 1.0);
        void renderInnerGlow(const CBox&, int round, float roundingPower, int range, const Config::CGradientValueData& color, int glowPower, float a = 1.0);
        void renderInnerGlow(const CBox&, int round, float roundingPower, int range, const Config::CGradientValueData& grad1, const Config::CGradientValueData& grad2, float lerp,
                             int glowPower, float a = 1.0);
        void renderBorder(const CBox&, const Config::CGradientValueData&, SBorderRenderData data);
        void renderBorder(const CBox&, const Config::CGradientValueData&, const Config::CGradientValueData&, float lerp, SBorderRenderData data);
        void renderTextureMatte(SP<ITexture> tex, const CBox& pBox, SP<IFramebuffer> matte);
        void renderTexturePrimitive(SP<ITexture> tex, const CBox& box);

        void setViewport(GLint x, GLint y, GLsizei width, GLsizei height);
        void setCapStatus(int cap, bool status);

        void blend(bool enabled);

        void scissor(const CBox&, bool transform = true);
        void scissor(const pixman_box32*, bool transform = true);
        void scissor(const int x, const int y, const int w, const int h, bool transform = true);

        void destroyMonitorResources(PHLMONITORREF);

        void preRender(PHLMONITOR);

        bool saveBufferForMirror(const CBox&);

        void applyScreenShader(const std::string& path);

        void renderOffToMain(SP<IFramebuffer> off);

        std::vector<SDRMFormat>                   getDRMFormats();
        std::vector<uint64_t>                     getDRMFormatModifiers(DRMFormat format);
        EGLImageKHR                               createEGLImage(const Aquamarine::SDMABUFAttrs& attrs);

        bool                                      initShaders(const std::string& path = "");

        WP<CShader>                               useShader(WP<CShader> prog);

        bool                                      explicitSyncSupported();
        WP<CShader>                               getShaderVariant(Render::ePreparedFragmentShader frag, Render::ShaderFeatureFlags features = 0);

        bool                                      m_shadersInitialized = false;
        SP<SPreparedShaders>                      m_shaders;

        Hyprutils::OS::CFileDescriptor            m_gbmFD;
        gbm_device*                               m_gbmDevice  = nullptr;
        EGLContext                                m_eglContext = nullptr;
        EGLDisplay                                m_eglDisplay = nullptr;
        EGLDeviceEXT                              m_eglDevice  = nullptr;

        std::map<PHLMONITORREF, SP<IFramebuffer>> m_monitorBGFBs;

        struct {
            PFNGLEGLIMAGETARGETRENDERBUFFERSTORAGEOESPROC glEGLImageTargetRenderbufferStorageOES = nullptr;
            PFNGLEGLIMAGETARGETTEXTURE2DOESPROC           glEGLImageTargetTexture2DOES           = nullptr;
            PFNEGLCREATEIMAGEKHRPROC                      eglCreateImageKHR                      = nullptr;
            PFNEGLDESTROYIMAGEKHRPROC                     eglDestroyImageKHR                     = nullptr;
            PFNEGLQUERYDMABUFFORMATSEXTPROC               eglQueryDmaBufFormatsEXT               = nullptr;
            PFNEGLQUERYDMABUFMODIFIERSEXTPROC             eglQueryDmaBufModifiersEXT             = nullptr;
            PFNEGLGETPLATFORMDISPLAYEXTPROC               eglGetPlatformDisplayEXT               = nullptr;
            PFNEGLDEBUGMESSAGECONTROLKHRPROC              eglDebugMessageControlKHR              = nullptr;
            PFNEGLQUERYDEVICESEXTPROC                     eglQueryDevicesEXT                     = nullptr;
            PFNEGLQUERYDEVICESTRINGEXTPROC                eglQueryDeviceStringEXT                = nullptr;
            PFNEGLQUERYDISPLAYATTRIBEXTPROC               eglQueryDisplayAttribEXT               = nullptr;
            PFNEGLCREATESYNCKHRPROC                       eglCreateSyncKHR                       = nullptr;
            PFNEGLDESTROYSYNCKHRPROC                      eglDestroySyncKHR                      = nullptr;
            PFNEGLDUPNATIVEFENCEFDANDROIDPROC             eglDupNativeFenceFDANDROID             = nullptr;
            PFNEGLWAITSYNCKHRPROC                         eglWaitSyncKHR                         = nullptr;
        } m_proc;

        struct {
            bool EXT_read_format_bgra               = false;
            bool EXT_image_dma_buf_import           = false;
            bool EXT_image_dma_buf_import_modifiers = false;
            bool KHR_context_flush_control          = false;
            bool KHR_display_reference              = false;
            bool IMG_context_priority               = false;
            bool EXT_create_context_robustness      = false;
            bool EGL_ANDROID_native_fence_sync_ext  = false;
        } m_exts;

        enum eEGLContextVersion : uint8_t {
            EGL_CONTEXT_GLES_2_0 = 0,
            EGL_CONTEXT_GLES_3_0,
            EGL_CONTEXT_GLES_3_2,
        };

        eEGLContextVersion m_eglContextVersion = EGL_CONTEXT_GLES_3_2;

        // Whether the colour management shaders were built. Read outside the renderer by
        // CMonitor::appliesClientCTMInShader(), which has to know whether a CM pass exists at all
        // before it can hand the client CTM to it.
        bool cmSupported() const {
            return m_cmSupported;
        }

        enum eCachedCapStatus : uint8_t {
            CAP_STATUS_BLEND = 0,
            CAP_STATUS_SCISSOR_TEST,
            CAP_STATUS_STENCIL_TEST,
            CAP_STATUS_END
        };

      private:
        struct {
            GLint   x      = 0;
            GLint   y      = 0;
            GLsizei width  = 0;
            GLsizei height = 0;
        } m_lastViewport;

        std::array<bool, CAP_STATUS_END> m_capStatus = {};

        std::vector<SDRMFormat>          m_drmFormats;
        bool                             m_hasModifiers = false;

        int                              m_drmFD = -1;
        std::string                      m_extensions;

        bool                             m_fakeFrame            = false;
        bool                             m_applyFinalShader     = false;
        bool                             m_blend                = false;
        bool                             m_offloadedFramebuffer = false;
        bool                             m_cmSupported          = true;

        SP<CShader>                      m_finalScreenShader;
        GLuint                           m_currentProgram;

        void                             initDRMFormats();
        void                             initEGL(bool gbm);
        EGLDeviceEXT                     eglDeviceFromDRMFD(int drmFD);

        // for the final shader
        std::array<CTimer, POINTER_PRESSED_HISTORY_LENGTH>   m_pressedHistoryTimers    = {};
        std::array<Vector2D, POINTER_PRESSED_HISTORY_LENGTH> m_pressedHistoryPositions = {};
        GLint                                                m_pressedHistoryKilled    = 0;
        GLint                                                m_pressedHistoryTouched   = 0;

        //
        std::optional<std::vector<uint64_t>> getModsForFormat(EGLint format);

        // returns the out FB, can be either Mirror or MirrorSwap
        SP<IFramebuffer> blurFramebufferWithDamage(float a, CRegion* damage, CGLFramebuffer& source);

        void             passCMUniforms(WP<CShader>, const NColorManagement::PImageDescription imageDescription, const NColorManagement::PImageDescription targetImageDescription,
                                        bool modifySDR, float sdrMinLuminance, int sdrMaxLuminance, const SCMSettings& settings);
        void             passCMUniforms(WP<CShader>, const NColorManagement::PImageDescription imageDescription, const NColorManagement::PImageDescription targetImageDescription,
                                        bool modifySDR = false, float sdrMinLuminance = -1.0f, int sdrMaxLuminance = -1);
        void             passCMUniforms(WP<CShader>, const NColorManagement::PImageDescription imageDescription);
        void             passCMUniforms(WP<CShader>, const NColorManagement::PImageDescription imageDescription, const SCMSettings& settings);
        void             renderRectInternal(const CBox&, const CHyprColor&, const SRectRenderData& data);
        void             renderRectWithBlurInternal(const CBox&, const CHyprColor&, const SRectRenderData& data);
        void             renderRectWithDamageInternal(const CBox&, const CHyprColor&, const SRectRenderData& data);
        WP<CShader>      renderToOutputInternal();
        WP<CShader>      renderToFBInternal(SP<ITexture> tex, const STextureRenderData& data, eTextureType texType, const CBox& newBox);
        void             renderTextureInternal(SP<ITexture>, const CBox&, const STextureRenderData& data);
        void             renderTextureWithBlurInternal(SP<ITexture>, const CBox&, const STextureRenderData& data);

        friend class IHyprRenderer;
        friend class CHyprGLRenderer;
        friend class CGLElementRenderer;
        friend class CTexPassElement;
        friend class CPreBlurElement;
        friend class CSurfacePassElement;
    };

    inline UP<CHyprOpenGLImpl> g_pHyprOpenGL;
}

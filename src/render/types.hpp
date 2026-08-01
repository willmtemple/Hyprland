#pragma once

#include "Framebuffer.hpp"
#include "../desktop/DesktopTypes.hpp"
#include "../helpers/cm/ColorManagement.hpp"
#include "../protocols/core/Compositor.hpp"
#include <hyprgraphics/color/Color.hpp>
#include <hyprutils/math/Box.hpp>
#include <hyprutils/math/Mat3x3.hpp>
#include <hyprutils/math/Region.hpp>
#include <hyprutils/math/Vector2D.hpp>

namespace Render {
    const std::vector<const char*> ASSET_PATHS = {
#ifdef DATAROOTDIR
        DATAROOTDIR,
#endif
        "/usr/share",
        "/usr/local/share",
    };

    enum eDamageTrackingModes : int8_t {
        DAMAGE_TRACKING_INVALID = -1,
        DAMAGE_TRACKING_NONE    = 0,
        DAMAGE_TRACKING_MONITOR,
        DAMAGE_TRACKING_FULL,
    };

    enum eRenderPassMode : uint8_t {
        RENDER_PASS_ALL = 0,
        RENDER_PASS_MAIN,
        RENDER_PASS_POPUP
    };

    enum eRenderMode : uint8_t {
        RENDER_MODE_NORMAL              = 0,
        RENDER_MODE_FULL_FAKE           = 1,
        RENDER_MODE_TO_BUFFER           = 2,
        RENDER_MODE_TO_BUFFER_READ_ONLY = 3,
    };

    struct SRenderWorkspaceUntilData {
        PHLLS     ls;
        PHLWINDOW w;
    };

    enum eRenderProjectionType : uint8_t {
        RPT_MONITOR,
        RPT_MIRROR,
        RPT_FB,
        RPT_EXPORT,
    };

    struct SRenderModifData {
        enum eRenderModifType : uint8_t {
            RMOD_TYPE_SCALE,        /* scale by a float */
            RMOD_TYPE_SCALECENTER,  /* scale by a float from the center */
            RMOD_TYPE_TRANSLATE,    /* translate by a Vector2D */
            RMOD_TYPE_ROTATE,       /* rotate by a float in rad from top left */
            RMOD_TYPE_ROTATECENTER, /* rotate by a float in rad from center */
        };

        std::vector<std::pair<eRenderModifType, std::any>> modifs;

        void                                               applyToBox(Hyprutils::Math::CBox& box);
        void                                               applyToRegion(Hyprutils::Math::CRegion& rg);
        float                                              combinedScale();

        bool                                               enabled = true;
    };

    struct SRenderData {
        // can be private
        Hyprutils::Math::Mat3x3 targetProjection;

        // ----------------------

        // used by public
        Hyprutils::Math::Vector2D fbSize = {-1, -1};
        PHLMONITORREF             pMonitor;

        eRenderProjectionType     projectionType = RPT_MONITOR;

        SP<IFramebuffer>          currentFB = nullptr; // current rendering to
        SP<IFramebuffer>          mainFB    = nullptr; // main to render to
        // Whether this frame's capture copy is being written by the mirror render target. Decided
        // once in begin() and consumed in end(); re-evaluating there could disagree mid-frame.
        bool                      mirrorRodeThisFrame = false;
        SP<IFramebuffer>          outFB     = nullptr; // out to render to (if offloaded, etc)

        CRegion                   damage;
        CRegion                   finalDamage; // damage used for final off -> main

        SRenderModifData          renderModif;
        float                     mouseZoomFactor    = 1.f;
        bool                      mouseZoomUseMouse  = true; // true by default
        bool                      useNearestNeighbor = false;
        bool                      blockScreenShader  = false;

        Vector2D                  primarySurfaceUVTopLeft     = Vector2D(-1, -1);
        Vector2D                  primarySurfaceUVBottomRight = Vector2D(-1, -1);

        // TODO remove and pass directly
        CBox                   clipBox = {}; // scaled coordinates
        PHLWINDOWREF           currentWindow;
        WP<CWLSurfaceResource> surface;

        bool                   transformDamage            = true;
        bool                   noSimplify                 = false;
        bool                   renderingTransformedSource = false;
    };

    struct STFRange {
        float min = 0;
        float max = 80;
    };

    struct SCMSettings {
        NColorManagement::eTransferFunction  sourceTF = NColorManagement::CM_TRANSFER_FUNCTION_GAMMA22;
        NColorManagement::eTransferFunction  targetTF = NColorManagement::CM_TRANSFER_FUNCTION_GAMMA22;
        STFRange                             srcTFRange;
        STFRange                             dstTFRange;
        std::array<std::array<double, 3>, 3> convertMatrix;

        bool                                 needsTonemap    = false;
        int                                  tonemapMode     = 1; // 1 - default, 2 - clamp, 3 - limited
        float                                maxLuminance    = 80;
        float                                dstMaxLuminance = 80;
        std::array<std::array<double, 3>, 3> dstPrimaries2XYZ;
        // Source black, source peak, display black, display peak - as PQ code values, which is
        // the space the BT.2390 EETF operates in. Precomputed here because they are constant per
        // draw call and deriving them in the shader would cost eight pow() per fragment.
        std::array<float, 4> eetfParams = {0.F, 1.F, 0.F, 1.F};
        // The capture copy's anchor: the output's reference white in cd/m2 and the fraction of
        // the capture range it lands at (the roll-off knee). Derived from the output alone,
        // identical for every surface - per-source curves are what made equal light capture
        // unequally (F-34).
        std::array<float, 2> mirrorAnchor = {80.F, 1.F};
        // Where gamut compression starts for the capture copy, as a fraction of the distance to
        // the gamut boundary. 1.0 disables it, which is the case whenever the source primaries
        // already fit inside the destination's and nothing can fall outside.
        float mirrorGamutKnee         = 1.F;
        bool  needsSDRmod             = false;
        float sdrSaturation           = 1.0;
        float sdrBrightnessMultiplier = 1.0;

        // hyprland-ctm-control-v1's matrix, to be applied in linear light by the shader instead
        // of by the connector's KMS CTM property - see F-13 and CMonitor::appliesClientCTMInShader.
        //
        // Not filled in by computeCMSettings(): unlike everything above it, this does not follow
        // from the source and destination image descriptions, and getCMSettings() caches its
        // results keyed on those alone. It is set at the final monitor CM pass, on the returned
        // copy, so a client changing its matrix cannot be served a stale cache entry.
        bool                                 needsClientCTM = false;
        std::array<std::array<double, 3>, 3> clientCTM      = {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    };
}

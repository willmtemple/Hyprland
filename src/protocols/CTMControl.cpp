#include "CTMControl.hpp"
#include "../Compositor.hpp"
#include "../render/Renderer.hpp"
#include "core/Output.hpp"
#include "../config/ConfigValue.hpp"
#include "../config/shared/animation/AnimationTree.hpp"
#include "animation/AnimationManager.hpp"
#include "../output/Monitor.hpp"
#include "../helpers/MiscFunctions.hpp"
#include "../state/MonitorState.hpp"
#include <cmath>

CHyprlandCTMControlResource::CHyprlandCTMControlResource(UP<CHyprlandCtmControlManagerV1>&& resource_) : m_resource(std::move(resource_)) {
    if UNLIKELY (!good())
        return;

    m_resource->setDestroy([this](CHyprlandCtmControlManagerV1* pMgr) { PROTO::ctm->destroyResource(this); });
    m_resource->setOnDestroy([this](CHyprlandCtmControlManagerV1* pMgr) { PROTO::ctm->destroyResource(this); });

    m_resource->setSetCtmForOutput([this](CHyprlandCtmControlManagerV1* r, wl_resource* output, wl_fixed_t mat0, wl_fixed_t mat1, wl_fixed_t mat2, wl_fixed_t mat3, wl_fixed_t mat4,
                                          wl_fixed_t mat5, wl_fixed_t mat6, wl_fixed_t mat7, wl_fixed_t mat8) {
        // A blocked manager is ignored silently, so this precedes validation: posting a protocol
        // error would not be silent.
        if (m_blocked)
            return;

        // Version 1 and 2 semantics, kept exactly as specified: elements are [0, inf) and
        // anything else is a protocol error. The restriction is why version 3 exists, but this
        // request's contract does not change - see setSetCtmForOutputPrecise below.
        const std::array<float, 9> MAT = {wl_fixed_to_double(mat0), wl_fixed_to_double(mat1), wl_fixed_to_double(mat2), wl_fixed_to_double(mat3), wl_fixed_to_double(mat4),
                                          wl_fixed_to_double(mat5), wl_fixed_to_double(mat6), wl_fixed_to_double(mat7), wl_fixed_to_double(mat8)};

        for (const auto& el : MAT) {
            if (!std::isfinite(el) || el < 0.F) {
                m_resource->error(HYPRLAND_CTM_CONTROL_MANAGER_V1_ERROR_INVALID_MATRIX, "a matrix component was invalid");
                return;
            }
        }

        storeCTM(output, MAT, false);
    });

    m_resource->setSetCtmForOutputPrecise([this](CHyprlandCtmControlManagerV1* r, wl_resource* output, int32_t mat0, int32_t mat1, int32_t mat2, int32_t mat3, int32_t mat4,
                                                 int32_t mat5, int32_t mat6, int32_t mat7, int32_t mat8) {
        if (m_blocked)
            return;

        // Version 3. Elements arrive as the value times 1e6, and may be negative.
        //
        // A colour transform that is more than a per-channel gain has negative off-diagonal
        // terms: a chromatic adaptation expressed in RGB - which is what a night light actually
        // is - carries them, as does any conversion between primaries. drm_color_ctm is
        // sign-magnitude precisely so that it can carry them, and the animation lerps all nine
        // elements without caring about sign, so nothing below this point needed changing.
        constexpr float            SCALE = 1e-6F;

        const std::array<float, 9> MAT = {sc<float>(mat0) * SCALE, sc<float>(mat1) * SCALE, sc<float>(mat2) * SCALE, sc<float>(mat3) * SCALE, sc<float>(mat4) * SCALE,
                                          sc<float>(mat5) * SCALE, sc<float>(mat6) * SCALE, sc<float>(mat7) * SCALE, sc<float>(mat8) * SCALE};

        // A sanity bound against garbage rather than a colorimetric limit; real transforms stay
        // well inside it, BT.2020 to BT.709 peaking at about 1.7.
        constexpr float MAX_COMPONENT = 16.F;
        for (const auto& el : MAT) {
            if (!std::isfinite(el) || std::abs(el) > MAX_COMPONENT) {
                m_resource->error(HYPRLAND_CTM_CONTROL_MANAGER_V1_ERROR_INVALID_MATRIX, "a matrix component was invalid");
                return;
            }
        }

        storeCTM(output, MAT, true);
    });

    m_resource->setCommit([this](CHyprlandCtmControlManagerV1* r) {
        if (m_blocked)
            return;

        LOGM(Log::DEBUG, "Committing ctms to outputs");

        for (auto& m : State::monitorState()->monitors()) {
            if (!m_ctms.contains(m->m_name)) {
                PROTO::ctm->setCTM(m, Mat3x3::identity(), false);
                continue;
            }

            const auto& STORED = m_ctms.at(m->m_name);
            PROTO::ctm->setCTM(m, STORED.mat, STORED.linearBT709);
        }
    });
}

// Shared tail of both set_ctm_for_output requests: everything after validation, which is the same
// for either encoding.
void CHyprlandCTMControlResource::storeCTM(wl_resource* output, const std::array<float, 9>& mat, bool linearBT709) {
    if (m_blocked)
        return;

    const auto OUTPUTRESOURCE = CWLOutputResource::fromResource(output);

    if UNLIKELY (!OUTPUTRESOURCE)
        return; // ?!

    const auto PMONITOR = OUTPUTRESOURCE->m_monitor.lock();

    if UNLIKELY (!PMONITOR)
        return; // ?!?!

    m_ctms[PMONITOR->m_name] = {.mat = mat, .linearBT709 = linearBT709};

    LOGM(Log::DEBUG, "CTM set for output {} ({}): {}", PMONITOR->m_name, linearBT709 ? "linear bt709" : "legacy", m_ctms.at(PMONITOR->m_name).mat.toString());
}

void CHyprlandCTMControlResource::block() {
    m_blocked = true;

    if (m_resource->version() >= 2)
        m_resource->sendBlocked();
}

CHyprlandCTMControlResource::~CHyprlandCTMControlResource() {
    if (m_blocked)
        return;

    for (auto& m : State::monitorState()->monitors()) {
        PROTO::ctm->setCTM(m, Mat3x3::identity(), false);
    }
}

bool CHyprlandCTMControlResource::good() {
    return m_resource->resource();
}

CHyprlandCTMControlProtocol::CHyprlandCTMControlProtocol(const wl_interface* iface, const int& ver, const std::string& name) : IWaylandProtocol(iface, ver, name) {
    ;
}

void CHyprlandCTMControlProtocol::bindManager(wl_client* client, void* data, uint32_t ver, uint32_t id) {
    const auto& RESOURCE = m_managers.emplace_back(makeUnique<CHyprlandCTMControlResource>(makeUnique<CHyprlandCtmControlManagerV1>(client, ver, id)));

    if UNLIKELY (!RESOURCE->good()) {
        wl_client_post_no_memory(client);
        m_managers.pop_back();
        return;
    }

    if (m_manager)
        RESOURCE->block();
    else
        m_manager = RESOURCE;

    LOGM(Log::DEBUG, "New CTM Manager at 0x{:x}", (uintptr_t)RESOURCE.get());
}

void CHyprlandCTMControlProtocol::destroyResource(CHyprlandCTMControlResource* res) {
    std::erase_if(m_managers, [&](const auto& other) { return other.get() == res; });
}

bool CHyprlandCTMControlProtocol::isCTMAnimationEnabled() {
    static auto PENABLEANIM = CConfigValue<Config::INTEGER>("render:ctm_animation");

    if (*PENABLEANIM == 2 /* auto */) {
        if (!g_pHyprRenderer->isNvidia())
            return true;
        // CTM animations are bugged on versions below.
        return isNvidiaDriverVersionAtLeast(575);
    }
    return *PENABLEANIM;
}

CHyprlandCTMControlProtocol::SCTMData::SCTMData() {
    Animation::mgr()->createAnimation(0.f, progress, Config::animationTree()->getAnimationPropertyConfig("__internal_fadeCTM"), AVARDAMAGE_NONE);
}

void CHyprlandCTMControlProtocol::setCTM(PHLMONITOR monitor, const Mat3x3& ctm, bool linearBT709) {
    if (!isCTMAnimationEnabled()) {
        monitor->setCTM(ctm, linearBT709);
        return;
    }

    std::erase_if(m_ctmDatas, [](const auto& el) { return !el.first; });

    if (!m_ctmDatas.contains(monitor))
        m_ctmDatas[monitor] = makeUnique<SCTMData>();

    auto& data = m_ctmDatas.at(monitor);

    data->ctmFrom = data->ctmTo;
    data->ctmTo   = ctm;

    // Which route the fade runs on. A matrix's semantics travel with the matrix, and a fade
    // holds two of them: applying the departing v3 matrix under an incoming legacy flag routes
    // linear-light elements onto the connector's encoded bytes - on teardown to identity, that
    // painted the whole fade with the ~2600 K code-space distortion, a hard flash of red that
    // then faded out. Identity is route-agnostic (it is a no-op on either), so a fade with an
    // identity endpoint takes the other endpoint's flag. Two non-identity endpoints with
    // different provenance cannot share a route at all; that transition snaps instead of
    // fading. It only occurs when a client generation change replaces one live matrix with
    // another mid-session.
    const bool FROM_IDENTITY = data->ctmFrom == Mat3x3::identity();
    const bool TO_IDENTITY   = data->ctmTo == Mat3x3::identity();
    const bool FROM_LINEAR   = data->linearBT709;

    if (!FROM_IDENTITY && !TO_IDENTITY && FROM_LINEAR != linearBT709) {
        data->linearBT709 = linearBT709;
        data->progress->setValueAndWarp(1.F);
        monitor->setCTM(ctm, linearBT709);
        return;
    }

    data->linearBT709 = (TO_IDENTITY && !FROM_IDENTITY) ? FROM_LINEAR : linearBT709;

    data->progress->setValueAndWarp(0.F);
    *data->progress = 1.F;

    monitor->setCTM(data->ctmFrom, data->linearBT709);

    data->progress->setUpdateCallback([monitor = PHLMONITORREF{monitor}, this](auto) {
        if (!monitor || !m_ctmDatas.contains(monitor))
            return;
        auto&                data     = m_ctmDatas.at(monitor);
        const auto           from     = data->ctmFrom.getMatrix();
        const auto           to       = data->ctmTo.getMatrix();
        const auto           PROGRESS = data->progress->getPercent();

        std::array<float, 9> mtx;
        for (size_t i = 0; i < 9; ++i) {
            mtx[i] = std::lerp(from[i], to[i], PROGRESS);
        }

        monitor->setCTM(mtx, data->linearBT709);
    });

    data->progress->setCallbackOnEnd([monitor = PHLMONITORREF{monitor}, this](auto) {
        if (!monitor || !m_ctmDatas.contains(monitor)) {
            if (monitor)
                monitor->setCTM(Mat3x3::identity(), false);
            return;
        }
        auto& data = m_ctmDatas.at(monitor);
        monitor->setCTM(data->ctmTo, data->linearBT709);
    });
}

#pragma once

#include <array>
#include <vector>
#include <cstdint>
#include "WaylandProtocol.hpp"
#include "hyprland-ctm-control-v1.hpp"
#include <unordered_map>
#include <map>
#include "../helpers/AnimatedVariable.hpp"

class CHyprlandCTMControlResource {
  public:
    CHyprlandCTMControlResource(UP<CHyprlandCtmControlManagerV1>&& resource_);
    ~CHyprlandCTMControlResource();

    bool good();
    void block();

  private:
    void                                    storeCTM(wl_resource* output, const std::array<float, 9>& mat, bool linearBT709);

    UP<CHyprlandCtmControlManagerV1>        m_resource;

    // The matrix and which request delivered it. set_ctm_for_output_precise (v3) defines its
    // elements as linear light in BT.709; the original request predates any statement of what
    // its elements mean, and every client that used it calibrated against the connector route,
    // so those matrices must keep that route and that meaning forever.
    struct SStoredCTM {
        Mat3x3 mat;
        bool   linearBT709 = false;
    };
    std::unordered_map<std::string, SStoredCTM> m_ctms;
    bool                                    m_blocked = false;
};

class CHyprlandCTMControlProtocol : public IWaylandProtocol {
  public:
    CHyprlandCTMControlProtocol(const wl_interface* iface, const int& ver, const std::string& name);

    virtual void bindManager(wl_client* client, void* data, uint32_t ver, uint32_t id);

  private:
    void destroyResource(CHyprlandCTMControlResource* resource);

    void setCTM(PHLMONITOR monitor, const Mat3x3& ctm, bool linearBT709);
    bool isCTMAnimationEnabled();

    //
    std::vector<UP<CHyprlandCTMControlResource>> m_managers;
    WP<CHyprlandCTMControlResource>              m_manager;

    //
    struct SCTMData {
        SCTMData();
        Mat3x3            ctmFrom = Mat3x3::identity(), ctmTo = Mat3x3::identity();
        bool   linearBT709 = false;
        PHLANIMVAR<float> progress;
    };
    std::map<PHLMONITORREF, UP<SCTMData>> m_ctmDatas;

    friend class CHyprlandCTMControlResource;
};

namespace PROTO {
    inline UP<CHyprlandCTMControlProtocol> ctm;
};

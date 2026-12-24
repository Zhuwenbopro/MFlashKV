#pragma once
#if !HCU_DIRECT || !MF_LAB
#error "HCU sessions require a direct library and a matching private lab profile"
#endif
#include "hcu_lab.hpp"

namespace mflashkv::hcu {
// Single process, single owner. Use the same current HIP device throughout.
// Set up before graph capture. Destroy graph executables and stop submissions
// before close(). No batch or graph may keep using the resulting Link.
class Session final {
  public:
    Session() = default;
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    Session(Session&&) = delete;
    Session& operator=(Session&&) = delete;
    ~Session();

    // A session can be opened once. budget counts commands including Flush.
    // Errors are negative errno values. On open or close failure check retained().
    [[nodiscard]] int open(uint32_t budget, uint32_t poll_limit, uint32_t policy = MFH_READ_ONLY);
    [[nodiscard]] Link* link() const;
    [[nodiscard]] int close();

    // Cleanup could not be confirmed. Keep this process and HIP context alive
    // for recovery. Do not retry I/O, free resources, or reset the device.
    [[nodiscard]] bool retained() const { return state_ == State::Retained; }

  private:
    enum class State { Fresh, Starting, Active, Retained, Closed };
    State state_ = State::Fresh;
    int owner_ = -1, device_ = -1, fd_ = -1;
    void* peer_ = nullptr;
    void* page_ = nullptr;
    bool mapped_ = false, registered_ = false;
    Link* link_ = nullptr;

    int start(uint32_t budget, uint32_t poll_limit, uint32_t policy);
};
} // namespace mflashkv::hcu

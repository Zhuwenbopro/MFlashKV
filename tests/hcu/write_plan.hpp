// Host-only validation for the supervised write_hbm_mq client.
#pragma once
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <istream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace write_bench {
constexpr unsigned MaxDisks = 4, N = 262144, B = 4096;

inline void require(bool ok, const char* msg) {
    if (!ok)
        throw std::runtime_error(msg);
}

struct Target {
    unsigned slot;
    std::string bdf, serial;
    uint64_t first, ns_lbas;
    unsigned lba_bytes, fd;
};

struct Plan {
    std::string hcu;
    std::vector<Target> targets;
};

template <class T> T decimal(const std::string& s) {
    T value{};
    const char* end = s.data() + s.size();
    auto parsed = std::from_chars(s.data(), end, value);
    require(parsed.ec == std::errc{} && parsed.ptr == end, "invalid unsigned decimal field");
    return value;
}

inline bool valid_bdf(const std::string& s) {
    if (s.size() != 12 || s[4] != ':' || s[7] != ':' || s[10] != '.' || s[8] > '1' || s[11] > '7')
        return false;
    for (unsigned i : {0, 1, 2, 3, 5, 6, 8, 9, 11})
        if (!(s[i] >= '0' && s[i] <= '9') && !(s[i] >= 'a' && s[i] <= 'f'))
            return false;
    return true;
}

// Require independently supplied identity, namespace geometry and a bounded
// 4 KiB range. Never infer a safe scratch area from a device's capacity.
inline Plan read_plan(std::istream& input) {
    Plan p;
    require(std::getline(input, p.hcu) && valid_bdf(p.hcu), "expected HCU PCI address");
    std::string line;
    while (std::getline(input, line)) {
        require(p.targets.size() < MaxDisks, "too many targets");
        std::istringstream row(line);
        Target t{};
        std::string slot, first, lbas, bytes, fd, extra;
        require((row >> slot >> t.bdf >> t.serial >> first >> lbas >> bytes >> fd) && !(row >> extra),
                "expected SLOT BDF SERIAL FIRST_BLOCK NS_LBAS LBA_BYTES PATTERN_FD");
        t.slot = decimal<unsigned>(slot);
        t.first = decimal<uint64_t>(first);
        t.ns_lbas = decimal<uint64_t>(lbas);
        t.lba_bytes = decimal<unsigned>(bytes);
        t.fd = decimal<unsigned>(fd);
        require(valid_bdf(t.bdf) && t.bdf != p.hcu && t.serial.find(',') == std::string::npos, "target ID");
        require(t.fd > 2 && t.fd < 1048576, "invalid pattern FD");
        require(t.lba_bytes == 512 || t.lba_bytes == 1024 || t.lba_bytes == 2048 || t.lba_bytes == B,
                "invalid LBA size");
        // Reserve space for the supervisor's 4 MiB guard on either side.
        constexpr unsigned guard = 1024;
        const uint64_t blocks = t.ns_lbas / (B / t.lba_bytes);
        require(t.first >= guard && t.first < blocks && blocks - t.first >= N + guard,
                "scratch range and guards do not fit");
        for (const auto& prev : p.targets)
            require(prev.slot != t.slot && prev.bdf != t.bdf && prev.serial != t.serial && prev.fd != t.fd,
                    "duplicate slot, device or input");
        p.targets.push_back(t);
    }
    require(input.eof() && !input.bad() && !p.targets.empty(), "missing or unreadable targets");
    return p;
}

inline unsigned target_index(const Target& t, const std::vector<std::string>& bdfs,
                             const std::vector<std::string>& serials) {
    auto it = std::find(bdfs.begin(), bdfs.end(), t.bdf);
    require(it != bdfs.end() && serials.size() == bdfs.size(), "target BDF");
    auto i = unsigned(it - bdfs.begin());
    require(serials[i] == t.serial, "target serial");
    return i;
}
} // namespace write_bench

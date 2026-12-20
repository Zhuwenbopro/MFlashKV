#include "hcu_slide_order.hpp"
#include <cstdio>
#include <string>
int main() {
    for (auto qd : s57::sizes) {
        const auto v = s57::offsets(qd);
        FILE* f = std::fopen(("pages-" + std::to_string(qd) + ".bin").c_str(), "wbx");
        if (!f || std::fwrite(v.data(), sizeof(uint32_t), v.size(), f) != v.size() || std::fclose(f))
            return 1;
    }
    return 0;
}

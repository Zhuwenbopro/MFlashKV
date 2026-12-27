// These tests never open the target, files or HIP runtime.
#include "write_plan.hpp"
#include <cassert>
#include <iostream>

using namespace write_bench;

int main() {
    const std::string hcu = "0000:01:00.0\n";
    // Exactly enough room for 1 GiB and both 4 MiB guards.
    const std::string a = "7 0000:02:00.0 alpha 1024 2113536 512 3\n";
    const std::string b = "0 0000:03:00.0 beta 4294967296 4295230464 4096 4\n";
    auto parse = [](const std::string& text) {
        std::istringstream stream(text);
        return read_plan(stream);
    };
    const Plan p = parse(hcu + a + b);
    assert(p.targets.size() == 2 && p.targets[1].first == (1ULL << 32));
    assert(target_index(p.targets[0], {"0000:03:00.0", "0000:02:00.0"}, {"beta", "alpha"}) == 1);
    auto rejects = [](auto fn) {
        try {
            fn();
        } catch (const std::runtime_error&) {
            return;
        }
        throw std::runtime_error("accepted invalid write plan");
    };
    rejects([&] { target_index(p.targets[0], {"0000:02:00.0"}, {"beta"}); });
    rejects([&] { target_index(p.targets[0], {"0000:03:00.0"}, {"alpha"}); });
    rejects([&] { parse(hcu); });
    rejects([&] { parse(hcu + a + a); });
    rejects([&] { parse(hcu + a + "0 0000:03:00.0 beta 1024 2113536 512 3"); });
    rejects([&] { parse(hcu + "0 0000:01:00.0 alpha 1024 2113536 512 3"); });
    rejects([&] { parse(hcu + a + "extra"); });
    for (auto first : {"-1", "1024x", "0", "1023", "1025", "18446744073709551615", "18446744073709551616"})
        rejects([&] { parse(hcu + "7 0000:02:00.0 alpha " + first + " 2113536 512 3"); });
    std::cout << "write plan checks passed\n";
}

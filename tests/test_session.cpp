#include "host_lane.hpp"
#include "../session/audit.hpp"
static void launch(Arena* a, Grant g, U& stop) {
    std::array<std::thread, 64> lanes;
    std::thread disk([&] { controller(a, g, &stop); });
    std::array<std::thread, 4> proofs;
    if (g.strict)
        for (U k = 0; k < 4; k++)
            proofs[k] = std::thread([&, k] { proof_worker(a, g, &stop, k); });
    for (U k = 0; k < 64; k++)
        lanes[k] = std::thread([&, k] {
            threadIdx.x = k;
            if (g.readback)
                owner<true>(a, g, &stop);
            else
                owner<false>(a, g, &stop);
        });
    for (auto& t : lanes)
        t.join();
    disk.join();
    for (auto& t : proofs)
        if (t.joinable())
            t.join();
}
int main() {
    setbuf(stdout, nullptr);
    auto a = std::make_unique<Arena>();
    Grant g{};
    U stop = 0;
    // Check the exact allowed range, opcode, CID, namespace, PRP and reserved bits.
    U tests = 0;
    for (U op = 0; op <= 3; op++)
        for (U i : {0u, 2047u, 65535u, 131072u}) {
            auto c = fill(i, 10007, 1023, TOKEN_BASE, op);
            assert(authorized(c, i, 10007, 1023, op));
            for (U j = 0; j < 16; j++)
                for (U bit = 0; bit < 32; bit++) {
                    auto bad = c;
                    bad.dw[j] ^= 1u << bit;
                    assert(!authorized(bad, i, 10007, 1023, op));
                    tests++;
                }
        }
    for (U f = 0; f < 11; f++) {
        g = Grant{};
        prepare(*a);
        stop = 0;
        switch (f) {
        case 0:
            g.base--;
            break;
        case 1:
            g.end++;
            break;
        case 2:
            g.token += P;
            break;
        case 3:
            g.qid = 1;
            break;
        case 4:
            g.ns = 2;
            break;
        case 5:
            g.depth--;
            break;
        case 6:
            g.rounds = 33;
            break;
        case 7:
            g.policy = 4;
            break;
        case 8:
            g.budget++;
            break;
        case 9:
            g.readback = 2;
            break;
        case 10:
            g.strict = 2;
            break;
        }
        assert(!allowed(g));
        launch(a.get(), g, stop);
        assert(a->st.rc == 22 && !a->st.written && !a->db[4]);
    }
    printf("DENY PASS field_flips=%u grants=11\n", tests);
    for (U check : {1u, 0u}) {
        g = Grant{};
        g.readback = check;
        prepare(*a);
        stop = 0;
        inject_sqe = true;
        launch(a.get(), g, stop);
        inject_sqe = false;
        assert(stop && !a->st.written);
        if (check)
            assert(a->st.rc == 3 && !a->db[4]);
        else
            assert(a->st.sim_error == 41 && a->db[4] == 1);
        printf("POST_STORE fault sqe=%u tail=%u owner_rc=%u simulated_device_rc=%u\n", check, a->db[4],
               a->st.rc, a->st.sim_error);
        for (inject = 1; inject <= 8; inject++) {
            prepare(*a);
            stop = 0;
            g.strict = inject == 7;
            g.policy = inject == 5 ? MF_BATCH_FLUSH : MF_NORMAL;
            launch(a.get(), g, stop);
            const U expected[] = {0, 5, 6, 5, 17, 14, 9, 16, 7};
            printf("NEG %d rc=%u simrc=%u\n", inject, a->st.rc, a->st.sim_error);
            assert(a->st.rc == expected[inject] && stop && !a->st.batches && a->st.written == 1);
            if (inject == 1 || inject == 2 || inject == 3 || inject == 8)
                assert(!a->db[5]);
        }
        inject = 0;
    }
    for (U mode : {MF_NORMAL, MF_FUA, MF_BATCH_FLUSH})
        for (U check : {1u, 0u}) {
            prepare(*a);
            stop = 0;
            g = Grant{};
            g.policy = mode;
            g.readback = check;
            g.strict = mode == MF_BATCH_FLUSH;
            launch(a.get(), g, stop);
            assert(!stop);
            audit(*a, g);
            auto prior = a->st.consumed;
            g.strict = 0;
            launch(a.get(), g, stop);
            assert(a->st.rc == 21 && a->st.consumed == prior && stop);
        }
    puts("HOST PASS replay=denied no_block_devices");
}

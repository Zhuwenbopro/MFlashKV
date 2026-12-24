#pragma once
// Inject a single DW error at successive positions. The fake register
// block resides outside all tested SQ positions, never in the BAR.
// The last successful SQDB MUST equal the end of the previous good
// segment. No segment containing the poisoned word may be exposed.
template <U Stride> __device__ inline void negative(Rings* dummy, U* result, U n, U start) {
    __shared__ U expected[64 * 16];
    __shared__ U fault;
    const U lane = threadIdx.x, idx = blockIdx.x, trial = start + idx, first = D - n / 2;
    Rings* r = dummy + idx;
    U* fake = r->sq[D / 2].dw;
    if (!lane) {
        fault = 0;
        fake[0] = 0;
        fake[2] = first % D;
        fake[3] = first % D;
    }
    for (U j = lane; j < n; j += 64)
        r->cq[(first + j) % D].word = L(1 ^ phase(first + j)) << 48;
    __threadfence_system();
    __syncthreads();
    Record x{};
    submit_series<Stride, true>(r, fake, expected, first, n, 19, (MF_BAR_START + PEER_SKIP), fault, x, fake,
                                wall_clock64(), ~L(0), trial);
    __syncthreads();
    if (!lane) {
        const U step = Stride ? Stride : n;
        const U count = trial ? ((trial - 1) / 16) / step : n / step;
        const bool correct =
            fake[2] == (first + count * step) % D && x.bells == count && fake[3] == first % D;
        result[2 * idx] = correct ? fault : 99;
        result[2 * idx + 1] = U(fake[2] == (first + n) % D);
    }
    return;
}
__global__ void verifier_cases(Rings* dummy, U* result, U n, U start) {
    negative<0>(dummy, result, n, start);
    return;
}

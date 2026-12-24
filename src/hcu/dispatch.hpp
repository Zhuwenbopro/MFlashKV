#pragma once
// All lanes in one block use the same transport. A device Link and a QID
// belong to a single batch until its finish dependency completes.
namespace mflashkv::hcu::detail {
__device__ inline bool post_link(DeviceLink* q, const Lanes& lanes, Operation op, const IoRequest* items,
                                 uint32_t n, IoStatus* results) {
#ifndef MFLASHKV_HCU_LOCAL_ONLY
    if (q->transport == LinkTransport::RoCE)
        return submit_wave(q, lanes, op, items, n, results);
#else
    (void)lanes;
#endif
    __shared__ local::Scratch scratch;
    return q->transport == LinkTransport::Local &&
           local::submit_local(q, local::group(&scratch), op, items, n, results);
}

template <bool Pipelined>
__device__ inline WaveResult complete_link(DeviceLink* q, const Lanes& lanes, const SubmitState& wave,
                                           const IoRequest* items, IoStatus* results, uint32_t* seen) {
#ifndef MFLASHKV_HCU_LOCAL_ONLY
    if (q->transport == LinkTransport::RoCE)
        return finish_wave<Pipelined>(q, lanes, wave, items, results, seen);
#else
    (void)lanes;
#endif
    __shared__ local::Scratch scratch;
    if (q->transport != LinkTransport::Local)
        return WaveResult::TransportError;
    return local::finish_local(q, local::group(&scratch), wave, items, results, seen);
}
} // namespace mflashkv::hcu::detail

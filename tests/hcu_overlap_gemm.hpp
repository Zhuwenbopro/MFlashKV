#pragma once
// Stage 5.9 independent compute stream. Link the caller with -lhipblas.
// Only enqueue() belongs in the timed region or HIP graph capture. Keep the
// stream, handle and buffers alive through the last replay and graph destroy.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <new>

namespace s59 {
struct Gemm {
    Gemm() = default;
    Gemm(const Gemm&) = delete;
    Gemm& operator=(const Gemm&) = delete;

    bool prepare(hipStream_t stream) {
        if (!stream || stream_)
            return false;
#ifdef hipStreamLegacy
        if (stream == hipStreamLegacy)
            return false;
#endif
#ifdef hipStreamPerThread
        if (stream == hipStreamPerThread)
            return false;
#endif
        stream_ = stream;
        host_.reset(new (std::nothrow) float[elements]);
        if (!host_ || hipblasCreate(&handle_) != HIPBLAS_STATUS_SUCCESS ||
            hipblasSetStream(handle_, stream_) != HIPBLAS_STATUS_SUCCESS ||
            hipblasSetPointerMode(handle_, HIPBLAS_POINTER_MODE_HOST) != HIPBLAS_STATUS_SUCCESS ||
            hipMalloc(reinterpret_cast<void**>(&a_), bytes) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&b_), bytes) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&c_), bytes) != hipSuccess ||
            !upload(a_, true) || !upload(b_, false) || !reset() ||
            !enqueue(1) || !verify(1) || !reset()) {
            release();
            return false;
        }
        return true;
    }

    bool reset() {
        return stream_ && c_ && hipMemsetAsync(c_, 0, bytes, stream_) == hipSuccess &&
               hipStreamSynchronize(stream_) == hipSuccess;
    }

    bool enqueue(uint32_t reps) {
        if (!handle_ || !a_ || !b_ || !c_ || reps > max_reps)
            return false;
        // Host pointer mode. Each dispatch adds another A*B to the same C.
        static constexpr float one = 1.0f;
        for (uint32_t i = 0; i < reps; ++i) {
            if (hipblasSgemm(handle_, HIPBLAS_OP_N, HIPBLAS_OP_N, n, n, n,
                             &one, a_, n, b_, n, &one, c_, n) != HIPBLAS_STATUS_SUCCESS)
                return false;
        }
        return true;
    }

    bool verify(uint32_t reps) {
        if (!host_ || !stream_ || !c_ || reps > max_reps ||
            hipMemcpyAsync(host_.get(), c_, bytes, hipMemcpyDeviceToHost, stream_) != hipSuccess ||
            hipStreamSynchronize(stream_) != hipSuccess)
            return false;
        // A(i,k)=1+[k<i], B(k,j)=1+2[k<j]. Their dot product is
        // n + i + 2*j + 2*min(i,j). Every term is an integer in [1,6].
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const int dot = n + i + 2 * j + 2 * (i < j ? i : j);
                if (host_[j * n + i] != static_cast<float>(reps * dot))
                    return false;
            }
        }
        return true;
    }

    bool release() {
        if (stream_ && hipStreamSynchronize(stream_) != hipSuccess)
            return false;
        if (handle_ && hipblasDestroy(handle_) != HIPBLAS_STATUS_SUCCESS)
            return false;
        handle_ = nullptr;
        bool ok = true;
        for (float** ptr : {&c_, &b_, &a_}) {
            if (*ptr && hipFree(*ptr) != hipSuccess)
                ok = false;
            else
                *ptr = nullptr;
        }
        host_.reset();
        if (ok)
            stream_ = nullptr;
        return ok;
    }

  private:
    static constexpr int n = 4096;
    static constexpr uint32_t max_reps = 256;
    static constexpr std::size_t elements = std::size_t(n) * n;
    static constexpr std::size_t bytes = elements * sizeof(float);
    static_assert(6u * n * max_reps < (1u << 24), "exact FP32 accumulations");

    hipStream_t stream_ = nullptr;
    hipblasHandle_t handle_ = nullptr;
    float *a_ = nullptr, *b_ = nullptr, *c_ = nullptr;
    std::unique_ptr<float[]> host_;

    bool upload(float* dst, bool first) {
        // Column-major indexing. Reuse this host buffer for both uploads
        // and the complete output check. Warm the same BLAS shape in prepare.
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                host_[j * n + i] = first ? 1.0f + (j < i) : 1.0f + 2 * (i < j);
        return hipMemcpyAsync(dst, host_.get(), bytes, hipMemcpyHostToDevice, stream_) == hipSuccess &&
               hipStreamSynchronize(stream_) == hipSuccess;
    }
};
} // namespace s59

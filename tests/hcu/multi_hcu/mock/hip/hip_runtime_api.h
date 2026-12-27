#pragma once
#ifndef MFLASHKV_CPU_TEST
#error "These HIP declarations are for the CPU-only multi-HCU test"
#endif
#include <cstddef>
struct MockStream { unsigned gpu, index; };
using hipStream_t = MockStream*;
enum hipError_t { hipSuccess, hipErrorInvalidValue };
enum hipMemcpyKind { hipMemcpyHostToDevice, hipMemcpyDeviceToHost };
inline constexpr unsigned hipStreamNonBlocking = 1;
hipError_t hipSetDevice(int);
hipError_t hipGetDeviceCount(int*);
hipError_t hipDeviceGetPCIBusId(char*, int, int);
hipError_t hipDeviceSynchronize();
hipError_t hipMalloc(void**, size_t);
hipError_t hipFree(void*);
hipError_t hipMemcpy(void*, const void*, size_t, hipMemcpyKind);
hipError_t hipMemset(void*, int, size_t);
hipError_t hipStreamCreateWithFlags(hipStream_t*, unsigned);
hipError_t hipStreamDestroy(hipStream_t);
hipError_t hipStreamSynchronize(hipStream_t);
const char* hipGetErrorString(hipError_t);

// ============================================================================
// IronGPU-EDA — Unified AMD ROCm/HIP & NVIDIA CUDA Compatibility Header
//
// Write GPU EDA kernels once using standard hip* APIs; compile natively on:
//   - AMD ROCm/HIP  (hipcc  -O3 -std=c++17 ...)
//   - NVIDIA CUDA   (nvcc   -O3 -std=c++17 -x cu ...)
//
// Zero runtime overhead — every macro resolves directly to native HIP or CUDA!
// ============================================================================
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#if defined(__CUDACC__)
#include <cuda_runtime.h>

using hipError_t         = cudaError_t;
using hipDeviceProp_t    = cudaDeviceProp;
using hipStream_t        = cudaStream_t;
using hipEvent_t         = cudaEvent_t;

#define hipSuccess                  cudaSuccess
#define hipMemcpyHostToDevice       cudaMemcpyHostToDevice
#define hipMemcpyDeviceToHost       cudaMemcpyDeviceToHost
#define hipMemcpyDeviceToDevice     cudaMemcpyDeviceToDevice

#define hipGetErrorString           cudaGetErrorString
#define hipGetLastError             cudaGetLastError
#define hipPeekAtLastError          cudaPeekAtLastError
#define hipSetDevice                cudaSetDevice
#define hipGetDeviceCount           cudaGetDeviceCount
#define hipGetDeviceProperties      cudaGetDeviceProperties
#define hipDeviceSynchronize        cudaDeviceSynchronize
#define hipStreamCreate             cudaStreamCreate
#define hipStreamDestroy            cudaStreamDestroy
#define hipStreamSynchronize        cudaStreamSynchronize
#define hipEventCreate              cudaEventCreate
#define hipEventDestroy             cudaEventDestroy
#define hipEventRecord              cudaEventRecord
#define hipEventSynchronize         cudaEventSynchronize
#define hipEventElapsedTime         cudaEventElapsedTime
#define hipMalloc                   cudaMalloc
#define hipFree                     cudaFree
#define hipMemset                   cudaMemset
#define hipMemsetAsync              cudaMemsetAsync
#define hipMemcpy                   cudaMemcpy
#define hipMemcpyAsync              cudaMemcpyAsync

#define hipLaunchKernelGGL(kernel, grid, block, shmem, stream, ...) \
    kernel<<<grid, block, shmem, stream>>>(__VA_ARGS__)

// Volta+ safe ballot using __activemask() so partial warps never deadlock!
__device__ __forceinline__ uint64_t gpu_ballot(int pred) {
    return (uint64_t)__ballot_sync(__activemask(), pred);
}

__device__ __forceinline__ bool gpu_is_active_leader() {
    unsigned mask = __activemask();
    int leader = __ffs(mask) - 1;
    return ((int)(threadIdx.x & 31) == leader);
}

#else
#include <hip/hip_runtime.h>

__device__ __forceinline__ uint64_t gpu_ballot(int pred) {
    return (uint64_t)__ballot(pred);
}

__device__ __forceinline__ bool gpu_is_active_leader() {
    uint64_t mask = (uint64_t)__ballot(1);
    int leader = __ffsll((long long)mask) - 1;
    return ((int)(threadIdx.x & (warpSize - 1)) == leader);
}
#endif

// Exact negative-safe floor division (C++ '/' truncates toward zero!)
__host__ __device__ __forceinline__ int32_t gpu_floor_div(int64_t a, int64_t b) {
    int64_t q = a / b;
    int64_t r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) --q;
    return (int32_t)q;
}

#ifndef HIP_CHECK
#define HIP_CHECK(call) do { \
    hipError_t _e = (call); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "GPU error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)
#endif

#ifndef HIP_CHECK_LAUNCH
#define HIP_CHECK_LAUNCH() HIP_CHECK(hipGetLastError())
#endif

static inline int gpu_select_device(int requested_id) {
    int count = 0;
    HIP_CHECK(hipGetDeviceCount(&count));
    if (count <= 0) {
        fprintf(stderr, "No GPU devices found!\n");
        exit(1);
    }
    int dev = (requested_id >= 0 && requested_id < count) ? requested_id : 0;
    HIP_CHECK(hipSetDevice(dev));
    return dev;
}

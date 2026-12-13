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

__device__ __forceinline__ uint64_t gpu_ballot(int pred) {
    return (uint64_t)__ballot_sync(0xFFFFFFFFu, pred);
}

#else
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

__device__ __forceinline__ uint64_t gpu_ballot(int pred) {
    return (uint64_t)__ballot(pred);
}
#endif

#ifndef HIP_CHECK
#define HIP_CHECK(call) do { \
    hipError_t _e = (call); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "GPU error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)
#endif

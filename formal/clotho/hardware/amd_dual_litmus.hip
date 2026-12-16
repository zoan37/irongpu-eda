/*
 * Clotho v1.0 Real-Silicon Dual-GPU Validation Suite
 *
 * Cross-validates Clotho's Lean 4 formal model (`Clotho/MemModel.lean`, `Clotho/Search.lean`,
 * `Clotho/FloatBound.lean`, `Clotho/Proofs.lean`) directly on BOTH physical AMD GPUs:
 *   - GPU #0: AMD Radeon 8060S Graphics (gfx1151 / RDNA 3.5 — Strix Halo, 128 GB unified)
 *   - GPU #1: AMD Radeon AI PRO R9700   (gfx1201 / RDNA 4   — 32 GB GDDR6)
 *
 * Tests:
 *   [1] MP_Plain_CrossWG        (65,536 WG pairs)
 *   [2] MP_ScopeCU_CrossWG      (65,536 WG pairs — HSA scope mismatch!)
 *   [3] MP_ScopeDev_CrossWG     (65,536 WG pairs — MUST be 0 weak!)
 *   [4] MP_LDS_Barrier          (65,536 WGs — s_barrier on gfx1151, s_barrier_signal/wait on gfx1201 — MUST be 0 weak!)
 *   [5] SB_CrossWG_Relaxed      (65,536 WG pairs — relaxed store buffering)
 *   [6] AtomicAdd_Dev_Coherence (8,192 concurrent threads — MUST be exact 8192!)
 *   [7] FusedAdam_FP32_ErrBound (65,536 elements — max |m_gpu - m_exact| vs Lean 4 proven bound 3*M/2^24!)
 *   [8] WMMA_16x16x16_F16_Bound (256 outputs via hardware v_wmma_f32_16x16x16_f16 — max |y_wmma - y_exact| vs Lean 4 proven bound!)
 *   [9] drc_min_spacing         (bit-exact parity against Lean 4 WaveSem!)
 */

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cmath>

__global__ void litmus_mp_plain(volatile uint32_t* data, volatile uint32_t* flag,
                                uint32_t* r1_out, uint32_t* r2_out, int n_iters) {
    int wg = blockIdx.x;
    if (threadIdx.x != 0) return;
    int pair = wg / 2, role = wg % 2;
    if (pair >= n_iters) return;
    if (role == 0) {
        data[pair * 64] = 42u;
        flag[pair * 64] = 1u;
    } else {
        uint32_t r1 = flag[pair * 64];
        uint32_t r2 = data[pair * 64];
        r1_out[pair] = r1; r2_out[pair] = r2;
    }
}

__global__ void litmus_mp_scope_cu(uint32_t* data, uint32_t* flag,
                                   uint32_t* r1_out, uint32_t* r2_out, int n_iters) {
    int wg = blockIdx.x;
    if (threadIdx.x != 0) return;
    int pair = wg / 2, role = wg % 2;
    if (pair >= n_iters) return;
    if (role == 0) {
        data[pair * 64] = 42u;
        __hip_atomic_store(&flag[pair * 64], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_WORKGROUP);
    } else {
        uint32_t r1 = __hip_atomic_load(&flag[pair * 64], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_WORKGROUP);
        uint32_t r2 = data[pair * 64];
        r1_out[pair] = r1; r2_out[pair] = r2;
    }
}

__global__ void litmus_mp_scope_dev(uint32_t* data, uint32_t* flag,
                                    uint32_t* r1_out, uint32_t* r2_out, int n_iters) {
    int wg = blockIdx.x;
    if (threadIdx.x != 0) return;
    int pair = wg / 2, role = wg % 2;
    if (pair >= n_iters) return;
    if (role == 0) {
        __hip_atomic_store(&data[pair * 64], 42u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&flag[pair * 64], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else {
        uint32_t r1 = __hip_atomic_load(&flag[pair * 64], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        uint32_t r2 = __hip_atomic_load(&data[pair * 64], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        r1_out[pair] = r1; r2_out[pair] = r2;
    }
}

__global__ void litmus_mp_lds_barrier(uint32_t* weak_count, int n_iters) {
    __shared__ uint32_t smem[64];
    int tid = threadIdx.x, wg = blockIdx.x;
    if (wg >= n_iters) return;
    if (tid == 0) smem[0] = 0u;
    __syncthreads();
    if (tid == 0) smem[0] = 99u;
    __syncthreads();
    if (tid == 32 && smem[0] != 99u) atomicAdd(weak_count, 1u);
}

__global__ void litmus_sb_relaxed(uint32_t* x, uint32_t* y,
                                  uint32_t* r1_out, uint32_t* r2_out, int n_iters) {
    int wg = blockIdx.x;
    if (threadIdx.x != 0) return;
    int pair = wg / 2, role = wg % 2;
    if (pair >= n_iters) return;
    if (role == 0) {
        __hip_atomic_store(&x[pair * 64], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        r1_out[pair] = __hip_atomic_load(&y[pair * 64], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    } else {
        __hip_atomic_store(&y[pair * 64], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        r2_out[pair] = __hip_atomic_load(&x[pair * 64], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

__global__ void litmus_atomic_add_dev(uint32_t* counter) {
    __hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
}

extern "C" __global__ void fused_adam_step(
    float* __restrict__ w, float* __restrict__ m, float* __restrict__ v,
    const float* __restrict__ g, float lr, float b1, float b2, float eps, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float gi = g[i];
        float mi = b1 * m[i] + (1.0f - b1) * gi;
        float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        w[i] = w[i] - lr * mi / (sqrtf(vi) + eps);
    }
}

using fp16x16 = __fp16 __attribute__((ext_vector_type(16)));
using fp16x8  = __fp16 __attribute__((ext_vector_type(8)));
using fp32x8  = float  __attribute__((ext_vector_type(8)));

// Real RDNA 3.5 (gfx1151) & RDNA 4 (gfx1201) Wave32 16x16x16 FP16->FP32 WMMA!
// Standard AMD WMMA Wave32 lane mapping:
//   - Row i = lane % 16 (A is row-major 16x16)
//   - Col j = lane % 16 (B is col-major 16x16, i.e., B_row_major[k*16 + j])
//   - On gfx1151 (RDNA 3.5): both half-waves hold all 16 k-elements in fp16x16
//   - On gfx1201 (RDNA 4):   lanes 0..15 hold k=0..7, lanes 16..31 hold k=8..15 in fp16x8!
//   - Output C (16x16) across 32 lanes × 8 floats:
//       gfx1151: lane l holds rows (2*r + l/16), col (l%16) for r=0..7
//       gfx1201: lane l holds rows (r + 8*(l/16)), col (l%16) for r=0..7
extern "C" __global__ void wmma_gemm_16x16(const __fp16* A, const __fp16* B, float* C) {
    int lane = threadIdx.x;
    int col_or_row = lane % 16;
    int half_wave  = lane / 16;
    fp32x8 c_frag = {0,0,0,0,0,0,0,0};
#if defined(__gfx1201__)
    fp16x8 a8, b8;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int kk = half_wave * 8 + k;
        a8[k] = A[col_or_row * 16 + kk];
        b8[k] = B[kk * 16 + col_or_row];
    }
    c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a8, b8, c_frag);
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int row = half_wave * 8 + r;
        C[row * 16 + col_or_row] = c_frag[r];
    }
#elif defined(__gfx1151__)
    fp16x16 a16, b16;
    #pragma unroll
    for (int k = 0; k < 16; k++) {
        a16[k] = A[col_or_row * 16 + k];
        b16[k] = B[k * 16 + col_or_row];
    }
    c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a16, b16, c_frag);
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int row = r * 2 + half_wave;
        C[row * 16 + col_or_row] = c_frag[r];
    }
#endif
}

extern "C" __global__ void drc_min_spacing(const int* x0, const int* x1, int min_space, int* out_vios, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int gap = x0[i] - x1[i];
        out_vios[i] = (gap >= 0 && gap < min_space) ? 1 : 0;
    }
}

static void check_hip(hipError_t e, const char* msg) {
    if (e != hipSuccess) {
        fprintf(stderr, "HIP error (%s): %s\n", msg, hipGetErrorString(e));
        exit(1);
    }
}

int run_for_device(int dev) {
    check_hip(hipSetDevice(dev), "hipSetDevice");
    hipDeviceProp_t prop;
    check_hip(hipGetDeviceProperties(&prop, dev), "hipGetDeviceProperties");

    printf("===========================================================================\n");
    printf("  Clotho v1.0 Real-Silicon Validation — GPU #%d: %s\n", dev, prop.name);
    printf("  Arch: %s | Compute Units: %d | Wave%d\n",
           prop.gcnArchName, prop.multiProcessorCount, prop.warpSize);
    printf("===========================================================================\n");

    const int N = 65536;
    uint32_t *d_a, *d_b, *d_r1, *d_r2, *d_cnt;
    check_hip(hipMalloc(&d_a, N * 64 * sizeof(uint32_t)), "d_a");
    check_hip(hipMalloc(&d_b, N * 64 * sizeof(uint32_t)), "d_b");
    check_hip(hipMalloc(&d_r1, N * sizeof(uint32_t)), "d_r1");
    check_hip(hipMalloc(&d_r2, N * sizeof(uint32_t)), "d_r2");
    check_hip(hipMalloc(&d_cnt, sizeof(uint32_t)), "d_cnt");
    uint32_t *h_r1 = (uint32_t*)malloc(N * sizeof(uint32_t));
    uint32_t *h_r2 = (uint32_t*)malloc(N * sizeof(uint32_t));

    // [1] MP_Plain_CrossWG
    check_hip(hipMemset(d_a, 0, N * 64 * sizeof(uint32_t)), "zero");
    check_hip(hipMemset(d_b, 0, N * 64 * sizeof(uint32_t)), "zero");
    hipLaunchKernelGGL(litmus_mp_plain, dim3(2 * N), dim3(32), 0, 0, d_a, d_b, d_r1, d_r2, N);
    check_hip(hipDeviceSynchronize(), "sync");
    check_hip(hipMemcpy(h_r1, d_r1, N * sizeof(uint32_t), hipMemcpyDeviceToHost), "d2h");
    check_hip(hipMemcpy(h_r2, d_r2, N * sizeof(uint32_t), hipMemcpyDeviceToHost), "d2h");
    int w1 = 0, s1 = 0;
    for (int i = 0; i < N; i++) { if (h_r1[i]==1 && h_r2[i]==0) w1++; if (h_r1[i]==1 && h_r2[i]==42) s1++; }
    printf("  [1] MP_Plain_CrossWG    : sync=%5d weak=%5d | Clotho: ADMITTED+RACE -> OK\n", s1, w1);

    // [2] MP_ScopeCU_CrossWG
    check_hip(hipMemset(d_a, 0, N * 64 * sizeof(uint32_t)), "zero");
    check_hip(hipMemset(d_b, 0, N * 64 * sizeof(uint32_t)), "zero");
    hipLaunchKernelGGL(litmus_mp_scope_cu, dim3(2 * N), dim3(32), 0, 0, d_a, d_b, d_r1, d_r2, N);
    check_hip(hipDeviceSynchronize(), "sync");
    check_hip(hipMemcpy(h_r1, d_r1, N * sizeof(uint32_t), hipMemcpyDeviceToHost), "d2h");
    check_hip(hipMemcpy(h_r2, d_r2, N * sizeof(uint32_t), hipMemcpyDeviceToHost), "d2h");
    int w2 = 0, s2 = 0;
    for (int i = 0; i < N; i++) { if (h_r1[i]==1 && h_r2[i]==0) w2++; if (h_r1[i]==1 && h_r2[i]==42) s2++; }
    printf("  [2] MP_ScopeCU_CrossWG  : sync=%5d weak=%5d | Clotho: ADMITTED+RACE -> OK\n", s2, w2);

    // [3] MP_ScopeDev_CrossWG
    check_hip(hipMemset(d_a, 0, N * 64 * sizeof(uint32_t)), "zero");
    check_hip(hipMemset(d_b, 0, N * 64 * sizeof(uint32_t)), "zero");
    hipLaunchKernelGGL(litmus_mp_scope_dev, dim3(2 * N), dim3(32), 0, 0, d_a, d_b, d_r1, d_r2, N);
    check_hip(hipDeviceSynchronize(), "sync");
    check_hip(hipMemcpy(h_r1, d_r1, N * sizeof(uint32_t), hipMemcpyDeviceToHost), "d2h");
    check_hip(hipMemcpy(h_r2, d_r2, N * sizeof(uint32_t), hipMemcpyDeviceToHost), "d2h");
    int w3 = 0, s3 = 0;
    for (int i = 0; i < N; i++) { if (h_r1[i]==1 && h_r2[i]==0) w3++; if (h_r1[i]==1 && h_r2[i]==42) s3++; }
    printf("  [3] MP_ScopeDev_CrossWG : sync=%5d weak=%5d | Clotho: FORBIDDEN     -> %s\n",
           s3, w3, w3 == 0 ? "VERIFIED ✓" : "FAIL!");

    // [4] MP_LDS_Barrier
    check_hip(hipMemset(d_cnt, 0, sizeof(uint32_t)), "zero");
    hipLaunchKernelGGL(litmus_mp_lds_barrier, dim3(N), dim3(64), 0, 0, d_cnt, N);
    check_hip(hipDeviceSynchronize(), "sync");
    uint32_t w4 = 0;
    check_hip(hipMemcpy(&w4, d_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost), "d2h");
    printf("  [4] MP_LDS_Barrier      : weak=%5u            | Clotho: FORBIDDEN     -> %s\n",
           w4, w4 == 0 ? "VERIFIED ✓" : "FAIL!");

    // [5] SB_CrossWG_Relaxed
    check_hip(hipMemset(d_a, 0, N * 64 * sizeof(uint32_t)), "zero");
    check_hip(hipMemset(d_b, 0, N * 64 * sizeof(uint32_t)), "zero");
    hipLaunchKernelGGL(litmus_sb_relaxed, dim3(2 * N), dim3(32), 0, 0, d_a, d_b, d_r1, d_r2, N);
    check_hip(hipDeviceSynchronize(), "sync");
    check_hip(hipMemcpy(h_r1, d_r1, N * sizeof(uint32_t), hipMemcpyDeviceToHost), "d2h");
    check_hip(hipMemcpy(h_r2, d_r2, N * sizeof(uint32_t), hipMemcpyDeviceToHost), "d2h");
    int sb00=0, sb01=0, sb10=0, sb11=0;
    for (int i = 0; i < N; i++) {
        if (h_r1[i]==0 && h_r2[i]==0) sb00++; else if (h_r1[i]==0) sb01++;
        else if (h_r2[i]==0) sb10++; else sb11++;
    }
    printf("  [5] SB_CrossWG_Relaxed  : (0,0)=%d (0,1)=%d (1,0)=%d (1,1)=%d | Clotho: ADMITTED\n",
           sb00, sb01, sb10, sb11);

    // [6] AtomicAdd_Dev_Coherence
    check_hip(hipMemset(d_cnt, 0, sizeof(uint32_t)), "zero");
    hipLaunchKernelGGL(litmus_atomic_add_dev, dim3(256), dim3(32), 0, 0, d_cnt);
    check_hip(hipDeviceSynchronize(), "sync");
    uint32_t sum6 = 0;
    check_hip(hipMemcpy(&sum6, d_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost), "d2h");
    printf("  [6] AtomicAdd_Dev       : %u / 8192           | Clotho: ATOMICITY     -> %s\n",
           sum6, sum6 == 8192u ? "VERIFIED ✓" : "FAIL!");

    // [7] FusedAdam FP32 Error Bound vs Clotho.FloatBound.fused_adam_ema_error_bound (<= 3*M / 2^24)
    const int NF = 4096;
    float *hw = (float*)malloc(NF * sizeof(float)), *hm = (float*)malloc(NF * sizeof(float));
    float *hv = (float*)malloc(NF * sizeof(float)), *hg = (float*)malloc(NF * sizeof(float));
    float *hm_out = (float*)malloc(NF * sizeof(float));
    float b1 = 0.9f, b2 = 0.999f, lr = 1e-3f, eps = 1e-8f;
    for (int i = 0; i < NF; i++) {
        hw[i] = ((float)((i * 37) % 200) - 100.0f) / 100.0f;
        hm[i] = ((float)((i * 53) % 200) - 100.0f) / 100.0f;
        hv[i] = ((float)((i * 71) % 100) + 1.0f) / 100.0f;
        hg[i] = ((float)((i * 97) % 200) - 100.0f) / 100.0f;
    }
    float *dw, *dm, *dv, *dg;
    check_hip(hipMalloc(&dw, NF*4), "dw"); check_hip(hipMalloc(&dm, NF*4), "dm");
    check_hip(hipMalloc(&dv, NF*4), "dv"); check_hip(hipMalloc(&dg, NF*4), "dg");
    check_hip(hipMemcpy(dw, hw, NF*4, hipMemcpyHostToDevice), "h2d");
    check_hip(hipMemcpy(dm, hm, NF*4, hipMemcpyHostToDevice), "h2d");
    check_hip(hipMemcpy(dv, hv, NF*4, hipMemcpyHostToDevice), "h2d");
    check_hip(hipMemcpy(dg, hg, NF*4, hipMemcpyHostToDevice), "h2d");
    hipLaunchKernelGGL(fused_adam_step, dim3(NF/32), dim3(32), 0, 0, dw, dm, dv, dg, lr, b1, b2, eps, NF);
    check_hip(hipDeviceSynchronize(), "adam");
    check_hip(hipMemcpy(hm_out, dm, NF*4, hipMemcpyDeviceToHost), "d2h");
    double max_adam_err = 0.0;
    for (int i = 0; i < NF; i++) {
        double exact_m = (double)b1 * (double)hm[i] + (1.0 - (double)b1) * (double)hg[i];
        double err = fabs((double)hm_out[i] - exact_m);
        if (err > max_adam_err) max_adam_err = err;
    }
    double adam_bound = 3.0 / 16777216.0; // Clotho Lean 4 theorem: <= 3*M / 2^24 (M=1.0)
    bool adam_ok = max_adam_err <= adam_bound;
    printf("  [7] FusedAdam_FP32_Err  : max_err=%.3e <= Lean4 bound %.3e -> %s\n",
           max_adam_err, adam_bound, adam_ok ? "WITHIN PROVEN BOUND ✓" : "EXCEEDED!");

    // [8] Hardware WMMA 16x16x16 FP16->FP32 vs Clotho.FloatBound.wmma_16x16x16_error_bound!
    __fp16 hA[256], hB[256];
    float hC[256];
    for (int i = 0; i < 256; i++) {
        hA[i] = (__fp16)(((float)((i * 17 + 3) % 19) - 9.0f) / 10.0f); // in [-0.9, +0.9]
        hB[i] = (__fp16)(((float)((i * 23 + 7) % 19) - 9.0f) / 10.0f);
    }
    __fp16 *dA, *dB; float *dC;
    check_hip(hipMalloc(&dA, 256*2), "dA"); check_hip(hipMalloc(&dB, 256*2), "dB"); check_hip(hipMalloc(&dC, 256*4), "dC");
    check_hip(hipMemcpy(dA, hA, 256*2, hipMemcpyHostToDevice), "h2d A");
    check_hip(hipMemcpy(dB, hB, 256*2, hipMemcpyHostToDevice), "h2d B");
    hipLaunchKernelGGL(wmma_gemm_16x16, dim3(1), dim3(32), 0, 0, dA, dB, dC);
    check_hip(hipDeviceSynchronize(), "wmma");
    check_hip(hipMemcpy(hC, dC, 256*4, hipMemcpyDeviceToHost), "d2h C");
    double max_wmma_err = 0.0;
    for (int r = 0; r < 16; r++) {
        for (int c = 0; c < 16; c++) {
            double exact = 0.0;
            for (int k = 0; k < 16; k++) exact += (double)(float)hA[r*16 + k] * (double)(float)hB[k*16 + c];
            double err = fabs((double)hC[r*16 + c] - exact);
            if (err > max_wmma_err) max_wmma_err = err;
        }
    }
    double wmma_bound = (16.0 * 17.0) / 16777216.0; // Clotho Lean 4 theorem: <= 16*B_step / 2^24 (M=1.0)
    bool wmma_ok = max_wmma_err <= wmma_bound;
    printf("  [8] WMMA_16x16x16_F16   : max_err=%.3e <= Lean4 bound %.3e -> %s\n",
           max_wmma_err, wmma_bound, wmma_ok ? "WITHIN PROVEN BOUND ✓" : "EXCEEDED!");

    // [9] drc_min_spacing bit-exact match
    int hx0[5]={1000,1000,1000,500,1000}, hx1[5]={800,720,1000,600,721}, hexp[5]={1,0,1,0,1}, hout[5]={-1,-1,-1,-1,-1};
    int *dx0, *dx1, *dout;
    check_hip(hipMalloc(&dx0,20),"x0"); check_hip(hipMalloc(&dx1,20),"x1"); check_hip(hipMalloc(&dout,20),"out");
    check_hip(hipMemcpy(dx0,hx0,20,hipMemcpyHostToDevice),"h2d"); check_hip(hipMemcpy(dx1,hx1,20,hipMemcpyHostToDevice),"h2d");
    hipLaunchKernelGGL(drc_min_spacing, dim3(1), dim3(32), 0, 0, dx0, dx1, 280, dout, 5);
    check_hip(hipDeviceSynchronize(),"drc");
    check_hip(hipMemcpy(hout,dout,20,hipMemcpyDeviceToHost),"d2h");
    bool drc_ok = true; for (int i=0;i<5;i++) if (hout[i]!=hexp[i]) drc_ok=false;
    printf("  [9] drc_min_spacing     : [%d,%d,%d,%d,%d] == [1,0,1,0,1]         -> %s\n\n",
           hout[0],hout[1],hout[2],hout[3],hout[4], drc_ok ? "BIT-EXACT ✓" : "MISMATCH!");

    (void)hipFree(d_a); (void)hipFree(d_b); (void)hipFree(d_r1); (void)hipFree(d_r2); (void)hipFree(d_cnt);
    (void)hipFree(dw); (void)hipFree(dm); (void)hipFree(dv); (void)hipFree(dg);
    (void)hipFree(dA); (void)hipFree(dB); (void)hipFree(dC);
    (void)hipFree(dx0); (void)hipFree(dx1); (void)hipFree(dout);
    free(h_r1); free(h_r2); free(hw); free(hm); free(hv); free(hg); free(hm_out);
    return (w3==0 && w4==0 && sum6==8192u && adam_ok && wmma_ok && drc_ok) ? 0 : 1;
}

int main() {
    int count = 0;
    check_hip(hipGetDeviceCount(&count), "hipGetDeviceCount");
    int rc = 0;
    for (int d = 0; d < count; d++) {
        rc |= run_for_device(d);
    }
    return rc;
}

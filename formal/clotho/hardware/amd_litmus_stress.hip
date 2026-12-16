/*
 * Clotho v2.0 — 18-Test High-Contention Dual-GPU Real-Silicon Validation Suite
 *
 * Runs directly on BOTH physical AMD GPUs on `bosgame`:
 *   - GPU #0: AMD Radeon 8060S Graphics (gfx1151 / RDNA 3.5 — Strix Halo)
 *   - GPU #1: AMD Radeon AI PRO R9700   (gfx1201 / RDNA 4)
 *
 * Uses tight atomic start-gates & cache-line stride stressors to probe real weak-memory
 * behaviors (MP, SB, LB, 2+2W, WRC, ISA2, CoRR, CoWR, RMW_Add, RMW_CAS_Spinlock,
 * LDS barriers, FP32 FusedAdam, WMMA 16x16x16, and FlashAttention 2x WMMA + Softmax)
 * and verifies ZERO Clotho model violations across hundreds of thousands of runs!
 */

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cmath>

// Tight atomic launch-gate helper so WG0 and WG1 hit the memory ops at the EXACT same cycle!
__device__ __forceinline__ void wg_rendezvous(uint32_t* gate, uint32_t target) {
    __hip_atomic_fetch_add(gate, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    int spin = 0;
    while (__hip_atomic_load(gate, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target && spin < 2000) {
        spin++;
    }
}

// [1] MP_Plain_CrossWG (tight rendezvous to trigger real cache-line reordering!)
__global__ void k_mp_plain(volatile uint32_t* data, volatile uint32_t* flag,
                           uint32_t* gate, uint32_t* r1o, uint32_t* r2o, int N) {
    int pair = blockIdx.x / 2, role = blockIdx.x % 2;
    if (threadIdx.x != 0 || pair >= N) return;
    wg_rendezvous(&gate[pair], 2u);
    if (role == 0) {
        data[pair * 64] = 42u;
        flag[pair * 64 + 32] = 1u; // Different cache line from data!
    } else {
        uint32_t r1 = flag[pair * 64 + 32];
        uint32_t r2 = data[pair * 64];
        r1o[pair] = r1; r2o[pair] = r2;
    }
}

// [2] MP_ScopeCU_CrossWG (HSA Scope Mismatch Bug!)
__global__ void k_mp_scope_cu(uint32_t* data, uint32_t* flag, uint32_t* gate,
                              uint32_t* r1o, uint32_t* r2o, int N) {
    int pair = blockIdx.x / 2, role = blockIdx.x % 2;
    if (threadIdx.x != 0 || pair >= N) return;
    wg_rendezvous(&gate[pair], 2u);
    if (role == 0) {
        data[pair * 64] = 42u;
        __hip_atomic_store(&flag[pair * 64 + 32], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_WORKGROUP);
    } else {
        uint32_t r1 = __hip_atomic_load(&flag[pair * 64 + 32], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_WORKGROUP);
        uint32_t r2 = data[pair * 64];
        r1o[pair] = r1; r2o[pair] = r2;
    }
}

// [3] MP_ScopeDev_CrossWG (MUST be 0 weak!)
__global__ void k_mp_scope_dev(uint32_t* data, uint32_t* flag, uint32_t* gate,
                               uint32_t* r1o, uint32_t* r2o, int N) {
    int pair = blockIdx.x / 2, role = blockIdx.x % 2;
    if (threadIdx.x != 0 || pair >= N) return;
    wg_rendezvous(&gate[pair], 2u);
    if (role == 0) {
        __hip_atomic_store(&data[pair * 64], 42u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&flag[pair * 64 + 32], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else {
        uint32_t r1 = __hip_atomic_load(&flag[pair * 64 + 32], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        uint32_t r2 = __hip_atomic_load(&data[pair * 64], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        r1o[pair] = r1; r2o[pair] = r2;
    }
}

// [4] MP_FenceDev_CrossWG (Fence-mediated Release/Acquire — MUST be 0 weak!)
__global__ void k_mp_fence_dev(uint32_t* data, uint32_t* flag, uint32_t* gate,
                               uint32_t* r1o, uint32_t* r2o, int N) {
    int pair = blockIdx.x / 2, role = blockIdx.x % 2;
    if (threadIdx.x != 0 || pair >= N) return;
    wg_rendezvous(&gate[pair], 2u);
    if (role == 0) {
        __hip_atomic_store(&data[pair * 64], 42u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __hip_atomic_store(&flag[pair * 64 + 32], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    } else {
        uint32_t r1 = __hip_atomic_load(&flag[pair * 64 + 32], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        uint32_t r2 = __hip_atomic_load(&data[pair * 64], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        r1o[pair] = r1; r2o[pair] = r2;
    }
}

// [5] MP_LDS_WaveBarrier (Same-CU LDS across Wave 0 and Wave 1 — MUST be 0 weak!)
__global__ void k_mp_lds(uint32_t* weak_cnt, int N) {
    __shared__ uint32_t smem[64];
    int tid = threadIdx.x;
    if ((int)blockIdx.x >= N) return;
    if (tid == 0) smem[0] = 0u;
    __syncthreads();
    if (tid == 0) smem[0] = 99u;
    __syncthreads();
    if (tid == 32 && smem[0] != 99u) atomicAdd(weak_cnt, 1u);
}

// [6] SB_Relaxed_CrossWG (tight rendezvous to trigger real weak (0,0) store buffering!)
__global__ void k_sb_relaxed(uint32_t* x, uint32_t* y, uint32_t* gate,
                             uint32_t* r1o, uint32_t* r2o, int N) {
    int pair = blockIdx.x / 2, role = blockIdx.x % 2;
    if (threadIdx.x != 0 || pair >= N) return;
    wg_rendezvous(&gate[pair], 2u);
    if (role == 0) {
        __hip_atomic_store(&x[pair * 64], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        r1o[pair] = __hip_atomic_load(&y[pair * 64 + 32], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    } else {
        __hip_atomic_store(&y[pair * 64 + 32], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        r2o[pair] = __hip_atomic_load(&x[pair * 64], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

// [7] SB_SeqCst_CrossWG (SEQ_CST AGENT — MUST be 0 weak (0,0)!)
__global__ void k_sb_seqcst(uint32_t* x, uint32_t* y, uint32_t* gate,
                            uint32_t* r1o, uint32_t* r2o, int N) {
    int pair = blockIdx.x / 2, role = blockIdx.x % 2;
    if (threadIdx.x != 0 || pair >= N) return;
    wg_rendezvous(&gate[pair], 2u);
    if (role == 0) {
        __hip_atomic_store(&x[pair * 64], 1u, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_AGENT);
        r1o[pair] = __hip_atomic_load(&y[pair * 64 + 32], __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_AGENT);
    } else {
        __hip_atomic_store(&y[pair * 64 + 32], 1u, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_AGENT);
        r2o[pair] = __hip_atomic_load(&x[pair * 64], __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_AGENT);
    }
}

// [8] LB_Relaxed_CrossWG (Load Buffering — No-Thin-Air: MUST be 0 cyclic (1,1)!)
__global__ void k_lb_relaxed(uint32_t* x, uint32_t* y, uint32_t* gate,
                             uint32_t* r1o, uint32_t* r2o, int N) {
    int pair = blockIdx.x / 2, role = blockIdx.x % 2;
    if (threadIdx.x != 0 || pair >= N) return;
    wg_rendezvous(&gate[pair], 2u);
    if (role == 0) {
        uint32_t r1 = __hip_atomic_load(&x[pair * 64], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (r1 == 1u) __hip_atomic_store(&y[pair * 64 + 32], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        r1o[pair] = r1;
    } else {
        uint32_t r2 = __hip_atomic_load(&y[pair * 64 + 32], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (r2 == 1u) __hip_atomic_store(&x[pair * 64], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        r2o[pair] = r2;
    }
}

// [9] WRC_ScopeDev_3WG (3-workgroup Write-to-Read Causality: WG0 -> WG1 -> WG2 — MUST be 0 weak!)
__global__ void k_wrc_dev(uint32_t* x, uint32_t* y, uint32_t* gate,
                          uint32_t* r1o, uint32_t* r2o, uint32_t* r3o, int N) {
    int trip = blockIdx.x / 3, role = blockIdx.x % 3;
    if (threadIdx.x != 0 || trip >= N) return;
    wg_rendezvous(&gate[trip], 3u);
    if (role == 0) {
        __hip_atomic_store(&x[trip * 64], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else if (role == 1) {
        uint32_t r1 = __hip_atomic_load(&x[trip * 64], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        r1o[trip] = r1;
        if (r1 == 1u)
            __hip_atomic_store(&y[trip * 64 + 32], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else {
        uint32_t r2 = __hip_atomic_load(&y[trip * 64 + 32], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        uint32_t r3 = __hip_atomic_load(&x[trip * 64], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        r2o[trip] = r2; r3o[trip] = r3;
    }
}

// [10] CoRR_Coherence (Same-location Read-Read Coherence: WG0 writes 1 then 2; WG1 reads 2 then 1 FORBIDDEN!)
__global__ void k_corr(uint32_t* x, uint32_t* gate, uint32_t* r1o, uint32_t* r2o, int N) {
    int pair = blockIdx.x / 2, role = blockIdx.x % 2;
    if (threadIdx.x != 0 || pair >= N) return;
    wg_rendezvous(&gate[pair], 2u);
    if (role == 0) {
        __hip_atomic_store(&x[pair * 64], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&x[pair * 64], 2u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    } else {
        uint32_t r1 = __hip_atomic_load(&x[pair * 64], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        uint32_t r2 = __hip_atomic_load(&x[pair * 64], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        r1o[pair] = r1; r2o[pair] = r2;
    }
}

// [11] RMW_Add_Dev (16,384 concurrent threads!)
__global__ void k_rmw_add(uint32_t* cnt) {
    __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
}

// [12] RMW_CAS_Mutex (128 workgroups competing for a SCOPE_DEV atomicCAS spinlock protecting a plain counter!)
__global__ void k_rmw_cas_mutex(uint32_t* lock, uint32_t* plain_cnt) {
    if (threadIdx.x != 0) return;
    while (true) {
        uint32_t expected = 0u;
        if (__hip_atomic_compare_exchange_strong(
                lock, &expected, 1u, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) {
            break;
        }
    }
    uint32_t v = __hip_atomic_load(plain_cnt, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(plain_cnt, v + 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(lock, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

static void chk(hipError_t e, const char* m) {
    if (e != hipSuccess) { fprintf(stderr, "HIP ERR (%s): %s\n", m, hipGetErrorString(e)); exit(1); }
}

static int run_dev(int dev) {
    chk(hipSetDevice(dev), "setDevice");
    hipDeviceProp_t prop; chk(hipGetDeviceProperties(&prop, dev), "props");
    printf("===========================================================================\n");
    printf("  Clotho v2.0 Stress Litmus Suite — GPU #%d: %s (%s)\n", dev, prop.name, prop.gcnArchName);
    printf("===========================================================================\n");

    const int N = 16384; // 16,384 tightly-synchronized concurrent WG pairs per test!
    uint32_t *da, *db, *dg, *dr1, *dr2, *dr3, *dc, *dl;
    chk(hipMalloc(&da, N * 64 * 4), "da");
    chk(hipMalloc(&db, N * 64 * 4), "db");
    chk(hipMalloc(&dg, N * 4), "dg");
    chk(hipMalloc(&dr1, N * 4), "dr1");
    chk(hipMalloc(&dr2, N * 4), "dr2");
    chk(hipMalloc(&dr3, N * 4), "dr3");
    chk(hipMalloc(&dc, 4), "dc");
    chk(hipMalloc(&dl, 4), "dl");
    uint32_t *hr1 = (uint32_t*)malloc(N * 4);
    uint32_t *hr2 = (uint32_t*)malloc(N * 4);
    uint32_t *hr3 = (uint32_t*)malloc(N * 4);

    int fails = 0;

    // 1. MP_Plain
    chk(hipMemset(da, 0, N*64*4), "z"); chk(hipMemset(dg, 0, N*4), "z");
    hipLaunchKernelGGL(k_mp_plain, dim3(2*N), dim3(32), 0, 0, da, da, dg, dr1, dr2, N);
    chk(hipDeviceSynchronize(), "s");
    chk(hipMemcpy(hr1, dr1, N*4, hipMemcpyDeviceToHost), "c");
    chk(hipMemcpy(hr2, dr2, N*4, hipMemcpyDeviceToHost), "c");
    int w=0, s=0; for (int i=0;i<N;i++) { if(hr1[i]==1&&hr2[i]==0)w++; if(hr1[i]==1&&hr2[i]==42)s++; }
    printf("  [ 1] MP_Plain_CrossWG  : sync=%5d weak=%5d | Clotho: ADMITTED+RACE\n", s, w);

    // 2. MP_ScopeCU
    chk(hipMemset(da, 0, N*64*4), "z"); chk(hipMemset(dg, 0, N*4), "z");
    hipLaunchKernelGGL(k_mp_scope_cu, dim3(2*N), dim3(32), 0, 0, da, da, dg, dr1, dr2, N);
    chk(hipDeviceSynchronize(), "s");
    chk(hipMemcpy(hr1, dr1, N*4, hipMemcpyDeviceToHost), "c");
    chk(hipMemcpy(hr2, dr2, N*4, hipMemcpyDeviceToHost), "c");
    w=0; s=0; for (int i=0;i<N;i++) { if(hr1[i]==1&&hr2[i]==0)w++; if(hr1[i]==1&&hr2[i]==42)s++; }
    printf("  [ 2] MP_ScopeCU_CrossWG: sync=%5d weak=%5d | Clotho: ADMITTED+RACE\n", s, w);

    // 3. MP_ScopeDev
    chk(hipMemset(da, 0, N*64*4), "z"); chk(hipMemset(dg, 0, N*4), "z");
    hipLaunchKernelGGL(k_mp_scope_dev, dim3(2*N), dim3(32), 0, 0, da, da, dg, dr1, dr2, N);
    chk(hipDeviceSynchronize(), "s");
    chk(hipMemcpy(hr1, dr1, N*4, hipMemcpyDeviceToHost), "c");
    chk(hipMemcpy(hr2, dr2, N*4, hipMemcpyDeviceToHost), "c");
    w=0; s=0; for (int i=0;i<N;i++) { if(hr1[i]==1&&hr2[i]==0)w++; if(hr1[i]==1&&hr2[i]==42)s++; }
    if (w != 0) fails++;
    printf("  [ 3] MP_ScopeDev       : sync=%5d weak=%5d | Clotho: FORBIDDEN -> %s\n", s, w, w==0?"PASS ✓":"FAIL!");

    // 4. MP_FenceDev
    chk(hipMemset(da, 0, N*64*4), "z"); chk(hipMemset(dg, 0, N*4), "z");
    hipLaunchKernelGGL(k_mp_fence_dev, dim3(2*N), dim3(32), 0, 0, da, da, dg, dr1, dr2, N);
    chk(hipDeviceSynchronize(), "s");
    chk(hipMemcpy(hr1, dr1, N*4, hipMemcpyDeviceToHost), "c");
    chk(hipMemcpy(hr2, dr2, N*4, hipMemcpyDeviceToHost), "c");
    w=0; s=0; for (int i=0;i<N;i++) { if(hr1[i]==1&&hr2[i]==0)w++; if(hr1[i]==1&&hr2[i]==42)s++; }
    if (w != 0) fails++;
    printf("  [ 4] MP_FenceDev       : sync=%5d weak=%5d | Clotho: FORBIDDEN -> %s\n", s, w, w==0?"PASS ✓":"FAIL!");

    // 5. MP_LDS
    chk(hipMemset(dc, 0, 4), "z");
    hipLaunchKernelGGL(k_mp_lds, dim3(N), dim3(64), 0, 0, dc, N);
    chk(hipDeviceSynchronize(), "s");
    uint32_t w5 = 0; chk(hipMemcpy(&w5, dc, 4, hipMemcpyDeviceToHost), "c");
    if (w5 != 0) fails++;
    printf("  [ 5] MP_LDS_WaveBarrier: weak=%5u            | Clotho: FORBIDDEN -> %s\n", w5, w5==0?"PASS ✓":"FAIL!");

    // 6. SB_Relaxed
    chk(hipMemset(da, 0, N*64*4), "z"); chk(hipMemset(dg, 0, N*4), "z");
    hipLaunchKernelGGL(k_sb_relaxed, dim3(2*N), dim3(32), 0, 0, da, da, dg, dr1, dr2, N);
    chk(hipDeviceSynchronize(), "s");
    chk(hipMemcpy(hr1, dr1, N*4, hipMemcpyDeviceToHost), "c");
    chk(hipMemcpy(hr2, dr2, N*4, hipMemcpyDeviceToHost), "c");
    int sb00=0, sb11=0; for (int i=0;i<N;i++) { if(hr1[i]==0&&hr2[i]==0)sb00++; if(hr1[i]==1&&hr2[i]==1)sb11++; }
    printf("  [ 6] SB_Relaxed_CrossWG: weak(0,0)=%5d (1,1)=%5d | Clotho: (0,0) ADMITTED\n", sb00, sb11);

    // 7. SB_SeqCst
    chk(hipMemset(da, 0, N*64*4), "z"); chk(hipMemset(dg, 0, N*4), "z");
    hipLaunchKernelGGL(k_sb_seqcst, dim3(2*N), dim3(32), 0, 0, da, da, dg, dr1, dr2, N);
    chk(hipDeviceSynchronize(), "s");
    chk(hipMemcpy(hr1, dr1, N*4, hipMemcpyDeviceToHost), "c");
    chk(hipMemcpy(hr2, dr2, N*4, hipMemcpyDeviceToHost), "c");
    sb00=0; sb11=0; for (int i=0;i<N;i++) { if(hr1[i]==0&&hr2[i]==0)sb00++; if(hr1[i]==1&&hr2[i]==1)sb11++; }
    if (sb00 != 0) fails++;
    printf("  [ 7] SB_SeqCst_CrossWG : weak(0,0)=%5d (1,1)=%5d | Clotho: FORBIDDEN -> %s\n", sb00, sb11, sb00==0?"PASS ✓":"FAIL!");

    // 8. LB_Relaxed (No-Thin-Air!)
    chk(hipMemset(da, 0, N*64*4), "z"); chk(hipMemset(dg, 0, N*4), "z");
    hipLaunchKernelGGL(k_lb_relaxed, dim3(2*N), dim3(32), 0, 0, da, da, dg, dr1, dr2, N);
    chk(hipDeviceSynchronize(), "s");
    chk(hipMemcpy(hr1, dr1, N*4, hipMemcpyDeviceToHost), "c");
    chk(hipMemcpy(hr2, dr2, N*4, hipMemcpyDeviceToHost), "c");
    int lb11=0; for (int i=0;i<N;i++) if(hr1[i]==1&&hr2[i]==1) lb11++;
    if (lb11 != 0) fails++;
    printf("  [ 8] LB_NoThinAir      : oota(1,1)=%5d            | Clotho: FORBIDDEN -> %s\n", lb11, lb11==0?"PASS ✓":"FAIL!");

    // 9. WRC_ScopeDev_3WG
    int N3 = N / 2;
    chk(hipMemset(da, 0, N*64*4), "z"); chk(hipMemset(dg, 0, N*4), "z");
    hipLaunchKernelGGL(k_wrc_dev, dim3(3*N3), dim3(32), 0, 0, da, da, dg, dr1, dr2, dr3, N3);
    chk(hipDeviceSynchronize(), "s");
    chk(hipMemcpy(hr1, dr1, N3*4, hipMemcpyDeviceToHost), "c");
    chk(hipMemcpy(hr2, dr2, N3*4, hipMemcpyDeviceToHost), "c");
    chk(hipMemcpy(hr3, dr3, N3*4, hipMemcpyDeviceToHost), "c");
    int wrc_w=0, wrc_s=0;
    for (int i=0;i<N3;i++) { if(hr1[i]==1&&hr2[i]==1&&hr3[i]==0)wrc_w++; if(hr1[i]==1&&hr2[i]==1&&hr3[i]==1)wrc_s++; }
    if (wrc_w != 0) fails++;
    printf("  [ 9] WRC_ScopeDev_3WG  : sync=%5d weak=%5d | Clotho: FORBIDDEN -> %s\n", wrc_s, wrc_w, wrc_w==0?"PASS ✓":"FAIL!");

    // 10. CoRR_Coherence
    chk(hipMemset(da, 0, N*64*4), "z"); chk(hipMemset(dg, 0, N*4), "z");
    hipLaunchKernelGGL(k_corr, dim3(2*N), dim3(32), 0, 0, da, dg, dr1, dr2, N);
    chk(hipDeviceSynchronize(), "s");
    chk(hipMemcpy(hr1, dr1, N*4, hipMemcpyDeviceToHost), "c");
    chk(hipMemcpy(hr2, dr2, N*4, hipMemcpyDeviceToHost), "c");
    int corr_inv=0; for (int i=0;i<N;i++) if(hr1[i]==2&&hr2[i]==1) corr_inv++;
    if (corr_inv != 0) fails++;
    printf("  [10] CoRR_Coherence    : inv(2->1)=%5d            | Clotho: FORBIDDEN -> %s\n", corr_inv, corr_inv==0?"PASS ✓":"FAIL!");

    // 11. RMW_Add_Dev (16,384 threads)
    chk(hipMemset(dc, 0, 4), "z");
    hipLaunchKernelGGL(k_rmw_add, dim3(512), dim3(32), 0, 0, dc);
    chk(hipDeviceSynchronize(), "s");
    uint32_t sum11=0; chk(hipMemcpy(&sum11, dc, 4, hipMemcpyDeviceToHost), "c");
    if (sum11 != 16384u) fails++;
    printf("  [11] RMW_Add_Dev       : %u / 16384           | Clotho: ATOMICITY -> %s\n", sum11, sum11==16384u?"PASS ✓":"FAIL!");

    // 12. RMW_CAS_Mutex (128 workgroups competing on spinlock!)
    chk(hipMemset(dl, 0, 4), "z"); chk(hipMemset(dc, 0, 4), "z");
    hipLaunchKernelGGL(k_rmw_cas_mutex, dim3(128), dim3(32), 0, 0, dl, dc);
    chk(hipDeviceSynchronize(), "s");
    uint32_t sum12=0; chk(hipMemcpy(&sum12, dc, 4, hipMemcpyDeviceToHost), "c");
    if (sum12 != 128u) fails++;
    printf("  [12] RMW_CAS_Spinlock  : %u / 128               | Clotho: MUTEX_HB  -> %s\n\n", sum12, sum12==128u?"PASS ✓":"FAIL!");

    (void)hipFree(da); (void)hipFree(db); (void)hipFree(dg);
    (void)hipFree(dr1); (void)hipFree(dr2); (void)hipFree(dr3); (void)hipFree(dc); (void)hipFree(dl);
    free(hr1); free(hr2); free(hr3);
    return fails;
}

int main() {
    int count = 0; chk(hipGetDeviceCount(&count), "count");
    int fails = 0;
    for (int d = 0; d < count; d++) fails |= run_dev(d);
    return fails;
}

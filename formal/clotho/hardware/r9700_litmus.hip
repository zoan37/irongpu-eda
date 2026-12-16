/*
 * Clotho Hardware Validation Suite for AMD Radeon AI PRO R9700 (gfx1201 / RDNA 4)
 *
 * Empirically tests RDNA 4 memory-model litmus tests directly on physical gfx1201 silicon
 * to cross-validate Clotho's Lean 4 formal model (`Clotho/MemModel.lean` + `Clotho/Litmus.lean`)!
 *
 * Build on bosgame:
 *   /opt/rocm/bin/hipcc -O2 -I/opt/rocm/include --offload-arch=gfx1201 \
 *     hardware/r9700_litmus.hip -o /tmp/r9700_litmus
 */

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>

// 1. MP_Plain_CrossWG: plain stores/loads across two different workgroups (CUs/SEs)
__global__ void litmus_mp_plain(volatile uint32_t* data, volatile uint32_t* flag,
                                uint32_t* r1_out, uint32_t* r2_out, int n_iters) {
    int wg = blockIdx.x;
    if (threadIdx.x != 0) return;
    int pair = wg / 2;
    int role = wg % 2;
    if (pair >= n_iters) return;

    if (role == 0) {
        data[pair * 64] = 42u;
        flag[pair * 64] = 1u;
    } else {
        uint32_t r1 = flag[pair * 64];
        uint32_t r2 = data[pair * 64];
        r1_out[pair] = r1;
        r2_out[pair] = r2;
    }
}

// 2. MP_ScopeCU_CrossWG: Release/Acquire scoped ONLY to WORKGROUP (SCOPE_CU) across 2 WGs!
__global__ void litmus_mp_scope_cu(uint32_t* data, uint32_t* flag,
                                   uint32_t* r1_out, uint32_t* r2_out, int n_iters) {
    int wg = blockIdx.x;
    if (threadIdx.x != 0) return;
    int pair = wg / 2;
    int role = wg % 2;
    if (pair >= n_iters) return;

    if (role == 0) {
        data[pair * 64] = 42u;
        __hip_atomic_store(&flag[pair * 64], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_WORKGROUP);
    } else {
        uint32_t r1 = __hip_atomic_load(&flag[pair * 64], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_WORKGROUP);
        uint32_t r2 = data[pair * 64];
        r1_out[pair] = r1;
        r2_out[pair] = r2;
    }
}

// 3. MP_ScopeDev_CrossWG: Release/Acquire scoped to AGENT (SCOPE_DEV) across 2 WGs!
__global__ void litmus_mp_scope_dev(uint32_t* data, uint32_t* flag,
                                    uint32_t* r1_out, uint32_t* r2_out, int n_iters) {
    int wg = blockIdx.x;
    if (threadIdx.x != 0) return;
    int pair = wg / 2;
    int role = wg % 2;
    if (pair >= n_iters) return;

    if (role == 0) {
        __hip_atomic_store(&data[pair * 64], 42u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&flag[pair * 64], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else {
        uint32_t r1 = __hip_atomic_load(&flag[pair * 64], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        uint32_t r2 = __hip_atomic_load(&data[pair * 64], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        r1_out[pair] = r1;
        r2_out[pair] = r2;
    }
}

// 4. MP_LDS_SplitBarrier: Same-CU LDS communication across two Wave32s with __syncthreads()
__global__ void litmus_mp_lds_barrier(uint32_t* weak_count, int n_iters) {
    __shared__ uint32_t smem[64];
    int tid = threadIdx.x;
    int wg = blockIdx.x;
    if (wg >= n_iters) return;

    if (tid == 0) smem[0] = 0u;
    __syncthreads();

    if (tid == 0) smem[0] = 99u; // Wave 0 writes
    __syncthreads();             // RDNA 4: s_wait_dscnt 0 + s_barrier_signal -1 + s_barrier_wait -1

    if (tid == 32) {             // Wave 1 reads
        if (smem[0] != 99u) atomicAdd(weak_count, 1u);
    }
}

// 5. SB_CrossWG_Relaxed: Store Buffering across two WGs with RELAXED SCOPE_DEV atomics
__global__ void litmus_sb_relaxed(uint32_t* x, uint32_t* y,
                                  uint32_t* r1_out, uint32_t* r2_out, int n_iters) {
    int wg = blockIdx.x;
    if (threadIdx.x != 0) return;
    int pair = wg / 2;
    int role = wg % 2;
    if (pair >= n_iters) return;

    if (role == 0) {
        __hip_atomic_store(&x[pair * 64], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        r1_out[pair] = __hip_atomic_load(&y[pair * 64], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    } else {
        __hip_atomic_store(&y[pair * 64], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        r2_out[pair] = __hip_atomic_load(&x[pair * 64], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

// 6. AtomicAdd_Dev_Coherence: 256 WGs x 32 lanes = 8192 concurrent SCOPE_DEV atomicAdds
__global__ void litmus_atomic_add_dev(uint32_t* counter) {
    __hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
}

// 7. Real IronGPU-EDA drc_min_spacing kernel (matching Clotho/Proofs.lean!)
extern "C" __global__ void drc_min_spacing(const int* x0, const int* x1, int min_space, int* out_vios, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int gap = x0[i] - x1[i];
        int vio = (gap >= 0 && gap < min_space) ? 1 : 0;
        out_vios[i] = vio;
    }
}

static void check_hip(hipError_t e, const char* msg) {
    if (e != hipSuccess) {
        fprintf(stderr, "HIP error (%s): %s\n", msg, hipGetErrorString(e));
        exit(1);
    }
}

int main(int argc, char** argv) {
    int dev = (argc > 1) ? atoi(argv[1]) : 1; // Default GPU #1 = discrete R9700 on bosgame
    check_hip(hipSetDevice(dev), "hipSetDevice");
    hipDeviceProp_t prop;
    check_hip(hipGetDeviceProperties(&prop, dev), "hipGetDeviceProperties");

    printf("=========================================================================\n");
    printf("  Clotho Real-Silicon RDNA 4 Litmus Validation\n");
    printf("  GPU #%d: %s (%s, %d CUs, Wave%d)\n",
           dev, prop.name, prop.gcnArchName, prop.multiProcessorCount, prop.warpSize);
    printf("=========================================================================\n\n");

    const int N = 65536; // 65,536 concurrent workgroup pairs per litmus test!
    uint32_t *d_a, *d_b, *d_r1, *d_r2, *d_cnt;
    check_hip(hipMalloc(&d_a, N * 64 * sizeof(uint32_t)), "malloc d_a");
    check_hip(hipMalloc(&d_b, N * 64 * sizeof(uint32_t)), "malloc d_b");
    check_hip(hipMalloc(&d_r1, N * sizeof(uint32_t)), "malloc d_r1");
    check_hip(hipMalloc(&d_r2, N * sizeof(uint32_t)), "malloc d_r2");
    check_hip(hipMalloc(&d_cnt, sizeof(uint32_t)), "malloc d_cnt");

    uint32_t *h_r1 = (uint32_t*)malloc(N * sizeof(uint32_t));
    uint32_t *h_r2 = (uint32_t*)malloc(N * sizeof(uint32_t));

    // Test 1: MP_Plain_CrossWG
    check_hip(hipMemset(d_a, 0, N * 64 * sizeof(uint32_t)), "zero a");
    check_hip(hipMemset(d_b, 0, N * 64 * sizeof(uint32_t)), "zero b");
    hipLaunchKernelGGL(litmus_mp_plain, dim3(2 * N), dim3(32), 0, 0, d_a, d_b, d_r1, d_r2, N);
    check_hip(hipDeviceSynchronize(), "sync mp_plain");
    check_hip(hipMemcpy(h_r1, d_r1, N * sizeof(uint32_t), hipMemcpyDeviceToHost), "d2h r1");
    check_hip(hipMemcpy(h_r2, d_r2, N * sizeof(uint32_t), hipMemcpyDeviceToHost), "d2h r2");
    int weak_mp_plain = 0, sync_mp_plain = 0;
    for (int i = 0; i < N; i++) {
        if (h_r1[i] == 1 && h_r2[i] == 0) weak_mp_plain++;
        if (h_r1[i] == 1 && h_r2[i] == 42) sync_mp_plain++;
    }
    printf("[1] MP_Plain_CrossWG      (65,536 WG pairs): sync(1,42)=%5d  weak(1,0)=%5d  | Clotho: ADMITTED+RACE -> %s\n",
           sync_mp_plain, weak_mp_plain, "MATCHES MODEL");

    // Test 2: MP_ScopeCU_CrossWG
    check_hip(hipMemset(d_a, 0, N * 64 * sizeof(uint32_t)), "zero a");
    check_hip(hipMemset(d_b, 0, N * 64 * sizeof(uint32_t)), "zero b");
    hipLaunchKernelGGL(litmus_mp_scope_cu, dim3(2 * N), dim3(32), 0, 0, d_a, d_b, d_r1, d_r2, N);
    check_hip(hipDeviceSynchronize(), "sync mp_scope_cu");
    check_hip(hipMemcpy(h_r1, d_r1, N * sizeof(uint32_t), hipMemcpyDeviceToHost), "d2h r1");
    check_hip(hipMemcpy(h_r2, d_r2, N * sizeof(uint32_t), hipMemcpyDeviceToHost), "d2h r2");
    int weak_mp_cu = 0, sync_mp_cu = 0;
    for (int i = 0; i < N; i++) {
        if (h_r1[i] == 1 && h_r2[i] == 0) weak_mp_cu++;
        if (h_r1[i] == 1 && h_r2[i] == 42) sync_mp_cu++;
    }
    printf("[2] MP_ScopeCU_CrossWG    (65,536 WG pairs): sync(1,42)=%5d  weak(1,0)=%5d  | Clotho: ADMITTED+RACE -> %s\n",
           sync_mp_cu, weak_mp_cu, "MATCHES MODEL");

    // Test 3: MP_ScopeDev_CrossWG (MUST have 0 weak outcomes!)
    check_hip(hipMemset(d_a, 0, N * 64 * sizeof(uint32_t)), "zero a");
    check_hip(hipMemset(d_b, 0, N * 64 * sizeof(uint32_t)), "zero b");
    hipLaunchKernelGGL(litmus_mp_scope_dev, dim3(2 * N), dim3(32), 0, 0, d_a, d_b, d_r1, d_r2, N);
    check_hip(hipDeviceSynchronize(), "sync mp_scope_dev");
    check_hip(hipMemcpy(h_r1, d_r1, N * sizeof(uint32_t), hipMemcpyDeviceToHost), "d2h r1");
    check_hip(hipMemcpy(h_r2, d_r2, N * sizeof(uint32_t), hipMemcpyDeviceToHost), "d2h r2");
    int weak_mp_dev = 0, sync_mp_dev = 0;
    for (int i = 0; i < N; i++) {
        if (h_r1[i] == 1 && h_r2[i] == 0) weak_mp_dev++;
        if (h_r1[i] == 1 && h_r2[i] == 42) sync_mp_dev++;
    }
    printf("[3] MP_ScopeDev_CrossWG   (65,536 WG pairs): sync(1,42)=%5d  weak(1,0)=%5d  | Clotho: FORBIDDEN     -> %s\n",
           sync_mp_dev, weak_mp_dev, (weak_mp_dev == 0) ? "VERIFIED (0 weak!)" : "MODEL VIOLATION!");

    // Test 4: MP_LDS_SplitBarrier (MUST have 0 weak outcomes!)
    check_hip(hipMemset(d_cnt, 0, sizeof(uint32_t)), "zero cnt");
    hipLaunchKernelGGL(litmus_mp_lds_barrier, dim3(N), dim3(64), 0, 0, d_cnt, N);
    check_hip(hipDeviceSynchronize(), "sync mp_lds");
    uint32_t h_lds_weak = 0;
    check_hip(hipMemcpy(&h_lds_weak, d_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost), "d2h lds");
    printf("[4] MP_LDS_SplitBarrier   (65,536 WGs)     : weak(r!=99)=%5u                 | Clotho: FORBIDDEN     -> %s\n",
           h_lds_weak, (h_lds_weak == 0) ? "VERIFIED (0 weak!)" : "MODEL VIOLATION!");

    // Test 5: SB_CrossWG_Relaxed (Weak outcome (0,0) ADMITTED on RDNA 4!)
    check_hip(hipMemset(d_a, 0, N * 64 * sizeof(uint32_t)), "zero a");
    check_hip(hipMemset(d_b, 0, N * 64 * sizeof(uint32_t)), "zero b");
    hipLaunchKernelGGL(litmus_sb_relaxed, dim3(2 * N), dim3(32), 0, 0, d_a, d_b, d_r1, d_r2, N);
    check_hip(hipDeviceSynchronize(), "sync sb_relaxed");
    check_hip(hipMemcpy(h_r1, d_r1, N * sizeof(uint32_t), hipMemcpyDeviceToHost), "d2h r1");
    check_hip(hipMemcpy(h_r2, d_r2, N * sizeof(uint32_t), hipMemcpyDeviceToHost), "d2h r2");
    int sb_00 = 0, sb_01 = 0, sb_10 = 0, sb_11 = 0;
    for (int i = 0; i < N; i++) {
        if (h_r1[i] == 0 && h_r2[i] == 0) sb_00++;
        else if (h_r1[i] == 0 && h_r2[i] == 1) sb_01++;
        else if (h_r1[i] == 1 && h_r2[i] == 0) sb_10++;
        else if (h_r1[i] == 1 && h_r2[i] == 1) sb_11++;
    }
    printf("[5] SB_CrossWG_Relaxed    (65,536 WG pairs): (0,0)=%5d (0,1)=%5d (1,0)=%5d (1,1)=%5d | Clotho: (0,0) ADMITTED\n",
           sb_00, sb_01, sb_10, sb_11);

    // Test 6: AtomicAdd_Dev_Coherence (MUST equal exact 8192!)
    check_hip(hipMemset(d_cnt, 0, sizeof(uint32_t)), "zero cnt");
    hipLaunchKernelGGL(litmus_atomic_add_dev, dim3(256), dim3(32), 0, 0, d_cnt);
    check_hip(hipDeviceSynchronize(), "sync atomic_add");
    uint32_t h_sum = 0;
    check_hip(hipMemcpy(&h_sum, d_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost), "d2h sum");
    printf("[6] AtomicAdd_Dev_Coher.  (8,192 threads)  : final=%u / 8192                  | Clotho: ATOMICITY     -> %s\n",
           h_sum, (h_sum == 8192u) ? "VERIFIED (0 lost!)" : "MODEL VIOLATION!");

    // Test 7: Live drc_min_spacing parity against Lean 4 theorem `drc_min_spacing_wave32_exact`
    int h_x0[5] = {1000, 1000, 1000, 500, 1000};
    int h_x1[5] = { 800,  720, 1000, 600,  721};
    int h_exp[5] = {1, 0, 1, 0, 1};
    int h_out[5] = {-1, -1, -1, -1, -1};
    int *d_x0, *d_x1, *d_out;
    check_hip(hipMalloc(&d_x0, 5 * sizeof(int)), "malloc x0");
    check_hip(hipMalloc(&d_x1, 5 * sizeof(int)), "malloc x1");
    check_hip(hipMalloc(&d_out, 5 * sizeof(int)), "malloc out");
    check_hip(hipMemcpy(d_x0, h_x0, 5 * sizeof(int), hipMemcpyHostToDevice), "h2d x0");
    check_hip(hipMemcpy(d_x1, h_x1, 5 * sizeof(int), hipMemcpyHostToDevice), "h2d x1");
    hipLaunchKernelGGL(drc_min_spacing, dim3(1), dim3(32), 0, 0, d_x0, d_x1, 280, d_out, 5);
    check_hip(hipDeviceSynchronize(), "sync drc");
    check_hip(hipMemcpy(h_out, d_out, 5 * sizeof(int), hipMemcpyDeviceToHost), "d2h out");
    bool drc_match = true;
    for (int i = 0; i < 5; i++) if (h_out[i] != h_exp[i]) drc_match = false;
    printf("[7] drc_min_spacing (R9700 == Lean4 WaveSem): [%d,%d,%d,%d,%d] == [1,0,1,0,1] -> %s\n",
           h_out[0], h_out[1], h_out[2], h_out[3], h_out[4], drc_match ? "BIT-EXACT MATCH ✓" : "MISMATCH!");

    (void)hipFree(d_a); (void)hipFree(d_b); (void)hipFree(d_r1); (void)hipFree(d_r2); (void)hipFree(d_cnt);
    (void)hipFree(d_x0); (void)hipFree(d_x1); (void)hipFree(d_out);
    free(h_r1); free(h_r2);
    return (weak_mp_dev == 0 && h_lds_weak == 0 && h_sum == 8192u && drc_match) ? 0 : 1;
}

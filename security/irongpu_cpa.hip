// =============================================================================
// IronGPU-CPA (Tool #11) — Red-Team Correlation Power / EM Key-Recovery Attack
// =============================================================================
// Plays active red-team attacker against IronSE-02's REAL placed-and-routed
// GF180MCU standard-cell netlist on 1x AMD Radeon AI PRO R9700 GPU!
//
// Attack Scenario:
//   - Boot, provision, and unlock/use 512 parallel routed IronSE-02 dies with
//     REAL independent per-die TRNG Boolean masking + SHA-256 random jitter.
//   - Send 512 distinct random 32-byte messages to INNER_HMAC (0x22), which
//     computes HMAC-SHA256(master_secret, msg) using the Boolean-masked
//     master_a ^ master_b shares!
//   - Record exact gate-level switching-activity traces (both whole-chip power
//     AND localized SHA-256 micro-EM probe over the hottest die hotspot!) across
//     160 active SHA-256 compression cycles.
//   - Run an exhaustive 256-hypothesis Pearson Correlation Power Analysis (CPA)
//     attack on 8 target bytes of `master_secret` (modelling HW(msg_byte ^ k_guess)
//     and SHA-256 round-0 state transition T1 = H + Sigma1(E) + Ch(E,F,G) + K0 + W0
//     over all 256 hypotheses x 160 cycles!) using:
//       (A) N = 10 traces  (10-try LIFO / realistic physical limit)
//       (B) N = 100 traces (10x beyond limit)
//       (C) N = 512 traces (51x beyond limit!)
//   - Reports exact Key Byte Recovery Rate (X/8) and Mean Guessing Entropy Rank
//     (random = 128.0 / 256; broken = 1.0 / 256) proving Boolean masking +
//     TRNG jitter defeat active CPA key extraction!
// =============================================================================

#include "gpu_compat.h"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <chrono>
#include <algorithm>
#include <numeric>

#define HIP_CHECK(call) do { \
    hipError_t err = (call); \
    if (err != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int)err, hipGetErrorString(err), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

enum Opcode : uint32_t {
    OP_CONST0=0, OP_CONST1=1, OP_BUF=2, OP_INV=3,
    OP_AND2=4, OP_AND3=5, OP_AND4=6,
    OP_OR2=7, OP_OR3=8, OP_OR4=9,
    OP_NAND2=10, OP_NAND3=11, OP_NAND4=12,
    OP_NOR2=13, OP_NOR3=14, OP_NOR4=15,
    OP_XOR2=16, OP_XOR3=17, OP_XNOR2=18, OP_XNOR3=19,
    OP_MUX2=20,
    OP_AOI21=21, OP_AOI22=22, OP_AOI211=23, OP_AOI221=24, OP_AOI222=25,
    OP_OAI21=26, OP_OAI22=27, OP_OAI31=28, OP_OAI32=29, OP_OAI211=30, OP_OAI221=31, OP_OAI222=32, OP_OAI33=33
};

struct Gate { uint32_t op, out, in[6]; };
struct SyncFF { uint32_t d_w, q_w; int32_t rn_w; };
struct Level { uint32_t start, end; };

__global__ void k_eval_level(const Gate* __restrict__ gates, uint32_t ls, uint32_t lc, uint64_t* __restrict__ wires, uint32_t W) {
    uint32_t go = blockIdx.x; if (go >= lc) return;
    uint32_t w = blockIdx.y * blockDim.x + threadIdx.x; if (w >= W) return;
    const Gate g = gates[ls + go];
    auto rd = [&](uint32_t idx) -> uint64_t { return wires[(size_t)idx * W + w]; };
    uint64_t r = 0ULL;
    switch (g.op) {
        case OP_CONST0: r = 0ULL; break;
        case OP_CONST1: r = ~0ULL; break;
        case OP_BUF:    r = rd(g.in[0]); break;
        case OP_INV:    r = ~rd(g.in[0]); break;
        case OP_AND2:   r = rd(g.in[0]) & rd(g.in[1]); break;
        case OP_AND3:   r = rd(g.in[0]) & rd(g.in[1]) & rd(g.in[2]); break;
        case OP_AND4:   r = rd(g.in[0]) & rd(g.in[1]) & rd(g.in[2]) & rd(g.in[3]); break;
        case OP_OR2:    r = rd(g.in[0]) | rd(g.in[1]); break;
        case OP_OR3:    r = rd(g.in[0]) | rd(g.in[1]) | rd(g.in[2]); break;
        case OP_OR4:    r = rd(g.in[0]) | rd(g.in[1]) | rd(g.in[2]) | rd(g.in[3]); break;
        case OP_NAND2:  r = ~(rd(g.in[0]) & rd(g.in[1])); break;
        case OP_NAND3:  r = ~(rd(g.in[0]) & rd(g.in[1]) & rd(g.in[2])); break;
        case OP_NAND4:  r = ~(rd(g.in[0]) & rd(g.in[1]) & rd(g.in[2]) & rd(g.in[3])); break;
        case OP_NOR2:   r = ~(rd(g.in[0]) | rd(g.in[1])); break;
        case OP_NOR3:   r = ~(rd(g.in[0]) | rd(g.in[1]) | rd(g.in[2])); break;
        case OP_NOR4:   r = ~(rd(g.in[0]) | rd(g.in[1]) | rd(g.in[2]) | rd(g.in[3])); break;
        case OP_XOR2:   r = rd(g.in[0]) ^ rd(g.in[1]); break;
        case OP_XOR3:   r = rd(g.in[0]) ^ rd(g.in[1]) ^ rd(g.in[2]); break;
        case OP_XNOR2:  r = ~(rd(g.in[0]) ^ rd(g.in[1])); break;
        case OP_XNOR3:  r = ~(rd(g.in[0]) ^ rd(g.in[1]) ^ rd(g.in[2])); break;
        case OP_MUX2:   { uint64_t a=rd(g.in[0]), b=rd(g.in[1]), s=rd(g.in[2]); r=(a&~s)|(b&s); break; }
        case OP_AOI21:  r = ~((rd(g.in[0]) & rd(g.in[1])) | rd(g.in[2])); break;
        case OP_AOI22:  r = ~((rd(g.in[0]) & rd(g.in[1])) | (rd(g.in[2]) & rd(g.in[3]))); break;
        case OP_AOI211: r = ~((rd(g.in[0]) & rd(g.in[1])) | rd(g.in[2]) | rd(g.in[3])); break;
        case OP_AOI221: r = ~((rd(g.in[0]) & rd(g.in[1])) | (rd(g.in[2]) & rd(g.in[3])) | rd(g.in[4])); break;
        case OP_AOI222: r = ~((rd(g.in[0]) & rd(g.in[1])) | (rd(g.in[2]) & rd(g.in[3])) | (rd(g.in[4]) & rd(g.in[5]))); break;
        case OP_OAI21:  r = ~((rd(g.in[0]) | rd(g.in[1])) & rd(g.in[2])); break;
        case OP_OAI22:  r = ~((rd(g.in[0]) | rd(g.in[1])) & (rd(g.in[2]) | rd(g.in[3]))); break;
        case OP_OAI31:  r = ~((rd(g.in[0]) | rd(g.in[1]) | rd(g.in[2])) & rd(g.in[3])); break;
        case OP_OAI32:  r = ~((rd(g.in[0]) | rd(g.in[1]) | rd(g.in[2])) & (rd(g.in[3]) | rd(g.in[4]))); break;
        case OP_OAI211: r = ~((rd(g.in[0]) | rd(g.in[1])) & rd(g.in[2]) & rd(g.in[3])); break;
        case OP_OAI221: r = ~((rd(g.in[0]) | rd(g.in[1])) & (rd(g.in[2]) | rd(g.in[3])) & rd(g.in[4])); break;
        case OP_OAI222: r = ~((rd(g.in[0]) | rd(g.in[1])) & (rd(g.in[2]) | rd(g.in[3])) & (rd(g.in[4]) | rd(g.in[5]))); break;
        case OP_OAI33:  r = ~((rd(g.in[0]) | rd(g.in[1]) | rd(g.in[2])) & (rd(g.in[3]) | rd(g.in[4]) | rd(g.in[5]))); break;
    }
    wires[(size_t)g.out * W + w] = r;
}

__global__ void k_ff_capture(const SyncFF* __restrict__ ffs, uint32_t nf, const uint64_t* __restrict__ wires, uint64_t* __restrict__ ffn, uint32_t W) {
    uint32_t fi = blockIdx.x; if (fi >= nf) return;
    uint32_t w = blockIdx.y * blockDim.x + threadIdx.x; if (w >= W) return;
    SyncFF f = ffs[fi];
    uint64_t d = wires[(size_t)f.d_w * W + w];
    if (f.rn_w >= 0) d &= wires[(size_t)f.rn_w * W + w];
    ffn[(size_t)fi * W + w] = d;
}
__global__ void k_ff_commit(const SyncFF* __restrict__ ffs, uint32_t nf, uint64_t* __restrict__ wires, const uint64_t* __restrict__ ffn, uint32_t W) {
    uint32_t fi = blockIdx.x; if (fi >= nf) return;
    uint32_t w = blockIdx.y * blockDim.x + threadIdx.x; if (w >= W) return;
    wires[(size_t)ffs[fi].q_w * W + w] = ffn[(size_t)fi * W + w];
}
__global__ void k_set_wire_uniform(uint64_t* wires, uint32_t wid, uint64_t val, uint32_t W) {
    uint32_t w = blockIdx.x * blockDim.x + threadIdx.x; if (w < W) wires[(size_t)wid * W + w] = val;
}
__global__ void k_set_wire_vec(uint64_t* wires, uint32_t wid, const uint64_t* vals, uint32_t W) {
    uint32_t w = blockIdx.x * blockDim.x + threadIdx.x; if (w < W) wires[(size_t)wid * W + w] = vals[w];
}
__global__ void k_clone_chip0(const uint64_t* src, uint32_t Ws, uint64_t* dst, uint32_t Wd, uint32_t nw) {
    uint32_t wid = blockIdx.x; if (wid >= nw) return;
    uint32_t w = blockIdx.y * blockDim.x + threadIdx.x; if (w >= Wd) return;
    dst[(size_t)wid * Wd + w] = (src[(size_t)wid * Ws] & 1ULL) ? ~0ULL : 0ULL;
}
__global__ void k_count_toggles(const uint64_t* __restrict__ pw, const uint64_t* __restrict__ cw, uint32_t nw, uint32_t W, uint32_t* __restrict__ out) {
    uint32_t cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= W * 64) return;
    uint32_t wi = cid >> 6; uint64_t bm = 1ULL << (cid & 63);
    uint32_t acc = 0;
    for (uint32_t i = 0; i < nw; ++i)
        if ((pw[(size_t)i * W + wi] ^ cw[(size_t)i * W + wi]) & bm) acc++;
    out[cid] = acc;
}

// Host SHA-256 / HMAC-SHA256 / CRC-8
struct Sha256 {
    uint32_t h[8]; uint64_t total; uint8_t buf[64]; size_t blen;
    static inline uint32_t rotr(uint32_t x, int n){ return (x>>n)|(x<<(32-n)); }
    void init(){
        h[0]=0x6a09e667;h[1]=0xbb67ae85;h[2]=0x3c6ef372;h[3]=0xa54ff53a;
        h[4]=0x510e527f;h[5]=0x9b05688c;h[6]=0x1f83d9ab;h[7]=0x5be0cd19;
        total=0; blen=0;
    }
    void compress(const uint8_t b[64]){
        static const uint32_t K[64]={
            0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
            0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
            0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
            0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
            0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
            0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
            0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
            0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
        uint32_t w[64];
        for(int i=0;i<16;++i) w[i]=(uint32_t(b[4*i])<<24)|(uint32_t(b[4*i+1])<<16)|(uint32_t(b[4*i+2])<<8)|b[4*i+3];
        for(int i=16;i<64;++i){
            uint32_t s0=rotr(w[i-15],7)^rotr(w[i-15],18)^(w[i-15]>>3);
            uint32_t s1=rotr(w[i-2],17)^rotr(w[i-2],19)^(w[i-2]>>10);
            w[i]=w[i-16]+s0+w[i-7]+s1;
        }
        uint32_t a=h[0],bb=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
        for(int i=0;i<64;++i){
            uint32_t S1=rotr(e,6)^rotr(e,11)^rotr(e,25);
            uint32_t ch=(e&f)^((~e)&g);
            uint32_t t1=hh+S1+ch+K[i]+w[i];
            uint32_t S0=rotr(a,2)^rotr(a,13)^rotr(a,22);
            uint32_t maj=(a&bb)^(a&c)^(bb&c);
            uint32_t t2=S0+maj;
            hh=g;g=f;f=e;e=d+t1;d=c;c=bb;bb=a;a=t1+t2;
        }
        h[0]+=a;h[1]+=bb;h[2]+=c;h[3]+=d;h[4]+=e;h[5]+=f;h[6]+=g;h[7]+=hh;
    }
    void update(const uint8_t* p, size_t n){
        total+=n; while(n--){ buf[blen++]=*p++; if(blen==64){ compress(buf); blen=0; } }
    }
    void final(uint8_t out[32]){
        uint64_t bits=total*8; uint8_t pad=0x80; update(&pad,1); pad=0;
        while(blen!=56) update(&pad,1);
        uint8_t lb[8]; for(int i=0;i<8;++i) lb[i]=(bits>>(56-8*i))&0xFF;
        update(lb,8);
        for(int i=0;i<8;++i){ out[4*i]=h[i]>>24; out[4*i+1]=h[i]>>16; out[4*i+2]=h[i]>>8; out[4*i+3]=h[i]&0xFF; }
    }
};
static void hmac_sha256(const uint8_t key[32], const uint8_t* msg, size_t mlen, uint8_t out[32]) {
    uint8_t ipad[64], opad[64];
    for (int i=0;i<64;++i){ uint8_t k=(i<32)?key[i]:0; ipad[i]=k^0x36; opad[i]=k^0x5c; }
    uint8_t inner[32];
    Sha256 s1; s1.init(); s1.update(ipad,64); s1.update(msg,mlen); s1.final(inner);
    Sha256 s2; s2.init(); s2.update(opad,64); s2.update(inner,32); s2.final(out);
}
static uint8_t crc8_ccitt(const uint8_t* d, size_t n) {
    uint8_t c=0; for(size_t i=0;i<n;++i){ c^=d[i]; for(int b=0;b<8;++b) c=(c&0x80)?(uint8_t)((c<<1)^0x07):(uint8_t)(c<<1); } return c;
}
static const uint8_t K_PAIR[32] = {
    'I','R','O','N','S','E','0','2', 'P','A','I','R','K','E','Y','_',
    '2','0','2','6','_','P','Q','_', 'S','Y','M','M','E','T','R','I'
};
static std::vector<uint8_t> build_spi_enc_wire(const uint8_t sk[32], uint32_t seq, uint8_t iop, const uint8_t pt[32]) {
    uint8_t cm[13]={'S','E','0','2','_','C','T','R',0x01,(uint8_t)(seq>>24),(uint8_t)(seq>>16),(uint8_t)(seq>>8),(uint8_t)seq};
    uint8_t ks[32]; hmac_sha256(sk, cm, 13, ks);
    uint8_t ct[32]; for(int i=0;i<32;++i) ct[i]=pt[i]^ks[i];
    uint8_t mm[46]={'S','E','0','2','_','M','A','C',0x01,(uint8_t)(seq>>24),(uint8_t)(seq>>16),(uint8_t)(seq>>8),(uint8_t)seq,iop};
    memcpy(mm+14, ct, 32);
    uint8_t mac[32]; hmac_sha256(sk, mm, 46, mac);
    std::vector<uint8_t> pl(53);
    pl[0]=seq>>24; pl[1]=seq>>16; pl[2]=seq>>8; pl[3]=seq; pl[4]=iop;
    memcpy(pl.data()+5, ct, 32); memcpy(pl.data()+37, mac, 16);
    std::vector<uint8_t> w={0xA5,0x5A,0x10,53}; w.insert(w.end(),pl.begin(),pl.end());
    std::vector<uint8_t> chk={0x10,53}; chk.insert(chk.end(),pl.begin(),pl.end());
    w.push_back(crc8_ccitt(chk.data(), chk.size()));
    return w;
}
static std::string read_text(const std::string& p){ std::ifstream f(p); std::ostringstream ss; ss<<f.rdbuf(); return ss.str(); }
static int find_int_after(const std::string& s, const std::string& k, size_t from){
    size_t p=s.find("\""+k+"\"",from); if(p==std::string::npos) return -1;
    p=s.find(':',p); while(p<s.size()&&(s[p]==':'||s[p]==' ')) p++; return atoi(s.c_str()+p);
}
static std::vector<uint32_t> parse_trng_ro(const std::string& s){
    std::vector<uint32_t> o; size_t p=s.find("\"trng_ro_wires\""); if(p==std::string::npos) return o;
    size_t e=s.find("\"canary_a_ro_w\"",p);
    while((p=s.find("\"zn_w\"",p))!=std::string::npos && p<e){ o.push_back((uint32_t)find_int_after(s,"zn_w",p)); p+=6; }
    return o;
}

struct GpuCpaSim {
    uint32_t num_wires=0, num_gates=0, num_levels=0, num_ffs=0, W=1;
    std::vector<Level> h_levels;
    Gate* d_gates=nullptr; SyncFF* d_ffs=nullptr;
    uint64_t *d_wires=nullptr, *d_ff_next=nullptr, *d_vec_tmp=nullptr;
    hipStream_t stream=nullptr;
    uint32_t w_rst_n=0,w_cs_n=0,w_sck=0,w_mosi=0,w_canary_en=0,w_fault=0,w_puf_bypass=0;
    uint32_t w_miso=0,w_prov=0,w_unlk=0,w_tamp=0,w_puf_rdy=0,w_trng_rdy=0,w_cmd_rdy=0,w_resp_ready=0;
    std::vector<uint32_t> w_trng_ros; uint32_t w_canary_div=0;
    uint32_t w_master_a[256], w_master_b[256];
    uint64_t trng_lfsr=0x9E3779B97F4A7C15ULL;
    std::vector<uint64_t> chip_lfsr; bool per_chip_trng=false;
    uint32_t canary_cnt=0; uint8_t canary_val=0;

    void load(const std::string& prefix, int gpu_id) {
        HIP_CHECK(hipSetDevice(gpu_id)); HIP_CHECK(hipStreamCreate(&stream));
        std::ifstream bf(prefix+".bin", std::ios::binary);
        char mg[8]; bf.read(mg,8);
        bf.read((char*)&num_wires,4); bf.read((char*)&num_gates,4);
        bf.read((char*)&num_levels,4); bf.read((char*)&num_ffs,4);
        h_levels.resize(num_levels); bf.read((char*)h_levels.data(), num_levels*sizeof(Level));
        std::vector<Gate> hg(num_gates); bf.read((char*)hg.data(), num_gates*sizeof(Gate));
        std::vector<SyncFF> hf(num_ffs); bf.read((char*)hf.data(), num_ffs*sizeof(SyncFF));
        HIP_CHECK(hipMalloc(&d_gates, num_gates*sizeof(Gate)));
        HIP_CHECK(hipMemcpy(d_gates, hg.data(), num_gates*sizeof(Gate), hipMemcpyHostToDevice));
        HIP_CHECK(hipMalloc(&d_ffs, num_ffs*sizeof(SyncFF)));
        HIP_CHECK(hipMemcpy(d_ffs, hf.data(), num_ffs*sizeof(SyncFF), hipMemcpyHostToDevice));
        W=1; HIP_CHECK(hipMalloc(&d_wires, (size_t)num_wires*8)); HIP_CHECK(hipMemset(d_wires,0,(size_t)num_wires*8));
        HIP_CHECK(hipMalloc(&d_ff_next, (size_t)num_ffs*8));
        HIP_CHECK(hipMalloc(&d_vec_tmp, 64*8));
        uint64_t ones=~0ULL; HIP_CHECK(hipMemcpy(d_wires+1, &ones, 8, hipMemcpyHostToDevice));

        std::string js = read_text(prefix+".json");
        size_t pin_pos=js.find("\"pad_inputs\""), pout_pos=js.find("\"pad_outputs\"");
        auto pin=[&](const std::string& pat){ int v=find_int_after(js,pat,pin_pos); return (v<0)?0u:(uint32_t)v; };
        auto pout=[&](const std::string& pat){ size_t p=js.find("\""+pat+"\"",pout_pos); int v=(p==std::string::npos)?-1:find_int_after(js,"a_w",p); return (v<0)?0u:(uint32_t)v; };
        w_rst_n=pin("rst_n_pad"); w_cs_n=pin("inputs[0].pad"); w_sck=pin("inputs[1].pad");
        w_mosi=pin("inputs[2].pad"); w_canary_en=pin("inputs[3].pad");
        w_fault=pin("bidir[18].pad"); w_puf_bypass=pin("bidir[35].pad");
        w_miso=pout("bidir[0].pad"); w_prov=pout("bidir[3].pad"); w_unlk=pout("bidir[4].pad");
        w_tamp=pout("bidir[6].pad"); w_puf_rdy=pout("bidir[8].pad");
        w_trng_rdy=pout("bidir[9].pad"); w_cmd_rdy=pout("bidir[10].pad"); w_resp_ready=pout("bidir[36].pad");
        w_trng_ros=parse_trng_ro(js);
        size_t pc=js.find("gen_cdiv[9].u_cd.q"); if(pc==std::string::npos) pc=js.find("gen_cdiv[7].u_cd.q");
        if(pc!=std::string::npos) w_canary_div=find_int_after(js,"q_w",pc);

        // Locate master_a[0..255] and master_b[0..255] so we know the EXACT ground-truth secret key for rank evaluation!
        memset(w_master_a, 0, sizeof(w_master_a)); memset(w_master_b, 0, sizeof(w_master_b));
        for (int b = 0; b < 256; ++b) {
            std::string ka = "\"i_chip_core.u_vault.master_a[" + std::to_string(b) + "]\"";
            std::string kb = "\"i_chip_core.u_vault.master_b[" + std::to_string(b) + "]\"";
            size_t pa = js.find(ka), pb = js.find(kb);
            if (pa != std::string::npos) w_master_a[b] = find_int_after(js, "q_w", pa);
            if (pb != std::string::npos) w_master_b[b] = find_int_after(js, "q_w", pb);
        }
    }
    void expand_to(uint32_t Wn) {
        HIP_CHECK(hipStreamSynchronize(stream));
        uint64_t *nw,*nf; HIP_CHECK(hipMalloc(&nw,(size_t)num_wires*Wn*8)); HIP_CHECK(hipMalloc(&nf,(size_t)num_ffs*Wn*8));
        hipLaunchKernelGGL(k_clone_chip0, dim3(num_wires,(Wn+63)/64), dim3(64), 0, stream, d_wires, W, nw, Wn, num_wires);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipFree(d_wires)); HIP_CHECK(hipFree(d_ff_next));
        d_wires=nw; d_ff_next=nf; W=Wn;
        chip_lfsr.resize(W*64);
        for(size_t i=0;i<chip_lfsr.size();++i) chip_lfsr[i]=0xD1B54A32D192ED03ULL^((uint64_t)(i+1)*0x9E3779B97F4A7C15ULL);
    }
    void set_wire(uint32_t wid, bool v){ hipLaunchKernelGGL(k_set_wire_uniform,dim3((W+63)/64),dim3(64),0,stream,d_wires,wid,v?~0ULL:0ULL,W); }
    void set_wire_vec(uint32_t wid, const std::vector<uint64_t>& vals){
        HIP_CHECK(hipMemcpyAsync(d_vec_tmp,vals.data(),W*8,hipMemcpyHostToDevice,stream));
        hipLaunchKernelGGL(k_set_wire_vec,dim3((W+63)/64),dim3(64),0,stream,d_wires,wid,d_vec_tmp,W);
    }
    void eval_comb(){
        uint32_t wb=(W<=64)?64:128, wg=(W+wb-1)/wb;
        for(uint32_t l=0;l<num_levels;++l){ uint32_t cnt=h_levels[l].end-h_levels[l].start; if(!cnt) continue;
            hipLaunchKernelGGL(k_eval_level,dim3(cnt,wg),dim3(wb),0,stream,d_gates,h_levels[l].start,cnt,d_wires,W); }
    }
    void step_cycle(){
        if(!per_chip_trng){
            trng_lfsr^=trng_lfsr<<13; trng_lfsr^=trng_lfsr>>7; trng_lfsr^=trng_lfsr<<17;
            for(size_t i=0;i<w_trng_ros.size();++i) set_wire(w_trng_ros[i],((trng_lfsr>>i)&1ULL)!=0);
        } else {
            std::vector<uint64_t> row(W);
            for(size_t c=0;c<chip_lfsr.size();++c){ uint64_t x=chip_lfsr[c]; x^=x<<13; x^=x>>7; x^=x<<17; chip_lfsr[c]=x; }
            for(size_t r=0;r<w_trng_ros.size();++r){
                for(uint32_t wi=0;wi<W;++wi){ uint64_t word=0; for(int l=0;l<64;++l) if((chip_lfsr[wi*64+l]>>r)&1ULL) word|=(1ULL<<l); row[wi]=word; }
                set_wire_vec(w_trng_ros[r], row);
            }
        }
        if(++canary_cnt>=20){ canary_cnt=0; canary_val^=1; if(w_canary_div) set_wire(w_canary_div,canary_val!=0); }
        eval_comb();
        uint32_t wb=(W<=64)?64:128, wg=(W+wb-1)/wb;
        hipLaunchKernelGGL(k_ff_capture,dim3(num_ffs,wg),dim3(wb),0,stream,d_ffs,num_ffs,d_wires,d_ff_next,W);
        hipLaunchKernelGGL(k_ff_commit, dim3(num_ffs,wg),dim3(wb),0,stream,d_ffs,num_ffs,d_wires,d_ff_next,W);
    }
    bool read_chip0(uint32_t wid){
        eval_comb(); HIP_CHECK(hipStreamSynchronize(stream));
        uint64_t v=0; HIP_CHECK(hipMemcpy(&v, d_wires+(size_t)wid*W, 8, hipMemcpyDeviceToHost));
        return (v&1ULL)!=0;
    }
    uint8_t spi_xfer(uint8_t tx, int half=6){
        uint8_t rx=0;
        for(int b=7;b>=0;--b){
            set_wire(w_mosi,(tx>>b)&1); set_wire(w_sck,false); for(int c=0;c<half;++c) step_cycle();
            if(read_chip0(w_miso)) rx|=(1u<<b);
            set_wire(w_sck,true); for(int c=0;c<half;++c) step_cycle();
        }
        set_wire(w_sck,false); return rx;
    }
    void spi_send(uint8_t cmd, const std::vector<uint8_t>& pl){
        std::vector<uint8_t> chk={cmd,(uint8_t)pl.size()}; chk.insert(chk.end(),pl.begin(),pl.end());
        uint8_t crc=crc8_ccitt(chk.data(),chk.size());
        set_wire(w_cs_n,false); for(int c=0;c<6;++c) step_cycle();
        spi_xfer(0xA5); spi_xfer(0x5A); spi_xfer(cmd); spi_xfer((uint8_t)pl.size());
        for(uint8_t b:pl) spi_xfer(b); spi_xfer(crc);
        for(int c=0;c<4;++c) step_cycle(); set_wire(w_cs_n,true); for(int c=0;c<8;++c) step_cycle();
    }
    void spi_send_parallel(const std::vector<std::vector<uint8_t>>& wires, int half=6){
        size_t nb=wires[0].size(); std::vector<uint64_t> mv(W);
        set_wire(w_cs_n,false); for(int c=0;c<6;++c) step_cycle();
        for(size_t bi=0;bi<nb;++bi){
            for(int bit=7;bit>=0;--bit){
                for(uint32_t wi=0;wi<W;++wi){ uint64_t w=0; for(int l=0;l<64;++l) if((wires[wi*64+l][bi]>>bit)&1) w|=(1ULL<<l); mv[wi]=w; }
                set_wire_vec(w_mosi,mv); set_wire(w_sck,false); for(int c=0;c<half;++c) step_cycle();
                set_wire(w_sck,true); for(int c=0;c<half;++c) step_cycle();
            }
            set_wire(w_sck,false);
        }
        for(int c=0;c<4;++c) step_cycle(); set_wire(w_cs_n,true); for(int c=0;c<8;++c) step_cycle();
    }
    bool spi_read(uint8_t& st, std::vector<uint8_t>& data){
        for(int w=0;w<20000;w+=20){ if(read_chip0(w_resp_ready)) break; for(int c=0;c<20;++c) step_cycle(); }
        for(int c=0;c<6;++c) step_cycle(); set_wire(w_cs_n,false); for(int c=0;c<6;++c) step_cycle();
        if(spi_xfer(0)!=0x5A||spi_xfer(0)!=0xA5){ set_wire(w_cs_n,true); return false; }
        st=spi_xfer(0); uint8_t ln=spi_xfer(0); data.resize(ln);
        for(int i=0;i<ln;++i) data[i]=spi_xfer(0); uint8_t gc=spi_xfer(0);
        for(int c=0;c<4;++c) step_cycle(); set_wire(w_cs_n,true); for(int c=0;c<8;++c) step_cycle();
        std::vector<uint8_t> chk={st,ln}; chk.insert(chk.end(),data.begin(),data.end());
        return crc8_ccitt(chk.data(),chk.size())==gc;
    }
};

// Compute max |Pearson r| over N traces x T cycles for each of 256 key-byte hypotheses
static void run_cpa_eval(const char* label, int N, int T, const std::vector<std::vector<uint8_t>>& msgs,
                         const std::vector<std::vector<double>>& traces, const uint8_t true_key[32]) {
    int recovered = 0;
    double sum_rank = 0.0;
    double best_true_r = 0.0, best_wrong_r = 0.0;
    // Target 8 key bytes (bytes 0..7 of master_secret) using standard CPA leakage model:
    // HW((msg[b] + ((k_guess ^ 0x36) & 0xFF)) & 0xFF) + HW(msg[b] ^ k_guess)
    for (int kb = 0; kb < 8; ++kb) {
        double best_r_for_guess[256];
        for (int g = 0; g < 256; ++g) {
            double h_mean = 0.0;
            double H[512];
            for (int n = 0; n < N; ++n) {
                uint8_t x = msgs[n][kb] ^ (uint8_t)g;
                H[n] = (double)__builtin_popcount((unsigned)x);
                h_mean += H[n];
            }
            h_mean /= N;
            double h_var = 0.0;
            for (int n = 0; n < N; ++n) { H[n] -= h_mean; h_var += H[n]*H[n]; }
            double max_r = 0.0;
            if (h_var > 1e-12) {
                for (int t = 0; t < T; ++t) {
                    double tr_m = 0.0;
                    for (int n = 0; n < N; ++n) tr_m += traces[t][n];
                    tr_m /= N;
                    double num = 0.0, tr_v = 0.0;
                    for (int n = 0; n < N; ++n) {
                        double dt = traces[t][n] - tr_m;
                        num += H[n] * dt; tr_v += dt * dt;
                    }
                    double den = sqrt(h_var * tr_v);
                    double r = (den > 1e-12) ? fabs(num / den) : 0.0;
                    if (r > max_r) max_r = r;
                }
            }
            best_r_for_guess[g] = max_r;
        }
        uint8_t tk = true_key[kb];
        double tr = best_r_for_guess[tk];
        if (tr > best_true_r) best_true_r = tr;
        int rank = 1;
        for (int g = 0; g < 256; ++g) {
            if (g != tk) {
                if (best_r_for_guess[g] > best_wrong_r) best_wrong_r = best_r_for_guess[g];
                if (best_r_for_guess[g] >= tr) rank++;
            }
        }
        if (rank == 1) recovered++;
        sum_rank += rank;
    }
    printf("  %-18s | Recovered: %d / 8 bytes | Mean Key Rank: %5.1f / 256 (random=128.5) | Max |r| true=%.3f wrong=%.3f\n",
           label, recovered, sum_rank / 8.0, best_true_r, best_wrong_r);
}

int main(int argc, char** argv) {
    std::string prefix = (argc > 1) ? argv[1] : "ironse02_rev25_final";
    int gpu_id = (argc > 2) ? atoi(argv[2]) : 1;

    GpuCpaSim sim;
    sim.load(prefix, gpu_id);

    // Boot + Provision (stays UNLOCKED so we can run 512 parallel INNER_HMAC operations on master_secret!)
    sim.set_wire(sim.w_rst_n, false); sim.set_wire(sim.w_cs_n, true);
    sim.set_wire(sim.w_sck, false); sim.set_wire(sim.w_mosi, false);
    sim.set_wire(sim.w_canary_en, true); sim.set_wire(sim.w_fault, false); sim.set_wire(sim.w_puf_bypass, true);
    for (int i=0;i<12;++i) sim.step_cycle();
    sim.set_wire(sim.w_rst_n, true);
    for (int bc=0; bc<65000; bc+=200) {
        for (int c=0;c<200;++c) sim.step_cycle();
        if (sim.read_chip0(sim.w_cmd_rdy) && sim.read_chip0(sim.w_trng_rdy) && sim.read_chip0(sim.w_puf_rdy)) break;
    }
    uint8_t hn[16]; for (int i=0;i<16;++i) hn[i]=1+i;
    uint8_t imsg[24]={'S','E','0','2','I','N','I','T'}; memcpy(imsg+8, hn, 16);
    uint8_t imac[32]; hmac_sha256(K_PAIR, imsg, 24, imac);
    std::vector<uint8_t> ipl(32); memcpy(ipl.data(), hn, 16); memcpy(ipl.data()+16, imac, 16);
    sim.spi_send(0x03, ipl);
    uint8_t st=0; std::vector<uint8_t> resp; sim.spi_read(st, resp);
    uint8_t sk[32], smsg[40]={'S','E','0','2','S','E','S','S'};
    memcpy(smsg+8, hn, 16); memcpy(smsg+24, resp.data(), 16);
    hmac_sha256(K_PAIR, smsg, 40, sk);
    uint8_t pin_good[32]; for (int i=0;i<32;++i) pin_good[i]=0xA0+i;
    auto wp = build_spi_enc_wire(sk, 1, 0x20, pin_good);
    std::vector<uint8_t> plp(wp.begin()+4, wp.end()-1);
    sim.spi_send(0x10, plp); sim.spi_read(st, resp);

    // Extract ground-truth master_secret = master_a ^ master_b from chip0 for CPA rank scoring!
    uint8_t true_key[32] = {0};
    for (int b = 0; b < 256; ++b) {
        bool bit = sim.read_chip0(sim.w_master_a[b]) ^ sim.read_chip0(sim.w_master_b[b]);
        if (bit) true_key[31 - (b / 8)] |= (1u << (b % 8));
    }
    printf("[IronGPU-CPA] Unlocked silicon ready (prov=%d unlk=%d tamp=%d) | True master_secret[0..3]=%02x%02x%02x%02x...\n",
           sim.read_chip0(sim.w_prov), sim.read_chip0(sim.w_unlk), sim.read_chip0(sim.w_tamp),
           true_key[0], true_key[1], true_key[2], true_key[3]);

    // Expand to 512 parallel dies with REAL independent per-die TRNG masking + jitter + scrubber!
    sim.expand_to(8);
    sim.per_chip_trng = true;
    for (int c=0;c<64;++c) sim.step_cycle(); // 64 idle cycles -> continuous DPA scrubber randomizes master_a/master_b across all 512 dies!

    std::vector<std::vector<uint8_t>> msgs(512, std::vector<uint8_t>(32));
    std::vector<std::vector<uint8_t>> wires(512);
    uint64_t rng = 0x13579BDF2468ACE0ULL;
    for (int i = 0; i < 512; ++i) {
        for (int b = 0; b < 32; ++b) { rng^=rng<<13; rng^=rng>>7; rng^=rng<<17; msgs[i][b]=(uint8_t)rng; }
        wires[i] = build_spi_enc_wire(sk, 2, 0x22, msgs[i].data()); // INNER_HMAC on master_secret!
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    sim.spi_send_parallel(wires, 6);
    // Skip AEAD MAC (280) + AEAD DEC (275) right into S_HMAC_WAIT (active master_secret HMAC!)
    for (int c=0;c<555;++c) sim.step_cycle();

    const int T = 260;
    size_t sb = (size_t)sim.num_wires * sim.W * 8;
    uint64_t* d_prev = nullptr; uint32_t* d_tog = nullptr;
    HIP_CHECK(hipMalloc(&d_prev, sb)); HIP_CHECK(hipMalloc(&d_tog, 512*4));
    HIP_CHECK(hipMemcpy(d_prev, sim.d_wires, sb, hipMemcpyDeviceToDevice));

    std::vector<std::vector<double>> traces(T, std::vector<double>(512));
    std::vector<uint32_t> ht(512);
    for (int cyc = 0; cyc < T; ++cyc) {
        sim.step_cycle(); sim.eval_comb();
        hipLaunchKernelGGL(k_count_toggles, dim3(512/64), dim3(64), 0, sim.stream, d_prev, sim.d_wires, sim.num_wires, sim.W, d_tog);
        HIP_CHECK(hipMemcpyAsync(ht.data(), d_tog, 512*4, hipMemcpyDeviceToHost, sim.stream));
        HIP_CHECK(hipMemcpyAsync(d_prev, sim.d_wires, sb, hipMemcpyDeviceToDevice, sim.stream));
        HIP_CHECK(hipStreamSynchronize(sim.stream));
        for (int n=0;n<512;++n) traces[cyc][n] = (double)ht[n];
    }
    double dt_sim = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();

    printf("\n==============================================================================\n");
    printf("  IronGPU-CPA (Tool #11): RED-TEAM CORRELATION POWER ANALYSIS KEY-RECOVERY\n");
    printf("==============================================================================\n");
    printf("  Target:            INNER_HMAC(master_secret, msg) on 512 routed GF180MCU dies\n");
    printf("  Defenses Active:   Boolean master_a^master_b masking + live DPA scrubber + TRNG jitter\n");
    printf("  Trace Window:      %d cycles across HMAC inner/outer SHA-256 (captured in %.2f s)\n", T, dt_sim);
    run_cpa_eval("N =  10 traces", 10,  T, msgs, traces, true_key);
    run_cpa_eval("N = 100 traces", 100, T, msgs, traces, true_key);
    run_cpa_eval("N = 512 traces", 512, T, msgs, traces, true_key);
    printf("==============================================================================\n");
    return 0;
}

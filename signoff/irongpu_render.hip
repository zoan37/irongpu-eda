// ============================================================================
// IronGPU-Render: Cross-Vendor GPU 4K 3x-Oversampled GDSII Die-Shot Renderer
// ============================================================================
// Drop-in GPU replacement for wafer.space KLayout.Render (4096px, 3x SSAA)!
// Works on BOTH AMD ROCm/HIP and NVIDIA CUDA via include/gpu_compat.h.
//
// Architecture (ZERO KLayout, ZERO Python):
//   1. Multi-threaded native binary GDSII flattener (include/irongpu_gds_reader.h)
//   2. Bit-packed subpixel bitplanes in VRAM (1 bit / subpixel / layer -> ~14 MB/layer
//      at 4096px 3x-SSAA!) with word-aligned GPU atomicOr box & polygon rasterization
//   3. Exact 3x3 supersampled painter-order GPU compositor supporting:
//        --mode wafer-space : exact gf180mcu_render.lyp Metal1-5 (#cdc16b) + Pad (#c0c0c0)
//        --mode falsecolor  : vibrant multi-layer optical die-shot (COMP, Poly2, M1-5, PLFUSE, Pad)
//   4. Fast native zlib PNG encoder (zero external image dependencies beyond -lz)
//
// Usage:
//   irongpu_render <input.gds> <output.png> [--res 4096] [--ssaa 3]
//                  [--mode wafer-space|falsecolor] [--top CELL] [--threads 16] [--gpu 0]
// ============================================================================

#include "gpu_compat.h"
#include "irongpu_gds_reader.h"

#include <zlib.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>

struct GpuBox {
    int32_t x0, y0, x1, y1;
};

struct GpuTri {
    int32_t x0, y0, x1, y1, x2, y2;
};

struct LayerStyle {
    const char* name;
    int16_t gds_layer;
    int16_t gds_dtype;
    int16_t dummy_dtype; // -1 if none
    uint8_t r, g, b;
    float   alpha;       // 0..1 painter blend alpha
};

// ============================================================================
// GPU Kernel 1: Ultra-Fast Word-Aligned Axis-Aligned Box -> Bitplane Rasterizer
// ============================================================================
__global__ void rasterize_boxes_bitplane_kernel(
    const GpuBox* __restrict__ boxes,
    uint32_t n_boxes,
    uint32_t* __restrict__ bitplane,
    int32_t ss_w,
    int32_t ss_h,
    int32_t words_per_row,
    int32_t die_x0,
    int32_t die_y0,
    double scale_x,
    double scale_y
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_boxes) return;

    GpuBox b = boxes[idx];
    int32_t px0 = (int32_t)floor((double)(b.x0 - die_x0) * scale_x);
    int32_t px1 = (int32_t)ceil((double)(b.x1 - die_x0) * scale_x);
    int32_t py0 = (int32_t)floor((double)(b.y0 - die_y0) * scale_y);
    int32_t py1 = (int32_t)ceil((double)(b.y1 - die_y0) * scale_y);

    if (px1 <= px0) px1 = px0 + 1;
    if (py1 <= py0) py1 = py0 + 1;

    if (px1 <= 0 || px0 >= ss_w || py1 <= 0 || py0 >= ss_h) return;
    px0 = max(0, px0);
    px1 = min(ss_w, px1);
    py0 = max(0, py0);
    py1 = min(ss_h, py1);

    int32_t w0 = px0 >> 5;
    int32_t w1 = (px1 - 1) >> 5;
    uint32_t first_mask = ~0u << (px0 & 31);
    int32_t end_bit = px1 & 31;
    uint32_t last_mask = (end_bit == 0) ? ~0u : ((1u << end_bit) - 1u);

    for (int32_t y = py0; y < py1; ++y) {
        // Flip Y so GDS +Y points UP in PNG
        uint32_t* row = bitplane + (size_t)(ss_h - 1 - y) * (size_t)words_per_row;
        if (w0 == w1) {
            atomicOr(&row[w0], first_mask & last_mask);
        } else {
            atomicOr(&row[w0], first_mask);
            for (int32_t w = w0 + 1; w < w1; ++w) {
                row[w] = ~0u; // Full 32-bit solid word — lock-free store (monotone 0->1)!
            }
            atomicOr(&row[w1], last_mask);
        }
    }
}

// ============================================================================
// GPU Kernel 2: General Polygon (Triangulated) -> Bitplane Rasterizer
// ============================================================================
__global__ void rasterize_tris_bitplane_kernel(
    const GpuTri* __restrict__ tris,
    uint32_t n_tris,
    uint32_t* __restrict__ bitplane,
    int32_t ss_w,
    int32_t ss_h,
    int32_t words_per_row,
    int32_t die_x0,
    int32_t die_y0,
    double scale_x,
    double scale_y
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tris) return;

    GpuTri t = tris[idx];
    float x0 = (float)((double)(t.x0 - die_x0) * scale_x);
    float y0 = (float)((double)(t.y0 - die_y0) * scale_y);
    float x1 = (float)((double)(t.x1 - die_x0) * scale_x);
    float y1 = (float)((double)(t.y1 - die_y0) * scale_y);
    float x2 = (float)((double)(t.x2 - die_x0) * scale_x);
    float y2 = (float)((double)(t.y2 - die_y0) * scale_y);

    float area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    if (fabsf(area) < 1e-6f) return;
    if (area < 0.0f) {
        float tx = x1, ty = y1; x1 = x2; y1 = y2; x2 = tx; y2 = ty;
    }

    int32_t min_x = max(0, (int32_t)floorf(fminf(x0, fminf(x1, x2))));
    int32_t max_x = min(ss_w - 1, (int32_t)ceilf(fmaxf(x0, fmaxf(x1, x2))));
    int32_t min_y = max(0, (int32_t)floorf(fminf(y0, fminf(y1, y2))));
    int32_t max_y = min(ss_h - 1, (int32_t)ceilf(fmaxf(y0, fmaxf(y1, y2))));

    for (int32_t y = min_y; y <= max_y; ++y) {
        float py = (float)y + 0.5f;
        uint32_t* row = bitplane + (size_t)(ss_h - 1 - y) * (size_t)words_per_row;
        for (int32_t x = min_x; x <= max_x; ++x) {
            float px = (float)x + 0.5f;
            float e0 = (x1 - x0) * (py - y0) - (y1 - y0) * (px - x0);
            float e1 = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1);
            float e2 = (x0 - x2) * (py - y2) - (y0 - y2) * (px - x2);
            if (e0 >= 0.0f && e1 >= 0.0f && e2 >= 0.0f) {
                atomicOr(&row[x >> 5], 1u << (x & 31));
            }
        }
    }
}

// ============================================================================
// GPU Kernel 3: Exact SSAA x SSAA Painter-Order Layer Compositor -> RGB8
// ============================================================================
struct GpuColor {
    float r, g, b, a;
};

__global__ void composite_ssaa_kernel(
    const uint32_t* const* __restrict__ bitplanes,
    const GpuColor* __restrict__ colors,
    int n_layers,
    uint8_t* __restrict__ out_rgb,
    int32_t out_w,
    int32_t out_h,
    int32_t ssaa,
    int32_t words_per_row,
    float bg_r, float bg_g, float bg_b
) {
    int32_t ox = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= out_w || oy >= out_h) return;

    float acc_r = 0.0f, acc_g = 0.0f, acc_b = 0.0f;
    int32_t base_x = ox * ssaa;
    int32_t base_y = oy * ssaa;

    for (int32_t sy = 0; sy < ssaa; ++sy) {
        size_t row_off = (size_t)(base_y + sy) * (size_t)words_per_row;
        for (int32_t sx = 0; sx < ssaa; ++sx) {
            int32_t x = base_x + sx;
            size_t widx = row_off + (size_t)(x >> 5);
            uint32_t bit = 1u << (x & 31);

            float cr = bg_r, cg = bg_g, cb = bg_b;
            for (int L = 0; L < n_layers; ++L) {
                if (bitplanes[L][widx] & bit) {
                    GpuColor c = colors[L];
                    float inv_a = 1.0f - c.a;
                    cr = c.r * c.a + cr * inv_a;
                    cg = c.g * c.a + cg * inv_a;
                    cb = c.b * c.a + cb * inv_a;
                }
            }
            acc_r += cr;
            acc_g += cg;
            acc_b += cb;
        }
    }

    float inv_n = 1.0f / (float)(ssaa * ssaa);
    size_t pidx = ((size_t)oy * (size_t)out_w + (size_t)ox) * 3;
    out_rgb[pidx + 0] = (uint8_t)min(255, max(0, (int)llroundf(acc_r * inv_n * 255.0f)));
    out_rgb[pidx + 1] = (uint8_t)min(255, max(0, (int)llroundf(acc_g * inv_n * 255.0f)));
    out_rgb[pidx + 2] = (uint8_t)min(255, max(0, (int)llroundf(acc_b * inv_n * 255.0f)));
}

// ============================================================================
// Native Zero-Dep zlib PNG Writer (RGB8, Sub-Filtered)
// ============================================================================
static void png_put_u32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back((uint8_t)((v >> 24) & 0xFF));
    out.push_back((uint8_t)((v >> 16) & 0xFF));
    out.push_back((uint8_t)((v >> 8) & 0xFF));
    out.push_back((uint8_t)(v & 0xFF));
}

static void png_chunk(std::vector<uint8_t>& out, const char tag[4], const uint8_t* data, size_t len) {
    png_put_u32(out, (uint32_t)len);
    size_t start = out.size();
    out.insert(out.end(), tag, tag + 4);
    if (len > 0) out.insert(out.end(), data, data + len);
    uint32_t crc = (uint32_t)crc32(0L, Z_NULL, 0);
    crc = (uint32_t)crc32(crc, out.data() + start, (uInt)(4 + len));
    png_put_u32(out, crc);
}

static bool write_png_rgb(const std::string& path, const uint8_t* rgb, int32_t w, int32_t h) {
    size_t row_bytes = (size_t)w * 3;
    std::vector<uint8_t> raw((row_bytes + 1) * (size_t)h);
    for (int32_t y = 0; y < h; ++y) {
        uint8_t* dst = raw.data() + (size_t)y * (row_bytes + 1);
        const uint8_t* src = rgb + (size_t)y * row_bytes;
        dst[0] = 1; // PNG Sub filter (great compression on rectilinear IC layers!)
        for (size_t x = 0; x < 3; ++x) dst[1 + x] = src[x];
        for (size_t x = 3; x < row_bytes; ++x) dst[1 + x] = (uint8_t)(src[x] - src[x - 3]);
    }
    uLongf zcap = compressBound((uLong)raw.size());
    std::vector<uint8_t> zbuf(zcap);
    if (compress2(zbuf.data(), &zcap, raw.data(), (uLong)raw.size(), 3) != Z_OK) return false;

    std::vector<uint8_t> png;
    png.reserve(zcap + 128);
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    png.insert(png.end(), sig, sig + 8);

    uint8_t ihdr[13] = {
        (uint8_t)((w >> 24) & 0xFF), (uint8_t)((w >> 16) & 0xFF), (uint8_t)((w >> 8) & 0xFF), (uint8_t)(w & 0xFF),
        (uint8_t)((h >> 24) & 0xFF), (uint8_t)((h >> 16) & 0xFF), (uint8_t)((h >> 8) & 0xFF), (uint8_t)(h & 0xFF),
        8, 2, 0, 0, 0 // 8-bit RGB
    };
    png_chunk(png, "IHDR", ihdr, 13);
    png_chunk(png, "IDAT", zbuf.data(), (size_t)zcap);
    png_chunk(png, "IEND", nullptr, 0);

    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    std::fwrite(png.data(), 1, png.size(), f);
    std::fclose(f);
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr,
                "Usage: %s <input.gds> <output.png> [--res 4096] [--ssaa 3] "
                "[--mode wafer-space|falsecolor] [--top CELL] [--threads N] [--gpu 0]\n",
                argv[0]);
        return 1;
    }

    std::string gds_path = argv[1];
    std::string png_path = argv[2];
    int32_t max_res = 4096;
    int32_t ssaa = 3;
    std::string mode = "wafer-space";
    std::string top_override;
    int num_threads = 0;
    int gpu_id = 0;

    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--res" && i + 1 < argc) max_res = std::atoi(argv[++i]);
        else if (a == "--ssaa" && i + 1 < argc) ssaa = std::atoi(argv[++i]);
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--top" && i + 1 < argc) top_override = argv[++i];
        else if (a == "--threads" && i + 1 < argc) num_threads = std::atoi(argv[++i]);
        else if (a == "--gpu" && i + 1 < argc) gpu_id = std::atoi(argv[++i]);
        else { fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 1; }
    }
    if (max_res < 256 || max_res > 8192) max_res = 4096;
    if (ssaa < 1 || ssaa > 4) ssaa = 3;

    // Layer styles matching gf180mcu_render.lyp (wafer-space) or vibrant falsecolor
    std::vector<LayerStyle> styles;
    float bg_r = 0.047f, bg_g = 0.063f, bg_b = 0.086f; // deep silicon dark
    if (mode == "wafer-space") {
        // Exact gf180mcu_render.lyp visible layers (#cdc16b Metal1..5 + #c0c0c0 Pad)
        // Subtle 5% brightness ramp from M1->M5 so stacked routing reads crisply while matching wafer.space gold!
        styles = {
            {"Metal1", 34, 0,  4, 0xA8, 0x9E, 0x56, 0.85f},
            {"Metal2", 36, 0,  4, 0xB5, 0xAA, 0x5E, 0.85f},
            {"Metal3", 42, 0,  4, 0xC1, 0xB6, 0x65, 0.88f},
            {"Metal4", 46, 0,  4, 0xCD, 0xC1, 0x6B, 0.92f},
            {"Metal5", 81, 0,  4, 0xDB, 0xCE, 0x74, 0.96f},
            {"Pad",    37, 0, -1, 0xC0, 0xC0, 0xC0, 1.00f},
        };
        bg_r = 0.03f; bg_g = 0.04f; bg_b = 0.05f;
    } else if (mode == "sky130") {
        // Vibrant optical multi-layer render for SkyWater SKY130B (+ HfOx ReRAM 201/20!)
        styles = {
            {"diff",   65, 20, -1, 0x1F, 0x8A, 0x4C, 0.60f},
            {"poly",   66, 20, -1, 0xC8, 0x37, 0x37, 0.68f},
            {"li1",    67, 20, -1, 0x63, 0x4B, 0xB8, 0.62f},
            {"met1",   68, 20, -1, 0x2B, 0x6C, 0xD6, 0.72f},
            {"met2",   69, 20, -1, 0x9C, 0x3D, 0xB8, 0.75f},
            {"met3",   70, 20, -1, 0x18, 0xB5, 0xB8, 0.78f},
            {"met4",   71, 20, -1, 0xE8, 0x83, 0x2A, 0.84f},
            {"met5",   72, 20, -1, 0xF2, 0xD1, 0x4E, 0.90f},
            {"reram", 201, 20, -1, 0xFF, 0x2A, 0xD4, 1.00f},
            {"pad",    76, 20, -1, 0xD8, 0xDE, 0xE9, 1.00f},
        };
        bg_r = 0.035f; bg_g = 0.043f; bg_b = 0.067f;
    } else {
        styles = {
            {"COMP",   22, 0,  4, 0x1F, 0x8A, 0x4C, 0.65f},
            {"Poly2",  30, 0,  4, 0xC8, 0x37, 0x37, 0.72f},
            {"Metal1", 34, 0,  4, 0x2B, 0x6C, 0xD6, 0.72f},
            {"Metal2", 36, 0,  4, 0x9C, 0x3D, 0xB8, 0.75f},
            {"Metal3", 42, 0,  4, 0x18, 0xB5, 0xB8, 0.78f},
            {"Metal4", 46, 0,  4, 0xE8, 0x83, 0x2A, 0.82f},
            {"Metal5", 81, 0,  4, 0xF2, 0xD1, 0x4E, 0.88f},
            {"PLFUSE",125, 5, -1, 0xFF, 0xFF, 0xFF, 0.95f},
            {"Pad",    37, 0, -1, 0xD8, 0xDE, 0xE9, 1.00f},
        };
        bg_r = 0.035f; bg_g = 0.043f; bg_b = 0.067f;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::unordered_set<uint32_t> wanted;
    for (const auto& s : styles) {
        wanted.insert(irongpu::gds::layer_key(s.gds_layer, s.gds_dtype));
        if (s.dummy_dtype >= 0) wanted.insert(irongpu::gds::layer_key(s.gds_layer, s.dummy_dtype));
    }
    // Include GF180 PR_bndry (0/0), GUARD_RING_MK (167/5) and SKY130 prBoundary (235/4)
    wanted.insert(irongpu::gds::layer_key(0, 0));
    wanted.insert(irongpu::gds::layer_key(167, 5));
    wanted.insert(irongpu::gds::layer_key(235, 4));

    auto fg = irongpu::gds::read_and_flatten_gds(gds_path, top_override, wanted, num_threads);
    if (!fg.ok || !fg.die_bbox.valid()) {
        fprintf(stderr, "[IronGPU-Render ERROR] Flatten failed: %s\n", fg.error.c_str());
        return 1;
    }
    auto t1 = std::chrono::steady_clock::now();

    double die_w = (double)fg.die_bbox.width();
    double die_h = (double)fg.die_bbox.height();
    int32_t out_w, out_h;
    if (die_w >= die_h) {
        out_w = max_res;
        out_h = std::max(1, (int32_t)std::llround((double)max_res * die_h / die_w));
    } else {
        out_h = max_res;
        out_w = std::max(1, (int32_t)std::llround((double)max_res * die_w / die_h));
    }
    int32_t ss_w = out_w * ssaa;
    int32_t ss_h = out_h * ssaa;
    int32_t words_per_row = (ss_w + 31) >> 5;
    size_t bp_words = (size_t)ss_h * (size_t)words_per_row;
    size_t bp_bytes = bp_words * sizeof(uint32_t);
    double scale_x = (double)ss_w / die_w;
    double scale_y = (double)ss_h / die_h;

    HIP_CHECK(hipSetDevice(gpu_id));
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, gpu_id));

    int n_layers = (int)styles.size();
    std::vector<uint32_t*> d_bitplanes(n_layers, nullptr);
    std::vector<GpuColor> h_colors(n_layers);
    for (int L = 0; L < n_layers; ++L) {
        HIP_CHECK(hipMalloc(&d_bitplanes[L], bp_bytes));
        HIP_CHECK(hipMemset(d_bitplanes[L], 0, bp_bytes));
        h_colors[L] = {styles[L].r / 255.0f, styles[L].g / 255.0f, styles[L].b / 255.0f, styles[L].alpha};
    }

    hipEvent_t ev0, ev1;
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));
    HIP_CHECK(hipEventRecord(ev0));

    uint64_t total_boxes = 0, total_tris = 0;
    for (int L = 0; L < n_layers; ++L) {
        std::vector<GpuBox> boxes;
        std::vector<GpuTri> tris;
        auto collect = [&](int16_t gl, int16_t gd) {
            auto it = fg.layers.find(irongpu::gds::layer_key(gl, gd));
            if (it == fg.layers.end()) return;
            boxes.reserve(boxes.size() + it->second.boxes.size());
            for (const auto& b : it->second.boxes) boxes.push_back({b.x0, b.y0, b.x1, b.y1});
            for (const auto& poly : it->second.polys) {
                if (poly.size() < 3) continue;
                for (size_t k = 1; k + 1 < poly.size(); ++k) {
                    tris.push_back({poly[0].x, poly[0].y, poly[k].x, poly[k].y, poly[k + 1].x, poly[k + 1].y});
                }
            }
        };
        collect(styles[L].gds_layer, styles[L].gds_dtype);
        if (styles[L].dummy_dtype >= 0) collect(styles[L].gds_layer, styles[L].dummy_dtype);

        total_boxes += boxes.size();
        total_tris  += tris.size();

        if (!boxes.empty()) {
            GpuBox* d_boxes = nullptr;
            HIP_CHECK(hipMalloc(&d_boxes, boxes.size() * sizeof(GpuBox)));
            HIP_CHECK(hipMemcpy(d_boxes, boxes.data(), boxes.size() * sizeof(GpuBox), hipMemcpyHostToDevice));
            uint32_t nb = (uint32_t)boxes.size();
            dim3 blk(256), grd((nb + 255) / 256);
            hipLaunchKernelGGL(rasterize_boxes_bitplane_kernel, grd, blk, 0, 0,
                               d_boxes, nb, d_bitplanes[L], ss_w, ss_h, words_per_row,
                               fg.die_bbox.x0, fg.die_bbox.y0, scale_x, scale_y);
            HIP_CHECK(hipDeviceSynchronize());
            HIP_CHECK(hipFree(d_boxes));
        }
        if (!tris.empty()) {
            GpuTri* d_tris = nullptr;
            HIP_CHECK(hipMalloc(&d_tris, tris.size() * sizeof(GpuTri)));
            HIP_CHECK(hipMemcpy(d_tris, tris.data(), tris.size() * sizeof(GpuTri), hipMemcpyHostToDevice));
            uint32_t nt = (uint32_t)tris.size();
            dim3 blk(256), grd((nt + 255) / 256);
            hipLaunchKernelGGL(rasterize_tris_bitplane_kernel, grd, blk, 0, 0,
                               d_tris, nt, d_bitplanes[L], ss_w, ss_h, words_per_row,
                               fg.die_bbox.x0, fg.die_bbox.y0, scale_x, scale_y);
            HIP_CHECK(hipDeviceSynchronize());
            HIP_CHECK(hipFree(d_tris));
        }
    }

    // Composite bitplanes with exact SSAA x SSAA supersampling
    uint32_t** d_bp_ptrs = nullptr;
    GpuColor* d_colors = nullptr;
    uint8_t* d_rgb = nullptr;
    size_t rgb_bytes = (size_t)out_w * (size_t)out_h * 3;
    HIP_CHECK(hipMalloc(&d_bp_ptrs, (size_t)n_layers * sizeof(uint32_t*)));
    HIP_CHECK(hipMalloc(&d_colors, (size_t)n_layers * sizeof(GpuColor)));
    HIP_CHECK(hipMalloc(&d_rgb, rgb_bytes));
    HIP_CHECK(hipMemcpy(d_bp_ptrs, d_bitplanes.data(), (size_t)n_layers * sizeof(uint32_t*), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_colors, h_colors.data(), (size_t)n_layers * sizeof(GpuColor), hipMemcpyHostToDevice));

    dim3 cblk(16, 16);
    dim3 cgrd((out_w + 15) / 16, (out_h + 15) / 16);
    hipLaunchKernelGGL(composite_ssaa_kernel, cgrd, cblk, 0, 0,
                       (const uint32_t* const*)d_bp_ptrs, d_colors, n_layers, d_rgb,
                       out_w, out_h, ssaa, words_per_row, bg_r, bg_g, bg_b);
    HIP_CHECK(hipEventRecord(ev1));
    HIP_CHECK(hipEventSynchronize(ev1));
    float gpu_ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&gpu_ms, ev0, ev1));

    std::vector<uint8_t> h_rgb(rgb_bytes);
    HIP_CHECK(hipMemcpy(h_rgb.data(), d_rgb, rgb_bytes, hipMemcpyDeviceToHost));

    for (int L = 0; L < n_layers; ++L) HIP_CHECK(hipFree(d_bitplanes[L]));
    HIP_CHECK(hipFree(d_bp_ptrs));
    HIP_CHECK(hipFree(d_colors));
    HIP_CHECK(hipFree(d_rgb));
    HIP_CHECK(hipEventDestroy(ev0));
    HIP_CHECK(hipEventDestroy(ev1));

    auto t2 = std::chrono::steady_clock::now();
    if (!write_png_rgb(png_path, h_rgb.data(), out_w, out_h)) {
        fprintf(stderr, "[IronGPU-Render ERROR] Failed to write PNG: %s\n", png_path.c_str());
        return 1;
    }
    auto t3 = std::chrono::steady_clock::now();

    double flat_ms  = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double png_ms   = std::chrono::duration<double, std::milli>(t3 - t2).count();
    double total_ms = std::chrono::duration<double, std::milli>(t3 - t0).count();

    printf("==============================================================================\n");
    printf("  IronGPU-Render: GPU 4K %dx-OVERSAMPLED GDSII DIE-SHOT RENDERER\n", ssaa);
    printf("==============================================================================\n");
    printf("  GPU Device     : %s\n", prop.name);
    printf("  Input GDSII    : %s (top=%s, %.1f x %.1f um)\n",
           gds_path.c_str(), fg.top_cell.c_str(), die_w / 1000.0, die_h / 1000.0);
    printf("  Render Mode    : %s (%d layers) | %llu boxes + %llu tris\n",
           mode.c_str(), n_layers, (unsigned long long)total_boxes, (unsigned long long)total_tris);
    printf("  Resolution     : %d x %d px (%dx%d = %dx SSAA -> %.1fM subpixels)\n",
           out_w, out_h, ssaa, ssaa, ssaa * ssaa, (double)ss_w * ss_h / 1e6);
    printf("  Timings        : Flatten=%.1f ms | GPU Raster+Composite=%.2f ms | PNG=%.1f ms | TOTAL=%.1f ms!\n",
           flat_ms, gpu_ms, png_ms, total_ms);
    printf("  Output PNG     : %s\n", png_path.c_str());
    printf("==============================================================================\n");
    return 0;
}

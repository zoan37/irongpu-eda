// ============================================================================
// IronGPU-Extract: Zero-KLayout Native C++17 Complete GF180MCU Extractor
// ============================================================================
// Replaces BOTH extractors/extract_gf180_layers.py AND extract_antenna_3d.py!
// Cold .gds -> all 232 GF180MCU DRC/density edge layers + 16 electrical net
// sidecars + 9 well-ID sidecars + 8 via layers + optional 11-stage IG3A0001
// 3D antenna graph in ~20 seconds with ZERO Python and ZERO KLayout!
//
// Usage:
//   irongpu_extract <chip_top.gds> <out_dir>
//                   [--top CELL] [--antenna3d OUT.bin] [--metal-top 11]
//                   [--threads N] [--quiet]
// ============================================================================

#include "irongpu_gf180_extract.h"

#include <cstdio>
#include <cstdlib>
#include <string>

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr,
                "Usage: %s <chip_top.gds> <out_dir> [--top CELL] [--antenna3d OUT.bin] "
                "[--metal-top 6|9|11|30] [--threads N] [--quiet]\n",
                argv[0]);
        return 1;
    }

    irongpu::gf180::ExtractOptions opt;
    opt.gds_path = argv[1];
    opt.out_dir  = argv[2];

    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--top" && i + 1 < argc) {
            opt.top_cell = argv[++i];
        } else if (a == "--antenna3d" && i + 1 < argc) {
            opt.antenna3d_path = argv[++i];
        } else if (a == "--metal-top" && i + 1 < argc) {
            int mt = std::atoi(argv[++i]);
            if (mt != 6 && mt != 9 && mt != 11 && mt != 30) {
                fprintf(stderr, "Invalid --metal-top %d (must be 6, 9, 11, or 30)\n", mt);
                return 1;
            }
            opt.metal_top = (uint32_t)mt;
        } else if (a == "--threads" && i + 1 < argc) {
            opt.num_threads = std::atoi(argv[++i]);
        } else if (a == "--quiet" || a == "-q") {
            opt.quiet = true;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return 1;
        }
    }

    auto st = irongpu::gf180::run_gf180_extract(opt);
    if (std::getenv("IRONGPU_PROFILE")) irongpu::poly_gpu::gpu_poly_print_stats();
    if (!st.ok) {
        fprintf(stderr, "[IronGPU-Extract ERROR] %s\n", st.error.c_str());
        return 1;
    }
    return 0;
}

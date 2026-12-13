# ============================================================================
# IronGPU-EDA — Dual AMD ROCm/HIP + NVIDIA CUDA Makefile
#
# Usage:
#   make                  # Auto-detects hipcc (AMD ROCm) or nvcc (NVIDIA CUDA)
#   make BACKEND=hip      # Force AMD ROCm/HIP
#   make BACKEND=cuda     # Force NVIDIA CUDA
#   make clean
# ============================================================================

ifeq ($(BACKEND),)
  ifneq ($(shell which hipcc /opt/rocm/bin/hipcc 2>/dev/null),)
    BACKEND := hip
  else ifneq ($(shell which nvcc /usr/local/cuda/bin/nvcc 2>/dev/null),)
    BACKEND := cuda
  else
    BACKEND := hip
  endif
endif

BUILD := build

ifeq ($(BACKEND),cuda)
  NVCC := $(shell which nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
  CUDA_ARCH ?= native
  GPUCC := $(NVCC)
  GPUFLAGS := -O3 -std=c++17 -arch=$(CUDA_ARCH) -Iinclude -x cu
else
  HIPCC := $(shell which hipcc 2>/dev/null || echo /opt/rocm/bin/hipcc)
  HIP_ARCH ?= gfx1201
  ROCM_LIB ?= /opt/rocm/lib
  GPUCC := $(HIPCC)
  GPUFLAGS := -O3 -std=c++17 --offload-arch=$(HIP_ARCH) -Iinclude -I/opt/rocm/include -L$(ROCM_LIB) -Wl,-rpath,$(ROCM_LIB)
endif

SIGNOFF_SRCS := $(wildcard signoff/*.hip)
SIGNOFF_BINS := $(patsubst signoff/%.hip,$(BUILD)/%,$(SIGNOFF_SRCS))

SECURITY_SRCS := $(wildcard security/*.hip)
SECURITY_BINS := $(patsubst security/%.hip,$(BUILD)/%,$(SECURITY_SRCS))

.PHONY: all signoff security clean info

all: info signoff security

info:
	@echo "[IronGPU-EDA] Building with BACKEND=$(BACKEND) ($(GPUCC))"

signoff: $(BUILD) $(SIGNOFF_BINS)

security: $(BUILD) $(SECURITY_BINS)

$(BUILD):
	@mkdir -p $(BUILD)

$(BUILD)/%: signoff/%.hip include/gpu_compat.h
	$(GPUCC) $(GPUFLAGS) $< -o $@

$(BUILD)/%: security/%.hip include/gpu_compat.h
	$(GPUCC) $(GPUFLAGS) $< -o $@

clean:
	rm -rf $(BUILD)

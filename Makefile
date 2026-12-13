# ============================================================================
# IronGPU-EDA — Cross-Vendor GPU Makefile (AMD ROCm/HIP + NVIDIA CUDA + Apple Metal)
#
# Usage:
#   make                  # Auto-detects hipcc (AMD), nvcc (NVIDIA), or clang++/Metal (macOS)
#   make BACKEND=hip      # Force AMD ROCm/HIP
#   make BACKEND=cuda     # Force NVIDIA CUDA
#   make BACKEND=metal    # Force Apple Silicon Metal (macOS)
#   make clean
# ============================================================================

UNAME_S := $(shell uname -s)

ifeq ($(BACKEND),)
  ifeq ($(UNAME_S),Darwin)
    BACKEND := metal
  else ifneq ($(shell command -v hipcc 2>/dev/null || (test -x /opt/rocm/bin/hipcc && echo /opt/rocm/bin/hipcc)),)
    BACKEND := hip
  else ifneq ($(shell command -v nvcc 2>/dev/null || (test -x /usr/local/cuda/bin/nvcc && echo /usr/local/cuda/bin/nvcc)),)
    BACKEND := cuda
  else
    BACKEND := hip
  endif
endif

BUILD := build

ifeq ($(BACKEND),cuda)
  NVCC := $(shell command -v nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
  CUDA_ARCH ?= native
  GPUCC := $(NVCC)
  GPUFLAGS := -O3 -std=c++17 -arch=$(CUDA_ARCH) -Iinclude -x cu
  BUILD_SIG := cuda:$(CUDA_ARCH)
else ifeq ($(BACKEND),metal)
  GPUCC := clang++
  GPUFLAGS := -O3 -std=c++17 -fobjc-arc -framework Metal -framework Foundation
  BUILD_SIG := metal:darwin
else
  ROCM_PATH ?= /opt/rocm
  HIPCC := $(shell command -v hipcc 2>/dev/null || echo $(ROCM_PATH)/bin/hipcc)
  AUTO_HIP_ARCHS := $(shell command -v rocm_agent_enumerator >/dev/null 2>&1 && rocm_agent_enumerator | grep -v '^gfx000$$' | sort -u)
  HIP_ARCH ?= $(if $(AUTO_HIP_ARCHS),$(AUTO_HIP_ARCHS),gfx1201)
  HIP_ARCH_FLAGS := $(foreach a,$(HIP_ARCH),--offload-arch=$(a))
  ROCM_LIB ?= $(ROCM_PATH)/lib
  GPUCC := $(HIPCC)
  GPUFLAGS := -O3 -std=c++17 $(HIP_ARCH_FLAGS) -Iinclude -I$(ROCM_PATH)/include -L$(ROCM_LIB) -Wl,-rpath,$(ROCM_LIB)
  BUILD_SIG := hip:$(subst $(eval) ,-,$(HIP_ARCH))
endif

SIGNOFF_SRCS := $(wildcard signoff/*.hip)
SIGNOFF_BINS := $(patsubst signoff/%.hip,$(BUILD)/%,$(SIGNOFF_SRCS))

SECURITY_SRCS := $(wildcard security/*.hip)
SECURITY_BINS := $(patsubst security/%.hip,$(BUILD)/%,$(SECURITY_SRCS))

SIG_FILE := $(BUILD)/.build_sig

.PHONY: all signoff security metal clean info force_sig

ifeq ($(BACKEND),metal)
all: info metal
else
all: info signoff security
endif

info:
	@echo "[IronGPU-EDA] Building with BACKEND=$(BACKEND) ($(GPUCC), sig=$(BUILD_SIG))"

$(BUILD):
	@mkdir -p $(BUILD)

# Track backend/arch fingerprint so switching BACKEND=hip <-> cuda rebuilds cleanly
$(SIG_FILE): force_sig | $(BUILD)
	@old="$$(cat $(SIG_FILE) 2>/dev/null || true)"; \
	if [ "$$old" != "$(BUILD_SIG)" ]; then echo "$(BUILD_SIG)" > $(SIG_FILE); fi

signoff: $(SIGNOFF_BINS)

security: $(SECURITY_BINS)

metal: $(BUILD)/irongpu_metal

$(BUILD)/irongpu_metal: metal/irongpu_metal.mm $(SIG_FILE) | $(BUILD)
	clang++ -O3 -std=c++17 -fobjc-arc -framework Metal -framework Foundation $< -o $@

$(BUILD)/%: signoff/%.hip include/gpu_compat.h $(SIG_FILE) | $(BUILD)
	$(GPUCC) $(GPUFLAGS) $< -o $@

$(BUILD)/%: security/%.hip include/gpu_compat.h $(SIG_FILE) | $(BUILD)
	$(GPUCC) $(GPUFLAGS) $< -o $@

clean:
	rm -rf $(BUILD)

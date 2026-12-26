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
else ifeq ($(BACKEND),hip)
  ROCM_PATH ?= /opt/rocm
  HIPCC := $(shell command -v hipcc 2>/dev/null || echo $(ROCM_PATH)/bin/hipcc)
  ROCM_AGENT_ENUM := $(shell command -v rocm_agent_enumerator 2>/dev/null || (test -x $(ROCM_PATH)/bin/rocm_agent_enumerator && echo $(ROCM_PATH)/bin/rocm_agent_enumerator))
  AUTO_HIP_ARCHS := $(if $(ROCM_AGENT_ENUM),$(shell $(ROCM_AGENT_ENUM) | grep -v '^gfx000$$' | sort -u))
  HIP_ARCH ?= $(if $(AUTO_HIP_ARCHS),$(AUTO_HIP_ARCHS),gfx1201)
  HIP_ARCH_FLAGS := $(foreach a,$(HIP_ARCH),--offload-arch=$(a))
  ROCM_LIB ?= $(ROCM_PATH)/lib
  GPUCC := $(HIPCC)
  GPUFLAGS := -O3 -std=c++17 $(HIP_ARCH_FLAGS) -Iinclude -I$(ROCM_PATH)/include -L$(ROCM_LIB) -Wl,-rpath,$(ROCM_LIB)
  BUILD_SIG := hip:$(subst $(eval) ,-,$(HIP_ARCH))
else
  $(error Unsupported BACKEND='$(BACKEND)'; expected hip, cuda, or metal)
endif

SIGNOFF_SRCS := $(filter-out signoff/irongpu_poly_bool_gpu.hip,$(wildcard signoff/*.hip))
SIGNOFF_BINS := $(patsubst signoff/%.hip,$(BUILD)/%,$(SIGNOFF_SRCS)) $(BUILD)/irongpu_extract $(BUILD)/irongpu_extract_sky130 $(BUILD)/irongpu_gds_id

SECURITY_SRCS := $(wildcard security/*.hip)
SECURITY_BINS := $(patsubst security/%.hip,$(BUILD)/%,$(SECURITY_SRCS))

SIG_FILE := $(BUILD)/.build_sig

.PHONY: all signoff security metal test clean info force_sig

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

$(BUILD)/irongpu_metal: metal/irongpu_metal.mm $(wildcard metal/*.h) $(wildcard include/*.h) $(SIG_FILE) | $(BUILD)
	$(GPUCC) $(GPUFLAGS) -Imetal -Iinclude $< -o $@

test: all
	python3 tests/test_diff_equiv.py --backend $(BACKEND) --build-dir $(BUILD)

CXX ?= c++
ifeq ($(BACKEND),cuda)
$(BUILD)/irongpu_poly_bool_gpu.o: signoff/irongpu_poly_bool_gpu.hip include/irongpu_poly_bool_gpu.h include/gpu_compat.h $(SIG_FILE) | $(BUILD)
	$(GPUCC) $(GPUFLAGS) -c $< -o $@

$(BUILD)/irongpu_extract: signoff/irongpu_extract.cpp $(BUILD)/irongpu_poly_bool_gpu.o $(wildcard include/*.h) $(SIG_FILE) | $(BUILD)
	$(GPUCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -Iinclude -DIRONGPU_POLY_GPU=1 -Xcompiler -pthread $< $(BUILD)/irongpu_poly_bool_gpu.o -o $@
$(BUILD)/irongpu_extract_sky130: signoff/irongpu_extract_sky130.cpp $(BUILD)/irongpu_poly_bool_gpu.o $(wildcard include/*.h) $(SIG_FILE) | $(BUILD)
	$(GPUCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -Iinclude -DIRONGPU_POLY_GPU=1 -Xcompiler -pthread $< $(BUILD)/irongpu_poly_bool_gpu.o -o $@
else ifeq ($(BACKEND),hip)
$(BUILD)/irongpu_extract: signoff/irongpu_extract.cpp signoff/irongpu_poly_bool_gpu.hip $(wildcard include/*.h) $(SIG_FILE) | $(BUILD)
	$(GPUCC) $(GPUFLAGS) -DIRONGPU_POLY_GPU=1 -pthread signoff/irongpu_extract.cpp signoff/irongpu_poly_bool_gpu.hip -o $@
$(BUILD)/irongpu_extract_sky130: signoff/irongpu_extract_sky130.cpp signoff/irongpu_poly_bool_gpu.hip $(wildcard include/*.h) $(SIG_FILE) | $(BUILD)
	$(GPUCC) $(GPUFLAGS) -DIRONGPU_POLY_GPU=1 -pthread signoff/irongpu_extract_sky130.cpp signoff/irongpu_poly_bool_gpu.hip -o $@
else
$(BUILD)/irongpu_extract: signoff/irongpu_extract.cpp $(wildcard include/*.h) | $(BUILD)
	$(CXX) -O3 -std=c++17 -pthread -Iinclude $< -o $@
$(BUILD)/irongpu_extract_sky130: signoff/irongpu_extract_sky130.cpp $(wildcard include/*.h) | $(BUILD)
	$(CXX) -O3 -std=c++17 -pthread -Iinclude $< -o $@
endif

$(BUILD)/irongpu_gds_id: signoff/irongpu_gds_id.cpp | $(BUILD)
	$(CXX) -O3 -std=c++17 $< -o $@

$(BUILD)/irongpu_render: signoff/irongpu_render.hip $(wildcard include/*.h) $(SIG_FILE) | $(BUILD)
	$(GPUCC) $(GPUFLAGS) $< -lz -o $@

$(BUILD)/%: signoff/%.hip $(wildcard include/*.h) $(SIG_FILE) | $(BUILD)
	$(GPUCC) $(GPUFLAGS) $< -o $@

$(BUILD)/%: security/%.hip include/gpu_compat.h $(SIG_FILE) | $(BUILD)
	$(GPUCC) $(GPUFLAGS) $< -o $@

clean:
	rm -rf $(BUILD)

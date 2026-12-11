CC          := clang
CXX         := clang++
PYTHON      := .venv/bin/python
PYTEST      := .venv/bin/pytest
BUILD_DIR   := build
RESULTS_DIR := results

# Auto-detect Homebrew keg-only / optional libraries without hard failing if absent
LIBOMP_DIR := $(firstword $(wildcard /opt/homebrew/opt/libomp /usr/local/opt/libomp))
MPFR_DIR   := $(firstword $(wildcard /opt/homebrew/opt/mpfr /usr/local/opt/mpfr))
GMP_DIR    := $(firstword $(wildcard /opt/homebrew/opt/gmp /usr/local/opt/gmp))

CFLAGS_BASE := -std=c11 -O3 -Wall -Wextra -I csrc/include -fPIC
CFLAGS_FP   := $(CFLAGS_BASE) -ffp-contract=off
LDFLAGS_LIB :=

ifneq ($(MPFR_DIR),)
ifneq ($(GMP_DIR),)
CFLAGS_BASE += -DOZAKI_HAVE_MPFR -I$(MPFR_DIR)/include -I$(GMP_DIR)/include
CFLAGS_FP   += -DOZAKI_HAVE_MPFR -I$(MPFR_DIR)/include -I$(GMP_DIR)/include
LDFLAGS_LIB += -L$(MPFR_DIR)/lib -lmpfr -L$(GMP_DIR)/lib -lgmp \
               -Wl,-rpath,$(MPFR_DIR)/lib -Wl,-rpath,$(GMP_DIR)/lib
endif
endif

ifneq ($(LIBOMP_DIR),)
OMP_CFLAGS  := -DOZAKI_USE_OPENMP -Xpreprocessor -fopenmp -I$(LIBOMP_DIR)/include
OMP_LDFLAGS := -L$(LIBOMP_DIR)/lib -lomp -Wl,-rpath,$(LIBOMP_DIR)/lib
else
OMP_CFLAGS  :=
OMP_LDFLAGS :=
endif

# Flatten each JSON list into group/path entries for make's word functions.
BUILD_MANIFEST := build_manifest.json
BUILD_SOURCES := $(shell python3 -c 'import json; data = json.load(open("$(BUILD_MANIFEST)")); print(" ".join(f"{group}/{path}" for group, paths in data.items() for path in paths))')
ifeq ($(BUILD_SOURCES),)
$(error Cannot read source lists from $(BUILD_MANIFEST))
endif
manifest_sources = $(patsubst $(1)/%,%,$(filter $(1)/%,$(BUILD_SOURCES)))
CSRC_STRICT := $(call manifest_sources,csrc_strict)
CSRC_REST   := $(call manifest_sources,csrc_rest)
SME_ASM     := $(call manifest_sources,sme_asm)
INTERPOSE_SOURCES := $(call manifest_sources,interpose_sources)

OBJS_STRICT := $(patsubst csrc/%.c,$(BUILD_DIR)/obj/%.o,$(CSRC_STRICT))
OBJS_REST   := $(patsubst csrc/%.c,$(BUILD_DIR)/obj/%.o,$(CSRC_REST))
SME_ASM_OBJ := $(patsubst csrc/%.S,$(BUILD_DIR)/obj/%.o,$(SME_ASM))
SME_TEST_ASM_OBJ := $(BUILD_DIR)/obj/sme/ozaki_sme_gemm_test.o
ZSOLVER_TEST_OBJ := $(BUILD_DIR)/obj/sme/ozaki_sme_neon_zsolver_test.o
LIB_OBJS    := $(OBJS_STRICT) $(OBJS_REST) $(SME_ASM_OBJ)

DYLIB := $(BUILD_DIR)/libmetal_ozaki_core.dylib
ARLIB := $(BUILD_DIR)/libmetal_ozaki_core.a
MTL_DYLIB := $(BUILD_DIR)/libmetal_ozaki.dylib
MTL_ARLIB := $(BUILD_DIR)/libmetal_ozaki.a
MTL_TEST_ARLIB := $(BUILD_DIR)/libmetal_ozaki_test.a
INTERPOSE_ACCEL_DYLIB := $(BUILD_DIR)/libmetal_ozaki_interpose_accelerate.dylib
INTERPOSE_OPENBLAS_DYLIB := $(BUILD_DIR)/libmetal_ozaki_interpose_openblas.dylib
TEST_C_BIN := $(BUILD_DIR)/test_ozaki_core
TEST_MTL_BIN := $(BUILD_DIR)/test_ozaki_metal
TEST_CRT_BIN := $(BUILD_DIR)/test_metal_phase3_crt
TEST_FAILURE_BIN := $(BUILD_DIR)/test_metal_phase3_failure
TEST_P4_M1_BIN := $(BUILD_DIR)/test_ozaki_phase4_m1
TEST_P4_FP64_BIN := $(BUILD_DIR)/test_metal_phase4_fp64_soft
TEST_P4_M2_SHADERS_BIN := $(BUILD_DIR)/test_metal_phase4_m2_shaders
TEST_P4_MTL_BIN := $(BUILD_DIR)/test_ozaki_metal_phase4
TEST_P4_SOLVER_BIN := $(BUILD_DIR)/test_metal_phase4_solver
TEST_P4_NEON_BIN := $(BUILD_DIR)/test_ozaki_cpu_neon
TEST_P5_ZGEMM_CORE_BIN := $(BUILD_DIR)/test_ozaki_zgemm_core
TEST_P5_ZGEMM_MTL_BIN := $(BUILD_DIR)/test_metal_phase5_zgemm
TEST_P56_DGEMM_BIN := $(BUILD_DIR)/test_ozaki_sme_neon_dgemm
TEST_P56_SOLVER_BIN := $(BUILD_DIR)/test_ozaki_sme_neon_solver
TEST_P6_ZSOLVER_BIN := $(BUILD_DIR)/test_metal_phase6_zsolver
TEST_P7_MXP_BIN := $(BUILD_DIR)/test_metal_phase7_mxp
TEST_P7_SMIRNOV_BIN := $(BUILD_DIR)/test_metal_phase7_smirnov
TEST_P8_ZMXP_BIN := $(BUILD_DIR)/test_metal_phase8_zmxp
EXEC_BIN = $(if $(filter /%,$(1)),$(1),./$(1))

SCIPY_OPENBLAS_DYLIB    := $(shell $(PYTHON) -c "import scipy_openblas32, glob; libs = [p for p in sorted(glob.glob(scipy_openblas32.get_lib_dir() + '/*.dylib')) if 'openblas64' not in p.lower()]; print(libs[0] if libs else '')" 2>/dev/null)
BREW_OPENBLAS_DYLIB     := $(firstword $(wildcard /opt/homebrew/opt/openblas/lib/libopenblas.dylib /usr/local/opt/openblas/lib/libopenblas.dylib))
DETECTED_OPENBLAS_DYLIB := $(firstword $(SCIPY_OPENBLAS_DYLIB) $(BREW_OPENBLAS_DYLIB))

PHASE0_BINS := \
	$(BUILD_DIR)/bench_cpu_blas \
	$(BUILD_DIR)/bench_cpu_neon_fp64 \
	$(BUILD_DIR)/bench_cpu_stream \
	$(BUILD_DIR)/bench_cpu_encode \
	$(BUILD_DIR)/bench_metal_overhead \
	$(BUILD_DIR)/bench_slc_handoff \
	$(BUILD_DIR)/bench_agx_alu \
	$(BUILD_DIR)/bench_matmul2d

QUICK ?= 0

.PHONY: all doctor build build-core build-phase2 build-phase3 build-phase4 build-phase5 build-phase56 build-phase678 build-phase0 test test-c test-phase3-c test-phase4-c test-phase5-c test-phase56-c test-phase678-c test-metal test-py test-py-core test-phase2 phase1-spectrum spectrum bench-phase0 bench-phase0-cpu bench-phase0-metal bench-cpu-stream bench-micro phase3-acceptance phase4-acceptance acceptance clean

all: build

$(BUILD_DIR)/obj $(BUILD_DIR)/obj/sme:
	@mkdir -p $@

$(BUILD_DIR)/obj/%.o: csrc/%.c csrc/include/ozaki.h | $(BUILD_DIR)/obj
	$(CC) $(if $(filter $<,$(CSRC_STRICT)),$(CFLAGS_FP),$(CFLAGS_BASE)) $(OMP_CFLAGS) -c $< -o $@

$(BUILD_DIR)/obj/ozaki_ref.o: csrc/ozaki_scaling.h csrc/ozaki_accu_layout.h
$(BUILD_DIR)/obj/cpu_encode.o: csrc/ozaki_cpu_threads.h
$(BUILD_DIR)/obj/ozaki_cpu_neon.o: csrc/include/ozaki_cpu_blas.h csrc/ozaki_cpu_threads.h
$(BUILD_DIR)/obj/ozaki_accelerate.o: csrc/include/ozaki_cpu_blas.h csrc/include/ozaki_zgemm.h csrc/ozaki_cpu_threads.h
$(BUILD_DIR)/obj/ozaki_zgemm_moduli.o: csrc/include/ozaki_zgemm.h csrc/ozaki_scaling.h
$(BUILD_DIR)/obj/sme/ozaki_sme_neon_dgemm.o: csrc/sme/ozaki_sme_internal.h csrc/include/ozaki_cpu_blas.h csrc/ozaki_cpu_threads.h | $(BUILD_DIR)/obj/sme
$(BUILD_DIR)/obj/sme/ozaki_sme_neon_solver.o: csrc/include/ozaki_cpu_blas.h csrc/ozaki_cpu_threads.h | $(BUILD_DIR)/obj/sme
$(BUILD_DIR)/obj/sme/ozaki_sme_neon_zsolver.o $(ZSOLVER_TEST_OBJ): csrc/sme/ozaki_sme_neon_zsolver.c csrc/include/ozaki.h csrc/include/ozaki_zsolver.h csrc/include/ozaki_zgemm.h csrc/sme/ozaki_sme_internal.h csrc/ozaki_cpu_threads.h | $(BUILD_DIR)/obj/sme
	$(CC) $(CFLAGS_FP) -Werror $(OMP_CFLAGS) $(if $(filter $(ZSOLVER_TEST_OBJ),$@),-DOZAKI_ENABLE_TEST_HOOKS) -c $< -o $@

# The source enables SME only in the Darwin arm64 assembly slice.
$(BUILD_DIR)/obj/sme/%.o: csrc/sme/%.S | $(BUILD_DIR)/obj/sme
	$(CC) -c $< -o $@

$(SME_TEST_ASM_OBJ): csrc/sme/ozaki_sme_gemm.S | $(BUILD_DIR)/obj/sme
	$(CC) -DOZAKI_SME_ABI_TEST -c $< -o $@

$(LIB_OBJS): $(BUILD_MANIFEST)

$(DYLIB): $(LIB_OBJS) $(BUILD_MANIFEST)
	$(CC) -shared -o $@ $(LIB_OBJS) -ldl -lm $(LDFLAGS_LIB) $(OMP_LDFLAGS) -Wl,-install_name,@rpath/libmetal_ozaki_core.dylib

# Recreate static archives so removing a source from the manifest also removes its member.
MAKE_ARCHIVE = rm -f $@.tmp && ar rcs $@.tmp $(filter %.o,$^) && mv -f $@.tmp $@

$(ARLIB): $(LIB_OBJS) $(BUILD_MANIFEST)
	$(MAKE_ARCHIVE)

$(TEST_C_BIN): tests/c/test_ozaki_core.c $(ARLIB) csrc/ozaki_accu_layout.h
	$(CC) $(CFLAGS_BASE) $(OMP_CFLAGS) $< $(ARLIB) -o $@ -lm $(LDFLAGS_LIB) $(OMP_LDFLAGS)

build-core: $(DYLIB) $(ARLIB) $(TEST_C_BIN)

BENCH_COMMON_OBJ := $(BUILD_DIR)/obj/bench_common.o
BENCH_METAL_COMMON_OBJ := $(BUILD_DIR)/obj/bench_metal_common.o

$(BENCH_COMMON_OBJ): benchmarks/phase0/common/bench_common.c benchmarks/phase0/common/bench_common.h | $(BUILD_DIR)/obj
	$(CC) $(CFLAGS_BASE) -Ibenchmarks/phase0/common -c $< -o $@

$(BENCH_METAL_COMMON_OBJ): benchmarks/phase0/common/bench_metal_common.m benchmarks/phase0/common/bench_common.h | $(BUILD_DIR)/obj
	$(CC) -std=c11 -O3 -Wall -Wextra -fobjc-arc -Ibenchmarks/phase0/common -c $< -o $@

$(BUILD_DIR)/bench_cpu_blas: benchmarks/phase0/bench_cpu_blas.c $(BENCH_COMMON_OBJ) | $(BUILD_DIR)/obj
	$(CC) $(CFLAGS_BASE) -DACCELERATE_NEW_LAPACK -Ibenchmarks/phase0/common $^ -o $@ -framework Accelerate -ldl -lm

$(BUILD_DIR)/bench_cpu_neon_fp64: benchmarks/phase0/bench_cpu_neon_fp64.c $(BENCH_COMMON_OBJ) | $(BUILD_DIR)/obj
	$(CC) $(CFLAGS_BASE) $(OMP_CFLAGS) -Ibenchmarks/phase0/common $^ -o $@ $(OMP_LDFLAGS) -lm

$(BUILD_DIR)/bench_cpu_stream: benchmarks/phase0/bench_cpu_stream.c $(BENCH_COMMON_OBJ) | $(BUILD_DIR)/obj
	$(CC) $(CFLAGS_FP) -Werror -Ibenchmarks/phase0/common $^ -o $@ -lpthread -lm

bench-cpu-stream: $(BUILD_DIR)/bench_cpu_stream
	$(call EXEC_BIN,$(BUILD_DIR)/bench_cpu_stream)

$(BUILD_DIR)/bench_cpu_encode: benchmarks/phase0/bench_cpu_encode.c $(ARLIB) $(BENCH_COMMON_OBJ) | $(BUILD_DIR)/obj
	$(CC) $(CFLAGS_BASE) $(OMP_CFLAGS) -Ibenchmarks/phase0/common benchmarks/phase0/bench_cpu_encode.c $(BENCH_COMMON_OBJ) $(ARLIB) -o $@ -lm $(LDFLAGS_LIB) $(OMP_LDFLAGS)

$(BUILD_DIR)/bench_metal_overhead: benchmarks/phase0/bench_metal_overhead.m $(BENCH_COMMON_OBJ) $(BENCH_METAL_COMMON_OBJ) | $(BUILD_DIR)/obj
	$(CC) -std=c11 -O3 -Wall -Wextra -fobjc-arc -Ibenchmarks/phase0/common $^ -o $@ -framework Foundation -framework Metal -framework IOKit -lm

$(BUILD_DIR)/bench_slc_handoff: benchmarks/phase0/bench_slc_handoff.m $(BENCH_COMMON_OBJ) $(BENCH_METAL_COMMON_OBJ) | $(BUILD_DIR)/obj
	$(CC) -std=c11 -O3 -Wall -Wextra -fobjc-arc -Ibenchmarks/phase0/common $^ -o $@ -framework Foundation -framework Metal -framework IOKit -lm

$(BUILD_DIR)/bench_agx_alu: benchmarks/phase0/bench_agx_alu.m $(BENCH_COMMON_OBJ) $(BENCH_METAL_COMMON_OBJ) | $(BUILD_DIR)/obj
	$(CC) -std=c11 -O3 -Wall -Wextra -fobjc-arc -Ibenchmarks/phase0/common $^ -o $@ -framework Foundation -framework Metal -framework IOKit -lm

$(BUILD_DIR)/bench_matmul2d: benchmarks/phase0/bench_matmul2d.mm $(BENCH_COMMON_OBJ) $(BENCH_METAL_COMMON_OBJ) | $(BUILD_DIR)/obj
	$(CXX) -std=c++17 -O3 -Wall -Wextra -fobjc-arc -Ibenchmarks/phase0/common $^ -o $@ -framework Foundation -framework Metal -framework IOKit -lm

build-phase0: $(PHASE0_BINS)

METAL_OBJ_NAMES := $(patsubst csrc/metal/%.mm,%.o,$(call manifest_sources,metal_objs))
METAL_OBJS := $(addprefix $(BUILD_DIR)/obj/,$(METAL_OBJ_NAMES))
METAL_TEST_OBJ_NAMES := $(filter-out ozaki_metal_scaling.o,$(METAL_OBJ_NAMES))
METAL_TEST_OBJS := $(addprefix $(BUILD_DIR)/obj/test/,$(METAL_TEST_OBJ_NAMES)) $(filter-out $(addprefix $(BUILD_DIR)/obj/,$(METAL_TEST_OBJ_NAMES)),$(METAL_OBJS))
PHASE678_METAL_NAMES := $(patsubst csrc/metal/%.mm,%.o,$(call manifest_sources,phase678_strict_objs))
$(addprefix $(BUILD_DIR)/obj/,$(PHASE678_METAL_NAMES)) $(addprefix $(BUILD_DIR)/obj/test/,$(PHASE678_METAL_NAMES)): METAL_WARNINGS := -Werror

METAL_CXXFLAGS := -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -fPIC -fobjc-arc -I csrc/include -DOZAKI_DEFAULT_SHADER_DIR=\"csrc/metal/shaders\"
METAL_HEADERS := csrc/include/ozaki_metal.h csrc/include/ozaki_cpu_blas.h csrc/include/ozaki_solver.h \
                 csrc/metal/ozaki_metal_internal.h csrc/metal/ozaki_metal_common.h csrc/metal/ozaki_metal_shared.h \
                 csrc/metal/ozaki_metal_scaling.h csrc/include/ozaki.h csrc/ozaki_scaling.h csrc/ozaki_cpu_threads.h
$(BUILD_DIR)/obj/ozaki_metal.o $(BUILD_DIR)/obj/test/ozaki_metal.o: csrc/include/ozaki_mxp.h csrc/include/ozaki_zmxp.h csrc/include/ozaki_smirnov.h
$(BUILD_DIR)/obj/ozaki_metal_scaling.o $(BUILD_DIR)/obj/test/ozaki_metal_scaling.o: csrc/ozaki_accu_layout.h
$(BUILD_DIR)/obj/ozaki_metal_zgemm.o $(BUILD_DIR)/obj/test/ozaki_metal_zgemm.o: csrc/include/ozaki_zgemm.h csrc/metal/ozaki_metal_zgemm_shared.h
$(BUILD_DIR)/obj/ozaki_metal_zsolver.o $(BUILD_DIR)/obj/test/ozaki_metal_zsolver.o: csrc/include/ozaki_zsolver.h csrc/include/ozaki_zgemm.h csrc/metal/ozaki_metal_zgemm_shared.h csrc/sme/ozaki_sme_internal.h
$(BUILD_DIR)/obj/ozaki_metal_mxp.o $(BUILD_DIR)/obj/test/ozaki_metal_mxp.o: csrc/include/ozaki_mxp.h csrc/sme/ozaki_sme_internal.h csrc/metal/ozaki_metal_team_wait.h
$(BUILD_DIR)/obj/ozaki_metal_smirnov.o $(BUILD_DIR)/obj/test/ozaki_metal_smirnov.o: csrc/include/ozaki_smirnov.h csrc/include/ozaki_zgemm.h csrc/metal/ozaki_metal_zgemm_shared.h
$(BUILD_DIR)/obj/ozaki_metal_zmxp.o $(BUILD_DIR)/obj/test/ozaki_metal_zmxp.o: csrc/include/ozaki_zmxp.h csrc/include/ozaki_zsolver.h csrc/sme/ozaki_sme_internal.h csrc/metal/ozaki_metal_team_wait.h

$(BUILD_DIR)/obj/%.o: csrc/metal/%.mm $(METAL_HEADERS) | $(BUILD_DIR)/obj
	$(CXX) $(METAL_CXXFLAGS) $(METAL_WARNINGS) -c $< -o $@

$(BUILD_DIR)/obj/test: | $(BUILD_DIR)/obj
	mkdir -p $@

$(BUILD_DIR)/obj/test/%.o: csrc/metal/%.mm $(METAL_HEADERS) | $(BUILD_DIR)/obj/test
	$(CXX) $(METAL_CXXFLAGS) $(METAL_WARNINGS) -DOZAKI_ENABLE_TEST_HOOKS -c $< -o $@

$(METAL_OBJS) $(METAL_TEST_OBJS): $(BUILD_MANIFEST)

$(MTL_DYLIB): $(METAL_OBJS) $(DYLIB) $(BUILD_MANIFEST)
	$(CXX) -shared -o $@ $(METAL_OBJS) -Wl,-reexport_library,$(DYLIB) -Wl,-rpath,@loader_path -framework Metal -framework Foundation -ldl -lm -Wl,-install_name,@rpath/libmetal_ozaki.dylib

$(MTL_ARLIB): $(METAL_OBJS) $(BUILD_MANIFEST)
	$(MAKE_ARCHIVE)

$(MTL_TEST_ARLIB): $(METAL_TEST_OBJS) $(BUILD_MANIFEST)
	$(MAKE_ARCHIVE)

$(TEST_MTL_BIN): tests/c/test_ozaki_metal.c $(MTL_ARLIB) $(ARLIB) $(BENCH_COMMON_OBJ) $(BENCH_METAL_COMMON_OBJ)
	$(CC) $(CFLAGS_BASE) $(OMP_CFLAGS) -Ibenchmarks/phase0/common tests/c/test_ozaki_metal.c $(MTL_ARLIB) $(ARLIB) $(BENCH_COMMON_OBJ) $(BENCH_METAL_COMMON_OBJ) -o $@ -lc++ -framework Metal -framework Foundation -framework IOKit -ldl -lm $(LDFLAGS_LIB) $(OMP_LDFLAGS)

build-phase2: $(MTL_DYLIB) $(MTL_ARLIB) $(TEST_MTL_BIN)

build-phase3: $(MTL_DYLIB) $(MTL_ARLIB) $(TEST_CRT_BIN) $(TEST_FAILURE_BIN)

build-phase4: $(DYLIB) $(ARLIB) $(MTL_DYLIB) $(MTL_ARLIB) $(TEST_P4_M1_BIN) $(TEST_P4_FP64_BIN) $(TEST_P4_M2_SHADERS_BIN) $(TEST_P4_MTL_BIN) $(TEST_P4_SOLVER_BIN) $(TEST_P4_NEON_BIN)

build-phase5: $(DYLIB) $(ARLIB) $(MTL_DYLIB) $(MTL_ARLIB) $(INTERPOSE_ACCEL_DYLIB) $(INTERPOSE_OPENBLAS_DYLIB) $(TEST_P5_ZGEMM_CORE_BIN) $(TEST_P5_ZGEMM_MTL_BIN)

build-phase56: $(TEST_P56_DGEMM_BIN) $(TEST_P56_SOLVER_BIN)

build-phase678: $(MTL_DYLIB) $(MTL_ARLIB) $(TEST_P6_ZSOLVER_BIN) $(TEST_P7_MXP_BIN) $(TEST_P7_SMIRNOV_BIN) $(TEST_P8_ZMXP_BIN)

build: build-core build-phase2 build-phase3 build-phase4 build-phase5 build-phase56 build-phase678 build-phase0

test-c: $(TEST_C_BIN)
	$(call EXEC_BIN,$(TEST_C_BIN))

test-phase3-c: $(TEST_CRT_BIN) $(TEST_FAILURE_BIN)
	$(call EXEC_BIN,$(TEST_CRT_BIN))
	$(call EXEC_BIN,$(TEST_FAILURE_BIN))

test-phase4-c: $(TEST_P4_M1_BIN) $(TEST_P4_FP64_BIN) $(TEST_P4_M2_SHADERS_BIN) $(TEST_P4_MTL_BIN) $(TEST_P4_SOLVER_BIN) $(TEST_P4_NEON_BIN)
	$(call EXEC_BIN,$(TEST_P4_M1_BIN))
	$(call EXEC_BIN,$(TEST_P4_FP64_BIN))
	$(call EXEC_BIN,$(TEST_P4_M2_SHADERS_BIN))
	OPENBLAS_DYLIB="$${OPENBLAS_DYLIB:-$(DETECTED_OPENBLAS_DYLIB)}" $(call EXEC_BIN,$(TEST_P4_MTL_BIN))
	OPENBLAS_DYLIB="$${OPENBLAS_DYLIB:-$(DETECTED_OPENBLAS_DYLIB)}" $(call EXEC_BIN,$(TEST_P4_SOLVER_BIN))
	OPENBLAS_DYLIB="$${OPENBLAS_DYLIB:-$(DETECTED_OPENBLAS_DYLIB)}" $(call EXEC_BIN,$(TEST_P4_NEON_BIN))

test-phase5-c: $(TEST_P5_ZGEMM_CORE_BIN) $(TEST_P5_ZGEMM_MTL_BIN)
	OPENBLAS_DYLIB="$${OPENBLAS_DYLIB:-$(DETECTED_OPENBLAS_DYLIB)}" $(call EXEC_BIN,$(TEST_P5_ZGEMM_CORE_BIN))
	OPENBLAS_DYLIB="$${OPENBLAS_DYLIB:-$(DETECTED_OPENBLAS_DYLIB)}" $(call EXEC_BIN,$(TEST_P5_ZGEMM_MTL_BIN))

test-phase56-c: $(TEST_P56_DGEMM_BIN) $(TEST_P56_SOLVER_BIN)
	$(call EXEC_BIN,$(TEST_P56_DGEMM_BIN))
	OPENBLAS_DYLIB="$${OPENBLAS_DYLIB:-$(DETECTED_OPENBLAS_DYLIB)}" $(call EXEC_BIN,$(TEST_P56_SOLVER_BIN))

test-phase678-c: $(TEST_P6_ZSOLVER_BIN) $(TEST_P7_MXP_BIN) $(TEST_P7_SMIRNOV_BIN) $(TEST_P8_ZMXP_BIN)
	OPENBLAS_DYLIB="$${OPENBLAS_DYLIB:-$(DETECTED_OPENBLAS_DYLIB)}" $(call EXEC_BIN,$(TEST_P6_ZSOLVER_BIN))
	OPENBLAS_DYLIB="$${OPENBLAS_DYLIB:-$(DETECTED_OPENBLAS_DYLIB)}" $(call EXEC_BIN,$(TEST_P7_MXP_BIN))
	OPENBLAS_DYLIB="$${OPENBLAS_DYLIB:-$(DETECTED_OPENBLAS_DYLIB)}" $(call EXEC_BIN,$(TEST_P7_SMIRNOV_BIN))
	OPENBLAS_DYLIB="$${OPENBLAS_DYLIB:-$(DETECTED_OPENBLAS_DYLIB)}" $(call EXEC_BIN,$(TEST_P8_ZMXP_BIN))

test-metal: $(TEST_MTL_BIN) $(TEST_CRT_BIN) $(TEST_FAILURE_BIN) $(TEST_P4_FP64_BIN) $(TEST_P4_M2_SHADERS_BIN) $(TEST_P4_MTL_BIN) $(TEST_P4_SOLVER_BIN) $(TEST_P5_ZGEMM_MTL_BIN) $(TEST_P6_ZSOLVER_BIN) $(TEST_P7_MXP_BIN) $(TEST_P7_SMIRNOV_BIN) $(TEST_P8_ZMXP_BIN)
	$(call EXEC_BIN,$(TEST_MTL_BIN))
	$(call EXEC_BIN,$(TEST_CRT_BIN))
	$(call EXEC_BIN,$(TEST_FAILURE_BIN))
	$(call EXEC_BIN,$(TEST_P4_FP64_BIN))
	$(call EXEC_BIN,$(TEST_P4_M2_SHADERS_BIN))
	OPENBLAS_DYLIB="$${OPENBLAS_DYLIB:-$(DETECTED_OPENBLAS_DYLIB)}" $(call EXEC_BIN,$(TEST_P4_MTL_BIN))
	OPENBLAS_DYLIB="$${OPENBLAS_DYLIB:-$(DETECTED_OPENBLAS_DYLIB)}" $(call EXEC_BIN,$(TEST_P4_SOLVER_BIN))
	OPENBLAS_DYLIB="$${OPENBLAS_DYLIB:-$(DETECTED_OPENBLAS_DYLIB)}" $(call EXEC_BIN,$(TEST_P5_ZGEMM_MTL_BIN))
	OPENBLAS_DYLIB="$${OPENBLAS_DYLIB:-$(DETECTED_OPENBLAS_DYLIB)}" $(call EXEC_BIN,$(TEST_P6_ZSOLVER_BIN))
	OPENBLAS_DYLIB="$${OPENBLAS_DYLIB:-$(DETECTED_OPENBLAS_DYLIB)}" $(call EXEC_BIN,$(TEST_P7_MXP_BIN))
	OPENBLAS_DYLIB="$${OPENBLAS_DYLIB:-$(DETECTED_OPENBLAS_DYLIB)}" $(call EXEC_BIN,$(TEST_P7_SMIRNOV_BIN))
	OPENBLAS_DYLIB="$${OPENBLAS_DYLIB:-$(DETECTED_OPENBLAS_DYLIB)}" $(call EXEC_BIN,$(TEST_P8_ZMXP_BIN))

test-py: $(DYLIB) $(MTL_DYLIB) $(INTERPOSE_ACCEL_DYLIB) $(INTERPOSE_OPENBLAS_DYLIB)
	OZAKI_BUILD_DIR=$(abspath $(BUILD_DIR)) $(PYTEST) -v

test-py-core: $(DYLIB) $(MTL_DYLIB) $(INTERPOSE_ACCEL_DYLIB) $(INTERPOSE_OPENBLAS_DYLIB)
	OZAKI_BUILD_DIR=$(abspath $(BUILD_DIR)) $(PYTEST) -v -m "not archive"

phase1-spectrum test-phase2 phase3-acceptance phase4-acceptance bench-phase0-cpu bench-phase0-metal bench-phase0: export PYTHONPATH := wrappers/python:tools/bench

test-phase2: $(TEST_MTL_BIN) $(MTL_DYLIB)
	$(call EXEC_BIN,$(TEST_MTL_BIN))
	OZAKI_BUILD_DIR=$(abspath $(BUILD_DIR)) $(PYTHON) -m run_phase2_acceptance --bin $(TEST_MTL_BIN) --out-dir $(RESULTS_DIR)
	OZAKI_BUILD_DIR=$(abspath $(BUILD_DIR)) $(PYTEST) -v tests/python/test_metal_phase2.py

test: test-c test-phase3-c test-phase4-c test-phase5-c test-phase56-c test-phase678-c test-py

phase1-spectrum: $(DYLIB)
	$(PYTHON) -m spectrum --n 64 --out-dir $(RESULTS_DIR)

$(TEST_CRT_BIN): tests/c/test_metal_phase3_crt.mm $(ARLIB) csrc/metal/shaders/ozaki_crt.metal csrc/metal/ozaki_metal_shared.h
	$(CXX) -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -fobjc-arc -I csrc/include -I csrc/metal $< $(ARLIB) -o $@ -framework Foundation -framework Metal -lm $(LDFLAGS_LIB) $(OMP_LDFLAGS)

$(TEST_FAILURE_BIN): tests/c/test_metal_phase3_failure.mm $(MTL_ARLIB) $(ARLIB)
	$(CXX) -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -fobjc-arc -I csrc/include $^ -o $@ -framework Metal -framework Foundation -ldl -lm $(LDFLAGS_LIB) $(OMP_LDFLAGS)

$(TEST_P4_M1_BIN): tests/c/test_ozaki_phase4_m1.c $(ARLIB) csrc/include/ozaki.h
	$(CC) $(CFLAGS_FP) $(OMP_CFLAGS) $< $(ARLIB) -o $@ -lm $(LDFLAGS_LIB) $(OMP_LDFLAGS)

$(TEST_P4_FP64_BIN): tests/c/test_metal_phase4_fp64_soft.mm $(ARLIB) csrc/metal/shaders/ozaki_crt.metal csrc/metal/ozaki_metal_shared.h csrc/include/ozaki.h
	$(CXX) -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -fobjc-arc -I csrc/include -I csrc/metal $< $(ARLIB) -o $@ -framework Foundation -framework Metal -lm $(LDFLAGS_LIB) $(OMP_LDFLAGS)

$(TEST_P4_M2_SHADERS_BIN): tests/c/test_metal_phase4_m2_shaders.mm $(MTL_ARLIB) $(ARLIB) csrc/metal/shaders/ozaki_scaling.metal csrc/metal/shaders/ozaki_encode.metal csrc/metal/shaders/ozaki_gemm_mpp.metal csrc/metal/ozaki_metal_shared.h csrc/metal/ozaki_metal_scaling.h csrc/ozaki_scaling.h csrc/include/ozaki.h
	$(CXX) -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -fobjc-arc -I csrc/include -I csrc/metal $< $(MTL_ARLIB) $(ARLIB) -o $@ -framework Foundation -framework Metal -ldl -lm $(LDFLAGS_LIB) $(OMP_LDFLAGS)

$(TEST_P4_MTL_BIN): tests/c/test_ozaki_metal_phase4.c $(MTL_TEST_ARLIB) $(ARLIB) csrc/include/ozaki.h csrc/include/ozaki_cpu_blas.h csrc/include/ozaki_metal.h csrc/metal/ozaki_metal_internal.h
	$(CC) $(CFLAGS_FP) -DOZAKI_ENABLE_TEST_HOOKS $(OMP_CFLAGS) $< $(MTL_TEST_ARLIB) $(ARLIB) -o $@ -lc++ -framework Metal -framework Foundation -ldl -lm $(LDFLAGS_LIB) $(OMP_LDFLAGS)

$(TEST_P4_SOLVER_BIN): tests/c/test_metal_phase4_solver.c $(MTL_TEST_ARLIB) $(ARLIB) csrc/include/ozaki.h csrc/include/ozaki_cpu_blas.h csrc/include/ozaki_metal.h csrc/include/ozaki_solver.h
	$(CC) $(CFLAGS_FP) -DOZAKI_ENABLE_TEST_HOOKS $(OMP_CFLAGS) $< $(MTL_TEST_ARLIB) $(ARLIB) -o $@ -lc++ -framework Metal -framework Foundation -ldl -lm $(LDFLAGS_LIB) $(OMP_LDFLAGS)

$(TEST_P4_NEON_BIN): tests/c/test_ozaki_cpu_neon.c $(ARLIB) csrc/include/ozaki_cpu_blas.h
	$(CC) $(CFLAGS_FP) $< $(ARLIB) -o $@ -ldl -lm $(LDFLAGS_LIB) $(OMP_LDFLAGS)

$(TEST_P5_ZGEMM_CORE_BIN): tests/c/test_ozaki_zgemm_core.c $(ARLIB) csrc/include/ozaki_zgemm.h csrc/include/ozaki_cpu_blas.h
	$(CC) $(CFLAGS_FP) $(OMP_CFLAGS) $< $(ARLIB) -o $@ -ldl -lm $(LDFLAGS_LIB) $(OMP_LDFLAGS)

$(TEST_P5_ZGEMM_MTL_BIN): tests/c/test_metal_phase5_zgemm.c $(MTL_ARLIB) $(ARLIB) csrc/include/ozaki.h csrc/include/ozaki_cpu_blas.h csrc/include/ozaki_metal.h csrc/include/ozaki_zgemm.h
	$(CC) $(CFLAGS_FP) $(OMP_CFLAGS) $< $(MTL_ARLIB) $(ARLIB) -o $@ -lc++ -framework Metal -framework Foundation -ldl -lm $(LDFLAGS_LIB) $(OMP_LDFLAGS)

$(TEST_P56_DGEMM_BIN): tests/c/test_ozaki_sme_neon_dgemm.c $(SME_TEST_ASM_OBJ) $(ARLIB) csrc/include/ozaki_cpu_blas.h csrc/sme/ozaki_sme_internal.h
	$(CC) $(CFLAGS_FP) -DOZAKI_SME_ABI_TEST $< $(SME_TEST_ASM_OBJ) $(ARLIB) -o $@ -ldl -lm $(LDFLAGS_LIB) $(OMP_LDFLAGS)

$(TEST_P56_SOLVER_BIN): tests/c/test_ozaki_sme_neon_solver.c $(ARLIB) csrc/include/ozaki_cpu_blas.h
	$(CC) $(CFLAGS_FP) $< $(ARLIB) -o $@ -ldl -lm $(LDFLAGS_LIB) $(OMP_LDFLAGS)

$(TEST_P6_ZSOLVER_BIN): tests/c/test_metal_phase6_zsolver.c $(ZSOLVER_TEST_OBJ) $(MTL_TEST_ARLIB) $(ARLIB) csrc/include/ozaki_zsolver.h csrc/include/ozaki_zgemm.h csrc/include/ozaki_cpu_blas.h
	$(CC) $(CFLAGS_FP) -DOZAKI_ENABLE_TEST_HOOKS -Werror $(OMP_CFLAGS) $< $(ZSOLVER_TEST_OBJ) $(MTL_TEST_ARLIB) $(ARLIB) -o $@ -lc++ -framework Metal -framework Foundation -ldl -lm $(LDFLAGS_LIB) $(OMP_LDFLAGS)

$(TEST_P7_MXP_BIN): tests/c/test_metal_phase7_mxp.c $(MTL_TEST_ARLIB) $(ARLIB) csrc/include/ozaki_mxp.h csrc/include/ozaki_solver.h
	$(CC) $(CFLAGS_FP) -DOZAKI_ENABLE_TEST_HOOKS -Werror $(OMP_CFLAGS) $< $(MTL_TEST_ARLIB) $(ARLIB) -o $@ -lc++ -framework Metal -framework Foundation -ldl -lm $(LDFLAGS_LIB) $(OMP_LDFLAGS)

$(TEST_P7_SMIRNOV_BIN): tests/c/test_metal_phase7_smirnov.c $(MTL_TEST_ARLIB) $(ARLIB) csrc/include/ozaki.h csrc/include/ozaki_metal.h csrc/include/ozaki_smirnov.h csrc/include/ozaki_zgemm.h csrc/include/ozaki_zsolver.h csrc/metal/ozaki_metal_internal.h
	$(CC) $(CFLAGS_FP) -DOZAKI_ENABLE_TEST_HOOKS -Werror $(OMP_CFLAGS) $< $(MTL_TEST_ARLIB) $(ARLIB) -o $@ -lc++ -framework Metal -framework Foundation -ldl -lm $(LDFLAGS_LIB) $(OMP_LDFLAGS)

$(TEST_P8_ZMXP_BIN): tests/c/test_metal_phase8_zmxp.c $(MTL_TEST_ARLIB) $(ARLIB) csrc/include/ozaki_zmxp.h csrc/include/ozaki_zsolver.h
	$(CC) $(CFLAGS_FP) -DOZAKI_ENABLE_TEST_HOOKS -Werror $(OMP_CFLAGS) $< $(MTL_TEST_ARLIB) $(ARLIB) -o $@ -lc++ -framework Metal -framework Foundation -ldl -lm $(LDFLAGS_LIB) $(OMP_LDFLAGS)

$(INTERPOSE_ACCEL_DYLIB): $(filter %_accelerate.c,$(INTERPOSE_SOURCES)) csrc/interpose/ozaki_interpose_common.h csrc/include/ozaki_metal.h csrc/include/ozaki_cpu_blas.h csrc/include/ozaki_zgemm.h $(BUILD_MANIFEST) | $(BUILD_DIR)/obj
	$(CC) -std=c11 -O3 -ffp-contract=off -Wall -Wextra -fPIC -I csrc/include -shared $< -o $@ -framework Accelerate -ldl -lm -Wl,-install_name,@rpath/libmetal_ozaki_interpose_accelerate.dylib -Wl,-rpath,@loader_path

$(INTERPOSE_OPENBLAS_DYLIB): $(filter %_openblas.c,$(INTERPOSE_SOURCES)) csrc/interpose/ozaki_interpose_common.h csrc/include/ozaki_metal.h csrc/include/ozaki_cpu_blas.h csrc/include/ozaki_zgemm.h $(BUILD_MANIFEST) | $(BUILD_DIR)/obj
	$(CC) -std=c11 -O3 -ffp-contract=off -Wall -Wextra -fPIC -I csrc/include -shared $< -o $@ -ldl -lm -Wl,-install_name,@rpath/libmetal_ozaki_interpose_openblas.dylib -Wl,-rpath,@loader_path

phase3-acceptance: export OZAKI_BUILD_DIR := $(abspath $(BUILD_DIR))
phase3-acceptance: build $(TEST_CRT_BIN) $(TEST_FAILURE_BIN)
	$(call EXEC_BIN,$(TEST_CRT_BIN))
	$(call EXEC_BIN,$(TEST_FAILURE_BIN))
	$(PYTEST) -q tests/python/test_metal_phase3.py
	$(PYTHON) -m run_phase3 --build-dir $(BUILD_DIR) --out-dir $(RESULTS_DIR) $(if $(filter 1,$(QUICK)),--quick,) $(PHASE3_ARGS)

phase4-acceptance: export OZAKI_BUILD_DIR := $(abspath $(BUILD_DIR))
phase4-acceptance: build
	$(call EXEC_BIN,$(TEST_P4_M1_BIN))
	$(call EXEC_BIN,$(TEST_P4_FP64_BIN))
	$(call EXEC_BIN,$(TEST_P4_M2_SHADERS_BIN))
	OPENBLAS_DYLIB="$${OPENBLAS_DYLIB:-$(DETECTED_OPENBLAS_DYLIB)}" $(call EXEC_BIN,$(TEST_P4_MTL_BIN))
	OPENBLAS_DYLIB="$${OPENBLAS_DYLIB:-$(DETECTED_OPENBLAS_DYLIB)}" $(call EXEC_BIN,$(TEST_P4_SOLVER_BIN))
	OPENBLAS_DYLIB="$${OPENBLAS_DYLIB:-$(DETECTED_OPENBLAS_DYLIB)}" $(call EXEC_BIN,$(TEST_P4_NEON_BIN))
	$(PYTEST) -q tests/python/test_phase4_oracle.py tests/python/test_metal_phase4_blas.py tests/python/test_metal_phase4_solver.py tests/python/test_phase4_runner.py
	$(PYTHON) -m run_phase4 --build-dir $(BUILD_DIR) --out-dir $(RESULTS_DIR) $(if $(filter 1,$(QUICK)),--quick,) $(PHASE4_ARGS)

bench-phase0-cpu: build-phase0
	OPENBLAS_DYLIB="$${OPENBLAS_DYLIB:-$(DETECTED_OPENBLAS_DYLIB)}" $(PYTHON) -m run_phase0 --mode cpu --merge --out-dir $(RESULTS_DIR) $(if $(filter 1,$(QUICK)),--quick,)

bench-phase0-metal: build-phase0
	$(PYTHON) -m run_phase0 --mode metal --merge --out-dir $(RESULTS_DIR) $(if $(filter 1,$(QUICK)),--quick,)

bench-phase0: build-phase0
	OPENBLAS_DYLIB="$${OPENBLAS_DYLIB:-$(DETECTED_OPENBLAS_DYLIB)}" $(PYTHON) -m run_phase0 --out-dir $(RESULTS_DIR) $(if $(filter 1,$(QUICK)),--quick,)

acceptance: phase4-acceptance

spectrum: phase1-spectrum

bench-micro: bench-phase0

doctor:
	@echo "=== Toolchain Doctor ==="
	@echo "CC:       $$(which $(CC)) ($$($(CC) --version | head -n 1))"
	@echo "SDK:      $$(xcrun --show-sdk-path)"
	@echo "LIBOMP:   $(if $(LIBOMP_DIR),$(LIBOMP_DIR),NOT FOUND (GCD fallback active))"
	@echo "MPFR:     $(if $(MPFR_DIR),$(MPFR_DIR),NOT FOUND)"
	@echo "GMP:      $(if $(GMP_DIR),$(GMP_DIR),NOT FOUND)"
	@echo "PYTHON:   $(if $(wildcard $(PYTHON)),$$($(PYTHON) --version),NOT FOUND)"
	@echo "OPENBLAS (scipy): $(if $(SCIPY_OPENBLAS_DYLIB),$(SCIPY_OPENBLAS_DYLIB),NOT FOUND)"
	@echo "OPENBLAS (brew):  $(if $(BREW_OPENBLAS_DYLIB),$(BREW_OPENBLAS_DYLIB),NOT FOUND)"
	@if [ -n "$${OZAKI_OPENBLAS_DYLIB:-$${OPENBLAS_DYLIB:-}}" ]; then \
		echo "OPENBLAS (env):   $${OZAKI_OPENBLAS_DYLIB:-$$OPENBLAS_DYLIB}"; \
	elif [ -z "$(DETECTED_OPENBLAS_DYLIB)" ]; then \
		echo "OPENBLAS HINT:    Not found. Install LP64 OpenBLAS for fastest multi-core CPU BLAS/LAPACK:"; \
		echo "                  brew install openblas"; \
		echo "                  uv pip install scipy-openblas32"; \
		echo "                  # or set OZAKI_OPENBLAS_DYLIB=/path/to/libopenblas.dylib"; \
	fi

clean:
	rm -rf $(BUILD_DIR)

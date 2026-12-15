CC          := clang
CXX         := clang++
PYTHON      := .venv/bin/python
BUILD_DIR   := build

# Auto-detect Homebrew keg-only / optional libraries without hard failing if absent
LIBOMP_DIR := $(firstword $(wildcard /opt/homebrew/opt/libomp /usr/local/opt/libomp))
MPFR_DIR   := $(firstword $(wildcard /opt/homebrew/opt/mpfr /usr/local/opt/mpfr))
GMP_DIR    := $(firstword $(wildcard /opt/homebrew/opt/gmp /usr/local/opt/gmp))

CFLAGS_FP := -std=c11 -O3 -Wall -Wextra -Werror -I csrc/include -fPIC -ffp-contract=off

# MPFR is available exclusively to the numerical test oracle.
MPFR_CFLAGS :=
MPFR_LDFLAGS :=

ifneq ($(MPFR_DIR),)
ifneq ($(GMP_DIR),)
MPFR_CFLAGS += -DOZAKI_HAVE_MPFR -I$(MPFR_DIR)/include -I$(GMP_DIR)/include
MPFR_LDFLAGS += -L$(MPFR_DIR)/lib -lmpfr -L$(GMP_DIR)/lib -lgmp \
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
SME_ASM     := $(call manifest_sources,sme_asm)
INTERPOSE_SOURCES := $(call manifest_sources,interpose_sources)

OBJS_STRICT := $(patsubst csrc/%.c,$(BUILD_DIR)/obj/%.o,$(CSRC_STRICT))
SME_ASM_OBJ := $(patsubst csrc/%.S,$(BUILD_DIR)/obj/%.o,$(SME_ASM))
SME_TEST_ASM_OBJ := $(BUILD_DIR)/obj/sme/sme_abi_probes.o
ZSOLVER_TEST_OBJ := $(BUILD_DIR)/obj/sme/sme_zsolver_probes.o
LIB_OBJS    := $(OBJS_STRICT) $(SME_ASM_OBJ)

DYLIB := $(BUILD_DIR)/libmetal_ozaki_core.dylib
ARLIB := $(BUILD_DIR)/libmetal_ozaki_core.a
MTL_DYLIB := $(BUILD_DIR)/libmetal_ozaki.dylib
MTL_ARLIB := $(BUILD_DIR)/libmetal_ozaki.a
MTL_TEST_ARLIB := $(BUILD_DIR)/libmetal_ozaki_test.a
INTERPOSE_ACCEL_DYLIB := $(BUILD_DIR)/libmetal_ozaki_interpose_accelerate.dylib
INTERPOSE_OPENBLAS_DYLIB := $(BUILD_DIR)/libmetal_ozaki_interpose_openblas.dylib
PRODUCTION_LIBS := $(DYLIB) $(MTL_DYLIB) $(INTERPOSE_ACCEL_DYLIB) $(INTERPOSE_OPENBLAS_DYLIB)

# Each suite has one entry point in tests/c. The link groups also specify
# the sanitizer inventory. No test hooks enter the production libraries.
CPU_TESTS   := core cpu_blas interpose epilogue zgemm_core sme_dgemm sme_solver
PROBE_TESTS := crt soft_fp64
METAL_TESTS := quantized failure shaders
HOOK_TESTS  := metal_compile gemm zgemm solver zsolver mxp zmxp fastmm
suite_bins = $(addprefix $(BUILD_DIR)/test_,$(1))
NATIVE_TEST_BINS := $(call suite_bins,$(CPU_TESTS) $(PROBE_TESTS) $(METAL_TESTS) $(HOOK_TESTS))

# Only tests and explicit benchmarks need to probe the Python environment.
SCIPY_OPENBLAS_DYLIB    = $(shell $(PYTHON) -c "import scipy_openblas32, glob; libs = [p for p in sorted(glob.glob(scipy_openblas32.get_lib_dir() + '/*.dylib')) if 'openblas64' not in p.lower()]; print(libs[0] if libs else '')" 2>/dev/null)
BREW_OPENBLAS_DYLIB     := $(firstword $(wildcard /opt/homebrew/opt/openblas/lib/libopenblas.dylib /usr/local/opt/openblas/lib/libopenblas.dylib))
DETECTED_OPENBLAS_DYLIB = $(firstword $(SCIPY_OPENBLAS_DYLIB) $(BREW_OPENBLAS_DYLIB))

VERIFY_JOBS ?= 4

.PHONY: all build check verify bench clean test
.DEFAULT_GOAL := build

all: build
build: $(PRODUCTION_LIBS)

$(BUILD_DIR)/obj $(BUILD_DIR)/obj/sme $(BUILD_DIR)/obj/oracle:
	@mkdir -p $@

$(BUILD_DIR)/obj/%.o: csrc/%.c csrc/include/ozaki.h | $(BUILD_DIR)/obj
	$(CC) $(CFLAGS_FP) $(OMP_CFLAGS) -MMD -MP -c $< -o $@

$(filter $(BUILD_DIR)/obj/sme/%.o,$(OBJS_STRICT)): | $(BUILD_DIR)/obj/sme
$(ZSOLVER_TEST_OBJ): tests/c/sme_zsolver_probes.c | $(BUILD_DIR)/obj/sme
	$(CC) $(CFLAGS_FP) $(OMP_CFLAGS) -MMD -MP -c $< -o $@

$(BUILD_DIR)/obj/sme/%.o: csrc/sme/%.S csrc/sme/ozaki_sme_frame.h | $(BUILD_DIR)/obj/sme
	$(CC) -c $< -o $@

$(SME_TEST_ASM_OBJ): tests/c/sme_abi_probes.S csrc/sme/ozaki_sme_frame.h | $(BUILD_DIR)/obj/sme
	$(CC) -c $< -o $@

$(LIB_OBJS): $(BUILD_MANIFEST)

$(DYLIB): $(LIB_OBJS) $(BUILD_MANIFEST)
	$(CC) -shared -o $@ $(LIB_OBJS) -ldl -lm $(OMP_LDFLAGS) -Wl,-install_name,@rpath/libmetal_ozaki_core.dylib

# Recreate static archives so removing a source from the manifest also removes its member.
MAKE_ARCHIVE = rm -f $@.tmp && ar rcs $@.tmp $(filter %.o,$^) && mv -f $@.tmp $@

$(ARLIB): $(LIB_OBJS) $(BUILD_MANIFEST)
	$(MAKE_ARCHIVE)

# The C suites use the static oracle. ctypes tests load the same objects
# through a test-only shim, sharing the production library's global state.
ORACLE_OBJS := $(patsubst tests/c/oracle/%.c,$(BUILD_DIR)/obj/oracle/%.o,$(wildcard tests/c/oracle/*.c))
ORACLE_ARCHIVE := $(BUILD_DIR)/libmetal_ozaki_oracle.a
ORACLE_DYLIB := $(BUILD_DIR)/libmetal_ozaki_oracle.dylib
TEST_CORE_LIBS := $(ORACLE_ARCHIVE) $(ARLIB)
C_DEPS := $(OBJS_STRICT:.o=.d) $(ORACLE_OBJS:.o=.d) $(ZSOLVER_TEST_OBJ:.o=.d)
-include $(C_DEPS)

$(BUILD_DIR)/obj/oracle/%.o: tests/c/oracle/%.c | $(BUILD_DIR)/obj/oracle
	$(CC) $(CFLAGS_FP) $(MPFR_CFLAGS) $(OMP_CFLAGS) -I csrc -MMD -MP -c $< -o $@

$(ORACLE_ARCHIVE): $(ORACLE_OBJS) $(BUILD_MANIFEST)
	$(MAKE_ARCHIVE)

$(ORACLE_DYLIB): $(ORACLE_OBJS) $(DYLIB)
	$(CC) -shared -o $@ $(ORACLE_OBJS) -Wl,-reexport_library,$(DYLIB) -Wl,-rpath,@loader_path \
		-lm $(MPFR_LDFLAGS) $(OMP_LDFLAGS) -Wl,-install_name,@rpath/libmetal_ozaki_oracle.dylib

METAL_OBJ_NAMES := $(patsubst csrc/metal/%.mm,%.o,$(call manifest_sources,metal_objs))
METAL_OBJS := $(addprefix $(BUILD_DIR)/obj/,$(METAL_OBJ_NAMES))
HOOK_FLAGS := -DOZAKI_ENABLE_TEST_HOOKS -I tests/c
# Test hooks change context layout. All users of that layout must be rebuilt together.
METAL_TEST_OBJS := $(addprefix $(BUILD_DIR)/obj/test/,$(filter-out ozaki_metal_scaling.o,$(METAL_OBJ_NAMES))) \
                   $(BUILD_DIR)/obj/ozaki_metal_scaling.o \
                   $(patsubst tests/c/%.mm,$(BUILD_DIR)/obj/test/%.o,$(call manifest_sources,metal_test_hooks))
METAL_CXXFLAGS := -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror -fPIC -fobjc-arc -I csrc/include \
                  -DOZAKI_DEFAULT_SHADER_DIR=\"csrc/metal/shaders\"
METAL_DEPS := $(sort $(patsubst %.o,%.d,$(METAL_OBJS) $(METAL_TEST_OBJS)))
ifneq ($(MAKECMDGOALS),clean)
-include $(METAL_DEPS)
endif

$(BUILD_DIR)/obj/test: | $(BUILD_DIR)/obj
	mkdir -p $@

$(BUILD_DIR)/obj/%.o: csrc/metal/%.mm $(BUILD_MANIFEST) | $(BUILD_DIR)/obj
	$(CXX) $(METAL_CXXFLAGS) -MMD -MP -c $< -o $@

$(BUILD_DIR)/obj/test/%.o: csrc/metal/%.mm $(BUILD_MANIFEST) | $(BUILD_DIR)/obj/test
	$(CXX) $(METAL_CXXFLAGS) -MMD -MP $(HOOK_FLAGS) -c $< -o $@

$(BUILD_DIR)/obj/test/ozaki_hooks_%.o: tests/c/ozaki_hooks_%.mm $(BUILD_MANIFEST) | $(BUILD_DIR)/obj/test
	$(CXX) $(METAL_CXXFLAGS) -MMD -MP $(HOOK_FLAGS) -I csrc/metal -c $< -o $@

$(MTL_DYLIB): $(METAL_OBJS) $(DYLIB) $(BUILD_MANIFEST)
	$(CXX) -shared -o $@ $(METAL_OBJS) -Wl,-reexport_library,$(DYLIB) -Wl,-rpath,@loader_path -framework Metal -framework Foundation -ldl -lm -Wl,-install_name,@rpath/libmetal_ozaki.dylib

$(MTL_ARLIB): $(METAL_OBJS) $(BUILD_MANIFEST)
	$(MAKE_ARCHIVE)

$(MTL_TEST_ARLIB): $(METAL_TEST_OBJS) $(BUILD_MANIFEST)
	$(MAKE_ARCHIVE)

# Compile suites independently so a header change rebuilds its users.
SUITE_DIR := $(BUILD_DIR)/obj/suites
SUITE_OBJS := $(patsubst $(BUILD_DIR)/%,$(SUITE_DIR)/%.o,$(NATIVE_TEST_BINS))
SUITE_DEPS := $(SUITE_OBJS:.o=.d)
SUITE_FLAGS := -I csrc/metal $(MPFR_CFLAGS) $(OMP_CFLAGS) -MMD -MP
$(addprefix $(SUITE_DIR)/test_,$(addsuffix .o,$(HOOK_TESTS))): SUITE_FLAGS += $(HOOK_FLAGS)

-include $(SUITE_DEPS)

$(SUITE_DIR):
	@mkdir -p $@

$(SUITE_DIR)/%.o: tests/c/%.c | $(SUITE_DIR)
	$(CC) $(CFLAGS_FP) $(SUITE_FLAGS) -c $< -o $@

$(SUITE_DIR)/%.o: tests/c/%.cpp | $(SUITE_DIR)
	$(CXX) $(filter-out -fobjc-arc,$(METAL_CXXFLAGS)) $(SUITE_FLAGS) -c $< -o $@

$(SUITE_DIR)/%.o: tests/c/%.mm | $(SUITE_DIR)
	$(CXX) $(METAL_CXXFLAGS) $(SUITE_FLAGS) -c $< -o $@

# Shader probes need the compiler, without the full Metal archive.
$(BUILD_DIR)/test_sme_dgemm: $(SME_TEST_ASM_OBJ)
$(BUILD_DIR)/test_zsolver: $(ZSOLVER_TEST_OBJ)
$(call suite_bins,$(PROBE_TESTS)): $(BUILD_DIR)/obj/ozaki_metal_compile.o
$(call suite_bins,$(METAL_TESTS)): $(MTL_ARLIB)
$(call suite_bins,$(HOOK_TESTS)): $(MTL_TEST_ARLIB)
$(call suite_bins,$(PROBE_TESTS) $(METAL_TESTS) $(HOOK_TESTS)): FRAMEWORKS := -framework Metal -framework Foundation

$(NATIVE_TEST_BINS): $(BUILD_DIR)/%: $(SUITE_DIR)/%.o $(TEST_CORE_LIBS)
	$(CXX) $(filter %.o,$^) $(filter-out $(TEST_CORE_LIBS),$(filter %.a,$^)) $(TEST_CORE_LIBS) -o $@ $(FRAMEWORKS) -ldl -lm $(MPFR_LDFLAGS) $(OMP_LDFLAGS)

INTERPOSE_HEADERS := csrc/interpose/ozaki_interpose_common.h csrc/ozaki_matrix_span.h \
	csrc/ozaki_blas_layout.h csrc/ozaki_openblas.h csrc/include/ozaki.h csrc/include/ozaki_metal.h \
	csrc/include/ozaki_cpu_blas.h csrc/include/ozaki_zgemm.h
$(INTERPOSE_ACCEL_DYLIB): $(filter %_accelerate.c,$(INTERPOSE_SOURCES)) $(INTERPOSE_HEADERS) $(BUILD_MANIFEST) | $(BUILD_DIR)/obj
	$(CC) $(CFLAGS_FP) -shared $< -o $@ -framework Accelerate -ldl -lm -Wl,-install_name,@rpath/libmetal_ozaki_interpose_accelerate.dylib -Wl,-rpath,@loader_path

$(INTERPOSE_OPENBLAS_DYLIB): $(filter %_openblas.c,$(INTERPOSE_SOURCES)) $(INTERPOSE_HEADERS) $(BUILD_MANIFEST) | $(BUILD_DIR)/obj
	$(CC) $(CFLAGS_FP) -shared $< -o $@ -ldl -lm -Wl,-install_name,@rpath/libmetal_ozaki_interpose_openblas.dylib -Wl,-rpath,@loader_path

# Link all suites in parallel, then run them sequentially on the shared device.
test: $(PRODUCTION_LIBS) $(ORACLE_DYLIB) $(NATIVE_TEST_BINS)
	@set -e; export OZAKI_BUILD_DIR="$(abspath $(BUILD_DIR))"; \
		export OPENBLAS_DYLIB="$${OPENBLAS_DYLIB:-$(DETECTED_OPENBLAS_DYLIB)}"; \
		for suite in $(NATIVE_TEST_BINS); do "$$suite"; done
	OZAKI_BUILD_DIR="$(abspath $(BUILD_DIR))" $(PYTHON) -m pytest -v

check: $(BUILD_DIR)/test_core $(BUILD_DIR)/test_crt $(ORACLE_DYLIB)
	$(BUILD_DIR)/test_core
	@status=0; $(BUILD_DIR)/test_crt || status=$$?; \
		case "$$status" in \
			0) ;; \
			77) echo "Metal CRT check skipped (no Metal device)" ;; \
			*) exit "$$status" ;; \
		esac
	OZAKI_BUILD_DIR="$(abspath $(BUILD_DIR))" $(PYTHON) -O -m pytest -q -rs \
		tests/python/test_cross_verify.py::test_moduli_table_matches_python \
		tests/python/test_cross_verify.py::test_c11_nonfinite_and_api_validation \
		tests/python/test_cross_verify.py::test_api_bool_and_complex_validation

verify: test
	OZAKI_BUILD_DIR="$(abspath $(BUILD_DIR))" $(PYTHON) -O -m pytest -v
	$(PYTHON) tools/verify_build.py linkage $(PRODUCTION_LIBS) $(ORACLE_DYLIB) $(NATIVE_TEST_BINS)
	$(PYTHON) tools/verify_build.py sources --build-dir "$(abspath $(BUILD_DIR))"
	$(PYTHON) tools/verify_build.py native --make "$(MAKE_COMMAND)" --jobs "$(VERIFY_JOBS)" \
		--cc "$(CC)" --cxx "$(CXX)" --python "$(PYTHON)" --openblas "$(DETECTED_OPENBLAS_DYLIB)" \
		--suites $(notdir $(NATIVE_TEST_BINS))

bench: build
	PYTHONPATH=wrappers/python:tools/bench OZAKI_BUILD_DIR="$(abspath $(BUILD_DIR))" $(PYTHON) -m bench_v2 $(BENCH_ARGS)

clean:
	python3 tools/verify_build.py clean "$(BUILD_DIR)" $(patsubst $(BUILD_DIR)/%,%,$(CLEAN_OUTPUTS))

CLEAN_OUTPUTS := $(ORACLE_DYLIB) $(ORACLE_ARCHIVE) $(ORACLE_ARCHIVE).tmp $(ORACLE_OBJS) $(C_DEPS) $(SUITE_OBJS) $(SUITE_DEPS) \
	$(PRODUCTION_LIBS) $(ARLIB) $(MTL_ARLIB) $(MTL_TEST_ARLIB) \
	$(ARLIB).tmp $(MTL_ARLIB).tmp $(MTL_TEST_ARLIB).tmp $(NATIVE_TEST_BINS) \
	$(LIB_OBJS) $(METAL_OBJS) $(METAL_TEST_OBJS) $(METAL_DEPS) $(SME_TEST_ASM_OBJ) $(ZSOLVER_TEST_OBJ)

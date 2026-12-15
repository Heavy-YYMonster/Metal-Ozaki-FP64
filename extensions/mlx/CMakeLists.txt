cmake_minimum_required(VERSION 3.24)
if(POLICY CMP0177)
  cmake_policy(SET CMP0177 NEW)
endif()
project(ozaki_mlx_ext LANGUAGES CXX OBJCXX)

if(NOT APPLE)
  message(FATAL_ERROR "Metal-Ozaki-FP64 MLX extension requires macOS / Apple Silicon.")
endif()

# Match upstream release libmlx.dylib ABI (`NDEBUG` affects MLX header struct layouts).
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_EXTENSIONS OFF)

# ---- Python ----
find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)

# ---- nanobind ----
if(NOT DEFINED nanobind_DIR)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE _OZAKI_NANOBIND_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _OZAKI_NANOBIND_RC
    ERROR_QUIET
  )
  if(_OZAKI_NANOBIND_RC EQUAL 0 AND EXISTS "${_OZAKI_NANOBIND_CMAKE_DIR}")
    list(PREPEND CMAKE_PREFIX_PATH "${_OZAKI_NANOBIND_CMAKE_DIR}")
  endif()
endif()
find_package(nanobind CONFIG REQUIRED)

# ---- MLX discovery: require the versioned SDK shipped by supported MLX ----
if(NOT MLX_DIR)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m mlx --cmake-dir
    OUTPUT_VARIABLE _OZAKI_MLX_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _OZAKI_MLX_CMAKE_RC
    ERROR_QUIET
  )
  if(_OZAKI_MLX_CMAKE_RC EQUAL 0 AND EXISTS "${_OZAKI_MLX_CMAKE_DIR}")
    list(PREPEND CMAKE_PREFIX_PATH "${_OZAKI_MLX_CMAKE_DIR}")
  else()
    execute_process(
      COMMAND "${Python_EXECUTABLE}" -c "import mlx; print(mlx.__path__[0])"
      OUTPUT_VARIABLE _OZAKI_MLX_PKG_DIR
      OUTPUT_STRIP_TRAILING_WHITESPACE
      RESULT_VARIABLE _OZAKI_MLX_PKG_RC
      ERROR_QUIET
    )
    if(_OZAKI_MLX_PKG_RC EQUAL 0 AND EXISTS "${_OZAKI_MLX_PKG_DIR}/share/cmake/MLX")
      list(PREPEND CMAKE_PREFIX_PATH "${_OZAKI_MLX_PKG_DIR}/share/cmake/MLX")
    endif()
  endif()
endif()

# Primitive::name() and array::offset() require the supported native SDK.
# Keep the floor in sync with the Python mlx extra in pyproject.toml.
if(MLX_DIR)
  find_package(MLX 0.32.5 CONFIG REQUIRED PATHS "${MLX_DIR}" NO_DEFAULT_PATH)
else()
  find_package(MLX 0.32.5 CONFIG REQUIRED)
endif()

if(TARGET MLX::mlx)
  set(_OZAKI_MLX_TARGET MLX::mlx)
elseif(TARGET mlx)
  set(_OZAKI_MLX_TARGET mlx)
else()
  message(
    FATAL_ERROR
    "The MLX SDK at ${MLX_DIR} does not export an MLX library target. "
    "Install with `pip install \"metal-ozaki-fp64[mlx]\"` or pass -DMLX_DIR=/path/to/mlx/cmake."
  )
endif()

# ---- Metal-Ozaki-FP64 native library & headers ----
get_filename_component(_OZAKI_REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(OZAKI_INCLUDE_DIR "${_OZAKI_REPO_ROOT}/csrc/include" CACHE PATH "Path to Metal-Ozaki-FP64 C headers")
if(NOT EXISTS "${OZAKI_INCLUDE_DIR}/ozaki_metal.h")
  message(FATAL_ERROR "Missing ozaki_metal.h in OZAKI_INCLUDE_DIR=${OZAKI_INCLUDE_DIR}")
endif()

set(_OZAKI_LIB_HINTS "")
if(DEFINED OZAKI_BUILD_DIR AND NOT "${OZAKI_BUILD_DIR}" STREQUAL "")
  list(APPEND _OZAKI_LIB_HINTS "${OZAKI_BUILD_DIR}")
elseif(DEFINED ENV{OZAKI_BUILD_DIR} AND NOT "$ENV{OZAKI_BUILD_DIR}" STREQUAL "")
  list(APPEND _OZAKI_LIB_HINTS "$ENV{OZAKI_BUILD_DIR}")
endif()
list(
  APPEND
  _OZAKI_LIB_HINTS
  "${_OZAKI_REPO_ROOT}/build"
  "${_OZAKI_REPO_ROOT}/wrappers/python/metal_ozaki/_native"
)

find_library(
  OZAKI_METAL_LIBRARY
  NAMES metal_ozaki
  HINTS ${_OZAKI_LIB_HINTS}
  NO_DEFAULT_PATH
)
if(NOT OZAKI_METAL_LIBRARY)
  message(
    FATAL_ERROR
    "Could not locate libmetal_ozaki.dylib in ${_OZAKI_LIB_HINTS}. "
    "Run `make build` or set OZAKI_BUILD_DIR=/path/to/build first."
  )
endif()
get_filename_component(_OZAKI_METAL_LIB_DIR "${OZAKI_METAL_LIBRARY}" DIRECTORY)

find_library(
  OZAKI_CORE_LIBRARY
  NAMES metal_ozaki_core
  HINTS "${_OZAKI_METAL_LIB_DIR}" ${_OZAKI_LIB_HINTS}
  NO_DEFAULT_PATH
)
if(NOT OZAKI_CORE_LIBRARY)
  message(
    FATAL_ERROR
    "Could not locate libmetal_ozaki_core.dylib alongside ${OZAKI_METAL_LIBRARY}. "
    "Run `make build` first."
  )
endif()

# ---- Native nanobind extension module (_ozaki_mlx) ----
# NB_DOMAIN mlx shares type bindings (mlx::core::array, Stream, Device) with mlx.core.
nanobind_add_module(
  _ozaki_mlx
  NB_DOMAIN mlx
  ozaki_mlx_bindings.cpp
  ozaki_mlx_primitive.mm
)

target_include_directories(_ozaki_mlx PRIVATE "${CMAKE_CURRENT_LIST_DIR}" "${OZAKI_INCLUDE_DIR}")
# Keep SDK headers separate from project code when consuming MLX without its link flags.
target_include_directories(_ozaki_mlx SYSTEM PRIVATE
  "$<TARGET_PROPERTY:${_OZAKI_MLX_TARGET},INTERFACE_INCLUDE_DIRECTORIES>"
)

target_compile_options(
  _ozaki_mlx
  PRIVATE
    -std=c++20
    -O3
    -DNDEBUG
    -ffp-contract=off
    -Wall
    -Wextra
    $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>
)

# Zero static Accelerate linkage: link directly to libmlx.dylib file rather than
# MLX's CMake target INTERFACE_LINK_LIBRARIES (which transitively injects Apple's
# Accelerate framework), plus libmetal_ozaki, libmetal_ozaki_core, Metal, Foundation.
target_link_libraries(
  _ozaki_mlx
  PRIVATE
    "$<TARGET_FILE:${_OZAKI_MLX_TARGET}>"
    "${OZAKI_METAL_LIBRARY}"
    "${OZAKI_CORE_LIBRARY}"
    "-framework Metal"
    "-framework Foundation"
)

# Strictly relocatable @loader_path RPATHs (zero build-host absolute paths).
set(_OZAKI_RPATHS
  "@loader_path"
  "@loader_path/_native"
  "@loader_path/../mlx/lib"
  "@loader_path/../../../build"
)

set_target_properties(
  _ozaki_mlx
  PROPERTIES
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "${_OZAKI_RPATHS}"
    INSTALL_RPATH_USE_LINK_PATH FALSE
    MACOSX_RPATH ON
)

set(
  OZAKI_MLX_INSTALL_DIR
  "${_OZAKI_REPO_ROOT}/wrappers/python/metal_ozaki"
  CACHE PATH
  "Destination directory for installing the compiled _ozaki_mlx extension"
)
install(TARGETS _ozaki_mlx LIBRARY DESTINATION "${OZAKI_MLX_INSTALL_DIR}")

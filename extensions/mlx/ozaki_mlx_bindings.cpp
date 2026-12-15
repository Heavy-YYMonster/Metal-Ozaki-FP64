#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>

#include <optional>

#include "ozaki_mlx_primitive.h"

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(_ozaki_mlx, m) {
  m.doc() =
      "Native MLX C++/Metal Ozaki-II FP64 matmul Primitive extension "
      "(addressing ml-explore/mlx#1905).";

  m.def(
      "fp64_matmul",
      [](const mlx::core::array& a,
         const mlx::core::array& b,
         int s,
         int scale_mode,
         bool transpose_a,
         bool transpose_b,
         std::optional<mlx::core::StreamOrDevice> stream,
         int backend) {
        return ozaki::mlx_ext::fp64_matmul(
            a,
            b,
            s,
            scale_mode,
            transpose_a,
            transpose_b,
            stream.value_or(mlx::core::StreamOrDevice{}),
            backend);
      },
      "a"_a,
      "b"_a,
      "s"_a = 16,
      "scale_mode"_a = 0,
      "transpose_a"_a = false,
      "transpose_b"_a = false,
      "stream"_a = nb::none(),
      "backend"_a = 0,
      R"pbdoc(
Compute IEEE-754 FP64 matrix multiplication via Ozaki-II on Metal or CPU.

Supports both `mx.float64` arrays (2D `(M, K) @ (K, N)` or 3D `(B, M, K) @ (B, K, N)`)
and zero-copy `mx.uint32` paired `[..., 2]` raw IEEE-754 bit-view arrays.
      )pbdoc");

  m.def(
      "backend_info",
      []() {
        const ozaki::mlx_ext::BackendInfo info = ozaki::mlx_ext::get_backend_info();
        nb::dict d;
        d["native_extension"] = true;
        d["metal_available"] = info.metal_available;
        d["device_name"] = info.device_name;
        d["active_tile"] = nb::make_tuple(info.tile_m, info.tile_n, info.tile_simdgroups);
        d["max_safe_k_block"] = info.max_safe_k_block;
        d["int8_lowbit_exact_gt24"] = info.int8_lowbit_exact_gt24;
        d["openblas_available"] = info.openblas_available;
        d["accelerate_available"] = info.accelerate_available;
        d["auto_cpu_backend"] = info.auto_cpu_backend;
        d["auto_cpu_backend_name"] = info.auto_cpu_backend_name;
        d["supports_float64"] = true;
        d["supports_uint32_pair"] = true;
        return d;
      },
      "Return runtime Metal/CPU backend capabilities for the native _ozaki_mlx extension.");
}

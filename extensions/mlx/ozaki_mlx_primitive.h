#ifndef OZAKI_MLX_PRIMITIVE_H
#define OZAKI_MLX_PRIMITIVE_H

#include <string>
#include <vector>

#include "mlx/array.h"
#include "mlx/primitives.h"
#include "mlx/stream.h"
#include "mlx/utils.h"

namespace ozaki::mlx_ext {

/*
 * Native MLX custom Primitive for IEEE-754 binary64 matrix multiplication via
 * Metal-Ozaki-FP64 (addressing ml-explore/mlx#1905).
 *
 * Supported input representations (both inputs must share the same mode):
 *   1. Native `mlx::core::float64`:
 *        2D: (M, K) @ (K, N) -> (M, N)
 *        3D: (B, M, K) @ (B, K, N) -> (B, M, N)
 *   2. Zero-copy raw IEEE-754 bit-view `mlx::core::uint32` paired `[..., 2]`
 *      (little-endian `(lo, hi)` 32-bit halves per double, usable even when an
 *      upstream MLX GPU stream restricts `float64` ops to CPU):
 *        2D: (M, K, 2) @ (K, N, 2) -> (M, N, 2)
 *        3D: (B, M, K, 2) @ (B, K, N, 2) -> (B, M, N, 2)
 *
 * MLX schedules the primitive on a CPU encoder for both routes. A Metal
 * request uses the caller's shared buffers after upstream fences complete.
 * Create nodes through fp64_matmul so the CPU and GPU queues are ordered.
 */
class OzakiFP64Matmul : public mlx::core::Primitive {
 public:
  OzakiFP64Matmul(
      mlx::core::Stream stream,
      int s,
      int scale_mode,
      bool transpose_a,
      bool transpose_b,
      int backend);

  void eval_cpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override;

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override;

  std::vector<mlx::core::array> vjp(
      const std::vector<mlx::core::array>& primals,
      const std::vector<mlx::core::array>& cotangents,
      const std::vector<int>& argnums,
      const std::vector<mlx::core::array>& outputs) override;

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override;

  bool is_equivalent(const mlx::core::Primitive& other) const override;

  const char* name() const override { return "OzakiFP64Matmul"; }

 private:
  int s_;
  int scale_mode_;
  bool transpose_a_;
  bool transpose_b_;
  int backend_;
};

mlx::core::array fp64_matmul(
    const mlx::core::array& a,
    const mlx::core::array& b,
    int s = 16,
    int scale_mode = 0,
    bool transpose_a = false,
    bool transpose_b = false,
    mlx::core::StreamOrDevice stream = {},
    int backend = 0);

struct BackendInfo {
  bool metal_available;
  std::string device_name;
  int tile_m;
  int tile_n;
  int tile_simdgroups;
  int max_safe_k_block;
  bool int8_lowbit_exact_gt24;
  bool openblas_available;
  bool accelerate_available;
  int auto_cpu_backend;
  std::string auto_cpu_backend_name;
};

BackendInfo get_backend_info();

}  // namespace ozaki::mlx_ext

#endif  // OZAKI_MLX_PRIMITIVE_H

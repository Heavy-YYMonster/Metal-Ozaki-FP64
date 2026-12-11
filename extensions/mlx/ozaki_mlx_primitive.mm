#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ozaki_mlx_primitive.h"

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <ostream>
#include <stdexcept>
#include <string>
#include <strings.h>
#include <type_traits>
#include <utility>
#include <vector>

#include "mlx/allocator.h"
#include "mlx/backend/metal/device.h"
#if __has_include("mlx/backend/cpu/encoder.h")
#include "mlx/backend/cpu/encoder.h"
#define OZAKI_MLX_HAS_CPU_ENCODER 1
#else
#define OZAKI_MLX_HAS_CPU_ENCODER 0
#endif

#include "ozaki_cpu_blas.h"
#include "ozaki_metal.h"

// Global-scope SFINAE probes for MLX >= 0.25 free functions:
//   - `mlx::core::metal::get_command_encoder(Stream)`
//   - `mlx::core::default_stream(Device)`
// Both namespaces live directly under `::` so neither shadows the other in
// unqualified lookup; exact match beats variadic fallback.
namespace ozaki_mlx_sync_fallback_ns {
struct no_free_encoder_tag {};
struct no_stream_api_tag {};
inline no_free_encoder_tag get_command_encoder(...) noexcept { return {}; }
inline no_stream_api_tag default_stream(...) noexcept { return {}; }
}  // namespace ozaki_mlx_sync_fallback_ns

namespace ozaki_mlx_sync_probe_ns {
template <typename StreamT>
decltype(auto) try_get_free_encoder(StreamT s) {
  using namespace ::ozaki_mlx_sync_fallback_ns;
  using namespace ::mlx::core::metal;
  return get_command_encoder(s);
}

template <typename DeviceT>
decltype(auto) try_default_stream(DeviceT d) {
  using namespace ::ozaki_mlx_sync_fallback_ns;
  using namespace ::mlx::core;
  return default_stream(d);
}
}  // namespace ozaki_mlx_sync_probe_ns

namespace ozaki::mlx_ext {

namespace {

namespace mx = mlx::core;

constexpr int kInt32Max = std::numeric_limits<int>::max();

struct MatmulSpec {
  bool is_u32_pair = false;
  bool is_batched = false;
  int batch = 0;
  int m = 0;
  int n = 0;
  int k = 0;
  int a_rows = 0;
  int a_cols = 0;
  int b_rows = 0;
  int b_cols = 0;
  mx::Shape out_shape = {};
  mx::Dtype out_dtype = mx::float64;
};

const char* cpu_backend_name(int backend) noexcept {
  switch (backend) {
    case OZAKI_BACKEND_OPENBLAS:
      return "openblas";
    case OZAKI_BACKEND_ACCELERATE:
      return "accelerate";
    case OZAKI_BACKEND_CPU_NEON:
      return "cpu_neon";
    case OZAKI_BACKEND_CPU_SME_NEON:
      return "sme_neon";
    case OZAKI_BACKEND_METAL:
      return "metal";
    default:
      return "auto";
  }
}

int resolve_mlx_cpu_backend() noexcept {
  const char* env_fb = std::getenv("OZAKI_AUTO_FALLBACK_CPU");
  if (env_fb && env_fb[0] != '\0') {
    if (strcasecmp(env_fb, "sme_neon") == 0 && ozaki_cpu_sme_neon_available()) {
      return OZAKI_BACKEND_CPU_SME_NEON;
    }
    if (strcasecmp(env_fb, "openblas") == 0 && ozaki_cpu_openblas_available()) {
      return OZAKI_BACKEND_OPENBLAS;
    }
    if (strcasecmp(env_fb, "accelerate") == 0 && ozaki_cpu_accelerate_available()) {
      return OZAKI_BACKEND_ACCELERATE;
    }
    if (strcasecmp(env_fb, "cpu_neon") == 0) {
      return OZAKI_BACKEND_CPU_NEON;
    }
  }
  return ozaki_cpu_resolve_auto_backend(0);
}

void validate_params(int s, int scale_mode) {
  if (s < 1 || s > OZAKI_MAX_MODULI) {
    throw std::invalid_argument(
        "OzakiFP64Matmul: s must be in [1, 24], got " + std::to_string(s));
  }
  if (scale_mode != OZAKI_SCALE_FAST && scale_mode != OZAKI_SCALE_ACCU) {
    throw std::invalid_argument(
        "OzakiFP64Matmul: scale_mode must be 0 (FAST) or 1 (ACCU), got " +
        std::to_string(scale_mode));
  }
}

MatmulSpec infer_matmul_spec(
    const mx::array& a,
    const mx::array& b,
    bool transpose_a,
    bool transpose_b) {
  const bool a_f64 = (a.dtype() == mx::float64);
  const bool b_f64 = (b.dtype() == mx::float64);
  const bool a_u32 = (a.dtype() == mx::uint32);
  const bool b_u32 = (b.dtype() == mx::uint32);

  if (!((a_f64 && b_f64) || (a_u32 && b_u32))) {
    throw std::invalid_argument(
        "OzakiFP64Matmul: inputs must both be float64 or both be uint32[..., 2] FP64 bit-views.");
  }

  const bool is_u32_pair = a_u32;
  const size_t expected_min_ndim = is_u32_pair ? 3u : 2u;
  const size_t expected_max_ndim = is_u32_pair ? 4u : 3u;

  if (a.ndim() != b.ndim() ||
      a.ndim() < expected_min_ndim ||
      a.ndim() > expected_max_ndim) {
    throw std::invalid_argument(
        is_u32_pair
            ? "OzakiFP64Matmul: uint32 bit-view inputs must both be 3D (M,K,2) or 4D (B,M,K,2)."
            : "OzakiFP64Matmul: float64 inputs must both be 2D (M,K) or 3D (B,M,K).");
  }

  if (is_u32_pair) {
    if (a.shape().back() != 2 || b.shape().back() != 2) {
      throw std::invalid_argument(
          "OzakiFP64Matmul: uint32 FP64 bit-view inputs must have trailing dimension == 2.");
    }
  }

  const bool is_batched = (a.ndim() == expected_max_ndim);
  const int dim_off = is_batched ? 1 : 0;

  const int64_t batch_a = is_batched ? static_cast<int64_t>(a.shape()[0]) : 1;
  const int64_t batch_b = is_batched ? static_cast<int64_t>(b.shape()[0]) : 1;
  if (batch_a != batch_b) {
    throw std::invalid_argument(
        "OzakiFP64Matmul: mismatched batch dimensions (" +
        std::to_string(batch_a) + " vs " + std::to_string(batch_b) + ").");
  }

  const int64_t a_rows = static_cast<int64_t>(a.shape()[dim_off]);
  const int64_t a_cols = static_cast<int64_t>(a.shape()[dim_off + 1]);
  const int64_t b_rows = static_cast<int64_t>(b.shape()[dim_off]);
  const int64_t b_cols = static_cast<int64_t>(b.shape()[dim_off + 1]);

  const int64_t m = transpose_a ? a_cols : a_rows;
  const int64_t k_a = transpose_a ? a_rows : a_cols;
  const int64_t k_b = transpose_b ? b_cols : b_rows;
  const int64_t n = transpose_b ? b_rows : b_cols;

  if (k_a != k_b) {
    throw std::invalid_argument(
        "OzakiFP64Matmul: incompatible contraction dimensions K (" +
        std::to_string(k_a) + " vs " + std::to_string(k_b) + ").");
  }

  if (batch_a < 0 || m < 0 || n < 0 || k_a < 0 ||
      batch_a > kInt32Max || m > kInt32Max || n > kInt32Max || k_a > kInt32Max) {
    throw std::invalid_argument(
        "OzakiFP64Matmul: matrix dimensions must fit in non-negative int32.");
  }

  mx::Shape out_shape;
  if (is_batched) {
    out_shape.push_back(static_cast<mx::Shape::value_type>(batch_a));
  }
  out_shape.push_back(static_cast<mx::Shape::value_type>(m));
  out_shape.push_back(static_cast<mx::Shape::value_type>(n));
  if (is_u32_pair) {
    out_shape.push_back(static_cast<mx::Shape::value_type>(2));
  }

  return MatmulSpec{
      is_u32_pair,
      is_batched,
      static_cast<int>(batch_a),
      static_cast<int>(m),
      static_cast<int>(n),
      static_cast<int>(k_a),
      static_cast<int>(a_rows),
      static_cast<int>(a_cols),
      static_cast<int>(b_rows),
      static_cast<int>(b_cols),
      std::move(out_shape),
      a.dtype(),
  };
}

// Descriptor for a direct (zero-copy) BLAS view into an MLX array's memory.
struct DirectBlasLayout {
  bool valid = false;
  bool storage_col_major = false;
  int ld = 1;
  int64_t batch_byte_stride = 0;
};

DirectBlasLayout inspect_direct_layout(
    const mx::array& arr,
    bool is_u32_pair,
    bool is_batched,
    int rows,
    int cols) {
  DirectBlasLayout res;
  // In upstream ml-explore/mlx, `array::offset()` is in BYTES (matching
  // `array::data<T>()` and Metal `setBuffer:offset:atIndex:`).
  if ((arr.offset() % sizeof(double)) != 0) {
    return res;
  }

  const auto& st = arr.strides();
  const int dim_off = is_batched ? 1 : 0;
  int64_t s_batch_f64 = 0;
  int64_t s_row_f64 = 0;
  int64_t s_col_f64 = 0;

  if (is_u32_pair) {
    // Trailing pair dimension MUST be contiguous (stride == 1 uint32) so each
    // (lo, hi) pair forms an aligned 8-byte IEEE-754 double.
    if (st.back() != 1) {
      return res;
    }
    const int64_t sr = static_cast<int64_t>(st[dim_off]);
    const int64_t sc = static_cast<int64_t>(st[dim_off + 1]);
    if (sr < 0 || sc < 0 || (sr & 1) != 0 || (sc & 1) != 0) {
      return res;
    }
    s_row_f64 = sr / 2;
    s_col_f64 = sc / 2;
    if (is_batched) {
      const int64_t sb = static_cast<int64_t>(st[0]);
      if (sb < 0 || (sb & 1) != 0) {
        return res;
      }
      s_batch_f64 = sb / 2;
    }
  } else {
    const int64_t sr = static_cast<int64_t>(st[dim_off]);
    const int64_t sc = static_cast<int64_t>(st[dim_off + 1]);
    if (sr < 0 || sc < 0) {
      return res;
    }
    s_row_f64 = sr;
    s_col_f64 = sc;
    if (is_batched) {
      const int64_t sb = static_cast<int64_t>(st[0]);
      if (sb < 0) {
        return res;
      }
      s_batch_f64 = sb;
    }
  }

  if (s_batch_f64 > (std::numeric_limits<int64_t>::max() / static_cast<int64_t>(sizeof(double)))) {
    return res;
  }
  const int64_t batch_bytes = s_batch_f64 * static_cast<int64_t>(sizeof(double));

  // Check RowMajor (stride along columns == 1, stride along rows >= cols).
  if ((cols <= 1 || s_col_f64 == 1) && (rows <= 1 || s_row_f64 >= cols)) {
    const int64_t ld = (rows <= 1) ? std::max<int64_t>(1, cols) : s_row_f64;
    if (ld <= kInt32Max) {
      res.valid = true;
      res.storage_col_major = false;
      res.ld = static_cast<int>(ld);
      res.batch_byte_stride = batch_bytes;
      return res;
    }
  }

  // Check ColMajor / transposed view (stride along rows == 1, stride along cols >= rows).
  if ((rows <= 1 || s_row_f64 == 1) && (cols <= 1 || s_col_f64 >= rows)) {
    const int64_t ld = (cols <= 1) ? std::max<int64_t>(1, rows) : s_col_f64;
    if (ld <= kInt32Max) {
      res.valid = true;
      res.storage_col_major = true;
      res.ld = static_cast<int>(ld);
      res.batch_byte_stride = batch_bytes;
      return res;
    }
  }

  return res;
}

// Materialize an arbitrary strided / broadcast / unaligned MLX input into tight
// row-major [batch, rows, cols] doubles. Used ONLY when direct zero-copy BLAS
// layout validation fails (e.g. non-unit strided slice like a[::2, ::2]).
// Marked noexcept so it is safe inside async CPU encoder tasks; returns false
// if host data is null for a non-empty tensor (e.g. MTLStorageModePrivate).
bool pack_strided_input_to_doubles(
    const mx::array& arr,
    bool is_u32_pair,
    bool is_batched,
    int batch,
    int rows,
    int cols,
    double* dst) noexcept {
  if (batch <= 0 || rows <= 0 || cols <= 0) {
    return true;
  }
  const auto& st = arr.strides();
  const int dim_off = is_batched ? 1 : 0;
  const int64_t sb = is_batched ? static_cast<int64_t>(st[0]) : 0;
  const int64_t sr = static_cast<int64_t>(st[dim_off]);
  const int64_t sc = static_cast<int64_t>(st[dim_off + 1]);

  if (!is_u32_pair) {
    const double* src = arr.data<double>();
    if (!src) {
      return false;
    }
    for (int b = 0; b < batch; ++b) {
      const int64_t bo = static_cast<int64_t>(b) * sb;
      double* dst_b = dst + static_cast<size_t>(b) * static_cast<size_t>(rows) * static_cast<size_t>(cols);
      for (int i = 0; i < rows; ++i) {
        const int64_t ro = bo + static_cast<int64_t>(i) * sr;
        double* dst_r = dst_b + static_cast<size_t>(i) * static_cast<size_t>(cols);
        for (int j = 0; j < cols; ++j) {
          dst_r[j] = src[ro + static_cast<int64_t>(j) * sc];
        }
      }
    }
    return true;
  }

  const uint32_t* src = arr.data<uint32_t>();
  if (!src) {
    return false;
  }
  const int64_t sp = static_cast<int64_t>(st.back());
  for (int b = 0; b < batch; ++b) {
    const int64_t bo = static_cast<int64_t>(b) * sb;
    double* dst_b = dst + static_cast<size_t>(b) * static_cast<size_t>(rows) * static_cast<size_t>(cols);
    for (int i = 0; i < rows; ++i) {
      const int64_t ro = bo + static_cast<int64_t>(i) * sr;
      double* dst_r = dst_b + static_cast<size_t>(i) * static_cast<size_t>(cols);
      for (int j = 0; j < cols; ++j) {
        const int64_t idx = ro + static_cast<int64_t>(j) * sc;
        const uint32_t pair[2] = {src[idx], src[idx + sp]};
        double val = 0.0;
        std::memcpy(&val, pair, sizeof(double));
        dst_r[j] = val;
      }
    }
  }
  return true;
}

int dispatch_cpu_dgemm(
    int cpu_backend,
    ozaki_transpose_t ta,
    ozaki_transpose_t tb,
    int m,
    int n,
    int k,
    const double* a_ptr,
    int lda,
    const double* b_ptr,
    int ldb,
    double* c_ptr,
    int ldc) {
  switch (cpu_backend) {
    case OZAKI_BACKEND_OPENBLAS:
      return ozaki_cpu_openblas_dgemm(
          OZAKI_CPU_ROW_MAJOR,
          static_cast<int>(ta),
          static_cast<int>(tb),
          m,
          n,
          k,
          1.0,
          a_ptr,
          lda,
          b_ptr,
          ldb,
          0.0,
          c_ptr,
          ldc);
    case OZAKI_BACKEND_ACCELERATE:
      return ozaki_cpu_accelerate_dgemm(
          OZAKI_CPU_ROW_MAJOR,
          static_cast<int>(ta),
          static_cast<int>(tb),
          m,
          n,
          k,
          1.0,
          a_ptr,
          lda,
          b_ptr,
          ldb,
          0.0,
          c_ptr,
          ldc);
    case OZAKI_BACKEND_CPU_SME_NEON:
      return ozaki_cpu_sme_neon_dgemm(
          OZAKI_CPU_ROW_MAJOR,
          static_cast<int>(ta),
          static_cast<int>(tb),
          m,
          n,
          k,
          1.0,
          a_ptr,
          lda,
          b_ptr,
          ldb,
          0.0,
          c_ptr,
          ldc);
    case OZAKI_BACKEND_CPU_NEON:
    default:
      return ozaki_cpu_neon_dgemm(
          OZAKI_CPU_ROW_MAJOR,
          static_cast<int>(ta),
          static_cast<int>(tb),
          m,
          n,
          k,
          1.0,
          a_ptr,
          lda,
          b_ptr,
          ldb,
          0.0,
          c_ptr,
          ldc);
  }
}

// Process-wide immortal singleton Metal context (thread-safe:
// ozaki_metal_dgemm_mtl_buffers serializes GPU submissions internally via
// ctx->mutex). Allocated on the heap and intentionally never destroyed at
// process exit to avoid tearing down Objective-C/Metal objects during
// __cxa_finalize (static teardown order hazards with Metal/MLX runtimes).
class SharedMetalContext {
 public:
  static SharedMetalContext& instance() {
    static SharedMetalContext* holder = new SharedMetalContext();
    return *holder;
  }

  ozaki_metal_ctx_t* get_or_throw() {
    std::lock_guard<std::mutex> lock(mu_);
    if (!ctx_) {
      char err[1024] = {};
      ctx_ = ozaki_metal_create(OZAKI_METAL_TILE_AUTO, err, sizeof(err));
      if (!ctx_) {
        throw std::runtime_error(
            std::string("OzakiFP64Matmul: ozaki_metal_create failed: ") +
            (err[0] ? err : "unknown Metal error"));
      }
    }
    return ctx_;
  }

  ozaki_metal_ctx_t* try_get() {
    std::lock_guard<std::mutex> lock(mu_);
    if (!ctx_ && ozaki_metal_is_available()) {
      char err[1024] = {};
      ctx_ = ozaki_metal_create(OZAKI_METAL_TILE_AUTO, err, sizeof(err));
    }
    return ctx_;
  }

 private:
  SharedMetalContext() = default;
  ~SharedMetalContext() = delete;

  std::mutex mu_;
  ozaki_metal_ctx_t* ctx_ = nullptr;
};

template <typename>
inline constexpr bool always_false_v = false;

// SFINAE helpers to block until all upstream MLX GPU work on `stream` has
// ACTUALLY COMPLETED before Ozaki's separate MTLCommandQueue reads input
// MTLBuffers. Refuses async-only submit APIs or silent no-ops at compile time.
template <typename T, typename = void>
struct has_encoder_synchronize : std::false_type {};
template <typename T>
struct has_encoder_synchronize<T, std::void_t<decltype(std::declval<T&>().synchronize())>>
    : std::true_type {};

template <typename T, typename = void>
struct has_device_synchronize_stream : std::false_type {};
template <typename T>
struct has_device_synchronize_stream<
    T,
    std::void_t<decltype(std::declval<T&>().synchronize(std::declval<const mx::Stream&>()))>>
    : std::true_type {};

template <typename T, typename = void>
struct has_device_synchronize_index : std::false_type {};
template <typename T>
struct has_device_synchronize_index<
    T,
    std::void_t<decltype(std::declval<T&>().synchronize(std::declval<int>()))>>
    : std::true_type {};

template <typename T, typename = void>
struct has_device_cb_lifecycle : std::false_type {};
template <typename T>
struct has_device_cb_lifecycle<
    T,
    std::void_t<
        decltype(std::declval<T&>().end_encoding(std::declval<int>())),
        decltype(std::declval<T&>().get_command_buffer(std::declval<int>())),
        decltype(std::declval<T&>().commit_command_buffer(std::declval<int>()))>>
    : std::true_type {};

template <typename T, typename = void>
struct has_device_new_cb : std::false_type {};
template <typename T>
struct has_device_new_cb<
    T,
    std::void_t<decltype(std::declval<T&>().new_command_buffer(std::declval<int>()))>>
    : std::true_type {};

template <typename T, typename = void>
struct has_device_get_encoder : std::false_type {};
template <typename T>
struct has_device_get_encoder<
    T,
    std::void_t<decltype(std::declval<T&>().get_command_encoder(std::declval<int>()))>>
    : std::true_type {};

template <typename T, typename = void>
struct has_device_mtl_device : std::false_type {};
template <typename T>
struct has_device_mtl_device<T, std::void_t<decltype(std::declval<T&>().mtl_device())>>
    : std::true_type {};

template <typename Dev>
void sync_mlx_metal_device_impl(Dev& dev, const mx::Stream& s) {
  const int stream_index = s.index;
  if constexpr (has_device_cb_lifecycle<Dev>::value) {
    @autoreleasepool {
      dev.end_encoding(stream_index);
      auto* raw_cb = dev.get_command_buffer(stream_index);
      if (!raw_cb) {
        if constexpr (has_device_new_cb<Dev>::value) {
          raw_cb = dev.new_command_buffer(stream_index);
        }
      }
      // Retain a strong ARC reference before commit_command_buffer() releases
      // MLX's stream slot reference, then block until GPU execution completes.
      id<MTLCommandBuffer> cb = raw_cb
          ? (__bridge id<MTLCommandBuffer>)const_cast<void*>(
                static_cast<const void*>(raw_cb))
          : nil;
      if (cb != nil) {
        dev.commit_command_buffer(stream_index);
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
          const char* detail = [cb.error.localizedDescription UTF8String];
          throw std::runtime_error(
              std::string("Ozaki MLX upstream Metal command buffer failed: ") +
              (detail ? detail : "unknown Metal error"));
        }
      }
    }
  } else if constexpr (has_device_synchronize_stream<Dev>::value) {
    dev.synchronize(s);
  } else if constexpr (has_device_synchronize_index<Dev>::value) {
    dev.synchronize(stream_index);
  } else if constexpr (has_device_get_encoder<Dev>::value) {
    auto& enc = dev.get_command_encoder(stream_index);
    using Enc = std::decay_t<decltype(enc)>;
    if constexpr (has_encoder_synchronize<Enc>::value) {
      enc.synchronize();
    } else {
      static_assert(
          always_false_v<Enc>,
          "Unsupported MLX metal::CommandEncoder synchronization API — "
          "refusing async commit or silent no-op");
    }
  } else {
    static_assert(
        always_false_v<Dev>,
        "Unsupported MLX metal::Device synchronization API — "
        "refusing silent no-op");
  }
}

template <typename DeviceT>
mx::Stream resolve_ozaki_gpu_exec_stream_dispatch(
    DeviceT cpu_dev,
    const mx::Stream& requested) {
#if OZAKI_MLX_HAS_CPU_ENCODER
  using DefRes = std::decay_t<decltype(::ozaki_mlx_sync_probe_ns::try_default_stream(cpu_dev))>;
  if constexpr (!std::is_same_v<DefRes, ::ozaki_mlx_sync_fallback_ns::no_stream_api_tag>) {
    // MLX >= 0.25: orchestrate Metal GPU Ozaki execution via MLX's native
    // thread-local CPU stream (`cpu::CommandEncoder::dispatch` + MLX `Fence`/
    // `Event` DAG). `eval_impl` never blocks mid-tape, allocates zero extra
    // Metal stream pools, supports `mx.float64` natively without bitcast
    // wrappers, and executes 100% zero-copy on Apple Metal GPU against MLX's
    // unified `MTLStorageModeShared` buffers.
    return ::ozaki_mlx_sync_probe_ns::try_default_stream(cpu_dev);
  }
#endif
  (void)cpu_dev;
  return requested;
}

template <typename StreamT>
void sync_mlx_metal_stream_legacy(const StreamT& self_stream) {
  using FreeEnc = std::decay_t<decltype(::ozaki_mlx_sync_probe_ns::try_get_free_encoder(self_stream))>;
  if constexpr (!std::is_same_v<FreeEnc, ::ozaki_mlx_sync_fallback_ns::no_free_encoder_tag>) {
    if constexpr (has_encoder_synchronize<FreeEnc>::value) {
      ::ozaki_mlx_sync_probe_ns::try_get_free_encoder(self_stream).synchronize();
    } else {
      static_assert(
          always_false_v<FreeEnc>,
          "Unsupported MLX metal::CommandEncoder synchronization API — "
          "refusing async commit or silent no-op");
    }
  } else {
    auto& dev = mx::metal::device(self_stream.device);
    sync_mlx_metal_device_impl(dev, self_stream);
  }
}

template <typename Dev>
id<MTLDevice> resolve_mtl_device_impl(Dev& dev) {
  if constexpr (has_device_mtl_device<Dev>::value) {
    auto* raw_dev = dev.mtl_device();
    if (raw_dev) {
      return (__bridge id<MTLDevice>)const_cast<void*>(
          static_cast<const void*>(raw_dev));
    }
  }
  return MTLCreateSystemDefaultDevice();
}

id<MTLDevice> resolve_mtl_device(const mx::Stream& s) {
  auto& dev = mx::metal::device(s.device);
  return resolve_mtl_device_impl(dev);
}

// Compute the minimum byte span (starting at `arr.offset()`) required by a
// validated DirectBlasLayout view across all `batch` slices. Returns SIZE_MAX
// on arithmetic overflow so bounds checks safely fall back to staging.
size_t compute_blas_view_required_bytes(
    const DirectBlasLayout& lay,
    int batch,
    int rows,
    int cols) noexcept {
  if (batch <= 0 || rows <= 0 || cols <= 0) {
    return 0;
  }
  const size_t outer = lay.storage_col_major
      ? static_cast<size_t>(cols)
      : static_cast<size_t>(rows);
  const size_t inner = lay.storage_col_major
      ? static_cast<size_t>(rows)
      : static_cast<size_t>(cols);
  const size_t ld = static_cast<size_t>(lay.ld);
  constexpr size_t kMaxSize = std::numeric_limits<size_t>::max();
  if ((outer - 1) > 0 && ld > (kMaxSize / (outer - 1))) {
    return kMaxSize;
  }
  const size_t outer_span = (outer - 1) * ld;
  if (inner > kMaxSize - outer_span) {
    return kMaxSize;
  }
  const size_t slice_elems = outer_span + inner;
  if (slice_elems > kMaxSize / sizeof(double)) {
    return kMaxSize;
  }
  const size_t slice_bytes = slice_elems * sizeof(double);
  const size_t batch_stride = static_cast<size_t>(lay.batch_byte_stride);
  if (batch > 1 && batch_stride > (kMaxSize / static_cast<size_t>(batch - 1))) {
    return kMaxSize;
  }
  const size_t batch_span = static_cast<size_t>(batch - 1) * batch_stride;
  if (slice_bytes > kMaxSize - batch_span) {
    return kMaxSize;
  }
  return batch_span + slice_bytes;
}

// Extract MLX's underlying shared MTLBuffer handle for zero-copy GPU dispatch.
//
// Safety contract:
// - Called on Apple Silicon MLX's Metal-backed unified allocator (from both
//   `eval_cpu(metal)` and legacy `eval_gpu`), where MLX guarantees
//   `arr.buffer().ptr()` for non-empty arrays originates from
//   `mlx::core::metal::allocator()` as an `MTL::Buffer*` (toll-free bridged to
//   `id<MTLBuffer>`). We intentionally do NOT send ObjC messages such as
//   `conformsToProtocol:` to arbitrary `void*` pointers.
// - Guards against empty storage (`data_size() == 0`), null `ptr()`, non-shared
//   storage (`storageMode != MTLStorageModeShared`), null `contents`, mismatched
//   `MTLDevice`, and out-of-bounds byte spans. Returns `nil` when any check fails
//   so the caller falls back cleanly to a shared staging buffer.
// - Offset units: in upstream `ml-explore/mlx`, `mlx::core::array::offset()` is
//   in BYTES (`data<T>()` adds `offset()` bytes to `buffer().raw_ptr()`).
id<MTLBuffer> extract_shared_mtl_buffer(
    const mx::array& arr,
    id<MTLDevice> expected_dev,
    size_t required_bytes) {
  if (arr.data_size() == 0) {
    return nil;
  }
  const void* raw_const = arr.buffer().ptr();
  if (!raw_const) {
    return nil;
  }
  id<MTLBuffer> buf = (__bridge id<MTLBuffer>)const_cast<void*>(raw_const);
  if (buf == nil) {
    return nil;
  }
  if (buf.storageMode != MTLStorageModeShared || buf.contents == nullptr) {
    return nil;
  }
  if (expected_dev != nil && buf.device != expected_dev) {
    return nil;
  }
  const size_t byte_off = arr.offset();
  const size_t buf_len = static_cast<size_t>(buf.length);
  if (byte_off > buf_len || required_bytes > (buf_len - byte_off)) {
    return nil;
  }
  return buf;
}

bool checked_mul_size(size_t a, size_t b, size_t* out) noexcept {
  if (a != 0 && b > (std::numeric_limits<size_t>::max() / a)) {
    return false;
  }
  *out = a * b;
  return true;
}

size_t checked_tensor_elems_or_throw(
    int batch, int rows, int cols, const char* caller_tag, const char* tensor_name) {
  size_t slice_elems = 0;
  size_t total_elems = 0;
  if (!checked_mul_size(static_cast<size_t>(rows), static_cast<size_t>(cols), &slice_elems) ||
      !checked_mul_size(static_cast<size_t>(batch), slice_elems, &total_elems)) {
    throw std::overflow_error(
        std::string(caller_tag) + ": element count overflow for " + tensor_name + ".");
  }
  return total_elems;
}

constexpr int kStagePackFailA = -1002;
constexpr int kStagePackFailB = -1003;

struct MetalGpuPlan {
  ozaki_metal_ctx_t* ctx = nullptr;
  MatmulSpec spec = {};
  int s = 16;
  int scale_mode = 0;
  int cpu_fallback_backend = OZAKI_BACKEND_CPU_NEON;
  id<MTLBuffer> out_buf = nil;
  size_t out_base_off = 0;
  size_t c_batch_bytes = 0;
  size_t c_total_bytes = 0;
  int ldc = 1;
  id<MTLBuffer> buf_a = nil;
  size_t a_base_off = 0;
  size_t a_batch_bytes = 0;
  int lda = 1;
  ozaki_transpose_t eff_ta = OZAKI_NO_TRANS;
  bool needs_pack_a = false;
  id<MTLBuffer> buf_b = nil;
  size_t b_base_off = 0;
  size_t b_batch_bytes = 0;
  int ldb = 1;
  ozaki_transpose_t eff_tb = OZAKI_NO_TRANS;
  bool needs_pack_b = false;
};

// Synchronously validate buffer metadata & pre-allocate any shared staging
// MTLBuffers on the caller/eval_impl thread WITHOUT reading `a`/`b` data bytes
// (which may still be written asynchronously by upstream MLX GPU/CPU ops).
MetalGpuPlan prepare_metal_gpu_plan(
    const mx::array& a,
    const mx::array& b,
    const mx::array& out,
    const MatmulSpec& spec,
    int s,
    int scale_mode,
    bool transpose_a,
    bool transpose_b,
    ozaki_metal_ctx_t* ctx,
    id<MTLDevice> dev,
    const char* caller_tag) {
  MetalGpuPlan plan;
  plan.ctx = ctx;
  plan.spec = spec;
  plan.s = s;
  plan.scale_mode = scale_mode;
  plan.cpu_fallback_backend = resolve_mlx_cpu_backend();
  plan.ldc = std::max(1, spec.n);

  size_t c_slice_elems = 0;
  if (!checked_mul_size(static_cast<size_t>(spec.m), static_cast<size_t>(spec.n), &c_slice_elems) ||
      !checked_mul_size(c_slice_elems, sizeof(double), &plan.c_batch_bytes) ||
      !checked_mul_size(static_cast<size_t>(spec.batch), plan.c_batch_bytes, &plan.c_total_bytes)) {
    throw std::overflow_error(
        std::string(caller_tag) + ": output byte-size overflow.");
  }

  plan.out_buf = extract_shared_mtl_buffer(out, dev, plan.c_total_bytes);
  if (plan.out_buf == nil) {
    throw std::runtime_error(
        std::string(caller_tag) +
        ": output MLX array does not expose a shared MTLBuffer.");
  }
  plan.out_base_off = out.offset();
  if ((plan.out_base_off % sizeof(double)) != 0) {
    throw std::runtime_error(
        std::string(caller_tag) +
        ": output MLX array offset is not 8-byte aligned.");
  }

  if (spec.k == 0) {
    return plan;
  }

  const DirectBlasLayout lay_a = inspect_direct_layout(
      a, spec.is_u32_pair, spec.is_batched, spec.a_rows, spec.a_cols);
  const DirectBlasLayout lay_b = inspect_direct_layout(
      b, spec.is_u32_pair, spec.is_batched, spec.b_rows, spec.b_cols);

  const size_t max_buf_len = (dev != nil) ? static_cast<size_t>(dev.maxBufferLength) : 0;

  plan.eff_ta = transpose_a ? OZAKI_TRANS : OZAKI_NO_TRANS;
  const size_t req_a_bytes = lay_a.valid
      ? compute_blas_view_required_bytes(lay_a, spec.batch, spec.a_rows, spec.a_cols)
      : 0;
  id<MTLBuffer> direct_a = lay_a.valid
      ? extract_shared_mtl_buffer(a, dev, req_a_bytes)
      : nil;
  if (direct_a != nil) {
    plan.buf_a = direct_a;
    plan.a_base_off = a.offset();
    plan.lda = lay_a.ld;
    plan.a_batch_bytes = static_cast<size_t>(lay_a.batch_byte_stride);
    if (lay_a.storage_col_major) {
      plan.eff_ta = transpose_a ? OZAKI_NO_TRANS : OZAKI_TRANS;
    }
  } else {
    const size_t total_elems = checked_tensor_elems_or_throw(
        spec.batch, spec.a_rows, spec.a_cols, caller_tag, "input A");
    size_t slice_elems = 0;
    size_t total_bytes = 0;
    if (!checked_mul_size(static_cast<size_t>(spec.a_rows), static_cast<size_t>(spec.a_cols), &slice_elems) ||
        !checked_mul_size(total_elems, sizeof(double), &total_bytes)) {
      throw std::overflow_error(
          std::string(caller_tag) + ": staging byte-size overflow for input A.");
    }
    const size_t alloc_bytes = std::max<size_t>(total_bytes, sizeof(double));
    if (max_buf_len > 0 && alloc_bytes > max_buf_len) {
      throw std::runtime_error(
          std::string(caller_tag) +
          ": staging buffer for input A exceeds Metal device maxBufferLength.");
    }
    plan.buf_a = [dev newBufferWithLength:alloc_bytes
                                  options:MTLResourceStorageModeShared];
    if (!plan.buf_a) {
      throw std::runtime_error(
          std::string(caller_tag) +
          ": failed to allocate staging MTLBuffer for non-BLAS input A.");
    }
    plan.a_base_off = 0;
    plan.lda = std::max(1, spec.a_cols);
    plan.a_batch_bytes = slice_elems * sizeof(double);
    plan.needs_pack_a = true;
  }

  plan.eff_tb = transpose_b ? OZAKI_TRANS : OZAKI_NO_TRANS;
  const size_t req_b_bytes = lay_b.valid
      ? compute_blas_view_required_bytes(lay_b, spec.batch, spec.b_rows, spec.b_cols)
      : 0;
  id<MTLBuffer> direct_b = lay_b.valid
      ? extract_shared_mtl_buffer(b, dev, req_b_bytes)
      : nil;
  if (direct_b != nil) {
    plan.buf_b = direct_b;
    plan.b_base_off = b.offset();
    plan.ldb = lay_b.ld;
    plan.b_batch_bytes = static_cast<size_t>(lay_b.batch_byte_stride);
    if (lay_b.storage_col_major) {
      plan.eff_tb = transpose_b ? OZAKI_NO_TRANS : OZAKI_TRANS;
    }
  } else {
    const size_t total_elems = checked_tensor_elems_or_throw(
        spec.batch, spec.b_rows, spec.b_cols, caller_tag, "input B");
    size_t slice_elems = 0;
    size_t total_bytes = 0;
    if (!checked_mul_size(static_cast<size_t>(spec.b_rows), static_cast<size_t>(spec.b_cols), &slice_elems) ||
        !checked_mul_size(total_elems, sizeof(double), &total_bytes)) {
      throw std::overflow_error(
          std::string(caller_tag) + ": staging byte-size overflow for input B.");
    }
    const size_t alloc_bytes = std::max<size_t>(total_bytes, sizeof(double));
    if (max_buf_len > 0 && alloc_bytes > max_buf_len) {
      throw std::runtime_error(
          std::string(caller_tag) +
          ": staging buffer for input B exceeds Metal device maxBufferLength.");
    }
    plan.buf_b = [dev newBufferWithLength:alloc_bytes
                                  options:MTLResourceStorageModeShared];
    if (!plan.buf_b) {
      throw std::runtime_error(
          std::string(caller_tag) +
          ": failed to allocate staging MTLBuffer for non-BLAS input B.");
    }
    plan.b_base_off = 0;
    plan.ldb = std::max(1, spec.b_cols);
    plan.b_batch_bytes = slice_elems * sizeof(double);
    plan.needs_pack_b = true;
  }

  return plan;
}

// Execute a prepared Metal GPU Ozaki-II plan strictly AFTER all upstream MLX
// fences/events have completed. Marked noexcept so it is safe inside MLX's
// async cpu::CommandEncoder::dispatch worker thread.
// Returns 0 on success, kStagePackFailA / kStagePackFailB on staging failure,
// or the non-zero rc from ozaki_metal_dgemm_mtl_buffers.
int execute_metal_gpu_plan(
    const MetalGpuPlan& plan,
    const mx::array& a,
    const mx::array& b,
    int* failed_batch_out) noexcept {
  @autoreleasepool {
    if (failed_batch_out) {
      *failed_batch_out = -1;
    }
    if (plan.spec.k == 0) {
      uint8_t* dst = static_cast<uint8_t*>(plan.out_buf.contents) + plan.out_base_off;
      std::memset(dst, 0, plan.c_total_bytes);
      return 0;
    }

    if (plan.needs_pack_a) {
      if (!pack_strided_input_to_doubles(
              a, plan.spec.is_u32_pair, plan.spec.is_batched, plan.spec.batch,
              plan.spec.a_rows, plan.spec.a_cols,
              static_cast<double*>(plan.buf_a.contents))) {
        return kStagePackFailA;
      }
    }
    if (plan.needs_pack_b) {
      if (!pack_strided_input_to_doubles(
              b, plan.spec.is_u32_pair, plan.spec.is_batched, plan.spec.batch,
              plan.spec.b_rows, plan.spec.b_cols,
              static_cast<double*>(plan.buf_b.contents))) {
        return kStagePackFailB;
      }
    }

    // Request explicit OZAKI_BACKEND_METAL so external OZAKI_BACKEND env vars
    // (e.g. OZAKI_BACKEND=metal on M2 or OZAKI_BACKEND=bogus/cpu_neon) cannot
    // hijack or break GPU-mode MLX dispatch. Recoverable rejections (rc == -1
    // non-finite NaN/Inf pre-write rejection or rc == -2 GPU workspace OOM)
    // fall back cleanly per-batch to Option A CPU BLAS on the already-validated
    // MTLStorageModeShared host pointers for exact IEEE-754 propagation.
    ozaki_metal_gemm_options_t opts = {};
    ozaki_metal_gemm_options_init(&opts);
    opts.s = plan.s;
    opts.scale_mode = plan.scale_mode;
    opts.crt_mode = OZAKI_CRT_LIMB16;
    opts.backend = OZAKI_BACKEND_METAL;
    opts.cpu_fallback_backend = OZAKI_BACKEND_AUTO;
    opts.auto_min_flops = 1;

    void* raw_a = (__bridge void*)plan.buf_a;
    void* raw_b = (__bridge void*)plan.buf_b;
    void* raw_c = (__bridge void*)plan.out_buf;

    for (int bi = 0; bi < plan.spec.batch; ++bi) {
      const size_t off_a = plan.a_base_off + static_cast<size_t>(bi) * plan.a_batch_bytes;
      const size_t off_b = plan.b_base_off + static_cast<size_t>(bi) * plan.b_batch_bytes;
      const size_t off_c = plan.out_base_off + static_cast<size_t>(bi) * plan.c_batch_bytes;
      ozaki_metal_gemm_info_t info = {};
      int rc = ozaki_metal_dgemm_mtl_buffers(
          plan.ctx,
          OZAKI_ROW_MAJOR,
          plan.eff_ta,
          plan.eff_tb,
          plan.spec.m,
          plan.spec.n,
          plan.spec.k,
          1.0,
          raw_a,
          off_a,
          plan.lda,
          raw_b,
          off_b,
          plan.ldb,
          0.0,
          raw_c,
          off_c,
          plan.ldc,
          &opts,
          &info);
      if (rc == -1 || rc == -2) {
        const double* a_ptr = reinterpret_cast<const double*>(
            static_cast<const uint8_t*>(plan.buf_a.contents) + off_a);
        const double* b_ptr = reinterpret_cast<const double*>(
            static_cast<const uint8_t*>(plan.buf_b.contents) + off_b);
        double* c_ptr = reinterpret_cast<double*>(
            static_cast<uint8_t*>(plan.out_buf.contents) + off_c);
        int fb_rc = dispatch_cpu_dgemm(
            plan.cpu_fallback_backend,
            plan.eff_ta,
            plan.eff_tb,
            plan.spec.m,
            plan.spec.n,
            plan.spec.k,
            a_ptr,
            plan.lda,
            b_ptr,
            plan.ldb,
            c_ptr,
            plan.ldc);
        if (fb_rc != 0 && plan.cpu_fallback_backend != OZAKI_BACKEND_CPU_NEON) {
          fb_rc = dispatch_cpu_dgemm(
              OZAKI_BACKEND_CPU_NEON,
              plan.eff_ta,
              plan.eff_tb,
              plan.spec.m,
              plan.spec.n,
              plan.spec.k,
              a_ptr,
              plan.lda,
              b_ptr,
              plan.ldb,
              c_ptr,
              plan.ldc);
        }
        rc = fb_rc;
      }
      if (rc != 0) {
        if (failed_batch_out) {
          *failed_batch_out = bi;
        }
        return rc;
      }
    }
    return 0;
  }
}

}  // namespace

OzakiFP64Matmul::OzakiFP64Matmul(
    mx::Stream stream,
    int s,
    int scale_mode,
    bool transpose_a,
    bool transpose_b,
    bool use_metal_gpu)
    : mx::Primitive(stream),
      s_(s),
      scale_mode_(scale_mode),
      transpose_a_(transpose_a),
      transpose_b_(transpose_b),
      use_metal_gpu_(use_metal_gpu) {
  validate_params(s_, scale_mode_);
}

std::vector<mx::Shape> OzakiFP64Matmul::output_shapes(
    const std::vector<mx::array>& inputs) {
  if (inputs.size() != 2) {
    throw std::invalid_argument(
        "OzakiFP64Matmul: expected 2 inputs, got " + std::to_string(inputs.size()));
  }
  const MatmulSpec spec = infer_matmul_spec(inputs[0], inputs[1], transpose_a_, transpose_b_);
  return {spec.out_shape};
}

bool OzakiFP64Matmul::is_equivalent(const mx::Primitive& other) const {
  const auto* rhs = dynamic_cast<const OzakiFP64Matmul*>(&other);
  if (!rhs) {
    return false;
  }
  return s_ == rhs->s_ &&
         scale_mode_ == rhs->scale_mode_ &&
         transpose_a_ == rhs->transpose_a_ &&
         transpose_b_ == rhs->transpose_b_ &&
         use_metal_gpu_ == rhs->use_metal_gpu_;
}

void OzakiFP64Matmul::print(std::ostream& os) {
  os << "OzakiFP64Matmul(s=" << s_
     << ", scale_mode=" << (scale_mode_ == OZAKI_SCALE_ACCU ? "accu" : "fast")
     << ", transpose_a=" << (transpose_a_ ? "true" : "false")
     << ", transpose_b=" << (transpose_b_ ? "true" : "false")
     << ", backend=" << (use_metal_gpu_ ? "metal" : "cpu") << ")";
}

void OzakiFP64Matmul::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  if (inputs.size() != 2) {
    throw std::invalid_argument("OzakiFP64Matmul::eval_cpu: expected 2 inputs.");
  }
  if (outputs.size() != 1) {
    throw std::invalid_argument("OzakiFP64Matmul::eval_cpu: expected 1 output.");
  }
  const mx::array& a = inputs[0];
  const mx::array& b = inputs[1];
  mx::array& out = outputs.at(0);
  const MatmulSpec spec = infer_matmul_spec(a, b, transpose_a_, transpose_b_);

  out.set_data(mx::allocator::malloc(out.nbytes()));
  if (spec.batch == 0 || spec.m == 0 || spec.n == 0) {
    return;
  }

  if (use_metal_gpu_) {
    // MLX >= 0.25 GPU-accelerated path orchestrated through MLX's native
    // cpu::CommandEncoder + Fence/Event scheduler. Pre-validate Metal context
    // and pre-allocate any staging MTLBuffers synchronously here, then execute
    // zero-copy ozaki_metal_dgemm_mtl_buffers asynchronously AFTER all upstream
    // GPU/CPU fences complete.
    ozaki_metal_ctx_t* ctx = SharedMetalContext::instance().get_or_throw();
    MetalGpuPlan plan;
    @autoreleasepool {
      id<MTLDevice> dev = resolve_mtl_device(mx::Stream(0, mx::Device::gpu));
      plan = prepare_metal_gpu_plan(
          a, b, out, spec, s_, scale_mode_, transpose_a_, transpose_b_,
          ctx, dev, "OzakiFP64Matmul::eval_cpu(metal)");
    }
    auto execute_metal = [a, b, out, plan]() mutable noexcept {
      int failed_batch = -1;
      const int rc = execute_metal_gpu_plan(plan, a, b, &failed_batch);
      if (rc != 0) {
        double* c_base = reinterpret_cast<double*>(
            static_cast<uint8_t*>(plan.out_buf.contents) + plan.out_base_off);
        if (c_base) {
          const size_t total_elems = plan.c_total_bytes / sizeof(double);
          std::fill_n(c_base, total_elems, std::numeric_limits<double>::quiet_NaN());
        }
        std::fprintf(
            stderr,
            "OzakiFP64Matmul::eval_cpu(metal): GPU execution failed "
            "(rc=%d, batch=%d/%d, M=%d, N=%d, K=%d).\n",
            rc, failed_batch, plan.spec.batch,
            plan.spec.m, plan.spec.n, plan.spec.k);
      }
    };
#if OZAKI_MLX_HAS_CPU_ENCODER
    auto& encoder = mx::cpu::get_command_encoder(stream());
    encoder.set_input_array(a);
    encoder.set_input_array(b);
    encoder.set_output_array(out);
    encoder.dispatch(std::move(execute_metal));
#else
    execute_metal();
#endif
    return;
  }

  // Validate layouts, resolve CPU BLAS backend, and pre-allocate any staging
  // scratch buffers synchronously BEFORE encoder.dispatch(...) so the async
  // CPU worker lambda never allocates heap memory or throws C++ exceptions
  // across the scheduler thread boundary (which would risk std::terminate()).
  DirectBlasLayout lay_a = {};
  DirectBlasLayout lay_b = {};
  std::shared_ptr<std::vector<double>> packed_a;
  std::shared_ptr<std::vector<double>> packed_b;
  int cpu_backend = OZAKI_BACKEND_CPU_NEON;

  if (spec.k > 0) {
    lay_a = inspect_direct_layout(
        a, spec.is_u32_pair, spec.is_batched, spec.a_rows, spec.a_cols);
    lay_b = inspect_direct_layout(
        b, spec.is_u32_pair, spec.is_batched, spec.b_rows, spec.b_cols);
    if (!lay_a.valid) {
      const size_t elems_a = checked_tensor_elems_or_throw(
          spec.batch, spec.a_rows, spec.a_cols, "OzakiFP64Matmul::eval_cpu", "input A");
      packed_a = std::make_shared<std::vector<double>>(elems_a);
    }
    if (!lay_b.valid) {
      const size_t elems_b = checked_tensor_elems_or_throw(
          spec.batch, spec.b_rows, spec.b_cols, "OzakiFP64Matmul::eval_cpu", "input B");
      packed_b = std::make_shared<std::vector<double>>(elems_b);
    }
    cpu_backend = resolve_mlx_cpu_backend();
  }

  const bool ta_flag = transpose_a_;
  const bool tb_flag = transpose_b_;

  auto execute_cpu = [a, b, out, spec, lay_a, lay_b, packed_a, packed_b,
                      cpu_backend, ta_flag, tb_flag]() mutable noexcept {
    double* c_base = spec.is_u32_pair
        ? reinterpret_cast<double*>(out.data<uint32_t>())
        : out.data<double>();
    if (!c_base) {
      std::fprintf(stderr, "OzakiFP64Matmul::eval_cpu: null output buffer.\n");
      return;
    }
    const int ldc = std::max(1, spec.n);
    const size_t c_batch_elems =
        static_cast<size_t>(spec.m) * static_cast<size_t>(spec.n);
    const size_t c_total_elems = static_cast<size_t>(spec.batch) * c_batch_elems;

    if (spec.k == 0) {
      std::memset(c_base, 0, c_total_elems * sizeof(double));
      return;
    }

    const double* a_base = nullptr;
    int lda = 1;
    int64_t a_batch_stride_elems = 0;
    ozaki_transpose_t eff_ta = ta_flag ? OZAKI_TRANS : OZAKI_NO_TRANS;
    if (lay_a.valid) {
      a_base = spec.is_u32_pair
          ? reinterpret_cast<const double*>(a.data<uint32_t>())
          : a.data<double>();
      lda = lay_a.ld;
      a_batch_stride_elems =
          lay_a.batch_byte_stride / static_cast<int64_t>(sizeof(double));
      if (lay_a.storage_col_major) {
        eff_ta = ta_flag ? OZAKI_NO_TRANS : OZAKI_TRANS;
      }
    } else {
      if (!packed_a ||
          !pack_strided_input_to_doubles(
              a, spec.is_u32_pair, spec.is_batched, spec.batch,
              spec.a_rows, spec.a_cols, packed_a->data())) {
        std::fill_n(c_base, c_total_elems, std::numeric_limits<double>::quiet_NaN());
        std::fprintf(stderr, "OzakiFP64Matmul::eval_cpu: failed to read input A.\n");
        return;
      }
      a_base = packed_a->data();
      lda = std::max(1, spec.a_cols);
      a_batch_stride_elems =
          static_cast<int64_t>(spec.a_rows) * static_cast<int64_t>(spec.a_cols);
    }

    const double* b_base = nullptr;
    int ldb = 1;
    int64_t b_batch_stride_elems = 0;
    ozaki_transpose_t eff_tb = tb_flag ? OZAKI_TRANS : OZAKI_NO_TRANS;
    if (lay_b.valid) {
      b_base = spec.is_u32_pair
          ? reinterpret_cast<const double*>(b.data<uint32_t>())
          : b.data<double>();
      ldb = lay_b.ld;
      b_batch_stride_elems =
          lay_b.batch_byte_stride / static_cast<int64_t>(sizeof(double));
      if (lay_b.storage_col_major) {
        eff_tb = tb_flag ? OZAKI_NO_TRANS : OZAKI_TRANS;
      }
    } else {
      if (!packed_b ||
          !pack_strided_input_to_doubles(
              b, spec.is_u32_pair, spec.is_batched, spec.batch,
              spec.b_rows, spec.b_cols, packed_b->data())) {
        std::fill_n(c_base, c_total_elems, std::numeric_limits<double>::quiet_NaN());
        std::fprintf(stderr, "OzakiFP64Matmul::eval_cpu: failed to read input B.\n");
        return;
      }
      b_base = packed_b->data();
      ldb = std::max(1, spec.b_cols);
      b_batch_stride_elems =
          static_cast<int64_t>(spec.b_rows) * static_cast<int64_t>(spec.b_cols);
    }

    if (!a_base || !b_base) {
      std::fill_n(c_base, c_total_elems, std::numeric_limits<double>::quiet_NaN());
      std::fprintf(stderr, "OzakiFP64Matmul::eval_cpu: null input data pointer.\n");
      return;
    }

    for (int bi = 0; bi < spec.batch; ++bi) {
      const double* a_slice = a_base + static_cast<int64_t>(bi) * a_batch_stride_elems;
      const double* b_slice = b_base + static_cast<int64_t>(bi) * b_batch_stride_elems;
      double* c_slice = c_base + static_cast<size_t>(bi) * c_batch_elems;
      int rc = dispatch_cpu_dgemm(
          cpu_backend,
          eff_ta,
          eff_tb,
          spec.m,
          spec.n,
          spec.k,
          a_slice,
          lda,
          b_slice,
          ldb,
          c_slice,
          ldc);
      if (rc != 0 && cpu_backend != OZAKI_BACKEND_CPU_NEON) {
        rc = dispatch_cpu_dgemm(
            OZAKI_BACKEND_CPU_NEON,
            eff_ta,
            eff_tb,
            spec.m,
            spec.n,
            spec.k,
            a_slice,
            lda,
            b_slice,
            ldb,
            c_slice,
            ldc);
      }
      if (rc != 0) {
        std::fill_n(c_slice, c_batch_elems, std::numeric_limits<double>::quiet_NaN());
        std::fprintf(
            stderr,
            "OzakiFP64Matmul::eval_cpu: CPU BLAS DGEMM failed (backend=%s, rc=%d).\n",
            cpu_backend_name(cpu_backend),
            rc);
      }
    }
  };

#if OZAKI_MLX_HAS_CPU_ENCODER
  auto& encoder = mx::cpu::get_command_encoder(stream());
  encoder.set_input_array(a);
  encoder.set_input_array(b);
  encoder.set_output_array(out);
  encoder.dispatch(std::move(execute_cpu));
#else
  execute_cpu();
#endif
}

void OzakiFP64Matmul::eval_gpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  if (inputs.size() != 2) {
    throw std::invalid_argument("OzakiFP64Matmul::eval_gpu: expected 2 inputs.");
  }
  if (outputs.size() != 1) {
    throw std::invalid_argument("OzakiFP64Matmul::eval_gpu: expected 1 output.");
  }
  const mx::array& a = inputs[0];
  const mx::array& b = inputs[1];
  mx::array& out = outputs.at(0);
  const MatmulSpec spec = infer_matmul_spec(a, b, transpose_a_, transpose_b_);

  out.set_data(mx::allocator::malloc(out.nbytes()));
  if (spec.batch == 0 || spec.m == 0 || spec.n == 0) {
    return;
  }

  // Legacy MLX < 0.25 or direct eval_gpu callers: synchronize MLX's active
  // Metal command stream before Ozaki's command queue reads input MTLBuffers.
  sync_mlx_metal_stream_legacy(stream());

  ozaki_metal_ctx_t* ctx = SharedMetalContext::instance().get_or_throw();

  @autoreleasepool {
    id<MTLDevice> dev = resolve_mtl_device(stream());
    MetalGpuPlan plan = prepare_metal_gpu_plan(
        a, b, out, spec, s_, scale_mode_, transpose_a_, transpose_b_,
        ctx, dev, "OzakiFP64Matmul::eval_gpu");
    int failed_batch = -1;
    const int rc = execute_metal_gpu_plan(plan, a, b, &failed_batch);
    if (failed_batch < 0 && rc == kStagePackFailA) {
      throw std::runtime_error(
          "OzakiFP64Matmul::eval_gpu: input A is not host-accessible for staging copy.");
    }
    if (failed_batch < 0 && rc == kStagePackFailB) {
      throw std::runtime_error(
          "OzakiFP64Matmul::eval_gpu: input B is not host-accessible for staging copy.");
    }
    if (rc != 0) {
      throw std::runtime_error(
          "OzakiFP64Matmul::eval_gpu: ozaki_metal_dgemm_mtl_buffers failed (batch=" +
          std::to_string(failed_batch) + "/" + std::to_string(spec.batch) +
          ", M=" + std::to_string(spec.m) +
          ", N=" + std::to_string(spec.n) +
          ", K=" + std::to_string(spec.k) +
          ", rc=" + std::to_string(rc) + ").");
    }
  }
}

std::vector<mx::array> OzakiFP64Matmul::vjp(
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<mx::array>& /*outputs*/) {
  if (primals.size() != 2 || cotangents.size() != 1) {
    throw std::invalid_argument(
        "OzakiFP64Matmul::vjp: expected 2 primals and 1 cotangent.");
  }

  const mx::array& a = primals[0];
  const mx::array& b = primals[1];
  const mx::array& dc = cotangents[0];
  const mx::StreamOrDevice s = use_metal_gpu_
      ? mx::StreamOrDevice(mx::Device::gpu)
      : mx::StreamOrDevice(stream());

  std::vector<mx::array> grads;
  grads.reserve(argnums.size());

  for (int argnum : argnums) {
    if (argnum == 0) {
      // Forward: C = op_a(A) @ op_b(B)
      //   transpose_a == false: dA = dC @ op_b(B)^T
      //   transpose_a == true:  dA = (dC @ op_b(B)^T)^T = op_b(B) @ dC^T
      if (!transpose_a_) {
        grads.push_back(fp64_matmul(dc, b, s_, scale_mode_, false, !transpose_b_, s));
      } else {
        grads.push_back(fp64_matmul(b, dc, s_, scale_mode_, transpose_b_, true, s));
      }
    } else if (argnum == 1) {
      // Forward: C = op_a(A) @ op_b(B)
      //   transpose_b == false: dB = op_a(A)^T @ dC
      //   transpose_b == true:  dB = (op_a(A)^T @ dC)^T = dC^T @ op_a(A)
      if (!transpose_b_) {
        grads.push_back(fp64_matmul(a, dc, s_, scale_mode_, !transpose_a_, false, s));
      } else {
        grads.push_back(fp64_matmul(dc, a, s_, scale_mode_, true, transpose_a_, s));
      }
    } else {
      throw std::invalid_argument(
          "OzakiFP64Matmul::vjp: invalid argnum " + std::to_string(argnum) +
          " (expected 0 or 1).");
    }
  }

  return grads;
}

mx::array fp64_matmul(
    const mx::array& a,
    const mx::array& b,
    int s,
    int scale_mode,
    bool transpose_a,
    bool transpose_b,
    mx::StreamOrDevice stream) {
  validate_params(s, scale_mode);
  const MatmulSpec spec = infer_matmul_spec(a, b, transpose_a, transpose_b);
  const mx::Stream requested_stream = mx::to_stream(stream);
  const bool use_metal_gpu = (requested_stream.device.type == mx::Device::gpu);
  const mx::Stream exec_stream = use_metal_gpu
      ? resolve_ozaki_gpu_exec_stream_dispatch(mx::Device::cpu, requested_stream)
      : requested_stream;
  return mx::array(
      spec.out_shape,
      spec.out_dtype,
      std::make_shared<OzakiFP64Matmul>(
          exec_stream,
          s,
          scale_mode,
          transpose_a,
          transpose_b,
          use_metal_gpu),
      {a, b});
}

BackendInfo get_backend_info() {
  BackendInfo info = {};
  info.metal_available = (ozaki_metal_is_available() != 0);
  info.openblas_available = (ozaki_cpu_openblas_available() != 0);
  info.accelerate_available = (ozaki_cpu_accelerate_available() != 0);
  info.auto_cpu_backend = resolve_mlx_cpu_backend();
  info.auto_cpu_backend_name = cpu_backend_name(info.auto_cpu_backend);

  if (info.metal_available) {
    ozaki_metal_ctx_t* ctx = SharedMetalContext::instance().try_get();
    if (ctx) {
      char name_buf[256] = {};
      ozaki_metal_device_name(ctx, name_buf, sizeof(name_buf));
      info.device_name = name_buf;
      ozaki_metal_active_tile(ctx, &info.tile_m, &info.tile_n, &info.tile_simdgroups);
      info.max_safe_k_block = ozaki_metal_max_safe_k_block(ctx);
      info.int8_lowbit_exact_gt24 = (ozaki_metal_int8_lowbit_exact_gt24(ctx) != 0);
    }
  }
  return info;
}

}  // namespace ozaki::mlx_ext

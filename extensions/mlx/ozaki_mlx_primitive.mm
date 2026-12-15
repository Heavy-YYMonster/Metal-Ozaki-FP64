#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ozaki_mlx_primitive.h"
#include "ozaki_mlx_views.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <strings.h>
#include <utility>
#include <vector>

#include "mlx/allocator.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/cpu/encoder.h"
#include "ozaki_cpu_blas.h"
#include "ozaki_metal.h"

namespace ozaki::mlx_ext {

namespace {

namespace mx = mlx::core;

using detail::MatmulSpec;
using detail::Operand;
using detail::checked_view_end;
using detail::infer_matmul_spec;
using detail::shared_buffer;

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

void check_cpu_backend(int backend) {
  bool available;
  switch (backend) {
    case OZAKI_BACKEND_AUTO:
    case OZAKI_BACKEND_CPU_NEON:
      return;
    case OZAKI_BACKEND_OPENBLAS:
      available = ozaki_cpu_openblas_available();
      break;
    case OZAKI_BACKEND_ACCELERATE:
      available = ozaki_cpu_accelerate_available();
      break;
    case OZAKI_BACKEND_CPU_SME_NEON:
      available = ozaki_cpu_sme_neon_available();
      break;
    default:
      throw std::invalid_argument("OzakiFP64Matmul: invalid CPU backend.");
  }
  if (!available) {
    throw std::runtime_error(
        std::string("OzakiFP64Matmul: unavailable CPU backend ") + cpu_backend_name(backend));
  }
}

using CpuGemm = decltype(&ozaki_cpu_neon_dgemm);

CpuGemm cpu_kernel(int backend) noexcept {
  switch (backend) {
    case OZAKI_BACKEND_OPENBLAS:
      return ozaki_cpu_openblas_dgemm;
    case OZAKI_BACKEND_ACCELERATE:
      return ozaki_cpu_accelerate_dgemm;
    case OZAKI_BACKEND_CPU_SME_NEON:
      return ozaki_cpu_sme_neon_dgemm;
    default:
      return ozaki_cpu_neon_dgemm;
  }
}

// MLX schedules work beyond the lifetime of a Python call. The native graph
// owns its own process-lifetime context. Function-local static initialization
// serializes first use and retries if creation throws.
ozaki_metal_ctx_t* metal_context() {
  static auto* ctx = [] {
    char error[1024] = {};
    auto* result = ozaki_metal_create(OZAKI_METAL_TILE_AUTO, error, sizeof(error));
    if (!result) {
      throw std::runtime_error(std::string("OzakiFP64Matmul: ") + error);
    }
    return result;
  }();
  return ctx;
}

struct Product {
  MatmulSpec spec;
  Operand left;
  Operand right;
  int backend = OZAKI_BACKEND_AUTO;
  int cpu = OZAKI_BACKEND_CPU_NEON;
  ozaki_metal_ctx_t* context = nullptr;
  ozaki_metal_gemm_options_t options = {};
  id<MTLBuffer> output = nil;

  void prepare(const mx::array& a, const mx::array& b, const mx::array& out,
               int s, int scale_mode, bool ta, bool tb) {
    id<MTLDevice> device = nil;
    if (backend == OZAKI_BACKEND_METAL) {
      auto* raw = mx::metal::device(mx::Device::gpu).mtl_device();
      device = (__bridge id<MTLDevice>)static_cast<void*>(raw);
      output = shared_buffer(out, device, checked_view_end(out));
      if (!device || !output || out.offset() % sizeof(double)) {
        throw std::runtime_error("OzakiFP64Matmul: output requires aligned shared Metal storage.");
      }
      context = metal_context();
      ozaki_metal_gemm_options_init(&options);
      options.s = s;
      options.scale_mode = scale_mode;
      options.crt_mode = OZAKI_CRT_LIMB16;
      options.backend = OZAKI_BACKEND_METAL;
      options.cpu_fallback_backend = OZAKI_BACKEND_AUTO;
      options.auto_min_flops = 1;
    }
    if (spec.k) {
      cpu = (context || backend == OZAKI_BACKEND_AUTO) ? resolve_mlx_cpu_backend() : backend;
      left.prepare(a, spec, spec.a_rows, spec.a_cols, ta, device);
      right.prepare(b, spec, spec.b_rows, spec.b_cols, tb, device);
    }
  }

  int run_cpu(const double* a, const double* b, double* c) const noexcept {
    const auto multiply = [&](CpuGemm fn) {
      return fn(OZAKI_CPU_ROW_MAJOR, left.trans, right.trans, spec.m, spec.n, spec.k,
                1.0, a, left.ld, b, right.ld, 0.0, c, spec.n);
    };
    const int rc = multiply(cpu_kernel(cpu));
    if (rc && cpu != OZAKI_BACKEND_CPU_NEON && (context || backend == OZAKI_BACKEND_AUTO)) {
      return multiply(ozaki_cpu_neon_dgemm);
    }
    return rc;
  }

  int run_metal(int batch, size_t output_offset) const noexcept {
    ozaki_metal_gemm_info_t info = {};
    return ozaki_metal_dgemm_mtl_buffers(
        context, OZAKI_ROW_MAJOR, left.trans, right.trans, spec.m, spec.n, spec.k,
        1.0, (__bridge void*)left.buffer, left.metal_offset(batch), left.ld,
        (__bridge void*)right.buffer, right.metal_offset(batch), right.ld,
        0.0, (__bridge void*)output, output_offset, spec.n, &options, &info);
  }

  // The MLX worker must neither allocate scratch nor throw through its queue.
  void execute(const mx::array& a, const mx::array& b, mx::array& out) const noexcept {
    const size_t slice = static_cast<size_t>(spec.m) * spec.n;
    const size_t count = slice * spec.batch;
    auto* result = output
        ? reinterpret_cast<double*>(static_cast<uint8_t*>(output.contents) + out.offset())
        : out.data<double>();
    if (!result) {
      std::fprintf(stderr, "OzakiFP64Matmul: missing output storage.\n");
      return;
    }
    if (!spec.k) {
      std::fill_n(result, count, 0.0);
      return;
    }
    const auto* lhs = left.materialize(a, spec);
    const auto* rhs = right.materialize(b, spec);
    if (!lhs || !rhs) {
      std::fill_n(result, count, std::numeric_limits<double>::quiet_NaN());
      std::fprintf(stderr, "OzakiFP64Matmul: input data unavailable for staging.\n");
      return;
    }
    for (int batch = 0; batch < spec.batch; ++batch) {
      const size_t start = batch * slice;
      int rc = 0;
      if (context) {
        rc = run_metal(batch, out.offset() + start * sizeof(double));
      }
      // A rejected non-finite input or exhausted workspace can use the
      // same shared addresses on the CPU. Never retry a failed command.
      if (!context || rc == -1 || rc == -2) {
        rc = run_cpu(lhs + batch * left.batch_stride, rhs + batch * right.batch_stride,
                     result + start);
      }
      if (rc) {
        std::fprintf(stderr, "OzakiFP64Matmul: backend=%s rc=%d batch=%d/%d M=%d N=%d K=%d\n",
                     cpu_backend_name(context ? backend : cpu), rc, batch, spec.batch,
                     spec.m, spec.n, spec.k);
        if (context) {
          std::fill_n(result, count, std::numeric_limits<double>::quiet_NaN());
          return;
        }
        std::fill_n(result + start, slice, std::numeric_limits<double>::quiet_NaN());
      }
    }
  }
};

}  // namespace

OzakiFP64Matmul::OzakiFP64Matmul(
    mx::Stream stream, int s, int scale_mode, bool transpose_a, bool transpose_b, int backend)
    : mx::Primitive(stream),
      s_(s),
      scale_mode_(scale_mode),
      transpose_a_(transpose_a),
      transpose_b_(transpose_b),
      backend_(backend) {
  validate_params(s_, scale_mode_);
  if (backend_ != OZAKI_BACKEND_METAL) {
    check_cpu_backend(backend_);
  }
}

std::vector<mx::Shape> OzakiFP64Matmul::output_shapes(const std::vector<mx::array>& inputs) {
  if (inputs.size() != 2) {
    throw std::invalid_argument("OzakiFP64Matmul: expected two inputs.");
  }
  return {infer_matmul_spec(inputs[0], inputs[1], transpose_a_, transpose_b_).out_shape};
}

bool OzakiFP64Matmul::is_equivalent(const mx::Primitive& other) const {
  const auto* rhs = dynamic_cast<const OzakiFP64Matmul*>(&other);
  return rhs && s_ == rhs->s_ && scale_mode_ == rhs->scale_mode_ &&
         transpose_a_ == rhs->transpose_a_ && transpose_b_ == rhs->transpose_b_ &&
         backend_ == rhs->backend_;
}

void OzakiFP64Matmul::eval_cpu(
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs) {
  if (inputs.size() != 2 || outputs.size() != 1) {
    throw std::invalid_argument("OzakiFP64Matmul: expected two inputs and one output.");
  }
  const auto& a = inputs[0];
  const auto& b = inputs[1];
  auto& out = outputs[0];
  Product product;
  product.backend = backend_;
  product.spec = infer_matmul_spec(a, b, transpose_a_, transpose_b_);
  if (out.shape() != product.spec.out_shape || out.dtype() != product.spec.out_dtype) {
    throw std::invalid_argument("OzakiFP64Matmul: incompatible output layout.");
  }
  out.set_data(mx::allocator::malloc(out.nbytes()));
  if (!out.size()) {
    return;
  }
  @autoreleasepool {
    product.prepare(a, b, out, s_, scale_mode_, transpose_a_, transpose_b_);
  }

  // MLX's CPU encoder orders upstream CPU and GPU fences. Capture the arrays
  // and any staged buffers so they stay alive through synchronous Metal work.
  auto& encoder = mx::cpu::get_command_encoder(stream());
  encoder.set_input_array(a);
  encoder.set_input_array(b);
  encoder.set_output_array(out);
  encoder.dispatch([a, b, out, product = std::move(product)]() mutable noexcept {
    @autoreleasepool {
      product.execute(a, b, out);
    }
  });
}

// Primitive requires this override. Bypassing the CPU fence would let the
// Ozaki command queue read GPU producers before their writes are complete.
void OzakiFP64Matmul::eval_gpu(
    const std::vector<mx::array>&, std::vector<mx::array>&) {
  throw std::logic_error("Schedule Metal work through fp64_matmul and the MLX CPU encoder.");
}


std::vector<mx::array> OzakiFP64Matmul::vjp(
    const std::vector<mx::array>& primals,
    const std::vector<mx::array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<mx::array>&) {
  if (primals.size() != 2 || cotangents.size() != 1) {
    throw std::invalid_argument("OzakiFP64Matmul: expected two primals and one cotangent.");
  }

  const auto& a = primals[0];
  const auto& b = primals[1];
  const auto& dc = cotangents[0];
  const mx::StreamOrDevice target = backend_ == OZAKI_BACKEND_METAL
      ? mx::StreamOrDevice(mx::Device::gpu)
      : mx::StreamOrDevice(stream());
  const auto mul = [&](const mx::array& lhs, const mx::array& rhs, bool ta, bool tb) {
    return fp64_matmul(lhs, rhs, s_, scale_mode_, ta, tb, target, backend_);
  };

  std::vector<mx::array> grads;
  grads.reserve(argnums.size());
  for (int argnum : argnums) {
    // d(op(A)) = dC @ op(B)^T and d(op(B)) = op(A)^T @ dC.
    if (argnum == 0) {
      grads.push_back(transpose_a_ ? mul(b, dc, transpose_b_, true)
                                   : mul(dc, b, false, !transpose_b_));
    } else if (argnum == 1) {
      grads.push_back(transpose_b_ ? mul(dc, a, true, transpose_a_)
                                   : mul(a, dc, !transpose_a_, false));
    } else {
      throw std::invalid_argument("OzakiFP64Matmul: expected argnum 0 or 1.");
    }
  }
  return grads;
}

mx::array fp64_matmul(
    const mx::array& a, const mx::array& b, int s, int scale_mode,
    bool transpose_a, bool transpose_b, mx::StreamOrDevice stream, int backend) {
  const auto spec = infer_matmul_spec(a, b, transpose_a, transpose_b);
  const auto requested = backend == OZAKI_BACKEND_AUTO
      ? mx::to_stream(stream)
      : mx::to_stream(stream, backend == OZAKI_BACKEND_METAL ? mx::Device::gpu : mx::Device::cpu);
  const bool gpu = requested.device.type == mx::Device::gpu;
  if (backend == OZAKI_BACKEND_AUTO && gpu) {
    backend = OZAKI_BACKEND_METAL;
  } else if (gpu != (backend == OZAKI_BACKEND_METAL)) {
    throw std::invalid_argument("OzakiFP64Matmul: incompatible backend and stream.");
  }
  const auto exec = gpu ? mx::default_stream(mx::Device::cpu) : requested;
  return mx::array(
      spec.out_shape, spec.out_dtype,
      std::make_shared<OzakiFP64Matmul>(exec, s, scale_mode, transpose_a, transpose_b, backend),
      {a, b});
}

BackendInfo get_backend_info() {
  BackendInfo info = {};
  info.metal_available = ozaki_metal_is_available();
  info.openblas_available = ozaki_cpu_openblas_available();
  info.accelerate_available = ozaki_cpu_accelerate_available();
  info.auto_cpu_backend = resolve_mlx_cpu_backend();
  info.auto_cpu_backend_name = cpu_backend_name(info.auto_cpu_backend);

  if (info.metal_available) {
    auto* ctx = metal_context();
    char name[256] = {};
    ozaki_metal_device_name(ctx, name, sizeof(name));
    info.device_name = name;
    ozaki_metal_active_tile(ctx, &info.tile_m, &info.tile_n, &info.tile_simdgroups);
    info.max_safe_k_block = ozaki_metal_max_safe_k_block(ctx);
    info.int8_lowbit_exact_gt24 = ozaki_metal_int8_lowbit_exact_gt24(ctx);
  }
  return info;
}

}  // namespace ozaki::mlx_ext

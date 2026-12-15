// Run against the installed MLX SDK and its real Metal allocator.
#import <Foundation/Foundation.h>

#include <climits>
#include <cstdio>
#include <numeric>

#include "mlx/backend/metal/device.h"
#include "mlx/ops.h"
#include "ozaki_mlx_views.h"

namespace mx = mlx::core;
namespace views = ozaki::mlx_ext::detail;

static void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

static void check_views() {
  auto* raw = mx::metal::device(mx::Device::gpu).mtl_device();
  id<MTLDevice> device = (__bridge id<MTLDevice>)static_cast<void*>(raw);
  require(device != nil, "Metal device unavailable");
  std::vector<double> data(64);
  std::iota(data.begin(), data.end(), 0.0);
  mx::array storage(data.begin(), {8, 8}, mx::float64);
  auto a = mx::slice(storage, {1, 2}, {5, 6}, {1, 1}, mx::Device::cpu);
  auto b = mx::slice(storage, {0, 0}, {8, 8}, {2, 2}, mx::Device::cpu);
  a.eval();
  b.eval();

  const auto spec = views::infer_matmul_spec(a, b, false, true);
  views::Operand direct, packed;
  direct.prepare(a, spec, 4, 4, false, device);
  packed.prepare(b, spec, 4, 4, true, device);
  require(!direct.staged && direct.buffer, "direct view was copied");
  require((__bridge void*)direct.buffer == storage.buffer().ptr(), "different shared buffer");
  require(direct.metal_offset(0) == 10 * sizeof(double) && direct.ld == 8, "incorrect byte offset or ld");
  require(direct.materialize(a, spec) == a.data<double>(), "different host address");
  require(!views::shared_buffer(a, device, direct.buffer.length + 1), "accepted excess span");
  require(packed.staged && packed.buffer != direct.buffer, "irregular view required staging");
  require(packed.ld == 4 && packed.trans == OZAKI_TRANS, "invalid staging metadata");
  const double* result = packed.materialize(b, spec);
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      require(result[4 * i + j] == 16 * i + 2 * j, "incorrect staging copy");
    }
  }

  auto column_major = mx::transpose(a, mx::Device::cpu);
  column_major.eval();
  views::Operand transposed;
  transposed.prepare(column_major, spec, 4, 4, false, device);
  require(!transposed.staged && transposed.buffer == direct.buffer, "transpose was copied");
  require(transposed.trans == OZAKI_TRANS && transposed.ld == 8, "invalid direct transpose");

  // A batch of paired words can use a shared buffer with a padded row stride.
  std::vector<uint32_t> shared_words(128);
  std::memcpy(shared_words.data(), data.data(), shared_words.size() * sizeof(uint32_t));
  mx::array backing(shared_words.begin(), {128}, mx::uint32);
  auto batch = mx::as_strided(backing, {2, 4, 4, 2}, {64, 16, 2, 1}, 4, mx::Device::cpu);
  batch.eval();
  const auto batched = views::infer_matmul_spec(batch, batch, false, false);
  views::Operand paired;
  paired.prepare(batch, batched, 4, 4, false, device);
  require(!paired.staged && (__bridge void*)paired.buffer == backing.buffer().ptr(),
          "aligned FP64 pairs were copied");
  require(paired.ld == 8 && paired.metal_offset(1) == 34 * sizeof(double), "invalid paired offset");
  require(paired.materialize(batch, batched)[paired.batch_stride] == 34.0, "invalid batch stride");

  // A pair stream starting one word into a buffer needs 8-byte alignment.
  std::vector<uint32_t> words(33);
  std::memcpy(words.data() + 1, data.data(), 16 * sizeof(double));
  mx::array bits(words.begin(), {33}, mx::uint32);
  auto pairs = mx::as_strided(bits, {4, 4, 2}, {8, 2, 1}, 1, mx::Device::cpu);
  pairs.eval();
  const auto pair_spec = views::infer_matmul_spec(pairs, pairs, false, false);
  views::Operand unaligned;
  unaligned.prepare(pairs, pair_spec, 4, 4, false, device);
  require(unaligned.staged, "unaligned pair stream passed as FP64");
  require(!std::memcmp(unaligned.materialize(pairs, pair_spec), data.data(), 16 * sizeof(double)),
          "staging changed IEEE-754 words");

  try {
    views::tensor_bytes(INT_MAX, INT_MAX, INT_MAX);
    throw std::runtime_error("accepted overflowing tensor shape");
  } catch (const std::overflow_error&) {
    // The shape is rejected before allocating or indexing memory.
  }
}

int main() {
  @autoreleasepool {
    try {
      check_views();
    } catch (const std::exception& error) {
      std::fprintf(stderr, "%s\n", error.what());
      return 1;
    }
    return 0;
  }
}

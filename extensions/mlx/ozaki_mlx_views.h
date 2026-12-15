#ifndef OZAKI_MLX_VIEWS_H
#define OZAKI_MLX_VIEWS_H

#import <Metal/Metal.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mlx/array.h"
#include "ozaki_metal.h"

namespace ozaki::mlx_ext::detail {

namespace mx = mlx::core;

inline constexpr int kInt32Max = std::numeric_limits<int>::max();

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

// MLX dimensions are signed 32-bit values. Their product may exceed size_t.
inline size_t tensor_bytes(int batch, int rows, int cols) {
  const __int128 bytes = static_cast<__int128>(batch) * rows * cols * sizeof(double);
  if (bytes < 0 || bytes > std::numeric_limits<int64_t>::max()) {
    throw std::overflow_error("OzakiFP64Matmul: tensor size exceeds addressable storage.");
  }
  return static_cast<size_t>(bytes);
}

inline MatmulSpec infer_matmul_spec(
    const mx::array& a,
    const mx::array& b,
    bool transpose_a,
    bool transpose_b) {
  const bool pair = a.dtype() == mx::uint32;
  if (a.dtype() != b.dtype() || (!pair && a.dtype() != mx::float64)) {
    throw std::invalid_argument("OzakiFP64Matmul: expected two float64 or two uint32 pair arrays.");
  }
  const size_t matrix_rank = pair ? 3 : 2;
  const bool batched = a.ndim() == matrix_rank + 1;
  if (a.ndim() != b.ndim() || (!batched && a.ndim() != matrix_rank)) {
    throw std::invalid_argument("OzakiFP64Matmul: expected matrices or matching batches.");
  }
  if (pair && (a.shape().back() != 2 || b.shape().back() != 2)) {
    throw std::invalid_argument("OzakiFP64Matmul: uint32 inputs require a trailing pair dimension.");
  }
  if (batched && a.shape(0) != b.shape(0)) {
    throw std::invalid_argument("OzakiFP64Matmul: mismatched batch dimensions.");
  }
  const int axis = batched ? 1 : 0;
  const int batch = batched ? a.shape(0) : 1;
  const int ar = a.shape(axis), ac = a.shape(axis + 1);
  const int br = b.shape(axis), bc = b.shape(axis + 1);
  const int m = transpose_a ? ac : ar;
  const int n = transpose_b ? br : bc;
  const int k = transpose_a ? ar : ac;
  if (k != (transpose_b ? bc : br)) {
    throw std::invalid_argument("OzakiFP64Matmul: incompatible contraction dimensions.");
  }
  if (batch < 0 || m < 0 || n < 0 || k < 0) {
    throw std::invalid_argument("OzakiFP64Matmul: dimensions must be nonnegative.");
  }
  tensor_bytes(batch, m, n);
  mx::Shape shape;
  if (batched) {
    shape.push_back(batch);
  }
  shape.push_back(m);
  shape.push_back(n);
  if (pair) {
    shape.push_back(2);
  }
  return {pair, batched, batch, m, n, k, ar, ac, br, bc, std::move(shape), a.dtype()};
}

// MLX strides are in elements and offsets are in bytes. Check both ends of
// every active slice before either a direct BLAS view or a strided copy.
// This also covers negative strides, broadcast axes and disjoint bit pairs.
inline size_t checked_view_end(const mx::array& arr) {
  __int128 lo = arr.offset();
  __int128 hi = lo + arr.itemsize();
  for (size_t i = 0; i < arr.ndim(); ++i) {
    const __int128 extent = arr.shape()[i] - 1;
    const __int128 delta = extent * arr.strides()[i] * arr.itemsize();
    if (delta < 0) {
      lo += delta;
    } else {
      hi += delta;
    }
  }
  if (!arr.data_size() || !arr.buffer().ptr() || lo < 0 || hi > arr.buffer_size() ||
      hi > std::numeric_limits<int64_t>::max() || arr.offset() % arr.itemsize()) {
    throw std::invalid_argument("OzakiFP64Matmul: input view lies outside aligned storage.");
  }
  return static_cast<size_t>(hi);
}

// The Metal allocator owns the MTLBuffer. Keep the MLX arrays alive until
// the CPU encoder task has consumed both handles. Never wire extra pages.
inline id<MTLBuffer> shared_buffer(const mx::array& arr, id<MTLDevice> device, size_t end) {
  id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)arr.buffer().ptr();
  if (!buffer || buffer.storageMode != MTLStorageModeShared || !buffer.contents ||
      buffer.device != device || end > buffer.length) {
    return nil;
  }
  return buffer;
}

struct Operand {
  int rows = 0;
  int cols = 0;
  int ld = 1;
  ozaki_transpose_t trans = OZAKI_NO_TRANS;
  size_t offset = 0;       // bytes within a shared Metal buffer
  size_t batch_stride = 0; // in binary64 elements
  bool staged = false;
  id<MTLBuffer> buffer = nil;
  std::shared_ptr<std::vector<double>> scratch;

  bool direct_layout(const mx::array& arr, const MatmulSpec& spec, bool transpose) {
    const auto& strides = arr.strides();
    const int axis = spec.is_batched ? 1 : 0;
    const int words = spec.is_u32_pair ? 2 : 1;
    const int64_t row = strides[axis], col = strides[axis + 1];
    const int64_t batch = spec.batch > 1 ? strides[0] : 0;
    if (arr.offset() % sizeof(double) || (spec.is_u32_pair && strides.back() != 1) ||
        row < 0 || col < 0 || batch < 0 || row % words || col % words || batch % words) {
      return false;
    }
    const int64_t sr = row / words, sc = col / words;
    const bool row_major = (cols == 1 || sc == 1) && (rows == 1 || sr >= cols);
    const bool col_major = (rows == 1 || sr == 1) && (cols == 1 || sc >= rows);
    if (row_major && (rows == 1 || sr <= kInt32Max)) {
      ld = rows == 1 ? cols : static_cast<int>(sr);
    } else if (col_major && (cols == 1 || sc <= kInt32Max)) {
      ld = cols == 1 ? rows : static_cast<int>(sc);
      transpose = !transpose;
    } else {
      return false;
    }
    trans = transpose ? OZAKI_TRANS : OZAKI_NO_TRANS;
    batch_stride = static_cast<size_t>(batch / words);
    offset = static_cast<size_t>(arr.offset());
    return true;
  }

  // Inspect metadata and allocate storage before enqueueing the task.
  // Upstream input contents may still be in flight at this point.
  void prepare(const mx::array& arr, const MatmulSpec& spec, int r, int c,
               bool transpose, id<MTLDevice> device) {
    rows = r;
    cols = c;
    const size_t end = checked_view_end(arr);
    if (direct_layout(arr, spec, transpose)) {
      if (!device) {
        return;
      }
      buffer = shared_buffer(arr, device, end);
      if (buffer) {
        return;
      }
    }

    staged = true;
    ld = cols;
    trans = transpose ? OZAKI_TRANS : OZAKI_NO_TRANS;
    offset = 0;
    const size_t bytes = tensor_bytes(spec.batch, rows, cols);
    batch_stride = static_cast<size_t>(rows) * cols;
    if (!device) {
      scratch = std::make_shared<std::vector<double>>(bytes / sizeof(double));
    } else {
      if (bytes > device.maxBufferLength) {
        throw std::runtime_error("OzakiFP64Matmul: staging exceeds Metal maxBufferLength.");
      }
      buffer = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      if (!buffer) {
        throw std::runtime_error("OzakiFP64Matmul: failed to allocate shared staging storage.");
      }
    }
  }

  // Only the encoder task may read input bytes. The common BLAS case keeps
  // the original address, including the exact offset of a sliced array.
  const double* materialize(const mx::array& arr, const MatmulSpec& spec) const noexcept {
    if (!staged && buffer) {
      return reinterpret_cast<const double*>(static_cast<const uint8_t*>(buffer.contents) + offset);
    }
    auto* base = static_cast<const uint8_t*>(arr.buffer().raw_ptr());
    if (!base) {
      return nullptr;
    }
    const auto* src = base + arr.offset();
    if (!staged) {
      return reinterpret_cast<const double*>(src);
    }

    auto* dst = scratch ? scratch->data() : static_cast<double*>(buffer.contents);
    const auto& strides = arr.strides();
    const int axis = spec.is_batched ? 1 : 0;
    const int64_t sb = spec.is_batched ? strides[0] : 0;
    const int64_t sr = strides[axis], sc = strides[axis + 1];
    const int64_t pair_stride = strides.back();
    for (int bi = 0; bi < spec.batch; ++bi) {
      for (int i = 0; i < rows; ++i) {
        const int64_t start = bi * sb + i * sr;
        for (int j = 0; j < cols; ++j) {
          const int64_t index = start + j * sc;
          if (spec.is_u32_pair) {
            const auto* words = reinterpret_cast<const uint32_t*>(src);
            const uint32_t pair[] = {words[index], words[index + pair_stride]};
            std::memcpy(dst++, pair, sizeof(double));
          } else {
            *dst++ = reinterpret_cast<const double*>(src)[index];
          }
        }
      }
    }
    return scratch ? scratch->data() : static_cast<const double*>(buffer.contents);
  }

  size_t metal_offset(int batch) const noexcept {
    return offset + batch * batch_stride * sizeof(double);
  }
};


}  // namespace ozaki::mlx_ext::detail

#endif  // OZAKI_MLX_VIEWS_H

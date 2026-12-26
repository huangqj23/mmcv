// Copyright(c) OpenMMLab.All rights reserved.
#include <ATen/Parallel.h>

#include <algorithm>

#include "pytorch_cpp_helper.hpp"

// Like torch.max / torch.min, these return NaN when either value is NaN.
template <typename T>
static inline T nan_max(T a, T b) {
  return (a > b || a != a) ? a : b;
}

template <typename T>
static inline T nan_min(T a, T b) {
  return (a < b || a != a) ? a : b;
}

// Goes over the pairs of boxes once, without the (rows, cols, 2) temporaries
// that tensor operations would need.
template <typename T>
static void bbox_overlaps_cpu_kernel(const Tensor &boxes1, const Tensor &boxes2,
                                     Tensor &ious, const bool iof,
                                     const bool aligned, const T offset) {
  const int64_t rows = boxes1.size(0), cols = boxes2.size(0);
  // boxes2 as four rows x1, y1, x2, y2, so that the loop over it vectorizes
  const Tensor boxes2_t = boxes2.t().contiguous();
  const T *a = boxes1.data_ptr<T>();
  const T *bx1 = boxes2_t.data_ptr<T>();
  const T *by1 = bx1 + cols, *bx2 = by1 + cols, *by2 = bx2 + cols;
  T *out = ious.data_ptr<T>();

  // overlaps of one box with boxes2[begin:end]
  const auto one_box = [=](const T *box, int64_t begin, int64_t end, T *row) {
    const T x1 = box[0], y1 = box[1], x2 = box[2], y2 = box[3];
    const T area1 = (x2 - x1 + offset) * (y2 - y1 + offset);
    for (int64_t j = begin; j < end; j++) {
      const T w = nan_max(nan_min(x2, bx2[j]) - nan_max(x1, bx1[j]) + offset,
                          static_cast<T>(0));
      const T h = nan_max(nan_min(y2, by2[j]) - nan_max(y1, by1[j]) + offset,
                          static_cast<T>(0));
      const T overlap = w * h;
      const T area2 = (bx2[j] - bx1[j] + offset) * (by2[j] - by1[j] + offset);
      const T base = iof ? area1 : area1 + area2 - overlap;
      // boxes without an area do not overlap: 0 instead of 0 / 0
      row[j] = base == 0 ? static_cast<T>(0) : overlap / base;
    }
  };

  const int64_t pairs_per_row = aligned ? 1 : cols;
  const int64_t grain = std::max<int64_t>(
      1, at::internal::GRAIN_SIZE / std::max<int64_t>(1, pairs_per_row));
  at::parallel_for(0, rows, grain, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; i++) {
      if (aligned) {
        one_box(a + i * 4, i, i + 1, out);
      } else {
        one_box(a + i * 4, 0, cols, out + i * cols);
      }
    }
  });
}

void bbox_overlaps_cpu(const Tensor boxes1, const Tensor boxes2, Tensor ious,
                       const int mode, const bool aligned, const int offset) {
  // Float and double are computed as they are, any other type in float: the
  // area of a box soon exceeds the range of half.
  const auto dtype =
      boxes1.scalar_type() == at::kDouble ? at::kDouble : at::kFloat;
  const Tensor b1 = boxes1.to(dtype), b2 = boxes2.to(dtype);
  Tensor out = ious.scalar_type() == dtype
                   ? ious
                   : at::empty(ious.sizes(), ious.options().dtype(dtype));
  AT_DISPATCH_FLOATING_TYPES(dtype, "bbox_overlaps_cpu", [&] {
    bbox_overlaps_cpu_kernel<scalar_t>(b1, b2, out, mode == 1, aligned,
                                       static_cast<scalar_t>(offset));
  });
  if (!out.is_same(ious)) ious.copy_(out);
}

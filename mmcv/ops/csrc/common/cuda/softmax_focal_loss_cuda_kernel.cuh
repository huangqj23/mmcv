// Copyright (c) OpenMMLab. All rights reserved
#ifndef SOFTMAX_FOCAL_LOSS_CUDA_KERNEL_CUH
#define SOFTMAX_FOCAL_LOSS_CUDA_KERNEL_CUH

#include <float.h>
#include <type_traits>

#include "pytorch_cuda_helper.hpp"

template <typename T>
__global__ void softmax_focal_loss_forward_cuda_kernel(
    const int nthreads, const T* softmax, const int64_t* target,
    const T* weight, T* output, const T gamma, const T alpha,
    const int num_classes) {
  using acc_t =
      typename std::conditional<std::is_same<T, double>::value, double,
                                float>::type;
  const acc_t g = static_cast<acc_t>(gamma);
  const acc_t a = static_cast<acc_t>(alpha);
  const acc_t eps = static_cast<acc_t>(FLT_MIN);
  CUDA_1D_KERNEL_LOOP(index, nthreads) {
    int64_t label = target[index];
    acc_t pred = static_cast<acc_t>(softmax[index * num_classes + label]);
    acc_t val = acc_t(0);

    if (label >= 0) {
      acc_t pred_safe = pred > eps ? pred : eps;
      val = -a * pow(acc_t(1) - pred, g) * log(pred_safe);
    }
    if (weight != NULL) {
      val *= static_cast<acc_t>(weight[label]);
    }
    output[index] = static_cast<T>(val);
  }
}

template <typename T>
__global__ void softmax_focal_loss_backward_cuda1_kernel(
    const int nthreads, const T* softmax, const int64_t* target,
    const T* weight, T* buff, const T gamma, const T alpha,
    const int num_classes) {
  using acc_t =
      typename std::conditional<std::is_same<T, double>::value, double,
                                float>::type;
  const acc_t g = static_cast<acc_t>(gamma);
  const acc_t a = static_cast<acc_t>(alpha);
  const acc_t eps = static_cast<acc_t>(FLT_MIN);
  CUDA_1D_KERNEL_LOOP(index, nthreads) {
    int64_t label = target[index];
    acc_t pred = static_cast<acc_t>(softmax[index * num_classes + label]);
    acc_t val = acc_t(0);

    if (label >= 0) {
      acc_t pred_safe = pred > eps ? pred : eps;
      acc_t term1 = -pow(acc_t(1) - pred, g);
      // Avoid 0 * inf = NaN when gamma == 0 and pred == 1 (or 0 < gamma < 1
      // and pred == 1, where lim_{p->1} (1 - p)^(g - 1) * p * log(p) = 0).
      acc_t term2 = (g == acc_t(0) || pred >= acc_t(1))
                        ? acc_t(0)
                        : g * pow(acc_t(1) - pred, g - acc_t(1)) * pred *
                              log(pred_safe);
      val = a * (term1 + term2);
    }
    if (weight != NULL) {
      val *= static_cast<acc_t>(weight[label]);
    }
    buff[index] = static_cast<T>(val);
  }
}

template <typename T>
__global__ void softmax_focal_loss_backward_cuda2_kernel(
    const int nthreads, const T* softmax, const int64_t* target, const T* buff,
    T* grad_input, const int num_classes) {
  CUDA_1D_KERNEL_LOOP(index, nthreads) {
    int n = index / num_classes;
    int c = index % num_classes;
    int64_t label = target[n];

    if (label >= 0) {
      T flag = (label == c ? (T)1. : (T)0.);
      grad_input[index] = buff[n] * (flag - softmax[index]);
    } else {
      grad_input[index] = 0;
    }
  }
}

#endif  // SOFTMAX_FOCAL_LOSS_CUDA_KERNEL_CUH

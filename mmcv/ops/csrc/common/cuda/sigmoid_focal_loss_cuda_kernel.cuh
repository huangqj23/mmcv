// Copyright (c) OpenMMLab. All rights reserved
#ifndef SIGMOID_FOCAL_LOSS_CUDA_KERNEL_CUH
#define SIGMOID_FOCAL_LOSS_CUDA_KERNEL_CUH

#include <float.h>
#include <type_traits>

#include "pytorch_cuda_helper.hpp"

template <typename T>
__global__ void sigmoid_focal_loss_forward_cuda_kernel(
    const int nthreads, const T* input, const int64_t* target, const T* weight,
    T* output, const T gamma, const T alpha, const int num_classes) {
  using acc_t =
      typename std::conditional<std::is_same<T, double>::value, double,
                                float>::type;
  const acc_t g = static_cast<acc_t>(gamma);
  const acc_t a = static_cast<acc_t>(alpha);
  const acc_t eps = static_cast<acc_t>(FLT_MIN);
  CUDA_1D_KERNEL_LOOP(index, nthreads) {
    int n = index / num_classes;
    int c = index % num_classes;
    int64_t t = target[n];

    acc_t x = static_cast<acc_t>(input[index]);
    acc_t p = acc_t(1) / (acc_t(1) + exp(-x));

    // Branch on t == c so an underflowed p (or 1 - p) on the inactive branch
    // cannot produce 0 * (-inf) = NaN.
    acc_t val;
    if (t == c) {
      acc_t p_safe = p > eps ? p : eps;
      val = -a * pow(acc_t(1) - p, g) * log(p_safe);
    } else {
      acc_t q = acc_t(1) - p;
      acc_t q_safe = q > eps ? q : eps;
      val = -(acc_t(1) - a) * pow(p, g) * log(q_safe);
    }
    if (weight != NULL) {
      val *= static_cast<acc_t>(weight[t]);
    }
    output[index] = static_cast<T>(val);
  }
}

template <typename T>
__global__ void sigmoid_focal_loss_backward_cuda_kernel(
    const int nthreads, const T* input, const int64_t* target, const T* weight,
    T* grad_input, const T gamma, const T alpha, const int num_classes) {
  using acc_t =
      typename std::conditional<std::is_same<T, double>::value, double,
                                float>::type;
  const acc_t g = static_cast<acc_t>(gamma);
  const acc_t a = static_cast<acc_t>(alpha);
  const acc_t eps = static_cast<acc_t>(FLT_MIN);
  CUDA_1D_KERNEL_LOOP(index, nthreads) {
    int n = index / num_classes;
    int c = index % num_classes;
    int64_t t = target[n];

    acc_t x = static_cast<acc_t>(input[index]);
    acc_t p = acc_t(1) / (acc_t(1) + exp(-x));

    acc_t val;
    if (t == c) {
      acc_t p_safe = p > eps ? p : eps;
      acc_t term_p =
          pow(acc_t(1) - p, g) * (acc_t(1) - p - (g * p * log(p_safe)));
      val = -a * term_p;
    } else {
      acc_t q = acc_t(1) - p;
      acc_t q_safe = q > eps ? q : eps;
      acc_t term_n = pow(p, g) * (g * q * log(q_safe) - p);
      val = -(acc_t(1) - a) * term_n;
    }
    if (weight != NULL) {
      val *= static_cast<acc_t>(weight[t]);
    }
    grad_input[index] = static_cast<T>(val);
  }
}

#endif  // SIGMOID_FOCAL_LOSS_CUDA_KERNEL_CUH

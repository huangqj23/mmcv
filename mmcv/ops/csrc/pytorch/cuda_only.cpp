// Copyright (c) OpenMMLab. All rights reserved
#include "pytorch_cpp_helper.hpp"

// The CPU entry of the ops that only have a CUDA kernel. Without it, CPU
// tensors give the dispatcher's generic "Could not run ..." error.
static void no_cpu_kernel(const c10::OperatorHandle &op,
                          torch::jit::Stack * /* stack */) {
#ifdef MMCV_WITH_CUDA
  TORCH_CHECK_NOT_IMPLEMENTED(
      false, op.schema().name(),
      " only has a CUDA kernel, but it got CPU tensors. Move the inputs to a "
      "GPU.");
#else
  TORCH_CHECK_NOT_IMPLEMENTED(
      false, op.schema().name(),
      " only has a CUDA kernel, and this mmcv was built without CUDA. Install "
      "a CUDA wheel, or build mmcv with a CUDA version of torch "
      "(FORCE_CUDA=1 on a machine without a GPU).");
#endif
}

TORCH_LIBRARY_IMPL(mmcv, CPU, m) {
  for (const char *name :
       {"carafe_forward", "carafe_backward", "carafe_naive_forward",
        "carafe_naive_backward", "deform_roi_pool_forward",
        "deform_roi_pool_backward", "masked_im2col_forward",
        "masked_col2im_forward", "ms_deform_attn_forward",
        "ms_deform_attn_backward", "roi_pool_forward", "roi_pool_backward",
        "sigmoid_focal_loss_forward", "sigmoid_focal_loss_backward",
        "softmax_focal_loss_forward", "softmax_focal_loss_backward",
        "sync_bn_forward_mean", "sync_bn_forward_var", "sync_bn_forward_output",
        "sync_bn_backward_param", "sync_bn_backward_data"}) {
    m.impl(name, torch::CppFunction::makeFromBoxedFunction<&no_cpu_kernel>());
  }
}

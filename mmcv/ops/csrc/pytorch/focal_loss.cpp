// Copyright (c) OpenMMLab. All rights reserved
#include "pytorch_cpp_helper.hpp"

#ifdef MMCV_WITH_CUDA
void SigmoidFocalLossForwardCUDAKernelLauncher(Tensor input, Tensor target,
                                               Tensor weight, Tensor output,
                                               const float gamma,
                                               const float alpha);

void SigmoidFocalLossBackwardCUDAKernelLauncher(Tensor input, Tensor target,
                                                Tensor weight,
                                                Tensor grad_input,
                                                const float gamma,
                                                const float alpha);

void SoftmaxFocalLossForwardCUDAKernelLauncher(Tensor softmax, Tensor target,
                                               Tensor weight, Tensor output,
                                               const float gamma,
                                               const float alpha);

void SoftmaxFocalLossBackwardCUDAKernelLauncher(Tensor softmax, Tensor target,
                                                Tensor weight, Tensor buff,
                                                Tensor grad_input,
                                                const float gamma,
                                                const float alpha);

// Without class weights the kernels get an empty tensor (a null pointer).
static Tensor weight_or_empty(const std::optional<Tensor> &weight,
                              const Tensor &input) {
  return weight.has_value() ? weight->contiguous()
                            : at::empty({0}, input.options());
}

// The labels are checked on the device, so that nothing waits for the GPU: a
// label above the range fails an assertion there (CUDA reports a device-side
// assert) instead of being read out of bounds.
//
// Sigmoid: labels 0 .. num_classes - 1 are classes; num_classes, like any
// negative label, is background (every class negative). The kernels scale the
// loss of sample n by weight[target[n]], so with class weights there is one
// more weight, 1, for background, and negative labels are moved onto it.
static Tensor sigmoid_target(const Tensor &target, int64_t num_classes,
                             bool weighted) {
  at::_assert_async((target <= num_classes).all());
  return weighted ? target.masked_fill(target < 0, num_classes) : target;
}

static Tensor sigmoid_weight_or_empty(const std::optional<Tensor> &weight,
                                      const Tensor &input) {
  if (!weight.has_value()) return at::empty({0}, input.options());
  return at::cat({weight->contiguous(), at::ones({1}, weight->options())});
}

// Softmax: labels 0 .. num_classes - 1; a negative label marks a sample to
// ignore (loss and gradient 0). The kernels read softmax[label] and
// weight[label] before they look at the sign, so such samples get label 0
// there, and their results are zeroed afterwards.
static Tensor softmax_target(const Tensor &target, int64_t num_classes) {
  at::_assert_async((target < num_classes).all());
  return target.clamp_min(0);
}

// Element-wise loss, shape (N, C); the caller reduces it.
Tensor sigmoid_focal_loss_forward(const Tensor &input_, const Tensor &target_,
                                  const std::optional<Tensor> &weight_,
                                  double gamma, double alpha) {
  CHECK_SAME_DEVICE(input_, target_);
  CHECK_SAME_DEVICE_OPT(input_, weight_);
  at::DeviceGuard guard(input_.device());
  const Tensor input = input_.contiguous(), target = target_.contiguous();
  Tensor output = at::zeros_like(input);
  if (input.numel() == 0) return output;  // a launch needs a non-empty grid
  SigmoidFocalLossForwardCUDAKernelLauncher(
      input, sigmoid_target(target, input.size(1), weight_.has_value()),
      sigmoid_weight_or_empty(weight_, input), output, gamma, alpha);
  return output;
}

// d loss[i, j] / d input[i, j], shape (N, C)
Tensor sigmoid_focal_loss_backward(const Tensor &input_, const Tensor &target_,
                                   const std::optional<Tensor> &weight_,
                                   double gamma, double alpha) {
  CHECK_SAME_DEVICE(input_, target_);
  CHECK_SAME_DEVICE_OPT(input_, weight_);
  at::DeviceGuard guard(input_.device());
  const Tensor input = input_.contiguous(), target = target_.contiguous();
  Tensor grad_input = at::zeros_like(input);
  if (input.numel() == 0) return grad_input;
  SigmoidFocalLossBackwardCUDAKernelLauncher(
      input, sigmoid_target(target, input.size(1), weight_.has_value()),
      sigmoid_weight_or_empty(weight_, input), grad_input, gamma, alpha);
  return grad_input;
}

// Per-sample loss, shape (N,), and the softmax of the logits, which the
// backward needs. The softmax is computed with the same steps as before the
// op was registered, so results are unchanged.
std::tuple<Tensor, Tensor> softmax_focal_loss_forward(
    const Tensor &input_, const Tensor &target_,
    const std::optional<Tensor> &weight_, double gamma, double alpha) {
  CHECK_SAME_DEVICE(input_, target_);
  CHECK_SAME_DEVICE_OPT(input_, weight_);
  at::DeviceGuard guard(input_.device());
  const Tensor input = input_.contiguous(), target = target_.contiguous(),
               weight = weight_or_empty(weight_, input);
  Tensor output = at::zeros({input.size(0)}, input.options());
  if (input.numel() == 0) return {output, at::empty_like(input)};
  const Tensor channel_stats = std::get<0>(input.max(1));
  Tensor softmax = (input - channel_stats.unsqueeze(1).expand_as(input)).exp();
  softmax /= softmax.sum(1).unsqueeze(1).expand_as(input);
  // Under torch.autocast(float16), exp() promotes softmax to float32 while
  // output and weight stay float16. Keep softmax in input's dtype.
  if (softmax.scalar_type() != input.scalar_type()) {
    softmax = softmax.to(input.scalar_type());
  }
  SoftmaxFocalLossForwardCUDAKernelLauncher(
      softmax, softmax_target(target, input.size(1)), weight, output, gamma,
      alpha);
  output.masked_fill_(target < 0, 0);
  return {output, softmax};
}

// d loss[i] / d input[i, j] from the forward's softmax, shape (N, C)
Tensor softmax_focal_loss_backward(const Tensor &softmax_,
                                   const Tensor &target_,
                                   const std::optional<Tensor> &weight_,
                                   double gamma, double alpha) {
  CHECK_SAME_DEVICE(softmax_, target_);
  CHECK_SAME_DEVICE_OPT(softmax_, weight_);
  at::DeviceGuard guard(softmax_.device());
  const Tensor softmax = softmax_.contiguous(), target = target_.contiguous(),
               weight = weight_or_empty(weight_, softmax);
  Tensor grad_input = at::zeros_like(softmax);
  if (softmax.numel() == 0) return grad_input;
  Tensor buff = at::zeros({softmax.size(0)}, softmax.options());
  SoftmaxFocalLossBackwardCUDAKernelLauncher(
      softmax, softmax_target(target, softmax.size(1)), weight, buff,
      grad_input, gamma, alpha);
  grad_input.masked_fill_((target < 0).unsqueeze(1), 0);
  return grad_input;
}

TORCH_LIBRARY_IMPL(mmcv, CUDA, m) {
  m.impl("sigmoid_focal_loss_forward", TORCH_FN(sigmoid_focal_loss_forward));
  m.impl("sigmoid_focal_loss_backward", TORCH_FN(sigmoid_focal_loss_backward));
  m.impl("softmax_focal_loss_forward", TORCH_FN(softmax_focal_loss_forward));
  m.impl("softmax_focal_loss_backward", TORCH_FN(softmax_focal_loss_backward));
}
#endif

TORCH_LIBRARY_FRAGMENT(mmcv, m) {
  m.def(
      "sigmoid_focal_loss_forward(Tensor input, Tensor target, Tensor? weight, "
      "float gamma, float alpha) -> Tensor");
  m.def(
      "sigmoid_focal_loss_backward(Tensor input, Tensor target, "
      "Tensor? weight, float gamma, float alpha) -> Tensor");
  m.def(
      "softmax_focal_loss_forward(Tensor input, Tensor target, Tensor? weight, "
      "float gamma, float alpha) -> (Tensor, Tensor)");
  m.def(
      "softmax_focal_loss_backward(Tensor softmax, Tensor target, "
      "Tensor? weight, float gamma, float alpha) -> Tensor");
}

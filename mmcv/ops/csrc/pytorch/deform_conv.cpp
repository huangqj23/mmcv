// Copyright (c) OpenMMLab. All rights reserved
#include "pytorch_cpp_helper.hpp"

// im2col / col2im kernels: cpu/deform_conv.cpp and cuda/deform_conv_cuda.cu
#define DEFORMABLE_IM2COL_ARGS(first, last)                                   \
  Tensor first, Tensor data_offset, const int channels, const int height,     \
      const int width, const int ksize_h, const int ksize_w, const int pad_h, \
      const int pad_w, const int stride_h, const int stride_w,                \
      const int dilation_h, const int dilation_w, const int parallel_imgs,    \
      const int deformable_group, Tensor last

void deformable_im2col_cpu(DEFORMABLE_IM2COL_ARGS(data_im, data_col));
void deformable_col2im_cpu(DEFORMABLE_IM2COL_ARGS(data_col, grad_im));
void deformable_col2im_coord_cpu(
    Tensor data_col, Tensor data_im, Tensor data_offset, const int channels,
    const int height, const int width, const int ksize_h, const int ksize_w,
    const int pad_h, const int pad_w, const int stride_h, const int stride_w,
    const int dilation_h, const int dilation_w, const int parallel_imgs,
    const int deformable_group, Tensor grad_offset);
#ifdef MMCV_WITH_CUDA
void deformable_im2col_cuda(DEFORMABLE_IM2COL_ARGS(data_im, data_col));
void deformable_col2im_cuda(DEFORMABLE_IM2COL_ARGS(data_col, grad_im));
void deformable_col2im_coord_cuda(
    Tensor data_col, Tensor data_im, Tensor data_offset, const int channels,
    const int height, const int width, const int ksize_h, const int ksize_w,
    const int pad_h, const int pad_w, const int stride_h, const int stride_w,
    const int dilation_h, const int dilation_w, const int parallel_imgs,
    const int deformable_group, Tensor grad_offset);
#endif

static void deformable_im2col_impl(DEFORMABLE_IM2COL_ARGS(data_im, data_col)) {
  if (data_im.is_cuda()) {
    MMCV_CUDA_ONLY(deformable_im2col_cuda(
                       data_im, data_offset, channels, height, width, ksize_h,
                       ksize_w, pad_h, pad_w, stride_h, stride_w, dilation_h,
                       dilation_w, parallel_imgs, deformable_group, data_col);
                   return;);
  }
  deformable_im2col_cpu(data_im, data_offset, channels, height, width, ksize_h,
                        ksize_w, pad_h, pad_w, stride_h, stride_w, dilation_h,
                        dilation_w, parallel_imgs, deformable_group, data_col);
}

static void deformable_col2im_impl(DEFORMABLE_IM2COL_ARGS(data_col, grad_im)) {
  if (data_col.is_cuda()) {
    MMCV_CUDA_ONLY(deformable_col2im_cuda(
                       data_col, data_offset, channels, height, width, ksize_h,
                       ksize_w, pad_h, pad_w, stride_h, stride_w, dilation_h,
                       dilation_w, parallel_imgs, deformable_group, grad_im);
                   return;);
  }
  deformable_col2im_cpu(data_col, data_offset, channels, height, width, ksize_h,
                        ksize_w, pad_h, pad_w, stride_h, stride_w, dilation_h,
                        dilation_w, parallel_imgs, deformable_group, grad_im);
}

static void deformable_col2im_coord_impl(
    Tensor data_col, Tensor data_im, Tensor data_offset, const int channels,
    const int height, const int width, const int ksize_h, const int ksize_w,
    const int pad_h, const int pad_w, const int stride_h, const int stride_w,
    const int dilation_h, const int dilation_w, const int parallel_imgs,
    const int deformable_group, Tensor grad_offset) {
  if (data_col.is_cuda()) {
    MMCV_CUDA_ONLY(deformable_col2im_coord_cuda(
                       data_col, data_im, data_offset, channels, height, width,
                       ksize_h, ksize_w, pad_h, pad_w, stride_h, stride_w,
                       dilation_h, dilation_w, parallel_imgs, deformable_group,
                       grad_offset);
                   return;);
  }
  deformable_col2im_coord_cpu(data_col, data_im, data_offset, channels, height,
                              width, ksize_h, ksize_w, pad_h, pad_w, stride_h,
                              stride_w, dilation_h, dilation_w, parallel_imgs,
                              deformable_group, grad_offset);
}

void deform_conv_shape_check(at::Tensor input, at::Tensor offset,
                             at::Tensor *gradOutput, at::Tensor weight, int kH,
                             int kW, int dH, int dW, int padH, int padW,
                             int dilationH, int dilationW, int group,
                             int deformable_group) {
  TORCH_CHECK(weight.ndimension() == 4,
              "4D weight tensor (nOutputPlane,nInputPlane,kH,kW) expected, but "
              "got ",
              weight.ndimension(), "D");

  TORCH_CHECK(weight.is_contiguous(), "weight tensor has to be contiguous");

  TORCH_CHECK(kW > 0 && kH > 0,
              "kernel size should be greater than zero, but got kH: ", kH,
              " kW: ", kW);

  TORCH_CHECK((weight.size(2) == kH && weight.size(3) == kW),
              "kernel size should be consistent with weight, but got kH: ", kH,
              " kW: ", kW, " weight.size(2): ", weight.size(2),
              " weight.size(3): ", weight.size(3));

  TORCH_CHECK(dW > 0 && dH > 0,
              "stride should be greater than zero, but got dH: ", dH,
              " dW: ", dW);

  TORCH_CHECK(dilationW > 0 && dilationH > 0,
              "dilation should be greater than 0, but got dilationH: ",
              dilationH, " dilationW: ", dilationW);

  TORCH_CHECK(group > 0 && deformable_group > 0,
              "group and deformable_group must be > 0, got group: ", group,
              ", deformable_group: ", deformable_group);

  int ndim = input.ndimension();
  int dimf = 0;
  int dimh = 1;
  int dimw = 2;

  if (ndim == 4) {
    dimf++;
    dimh++;
    dimw++;
  }

  TORCH_CHECK(ndim == 3 || ndim == 4, "3D or 4D input tensor expected but got ",
              ndim, "D");

  long nInputPlane = weight.size(1) * group;
  long inputHeight = input.size(dimh);
  long inputWidth = input.size(dimw);
  long nOutputPlane = weight.size(0);
  long outputHeight =
      (inputHeight + 2 * padH - (dilationH * (kH - 1) + 1)) / dH + 1;
  long outputWidth =
      (inputWidth + 2 * padW - (dilationW * (kW - 1) + 1)) / dW + 1;

  TORCH_CHECK(nOutputPlane % group == 0,
              "output channels must divide group size");
  TORCH_CHECK(nInputPlane % deformable_group == 0,
              "input channels must divide deformable group size");

  TORCH_CHECK(outputWidth >= 1 && outputHeight >= 1, "Given input size: (",
              nInputPlane, " x ", inputHeight, " x ", inputWidth,
              "). Calculated output size: (", nOutputPlane, " x ", outputHeight,
              " x ", outputWidth, "). Output size is too small");

  TORCH_CHECK(input.size(1) == nInputPlane,
              "invalid number of input planes, expected: ", nInputPlane,
              ", but got: ", input.size(1));

  TORCH_CHECK((inputHeight >= kH && inputWidth >= kW),
              "input image is smaller than kernel");

  TORCH_CHECK((offset.size(2) == outputHeight && offset.size(3) == outputWidth),
              "invalid spatial size of offset, expected height: ", outputHeight,
              " width: ", outputWidth, ", but got height: ", offset.size(2),
              " width: ", offset.size(3));

  TORCH_CHECK((offset.size(1) == deformable_group * 2 * kH * kW),
              "invalid number of channels of offset, expected: ",
              deformable_group * 2 * kH * kW, ", but got: ", offset.size(1));

  if (gradOutput != NULL) {
    TORCH_CHECK(gradOutput->size(dimf) == nOutputPlane,
                "invalid number of gradOutput planes, expected: ", nOutputPlane,
                ", but got: ", gradOutput->size(dimf));

    TORCH_CHECK((gradOutput->size(dimh) == outputHeight &&
                 gradOutput->size(dimw) == outputWidth),
                "invalid size of gradOutput, expected height: ", outputHeight,
                " width: ", outputWidth,
                ", but got height: ", gradOutput->size(dimh),
                " width: ", gradOutput->size(dimw));
  }
}

// The three *_inplace functions write into the output tensors they are given
// (through views); the registered ops below allocate those outputs.
static void deform_conv_forward_inplace(Tensor input, Tensor weight,
                                        Tensor offset, Tensor output,
                                        Tensor columns, int kW, int kH, int dW,
                                        int dH, int padW, int padH,
                                        int dilationW, int dilationH, int group,
                                        int deformable_group, int im2col_step) {
  if (input.device().is_cuda()) {
#ifdef MMCV_WITH_CUDA
    CHECK_CUDA_INPUT(input);
    CHECK_CUDA_INPUT(offset);
    CHECK_CUDA_INPUT(weight);
    CHECK_CUDA_INPUT(output);
    CHECK_CUDA_INPUT(columns);
#else
    AT_ERROR("DeformConv is not compiled with GPU support");
#endif
  } else {
    CHECK_CPU_INPUT(input);
    CHECK_CPU_INPUT(offset);
    CHECK_CPU_INPUT(weight);
    CHECK_CPU_INPUT(output);
    CHECK_CPU_INPUT(columns);
  }

  deform_conv_shape_check(input, offset, NULL, weight, kH, kW, dH, dW, padH,
                          padW, dilationH, dilationW, group, deformable_group);
  at::DeviceGuard guard(input.device());

  int batch = 1;
  if (input.ndimension() == 3) {
    // Force batch
    batch = 0;
    input.unsqueeze_(0);
    offset.unsqueeze_(0);
  }

  // todo: assert batchsize dividable by im2col_step

  long batchSize = input.size(0);
  long nInputPlane = input.size(1);
  long inputHeight = input.size(2);
  long inputWidth = input.size(3);

  long nOutputPlane = weight.size(0);

  long outputWidth =
      (inputWidth + 2 * padW - (dilationW * (kW - 1) + 1)) / dW + 1;
  long outputHeight =
      (inputHeight + 2 * padH - (dilationH * (kH - 1) + 1)) / dH + 1;

  TORCH_CHECK((offset.size(0) == batchSize), "invalid batch size of offset");

  output = output.view({batchSize / im2col_step, im2col_step, nOutputPlane,
                        outputHeight, outputWidth});
  columns = at::empty(
      {nInputPlane * kW * kH, im2col_step * outputHeight * outputWidth},
      input.options());

  input = input.view({batchSize / im2col_step, im2col_step, nInputPlane,
                      inputHeight, inputWidth});
  offset =
      offset.view({batchSize / im2col_step, im2col_step,
                   deformable_group * 2 * kH * kW, outputHeight, outputWidth});

  Tensor output_buffer = at::empty({batchSize / im2col_step, nOutputPlane,
                                    im2col_step * outputHeight, outputWidth},
                                   output.options());

  output_buffer = output_buffer.view(
      {output_buffer.size(0), group, output_buffer.size(1) / group,
       output_buffer.size(2), output_buffer.size(3)});

  for (int elt = 0; elt < batchSize / im2col_step; elt++) {
    deformable_im2col_impl(input[elt], offset[elt], nInputPlane, inputHeight,
                           inputWidth, kH, kW, padH, padW, dH, dW, dilationH,
                           dilationW, im2col_step, deformable_group, columns);

    columns = columns.view({group, columns.size(0) / group, columns.size(1)});
    weight = weight.view({group, weight.size(0) / group, weight.size(1),
                          weight.size(2), weight.size(3)});

    for (int g = 0; g < group; g++) {
      // beta = 0: the buffer is not initialized
      output_buffer[elt][g]
          .view({nOutputPlane / group, -1})
          .addmm_(weight[g].flatten(1), columns[g], /*beta=*/0);
    }
    columns =
        columns.view({columns.size(0) * columns.size(1), columns.size(2)});
    weight = weight.view({weight.size(0) * weight.size(1), weight.size(2),
                          weight.size(3), weight.size(4)});
  }

  output_buffer = output_buffer.view(
      {output_buffer.size(0), output_buffer.size(1) * output_buffer.size(2),
       output_buffer.size(3), output_buffer.size(4)});

  output_buffer = output_buffer.view({batchSize / im2col_step, nOutputPlane,
                                      im2col_step, outputHeight, outputWidth});
  output_buffer.transpose_(1, 2);
  output.copy_(output_buffer);
  output = output.view({batchSize, nOutputPlane, outputHeight, outputWidth});

  input = input.view({batchSize, nInputPlane, inputHeight, inputWidth});
  offset = offset.view(
      {batchSize, deformable_group * 2 * kH * kW, outputHeight, outputWidth});

  if (batch == 0) {
    output = output.view({nOutputPlane, outputHeight, outputWidth});
    input = input.view({nInputPlane, inputHeight, inputWidth});
    offset = offset.view({offset.size(1), offset.size(2), offset.size(3)});
  }
}

static void deform_conv_backward_input_inplace(
    Tensor input, Tensor offset, Tensor gradOutput, Tensor gradInput,
    Tensor gradOffset, Tensor weight, Tensor columns, int kW, int kH, int dW,
    int dH, int padW, int padH, int dilationW, int dilationH, int group,
    int deformable_group, int im2col_step) {
  if (input.device().is_cuda()) {
#ifdef MMCV_WITH_CUDA
    CHECK_CUDA_INPUT(input);
    CHECK_CUDA_INPUT(offset);
    CHECK_CUDA_INPUT(gradOutput);
    CHECK_CUDA_INPUT(gradInput);
    CHECK_CUDA_INPUT(gradOffset);
    CHECK_CUDA_INPUT(weight);
    CHECK_CUDA_INPUT(columns);
#else
    AT_ERROR("DeformConv is not compiled with GPU support");
#endif
  } else {
    CHECK_CPU_INPUT(input);
    CHECK_CPU_INPUT(offset);
    CHECK_CPU_INPUT(gradOutput);
    CHECK_CPU_INPUT(gradInput);
    CHECK_CPU_INPUT(gradOffset);
    CHECK_CPU_INPUT(weight);
    CHECK_CPU_INPUT(columns);
  }
  deform_conv_shape_check(input, offset, &gradOutput, weight, kH, kW, dH, dW,
                          padH, padW, dilationH, dilationW, group,
                          deformable_group);

  at::DeviceGuard guard(input.device());

  int batch = 1;
  if (input.ndimension() == 3) {
    // Force batch
    batch = 0;
    input = input.view({1, input.size(0), input.size(1), input.size(2)});
    offset = offset.view({1, offset.size(0), offset.size(1), offset.size(2)});
    gradOutput = gradOutput.view(
        {1, gradOutput.size(0), gradOutput.size(1), gradOutput.size(2)});
  }

  long batchSize = input.size(0);
  long nInputPlane = input.size(1);
  long inputHeight = input.size(2);
  long inputWidth = input.size(3);

  long nOutputPlane = weight.size(0);

  long outputWidth =
      (inputWidth + 2 * padW - (dilationW * (kW - 1) + 1)) / dW + 1;
  long outputHeight =
      (inputHeight + 2 * padH - (dilationH * (kH - 1) + 1)) / dH + 1;

  TORCH_CHECK((offset.size(0) == batchSize), "invalid batch size of offset");
  gradInput = gradInput.view({batchSize, nInputPlane, inputHeight, inputWidth});
  columns = at::empty(
      {nInputPlane * kW * kH, im2col_step * outputHeight * outputWidth},
      input.options());

  // change order of grad output
  gradOutput = gradOutput.view({batchSize / im2col_step, im2col_step,
                                nOutputPlane, outputHeight, outputWidth});
  gradOutput.transpose_(1, 2);

  gradInput = gradInput.view({batchSize / im2col_step, im2col_step, nInputPlane,
                              inputHeight, inputWidth});
  input = input.view({batchSize / im2col_step, im2col_step, nInputPlane,
                      inputHeight, inputWidth});
  gradOffset = gradOffset.view({batchSize / im2col_step, im2col_step,
                                deformable_group * 2 * kH * kW, outputHeight,
                                outputWidth});
  offset =
      offset.view({batchSize / im2col_step, im2col_step,
                   deformable_group * 2 * kH * kW, outputHeight, outputWidth});

  for (int elt = 0; elt < batchSize / im2col_step; elt++) {
    // divide into groups
    columns = columns.view({group, columns.size(0) / group, columns.size(1)});
    weight = weight.view({group, weight.size(0) / group, weight.size(1),
                          weight.size(2), weight.size(3)});
    gradOutput = gradOutput.view(
        {gradOutput.size(0), group, gradOutput.size(1) / group,
         gradOutput.size(2), gradOutput.size(3), gradOutput.size(4)});

    for (int g = 0; g < group; g++) {
      columns[g].addmm_(weight[g].flatten(1).transpose(0, 1),
                        gradOutput[elt][g].flatten(1), 0.0f, 1.0f);
    }

    columns =
        columns.view({columns.size(0) * columns.size(1), columns.size(2)});
    gradOutput = gradOutput.view(
        {gradOutput.size(0), gradOutput.size(1) * gradOutput.size(2),
         gradOutput.size(3), gradOutput.size(4), gradOutput.size(5)});

    deformable_col2im_coord_impl(columns, input[elt], offset[elt], nInputPlane,
                                 inputHeight, inputWidth, kH, kW, padH, padW,
                                 dH, dW, dilationH, dilationW, im2col_step,
                                 deformable_group, gradOffset[elt]);

    deformable_col2im_impl(columns, offset[elt], nInputPlane, inputHeight,
                           inputWidth, kH, kW, padH, padW, dH, dW, dilationH,
                           dilationW, im2col_step, deformable_group,
                           gradInput[elt]);

    weight = weight.view({weight.size(0) * weight.size(1), weight.size(2),
                          weight.size(3), weight.size(4)});
  }

  gradOutput.transpose_(1, 2);
  gradOutput =
      gradOutput.view({batchSize, nOutputPlane, outputHeight, outputWidth});

  gradInput = gradInput.view({batchSize, nInputPlane, inputHeight, inputWidth});
  input = input.view({batchSize, nInputPlane, inputHeight, inputWidth});
  gradOffset = gradOffset.view(
      {batchSize, deformable_group * 2 * kH * kW, outputHeight, outputWidth});
  offset = offset.view(
      {batchSize, deformable_group * 2 * kH * kW, outputHeight, outputWidth});

  if (batch == 0) {
    gradOutput = gradOutput.view({nOutputPlane, outputHeight, outputWidth});
    input = input.view({nInputPlane, inputHeight, inputWidth});
    gradInput = gradInput.view({nInputPlane, inputHeight, inputWidth});
    offset = offset.view({offset.size(1), offset.size(2), offset.size(3)});
    gradOffset =
        gradOffset.view({offset.size(1), offset.size(2), offset.size(3)});
  }
}

static void deform_conv_backward_parameters_inplace(
    Tensor input, Tensor offset, Tensor gradOutput, Tensor gradWeight,
    Tensor columns, int kW, int kH, int dW, int dH, int padW, int padH,
    int dilationW, int dilationH, int group, int deformable_group, float scale,
    int im2col_step) {
  if (input.device().is_cuda()) {
#ifdef MMCV_WITH_CUDA
    CHECK_CUDA_INPUT(input);
    CHECK_CUDA_INPUT(offset);
    CHECK_CUDA_INPUT(gradOutput);
    CHECK_CUDA_INPUT(gradWeight);
    CHECK_CUDA_INPUT(columns);
#else
    AT_ERROR("DeformConv is not compiled with GPU support");
#endif
  } else {
    CHECK_CPU_INPUT(input);
    CHECK_CPU_INPUT(offset);
    CHECK_CPU_INPUT(gradOutput);
    CHECK_CPU_INPUT(gradWeight);
    CHECK_CPU_INPUT(columns);
  }

  deform_conv_shape_check(input, offset, &gradOutput, gradWeight, kH, kW, dH,
                          dW, padH, padW, dilationH, dilationW, group,
                          deformable_group);
  at::DeviceGuard guard(input.device());

  int batch = 1;

  if (input.ndimension() == 3) {
    // Force batch
    batch = 0;
    input = input.view(
        at::IntList({1, input.size(0), input.size(1), input.size(2)}));
    gradOutput = gradOutput.view(
        {1, gradOutput.size(0), gradOutput.size(1), gradOutput.size(2)});
  }

  long batchSize = input.size(0);
  long nInputPlane = input.size(1);
  long inputHeight = input.size(2);
  long inputWidth = input.size(3);

  long nOutputPlane = gradWeight.size(0);

  long outputWidth =
      (inputWidth + 2 * padW - (dilationW * (kW - 1) + 1)) / dW + 1;
  long outputHeight =
      (inputHeight + 2 * padH - (dilationH * (kH - 1) + 1)) / dH + 1;

  TORCH_CHECK((offset.size(0) == batchSize), "invalid batch size of offset");

  columns = at::empty(
      {nInputPlane * kW * kH, im2col_step * outputHeight * outputWidth},
      input.options());

  gradOutput = gradOutput.view({batchSize / im2col_step, im2col_step,
                                nOutputPlane, outputHeight, outputWidth});
  gradOutput.transpose_(1, 2);

  Tensor gradOutputBuffer =
      gradOutput.contiguous().view({batchSize / im2col_step, nOutputPlane,
                                    im2col_step * outputHeight, outputWidth});

  gradOutput.transpose_(1, 2);
  gradOutput =
      gradOutput.view({batchSize, nOutputPlane, outputHeight, outputWidth});

  input = input.view({batchSize / im2col_step, im2col_step, nInputPlane,
                      inputHeight, inputWidth});
  offset =
      offset.view({batchSize / im2col_step, im2col_step,
                   deformable_group * 2 * kH * kW, outputHeight, outputWidth});

  for (int elt = 0; elt < batchSize / im2col_step; elt++) {
    deformable_im2col_impl(input[elt], offset[elt], nInputPlane, inputHeight,
                           inputWidth, kH, kW, padH, padW, dH, dW, dilationH,
                           dilationW, im2col_step, deformable_group, columns);

    // divide into group
    gradOutputBuffer = gradOutputBuffer.view(
        {gradOutputBuffer.size(0), group, gradOutputBuffer.size(1) / group,
         gradOutputBuffer.size(2), gradOutputBuffer.size(3)});
    columns = columns.view({group, columns.size(0) / group, columns.size(1)});
    gradWeight =
        gradWeight.view({group, gradWeight.size(0) / group, gradWeight.size(1),
                         gradWeight.size(2), gradWeight.size(3)});

    for (int g = 0; g < group; g++) {
      gradWeight[g] = gradWeight[g]
                          .flatten(1)
                          .addmm_(gradOutputBuffer[elt][g].flatten(1),
                                  columns[g].transpose(1, 0), 1.0, scale)
                          .view_as(gradWeight[g]);
    }
    gradOutputBuffer = gradOutputBuffer.view(
        {gradOutputBuffer.size(0),
         gradOutputBuffer.size(1) * gradOutputBuffer.size(2),
         gradOutputBuffer.size(3), gradOutputBuffer.size(4)});
    columns =
        columns.view({columns.size(0) * columns.size(1), columns.size(2)});
    gradWeight = gradWeight.view({gradWeight.size(0) * gradWeight.size(1),
                                  gradWeight.size(2), gradWeight.size(3),
                                  gradWeight.size(4)});
  }

  input = input.view({batchSize, nInputPlane, inputHeight, inputWidth});
  offset = offset.view(
      {batchSize, deformable_group * 2 * kH * kW, outputHeight, outputWidth});

  if (batch == 0) {
    gradOutput = gradOutput.view({nOutputPlane, outputHeight, outputWidth});
    input = input.view({nInputPlane, inputHeight, inputWidth});
  }
}

// im2col processes this many samples per step; the batch must divide into it
static int64_t deform_conv_im2col_step(const Tensor &input,
                                       int64_t im2col_step) {
  TORCH_CHECK(input.dim() == 4, "deform_conv: expected a 4D input, got ",
              input.dim(), "D");
  if (input.size(0) == 0) return 0;
  const int64_t step = std::min(im2col_step, input.size(0));
  TORCH_CHECK(step > 0 && input.size(0) % step == 0,
              "deform_conv: batch size must be divisible by im2col_step");
  return step;
}

Tensor deform_conv_forward(const Tensor &input_, const Tensor &weight_,
                           const Tensor &offset_, int64_t kW, int64_t kH,
                           int64_t dW, int64_t dH, int64_t padW, int64_t padH,
                           int64_t dilationW, int64_t dilationH, int64_t group,
                           int64_t deformable_group, int64_t im2col_step) {
  CHECK_SAME_DEVICE(input_, weight_);
  CHECK_SAME_DEVICE(input_, offset_);
  const int64_t step = deform_conv_im2col_step(input_, im2col_step);
  at::DeviceGuard guard(input_.device());
  const Tensor input = input_.contiguous(), weight = weight_.contiguous(),
               offset = offset_.contiguous();
  const int64_t out_h =
      (input.size(2) + 2 * padH - (dilationH * (kH - 1) + 1)) / dH + 1;
  const int64_t out_w =
      (input.size(3) + 2 * padW - (dilationW * (kW - 1) + 1)) / dW + 1;
  TORCH_CHECK(out_h > 0 && out_w > 0,
              "deform_conv: the input is too small for the kernel");
  Tensor output =
      at::empty({input.size(0), weight.size(0), out_h, out_w}, input.options());
  if (input.size(0) == 0) {
    deform_conv_shape_check(input, offset, NULL, weight, kH, kW, dH, dW, padH,
                            padW, dilationH, dilationW, group,
                            deformable_group);
    TORCH_CHECK(offset.size(0) == 0, "invalid batch size of offset");
    return output;
  }
  deform_conv_forward_inplace(
      input, weight, offset, output, at::empty({0}, input.options()), kW, kH,
      dW, dH, padW, padH, dilationW, dilationH, group, deformable_group, step);
  return output;
}

std::tuple<Tensor, Tensor> deform_conv_backward_input(
    const Tensor &input_, const Tensor &offset_, const Tensor &grad_output_,
    const Tensor &weight_, int64_t kW, int64_t kH, int64_t dW, int64_t dH,
    int64_t padW, int64_t padH, int64_t dilationW, int64_t dilationH,
    int64_t group, int64_t deformable_group, int64_t im2col_step) {
  CHECK_SAME_DEVICE(input_, offset_);
  CHECK_SAME_DEVICE(input_, grad_output_);
  CHECK_SAME_DEVICE(input_, weight_);
  const int64_t step = deform_conv_im2col_step(input_, im2col_step);
  at::DeviceGuard guard(input_.device());
  const Tensor input = input_.contiguous(), offset = offset_.contiguous(),
               grad_output = grad_output_.contiguous(),
               weight = weight_.contiguous();
  Tensor grad_input = at::zeros_like(input);
  Tensor grad_offset = at::zeros_like(offset);
  if (input.size(0) == 0) return {grad_input, grad_offset};
  deform_conv_backward_input_inplace(
      input, offset, grad_output, grad_input, grad_offset, weight,
      at::empty({0}, input.options()), kW, kH, dW, dH, padW, padH, dilationW,
      dilationH, group, deformable_group, step);
  return {grad_input, grad_offset};
}

Tensor deform_conv_backward_parameters(
    const Tensor &input_, const Tensor &offset_, const Tensor &grad_output_,
    const Tensor &weight, int64_t kW, int64_t kH, int64_t dW, int64_t dH,
    int64_t padW, int64_t padH, int64_t dilationW, int64_t dilationH,
    int64_t group, int64_t deformable_group, double scale,
    int64_t im2col_step) {
  CHECK_SAME_DEVICE(input_, offset_);
  CHECK_SAME_DEVICE(input_, grad_output_);
  CHECK_SAME_DEVICE(input_, weight);
  const int64_t step = deform_conv_im2col_step(input_, im2col_step);
  at::DeviceGuard guard(input_.device());
  const Tensor input = input_.contiguous(), offset = offset_.contiguous(),
               grad_output = grad_output_.contiguous();
  Tensor grad_weight = at::zeros_like(weight, at::MemoryFormat::Contiguous);
  if (input.size(0) == 0) return grad_weight;
  deform_conv_backward_parameters_inplace(
      input, offset, grad_output, grad_weight, at::empty({0}, input.options()),
      kW, kH, dW, dH, padW, padH, dilationW, dilationH, group, deformable_group,
      scale, step);
  return grad_weight;
}

TORCH_LIBRARY_FRAGMENT(mmcv, m) {
  m.def(
      "deform_conv_forward(Tensor input, Tensor weight, Tensor offset, int kW, "
      "int kH, int dW, int dH, int padW, int padH, int dilationW, "
      "int dilationH, int group, int deformable_group, int im2col_step) "
      "-> Tensor");
  m.def(
      "deform_conv_backward_input(Tensor input, Tensor offset, "
      "Tensor grad_output, Tensor weight, int kW, int kH, int dW, int dH, "
      "int padW, int padH, int dilationW, int dilationH, int group, "
      "int deformable_group, int im2col_step) -> (Tensor, Tensor)");
  m.def(
      "deform_conv_backward_parameters(Tensor input, Tensor offset, "
      "Tensor grad_output, Tensor weight, int kW, int kH, int dW, int dH, "
      "int padW, int padH, int dilationW, int dilationH, int group, "
      "int deformable_group, float scale, int im2col_step) -> Tensor");
}

TORCH_LIBRARY_IMPL(mmcv, CPU, m) {
  m.impl("deform_conv_forward", TORCH_FN(deform_conv_forward));
  m.impl("deform_conv_backward_input", TORCH_FN(deform_conv_backward_input));
  m.impl("deform_conv_backward_parameters",
         TORCH_FN(deform_conv_backward_parameters));
}

#ifdef MMCV_WITH_CUDA
TORCH_LIBRARY_IMPL(mmcv, CUDA, m) {
  m.impl("deform_conv_forward", TORCH_FN(deform_conv_forward));
  m.impl("deform_conv_backward_input", TORCH_FN(deform_conv_backward_input));
  m.impl("deform_conv_backward_parameters",
         TORCH_FN(deform_conv_backward_parameters));
}
#endif

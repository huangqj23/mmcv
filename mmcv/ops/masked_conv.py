# Copyright (c) OpenMMLab. All rights reserved.
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.autograd import Function
from torch.autograd.function import once_differentiable
from torch.nn.modules.utils import _pair

from ..utils import ext_loader


@ext_loader.on_load
def _register():

    @torch.library.register_fake('mmcv::masked_im2col_forward')
    def _(im, mask_h_idx, mask_w_idx, kernel_h, kernel_w, pad_h, pad_w):
        return im.new_empty(
            (im.size(1) * kernel_h * kernel_w, mask_h_idx.size(0)))

    @torch.library.register_fake('mmcv::masked_col2im_forward')
    def _(col, mask_h_idx, mask_w_idx, height, width, channels):
        return col.new_empty((1, channels, height, width))


class MaskedConv2dFunction(Function):

    @staticmethod
    def symbolic(g, features, mask, weight, bias, padding, stride=1):
        return g.op(
            'mmcv::MMCVMaskedConv2d',
            features,
            mask,
            weight,
            bias,
            padding_i=padding,
            stride_i=stride)

    @staticmethod
    def forward(ctx,
                features: torch.Tensor,
                mask: torch.Tensor,
                weight: torch.nn.Parameter,
                bias: Optional[torch.nn.Parameter] = None,
                padding: int = 0,
                stride: int = 1) -> torch.Tensor:
        assert mask.dim() == 3 and mask.size(0) == 1
        assert features.dim() == 4 and features.size(0) == 1
        if mask.device != features.device or weight.device != features.device:
            raise RuntimeError(
                'masked_conv2d: features, mask and weight must be on the '
                f'same device, got {features.device}, {mask.device}, '
                f'{weight.device}')
        if bias is not None and bias.device != features.device:
            raise RuntimeError(
                'masked_conv2d: features and bias must be on the same '
                f'device, got {features.device} and {bias.device}')
        pad_h, pad_w = _pair(padding)
        stride_h, stride_w = _pair(stride)
        if stride_h != 1 or stride_w != 1:
            raise ValueError(
                'Stride could not only be 1 in masked_conv2d currently.')
        out_channel, in_channel, kernel_h, kernel_w = weight.size()

        batch_size = features.size(0)
        out_h = (features.size(2) + 2 * pad_h - (kernel_h - 1) -
                 1) // stride_h + 1
        out_w = (features.size(3) + 2 * pad_w - (kernel_w - 1) -
                 1) // stride_w + 1
        if mask.size(1) != out_h or mask.size(2) != out_w:
            raise ValueError(
                f'masked_conv2d: mask spatial size {tuple(mask.shape[1:])} '
                f'must match output size ({out_h}, {out_w})')
        mask_inds = torch.nonzero(mask[0] > 0, as_tuple=False)
        if mask_inds.numel() == 0:
            return features.new_zeros(batch_size, out_channel, out_h, out_w)
        mask_h_idx, mask_w_idx = mask_inds[:, 0], mask_inds[:, 1]
        ext_loader.load()
        data_col = torch.ops.mmcv.masked_im2col_forward(
            features, mask_h_idx, mask_w_idx, kernel_h, kernel_w, pad_h, pad_w)
        weight = weight.view(out_channel, -1)
        if bias is None:
            masked_output = weight @ data_col
        else:
            masked_output = torch.addmm(bias[:, None], weight, data_col)
        return torch.ops.mmcv.masked_col2im_forward(masked_output, mask_h_idx,
                                                    mask_w_idx, out_h, out_w,
                                                    out_channel)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor) -> tuple:
        # returning None would train the layers below without a gradient
        raise NotImplementedError(
            'masked_conv2d has no backward. Call MaskedConv2d without a mask '
            'for training, or masked_conv2d under torch.no_grad()')


masked_conv2d = MaskedConv2dFunction.apply


class MaskedConv2d(nn.Conv2d):
    """A MaskedConv2d which inherits the official Conv2d.

    Without a mask it is an ordinary ``nn.Conv2d``. The masked forward is for
    inference: it has no backward, and it only supports ``stride``,
    ``dilation`` and ``groups`` of 1. In ONNX it becomes the custom node
    ``mmcv::MMCVMaskedConv2d``, which the runtime needs a plugin for.
    """

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: Union[int, Tuple[int, ...]],
                 stride: int = 1,
                 padding: int = 0,
                 dilation: int = 1,
                 groups: int = 1,
                 bias: bool = True):
        super().__init__(in_channels, out_channels, kernel_size, stride,
                         padding, dilation, groups, bias)

    def forward(self,
                input: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if mask is None:  # fallback to the normal Conv2d
            return super().forward(input)
        for name in ('stride', 'dilation'):
            if getattr(self, name) != (1, 1):
                raise ValueError(f'MaskedConv2d with a mask only supports '
                                 f'{name}=1, got {getattr(self, name)}')
        if self.groups != 1:
            raise ValueError('MaskedConv2d with a mask only supports '
                             f'groups=1, got {self.groups}')
        return masked_conv2d(input, mask, self.weight, self.bias, self.padding)

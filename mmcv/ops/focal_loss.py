# Copyright (c) OpenMMLab. All rights reserved.
import os
from typing import Optional, Union

import torch
import torch.nn as nn
from torch.autograd import Function
from torch.autograd.function import once_differentiable

from ..utils import ext_loader

# The ops check the labels on the device without waiting for it: a label above
# the range makes CUDA report a device-side assert, which names no op and
# leaves the CUDA context unusable. MMCV_FOCAL_LOSS_CHECK=1 (or setting this to
# True) checks them here first and raises a readable error, at the cost of a
# device-to-host copy that waits for the GPU on every call. Eager mode only:
# in a traced, compiled or exported graph, reading the values would break it.
CHECK_TARGET_BOUNDS = os.getenv('MMCV_FOCAL_LOSS_CHECK', '0') == '1'


def _is_tracing() -> bool:
    if torch.jit.is_scripting() or torch.jit.is_tracing():
        return True
    is_compiling = getattr(torch.compiler, 'is_compiling', None)
    return bool(is_compiling is not None and is_compiling())


def _check(input, target, weight, reduction):
    assert target.dtype == torch.long
    assert input.dim() == 2
    assert target.dim() == 1
    assert input.size(0) == target.size(0)
    if weight is not None:
        assert weight.dim() == 1
        assert input.size(1) == weight.size(0)
    assert reduction in ('none', 'mean', 'sum')


def _check_target_range(target, num_classes, background):
    """Raise for a label above the range, as the ops' device-side check would.
    Reads the data, so eager only.

    Negative labels are fine: background for the sigmoid loss, ignored by the
    softmax one.
    """
    if not CHECK_TARGET_BOUNDS or _is_tracing() or target.numel() == 0:
        return
    # the sigmoid loss takes label == num_classes as background
    hi = num_classes if background else num_classes - 1
    top = int(target.max())
    if top > hi:
        raise ValueError(f'focal loss expects labels of at most {hi} for '
                         f'{num_classes} classes, but got {top}')


def _to_compute(input, weight):
    """Cast to what the kernels compute accurately in: float16 and bfloat16 run
    in float32 (avoiding float16 log/exp underflow and autocast dtype
    mismatches), and the caller casts the loss back."""
    dtype = input.dtype
    if dtype in (torch.half, torch.bfloat16):
        dtype = torch.float32
    weight = weight if weight is None else weight.to(dtype)
    return input.to(dtype), weight


def _empty_loss(input, reduction, per_sample):
    """A zero loss for an input with no rows, kept tied to ``input`` so that
    autograd still fills ``input.grad``. The kernels cannot launch a zero-size
    grid, so this skips them."""
    if reduction != 'none':
        return input.sum() * 0
    # the per-element (sigmoid) loss has input's shape, the per-sample
    # (softmax) loss has one value per row
    return (input.sum(1) if per_sample else input) * 0


def _reduce(loss, reduction, num):
    if reduction == 'mean':
        # max: 0 for no rows, not nan, in a graph too, where _empty_loss is not
        # used (compilers specialize sizes 0 and 1, so this adds no guard)
        return loss.sum() / max(num, 1)
    if reduction == 'sum':
        return loss.sum()
    return loss


# The registered ops compute the loss of each element (sigmoid) or sample
# (softmax); the reduction is ordinary PyTorch code, so autograd handles it for
# every reduction, 'none' included. A bfloat16 input reaches the op already
# cast to float32, and the cast's own backward casts the gradient back.


def _sigmoid_setup_context(ctx, inputs, output):
    input, target, weight, gamma, alpha = inputs
    ctx.save_for_backward(input, target, weight)
    ctx.params = (gamma, alpha)


def _sigmoid_backward(ctx, grad_output):
    input, target, weight = ctx.saved_tensors
    grad_input = torch.ops.mmcv.sigmoid_focal_loss_backward(
        input, target, weight, *ctx.params)
    return grad_input * grad_output, None, None, None, None


class _NotDifferentiableSoftmaxBackward(Function):
    """Ties ``grad_input`` to ``input`` when ``create_graph=True`` so second
    derivatives raise ``NotImplementedError`` instead of returning zero."""

    @staticmethod
    def forward(ctx, grad_input: torch.Tensor,
                input: torch.Tensor) -> torch.Tensor:
        return grad_input.view_as(grad_input)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        raise NotImplementedError(
            'mmcv::softmax_focal_loss_backward cannot be differentiated: '
            'second derivatives (create_graph=True) are not implemented '
            'for this op')


def _softmax_setup_context(ctx, inputs, output):
    input, target, weight, gamma, alpha = inputs
    softmax = output[1]
    ctx.mark_non_differentiable(softmax)
    ctx.save_for_backward(input, softmax, target, weight)
    ctx.params = (gamma, alpha)


def _softmax_backward(ctx, grad_output, _):
    input, softmax, target, weight = ctx.saved_tensors
    grad_input = torch.ops.mmcv.softmax_focal_loss_backward(
        softmax, target, weight, *ctx.params)
    if torch.is_grad_enabled() and input.requires_grad:
        grad_input = _NotDifferentiableSoftmaxBackward.apply(grad_input, input)
    return grad_input * grad_output[:, None], None, None, None, None


@ext_loader.on_load
def _register():

    @torch.library.register_fake('mmcv::sigmoid_focal_loss_forward')
    def _(input, target, weight, gamma, alpha):
        return input.new_empty(input.shape)

    @torch.library.register_fake('mmcv::sigmoid_focal_loss_backward')
    def _(input, target, weight, gamma, alpha):
        return input.new_empty(input.shape)

    @torch.library.register_fake('mmcv::softmax_focal_loss_forward')
    def _(input, target, weight, gamma, alpha):
        return input.new_empty((input.size(0), )), input.new_empty(input.shape)

    @torch.library.register_fake('mmcv::softmax_focal_loss_backward')
    def _(softmax, target, weight, gamma, alpha):
        return softmax.new_empty(softmax.shape)

    torch.library.register_autograd(
        'mmcv::sigmoid_focal_loss_forward',
        _sigmoid_backward,
        setup_context=_sigmoid_setup_context)
    ext_loader.not_differentiable('mmcv::sigmoid_focal_loss_backward')
    torch.library.register_autograd(
        'mmcv::softmax_focal_loss_forward',
        _softmax_backward,
        setup_context=_softmax_setup_context)
    ext_loader.not_differentiable('mmcv::softmax_focal_loss_backward')


class SigmoidFocalLossFunction(Function):
    """Kept for code that calls ``SigmoidFocalLossFunction.apply``;
    :func:`sigmoid_focal_loss` uses the registered op."""

    @staticmethod
    def forward(ctx,
                input: torch.Tensor,
                target: Union[torch.LongTensor, torch.cuda.LongTensor],
                gamma: float = 2.0,
                alpha: float = 0.25,
                weight: Optional[torch.Tensor] = None,
                reduction: str = 'mean') -> torch.Tensor:
        _check(input, target, weight, reduction)
        _check_target_range(target, input.size(1), background=True)
        ctx.reduction = reduction
        ctx.input_dtype = input.dtype
        ctx.input_shape = input.shape
        ctx.empty = input.size(0) == 0
        if ctx.empty:
            return _empty_loss(input, reduction, per_sample=False)
        ext_loader.load()
        inp, wgt = _to_compute(input, weight)
        _sigmoid_setup_context(ctx,
                               (inp, target, wgt, float(gamma), float(alpha)),
                               None)
        loss = torch.ops.mmcv.sigmoid_focal_loss_forward(
            inp, target, wgt, *ctx.params)
        return _reduce(loss, reduction, input.size(0)).to(input.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor) -> tuple:
        if ctx.empty:
            return (grad_output.new_zeros(ctx.input_shape), None, None, None,
                    None, None)
        # in the dtype the kernels ran in: float32 for a bfloat16 input, and
        # not float32 for a float64 one
        grad_output = grad_output.to(ctx.saved_tensors[0].dtype)
        grad_input = _sigmoid_backward(ctx, grad_output)[0]
        if ctx.reduction == 'mean':
            grad_input = grad_input / grad_input.size(0)
        return grad_input.to(ctx.input_dtype), None, None, None, None, None


def sigmoid_focal_loss(input: torch.Tensor,
                       target: Union[torch.LongTensor, torch.cuda.LongTensor],
                       gamma: float = 2.0,
                       alpha: float = 0.25,
                       weight: Optional[torch.Tensor] = None,
                       reduction: str = 'mean') -> torch.Tensor:
    """Focal loss of each class, from one sigmoid per class (CUDA only).

    ``target`` holds a label per row: 0 .. num_classes - 1 for a class, and
    num_classes (as any negative label) for background, every class negative.
    ``weight`` scales the loss of a row by the weight of its label; background
    rows get 1.
    """
    _check(input, target, weight, reduction)
    _check_target_range(target, input.size(1), background=True)
    if not _is_tracing() and input.size(0) == 0:
        return _empty_loss(input, reduction, per_sample=False)
    ext_loader.load()
    inp, wgt = _to_compute(input, weight)
    loss = torch.ops.mmcv.sigmoid_focal_loss_forward(inp, target, wgt,
                                                     float(gamma),
                                                     float(alpha))
    return _reduce(loss, reduction, input.size(0)).to(input.dtype)


class SigmoidFocalLoss(nn.Module):

    def __init__(self,
                 gamma: float,
                 alpha: float,
                 weight: Optional[torch.Tensor] = None,
                 reduction: str = 'mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.register_buffer('weight', weight)
        self.reduction = reduction

    def forward(
        self,
        input: torch.Tensor,
        target: Union[torch.LongTensor, torch.cuda.LongTensor],
    ) -> torch.Tensor:
        return sigmoid_focal_loss(input, target, self.gamma, self.alpha,
                                  self.weight, self.reduction)

    def __repr__(self):
        s = self.__class__.__name__
        s += f'(gamma={self.gamma}, '
        s += f'alpha={self.alpha}, '
        s += f'reduction={self.reduction})'
        return s


class SoftmaxFocalLossFunction(Function):
    """Kept for code that calls ``SoftmaxFocalLossFunction.apply``;
    :func:`softmax_focal_loss` uses the registered op."""

    @staticmethod
    def forward(ctx,
                input: torch.Tensor,
                target: Union[torch.LongTensor, torch.cuda.LongTensor],
                gamma: float = 2.0,
                alpha: float = 0.25,
                weight: Optional[torch.Tensor] = None,
                reduction='mean') -> torch.Tensor:
        _check(input, target, weight, reduction)
        _check_target_range(target, input.size(1), background=False)
        ctx.reduction = reduction
        ctx.input_dtype = input.dtype
        ctx.input_shape = input.shape
        ctx.empty = input.size(0) == 0
        if ctx.empty:
            return _empty_loss(input, reduction, per_sample=True)
        ext_loader.load()
        inp, wgt = _to_compute(input, weight)
        ctx.params = (float(gamma), float(alpha))
        output = torch.ops.mmcv.softmax_focal_loss_forward(
            inp, target, wgt, *ctx.params)
        ctx.save_for_backward(inp, output[1], target, wgt)
        return _reduce(output[0], reduction, input.size(0)).to(input.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor) -> tuple:
        if ctx.empty:
            return (grad_output.new_zeros(ctx.input_shape), None, None, None,
                    None, None)
        grad_output = grad_output.to(ctx.saved_tensors[1].dtype)
        if grad_output.dim() == 0:  # 'mean' or 'sum'
            grad_output = grad_output.expand(ctx.saved_tensors[1].size(0))
        grad_input = _softmax_backward(ctx, grad_output, None)[0]
        if ctx.reduction == 'mean':
            grad_input = grad_input / grad_input.size(0)
        return grad_input.to(ctx.input_dtype), None, None, None, None, None


def softmax_focal_loss(input: torch.Tensor,
                       target: Union[torch.LongTensor, torch.cuda.LongTensor],
                       gamma: float = 2.0,
                       alpha: float = 0.25,
                       weight: Optional[torch.Tensor] = None,
                       reduction='mean') -> torch.Tensor:
    """Focal loss of each row, from a softmax over the classes (CUDA only).

    ``target`` holds a label per row, 0 .. num_classes - 1; a row with a
    negative label is ignored (loss and gradient 0). ``weight`` scales the loss
    of a row by the weight of its label.
    """
    _check(input, target, weight, reduction)
    _check_target_range(target, input.size(1), background=False)
    if not _is_tracing() and input.size(0) == 0:
        return _empty_loss(input, reduction, per_sample=True)
    ext_loader.load()
    inp, wgt = _to_compute(input, weight)
    loss = torch.ops.mmcv.softmax_focal_loss_forward(inp, target, wgt,
                                                     float(gamma),
                                                     float(alpha))[0]
    return _reduce(loss, reduction, input.size(0)).to(input.dtype)


class SoftmaxFocalLoss(nn.Module):

    def __init__(self,
                 gamma: float,
                 alpha: float,
                 weight: Optional[torch.Tensor] = None,
                 reduction: str = 'mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.register_buffer('weight', weight)
        self.reduction = reduction

    def forward(
        self,
        input: torch.Tensor,
        target: Union[torch.LongTensor, torch.cuda.LongTensor],
    ) -> torch.Tensor:
        return softmax_focal_loss(input, target, self.gamma, self.alpha,
                                  self.weight, self.reduction)

    def __repr__(self):
        s = self.__class__.__name__
        s += f'(gamma={self.gamma}, '
        s += f'alpha={self.alpha}, '
        s += f'reduction={self.reduction})'
        return s

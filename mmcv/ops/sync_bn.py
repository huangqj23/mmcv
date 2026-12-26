# Copyright (c) OpenMMLab. All rights reserved.
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from mmengine.registry import MODELS
from torch.autograd import Function
from torch.autograd.function import once_differentiable
from torch.nn.modules.module import Module
from torch.nn.parameter import Parameter

from ..utils import ext_loader


@ext_loader.on_load
def _register():
    # The kernels behind SyncBatchNormFunction. They have no autograd of
    # their own: the function all-reduces between them.

    @torch.library.register_fake('mmcv::sync_bn_forward_mean')
    def _(input):
        return input.new_empty((input.size(1), ), dtype=torch.float)

    @torch.library.register_fake('mmcv::sync_bn_forward_var')
    def _(input, mean):
        return input.new_empty((input.size(1), ), dtype=torch.float)

    @torch.library.register_fake('mmcv::sync_bn_forward_output')
    def _(input, mean, var, weight, bias, running_mean, running_var, eps,
          momentum, group_size):
        return (input.new_empty(input.shape),
                input.new_empty(input.shape, dtype=torch.float),
                input.new_empty((input.size(1), ), dtype=torch.float))

    @torch.library.register_fake('mmcv::sync_bn_backward_param')
    def _(grad_output, norm):
        channels = grad_output.size(1)
        return (norm.new_empty((channels, ), dtype=torch.float),
                norm.new_empty((channels, ), dtype=torch.float))

    @torch.library.register_fake('mmcv::sync_bn_backward_data')
    def _(grad_output, weight, grad_weight, grad_bias, norm, std):
        return grad_output.new_empty(grad_output.shape)


def _to_3d(x: torch.Tensor) -> torch.Tensor:
    return x.unsqueeze(-1) if x.dim() == 2 else x.flatten(start_dim=2)


class SyncBatchNormFunction(Function):

    @staticmethod
    def symbolic(g, input, running_mean, running_var, weight, bias, momentum,
                 eps, group, group_size, stats_mode):
        return g.op(
            'mmcv::MMCVSyncBatchNorm',
            input,
            running_mean,
            running_var,
            weight,
            bias,
            momentum_f=momentum,
            eps_f=eps,
            group_i=group,
            group_size_i=group_size,
            stats_mode=stats_mode)

    @staticmethod
    def forward(self, input: torch.Tensor,
                running_mean: Optional[torch.Tensor],
                running_var: Optional[torch.Tensor],
                weight: Optional[torch.Tensor], bias: Optional[torch.Tensor],
                momentum: float, eps: float, group: int, group_size: int,
                stats_mode: str) -> torch.Tensor:
        self.momentum = momentum
        self.eps = eps
        self.group = group
        self.group_size = group_size
        self.stats_mode = stats_mode

        assert input.dtype in (torch.half, torch.float), \
            f'only support Half or Float Tensor, but {input.type()}'
        ext_loader.load()
        input3d = _to_3d(input.contiguous())
        num_channels = input3d.size(1)

        # The kernel always scales, shifts and updates running statistics.
        # Without affine parameters it gets the identity, without running
        # statistics a scratch buffer.
        def fill(value):
            return torch.full((num_channels, ),
                              value,
                              dtype=torch.float,
                              device=input3d.device)

        weight = fill(1.) if weight is None else weight
        bias = fill(0.) if bias is None else bias
        running_mean = fill(0.) if running_mean is None else running_mean
        running_var = fill(1.) if running_var is None else running_var

        # mean and var stay zeros when the input is empty
        mean = torch.zeros(
            num_channels, dtype=torch.float, device=input3d.device)
        var = torch.zeros(
            num_channels, dtype=torch.float, device=input3d.device)

        batch_size = input3d.size(0)
        if batch_size > 0:
            mean = torch.ops.mmcv.sync_bn_forward_mean(input3d)
            batch_flag = torch.ones([1], device=mean.device, dtype=mean.dtype)
        else:
            batch_flag = torch.zeros([1], device=mean.device, dtype=mean.dtype)

        # synchronize mean and the batch flag
        vec = torch.cat([mean, batch_flag])
        if self.stats_mode == 'N':
            vec *= batch_size
        if self.group_size > 1:
            dist.all_reduce(vec, group=self.group)
        total_batch = vec[-1].detach()
        mean = vec[:num_channels]

        if self.stats_mode == 'default':
            mean = mean / self.group_size
        elif self.stats_mode == 'N':
            mean = mean / total_batch.clamp(min=1)
        else:
            raise NotImplementedError

        if batch_size > 0:
            var = torch.ops.mmcv.sync_bn_forward_var(input3d, mean)

        if self.stats_mode == 'N':
            var *= batch_size
        if self.group_size > 1:
            dist.all_reduce(var, group=self.group)

        if self.stats_mode == 'default':
            var /= self.group_size
        elif self.stats_mode == 'N':
            var /= total_batch.clamp(min=1)
        else:
            raise NotImplementedError

        # if the total batch size over all the ranks is zero,
        # we should not update the statistics in the current batch. A rank
        # that has samples knows it is not; only an empty one has to read the
        # total from the device
        if batch_size == 0:
            momentum = float(total_batch.clamp(max=1)) * self.momentum
        if self.stats_mode == 'N' and self.group_size > 1:
            # Update running stats with the global sample count total_batch * L
            # instead of local batch_size * L * group_size, so ranks with
            # unequal batch sizes stay synchronized and match BatchNorm.
            output3d, norm, std = torch.ops.mmcv.sync_bn_forward_output(
                input3d, mean, var, weight, bias, running_mean, running_var,
                float(self.eps), 0.0, self.group_size)
            if momentum > 0:
                total_count = total_batch * input3d.size(2)
                unbias = total_count / (total_count - 1).clamp(min=1)
                running_mean.lerp_(mean, momentum)
                running_var.lerp_(var * unbias, momentum)
        else:
            # updates running_mean and running_var in place
            output3d, norm, std = torch.ops.mmcv.sync_bn_forward_output(
                input3d, mean, var, weight, bias, running_mean, running_var,
                float(self.eps), momentum, self.group_size)
        self.save_for_backward(norm, std, weight, total_batch)
        # Returning a view of an internal tensor from Function.forward forbids
        # inplace ops (e.g. ReLU(inplace=True)) after this layer. When called
        # with a 3D input (as SyncBatchNorm.forward does), output3d already has
        # the right shape with no view; clone only for direct non-3D calls.
        if input.dim() == 3:
            return output3d
        return output3d.view_as(input).clone()

    @staticmethod
    @once_differentiable
    def backward(self, grad_output: torch.Tensor) -> tuple:
        norm, std, weight, total_batch = self.saved_tensors
        grad_output3d = _to_3d(grad_output.contiguous())
        grad_weight = torch.zeros_like(weight)
        grad_bias = torch.zeros_like(weight)

        batch_size = grad_output3d.size(0)
        if batch_size > 0:
            grad_weight, grad_bias = torch.ops.mmcv.sync_bn_backward_param(
                grad_output3d, norm)

        # all reduce
        if self.group_size > 1:
            dist.all_reduce(grad_weight, group=self.group)
            dist.all_reduce(grad_bias, group=self.group)

        if batch_size > 0:
            if self.stats_mode == 'N' and self.group_size > 1:
                # sync_bn_backward_data divides by local (batch_size * L), so
                # scale by batch_size / total_batch to divide by global count.
                scale = batch_size / total_batch.clamp(min=1)
                gw_data = grad_weight * scale
                gb_data = grad_bias * scale
            elif self.group_size > 1:
                gw_data = grad_weight / self.group_size
                gb_data = grad_bias / self.group_size
            else:
                gw_data = grad_weight
                gb_data = grad_bias
            grad_input = torch.ops.mmcv.sync_bn_backward_data(
                grad_output3d, weight, gw_data, gb_data, norm,
                std).reshape_as(grad_output)
        else:
            grad_input = torch.zeros_like(grad_output)

        if self.group_size > 1:
            grad_weight = grad_weight / self.group_size
            grad_bias = grad_bias / self.group_size

        # an affine-free layer passes no weight and bias; it gets no gradient
        # for them
        return (grad_input, None, None,
                grad_weight if self.needs_input_grad[3] else None,
                grad_bias if self.needs_input_grad[4] else None, None, None,
                None, None, None)


@MODELS.register_module(name='MMSyncBN')
class SyncBatchNorm(Module):
    """Synchronized Batch Normalization.

    Args:
        num_features (int): number of features/chennels in input tensor
        eps (float, optional): a value added to the denominator for numerical
            stability. Defaults to 1e-5.
        momentum (float, optional): the value used for the running_mean and
            running_var computation. Defaults to 0.1.
        affine (bool, optional): whether to use learnable affine parameters.
            Defaults to True.
        track_running_stats (bool, optional): whether to track the running
            mean and variance during training. When set to False, this
            module does not track such statistics, and initializes statistics
            buffers ``running_mean`` and ``running_var`` as ``None``. When
            these buffers are ``None``, this module always uses batch
            statistics in both training and eval modes. Defaults to True.
        group (int, optional): synchronization of stats happen within
            each process group individually. By default it is synchronization
            across the whole world. Defaults to None.
        stats_mode (str, optional): The statistical mode. Available options
            includes ``'default'`` and ``'N'``. Defaults to 'default'.
            When ``stats_mode=='default'``, it computes the overall statistics
            using those from each worker with equal weight, i.e., the
            statistics are synchronized and simply divied by ``group``. This
            mode will produce inaccurate statistics when empty tensors occur.
            When ``stats_mode=='N'``, it compute the overall statistics using
            the total number of batches in each worker ignoring the number of
            group, i.e., the statistics are synchronized and then divied by
            the total batch ``N``. This mode is beneficial when empty tensors
            occur during training, as it average the total mean by the real
            number of batch.
    """

    def __init__(self,
                 num_features: int,
                 eps: float = 1e-5,
                 momentum: float = 0.1,
                 affine: bool = True,
                 track_running_stats: bool = True,
                 group: Optional[int] = None,
                 stats_mode: str = 'default'):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats
        group = dist.group.WORLD if group is None else group
        self.group = group
        self.group_size = dist.get_world_size(group)
        assert stats_mode in ['default', 'N'], \
            f'"stats_mode" only accepts "default" and "N", got "{stats_mode}"'
        self.stats_mode = stats_mode
        if self.affine:
            self.weight = Parameter(torch.Tensor(num_features))
            self.bias = Parameter(torch.Tensor(num_features))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)
        if self.track_running_stats:
            self.register_buffer('running_mean', torch.zeros(num_features))
            self.register_buffer('running_var', torch.ones(num_features))
            self.register_buffer('num_batches_tracked',
                                 torch.tensor(0, dtype=torch.long))
        else:
            self.register_buffer('running_mean', None)
            self.register_buffer('running_var', None)
            self.register_buffer('num_batches_tracked', None)
        self.reset_parameters()

    def reset_running_stats(self):
        if self.track_running_stats:
            self.running_mean.zero_()
            self.running_var.fill_(1)
            self.num_batches_tracked.zero_()

    def reset_parameters(self):
        self.reset_running_stats()
        if self.affine:
            self.weight.data.uniform_()  # pytorch use ones_()
            self.bias.data.zero_()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if input.dim() < 2:
            raise ValueError(
                f'expected at least 2D input, got {input.dim()}D input')
        if self.momentum is None:
            exponential_average_factor = 0.0
        else:
            exponential_average_factor = self.momentum

        if self.training and self.track_running_stats:
            if self.num_batches_tracked is not None:
                self.num_batches_tracked += 1
                if self.momentum is None:  # use cumulative moving average
                    exponential_average_factor = 1.0 / float(
                        self.num_batches_tracked)
                else:  # use exponential moving average
                    exponential_average_factor = self.momentum

        if self.training or not self.track_running_stats:
            # the kernels take float16 and float32, and compute in float32;
            # pass 3D input and view back outside Function.apply so inplace
            # activations (e.g. ConvModule's ReLU) work without a copy
            x = input.float() if input.dtype == torch.bfloat16 else input
            x3d = _to_3d(x)
            out3d = SyncBatchNormFunction.apply(
                x3d, self.running_mean, self.running_var, self.weight,
                self.bias, exponential_average_factor, self.eps, self.group,
                self.group_size, self.stats_mode)
            return out3d.view_as(input).to(input.dtype)
        else:
            return F.batch_norm(input, self.running_mean, self.running_var,
                                self.weight, self.bias, False,
                                exponential_average_factor, self.eps)

    def __repr__(self):
        s = self.__class__.__name__
        s += f'({self.num_features}, '
        s += f'eps={self.eps}, '
        s += f'momentum={self.momentum}, '
        s += f'affine={self.affine}, '
        s += f'track_running_stats={self.track_running_stats}, '
        s += f'group_size={self.group_size},'
        s += f'stats_mode={self.stats_mode})'
        return s

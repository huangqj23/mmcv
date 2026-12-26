# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn

from ..bricks.conv_module import ConvModule
from ..bricks.conv_ws import ConvAWS2d, ConvWS2d


def _is_fusible_conv(module: nn.Module) -> bool:
    """Whether ``module`` is a plain Conv2d whose weight can be scaled by BN.

    Subclasses that transform ``self.weight`` in ``forward`` (ConvWS2d,
    ConvAWS2d and its subclass SAConv2d) or layers wrapped with spectral_norm
    cannot be fused by scaling ``conv.weight``.
    """
    return (isinstance(module, nn.Conv2d)
            and not isinstance(module, (ConvWS2d, ConvAWS2d))
            and not hasattr(module, 'weight_orig'))


def _is_fusible_bn(module: nn.Module) -> bool:
    return (isinstance(module,
                       (nn.modules.batchnorm._BatchNorm, nn.SyncBatchNorm))
            and getattr(module, 'track_running_stats', True)
            and module.running_mean is not None
            and module.running_var is not None)


def _fuse_conv_bn(conv: nn.Module, bn: nn.Module) -> nn.Module:
    """Fuse conv and bn into one module.

    Args:
        conv (nn.Module): Conv to be fused.
        bn (nn.Module): BN to be fused.

    Returns:
        nn.Module: Fused module.
    """
    with torch.no_grad():
        conv_w = conv.weight
        conv_b = conv.bias if conv.bias is not None else torch.zeros_like(
            bn.running_mean)
        bn_w = bn.weight if bn.weight is not None else torch.ones_like(
            bn.running_var)
        bn_b = bn.bias if bn.bias is not None else torch.zeros_like(
            bn.running_mean)

        factor = bn_w / torch.sqrt(bn.running_var + bn.eps)
        conv.weight = nn.Parameter(
            conv_w * factor.reshape([conv.out_channels, 1, 1, 1]))
        conv.bias = nn.Parameter((conv_b - bn.running_mean) * factor + bn_b)
    return conv


def fuse_conv_bn(module: nn.Module) -> nn.Module:
    """Recursively fuse conv and bn in a module.

    During inference, the functionary of batch norm layers is turned off
    but only the mean and var alone channels are used, which exposes the
    chance to fuse it with the preceding conv layers to save computations and
    simplify network structures.

    Args:
        module (nn.Module): Module to be fused.

    Returns:
        nn.Module: Fused module.
    """
    if isinstance(module, ConvModule):
        conv_before_norm = (
            module.order.index('norm') == module.order.index('conv') + 1)
        if (module.with_norm and not module.with_spectral_norm
                and conv_before_norm and _is_fusible_conv(module.conv)
                and _is_fusible_bn(module.norm)):
            module.conv = _fuse_conv_bn(module.conv, module.norm)
            module._modules[module.norm_name] = nn.Identity()
        return module

    last_conv = None
    last_conv_name = None

    for name, child in module.named_children():
        if _is_fusible_bn(child):
            if last_conv is None:  # only fuse BN that is after Conv
                continue
            fused_conv = _fuse_conv_bn(last_conv, child)
            module._modules[last_conv_name] = fused_conv
            # To reduce changes, set BN as Identity instead of deleting it.
            module._modules[name] = nn.Identity()
            last_conv = None
        elif _is_fusible_conv(child):
            last_conv = child
            last_conv_name = name
        else:
            last_conv = None
            fuse_conv_bn(child)
    return module

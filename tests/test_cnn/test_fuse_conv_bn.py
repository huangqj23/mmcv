# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn

from mmcv.cnn import ConvModule, fuse_conv_bn


def test_fuse_conv_bn():
    inputs = torch.rand((1, 3, 5, 5))
    modules = nn.ModuleList()
    modules.append(nn.BatchNorm2d(3))
    modules.append(ConvModule(3, 5, 3, norm_cfg=dict(type='BN')))
    modules.append(ConvModule(5, 5, 3, norm_cfg=dict(type='BN')))
    modules = nn.Sequential(*modules)
    fused_modules = fuse_conv_bn(modules)
    assert torch.equal(modules(inputs), fused_modules(inputs))


def _randomize_bn(module):
    for m in module.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            if m.track_running_stats:
                m.running_mean.uniform_(-1, 1)
                m.running_var.uniform_(0.2, 3.0)
            if m.affine:
                m.weight.data.uniform_(0.5, 2.0)
                m.bias.data.uniform_(-1, 1)


def test_fuse_conv_bn_resnet_and_edge_cases():
    import mmcv.ops  # noqa: F401 - registers SAC
    from mmcv.cnn import VGG, ResNet

    torch.manual_seed(0)
    x = torch.randn(1, 3, 32, 32)

    # ResNet.eval() and VGG.eval() must return self
    resnet = ResNet(50).eval()
    assert resnet is not None
    vgg = VGG(11).eval()
    assert vgg is not None

    # ResNet-50 with non-trivial BN stats must match before and after fusing
    _randomize_bn(resnet)
    with torch.no_grad():
        before = resnet(x)
        after = fuse_conv_bn(resnet)(x)
    torch.testing.assert_close(before, after, rtol=1e-4, atol=1e-4)

    # Non-fusible convs (ConvWS, ConvAWS, SAC) and non-adjacent order must stay
    # numerically identical
    for cfg in [
            dict(conv_cfg=dict(type='ConvWS'), norm_cfg=dict(type='BN')),
            dict(conv_cfg=dict(type='ConvAWS'), norm_cfg=dict(type='BN')),
            dict(conv_cfg=dict(type='SAC'), norm_cfg=dict(type='BN')),
            dict(norm_cfg=dict(type='BN'), order=('conv', 'act', 'norm')),
            dict(norm_cfg=dict(type='BN', affine=False)),
            dict(norm_cfg=dict(type='BN', track_running_stats=False)),
    ]:
        mod = ConvModule(3, 8, 3, padding=1, **cfg).eval()
        _randomize_bn(mod)
        with torch.no_grad():
            y1 = mod(x)
            y2 = fuse_conv_bn(mod)(x)
        torch.testing.assert_close(y1, y2, rtol=1e-5, atol=1e-5)

    # Intervening ReLU prevents fusing Conv2d with BatchNorm2d
    seq = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(8)).eval()
    _randomize_bn(seq)
    with torch.no_grad():
        y1 = seq(x)
        y2 = fuse_conv_bn(seq)(x)
    torch.testing.assert_close(y1, y2, rtol=1e-5, atol=1e-5)

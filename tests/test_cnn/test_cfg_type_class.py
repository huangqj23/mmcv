# Copyright (c) OpenMMLab. All rights reserved.
"""``type`` written as a class must behave exactly like the registered name."""
import pytest
import torch
import torch.nn as nn
from mmengine.utils.dl_utils.parrots_wrapper import SyncBatchNorm

from mmcv.cnn import (ConvModule, build_norm_layer, build_upsample_layer,
                      upsample_method)
from mmcv.cnn.bricks import HSigmoid, Swish
from mmcv.cnn.bricks.wrappers import ConvTranspose2d
from mmcv.ops import CARAFEPack
from mmcv.utils.cfg_type import (cfg_type_matches, cfg_type_name,
                                 is_import_path, resolve_cfg_type)


def _same_init(a: nn.Module, b: nn.Module) -> bool:
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(
        torch.equal(sa[k], sb[k]) for k in sa)


@pytest.mark.parametrize('name,cls', [('Tanh', nn.Tanh),
                                      ('Sigmoid', nn.Sigmoid),
                                      ('PReLU', nn.PReLU), ('GELU', nn.GELU),
                                      ('HSigmoid', HSigmoid), ('Swish', Swish),
                                      ('ReLU', nn.ReLU), ('SiLU', nn.SiLU)])
def test_conv_module_act_inplace(name, cls):
    # Tanh & co. take no ``inplace``; a class type must not get one injected
    by_str = ConvModule(3, 8, 3, act_cfg=dict(type=name))
    by_cls = ConvModule(3, 8, 3, act_cfg=dict(type=cls))
    assert repr(by_str) == repr(by_cls)


def test_conv_module_leaky_relu_init():
    torch.manual_seed(0)
    by_str = ConvModule(
        3, 8, 3, act_cfg=dict(type='LeakyReLU', negative_slope=0.2))
    torch.manual_seed(0)
    by_cls = ConvModule(
        3, 8, 3, act_cfg=dict(type=nn.LeakyReLU, negative_slope=0.2))
    assert _same_init(by_str, by_cls)


def test_norm_sync_bn_and_gn():
    name_s, bn_s = build_norm_layer(dict(type='SyncBN'), 8)
    name_c, bn_c = build_norm_layer(dict(type=SyncBatchNorm), 8)
    assert name_s == name_c and type(bn_s) is type(bn_c)
    name_s, gn_s = build_norm_layer(dict(type='GN', num_groups=2), 8)
    name_c, gn_c = build_norm_layer(dict(type=nn.GroupNorm, num_groups=2), 8)
    assert name_s == name_c and repr(gn_s) == repr(gn_c)


@pytest.mark.parametrize('mode', ['nearest', 'bilinear'])
def test_upsample_mode_is_preserved(mode):
    by_str = build_upsample_layer(dict(type=mode, scale_factor=2))
    by_cls = build_upsample_layer(
        dict(type=nn.Upsample, scale_factor=2, mode=mode))
    assert repr(by_str) == repr(by_cls)
    x = torch.randn(1, 2, 5, 7)
    assert torch.equal(by_str(x), by_cls(x))


def test_upsample_class_default_mode():
    layer = build_upsample_layer(dict(type=nn.Upsample, scale_factor=2))
    assert layer.mode == 'nearest'


def test_upsample_method():
    assert upsample_method(None) is None
    assert upsample_method(dict(type=None)) is None
    for s in ('deconv', 'nearest', 'bilinear', 'carafe', 'pixel_shuffle'):
        assert upsample_method(dict(type=s)) == s
    assert upsample_method(dict(type=nn.Upsample)) == 'nearest'
    assert upsample_method(dict(type=nn.Upsample,
                                mode='bilinear')) == 'bilinear'
    assert upsample_method(dict(type=ConvTranspose2d)) == 'deconv'
    assert upsample_method(dict(type=CARAFEPack)) == 'carafe'


def test_import_path_types():
    """``Config.dump`` writes a class ``type`` as its import path."""
    by_cls = build_upsample_layer(
        dict(type=nn.Upsample, scale_factor=2, mode='bilinear'))
    by_path = build_upsample_layer(
        dict(type='torch.nn.Upsample', scale_factor=2, mode='bilinear'))
    assert repr(by_cls) == repr(by_path)
    layer = build_upsample_layer(
        dict(type='torch.nn.Upsample', scale_factor=2))
    assert layer.mode == 'nearest'
    assert upsample_method(dict(type='mmcv.cnn.ConvTranspose2d')) == 'deconv'
    assert upsample_method(dict(type='mmcv.ops.CARAFEPack')) == 'carafe'
    assert upsample_method(dict(type='torch.nn.Upsample',
                                mode='bilinear')) == 'bilinear'


def test_batched_nms_type_forms():
    from mmcv.ops import batched_nms, nms
    torch.manual_seed(0)
    boxes = torch.rand(30, 4) * 50
    boxes[:, 2:] += boxes[:, :2]
    scores, idxs = torch.rand(30), torch.randint(0, 3, (30, ))
    ref = batched_nms(boxes, scores, idxs, dict(type='nms', iou_threshold=0.3))
    for t in (nms, 'mmcv.ops.nms'):
        out = batched_nms(boxes, scores, idxs, dict(type=t, iou_threshold=0.3))
        assert torch.equal(ref[0], out[0]) and torch.equal(ref[1], out[1])


# ---- mmcv.utils.cfg_type ----

_TYPES = [
    'BN', 'mmdet.BN', nn.BatchNorm2d, 'torch.nn.BatchNorm2d', nn.LeakyReLU,
    SyncBatchNorm, CARAFEPack, 'mmcv.ops.CARAFEPack', ConvTranspose2d,
    nn.Linear, 'not.a.module', None
]
_NAMES = [('BN', ), ('BN2d', 'IN'), ('BatchNorm2d', ), (nn.BatchNorm2d, ),
          ('SyncBN', ), ('LeakyReLU', ), ('carafe', 'deconv'), ('Linear', ),
          (None, 'BN')]


def test_cfg_type_matches():
    # a registered name only equals itself, a class also its other names
    assert cfg_type_matches('BN', 'BN') and not cfg_type_matches('BN', 'BN2d')
    assert not cfg_type_matches('mmdet.BN', 'BN')
    for t in (nn.BatchNorm2d, 'torch.nn.BatchNorm2d'):
        for name in ('BN', 'BN2d', 'BatchNorm2d', nn.BatchNorm2d):
            assert cfg_type_matches(t, name)
        assert not cfg_type_matches(t, 'BN1d', 'IN', nn.BatchNorm1d, None)
    assert cfg_type_matches(None, None) and not cfg_type_matches(None, 'BN')
    assert not cfg_type_matches('not.a.module', 'BN', None)


def test_cfg_type_name():
    assert cfg_type_name('mmdet.BN') == 'mmdet.BN'
    assert cfg_type_name(nn.BatchNorm2d) == 'BN'
    assert cfg_type_name('torch.nn.BatchNorm2d') == 'BN'
    assert cfg_type_name('not.a.module') == 'not.a.module'


def test_child_registry(monkeypatch):
    # names registered in a downstream codebase count too
    from mmengine.registry import MODELS, Registry
    monkeypatch.setattr(MODELS, '_children', dict(MODELS.children))
    child = Registry('model', parent=MODELS, scope='mmcv_test_scope')

    @child.register_module(name='MyNorm')
    class Norm(nn.BatchNorm2d):
        pass

    assert cfg_type_matches(Norm, 'MyNorm')
    assert cfg_type_matches(Norm, 'mmcv_test_scope.MyNorm')
    assert not cfg_type_matches(Norm, 'BN')
    assert cfg_type_name(Norm) == 'MyNorm'


def test_resolve_cfg_type():
    for t in ('BN', nn.BatchNorm2d, 'torch.nn.BatchNorm2d'):
        assert resolve_cfg_type(t) is nn.BatchNorm2d
    with pytest.raises(KeyError):
        resolve_cfg_type('NoSuchLayer')
    with pytest.raises(TypeError):
        resolve_cfg_type(1)


def test_same_as_the_mmengine_fork():
    fork = pytest.importorskip(
        'mmengine.registry.cfg_type',
        reason='only the mmengine fork of this branch has these functions')
    for t in _TYPES:
        assert is_import_path(t) == fork.is_import_path(t)
        assert cfg_type_name(t) == fork.cfg_type_name(t)
        for names in _NAMES:
            assert cfg_type_matches(t, *names) == fork.cfg_type_matches(
                t, *names), (t, names)

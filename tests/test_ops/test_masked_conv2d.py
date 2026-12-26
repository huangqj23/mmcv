# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
import pytest
import torch

from mmcv.utils import IS_CUDA_AVAILABLE, IS_MLU_AVAILABLE

if IS_MLU_AVAILABLE:
    torch.backends.cnnl.allow_tf32 = False
    torch.backends.mlu.matmul.allow_tf32 = False


class TestMaskedConv2d:

    @pytest.mark.parametrize('device', [
        pytest.param(
            'cuda',
            marks=pytest.mark.skipif(
                not IS_CUDA_AVAILABLE, reason='requires CUDA support')),
        pytest.param(
            'mlu',
            marks=pytest.mark.skipif(
                not IS_MLU_AVAILABLE, reason='requires MLU support'))
    ])
    def test_masked_conv2d_all_close(self, device):
        from mmcv.ops import MaskedConv2d
        np_input = np.load(
            'tests/data/for_masked_conv2d/masked_conv2d_for_input.npy')
        np_mask = np.load(
            'tests/data/for_masked_conv2d/masked_conv2d_for_mask.npy')
        np_weight = np.load(
            'tests/data/for_masked_conv2d/masked_conv2d_for_weight.npy')
        np_bias = np.load(
            'tests/data/for_masked_conv2d/masked_conv2d_for_bias.npy')
        np_output = np.load(
            'tests/data/for_masked_conv2d/masked_conv2d_for_output.npy')
        input = torch.tensor(np_input, dtype=torch.float, device=device)
        mask = torch.tensor(np_mask, dtype=torch.float, device=device)
        weight = torch.tensor(np_weight, dtype=torch.float, device=device)
        bias = torch.tensor(np_bias, dtype=torch.float, device=device)
        conv = MaskedConv2d(3, 3, 3, 1, 1).to(device)
        conv.weight = torch.nn.Parameter(weight)
        conv.bias = torch.nn.Parameter(bias)
        output = conv(input, mask)
        assert np.allclose(output.data.cpu().numpy(), np_output, 1e-3)

    @pytest.mark.parametrize('kwargs', [
        dict(stride=2),
        dict(dilation=2),
        dict(groups=2),
    ])
    def test_unsupported_with_a_mask(self, kwargs):
        # these used to be ignored: the output was that of the default
        from mmcv.ops import MaskedConv2d
        conv = MaskedConv2d(2, 2, 3, padding=1, **kwargs)
        x = torch.rand(1, 2, 8, 8)
        with pytest.raises(ValueError, match=list(kwargs)[0]):
            conv(x, torch.ones(1, 8, 8))
        # without a mask it is an ordinary nn.Conv2d
        plain = torch.nn.functional.conv2d(
            x, conv.weight, conv.bias, padding=1, **kwargs)
        assert torch.equal(conv(x), plain)

    def test_backward_raises(self):
        # it used to return no gradient, without a word
        from mmcv.ops import MaskedConv2d
        conv = MaskedConv2d(2, 2, 3, padding=1)
        out = conv(torch.rand(1, 2, 8, 8), torch.zeros(1, 8, 8))
        with pytest.raises(NotImplementedError, match='no backward'):
            out.sum().backward()

    @pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason='requires CUDA support')
    def test_without_bias(self):
        from mmcv.ops import MaskedConv2d
        conv = MaskedConv2d(2, 4, 3, padding=1, bias=False).cuda()
        x = torch.rand(1, 2, 8, 8).cuda()
        with torch.no_grad():
            torch.testing.assert_close(
                conv(x,
                     torch.ones(1, 8, 8).cuda()), conv(x))

    @pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason='requires CUDA support')
    def test_mask_spatial_mismatch_raises(self):
        from mmcv.ops import MaskedConv2d
        conv = MaskedConv2d(2, 4, 3, padding=0).cuda()
        x = torch.rand(1, 2, 8, 8, device='cuda')
        # output is (6, 6), so an (8, 8) mask must raise instead of OOB write
        bad_mask = torch.ones(1, 8, 8, device='cuda')
        with pytest.raises(ValueError, match='must match output size'):
            with torch.no_grad():
                conv(x, bad_mask)

    @pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason='requires CUDA support')
    def test_empty_mask_indices_ops(self):
        from mmcv.utils import ext_loader
        ext_loader.load()
        im = torch.rand(1, 3, 6, 6, device='cuda')
        empty = torch.empty(0, dtype=torch.long, device='cuda')
        col = torch.ops.mmcv.masked_im2col_forward(im, empty, empty, 3, 3, 1,
                                                   1)
        assert col.shape == (27, 0)
        out = torch.ops.mmcv.masked_col2im_forward(
            torch.empty(4, 0, device='cuda'), empty, empty, 6, 6, 4)
        assert out.shape == (1, 4, 6, 6) and torch.equal(
            out, torch.zeros_like(out))

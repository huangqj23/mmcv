# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
import torch
import torch.nn.functional as F


class TestBilinearGridSample:

    def _test_bilinear_grid_sample(self,
                                   dtype=torch.float,
                                   align_corners=False,
                                   multiplier=1,
                                   precision=1e-3):
        from mmcv.ops.point_sample import bilinear_grid_sample

        input = torch.rand(1, 1, 20, 20, dtype=dtype)
        grid = torch.Tensor([[[1, 0, 0], [0, 1, 0]]])
        grid = F.affine_grid(
            grid, (1, 1, 15, 15), align_corners=align_corners).type_as(input)
        grid *= multiplier

        out = bilinear_grid_sample(input, grid, align_corners=align_corners)
        ref_out = F.grid_sample(input, grid, align_corners=align_corners)

        assert np.allclose(out.data.detach().cpu().numpy(),
                           ref_out.data.detach().cpu().numpy(), precision)

    def test_bilinear_grid_sample(self):
        self._test_bilinear_grid_sample(torch.double, False)
        self._test_bilinear_grid_sample(torch.double, True)
        self._test_bilinear_grid_sample(torch.float, False)
        self._test_bilinear_grid_sample(torch.float, True)
        self._test_bilinear_grid_sample(torch.float, False)
        self._test_bilinear_grid_sample(torch.float, True, 5)
        self._test_bilinear_grid_sample(torch.float, False, 10)
        self._test_bilinear_grid_sample(torch.float, True, -6)
        self._test_bilinear_grid_sample(torch.float, False, -10)
        self._test_bilinear_grid_sample(torch.double, True, 5)
        self._test_bilinear_grid_sample(torch.double, False, 10)
        self._test_bilinear_grid_sample(torch.double, True, -6)
        self._test_bilinear_grid_sample(torch.double, False, -10)


class TestSimpleRoIAlign:

    def test_empty_unsorted_fp16_and_repr(self):
        import pytest

        from mmcv.ops import SimpleRoIAlign
        layer = SimpleRoIAlign((2, 2), spatial_scale=0.125)
        assert repr(layer) == (
            'SimpleRoIAlign(output_size=(2, 2), spatial_scale=0.125)')

        devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
        for device in devices:
            feat = torch.randn(2, 4, 16, 16, device=device, requires_grad=True)
            # empty rois
            empty = torch.empty((0, 5), device=device)
            out_empty = layer(feat, empty)
            assert out_empty.shape == (0, 4, 2, 2)
            out_empty.sum().backward()
            assert torch.equal(feat.grad, torch.zeros_like(feat))

            # unsorted batch indices must preserve RoI order
            rois = torch.tensor(
                [[1., 8., 8., 40., 40.], [0., 0., 0., 64., 64.],
                 [1., 16., 16., 48., 48.]],
                device=device)
            out = layer(feat.detach(), rois)
            refs = torch.cat(
                [layer(feat.detach(), rois[i:i + 1]) for i in range(3)], dim=0)
            torch.testing.assert_close(out, refs)

            # out-of-range batch index must raise
            bad_rois = torch.tensor([[5., 0., 0., 16., 16.]], device=device)
            with pytest.raises(ValueError, match='batch index'):
                layer(feat.detach(), bad_rois)

            # fp16 features with fp32 rois
            out_half = layer(feat.detach().half(), rois)
            assert out_half.dtype == torch.half
            torch.testing.assert_close(
                out_half.float(), out, rtol=1e-2, atol=1e-2)

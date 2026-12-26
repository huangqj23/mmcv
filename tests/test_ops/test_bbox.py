# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
import pytest
import torch
from mmengine.utils import digit_version

from mmcv.utils import (IS_CUDA_AVAILABLE, IS_MLU_AVAILABLE, IS_MPS_AVAILABLE,
                        IS_NPU_AVAILABLE)


class TestBBox:

    def _test_bbox_overlaps(self, device='cpu', dtype=torch.float):
        from mmcv.ops import bbox_overlaps
        b1 = torch.tensor([[1.0, 1.0, 3.0, 4.0], [2.0, 2.0, 3.0, 4.0],
                           [7.0, 7.0, 8.0, 8.0]]).to(device).type(dtype)
        b2 = torch.tensor([[0.0, 2.0, 2.0, 5.0], [2.0, 1.0, 3.0,
                                                  3.0]]).to(device).type(dtype)
        should_output = np.array([[0.33333334, 0.5], [0.2, 0.5], [0.0, 0.0]])
        out = bbox_overlaps(b1, b2, offset=1)
        assert np.allclose(out.cpu().numpy(), should_output, 1e-2)

        b1 = torch.tensor([[1.0, 1.0, 3.0, 4.0], [2.0, 2.0, 3.0,
                                                  4.0]]).to(device).type(dtype)
        b2 = torch.tensor([[0.0, 2.0, 2.0, 5.0], [2.0, 1.0, 3.0,
                                                  3.0]]).to(device).type(dtype)
        should_output = np.array([0.33333334, 0.5])
        out = bbox_overlaps(b1, b2, aligned=True, offset=1)
        assert np.allclose(out.cpu().numpy(), should_output, 1e-2)

        b1 = torch.tensor([[0.0, 0.0, 3.0, 3.0]]).to(device).type(dtype)
        b2 = torch.tensor([[4.0, 0.0, 5.0, 3.0], [3.0, 0.0, 4.0, 3.0],
                           [2.0, 0.0, 3.0, 3.0], [1.0, 0.0, 2.0,
                                                  3.0]]).to(device).type(dtype)
        should_output = np.array([0, 0.2, 0.5, 0.5])
        out = bbox_overlaps(b1, b2, offset=1)
        assert np.allclose(out.cpu().numpy(), should_output, 1e-2)

        b1 = torch.tensor([[10.0 + i, 10.0 + i, 30.0 + i, 30.0 + i]
                           for i in range(1000)]).to(device).type(dtype)
        b2 = torch.tensor([[20.0 + i, 20.0 + i, 40.0 + i, 40.0 + i]
                           for i in range(1000)]).to(device).type(dtype)
        should_output = np.array([1 / 7] * 1000)
        out = bbox_overlaps(b1, b2, aligned=True)
        assert np.allclose(out.cpu().numpy(), should_output, 1e-2)

    @pytest.mark.parametrize('device', [
        'cpu',
        pytest.param(
            'cuda',
            marks=pytest.mark.skipif(
                not IS_CUDA_AVAILABLE, reason='requires CUDA support')),
        pytest.param(
            'mlu',
            marks=pytest.mark.skipif(
                not IS_MLU_AVAILABLE, reason='requires MLU support')),
        pytest.param(
            'mps',
            marks=pytest.mark.skipif(
                not IS_MPS_AVAILABLE
                or digit_version(torch.__version__) >= digit_version('2.1.0'),
                reason='requires MPS support')),
        pytest.param(
            'npu',
            marks=pytest.mark.skipif(
                not IS_NPU_AVAILABLE, reason='requires NPU support'))
    ])
    def test_bbox_overlaps_float(self, device):
        self._test_bbox_overlaps(device, dtype=torch.float)

    @pytest.mark.parametrize('device', [
        'cpu',
        pytest.param(
            'cuda',
            marks=pytest.mark.skipif(
                not IS_CUDA_AVAILABLE, reason='requires CUDA support')),
        pytest.param(
            'mlu',
            marks=pytest.mark.skipif(
                not IS_MLU_AVAILABLE, reason='requires MLU support')),
        pytest.param(
            'npu',
            marks=pytest.mark.skipif(
                not IS_NPU_AVAILABLE, reason='requires NPU support'))
    ])
    def test_bbox_overlaps_half(self, device):
        self._test_bbox_overlaps(device, dtype=torch.half)

    @pytest.mark.parametrize('device', [
        'cpu',
        pytest.param(
            'cuda',
            marks=pytest.mark.skipif(
                not IS_CUDA_AVAILABLE, reason='requires CUDA support'))
    ])
    def test_bbox_overlaps_double(self, device):
        from mmcv.ops import bbox_overlaps
        self._test_bbox_overlaps(device, dtype=torch.double)
        # double precision must not be truncated through float32 fmaxf/fminf
        b1 = torch.tensor([[0., 0., 1., 1.]],
                          device=device,
                          dtype=torch.double)
        b2 = torch.tensor([[1e-10, 0., 1., 1.]],
                          device=device,
                          dtype=torch.double)
        out = bbox_overlaps(b1, b2)
        expected = torch.tensor([[1.0 - 1e-10]],
                                device=device,
                                dtype=torch.double)
        torch.testing.assert_close(out, expected, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize('mode', ['iou', 'iof'])
    @pytest.mark.parametrize('dtype', [torch.float, torch.half, torch.double])
    @pytest.mark.parametrize('device', [
        'cpu',
        pytest.param(
            'cuda',
            marks=pytest.mark.skipif(
                not IS_CUDA_AVAILABLE, reason='requires CUDA support'))
    ])
    def test_no_area_is_no_overlap(self, mode, dtype, device):
        from mmcv.ops import bbox_overlaps
        points = torch.tensor([[0., 0, 0, 0], [3, 3, 3, 3]],
                              device=device,
                              dtype=dtype)
        boxes = torch.cat([
            points,
            torch.tensor([[0., 0, 4, 4]], device=device, dtype=dtype)
        ])
        ious = bbox_overlaps(boxes, boxes, mode)
        assert ious.tolist() == [[0, 0, 0], [0, 0, 0], [0, 0, 1]]
        ious = bbox_overlaps(points, points, mode, aligned=True)
        assert ious.tolist() == [0, 0]

    @pytest.mark.parametrize('dtype', [torch.float, torch.half, torch.double])
    @pytest.mark.parametrize('device', [
        'cpu',
        pytest.param(
            'cuda',
            marks=pytest.mark.skipif(
                not IS_CUDA_AVAILABLE, reason='requires CUDA support'))
    ])
    def test_nan_boxes_give_nan(self, dtype, device):
        # a diverged model must not look like one without overlaps
        from mmcv.ops import bbox_overlaps
        good = torch.tensor([[0., 0, 4, 4]], device=device, dtype=dtype)
        for i in range(4):
            bad = good.clone()
            bad[0, i] = float('nan')
            for mode in ('iou', 'iof'):
                assert bbox_overlaps(good, bad, mode).isnan().all()
                assert bbox_overlaps(bad, good, mode).isnan().all()

    @pytest.mark.parametrize('device', [
        'cpu',
        pytest.param(
            'cuda',
            marks=pytest.mark.skipif(
                not IS_CUDA_AVAILABLE, reason='requires CUDA support'))
    ])
    def test_unaligned_contiguous_slice(self, device):
        # float4 loads on CUDA require 16-byte alignment; a contiguous slice
        # starting at a 4-byte offset must fall back to scalar loads
        from mmcv.ops import bbox_overlaps
        buf = torch.tensor([999., 0., 0., 10., 10., 5., 5., 15., 15.],
                           device=device)
        b1 = buf[1:5].view(1, 4)
        b2 = buf[5:9].view(1, 4)
        assert b1.is_contiguous() and b2.is_contiguous()
        out = bbox_overlaps(b1, b2)
        torch.testing.assert_close(out,
                                   torch.tensor([[25. / 175.]], device=device))

    @pytest.mark.parametrize('dtype', [torch.half, torch.bfloat16])
    @pytest.mark.parametrize('device', [
        'cpu',
        pytest.param(
            'cuda',
            marks=pytest.mark.skipif(
                not IS_CUDA_AVAILABLE, reason='requires CUDA support'))
    ])
    def test_area_beyond_the_range_of_half(self, device, dtype):
        # from 256 x 256 on; the CUDA kernel used to return inf
        from mmcv.ops import bbox_overlaps
        boxes = torch.tensor([[0., 0, 1024, 1024], [0, 0, 1024, 512]])
        boxes = boxes.to(device, dtype)
        ious = bbox_overlaps(boxes, boxes)
        assert ious.dtype == dtype
        assert ious.tolist() == [[1, 0.5], [0.5, 1]]

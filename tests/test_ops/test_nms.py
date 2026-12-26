# Copyright (c) OpenMMLab. All rights reserved.
import mmengine
import numpy as np
import pytest
import torch

from mmcv.utils import IS_CUDA_AVAILABLE, IS_MLU_AVAILABLE

DEVICES = [
    'cpu',
    pytest.param(
        'cuda',
        marks=pytest.mark.skipif(
            not IS_CUDA_AVAILABLE, reason='requires CUDA support'))
]


class Testnms:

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
    def test_nms_allclose(self, device):
        from mmcv.ops import nms
        np_boxes = np.array([[6.0, 3.0, 8.0, 7.0], [3.0, 6.0, 9.0, 11.0],
                             [3.0, 7.0, 10.0, 12.0], [1.0, 4.0, 13.0, 7.0]],
                            dtype=np.float32)
        np_scores = np.array([0.6, 0.9, 0.7, 0.2], dtype=np.float32)
        np_inds = np.array([1, 0, 3])
        np_dets = np.array([[3.0, 6.0, 9.0, 11.0, 0.9],
                            [6.0, 3.0, 8.0, 7.0, 0.6],
                            [1.0, 4.0, 13.0, 7.0, 0.2]])
        boxes = torch.from_numpy(np_boxes)
        scores = torch.from_numpy(np_scores)
        dets, inds = nms(boxes, scores, iou_threshold=0.3, offset=0)
        assert np.allclose(dets, np_dets)  # test cpu
        assert np.allclose(inds, np_inds)  # test cpu
        dets, inds = nms(
            boxes.to(device), scores.to(device), iou_threshold=0.3, offset=0)
        assert np.allclose(dets.cpu().numpy(), np_dets)  # test gpu
        assert np.allclose(inds.cpu().numpy(), np_inds)  # test gpu

    def test_softnms_allclose(self):
        from mmcv.ops import soft_nms
        np_boxes = np.array([[6.0, 3.0, 8.0, 7.0], [3.0, 6.0, 9.0, 11.0],
                             [3.0, 7.0, 10.0, 12.0], [1.0, 4.0, 13.0, 7.0]],
                            dtype=np.float32)
        np_scores = np.array([0.6, 0.9, 0.7, 0.2], dtype=np.float32)

        np_output = {
            'linear': {
                'dets':
                np.array(
                    [[3., 6., 9., 11., 0.9], [6., 3., 8., 7., 0.6],
                     [3., 7., 10., 12., 0.29024392], [1., 4., 13., 7., 0.2]],
                    dtype=np.float32),
                'inds':
                np.array([1, 0, 2, 3], dtype=np.int64)
            },
            'gaussian': {
                'dets':
                np.array([[3., 6., 9., 11., 0.9], [6., 3., 8., 7., 0.59630775],
                          [3., 7., 10., 12., 0.35275510],
                          [1., 4., 13., 7., 0.18650459]],
                         dtype=np.float32),
                'inds':
                np.array([1, 0, 2, 3], dtype=np.int64)
            },
            'naive': {
                'dets':
                np.array([[3., 6., 9., 11., 0.9], [6., 3., 8., 7., 0.6],
                          [1., 4., 13., 7., 0.2]],
                         dtype=np.float32),
                'inds':
                np.array([1, 0, 3], dtype=np.int64)
            }
        }

        boxes = torch.from_numpy(np_boxes)
        scores = torch.from_numpy(np_scores)

        configs = [[0.3, 0.5, 0.01, 'linear'], [0.3, 0.5, 0.01, 'gaussian'],
                   [0.3, 0.5, 0.01, 'naive']]

        for iou, sig, mscore, m in configs:
            dets, inds = soft_nms(
                boxes,
                scores,
                iou_threshold=iou,
                sigma=sig,
                min_score=mscore,
                method=m)
            assert np.allclose(dets.cpu().numpy(), np_output[m]['dets'])
            assert np.allclose(inds.cpu().numpy(), np_output[m]['inds'])

        if torch.cuda.is_available():
            boxes = boxes.cuda()
            scores = scores.cuda()
            for iou, sig, mscore, m in configs:
                dets, inds = soft_nms(
                    boxes,
                    scores,
                    iou_threshold=iou,
                    sigma=sig,
                    min_score=mscore,
                    method=m)
                assert np.allclose(dets.cpu().numpy(), np_output[m]['dets'])
                assert np.allclose(inds.cpu().numpy(), np_output[m]['inds'])

    def test_nms_match(self):
        from mmcv.ops import nms, nms_match
        iou_thr = 0.6
        # empty input
        empty_dets = np.array([])
        assert len(nms_match(empty_dets, iou_thr)) == 0

        # non empty ndarray input
        np_dets = np.array(
            [[49.1, 32.4, 51.0, 35.9, 0.9], [49.3, 32.9, 51.0, 35.3, 0.9],
             [35.3, 11.5, 39.9, 14.5, 0.4], [35.2, 11.7, 39.7, 15.7, 0.3]],
            dtype=np.float32)
        np_groups = nms_match(np_dets, iou_thr)
        assert isinstance(np_groups[0], np.ndarray)
        assert len(np_groups) == 2
        tensor_dets = torch.from_numpy(np_dets)
        boxes = tensor_dets[:, :4]
        scores = tensor_dets[:, 4]
        nms_keep_inds = nms(boxes.contiguous(), scores.contiguous(),
                            iou_thr)[1]
        assert {g[0].item() for g in np_groups} == set(nms_keep_inds.tolist())

        # non empty tensor input
        tensor_dets = torch.from_numpy(np_dets)
        tensor_groups = nms_match(tensor_dets, iou_thr)
        assert isinstance(tensor_groups[0], torch.Tensor)
        for i in range(len(tensor_groups)):
            assert np.equal(tensor_groups[i].numpy(), np_groups[i]).all()

        # input of wrong shape
        wrong_dets = np.zeros((2, 3))
        with pytest.raises(AssertionError):
            nms_match(wrong_dets, iou_thr)

    @pytest.mark.parametrize('dtype',
                             [torch.half, torch.bfloat16, torch.double])
    @pytest.mark.parametrize('device', DEVICES)
    def test_dtypes(self, dtype, device):
        # the kernels read float32 boxes, and used to reject anything else
        from mmcv.ops import nms, nms_match, soft_nms
        torch.manual_seed(0)
        # exact in every dtype, so that the overlaps are the same
        boxes = torch.randint(0, 64, (30, 4), device=device).float()
        boxes[:, 2:] += boxes[:, :2] + 1
        scores = torch.randperm(30, device=device).float() / 32
        dets = torch.cat([boxes, scores[:, None]], 1)
        for fn in (nms, soft_nms):
            ref_dets, ref_inds = fn(boxes, scores, 0.3)
            out_dets, out_inds = fn(boxes.to(dtype), scores.to(dtype), 0.3)
            assert out_dets.dtype == dtype
            assert torch.equal(out_inds, ref_inds)
            assert torch.equal(out_dets, ref_dets.to(dtype))
        groups, ref_groups = nms_match(dets.to(dtype),
                                       0.3), nms_match(dets, 0.3)
        assert len(groups) == len(ref_groups)
        assert all(torch.equal(a, b) for a, b in zip(groups, ref_groups))

    def test_nms_sorts_double_scores_as_double(self):
        from mmcv.ops import nms
        boxes = torch.tensor([[0., 0, 10, 10], [0, 0, 10, 10]])
        scores = torch.tensor([0.5, 0.5 + 1e-12], dtype=torch.double)
        assert nms(boxes, scores, 0.5)[1].tolist() == [1]

    @pytest.mark.parametrize('nms_type', ['nms', 'soft_nms'])
    @pytest.mark.parametrize('class_agnostic', [True, False])
    @pytest.mark.parametrize('device', DEVICES)
    def test_batched_nms_empty(self, nms_type, class_agnostic, device):
        from mmcv.ops import batched_nms
        empty = torch.empty(0, device=device)
        dets, keep = batched_nms(
            empty.reshape(0, 4), empty, empty.long(),
            dict(type=nms_type, iou_threshold=0.5), class_agnostic)
        assert dets.shape == (0, 5) and dets.dtype == torch.float
        assert keep.shape == (0, ) and keep.dtype == torch.long

    @pytest.mark.parametrize('dtype',
                             [torch.half, torch.bfloat16, torch.double])
    @pytest.mark.parametrize('nms_type', ['nms', 'soft_nms'])
    @pytest.mark.parametrize('split_thr', [1, 10000])
    @pytest.mark.parametrize('device', DEVICES)
    def test_batched_nms_box_dtypes(self, dtype, nms_type, split_thr, device):
        # 80 classes: the class offsets do not fit float16 / bfloat16 boxes
        from mmcv.ops import batched_nms
        torch.manual_seed(0)
        boxes = torch.randint(0, 64, (200, 4), device=device).float()
        boxes[:, 2:] += boxes[:, :2] + 1
        scores = (torch.randperm(200).float() / 256).to(device, dtype)
        idxs = torch.randint(0, 80, (200, ), device=device)
        cfg = dict(type=nms_type, iou_threshold=0.3, split_thr=split_thr)
        ref_dets, ref_keep = batched_nms(boxes, scores, idxs, cfg)
        dets, keep = batched_nms(boxes.to(dtype), scores, idxs, cfg)
        assert dets.dtype == dtype
        assert torch.equal(keep, ref_keep)
        assert torch.equal(dets, ref_dets.to(dtype))

    def test_batched_nms_unknown_type(self):
        from mmcv.ops import batched_nms
        boxes = torch.tensor([[0., 0, 10, 10]])
        with pytest.raises(ValueError, match='unknown nms type'):
            batched_nms(boxes, torch.ones(1),
                        torch.zeros(1).long(), dict(type='not_an_nms'))

    def test_batched_nms_half_scores(self):
        # the split path (at least split_thr boxes) wrote the float32 scores
        # of dets into a float16 buffer and failed (OneDL 6c39d1c)
        from mmcv.ops import batched_nms
        torch.manual_seed(0)
        boxes = torch.rand(30, 4) * 50
        boxes[:, 2:] += boxes[:, :2] + 1
        # distinct in float16, so both paths sort the same way
        scores = torch.linspace(0.1, 0.9, 30)[torch.randperm(30)]
        idxs = torch.randint(0, 3, (30, ))
        cfg = dict(iou_threshold=0.5)
        dets, keep = batched_nms(boxes, scores.half(), idxs,
                                 dict(cfg, split_thr=1))
        ref_dets, ref_keep = batched_nms(boxes, scores, idxs, cfg)
        assert torch.equal(keep, ref_keep)
        assert torch.equal(dets[:, :4], ref_dets[:, :4])

    def test_batched_nms(self):
        from mmcv.ops import batched_nms
        results = mmengine.load('./tests/data/batched_nms_data.pkl')

        nms_max_num = 100
        nms_cfg = dict(
            type='nms',
            iou_threshold=0.7,
            score_threshold=0.5,
            max_num=nms_max_num)
        boxes, keep = batched_nms(
            torch.from_numpy(results['boxes']),
            torch.from_numpy(results['scores']),
            torch.from_numpy(results['idxs']),
            nms_cfg,
            class_agnostic=False)

        nms_cfg.update(split_thr=100)
        seq_boxes, seq_keep = batched_nms(
            torch.from_numpy(results['boxes']),
            torch.from_numpy(results['scores']),
            torch.from_numpy(results['idxs']),
            nms_cfg,
            class_agnostic=False)

        assert torch.equal(keep, seq_keep)
        assert torch.equal(boxes, seq_boxes)
        assert torch.equal(keep,
                           torch.from_numpy(results['keep'][:nms_max_num]))

        nms_cfg = dict(type='soft_nms', iou_threshold=0.7)
        boxes, keep = batched_nms(
            torch.from_numpy(results['boxes']),
            torch.from_numpy(results['scores']),
            torch.from_numpy(results['idxs']),
            nms_cfg,
            class_agnostic=False)

        nms_cfg.update(split_thr=100)
        seq_boxes, seq_keep = batched_nms(
            torch.from_numpy(results['boxes']),
            torch.from_numpy(results['scores']),
            torch.from_numpy(results['idxs']),
            nms_cfg,
            class_agnostic=False)

        assert torch.equal(keep, seq_keep)
        assert torch.equal(boxes, seq_boxes)

        # test skip nms when `nms_cfg` is None
        seq_boxes, seq_keep = batched_nms(
            torch.from_numpy(results['boxes']),
            torch.from_numpy(results['scores']),
            torch.from_numpy(results['idxs']),
            None,
            class_agnostic=False)
        assert len(seq_keep) == len(results['boxes'])
        # assert score is descending order
        assert ((seq_boxes[:, -1][1:] - seq_boxes[:, -1][:-1]) < 0).all()

    @pytest.mark.parametrize('device', DEVICES)
    def test_batched_nms_negative_coords(self, device):
        from mmcv.ops import batched_nms
        boxes = torch.tensor(
            [[-10., -10., 0., 0.], [0., 0., 10., 10.], [-10., -10., 0., 0.]],
            device=device)
        scores = torch.tensor([0.9, 0.8, 0.7], device=device)
        idxs = torch.tensor([0, 1, 1], device=device)
        _, keep = batched_nms(boxes, scores, idxs,
                              dict(type='nms', iou_threshold=0.5))
        assert keep.tolist() == [0, 1, 2]

    @pytest.mark.parametrize('device', DEVICES)
    def test_batched_nms_class_agnostic_with_split_thr(self, device):
        from mmcv.ops import batched_nms
        boxes = torch.tensor([[0., 0., 10., 10.], [0., 0., 10., 10.]],
                             device=device)
        scores = torch.tensor([0.9, 0.8], device=device)
        idxs = torch.tensor([0, 1], device=device)
        _, keep = batched_nms(
            boxes,
            scores,
            idxs,
            dict(type='nms', iou_threshold=0.5, split_thr=1),
            class_agnostic=True)
        assert keep.tolist() == [0]

    @pytest.mark.parametrize('method', ['linear', 'gaussian', 'naive'])
    @pytest.mark.parametrize('device', DEVICES)
    def test_soft_nms_zero_area(self, method, device):
        from mmcv.ops import soft_nms
        boxes = torch.tensor([[0., 0., 0., 0.], [0., 0., 0., 0.]],
                             device=device)
        scores = torch.tensor([0.9, 0.8], device=device)
        dets, inds = soft_nms(boxes, scores, method=method)
        assert torch.isfinite(dets).all()
        assert inds.tolist() == [0, 1]

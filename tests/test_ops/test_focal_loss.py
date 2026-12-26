# Copyright (c) OpenMMLab. All rights reserved.
import locale
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from mmcv.utils import IS_CUDA_AVAILABLE, IS_MLU_AVAILABLE, IS_NPU_AVAILABLE

_USING_PARROTS = True
try:
    from parrots.autograd import gradcheck
except ImportError:
    from torch.autograd import gradcheck
    _USING_PARROTS = False

# torch.set_printoptions(precision=8, threshold=100)

inputs = [
    ([[1., 0], [0, 1.]], [0, 1]),
    ([[1., 0, -1.], [0, 1., 2.]], [2, 1]),
    ([[1e-6, 2e-6, 3e-6], [4e-6, 5e-5, 6e-4], [7e-3, 8e-2, 9e-1]], [1, 2, 0]),
]

softmax_outputs = [(0.00566451, [[-0.00657264, 0.00657264],
                                 [0.00657264, -0.00657264]]),
                   (0.34956908, [[0.10165970, 0.03739851, -0.13905823],
                                 [0.01227554, -0.10298023, 0.09070466]]),
                   (0.15754992, [[0.02590877, -0.05181759, 0.02590882],
                                 [0.02589641, 0.02589760, -0.05179400],
                                 [-0.07307514, 0.02234372, 0.05073142]])]

sigmoid_outputs = [(0.13562961, [[-0.00657264, 0.11185755],
                                 [0.11185755, -0.00657264]]),
                   (1.10251057, [[0.28808805, 0.11185755, -0.09602935],
                                 [0.11185755, -0.00657264, 0.40376765]]),
                   (0.42287254, [[0.07457182, -0.02485716, 0.07457201],
                                 [0.07457211, 0.07457669, -0.02483728],
                                 [-0.02462499, 0.08277918, 0.18050370]])]


class Testfocalloss:

    def _test_softmax(self, dtype=torch.float):
        if not torch.cuda.is_available():
            return
        from mmcv.ops import softmax_focal_loss
        alpha = 0.25
        gamma = 2.0
        for case, output in zip(inputs, softmax_outputs):
            np_x = np.array(case[0])
            np_y = np.array(case[1])
            np_x_grad = np.array(output[1])

            x = torch.from_numpy(np_x).cuda().type(dtype)
            x.requires_grad_()
            y = torch.from_numpy(np_y).cuda().long()

            loss = softmax_focal_loss(x, y, gamma, alpha, None, 'mean')
            loss.backward()

            assert np.allclose(loss.data.cpu().numpy(), output[0], 1e-2)
            assert np.allclose(x.grad.data.cpu(), np_x_grad, 1e-2)

    def _test_sigmoid(self, device, dtype=torch.float):
        from mmcv.ops import sigmoid_focal_loss
        alpha = 0.25
        gamma = 2.0
        for case, output in zip(inputs, sigmoid_outputs):
            np_x = np.array(case[0])
            np_y = np.array(case[1])
            np_x_grad = np.array(output[1])

            x = torch.from_numpy(np_x).to(device).type(dtype)
            x.requires_grad_()
            y = torch.from_numpy(np_y).to(device).long()

            loss = sigmoid_focal_loss(x, y, gamma, alpha, None, 'mean')
            loss.backward()

            assert np.allclose(loss.data.cpu().numpy(), output[0], 1e-2)
            assert np.allclose(x.grad.data.cpu(), np_x_grad, 1e-2)

    def _test_grad_softmax(self, dtype=torch.float):
        if not torch.cuda.is_available():
            return
        from mmcv.ops import SoftmaxFocalLoss
        alpha = 0.25
        gamma = 2.0
        for case in inputs:
            np_x = np.array(case[0])
            np_y = np.array(case[1])

            x = torch.from_numpy(np_x).cuda().type(dtype)
            x.requires_grad_()
            y = torch.from_numpy(np_y).cuda().long()

            floss = SoftmaxFocalLoss(gamma, alpha)
            if _USING_PARROTS:
                # gradcheck(floss, (x, y),
                #           no_grads=[y])
                pass
            else:
                gradcheck(floss, (x, y), eps=1e-2, atol=1e-2)

    def _test_grad_sigmoid(self, dtype=torch.float):
        if not torch.cuda.is_available():
            return
        from mmcv.ops import SigmoidFocalLoss
        alpha = 0.25
        gamma = 2.0
        for case in inputs:
            np_x = np.array(case[0])
            np_y = np.array(case[1])

            x = torch.from_numpy(np_x).cuda().type(dtype)
            x.requires_grad_()
            y = torch.from_numpy(np_y).cuda().long()

            floss = SigmoidFocalLoss(gamma, alpha)
            if _USING_PARROTS:
                # gradcheck(floss, (x, y),
                #           no_grads=[y])
                pass
            else:
                gradcheck(floss, (x, y), eps=1e-2, atol=1e-2)

    def test_softmax_float(self):
        self._test_softmax(dtype=torch.float)

    def test_softmax_half(self):
        self._test_softmax(dtype=torch.half)

    @pytest.mark.parametrize('device', [
        pytest.param(
            'npu',
            marks=pytest.mark.skipif(
                not IS_NPU_AVAILABLE, reason='requires NPU support')),
        pytest.param(
            'cuda',
            marks=pytest.mark.skipif(
                not IS_CUDA_AVAILABLE, reason='requires CUDA support')),
        pytest.param(
            'mlu',
            marks=pytest.mark.skipif(
                not IS_MLU_AVAILABLE, reason='requires MLU support'))
    ])
    def test_sigmoid_float(self, device):
        self._test_sigmoid(device=device, dtype=torch.float)

    @pytest.mark.parametrize('device', [
        pytest.param(
            'npu',
            marks=pytest.mark.skipif(
                not IS_NPU_AVAILABLE, reason='requires NPU support')),
        pytest.param(
            'cuda',
            marks=pytest.mark.skipif(
                not IS_CUDA_AVAILABLE, reason='requires CUDA support')),
        pytest.param(
            'mlu',
            marks=pytest.mark.skipif(
                not IS_MLU_AVAILABLE, reason='requires MLU support'))
    ])
    def test_sigmoid_half(self, device):
        self._test_sigmoid(device, dtype=torch.half)

    def test_grad_softmax_float(self):
        self._test_grad_softmax(dtype=torch.float)

    def test_grad_sigmoid_float(self):
        self._test_grad_sigmoid(dtype=torch.float)

    # ---- the Python side, without a GPU ----
    # empty input and the label-range check happen before the CUDA-only
    # kernel, so these run on CPU too.

    @pytest.mark.parametrize('reduction', ['none', 'mean', 'sum'])
    def test_empty_input(self, reduction):
        # no rows: a zero loss (not nan from mean's 1 / 0), with input.grad
        # still filled, and without launching a zero-size grid
        from mmcv.ops import sigmoid_focal_loss, softmax_focal_loss
        for fn, per_sample in ((sigmoid_focal_loss, False),
                               (softmax_focal_loss, True)):
            x = torch.zeros(0, 3, requires_grad=True)
            y = torch.zeros(0, dtype=torch.long)
            loss = fn(x, y, 2.0, 0.25, None, reduction)
            if reduction != 'none':
                shape: tuple = ()
            else:
                shape = (0, ) if per_sample else (0, 3)
            assert loss.shape == shape
            assert torch.equal(loss, torch.zeros(shape))
            loss.sum().backward()
            assert x.grad.shape == (0, 3)

    def test_target_out_of_range(self, monkeypatch):
        # with the check on, a label above the range raises a readable error
        # before the op, instead of the op's device-side assert
        from mmcv.ops import focal_loss
        monkeypatch.setattr(focal_loss, 'CHECK_TARGET_BOUNDS', True)
        x = torch.rand(4, 3)
        with pytest.raises(ValueError, match='at most 3 for 3 classes'):
            focal_loss.sigmoid_focal_loss(x, torch.tensor([0, 1, 2, 4]))
        # softmax has no background label, so num_classes itself is too big
        with pytest.raises(ValueError, match='at most 2 for 3 classes'):
            focal_loss.softmax_focal_loss(x, torch.tensor([0, 1, 2, 3]))
        # num_classes is the sigmoid background label, and negative labels are
        # background (sigmoid) or ignored (softmax)
        check = focal_loss._check_target_range
        check(torch.tensor([0, 1, 2, 3, -1]), 3, background=True)
        check(torch.tensor([0, 1, 2, -1]), 3, background=False)

    def test_bounds_check_can_be_disabled(self, monkeypatch):
        from mmcv.ops import focal_loss
        monkeypatch.setattr(focal_loss, 'CHECK_TARGET_BOUNDS', False)
        # the range check no longer raises; what comes after (here the op's
        # CUDA-only error, as the input is on the CPU) is not a ValueError
        try:
            focal_loss.sigmoid_focal_loss(
                torch.rand(4, 3), torch.tensor([0, 1, 2, 9]))
        except ValueError:
            pytest.fail('the bounds check ran although it was disabled')
        except Exception:
            pass

    @pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason='requires CUDA support')
    @pytest.mark.parametrize('fn_name', ['sigmoid', 'softmax'])
    def test_bfloat16(self, fn_name):
        # the kernels do not take bfloat16; the loss runs in float32
        import mmcv.ops as ops
        fn = getattr(ops, f'{fn_name}_focal_loss')
        torch.manual_seed(0)
        base = torch.randn(5, 4, device='cuda')
        y = torch.randint(0, 4, (5, ), device='cuda')

        xf = base.clone().requires_grad_()
        ref = fn(xf, y)
        ref.backward()

        xb = base.bfloat16().requires_grad_()
        out = fn(xb, y)
        out.backward()

        assert out.dtype == torch.bfloat16 and xb.grad.dtype == torch.bfloat16
        assert torch.allclose(out.float(), ref.detach(), atol=3e-2, rtol=3e-2)
        assert torch.allclose(xb.grad.float(), xf.grad, atol=3e-2, rtol=3e-2)

    @pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason='requires CUDA support')
    def test_sigmoid_background_label(self):
        # label == num_classes means every class negative; must be accepted
        from mmcv.ops import sigmoid_focal_loss
        x = torch.randn(3, 5, device='cuda', requires_grad=True)
        y = torch.full((3, ), 5, device='cuda', dtype=torch.long)
        loss = sigmoid_focal_loss(x, y)
        loss.backward()
        assert torch.isfinite(loss)
        assert torch.isfinite(x.grad).all()

    @pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason='requires CUDA support')
    def test_sigmoid_weight_of_background(self):
        # class weights do not scale background rows (label num_classes, or
        # negative); the kernels used to read weight[num_classes], past the
        # end. The weights are a view with a 7 there, which such a read finds.
        from mmcv.ops import sigmoid_focal_loss
        weight = torch.tensor([2., 0.5, 3., 7.], device='cuda')[:3]
        x = torch.randn(4, 3, device='cuda')
        y = torch.tensor([0, 3, 2, -1], device='cuda')
        losses, grads = [], []
        for w in (weight, None):
            xi = x.clone().requires_grad_()
            loss = sigmoid_focal_loss(xi, y, weight=w, reduction='none')
            loss.sum().backward()
            losses.append(loss)
            grads.append(xi.grad)
        scale = torch.tensor([2., 1., 3., 1.], device='cuda')[:, None]
        torch.testing.assert_close(losses[0], losses[1] * scale)
        torch.testing.assert_close(grads[0], grads[1] * scale)

    @pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason='requires CUDA support')
    @pytest.mark.parametrize('weighted', [False, True])
    def test_softmax_ignored_label(self, weighted):
        # a negative label ignores the row: loss and gradient 0, and the other
        # rows as without it. The kernels used to read softmax[-1] and
        # weight[-1]; the weights are a view with an inf there, which such a
        # read finds.
        from mmcv.ops import softmax_focal_loss
        weight = torch.tensor([float('inf'), 1., 2., 3., 4.], device='cuda')
        weight = weight[1:] if weighted else None
        x = torch.randn(3, 4, device='cuda')
        y = torch.tensor([-1, 1, 3], device='cuda')
        xi = x.clone().requires_grad_()
        loss = softmax_focal_loss(xi, y, weight=weight, reduction='none')
        loss.sum().backward()
        xk = x[1:].clone().requires_grad_()
        ref = softmax_focal_loss(xk, y[1:], weight=weight, reduction='none')
        ref.sum().backward()
        assert loss[0].item() == 0 and (xi.grad[0] == 0).all()
        torch.testing.assert_close(loss[1:], ref)
        torch.testing.assert_close(xi.grad[1:], xk.grad)

    @pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason='requires CUDA support')
    def test_ops_without_rows(self):
        # the registered ops, called directly, return empty results instead
        # of launching a zero-size grid
        from mmcv.utils import ext_loader
        ext_loader.load()
        ops = torch.ops.mmcv
        x = torch.zeros(0, 3, device='cuda')
        y = torch.zeros(0, dtype=torch.long, device='cuda')
        for w in (None, torch.ones(3, device='cuda')):
            args = (y, w, 2.0, 0.25)
            assert ops.sigmoid_focal_loss_forward(x, *args).shape == (0, 3)
            assert ops.sigmoid_focal_loss_backward(x, *args).shape == (0, 3)
            loss, softmax = ops.softmax_focal_loss_forward(x, *args)
            assert loss.shape == (0, ) and softmax.shape == (0, 3)
            grad = ops.softmax_focal_loss_backward(softmax, *args)
            assert grad.shape == (0, 3)

    @pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason='requires CUDA support')
    @pytest.mark.skipif(
        locale.getpreferredencoding(False).lower() not in ('utf-8', 'utf8'),
        reason='torch cannot read its own templates here; set PYTHONUTF8=1')
    @pytest.mark.parametrize('fn_name', ['sigmoid', 'softmax'])
    def test_compiled_empty_input(self, fn_name):
        # in a graph the ops themselves see the empty input; the mean is still
        # 0, not nan
        import mmcv.ops as ops
        fn = getattr(ops, f'{fn_name}_focal_loss')
        torch._dynamo.reset()
        compiled = torch.compile(fn, fullgraph=True, backend='aot_eager')
        x = torch.zeros(0, 3, device='cuda', requires_grad=True)
        y = torch.zeros(0, dtype=torch.long, device='cuda')
        loss = compiled(x, y)
        loss.backward()
        assert loss.item() == 0
        assert x.grad.shape == (0, 3)

    @pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason='requires CUDA support')
    @pytest.mark.parametrize('fn_name, label', [('sigmoid', 4),
                                                ('softmax', 3)])
    def test_label_above_range_asserts(self, fn_name, label):
        # with the Python check off (the default), a label above the range
        # fails an assertion on the device instead of being read out of
        # bounds. That leaves the CUDA context unusable, hence a subprocess.
        code = '\n'.join([
            'import torch',
            f'from mmcv.ops import {fn_name}_focal_loss as loss',
            'x = torch.randn(4, 3, device="cuda")',
            f'y = torch.tensor([0, 1, 2, {label}], device="cuda")',
            'loss(x, y)',
            'torch.cuda.synchronize()',
        ])
        result = subprocess.run([sys.executable, '-c', code],
                                capture_output=True,
                                text=True,
                                encoding='utf-8',
                                errors='replace',
                                env=dict(
                                    os.environ,
                                    MMCV_FOCAL_LOSS_CHECK='0',
                                    PYTHONUTF8='1'),
                                timeout=600)
        assert result.returncode != 0
        assert 'device-side assert' in result.stderr, result.stderr[-2000:]

    @pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason='requires CUDA support')
    def test_softmax_autocast_fp16(self):
        from mmcv.ops import softmax_focal_loss
        torch.manual_seed(0)
        lin = torch.nn.Linear(4, 3).cuda()
        x = torch.randn(6, 4, device='cuda', requires_grad=True)
        y = torch.randint(0, 3, (6, ), device='cuda')
        with torch.autocast('cuda', dtype=torch.float16):
            logits = lin(x)
            assert logits.dtype == torch.float16
            loss = softmax_focal_loss(logits, y)
        loss.backward()
        assert torch.isfinite(loss)
        assert torch.isfinite(x.grad).all()

    @pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason='requires CUDA support')
    @pytest.mark.parametrize('fn_name', ['sigmoid', 'softmax'])
    def test_fp16_large_logits_no_nan(self, fn_name):
        import mmcv.ops as ops
        fn = getattr(ops, f'{fn_name}_focal_loss')
        x = torch.tensor([[20.0, -20.0, 0.0], [-20.0, 20.0, -20.0]],
                         device='cuda',
                         dtype=torch.half,
                         requires_grad=True)
        y = torch.tensor([0, 1], device='cuda', dtype=torch.long)
        loss = fn(x, y, gamma=2.0, alpha=0.25)
        loss.backward()
        assert torch.isfinite(loss)
        assert torch.isfinite(x.grad).all()

    @pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason='requires CUDA support')
    def test_softmax_gamma_zero_saturated(self):
        from mmcv.ops import softmax_focal_loss
        x = torch.tensor([[30.0, -30.0], [-30.0, 30.0]],
                         device='cuda',
                         requires_grad=True)
        y = torch.tensor([0, 1], device='cuda', dtype=torch.long)
        loss = softmax_focal_loss(x, y, gamma=0.0, alpha=0.25)
        loss.backward()
        assert torch.isfinite(loss)
        assert torch.isfinite(x.grad).all()

    @pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason='requires CUDA support')
    def test_softmax_second_derivative_raises(self):
        from mmcv.ops import softmax_focal_loss
        x = torch.randn(4, 3, device='cuda', requires_grad=True)
        y = torch.randint(0, 3, (4, ), device='cuda')
        loss = softmax_focal_loss(x, y)
        grad, = torch.autograd.grad(loss, x, create_graph=True)
        with pytest.raises(NotImplementedError, match='second derivatives'):
            grad.sum().backward()

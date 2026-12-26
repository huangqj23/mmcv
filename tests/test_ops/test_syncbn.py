# Copyright (c) OpenMMLab. All rights reserved.
import os
import platform

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

if platform.system() == 'Windows':
    import regex as re
else:
    import re


class TestSyncBN:

    def dist_init(self):
        rank = int(os.environ['SLURM_PROCID'])
        world_size = int(os.environ['SLURM_NTASKS'])
        local_rank = int(os.environ['SLURM_LOCALID'])
        node_list = str(os.environ['SLURM_NODELIST'])

        node_parts = re.findall('[0-9]+', node_list)
        os.environ['MASTER_ADDR'] = (f'{node_parts[1]}.{node_parts[2]}' +
                                     f'.{node_parts[3]}.{node_parts[4]}')
        os.environ['MASTER_PORT'] = '12341'
        os.environ['WORLD_SIZE'] = str(world_size)
        os.environ['RANK'] = str(rank)

        dist.init_process_group('nccl')
        torch.cuda.set_device(local_rank)

    def _test_syncbn_train(self, size=1, half=False):

        if 'SLURM_NTASKS' not in os.environ or int(
                os.environ['SLURM_NTASKS']) != 4:
            print('must run with slurm has 4 processes!\n'
                  'srun -p test --gres=gpu:4 -n4')
            return
        else:
            print('Running syncbn test')
        from mmcv.ops import SyncBatchNorm

        assert size in (1, 2, 4)
        if not dist.is_initialized():
            self.dist_init()
        rank = dist.get_rank()

        torch.manual_seed(9)
        torch.cuda.manual_seed(9)

        self.x = torch.rand(16, 3, 2, 3).cuda()
        self.y_bp = torch.rand(16, 3, 2, 3).cuda()

        if half:
            self.x = self.x.half()
            self.y_bp = self.y_bp.half()
        dist.broadcast(self.x, src=0)
        dist.broadcast(self.y_bp, src=0)

        torch.cuda.synchronize()
        if size == 1:
            groups = [None, None, None, None]
            groups[0] = dist.new_group([0])
            groups[1] = dist.new_group([1])
            groups[2] = dist.new_group([2])
            groups[3] = dist.new_group([3])
            group = groups[rank]
        elif size == 2:
            groups = [None, None, None, None]
            groups[0] = groups[1] = dist.new_group([0, 1])
            groups[2] = groups[3] = dist.new_group([2, 3])
            group = groups[rank]
        elif size == 4:
            group = dist.group.WORLD
        syncbn = SyncBatchNorm(3, group=group).cuda()
        syncbn.weight.data[0] = 0.2
        syncbn.weight.data[1] = 0.5
        syncbn.weight.data[2] = 0.7
        syncbn.train()

        bn = nn.BatchNorm2d(3).cuda()
        bn.weight.data[0] = 0.2
        bn.weight.data[1] = 0.5
        bn.weight.data[2] = 0.7
        bn.train()

        sx = self.x[rank * 4:rank * 4 + 4]
        sx.requires_grad_()
        sy = syncbn(sx)
        sy.backward(self.y_bp[rank * 4:rank * 4 + 4])

        smean = syncbn.running_mean
        svar = syncbn.running_var
        sx_grad = sx.grad
        sw_grad = syncbn.weight.grad
        sb_grad = syncbn.bias.grad

        if size == 1:
            x = self.x[rank * 4:rank * 4 + 4]
            y_bp = self.y_bp[rank * 4:rank * 4 + 4]
        elif size == 2:
            x = self.x[rank // 2 * 8:rank // 2 * 8 + 8]
            y_bp = self.y_bp[rank // 2 * 8:rank // 2 * 8 + 8]
        elif size == 4:
            x = self.x
            y_bp = self.y_bp
        x.requires_grad_()
        y = bn(x)
        y.backward(y_bp)

        if size == 2:
            y = y[rank % 2 * 4:rank % 2 * 4 + 4]
        elif size == 4:
            y = y[rank * 4:rank * 4 + 4]

        mean = bn.running_mean
        var = bn.running_var
        if size == 1:
            x_grad = x.grad
            w_grad = bn.weight.grad
            b_grad = bn.bias.grad
        elif size == 2:
            x_grad = x.grad[rank % 2 * 4:rank % 2 * 4 + 4]
            w_grad = bn.weight.grad / 2
            b_grad = bn.bias.grad / 2
        elif size == 4:
            x_grad = x.grad[rank * 4:rank * 4 + 4]
            w_grad = bn.weight.grad / 4
            b_grad = bn.bias.grad / 4

        assert np.allclose(mean.data.cpu().numpy(),
                           smean.data.cpu().numpy(), 1e-3)
        assert np.allclose(var.data.cpu().numpy(),
                           svar.data.cpu().numpy(), 1e-3)
        assert np.allclose(y.data.cpu().numpy(), sy.data.cpu().numpy(), 1e-3)
        assert np.allclose(w_grad.data.cpu().numpy(),
                           sw_grad.data.cpu().numpy(), 1e-3)
        assert np.allclose(b_grad.data.cpu().numpy(),
                           sb_grad.data.cpu().numpy(), 1e-3)
        assert np.allclose(x_grad.data.cpu().numpy(),
                           sx_grad.data.cpu().numpy(), 1e-2)

    def _test_syncbn_empty_train(self, size=1, half=False):

        if 'SLURM_NTASKS' not in os.environ or int(
                os.environ['SLURM_NTASKS']) != 4:
            print('must run with slurm has 4 processes!\n'
                  'srun -p test --gres=gpu:4 -n4')
            return
        else:
            print('Running syncbn test')
        from mmcv.ops import SyncBatchNorm

        assert size in (1, 2, 4)
        if not dist.is_initialized():
            self.dist_init()
        rank = dist.get_rank()

        torch.manual_seed(9)
        torch.cuda.manual_seed(9)

        self.x = torch.rand(0, 3, 2, 3).cuda()
        self.y_bp = torch.rand(0, 3, 2, 3).cuda()

        if half:
            self.x = self.x.half()
            self.y_bp = self.y_bp.half()
        dist.broadcast(self.x, src=0)
        dist.broadcast(self.y_bp, src=0)

        torch.cuda.synchronize()
        if size == 1:
            groups = [None, None, None, None]
            groups[0] = dist.new_group([0])
            groups[1] = dist.new_group([1])
            groups[2] = dist.new_group([2])
            groups[3] = dist.new_group([3])
            group = groups[rank]
        elif size == 2:
            groups = [None, None, None, None]
            groups[0] = groups[1] = dist.new_group([0, 1])
            groups[2] = groups[3] = dist.new_group([2, 3])
            group = groups[rank]
        elif size == 4:
            group = dist.group.WORLD

        syncbn = SyncBatchNorm(3, group=group, stats_mode='N').cuda()
        syncbn.weight.data[0] = 0.2
        syncbn.weight.data[1] = 0.5
        syncbn.weight.data[2] = 0.7
        syncbn.train()

        bn = nn.BatchNorm2d(3).cuda()
        bn.weight.data[0] = 0.2
        bn.weight.data[1] = 0.5
        bn.weight.data[2] = 0.7
        bn.train()

        sx = self.x[rank * 4:rank * 4 + 4]
        sx.requires_grad_()
        sy = syncbn(sx)
        sy.backward(self.y_bp[rank * 4:rank * 4 + 4])
        smean = syncbn.running_mean
        svar = syncbn.running_var
        sx_grad = sx.grad
        sw_grad = syncbn.weight.grad
        sb_grad = syncbn.bias.grad

        if size == 1:
            x = self.x[rank * 4:rank * 4 + 4]
            y_bp = self.y_bp[rank * 4:rank * 4 + 4]
        elif size == 2:
            x = self.x[rank // 2 * 8:rank // 2 * 8 + 8]
            y_bp = self.y_bp[rank // 2 * 8:rank // 2 * 8 + 8]
        elif size == 4:
            x = self.x
            y_bp = self.y_bp
        x.requires_grad_()
        y = bn(x)
        y.backward(y_bp)

        if size == 2:
            y = y[rank % 2 * 4:rank % 2 * 4 + 4]
        elif size == 4:
            y = y[rank * 4:rank * 4 + 4]

        mean = bn.running_mean
        var = bn.running_var
        if size == 1:
            x_grad = x.grad
            w_grad = bn.weight.grad
            b_grad = bn.bias.grad
        elif size == 2:
            x_grad = x.grad[rank % 2 * 4:rank % 2 * 4 + 4]
            w_grad = bn.weight.grad / 2
            b_grad = bn.bias.grad / 2
        elif size == 4:
            x_grad = x.grad[rank * 4:rank * 4 + 4]
            w_grad = bn.weight.grad / 4
            b_grad = bn.bias.grad / 4

        assert np.allclose(mean.data.cpu().numpy(),
                           smean.data.cpu().numpy(), 1e-3)
        assert np.allclose(var.data.cpu().numpy(),
                           svar.data.cpu().numpy(), 1e-3)
        assert np.allclose(y.data.cpu().numpy(), sy.data.cpu().numpy(), 1e-3)
        assert np.allclose(w_grad.data.cpu().numpy(),
                           sw_grad.data.cpu().numpy(), 1e-3)
        assert np.allclose(b_grad.data.cpu().numpy(),
                           sb_grad.data.cpu().numpy(), 1e-3)
        assert np.allclose(x_grad.data.cpu().numpy(),
                           sx_grad.data.cpu().numpy(), 1e-2)

        # 'stats_mode' only allows 'default' and 'N'
        with pytest.raises(AssertionError):
            SyncBatchNorm(3, group=group, stats_mode='X')

    def test_syncbn_1(self):
        self._test_syncbn_train(size=1)

    def test_syncbn_2(self):
        self._test_syncbn_train(size=2)

    def test_syncbn_4(self):
        self._test_syncbn_train(size=4)

    def test_syncbn_1_half(self):
        self._test_syncbn_train(size=1, half=True)

    def test_syncbn_2_half(self):
        self._test_syncbn_train(size=2, half=True)

    def test_syncbn_4_half(self):
        self._test_syncbn_train(size=4, half=True)

    def test_syncbn_empty_1(self):
        self._test_syncbn_empty_train(size=1)

    def test_syncbn_empty_2(self):
        self._test_syncbn_empty_train(size=2)

    def test_syncbn_empty_4(self):
        self._test_syncbn_empty_train(size=4)

    def test_syncbn_empty_1_half(self):
        self._test_syncbn_empty_train(size=1, half=True)

    def test_syncbn_empty_2_half(self):
        self._test_syncbn_empty_train(size=2, half=True)

    def test_syncbn_empty_4_half(self):
        self._test_syncbn_empty_train(size=4, half=True)


# ---- the Python side of SyncBatchNorm, in one process ----


class _ReferenceKernels:
    """The sync_bn ops in plain PyTorch.

    They only have CUDA kernels. With these in their place, a machine without
    a GPU can test the autograd function around them.
    """

    @staticmethod
    def sync_bn_forward_mean(input):
        return input.float().mean((0, 2))

    @staticmethod
    def sync_bn_forward_var(input, mean):
        return (input.float() - mean[:, None]).square().mean((0, 2))

    @staticmethod
    def sync_bn_forward_output(input, mean, var, weight, bias, running_mean,
                               running_var, eps, momentum, group_size):
        std = (var + eps).sqrt()
        norm = (input - mean[:, None]) / std[:, None]
        count = input.size(0) * input.size(2) * group_size
        running_mean.lerp_(mean, momentum)
        running_var.lerp_(var * count / max(count - 1, 1), momentum)
        output = norm * weight[:, None] + bias[:, None]
        return output.to(input.dtype), norm, std

    @staticmethod
    def sync_bn_backward_param(grad_output, norm):
        return (grad_output * norm).sum((0, 2)), grad_output.sum((0, 2))

    @staticmethod
    def sync_bn_backward_data(grad_output, weight, grad_weight, grad_bias,
                              norm, std):
        count = grad_output.size(0) * grad_output.size(2)
        centered = grad_output - (grad_bias[:, None] +
                                  norm * grad_weight[:, None]) / count
        return centered * (weight / std)[:, None]


@pytest.fixture(params=[
    'cpu',
    pytest.param(
        'cuda',
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason='requires CUDA'))
])
def device(request, monkeypatch, tmp_path):
    from mmcv.utils import ext_loader
    if not ext_loader.check_ops_exist():
        pytest.skip('mmcv._ext is not built')
    if request.param == 'cpu':
        ext_loader.load()
        for name in dir(_ReferenceKernels):
            if name.startswith('sync_bn_'):
                monkeypatch.setattr(torch.ops.mmcv, name,
                                    getattr(_ReferenceKernels, name))
    created = not dist.is_initialized()
    if created:
        store = dist.FileStore(str(tmp_path / 'store'), 1)
        dist.init_process_group('gloo', store=store, rank=0, world_size=1)
    yield request.param
    if created:
        dist.destroy_process_group()


@pytest.mark.parametrize('affine', [True, False])
@pytest.mark.parametrize('track_running_stats', [True, False])
@pytest.mark.parametrize('stats_mode', ['default', 'N'])
def test_options_match_batch_norm(device, affine, track_running_stats,
                                  stats_mode):
    # affine=False and track_running_stats=False used to raise a TypeError
    from mmcv.ops import SyncBatchNorm
    torch.manual_seed(0)
    kwargs = dict(affine=affine, track_running_stats=track_running_stats)
    sync_bn = SyncBatchNorm(3, stats_mode=stats_mode, **kwargs).to(device)
    bn = nn.BatchNorm2d(3, **kwargs).to(device)
    if affine:
        bn.weight.data.copy_(sync_bn.weight.data)

    tol = dict(rtol=1e-4, atol=1e-4)  # sums over the batch in float32
    for _ in range(2):
        x = torch.rand(4, 3, 5, 6, device=device)
        x1, x2 = x.clone().requires_grad_(), x.clone().requires_grad_()
        out1, out2 = sync_bn(x1), bn(x2)
        grad = torch.rand_like(out1)
        out1.backward(grad)
        out2.backward(grad)
        torch.testing.assert_close(out1, out2, **tol)
        torch.testing.assert_close(x1.grad, x2.grad, **tol)
    if affine:
        torch.testing.assert_close(sync_bn.weight.grad, bn.weight.grad, **tol)
        torch.testing.assert_close(sync_bn.bias.grad, bn.bias.grad, **tol)
    if track_running_stats:
        torch.testing.assert_close(sync_bn.running_mean, bn.running_mean)
        torch.testing.assert_close(sync_bn.running_var, bn.running_var)
    else:
        assert sync_bn.running_mean is None and sync_bn.running_var is None

    sync_bn.eval(), bn.eval()
    torch.testing.assert_close(sync_bn(x), bn(x), **tol)


@pytest.mark.parametrize('stats_mode', ['default', 'N'])
def test_empty_batch_keeps_running_stats(device, stats_mode):
    from mmcv.ops import SyncBatchNorm
    sync_bn = SyncBatchNorm(3, stats_mode=stats_mode).to(device)
    sync_bn.running_mean.fill_(2)
    sync_bn.running_var.fill_(3)
    x = torch.rand(0, 3, 5, 6, device=device, requires_grad=True)
    sync_bn(x).sum().backward()
    assert x.grad.shape == x.shape
    assert sync_bn.running_mean.eq(2).all()
    assert sync_bn.running_var.eq(3).all()


def test_bfloat16(device):
    # the kernels do not take bfloat16; the layer runs in float32
    from mmcv.ops import SyncBatchNorm
    results = []
    x = torch.randn(4, 3, 5, 6, device=device, dtype=torch.bfloat16)
    grad = torch.randn_like(x)
    for dtype in (torch.float, torch.bfloat16):
        torch.manual_seed(0)
        sync_bn = SyncBatchNorm(3).to(device)
        inp = x.to(dtype).requires_grad_()
        out = sync_bn(inp)
        out.backward(grad.to(dtype))
        assert out.dtype == inp.grad.dtype == dtype
        assert sync_bn.num_batches_tracked == 1
        results.append([
            t.bfloat16() for t in (out, inp.grad, sync_bn.weight.grad,
                                   sync_bn.running_mean, sync_bn.running_var)
        ])
    for a, b in zip(*results):
        assert torch.equal(a, b)


def test_unsupported_dtype(device):
    from mmcv.ops import SyncBatchNorm
    sync_bn = SyncBatchNorm(3).to(device)
    with pytest.raises(AssertionError, match='only support Half or Float'):
        sync_bn(torch.rand(2, 3, 4, 4, device=device, dtype=torch.double))


def test_inplace_activation_and_2d_input(device):
    from mmcv.cnn import ConvModule
    from mmcv.ops import SyncBatchNorm

    # ConvModule uses ReLU(inplace=True) by default
    conv = ConvModule(
        4, 4, 3, padding=1, norm_cfg=dict(type='MMSyncBN'),
        inplace=True).to(device)
    x = torch.randn(2, 4, 6, 6, device=device, requires_grad=True)
    out = conv(x)
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # 2D (N, C) input must match BatchNorm1d
    torch.manual_seed(0)
    sbn = SyncBatchNorm(4).to(device)
    bn = nn.BatchNorm1d(4).to(device)
    bn.weight.data.copy_(sbn.weight.data)
    x2d = torch.randn(6, 4, device=device)
    x1, x2 = x2d.clone().requires_grad_(), x2d.clone().requires_grad_()
    y1, y2 = sbn(x1), bn(x2)
    g = torch.randn_like(y1)
    y1.backward(g)
    y2.backward(g)
    torch.testing.assert_close(y1, y2, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(x1.grad, x2.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(sbn.running_mean, bn.running_mean)
    torch.testing.assert_close(sbn.running_var, bn.running_var)


def _syncbn_unequal_batch_worker(rank, port, x_cpu, g_cpu):
    from mmcv.ops import SyncBatchNorm
    dist.init_process_group(
        'nccl', init_method=f'tcp://127.0.0.1:{port}', rank=rank, world_size=2)
    try:
        torch.cuda.set_device(rank)
        dev = torch.device(f'cuda:{rank}')
        # rank 0 gets 2 samples, rank 1 gets 6 samples (total 8)
        sl = slice(0, 2) if rank == 0 else slice(2, 8)
        sbn = SyncBatchNorm(4, stats_mode='N').to(dev)
        bn = nn.BatchNorm2d(4).to(dev)
        with torch.no_grad():
            sbn.weight.fill_(1.3)
            sbn.bias.fill_(0.2)
            bn.weight.fill_(1.3)
            bn.bias.fill_(0.2)

        x_full = x_cpu.to(dev).requires_grad_()
        y_full = bn(x_full)
        y_full.backward(g_cpu.to(dev))

        x_loc = x_cpu[sl].to(dev).requires_grad_()
        y_loc = sbn(x_loc)
        y_loc.backward(g_cpu[sl].to(dev))

        tol = dict(rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(y_loc, y_full[sl], **tol)
        torch.testing.assert_close(x_loc.grad, x_full.grad[sl], **tol)
        torch.testing.assert_close(sbn.running_mean, bn.running_mean, **tol)
        torch.testing.assert_close(sbn.running_var, bn.running_var, **tol)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason='requires at least 2 GPUs')
def test_multi_gpu_stats_mode_n_unequal_batch():
    import socket

    import torch.multiprocessing as mp
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    torch.manual_seed(0)
    x = torch.randn(8, 4, 6, 6)
    g = torch.randn(8, 4, 6, 6)
    mp.spawn(
        _syncbn_unequal_batch_worker, args=(port, x, g), nprocs=2, join=True)

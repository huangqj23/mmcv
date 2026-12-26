# Copyright (c) OpenMMLab. All rights reserved.
"""Loading of the compiled ops.

``mmcv._ext`` registers its ops with the PyTorch dispatcher as
``torch.ops.mmcv.*``. It is imported on first use, so ``import mmcv.ops``
works without it: the pure PyTorch ops (``point_sample``,
``CrissCrossAttention``, the PyTorch path of ``MultiScaleDeformableAttention``,
...) keep working, and a compiled op only raises when it is called.
"""
import importlib
import importlib.util
import threading
from typing import Any, Callable, List, Optional

import torch

_loaded = False
_failure: Optional[BaseException] = None
_callbacks: List[Callable[[], None]] = []
_seen = set()
# reentrant: importing mmcv.ops below may reach load() again
_lock = threading.RLock()


def _constant_under_compile(fn):
    # torch.compile calls a function marked this way once while tracing and
    # keeps the result, so loading the library inside a compiled region does
    # not break the graph
    mark = getattr(torch.compiler, 'assume_constant_result', None)
    return mark(fn) if mark is not None else fn


@_constant_under_compile
def load() -> bool:
    """Import ``mmcv._ext`` once, then run the :func:`on_load` callbacks.

    Op modules call this right before ``torch.ops.mmcv.<op>``.

    Other threads wait until the callbacks are done: an op called before its
    autograd function is registered would silently return no gradient.

    Raises:
        ImportError: mmcv was installed without its compiled ops.
        RuntimeError: a callback failed, now or in an earlier call. PyTorch
            cannot repeat a registration, so the error stays.
    """
    global _loaded, _failure
    if _loaded:
        return True
    with _lock:
        if _loaded:  # another thread was faster
            return True
        if _failure is not None:
            raise RuntimeError(
                'registering the mmcv ops failed earlier in this process'
            ) from _failure
        try:
            importlib.import_module('mmcv._ext')
        except ImportError as e:
            raise ImportError(
                'mmcv._ext is not available, so the compiled ops cannot run. '
                'Build mmcv with MMCV_WITH_OPS=1 (and FORCE_CUDA=1 for the '
                'CUDA kernels)') from e
        # the op modules register the fake and autograd functions; import
        # them all, so torch.ops.mmcv is complete however the library was
        # first reached
        importlib.import_module('mmcv.ops')
        try:
            while _callbacks:
                _callbacks.pop(0)()
        except BaseException as e:
            _failure = e
            raise
        _loaded = True
    return True


def on_load(fn: Callable[[], None]) -> Callable[[], None]:
    """Run ``fn`` once ``mmcv._ext`` is loaded, or now if it already is.

    ``torch.library.register_fake`` and ``register_autograd`` need the op to
    exist, so op modules register them through this decorator.
    """
    key = f'{fn.__module__}.{fn.__qualname__}'
    if key in _seen:  # the module was reloaded; the op keeps its old ones
        return fn
    _seen.add(key)
    if _loaded:
        fn()
    else:
        _callbacks.append(fn)
    return fn


def not_differentiable(op: str) -> None:
    """Make a backward through ``op`` raise an error.

    For the ops that compute a gradient. Without an autograd function PyTorch
    takes their derivative as zero, with no more than a warning, and second
    derivatives come out wrong. Call it in an :func:`on_load` function.
    """

    def _raise(ctx, *grads):
        raise NotImplementedError(
            f'{op} cannot be differentiated: second derivatives '
            '(create_graph=True) are not implemented for this op')

    torch.library.register_autograd(op, _raise)


class _LazyExt:
    """``torch.ops.mmcv`` that loads the library on first attribute access.

    Only for code written against the old ``load_ext`` interface; the op
    signatures are the ones registered in ``mmcv/ops/csrc``.
    """

    def __init__(self, funcs: List[str]):
        self._funcs = funcs

    def __getattr__(self, attr: str) -> Any:
        load()
        return getattr(torch.ops.mmcv, attr)


def load_ext(name: str, funcs: List[str]) -> Any:
    assert name == '_ext', f'unknown extension mmcv.{name}'
    return _LazyExt(funcs)


def check_ops_exist() -> bool:
    return importlib.util.find_spec('mmcv._ext') is not None

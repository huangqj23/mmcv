# Copyright (c) OpenMMLab. All rights reserved.
"""The first call of a compiled op, without the compiled library."""
import threading
import types

import pytest

from mmcv.utils import ext_loader


@pytest.fixture
def unloaded(monkeypatch):
    """The loader as in a fresh process; every import succeeds."""
    monkeypatch.setattr(ext_loader, '_loaded', False)
    monkeypatch.setattr(ext_loader, '_failure', None)
    monkeypatch.setattr(ext_loader, '_callbacks', [])
    monkeypatch.setattr(ext_loader, 'importlib',
                        types.SimpleNamespace(import_module=lambda name: None))


def test_callbacks_run_once(unloaded):
    calls = []
    ext_loader.on_load(lambda: calls.append(1))
    assert not calls
    ext_loader.load()
    ext_loader.load()
    assert calls == [1]


def test_failed_callback_is_not_forgotten(unloaded):

    def fail():
        raise ValueError('boom')

    later = []
    ext_loader._callbacks += [fail, lambda: later.append(1)]
    with pytest.raises(ValueError, match='boom'):
        ext_loader.load()
    # the next op call must not run with half of the registrations missing
    with pytest.raises(RuntimeError, match='failed earlier') as info:
        ext_loader.load()
    assert isinstance(info.value.__cause__, ValueError)
    assert not later


def test_other_threads_wait_for_the_callbacks(unloaded):
    started, release = threading.Event(), threading.Event()
    order = []

    def register():
        started.set()
        release.wait(10)
        order.append('registered')

    def call_op():
        ext_loader.load()
        order.append('op')

    ext_loader._callbacks.append(register)
    first = threading.Thread(target=ext_loader.load)
    first.start()
    assert started.wait(10)
    second = threading.Thread(target=call_op)
    second.start()
    second.join(0.2)
    assert second.is_alive()
    release.set()
    first.join(10)
    second.join(10)
    assert order == ['registered', 'op']


def test_missing_library(unloaded, monkeypatch):

    def import_module(name):
        raise ImportError(name)

    monkeypatch.setattr(ext_loader, 'importlib',
                        types.SimpleNamespace(import_module=import_module))
    for _ in range(2):  # the same message every time
        with pytest.raises(ImportError, match='mmcv._ext is not available'):
            ext_loader.load()

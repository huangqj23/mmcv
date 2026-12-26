# Copyright (c) OpenMMLab. All rights reserved.
"""Compare a config ``type`` written as a class like its registered name.

``'BN'``, ``nn.BatchNorm2d`` and ``'torch.nn.BatchNorm2d'`` (what
``Config.dump`` writes for the class) denote the same layer. Code that reads
``cfg['type']`` before building must treat them alike, so it uses these helpers
instead of comparing strings.

The mmengine fork of this branch has the same functions in
``mmengine.registry``. A released mmengine does not, so mmcv brings its own and
works with both. mmcv only compares layers, hence only ``MODELS`` and its child
registries are searched.
"""
import inspect
from typing import Any, List, Tuple

from mmengine.registry import MODELS, Registry
from mmengine.utils import get_object_from_string


def is_import_path(t: Any) -> bool:
    """Whether ``t`` is an import path string such as ``'mmcv.ops.nms'``.

    ``'scope.Name'`` is not: with a single dot it is a registered name with a
    scope prefix.
    """
    return isinstance(t, str) and t.count('.') >= 2


def _build_lazy(t: Any) -> Any:
    from mmengine.config.lazy import LazyAttr, LazyObject
    return t.build() if isinstance(t, (LazyObject, LazyAttr)) else t


def _import(path: str) -> Any:
    """The object at an import path, None if it cannot be imported."""
    try:
        return get_object_from_string(path)
    except Exception:  # noqa: BLE001
        return None


def _model_registries() -> List[Registry]:
    children, queue = [], list(MODELS.children.values())
    while queue:
        registry = queue.pop()
        children.append(registry)
        queue.extend(registry.children.values())
    return [MODELS] + sorted(children, key=lambda r: r.scope or '')


def _registered_names(obj: Any) -> Tuple[str, ...]:
    """Every name of ``obj``: those in ``MODELS`` first, then those in the
    child registries, there as ``'name'`` and ``'scope.name'``."""
    names = []
    for registry in _model_registries():
        for name, module in registry.module_dict.items():
            if module is obj:
                names.append(name)
                if registry is not MODELS:
                    names.append(f'{registry.scope}.{name}')
    return tuple(names)


def cfg_type_matches(t: Any, *names: Any) -> bool:
    """Whether the config ``type`` value ``t`` denotes any of ``names``.

    Args:
        t: A registered name, an import path, a class or function, or None.
        names: Registered names and / or classes.

    Returns:
        bool: For a registered name, whether it is one of ``names``. For a
        class (or its import path), whether it is one of ``names``, or its
        ``__name__`` or a name it is registered under is.
    """
    t = _build_lazy(t)
    if any(t is name or t == name for name in names):
        return True
    if is_import_path(t):
        t = _import(t)
    if t is None or isinstance(t, str):
        return False
    aliases = {getattr(t, '__name__', None), *_registered_names(t)}
    return any(
        t is name or (isinstance(name, str) and name in aliases)
        for name in names)


def cfg_type_name(t: Any) -> str:
    """A string name for ``t``.

    A registered name is returned unchanged. For a class (or its import path)
    it is the name in the current default scope, else the first one in
    ``MODELS``, else ``__name__``.
    """
    t = _build_lazy(t)
    if isinstance(t, str):
        obj = _import(t) if is_import_path(t) else None
        if obj is None:
            return t
        t = obj
    names = _registered_names(t)
    if names:
        from mmengine.registry import DefaultScope
        scope = DefaultScope.get_current_instance()
        if scope is not None:
            prefix = f'{scope.scope_name}.'
            for name in names:
                if name.startswith(prefix):
                    return name[len(prefix):]
        return names[0]
    return getattr(t, '__name__', None) or str(t)


def resolve_cfg_type(t: Any, registry: Registry = MODELS) -> Any:
    """The class or function that the config ``type`` value ``t`` denotes.

    Strings are looked up in ``registry``, from the current scope up to the
    root; classes and functions are returned as they are.
    """
    t = _build_lazy(t)
    if isinstance(t, str):
        with registry.switch_scope_and_registry(None) as scoped:
            obj = scoped.get(t)
        if obj is None:
            raise KeyError(f'Cannot find {t} in registry under scope name '
                           f'{scoped.scope}')
        return obj
    if inspect.isclass(t) or callable(t):
        return t
    raise TypeError(f'type must be a str, a class or a callable, got {t!r}')

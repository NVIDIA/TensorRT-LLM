# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which installer serves which megakernel region lever (``dispatch.MK_PATHS``).

Region ``r`` is served by the module ``mk_<r>.py`` of the DEP target (next to the ``mk``
package). It defines ``install(name, model, plan, compute_capability, moe_config)`` for each
lever ``dep_mk_<r>[_<sub>]`` it serves, called at construction, and may define
``post_load(name, shell, plan)``, called once the weights and the drafter have loaded (it must
be idempotent: the shell calls it from ``load_draft_weights`` and again from
``post_load_weights``). A region lever whose module does not exist in this tree refuses
(``ValueError``: not built), so a lever selected for a region this build lacks fails at
construction on every rank instead of running without it.

Nothing here is imported unless some region lever is on.
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import Any, FrozenSet, Iterable, List, Optional

from .. import dispatch as _dispatch

#: The package the region installers live in (this target's package).
_PACKAGE = __name__.rsplit(".", 2)[0]


def install_order(paths: Iterable[str]) -> List[str]:
    """The megakernel levers of ``paths`` in ``FAST_PATHS`` order (a region before its
    sub-levers)."""
    wanted: FrozenSet[str] = frozenset(paths) & _dispatch.MK_PATHS
    return [path.name for path in _dispatch.FAST_PATHS if path.name in wanted]


def region_module(region: str) -> Optional[ModuleType]:
    """The installer module of ``region`` (``mk_<region>``), or None when this tree has none.

    Raises:
        KeyError: for a name that is not a region.
    """
    if region not in _dispatch.MK_REGIONS:
        raise KeyError(f"{_dispatch.TAG} not a megakernel region: {region!r}")
    try:
        return import_module(f"{_PACKAGE}.mk_{region}")
    except ModuleNotFoundError as error:
        if error.name != f"{_PACKAGE}.mk_{region}":
            raise
        return None


def not_built(name: str) -> str:
    """The refusal of a lever whose region this tree does not build."""
    return (
        f"{_dispatch.TAG} {name}: the megakernel region {_dispatch.mk_region(name)!r} is not "
        "built in this tree"
    )


def install(name: str, model: Any, plan: Any, compute_capability: Any, moe_config: Any) -> Any:
    """Install megakernel lever ``name`` at construction.

    Raises:
        ValueError: the region is not built here, or its installer refuses.
    """
    module = region_module(_dispatch.mk_region(name))
    if module is None or not hasattr(module, "install"):
        raise ValueError(not_built(name))
    return module.install(name, model, plan, compute_capability, moe_config)


def post_load(name: str, shell: Any, plan: Any) -> Any:
    """The post-load part of megakernel lever ``name`` (None when its region has none)."""
    module = region_module(_dispatch.mk_region(name))
    hook = getattr(module, "post_load", None) if module is not None else None
    return None if hook is None else hook(name, shell, plan)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stable, lazily loaded exports for Mamba cache managers.

The former module is now a package. Lazy exports preserve its import surface
without making model-owned feature modules depend on manager import order.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .common import (
        BaseMambaCacheManager,
        MambaBaseGeometry,
        MambaHybridCacheManager,
        MambaLayerCache,
        MambaRole,
        MambaStateLayout,
        resolve_mamba_base_geometry,
        resolve_mamba_layer_masks,
        resolve_mamba_state_layout,
    )
    from .mamba_cache_manager_v2 import MambaHybridCacheManagerV2

_EXPORTS = {
    "_estimate_mamba_hybrid_cache_cost": ("common", "_estimate_mamba_hybrid_cache_cost"),
    "BaseMambaCacheManager": ("common", "BaseMambaCacheManager"),
    "MambaBaseGeometry": ("common", "MambaBaseGeometry"),
    "MambaHybridCacheManager": ("common", "MambaHybridCacheManager"),
    "MambaHybridCacheManagerV2": (
        "mamba_cache_manager_v2",
        "MambaHybridCacheManagerV2",
    ),
    "MambaLayerCache": ("common", "MambaLayerCache"),
    "MambaRole": ("common", "MambaRole"),
    "MambaStateLayout": ("common", "MambaStateLayout"),
    "resolve_mamba_base_geometry": ("common", "resolve_mamba_base_geometry"),
    "resolve_mamba_layer_masks": ("common", "resolve_mamba_layer_masks"),
    "resolve_mamba_state_layout": ("common", "resolve_mamba_state_layout"),
    "_get_local_mamba_cache_layout": ("common", "_get_local_mamba_cache_layout"),
    "_get_num_cuda_graph_padding_dummy_slots": (
        "common",
        "_get_num_cuda_graph_padding_dummy_slots",
    ),
    "_mamba_effective_tp_size": ("common", "_mamba_effective_tp_size"),
    "_mamba_snapshot_rule_counts": ("common", "_mamba_snapshot_rule_counts"),
    "_promote_mamba_state_triton": ("common", "_promote_mamba_state_triton"),
}


def __getattr__(name: str):
    export = _EXPORTS.get(name)
    if export is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute_name = export
    value = getattr(import_module(f"{__name__}.{module_name}"), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS})


__all__ = [
    "BaseMambaCacheManager",
    "MambaBaseGeometry",
    "MambaHybridCacheManager",
    "MambaHybridCacheManagerV2",
    "MambaLayerCache",
    "MambaRole",
    "MambaStateLayout",
    "resolve_mamba_base_geometry",
    "resolve_mamba_layer_masks",
    "resolve_mamba_state_layout",
]

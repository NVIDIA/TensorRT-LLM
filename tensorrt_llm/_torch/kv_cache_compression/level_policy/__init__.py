# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level policies of KV cache manager v2: the decision points of the cache levels, and algorithms on them.

:class:`KvLevelPolicy` is the base class: one method per decision point, and the default bodies are the
engine's behaviour of today (nothing extra, no precision logic). An algorithm subclasses it, overrides the
decision points it needs and acts through a :class:`LevelApi` (page information, ``transfer`` on the
transition-matrix entries an algorithm may take, priority / retention hints).

A NEW METHOD is not added here. It is exposed the way main exposes a KV-cache compression algorithm: a config
class in ``kv_cache_compression_config``, one branch of main's factory, a subclass of :class:`KvLevelPolicy`
in its own directory, driven by the executor's resource cycle. ``kv_cache_compression/level_method.py`` is the
author's guide.

TODAY'S SPELLING ONLY: the registry of this module (:func:`register_level_policy`,
:func:`create_level_policy`) is what the level-mix runtime of a manager creates its policy from when a layout
is written in ``kv_cache_config.level_mix.mode`` / ``policy`` with no ``kv_cache_compression_config``. Built
in: ``none`` (the base class: pages change level only under memory pressure), ``first_last_n`` (mixed
precision), ``least_recently_selected`` (the hot / cold method) and ``wait_for_gpu_lo_room`` (an opt-in
admission rule); ``policy: {name: registered, key: <name>, params: {...}}`` names a class registered from
outside. The registry and the runtime's own driver go when today's spelling becomes an alias of the method
object: do not write a new method against them.
"""

from typing import Callable, Dict, List, Mapping, Optional, Tuple

from .base import AdmissionInfo, KvLevelPolicy, PressureEvent, StepInfo
from .first_last_n import FirstLastNPolicy
from .least_recently_selected import LeastRecentlySelectedPolicy, SelectionSource
from .level_api import (
    GPU_HI,
    GPU_LO,
    BlockCounterSource,
    BlockInfo,
    LayerGroupInfo,
    LevelApi,
    LevelInfo,
    ManagerLevelApi,
    PageStatus,
    PoolGroupInfo,
    TransferResult,
    request_id_of,
)
from .reuse_wait import WaitForLowGpuRoomPolicy

__all__ = [
    "GPU_HI",
    "GPU_LO",
    "AdmissionInfo",
    "BlockCounterSource",
    "BlockInfo",
    "FirstLastNPolicy",
    "KvLevelPolicy",
    "LayerGroupInfo",
    "LeastRecentlySelectedPolicy",
    "LevelApi",
    "LevelInfo",
    "ManagerLevelApi",
    "PageStatus",
    "PoolGroupInfo",
    "PressureEvent",
    "SelectionSource",
    "StepInfo",
    "TransferResult",
    "WaitForLowGpuRoomPolicy",
    "create_level_policy",
    "level_policy_cells",
    "level_policy_class",
    "level_policy_name",
    "level_policy_transitions",
    "register_level_policy",
    "registered_level_policies",
    "request_id_of",
    "unregister_level_policy",
]

# Policy name -> factory(policy_config, *, pretrained_config, model_engine, selection_source).
# ``selection_source`` is what the manager knows about the selection of sparse attention (None
# when the attention backend reports none). A factory returns None when the name stands for
# "no policy object": the manager then runs the base class.
LevelPolicyFactory = Callable[..., Optional[KvLevelPolicy]]
_FACTORIES: Dict[str, LevelPolicyFactory] = {}
# Policy name -> its class, for what must be known before a policy object exists (the matrix entries the
# class asks for are part of the level plan).
_CLASSES: Dict[str, type] = {}


def register_level_policy(name: str, factory: LevelPolicyFactory, policy_class: Optional[type] = None) -> None:
    """Make the policy name ``name`` create its policy through ``factory``.

    Args:
        factory: Called as ``factory(policy_config, pretrained_config=, model_engine=, selection_source=)``;
            a :class:`KvLevelPolicy` subclass is a factory.
        policy_class: The class the factory creates, when the factory is not the class itself: its
            ``transition_overrides`` are applied when the manager's transition matrix is generated.
    """
    if name in _FACTORIES:
        raise ValueError(f"level policy {name!r} is already registered.")
    _FACTORIES[name] = factory
    if policy_class is None and isinstance(factory, type):
        policy_class = factory
    if policy_class is not None:
        _CLASSES[name] = policy_class


def unregister_level_policy(name: str) -> None:
    """Remove a registered policy name (a test that registers one removes it again)."""
    _FACTORIES.pop(name, None)
    _CLASSES.pop(name, None)


def registered_level_policies() -> List[str]:
    return sorted(_FACTORIES)


def level_policy_name(policy_config) -> str:
    """The registry name of a policy configuration (``key`` for ``name: registered``)."""
    return policy_config.key if policy_config.name == "registered" else policy_config.name


def level_policy_class(name: str) -> type:
    """The class registered for a policy name; the base class for a name without one (``none``)."""
    return _CLASSES.get(name, KvLevelPolicy)


def level_policy_transitions(policy_config) -> Mapping[Tuple[str, str], str]:
    """The transition-matrix entries the class of a policy configuration asks for; empty without one."""
    if policy_config is None:
        return {}
    return dict(level_policy_class(level_policy_name(policy_config)).transition_overrides)


def level_policy_cells(policy_config) -> Mapping[Tuple[str, str], str]:
    """The matrix cells the class of a policy configuration defines: the pairs it moves pages along
    (``requires_transfers``, as algorithm cells), then its ``transition_overrides``."""
    if policy_config is None:
        return {}
    policy_class = level_policy_class(level_policy_name(policy_config))
    cells = {tuple(pair): "algorithm" for pair in policy_class.requires_transfers}
    cells.update({tuple(pair): kind for pair, kind in policy_class.transition_overrides.items()})
    return cells


def create_level_policy(
    policy_config, *, pretrained_config=None, model_engine=None, selection_source=None
) -> Optional[KvLevelPolicy]:
    """Create the policy a ``level_mix.policy`` configuration names; None for ``none``."""
    name = level_policy_name(policy_config)
    factory = _FACTORIES.get(name)
    if factory is None:
        raise ValueError(
            f"level_mix.policy names {name!r}, which is not a registered level policy; "
            f"registered: {registered_level_policies()}."
        )
    return factory(
        policy_config,
        pretrained_config=pretrained_config,
        model_engine=model_engine,
        selection_source=selection_source,
    )


register_level_policy("none", lambda policy_config, **_: None, KvLevelPolicy)
register_level_policy(
    "first_last_n",
    lambda policy_config, *, selection_source=None, **kwargs: FirstLastNPolicy(policy_config, **kwargs),
    FirstLastNPolicy,
)
register_level_policy("least_recently_selected", LeastRecentlySelectedPolicy)
register_level_policy(
    "wait_for_gpu_lo_room",
    lambda policy_config, *, selection_source=None, **kwargs: WaitForLowGpuRoomPolicy(policy_config, **kwargs),
    WaitForLowGpuRoomPolicy,
)

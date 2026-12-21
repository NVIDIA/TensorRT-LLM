# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Owner-specific resets at a drained, device-synchronized experiment boundary.

These operations retain every pool allocation. The caller invalidates cache reuse
before resetting recurrent pools and synchronizes again before admitting work.

Model request state is owned by the components that hold it, not declared by the
model. A component that keeps per-request state across steps (a look-back ring,
per-step tables, a step cache) implements ``ResettableForwardState``; building one
registers it. The built-in hot reload adapter finds every owner reachable from the
model core (``forward_state_owners``) and resets each one. A model family whose
state lives as plain attributes of a module registers a provider instead
(``register_forward_state_provider``): it is shown every object of the walk and
returns that object's owner, or None. Whether every request-state tensor of a
model has an owner is checked by the model family's ownership tests, not here.
"""

from __future__ import annotations

import threading
import weakref
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from typing import Any

# Every owner built in this process, keyed by identity so unhashable owners
# (e.g. ordinary dataclasses with __hash__ = None) still register cleanly.
_OWNERS_LOCK = threading.RLock()
_OWNERS: dict[int, weakref.ref[object]] = {}
# Callables object -> owner or None, registered by model families.
_PROVIDERS: list[Callable[[Any], Any]] = []

_OWNER_HOOK = "reset_forward_hot_reload_state"


class ResettableForwardState:
    """A component that holds per-request state across forward steps.

    ``reset_forward_hot_reload_state`` clears that state in place, at a drained
    and synchronized boundary, without moving any captured buffer (graphs read
    them by address). ``forward_state_tensors`` names the tensors it resets, for
    the ownership audit; by default the tensors among its own attributes.
    """

    def __new__(cls, *args: Any, **kwargs: Any) -> ResettableForwardState:
        owner = super().__new__(cls)
        key = id(owner)

        def _cleanup(ref: weakref.ref[object], k: int = key) -> None:
            with _OWNERS_LOCK:
                if _OWNERS.get(k) is ref:
                    _OWNERS.pop(k, None)

        with _OWNERS_LOCK:
            _OWNERS[key] = weakref.ref(owner, _cleanup)
        return owner

    def reset_forward_hot_reload_state(self) -> None:
        raise NotImplementedError

    def forward_state_tensors(self) -> tuple[Any, ...]:
        return tuple(_tensors_in([getattr(self, "__dict__", {})]))


def register_forward_state_provider(provider: Callable[[Any], Any]) -> None:
    """``provider(obj) -> owner or None``: the owner of state ``obj`` keeps as plain attributes."""
    with _OWNERS_LOCK:
        if provider not in _PROVIDERS:
            _PROVIDERS.append(provider)


def registered_forward_state_owners() -> list[object]:
    """Every live owner built in this process (reachable or not)."""
    with _OWNERS_LOCK:
        refs = list(_OWNERS.values())
    return [owner for ref in refs if (owner := ref()) is not None]


def _is_owner(obj: Any) -> bool:
    # Class lookup only: reading an instance attribute could run a property.
    return not isinstance(obj, type) and callable(getattr(type(obj), _OWNER_HOOK, None))


def _children(obj: Any, torch: Any, skip: tuple[type, ...] = ()) -> list[Any] | tuple[Any, ...]:
    if isinstance(obj, skip):
        # The engine's ModelConfig: configuration, plus per-step handles the engine injects
        # (spec metadata, its draft worker), which their own owners reset.
        return ()
    if isinstance(obj, dict):
        return list(obj.values())
    if isinstance(obj, (list, tuple, set, frozenset, deque)):
        return list(obj)
    if isinstance(obj, torch.Tensor) or isinstance(obj, type):
        return ()
    state = getattr(obj, "__dict__", None)
    if not isinstance(state, dict):
        return ()
    # Modules, and objects of tensorrt_llm's own classes (steps, tables, pools
    # helpers) or of classes a loaded candidate defines. Configs, streams and
    # library objects hold no model state.
    if isinstance(obj, torch.nn.Module) or type(obj).__module__.startswith(
        ("tensorrt_llm.", "_trtllm_forward_candidate_")
    ):
        return list(state.values())
    return ()


def _walk_stop_types() -> tuple[type, ...]:
    """Types whose instances the owner walk does not enter (imported lazily)."""
    from tensorrt_llm._torch.model_config import ModelConfig

    return (ModelConfig,)


def forward_state_owners(root: Any, exclude: Iterable[Any] = ()) -> list[Any]:
    """Owners reachable from ``root`` through module and object attributes, in walk order.

    An owner is any reachable object whose class implements
    ``reset_forward_hot_reload_state`` (registered owners and duck-typed ones alike),
    plus the owners the registered providers return for reachable objects. The walk does not enter the
    engine's ``ModelConfig``: model state lives in the model's modules and objects.
    ``exclude``: objects not to enter or return (resource managers reset separately).
    """
    import torch

    stop_types = _walk_stop_types()
    stop = {id(item) for item in exclude}
    seen: set[int] = set()
    found: set[int] = set()
    owners: list[Any] = []

    def add(owner: Any) -> None:
        if id(owner) not in found and id(owner) not in stop:
            found.add(id(owner))
            owners.append(owner)

    with _OWNERS_LOCK:
        providers = tuple(_PROVIDERS)

    stack = [root]
    while stack:
        obj = stack.pop()
        if id(obj) in seen or id(obj) in stop:
            continue
        seen.add(id(obj))
        if _is_owner(obj):
            add(obj)
        for provider in providers:
            owner = provider(obj)
            if owner is not None:
                add(owner)
        stack.extend(reversed(_children(obj, torch, stop_types)))
    return owners


def forward_state_tensors(owner: Any) -> tuple[Any, ...]:
    """The tensors an owner resets (its own attributes unless it says otherwise)."""
    tensors = getattr(owner, "forward_state_tensors", None)
    if callable(tensors):
        return tuple(tensors())
    return tuple(_tensors_in([getattr(owner, "__dict__", {})]))


def _tensors_in(values: Iterable[Any]) -> Iterator[Any]:
    import torch

    seen_containers: set[int] = set()
    stack = list(values)
    while stack:
        value = stack.pop()
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, dict):
            cid = id(value)
            if cid not in seen_containers:
                seen_containers.add(cid)
                stack.extend(value.values())
        elif isinstance(value, (list, tuple)):
            cid = id(value)
            if cid not in seen_containers:
                seen_containers.add(cid)
                stack.extend(value)


def reset_forward_state(owners: Iterable[Any]) -> None:
    """Reset each owner in place (drained, synchronized, under inference mode)."""
    for owner in owners:
        owner.reset_forward_hot_reload_state()


def transfers_idle(executor: Any) -> bool:
    """Rank-local ownership check; the executor performs the rank agreement."""
    disagg = getattr(executor, "disagg", None)
    if disagg is not None and disagg.has_retiring_gen_receives:
        return False
    context_retiring = getattr(executor, "_has_pending_context_retirement", None)
    if context_retiring is not None and context_retiring():
        return False
    if getattr(executor, "_pending_transfer_responses", ()) or getattr(
        executor, "_pending_response_terminations", ()
    ):
        return False
    transfers = getattr(executor, "async_transfer_manager", None)
    if transfers is not None and transfers.has_any_inflight_requests():
        return False
    transceiver = getattr(executor, "kv_cache_transceiver", None)
    if transceiver is not None and not transceiver.is_forward_hot_reload_idle():
        return False
    return True

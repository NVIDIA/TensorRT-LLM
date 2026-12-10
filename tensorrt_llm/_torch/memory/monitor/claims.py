# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Objects whose PyTorch-allocated tensors belong to a named label.

:func:`claim_module_memory` records a weak reference to a module; when a
report is built, the module's current parameters and buffers are mapped onto
the allocator's live blocks. :func:`claim_buffer_pool` and
:func:`claim_attention_metadata` apply the same zero-overhead, weak-reference
attribution to ``memory_buffer_utils.Buffers`` pools and attention metadata
workspace tensors. None of them require history recording, cost anything until
a report is built, or keep the claimed object alive.
"""

from __future__ import annotations

import itertools
import sys
import threading
import weakref
from typing import Any, Callable, Iterable

import torch

from tensorrt_llm.logger import logger

from .names import ATTENTION_WORKSPACE, MEMORY_BUFFERS

__all__ = [
    "claim_attention_metadata",
    "claim_buffer_pool",
    "claim_module_memory",
    "claimed_modules",
    "claimed_runtime_storages",
    "claimed_storages",
    "clear_claims",
]

#: Modules whose parameters and buffers belong to a label, held weakly.
#: Resolved to storages each time a report is built rather than once at
#: load: an address recorded once keeps its label after the block is freed
#: and reused by an unrelated allocation, while walking the module sees only
#: the storage it holds now -- including after sleep/wake or a weight
#: update has replaced it.
_claimed_modules: list[tuple[weakref.ref[torch.nn.Module], str]] = []

#: Non-module tensor owners (e.g. ``Buffers`` pools, ``AttentionMetadata``) held
#: weakly alongside an extractor returning their current CUDA tensors.
_claimed_owners: list[tuple[weakref.ref[Any], Callable[[Any], Iterable[torch.Tensor]], str]] = []
_claims_lock = threading.Lock()


def _append_tensor_pointer(
    found: list[tuple[int, str]],
    tensor: Any,
    label: str,
    device_index: int | None = None,
) -> None:
    if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
        if device_index is not None and tensor.device.index != device_index:
            return
        ptr = tensor.untyped_storage().data_ptr()
        if ptr:
            found.append((ptr, label))


def _buffer_pool_tensors(pool: Any) -> Iterable[torch.Tensor]:
    buffers = getattr(pool, "buffers", None)
    if not isinstance(buffers, dict):
        return ()
    tensors: list[torch.Tensor] = []
    for blocks in list(buffers.values()):
        for block in list(blocks):
            buf = getattr(block, "buffer", None)
            if isinstance(buf, torch.Tensor):
                tensors.append(buf)
    return tensors


_ATTENTION_WORKSPACE_ATTRS = (
    "workspace",
    "cuda_graph_workspace",
    "workspace_buffer",
)
_ATTENTION_WORKSPACE_LIST_ATTRS = (
    "locality_domain_workspaces",
    "locality_domain_cuda_graph_workspaces",
)


def _attention_workspace_tensors(metadata: Any) -> Iterable[torch.Tensor]:
    tensors: list[torch.Tensor] = []
    for attr in _ATTENTION_WORKSPACE_ATTRS:
        val = getattr(metadata, attr, None)
        if isinstance(val, torch.Tensor):
            tensors.append(val)
    for attr in _ATTENTION_WORKSPACE_LIST_ATTRS:
        items = getattr(metadata, attr, None)
        if items is not None:
            for item in list(items):
                if isinstance(item, torch.Tensor):
                    tensors.append(item)
    return tensors


def _attention_cross_buffer_tensors(metadata: Any) -> Iterable[torch.Tensor]:
    cross = getattr(metadata, "cross", None)
    if cross is None:
        return ()
    pool = getattr(cross, "cuda_graph_buffers", None)
    if pool is None:
        return ()
    return _buffer_pool_tensors(pool)


def _claim_owner(
    owner: Any, extractor: Callable[[Any], Iterable[torch.Tensor]], label: str
) -> bool:
    try:
        reference = weakref.ref(owner)
    except TypeError:
        logger.debug(f"memory monitor: cannot weakly reference {type(owner).__name__}")
        return False
    with _claims_lock:
        _claimed_owners[:] = [
            (ref, fn, name)
            for ref, fn, name in _claimed_owners
            if ref() is not None and not (ref() is owner and fn is extractor and name == label)
        ]
        _claimed_owners.append((reference, extractor, label))
    return True


def claim_buffer_pool(pool: Any, label: str = MEMORY_BUFFERS) -> bool:
    """Attribute CUDA tensors cached in a ``memory_buffer_utils.Buffers`` pool to ``label``."""
    return _claim_owner(pool, _buffer_pool_tensors, label)


def claim_attention_metadata(metadata: Any, label: str = ATTENTION_WORKSPACE) -> bool:
    """Attribute attention-backend workspace tensors on ``metadata`` to ``label``.

    Also registers a generic ``MEMORY_BUFFERS`` walk for any ``cross.cuda_graph_buffers``
    pool attached later on encoder-decoder graph metadata.
    """
    claimed = _claim_owner(metadata, _attention_workspace_tensors, label)
    if claimed:
        _claim_owner(metadata, _attention_cross_buffer_tensors, MEMORY_BUFFERS)
    return claimed


def claim_module_memory(module: torch.nn.Module, label: str) -> bool:
    """Attribute ``module``'s parameters and buffers to ``label``.

    Needs no history recording and does no work beyond taking a weak
    reference; the storages are resolved when a report is built. Recorded
    whether or not the monitor is on, so a report asked for later
    (``LLM.get_memory_report``) still names the weights; holding a weak
    reference costs nothing. Returns whether the claim was recorded.
    """
    try:
        reference = weakref.ref(module)
    except TypeError:
        logger.debug(f"memory monitor: cannot weakly reference {type(module).__name__}")
        return False
    with _claims_lock:
        _claimed_modules[:] = [
            (ref, name)
            for ref, name in _claimed_modules
            if ref() is not None and ref() is not module
        ]
        _claimed_modules.append((reference, label))
    return True


def claimed_modules() -> list[torch.nn.Module]:
    """Claimed modules that are still alive."""
    with _claims_lock:
        snapshot = list(_claimed_modules)
    return [module for module in (ref() for ref, _ in snapshot) if module is not None]


def clear_claims() -> None:
    """Forget every claimed module and buffer/workspace owner."""
    with _claims_lock:
        _claimed_modules.clear()
        _claimed_owners.clear()


def _global_memory_buffer_storages(
    device_index: int | None = None,
) -> list[tuple[int, str]]:
    """Storage pointers of tensors currently cached in the process-wide ``Buffers`` singleton."""
    mod = sys.modules.get("tensorrt_llm._torch.memory_buffer_utils")
    if mod is None:
        return []
    get_buffers = getattr(mod, "get_memory_buffers", None)
    if not callable(get_buffers):
        return []
    found: list[tuple[int, str]] = []
    try:
        pool = get_buffers()
        for tensor in _buffer_pool_tensors(pool):
            _append_tensor_pointer(found, tensor, MEMORY_BUFFERS, device_index=device_index)
    except (RuntimeError, NotImplementedError) as exc:
        logger.debug(f"memory monitor: could not walk global memory buffers ({exc})")
    return found


def claimed_storages(device_index: int | None = None) -> list[tuple[int, str]]:
    """``(storage pointer, label)`` for every CUDA tensor a claimed module holds now."""
    with _claims_lock:
        snapshot = list(_claimed_modules)
    found: list[tuple[int, str]] = []
    for reference, label in snapshot:
        module = reference()
        if module is None:
            continue
        try:
            tensors = itertools.chain(module.parameters(), module.buffers())
            for tensor in tensors:
                _append_tensor_pointer(found, tensor, label, device_index=device_index)
        except (RuntimeError, NotImplementedError) as exc:
            # A tensor subclass without plain storage; skip the module, not the report.
            logger.debug(f"memory monitor: could not walk the {label!r} module ({exc})")
    return found


def claimed_runtime_storages(device_index: int | None = None) -> list[tuple[int, str]]:
    """``(storage pointer, label)`` for claimed runtime buffer pools and attention workspaces.

    Resolved after CUDA graph pool ownership so blocks physically inside a
    private graph pool stay attributed to ``CUDA_GRAPHS`` while default-pool
    workspaces and reusable ``Buffers`` entries are named explicitly.
    Attention workspace claims precede generic ``Buffers`` pool claims so a
    backend workspace allocated through a ``Buffers`` pool keeps its more
    specific label regardless of registration order.
    """
    with _claims_lock:
        snapshot = list(_claimed_owners)
    specific: list[tuple[int, str]] = []
    generic: list[tuple[int, str]] = []
    for reference, extractor, label in snapshot:
        owner = reference()
        if owner is None:
            continue
        target = generic if label == MEMORY_BUFFERS else specific
        try:
            for tensor in extractor(owner):
                _append_tensor_pointer(target, tensor, label, device_index=device_index)
        except (RuntimeError, NotImplementedError) as exc:
            logger.debug(f"memory monitor: could not walk {label!r} owner ({exc})")

    generic.extend(_global_memory_buffer_storages(device_index=device_index))
    return specific + generic

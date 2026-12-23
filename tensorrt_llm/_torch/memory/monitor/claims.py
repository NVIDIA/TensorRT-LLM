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
:func:`claim_attention_metadata` apply weak-reference attribution to
``memory_buffer_utils.Buffers`` pools and attention metadata workspace tensors
with O(1) amortized registration. None of them require history recording or
keep the claimed object alive.
"""

from __future__ import annotations

import itertools
import sys
import threading
import weakref
from typing import TYPE_CHECKING, Callable, Iterable

import torch

from tensorrt_llm.logger import logger

from .names import ATTENTION_WORKSPACE, MEMORY_BUFFERS

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
    from tensorrt_llm._torch.memory_buffer_utils import Buffers

__all__ = [
    "claim_attention_metadata",
    "claim_buffer_pool",
    "claim_module_memory",
    "claim_sampler_runtime",
    "claimed_modules",
    "claimed_runtime_storage_spans",
    "claimed_runtime_storages",
    "claimed_storages",
    "clear_claims",
    "forget_claims_of",
]

#: Modules whose parameters and buffers belong to a label, held weakly.
#: Resolved to storages each time a report is built rather than once at
#: load: an address recorded once keeps its label after the block is freed
#: and reused by an unrelated allocation, while walking the module sees only
#: the storage it holds now -- including after sleep/wake or a weight
#: update has replaced it.
_claimed_modules: list[tuple[weakref.ref[torch.nn.Module], str]] = []

#: Non-module tensor owners (e.g. ``Buffers`` pools, ``AttentionMetadata``) held
#: weakly in an O(1) dict keyed by ``(id(owner), extractor, label)`` alongside an
#: extractor returning their current CUDA ``(storage_ptr, storage_nbytes, label)``
#: spans and the executor token that owned the registration.
_StorageSpan = tuple[int, int, str]
_OwnerExtractor = Callable[[object, list[_StorageSpan], str, int | None], None]
_OwnerKey = tuple[int, _OwnerExtractor, str]
_claimed_owners: dict[_OwnerKey, tuple[object | None, weakref.ref[object]]] = {}
_MIN_PRUNE_THRESHOLD = 32
_claimed_owners_prune_at: int = _MIN_PRUNE_THRESHOLD
_claims_lock = threading.Lock()


def _append_storage_span(
    found: list[_StorageSpan],
    tensor: object,
    label: str,
    device_index: int | None = None,
) -> None:
    if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
        if device_index is not None and tensor.device.index != device_index:
            return
        storage = tensor.untyped_storage()
        ptr = storage.data_ptr()
        if ptr:
            nbytes_fn = getattr(storage, "nbytes", None)
            nbytes = int(nbytes_fn()) if callable(nbytes_fn) else 0
            found.append((ptr, nbytes, label))


def _append_storage_pointer(
    found: list[tuple[int, str]],
    tensor: object,
    label: str,
    device_index: int | None = None,
) -> None:
    if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
        if device_index is not None and tensor.device.index != device_index:
            return
        ptr = tensor.untyped_storage().data_ptr()
        if ptr:
            found.append((ptr, label))


def _collect_buffer_pool_pointers(
    pool: object,
    found: list[_StorageSpan],
    label: str,
    device_index: int | None,
) -> None:
    buffers = getattr(pool, "buffers", None)
    if not isinstance(buffers, dict):
        return
    for blocks in list(buffers.values()):
        for block in list(blocks):
            buf = getattr(block, "buffer", None)
            if isinstance(buf, torch.Tensor):
                _append_storage_span(found, buf, label, device_index=device_index)


_ATTENTION_WORKSPACE_ATTRS = (
    "workspace",
    "cuda_graph_workspace",
    "workspace_buffer",
)
_ATTENTION_WORKSPACE_LIST_ATTRS = (
    "locality_domain_workspaces",
    "locality_domain_cuda_graph_workspaces",
)


_PLAN_STATE_TENSOR_ATTRS = (
    "route_workspace",
    "row_route_offsets",
    "dummy_kv_valid_bits",
    "sage_scales",
)
_SHARED_PREFIX_FA4_TENSOR_ATTRS = (
    "q",
    "out",
    "lse",
    "block_tables",
    "seq_lens",
    "cum_q",
    "cum_kv",
    "table",
    "tail_lens",
    "perm",
    "shared",
    "empty",
)


def _collect_nested_tensors(
    obj: object,
    found: list[_StorageSpan],
    label: str,
    device_index: int | None,
    *,
    max_depth: int = 3,
) -> None:
    """Collect CUDA tensors from shallow dict/list/tuple workspace and plan containers."""
    if isinstance(obj, torch.Tensor):
        _append_storage_span(found, obj, label, device_index=device_index)
        return
    if max_depth <= 0:
        return
    if isinstance(obj, dict):
        for val in list(obj.values()):
            _collect_nested_tensors(val, found, label, device_index, max_depth=max_depth - 1)
    elif isinstance(obj, (list, tuple)):
        for val in list(obj):
            _collect_nested_tensors(val, found, label, device_index, max_depth=max_depth - 1)
    else:
        # PrimTS sparse MLA / DSA plans retain a wrapper whose workspace_buffer may
        # still point to an older CUDA allocation after the shared workspace grows,
        # and DSA plans also carry a graph-stable `lengths` device tensor.
        wrapper = getattr(obj, "wrapper", None)
        if wrapper is not None:
            wrapper_ws = getattr(wrapper, "workspace_buffer", None)
            if isinstance(wrapper_ws, torch.Tensor):
                _append_storage_span(found, wrapper_ws, label, device_index=device_index)
        lengths = getattr(obj, "lengths", None)
        if isinstance(lengths, torch.Tensor):
            _append_storage_span(found, lengths, label, device_index=device_index)
        # Block-sparse PrimTS wrappers expose tensor workspaces via plan_state / captured_plan_states.
        plan_state = getattr(obj, "plan_state", None)
        if plan_state is not None:
            for attr in _PLAN_STATE_TENSOR_ATTRS:
                val = getattr(plan_state, attr, None)
                if isinstance(val, torch.Tensor):
                    _append_storage_span(found, val, label, device_index=device_index)
        captured_states = getattr(obj, "captured_plan_states", None)
        if isinstance(captured_states, dict):
            for state in list(captured_states.values()):
                for attr in _PLAN_STATE_TENSOR_ATTRS:
                    val = getattr(state, attr, None)
                    if isinstance(val, torch.Tensor):
                        _append_storage_span(found, val, label, device_index=device_index)
        # Shared-prefix FA4 (_SamplingState) holds fixed-address step buffers under buffers.{prefix,tail}.
        step_buffers = getattr(obj, "buffers", None)
        if step_buffers is not None:
            for attr in ("perm", "shared", "empty"):
                val = getattr(step_buffers, attr, None)
                if isinstance(val, torch.Tensor):
                    _append_storage_span(found, val, label, device_index=device_index)
            for sub_attr in ("prefix", "tail"):
                sub = getattr(step_buffers, sub_attr, None)
                if sub is None:
                    continue
                for attr in _SHARED_PREFIX_FA4_TENSOR_ATTRS:
                    val = getattr(sub, attr, None)
                    if isinstance(val, torch.Tensor):
                        _append_storage_span(found, val, label, device_index=device_index)
                for nested_attr in ("split_workspace", "split_tables"):
                    nested = getattr(sub, nested_attr, None)
                    if nested is not None:
                        _collect_nested_tensors(
                            nested, found, label, device_index, max_depth=max_depth - 1
                        )


def _collect_attention_workspace_pointers(
    metadata: object,
    found: list[_StorageSpan],
    label: str,
    device_index: int | None,
) -> None:
    for attr in _ATTENTION_WORKSPACE_ATTRS:
        val = getattr(metadata, attr, None)
        if isinstance(val, torch.Tensor):
            _append_storage_span(found, val, label, device_index=device_index)
    for attr in _ATTENTION_WORKSPACE_LIST_ATTRS:
        items = getattr(metadata, attr, None)
        if items is not None:
            for item in list(items):
                if isinstance(item, torch.Tensor):
                    _append_storage_span(found, item, label, device_index=device_index)
    # CSA2 retains per-tile, per-family, PrimTS arena, indexer, and scratch buffers on metadata.
    tiles = getattr(metadata, "_csa2_query_tiles", None)
    if isinstance(tiles, dict):
        for tile in list(tiles.values()):
            for attr in ("workspace", "cuda_graph_workspace"):
                val = getattr(tile, attr, None)
                if isinstance(val, torch.Tensor):
                    _append_storage_span(found, val, label, device_index=device_index)
    for dict_attr in (
        "_csa2_family_workspaces",
        "_csa2_prims_ts_arenas",
        "_csa2_indexer_workspaces",
    ):
        container = getattr(metadata, dict_attr, None)
        if isinstance(container, dict):
            _collect_nested_tensors(container, found, label, device_index)
    # CSA2TrtllmMetadata._bind_swa_pages also caches views of kv_cache_block_offsets
    # in _csa2_buffers; claim only the buffers CSA2 allocates, which own their storage.
    scratch = getattr(metadata, "_csa2_buffers", None)
    if isinstance(scratch, dict):
        for val in list(scratch.values()):
            if (
                isinstance(val, torch.Tensor)
                and val.storage_offset() == 0
                and val.untyped_storage().nbytes() == val.numel() * val.element_size()
            ):
                _append_storage_span(found, val, label, device_index=device_index)
    # FMHA plan caches (PrimTS sparse MLA / DSA / CSA2 / block-sparse / shared-prefix).
    plan_caches = getattr(metadata, "fmha_plan_caches", None)
    if isinstance(plan_caches, dict):
        _collect_nested_tensors(plan_caches, found, label, device_index)
    # beam_shared_prefix._float_workspace keeps one float workspace per KV cache manager;
    # look up only this claimed metadata's manager to avoid cross-executor leakage and
    # concurrent WeakKeyDictionary iteration races.
    beam_mod = sys.modules.get("tensorrt_llm._torch.attention.backends.fmha.beam_shared_prefix")
    beam_workspaces = getattr(beam_mod, "_float_workspace", None) if beam_mod is not None else None
    manager = getattr(metadata, "kv_cache_manager", None)
    if beam_workspaces is not None and manager is not None:
        try:
            workspace = beam_workspaces.get(manager)
        except TypeError:
            workspace = None
        if isinstance(workspace, torch.Tensor):
            _append_storage_span(found, workspace, label, device_index=device_index)


def _collect_attention_cross_buffer_pointers(
    metadata: object,
    found: list[_StorageSpan],
    label: str,
    device_index: int | None,
) -> None:
    cross = getattr(metadata, "cross", None)
    if cross is None:
        return
    pool = getattr(cross, "cuda_graph_buffers", None)
    if pool is None:
        return
    _collect_buffer_pool_pointers(pool, found, label, device_index)


def _collect_process_backend_workspaces(
    found: list[_StorageSpan],
    device_index: int | None,
) -> None:
    """Collect process-wide backend workspace caches when already imported."""
    fi_mod = sys.modules.get("tensorrt_llm._torch.attention.backends.flashinfer")
    xqa_workspaces = getattr(fi_mod, "_xqa_workspaces", None) if fi_mod is not None else None
    if isinstance(xqa_workspaces, dict):
        for val in list(xqa_workspaces.values()):
            if isinstance(val, torch.Tensor):
                _append_storage_span(found, val, ATTENTION_WORKSPACE, device_index=device_index)

    csa2_mod = sys.modules.get("tensorrt_llm._torch.attention.backends.sparse.csa2.module")
    oa_workspaces = (
        getattr(csa2_mod, "_O_A_INPUT_WORKSPACES", None) if csa2_mod is not None else None
    )
    if isinstance(oa_workspaces, dict):
        for pair in list(oa_workspaces.values()):
            if isinstance(pair, tuple):
                for val in pair:
                    if isinstance(val, torch.Tensor):
                        _append_storage_span(
                            found, val, ATTENTION_WORKSPACE, device_index=device_index
                        )

    fa4_mod = sys.modules.get("tensorrt_llm._torch.attention.backends.fmha.flash_attn4_generation")
    fa4_workspaces = getattr(fa4_mod, "_split_workspaces", None) if fa4_mod is not None else None
    if fa4_workspaces is not None:
        for mgr_cache in list(fa4_workspaces.values()):
            if not isinstance(mgr_cache, dict):
                continue
            for entry in list(mgr_cache.values()):
                backing = entry[0] if isinstance(entry, tuple) and entry else None
                if isinstance(backing, tuple):
                    for val in backing:
                        if isinstance(val, torch.Tensor):
                            _append_storage_span(
                                found, val, ATTENTION_WORKSPACE, device_index=device_index
                            )

    qsa_mod = sys.modules.get("tensorrt_llm._torch.attention.backends.sparse.qsa.prims_ts_core")
    qsa_core = getattr(qsa_mod, "_CORE", None) if qsa_mod is not None else None
    if qsa_core is not None:
        ws = getattr(qsa_core, "_workspace", None)
        if isinstance(ws, torch.Tensor):
            _append_storage_span(found, ws, ATTENTION_WORKSPACE, device_index=device_index)
        unmanaged = getattr(qsa_core, "_unmanaged_graph_resources", None)
        if isinstance(unmanaged, dict):
            for entry in list(unmanaged.values()):
                if (
                    isinstance(entry, tuple)
                    and len(entry) >= 2
                    and isinstance(entry[1], torch.Tensor)
                ):
                    _append_storage_span(
                        found, entry[1], ATTENTION_WORKSPACE, device_index=device_index
                    )
        qo_indptr = getattr(qsa_core, "_qo_indptr", None)
        if isinstance(qo_indptr, dict):
            for val in list(qo_indptr.values()):
                if isinstance(val, torch.Tensor):
                    _append_storage_span(found, val, ATTENTION_WORKSPACE, device_index=device_index)

    gqa_split_mod = sys.modules.get(
        "tensorrt_llm._torch.attention.backends.fmha.gqa_split_kv_decode"
    )
    gqa_split_bufs = getattr(gqa_split_mod, "_BUFFERS", None) if gqa_split_mod is not None else None
    if isinstance(gqa_split_bufs, dict):
        _collect_nested_tensors(gqa_split_bufs, found, ATTENTION_WORKSPACE, device_index)

    gqa_rep_mod = sys.modules.get(
        "tensorrt_llm._torch.attention.backends.fmha.gqa_kv_replica_fused"
    )
    gqa_rep_states = getattr(gqa_rep_mod, "_STATES", None) if gqa_rep_mod is not None else None
    if isinstance(gqa_rep_states, dict):
        for state in list(gqa_rep_states.values()):
            for attr in ("workspace", "counters"):
                val = getattr(state, attr, None)
                if isinstance(val, torch.Tensor):
                    _append_storage_span(found, val, ATTENTION_WORKSPACE, device_index=device_index)

    gqa_partial_mod = sys.modules.get("tensorrt_llm._torch.attention.backends.fmha.gqa_kv_replica")
    gqa_partials = (
        getattr(gqa_partial_mod, "_PUSHED_PARTIAL_PLACEHOLDERS", None)
        if gqa_partial_mod is not None
        else None
    )
    if isinstance(gqa_partials, dict):
        _collect_nested_tensors(gqa_partials, found, ATTENTION_WORKSPACE, device_index)

    mp_mod = sys.modules.get(
        "tensorrt_llm._torch.attention.backends.sparse.mixed_precision_high_rows"
    )
    mp_claims = getattr(mp_mod, "_overlay_claims", None) if mp_mod is not None else None
    if isinstance(mp_claims, dict):
        _collect_nested_tensors(mp_claims, found, ATTENTION_WORKSPACE, device_index)


def _prune_dead_owners_locked() -> None:
    """Drop dead weak references from ``_claimed_owners`` and reset the prune watermark."""
    global _claimed_owners_prune_at
    dead = [key for key, (_, ref) in _claimed_owners.items() if ref() is None]
    for key in dead:
        del _claimed_owners[key]
    _claimed_owners_prune_at = max(_MIN_PRUNE_THRESHOLD, len(_claimed_owners) * 2)


def _claim_owner(owner: object, extractor: _OwnerExtractor, label: str) -> bool:
    from . import providers

    if providers.unmonitored_executor_current():
        return False
    executor_token = providers.current_executor()
    try:
        reference = weakref.ref(owner)
    except TypeError:
        logger.debug(f"memory monitor: cannot weakly reference {type(owner).__name__}")
        return False
    key: _OwnerKey = (id(owner), extractor, label)
    with _claims_lock:
        _claimed_owners[key] = (executor_token, reference)
        if len(_claimed_owners) >= _claimed_owners_prune_at:
            _prune_dead_owners_locked()
    return True


def forget_claims_of(token: object) -> None:
    """Drop private buffer/workspace claims registered under ``token``'s executor."""
    if token is None:
        return
    with _claims_lock:
        stale = [key for key, (owner_token, _) in _claimed_owners.items() if owner_token is token]
        for key in stale:
            del _claimed_owners[key]


def _collect_sampler_runtime_pointers(
    sampler: object,
    found: list[_StorageSpan],
    label: str,
    device_index: int | None,
) -> None:
    """Collect lazy serving-time CUDA tensors owned by ``TorchSampler``."""
    penalty_handler = getattr(sampler, "_penalty_handler", None)
    penalty_store = getattr(penalty_handler, "store", None) if penalty_handler is not None else None
    if penalty_store is not None:
        for attr in (
            "counts_cuda",
            "presence_prefix_cuda",
            "request_offsets_cuda",
            "request_num_steps_cuda",
            "request_num_beams_cuda",
        ):
            val = getattr(penalty_store, attr, None)
            if isinstance(val, torch.Tensor):
                _append_storage_span(found, val, label, device_index=device_index)

    bias_cache = getattr(sampler, "_embedding_bias_cache", None)
    if bias_cache is not None:
        slot_allocations = getattr(bias_cache, "_slot_allocations", None)
        if isinstance(slot_allocations, dict):
            seen_ids: set[int] = set()
            for alloc in list(slot_allocations.values()):
                tensor = getattr(alloc, "tensor", None)
                if isinstance(tensor, torch.Tensor) and id(tensor) not in seen_ids:
                    seen_ids.add(id(tensor))
                    _append_storage_span(found, tensor, label, device_index=device_index)
        batch_meta = getattr(bias_cache, "_cached_batch_meta", None)
        if isinstance(batch_meta, torch.Tensor):
            _append_storage_span(found, batch_meta, label, device_index=device_index)

    store = getattr(sampler, "store", None)
    beam_store = getattr(store, "beam_search_store", None) if store is not None else None
    cba = getattr(beam_store, "cba", None) if beam_store is not None else None
    if cba is not None:
        for attr in (
            "cba_tokens",
            "cba_cum_log_probs",
            "cba_normed_scores",
            "cba_lengths",
            "cba_caps",
            "original_log_probs",
            "cba_log_probs",
        ):
            val = getattr(cba, attr, None)
            if isinstance(val, torch.Tensor):
                _append_storage_span(found, val, label, device_index=device_index)


def claim_sampler_runtime(sampler: object) -> bool:
    """Attribute lazily-allocated CUDA tensors owned by ``sampler`` to ``"sampler"``.

    Covers serving-time lazy allocations created after startup tag freezing
    (``PenaltyStore`` occurrence workspaces, ``EmbeddingBiasCache`` packed bias
    buffers, and ``BeamSearchStore.cba`` candidate-beam tensors).

    Args:
        sampler: Sampler instance whose lazy CUDA tensors should be attributed
            to ``Category.SAMPLER`` when a memory report is built.

    Returns:
        ``True`` if ``sampler`` was weakly registered, ``False`` if it cannot be
        weakly referenced or belongs to an unmonitored executor.
    """
    return _claim_owner(sampler, _collect_sampler_runtime_pointers, "sampler")


def claim_buffer_pool(pool: Buffers) -> bool:
    """Attribute CUDA tensors cached in a ``memory_buffer_utils.Buffers`` pool.

    Args:
        pool: ``Buffers`` instance whose cached blocks should be attributed to
            ``MEMORY_BUFFERS`` when a memory report is built.

    Returns:
        ``True`` if ``pool`` was weakly registered, ``False`` if it cannot be
        weakly referenced.
    """
    return _claim_owner(pool, _collect_buffer_pool_pointers, MEMORY_BUFFERS)


def claim_attention_metadata(metadata: AttentionMetadata) -> bool:
    """Attribute attention-backend workspace tensors on ``metadata``.

    For CUDA-graph metadata (``getattr(metadata, "is_cuda_graph", False)``),
    also registers a ``MEMORY_BUFFERS`` walk for any ``cross.cuda_graph_buffers``
    pool attached later on encoder-decoder graph metadata.

    Args:
        metadata: Attention metadata object whose workspace tensors should be
            attributed to ``ATTENTION_WORKSPACE`` when a memory report is built.

    Returns:
        ``True`` if ``metadata`` was weakly registered, ``False`` if it cannot
        be weakly referenced.
    """
    claimed = _claim_owner(metadata, _collect_attention_workspace_pointers, ATTENTION_WORKSPACE)
    if claimed and getattr(metadata, "is_cuda_graph", False):
        _claim_owner(metadata, _collect_attention_cross_buffer_pointers, MEMORY_BUFFERS)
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
    global _claimed_owners_prune_at
    with _claims_lock:
        _claimed_modules.clear()
        _claimed_owners.clear()
        _claimed_owners_prune_at = _MIN_PRUNE_THRESHOLD


def claimed_storages(device_index: int | None = None) -> list[tuple[int, str]]:
    """``(storage pointer, label)`` for every CUDA tensor a claimed module holds now.

    Args:
        device_index: Optional CUDA device ordinal; when given, only tensors on
            that device are returned.

    Returns:
        List of ``(storage_data_ptr, label)`` pairs for live module tensors.
    """
    with _claims_lock:
        snapshot = list(_claimed_modules)
    found: list[tuple[int, str]] = []
    for reference, label in snapshot:
        module = reference()
        if module is None:
            continue
        try:
            tensors: Iterable[torch.Tensor] = itertools.chain(module.parameters(), module.buffers())
            for tensor in tensors:
                _append_storage_pointer(found, tensor, label, device_index=device_index)
        except (RuntimeError, NotImplementedError) as exc:
            # A tensor subclass without plain storage; skip the module, not the report.
            logger.debug(f"memory monitor: could not walk the {label!r} module ({exc})")
    return found


def _walk_runtime_storages_locked(
    snapshot: list[tuple[weakref.ref[object], _OwnerExtractor, str]],
    get_global_buffers: Callable[[], object] | None,
    device_index: int | None,
) -> tuple[list[_StorageSpan], list[str]]:
    """Collect ``(storage_ptr, storage_nbytes, label)`` spans under ``release_guard()``.

    Returns only integer pointers/sizes and formatted error strings so no tensor
    or exception traceback survives after ``release_guard()`` is released.
    """
    specific: list[_StorageSpan] = []
    generic: list[_StorageSpan] = []
    errors: list[str] = []
    for reference, extractor, label in snapshot:
        owner = reference()
        if owner is None:
            continue
        target = generic if label == MEMORY_BUFFERS else specific
        try:
            extractor(owner, target, label, device_index)
        except (RuntimeError, NotImplementedError) as exc:
            errors.append(
                f"memory monitor: could not walk {label!r} owner ({type(exc).__name__}: {exc})"
            )
    try:
        _collect_process_backend_workspaces(specific, device_index)
    except (RuntimeError, NotImplementedError) as exc:
        errors.append(
            f"memory monitor: could not walk backend workspace caches ({type(exc).__name__}: {exc})"
        )
    if get_global_buffers is not None:
        try:
            pool = get_global_buffers()
            _collect_buffer_pool_pointers(pool, generic, MEMORY_BUFFERS, device_index)
        except (RuntimeError, NotImplementedError) as exc:
            errors.append(
                f"memory monitor: could not walk global memory buffers ({type(exc).__name__}: {exc})"
            )
    return specific + generic, errors


def claimed_runtime_storage_spans(device_index: int | None = None) -> list[_StorageSpan]:
    """``(storage pointer, storage nbytes, label)`` for claimed runtime pools and workspaces.

    Private buffer pools and attention metadata are scoped to the monitored
    executor when one is active (so a second unmonitored executor on the same
    GPU cannot register private claims into the monitored executor's reports),
    while the process-wide ``Buffers`` singleton and backend workspace caches
    remain process-wide.

    Args:
        device_index: Optional CUDA device ordinal; when given, only tensors on
            that device are returned.

    Returns:
        List of ``(storage_data_ptr, storage_nbytes, label)`` tuples for live
        runtime buffers and attention workspaces.
    """
    from . import providers

    monitored_token = providers.current_executor() if providers.monitor_held() else None
    with _claims_lock:
        _prune_dead_owners_locked()
        snapshot = [
            (ref, extractor, label)
            for (_, extractor, label), (owner_token, ref) in _claimed_owners.items()
            if monitored_token is None or owner_token is None or owner_token is monitored_token
        ]

    mod = sys.modules.get("tensorrt_llm._torch.memory_buffer_utils")
    release_guard = getattr(mod, "release_guard", None) if mod is not None else None
    get_global_buffers = getattr(mod, "get_memory_buffers", None) if mod is not None else None
    if not callable(get_global_buffers):
        get_global_buffers = None

    if callable(release_guard):
        with release_guard():
            found, errors = _walk_runtime_storages_locked(
                snapshot, get_global_buffers, device_index
            )
    else:
        found, errors = _walk_runtime_storages_locked(snapshot, get_global_buffers, device_index)

    for message in errors:
        logger.debug(message)
    return found


def claimed_runtime_storages(device_index: int | None = None) -> list[tuple[int, str]]:
    """``(storage pointer, label)`` for claimed runtime buffer pools and attention workspaces.

    Resolved after CUDA graph pool ownership so blocks physically inside a
    private graph pool stay attributed to ``CUDA_GRAPHS`` while default-pool
    workspaces and reusable ``Buffers`` entries are named explicitly.
    Attention workspace claims precede generic ``Buffers`` pool claims so a
    backend workspace allocated through a ``Buffers`` pool keeps its more
    specific label regardless of registration order.

    Args:
        device_index: Optional CUDA device ordinal; when given, only tensors on
            that device are returned.

    Returns:
        List of ``(storage_data_ptr, label)`` pairs for live runtime buffers
        and attention workspaces.
    """
    return [(ptr, label) for ptr, _nbytes, label in claimed_runtime_storage_spans(device_index)]

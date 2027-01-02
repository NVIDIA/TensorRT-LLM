# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The unified standalone draft cache of the Kimi K3.1 family's KV cache managers.

A standalone DFlash2 or DSpark drafter keeps one context-KV entry per target token. ``UnifiedDraftCacheMixin`` stores
these entries as extra layers of the target's KV cache manager V2, sharing each request's allocation, reuse match and
disaggregated transfer. The draft layers keep the drafter's sliding window, which no target layer has, so they never
share a lifecycle or a pool with target layers; the manager checks this when it is built. The drafter's history (how
many entries are valid, and the next position) is tracked here because it advances independently of the target's
history: rejected target tokens do not revoke draft entries.

The mixin goes before the engine manager in the family manager's bases (``K31HybridCacheManager``). It overrides the
engine methods that lay out the draft layers (``_lay_out_regions``), describe them (``_explicit_layer_spec``,
``_get_pool_roles``, ``is_local_recurrent_layer``, ``get_layer_owner``, ``draft_layer_ids``, ``get_buffers``), size
every allocation and the pools for them (``_kv_alloc_extra_tokens``, ``_generation_kv_capacity_headroom``, the quota
conversions, ``_get_num_free_blocks_for_layers``) and keep the drafter's history over a request's life
(``_resume_context_cache``, ``_create_kv_cache``, ``update_resources``, ``free_resources``, ``_shutdown_caches``).
Before construction, the classmethod ``unified_draft_cache_kwargs`` declares the ``draft_*`` constructor arguments of
a deployment, or none, and refuses the drafter settings the cache cannot serve. The DFlash worker reads a unified
draft cache through the public names below (``has_standalone_draft_cache``, ``get_draft_buffers``,
``get_draft_block_table``, ``get_draft_history``, ...). Disaggregated serving moves the draft layers as it moves the
target's (they share the target's page and helix layout) and checks both peers keep them alike through
``get_draft_kv_cache_view``; where the peers hold a DSpark drafter's layers under different roles, its refusal carries
``pool_role_mismatch_hint``.
"""

from __future__ import annotations

import hashlib
import os
from collections import OrderedDict, deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from threading import Lock
from typing import TYPE_CHECKING, Any, Collection, Iterable, Iterator, List, Optional, Sequence

import numpy as np
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dspark_config import (
    DSPARK_CONTEXT_LAYOUT_HINT,
    is_standalone_dspark,
)
from tensorrt_llm._torch.pyexecutor.conversation_activity import request_conversation_key
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    ConversationManager,
    KVCacheLayerOwner,
    KVCacheLayerSpec,
    Role,
    _ConversationState,
    _estimate_cache_size_components,
    _prefix_digests,
    _RetainedTurn,
    _token_words,
)
from tensorrt_llm._utils import (
    TensorWrapper,
    convert_to_torch_tensor,
    get_size_in_bytes,
    prefer_pinned,
    torch_dtype_to_binding,
)
from tensorrt_llm.bindings import DataType
from tensorrt_llm.logger import logger
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    BAD_PAGE_INDEX,
    DEFAULT_BEAM_INDEX,
    AttentionLayerConfig,
    BatchDesc,
    BufferConfig,
    DataRole,
    KVCacheDesc,
    LayerId,
    PageIndexMode,
    ReusePolicy,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        KVCacheManagerConfig as KVCacheManagerConfigPy,
    )
    from tensorrt_llm.runtime.kv_cache_manager_v2 import PlannedDropHandle, TokenIdExt, _KVCache


@dataclass(frozen=True)
class StandaloneDraftHistory:
    """Committed draft context length and the next absolute position.

    ``valid_length`` tokens ending just before ``position`` hold drafter
    context KV. Both are independent of the target's history and of any
    scratch capacity reserved for the next draft forward.
    """

    valid_length: int
    position: int

    def __post_init__(self) -> None:
        if type(self.valid_length) is not int or type(self.position) is not int:
            raise ValueError("Standalone draft history requires integer length and position")
        if self.valid_length < 0 or self.position < self.valid_length:
            raise ValueError("Invalid standalone draft history length or position")


@contextmanager
def _draft_window_candidates(kv_cache: _KVCache, input_tokens, backtrack: int):
    """Hold native OPTIONAL candidates without onboarding their pages."""
    candidate = kv_cache.manager.create_kv_cache(
        reuse_scope=kv_cache.reuse_scope,
        input_tokens=input_tokens,
        optional_reuse_max_backtrack=backtrack,
        locality_domain_id=kv_cache.locality_domain_id,
    )
    try:
        yield candidate
    finally:
        candidate.discard_pending_stats()
        candidate.close()


def _committed_text_view(request: LlmRequest, end: int) -> np.ndarray | None:
    # Text context commits use beam zero. The native match consumes this
    # contiguous int32 view synchronously. Multimodal commits can contain
    # content digests in place of the prompt IDs.
    if (
        request.multimodal_hashes is None
        and getattr(request, "py_prompt_embeds", None) is None
        and end <= request.prompt_len
    ):
        prompt = request.get_tokens_view(DEFAULT_BEAM_INDEX)
        if end <= len(prompt):
            return prompt[:end]
    return None


def _draft_window_match_tokens(
    request: LlmRequest, kv_cache: _KVCache, end: int
) -> Sequence[TokenIdExt]:
    text = _committed_text_view(request, end)
    return text if text is not None else kv_cache.committed_tokens


_ConversationKey = tuple[str, int | None, str | None]
_retiring_request: ContextVar[tuple[_KVCache, _ConversationKey, LlmRequest] | None] = ContextVar(
    "kimi_retiring_request", default=None
)


class _TextPrefixDigests:
    """BLAKE2b over native signed 64-bit token words, as in ConversationManager."""

    _ENTRY_OVERHEAD_BYTES = 128

    def __init__(self, max_bytes: int = 128 << 20) -> None:
        self._max_bytes = max_bytes
        self._bytes = 0
        self._recent: OrderedDict[_ConversationKey, tuple[bytes, hashlib.blake2b, int]] = (
            OrderedDict()
        )
        self._lock = Lock()

    @classmethod
    def _entry_bytes(cls, key: _ConversationKey, prefix_len: int) -> int:
        conv_bytes = len(key[0].encode("utf-8")) if isinstance(key[0], str) else 0
        salt_bytes = len(key[2].encode("utf-8")) if isinstance(key[2], str) else 0
        return prefix_len + conv_bytes + salt_bytes + cls._ENTRY_OVERHEAD_BYTES

    def clear(self) -> None:
        with self._lock:
            self._recent.clear()
            self._bytes = 0

    def digests(
        self, key: _ConversationKey, tokens: np.ndarray, lengths: set[int]
    ) -> dict[int, bytes]:
        # Own the bytes before hashing: the request's view can be invalidated by its next update.
        raw = tokens.tobytes()
        words = np.frombuffer(raw, dtype=np.int32)
        with self._lock:
            saved = self._recent.get(key)
            if saved is not None:
                self._recent.move_to_end(key)
        # Keep a complete block behind the last turn so short forks and retained earlier
        # endpoints can share a checkpoint. Compare the entire prefix before resuming it.
        block = 4096
        anchor = max(0, len(words) // block - 1) * block
        if saved is not None and not raw.startswith(saved[0]):
            saved = None
        saved_length = len(saved[0]) // words.itemsize if saved is not None else 0
        hasher = hashlib.blake2b(digest_size=16)
        position = 0
        result = {}
        anchor_bytes = anchor * words.itemsize
        charge = self._entry_bytes(key, anchor_bytes)
        keep = anchor > 0 and charge <= self._max_bytes
        for length in sorted(lengths | {anchor} if keep else lengths):
            if saved is not None and saved_length <= length:
                hasher = saved[1].copy()
                position = saved_length
                saved = None
            if position < length:
                hasher.update(words[position:length].astype(np.int64))
            if length in lengths:
                result[length] = hasher.digest()
            if keep and length == anchor and length != saved_length:
                prefix = raw[:anchor_bytes]
                with self._lock:
                    old = self._recent.pop(key, None)
                    if old is not None:
                        self._bytes -= old[2]
                    self._recent[key] = (prefix, hasher.copy(), charge)
                    self._bytes += charge
                    while self._bytes > self._max_bytes:
                        _, (_, _, evicted_charge) = self._recent.popitem(last=False)
                        self._bytes -= evicted_charge
            position = length
        return result


class _SharedDropHandle:
    """Reference-counted wrapper around one PlannedDropHandle shared across turns."""

    __slots__ = ("_handle", "_refs")

    def __init__(self, handle: PlannedDropHandle) -> None:
        self._handle: PlannedDropHandle | None = handle
        self._refs = 0

    @property
    def alive(self) -> bool:
        return self._handle is not None and self._refs > 0

    def acquire(self) -> "_SharedDropLease":
        if self._handle is None:
            raise RuntimeError("Cannot acquire a dropped _SharedDropHandle")
        self._refs += 1
        return _SharedDropLease(self)

    def release(self) -> None:
        if self._refs <= 0:
            return
        self._refs -= 1
        if self._refs == 0 and self._handle is not None:
            handle = self._handle
            self._handle = None
            handle.drop()


class _SharedDropLease:
    """Single-use lease on a ``_SharedDropHandle`` (idempotent on drop and GC)."""

    __slots__ = ("_shared",)

    def __init__(self, shared: _SharedDropHandle) -> None:
        self._shared: _SharedDropHandle | None = shared

    @property
    def shared(self) -> _SharedDropHandle | None:
        return self._shared

    def drop(self) -> None:
        shared = self._shared
        if shared is None:
            return
        self._shared = None
        shared.release()

    def __del__(self) -> None:
        self.drop()


class _CompositeDropHandle:
    """Drop multiple planned-drop handles together when a retained turn is retired."""

    __slots__ = ("_base_handles", "_depth_leases", "bt16_prefix_keys", "bt16_from_end_depths")

    def __init__(
        self,
        base_handles: Sequence[PlannedDropHandle],
        *,
        depth_leases: dict[int, _SharedDropLease] | None = None,
        prefix_keys: dict[int, bytes] | None = None,
        from_end_depths: frozenset[int] | None = None,
    ) -> None:
        self._base_handles = tuple(base_handles)
        self._depth_leases: dict[int, _SharedDropLease] = dict(depth_leases) if depth_leases else {}
        self.bt16_prefix_keys = prefix_keys
        self.bt16_from_end_depths = from_end_depths

    @property
    def bt16_claimed_depths(self) -> frozenset[int]:
        return frozenset(self._depth_leases)

    def get_shared_handle(self, depth: int) -> _SharedDropHandle | None:
        lease = self._depth_leases.get(depth)
        if lease is None:
            return None
        shared = lease.shared
        return shared if shared is not None and shared.alive else None

    def attach_depth_lease(self, depth: int, lease: _SharedDropLease) -> None:
        if depth in self._depth_leases:
            lease.drop()
            return
        self._depth_leases[depth] = lease

    def drop(self) -> None:
        base_handles = self._base_handles
        self._base_handles = ()
        leases = tuple(self._depth_leases.values())
        self._depth_leases.clear()
        for handle in base_handles:
            handle.drop()
        for lease in leases:
            lease.drop()

    def __del__(self) -> None:
        self._base_handles = ()
        leases = tuple(self._depth_leases.values())
        self._depth_leases.clear()
        for lease in leases:
            lease.drop()


def _is_fixed_bt16_checkpoint(
    depth: int, periodic_interval: int, from_start_offsets: frozenset[int]
) -> bool:
    """Whether ``depth`` is a periodic or start-offset checkpoint after BT16 alignment."""
    if periodic_interval and (-depth) % periodic_interval < 16:
        return True
    return any(pt // 16 * 16 == depth for pt in from_start_offsets)


def _plan_depth_drop(
    request: LlmRequest,
    kv_cache: _KVCache,
    depth: int,
    periodic_interval: int = 0,
    from_start_offsets: frozenset[int] = frozenset(),
) -> PlannedDropHandle | None:
    """Build a planned drop handle for one non-fixed full-block checkpoint at ``depth``."""
    block = kv_cache.tokens_per_block
    if block != 64 or depth <= 0 or depth % block != 0 or depth > kv_cache.num_committed_tokens:
        return None
    if _is_fixed_bt16_checkpoint(depth, periodic_interval, from_start_offsets):
        return None
    expected_key = kv_cache._get_committed_prefix_key(depth)
    if expected_key is None:
        return None
    tokens = _draft_window_match_tokens(request, kv_cache, depth)
    if len(tokens) < depth:
        return None
    candidate = kv_cache.manager.create_kv_cache(
        reuse_scope=kv_cache.reuse_scope,
        input_tokens=tokens[:depth],
        locality_domain_id=kv_cache.locality_domain_id,
    )
    try:
        candidate.discard_pending_stats()
        if (
            candidate.num_committed_tokens != depth
            or candidate._get_committed_prefix_key(depth) != expected_key
        ):
            return None
        candidate.stop_committing()
        return candidate.plan_committed_block_drop()
    finally:
        candidate.discard_pending_stats()
        candidate.close()


class _DraftWindowConversationManager(ConversationManager):
    """Keep the newest turn's near-end KDA windows through a superseded turn's drop."""

    def __init__(self, max_num_turns: int, window: int, end_offset: int):
        super().__init__(max_num_turns, drop_extended_turns=True)
        self._window = window
        self._end_offset = end_offset
        self._text_digests = _TextPrefixDigests()
        self._bt16_fallback_drop = False
        self._bt16_periodic_interval = 0
        self._bt16_from_start: frozenset[int] = frozenset()
        self._bt16_from_end: tuple[int, ...] = ()

    def clear(self) -> None:
        super().clear()
        self._text_digests.clear()

    def _turn_from_end_depths(self, end: int) -> set[int]:
        return {
            (end - offset) // 16 * 16
            for offset in self._bt16_from_end
            if offset > 0 and end - offset > 0
        }

    def _build_turn_handle(
        self,
        request: LlmRequest,
        kv_cache: _KVCache,
        base_handle: PlannedDropHandle,
        state: _ConversationState,
    ) -> PlannedDropHandle:
        """Attach BT16 fallback/inherited-claim handles and complete-block prefix keys."""
        end = kv_cache.num_committed_tokens
        block = kv_cache.tokens_per_block
        scope = kv_cache.reuse_scope
        depth_leases: dict[int, _SharedDropLease] = {}
        # Compute real complete-block prefix keys first so claim inheritance can verify exact
        # prefix-key equality (preventing divergent forks from claiming unrelated prefix keys).
        from_end_depths = self._turn_from_end_depths(request.prompt_len)
        pkeys: dict[int, bytes] = {}
        if block > 0:
            check_depths = {end // 16 * 16} | from_end_depths
            if end > block and end % 16 != 0 and end == request.prompt_len:
                check_depths.add(end - end % block)
            for d in check_depths:
                if d > 0 and d % block == 0 and d <= end:
                    pk = kv_cache._get_committed_prefix_key(d)
                    if pk is not None:
                        pkeys[d] = pk
        base_handles: tuple[PlannedDropHandle, ...] = (base_handle,)
        if self._bt16_fallback_drop and block == 64:
            # 1. Claim this turn's own unaligned terminal fallback block (if non-fixed).
            if end > block and end % 16 != 0 and end == request.prompt_len:
                fb = end - end % block
                h = _plan_depth_drop(
                    request,
                    kv_cache,
                    fb,
                    self._bt16_periodic_interval,
                    self._bt16_from_start,
                )
                if h is not None:
                    depth_leases[fb] = _SharedDropHandle(h).acquire()
            elif (
                end >= block
                and end % block == 0
                and request.prompt_len > end
                and request.prompt_len % 16 != 0
                and request.prompt_len - request.prompt_len % block == end
                and not _is_fixed_bt16_checkpoint(
                    end, self._bt16_periodic_interval, self._bt16_from_start
                )
            ):
                # Unreusable unaligned terminal partial block was skipped at commit time, so
                # `base_handle` already owns the fallback full-block checkpoint at `end`. Wrap
                # it as a refcounted depth lease so chained `from_end` turns and kept sibling
                # forks can inherit it without a redundant `_plan_depth_drop` radix walk.
                depth_leases[end] = _SharedDropHandle(base_handle).acquire()
                base_handles = ()
            # 2. Inherit claims on any complete-block aligned from_end checkpoint that is
            #    claimed by ANY currently retained turn in this scope WITH THE EXACT SAME
            #    prefix key at that depth (chained 40,035 -> 41,024 -> 41,025 without ever
            #    claiming a divergent fork's distinct prefix key!).
            existing_claim_keys: dict[int, dict[bytes, _SharedDropHandle]] = {}
            for t in state.retained_turns:
                if t.reuse_scope != scope or not isinstance(t.drop_handle, _CompositeDropHandle):
                    continue
                t_keys = t.drop_handle.bt16_prefix_keys or {}
                for d in t.drop_handle.bt16_claimed_depths:
                    tk = t_keys.get(d)
                    shared = t.drop_handle.get_shared_handle(d)
                    if tk is not None and shared is not None:
                        existing_claim_keys.setdefault(d, {}).setdefault(tk, shared)
            for pt in from_end_depths:
                pk = pkeys.get(pt)
                if pk is None or pt in depth_leases:
                    continue
                donor_shared = existing_claim_keys.get(pt, {}).get(pk)
                if donor_shared is None:
                    continue
                # Reuse the donor's refcounted PlannedDropHandle directly: it already holds
                # the exact same (depth, prefix_key, scope) claim without re-hashing the prompt.
                depth_leases[pt] = donor_shared.acquire()
        if not depth_leases and not pkeys:
            return base_handle
        return _CompositeDropHandle(
            base_handles,
            depth_leases=depth_leases,
            prefix_keys=pkeys or None,
            from_end_depths=frozenset(from_end_depths) if from_end_depths else None,
        )

    def _protect_kept_siblings(
        self,
        request: LlmRequest,
        kv_cache: _KVCache,
        scope: Any,
        to_drop: Sequence[_RetainedTurn],
        kept: Sequence[_RetainedTurn],
    ) -> None:
        """Before dropping superseded turns, protect kept sibling forks sharing exact prefix keys.

        Works identically for text and multimodal turns, and attaches a refcounted lease on
        the retiring donor's ``_SharedDropHandle`` if re-planning returns ``None`` so any number
        of kept siblings remain protected without nesting or double-dropping.
        """
        if not (to_drop and kept and self._bt16_fallback_drop):
            return
        dropping_by_key: dict[tuple[int, bytes], _SharedDropHandle] = {}
        for t in to_drop:
            if not isinstance(t.drop_handle, _CompositeDropHandle):
                continue
            t_keys = t.drop_handle.bt16_prefix_keys or {}
            for d in t.drop_handle.bt16_claimed_depths:
                tk = t_keys.get(d)
                shared = t.drop_handle.get_shared_handle(d)
                if tk is not None and shared is not None:
                    dropping_by_key.setdefault((d, tk), shared)
        if not dropping_by_key:
            return
        for fork in kept:
            if fork.reuse_scope != scope:
                continue
            fork_claims = getattr(fork.drop_handle, "bt16_claimed_depths", frozenset())
            fork_keys = getattr(fork.drop_handle, "bt16_prefix_keys", None) or {}
            fork_from_end = getattr(fork.drop_handle, "bt16_from_end_depths", None)
            needed = (
                set(fork_from_end)
                if fork_from_end is not None
                else self._turn_from_end_depths(fork.num_committed_tokens)
            ) - fork_claims
            if not needed:
                continue
            for d in needed:
                fk = fork_keys.get(d)
                if fk is None:
                    continue
                donor_shared = dropping_by_key.get((d, fk))
                if donor_shared is None or not donor_shared.alive:
                    continue
                lease = donor_shared.acquire()
                if isinstance(fork.drop_handle, _CompositeDropHandle):
                    fork.drop_handle.attach_depth_lease(d, lease)
                else:
                    fork.drop_handle = _CompositeDropHandle(
                        (fork.drop_handle,),
                        depth_leases={d: lease},
                        prefix_keys=fork_keys or None,
                    )

    @staticmethod
    def _prefix_key_digests(
        kv_cache: _KVCache,
        tokens: np.ndarray | None,
        lengths: set[int],
        state: _ConversationState,
        scope: Any,
        end: int,
    ) -> dict[int, bytes] | None:
        """O(1) exact prefix digests from native radix-tree block keys plus <=1 partial block tail."""
        block = int(getattr(kv_cache, "tokens_per_block", 0) or 0)
        get_key = getattr(kv_cache, "_get_committed_prefix_key", None)
        if block <= 0 or get_key is None:
            return None
        # Only use tagged O(1) digests when EVERY retained turn in this scope uses the same tag,
        # preventing mixed 16B/17B digest tags when a shorter fork arrives before a later extension.
        for turn in state.retained_turns:
            if turn.reuse_scope == scope:
                d = turn.committed_digest
                if len(d) != 17 or d[0] != 1:
                    return None
        is_text = isinstance(tokens, np.ndarray) and tokens.ndim == 1 and tokens.dtype == np.int32
        committed_seq = None if is_text else kv_cache.committed_tokens
        result: dict[int, bytes] = {}
        for length in lengths | {end}:
            fl = (length // block) * block
            pk = b"" if fl == 0 else get_key(fl)
            if pk is None:
                return None
            if length > fl:
                if is_text:
                    tail = tokens[fl:length].astype(np.int64).tobytes()
                else:
                    tail = _token_words(committed_seq[fl:length])
            else:
                tail = b""
            result[length] = b"\x01" + hashlib.blake2b(pk + tail, digest_size=16).digest()
        return result

    def _retain_and_drop_extended(
        self, state: _ConversationState, drop_handle: PlannedDropHandle, kv_cache: _KVCache
    ) -> _RetainedTurn:
        active = _retiring_request.get()
        end = kv_cache.num_committed_tokens
        if active is None or active[0] is not kv_cache:
            return super()._retain_and_drop_extended(state, drop_handle, kv_cache)
        _, key, request = active
        drop_handle = self._build_turn_handle(request, kv_cache, drop_handle, state)
        scope = kv_cache.reuse_scope
        lengths = {
            turn.num_committed_tokens
            for turn in state.retained_turns
            if turn.reuse_scope == scope and turn.num_committed_tokens <= end
        }
        tokens = _committed_text_view(request, end)
        digests = self._prefix_key_digests(kv_cache, tokens, lengths, state, scope, end)
        if digests is None:
            if isinstance(tokens, np.ndarray) and tokens.ndim == 1 and tokens.dtype == np.int32:
                digests = self._text_digests.digests(key, tokens, lengths | {end})
            else:
                # Non-array / multimodal path: compute exact prefix digests identically to
                # ConversationManager._retain_and_drop_extended so sibling-fork protection
                # runs uniformly for both text and multimodal turns!
                words = _token_words(kv_cache.committed_tokens)
                digests = _prefix_digests(words, list(lengths) + [end])
        if lengths:
            to_drop = []
            kept = deque()
            for turn in state.retained_turns:
                if (
                    turn.reuse_scope == scope
                    and digests.get(turn.num_committed_tokens) == turn.committed_digest
                ):
                    to_drop.append(turn)
                else:
                    kept.append(turn)
            self._protect_kept_siblings(request, kv_cache, scope, to_drop, kept)
            state.retained_turns = kept
            for turn in to_drop:
                turn.drop_handle.drop()
        return _RetainedTurn(
            drop_handle, num_committed_tokens=end, reuse_scope=scope, committed_digest=digests[end]
        )

    def save_drop_plan(self, request: LlmRequest, kv_cache: _KVCache) -> None:
        end = kv_cache.num_committed_tokens
        key = request_conversation_key(request)
        state = self._conversation_states.get(key)
        if key is None or state is None or state.current_request_id != request.py_request_id:
            return super().save_drop_plan(request, kv_cache)

        context = _retiring_request.set((kv_cache, key, request))
        try:
            if any(
                0 < end - turn.num_committed_tokens < self._window + self._end_offset
                for turn in state.retained_turns
            ):
                # Hold complete windows for earlier checkpoints across the superseded plan's drop.
                tokens = _draft_window_match_tokens(request, kv_cache, end)
                with _draft_window_candidates(kv_cache, tokens, self._end_offset):
                    return super().save_drop_plan(request, kv_cache)
            return super().save_drop_plan(request, kv_cache)
        finally:
            _retiring_request.reset(context)


@dataclass(frozen=True)
class DraftHistoryUpdate:
    """One forward's draft history, which its manager publishes once that forward is done."""

    manager: UnifiedDraftCacheMixin
    request_ids: tuple[int, ...]
    cache_instances: tuple[object, ...]
    values_host: torch.Tensor
    # Recorded on the current stream at capture, after the forward that wrote the draft pages and the
    # device-to-host copy of a CUDA ``values``.
    copied: Optional[torch.cuda.Event] = None

    @classmethod
    def capture(
        cls,
        manager: UnifiedDraftCacheMixin,
        request_ids: tuple[int, ...],
        values: torch.Tensor,
    ) -> DraftHistoryUpdate:
        """Queue a length/position readback on the current stream.

        Args:
            manager: The unified cache manager owning the draft layers.
            request_ids: Requests of the rows of ``values``.
            values: ``[len(request_ids), 2]`` integer tensor of
                ``(valid_length, position)`` per request.
        """
        if tuple(values.shape) != (len(request_ids), 2):
            raise ValueError("Draft history update requires one length/position pair per request")
        values_host = torch.empty(
            values.shape,
            dtype=values.dtype,
            device="cpu",
            pin_memory=values.is_cuda and prefer_pinned(),
        )
        values_host.copy_(values, non_blocking=True)
        copied = None
        if torch.cuda.is_available():
            copied = torch.cuda.Event()
            copied.record()
        return cls(
            manager,
            tuple(request_ids),
            tuple(manager.kv_cache_map[request_id] for request_id in request_ids),
            values_host,
            copied,
        )

    def is_ready(self) -> bool:
        """Whether the forward and the readback are done, so that publishing does not wait."""
        return self.copied is None or self.copied.query()

    def publish(self) -> None:
        """Publish the readback for active caches without rewinding their draft position."""
        if self.copied is not None:
            self.copied.synchronize()
        for request_id, cache, (length, position) in zip(
            self.request_ids, self.cache_instances, self.values_host.tolist()
        ):
            current = self.manager.kv_cache_map.get(request_id)
            if current is cache and current.is_active:
                # A later context chunk can publish its history on the host
                # while this forward's readback is still queued.
                published = self.manager.get_draft_history(request_id)
                if published is not None and position < published.position:
                    continue
                self.manager.set_draft_history(request_id, length, position)


def draft_layer_sizes(
    *,
    draft_num_layers: int = 0,
    draft_num_kv_heads: int = 0,
    draft_head_dim: int = 0,
    draft_dtype: DataType = DataType.BF16,
    draft_kv_factor: int = 2,
    **kwargs,
) -> tuple[int, ...]:
    """Bytes per token of each standalone draft layer of a unified cache.

    Extra keyword arguments are accepted so callers can pass the whole draft
    keyword set of the manager constructor.
    """
    del kwargs
    if draft_num_layers < 0:
        raise ValueError("Draft layer count must be nonnegative")
    if not draft_num_layers:
        return ()
    if min(draft_num_kv_heads, draft_head_dim) <= 0:
        raise ValueError("Standalone draft cache dimensions must be positive")
    if draft_dtype not in (DataType.HALF, DataType.BF16, DataType.FP8):
        raise ValueError("Standalone draft KV supports FP16, BF16 and FP8 storage")
    if draft_kv_factor not in (1, 2):
        raise ValueError("Standalone draft KV stores one or two planes")
    size = get_size_in_bytes(draft_num_kv_heads * draft_head_dim * draft_kv_factor, draft_dtype)
    return (size,) * draft_num_layers


def estimate_draft_cache_size_components(
    layer_sizes: Sequence[int],
    tokens_per_block: int,
    *,
    generation_capacity_headroom: int,
    scratch_tokens: int = 0,
    window_size: int | None = None,
) -> tuple[int, int, int]:
    """Draft storage cost in the units of the engine's ``_estimate_cache_size_components``.

    Args:
        layer_sizes: Bytes per token of each draft layer.
        tokens_per_block: Physical tokens per page.
        generation_capacity_headroom: Capacity a generation request holds
            beyond its history.
        scratch_tokens: Draft scratch capacity per request.
        window_size: Draft history window, or None for full history.
    """
    retention_window = window_size + 1 if window_size is not None else None
    context, generation, per_request = _estimate_cache_size_components(
        layer_sizes,
        [retention_window] * len(layer_sizes),
        tokens_per_block,
        scratch=False,
        generation_capacity_headroom=generation_capacity_headroom,
    )
    return context, generation, per_request + scratch_tokens * sum(layer_sizes)


def draft_pool_group_conflicts(
    pool_group_layers: Sequence[Collection[int]], draft_layers: Collection[int]
) -> list[int]:
    """Indices of the pool groups that hold standalone draft layers beside other layers.

    Args:
        pool_group_layers: The local layer ids of each pool group, in pool group order.
        draft_layers: The local layer ids of the standalone draft layers.
    """
    draft = frozenset(draft_layers)
    return [
        index
        for index, layers in enumerate(pool_group_layers)
        if not draft.isdisjoint(layers) and not draft.issuperset(layers)
    ]


def _is_standalone_dflash(spec_config: Any) -> bool:
    """Whether the drafter is a standalone block drafter: DFlash, or DSpark shipped as its own checkpoint."""
    return spec_config is not None and (
        spec_config.spec_dec_mode.is_dflash() or is_standalone_dspark(spec_config)
    )


def _carries_dflash_context(spec_config: Any, is_disagg: bool) -> bool:
    """Whether a DFlash drafter's context travels in a unified draft cache: always under disaggregated serving.

    A DFlash drafter rebuilds its context from the target's hidden states
    during prefill and keeps it in its own buffers, so without helix or an
    aggregated opt-in the draft layers only carry that context across the
    cache transceiver.
    """
    return _is_standalone_dflash(spec_config) and is_disagg


def _is_mla_dflash(spec_config: Any, draft_config: Any) -> bool:
    """Whether this is DFlash with a standalone MLA drafter, or a standalone DSpark drafter: the family's DSpark
    drafter keeps one row per token and layer, as the MLA drafter keeps one latent."""
    if spec_config is None or spec_config._use_shared_kv_cache or draft_config is None:
        return False
    if spec_config.spec_dec_mode.is_dflash():
        config = draft_config.pretrained_config
        return (getattr(config, "dflash_config", None) or {}).get("attention_mode") == "mla"
    return is_standalone_dspark(spec_config)


def _helix_sharded(mapping: Any) -> bool:
    return mapping.has_cp_helix() or mapping.helix_repurposed_cp_size > 1


@dataclass(frozen=True)
class MlaDFlashContextPolicy:
    """Whether this drafter stores its context in KV pages for a deployment."""

    when_aggregated: bool = False

    @classmethod
    def for_drafter(cls, draft_model: Any) -> MlaDFlashContextPolicy:
        return cls(
            when_aggregated=getattr(draft_model, "unified_draft_cache_when_aggregated", False)
            is True
        )

    def __call__(self, mapping: Any, is_disagg: bool) -> bool:
        return self.when_aggregated or is_disagg or _helix_sharded(mapping)


def _needs_unified_mla_dflash(
    spec_config: Any, draft_config: Any, mapping: Any, is_disagg: bool, draft_model: Any
) -> bool:
    """Whether an MLA DFlash drafter's context KV goes to the unified draft
    cache: under helix (its pages are sharded over CP), when the drafter
    keeps it there in every deployment, or when it carries it across
    disaggregated serving."""
    if not _is_mla_dflash(spec_config, draft_config):
        return False
    uses_pages = MlaDFlashContextPolicy.for_drafter(draft_model)
    return uses_pages(mapping, is_disagg)


def _draft_cache_kwargs(draft: Any, draft_config: Any, spec_config: Any) -> dict:
    """Draft storage properties of a unified draft cache, as manager kwargs.

    A GQA drafter shards its KV heads like its attention; an MLA drafter
    (``_kv_factor == 1``) stores one latent per token and layer, sharded
    by page over its own helix mapping (``_helix_mapping``) when it has one.
    The scratch is the next block of ``max_draft_len + 1`` tokens.
    """
    config = draft_config.pretrained_config
    draft_mapping = getattr(draft, "_helix_mapping", None)
    if draft_mapping is None:
        # Shard heads like the drafter's attention, which runs on the
        # repurposed (CP folded into TP) mapping under helix.
        draft_mapping = draft_config.mapping
        if draft_mapping.has_cp_helix():
            draft_mapping = draft_mapping.repurpose_helix_cp_to_tp()
    mla = getattr(draft, "_kv_factor", 2) == 1
    if mla:
        num_layers = draft._num_attn_layers
        num_kv_heads = attention_tp_size = 1
        head_dim = draft._head_dim
    else:
        num_layers = config.num_hidden_layers
        num_heads = config.num_attention_heads
        num_kv_heads = getattr(config, "num_key_value_heads", num_heads)
        head_dim = getattr(config, "head_dim", None)
        if head_dim is None:
            head_dim = config.hidden_size // num_heads
        attention_tp_size = 1 if draft_mapping.enable_attention_dp else draft_mapping.tp_size
    dtype = draft.fc.weight.dtype if hasattr(draft, "fc") else torch.bfloat16
    if dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Standalone draft KV supports FP16 and BF16 storage")
    if mla and getattr(draft, "context_kv_fp8", False):
        # The drafter keeps FP8 E4M3 latents.
        dtype = torch.float8_e4m3fn
    return dict(
        draft_num_layers=num_layers,
        draft_kv_factor=1 if mla else 2,
        draft_cp_size=(draft_mapping.cp_size if draft_mapping.has_cp_helix() else 1),
        draft_num_kv_heads=(num_kv_heads + attention_tp_size - 1) // attention_tp_size,
        draft_head_dim=head_dim,
        draft_dtype=torch_dtype_to_binding(dtype),
        draft_total_num_kv_heads=num_kv_heads,
        draft_scratch_tokens=spec_config.max_draft_len + 1,
    )


class UnifiedDraftCacheMixin:
    """A family manager's unified standalone draft cache (see the module docstring).

    Lists before the engine's KV cache manager V2 in a manager's bases. Constructed without ``draft_*`` arguments,
    or with ``draft_num_layers=0``, the manager has no draft layers and every seam keeps the engine's behaviour.
    """

    # Declared on the class for instances built without running __init__.
    _draft_layer_sizes: tuple[int, ...] = ()
    _standalone_draft_layer_ids: tuple[int, ...] = ()
    _standalone_draft_reserve: int = 0
    _draft_registered_as_model_layers: bool = False
    _pp_draft_reservations_only: bool = False
    _unified_draft_layer_specs: dict = {}
    _pending_draft_history: Sequence[DraftHistoryUpdate] = ()
    _engine_generation_kv_capacity_headroom: int = 0
    _optional_draft_group: Optional[int] = None
    _draft_reuse_policy = ReusePolicy.REQUIRED
    draft_window_size: Optional[int] = None

    def __init__(
        self,
        *args,
        draft_num_layers: int = 0,
        draft_cp_size: int = 1,
        draft_num_kv_heads: int = 0,
        draft_head_dim: int = 0,
        draft_dtype: DataType = DataType.BF16,
        draft_kv_factor: int = 2,
        draft_total_num_kv_heads: Optional[int] = None,
        draft_scratch_tokens: int = 0,
        draft_window_size: Optional[int] = None,
        pp_draft_reservations_only: bool = False,
        **kwargs,
    ) -> None:
        self._pp_draft_reservations_only = pp_draft_reservations_only
        self._init_standalone_draft_cache(
            draft_num_layers=draft_num_layers,
            draft_num_kv_heads=draft_num_kv_heads,
            draft_head_dim=draft_head_dim,
            draft_dtype=draft_dtype,
            draft_kv_factor=draft_kv_factor,
            draft_total_num_kv_heads=draft_total_num_kv_heads,
            draft_scratch_tokens=draft_scratch_tokens,
            draft_window_size=draft_window_size,
            layer_specs=kwargs.get("layer_specs"),
            is_draft=bool(kwargs.get("is_draft", False)),
        )
        super().__init__(*args, **kwargs)
        self._check_standalone_draft_isolation()
        if self._draft_reuse_policy == ReusePolicy.OPTIONAL:
            layer = self.layer_offsets[self._standalone_draft_layer_ids[0]]
            self._optional_draft_group = self.impl.get_buffer_group_id(layer, Role.KEY)
            config = self.kv_cache_config
            if (
                self.conversation_manager is not None
                and config.block_reuse_config.drop_extended_turns
            ):
                assert draft_window_size is not None
                offsets = config.mamba_state_config.additional_snapshot_offsets_from_end
                offset = max((n for n in offsets if 0 < n < draft_window_size), default=0)
                if offset:
                    self.conversation_manager = _DraftWindowConversationManager(
                        config.block_reuse_config.max_num_turns, draft_window_size, offset
                    )
        if self._standalone_draft_layer_ids and draft_cp_size != self._helix_cp_size:
            # Disaggregated transfer moves the draft pages as it moves the target's: one
            # physical page per rank and ledger block, [cp_rank::cp_size] under helix.
            raise NotImplementedError(
                "A unified standalone draft cache under helix needs the drafter's context "
                f"sharded like the target's pages (draft CP size {draft_cp_size}, helix CP "
                f"size {self._helix_cp_size})."
            )

    @classmethod
    def unified_draft_cache_kwargs(
        cls,
        *,
        model_engine: Any,
        draft_config: Any,
        spec_config: Any,
        mapping: Any,
        kv_cache_config: Any,
        is_disagg: bool,
    ) -> dict:
        """The ``draft_*`` constructor arguments of this deployment's unified draft cache, or ``{}`` for none.

        A windowed GQA DSpark drafter sends its paged context with the target in disaggregated
        serving. DFlash also uses this cache under Helix or an MLA drafter's aggregated opt-in.
        """
        if spec_config is None:
            return {}
        draft_model = getattr(model_engine.model, "draft_model", None)
        if not spec_config.spec_dec_mode.is_dflash():
            # The family's K31DSparkDraftModel (general and helix8 targets, and a tep context
            # server with TRTLLM_K31_DSPARK_CONTEXT_ROWS=1) declares _kv_factor == 1. It owns its
            # context through the MLA/single-latent unified path below. Otherwise the SM103 tep and
            # dep perf targets run GQA DSpark (_kv_factor == 2, TRTLLM backend) with a windowed
            # unified draft cache.
            if getattr(draft_model, "_kv_factor", 2) != 1:
                if (
                    not is_disagg
                    or not spec_config.spec_dec_mode.is_dspark()
                    or spec_config.draft_is_embedded_in_target
                    or spec_config.draft_len_schedule is not None
                    or os.environ.get("TRTLLM_DISAGG_SHARED_DRAFT_KV", "auto") not in ("1", "auto")
                    or draft_config is None
                    or draft_model is None
                    or getattr(draft_model, "_kv_factor", 2) != 2
                    or draft_model.dflash_attention_backend != "TRTLLM"
                ):
                    return {}
                # The loaded backbone resolves transformer_layer_config and per-layer mask overrides.
                # Block attention counts leftward distance inclusively; the cache counts tokens.
                left_bounds = {
                    draft_model._resolve_block_attention(layer)[1][0]
                    for layer in range(draft_config.pretrained_config.num_hidden_layers)
                }
                if len(left_bounds) != 1 or -1 in left_bounds:
                    return {}
                declaration = _draft_cache_kwargs(draft_model, draft_config, spec_config)
                if (
                    getattr(draft_model, "pp_draft_reservations_only", False) is True
                    and mapping.pp_size > 1
                    and not mapping.is_last_pp_rank()
                ):
                    # The non-owner keeps window pages for prefix admission. Half-width
                    # rows retain the native physical slot counts at the allocation grain.
                    heads = declaration["draft_num_kv_heads"]
                    declaration["pp_draft_reservations_only"] = True
                    if heads >= 2 and heads % 2 == 0:
                        declaration.update(
                            draft_num_kv_heads=heads // 2,
                            draft_total_num_kv_heads=heads // 2,
                        )
                return dict(declaration, draft_window_size=left_bounds.pop() + 1)
        needs_mla = _needs_unified_mla_dflash(
            spec_config, draft_config, mapping, is_disagg, draft_model
        )
        unified = _carries_dflash_context(spec_config, is_disagg) or needs_mla
        if not unified:
            return {}
        if draft_model is None:
            raise ValueError(
                "A DFlash deployment that keeps the drafter's context KV in the unified draft cache "
                "needs the target model's draft_model."
            )
        if is_disagg:
            logger.info_once(
                "The DFlash drafter's context KV travels with the prompt KV in the unified draft cache.",
                key="k31_unified_draft_cache_disagg",
            )
        return _draft_cache_kwargs(draft_model, draft_config, spec_config)

    # Draft layers through the engine manager: the methods that lay out, describe, size, cost and release them.

    def _lay_out_regions(self, config: KVCacheManagerConfigPy) -> KVCacheManagerConfigPy:
        """Append the draft layers to the final layer list, then lay out the engine's regions."""
        return super()._lay_out_regions(self._append_standalone_draft_layers(config))

    def _explicit_layer_spec(self, local_layer_id: int) -> Optional[KVCacheLayerSpec]:
        """A draft layer's storage, which the engine's per-layer accessors read; the engine's otherwise."""
        spec = self._unified_draft_layer_specs.get(int(local_layer_id))
        return spec if spec is not None else super()._explicit_layer_spec(local_layer_id)

    def _get_pool_roles(self, pool_id: int) -> tuple[DataRole, Optional[DataRole]]:
        """A draft pool's roles, from the layer of its first buffer: its draft layers fill a pool group of their
        own."""
        spec = self._unified_draft_layer_specs.get(
            int(self.impl.buffer_grouping[pool_id][0].layer_id)
        )
        if spec is not None:
            return Role.KEY, Role.VALUE if spec.kv_factor == 2 else None
        return super()._get_pool_roles(pool_id)

    def is_local_recurrent_layer(self, local_layer_idx: int) -> bool:
        """Draft layers are attention layers."""
        if local_layer_idx in self._unified_draft_layer_specs:
            return False
        return super().is_local_recurrent_layer(local_layer_idx)

    def get_layer_owner(self, global_layer_id: int) -> KVCacheLayerOwner:
        if global_layer_id in self._standalone_draft_layer_ids:
            return KVCacheLayerOwner.DRAFT
        return super().get_layer_owner(global_layer_id)

    def get_layer_dtype(self, global_layer_id: int) -> DataType:
        """A draft layer's storage dtype, the drafter's (which disaggregated peers compare); the engine's otherwise."""
        if global_layer_id in self._standalone_draft_layer_ids:
            return self._draft_dtype
        return super().get_layer_dtype(global_layer_id)

    @property
    def draft_layer_ids(self) -> tuple[int, ...]:
        """The draft layers' global ids, which need not be model layers of this manager; the engine's without them."""
        return self._standalone_draft_layer_ids or super().draft_layer_ids

    def get_buffers(
        self, layer_idx: int, kv_layout: str = "NHD", **kwargs
    ) -> Optional[torch.Tensor]:
        local_layer_idx = self.layer_offsets[layer_idx]
        if self._is_standalone_draft_layer(local_layer_idx):
            return self._get_draft_buffer_view(local_layer_idx, kv_layout)
        return super().get_buffers(layer_idx, kv_layout, **kwargs)

    @property
    def _kv_alloc_extra_tokens(self) -> int:
        """The engine's tokens beyond a request's history, plus the drafter's scratch for its next forward."""
        return super()._kv_alloc_extra_tokens + self._standalone_draft_reserve

    @property
    def _generation_kv_capacity_headroom(self) -> int:
        """The engine's generation headroom, plus the drafter's scratch that every allocation also covers.

        The engine assigns its value once in ``__init__`` (the setter keeps it); the reserve is known before then.
        """
        return self._engine_generation_kv_capacity_headroom + self._standalone_draft_reserve

    @_generation_kv_capacity_headroom.setter
    def _generation_kv_capacity_headroom(self, value: int) -> None:
        self._engine_generation_kv_capacity_headroom = value

    def _get_runtime_cache_size_layer_components(self) -> tuple[List[int], List[Optional[int]]]:
        """The engine's layers without the draft layers, which :meth:`_runtime_cache_size_components` costs.

        Draft layers registered as model layers take the local ids after the model's own, which have no attention
        window entry; without explicit layer specs the engine lists one entry per local layer.
        """
        if not self._draft_registered_as_model_layers:
            return super()._get_runtime_cache_size_layer_components()
        layer_sizes = []
        attention_windows = []
        for local_layer_idx in range(self.num_local_layers):
            if local_layer_idx in self._unified_draft_layer_specs:
                continue
            layer_sizes.append(
                self.get_layer_bytes_per_token(local_layer_idx=local_layer_idx, data_role=Role.ALL)
            )
            attention_windows.append(self.max_attention_window_vec[local_layer_idx])
        return layer_sizes, attention_windows

    def _runtime_cache_size_components(self) -> tuple[int, int, int]:
        """Context/generation bytes per rank-local token and generation bytes per request.

        The engine's estimate of the target layers (as in ``KVCacheManagerV2._get_max_tokens_from_quota_impl``),
        plus the draft layers and every request's draft scratch in the target's layers. Called before and after the
        draft layers are appended to the layer list alike.
        """
        layer_sizes, attention_windows = self._get_runtime_cache_size_layer_components()
        context, generation, per_request = _estimate_cache_size_components(
            layer_sizes,
            attention_windows,
            self.tokens_per_block,
            scratch=self.enable_swa_scratch_reuse,
            generation_capacity_headroom=self._generation_kv_capacity_headroom,
            layer_specs=self.layer_specs,
            scratch_group_keys=self._get_runtime_cache_size_scratch_group_keys(),
        )
        if not self._draft_layer_sizes:
            return context, generation, per_request
        draft_context, draft_generation, draft_per_request = estimate_draft_cache_size_components(
            self._draft_layer_sizes,
            self.tokens_per_block,
            generation_capacity_headroom=self._generation_kv_capacity_headroom,
            scratch_tokens=self._standalone_draft_reserve,
            window_size=self.draft_window_size,
        )
        return (
            context + draft_context,
            generation + draft_generation,
            per_request + self._standalone_draft_reserve * sum(layer_sizes) + draft_per_request,
        )

    def _get_max_tokens_from_quota_impl(self, quota: int) -> float:
        """``KVCacheManagerV2._get_max_tokens_from_quota_impl`` on :meth:`_runtime_cache_size_components`."""
        context_size_per_token, generation_size_per_token, generation_swa_size_per_request = (
            self._runtime_cache_size_components()
        )
        size_per_batch = self._get_generation_request_capacity() * generation_swa_size_per_request
        if quota < size_per_batch:
            return 0
        context_limit_quota = self.max_num_tokens * context_size_per_token + size_per_batch
        if quota <= context_limit_quota:
            if context_size_per_token <= 0:
                return float("inf")
            return (quota - size_per_batch) / context_size_per_token
        if generation_size_per_token <= 0:
            return float("inf")
        return self.max_num_tokens + (quota - context_limit_quota) / generation_size_per_token

    def _get_quota_from_max_tokens_impl(self, max_tokens: int) -> int:
        """``KVCacheManagerV2._get_quota_from_max_tokens_impl`` on :meth:`_runtime_cache_size_components`."""
        context_size_per_token, generation_size_per_token, generation_swa_size_per_request = (
            self._runtime_cache_size_components()
        )
        context_tokens = min(max_tokens, self.max_num_tokens)
        generation_tokens = max_tokens - context_tokens
        return int(
            context_tokens * context_size_per_token
            + generation_tokens * generation_size_per_token
            + self._get_generation_request_capacity() * generation_swa_size_per_request
        )

    def _get_num_free_blocks_for_layers(self, local_layer_ids: Iterable[int]) -> int:
        """Standalone draft layers follow the target's ledger blocks and do not bound warmup."""
        return super()._get_num_free_blocks_for_layers(
            layer for layer in local_layer_ids if layer not in self._unified_draft_layer_specs
        )

    def _first_draft_snapshot(self, prefix: int) -> int:
        """First endpoint that can publish after an empty, partially filled first page."""
        assert self.draft_window_size is not None
        block = self.tokens_per_block
        window_blocks = (self.draft_window_size + block - 1) // block
        return (prefix // block + 1 + window_blocks) * block

    def _needs_cached_draft(self, req: LlmRequest, kv_cache: _KVCache) -> bool:
        assert self.draft_window_size is not None
        prefix = kv_cache.num_committed_tokens
        if prefix > max(0, req.prompt_len - self.draft_window_size):
            return True
        if prefix % self.tokens_per_block == 0:
            return False
        # A native page advertises coverage from its first token. If an intermediate
        # snapshot could publish the page straddling the hit, its leading KV must
        # also be restored. Once that page is stale, only fresh pages reach the tree.
        first = self._first_draft_snapshot(prefix)
        if req.prompt_len < first or any(
            prefix < point < first for point in req.expect_snapshot_points
        ):
            return True
        if self.kv_cache_config.block_reuse_config.enable_branch_snapshot:
            # Branch planning runs after the admission rematch loop.
            return any(
                prefix < fork // self.tokens_per_block * self.tokens_per_block < first
                for fork in (
                    kv_cache._get_num_reusable_tokens_before_pruning(),
                    self._context_fork_hints.get(req.py_request_id, 0),
                )
            )
        return False

    def request_prefix_snapshot(self, owner: LlmRequest, num_tokens: int) -> bool:
        # The scheduler can ask for another block-aligned checkpoint between chunks.
        if self._optional_draft_group is not None and num_tokens < getattr(
            owner, "py_draft_first_snapshot", 0
        ):
            return False
        return super().request_prefix_snapshot(owner, num_tokens)

    def _mixed_precision_reuse_limit(
        self, req: LlmRequest, kv_cache: _KVCache, back_off: int = 0
    ) -> Optional[int]:
        """Cap the native match before first resume if prefill needs missing draft KV."""
        group = self._optional_draft_group
        if group is None or req.is_disagg_generation_init_state:
            return super()._mixed_precision_reuse_limit(req, kv_cache, back_off)
        prefix = kv_cache.num_committed_tokens
        if self._needs_cached_draft(req, kv_cache) and not kv_cache.reuse_status[group].complete:
            assert self.draft_window_size is not None
            first_read = max(0, req.prompt_len - self.draft_window_size)
            if prefix > first_read:
                # A window ending at E < P cannot supply [E, P). Rematch the
                # recurrent state at or below E before prefill writes that gap.
                tokens = self._context_reuse_tokens(req, prefix)
                with _draft_window_candidates(kv_cache, tokens, prefix - first_read) as match:
                    endpoint = match.reuse_status[group].endpoint
                return max(first_read, min(endpoint, prefix - 1))
            return prefix // self.tokens_per_block * self.tokens_per_block
        return None

    def _resume_context_cache(self, req: LlmRequest, kv_cache: _KVCache) -> bool:
        """Select the GQA draft window on the first admission of a context request."""
        rid = req.py_request_id
        if (
            not self._standalone_draft_layer_ids
            or not req.is_first_context_chunk
            or rid in self.draft_history
        ):
            return super()._resume_context_cache(req, kv_cache)
        prefix = kv_cache.num_committed_tokens
        group = self._optional_draft_group
        if group is None:
            if not super()._resume_context_cache(req, kv_cache):
                return False
            valid_length = prefix
        else:
            use_window = not req.is_disagg_generation_init_state and self._needs_cached_draft(
                req, kv_cache
            )
            req.py_draft_first_snapshot = (
                self._first_draft_snapshot(prefix)
                if not use_window and prefix % self.tokens_per_block
                else 0
            )
            if not self._resume_and_restore(rid, kv_cache, (group,) if use_window else ()):
                return False
            valid_length = prefix if use_window else 0
        if self.draft_window_size is not None:
            valid_length = min(valid_length, self.draft_window_size)
        self.set_draft_history(rid, valid_length, prefix)
        return True

    def _create_kv_cache(
        self,
        request_id: int,
        lora_task_id: Optional[int],
        input_tokens: Optional[Sequence[Any]],
        *,
        is_dummy: bool = False,
        **kwargs,
    ) -> Optional[_KVCache]:
        kv_cache = super()._create_kv_cache(
            request_id, lora_task_id, input_tokens, is_dummy=is_dummy, **kwargs
        )
        if kv_cache is not None and is_dummy and self._standalone_draft_layer_ids:
            # The drafter keeps no history for padding and warmup requests.
            self._draft_dummy_request_ids.add(request_id)
        return kv_cache

    def free_resources(self, request: LlmRequest, pin_on_release: bool = False) -> None:
        super().free_resources(request, pin_on_release)
        if self._optional_draft_group is not None:
            request.py_draft_first_snapshot = 0
        if self._standalone_draft_layer_ids:
            self.draft_history.pop(request.py_request_id, None)
            self._draft_dummy_request_ids.discard(request.py_request_id)

    def _shutdown_caches(self) -> None:
        super()._shutdown_caches()
        if self._standalone_draft_layer_ids:
            self.draft_history.clear()
            self._draft_dummy_request_ids.clear()
            self._pending_draft_history.clear()

    def queue_draft_history_update(self, update: DraftHistoryUpdate) -> None:
        """Queue a forward's draft history; :meth:`update_resources` publishes it once that forward is done."""
        self._pending_draft_history.append(update)

    def update_resources(self, scheduled_batch, attn_metadata=None, kv_cache_dtype_byte_size=None):
        """Publish the queued draft histories whose forwards are done, oldest first, then the engine's update.

        The executor updates a batch's resources after its sampling, so the batch's own forward is done here. The
        engine's rewind keeps every published history and the drafter's next-forward scratch allocated: a forward
        moves the drafter's position by the target tokens it accepted, which the rewind keeps, and every allocation
        covers the scratch (``_kv_alloc_extra_tokens``).
        """
        pending = self._pending_draft_history
        while pending and pending[0].is_ready():
            pending.popleft().publish()
        return super().update_resources(scheduled_batch, attn_metadata, kv_cache_dtype_byte_size)

    # The draft layers, their pages and the drafter's history.

    def _init_standalone_draft_cache(
        self,
        *,
        draft_num_layers: int,
        draft_num_kv_heads: int,
        draft_head_dim: int,
        draft_dtype: DataType,
        draft_kv_factor: int,
        draft_total_num_kv_heads: Optional[int],
        draft_scratch_tokens: int,
        draft_window_size: Optional[int],
        layer_specs: Optional[Sequence[KVCacheLayerSpec]],
        is_draft: bool,
    ) -> None:
        """Validate and record the unified draft layers; a no-op without them."""
        self._draft_layer_sizes = draft_layer_sizes(
            draft_num_layers=draft_num_layers,
            draft_num_kv_heads=draft_num_kv_heads,
            draft_head_dim=draft_head_dim,
            draft_dtype=draft_dtype,
            draft_kv_factor=draft_kv_factor,
        )
        self.draft_history: dict[int, StandaloneDraftHistory] = {}
        self._draft_dummy_request_ids: set[int] = set()
        self._pending_draft_history: deque[DraftHistoryUpdate] = deque()
        self._unified_draft_layer_specs: dict[int, KVCacheLayerSpec] = {}
        if not self._draft_layer_sizes:
            return
        if layer_specs is not None or is_draft:
            raise ValueError(
                "A unified standalone draft cache belongs to the target manager "
                "and does not support explicit layer specs."
            )
        if draft_total_num_kv_heads is not None and draft_total_num_kv_heads < draft_num_kv_heads:
            raise ValueError("Total draft KV heads must cover the rank-local heads")
        if draft_scratch_tokens < 0:
            raise ValueError("Standalone draft scratch capacity must be nonnegative")
        if draft_window_size is None:
            raise ValueError(
                "A unified standalone draft cache needs the drafter's sliding window "
                "(draft_window_size): without one the draft layers would share the "
                "target's full-attention lifecycle."
            )
        if draft_window_size <= 0:
            raise ValueError("Draft history window must be positive")
        self._draft_num_kv_heads = draft_num_kv_heads
        self._draft_head_dim = draft_head_dim
        self._draft_dtype = draft_dtype
        self._draft_kv_factor = draft_kv_factor
        self._draft_total_num_kv_heads = draft_total_num_kv_heads
        self._standalone_draft_reserve = draft_scratch_tokens
        self.draft_window_size = draft_window_size

    def _check_standalone_draft_isolation(self) -> None:
        """Refuse a built manager whose draft layers share a pool group with other layers.

        The native manager merges layers of equal window, sinks and reuse policy into one lifecycle, and lifecycles
        of equal page sizes into one pool group. The draft layers stay apart only by their window and page size;
        sharing would give the target's pages, page scale and transfer group to the drafter.

        Raises:
            RuntimeError: a pool group holds draft and other layers.
        """
        if not self._standalone_draft_layer_ids:
            return
        layers_by_group = self.impl.layer_grouping
        pool_groups = [
            {
                int(layer_id)
                for variant in desc.slot_desc.variants
                for layer_id in layers_by_group[int(variant.layer_group_id)]
            }
            for desc in self.impl.pool_group_descs
        ]
        draft_layers = frozenset(self._unified_draft_layer_specs)
        conflicts = draft_pool_group_conflicts(pool_groups, draft_layers)
        if conflicts:
            raise RuntimeError(
                "Unified standalone draft layers share pool groups with target layers: "
                + "; ".join(
                    f"pool group {index}: draft layers "
                    f"{sorted(pool_groups[index] & draft_layers)}, other layers "
                    f"{sorted(pool_groups[index] - draft_layers)}"
                    for index in conflicts
                )
                + f" (draft window {self.draft_window_size})."
            )

    def get_draft_kv_cache_view(self):
        """This manager when it holds the standalone draft layers.

        Disaggregated serving publishes the draft layers' count and dtype from it
        (``RankInfo.num_draft_layers`` / ``draft_kv_dtype``), so a peer that keeps the
        drafter's context differently, or not at all, is refused at registration.
        Compact non-owner PP stages (``pp_draft_reservations_only``) offset their
        local draft layer transfer IDs intentionally so they never collide with the
        owner stage's live transfer IDs.
        """
        if self._standalone_draft_layer_ids:
            return self
        return super().get_draft_kv_cache_view()

    @property
    def has_standalone_draft_cache(self) -> bool:
        """Whether a standalone drafter's context KV lives in this manager."""
        return bool(self._standalone_draft_layer_ids)

    def _is_standalone_draft_layer(self, local_layer_idx: int) -> bool:
        return local_layer_idx in self._unified_draft_layer_specs

    @property
    def draft_retention_window_size(self) -> Optional[int]:
        """Native window of the draft layers: the history window plus the next write."""
        return self.draft_window_size + 1 if self.draft_window_size is not None else None

    def _draft_layer_bytes_per_token(self, data_role: DataRole) -> int:
        if data_role == Role.ALL:
            kv_factor = self._draft_kv_factor
        elif data_role == Role.KEY or (data_role == Role.VALUE and self._draft_kv_factor == 2):
            kv_factor = 1
        else:
            raise ValueError(f"Invalid standalone draft data role: {data_role}")
        return get_size_in_bytes(
            kv_factor * self._draft_num_kv_heads * self._draft_head_dim, self._draft_dtype
        )

    def _draft_cache_bytes_per_token(self) -> int:
        """Draft bytes this rank stores per rank-local target token; zero without draft layers."""
        if not self._draft_layer_sizes:
            return 0
        return sum(self._draft_layer_sizes)

    def get_disagg_global_layer_ids(self, layer_group_id: int) -> list[int]:
        """Return global layer ids for disaggregated transfer, including non-model unified draft layers."""
        local_layer_ids = list(
            dict.fromkeys(int(buf.layer_id) for buf in self.impl.buffer_grouping[layer_group_id])
        )
        if local_layer_ids and all(
            lid in self._unified_draft_layer_specs for lid in local_layer_ids
        ):
            return [
                self._draft_disagg_global_layer_id(self._unified_draft_layer_specs[lid])
                for lid in local_layer_ids
            ]
        return super().get_disagg_global_layer_ids(layer_group_id)

    def _draft_disagg_global_layer_id(self, spec: KVCacheLayerSpec) -> int:
        """A draft layer's global id in disaggregated transfer."""
        scale = 2 if getattr(self, "_attention_cache_layout_policy", None) is not None else 1
        return scale * int(spec.global_layer_id)

    def pool_role_mismatch_hint(self, global_layer_ids: Collection[int]) -> Optional[str]:
        """What a disaggregated registration adds to its refusal when the peer holds these layers (their transfer
        ids) under other roles than this manager, or None.

        The family's DSpark drafter keeps one row per token and layer (role key); the engine's GQA drafter of the
        ``tep`` and ``dep`` perf targets keeps K / V planes (roles key and value). A context server and a generation
        server of different layouts meet on the draft layers, and are told the setting that makes them agree
        (``ops/spec/dspark_config.ENV_DSPARK_CONTEXT_ROWS``).
        """
        if not is_standalone_dspark(getattr(self, "spec_config", None)):
            return None
        draft_layers = {
            self._draft_disagg_global_layer_id(spec)
            for spec in self._unified_draft_layer_specs.values()
        }
        if draft_layers.isdisjoint(int(layer) for layer in global_layer_ids):
            return None
        return DSPARK_CONTEXT_LAYOUT_HINT

    def _append_standalone_draft_layers(
        self, config: KVCacheManagerConfigPy
    ) -> KVCacheManagerConfigPy:
        """Append the draft layers after every target layer.

        The draft layers get global ids after the last model layer. Under PP=1 they are
        registered as model layers of this manager when no virtual layers (FP4 MLA HP-tail
        rings, mixed-precision twins) precede them, so ``pp_layers`` stays a prefix of the
        native layer list. Under PP>1 they stay off ``pp_layers`` (preserving each stage's
        ``layer_num_per_pp``) while using global ids starting at ``self.num_layers`` so every
        PP stage and any PP=1 peer agree on the draft layers' global transfer ids.
        """
        if not self._draft_layer_sizes:
            return config
        if self.mapping.pp_size > 1:
            first_global_id = int(self.num_layers)
            if self._pp_draft_reservations_only:
                # Reservation layers have no corresponding payload on a decode peer.
                # Give them their own virtual IDs beyond the actual draft layer IDs
                # so neither direction builds a transfer mapper for their reservation rows.
                first_global_id += len(self._draft_layer_sizes)
        else:
            first_global_id = max(self.pp_layers, default=-1) + 1
        first_local_id = len(config.layers)
        num_draft_layers = len(self._draft_layer_sizes)
        register_model_layers = self.mapping.pp_size == 1 and first_local_id == len(self.pp_layers)
        self._draft_registered_as_model_layers = register_model_layers
        # Rank-local geometry, indexed by native layer id like every other layer.
        padding = first_local_id - len(self.num_kv_heads_per_layer)
        assert padding >= 0
        self.num_kv_heads_per_layer = list(self.num_kv_heads_per_layer) + (
            [0] * padding + [self._draft_num_kv_heads] * num_draft_layers
        )
        padding = first_local_id - len(self.head_dim_per_layer)
        assert padding >= 0
        self.head_dim_per_layer = list(self.head_dim_per_layer) + (
            [0] * padding + [self._draft_head_dim] * num_draft_layers
        )
        self._standalone_draft_layer_ids = tuple(
            range(first_global_id, first_global_id + num_draft_layers)
        )
        layers = list(config.layers)
        if (
            self.draft_window_size is not None
            and self._draft_kv_factor == 2
            and self._helix_cp_size == 1
            and self.mixed_precision_reuse == "strict"
        ):
            self._draft_reuse_policy = ReusePolicy.OPTIONAL
        for offset, global_id in enumerate(self._standalone_draft_layer_ids):
            local_id = first_local_id + offset
            self._unified_draft_layer_specs[local_id] = KVCacheLayerSpec(
                global_layer_id=global_id,
                owner=KVCacheLayerOwner.DRAFT,
                dtype=self._draft_dtype,
                num_kv_heads=self._draft_num_kv_heads,
                head_dim=self._draft_head_dim,
                buffer_roles=(Role.KEY, Role.VALUE)[: self._draft_kv_factor],
            )
            layers.append(
                AttentionLayerConfig(
                    layer_id=LayerId(local_id),
                    buffers=[
                        BufferConfig(
                            role=role,
                            size=self._draft_layer_bytes_per_token(role) * self.tokens_per_block,
                        )
                        for role in (Role.KEY, Role.VALUE)[: self._draft_kv_factor]
                    ],
                    sliding_window_size=self.draft_retention_window_size,
                    num_sink_tokens=None,
                    reuse_policy=self._draft_reuse_policy,
                )
            )
            self.layer_offsets[global_id] = local_id
            if register_model_layers:
                self.pp_layers.append(global_id)
                self.total_num_kv_heads_per_layer.append(
                    self._draft_total_num_kv_heads or self._draft_num_kv_heads
                )
        if register_model_layers:
            self.num_local_layers = len(self.pp_layers)
            self.num_layers += num_draft_layers

        reserve = self._standalone_draft_reserve

        def reserve_scratch(batch: BatchDesc) -> BatchDesc:
            # Every allocation also covers the drafter's next-forward scratch. The engine's entries without
            # history (context requests) carry it in _kv_alloc_extra_tokens; the others get it here.
            return replace(
                batch,
                kv_caches=[
                    KVCacheDesc(
                        capacity=desc.capacity + (reserve if desc.history_length else 0),
                        history_length=desc.history_length,
                        beam_width=desc.beam_width,
                        prompt_length=desc.prompt_length,
                    )
                    for desc in batch.kv_caches
                ],
            )

        logger.info(
            f"[KVCacheManagerV2] unified standalone draft cache: {num_draft_layers} layer(s) "
            f"(global {first_global_id}..{first_global_id + num_draft_layers - 1}), "
            f"dtype={self._draft_dtype}, kv_factor={self._draft_kv_factor}, "
            f"kv_heads={self._draft_num_kv_heads}, head_dim={self._draft_head_dim}, "
            f"scratch={reserve}, "
            f"window={self.draft_window_size}"
        )
        return replace(
            config,
            layers=layers,
            constraints=[reserve_scratch(batch) for batch in config.constraints],
            typical_step=(
                reserve_scratch(config.typical_step) if config.typical_step is not None else None
            ),
        )

    def _get_draft_buffer_view(self, local_layer_idx: int, kv_layout: str) -> torch.Tensor:
        """View the shared pool pages of one draft layer."""
        if kv_layout not in ("NHD", "HND"):
            raise ValueError(f"Unsupported kv_layout: {kv_layout}")
        layer_id = LayerId(local_layer_idx)
        kv_factor = self._draft_kv_factor
        addr_key = self.impl.get_mem_pool_base_address(layer_id, Role.KEY, PageIndexMode.SHARED)
        if kv_factor == 2:
            addr_value = self.impl.get_mem_pool_base_address(
                layer_id, Role.VALUE, PageIndexMode.SHARED
            )
            page_size_key = self.impl.get_page_stride(layer_id, Role.KEY)
            page_size_value = self.impl.get_page_stride(layer_id, Role.VALUE)
            if addr_key + page_size_key != addr_value or page_size_key != page_size_value:
                raise ValueError(
                    "Standalone draft K/V buffers must have adjacent equal-sized pages"
                )
        num_kv_heads = self._draft_num_kv_heads
        head_dim = self._draft_head_dim
        dimensions = (
            [self.tokens_per_block, num_kv_heads]
            if kv_layout == "NHD"
            else [num_kv_heads, self.tokens_per_block]
        )
        page_upper = self.impl.get_page_index_upper_bound(layer_id, Role.KEY)
        num_pages = page_upper // kv_factor
        return convert_to_torch_tensor(
            TensorWrapper(
                addr_key, self._draft_dtype, [num_pages, kv_factor, *dimensions, head_dim]
            )
        )

    def get_draft_buffers(self, draft_layer_idx: int, kv_layout: str = "HND") -> torch.Tensor:
        """Paged view of draft layer ``draft_layer_idx`` (0-based among the draft layers).

        The view is ``[pages, kv_factor, kv_heads, tokens_per_block, head_dim]``
        for HND, in the draft storage dtype; index it with
        :meth:`get_draft_block_table`.
        """
        if self._pp_draft_reservations_only:
            raise RuntimeError("Only the last PP context stage stores the drafter's K/V payload")
        if not 0 <= draft_layer_idx < len(self._standalone_draft_layer_ids):
            raise ValueError("No standalone draft cache layer at this index")
        layer_idx = self._standalone_draft_layer_ids[draft_layer_idx]
        return self._get_draft_buffer_view(self.layer_offsets[layer_idx], kv_layout)

    @property
    def draft_max_blocks_per_seq(self) -> int:
        """Maximum physical draft pages per sequence, one per ledger block."""
        return self.max_blocks_per_seq

    def get_draft_num_blocks(self, request_id: int) -> int:
        """Allocated physical draft pages covering the request's global token positions."""
        return self.kv_cache_map[request_id].num_blocks

    def _draft_block_rows(
        self,
        request_ids: List[int],
        histories: Optional[Sequence[StandaloneDraftHistory]],
    ) -> Iterator[np.ndarray]:
        """Validated draft rows backed by the live host page map when its numbering matches."""
        caches = []
        for request_id in request_ids:
            cache = self.kv_cache_map.get(request_id)
            if cache is None or not cache.is_active:
                raise ValueError(f"Standalone draft request {request_id} has no active cache")
            caches.append(cache)
        layer_idx = self._standalone_draft_layer_ids[0]
        local_layer = self.layer_offsets[layer_idx]
        pages_per_slot = 1
        if self._helix_cp_size > 1:
            raw_rows = self.get_batch_cache_indices(request_ids, layer_idx, raw_indices=True)
            converter = self.impl.get_page_index_converter(local_layer, Role.KEY)
            rows = (
                np.asarray(converter(indices, PageIndexMode.SHARED), dtype=np.int32)
                for indices in raw_rows
            )
        else:
            pool_id = self._get_layer_execution_group(local_layer)
            scale = self.get_layer_page_index_scale(layer_idx)
            stride = self._get_cache_view_page_stride(scale, self.get_layer_kv_factor(layer_idx))
            pages_per_slot = scale // stride
            rows = (
                np.frombuffer(cache.get_base_page_indices(pool_id), dtype=np.int32)[
                    : cache.num_blocks
                ]
                for cache in caches
            )

        for row, indices in enumerate(rows):
            request_id = request_ids[row]
            cache = caches[row]
            if (
                len(indices) != self.get_draft_num_blocks(request_id)
                or len(indices) > self.draft_max_blocks_per_seq
            ):
                raise ValueError("Standalone draft cache has an incomplete or oversized page table")
            if pages_per_slot != 1:
                # Scale only physical page IDs. Use wide arithmetic before narrowing the table.
                scaled = indices.astype(np.int64) * pages_per_slot
                scaled[indices == BAD_PAGE_INDEX] = BAD_PAGE_INDEX
                bounds = np.iinfo(np.int32)
                if scaled.max(initial=0) > bounds.max or scaled.min(initial=0) < bounds.min:
                    raise ValueError("Standalone draft page index exceeds the int32 page table")
                indices = scaled.astype(np.int32)
            first_required_block = 0
            if self.draft_window_size is not None:
                history = (
                    histories[row] if histories is not None else self.get_draft_history(request_id)
                )
                # The pool keeps the window behind the committed tokens; a published history can
                # trail them (its readback still pending) and start in an already released page.
                history_start = max(0, cache.history_length - self.draft_window_size)
                if history is not None:
                    history_start = max(history_start, history.position - history.valid_length)
                # One table entry per ledger block (tokens_per_block x the helix CP size).
                first_required_block = history_start // self._ledger_tokens_per_block
            if (indices[first_required_block:] == BAD_PAGE_INDEX).any():
                raise ValueError(
                    "Draft cache contains missing pages in its required history or scratch"
                )
            yield indices

    def get_draft_block_indices(
        self,
        request_ids: List[int],
        histories: Optional[Sequence[StandaloneDraftHistory]] = None,
    ) -> List[List[int]]:
        """Validated rank-local page indices of the allocated draft pages, without padding."""
        return [indices.tolist() for indices in self._draft_block_rows(request_ids, histories)]

    def get_draft_block_table(
        self,
        request_ids: List[int],
        histories: Optional[Sequence[StandaloneDraftHistory]] = None,
    ) -> torch.Tensor:
        """Host ``[len(request_ids), draft_max_blocks_per_seq]`` int32 draft page table.

        Unused tail entries point to page zero. A padding or warmup request (``_draft_dummy_request_ids``) keeps no
        draft history: its slot's context is empty, so the drafter stores its tokens from column 0, and its row lists
        only the pages it holds (a windowed pool has released a long request's leading pages).
        """
        table = torch.zeros(
            (len(request_ids), self.draft_max_blocks_per_seq),
            dtype=torch.int32,
            device="cpu",
            pin_memory=prefer_pinned(),
        )
        rows = table.numpy()
        for row, indices in enumerate(self._draft_block_rows(request_ids, histories)):
            if request_ids[row] in self._draft_dummy_request_ids:
                indices = indices[indices != BAD_PAGE_INDEX]
            rows[row, : len(indices)] = indices
        return table

    def get_draft_history(self, request_id: int) -> Optional[StandaloneDraftHistory]:
        return self.draft_history.get(request_id)

    def set_draft_history(self, request_id: int, valid_length: int, position: int) -> None:
        cache = self.kv_cache_map.get(request_id)
        if cache is None or not cache.is_active:
            raise ValueError(
                f"Standalone draft request {request_id} has no active cache allocation"
            )
        history = StandaloneDraftHistory(valid_length, position)
        if history.position > cache.capacity:
            raise ValueError("Standalone draft history exceeds allocated capacity")
        if self.draft_window_size is not None and history.valid_length > self.draft_window_size:
            raise ValueError("Draft history exceeds its retention window")
        self.draft_history[request_id] = history

    def _prepare_disagg_gen_init_cache(self, req: LlmRequest) -> bool:
        """The engine's allocation, then the draft history of the prompt the context server sends.

        The context server's drafter covers the whole prompt and its pages arrive with the target's, so the history
        ends at the prompt and keeps its last ``draft_window_size`` tokens (all of them without a window).
        """
        if not super()._prepare_disagg_gen_init_cache(req):
            return False
        if self._standalone_draft_layer_ids:
            prompt_len = req.total_input_len_cp if self._has_cp_helix else req.prompt_len
            window = self.draft_window_size
            valid_length = prompt_len if window is None else min(prompt_len, window)
            self.set_draft_history(req.py_request_id, valid_length, prompt_len)
        return True

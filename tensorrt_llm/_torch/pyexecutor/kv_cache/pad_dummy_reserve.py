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
"""The attention-DP pad dummy's KV cache, kept open between uses (``RuntimeHooks.adp_pad_reserve``).

A rank with nothing to run pads its batch with a dummy request (``ATTENTION_DP_DUMMY_REQUEST_ID``), and one rank
without its dummy vetoes the forward pass on every rank (``PyExecutor._can_queue``). Without the reserve the dummy's
cache is created, resumed and resized at every use, and freeing the dummy closes it.

With the reserve, ``KVCacheManagerV2.free_resources`` of a pad dummy puts its cache back to the state a fresh
allocation of the same shape has and keeps it open, unbound from its IndexMapper slot and out of ``kv_cache_map``,
instead of closing it. The next pad dummy of that shape takes it back in ``add_dummy_requests``: no create, no
resume, no new pages. It is bound to a free IndexMapper slot and its host page-index rows exactly as
``_create_kv_cache`` binds a new cache, and it stays excluded from the KV cache stats while parked. Like the CUDA
graph padding dummies it holds its pages for good: one block per parked shape.

A parked cache is never reachable through a request id: it is not in ``kv_cache_map``, has no IndexMapper slot and
no page-index buffer, so nothing writes its page indices into a row another request now owns, and nothing but the
next pad dummy (or ``release``) can reach its pages.

Only single-request ``add_dummy_requests`` calls for ``ATTENTION_DP_DUMMY_REQUEST_ID`` take part, with no encoder
output, no paired draft pool and no locality domains, and only a request the executor marked
``is_attention_dp_dummy`` is parked. A cache that is not back in its fresh state after its iteration (suspended,
seated in a native Batch, history advanced, tokens committed, another beam width or block count) is closed as before.

A parked generation cache keeps the decode mode its scheduling put it in, which a fresh one enters only when it is
scheduled. The two behave alike while the history ends inside the first block (no history to offload), so only
shapes whose fresh history does are kept.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple, Optional, Tuple

from tensorrt_llm.logger import logger

from ..llm_request import ATTENTION_DP_DUMMY_REQUEST_ID

if TYPE_CHECKING:
    from ..llm_request import LlmRequest
    from .kv_cache_manager_v2 import KVCacheManagerV2

#: The attribute on a pad-dummy request that carries its ``(shape, state, kv_cache)`` for ``PadDummyReserve.park``.
PAD_RESERVE_TAG = "py_adp_pad_reserve"

#: ``(is_gen, token_num, materialize_history, max_num_draft_tokens, kv_draft, beam_width)``.
PadDummyShape = Tuple[bool, int, bool, int, int, int]


class PadDummyState(NamedTuple):
    """The cache of a freshly allocated pad dummy: the state a parked cache is put back to."""

    capacity: int
    history_length: int
    num_blocks: int
    beam_width: int
    swa_scratch_reuse: bool

    @classmethod
    def of(cls, kv_cache: Any) -> "PadDummyState":
        return cls(
            int(kv_cache.capacity),
            int(kv_cache.history_length),
            int(kv_cache.num_blocks),
            int(kv_cache.beam_width),
            bool(kv_cache.enable_swa_scratch_reuse),
        )


class PadDummyReserve:
    """The parked pad-dummy caches of one ``KVCacheManagerV2``, by allocation shape."""

    # An executor pads with at most two shapes: the generation dummy, and the context dummy on a context server.
    MAX_SHAPES = 2

    def __init__(self) -> None:
        self.parked: Dict[PadDummyShape, Tuple[Any, PadDummyState]] = {}
        self.stats: Dict[str, int] = defaultdict(int)
        self._logged: set = set()

    @staticmethod
    def shape_of(
        manager: "KVCacheManagerV2",
        request_ids: List[int],
        token_nums: Optional[List[int]],
        *,
        is_gen: bool,
        materialize_history: bool,
        max_num_draft_tokens: int,
        kv_draft: int,
        beam_width: int,
        encoder_output_lens: Optional[List[int]],
        draft_kv_cache_manager: Any,
        locality_domain_ids: Optional[List[Optional[int]]],
    ) -> Optional[PadDummyShape]:
        """The key of a pad-dummy allocation the reserve can serve, else None (it allocates as before)."""
        if (
            len(request_ids) != 1
            or request_ids[0] != ATTENTION_DP_DUMMY_REQUEST_ID
            or encoder_output_lens is not None
            or draft_kv_cache_manager is not None
            or locality_domain_ids is not None
            or manager.num_locality_domains > 1
            or manager.is_estimating_kv_cache
        ):
            return None
        # add_dummy_requests' own token count.
        token_num = token_nums[0] if token_nums is not None else 1 + max_num_draft_tokens
        if manager._has_cp_helix and is_gen:
            token_num = max(token_num, 2)
        if not is_gen:
            # A context dummy's cache does not depend on the draft lengths (only a generation dummy reserves them).
            max_num_draft_tokens = kv_draft = 0
        return (
            bool(is_gen),
            int(token_num),
            bool(materialize_history),
            int(max_num_draft_tokens),
            int(kv_draft),
            int(beam_width),
        )

    def take(self, manager: "KVCacheManagerV2", shape: PadDummyShape) -> Optional[PadDummyState]:
        """Give the parked cache of ``shape`` to a new pad dummy, registered as ``_create_kv_cache`` registers a new
        cache. None when there is none, a pad dummy is live, or the IndexMapper is full (the caller allocates as
        before, which then fails the same way)."""
        request_id = ATTENTION_DP_DUMMY_REQUEST_ID
        if shape not in self.parked or request_id in manager.kv_cache_map:
            return None
        if manager.index_mapper.num_free_slots() == 0:
            self.stats["no_index_slot"] += 1
            return None
        kv_cache, state = self.parked.pop(shape)
        if not kv_cache.is_active:
            # Nothing reaches a parked cache, so this does not happen; close it rather than hand it out.
            self._close(manager, kv_cache)
            self._refuse("inactive_parked")
            return None
        manager.kv_cache_map[request_id] = kv_cache
        manager.impl.mark_stats_excluded(request_id)
        kv_cache.discard_pending_stats()
        manager.index_mapper.add_new_sequence(request_id)
        # Writes the cache's current page indices into its new host rows.
        manager._set_page_index_bufs(request_id, kv_cache)
        self.stats["taken"] += 1
        self._log_once(
            ("taken", shape),
            f"taken: a pad dummy reused its parked KV cache, no create or resume ({self._describe(shape, state)})",
        )
        return state

    def tag(
        self,
        manager: "KVCacheManagerV2",
        request: "LlmRequest",
        shape: PadDummyShape,
        state: Optional[PadDummyState] = None,
    ) -> None:
        """Mark a pad dummy whose cache may be parked when it is freed, with the cache's fresh state.

        The tag names the cache itself, so a stale request object of an earlier pad dummy can never park the cache
        that a later pad dummy holds under the same request id.
        """
        kv_cache = manager.kv_cache_map.get(request.py_request_id)
        if kv_cache is None:
            return
        if state is None:
            state = PadDummyState.of(kv_cache)
            if state.history_length >= manager.tokens_per_block:
                self.stats["long_history"] += 1
                return
        setattr(request, PAD_RESERVE_TAG, (shape, state, kv_cache))

    def park(self, manager: "KVCacheManagerV2", request: "LlmRequest") -> bool:
        """``free_resources`` of a pad dummy: True when its cache was parked (the caller does not close it).

        On True the cache has left ``kv_cache_map``, its page-index buffers and its IndexMapper slot; it stays
        excluded from the stats. On False nothing was changed except, possibly, the cache's capacity shrunk back to
        its fresh capacity, and the caller frees it as before.
        """
        tag = getattr(request, PAD_RESERVE_TAG, None)
        request_id = request.py_request_id
        if tag is None or request_id != ATTENTION_DP_DUMMY_REQUEST_ID:
            return False
        shape, state, tagged_cache = tag
        kv_cache = manager.kv_cache_map.get(request_id)
        if kv_cache is None:
            return False
        if kv_cache is not tagged_cache:
            # The id now maps another pad dummy's cache: this request is not its owner.
            return self._refuse("not_owner")
        if not getattr(request, "is_attention_dp_dummy", False):
            # Not a pad dummy (warmup); once the reserve is live, a pad path that frees its dummy before marking it.
            return self._refuse("unmarked") if self.stats.get("parked") else False
        if shape in self.parked or len(self.parked) >= self.MAX_SHAPES:
            return self._refuse("slot_held")
        if manager.is_estimating_kv_cache:
            return self._refuse("estimating")
        if manager._sharing is not None or request_id in manager._early_freed_index_requests:
            return self._refuse("detached")
        if kv_cache.batch_row is not None:
            # Seated in a native Batch, which owns its page-index rows.
            return self._refuse("seated")
        if not kv_cache.is_active:
            return self._refuse("suspended")
        if (
            int(kv_cache.num_committed_tokens) != 0
            or int(kv_cache.beam_width) != state.beam_width
            or int(kv_cache.history_length) != state.history_length
            or bool(kv_cache.enable_swa_scratch_reuse) != state.swa_scratch_reuse
        ):
            return self._refuse("state")
        if int(kv_cache.capacity) != state.capacity:
            # Undo the scheduler's generation growth. The history is the fresh one, so it fits.
            if state.swa_scratch_reuse or not kv_cache.resize(state.capacity):
                return self._refuse("resize")
            manager._after_shrink(request_id, kv_cache)
        if int(kv_cache.num_blocks) != state.num_blocks:
            return self._refuse("blocks")
        # What _remove_kv_cache does, without the close.
        manager.kv_cache_map.pop(request_id)
        kv_cache.discard_pending_stats()
        manager._mixed_precision_low_prefix_len.pop(request_id, None)
        manager._detach_index_slot(kv_cache)
        manager.index_mapper.remove_sequence(request_id)
        # The tag is spent: a second free of this request finds no cache to park.
        setattr(request, PAD_RESERVE_TAG, None)
        self.parked[shape] = (kv_cache, state)
        self.stats["parked"] += 1
        self._log_once(
            ("parked", shape),
            "parked the attention-DP pad dummy's KV cache for the next pad dummy "
            f"({self._describe(shape, state)})",
        )
        return True

    def release(self, manager: "KVCacheManagerV2") -> None:
        """Close every parked cache, still excluded from the stats (a stock close of the id may have cleared it)."""
        if not self.parked:
            return
        manager.impl.mark_stats_excluded(ATTENTION_DP_DUMMY_REQUEST_ID)
        parked = list(self.parked.values())
        self.parked.clear()
        for kv_cache, _ in parked:
            kv_cache.close()
        self.stats["released"] += len(parked)
        if ATTENTION_DP_DUMMY_REQUEST_ID not in manager.kv_cache_map:
            manager.impl.clear_stats_excluded(ATTENTION_DP_DUMMY_REQUEST_ID)

    def summary(self) -> str:
        counts = " ".join(f"pad_reserve_{k}={v}" for k, v in sorted(self.stats.items()))
        return f"{counts} pad_reserve_parked_now={len(self.parked)}".strip()

    def _close(self, manager: "KVCacheManagerV2", kv_cache: Any) -> None:
        manager.impl.mark_stats_excluded(ATTENTION_DP_DUMMY_REQUEST_ID)
        kv_cache.close()
        if ATTENTION_DP_DUMMY_REQUEST_ID not in manager.kv_cache_map:
            manager.impl.clear_stats_excluded(ATTENTION_DP_DUMMY_REQUEST_ID)

    def _refuse(self, reason: str) -> bool:
        key = f"closed_{reason}"
        self.stats[key] += 1
        n = self.stats[key]
        if n & (n - 1) == 0:
            logger.info(
                f"[adp pad reserve] closed a pad dummy's KV cache as before ({reason}; {n} so far)"
            )
        return False

    def _log_once(self, key: Any, message: str) -> None:
        if key not in self._logged:
            self._logged.add(key)
            logger.info(f"[adp pad reserve] {message}")

    @staticmethod
    def _describe(shape: PadDummyShape, state: PadDummyState) -> str:
        is_gen, token_num, materialize_history, draft, kv_draft, beam = shape
        return (
            f"gen={int(is_gen)} tokens={token_num} materialize={int(materialize_history)} draft={draft} "
            f"kv_draft={kv_draft} beam={beam}; capacity={state.capacity} history={state.history_length} "
            f"blocks={state.num_blocks}"
        )

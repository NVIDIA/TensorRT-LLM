# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cold-page compression lifecycle and window eviction-target marking on cache levels."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from tensorrt_llm._torch.pyexecutor.kv_cache.levels.plan import (
    HOST_HI,
    LOW_PAGE_PER_HIGH_PAGE,
    holds_layer_group,
)
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheCompressionManager
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

MIN_HIGH_SHARE, MAX_HIGH_SHARE = 1.0 / 64, 0.9
WINDOW_FIELDS = ("mixed_precision_first_n", "mixed_precision_last_n")


def codec_options(config: object) -> object:
    """Strip first-N/last-N window fields before constructing the underlying cold-page codec."""
    if getattr(config, "mixed_precision_high_window", None) is None:
        return config
    return config.model_copy(update={name: 0 for name in WINDOW_FIELDS})


class ColdPage(KVCacheCompressionManager):
    """Cold-page offloading driver on multi-level ``KVCacheManagerV2``."""

    provides_cold_page_codec = True

    def __init__(
        self, config, codec_provider, *, pretrained_config=None, typical_request_tokens=None
    ) -> None:
        super().__init__(config, pretrained_config=pretrained_config)
        self.codec_provider = codec_provider
        window = getattr(config, "mixed_precision_high_window", None)
        self.has_window = window is not None
        self.first_n, self.last_n = (int(window[0]), int(window[1])) if window else (0, 0)
        self.cold_page_v2 = bool(getattr(config, "cold_page_v2", False))
        self.typical_request_tokens = typical_request_tokens
        self.levels = None
        self.first_blocks = 0
        self.keep_last = self.last_n
        self._marked_groups: List[int] = []
        self._tail: Dict[int, Tuple[range, range]] = {}
        self._synced: Dict[int, Tuple[range, range, range, int]] = {}
        self.marks_set = self.marks_cleared = 0

    def _typical_request(self, manager: "KVCacheManagerV2") -> Tuple[int, str]:
        typical, source = self.typical_request_tokens, "kv_cache_config.avg_seq_len"
        if typical is None:
            typical, source = max(1, int(manager.max_seq_len) // 2), "max_seq_len / 2"
        longest = int(getattr(manager, "max_seq_len", 0) or 0)
        quota = getattr(manager, "_cache_levels_gpu_quota", None)
        tokens_for = getattr(manager, "_max_tokens_for_gpu_quota", None)
        if quota and tokens_for is not None:
            util = float(
                getattr(manager._cache_levels_kv_cache_config, "max_util_for_resume", 1.0) or 1.0
            )
            held = float(tokens_for(int(quota), util))
            if held == held and held != float("inf"):
                admitted = (
                    min(longest, max(1, int(held + 0.5))) if longest else max(1, int(held + 0.5))
                )
                bound = (
                    admitted if self.typical_request_tokens is not None else max(1, admitted // 2)
                )
                if typical > bound:
                    typical, source = bound, f"gpu level-0 capacity ({admitted} tokens)"
        return int(typical), source

    @staticmethod
    def _high_share(kept_tokens: int, typical: int) -> float:
        kept = min(1.0, kept_tokens / max(1, typical))
        return min(
            MAX_HIGH_SHARE,
            max(MIN_HIGH_SHARE, kept / (kept + (1.0 - kept) * LOW_PAGE_PER_HIGH_PAGE)),
        )

    def level_shares(self, manager: "KVCacheManagerV2") -> Optional[Dict[str, float]]:
        recurrent = bool(getattr(manager, "_has_recurrent_state", False))
        if (self.cold_page_v2 and not recurrent) or (not self.cold_page_v2 and not self.has_window):
            return None
        per_block = int(manager.tokens_per_block)
        typical, source = self._typical_request(manager)
        if self.cold_page_v2:
            host = 1.0 - self._high_share(per_block, typical)
        else:
            rewind = int(getattr(manager, "max_draft_len", 0) or 0) + int(
                getattr(manager, "num_extra_kv_tokens", 0) or 0
            )
            kept_blocks = (
                -(-self.first_n // per_block) + -(-(self.last_n + rewind + 1) // per_block) + 1
            )
            host = 1.0 - self._high_share(kept_blocks * per_block, typical)
            if self.typical_request_tokens is None:
                logger.warning(
                    f"kv_cache_config.avg_seq_len unset; sizing cold-page native host tier for {typical} tokens"
                )
        logger.info(
            f"Cold page levels: native host share {1 - host:.4f} (typical={typical} tokens, {source})"
        )
        return {"host": host, "disk": host}

    def bind_kv_cache_managers(self, kv_cache_manager, draft_kv_cache_manager=None) -> None:
        super().bind_kv_cache_managers(kv_cache_manager, draft_kv_cache_manager)
        levels = getattr(kv_cache_manager, "_cache_levels_runtime", None)
        if levels is None:
            return
        self.levels = levels
        if not self.has_window:
            return
        from tensorrt_llm.runtime.kv_cache_manager_v2 import plan_layer_groups

        self.first_blocks = -(-self.first_n // levels.tokens_per_block)
        self.keep_last = self.last_n + levels.rewind_tail_tokens
        kept = levels.level_names.index(HOST_HI) if HOST_HI in levels.level_names else None
        native = kv_cache_manager.impl
        self._marked_groups = [
            g
            for g, info in enumerate(plan_layer_groups(native.init_config))
            if kept is not None and info.full_history and holds_layer_group(native, kept, g)
        ]
        if not self._marked_groups:
            logger.warning(
                "mixed_precision_first_n / last_n has no eligible full-history attention group in native host tier."
            )

    def shutdown(self) -> None:
        self.levels = None
        self.kv_cache_manager = self.draft_kv_cache_manager = None

    def _marks(self) -> bool:
        return self.has_window and self.levels is not None and bool(self._marked_groups)

    def _sync_batch(self, scheduled_batch) -> None:
        if not self._marks():
            return
        for req in scheduled_batch.all_requests():
            if not getattr(req, "is_dummy_request", False) and self.levels.is_running(req):
                self._sync(req)

    def prepare_resources(self, scheduled_batch) -> None:
        self._sync_batch(scheduled_batch)

    def update_resources(
        self, scheduled_batch, attn_metadata=None, kv_cache_dtype_byte_size=None
    ) -> None:
        self._sync_batch(scheduled_batch)

    def free_resources(self, request) -> None:
        ended = request.is_disagg_context_complete_state or (
            request.is_generation_complete_state
            and (request.is_finished_without_error or request.is_finished_due_to_cancellation)
        )
        if (
            ended
            and self._marks()
            and not getattr(request, "is_dummy_request", False)
            and self.levels.is_running(request)
        ):
            self._sync(request)

    def on_request_resumed(self, request_id: int) -> None:
        self._synced.pop(int(request_id), None)
        if self._marks() and self.levels.is_running(request_id):
            self._sync(request_id)

    def on_request_suspended(self, request: object) -> None:
        req_id = request if isinstance(request, int) else int(request.py_request_id)
        if self._marks() and req_id in self.levels.manager.kv_cache_map:
            self._sync(
                request, computed_tokens=int(getattr(request, "context_current_position", 0) or 0)
            )

    def forget_request(self, request_id: int) -> None:
        self._tail.pop(int(request_id), None)
        self._synced.pop(int(request_id), None)

    def _sync(self, request: object, computed_tokens: int = 0) -> None:
        levels = self.levels
        request_id = request if isinstance(request, int) else int(request.py_request_id)
        kv_cache = levels.manager.kv_cache_map[request_id]
        per_block = levels.tokens_per_block
        num_blocks = int(kv_cache.num_blocks)
        committed = int(kv_cache.num_committed_tokens)
        history = max(int(kv_cache.history_length), committed, int(computed_tokens))
        head_stop = min(self.first_blocks, num_blocks)
        tail_start = min(num_blocks, max(head_stop, max(0, history - self.keep_last) // per_block))
        head, tail = range(0, head_stop), range(tail_start, num_blocks)
        if committed > 0 and committed + per_block <= history:
            c_start = max(head_stop, max(0, committed - self.keep_last) // per_block)
            commit = range(c_start, max(c_start, min(tail_start, -(-committed // per_block))))
        else:
            commit = range(tail_start, tail_start)
        ver = int(kv_cache.page_storage_version)
        sig = (head, commit, tail, ver)
        if ver >= 0 and self._synced.get(request_id) == sig:
            return
        first = commit.start if len(commit) else tail.start
        seen = self._tail.get(request_id)
        if seen is None:
            stale = [b for b in range(head_stop, tail_start) if b not in commit]
        else:
            before = seen[0].start if len(seen[0]) else seen[1].start
            stale = list(range(max(head_stop, min(before, first)), first)) + [
                b
                for b in range(max(first, min(seen[1].start, tail_start)), tail_start)
                if b not in commit
            ]
        if stale:
            self.marks_cleared += levels.set_pressure_target(
                request_id, stale, None, self._marked_groups
            )
        kept = [*head, *commit, *tail]
        if kept:
            self.marks_set += levels.set_pressure_target(
                request_id, kept, HOST_HI, self._marked_groups
            )
        self._tail[request_id] = (commit, tail)
        if ver >= 0:
            self._synced[request_id] = sig
        if stale:
            cleared = set(stale)
            for other, (o_commit, o_tail) in self._tail.items():
                if other == request_id:
                    continue
                needed = [
                    b
                    for w in (o_commit, o_tail)
                    for b in range(max(w.start, stale[0]), min(w.stop, stale[-1] + 1))
                    if b in cleared
                ]
                if needed:
                    levels.set_pressure_target(other, needed, HOST_HI, self._marked_groups)

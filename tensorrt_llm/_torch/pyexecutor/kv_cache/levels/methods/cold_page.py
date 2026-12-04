# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Main's cold-page compression on the cache levels, with its first N / last N window and ``cold_page_v2``.

What leaves gpu.hi under memory pressure is quantized into host.lo (disk.lo) by main's codec and decoded on its way
back. With the window (``mixed_precision_first_n`` / ``_last_n``) the pages of the kept blocks carry host.hi as their
own pressure target and leave the GPU as they are (main's rule ``AttnLifeCycle::getStaleRange``): no extra
high-precision layers. With ``cold_page_v2`` memory pressure quantizes a full committed page into gpu.lo once (the
family's own format, read in place); a block a request can still write is never quantized: on a manager with
recurrent state the reuse tree's page of a prompt's partly filled last block, and the layer groups never read in
gpu.lo, leave the GPU unquantized into host.hi.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

from tensorrt_llm._torch.pyexecutor.kv_cache.levels.plan import (
    DISK_LO,
    GPU_HI,
    GPU_LO,
    HOST_HI,
    HOST_LO,
    LOW_PAGE_PER_HIGH_PAGE,
)
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheCompressionManager
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

#: The layer groups whose pages take a mark (main: sliding-window layers are ordinary cold pages).
MARKED_KIND = "full history"
#: The least and the most of a hardware's bytes the method gives host.hi by default.
MIN_HIGH_SHARE, MAX_HIGH_SHARE = 1.0 / 64, 0.9
WINDOW_FIELDS = ("mixed_precision_first_n", "mixed_precision_last_n")


def codec_options(config: object) -> object:
    """The configuration main's codec is built from: without the window, which the levels run."""
    if getattr(config, "mixed_precision_high_window", None) is None:
        return config
    return config.model_copy(update={name: 0 for name in WINDOW_FIELDS})


class ColdPage(KVCacheCompressionManager):
    """Cold page offloading on the levels; ``codec_provider`` writes the low-precision pages (main's NVFP4 or
    TurboQuant object, or the family's codec for ``cold_page_v2``). The marks are written between two steps and move
    nothing: before the forward, after the commits, at resume, at suspend, and at a request's last step. A mark is one
    per page: when a look clears marks, the kept blocks of the other tracked requests are marked again."""

    provides_cold_page_codec = True
    uses_iteration_lifecycle = True

    def __init__(
        self, config, codec_provider, *, pretrained_config=None, typical_request_tokens=None
    ) -> None:
        super().__init__(config, pretrained_config=pretrained_config)
        self.codec_provider = codec_provider
        window = getattr(config, "mixed_precision_high_window", None)
        self.has_window = window is not None
        self.first_n, self.last_n = (
            (int(window[0]), int(window[1])) if window is not None else (0, 0)
        )
        self.cold_page_v2 = bool(getattr(config, "cold_page_v2", False))
        #: Tokens of a typical request (``kv_cache_config.avg_seq_len``); None: half the longest admitted one.
        self.typical_request_tokens = typical_request_tokens
        #: cold_page_v2: the share of the host the layer groups that skip gpu.lo take in host.hi.
        self.unread_share: Optional[float] = None
        self.levels = None  # the manager's CacheLevelsRuntime, once bound
        self.first_blocks = 0
        self.keep_last = self.last_n
        self._marked_groups: List[int] = []
        self._tail_groups: List[int] = []
        self._tail: Dict[
            int, Tuple[range, range]
        ] = {}  # request id -> (window at the last commit point, tail)
        self._tail_marked: Dict[int, int] = {}
        self.marks_set = self.marks_cleared = self.marks_restored = self.tail_marks = 0

    @property
    def mixed_precision_high_window(self) -> Optional[Tuple[int, int]]:
        # The levels keep the window: the manager builds no high-precision window layers for it.
        return None

    @property
    def level_transition_cells(self) -> Dict[Tuple[str, str], str]:
        if self.cold_page_v2:
            return {(GPU_HI, GPU_LO): "pressure", (GPU_HI, HOST_HI): "page_pressure"}
        cells = {
            (GPU_HI, HOST_LO): "pressure",
            (HOST_LO, GPU_HI): "return",
            (DISK_LO, GPU_HI): "return",
        }
        if self.has_window:
            cells[(GPU_HI, HOST_HI)] = "page_pressure"
        return cells

    # ---- the default shares of the host and the disk ----

    def _typical_request(self, manager: "KVCacheManagerV2") -> Tuple[int, str]:
        """A typical request's tokens: ``kv_cache_config.avg_seq_len``, else half of ``max_seq_len``; at most what
        gpu.hi holds of one request (half of it when derived)."""
        typical, source = self.typical_request_tokens, "kv_cache_config.avg_seq_len"
        if typical is None:
            typical, source = max(1, int(manager.max_seq_len) // 2), "max_seq_len / 2"
        longest = int(getattr(manager, "max_seq_len", 0) or 0)
        quota = getattr(manager, "_cache_levels_gpu_quota", None)
        tokens_for = getattr(manager, "_max_tokens_for_gpu_quota", None)
        if quota and tokens_for is not None:
            utilisation = float(
                getattr(manager._cache_levels_kv_cache_config, "max_util_for_resume", 1.0) or 1.0
            )
            held = float(tokens_for(int(quota), utilisation))
            if held == held and held != float("inf"):
                held = max(1, int(held + 0.5))
                admitted = min(longest, held) if longest else held
                bound = (
                    admitted if self.typical_request_tokens is not None else max(1, admitted // 2)
                )
                if typical > bound:
                    typical, source = bound, f"what gpu.hi holds of one request ({admitted} tokens)"
        return int(typical), source

    @staticmethod
    def _high_share(kept_tokens: int, typical: int) -> float:
        kept = min(1.0, kept_tokens / max(1, typical))
        return min(
            MAX_HIGH_SHARE,
            max(MIN_HIGH_SHARE, kept / (kept + (1.0 - kept) * LOW_PAGE_PER_HIGH_PAGE)),
        )

    def level_shares(self, manager: "KVCacheManagerV2") -> Optional[Dict[str, float]]:
        """host.lo ``1 -`` the high part of a typical request (the window's kept blocks; with cold_page_v2 on a manager
        with recurrent state its partly filled last block, and the share of the layer groups that skip gpu.lo)."""
        recurrent = bool(getattr(manager, "_has_recurrent_state", False))
        if self.cold_page_v2 and not (recurrent or self.unread_share):
            return None
        if not self.cold_page_v2 and not self.has_window:
            return None
        per_block = int(manager.tokens_per_block)
        typical, source = self._typical_request(manager)
        if self.cold_page_v2:
            tail = self._high_share(per_block, typical) if recurrent else 0.0
            host = (1.0 - tail) * (1.0 - (self.unread_share or 0.0))
        else:
            rewind = int(getattr(manager, "max_draft_len", 0) or 0) + int(
                getattr(manager, "num_extra_kv_tokens", 0) or 0
            )
            head = -(-self.first_n // per_block)
            tail = -(-(self.last_n + rewind + 1) // per_block) + 1
            host = 1.0 - self._high_share((head + tail) * per_block, typical)
            if self.typical_request_tokens is None:
                logger.warning(
                    f"kv_cache_config.avg_seq_len is not set; host.hi of the cold-page window is sized for {typical} "
                    "tokens per request. Set avg_seq_len, or pin "
                    "kv_cache_config.cache_levels.host_low_precision_fraction."
                )
        logger.info(
            f"Cold page levels: host.hi takes {1 - host:.4f} of the host cache (a typical request of {typical} tokens, "
            f"{source}, in blocks of {per_block})"
        )
        return {"host": host, "disk": host}

    def take_unread_layer_groups(self, share: float) -> bool:
        """cold_page_v2: host.hi takes ``share`` of the host for the layer groups that skip gpu.lo; True on a change."""
        if not self.cold_page_v2 or not share > 0 or self.unread_share == share:
            return False
        self.unread_share = float(share)
        return True

    # ---- binding and main's lifecycle ----

    def bind_kv_cache_managers(self, kv_cache_manager, draft_kv_cache_manager=None) -> None:
        super().bind_kv_cache_managers(kv_cache_manager, draft_kv_cache_manager)
        levels = getattr(kv_cache_manager, "_cache_levels_runtime", None)
        if levels is None:
            return
        self.levels = levels
        names = levels.level_names
        groups = levels.layer_groups()
        if self.cold_page_v2:
            if (
                HOST_HI in names
                and GPU_LO in names
                and levels.matrix.transition(GPU_HI, HOST_HI)[0] == "page_pressure"
            ):
                kept, low = names.index(HOST_HI), names.index(GPU_LO)
                self._tail_groups = [
                    g["layer_group"]
                    for g in groups
                    if g["kind"] == MARKED_KIND and g["holds"][kept] and g["holds"][low]
                ]
        if not self.has_window:
            return
        self.first_blocks = -(-self.first_n // levels.tokens_per_block)
        self.keep_last = self.last_n + levels.rewind_tail_tokens
        kept = names.index(HOST_HI) if HOST_HI in names else None
        self._marked_groups = [
            g["layer_group"]
            for g in groups
            if kept is not None and g["kind"] == MARKED_KIND and g["holds"][kept]
        ]
        if not self._marked_groups:
            logger.warning(
                "kv_cache_compression_config.mixed_precision_first_n / last_n has no effect on this KV cache manager: "
                "none of its layer groups is attention with full history in host.hi."
            )

    def shutdown(self) -> None:
        self.levels = None
        self.kv_cache_manager = self.draft_kv_cache_manager = None

    def _running(self, requests: Sequence[object]) -> List[object]:
        return [
            r
            for r in requests
            if not getattr(r, "is_dummy_request", False) and self.levels.is_running(r)
        ]

    def prepare_resources(self, scheduled_batch) -> None:
        if self.levels is not None and self._marks():
            for request in self._running(scheduled_batch.all_requests()):
                self._sync(request)

    def update_resources(
        self, scheduled_batch, attn_metadata=None, kv_cache_dtype_byte_size=None
    ) -> None:
        if self.levels is None:
            return
        for request in self._running(scheduled_batch.all_requests()):
            if self._marks():
                self._sync(request)
            if self._tail_groups:
                self._mark_tail(request)

    def free_resources(self, request) -> None:
        """A request that ended keeps its marks on its pages: a later request that reuses the prompt finds them."""
        ended = request.is_disagg_context_complete_state or (
            request.is_generation_complete_state
            and (request.is_finished_without_error or request.is_finished_due_to_cancellation)
        )
        if self.levels is not None and ended and self._running([request]):
            if self._marks():
                self._sync(request)
            if self._tail_groups:
                self._mark_tail(request)

    # ---- the manager's notes ----

    def on_request_resumed(self, request_id: int) -> None:
        if self._marks() and self.levels.is_running(request_id):
            self._sync(request_id)

    def on_request_suspended(self, request: object) -> None:
        # The executor has advanced ``context_current_position`` past the chunk whose forward it launched.
        if self._marks() and self.levels.kv_cache(request) is not None:
            self._sync(
                request, computed_tokens=int(getattr(request, "context_current_position", 0) or 0)
            )

    def forget_request(self, request_id: int) -> None:
        self._tail.pop(int(request_id), None)
        self._tail_marked.pop(int(request_id), None)

    def stats(self) -> Dict[str, Any]:
        return {
            "cold_page_window": [self.first_n, self.last_n],
            "cold_page_window_marks_set": self.marks_set,
            "cold_page_window_marks_cleared": self.marks_cleared,
            "cold_page_v2_tail_marks": self.tail_marks,
        }

    # ---- the rule ----

    def _marks(self) -> bool:
        return self.has_window and self.levels is not None and bool(self._marked_groups)

    def _mark_tail(self, request: object) -> None:
        """cold_page_v2: host.hi as the pressure target of the reuse tree's page of the block the committed tokens end
        inside (pressure must not quantize it), none on the pages of its full blocks. Only when the commits changed."""
        request_id = int(request.py_request_id)
        committed = int(self.levels.kv_cache(request).num_committed_tokens)
        marked = self._tail_marked.get(request_id)
        if marked == committed:
            return
        self._tail_marked[request_id] = committed
        per_block = self.levels.tokens_per_block
        if committed % per_block == 0 and (marked is None or marked % per_block == 0):
            return
        self.tail_marks += self.levels.set_tail_pressure_target(request, HOST_HI, self._tail_groups)

    def _kept_blocks(self, history_tokens: int, num_blocks: int) -> Tuple[range, range]:
        """Main's rule: the kept head and tail of a request with ``history_tokens`` tokens of history."""
        head = min(self.first_blocks, num_blocks)
        tail_start = max(0, int(history_tokens) - self.keep_last) // self.levels.tokens_per_block
        tail_start = min(num_blocks, max(head, tail_start))
        return range(0, head), range(tail_start, num_blocks)

    def _commit_window(
        self, history_tokens: int, committed: int, head: range, tail: range
    ) -> range:
        """The kept window that ends where the request's blocks were last committed (a later request resumes there)."""
        per_block = self.levels.tokens_per_block
        if committed <= 0 or committed + per_block > int(history_tokens):
            return range(tail.start, tail.start)
        start = max(head.stop, max(0, committed - self.keep_last) // per_block)
        return range(start, max(start, min(tail.start, -(-committed // per_block))))

    def _sync(self, request: object, computed_tokens: int = 0) -> None:
        """Make the marks of one request those of its kept blocks now."""
        levels = self.levels
        request_id = request if isinstance(request, int) else int(request.py_request_id)
        kv_cache = levels.kv_cache(request_id)
        num_blocks = int(kv_cache.num_blocks)
        history = max(levels.history_tokens(request_id), int(computed_tokens))
        head, tail = self._kept_blocks(history, num_blocks)
        commit = self._commit_window(history, int(kv_cache.num_committed_tokens), head, tail)
        first = commit.start if len(commit) else tail.start
        seen = self._tail.get(request_id)
        if seen is None:
            stale = [block for block in range(head.stop, tail.start) if block not in commit]
        else:
            before = seen[0].start if len(seen[0]) else seen[1].start
            stale = list(range(max(head.stop, min(before, first)), first))
            stale += [
                b
                for b in range(max(first, min(seen[1].start, tail.start)), tail.start)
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
        if stale:
            cleared = set(stale)
            for other, (other_commit, other_tail) in self._tail.items():
                if other == request_id:
                    continue
                needed = [
                    block
                    for window in (other_commit, other_tail)
                    for block in range(max(window.start, stale[0]), min(window.stop, stale[-1] + 1))
                    if block in cleared
                ]
                if needed:
                    self.marks_restored += levels.set_pressure_target(
                        other, needed, HOST_HI, self._marked_groups
                    )

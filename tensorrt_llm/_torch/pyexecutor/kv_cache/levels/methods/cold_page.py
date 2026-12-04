# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Main's cold-page compression on the cache levels, with its first N / last N window.

What leaves gpu.hi under memory pressure is quantized into host.lo (disk.lo) and decoded on its way back. With the
window (``mixed_precision_first_n`` / ``_last_n``) the pages of the kept blocks carry host.hi as their own pressure
target and leave the GPU as they are; which blocks are kept is main's rule (``AttnLifeCycle::getStaleRange``).

With ``cold_page_v2`` (cold page without re-quantization: gpu.hi, gpu.lo, host.lo) memory pressure quantizes a full
committed page into gpu.lo once; a block a request can still write is never quantized. On a manager with recurrent
state the reuse tree's page of a prompt's partly filled last block, where the prompt's recurrent-state snapshot is
taken, carries host.hi as its own pressure target and leaves the GPU as it is, into a small high-precision host
level built for it; without it memory pressure drops that page, and no prefix of the prompt can be reused. The
layer groups attention never reads in gpu.lo (sliding windows, recurrent state) leave the GPU as they are too, into
host.hi, which then also takes the host bytes the manager gives them; nothing of them is ever quantized.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.level_method import KvLevelPolicy
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.transfer import (
    GPU_HI,
    GPU_LO,
    RequestRef,
    request_id_of,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

HOST_HI = "host.hi"
HOST_LO = "host.lo"
DISK_LO = "disk.lo"
#: The cell kind "memory pressure, for a page that carries the destination as its own pressure target".
PAGE_PRESSURE = "page_pressure"
#: The layer groups whose pages take the mark (main: sliding-window layers are ordinary cold pages).
MARKED_KIND = "full history"
ALGORITHM = "quantization_for_cold_page"
#: Bytes of a low-precision page per byte of the high-precision page of the same block, for the default shares.
LOW_PAGE_PER_HIGH_PAGE = 0.5
#: The least and the most of a hardware's bytes the method gives its high-precision level by default.
MIN_HIGH_SHARE, MAX_HIGH_SHARE = 1.0 / 64, 0.9
WINDOW_FIELDS = ("mixed_precision_first_n", "mixed_precision_last_n")
COLD_PAGE_V2_FIELD = "cold_page_v2"


# ---- which part of main's configuration is the method's ----


def window_of(config: Optional[object]) -> Optional[Tuple[int, int]]:
    """``(first_n, last_n)`` of main's cold-page configuration; None without the window."""
    if config is None or getattr(config, "algorithm", None) != ALGORITHM:
        return None
    window = getattr(config, "mixed_precision_high_window", None)
    return None if window is None else (int(window[0]), int(window[1]))


def takes_window(config: Optional[object], effective: Optional[object]) -> bool:
    """Whether the levels run the window: it is asked for and the cold-page layout of the levels runs."""
    return window_of(config) is not None and getattr(effective, "mode", None) == "cold_page"


def codec_options(config: Optional[object], effective: Optional[object]) -> Optional[object]:
    """The configuration the codec is built from: without the window fields when the levels run the window."""
    if not takes_window(config, effective):
        return config
    return config.model_copy(update={name: 0 for name in WINDOW_FIELDS})


def codec_options_at_default(config: Optional[object]) -> bool:
    """Whether every option of main's cold-page codec in ``config`` has its default (the window aside): its format
    included, so a TurboQuant configuration (``quant='turboquant'``) asks for main's TurboQuant codec."""
    if (
        config is None
        or getattr(config, "algorithm", None) != ALGORITHM
        or not hasattr(config, "model_dump")
    ):
        return False
    exclude = {"algorithm", COLD_PAGE_V2_FIELD, *WINDOW_FIELDS}
    return config.model_dump(exclude=exclude) == type(config)().model_dump(exclude=exclude)


def window_only(config: Optional[object]) -> bool:
    """Main's cold-page configuration that sets nothing but the window (it runs on another family's codec)."""
    return window_of(config) is not None and codec_options_at_default(config)


def names_the_plain_cold_page(config: Optional[object], effective: Optional[object]) -> bool:
    """Main's cold-page configuration with nothing set, on its cold-page layout: the plain cold page."""
    return (
        window_of(config) is None
        and codec_options_at_default(config)
        and getattr(effective, "mode", None)
        == ("no_requant_cold_page" if getattr(config, COLD_PAGE_V2_FIELD, False) else "cold_page")
    )


def create_cold_page_method(
    config: Optional[object],
    effective: Optional[object],
    codec_provider: Optional[object],
    *,
    model_engine: Optional[object] = None,
    kv_cache_config: Optional[object] = None,
    always: bool = False,
) -> Optional["ColdPage"]:
    """The method object for a configuration whose window the levels run (``always``: main's cold-page
    compression configured alone, with or without the window); None otherwise. It carries ``codec_provider``."""
    if not takes_window(config, effective) and not (
        always and getattr(config, "algorithm", None) == ALGORITHM
    ):
        return None
    model_config = getattr(getattr(model_engine, "model", None), "model_config", None)
    method = ColdPage(
        config,
        pretrained_config=getattr(model_config, "pretrained_config", None),
        model_engine=model_engine,
    )
    method.codec_provider = codec_provider
    method.typical_request_tokens = getattr(kv_cache_config, "avg_seq_len", None)
    return method


# ---- the method ----


class ColdPage(KvLevelPolicy):
    """Cold page offloading; with the window, the kept blocks leave the GPU as they are.

    The marks are written between two steps and move nothing: before the forward (``on_generation_step_begin``:
    a new block is its request's newest), after the commits (``on_step_end``, also as the last step of a request
    that ends), at resume and at suspend. A mark is one per page: when a look clears marks, the kept blocks of the
    other tracked requests are marked again.
    """

    #: The level the marked pages go to.
    kept_level = HOST_HI

    def __init__(self, config, *, pretrained_config=None, model_engine=None) -> None:
        super().__init__(config, pretrained_config=pretrained_config, model_engine=model_engine)
        window = window_of(config)
        self.has_window = window is not None
        self.first_n, self.last_n = window if window is not None else (0, 0)
        # cold_page_v2 (no re-quantization): gpu.lo, whose cells the layout generates.
        self.cold_page_v2 = bool(getattr(config, COLD_PAGE_V2_FIELD, False))
        if self.cold_page_v2:
            self.requires_levels = (GPU_LO,)
        else:
            self.requires_levels = (HOST_HI, HOST_LO) if self.has_window else (HOST_LO,)
        #: Tokens of a typical request (``kv_cache_config.avg_seq_len``); None = half the longest admitted one.
        self.typical_request_tokens: Optional[int] = None
        self._default_lo: Dict[str, float] = {}
        self.planned_lo_fraction: Dict[str, float] = {}
        #: cold_page_v2: the share of the host the layer groups that skip gpu.lo take in host.hi; None until known.
        self.unread_share: Optional[float] = None
        self.first_blocks = 0  # blocks [0, first_blocks) hold the kept head
        self.keep_last = self.last_n  # last N plus the tail speculative decoding may take back
        self._marked_groups: Optional[List[int]] = None
        # Request id -> (the window at its last commit point, its tail) at its last look.
        self._tail: Dict[int, Tuple[range, range]] = {}
        self.marks_set = 0
        self.marks_cleared = 0
        self.marks_restored = 0
        # cold_page_v2: the layer groups whose committed partly filled block is marked for host.hi, and per request
        # the committed tokens at its last look.
        self._tail_groups: List[int] = []
        self._tail_marked: Dict[int, int] = {}
        self.tail_marks = 0

    @property
    def level_transition_cells(self) -> Dict[Tuple[str, str], str]:
        if self.cold_page_v2:
            # gpu.lo and its cells are the layout's. The page of a block a request can still write is never
            # quantized into gpu.lo: it leaves the GPU as it is, into host.hi when that level is built.
            return {(GPU_HI, HOST_HI): PAGE_PRESSURE}
        cells = {
            (GPU_HI, HOST_LO): "pressure",
            (HOST_LO, GPU_HI): "return",
            (DISK_LO, GPU_HI): "return",
        }
        if self.has_window:
            cells[(GPU_HI, HOST_HI)] = PAGE_PRESSURE
        return cells

    # ---- the default shares ----

    def kept_tokens(self, tokens_per_block: int, rewind_tail_tokens: int = 0) -> int:
        """The most tokens of one request in kept blocks: the head, and the blocks the tail window can span."""
        per_block = max(1, int(tokens_per_block))
        head_blocks = -(-self.first_n // per_block)
        tail_blocks = -(-(self.last_n + int(rewind_tail_tokens) + 1) // per_block) + 1
        return (head_blocks + tail_blocks) * per_block

    @staticmethod
    def admitted_tokens(manager: "KVCacheManagerV2") -> Optional[int]:
        """The longest request ``manager`` admits: what gpu.hi (the whole GPU KV budget) holds, at most
        ``max_seq_len``."""
        longest = int(getattr(manager, "max_seq_len", 0) or 0)
        quota = getattr(manager, "_cache_levels_gpu_quota", None)
        tokens_for = getattr(manager, "_max_tokens_for_gpu_quota", None)
        if not quota or tokens_for is None:
            return longest or None
        kv_cache_config = getattr(manager, "_cache_levels_kv_cache_config", None)
        utilisation = float(getattr(kv_cache_config, "max_util_for_resume", 1.0) or 1.0)
        held = float(tokens_for(int(quota), utilisation))
        if held != held or held == float("inf"):  # no page is paid per token (sliding windows only)
            return longest or None
        held = max(1, int(held + 0.5))
        return min(longest, held) if longest else held

    def high_share(
        self, tokens_per_block: int, typical_tokens: int, rewind_tail_tokens: int = 0
    ) -> float:
        """The share of a hardware below the GPU for host.hi: the high part of a typical request's bytes there."""
        kept = min(
            1.0,
            self.kept_tokens(tokens_per_block, rewind_tail_tokens) / max(1, int(typical_tokens)),
        )
        high = kept / (kept + (1.0 - kept) * LOW_PAGE_PER_HIGH_PAGE)
        return min(MAX_HIGH_SHARE, max(MIN_HIGH_SHARE, high))

    @staticmethod
    def unquantized_share(tokens_per_block: int, typical_tokens: int) -> float:
        """cold_page_v2: the share of a hardware below the GPU for host.hi: one block of a typical request (its
        partly filled last block) next to the low-precision pages of the others."""
        kept = min(1.0, max(1, int(tokens_per_block)) / max(1, int(typical_tokens)))
        high = kept / (kept + (1.0 - kept) * LOW_PAGE_PER_HIGH_PAGE)
        return min(MAX_HIGH_SHARE, max(MIN_HIGH_SHARE, high))

    @property
    def default_lo_fraction(self) -> Mapping[str, Optional[float]]:
        """No low GPU level (but with cold_page_v2); host and disk are decided by ``plan_settings``."""
        shares: Dict[str, Optional[float]] = {
            "gpu": None if self.cold_page_v2 else 0.0,
            "host": None,
            "disk": None,
        }
        shares.update(self._default_lo)
        return shares

    def typical_request(self, manager: "KVCacheManagerV2") -> Tuple[int, str]:
        """The tokens of a typical request and where the number comes from: ``kv_cache_config.avg_seq_len``, else
        half of ``max_seq_len``. A request must fit gpu.hi by itself: a typical request is at most what is
        admitted (half of it derived)."""
        typical, typical_from = self.typical_request_tokens, "kv_cache_config.avg_seq_len"
        if typical is None:
            typical, typical_from = max(1, int(manager.max_seq_len) // 2), "max_seq_len / 2"
        admitted = self.admitted_tokens(manager)
        if admitted is not None:
            bound = admitted if self.typical_request_tokens is not None else max(1, admitted // 2)
            if typical > bound:
                typical = bound
                typical_from = (
                    f"the {admitted} tokens gpu.hi holds of one request: a longer request is never admitted"
                    if self.typical_request_tokens is not None
                    else f"half of the {admitted} tokens gpu.hi holds of one request, the longest that is admitted"
                )
        return typical, typical_from

    def take_unread_layer_groups(self, share: float) -> bool:
        """cold_page_v2: host.hi takes ``share`` of the host for the layer groups that skip gpu.lo; True if it
        changed."""
        if not self.cold_page_v2 or not share > 0 or self.unread_share == share:
            return False
        self.unread_share = float(share)
        return True

    def plan_settings(self, settings: object, manager: "KVCacheManagerV2") -> object:
        """The settings of the level plan with the method's default shares: host.lo ``1 -`` the high part of a
        typical request (with the window its kept blocks, ``high_share``; with cold_page_v2 on a manager with
        recurrent state the block it does not quantize, ``unquantized_share``), the disk as the host; what the
        user wrote in ``kv_cache_config.cache_levels`` pins a share."""
        mode = getattr(settings, "mode", None)
        recurrent = bool(getattr(manager, "_has_recurrent_state", False))
        if self.cold_page_v2:
            if mode != "no_requant_cold_page" or not (recurrent or self.unread_share):
                return settings
        elif not self.has_window or mode != "cold_page":
            return settings
        from tensorrt_llm._torch.pyexecutor.kv_cache.levels.table import Hardware
        from tensorrt_llm.logger import logger

        given = {
            Hardware(hardware): float(value)
            for hardware, value in dict(settings.lo_fraction).items()
            if value is not None
        }
        per_block = int(manager.tokens_per_block)
        rewind = int(getattr(manager, "max_draft_len", 0) or 0) + int(
            getattr(manager, "num_extra_kv_tokens", 0) or 0
        )
        typical, typical_from = self.typical_request(manager)
        if self.cold_page_v2:
            tail = self.unquantized_share(per_block, typical) if recurrent else 0.0
            default = (1.0 - tail) * (1.0 - (self.unread_share or 0.0))
        else:
            default = 1.0 - self.high_share(per_block, typical, rewind)
        host = given.get(Hardware.HOST, default)
        disk = given.get(Hardware.DISK, host)
        self._default_lo = {"host": default, "disk": host}
        if self.cold_page_v2:
            self.planned_lo_fraction = {"host": host, "disk": disk}
            unread = (
                f"the layer groups that skip gpu.lo leave the GPU as they are ({self.unread_share:.4f} of the host, "
                "what the manager gives them there)"
                if self.unread_share
                else ""
            )
            tail_text = (
                "the reuse tree's page of a prompt's partly filled last block, where its recurrent-state snapshot "
                f"is taken, is not quantized either (one block of a typical request of {typical} tokens, "
                f"{typical_from}, in blocks of {per_block})"
                if recurrent
                else ""
            )
            logger.info(
                f"Cold page without re-quantization: {'; '.join(text for text in (unread, tail_text) if text)}; "
                f"host.hi takes {1 - host:.4f} of the host cache, disk.hi {1 - disk:.4f} of the disk."
            )
        else:
            self.planned_lo_fraction = {"gpu": 0.0, "host": host, "disk": disk}
            logger.info(
                f"Cold-page window (first {self.first_n}, last {self.last_n} tokens kept unquantized below the GPU): "
                f"host.hi takes {1 - host:.4f} of the host cache, disk.hi {1 - disk:.4f} of the disk; sized for a "
                f"typical request of {typical} tokens ({typical_from}) in blocks of {per_block}."
            )
            if self.typical_request_tokens is None and Hardware.HOST not in given:
                logger.warning(
                    f"kv_cache_config.avg_seq_len is not set; host.hi of the cold-page window is sized for {typical} "
                    "tokens per request. Set avg_seq_len, or pin kv_cache_config.cache_levels.host_lo_fraction."
                )
        if hasattr(settings, "default_lo_fraction"):
            # A share the method leaves open (gpu.lo with cold_page_v2) keeps the default the settings have: the
            # share levels.manager.fit_default_shares gives gpu.lo when it builds the pools again.
            decided = {
                hardware: value
                for hardware, value in self.default_lo_fraction.items()
                if value is not None
            }
            return replace(
                settings, default_lo_fraction={**dict(settings.default_lo_fraction), **decided}
            )
        return replace(settings, lo_fraction={**given, Hardware.HOST: host, Hardware.DISK: disk})

    # ---- binding and the decision points ----

    def bind_level_api(self, api) -> None:
        super().bind_level_api(api)
        if self.cold_page_v2:
            self._bind_tail_marks(api)
        if not self.has_window:
            return
        self.first_blocks = -(-self.first_n // int(api.tokens_per_block))
        self.keep_last = self.last_n + int(api.rewind_tail_tokens)
        kept = api.level_names.index(self.kept_level)
        self._marked_groups = [
            int(group.index)
            for group in api.layer_groups()
            if group.kind == MARKED_KIND and group.holds[kept]
        ]
        if not self._marked_groups:
            from tensorrt_llm.logger import logger

            logger.warning(
                "kv_cache_compression_config.mixed_precision_first_n / last_n has no effect on this KV cache "
                f"manager: none of its layer groups is attention with full history in {self.kept_level}."
            )

    def on_generation_step_begin(self, scheduled_batch, **kwargs) -> None:
        if self._marks():
            for request in scheduled_batch.all_requests():
                if not getattr(request, "is_dummy_request", False) and self.kv.is_running(request):
                    self._sync(request)

    def on_step_end(
        self, requests: Sequence[object], step: Optional[object] = None, **kwargs
    ) -> None:
        super().on_step_end(requests, step)
        if self._marks():
            for request in requests:
                self._sync(request)
        if self._tail_groups:
            for request in requests:
                self._mark_tail(request)

    def on_request_resumed(self, request: RequestRef, **kwargs) -> None:
        if self._marks() and self.kv.is_running(request):
            self._sync(request)

    def on_request_suspended(self, request: RequestRef, **kwargs) -> None:
        # The executor has advanced ``context_current_position`` past the chunk whose forward it launched.
        if self._marks() and self.kv.num_blocks(request):
            self._sync(
                request, computed_tokens=int(getattr(request, "context_current_position", 0) or 0)
            )

    def forget_request(self, request_id: int) -> None:
        """The marks stay on the pages: a later request that reuses the prompt finds them."""
        super().forget_request(request_id)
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
        return self.has_window and self.kv is not None and bool(self._marked_groups)

    def _bind_tail_marks(self, api) -> None:
        """cold_page_v2: the layer groups read in gpu.lo whose committed partly filled block is marked for host.hi;
        none when host.hi is not built (or memory pressure has no cell into it for a marked page)."""
        names = api.level_names
        self._tail_groups = []
        if (
            HOST_HI not in names
            or GPU_LO not in names
            or api.transition(GPU_HI, HOST_HI)[0] != PAGE_PRESSURE
        ):
            return
        kept, low = names.index(HOST_HI), names.index(GPU_LO)
        self._tail_groups = [
            int(group.index)
            for group in api.layer_groups()
            if group.kind == MARKED_KIND and group.holds[kept] and group.holds[low]
        ]

    def _mark_tail(self, request: object) -> None:
        """cold_page_v2: host.hi as the pressure target of the reuse tree's page of the block the committed tokens
        of a request end inside (memory pressure does not quantize that page, and would drop it), none on the
        pages of its full blocks (they go into gpu.lo). Asked only when the committed tokens changed."""
        request_id = request_id_of(request)
        committed = self.kv.num_committed_tokens(request)
        marked = self._tail_marked.get(request_id)
        if marked == committed:
            return
        self._tail_marked[request_id] = committed
        per_block = int(self.kv.tokens_per_block)
        if committed % per_block == 0 and (marked is None or marked % per_block == 0):
            return  # no partly filled block now, and none marked before
        self.tail_marks += self.kv.set_tail_pressure_target(
            request, HOST_HI, layer_groups=self._tail_groups
        )

    def kept_blocks(self, history_tokens: int, num_blocks: int) -> Tuple[range, range]:
        """Main's rule: the kept head and tail of a request with ``history_tokens`` tokens of history."""
        head = min(self.first_blocks, num_blocks)
        tail_start = max(0, int(history_tokens) - self.keep_last) // int(self.kv.tokens_per_block)
        tail_start = min(num_blocks, max(head, tail_start))
        return range(0, head), range(tail_start, num_blocks)

    def commit_window(
        self, history_tokens: int, committed_tokens: int, head: range, tail: range
    ) -> range:
        """The kept window that ends where the request's blocks were last committed (a later request resumes
        there); empty while the commits keep up with the history."""
        per_block = int(self.kv.tokens_per_block)
        committed = int(committed_tokens)
        if committed <= 0 or committed + per_block > int(history_tokens):
            return range(tail.start, tail.start)
        start = max(head.stop, max(0, committed - self.keep_last) // per_block)
        return range(start, max(start, min(tail.start, -(-committed // per_block))))

    def _sync(self, request: RequestRef, computed_tokens: int = 0) -> None:
        """Make the marks of one request those of its kept blocks now."""
        request_id = request_id_of(request)
        num_blocks = int(self.kv.num_blocks(request))
        history = max(int(self.kv.history_tokens(request)), int(computed_tokens))
        head, tail = self.kept_blocks(history, num_blocks)
        commit = self.commit_window(history, self.kv.num_committed_tokens(request), head, tail)
        first = commit.start if len(commit) else tail.start  # the first kept block after the head
        seen = self._tail.get(request_id)
        if seen is None:
            # First look: what an earlier request left marked between this one's head and tail (its old tail).
            stale = [block for block in range(head.stop, tail.start) if block not in commit]
        else:
            before = seen[0].start if len(seen[0]) else seen[1].start
            stale = list(range(max(head.stop, min(before, first)), first))
            stale += [
                block
                for block in range(max(first, min(seen[1].start, tail.start)), tail.start)
                if block not in commit
            ]
        groups = self._marked_groups
        if stale:
            self.marks_cleared += self.kv.set_pressure_target(
                request_id, stale, None, layer_groups=groups
            )
        kept = [*head, *commit, *tail]
        if kept:
            self.marks_set += self.kv.set_pressure_target(
                request_id, kept, self.kept_level, layer_groups=groups
            )
        self._tail[request_id] = (commit, tail)
        if stale:
            self._restore_marks_of_others(request_id, stale)

    def _restore_marks_of_others(self, request_id: int, cleared: Sequence[int]) -> None:
        """Mark again the blocks this look cleared that another tracked request keeps (shared prefix pages)."""
        cleared_blocks = set(cleared)
        for other, (commit, tail) in self._tail.items():
            if other == request_id:
                continue
            needed = [
                block
                for kept in (commit, tail)
                for block in range(max(kept.start, cleared[0]), min(kept.stop, cleared[-1] + 1))
                if block in cleared_blocks
            ]
            if needed:
                self.marks_restored += self.kv.set_pressure_target(
                    other, needed, self.kept_level, layer_groups=self._marked_groups
                )

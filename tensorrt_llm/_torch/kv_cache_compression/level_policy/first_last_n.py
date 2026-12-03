# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""First-N / last-N: mixed precision by level (the fixed policy that stands in for today's mixed precision).

A subclass of :class:`KvLevelPolicy` that overrides three decision points (``on_step_end``,
``on_request_resumed``, ``on_locks_released``) and moves pages with the one general operation,
``LevelApi.transfer``. The window (first N, last N) lives here and nowhere else.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Mapping, Optional, Sequence

import numpy as np

from ..level_method import MIN_DEFAULT_GPU_LO_SHARE, share_left_by_the_longest_request
from .base import KvLevelPolicy, StepInfo
from .level_api import GPU_HI, GPU_LO, RequestRef, TransferResult, request_id_of

if TYPE_CHECKING:
    from ...pyexecutor.llm_request import LlmRequest

#: Steps between two looks at blocks that wait in gpu.hi for another request to release them.
_SHARED_RETRY_STEPS = 256
#: Bytes of a low-precision page per byte of the high-precision page of the same block, for the default
#: shares (a round number below every built format: 352 / 576 for GLM-5.2's records, 288 / 512 for
#: DeepSeek-V4's).
_LOW_PAGE_PER_HIGH_PAGE = 0.5
#: The least and the most of the GPU KV budget the rule of the default shares gives gpu.lo (the least is every
#: level method's: ``level_method.MIN_DEFAULT_GPU_LO_SHARE``).
_MIN_LOW_SHARE, _MAX_LOW_SHARE = MIN_DEFAULT_GPU_LO_SHARE, 0.9


@dataclass(frozen=True)
class _Moved:
    """What one ``transfer`` did for one request, in blocks."""

    moved: int = 0  # now read in gpu.lo
    busy: int = 0  # stayed: a running request outside the call holds the page too
    no_space: int = 0  # stayed: gpu.lo had no room


def _count(answers: Sequence[TransferResult]) -> _Moved:
    return _Moved(
        sum(1 for answer in answers if answer is TransferResult.MOVED),
        sum(1 for answer in answers if answer is TransferResult.BUSY),
        sum(1 for answer in answers if answer is TransferResult.NO_SPACE),
    )


@dataclass
class _LeftBehind:
    """Blocks of one request that the policy wants in gpu.lo and that its last transfer left in gpu.hi."""

    locked: int  # another running request has the page locked too
    no_room: int  # gpu.lo had no room for the pages of that call
    next_step: int  # policy step of the next try
    pause: int  # steps between the last try and the next
    releases: int  # KV caches closed or suspended before the last try


class FirstLastNPolicy(KvLevelPolicy):
    """Keep the first N and the last N tokens of every sequence in gpu.hi, the rest in gpu.lo.

    After every step (``on_step_end``: each prefill chunk and each generation step) the committed
    full blocks of a request that lie outside its first ``first_n`` tokens and its last
    ``keep_last`` committed tokens and are still in gpu.hi are handed to ``transfer`` with the
    destination gpu.lo, where attention reads them in place.
    ``keep_last`` is ``last_n`` plus the tail speculative decoding may rewind or rewrite, so a
    block the next steps still change never moves. ``first_n`` rounds up to whole blocks and the
    kept tail widens to whole blocks: the policy never keeps less in high precision than asked.

    What stays behind, and when it is tried again:

    - A page another running request holds too does not move for one request alone (``BUSY``). When
      a transfer reports such blocks (more than at the request's last one, or any at a retry), one
      more transfer names, for every running request the policy has seen, the blocks that request
      wants in gpu.lo: a page that only requests of that call hold, each naming the block, moves
      once and all of them read it in gpu.lo. The partner need not be in the step.
    - What still waits (a holder keeps the page in its own head or tail; gpu.lo is full) is tried
      again at the request's next step after any request gave its locks up, every 256 steps, or,
      when gpu.lo was full, with a pause that doubles from 2 to 64 steps.
    - A request that was suspended and comes back may find blocks it had in gpu.lo decoded into
      gpu.hi (gpu.lo had no room for them). ``on_request_resumed`` counts them as waiting, and
      they are tried at the request's next step like the others.

    Every move is best effort: a block that does not move stays in gpu.hi and is read there.
    Nothing is admitted, and no allocation succeeds, because of a move this policy will make.
    """

    requires_levels = (GPU_LO,)
    requires_transfers = ((GPU_HI, GPU_LO),)
    #: The method's own default: gpu.lo takes 0.7 of the GPU KV budget when the deployment names no typical
    #: request (``default_shares`` derives the share from ``kv_cache_config.avg_seq_len`` when it is given).
    default_lo_fraction = {"gpu": 0.7}

    def __init__(self, config, *, pretrained_config=None, model_engine=None) -> None:
        super().__init__(config, pretrained_config=pretrained_config, model_engine=model_engine)
        self.first_n = int(config.first_n)
        self.last_n = int(config.last_n)
        self.keep_last = max(1, self.last_n)  # completed by bind_level_api
        self.first_block = 0
        # Request id -> blocks [.., end) that the last transfer already covered.
        self._covered_end: Dict[int, int] = {}
        # Request id -> its blocks below the covered end that are still in gpu.hi.
        self._left_behind: Dict[int, _LeftBehind] = {}
        self._releases = 0  # KV caches closed or suspended so far
        self.steps = 0
        self.retry_calls = 0
        self.pages_moved_on_retry = 0
        self.retry_seconds = 0.0

    def default_shares(self, manager) -> Mapping[str, Optional[float]]:
        """The default shares of first N / last N for ``manager``, computed from the configuration the way
        main computes its pool split. What the user writes pins a share (``kv_cache_config.level_mix``).
        Else, in this order:

        1. THE LONGEST REQUEST the configuration allows (the manager's ``max_seq_len``) must fit gpu.hi by
           itself (admission asks that of every request, and a low GPU level adds nothing to it): gpu.hi gets
           the bytes that request takes there, and THE REST of the GPU KV budget goes to gpu.lo. So the
           longest request is what it is without the method, and gpu.lo is what the deployment has beyond it.
           This is the plan (``level_method.share_left_by_the_longest_request``); the manager checks it
           against the pages the built gpu.hi has and gives gpu.hi more where the pools lost some to their
           allocation units (``level_mix_wiring.fit_default_shares``: the line "Level-mix default shares" of
           the start-up log states what was built).
        2. With a typical request (``kv_cache_config.avg_seq_len``), gpu.lo takes no more than the low part of
           that request's GPU bytes, so that the two levels fill together: a request of T tokens keeps its
           first N and its last N tokens in gpu.hi (whole blocks; the tail speculative decoding may rewrite
           and the block being written on top) and has the rest in gpu.lo, where a block takes about half
           the bytes; and a typical request still fits gpu.hi by itself.

        The share is kept between 0.1 and 0.9. When the longest request leaves gpu.lo less than the least
        share, the budget cannot give that request and a gpu.lo: gpu.lo takes the least share and the longest
        request shortens to what gpu.hi then holds (one warning of the start-up says so; ``max_seq_len`` is
        how a deployment says how long its requests get). A manager that knows neither its GPU KV budget nor
        a typical request takes the fixed default.
        """
        if getattr(manager, "is_estimating_kv_cache", False):
            # The KV cache estimation build keeps one GPU level (it holds dummy requests only, with a
            # temporary budget and a temporary typical request): nothing to size, nothing to say.
            return self.default_lo_fraction
        kv_cache_config = getattr(manager, "_level_mix_kv_cache_config", None)
        per_block = max(1, int(manager.tokens_per_block))
        rewind = int(getattr(manager, "max_draft_len", 0) or 0) + int(getattr(manager, "num_extra_kv_tokens", 0) or 0)
        rest, longest = share_left_by_the_longest_request(manager)
        typical = getattr(kv_cache_config, "avg_seq_len", None)
        balanced = kept = None
        if typical:
            typical = int(typical)
            head = -(-self.first_n // per_block) * per_block
            tail = (-(-(self.last_n + rewind + 1) // per_block) + 1) * per_block
            kept = min(typical, head + tail)
            low = (typical - kept) * _LOW_PAGE_PER_HIGH_PAGE
            balanced = low / (kept + low)
            budget = getattr(kv_cache_config, "max_tokens", None)
            if budget:
                balanced = min(balanced, 1.0 - min(1.0, typical / float(budget)))  # a typical request fits gpu.hi
        if rest is None and balanced is None:
            return self.default_lo_fraction
        wanted = min(value for value in (rest, balanced) if value is not None)
        share = min(_MAX_LOW_SHARE, max(_MIN_LOW_SHARE, wanted))
        from tensorrt_llm.logger import logger

        why = []
        if rest is not None:
            why.append(
                f"the longest request the configuration allows (max_seq_len = {longest} tokens) must fit "
                f"gpu.hi by itself: {1.0 - rest:.4f} of the GPU KV budget is planned for it there (checked "
                f"against the built pools, see 'Level-mix default shares'); the rest, {rest:.4f}, can go to "
                "gpu.lo"
            )
        if balanced is not None:
            why.append(
                f"a typical request of {typical} tokens (kv_cache_config.avg_seq_len) in blocks of {per_block} "
                f"keeps {kept} of its tokens in gpu.hi (first {self.first_n}, last {self.last_n}, the rewind "
                f"tail of {rewind} and the block being written), so the two levels fill together at {balanced:.4f}"
            )
        if share != wanted:
            why.append(
                f"kept between {_MIN_LOW_SHARE:g} and {_MAX_LOW_SHARE:g}"
                + (
                    ": the longest request shortens to what gpu.hi then holds (set max_seq_len to the "
                    "longest request the deployment serves to give gpu.lo its place)"
                    if rest is not None and share > rest
                    else ""
                )
            )
        logger.info(
            f"First N / last N: default share of gpu.lo, planned {share:.4f} of the GPU KV budget: "
            + "; ".join(why)
            + ". kv_cache_config.level_mix.gpu_lo_fraction pins another share."
        )
        return {**self.default_lo_fraction, "gpu": share}

    def bind_level_api(self, api) -> None:
        super().bind_level_api(api)
        self.keep_last = max(1, self.last_n + int(api.rewind_tail_tokens))
        self.first_block = -(-self.first_n // int(api.tokens_per_block))  # blocks before it hold the kept head

    # ---- decision points ----

    def on_step_end(self, requests: Sequence["LlmRequest"], step: Optional[StepInfo] = None, **kwargs) -> None:
        """Move what became movable in this step.

        Every request of the step is looked at on its own: its pages move while the other requests
        of the batch keep theirs. A page that other running requests hold too does not move for it
        alone; ``_move_shared`` then names it for all of them.
        """
        shared = False
        for request in requests:
            request_id = request_id_of(request)
            if not self.kv.is_running(request):
                continue
            end = self._movable_end(request)
            if end <= self.first_block:
                continue
            behind = self._left_behind.get(request_id)
            retry = end <= self._covered_end.get(request_id, 0)
            if retry and (
                behind is None
                or (self.steps < behind.next_step and behind.releases == self._releases)
            ):
                continue
            result = self._move_request(request, end, retry)
            # gpu.lo took the request's pages, and more of its blocks than at its last transfer (any,
            # at a retry) are held by another running request too: that request may have them outside
            # its own kept head and tail by now, and then they can move for both.
            seen = 0 if retry or behind is None or behind.no_room else behind.locked
            shared = shared or (result.no_space == 0 and result.busy > seen)
        if shared:
            self._move_shared()
        self.steps += 1

    def on_locks_released(self, request_id: Optional[int] = None, reason: str = "", **kwargs) -> None:
        self._releases += 1

    def on_request_resumed(self, request: RequestRef, **kwargs) -> None:
        """Count the blocks below the covered end that the resume left in gpu.hi as waiting.

        They are below the end the last transfer covered, so without this no step would look at
        them again and ``left_behind_blocks`` would not count them. Nothing moves here: they are
        tried at the request's next step (``on_step_end``), when gpu.lo may have room.
        """
        request_id = request_id_of(request)
        covered = self._covered_end.get(request_id, 0)
        if covered <= self.first_block:
            return
        waiting = len(self._hot_blocks(request_id, covered))
        if waiting == 0:
            self._left_behind.pop(request_id, None)
            return
        # Why each of them is in gpu.hi (no room, or held by another request too) is not known
        # here; the next transfer says. Counted as "no room", so that the next step tries them.
        self._left_behind[request_id] = _LeftBehind(0, waiting, self.steps, 2, self._releases)

    def forget_request(self, request_id: int) -> None:
        super().forget_request(request_id)
        self._covered_end.pop(request_id, None)
        self._left_behind.pop(request_id, None)

    def stats(self) -> Dict[str, object]:
        return {
            # Blocks the policy wanted in gpu.lo that are still in gpu.hi (shared with another running
            # request, or gpu.lo was full), the tries made for them and what those tries moved.
            "left_behind_blocks": sum(b.locked + b.no_room for b in self._left_behind.values()),
            "left_behind_requests": len(self._left_behind),
            "retry_calls": self.retry_calls,
            "pages_moved_on_retry": self.pages_moved_on_retry,
            "retry_ms": round(1000 * self.retry_seconds, 2),
        }

    # ---- moving ----

    def _movable_end(self, request: RequestRef) -> int:
        """Blocks [.., end) of the request hold only committed tokens older than its last ``keep_last``."""
        return (self.kv.num_committed_tokens(request) - self.keep_last) // self.kv.tokens_per_block

    def _hot_blocks(self, request: RequestRef, end: int) -> List[int]:
        """The blocks of ``[first_block, end)`` whose page is in gpu.hi (cache level 0), ascending."""
        levels = np.asarray(self.kv.blocks(request).level)[self.first_block : end]
        return (self.first_block + np.flatnonzero(levels == 0)).tolist()

    def _move_request(self, request: RequestRef, end: int, retry: bool) -> _Moved:
        """One transfer for one request: every block outside its kept head and tail that is in gpu.hi."""
        started = time.perf_counter()
        request_id = request_id_of(request)
        blocks = self._hot_blocks(request, end)
        result = _count(self.kv.transfer({request_id: blocks}, GPU_LO)[request_id]) if blocks else _Moved()
        self._note(request_id, end, result, retry)
        if retry:
            self.retry_calls += 1
            self.pages_moved_on_retry += result.moved
            self.retry_seconds += time.perf_counter() - started
        return result

    def _move_shared(self) -> int:
        """One transfer that names, for every running request this policy has seen, the blocks it
        wants in gpu.lo and still has in gpu.hi.

        The requests need not be in the step that just ended: when this runs, the forward of every
        running request has been launched and none has been prepared for its next step (the same
        state in which the step's own requests move their pages), so a request that is prefilling
        while its partner generates, or the other way round, takes part. Nothing is asked when fewer
        than two requests have such blocks: a page then has no second holder that wants it moved.

        Returns:
            The blocks that moved, counted once per request that holds them.
        """
        wanted: Dict[int, List[int]] = {}
        ends: Dict[int, int] = {}
        for request_id in list(self._covered_end):
            if not self.kv.is_running(request_id):
                continue
            # A request outside the step may have committed blocks its own step has not handed to
            # the policy yet; this transfer covers them.
            end = max(self._covered_end[request_id], self._movable_end(request_id))
            blocks = self._hot_blocks(request_id, end)
            if blocks:
                wanted[request_id], ends[request_id] = blocks, end
        if len(wanted) < 2:
            return 0
        moved = 0
        for request_id, answers in self.kv.transfer(wanted, GPU_LO).items():
            result = _count(answers)
            self._note(request_id, ends[request_id], result, False)
            moved += result.moved
        return moved

    def _note(self, request_id: int, end: int, result: _Moved, retry: bool) -> None:
        """Record what a transfer did for a request: the blocks it covered and what it left in gpu.hi."""
        self._covered_end[request_id] = end
        if result.busy + result.no_space == 0:
            self._left_behind.pop(request_id, None)
            return
        if result.no_space:
            # gpu.lo was full: soon again, then with a pause that doubles while it stays full.
            behind = self._left_behind.get(request_id)
            pause = (
                2
                if not retry or result.moved or behind is None or not behind.no_room
                else min(64, 2 * behind.pause)
            )
        else:
            # The pages are held by another running request too, in its kept head or tail or in a
            # transfer this request was not part of. That changes when that request gives its pages
            # up (the release count) or completes a block (its own transfer then finds these pages
            # held by this request and `_move_shared` names them for both); a rare look in case
            # neither was seen.
            pause = _SHARED_RETRY_STEPS
        self._left_behind[request_id] = _LeftBehind(
            result.busy, result.no_space, self.steps + pause, pause, self._releases
        )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""First N / last N (main's mixed-precision KV dtype, single copy): the middle blocks of a sequence go to gpu.lo."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Mapping, Optional, Sequence

import numpy as np

from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.level_method import (
    MIN_DEFAULT_GPU_LO_SHARE,
    KvLevelPolicy,
    StepInfo,
    share_left_by_the_longest_request,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.transfer import (
    GPU_HI,
    GPU_LO,
    RequestRef,
    TransferResult,
    request_id_of,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest

#: Bytes of a low-precision page per byte of the high-precision page of the same block (below every built format).
LOW_PAGE_PER_HIGH_PAGE = 0.5
_MAX_LOW_SHARE = 0.9


class FirstLastNPolicy(KvLevelPolicy):
    """Keep the first ``first_n`` and the last ``last_n`` tokens of every sequence in gpu.hi, the rest in gpu.lo.

    After each step the committed full blocks outside the head (``first_n`` rounded up to blocks) and the tail
    (``last_n`` plus the rewind tail of speculative decoding) that are in gpu.hi are handed to ``transfer``. What
    does not move (gpu.lo full, a move lock) stays in gpu.hi and is tried again with a pause of 2 to 64 steps.
    """

    requires_levels = (GPU_LO,)
    requires_transfers = ((GPU_HI, GPU_LO),)
    default_lo_fraction = {"gpu": 0.7}

    def __init__(self, config, *, pretrained_config=None, model_engine=None) -> None:
        super().__init__(config, pretrained_config=pretrained_config, model_engine=model_engine)
        self.first_n = int(config.first_n)
        self.last_n = int(config.last_n)
        self.keep_last = max(1, self.last_n)  # completed by bind_level_api
        self.first_block = 0
        self._covered_end: Dict[
            int, int
        ] = {}  # request id -> blocks [.., end) the last transfer covered
        self._retry: Dict[
            int, tuple
        ] = {}  # request id -> (step of the next try, pause) of blocks left in gpu.hi
        self.steps = 0

    def bind_level_api(self, api) -> None:
        super().bind_level_api(api)
        self.keep_last = max(1, self.last_n + int(api.rewind_tail_tokens))
        self.first_block = -(-self.first_n // int(api.tokens_per_block))

    def default_shares(self, manager) -> Mapping[str, Optional[float]]:
        """gpu.lo's default share: what the longest request leaves of the GPU KV budget, and with a typical
        request (``kv_cache_config.avg_seq_len``) no more than its low part, between 0.1 and 0.9."""
        if manager.is_estimating_kv_cache:
            return self.default_lo_fraction
        kv_cache_config = getattr(manager, "_cache_levels_kv_cache_config", None)
        per_block = max(1, int(manager.tokens_per_block))
        rewind = int(manager.max_draft_len or 0) + int(manager.num_extra_kv_tokens or 0)
        rest, longest = share_left_by_the_longest_request(manager)
        typical = getattr(kv_cache_config, "avg_seq_len", None)
        balanced = kept = None
        if typical:
            typical = int(typical)
            head = -(-self.first_n // per_block) * per_block
            tail = (-(-(self.last_n + rewind + 1) // per_block) + 1) * per_block
            kept = min(typical, head + tail)
            low = (typical - kept) * LOW_PAGE_PER_HIGH_PAGE
            balanced = low / (kept + low)
            budget = getattr(kv_cache_config, "max_tokens", None)
            if budget:
                balanced = min(
                    balanced, 1.0 - min(1.0, typical / float(budget))
                )  # a typical request fits gpu.hi
        if rest is None and balanced is None:
            return self.default_lo_fraction
        wanted = min(value for value in (rest, balanced) if value is not None)
        share = min(_MAX_LOW_SHARE, max(MIN_DEFAULT_GPU_LO_SHARE, wanted))
        why = []
        if rest is not None:
            why.append(
                f"the longest request the configuration allows (max_seq_len = {longest} tokens) must fit gpu.hi "
                f"by itself, which leaves {rest:.4f}"
            )
        if balanced is not None:
            why.append(
                f"a typical request of {typical} tokens (kv_cache_config.avg_seq_len) keeps {kept} tokens in "
                f"gpu.hi, so the two levels fill together at {balanced:.4f}"
            )
        if share != wanted and rest is not None and share > rest:
            why.append(
                "the longest request shortens to what gpu.hi then holds (set max_seq_len to the longest request "
                "the deployment serves to give gpu.lo its place)"
            )
        from tensorrt_llm.logger import logger

        logger.info(
            f"First N / last N: default share of gpu.lo, planned {share:.4f} of the GPU KV budget: "
            + "; ".join(why)
            + ". kv_cache_config.cache_levels.gpu_lo_fraction pins another share."
        )
        return {**self.default_lo_fraction, "gpu": share}

    def on_step_end(
        self, requests: Sequence["LlmRequest"], step: Optional[StepInfo] = None, **kwargs
    ) -> None:
        for request in requests:
            request_id = request_id_of(request)
            end = (
                self.kv.num_committed_tokens(request) - self.keep_last
            ) // self.kv.tokens_per_block
            if end <= self.first_block:
                continue
            covered, retry = self._covered_end.get(request_id, 0), self._retry.get(request_id)
            if end <= covered and (retry is None or self.steps < retry[0]):
                continue
            blocks = self._hot_blocks(request, end)
            answers = self.kv.transfer({request_id: blocks}, GPU_LO)[request_id] if blocks else []
            self._covered_end[request_id] = end
            if not any(
                answer in (TransferResult.NO_SPACE, TransferResult.BUSY) for answer in answers
            ):
                self._retry.pop(request_id, None)
                continue
            moved = any(answer is TransferResult.MOVED for answer in answers)
            # Soon again, then with a pause that doubles while a retry moves nothing.
            pause = 2 if end > covered or retry is None or moved else min(64, 2 * retry[1])
            self._retry[request_id] = (self.steps + pause, pause)
        self.steps += 1

    def forget_request(self, request_id: int) -> None:
        super().forget_request(request_id)
        self._covered_end.pop(int(request_id), None)
        self._retry.pop(int(request_id), None)

    def _hot_blocks(self, request: RequestRef, end: int) -> List[int]:
        """The blocks of ``[first_block, end)`` whose page is in gpu.hi (cache level 0)."""
        levels = np.asarray(self.kv.blocks(request).level)[self.first_block : end]
        return (self.first_block + np.flatnonzero(levels == 0)).tolist()

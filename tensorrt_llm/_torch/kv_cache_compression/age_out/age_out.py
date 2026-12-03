# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Age out: a block goes to the low-precision GPU level a number of executor passes after it was committed.

The smallest complete level method, written only against the documented API
(``kv_cache_compression/level_method.py``): a config class (``llm_args.AgeOutLevelConfig``,
``algorithm: age_out``), one branch of ``create_kv_cache_compression_manager``, and this class. It overrides
two decision points, reads page information (``self.kv.blocks``, ``self.kv.num_committed_blocks`` /
``num_committed_tokens``) and acts with the general transfer (``self.kv.transfer``). Every name it uses is
in the author's guide. Nothing in the KV cache manager, the level-mix runtime or ``level_policy/`` knows it.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..level_policy.base import KvLevelPolicy
from ..level_policy.level_api import GPU_HI, GPU_LO, TransferResult, request_id_of


class AgeOutPolicy(KvLevelPolicy):
    """Move a committed full block from gpu.hi to gpu.lo once it is older than ``max_age_steps`` passes.

    The first block of a request and the block(s) that hold its newest committed tokens (one block, plus the
    tail speculative decoding may still rewrite) never move. Every move is best effort: a block that cannot
    move now (another request holds its page, gpu.lo is full) stays in gpu.hi and is asked again at the next
    pass.
    """

    requires_levels = (GPU_LO,)
    requires_transfers = ((GPU_HI, GPU_LO),)  # the one cell this method defines: gpu.hi -> gpu.lo, algorithm
    kernel_reads = (GPU_HI, GPU_LO)
    #: The method's own default share: gpu.lo takes 0.7 of the GPU KV budget
    #: (``kv_cache_config.level_mix.gpu_lo_fraction`` pins another).
    default_lo_fraction = {"gpu": 0.7}

    def __init__(self, config, *, pretrained_config=None, model_engine=None) -> None:
        super().__init__(config, pretrained_config=pretrained_config, model_engine=model_engine)
        self.max_age_steps = int(config.max_age_steps)
        self._clock = 0  # passes seen
        self._born: Dict[int, List[int]] = {}  # request id -> the pass at which each block was committed
        self.blocks_moved = 0
        self.transfers = 0

    def on_blocks_committed(self, request, first_block: int, last_block: int, **kwargs) -> None:
        born = self._born.setdefault(request_id_of(request), [])
        born.extend([self._clock] * (last_block + 1 - len(born)))

    def on_step_end(self, requests, step: Optional[object] = None, **kwargs) -> None:
        self._clock = int(step.index) if step is not None else self._clock + 1
        super().on_step_end(requests, step)  # reports the new commits to on_blocks_committed
        per_block = int(self.kv.tokens_per_block)
        want = {}
        for request in requests:
            born = self._born.get(request_id_of(request), [])
            # The committed tokens whose block is committed too (each of the two counts runs ahead of the
            # other at some moments: tokens are committed before their block is full, and the partial last
            # block is committed when committing stops).
            committed = min(self.kv.num_committed_blocks(request) * per_block, self.kv.num_committed_tokens(request))
            # Blocks [1, end) are full, committed and older than the newest tokens the next steps may rewrite.
            end = min(len(born), (committed - int(self.kv.rewind_tail_tokens)) // per_block - 1)
            if end <= 1:
                continue
            level = self.kv.blocks(request).level
            old = [
                block
                for block in range(1, min(end, len(level)))
                if self._clock - born[block] > self.max_age_steps and int(level[block]) == 0
            ]
            if old:
                want[request_id_of(request)] = old
        if not want:
            return
        self.transfers += 1
        for answers in self.kv.transfer(want, GPU_LO).values():
            self.blocks_moved += sum(1 for answer in answers if answer is TransferResult.MOVED)

    def forget_request(self, request_id: int) -> None:
        super().forget_request(request_id)
        self._born.pop(request_id, None)

    def stats(self) -> Dict[str, Any]:
        return {"age_out_blocks_moved": self.blocks_moved, "age_out_transfers": self.transfers}

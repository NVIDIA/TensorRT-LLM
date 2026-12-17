# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_LOGITS_BF16_DRAFT: the DSpark drafter's logits stay BF16 for the Markov block sampler, through the draft head
override (``speculative/dspark.install_draft_head_override``, on its DSpark worker) on the ancestral draft path.

The stock path widens the BF16 head output to an FP32 [rows, vocab] tensor (``LogitsProcessor``: ``.float()``,
DEP_LOGITS_WIDEN's one launch) that the Markov block sampler (``ops/markov_sampling``, DEP_GUMBEL_DRAFT) then reads.
That sampler takes BF16 base logits as well and widens each element before the same FP32 arithmetic (base + bias, / T,
Gumbel max, softmax), so handing it the BF16 head output skips the widening launch with the same tokens and the same
stored proposals bit for bit (-4.0 us a step at 7 draft rows, -10.0 at 84, -41.7 at 392). Steps the block sampler does
not take keep the FP32 widening (the worker widens a BF16 block before the per-position loop), so the stock loop's
arithmetic never sees BF16. The target's verify logits are LOGITS_BF16's (``logits_bf16``).

Engagement: one install line per rank, then one "taken" line per row count, from the code doing the work.
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm.logger import logger

from . import gumbel_draft as _gumbel
from . import logits_widen as _widen
from . import vp_head as _vp_head

TAG = "[M3.1 DEP] DEP_LOGITS_BF16_DRAFT"
_LOGGED: set = set()


def _block_sampler_takes(worker) -> bool:
    """Whether the ancestral block sampler (DEP_GUMBEL_DRAFT) is installed, so a BF16 block reaches it."""
    from tensorrt_llm._torch.speculative import dspark as _dspark

    return (
        getattr(_dspark, "_ANCESTRAL_BLOCK_OVERRIDE", None) is _gumbel.draw_block
        and _gumbel.block_sampler() is not None
        and getattr(worker, "guided_decoder", None) is None
    )


def draft_head(worker, draft_model, hidden: torch.Tensor) -> Optional[torch.Tensor]:
    """The draft head override: the block rows' logits [rows, vocab] in BF16 when the block sampler reads them, else
    FP32 (``logits.float()`` bit for bit), or None (the stock logits processor runs)."""
    head = getattr(draft_model, "lm_head", None)
    if head is None or not _block_sampler_takes(worker):
        return None
    # DEP_VOCAB_PARALLEL_HEAD: bit for bit head(hidden) inside a decode graph whose target head took it.
    logits = _vp_head.logits(hidden, head, None, "draft")
    if logits is None:
        logits = head(hidden)
    if logits.dtype != torch.bfloat16:
        widened = _widen.widen(logits)
        return logits.float() if widened is None else widened
    if not logits.is_contiguous():
        logits = logits.contiguous()
    rows = int(logits.shape[0])
    if rows not in _LOGGED:
        _LOGGED.add(rows)
        logger.info(
            f"{TAG} taken: BF16 draft logits [{rows}, {int(logits.shape[1])}] to the block sampler"
        )
    return logits


def engagement() -> str:
    return "on (BF16 draft logits to the block sampler)"

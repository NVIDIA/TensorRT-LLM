# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer flashinfer/mla/_sparse_mla_sm120/cake_dsv41_mixed.py at d84335d8
# (https://github.com/flashinfer-ai/flashinfer, Apache-2.0; Copyright (c) 2026 by FlashInfer team):
# the split planner (cake_sparse_mla_sm120_dsv41_mixed_plan_splits) and the chunk count, trimmed to
# what this target runs: 16 query heads (one 16-head tile per CTA), SM120 discrete-memory cards
# (no GB10 unified-memory branch, token-major grids), dense rows (no per-token lengths, so no ragged
# cells), page size 1, the exact variant pinned by the caller (the manifest-driven dispatch tables
# are dropped). The fp32-partials fold render choice is from TRT-LLM's CSA2 Cake decode.
"""Launch plan of the Cake SM120 DeepSeek-V4.1 mixed-cache sparse-MLA decode (``native_ops``).

``cake_sparse_mla_dsv41_mixed_decode`` (csrc/cakeSparseMlaDsv41MixedOp.cpp) reads the CSA2 packed
pools in place: the 528-byte FP8 SWA rows and, on the dual (Full / Reindex / Reuse) layers, the
288-byte FP4 compressed rows. Every call writes fp32 split partials, merged by one fp32 merge launch.
The plan here is FlashInfer's for the same call (``_resolve_plan`` with the variant pinned), so the
split count, chunks per CTA and decode body match FlashInfer's launch at every token count.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import torch

HEADS = 16
HEAD_DIM = 512
MAIN_BYTES_PER_TOKEN = 528
EXTRA_BYTES_PER_TOKEN = 288
CANDIDATES_PER_CHUNK = 64  # main and compressed chunks alike
MAX_CHUNKS_PER_BLOCK = 16
MAX_SPLITS = 16

# Decode bodies (the op's ``decode_body``).
BODY_MAIN_DEFAULT = 0  # SWA cache only, exact variant `default`
BODY_DUAL_DEFAULT = 1  # SWA + compressed cache, exact variant `default`
BODY_DUAL_SA_PW_LQ_EL = 2  # SWA + compressed cache, exact variant `sa+pw+lq+el` (split calls only)
_VARIANTS = {
    BODY_MAIN_DEFAULT: "default",
    BODY_DUAL_DEFAULT: "default",
    BODY_DUAL_SA_PW_LQ_EL: "sa+pw+lq+el",
}

# (max count, body) buckets for dual calls: up to 16 tokens the `sa+pw+lq+el` fold render (faster
# there), above it the plain `default` body. Both write the same fp32 partials (exact renders).
_DUAL_FOLD_MAX_COUNT = 16


def num_chunks(topk: int, extra_topk: int = 0) -> int:
    """64-candidate chunks of one token (main chunks + compressed chunks): the bound on the splits."""
    main = -(-int(topk) // CANDIDATES_PER_CHUNK) if topk else 0
    extra = -(-int(extra_topk) // CANDIDATES_PER_CHUNK) if extra_topk else 0
    return main + extra


def plan_splits(
    num_tokens: int, topk: int, extra_topk: int, num_sms: int, max_splits: int = MAX_SPLITS
) -> tuple[int, int]:
    """``(num_splits, chunks_per_block)`` of one 16-head decode call on a discrete-memory SM120 card.

    FlashInfer's ``cake_sparse_mla_sm120_dsv41_mixed_plan_splits`` with ``num_heads=16``,
    ``head_tiles=1``, ``unified_memory=False``, ``ragged=False``: one chunk never splits; two
    chunks split in two while the unsplit grid is at most a tenth of the SMs; otherwise the fewest
    chunks per CTA whose split grid stays within ~1.15 waves, a full >= 8-chunk grid in the
    smallest of 1 / 2 / 3 splits that fills its waves to 90 %, and the measured overrides (two
    splits for 6 and >= 16 chunks on a quarter-to-half-SM grid, four for 10 chunks on a
    half-to-two-thirds-SM grid). ``chunks_per_block <= 16`` always holds.
    """
    num_sms = int(num_sms)
    if num_sms < 1:
        raise ValueError(f"num_sms must be positive, got {num_sms}")
    chunks = num_chunks(topk, extra_topk)
    if chunks < 1:
        raise ValueError("topk (or extra_topk) must select at least one candidate")
    min_splits = -(-chunks // MAX_CHUNKS_PER_BLOCK)
    if min_splits > max_splits:
        raise ValueError(
            f"{chunks} chunks need at least {min_splits} splits (at most {MAX_CHUNKS_PER_BLOCK} "
            f"chunks per block), max_splits={max_splits}"
        )
    base_ctas = int(num_tokens)  # 16 heads = one 16-head CTA per token
    splits = min_splits
    if chunks == 2 and max_splits > 1 and base_ctas * 10 <= num_sms:
        splits = 2
    if chunks > 2 and max_splits > 1:
        grid_cap = num_sms * 23 // 20
        chosen = None
        for cpb in range(1, MAX_CHUNKS_PER_BLOCK + 1):
            s = -(-chunks // cpb)
            if s < min_splits or s > max_splits:
                continue
            if base_ctas * s <= grid_cap:
                chosen = s
                break
        if chosen is not None:
            splits = chosen
        elif base_ctas >= num_sms and chunks >= 8:
            for s in (1, 2, 3):
                if max(splits, s) > max_splits:
                    break
                full_waves = -(-base_ctas * s // num_sms)
                if base_ctas * s * 10 >= 9 * num_sms * full_waves:
                    splits = max(splits, s)
                    break
        if (
            num_sms // 4 <= base_ctas <= num_sms // 2
            and (chunks == 6 or chunks >= 16)
            and min_splits <= 2 <= max_splits
        ):
            splits = 2
        elif num_sms // 2 < base_ctas <= num_sms * 2 // 3 and chunks == 10 and max_splits >= 4:
            splits = 4
    cpb = -(-chunks // splits)
    splits = -(-chunks // cpb)
    return splits, cpb


@dataclass(frozen=True)
class CakePlan:
    """One decode shape's launch: the decode body, its exact variant label and the split plan."""

    decode_body: int
    variant: str
    num_splits: int
    chunks_per_block: int


def plan(num_tokens: int, swa_width: int, main_width: int, num_sms: int) -> CakePlan:
    """The launch of one 16-head call: ``main_width == 0`` is a SWA-only layer (main-only body).

    Dual calls of at most 16 tokens take the `sa+pw+lq+el` fold render when they split (on any
    card with >= 140 SMs they always do); the fold is built only with fp32 partials, so an
    unsplit dual call keeps the `default` body.
    """
    splits, cpb = plan_splits(num_tokens, swa_width, main_width, num_sms)
    if main_width <= 0:
        body = BODY_MAIN_DEFAULT
    elif num_tokens <= _DUAL_FOLD_MAX_COUNT and splits > 1:
        body = BODY_DUAL_SA_PW_LQ_EL
    else:
        body = BODY_DUAL_DEFAULT
    return CakePlan(body, _VARIANTS[body], splits, cpb)


@functools.lru_cache(maxsize=None)
def num_sms(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


@functools.cache
def _native_ops():
    from ..native import native_ops

    return native_ops


def launch(
    q: torch.Tensor,
    swa_pool: torch.Tensor,
    swa_index: torch.Tensor,
    main_pool: torch.Tensor | None,
    main_index: torch.Tensor | None,
    sink: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    mid_out: torch.Tensor | None,
    mid_lse: torch.Tensor | None,
    plan_: CakePlan,
    scale: float,
    pdl: bool = True,
    merge_trigger_first: bool = False,
    body_trigger_entry: bool = False,
) -> None:
    """One decode launch (plus the fp32 merge when ``plan_.num_splits > 1``)."""
    split = plan_.num_splits > 1
    _native_ops().cake_sparse_mla_dsv41_mixed_decode(
        q,
        swa_pool,
        swa_index,
        main_pool,
        main_index,
        sink,
        out,
        lse,
        mid_out if split else None,
        mid_lse if split else None,
        plan_.decode_body,
        plan_.chunks_per_block,
        float(scale),
        bool(pdl),
        bool(merge_trigger_first),
        bool(body_trigger_entry),
    )


__all__ = [
    "BODY_DUAL_DEFAULT",
    "BODY_DUAL_SA_PW_LQ_EL",
    "BODY_MAIN_DEFAULT",
    "CakePlan",
    "HEADS",
    "launch",
    "num_chunks",
    "num_sms",
    "plan",
    "plan_splits",
]

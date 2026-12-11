# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sizes this target's kernels are chosen and sized by, derived from the engine's batch and token limits.

A decode step of this worker carries ``max_batch_size`` requests of ``1 + max_draft_len`` rows each on every rank, and
every per-step choice below follows from that row count:

* ``megamoe_rungs``: the MegaMoE launch buckets. Multiples of 16 up to 160 below the per-rank cap, the stock rungs
  below it, and the cap itself, so a step pads to the next 16 rows instead of to the cap. The ladder depends only on
  rank-identical limits, so every EP rank builds the same one (the in-kernel barrier needs that).
* ``lmhead_tp_max_rows``: the rows the vocab-parallel LM head's exchange buffers hold, at least 128 and at least a
  full decode step.
* The fixed row bounds of the decode kernels (producer lane split, NVFP4 norm launch shape, fused head) are constants
  of those kernels, kept here so the gates read one table.

Kept free of torch and of modeling imports so it is checked on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple

# The stock MegaMoE ladder on sm_100 / sm_103 (``TrtllmCutedslMegaMoeNvfp4Impl._resolve_maxt_buckets``).
STOCK_MEGAMOE_RUNGS: Tuple[int, ...] = (256, 1024, 4096)
# Decode rungs: every 16 rows up to 160.
DECODE_RUNG_STEP = 16
DECODE_RUNG_MAX = 160

# The vocab-parallel LM head: 4 ranks of one node share the head, with a buffer of at least this many rows.
LMHEAD_TP_RANKS = 4
LMHEAD_TP_MIN_ROWS = 128
LMHEAD_TP_TIMEOUT_MS = 600_000

# Steps of at most this many rows per rank take the decode kernels (norm hand-offs, GEMM pins, fused routing).
DECODE_MAX_ROWS = 256
# The decode producer: 32 lanes per head slot up to this many rows, 16 above.
PRODUCER_L32_MAX_ROWS = 64
# The NVFP4 pre-MoE norm runs one row per CTA up to this many rows and its row-block launch above.
NVFP4_NORM_ROW_LAUNCH_MAX_ROWS = 144
# The fused FP32-output LM head serves steps of at most this many rows.
FUSED_LMHEAD_MAX_ROWS = 128

# MegaMoE fc1 weight L2 prefetch: the first 32 MiB of the local fc1 weights (and the matching part of their scale
# factors), issued as one prefix in 64 KiB bulk prefetches.
MEGAMOE_L2_PREFETCH_MIB = 32
MEGAMOE_L2_PREFETCH_MODE = "prefix"
MEGAMOE_L2_PREFETCH_CHUNK = 65536


def megamoe_rungs(per_rank_cap: int) -> Tuple[int, ...]:
    """The MegaMoE bucket ladder for a per-rank cap of ``per_rank_cap`` rows: the decode rungs and the stock rungs
    below the cap, and the cap."""
    full = int(per_rank_cap)
    if full <= 0:
        full = STOCK_MEGAMOE_RUNGS[-1]
    decode = range(DECODE_RUNG_STEP, DECODE_RUNG_MAX + 1, DECODE_RUNG_STEP)
    rungs = {r for r in (*decode, *STOCK_MEGAMOE_RUNGS) if r < full}
    rungs.add(full)
    return tuple(sorted(rungs))


def lmhead_tp_max_rows(rows_per_rank: int) -> int:
    """The rows the vocab-parallel LM head's buffers hold for a decode step of ``rows_per_rank`` rows."""
    return max(LMHEAD_TP_MIN_ROWS, int(rows_per_rank))


@dataclass(frozen=True)
class DepLimits:
    """The engine limits of one deployment and the sizes derived from them."""

    max_batch_size: int
    max_draft_len: int
    max_num_tokens: int
    moe_max_num_tokens: int

    @property
    def rows_per_step(self) -> int:
        """The widest decode step's rows per rank: every request verifies its draft and one new token."""
        return self.max_batch_size * (1 + self.max_draft_len)

    @property
    def megamoe_per_rank_cap(self) -> int:
        """The per-rank cap MegaMoE sizes its top bucket by: min(moe_max_num_tokens, max_num_tokens)."""
        cap = self.moe_max_num_tokens
        if self.max_num_tokens > 0:
            cap = min(cap, self.max_num_tokens) if cap > 0 else self.max_num_tokens
        return cap

    @property
    def megamoe_rungs(self) -> Tuple[int, ...]:
        return megamoe_rungs(self.megamoe_per_rank_cap)

    @property
    def lmhead_tp_max_rows(self) -> int:
        return lmhead_tp_max_rows(self.rows_per_step)

    @classmethod
    def from_model_config(cls, model_config: Any) -> "DepLimits":
        """The limits a ``ModelConfig`` carries (``max_batch_size``, the speculative config's ``max_draft_len``,
        ``max_num_tokens`` and ``moe_max_num_tokens``)."""
        spec_config = getattr(model_config, "spec_config", None)
        max_num_tokens = int(getattr(model_config, "max_num_tokens", 0) or 0)
        return cls(
            max_batch_size=int(getattr(model_config, "max_batch_size", 0) or 0),
            max_draft_len=int(getattr(spec_config, "max_draft_len", 0) or 0),
            max_num_tokens=max_num_tokens,
            moe_max_num_tokens=int(
                getattr(model_config, "moe_max_num_tokens", 0) or max_num_tokens
            ),
        )

    def summary(self) -> str:
        return (
            f"max_batch_size {self.max_batch_size}, draft {self.max_draft_len}, "
            f"{self.rows_per_step} rows per rank per step; MegaMoE buckets {list(self.megamoe_rungs)}; "
            f"LM head exchange {self.lmhead_tp_max_rows} rows"
        )

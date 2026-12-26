# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MegaMoE kernel choices of the MiniMax-M3.1 sm_103 DEP4 context worker, as data.

Large prefill buckets use a tactic whose epilogue warps store FC2 tiles straight into the combine rows and whose FC1
and FC2 tiles interleave. Its MMA tile, cluster, K order and top-k reduce match the shared default, so outputs are
identical; only scheduling and FC2 data movement differ. This module needs no GPU, so its rules are testable on CPU.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence, Tuple

__all__ = [
    "EPILOGUE_HANDOFF_TOKEN_TILE",
    "PREFILL_TOKEN_BACK_MIN_TOKENS",
    "PREFILL_TOKEN_BACK_TACTIC",
    "epilogue_handoff_unfenced",
    "install_default_tactic",
    "prefill_default_tactic",
]

#: Smallest launch bucket (tokens per rank) that uses `PREFILL_TOKEN_BACK_TACTIC`.
PREFILL_TOKEN_BACK_MIN_TOKENS = 16384

#: In the op's tactic tuple order: (mma tiler MNK, cluster shape, fallback cluster, schedule policy, work-id mode,
#: token-back mode, bulk FC2 store, FC2 TMA stages, token-in flag batch, (FC1, FC2) epilogue flag batch, token-back
#: readiness granularity, combine dedup).
PREFILL_TOKEN_BACK_TACTIC: Tuple = (
    [256, 256, 256],
    [2, 1, 1],
    None,
    ("phase_interleave", 4),
    "atomic_counter",
    "epi_warps",
    True,
    1,
    1,
    (2, 4),
    "expert",
    False,
)

#: Token tile (MMA tile N) of the grouped tactics whose epilogue handoff is unfenced.
EPILOGUE_HANDOFF_TOKEN_TILE = 256


def prefill_default_tactic(num_tokens: int) -> Optional[Tuple]:
    """This ModelCore's tactic for a bucket of `num_tokens` per rank, or None for the shared default."""
    if num_tokens >= PREFILL_TOKEN_BACK_MIN_TOKENS:
        return PREFILL_TOKEN_BACK_TACTIC
    return None


def epilogue_handoff_unfenced(schedule_mode: str, mma_tiler_mnk: Sequence[int]) -> bool:
    """Whether a kernel with this schedule mode and MMA tiler uses the unfenced epilogue handoff."""
    return schedule_mode == "grouped" and int(mma_tiler_mnk[1]) == EPILOGUE_HANDOFF_TOKEN_TILE


_SHARED_DEFAULT_TACTIC: Optional[Callable[[int], Tuple]] = None


def _default_megamoe_tactic(num_tokens: int) -> Tuple:
    """The shared default tactic, overridden by `prefill_default_tactic` where it applies."""
    tactic = prefill_default_tactic(num_tokens)
    return _SHARED_DEFAULT_TACTIC(num_tokens) if tactic is None else tactic


def install_default_tactic() -> None:
    """Make the shared MegaMoE op take `prefill_default_tactic` for the process. Idempotent."""
    global _SHARED_DEFAULT_TACTIC
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as megamoe_op

    if megamoe_op.default_megamoe_tactic is _default_megamoe_tactic:
        return
    # MV2-EXCEPTION(kernel): replaces the shared op's default tactic for the process, so the workspace probe and
    # eager and compiled launches all see it; only this ModelCore runs MegaMoE layers in the process.
    _SHARED_DEFAULT_TACTIC = megamoe_op.default_megamoe_tactic
    megamoe_op.default_megamoe_tactic = _default_megamoe_tactic

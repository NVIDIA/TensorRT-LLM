# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in optimizations of the qwen3_5_27b_fp8__sm_120__tp4 target.

They reach the target through `LLM(model_kwargs={"sm120_tp4_options": {...}})`: the loader
copies `model_kwargs` onto the checkpoint config, where `route` reads this key. No shared
LLM-args field exists for them, so no other model or hardware sees them. Every option
defaults to off; `parse_options` rejects unknown keys and bad values instead of ignoring them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from typing import Any, Mapping, Optional

# The attribute `model_kwargs` sets on the checkpoint config.
OPTIONS_KEY = "sm120_tp4_options"

# Value-tile widths the Gated-DeltaNet replay kernel is verified for (head dims are 128).
REPLAY_VALUE_TILES = (32,)

# The reduced draft vocabulary is a list of token ids below this bound.
_MAX_DRAFT_VOCAB_ID = 1 << 24


@dataclass(frozen=True)
class Sm120Tp4Options:
    """Which optimizations the target enables. All default to off."""

    # Gated-DeltaNet replay value-tile width (bitwise identical to the default); None = default.
    replay_value_tile: Optional[int] = None
    # Split-K Triton kernel for the tiny in_proj_ba GEMM (<= 64 rows); not bit-identical. Selects the
    # unfused q/k/v/z and b/a projections (the fused in-projection has no separate b/a weight).
    ba_kernel: bool = False
    # Keep the FP8 q/k/v/z projection FP8 with fp32 block scales; lossy. Selects the unfused projections.
    keep_fp8_qkvz: bool = False
    # Host-memory all-reduce for <= host_allreduce_max_tokens rows; sums in rank order.
    host_allreduce: bool = False
    host_allreduce_max_tokens: int = 16
    host_allreduce_num_blocks: int = 32
    # JSON file with the token ids the drafter's lm_head (MTP head or DFlash drafter) is restricted
    # to; None = full vocab.
    draft_vocab_file: Optional[str] = None

    def __post_init__(self) -> None:
        if self.replay_value_tile is not None and self.replay_value_tile not in REPLAY_VALUE_TILES:
            raise ValueError(
                f"replay_value_tile={self.replay_value_tile!r}; verified widths are "
                f"{list(REPLAY_VALUE_TILES)}"
            )
        for name in ("ba_kernel", "keep_fp8_qkvz", "host_allreduce"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool, got {getattr(self, name)!r}")
        for name, high in (("host_allreduce_max_tokens", 64), ("host_allreduce_num_blocks", 64)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= high:
                raise ValueError(f"{name} must be an int in [1, {high}], got {value!r}")
        if self.draft_vocab_file is not None:
            if not isinstance(self.draft_vocab_file, str) or not self.draft_vocab_file:
                raise ValueError("draft_vocab_file must be a non-empty path string")
            if not os.path.isfile(self.draft_vocab_file):
                raise ValueError(f"draft_vocab_file {self.draft_vocab_file!r} does not exist")

    @property
    def any_enabled(self) -> bool:
        return self != Sm120Tp4Options()

    @property
    def fuse_projections(self) -> bool:
        """The default path fuses the Gated-DeltaNet in-projections into one GEMM. The fused weight has no
        separate b/a or FP8 q/k/v/z tensor, which `ba_kernel` and `keep_fp8_qkvz` need."""
        return not (self.keep_fp8_qkvz or self.ba_kernel)


def parse_options(raw: Any) -> Sm120Tp4Options:
    """Validate the `sm120_tp4_options` mapping. Raises `ValueError` on anything unexpected."""
    if isinstance(raw, Sm120Tp4Options):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError(f"{OPTIONS_KEY} must be a mapping, got {type(raw).__name__}")
    known = {f.name for f in fields(Sm120Tp4Options)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"unknown {OPTIONS_KEY} keys {unknown}; known keys are {sorted(known)}")
    return Sm120Tp4Options(**dict(raw))


def options_of(pretrained_config) -> Optional[Sm120Tp4Options]:
    """The options `model_kwargs` set on the checkpoint config, or None when not given."""
    raw = getattr(pretrained_config, OPTIONS_KEY, None)
    return None if raw is None else parse_options(raw)

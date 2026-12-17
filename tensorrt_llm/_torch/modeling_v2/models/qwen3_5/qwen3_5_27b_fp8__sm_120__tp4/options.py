# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optimizations of the qwen3_5_27b_fp8__sm_120__tp4 target and their defaults.

The target exists to run one model on one hardware target fast, so its optimizations are on by
default. Only `ba_kernel` and `reduced_draft_head` are off by default (the first changes the numerics, the
second restricts the draft vocabulary; both can lower the draft acceptance).
Every option can be set explicitly through `LLM(model_kwargs={"sm120_tp4_options": {...}})`:
the loader copies `model_kwargs` onto the checkpoint config, where `route` reads this key. No
shared LLM-args field exists for them, so no other model or hardware sees them.
`parse_options` rejects unknown keys and bad values instead of ignoring them.

A value the user set (in `Sm120Tp4Options.explicit`) and a value left at its default differ in
one way. An explicit option that the deployment cannot honor raises `ValueError`. A default
option that cannot run falls back to the non-optimized path with one warning (`resolve_options`
and `runtime_options.build_runtime`). A default never makes `route` decline a deployment, and
never fails a load.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields, replace
from typing import Any, Mapping, Optional

# The attribute `model_kwargs` sets on the checkpoint config.
OPTIONS_KEY = "sm120_tp4_options"

# Value-tile widths the Gated-DeltaNet replay kernel is verified for (head dims are 128).
REPLAY_VALUE_TILES = (32,)

# The reduced draft vocabulary is a list of token ids below this bound.
_MAX_DRAFT_VOCAB_ID = 1 << 24

# The reduced draft vocabulary used when the head is enabled without a draft_vocab_file: the lowest
# DEFAULT_DRAFT_VOCAB_SIZE token ids. Byte-level BPE
# gives the earliest merges (the most frequent pieces of the tokenizer's training text) the lowest ids,
# so this is a rule of the tokenizer alone.
DEFAULT_DRAFT_VOCAB_SIZE = 32768

# Block grid of the FP8 weights (128 x 128 block scales).
_FP8_BLOCK = 128


@dataclass(frozen=True)
class Sm120Tp4Options:
    """Which optimizations the target enables. All default to on, except `ba_kernel` and `reduced_draft_head`."""

    # Gated-DeltaNet replay value-tile width (bitwise identical to the untiled kernel); None = untiled.
    replay_value_tile: Optional[int] = 32
    # Split-K Triton kernel for the tiny in_proj_ba GEMM (<= 64 rows); not bit-identical and it can lower
    # the draft acceptance, so it is off by default. Selects the unfused q/k/v/z and b/a projections.
    ba_kernel: bool = False
    # Keep the FP8 q/k/v/z projection FP8 with fp32 block scales; lossy. Selects the unfused projections.
    keep_fp8_qkvz: bool = True
    # Host-memory all-reduce for <= host_allreduce_max_tokens rows; sums in rank order.
    host_allreduce: bool = True
    host_allreduce_max_tokens: int = 16
    host_allreduce_num_blocks: int = 32
    # Restrict the drafter's lm_head (MTP head or DFlash drafter) to a subset of the vocabulary. It applies
    # to MTP and DFlash only. Off by default: it can lower the draft acceptance, and a list derived from the
    # workload fits better than the generic one. The subset is `draft_vocab_file` when given, else the lowest
    # `draft_vocab_size` token ids.
    reduced_draft_head: bool = False
    draft_vocab_size: int = DEFAULT_DRAFT_VOCAB_SIZE
    # JSON file with the token ids of the subset; None = the lowest `draft_vocab_size` ids.
    draft_vocab_file: Optional[str] = None
    # The option names the user set. Not an option itself: it only separates "set" from "default".
    explicit: frozenset = field(default=frozenset(), compare=False)

    def __post_init__(self) -> None:
        if self.replay_value_tile is not None and self.replay_value_tile not in REPLAY_VALUE_TILES:
            raise ValueError(
                f"replay_value_tile={self.replay_value_tile!r}; verified widths are "
                f"{list(REPLAY_VALUE_TILES)}"
            )
        for name in ("ba_kernel", "keep_fp8_qkvz", "host_allreduce", "reduced_draft_head"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool, got {getattr(self, name)!r}")
        for name, high in (
            ("host_allreduce_max_tokens", 64),
            ("host_allreduce_num_blocks", 64),
            ("draft_vocab_size", _MAX_DRAFT_VOCAB_ID),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= high:
                raise ValueError(f"{name} must be an int in [1, {high}], got {value!r}")
        if self.draft_vocab_file is not None:
            if not isinstance(self.draft_vocab_file, str) or not self.draft_vocab_file:
                raise ValueError("draft_vocab_file must be a non-empty path string")
            if not os.path.isfile(self.draft_vocab_file):
                raise ValueError(f"draft_vocab_file {self.draft_vocab_file!r} does not exist")
            if not self.reduced_draft_head:
                raise ValueError("draft_vocab_file is set but reduced_draft_head is false")
        if not self.reduced_draft_head and "draft_vocab_size" in self.explicit:
            raise ValueError("draft_vocab_size is set but reduced_draft_head is false")

    def is_explicit(self, name: str) -> bool:
        """True when the user set the option (in any value)."""
        return name in self.explicit

    def explicit_on(self, name: str) -> bool:
        """True when the user switched the option on (or set a tile or a vocabulary for it)."""
        return self.is_explicit(name) and bool(getattr(self, name))

    @property
    def any_enabled(self) -> bool:
        """True when at least one optimization is on."""
        return bool(
            self.replay_value_tile
            or self.ba_kernel
            or self.keep_fp8_qkvz
            or self.host_allreduce
            or self.reduced_draft_head
        )

    @property
    def fuse_projections(self) -> bool:
        """The unoptimized path fuses the Gated-DeltaNet in-projections into one GEMM. The fused weight has no
        separate b/a or FP8 q/k/v/z tensor, which `ba_kernel` and `keep_fp8_qkvz` need."""
        return not (self.keep_fp8_qkvz or self.ba_kernel)

    def without(self, **off: Any) -> "Sm120Tp4Options":
        """A copy with the given fields replaced (used for the fallbacks of default options)."""
        return replace(self, **off)


def qkvz_fp8_layout_reason(dims) -> Optional[str]:
    """None when the checkpoint layout allows the FP8 q/k/v/z projection, else the reason it does not.

    The projection concatenates the per-rank q, k, v and z rows into one FP8 weight with 128 x 128 block
    scales, so every piece must start on the block grid."""
    for name, n in (("q/k", dims.lk), ("v/z", dims.lv)):
        if n % _FP8_BLOCK:
            return (
                f"the per-rank linear-attention {name} size {n} is not a multiple of {_FP8_BLOCK}"
            )
    return None


def draft_vocab_ids(options: Sm120Tp4Options, vocab_size: int) -> Optional[list[int]]:
    """The default draft vocabulary (the lowest ids), or None when a file supplies it."""
    if options.draft_vocab_file is not None:
        return None
    return list(range(min(options.draft_vocab_size, vocab_size)))


def resolve_options(
    options: Optional[Sm120Tp4Options], *, dims, sm_count: Optional[int]
) -> tuple[Sm120Tp4Options, list[str]]:
    """The options to run with, and one message per default option that cannot run here.

    ``options`` is None when the user set none. An explicit option is never changed here: the claim refuses
    it before the weights load. Only a default option that cannot run is turned off. ``sm_count`` is the GPU's
    SM count (None when unknown: the gate is skipped)."""
    options = options if options is not None else Sm120Tp4Options()
    messages: list[str] = []
    if options.keep_fp8_qkvz and not options.is_explicit("keep_fp8_qkvz"):
        reason = qkvz_fp8_layout_reason(dims)
        if reason is not None:
            options = options.without(keep_fp8_qkvz=False)
            messages.append(f"keep_fp8_qkvz is off: {reason}")
    if options.host_allreduce and not (
        options.is_explicit("host_allreduce") or options.is_explicit("host_allreduce_num_blocks")
    ):
        if sm_count is not None and options.host_allreduce_num_blocks > sm_count:
            options = options.without(host_allreduce=False)
            messages.append(
                f"host_allreduce is off: host_allreduce_num_blocks="
                f"{options.host_allreduce_num_blocks} exceeds the {sm_count} SMs of this GPU"
            )
    return options, messages


def parse_options(raw: Any) -> Sm120Tp4Options:
    """Validate the `sm120_tp4_options` mapping. Raises `ValueError` on anything unexpected."""
    if isinstance(raw, Sm120Tp4Options):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError(f"{OPTIONS_KEY} must be a mapping, got {type(raw).__name__}")
    known = {f.name for f in fields(Sm120Tp4Options) if f.name != "explicit"}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"unknown {OPTIONS_KEY} keys {unknown}; known keys are {sorted(known)}")
    return Sm120Tp4Options(**dict(raw), explicit=frozenset(raw))


def options_of(pretrained_config) -> Optional[Sm120Tp4Options]:
    """The options `model_kwargs` set on the checkpoint config, or None when not given."""
    raw = getattr(pretrained_config, OPTIONS_KEY, None)
    return None if raw is None else parse_options(raw)

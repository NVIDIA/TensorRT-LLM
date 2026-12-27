# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optimizations of the qwen3_5_27b_fp8__sm_120__tp4 target and their defaults.

The target exists to run one model on one hardware target fast, so its optimizations are on by
default. Only `ba_kernel` and `reduced_draft_head` are off by default (the first changes the numerics, the
second restricts the draft vocabulary; both can lower the draft acceptance).
The kernel settings that have one verified value are constants of this module, not options: the GDN replay
value tile, the row limit of the host all-reduce and its block count. The FP8 q/k/v/z projection is the only
projection the target has.

Like the other Modeling V2 targets, the target takes its options from environment variables. The name of an
option is its attribute name in upper case with the prefix `TRTLLM_QWEN36_`, for example
`TRTLLM_QWEN36_HOST_ALLREDUCE=0`. A variable that is not set, or empty, leaves the default. The target
reads the variables once, when the deployment is routed and when the model is built, never per step. Every
variable is read only when this target claims the deployment, so the variables have no effect on any other
model. `options_from_env` rejects an unknown `TRTLLM_QWEN36_` name and a bad value instead of ignoring it.

A value the user set (in `Sm120Tp4Options.explicit`) and a value left at its default differ in
one way. An explicit option that the deployment cannot honor raises `ValueError`. A default
option that cannot run is turned off with one warning that names it (`runtime_options.build_runtime`).
A default never makes `route` decline a deployment, and never fails a load.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from typing import Mapping, Optional

# Prefix of the environment variables of this target's options (see the module docstring).
ENV_PREFIX = "TRTLLM_QWEN36_"

# Value-tile width of the Gated-DeltaNet replay kernel (head dims are 128). The result is bitwise identical
# to the untiled kernel.
REPLAY_VALUE_TILE = 32

# The host all-reduce serves batches of up to this many rows; NCCL takes larger ones.
HOST_ALLREDUCE_MAX_TOKENS = 16

# Thread blocks of the host all-reduce kernel. All of them must be resident, so a GPU needs at least this
# many SMs.
HOST_ALLREDUCE_NUM_BLOCKS = 32

# The reduced draft vocabulary is a list of token ids below this bound.
_MAX_DRAFT_VOCAB_ID = 1 << 24

# The reduced draft vocabulary used when the head is enabled without a draft_vocab_file: the lowest
# DEFAULT_DRAFT_VOCAB_SIZE token ids. Byte-level BPE
# gives the earliest merges (the most frequent pieces of the tokenizer's training text) the lowest ids,
# so this is a rule of the tokenizer alone.
DEFAULT_DRAFT_VOCAB_SIZE = 32768


@dataclass(frozen=True)
class Sm120Tp4Options:
    """Which optimizations the target enables. All default to on, except `ba_kernel` and `reduced_draft_head`.

    Each field is one environment variable, `TRTLLM_QWEN36_<NAME>`. The comment of a field says why the
    switch exists, what its default is and when to change it.
    """

    # TRTLLM_QWEN36_BA_KERNEL. Split-K Triton kernel for the tiny in_proj_ba GEMM (<= 64 rows). It is not
    # bit-identical and it can lower the draft acceptance, so it is off by default. Switch it on to trade a
    # small change of the numerics for decode speed.
    ba_kernel: bool = False
    # TRTLLM_QWEN36_HOST_ALLREDUCE. Host-memory all-reduce for <= HOST_ALLREDUCE_MAX_TOKENS rows; sums in
    # rank order. On by default because it is faster than NCCL on PCIe-only GPUs. Switch it off to use NCCL
    # (for example on a node without nvcc, ninja or /dev/shm).
    host_allreduce: bool = True
    # TRTLLM_QWEN36_REDUCED_DRAFT_HEAD. Restrict the drafter's lm_head (MTP head or DFlash drafter) to a
    # subset of the vocabulary. It applies to MTP and DFlash only. Off by default: it can lower the draft
    # acceptance, and a list derived from the workload fits better than the generic one. The subset is
    # `draft_vocab_file` when given, else the lowest `draft_vocab_size` token ids.
    reduced_draft_head: bool = False
    # TRTLLM_QWEN36_DRAFT_VOCAB_SIZE.
    draft_vocab_size: int = DEFAULT_DRAFT_VOCAB_SIZE
    # TRTLLM_QWEN36_DRAFT_VOCAB_FILE. JSON file with the token ids of the subset.
    # None = the lowest `draft_vocab_size` ids.
    draft_vocab_file: Optional[str] = None
    # The option names the user set. Not an option itself: it only separates "set" from "default".
    explicit: frozenset = field(default=frozenset(), compare=False)

    def __post_init__(self) -> None:
        for name in ("ba_kernel", "host_allreduce", "reduced_draft_head"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{env_name(name)} must be 0 or 1, got {getattr(self, name)!r}")
        value = self.draft_vocab_size
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 1 <= value <= _MAX_DRAFT_VOCAB_ID
        ):
            raise ValueError(
                f"{env_name('draft_vocab_size')} must be an int in [1, {_MAX_DRAFT_VOCAB_ID}], got {value!r}"
            )
        if self.draft_vocab_file is not None:
            if not isinstance(self.draft_vocab_file, str) or not self.draft_vocab_file:
                raise ValueError(f"{env_name('draft_vocab_file')} must be a non-empty path")
            if not os.path.isfile(self.draft_vocab_file):
                raise ValueError(
                    f"{env_name('draft_vocab_file')}={self.draft_vocab_file!r} does not exist"
                )
            if not self.reduced_draft_head:
                raise ValueError(
                    f"{env_name('draft_vocab_file')} is set but {env_name('reduced_draft_head')} is not 1"
                )
        if self.draft_vocab_file is not None and "draft_vocab_size" in self.explicit:
            raise ValueError(
                f"{env_name('draft_vocab_size')} and {env_name('draft_vocab_file')} are both set; "
                "the file gives the subset, so the size has no effect"
            )
        if not self.reduced_draft_head and "draft_vocab_size" in self.explicit:
            raise ValueError(
                f"{env_name('draft_vocab_size')} is set but {env_name('reduced_draft_head')} is not 1"
            )

    def is_explicit(self, name: str) -> bool:
        """True when the user set the option (in any value)."""
        return name in self.explicit

    def explicit_on(self, name: str) -> bool:
        """True when the user switched the option on (or set a vocabulary for it)."""
        return self.is_explicit(name) and bool(getattr(self, name))


def draft_vocab_ids(options: Sm120Tp4Options, vocab_size: int) -> Optional[list[int]]:
    """The default draft vocabulary (the lowest ids), or None when a file supplies it."""
    if options.draft_vocab_file is not None:
        return None
    return list(range(min(options.draft_vocab_size, vocab_size)))


def env_name(option: str) -> str:
    """The environment variable of the option `option`."""
    return ENV_PREFIX + option.upper()


def _parse_value(option: str, text: str):
    variable = env_name(option)
    if option == "draft_vocab_size":
        try:
            return int(text)
        except ValueError:
            raise ValueError(f"{variable} must be an integer, got {text!r}") from None
    if option == "draft_vocab_file":
        return text
    if text not in ("0", "1"):
        raise ValueError(f"{variable} must be 0 or 1, got {text!r}")
    return text == "1"


def options_from_env(environ: Optional[Mapping[str, str]] = None) -> Sm120Tp4Options:
    """The options the environment sets, with the defaults for the rest.

    A variable that is not set, or empty, leaves the default. Raises `ValueError` for a `TRTLLM_QWEN36_`
    name that is no option, for a bad value and for an inconsistent combination.
    """
    env = os.environ if environ is None else environ
    names = [f.name for f in fields(Sm120Tp4Options) if f.name != "explicit"]
    variables = {env_name(name): name for name in names}
    unknown = sorted(k for k in env if k.startswith(ENV_PREFIX) and k not in variables)
    if unknown:
        raise ValueError(
            f"unknown option variable {unknown}; known variables are {sorted(variables)}"
        )
    raw = {}
    for variable, name in variables.items():
        text = env.get(variable)
        if text:
            raw[name] = _parse_value(name, text)
    return Sm120Tp4Options(**raw, explicit=frozenset(raw))

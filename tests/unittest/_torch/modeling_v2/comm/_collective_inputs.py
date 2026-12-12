# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic rank inputs used by the catalog and target-local collective tests."""

from typing import Sequence, Tuple

import torch


def gather_payload(
    rank: int,
    rows: int,
    seed: int,
    dtype: torch.dtype,
    trailing: Tuple[int, ...],
) -> torch.Tensor:
    """One rank's contribution: values distinct per (rank, seed), exact in dtype.

    Every rank can regenerate every other rank's payload — cuRAND is
    deterministic for a given (seed, shape, dtype) — which is what lets the
    reference below be arithmetic rather than a second collective. The float
    value sets are multiples of 1/8 (bounded at 2.0 for e4m3, which only
    represents that spacing below it), so a payload survives the dtype cast
    exactly and every assertion in this file can be bitwise.
    """
    gen = torch.Generator(device="cuda").manual_seed(seed * 977 + rank + 1)
    shape = (rows, *trailing)
    if dtype is torch.uint8:
        return torch.randint(0, 256, shape, generator=gen, device="cuda", dtype=torch.int32).to(
            torch.uint8
        )
    if dtype in (torch.int32, torch.int64):
        return torch.randint(
            -(2**20), 2**20, shape, generator=gen, device="cuda", dtype=torch.int64
        ).to(dtype)
    amp = 16 if dtype is torch.float8_e4m3fn else 120
    raw = torch.randint(-amp, amp + 1, shape, generator=gen, device="cuda", dtype=torch.int32)
    return (raw.float() / 8.0).to(dtype)


def scatter_block(
    rank: int,
    dest: int,
    rows: int,
    seed: int,
    dtype: torch.dtype,
    trailing: Tuple[int, ...],
    amp: int = 31,
) -> torch.Tensor:
    """The part of `rank`'s input that ends up on group position `dest`.

    Every rank's input is the concatenation of one block per destination, so a
    rank can regenerate exactly the WORLD blocks its own result is the sum of
    without materializing anybody's whole input — cuRAND is deterministic for a
    given (seed, shape, dtype). That is what lets the reference below be
    arithmetic rather than a second collective.

    The float value set is multiples of 1/8 with |x| <= amp/8. bf16, fp16 and
    fp32 all represent k/8 exactly for |k| <= 255, and a sum of WORLD of them
    reaches |k| <= 4 * 31 = 124, so **every partial sum is exact in every
    summation order**. That is what lets the assertions be bitwise despite the
    op summing in the input dtype (see check_reduction_is_deterministic_and_
    accumulates_in_the_input_dtype for what happens when they are not).
    """
    gen = torch.Generator(device="cuda").manual_seed((seed * 977 + rank) * 131 + dest + 1)
    shape = (rows, *trailing)
    if dtype in (torch.uint8, torch.int8, torch.int32, torch.int64):
        lo, hi = (0, 8) if dtype is torch.uint8 else (-15, 16)
        return torch.randint(lo, hi, shape, generator=gen, device="cuda", dtype=torch.int32).to(
            dtype
        )
    raw = torch.randint(-amp, amp + 1, shape, generator=gen, device="cuda", dtype=torch.int32)
    return (raw.float() / 8.0).to(dtype)


def scatter_input(
    rank: int,
    sizes: Sequence[int],
    seed: int,
    dtype: torch.dtype,
    trailing: Tuple[int, ...],
    amp: int = 31,
) -> torch.Tensor:
    """One rank's whole contribution: every destination's block, concatenated."""
    return torch.cat(
        [scatter_block(rank, d, n, seed, dtype, trailing, amp) for d, n in enumerate(sizes)],
        dim=0,
    )

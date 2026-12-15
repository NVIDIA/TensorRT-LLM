# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DSL-free host reference of the MegaMoE dispatch router's adaptive EPLB slot mapping.

The device implementation lives in
:class:`tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.communication.nvlink_domain.adaptive_route.AdaptiveRouteMixin`.
Keeping the host reference here avoids importing ``cutlass`` in plain-PyTorch op references and
CPU-only tests, and avoids carrying TRT-LLM host helpers inside the vendored ``cutedsl_megamoe``
tree.

The copy of a pick of expert ``e`` in token row ``t`` on EP rank ``r`` is chosen by
``p = (e * K_EXPERT + r * K_RANK + t * K_TOKEN) mod 2^32``: copy ``k`` takes the points in
``[c[k-1], c[k])`` of its expert's cumulative shares (``c[-1] = 0``; the last copy and a bound of
``2^32 - 1`` reach ``2^32``). Because ``K_TOKEN`` is odd, ``t`` bijects ``0 .. 2^32 - 1`` and each
copy receives its exact Q32 share, with ``0`` taking no pick and ``2^32 - 1`` taking every pick.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

K_EXPERT = 0x632BE5AB  # odd; adaptiveEplbKernels.cu kExpertMultiplier
K_RANK = 0x85EBCA6B  # odd; adaptiveEplbKernels.cu kRankMultiplier
K_TOKEN = 0x9E3779B9  # floor(2^32 / golden ratio), odd: consecutive rows spread far apart
_UINT32_MASK = 0xFFFFFFFF
_UINT32_TOP = 1 << 32

UnpackedRouteTable = tuple[list[int], list[int], list[int], list[int]]


def unpack_adaptive_route_table(
    packed: Sequence[int] | torch.Tensor, num_experts: int, num_slots: int
) -> UnpackedRouteTable:
    """``(counts, starts, slots, cumulative_shares)`` of a packed table row; shares as uint32."""
    e, s = int(num_experts), int(num_slots)
    row = packed.tolist() if isinstance(packed, torch.Tensor) else [int(v) for v in packed]
    return (
        [int(v) for v in row[:e]],
        [int(v) for v in row[e : 2 * e]],
        [int(v) for v in row[2 * e : 2 * e + s]],
        [int(v) & _UINT32_MASK for v in row[2 * e + s : 2 * e + 2 * s]],
    )


def adaptive_route_bound(value: int) -> int:
    """A cumulative share as the router compares it: ``2^32 - 1`` ends the range (``2^32``)."""
    return _UINT32_TOP if value == _UINT32_MASK else value


def adaptive_route_point(expert: int, token: int, ep_rank: int) -> int:
    """Deterministic uint32 hash point of ``(expert, token, ep_rank)``."""
    return (expert * K_EXPERT + ep_rank * K_RANK + token * K_TOKEN) & _UINT32_MASK


def adaptive_route_copy_of(p: int, copies: int, cumulative: Sequence[int]) -> int:
    """The copy (``0 .. copies - 1``) that takes point ``p``: the first whose bound exceeds it."""
    k = 0
    while k < copies - 1 and p >= adaptive_route_bound(cumulative[k]):
        k += 1
    return k


def adaptive_route_slot(
    expert: int,
    token: int,
    ep_rank: int,
    tables: tuple[Sequence[int], Sequence[int], Sequence[int], Sequence[int]],
    num_experts: int,
    num_slots: int,
) -> int:
    """The slot of one pick, or -1 for an id outside the experts or a malformed table entry."""
    counts, starts, slots, cumulative = tables
    if not 0 <= expert < num_experts:
        return -1
    copies, start = counts[expert], starts[expert]
    if copies <= 0 or start < 0 or start + copies > num_slots:
        return -1
    if copies == 1:
        return slots[start]
    k = adaptive_route_copy_of(
        adaptive_route_point(expert, token, ep_rank), copies, cumulative[start : start + copies]
    )
    return slots[start + k]


def slots_of(
    ids: torch.Tensor | Sequence[Sequence[int]],
    ep_rank: int,
    packed: torch.Tensor | Sequence[int],
    num_experts: int,
    num_slots: int,
) -> torch.Tensor | list[list[int]]:
    """``[rows, top_k]`` slots of ``ids`` expert picks (row index = token row of the bucket).

    Returns a tensor on ``ids.device`` when ``ids`` is a ``torch.Tensor`` (preserving int32 / int64
    dtype, else int32), and a nested Python list otherwise.
    """
    if isinstance(ids, torch.Tensor):
        e, s = int(num_experts), int(num_slots)
        out_dtype = ids.dtype if ids.dtype in (torch.int32, torch.int64) else torch.int32
        experts = ids.to(torch.int64)
        if experts.numel() == 0:
            return torch.empty_like(experts, dtype=out_dtype)
        table = (
            packed.to(device=ids.device, dtype=torch.int64)
            if isinstance(packed, torch.Tensor)
            else torch.tensor([int(v) for v in packed], device=ids.device, dtype=torch.int64)
        )
        counts, starts = table[:e], table[e : 2 * e]
        slot_ids = table[2 * e : 2 * e + s]
        raw_bounds = table[2 * e + s : 2 * e + 2 * s] & _UINT32_MASK
        bounds = torch.where(raw_bounds == _UINT32_MASK, _UINT32_TOP, raw_bounds)
        in_range = (experts >= 0) & (experts < e)
        safe_e = torch.where(in_range, experts, 0)
        copies, start = counts[safe_e], starts[safe_e]
        valid = in_range & (copies > 0) & (copies <= s) & (start >= 0) & (start <= s - copies)
        safe_copies = torch.where(valid, copies, 1)
        safe_start = torch.where(valid, start, 0)
        tokens = torch.arange(experts.shape[0], device=ids.device, dtype=torch.int64).unsqueeze(1)
        rank_term = (int(ep_rank) * K_RANK) & _UINT32_MASK
        pts = (safe_e * K_EXPERT + rank_term + tokens * K_TOKEN) & _UINT32_MASK
        k = torch.zeros_like(safe_e)
        searching = safe_copies > 1
        for _ in range(max(0, int(safe_copies.max().item()) - 1)):
            idx = torch.where(searching, safe_start + k, 0)
            advance = searching & (pts >= bounds[idx])
            k = torch.where(advance, k + 1, k)
            searching = advance & (k < safe_copies - 1)
        return torch.where(valid, slot_ids[safe_start + k], -1).to(out_dtype)
    tables = unpack_adaptive_route_table(packed, num_experts, num_slots)
    return [
        [adaptive_route_slot(int(e), t, ep_rank, tables, num_experts, num_slots) for e in row]
        for t, row in enumerate(ids)
    ]


__all__ = [
    "K_EXPERT",
    "K_RANK",
    "K_TOKEN",
    "UnpackedRouteTable",
    "adaptive_route_bound",
    "adaptive_route_copy_of",
    "adaptive_route_point",
    "adaptive_route_slot",
    "slots_of",
    "unpack_adaptive_route_table",
]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PyTorch references of the ported indexer ops (tests and checks; not on the serving path).

``decode_rows``: packed CSA2 index rows -> BF16, czie's packed-row decode (``bf16(e2m1 * 2^(byte - 127))``,
byte 0 -> scale 0). ``scores``: czie's ``index_scores`` roundings over per-row keys. ``select``: the exact radix
top-k rule (every key above the k-th largest, then the lowest-index ties) with the CSA2 output contract.
"""

from __future__ import annotations

from typing import Optional

import torch

_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
NEG_KEY = 0x007F


def decode_rows(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """uint8/int8 [..., 64] E2M1 codes (element 2j low nibble of byte j) + UE8M0 uint8 [..., 4] -> BF16 [..., 128]."""
    codes = codes.view(torch.uint8)
    nib = torch.stack((codes & 0xF, codes >> 4), dim=-1).flatten(-2).long()
    values = _E2M1.to(codes.device)[nib]
    s = (scale.view(torch.uint8).to(torch.int32) << 23).view(torch.float32)
    return (values * s.repeat_interleave(32, dim=-1)).to(torch.bfloat16)


def slots(
    table: torch.Tensor,
    requests: torch.Tensor,
    page_size: int,
    max_positions: int,
    capacity: int,
    positions: torch.Tensor,
) -> torch.Tensor:
    """int64 index-row slots of logical ``positions`` [rows, W] of ``requests`` [rows]; -1 where unbacked
    (``IndexKeyGatherKernel``'s mapping)."""
    positions = positions.long()
    requests = requests.long()[:, None].expand_as(positions)
    column = positions.clamp_min(0) // page_size
    rows, cols = table.shape
    valid = (positions >= 0) & (positions < max_positions) & (column < cols) & (requests >= 0) & (requests < rows)
    physical = table.long()[requests.clamp(0, max(rows - 1, 0)), column.clamp(0, max(cols - 1, 0))]
    slot = physical * page_size + positions.clamp_min(0) - column * page_size
    valid &= (physical >= 0) & (slot < capacity)
    return torch.where(valid, slot, -1)


def read_rows(pages: torch.Tensor, slot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(codes uint8 [..., 64], scale bytes uint8 [..., 4]) of index rows ``slot`` in ``[P, 64, 1, 68]`` pages
    (64 x 64 code bytes then 64 x 4 scale bytes per page); zero where ``slot < 0``."""
    page_bytes = pages.stride(0)
    flat = pages.as_strided((pages.shape[0] * page_bytes,), (1,), pages.storage_offset())
    safe = slot.clamp_min(0)
    page, row = safe // 64, safe % 64
    base = page * page_bytes
    data = flat[(base + row * 64)[..., None] + torch.arange(64, device=pages.device)]
    scale = flat[(base + 64 * 64 + row * 4)[..., None] + torch.arange(4, device=pages.device)]
    valid = (slot >= 0)[..., None]
    return torch.where(valid, data, 0), torch.where(valid, scale, 0)


def scores(q: torch.Tensor, keys: torch.Tensor, weights: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """czie ``index_scores_batched``: q [m, H, D] BF16, keys [m, W, D] BF16 (row r's own keys), weights [m, H]
    -> BF16 [m, W], -inf where ``valid`` is False. Dots in FP64 rounded once to FP32 (exact products; equal to
    any FP32 summation order whenever the exact sum fits FP32)."""
    acc = torch.zeros(keys.shape[:2], dtype=torch.float32, device=q.device)
    kd = keys.double()
    for h in range(q.shape[1]):
        s = torch.einsum("md,mwd->mw", q[:, h].double(), kd).float().to(torch.bfloat16).relu()
        acc += (s.float() * weights[:, h : h + 1].float()).to(torch.bfloat16).float()
    return torch.where(valid, acc, float("-inf")).to(torch.bfloat16)


def radix_keys(score: torch.Tensor) -> torch.Tensor:
    bits = score.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    key = torch.where((bits & 0x8000) != 0, bits ^ 0xFFFF, bits ^ 0x8000)
    return torch.where((bits & 0x7FFF) > 0x7F80, 0xFFFF, key)


def select(
    score: torch.Tensor,
    k: int,
    positions: Optional[torch.Tensor] = None,
    pos_row0: int = 0,
    lens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """int32 [m, k]: ascending selected columns (mapped through ``positions`` rows ``min(pos_row0 + r, P - 1)``),
    selected -inf entries as a -1 tail."""
    m, c = score.shape
    key = radix_keys(score)
    if lens is not None:
        key = torch.where(torch.arange(c, device=score.device) >= lens.reshape(m, 1), NEG_KEY, key)
    top = torch.sort(key, dim=1, descending=True, stable=True).indices[:, :k]
    columns = top.sort(dim=1).values
    finite = key.gather(1, columns) != NEG_KEY
    if positions is not None:
        rows = (torch.arange(m, device=score.device) + pos_row0).clamp_max(positions.shape[0] - 1)
        values = positions[rows].long().gather(1, columns)
    else:
        values = columns
    order = torch.where(finite, 0, 1) * k + torch.arange(k, device=score.device)
    perm = order.argsort(dim=1)
    values = values.gather(1, perm)
    finite = finite.gather(1, perm)
    return torch.where(finite, values, -1).to(torch.int32)


def paged_decode(
    q_data: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    pages: torch.Tensor,
    table: torch.Tensor,
    requests: torch.Tensor,
    visible: torch.Tensor,
    page_size: int,
    max_positions: int,
    width: int,
    batch_rows: torch.Tensor,
    top_k: int,
    positions: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(BF16 scores [m, width], int32 indices [m, top_k]) of batch rows ``batch_rows`` (the decode reference)."""
    rows = batch_rows.long()
    count, heads = q_data.shape[0], q_data.shape[1]
    q = decode_rows(q_data, q_scale.reshape(count, heads, 4))[rows]
    columns = torch.arange(width, device=q_data.device)[None, :].expand(rows.shape[0], -1)
    logical = positions[rows].long() if positions is not None else columns
    slot = slots(table, requests[rows], page_size, max_positions, pages.shape[0] * 64, logical)
    codes, scale = read_rows(pages, slot)
    keys = decode_rows(codes, scale)
    valid = (slot >= 0) & (logical < visible[rows].long()[:, None])
    s = scores(q, keys, weights[rows], valid)
    return s, select(s, top_k, positions[rows].int() if positions is not None else None)


def prefill_shared(
    q_data: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    k_data: torch.Tensor,
    k_scale: torch.Tensor,
    shared_positions: torch.Tensor,
    visible: torch.Tensor,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(BF16 scores [n, C], int32 indices [n, top_k]) of queries against one gathered key prefix."""
    n, heads = q_data.shape[0], q_data.shape[1]
    q = decode_rows(q_data, q_scale.reshape(n, heads, 4))
    keys = decode_rows(k_data, k_scale.contiguous().view(torch.uint8).reshape(-1, 4))
    lp = shared_positions.long()[None, :]
    valid = (lp >= 0) & (lp < visible.long()[:, None])
    s = scores(q, keys[None].expand(n, -1, -1), weights, valid)
    return s, select(s, top_k)

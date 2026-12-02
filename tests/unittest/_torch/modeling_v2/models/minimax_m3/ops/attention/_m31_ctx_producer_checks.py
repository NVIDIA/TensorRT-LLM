# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared checks of the M3.1 context ModelCores' horizontal-producer tests (``ops/attention/m31_ctx_nvfp4_producer``,
``m31_ctx_fp8_qkv_insert``): inputs at a cell's heads (``spec["heads"]`` = query, KV, index heads per rank; the packed
row adds the replicated index-K head: 77 x 128 at dep2ctx's 64 / 4 / 4, 39 x 128 at tp2ctx's 32 / 2 / 2) and the
comparisons of the FP8 outputs and the cache rows with the fp32 reference, vectorized over the tokens."""

import torch

D, ROTARY, PAGE = 128, 64, 128
MAX_POSITIONS = 16384
EPS = 1e-6
FP4_BLOCK = 16
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def inputs(tokens: int, pages: int, seed: int, heads: tuple):
    """(packed bf16 rows, unique slots, the four norm weights, the RoPE table, the positions) at ``heads`` = (query,
    KV, index heads)."""
    heads_q, heads_kv, heads_index = heads
    packed_heads = heads_q + 2 * heads_kv + heads_index + 1
    g = torch.Generator(device="cuda").manual_seed(seed)
    packed = torch.randn(tokens, packed_heads * D, device="cuda", generator=g).bfloat16()
    slots = torch.randperm(pages * PAGE, device="cuda", generator=g)[:tokens].int()
    weights = [(torch.randn(D, device="cuda", generator=g) * 0.3).bfloat16() for _ in range(4)]
    rotary = torch.randn(MAX_POSITIONS, 2, ROTARY // 2, device="cuda", generator=g)
    positions = torch.randint(
        0, MAX_POSITIONS, (tokens,), device="cuda", dtype=torch.int32, generator=g
    )
    return packed, slots, weights, rotary, positions


def within_fp8(out: torch.Tensor, ref: torch.Tensor, name: str) -> None:
    """One E4M3 step (3 mantissa bits) of the value, or its smallest subnormal step."""
    err = (out.float() - ref).abs()
    assert bool((err <= ref.abs() * 2.0**-3 + 2.0**-9).all()), (name, float(err.max()))


def decode_nvfp4(data: torch.Tensor, scales: torch.Tensor, quant_scale: float) -> torch.Tensor:
    """fp32 [..., 128] of packed E2M1 rows [..., 64] (low nibble first) and their 8 E4M3 block scales [..., 8]."""
    table = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=data.device)
    nib = torch.stack([data & 0xF, data >> 4], dim=-1).flatten(-2).long()
    vals = table[nib & 7] * torch.where(nib >= 8, -1.0, 1.0)
    s = scales.view(torch.float8_e4m3fn).float() / quant_scale
    return vals * s.repeat_interleave(FP4_BLOCK, dim=-1)


def nvfp4_rows(kv_data: torch.Tensor, kv_scale: torch.Tensor, slots: torch.Tensor, plane: int):
    """(data [T, kv, 64], scales [T, kv, 8]) of each token's slot in one plane (K row-major, V in the 4-token
    swizzle of the page's [128 * 8] scale plane)."""
    page, within = slots.long() // PAGE, slots.long() % PAGE
    data = kv_data[page, plane].permute(0, 2, 1, 3)[
        torch.arange(slots.numel(), device=slots.device), within
    ]
    flat = kv_scale[page, plane].reshape(slots.numel(), kv_scale.shape[2], PAGE * 8)
    cols = torch.arange(8, device=slots.device)
    if plane == 0:
        idx = within[:, None] * 8 + cols
    else:
        idx = (within[:, None] // 4) * 32 + cols * 4 + within[:, None] % 4
    scales = torch.gather(flat, 2, idx[:, None, :].expand(-1, flat.shape[1], -1))
    return data, scales


def check_nvfp4_rows(dq: torch.Tensor, ref: torch.Tensor, quant_scale: float, name: str) -> None:
    """Round to nearest E2M1 under the block's E4M3-rounded scale: at most half the widest E2M1 step (one unit), plus
    the clipping at 6 units when the scale rounded down; a scale that underflows E4M3 zeroes the block. A slack of one
    E4M3 step covers the kernel's approximate reciprocals."""
    r = ref.bfloat16().float()
    blocks = r.reshape(*r.shape[:-1], -1, FP4_BLOCK)
    amax = blocks.abs().amax(dim=-1)
    unit = (quant_scale * amax / 6.0).to(torch.float8_e4m3fn).float() / quant_scale
    bound = torch.where(unit > 0, 1.15 * unit + (amax - 6.0 * unit / 1.15).clamp_min(0.0), amax)
    bound = bound.repeat_interleave(FP4_BLOCK, dim=-1) + 1e-12
    assert bool(((dq - r).abs() <= bound).all()), (name, float((dq - r).abs().max()))

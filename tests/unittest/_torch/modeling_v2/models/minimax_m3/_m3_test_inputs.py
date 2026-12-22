# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared deterministic inputs and unchanged numerical oracles for M3 tests."""

import zlib

import torch

from tensorrt_llm._torch.speculative import block_verification


def seed_of(why: str) -> int:
    return zlib.crc32(why.encode()) % 2**31


def gen(seed: int) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(seed)


def num_sms() -> int:
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


def randn(shape, g: torch.Generator, std: float = 1.0, dtype=torch.bfloat16) -> torch.Tensor:
    return (torch.randn(shape, generator=g, device="cuda") * std).to(dtype)


def assert_bf16_close(out: torch.Tensor, ref: torch.Tensor, max_frac: float = 1e-3) -> None:
    """At most one bf16 ulp per element, and only on a ``max_frac`` share of the elements.

    Kernel and reference compute the same fp32 expression and round once; they differ only where a different
    summation order (or rsqrtf) puts the fp32 value on the other side of a bf16 rounding boundary.
    """
    assert out.shape == ref.shape and out.dtype == ref.dtype == torch.bfloat16
    o, r = out.float(), ref.float()
    ulp = torch.ldexp(torch.ones_like(r), torch.frexp(r).exponent - 8)
    ulp = torch.where(r == 0, torch.full_like(r, 2.0**-133), ulp)
    diff = (o - r).abs()
    assert bool((diff <= ulp * 1.0001).all()), f"max |diff| / ulp = {(diff / ulp).max().item():.2f}"
    frac = (diff > 0).float().mean().item()
    assert frac <= max_frac, f"{frac:.2e} of the elements moved by one ulp (allowed {max_frac})"


def craft_drafts(tokens: torch.Tensor, nreq: int, d: int) -> torch.Tensor:
    """Drafts matching request b's verify tokens for its first (b + 2) % (d + 1) positions and differing from
    there on, so the acceptance counts vary across requests."""
    t = tokens.view(nreq, d + 1)[:, :d].clone()
    for b in range(nreq):
        n = (b + 2) % (d + 1)
        t[b, n:] += 1
    return t.contiguous()


def f32(x: float) -> float:
    """``x`` rounded to FP32."""
    return torch.tensor(x, dtype=torch.float32).item()


def select_token_major_ref(
    scores: torch.Tensor, row_n: torch.Tensor, rows_per_head: int, heads: int
) -> torch.Tensor:
    """MSA's forced-tail top-16 block select, token-major [rows_per_head, heads, 16], on the CPU. Row r is
    (head r // R, row r % R). A row of n <= 16 columns selects 0..n-1 and pads with -1. A longer row always selects
    column n - 1 and ranks the other n - 1: each score is quantized to 16 bits over the row's [min, max] (the FP32
    FMA evaluated in float64 and rounded once), and a quantized tie goes to the lower column. The 16 ids are written
    ascending."""
    out = torch.full((rows_per_head, heads, 16), -1, dtype=torch.int32)
    scores = scores.cpu()
    for r, n in enumerate(row_n.tolist()):
        dst = out[r % rows_per_head, r // rows_per_head]
        if n <= 16:
            dst[:n] = torch.arange(n, dtype=torch.int32)
            continue
        nvm = n - 1
        v = scores[r, :nvm]
        lo, hi = v.min().item(), v.max().item()
        scale = f32(65534.0 / f32(hi - lo)) if hi > lo else 0.0
        bias = f32(-lo * scale + 1.5)
        q = (v.double() * scale + bias).float().clamp(max=65535.0).to(torch.int64)
        ids = torch.arange(nvm, dtype=torch.int64)
        keys = q * 65536 + (65535 - ids)
        picked = 65535 - (torch.topk(keys, 15).values & 0xFFFF)
        dst[:] = torch.sort(torch.cat([picked, torch.tensor([nvm])])).values.to(torch.int32)
    return out


def select_token_major_case(cols: int, outlier: str):
    """Inputs of the token-major select on 4 heads of 4 rows: ``(scores, row_n, rows_per_head, heads)``.

    The scores have exact ties, and scores a fraction of one quantization step apart, which tie once quantized. The
    rows hold 1, 5, 16 and 17 columns, ``cols`` columns, and random lengths in between; each row's forced last column
    has the row's lowest score. ``outlier`` "ranked" puts a score of 1e6 in a ranked column, and "last" puts it at
    column ``cols - 1`` (forced on the full-width rows, past the end of the others): with the range that wide, the
    16-bit key decides most of the ranking."""
    rows_per_head, heads = 4, 4
    rows = rows_per_head * heads
    g = torch.Generator(device="cuda").manual_seed(cols)
    scores = torch.randn(rows, cols, generator=g, device="cuda")
    scores[:, ::7] = scores[:, :1]
    scores[:, 3::11] = scores[:, 1:2] + 1e-7
    scores[:, 5::11] = scores[:, 1:2]
    row_n = torch.randint(18, cols + 1, (rows,), generator=g, device="cuda", dtype=torch.int32)
    row_n[0], row_n[5], row_n[6], row_n[10], row_n[11], row_n[15] = 5, 16, 17, 1, cols, cols
    for r, n in enumerate(row_n.tolist()):
        scores[r, n - 1] = -1e4
    if outlier == "ranked":
        scores[:, 2] = 1e6
    elif outlier == "last":
        scores[:, cols - 1] = 1e6
    return scores, row_n, rows_per_head, heads


def stock_look_ahead_masses(
    tokens: torch.Tensor, rows: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """The look-ahead masses stock `block_acceptance_thresholds` computes for its thresholds, in its lines:
    `(p_{j+1} * w_j - q_{j+1}).clamp_min(0).sum(-1)` on a fresh [B, V] tensor per position j = 0..K-2."""
    log_w, _ = block_verification.block_acceptance_thresholds(tokens, rows, target)
    w = log_w.exp()
    batch, num_drafts = tokens.shape
    out = torch.empty((num_drafts - 1, batch), dtype=torch.float32, device=target.device)
    for j in range(num_drafts - 1):
        residual = target[:, j + 1].float() * w[:, j : j + 1]
        out[j] = residual.sub_(rows[:, j + 1].float()).clamp_min_(0.0).sum(-1)
    return out

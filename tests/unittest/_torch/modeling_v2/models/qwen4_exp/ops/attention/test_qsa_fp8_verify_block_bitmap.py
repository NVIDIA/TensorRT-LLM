# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bitwise parity and launch-plan tests for block-bitmap & split-plan opts in
`qsa_paged_sparse_gqa_fp8_verify`."""

import math

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention import (
    qsa_paged_sparse_gqa_fp8_verify as mod,
)

TPB = 32
KV = 2
D = 256
HQ = 24
BTW = 8190
CR = 4
TOPK = 2048
WIDTH = TOPK + CR - 1


def _requires_sm103():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("SM103 GPU required for fp8 sparse GQA verify grouped kernel")


@pytest.mark.cpu_only
def test_split_plan_wave_bands(monkeypatch):
    # Default off: TWO_WAVE_SPLITS = 2 for units in (76..152] on 152 SMs
    monkeypatch.setenv("TRTLLM_QWEN4_EXP_DP_GQA_SPLIT_PLAN", "0")
    assert mod.plan_splits(40, 2, WIDTH, 152) == 2
    assert mod.plan_splits(48, 2, WIDTH, 152) == 2
    assert mod.plan_splits(64, 2, WIDTH, 152) == 2

    # Opt-in on: 3*units <= 2*num_sms -> 3 splits (2 full waves); else -> 1 split (1 wave, no merge)
    monkeypatch.setenv("TRTLLM_QWEN4_EXP_DP_GQA_SPLIT_PLAN", "1")
    assert mod.plan_splits(32, 2, WIDTH, 152) == 2  # 64 units -> 128 CTAs (1 wave)
    assert mod.plan_splits(40, 2, WIDTH, 152) == 3  # 80 units -> 240 <= 304 CTAs (2 waves)
    assert mod.plan_splits(48, 2, WIDTH, 152) == 3  # 96 units -> 288 <= 304 CTAs (2 waves)
    assert mod.plan_splits(50, 2, WIDTH, 152) == 3  # 100 units -> 300 <= 304 CTAs (2 waves)
    assert mod.plan_splits(51, 2, WIDTH, 152) == 1  # 102 units -> 102 CTAs (1 wave, no merge)
    assert mod.plan_splits(64, 2, WIDTH, 152) == 1  # 128 units -> 128 CTAs (1 wave, no merge)


@pytest.mark.parametrize("conc", [8, 16, 48])
def test_block_bitmap_bitwise_parity(monkeypatch, conc):
    _requires_sm103()
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(conc + 7)
    # Mix full groups + causal tails of lengths 0, 1, 2, 3; include pos >= 180224 to exercise n_rounds == 2
    pos = torch.randint(60000, 210000, (conc,), generator=g, device=dev)
    pos[0] = 196000
    positions = (pos[:, None] + torch.arange(4, device=dev)[None, :]).flatten()
    req = torch.arange(conc, device=dev, dtype=torch.int32).repeat_interleave(4)
    mapped = [math.ceil((int(x) + 4) / TPB) for x in pos.tolist()]
    total_pages = sum(mapped) + 7
    raw = torch.randint(
        0, 256, (total_pages, 2, KV, TPB, D), generator=g, device=dev, dtype=torch.uint8
    )
    raw = torch.where((raw & 0x7F) == 0x7F, raw - 1, raw)
    pool = raw.view(torch.float8_e4m3fn)
    bt = torch.full((conc, BTW), -1, dtype=torch.int32, device=dev)
    cur = 0
    for r, m in enumerate(mapped):
        bt[r, :m] = torch.arange(cur, cur + m, dtype=torch.int32, device=dev)
        cur += m

    rows = 4 * conc
    block_topk = TOPK // CR
    visible = positions.long() + 1
    available = visible // CR
    taken = available.clamp(max=block_topk)
    max_avail = int(available.max().item())
    base = torch.rand(conc, max_avail, generator=g, device=dev)
    scores = base[req.long()] + 0.05 * torch.randn(rows, max_avail, generator=g, device=dev)
    b_ids = torch.arange(max_avail, device=dev)[None, :]
    scores = torch.where(b_ids < available[:, None], scores, -torch.inf)
    top = scores.topk(block_topk, dim=1).indices.sort(dim=1).values
    col = torch.arange(WIDTH, device=dev)[None, :]
    of_col = (col // CR).clamp(max=block_topk - 1).expand(rows, -1)
    body = torch.gather(top, 1, of_col) * CR + col % CR
    in_body = col < (taken * CR)[:, None]
    tail_col = col - (taken * CR)[:, None]
    tail = (available * CR)[:, None] + tail_col
    in_tail = ~in_body & (tail_col >= 0) & (tail < visible[:, None])
    sel = torch.where(in_body, body, torch.where(in_tail, tail, torch.full_like(body, -1))).to(
        torch.int32
    )

    q = torch.randn(rows, HQ, D, generator=g, device=dev, dtype=torch.bfloat16)
    gate = torch.randn(rows, HQ * D, generator=g, device=dev, dtype=torch.bfloat16)

    monkeypatch.setenv("TRTLLM_QWEN4_EXP_DP_GQA_BLOCK_BITMAP", "0")
    monkeypatch.setenv("TRTLLM_QWEN4_EXP_DP_GQA_SPLIT_PLAN", "0")
    o_ref = mod.fp8_sparse_gqa_verify_grouped(
        q,
        pool[:, 0],
        pool[:, 1],
        bt,
        sel,
        req,
        TPB,
        D**-0.5,
        4,
        output_gate=gate,
        pdl=True,
        splits=None,
        min_groups=2,
        union_checked=True,
    )
    monkeypatch.setenv("TRTLLM_QWEN4_EXP_DP_GQA_BLOCK_BITMAP", "1")
    seen_kernels = []
    orig_init = mod._VerifyKernel.__init__

    def _spy_init(self, *a, **kw):
        orig_init(self, *a, **kw)
        seen_kernels.append((self.block_bm, getattr(self, "bm_rounds", 1)))

    monkeypatch.setattr(mod._VerifyKernel, "__init__", _spy_init)
    mod._COMPILED_G.clear()
    o_bbm = mod.fp8_sparse_gqa_verify_grouped(
        q,
        pool[:, 0],
        pool[:, 1],
        bt,
        sel,
        req,
        TPB,
        D**-0.5,
        4,
        output_gate=gate,
        pdl=True,
        splits=None,
        min_groups=2,
        union_checked=True,
    )
    assert any(bm and r >= 2 for bm, r in seen_kernels), seen_kernels
    torch.cuda.synchronize()
    assert torch.equal(o_ref.view(torch.int16), o_bbm.view(torch.int16)), (
        f"not bitwise equal at c={conc}"
    )

    # Also verify DP_GQA_SPLIT_PLAN=1 matches reference within FP8/bf16 tolerance on GPU.
    monkeypatch.setenv("TRTLLM_QWEN4_EXP_DP_GQA_SPLIT_PLAN", "1")
    o_sp = mod.fp8_sparse_gqa_verify_grouped(
        q,
        pool[:, 0],
        pool[:, 1],
        bt,
        sel,
        req,
        TPB,
        D**-0.5,
        4,
        output_gate=gate,
        pdl=True,
        splits=None,
        min_groups=2,
        union_checked=True,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(o_sp, o_ref, atol=2e-2, rtol=2e-2)

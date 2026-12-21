# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU unit tests for `mv2_qwen4_exp::fast_sample_from_logits` (SM103 fast top-k/top-p sampler)."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import archs
from tensorrt_llm._torch.pyexecutor.sampler.ops import custom as sampler_custom
from tensorrt_llm._torch.pyexecutor.sampler.ops.custom import (
    fused_compute_probs_from_logits,
    fused_sample_from_logits,
)

VOCAB_SIZE = 248320
INT32_MAX = (1 << 31) - 1

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or divmod(
        torch.cuda.get_device_capability()[0] * 10 + torch.cuda.get_device_capability()[1], 10
    )
    not in archs.SERVED,
    reason="SM103/SM107 GPU required for fast_sample_from_logits",
)


def _load_fast_op():
    from tensorrt_llm._torch.modeling_v2._native import load_family_ops

    native_ops = load_family_ops(
        "tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.comm.logits_allgather__lm_head"
    )
    native_ops.fast_sample_warmup(torch.cuda.current_device())
    return native_ops.fast_sample_from_logits


def test_fast_sample_meta_fake() -> None:
    """Verify Meta FakeTensor output shape and dtype for torch.compile tracing."""
    fast_op = _load_fast_op()
    meta_out = fast_op(
        torch.empty((7, VOCAB_SIZE), device="meta", dtype=torch.float32),
        torch.empty((7,), device="meta", dtype=torch.float32),
        torch.empty((7,), device="meta", dtype=torch.int32),
        torch.empty((7,), device="meta", dtype=torch.float32),
        torch.empty((7,), device="meta", dtype=torch.float32),
        None,
        None,
    )
    assert (
        meta_out.device.type == "meta" and meta_out.shape == (7,) and meta_out.dtype == torch.int32
    )


def test_fast_sample_registration(monkeypatch) -> None:
    """Verify sampler hook dispatch when ``pyexecutor.sampler.ops.custom`` exposes the hook."""
    register_fn = getattr(sampler_custom, "register_fast_top_k_sampler", None)
    unregister_fn = getattr(sampler_custom, "unregister_fast_top_k_sampler", None)
    if register_fn is None or unregister_fn is None:
        pytest.skip("pyexecutor.sampler.ops.custom fast top-k hook not present yet")
    fast_op = _load_fast_op()
    calls = {"fast": 0, "stock": 0}
    orig_stock = torch.ops.trtllm.fused_sample_from_logits
    monkeypatch.setattr(
        torch.ops.trtllm,
        "fused_sample_from_logits",
        lambda *a: (calls.__setitem__("stock", calls["stock"] + 1), orig_stock(*a))[1],
    )

    def spy_fast(*args):
        calls["fast"] += 1
        return fast_op(*args)

    logits = torch.randn(4, VOCAB_SIZE, device="cuda", dtype=torch.float32)
    temps = torch.ones(4, device="cuda", dtype=torch.float32)
    top_ks = torch.full((4,), 20, device="cuda", dtype=torch.int32)
    top_ps = torch.full((4,), 0.95, device="cuda", dtype=torch.float32)
    min_ps = torch.zeros(4, device="cuda", dtype=torch.float32)

    register_fn(None)
    fused_sample_from_logits(logits, temps, top_ks, top_ps, min_ps)
    assert calls == {"fast": 0, "stock": 1}

    register_fn(spy_fast)
    try:
        fused_sample_from_logits(logits, temps, top_ks, top_ps, min_ps)
        assert calls == {"fast": 1, "stock": 1}
        # Ineligible vocab width stays on stock.
        small = torch.randn(4, 32768, device="cuda", dtype=torch.float32)
        fused_sample_from_logits(small, temps, top_ks, top_ps, min_ps)
        assert calls == {"fast": 1, "stock": 2}
    finally:
        unregister_fn(spy_fast)
    assert getattr(sampler_custom, "_fast_sample_fn", None) is None


def test_fast_sample_greedy_matches_stock() -> None:
    """Greedy sampling (``temp=0`` and ``top_k=1``, including tied maxima) matches stock bitwise."""
    fast_op = _load_fast_op()
    stock_op = torch.ops.trtllm.fused_sample_from_logits
    seed = torch.tensor([987654321], device="cuda", dtype=torch.int64)
    offset = torch.tensor([42], device="cuda", dtype=torch.int64)

    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        gen = torch.Generator(device="cuda").manual_seed(20261213)
        base = torch.randn((16, VOCAB_SIZE), generator=gen, device="cuda", dtype=torch.float32).to(
            dtype
        )
        base[0, 17] = base[0, 199999] = base[0].max()
        for rows in (1, 4, 16):
            logits = base[:rows].contiguous()
            top_ps = torch.full((rows,), 0.95, device="cuda", dtype=torch.float32)
            min_ps = torch.zeros(rows, device="cuda", dtype=torch.float32)
            for temps, top_ks in (
                (
                    torch.zeros(rows, device="cuda", dtype=torch.float32),
                    torch.full((rows,), 20, device="cuda", dtype=torch.int32),
                ),
                (
                    torch.full((rows,), 0.8, device="cuda", dtype=torch.float32),
                    torch.ones(rows, device="cuda", dtype=torch.int32),
                ),
            ):
                got = fast_op(logits, temps, top_ks, top_ps, min_ps, seed, offset)
                ref = stock_op(logits, temps, top_ks, top_ps, min_ps, seed, offset, 0.0)
                assert torch.equal(got, ref), f"mismatch rows={rows} dtype={dtype}"


def test_fast_sample_stochastic_and_fallback_match_stock() -> None:
    """Stochastic ``top_k=20, top_p=0.95`` draws land strictly in reference support; fallback rows
    (``top_k=0/64/INT32_MAX``, ``min_p>0``, all-zero tie overflow, ``+inf``, ``NaN``) match stock."""
    fast_op = _load_fast_op()
    stock_op = torch.ops.trtllm.fused_sample_from_logits
    gen = torch.Generator(device="cuda").manual_seed(424242)

    # Rows 0..2: fast stochastic (peaked bf16-widened, ascending-sorted, random);
    # Rows 3..9: stock fallback (tie-overflow zeros, top_k=0, INT32_MAX, 64, min_p=0.1, +inf, NaN).
    logits = torch.randn((10, VOCAB_SIZE), generator=gen, device="cuda", dtype=torch.float32) * 1.5
    logits[0] = logits[0].bfloat16().float()
    logits[0, [503, 12004, 88123, 154321, 240001]] = torch.tensor(
        [14.5, 14.0, 13.5, 13.0, 12.5], device="cuda"
    )
    logits[1] = torch.linspace(-50.0, 5.0, VOCAB_SIZE, device="cuda")
    logits[1, -20:] = torch.linspace(6.0, 9.5, 20, device="cuda")
    logits[2].fill_(-20.0)
    logits[2, [100, 200]] = 20.0
    logits[3].zero_()
    logits[8, 12345] = float("inf")
    logits[9, 54321] = float("nan")

    temps = torch.ones(10, device="cuda", dtype=torch.float32)
    top_ks = torch.tensor(
        [20, 20, 20, 20, 0, INT32_MAX, 64, 20, 20, 20], device="cuda", dtype=torch.int32
    )
    top_ps = torch.full((10,), 0.95, device="cuda", dtype=torch.float32)
    min_ps = torch.tensor([0.0] * 7 + [0.1, 0.0, 0.0], device="cuda", dtype=torch.float32)
    ref_probs = fused_compute_probs_from_logits(
        logits[:3], temps[:3], top_ks[:3], top_ps[:3], min_ps[:3]
    )

    seeds = torch.arange(1000, 1010, device="cuda", dtype=torch.int64)
    offsets = torch.arange(50, 60, device="cuda", dtype=torch.int64)
    fallback_rows = list(range(3, 10))
    row2_drawn: set[int] = set()
    for step in range(25):
        cur_off = offsets + step * 10
        got = fast_op(logits, temps, top_ks, top_ps, min_ps, seeds, cur_off)
        ref = stock_op(logits, temps, top_ks, top_ps, min_ps, seeds, cur_off, 0.0)
        assert torch.equal(got[fallback_rows], ref[fallback_rows]), f"step {step} fallback mismatch"
        for r in range(3):
            tok = int(got[r].item())
            assert float(ref_probs[r, tok].item()) > 0.0, f"row {r} outside support"
        row2_drawn.add(int(got[2].item()))
    assert row2_drawn == {100, 200}, f"two-way tie row drew {row2_drawn}, expected both tokens"

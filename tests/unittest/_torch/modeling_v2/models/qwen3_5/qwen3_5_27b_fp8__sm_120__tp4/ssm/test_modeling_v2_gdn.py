# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the gdn_prefill / gdn_decode entries against the fp64 token-by-token recurrence (TP4 shape:
4 key / 12 value heads, K = V = 128, fp32 state pool)."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.ssm._gdn_gating import (
    gdn_gating,
    gdn_gating_reference,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.ssm.gdn_decode import (
    gdn_decode,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.ssm.gdn_prefill import (
    gdn_prefill,
)
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(get_sm_version() != 120, reason="certified on sm_120")

DEV, SLOTS = "cuda", 40


def _make(seed, n_tokens_shape, h, hv, k, v, state=True):
    g = torch.Generator(device=DEV).manual_seed(seed)

    def rnd(*s, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*s, generator=g, device=DEV) * scale).to(dtype)

    lead = n_tokens_shape
    d = dict(
        q=rnd(*lead, h, k),
        k=rnd(*lead, h, k),
        v=rnd(*lead, hv, v),
        a=rnd(*lead, hv),
        b=rnd(*lead, hv),
        A_log=(torch.rand(hv, generator=g, device=DEV) * 2).float().log(),
        dt_bias=rnd(hv, scale=0.5, dtype=torch.float32),
    )
    d["pool"] = (
        rnd(SLOTS, hv, v, k, scale=0.05, dtype=torch.float32)
        if state
        else torch.zeros(SLOTS, hv, v, k, device=DEV)
    )
    return d


def test_gating_matches_reference():
    d = _make(0, (37,), 4, 12, 128, 128)
    torch.testing.assert_close(
        gdn_gating(d["A_log"], d["a"], d["dt_bias"]).double(),
        gdn_gating_reference(d["A_log"], d["a"], d["dt_bias"]),
        rtol=1e-4,
        atol=1e-5,
    )


def test_gating_reads_a_row_strided_input():
    """``a`` is a column slice of a wider projection: the rows are not packed. Padding columns hold other values."""
    d = _make(0, (37,), 4, 12, 128, 128)
    wide = torch.full((37, 12 + 20), 7.0, device=DEV, dtype=torch.bfloat16)
    wide[:, :12] = d["a"]
    a = wide[:, :12]
    assert a.stride(0) == 32 and not a.is_contiguous()
    torch.testing.assert_close(
        gdn_gating(d["A_log"], a, d["dt_bias"]).double(),
        gdn_gating_reference(d["A_log"], d["a"], d["dt_bias"]),
        rtol=1e-4,
        atol=1e-5,
    )


def test_gating_keeps_the_negative_softplus_tail():
    """1 + exp(-20) rounds to 1 in fp32, which a naive log(1 + exp(x)) turns into no decay at all."""
    d = _make(0, (4,), 4, 12, 128, 128)
    d["a"].fill_(-20.0)
    d["dt_bias"].zero_()
    d["A_log"].fill_(18.0)
    got = gdn_gating(d["A_log"], d["a"], d["dt_bias"]).double()
    want = gdn_gating_reference(d["A_log"], d["a"], d["dt_bias"])
    assert want.abs().min() > 0.1  # about -0.1353
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-6)


def test_decode_decays_the_state_at_a_large_negative_gate_input():
    """a + dt_bias = -18, A_log = 16: the decay is exp(-0.134); a zero key and value isolate it."""
    d = _make(5, (2, 1), 4, 12, 128, 128, state=False)
    d["a"].fill_(-18.0)
    d["dt_bias"].zero_()
    d["A_log"].fill_(16.0)
    d["k"].zero_()
    d["v"].zero_()
    d["pool"].fill_(1.0)
    idx = torch.tensor([3, 9], dtype=torch.int32, device=DEV)
    args = (d["A_log"], d["a"], d["dt_bias"], d["q"], d["k"], d["v"], d["b"])
    _, want_pool = gdn_decode.reference(*args, d["pool"], idx)
    pool = d["pool"].clone()
    gdn_decode(*args, pool, idx)
    assert want_pool[3].max() < 0.9  # the reference decays
    torch.testing.assert_close(pool.double(), want_pool, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("cell", gdn_decode.CELLS, ids=lambda c: c.why)
def test_decode_matches_reference(cell):
    s = cell.spec
    d = _make(1, (s["n"], s["t"]), s["h"], s["hv"], s["k"], s["v"])
    idx = torch.randperm(SLOTS, device=DEV)[: s["n"]].to(torch.int32)
    args = (d["A_log"], d["a"], d["dt_bias"], d["q"], d["k"], d["v"], d["b"])
    gdn_decode.is_valid(*args, d["pool"], idx)
    want_o, want_pool = gdn_decode.reference(*args, d["pool"], idx)
    pool = d["pool"].clone()
    got_o = gdn_decode(*args, pool, idx)
    torch.testing.assert_close(got_o.double(), want_o, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(pool.double(), want_pool, rtol=1e-3, atol=1e-3)


def test_decode_reads_q_k_v_views_of_a_packed_projection():
    """Two requests, one token each: q, k and v are views of one packed ``[rows, 2 * H * K + HV * V]`` tensor, as
    the model passes them. The token stride is the packed row width, not the head width."""
    h, hv, kd, vd = 4, 12, 128, 128
    d = _make(3, (2, 1), h, hv, kd, vd)
    gen = torch.Generator(device=DEV).manual_seed(11)
    packed = torch.randn(2, 2 * h * kd + hv * vd, generator=gen, device=DEV).to(torch.bfloat16)
    q, k, v = torch.split(packed, [h * kd, h * kd, hv * vd], 1)
    q, k, v = q.reshape(2, 1, h, kd), k.reshape(2, 1, h, kd), v.reshape(2, 1, hv, vd)
    assert q.stride(0) == packed.stride(0) and not q.is_contiguous()
    idx = torch.tensor([6, 1], dtype=torch.int32, device=DEV)
    want_o, want_pool = gdn_decode.reference(
        d["A_log"], d["a"], d["dt_bias"], q.contiguous(), k.contiguous(), v.contiguous(), d["b"],
        d["pool"], idx,
    )  # fmt: skip
    pool = d["pool"].clone()
    got_o = gdn_decode(d["A_log"], d["a"], d["dt_bias"], q, k, v, d["b"], pool, idx)
    torch.testing.assert_close(got_o.double(), want_o, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(pool.double(), want_pool, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("cell", gdn_prefill.CELLS, ids=lambda c: c.why)
def test_prefill_matches_reference(cell):
    s = cell.spec
    seqlens = s["seqlens"]
    T = sum(seqlens)
    d = _make(2, (1, T), s["h"], s["hv"], s["k"], s["v"], state=bool(s.get("prior")))
    cu = torch.tensor([0, *torch.tensor(seqlens).cumsum(0).tolist()], dtype=torch.int64, device=DEV)
    idx = torch.randperm(SLOTS, device=DEV)[: len(seqlens)].to(torch.int32)
    args = (d["A_log"], d["a"], d["dt_bias"], d["q"], d["k"], d["v"], d["b"])
    gdn_prefill.is_valid(*args, d["pool"], idx, cu)
    want_o, want_pool = gdn_prefill.reference(*args, d["pool"], idx, cu)
    pool = d["pool"].clone()
    got_o = gdn_prefill(*args, pool, idx, cu)
    torch.testing.assert_close(got_o.double(), want_o, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(pool.double(), want_pool, rtol=2e-2, atol=2e-2)


def test_prefill_then_decode_equals_one_pass():
    """A 40-token prefill followed by one decode step equals the recurrence over 41 tokens."""
    d = _make(3, (1, 41), 4, 12, 128, 128, state=False)
    idx = torch.tensor([5], dtype=torch.int32, device=DEV)
    cu = torch.tensor([0, 40], dtype=torch.int64, device=DEV)
    pool = d["pool"].clone()
    sl = lambda x, a, b: x[:, a:b]  # noqa: E731
    gdn_prefill(
        d["A_log"],
        sl(d["a"], 0, 40),
        d["dt_bias"],
        sl(d["q"], 0, 40),
        sl(d["k"], 0, 40),
        sl(d["v"], 0, 40),
        sl(d["b"], 0, 40),
        pool,
        idx,
        cu,
    )
    got = gdn_decode(
        d["A_log"],
        d["a"][:, 40:41],
        d["dt_bias"],
        d["q"][:, 40:41],
        d["k"][:, 40:41],
        d["v"][:, 40:41],
        d["b"][:, 40:41],
        pool,
        idx,
    )
    want_all, _ = gdn_prefill.reference(
        d["A_log"],
        d["a"],
        d["dt_bias"],
        d["q"],
        d["k"],
        d["v"],
        d["b"],
        d["pool"],
        idx,
        torch.tensor([0, 41], dtype=torch.int64, device=DEV),
    )
    torch.testing.assert_close(got.double()[0], want_all[0, 40:41], rtol=3e-2, atol=3e-2)

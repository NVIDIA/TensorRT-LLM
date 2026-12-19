# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests of the FlashInfer GDN prefill entry and of the switch that selects it.

The CPU tests cover the switch and the workspace size. The GPU tests (sm_120, FlashInfer installed) run every cell
against the fp64 recurrence and against the Triton `gdn_prefill`.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4 import (
    runtime_options as ro,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.ssm.gdn_post_conv import (  # noqa: E501
    gdn_post_conv,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.ssm.gdn_prefill import (
    gdn_prefill,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.ssm.gdn_prefill_flashinfer import (  # noqa: E501
    PREFILL_STATE_WORKSPACE_BYTES,
    gdn_prefill_flashinfer,
    make_state_workspace,
    state_workspace_capacity,
)

DEV, SLOTS = "cuda", 40
STATE = (12, 128, 128)  # one TP4 rank: value heads, V, K


# ------------------------------------------------------------------ CPU ---


@pytest.fixture
def switch(monkeypatch):
    """The switch with the GPU architecture and FlashInfer presence under the test's control."""

    def set_up(env, arch_ok=True, installed=True):
        if env is None:
            monkeypatch.delenv(ro.GDN_PREFILL_ENV, raising=False)
        else:
            monkeypatch.setenv(ro.GDN_PREFILL_ENV, env)
        monkeypatch.setattr(ro, "is_flashinfer_gdn_prefill_supported_arch", lambda: arch_ok)
        monkeypatch.setattr(ro, "_flashinfer_has_gdn_prefill", lambda: installed)
        return ro.use_flashinfer_gdn_prefill()

    return set_up


@pytest.mark.cpu_only
def test_flashinfer_prefill_is_the_default(switch):
    assert switch(None) is True
    assert switch("1") is True


@pytest.mark.cpu_only
def test_zero_selects_triton(switch):
    assert switch("0") is False


@pytest.mark.cpu_only
def test_only_one_keeps_flashinfer_like_v1(switch):
    # Modeling V1 compares the variable with "1".
    assert switch("true") is False


@pytest.mark.cpu_only
def test_unsupported_arch_selects_triton(switch):
    assert switch(None, arch_ok=False) is False


@pytest.mark.cpu_only
def test_missing_flashinfer_selects_triton_with_a_warning(switch, monkeypatch):
    lines = []
    monkeypatch.setattr(ro, "logger", type("L", (), {"warning": staticmethod(lines.append)}))
    assert switch(None, installed=False) is False
    assert len(lines) == 1 and "Triton" in lines[0]


@pytest.mark.cpu_only
def test_workspace_capacity_follows_the_smaller_limit():
    state_bytes = 12 * 128 * 128 * 4
    assert state_workspace_capacity(STATE, 8, 8192) == 8
    assert (
        state_workspace_capacity(STATE, 1000, 8192) == PREFILL_STATE_WORKSPACE_BYTES // state_bytes
    )
    assert state_workspace_capacity(STATE, 1000, 5) == 5
    assert state_workspace_capacity((1 << 24,), 8, 8192) == 1


@pytest.mark.cpu_only
def test_workspace_buffers_have_the_pool_state_shape():
    ws = make_state_workspace(STATE, torch.device("cpu"), 3)
    assert [tuple(t.shape) for t in ws] == [(3, *STATE)] * 2
    assert all(t.dtype == torch.float32 for t in ws)


@pytest.mark.cpu_only
def test_cells_cover_the_triton_cells_and_the_groups():
    assert [c.why for c in gdn_prefill_flashinfer.CELLS[: len(gdn_prefill.CELLS)]] == [
        c.why for c in gdn_prefill.CELLS
    ]
    assert any(
        c.spec.get("workspace", 99) < len(c.spec["seqlens"]) for c in gdn_prefill_flashinfer.CELLS
    )


def _context_stub(monkeypatch):
    """The target's two context-row sequences over stub ops that record their calls."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4 import modeling

    calls = []

    def fake(name, result=None):
        def run(*args, **kwargs):
            calls.append((name, args, kwargs))
            return result

        return run

    conv_dim = 640
    monkeypatch.setattr(modeling, "causal_conv1d_fwd", fake("conv"))
    monkeypatch.setattr(
        modeling, "gdn_post_conv", fake("post_conv", ("q", "k", "v", "alpha", "beta"))
    )
    monkeypatch.setattr(modeling, "gdn_prefill_flashinfer", fake("fi_scan", "fi_out"))
    monkeypatch.setattr(modeling, "gdn_prefill", fake("triton_scan", "tr_out"))
    stub = SimpleNamespace(
        conv_dim=conv_dim,
        num_k_heads=4,
        head_k_dim=128,
        num_v_heads=12,
        head_v_dim=128,
        key_dim=512,
        value_dim=1536,
    )
    stub._split_qkv = lambda c, n, t: ("q", "k", "v")
    step = SimpleNamespace(
        qsl_p="qsl",
        si_p="si",
        hi_p="hi",
        qsl_long_p="qsl_long",
        prefill_kwargs={"state_workspace": "ws"},
    )
    proj = torch.zeros(9, conv_dim + 32, dtype=torch.bfloat16)
    mixed = proj[:, :conv_dim]  # a row-strided slice of the projection, as in the model
    a, b = torch.zeros(9, 12), torch.zeros(9, 12)
    return modeling, calls, stub, step, mixed, a, b


@pytest.mark.cpu_only
def test_flashinfer_context_sequence_reads_the_strided_projection_and_fuses_the_post_conv(
    monkeypatch,
):
    modeling, calls, stub, step, mixed, a, b = _context_stub(monkeypatch)
    rows = torch.zeros(9, 12, 128)
    out = modeling.Qwen3527BTp4ModelingV2._context_flashinfer(
        stub, mixed, a, b, "conv", "conv_w", "A_log", "dt_bias", "ssm", step, rows
    )
    assert out == "fi_out"
    assert [c[0] for c in calls] == ["conv", "post_conv", "fi_scan"]
    x_t = calls[0][1][0]
    assert x_t.data_ptr() == mixed.t().data_ptr() and x_t.stride() == mixed.t().stride()  # no copy
    assert not x_t.is_contiguous()
    conv_out_t = calls[1][1][0]
    assert tuple(conv_out_t.shape) == (stub.conv_dim, 9) and conv_out_t.stride(0) == 1
    assert calls[1][1][1] is a and calls[1][1][2] is b  # the raw gate inputs, no unsqueeze or copy
    assert calls[2][1][:5] == ("q", "k", "v", "alpha", "beta")
    assert calls[2][2]["state_workspace"] == "ws"
    assert calls[2][2]["output"] is rows  # the scan writes into the layer output rows


@pytest.mark.cpu_only
def test_triton_context_sequence_is_unchanged(monkeypatch):
    modeling, calls, stub, step, mixed, a, b = _context_stub(monkeypatch)
    rows = torch.zeros(9, 12, 128)
    out = modeling.Qwen3527BTp4ModelingV2._context_triton(
        stub, mixed, a, b, "conv", "conv_w", "A_log", "dt_bias", "ssm", step, rows
    )
    assert out == "tr_out"
    out_arg = calls[1][2]["output"]
    assert out_arg.shape == (1, 9, 12, 128) and out_arg.data_ptr() == rows.data_ptr()
    assert [c[0] for c in calls] == ["conv", "triton_scan"]
    assert calls[0][1][0].is_contiguous() is False  # the transpose of the contiguous copy
    assert calls[0][1][0].t().is_contiguous()
    assert calls[1][1][1].shape == (1, 9, 12)  # a with the batch dimension, as before


# ------------------------------------------------------------------ GPU ---


def _gpu_ready():
    if not torch.cuda.is_available():
        return False
    from tensorrt_llm._utils import get_sm_version

    try:
        import flashinfer  # noqa: F401
    except ImportError:
        return False
    return get_sm_version() == 120


gpu = pytest.mark.skipif(not _gpu_ready(), reason="needs sm_120 and FlashInfer")


def _make(seed, total, h, hv, k, v, prior):
    """Random conv output (token-major ``[T, 2 * H * K + HV * V]``, the channel-last view is what the ops read),
    raw gate inputs and a state pool."""
    g = torch.Generator(device=DEV).manual_seed(seed)

    def rnd(*s, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*s, generator=g, device=DEV) * scale).to(dtype)

    d = dict(
        conv=rnd(total, 2 * h * k + hv * v),
        a=rnd(total, hv),
        b=rnd(total, hv),
        A_log=(torch.rand(hv, generator=g, device=DEV) * 2).float().log(),
        dt_bias=rnd(hv, scale=0.5, dtype=torch.float32),
        dims=(h, k, hv, v),
    )
    d["pool"] = (
        rnd(SLOTS, hv, v, k, scale=0.05, dtype=torch.float32)
        if prior
        else torch.zeros(SLOTS, hv, v, k, device=DEV)
    )
    return d


def _prepared(d):
    """What the model feeds the FlashInfer op: the outputs of `gdn_post_conv` over the conv output."""
    h, k, hv, v = d["dims"]
    return gdn_post_conv(d["conv"].t(), d["a"], d["b"], d["A_log"], d["dt_bias"], h, k, hv, v)


def _raw(d):
    """What the Triton op takes: the un-normalized q, k, v and the raw gate inputs, batch dimension 1."""
    h, k, hv, v = d["dims"]
    kd = h * k
    q, kk, vv = d["conv"][:, :kd], d["conv"][:, kd : 2 * kd], d["conv"][:, 2 * kd :]
    return (
        d["A_log"],
        d["a"].unsqueeze(0),
        d["dt_bias"],
        q.reshape(1, -1, h, k),
        kk.reshape(1, -1, h, k),
        vv.reshape(1, -1, hv, v),
        d["b"].unsqueeze(0),
    )


def _inputs(cell):
    s = cell.spec
    seqlens = s["seqlens"]
    d = _make(2, sum(seqlens), s["h"], s["hv"], s["k"], s["v"], bool(s.get("prior")))
    cu = torch.tensor([0, *torch.tensor(seqlens).cumsum(0).tolist()], dtype=torch.int64, device=DEV)
    idx = torch.randperm(SLOTS, device=DEV)[: len(seqlens)].to(torch.int32)
    kwargs = {}
    if "workspace" in s:
        kwargs["state_workspace"] = make_state_workspace(
            (s["hv"], s["v"], s["k"]), torch.device(DEV), s["workspace"]
        )
        kwargs["cu_seqlens_cpu"] = cu.cpu()
    return d, idx, cu, kwargs


@gpu
@pytest.mark.parametrize("cell", gdn_prefill_flashinfer.CELLS, ids=lambda c: c.why)
def test_flashinfer_prefill_matches_reference(cell):
    d, idx, cu, kwargs = _inputs(cell)
    args = _prepared(d)
    gdn_prefill_flashinfer.is_valid(*args, d["pool"], idx, cu, **kwargs)
    want_o, want_pool = gdn_prefill_flashinfer.reference(*args, d["pool"], idx, cu)
    pool = d["pool"].clone()
    got_o = gdn_prefill_flashinfer(*args, pool, idx, cu, **kwargs)
    torch.testing.assert_close(got_o.double(), want_o, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(pool.double(), want_pool, rtol=2e-2, atol=2e-2)


@gpu
@pytest.mark.parametrize("cell", gdn_prefill_flashinfer.CELLS, ids=lambda c: c.why)
def test_flashinfer_chain_agrees_with_triton_prefill(cell):
    """The model's FlashInfer sequence (post-conv op, then the scan) and the Triton scan over the same conv output
    differ only in rounding: same band as the cells above."""
    d, idx, cu, kwargs = _inputs(cell)
    pool_fi, pool_tr = d["pool"].clone(), d["pool"].clone()
    o_fi = gdn_prefill_flashinfer(*_prepared(d), pool_fi, idx, cu, **kwargs)
    o_tr = gdn_prefill(*_raw(d), pool_tr, idx, cu)
    torch.testing.assert_close(o_fi.float(), o_tr.float(), rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(pool_fi, pool_tr, rtol=2e-2, atol=2e-2)


@gpu
def test_flashinfer_prefill_leaves_other_slots_alone():
    d, idx, cu, _ = _inputs(gdn_prefill_flashinfer.CELLS[1])
    pool = d["pool"].clone()
    gdn_prefill_flashinfer(*_prepared(d), pool, idx, cu)
    untouched = torch.ones(SLOTS, dtype=torch.bool, device=DEV)
    untouched[idx.long()] = False
    assert torch.equal(pool[untouched], d["pool"][untouched])


@gpu
def test_groups_give_the_same_result_as_one_batch():
    d, idx, cu, kwargs = _inputs(gdn_prefill_flashinfer.CELLS[-1])
    args = _prepared(d)
    grouped, whole = d["pool"].clone(), d["pool"].clone()
    o_grouped = gdn_prefill_flashinfer(*args, grouped, idx, cu, **kwargs)
    o_whole = gdn_prefill_flashinfer(*args, whole, idx, cu)
    torch.testing.assert_close(o_grouped.float(), o_whole.float(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(grouped, whole, rtol=1e-2, atol=1e-2)


@gpu
@pytest.mark.parametrize("cell", gdn_prefill_flashinfer.CELLS, ids=lambda c: c.why)
@pytest.mark.parametrize("prefix", [0, 5])
def test_flashinfer_prefill_writes_into_the_output_rows_bitwise(cell, prefix):
    """With `output=` the op gives the bits it gives with its own buffer, and touches no other row."""
    d, idx, cu, kwargs = _inputs(cell)
    args = _prepared(d)
    pool_a, pool_b = d["pool"].clone(), d["pool"].clone()
    own = gdn_prefill_flashinfer(*args, pool_a, idx, cu, **kwargs)
    total, hv, v = own.shape[1:]
    buf = torch.full((prefix + total, hv, v), 7.0, dtype=torch.bfloat16, device=DEV)
    got = gdn_prefill_flashinfer(*args, pool_b, idx, cu, output=buf[prefix:], **kwargs)
    assert got.data_ptr() == buf[prefix:].data_ptr()
    assert torch.equal(buf[prefix:], own[0])
    assert bool((buf[:prefix] == 7.0).all())
    assert torch.equal(pool_a, pool_b)


@gpu
@pytest.mark.parametrize("cell", gdn_prefill_flashinfer.CELLS, ids=lambda c: c.why)
@pytest.mark.parametrize("prefix", [0, 5])
def test_triton_prefill_writes_into_the_output_rows_bitwise(cell, prefix):
    d, idx, cu, _ = _inputs(cell)
    args = _raw(d)
    pool_a, pool_b = d["pool"].clone(), d["pool"].clone()
    own = gdn_prefill(*args, pool_a, idx, cu)
    total, hv, v = own.shape[1:]
    buf = torch.full((prefix + total, hv, v), 7.0, dtype=torch.bfloat16, device=DEV)
    got = gdn_prefill(*args, pool_b, idx, cu, output=buf[prefix:].unsqueeze(0))
    assert got.data_ptr() == buf[prefix:].data_ptr()
    assert torch.equal(buf[prefix:], own[0])
    assert bool((buf[:prefix] == 7.0).all())
    assert torch.equal(pool_a, pool_b)

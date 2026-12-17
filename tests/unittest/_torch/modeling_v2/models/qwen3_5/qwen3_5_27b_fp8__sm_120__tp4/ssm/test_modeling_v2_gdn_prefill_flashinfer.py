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
    g = torch.Generator(device=DEV).manual_seed(seed)

    def rnd(*s, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*s, generator=g, device=DEV) * scale).to(dtype)

    d = dict(
        q=rnd(1, total, h, k),
        k=rnd(1, total, h, k),
        v=rnd(1, total, hv, v),
        a=rnd(1, total, hv),
        b=rnd(1, total, hv),
        A_log=(torch.rand(hv, generator=g, device=DEV) * 2).float().log(),
        dt_bias=rnd(hv, scale=0.5, dtype=torch.float32),
    )
    d["pool"] = (
        rnd(SLOTS, hv, v, k, scale=0.05, dtype=torch.float32)
        if prior
        else torch.zeros(SLOTS, hv, v, k, device=DEV)
    )
    return d


def _inputs(cell):
    s = cell.spec
    seqlens = s["seqlens"]
    d = _make(2, sum(seqlens), s["h"], s["hv"], s["k"], s["v"], bool(s.get("prior")))
    cu = torch.tensor([0, *torch.tensor(seqlens).cumsum(0).tolist()], dtype=torch.int64, device=DEV)
    idx = torch.randperm(SLOTS, device=DEV)[: len(seqlens)].to(torch.int32)
    args = (d["A_log"], d["a"], d["dt_bias"], d["q"], d["k"], d["v"], d["b"])
    kwargs = {}
    if "workspace" in s:
        kwargs["state_workspace"] = make_state_workspace(
            (s["hv"], s["v"], s["k"]), torch.device(DEV), s["workspace"]
        )
        kwargs["cu_seqlens_cpu"] = cu.cpu()
    return d, args, idx, cu, kwargs


@gpu
@pytest.mark.parametrize("cell", gdn_prefill_flashinfer.CELLS, ids=lambda c: c.why)
def test_flashinfer_prefill_matches_reference(cell):
    d, args, idx, cu, kwargs = _inputs(cell)
    gdn_prefill_flashinfer.is_valid(*args, d["pool"], idx, cu, **kwargs)
    want_o, want_pool = gdn_prefill_flashinfer.reference(*args, d["pool"], idx, cu)
    pool = d["pool"].clone()
    got_o = gdn_prefill_flashinfer(*args, pool, idx, cu, **kwargs)
    torch.testing.assert_close(got_o.double(), want_o, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(pool.double(), want_pool, rtol=2e-2, atol=2e-2)


@gpu
@pytest.mark.parametrize("cell", gdn_prefill_flashinfer.CELLS, ids=lambda c: c.why)
def test_flashinfer_prefill_agrees_with_triton_prefill(cell):
    """The two backends read the same operands and keep the same pool: they differ only in rounding."""
    d, args, idx, cu, kwargs = _inputs(cell)
    pool_fi, pool_tr = d["pool"].clone(), d["pool"].clone()
    o_fi = gdn_prefill_flashinfer(*args, pool_fi, idx, cu, **kwargs)
    o_tr = gdn_prefill(*args, pool_tr, idx, cu)
    torch.testing.assert_close(o_fi.float(), o_tr.float(), rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(pool_fi, pool_tr, rtol=2e-2, atol=2e-2)


@gpu
def test_flashinfer_prefill_leaves_other_slots_alone():
    cell = gdn_prefill_flashinfer.CELLS[1]
    d, args, idx, cu, _ = _inputs(cell)
    pool = d["pool"].clone()
    gdn_prefill_flashinfer(*args, pool, idx, cu)
    untouched = torch.ones(SLOTS, dtype=torch.bool, device=DEV)
    untouched[idx.long()] = False
    assert torch.equal(pool[untouched], d["pool"][untouched])


@gpu
def test_groups_give_the_same_result_as_one_batch():
    cell = gdn_prefill_flashinfer.CELLS[-1]
    d, args, idx, cu, kwargs = _inputs(cell)
    grouped, whole = d["pool"].clone(), d["pool"].clone()
    o_grouped = gdn_prefill_flashinfer(*args, grouped, idx, cu, **kwargs)
    o_whole = gdn_prefill_flashinfer(*args, whole, idx, cu)
    torch.testing.assert_close(o_grouped.float(), o_whole.float(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(grouped, whole, rtol=1e-2, atol=1e-2)

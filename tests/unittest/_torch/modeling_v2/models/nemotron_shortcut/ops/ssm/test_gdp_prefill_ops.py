# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU contract and CUDA parity tests for Nemotron Shortcut GDP prefill and replay ops."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.gdp_replay import (
    _warmup_row_counts,
    prepare_replay_weights,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_chunked import (
    gather_state_to_fp32,
    gdp_chunked_prefill,
    gdp_state_gather_fp32,
    gdp_state_scatter,
    scatter_fp32_to_state,
    supports_chunked_prefill,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_conv_prefill import (
    fast_causal_conv1d_fwd,
    gdp_conv_prefill,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_norm import (
    gdp_gated_rmsnorm,
    gdp_gated_rmsnorm_fast,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_recurrent import (
    gdp_ordered_prefill,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_replay_decode import (
    gdp_replay_decode_op,
)

_ALL_SSM_OPS = (
    gdp_conv_prefill,
    gdp_state_gather_fp32,
    gdp_state_scatter,
    gdp_chunked_prefill,
    gdp_gated_rmsnorm,
    gdp_ordered_prefill,
    gdp_replay_decode_op,
)


@pytest.mark.cpu_only
def test_gdp_ops_cells_and_cpu_contracts():
    """Verify every SSM OpWrapper declares CELLS/ARCHS and executes pure PyTorch references."""
    for op in _ALL_SSM_OPS:
        assert op.CELLS, f"{op.__class__.__name__} must declare CELLS"
        assert op.ARCHS, f"{op.__class__.__name__} must declare ARCHS"

    # Bounded warmup buckets avoid O(capacity) compilation on large max_batch_size.
    buckets = _warmup_row_counts(2048, batch_sizes=[1, 4, 16, 48])
    assert len(buckets) <= 12 and 48 in buckets and 2048 in buckets

    # prepare_replay_weights packs (a_log, dt_bias) into contiguous FP32 [2, H].
    layer = {
        "gdp_a_log": torch.tensor([-1.0, 0.0, 0.5], dtype=torch.bfloat16),
        "gdp_dt_bias": torch.tensor([0.1, -0.2, 0.3], dtype=torch.bfloat16),
    }
    prepare_replay_weights(layer)
    assert layer["gdp_gate_params"].shape == (2, 3)
    assert layer["gdp_gate_params"].dtype == torch.float32
    assert layer["gdp_gate_params"].is_contiguous()

    # CPU rejection + aliasing / bad conv_ring shape rejection.
    raw = torch.zeros((4, 64), dtype=torch.bfloat16)
    w = torch.zeros((64, 4), dtype=torch.bfloat16)
    st = torch.zeros((2, 64, 3), dtype=torch.bfloat16)
    off = torch.tensor([0, 4], dtype=torch.int32)
    slots = torch.tensor([0], dtype=torch.int32)
    resumed = torch.tensor([False], dtype=torch.bool)
    out = torch.empty_like(raw)
    assert fast_causal_conv1d_fwd(raw, w, st, off, slots, resumed, out, 4) is False

    # Pure PyTorch reference checks on CPU (including slot == -1 inactive safety).
    src = torch.randn((3, 4, 16, 32), dtype=torch.float16)
    dst_fp32 = torch.full((3, 4, 16, 32), 7.0, dtype=torch.float32)
    s_slots = torch.tensor([2, -1, 0], dtype=torch.int32)
    s_res = torch.tensor([True, True, False], dtype=torch.bool)
    gdp_state_gather_fp32.reference(src, dst_fp32, s_slots, s_res, True)
    torch.testing.assert_close(dst_fp32[0], src[2].float())
    assert dst_fp32[1].abs().sum() == 0 and dst_fp32[2].abs().sum() == 0

    dst_pool = torch.zeros_like(src)
    gdp_state_scatter.reference(dst_fp32, dst_pool, s_slots)
    torch.testing.assert_close(dst_pool[2], src[2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cell", gdp_conv_prefill.CELLS, ids=lambda c: c.why)
def test_gdp_conv_prefill_cells(cell):
    dev = torch.device("cuda")
    torch.manual_seed(0)
    lengths = cell.spec["lengths"]
    channels = cell.spec["channels"]
    t_tot = sum(lengths)
    bounds = [0]
    for ln in lengths:
        bounds.append(bounds[-1] + ln)
    offsets = torch.tensor(bounds, dtype=torch.int32, device=dev)
    slots = torch.tensor(
        [i if i < len(lengths) - 1 else -1 for i in range(len(lengths))],
        dtype=torch.int32,
        device=dev,
    )
    resumed = torch.tensor([i % 2 == 0 for i in range(len(lengths))], dtype=torch.bool, device=dev)
    raw = torch.randn((t_tot, channels), dtype=torch.bfloat16, device=dev)
    weight = torch.randn((channels, 4), dtype=torch.bfloat16, device=dev) * 0.5
    st_ref = torch.randn((4, channels, 3), dtype=torch.bfloat16, device=dev) * 0.5
    st_got = st_ref.clone()
    ring_ref = torch.zeros((4, 4, channels), dtype=torch.bfloat16, device=dev)
    ring_got = ring_ref.clone()
    out_ref = torch.empty_like(raw)
    out_got = torch.empty_like(raw)

    gdp_conv_prefill.is_valid(
        raw, weight, st_got, offsets, slots, resumed, out_got, max(lengths), conv_ring=ring_got
    )
    assert gdp_conv_prefill(
        raw, weight, st_got, offsets, slots, resumed, out_got, max(lengths), conv_ring=ring_got
    )
    gdp_conv_prefill.reference(
        raw, weight, st_ref, offsets, slots, resumed, out_ref, max(lengths), conv_ring=ring_ref
    )
    torch.testing.assert_close(out_got, out_ref, atol=2e-2, rtol=2e-2)
    assert torch.equal(st_got, st_ref)
    assert torch.equal(ring_got, ring_ref)

    # Aliasing and bad conv_ring shape must return False rather than silently corrupting.
    assert (
        fast_causal_conv1d_fwd(raw, weight, st_got, offsets, slots, resumed, raw, max(lengths))
        is False
    )
    bad_ring = torch.zeros((4, 2, channels), dtype=torch.bfloat16, device=dev)
    assert (
        fast_causal_conv1d_fwd(
            raw, weight, st_got, offsets, slots, resumed, out_got, max(lengths), conv_ring=bad_ring
        )
        is False
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cell", gdp_state_gather_fp32.CELLS, ids=lambda c: c.why)
def test_gdp_state_gather_scatter_cells(cell):
    dev = torch.device("cuda")
    torch.manual_seed(1)
    h, dv, dk = cell.spec["heads"], cell.spec["dv"], cell.spec["dk"]
    src = torch.randn((4, h, dv, dk), dtype=torch.float16, device=dev)
    slots = torch.tensor([2, -1, 0], dtype=torch.int32, device=dev)
    resumed = torch.tensor([True, True, False], dtype=torch.bool, device=dev)
    buf = torch.full((3, h, dv, dk), 9.0, dtype=torch.float32, device=dev)
    ref_buf = buf.clone()

    gdp_state_gather_fp32.is_valid(src, buf, slots, resumed, True)
    gdp_state_gather_fp32(src, buf, slots, resumed, True)
    gdp_state_gather_fp32.reference(src, ref_buf, slots, resumed, True)
    torch.testing.assert_close(buf, ref_buf)

    # any_resumed=False branch zeros every row.
    buf2 = torch.ones_like(buf)
    gather_state_to_fp32(src, buf2, slots, resumed, False)
    assert buf2.abs().sum() == 0

    # Scatter skips slot=-1 without out-of-bounds write.
    dst = torch.zeros_like(src)
    ref_dst = torch.zeros_like(src)
    gdp_state_scatter.is_valid(buf, dst, slots)
    gdp_state_scatter(buf, dst, slots)
    gdp_state_scatter.reference(ref_buf, ref_dst, slots)
    torch.testing.assert_close(dst, ref_dst)
    scatter_fp32_to_state(buf, dst, slots)
    torch.testing.assert_close(dst, ref_dst)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cell", gdp_gated_rmsnorm.CELLS, ids=lambda c: c.why)
def test_gdp_gated_rmsnorm_cells(cell):
    dev = torch.device("cuda")
    torch.manual_seed(2)
    rows, heads, dv = cell.spec["rows"], cell.spec["heads"], cell.spec["dv"]
    x = torch.randn((rows, heads, dv), dtype=torch.bfloat16, device=dev)
    z = torch.randn((rows, heads * dv), dtype=torch.bfloat16, device=dev)
    w = torch.randn((heads * dv,), dtype=torch.bfloat16, device=dev)
    gdp_gated_rmsnorm.is_valid(x, z, w, 1e-6)
    got = gdp_gated_rmsnorm(x, z, w, 1e-6)
    ref = gdp_gated_rmsnorm.reference(x, z, w, 1e-6)
    torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)
    if dv == 64:
        fast = gdp_gated_rmsnorm_fast(x, z, w, 1e-6)
        torch.testing.assert_close(fast, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cell", gdp_ordered_prefill.CELLS, ids=lambda c: c.why)
def test_gdp_ordered_prefill_cells(cell):
    dev = torch.device("cuda")
    torch.manual_seed(3)
    lengths = cell.spec["lengths"]
    h, m, dk, dv = cell.spec["heads"], cell.spec["m"], 128, 64
    t_tot = sum(lengths)
    bounds = [0]
    for ln in lengths:
        bounds.append(bounds[-1] + ln)
    cu = torch.tensor(bounds, dtype=torch.int32, device=dev)
    slots = torch.tensor([0, -1][: len(lengths)], dtype=torch.int32, device=dev)
    resumed = torch.tensor([True, False][: len(lengths)], dtype=torch.bool, device=dev)
    q = torch.randn((t_tot, h, dk), dtype=torch.bfloat16, device=dev) * 0.2
    k = torch.randn((t_tot, m, h, dk), dtype=torch.bfloat16, device=dev) * 0.2
    v = torch.randn((t_tot, m, h, dv), dtype=torch.bfloat16, device=dev) * 0.2
    g = -torch.rand((t_tot, h), dtype=torch.float32, device=dev)
    beta = torch.rand((t_tot, m, h), dtype=torch.bfloat16, device=dev) * 0.5
    pool_got = torch.randn((2, h, dv, dk), dtype=torch.float32, device=dev) * 0.1
    pool_ref = pool_got.clone()

    gdp_ordered_prefill.is_valid(q, k, v, g, beta, pool_got, slots, resumed, cu)
    out_got = gdp_ordered_prefill(q, k, v, g, beta, pool_got, slots, resumed, cu)
    out_ref = gdp_ordered_prefill.reference(q, k, v, g, beta, pool_ref, slots, resumed, cu)
    torch.testing.assert_close(out_got, out_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(pool_got, pool_ref, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cell", gdp_chunked_prefill.CELLS, ids=lambda c: c.why)
def test_gdp_chunked_prefill_cells(cell):
    dev = torch.device("cuda")
    torch.manual_seed(4)
    lengths = cell.spec["lengths"]
    h, m, dk, dv = cell.spec["heads"], cell.spec["m"], 128, 64
    t_tot = sum(lengths)
    bounds = [0]
    for ln in lengths:
        bounds.append(bounds[-1] + ln)
    cu = torch.tensor(bounds, dtype=torch.int32, device=dev)
    slots = torch.arange(len(lengths), dtype=torch.int32, device=dev)
    resumed = torch.tensor([True, False][: len(lengths)], dtype=torch.bool, device=dev)
    q = torch.randn((t_tot, h, dk), dtype=torch.bfloat16, device=dev) * 0.2
    k = torch.randn((t_tot, m, h, dk), dtype=torch.bfloat16, device=dev) * 0.2
    v = torch.randn((t_tot, m, h, dv), dtype=torch.bfloat16, device=dev) * 0.2
    g = -torch.rand((t_tot, h), dtype=torch.float32, device=dev)
    beta = torch.rand((t_tot, m, h), dtype=torch.bfloat16, device=dev) * 0.5
    pool_got = torch.randn((len(lengths), h, dv, dk), dtype=torch.float32, device=dev) * 0.1
    pool_ref = pool_got.clone()

    gdp_chunked_prefill.is_valid(q, k, v, g, beta, pool_got, slots, resumed, cu)
    if not supports_chunked_prefill(q, k, v, g, beta, pool_got, max(lengths) + 2048):
        pytest.skip("cuDNN GDP op or sm_100/sm_103 GPU unavailable")
    out_got = gdp_chunked_prefill(q, k, v, g, beta, pool_got, slots, resumed, cu, True)
    out_ref = gdp_chunked_prefill.reference(q, k, v, g, beta, pool_ref, slots, resumed, cu, True)
    torch.testing.assert_close(out_got, out_ref, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(pool_got, pool_ref, atol=5e-2, rtol=5e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="Requires sm_100 or sm_103 GPU",
)
@pytest.mark.parametrize("cell", gdp_replay_decode_op.CELLS, ids=lambda c: c.why)
def test_gdp_replay_decode_zeroes_inactive_nan_padding(cell):
    """Verify gdp_conv_replay zeroes slot=-1 padding rows on FP16 checkpoints."""
    from tensorrt_llm._torch.modules.nemotron_shortcut.gdp_replay_state import (
        get_gdp_replay_kernels,
    )

    dev = torch.device("cuda")
    torch.manual_seed(5)
    gdp_op, conv_math = get_gdp_replay_kernels()
    batch, tokens, heads = cell.spec["batch"], cell.spec["tokens"], cell.spec["heads"]
    dv, dk, m = conv_math.DV, conv_math.DK, conv_math.NU
    conv_ch = conv_math.C_HEAD * heads
    ring_s = gdp_op.hist_slots(tokens)
    conv_rows = gdp_op.conv_state_rows(tokens)

    in_proj = (
        torch.randn((batch * tokens, conv_ch + (m + 1) * heads), dtype=torch.bfloat16, device=dev)
        * 0.2
    )
    conv_in = in_proj[:, :conv_ch]
    ab = in_proj[:, conv_ch:]
    conv_w = torch.randn((conv_ch, 4), dtype=torch.bfloat16, device=dev) * 0.2
    conv_ring = torch.randn((2, conv_rows, conv_ch), dtype=torch.bfloat16, device=dev) * 0.2
    gate_params = torch.zeros((2, heads), dtype=torch.float32, device=dev)
    checkpoint = torch.randn((2, heads, dv, dk), dtype=torch.float16, device=dev) * 0.1
    k_ring = torch.zeros((2, heads, 2, ring_s, m, dk), dtype=torch.float16, device=dev)
    u_ring = torch.zeros((2, heads, 2, ring_s, m, dv), dtype=torch.float16, device=dev)
    g_ring = torch.zeros((2, heads, 2, ring_s), dtype=torch.float32, device=dev)
    # Row 0 active (slot=0), Row 1 CUDA-graph padding (slot=-1).
    slots = torch.tensor([0, -1], dtype=torch.int32, device=dev)
    base = torch.zeros((batch,), dtype=torch.int32, device=dev)
    hist_len = torch.zeros((batch,), dtype=torch.int32, device=dev)
    ring_bank = torch.zeros((batch,), dtype=torch.int32, device=dev)
    valid_len = torch.tensor([tokens, 0], dtype=torch.int32, device=dev)
    rand_seed = torch.tensor([12345], dtype=torch.int64, device=dev)
    ws = torch.empty(gdp_op.workspace_bytes(tokens, batch, heads), dtype=torch.uint8, device=dev)
    z = torch.randn((batch * tokens, heads * dv), dtype=torch.bfloat16, device=dev) * 0.2
    nw = torch.ones((heads * dv,), dtype=torch.bfloat16, device=dev)
    # Pre-fill output buffer with NaNs to confirm zero_inactive_out=True zeroes padding rows.
    out_got = torch.full((batch, tokens, heads, dv), float("nan"), dtype=torch.bfloat16, device=dev)
    out_ref = out_got.clone()

    gdp_replay_decode_op.is_valid(
        conv_in,
        ab,
        conv_w,
        conv_ring,
        gate_params,
        checkpoint,
        k_ring,
        u_ring,
        g_ring,
        slots,
        base,
        hist_len,
        ring_bank,
        valid_len,
        rand_seed,
        dk**-0.5,
        9,
        ws,
        z,
        nw,
        1e-6,
        -5.0,
        out_got,
    )
    gdp_replay_decode_op(
        conv_in,
        ab,
        conv_w,
        conv_ring,
        gate_params,
        checkpoint,
        k_ring,
        u_ring,
        g_ring,
        slots,
        base,
        hist_len,
        ring_bank,
        valid_len,
        rand_seed,
        dk**-0.5,
        9,
        ws,
        z,
        nw,
        1e-6,
        -5.0,
        out_got,
    )
    gdp_replay_decode_op.reference(
        conv_in,
        ab,
        conv_w,
        conv_ring,
        gate_params,
        checkpoint,
        k_ring,
        u_ring,
        g_ring,
        slots,
        base,
        hist_len,
        ring_bank,
        valid_len,
        rand_seed,
        dk**-0.5,
        9,
        ws,
        z,
        nw,
        1e-6,
        -5.0,
        out_ref,
    )
    # Padding row 1 must be exact zeros (zero NaN/Inf contamination).
    assert not torch.isnan(out_got).any()
    assert (out_got[1] == 0).all()
    torch.testing.assert_close(out_got[0], out_ref[0], atol=5e-2, rtol=5e-2)

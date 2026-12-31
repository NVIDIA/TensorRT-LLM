# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU config/scale-layout tests and SM103 GPU tests for `ml4_mx_gemv` and `ml4_mx_gemv_swiglu`."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ssmax_scaling_fused_q import (  # noqa: E501
    ssmax_scaling_fused_q,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.ml4_mx_gemv import (  # noqa: E501
    ML4_GEMV_CONFIGS,
    ML4_GEMV_MAX_M,
    ML4_PROJECTIONS,
    ar_push_tuple_from_lamport,
    get_config,
    ml4_mx_gemv,
    ml4_mx_gemv_swiglu,
    prepare_r128c4_weight_scale,
    r128c4_to_deepgemm_weight_scale,
    serves,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

_IS_SM103 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)
_requires_sm103 = pytest.mark.skipif(not _IS_SM103, reason="requires GB300/SM103")


def _input(m: int, k: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda", generator=gen)
    exponents = torch.randint(-12, 13, (m, k // 128, 1), device="cuda", generator=gen)
    x.copy_(torch.ldexp(x.reshape(m, k // 128, 128).float(), exponents).reshape(m, k))
    x[0, :128] = 0
    return x.contiguous()


def _weights(n: int, k: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w = _input(n, k, seed)
    w_q, ws_dg = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(w, False)
    ws_r128c4 = prepare_r128c4_weight_scale(ws_dg, k)
    return w_q, ws_r128c4, ws_dg


@pytest.mark.cpu_only
def test_gemv_shapes_and_dual_scale_roundtrip() -> None:
    """Configured ML4 SM103 shapes respect per-shape GB300 cutoffs and dual-scale roundtrips."""
    for name, (n, k) in ML4_PROJECTIONS.items():
        if (n, k) not in ML4_GEMV_CONFIGS:
            assert not serves(n, k, 4, x_bf16=True), f"expected DeepGEMM fallback for {name}"
            continue
        cfg = get_config(n, k, m=4)
        assert cfg is not None, f"missing config for {name}"
        for m in (1, 4, 8, 16, 32):
            cfg_m = get_config(n, k, m=m)
            assert cfg_m is not None, (name, m)
            if m <= 8:
                assert serves(n, k, m, x_bf16=True), (name, m)
        max_m = ML4_GEMV_MAX_M[(n, k)]
        assert not serves(n, k, max_m + 1, x_bf16=True), (name, max_m)
    assert serves(6144, 1536, 8, x_bf16=True, x_swiglu=True)
    assert not serves(6144, 1536, 16, x_bf16=True, x_swiglu=True)
    assert serves(6144, 768, 16, x_bf16=True, x_swiglu=True)
    assert not serves(6144, 768, 20, x_bf16=True, x_swiglu=True)
    assert serves(6144, 384, 16, x_bf16=True, x_swiglu=True)
    assert not serves(6144, 6144, 4, x_bf16=True, x_swiglu=True)
    assert get_config(6144, 1536, m=8) == (4, 3, 0)
    assert get_config(6144, 1536, m=16) == (2, 6, 0)
    assert get_config(6144, 1536, m=32) == (2, 6, 0)
    assert get_config(6144, 2048, m=16) == (4, 4, 0)
    assert get_config(6144, 2048, m=32) == (2, 4, 0)
    for m in (12, 16, 20, 24, 28, 32):
        assert serves(6144, 1536, m, x_bf16=True)
        assert serves(6144, 2048, m, x_bf16=True)
        assert serves(6144, 768, m, x_bf16=True)

    gen = torch.Generator().manual_seed(42)
    for n, k in ((512, 6144), (2048, 6144), (6144, 2048), (6144, 768), (6144, 384)):
        k_blk = k // 128
        words = (k_blk + 3) // 4
        exps = torch.randint(100, 150, (n // 128, k_blk), dtype=torch.int64, generator=gen)
        padded = torch.zeros((n // 128, words * 4), dtype=torch.int64)
        padded[:, :k_blk] = exps
        packed = (
            padded[:, 0::4]
            | (padded[:, 1::4] << 8)
            | (padded[:, 2::4] << 16)
            | (padded[:, 3::4] << 24)
        )
        packed = torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)
        dg_sf = packed.repeat_interleave(128, dim=0).t().contiguous().t()
        r128c4 = prepare_r128c4_weight_scale(dg_sf, k)
        roundtrip = r128c4_to_deepgemm_weight_scale(r128c4, n, k)
        assert roundtrip.shape == dg_sf.shape and roundtrip.stride() == (1, n)
        assert torch.equal(roundtrip, dg_sf)


@_requires_sm103
@pytest.mark.parametrize("cell", ml4_mx_gemv.CELLS, ids=[c.why[:48] for c in ml4_mx_gemv.CELLS])
def test_ml4_mx_gemv_cells(cell, certifying) -> None:  # noqa: F811
    certifying(ml4_mx_gemv)
    m, n, k = cell.spec["m"], cell.spec["n"], cell.spec["k"]
    w, ws_r128c4, ws_dg = _weights(n, k, seed=101 + n + k)
    x = _input(m, k, seed=202 + m)
    out = ml4_mx_gemv(x, w, ws_r128c4, weight_scale_dg=ws_dg)
    assert out is not None
    expected = ml4_mx_gemv.reference(x, w, ws_r128c4)
    assert_within_ulp(out, expected, element_ulp=4.0, rms_ulp=2.0)
    if m > 48:
        out_no_dg = ml4_mx_gemv(x, w, ws_r128c4)
        assert torch.equal(out_no_dg.view(torch.int16), out.view(torch.int16))


@_requires_sm103
@pytest.mark.parametrize(
    "cell", ml4_mx_gemv_swiglu.CELLS, ids=[c.why[:48] for c in ml4_mx_gemv_swiglu.CELLS]
)
def test_ml4_mx_gemv_swiglu_cells(cell, certifying) -> None:  # noqa: F811
    certifying(ml4_mx_gemv_swiglu)
    m, n, k = cell.spec["m"], cell.spec["n"], cell.spec["k"]
    w, ws_r128c4, ws_dg = _weights(n, k, seed=707 + k)
    gu = torch.randn((m, 2 * k), dtype=torch.bfloat16, device="cuda")
    out = ml4_mx_gemv_swiglu(gu, w, ws_r128c4, weight_scale_dg=ws_dg)
    assert out is not None
    expected = ml4_mx_gemv_swiglu.reference(gu, w, ws_r128c4)
    assert_within_ulp(out, expected, element_ulp=4.0, rms_ulp=2.0)


@_requires_sm103
def test_ml4_mx_gemv_cuda_graph_replay() -> None:
    """CUDA-graph capture and replay matches eager output bitwise across fresh inputs."""
    m, n, k = 8, 2048, 6144
    w, ws_r128c4, ws_dg = _weights(n, k, seed=313)
    x = _input(m, k, seed=414)
    eager0 = ml4_mx_gemv(x, w, ws_r128c4, weight_scale_dg=ws_dg)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = ml4_mx_gemv(x, w, ws_r128c4, weight_scale_dg=ws_dg)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured.view(torch.int16), eager0.view(torch.int16))
    x.copy_(_input(m, k, seed=515))
    graph.replay()
    torch.cuda.synchronize()
    eager1 = ml4_mx_gemv(x, w, ws_r128c4, weight_scale_dg=ws_dg)
    assert torch.equal(captured.view(torch.int16), eager1.view(torch.int16))


@pytest.mark.cpu_only
def test_ar_push_tuple_from_lamport_validation() -> None:
    """`ar_push_tuple_from_lamport` validates multicast base and world size."""
    from types import SimpleNamespace

    state = torch.zeros(6, dtype=torch.int32)
    ws = SimpleNamespace(multicast_base=0x20000, world=4, max_rows=16384, rank=2, state=state)
    tup = ar_push_tuple_from_lamport(ws, ar_push=1)
    assert tup == (0x20000, state.data_ptr(), 2, 4, 16384, 1, 1)
    ws_no_mc = SimpleNamespace(multicast_base=0, world=4, max_rows=16384, rank=0, state=state)
    assert ar_push_tuple_from_lamport(ws_no_mc) is None
    ws_bad_world = SimpleNamespace(
        multicast_base=0x20000, world=2, max_rows=16384, rank=0, state=state
    )
    assert ar_push_tuple_from_lamport(ws_bad_world) is None


@_requires_sm103
@pytest.mark.parametrize("n", (2048, 1024, 512))
@pytest.mark.parametrize("m", (1, 2, 4, 8))
@pytest.mark.parametrize("rope", (True, False))
def test_ml4_mx_gemv_wq_ssmax_exact_parity(n: int, m: int, rope: bool) -> None:
    """Fused wq + ssmax epilogue matches unfused ml4_mx_gemv + ssmax_scaling_fused_q bitwise."""
    k = 6144
    heads = n // 128
    w, ws_r128c4, ws_dg = _weights(n, k, seed=900 + n)
    x = _input(m, k, seed=950 + m)
    gen = torch.Generator(device="cuda").manual_seed(1100 + n + m + int(rope))
    # Exercise 0, negative padding clamp, mid-context, and 1M-1 boundary positions.
    pos_vals = [0, 1048575, -1, 355123, 17, 65535, 524288, 1023][:m]
    pos = torch.tensor(pos_vals, dtype=torch.int32, device="cuda")
    ss_s = (torch.rand((heads,), generator=gen, device="cuda") * 0.66 - 0.08).to(torch.bfloat16)
    ss_b = (torch.rand((heads,), generator=gen, device="cuda") * 0.70 + 0.90).to(torch.bfloat16)

    fq_ref = torch.full((m, heads, 576), 3.25, dtype=torch.bfloat16, device="cuda")
    fq_fused = fq_ref.clone()
    q_ref = ml4_mx_gemv(x, w, ws_r128c4, weight_scale_dg=ws_dg)
    q_ref3 = q_ref.view(m, heads, 128)
    ssmax_scaling_fused_q(q_ref3, pos, ss_s, ss_b, q_ref3, fq_ref[..., 512:], rope)

    q_fused = ml4_mx_gemv(
        x, w, ws_r128c4, weight_scale_dg=ws_dg, ssmax=(pos, ss_s, ss_b, fq_fused[..., 512:], rope)
    )
    assert torch.equal(q_fused.view(torch.int16), q_ref.view(torch.int16))
    assert torch.equal(fq_fused.view(torch.int16), fq_ref.view(torch.int16))


@_requires_sm103
def test_ml4_mx_gemv_wq_ssmax_cuda_graph_and_i64_pos() -> None:
    """Fused wq + ssmax captures cleanly into a CUDA graph and supports int64 positions."""
    m, n, k = 4, 2048, 6144
    heads = n // 128
    w, ws_r128c4, ws_dg = _weights(n, k, seed=1313)
    x = _input(m, k, seed=1414)
    gen = torch.Generator(device="cuda").manual_seed(1515)
    pos = torch.tensor([0, 128, 32768, 1048575], dtype=torch.int64, device="cuda")
    ss_s = (torch.rand((heads,), generator=gen, device="cuda") * 0.66 - 0.08).to(torch.bfloat16)
    ss_b = (torch.rand((heads,), generator=gen, device="cuda") * 0.70 + 0.90).to(torch.bfloat16)
    fq = torch.zeros((m, heads, 576), dtype=torch.bfloat16, device="cuda")

    eager0 = ml4_mx_gemv(
        x, w, ws_r128c4, weight_scale_dg=ws_dg, ssmax=(pos, ss_s, ss_b, fq[..., 512:], True)
    )
    fq_eager0 = fq.clone()
    fq.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = ml4_mx_gemv(
            x, w, ws_r128c4, weight_scale_dg=ws_dg, ssmax=(pos, ss_s, ss_b, fq[..., 512:], True)
        )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured.view(torch.int16), eager0.view(torch.int16))
    assert torch.equal(fq.view(torch.int16), fq_eager0.view(torch.int16))

    x.copy_(_input(m, k, seed=1616))
    pos.copy_(torch.tensor([500000, -5, 1, 999999], dtype=torch.int64, device="cuda"))
    graph.replay()
    torch.cuda.synchronize()
    fq_ref = torch.zeros_like(fq)
    q_ref = ml4_mx_gemv(x, w, ws_r128c4, weight_scale_dg=ws_dg)
    q_ref3 = q_ref.view(m, heads, 128)
    ssmax_scaling_fused_q(q_ref3, pos, ss_s, ss_b, q_ref3, fq_ref[..., 512:], True)
    assert torch.equal(captured.view(torch.int16), q_ref.view(torch.int16))
    assert torch.equal(fq.view(torch.int16), fq_ref.view(torch.int16))


@_requires_sm103
@pytest.mark.parametrize("n", (2048, 1024, 512))
@pytest.mark.parametrize("m", (1, 4, 16, 32))
@pytest.mark.parametrize("rope", (True, False))
def test_ml4_mx_gemv_wq_ssmax_rope_exact_parity(n: int, m: int, rope: bool) -> None:
    """Fused wq + ssmax + q_pe RoPE matches unfused ml4_mx_gemv + ssmax_scaling_fused_q bitwise."""
    k = 6144
    heads = n // 128
    w, ws_r128c4, ws_dg = _weights(n, k, seed=1700 + n)
    x = _input(m, k, seed=1750 + m)
    gen = torch.Generator(device="cuda").manual_seed(1800 + n + m + int(rope))
    pos = torch.randint(-2, 4096, (m,), generator=gen, device="cuda", dtype=torch.int32)
    pos[0] = 0
    if m > 1:
        pos[-1] = 4095
    ss_s = (torch.rand((heads,), generator=gen, device="cuda") * 0.66 - 0.08).to(torch.bfloat16)
    ss_b = (torch.rand((heads,), generator=gen, device="cuda") * 0.70 + 0.90).to(torch.bfloat16)
    ang = torch.randn((4096, 32), generator=gen, device="cuda", dtype=torch.float32)
    rope_table = torch.cat([ang.cos(), ang.sin()], dim=1).contiguous()

    fq_ref = torch.full((m, heads, 576), 2.5, dtype=torch.bfloat16, device="cuda")
    fq_fused = fq_ref.clone()
    q_ref = ml4_mx_gemv(x, w, ws_r128c4, weight_scale_dg=ws_dg)
    q_ref3 = q_ref.view(m, heads, 128)
    ssmax_scaling_fused_q(
        q_ref3, pos, ss_s, ss_b, q_ref3, fq_ref[..., 512:], rope, rope_table=rope_table
    )

    q_fused = ml4_mx_gemv(
        x,
        w,
        ws_r128c4,
        weight_scale_dg=ws_dg,
        ssmax=(pos, ss_s, ss_b, fq_fused[..., 512:], rope, rope_table),
    )
    assert torch.equal(q_fused.view(torch.int16), q_ref.view(torch.int16))
    assert torch.equal(fq_fused.view(torch.int16), fq_ref.view(torch.int16))


@_requires_sm103
@pytest.mark.parametrize(
    "m,k", [(16, 1536), (16, 768), (24, 768), (32, 768), (36, 1536), (52, 768)]
)
def test_ml4_mx_gemv_swiglu_midm_and_fallback(m: int, k: int) -> None:
    """Verify SwiGLU fused M=16, TP8 k=768 M=24..32, and fused silu+fp8 DeepGEMM fallback."""
    n = 6144
    w, ws_r128c4, ws_dg = _weights(n, k, seed=2100 + m + k)
    gu = torch.randn((m, 2 * k), dtype=torch.bfloat16, device="cuda")
    out = ml4_mx_gemv_swiglu(gu, w, ws_r128c4, weight_scale_dg=ws_dg)
    expected = ml4_mx_gemv_swiglu.reference(gu, w, ws_r128c4)
    assert_within_ulp(out, expected, element_ulp=4.0, rms_ulp=2.0)


@pytest.mark.cpu_only
def test_ml4_mx_gemv_swiglu_fallback_forwards_use_pdl(monkeypatch) -> None:
    """SwiGLU fallback shape (m=16, n=6144, k=1536) forwards `use_pdl` to `ml4_mx_gemv`."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm import (  # noqa: E501
        ml4_mx_gemv as mod,
    )

    m, n, k = 16, 6144, 1536
    assert not serves(n, k, m, x_bf16=True, x_swiglu=True)
    assert serves(n, k, m, x_bf16=True)

    seen_pdl: list[bool | None] = []
    monkeypatch.setattr(mod, "_silu_and_mul", lambda gu: gu[:, :k])
    monkeypatch.setattr(
        mod,
        "ml4_mx_gemv",
        lambda act, w, ws, *, weight_scale_dg=None, use_pdl=None: (
            seen_pdl.append(use_pdl) or torch.empty((act.shape[0], w.shape[0]), dtype=act.dtype)
        ),
    )

    gu = torch.empty((m, 2 * k), dtype=torch.bfloat16)
    w = torch.empty((n, k), dtype=torch.uint8)
    ws = torch.empty((1,), dtype=torch.uint8)
    for flag in (False, True):
        out = ml4_mx_gemv_swiglu(gu, w, ws, use_pdl=flag)
        assert out.shape == (m, n)
    assert seen_pdl == [False, True]


@_requires_sm103
def test_ml4_mx_gemv_swiglu_fallback_pdl_cache_keys() -> None:
    """Fallback (m=16, n=6144, k=1536) with `use_pdl=False` adds no `use_pdl=True` cache entry."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm import (  # noqa: E501
        ml4_mx_gemv as mod,
    )

    m, n, k = 16, 6144, 1536
    w, ws_r128c4, ws_dg = _weights(n, k, seed=2200)
    gu = torch.randn((m, 2 * k), dtype=torch.bfloat16, device="cuda")

    def _shape_keys(pdl: bool) -> set[tuple]:
        return {key for key in mod._COMPILED if key[0] == n and key[1] == k and key[-1] is pdl}

    before_true = _shape_keys(True)
    out_off = ml4_mx_gemv_swiglu(gu, w, ws_r128c4, weight_scale_dg=ws_dg, use_pdl=False)
    assert _shape_keys(True) == before_true
    assert _shape_keys(False)

    out_on = ml4_mx_gemv_swiglu(gu, w, ws_r128c4, weight_scale_dg=ws_dg, use_pdl=True)
    assert _shape_keys(True)
    expected = ml4_mx_gemv_swiglu.reference(gu, w, ws_r128c4)
    assert_within_ulp(out_off, expected, element_ulp=4.0, rms_ulp=2.0)
    assert_within_ulp(out_on, expected, element_ulp=4.0, rms_ulp=2.0)

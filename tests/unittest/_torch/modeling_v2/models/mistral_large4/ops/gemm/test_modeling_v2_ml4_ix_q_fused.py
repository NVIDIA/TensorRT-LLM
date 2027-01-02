# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU config/math tests and SM103 GPU tests for single-launch fused Indexer Q (`ml4_ix_q_fused`)."""

from __future__ import annotations

import math

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.ml4_ix_q_fused import (  # noqa: E501
    DEFAULT_CONFIG,
    HEAD_DIM,
    HEADS,
    K_IN,
    N_OUT,
    N_TILES,
    ROPE_DIM,
    IxQFusedConfig,
    exact_log_bf16_host,
    get_config,
    ml4_ix_q_fused,
    serves,
    smem_bytes,
    tmem_cols,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.ml4_mx_gemv import (  # noqa: E501
    prepare_r128c4_weight_scale,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

_IS_SM103 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)
_requires_sm103 = pytest.mark.skipif(not _IS_SM103, reason="requires GB300/SM103")


@pytest.mark.cpu_only
def test_ix_q_fused_sm103_config_and_log_helper() -> None:
    """Default config fits in one GB300 wave (128 <= 152 SMs) and Cody-Waite log matches math.log."""
    cfg = get_config()
    assert cfg is not None and cfg == DEFAULT_CONFIG
    assert N_TILES * cfg.split <= 152
    assert smem_bytes(cfg) <= 220 * 1024
    assert tmem_cols(cfg.ring, 48 // cfg.split, cfg.a_tmem) <= 512
    for m in (1, 4, 5, 8):
        assert serves(m)
    assert not serves(9)
    assert serves(8, cfg=DEFAULT_CONFIG)
    assert not serves(9, cfg=DEFAULT_CONFIG)
    for pos in (0, 1, 7, 128, 2048, 65535, 1048575):
        got = exact_log_bf16_host(pos)
        ref = math.log(pos + 1.0)
        assert abs(got - ref) <= 1e-6 * max(1.0, abs(ref)), (pos, got, ref)


def _make_inputs(m: int, seed: int, *, rope: bool = True, max_pos: int = 65536):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((m, K_IN), dtype=torch.bfloat16, device="cuda", generator=gen).contiguous()
    ln_w = (
        torch.rand((K_IN,), dtype=torch.float32, device="cuda", generator=gen) * 0.25 + 0.88
    ).to(torch.bfloat16)
    ln_b = (torch.randn((K_IN,), dtype=torch.float32, device="cuda", generator=gen) * 0.05).to(
        torch.bfloat16
    )
    w_bf16 = torch.randn((N_OUT, K_IN), dtype=torch.bfloat16, device="cuda", generator=gen)
    w, ws_dg = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(w_bf16, False)
    ws = prepare_r128c4_weight_scale(ws_dg, K_IN)
    wp = (
        torch.randn((HEADS, K_IN), dtype=torch.bfloat16, device="cuda", generator=gen) * 0.02
    ).contiguous()
    pos = torch.randint(0, max_pos, (m,), dtype=torch.int32, device="cuda", generator=gen)
    pos[0] = max_pos - 1
    ssmax_s = (
        torch.rand((HEADS,), dtype=torch.float32, device="cuda", generator=gen) * 0.11 - 0.045
    ).to(torch.bfloat16)
    ssmax_b = (
        torch.rand((HEADS,), dtype=torch.float32, device="cuda", generator=gen) * 0.07 + 0.975
    ).to(torch.bfloat16)
    if rope:
        theta = torch.randn(
            (max_pos, ROPE_DIM // 2), dtype=torch.float32, device="cuda", generator=gen
        )
        cos_sin = torch.cat(
            [
                torch.cos(theta).to(torch.bfloat16).float(),
                torch.sin(theta).to(torch.bfloat16).float(),
            ],
            dim=-1,
        ).contiguous()
    else:
        cos_sin = torch.cat(
            [
                torch.ones((max_pos, ROPE_DIM // 2), dtype=torch.float32, device="cuda"),
                torch.zeros((max_pos, ROPE_DIM // 2), dtype=torch.float32, device="cuda"),
            ],
            dim=-1,
        ).contiguous()
    kw = torch.zeros((m, HEAD_DIM + HEADS), dtype=torch.bfloat16, device="cuda")
    kw[:, HEAD_DIM:] = (x.float() @ wp.float().t()).to(torch.bfloat16)
    return dict(
        x=x,
        ln_w=ln_w,
        ln_b=ln_b,
        w=w,
        ws=ws,
        ws_dg=ws_dg,
        wp=wp,
        kw_w=kw[:, HEAD_DIM:],
        pos=pos,
        ssmax_s=ssmax_s,
        ssmax_b=ssmax_b,
        cos_sin=cos_sin,
        eps=1e-6,
        weight_scale=1.0 / math.sqrt(HEAD_DIM),
    )


def _assert_parity(q_fp8, weights, ref_q_fp8, ref_weights) -> None:
    eff = q_fp8.float() * weights.unsqueeze(-1)
    ref_eff = ref_q_fp8.float() * ref_weights.unsqueeze(-1)
    rel_rms = (eff - ref_eff).pow(2).mean().sqrt() / (ref_eff.pow(2).mean().sqrt() + 1e-8)
    assert rel_rms.item() < 0.015, f"effective indexer Q rel_rms too high: {rel_rms.item():.6f}"
    w_rel = (weights - ref_weights).abs().max() / (ref_weights.abs().max() + 1e-8)
    assert w_rel.item() < 0.02, f"weights max rel diff too high: {w_rel.item():.6f}"


@_requires_sm103
@pytest.mark.parametrize(
    "cell", ml4_ix_q_fused.CELLS, ids=[c.why[:48] for c in ml4_ix_q_fused.CELLS]
)
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(ml4_ix_q_fused)
    m, rope = cell.spec["m"], cell.spec["rope"]
    inp = _make_inputs(m, seed=1200 + m * 7 + int(rope), rope=rope)
    q_out = torch.empty((m, HEADS, HEAD_DIM), dtype=torch.float8_e4m3fn, device="cuda")
    w_out = torch.empty((m, HEADS), dtype=torch.float32, device="cuda")
    args = (
        inp["x"],
        inp["ln_w"],
        inp["ln_b"],
        inp["eps"],
        inp["w"],
        inp["ws"],
        inp["pos"],
        inp["ssmax_s"],
        inp["ssmax_b"],
        inp["cos_sin"],
        inp["weight_scale"],
        q_out,
        w_out,
    )
    ref_q, ref_w = ml4_ix_q_fused.reference(*args, wp=inp["wp"])
    assert ml4_ix_q_fused(*args, wp=inp["wp"], kw_w=inp["kw_w"], weight_scale_dg=inp["ws_dg"])
    _assert_parity(q_out, w_out, ref_q, ref_w)


@_requires_sm103
def test_external_kw_w_and_cuda_graph_replay() -> None:
    """External `kw_w` mode (default cluster & L2), explicit M=8 fused, and CUDA-graph replay."""
    inp = _make_inputs(4, seed=901, rope=True)
    q_out = torch.empty((4, HEADS, HEAD_DIM), dtype=torch.float8_e4m3fn, device="cuda")
    w_out = torch.empty((4, HEADS), dtype=torch.float32, device="cuda")
    args = (
        inp["x"],
        inp["ln_w"],
        inp["ln_b"],
        inp["eps"],
        inp["w"],
        inp["ws"],
        inp["pos"],
        inp["ssmax_s"],
        inp["ssmax_b"],
        inp["cos_sin"],
        inp["weight_scale"],
        q_out,
        w_out,
    )
    l2_cfg = IxQFusedConfig("l2", 6, 4, False, True, False)
    ref_q, ref_w = ml4_ix_q_fused.reference(*args, kw_w=inp["kw_w"])
    assert ml4_ix_q_fused(*args, kw_w=inp["kw_w"], cfg=l2_cfg)
    _assert_parity(q_out, w_out, ref_q, ref_w)

    # Explicit max_m=8 fused kernel verification (including large channel-0 outlier)
    inp8 = _make_inputs(8, seed=908, rope=True)
    inp8["x"][:, 0] = 200.0
    inp8["kw_w"] = (inp8["x"].float() @ inp8["wp"].float().t()).to(torch.bfloat16)
    q8 = torch.empty((8, HEADS, HEAD_DIM), dtype=torch.float8_e4m3fn, device="cuda")
    w8 = torch.empty((8, HEADS), dtype=torch.float32, device="cuda")
    args8 = (
        inp8["x"],
        inp8["ln_w"],
        inp8["ln_b"],
        inp8["eps"],
        inp8["w"],
        inp8["ws"],
        inp8["pos"],
        inp8["ssmax_s"],
        inp8["ssmax_b"],
        inp8["cos_sin"],
        inp8["weight_scale"],
        q8,
        w8,
    )
    ref_q8, ref_w8 = ml4_ix_q_fused.reference(*args8, kw_w=inp8["kw_w"])
    assert ml4_ix_q_fused(*args8, kw_w=inp8["kw_w"], cfg=DEFAULT_CONFIG)
    _assert_parity(q8, w8, ref_q8, ref_w8)

    assert ml4_ix_q_fused(*args, kw_w=inp["kw_w"])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert ml4_ix_q_fused(*args, kw_w=inp["kw_w"])
    for step in range(3):
        fresh = _make_inputs(4, seed=1000 + step, rope=True)
        inp["x"].copy_(fresh["x"])
        inp["pos"].copy_(fresh["pos"])
        inp["kw_w"].copy_(fresh["kw_w"])
        graph.replay()
        torch.cuda.synchronize()
        rq, rw = ml4_ix_q_fused.reference(*args, kw_w=inp["kw_w"])
        _assert_parity(q_out, w_out, rq, rw)


@_requires_sm103
def test_out_of_range_and_negative_positions_clamped() -> None:
    """Negative and out-of-range positions clamp to [0, cos_sin.shape[0] - 1] without NaN/OOB."""
    max_pos = 128
    inp = _make_inputs(4, seed=1401, rope=True, max_pos=max_pos)
    raw_pos = torch.tensor([-1, -4096, max_pos, max_pos + 10000], dtype=torch.int32, device="cuda")
    clamped_pos = raw_pos.clamp(0, max_pos - 1)
    q_out = torch.empty((4, HEADS, HEAD_DIM), dtype=torch.float8_e4m3fn, device="cuda")
    w_out = torch.empty((4, HEADS), dtype=torch.float32, device="cuda")
    ref_args = (
        inp["x"],
        inp["ln_w"],
        inp["ln_b"],
        inp["eps"],
        inp["w"],
        inp["ws"],
        clamped_pos,
        inp["ssmax_s"],
        inp["ssmax_b"],
        inp["cos_sin"],
        inp["weight_scale"],
        q_out,
        w_out,
    )
    ref_q, ref_w = ml4_ix_q_fused.reference(*ref_args, wp=inp["wp"])

    raw_args = (
        inp["x"],
        inp["ln_w"],
        inp["ln_b"],
        inp["eps"],
        inp["w"],
        inp["ws"],
        raw_pos,
        inp["ssmax_s"],
        inp["ssmax_b"],
        inp["cos_sin"],
        inp["weight_scale"],
        q_out,
        w_out,
    )
    assert ml4_ix_q_fused(*raw_args, wp=inp["wp"])
    torch.cuda.synchronize()
    assert not torch.isnan(q_out.float()).any() and not torch.isnan(w_out).any()
    _assert_parity(q_out, w_out, ref_q, ref_w)

    l2_cfg = IxQFusedConfig("l2", 6, 4, False, True, False)
    assert ml4_ix_q_fused(*raw_args, kw_w=inp["kw_w"], cfg=l2_cfg)
    torch.cuda.synchronize()
    assert not torch.isnan(q_out.float()).any() and not torch.isnan(w_out).any()
    _assert_parity(q_out, w_out, ref_q, ref_w)


@_requires_sm103
def test_single_row_identity_table_and_odd_k_tiles_inline_wp() -> None:
    """1-row table preserves SSMax pos; odd K tiles (split=16 -> 3) cover suffix 4096..6143."""
    q_o = torch.empty((2, HEADS, HEAD_DIM), dtype=torch.float8_e4m3fn, device="cuda")
    w_o = torch.empty((2, HEADS), dtype=torch.float32, device="cuda")
    ks = "x ln_w ln_b eps w ws pos ssmax_s ssmax_b cos_sin weight_scale".split()
    a = _make_inputs(2, seed=1501, rope=False, max_pos=1)
    a["pos"] = torch.tensor([127, 511], dtype=torch.int32, device="cuda")
    a["ssmax_s"].fill_(0.05)
    args = tuple(a[k] for k in ks) + (q_o, w_o)
    rq, rw = ml4_ix_q_fused.reference(*args, wp=a["wp"])
    assert ml4_ix_q_fused(*args, wp=a["wp"])
    _assert_parity(q_o, w_o, rq, rw)

    b = _make_inputs(2, seed=1601, rope=True)
    b["x"][:, :4096].zero_()
    b["wp"][:, :4096].zero_()
    b_args = tuple(b[k] for k in ks) + (q_o, w_o)
    rq, rw = ml4_ix_q_fused.reference(*b_args, wp=b["wp"])
    assert float(rw.abs().max().item()) > 0.0
    for c in (
        IxQFusedConfig("l2", 6, 4, False, True, False),
        IxQFusedConfig("l2", 16, 3, False, False, False),
        IxQFusedConfig("l2", 16, 3, True, False, False),
    ):
        q_o.fill_(float("nan"))
        w_o.fill_(float("nan"))
        assert ml4_ix_q_fused(*b_args, wp=b["wp"], cfg=c)
        _assert_parity(q_o, w_o, rq, rw)


@_requires_sm103
def test_triton_fp8_dg_prologues_and_midm_graph_replay() -> None:
    """Fused Triton LN/V-up FP8 DeepGEMM prologues match reference and capture cleanly at M=24."""
    from tensorrt_llm._torch.modeling_v2.catalog.gemm.bmm_out import bmm_out
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._fp8_dg_prologue_kernels import (  # noqa: E501
        layer_norm_fp8_quantize_dg,
        v_up_fp8_quantize_dg,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.norm.layer_norm import layer_norm
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_quantize_1x128_packed_ue8m0 import (  # noqa: E501
        fp8_quantize_1x128_packed_ue8m0,
    )

    gen = torch.Generator(device="cuda").manual_seed(2026)
    shifts = torch.tensor((0, 8, 16, 24), dtype=torch.int32, device="cuda")
    for m in (17, 20, 24, 43, 80, 256, 512):
        x = torch.randn((m, K_IN), dtype=torch.bfloat16, device="cuda", generator=gen)
        w = torch.ones((K_IN,), dtype=torch.bfloat16, device="cuda")
        b = torch.zeros((K_IN,), dtype=torch.bfloat16, device="cuda")
        ref_c, ref_s = fp8_quantize_1x128_packed_ue8m0(layer_norm(x, w, b, 1e-6))
        tri_c, tri_s = layer_norm_fp8_quantize_dg(x, w, b, 1e-6)
        if m <= 152:
            assert torch.equal(ref_s, tri_s), f"LN scale mismatch at M={m}"
            assert torch.equal(ref_c.view(torch.uint8), tri_c.view(torch.uint8)), (
                f"LN code mismatch at M={m}"
            )
        else:
            ours = ((tri_s.unsqueeze(-1) >> shifts) & 0xFF).reshape(m, -1)[:, : K_IN // 128]
            theirs = ((ref_s.unsqueeze(-1) >> shifts) & 0xFF).reshape(m, -1)[:, : K_IN // 128]
            scale_mismatch = (ours != theirs).float().mean().item()
            assert scale_mismatch <= 1e-3, f"LN scale mismatch {scale_mismatch:.6f} at M={m}"
            same_scale = (ours == theirs).repeat_interleave(128, dim=1)
            code_mismatch = (
                ((tri_c.view(torch.uint8) != ref_c.view(torch.uint8)) & same_scale)
                .float()
                .mean()
                .item()
            )
            assert code_mismatch <= 1e-3, f"LN code mismatch {code_mismatch:.6f} at M={m}"
            cos = torch.nn.functional.cosine_similarity(
                tri_c.float().reshape(1, -1), ref_c.float().reshape(1, -1)
            ).item()
            assert cos > 0.99999, f"LN cos_sim {cos:.7f} too low at M={m}"

    for rows in (64, 259):
        for heads in (4, 8, 16):
            lat = (
                torch.randn((rows, heads, 512), dtype=torch.bfloat16, device="cuda", generator=gen)
                * 0.2
            )
            v_b_t = (
                torch.randn((heads, 512, 128), dtype=torch.bfloat16, device="cuda", generator=gen)
                * 0.05
            )
            out_ref = torch.empty((rows, heads, 128), dtype=torch.bfloat16, device="cuda")
            bmm_out(lat.transpose(0, 1), v_b_t, out_ref.transpose(0, 1))
            ref_c, ref_s = fp8_quantize_1x128_packed_ue8m0(out_ref.reshape(rows, heads * 128))
            tri_c, tri_s = v_up_fp8_quantize_dg(lat, v_b_t)
            assert torch.equal(ref_s, tri_s), f"V-up scale mismatch at rows={rows}, heads={heads}"
            match_rate = (ref_c.view(torch.uint8) == tri_c.view(torch.uint8)).float().mean().item()
            assert match_rate > 0.995, f"V-up code match too low: {match_rate:.6f}"

    inp = _make_inputs(24, seed=924, rope=True)
    q_out = torch.empty((24, HEADS, HEAD_DIM), dtype=torch.float8_e4m3fn, device="cuda")
    w_out = torch.empty((24, HEADS), dtype=torch.float32, device="cuda")
    args = (
        inp["x"],
        inp["ln_w"],
        inp["ln_b"],
        inp["eps"],
        inp["w"],
        inp["ws"],
        inp["pos"],
        inp["ssmax_s"],
        inp["ssmax_b"],
        inp["cos_sin"],
        inp["weight_scale"],
        q_out,
        w_out,
    )
    ml4_ix_q_fused(*args, kw_w=inp["kw_w"], weight_scale_dg=inp["ws_dg"])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ml4_ix_q_fused(*args, kw_w=inp["kw_w"], weight_scale_dg=inp["ws_dg"])
    fresh = _make_inputs(24, seed=999, rope=True)
    inp["x"].copy_(fresh["x"])
    inp["pos"].copy_(fresh["pos"])
    inp["kw_w"].copy_(fresh["kw_w"])
    graph.replay()
    torch.cuda.synchronize()
    rq, rw = ml4_ix_q_fused.reference(*args, kw_w=inp["kw_w"])
    _assert_parity(q_out, w_out, rq, rw)

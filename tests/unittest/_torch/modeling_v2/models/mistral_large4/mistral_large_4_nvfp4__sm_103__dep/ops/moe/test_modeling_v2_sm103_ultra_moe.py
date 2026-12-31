# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the SM103a 2-CTA Ultra NVFP4 context-only MoE executor and weight layouts."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import quantize_nvfp4
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.common import (
    _NVFP4_SF_LINEAR,
    _NVFP4_SF_VEC,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep import (  # noqa: E501
    modeling as M,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep import (  # noqa: E501
    weights as W,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.moe.sm103_ultra_moe import (  # noqa: E501
    Sm103UltraMoeExecutor,
    sm103_ultra_moe,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.weight_table import _swizzle

_REQUIRES_SM103 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires a GB300/SM103 device",
)

_E2M1_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _dequant_raw_nvfp4(codes: torch.Tensor, scales_fp8: torch.Tensor) -> torch.Tensor:
    """Dequantize raw un-interleaved, un-swizzled NVFP4 codes + per-16 E4M3 scales to fp32."""
    u8 = codes.view(torch.uint8)
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=codes.device)
    lo = lut[(u8 & 0x0F).to(torch.int64)]
    hi = lut[((u8 >> 4) & 0x0F).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(*codes.shape[:-1], codes.shape[-1] * 2)
    s = scales_fp8.view(torch.float8_e4m3fn).to(torch.float32)
    s = s.reshape(*codes.shape[:-1], -1).repeat_interleave(_NVFP4_SF_VEC, dim=-1)
    return vals * s


def _raw_nvfp4_swiglu_moe_oracle(
    codes: torch.Tensor,
    scales: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    raw_fc1_w: torch.Tensor,
    raw_fc1_s: torch.Tensor,
    raw_fc2_w: torch.Tensor,
    raw_fc2_s: torch.Tensor,
    fc1_alpha: torch.Tensor,
    fc2_input_scale: torch.Tensor,
    fc2_alpha: torch.Tensor,
    *,
    expert_offset: int,
    local_experts: int,
) -> torch.Tensor:
    """Test-owned plain-PyTorch oracle built directly from raw un-interleaved ``[up; gate]``
    FC1 weights and raw un-swizzled scale factors.

    Kept as a test-owned oracle (separate from ``Sm103UltraMoe.reference``, which takes CuTe-packed
    inputs to mirror ``__call__``) so the weight-packing transforms ``W._cute_fc1_codes``,
    ``W._cute_fc1_scales``, and ``W._cute_fc2_scales`` are verified independently against
    untransformed checkpoint weights.
    """
    total = codes.shape[0]
    hidden = codes.shape[1] * 2
    x = _dequant_raw_nvfp4(codes, scales.view(total, hidden // _NVFP4_SF_VEC))
    fc2_gscale = float(fc2_input_scale.float().reshape(-1)[0].item())
    acc = torch.zeros((total, hidden), dtype=torch.float32, device=codes.device)
    w_f32 = weights.float()
    for e_local in range(local_experts):
        e_global = expert_offset + e_local
        tok_idx, slot_idx = torch.where(ids == e_global)
        if tok_idx.numel() == 0:
            continue
        w1_e = _dequant_raw_nvfp4(raw_fc1_w[e_local], raw_fc1_s[e_local])
        w2_e = _dequant_raw_nvfp4(raw_fc2_w[e_local], raw_fc2_s[e_local])
        h1 = (x[tok_idx] @ w1_e.t()) * fc1_alpha[e_local].float()
        half = h1.shape[1] // 2
        up, gate = h1[:, :half], h1[:, half:]
        act = F.silu(gate) * up
        act_q = quantize_nvfp4(act, fc2_gscale)
        h2 = (act_q @ w2_e.t()) * fc2_alpha[e_local].float()
        acc.index_add_(0, tok_idx, h2 * w_f32[tok_idx, slot_idx].unsqueeze(-1))
    return acc.to(torch.bfloat16)


@pytest.mark.cpu_only
def test_sm103_ultra_moe_weight_layout_contract() -> None:
    """Context-only SM103 Ultra MoE switches expert entries to CuTe interleaved/unshuffled layout."""
    d_base = SimpleNamespace(
        num_layers=2,
        dense_layers=1,
        heads=64,
        nope=64,
        qk_dim=128,
        rope=64,
        v_dim=128,
        kv_lora=512,
        hidden=512,
        dense_inter=512,
        moe_inter=256,
        shared_inter=256,
        num_experts=16,
        local_experts=4,
        expert_offset=0,
        idx_heads=32,
        idx_dim=128,
        vocab=1024,
        full_indexer=[True, True],
        nope_layer=[False, False],
        kv_source=[0, 1],
        draft_layers=0,
        use_sm103_ultra_moe=False,
    )
    d_ultra = SimpleNamespace(**vars(d_base))
    d_ultra.use_sm103_ultra_moe = True

    base_entries = {e.name: e for e in W.MODEL_WEIGHTS._entries(d_base)}
    ultra_entries = {e.name: e for e in W.MODEL_WEIGHTS._entries(d_ultra)}

    assert base_entries["fc1_w"].layout is not ultra_entries["fc1_w"].layout
    assert ultra_entries["fc2_w"].layout is None
    assert ultra_entries["fc1_s"].layout is W._cute_fc1_scales
    assert ultra_entries["fc2_s"].layout is W._cute_fc2_scales

    raw_fc1 = torch.arange(256 * 16, dtype=torch.uint8).view(256, 16)
    interleaved = ultra_entries["fc1_w"].layout(raw_fc1)
    assert torch.equal(interleaved[0:64], raw_fc1[0:64])
    assert torch.equal(interleaved[64:128], raw_fc1[128:192])
    assert torch.equal(interleaved[128:192], raw_fc1[64:128])
    assert torch.equal(interleaved[192:256], raw_fc1[192:256])

    raw_s = torch.arange(256 * 16, dtype=torch.uint8).view(256, 16).view(torch.float8_e4m3fn)
    assert torch.equal(
        ultra_entries["fc1_s"].layout(raw_s).view(torch.uint8),
        _swizzle(W._interleave_w3_w1(raw_s.view(torch.uint8)).view(torch.float8_e4m3fn)).view(
            torch.uint8
        ),
    )
    assert torch.equal(
        ultra_entries["fc2_s"].layout(raw_s).view(torch.uint8),
        _swizzle(raw_s).view(torch.uint8),
    )


@pytest.mark.cpu_only
def test_sm103_ultra_moe_reference_matches_raw_weight_oracle_cpu() -> None:
    """``Sm103UltraMoe.reference`` on CuTe-packed weights matches the raw-weight plain-PyTorch
    oracle bit-for-bit, respects ``fc2_input_scale``/``expert_offset``, and aligns CELLS with ML4."""
    for cell in sm103_ultra_moe.CELLS:
        assert cell.spec["hidden"] == 6144
        assert cell.spec["moe_inter"] == 6144
        assert cell.spec["num_experts"] == 128
        assert cell.spec["top_k"] == 4

    g = torch.Generator().manual_seed(2026)
    rows, hidden, moe_inter = 12, 128, 128
    num_experts, local_experts, expert_offset, top_k = 16, 4, 4, 4

    codes = torch.randint(0, 256, (rows, hidden // 2), generator=g, dtype=torch.uint8)
    scales = (
        (0.25 + 0.5 * torch.rand((rows * (hidden // _NVFP4_SF_VEC),), generator=g))
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    raw_fc1_w = torch.randint(
        0, 256, (local_experts, 2 * moe_inter, hidden // 2), generator=g, dtype=torch.uint8
    )
    raw_fc1_s = (
        0.25
        + 0.5 * torch.rand((local_experts, 2 * moe_inter, hidden // _NVFP4_SF_VEC), generator=g)
    ).to(torch.float8_e4m3fn)
    raw_fc2_w = torch.randint(
        0, 256, (local_experts, hidden, moe_inter // 2), generator=g, dtype=torch.uint8
    )
    raw_fc2_s = (
        0.25 + 0.5 * torch.rand((local_experts, hidden, moe_inter // _NVFP4_SF_VEC), generator=g)
    ).to(torch.float8_e4m3fn)

    cute_fc1_w = torch.stack([W._cute_fc1_codes(raw_fc1_w[e]) for e in range(local_experts)])
    cute_fc1_s = torch.stack([W._cute_fc1_scales(raw_fc1_s[e]) for e in range(local_experts)])
    cute_fc2_w = raw_fc2_w
    cute_fc2_s = torch.stack([W._cute_fc2_scales(raw_fc2_s[e]) for e in range(local_experts)])

    ids = torch.randint(0, num_experts, (rows, top_k), generator=g, dtype=torch.int32)
    ids[:3] = torch.arange(0, top_k, dtype=torch.int32)
    ids[3, 0] = -1
    ids[4] = torch.arange(expert_offset, expert_offset + top_k, dtype=torch.int32)
    weights = torch.softmax(torch.randn((rows, top_k), generator=g), dim=1).to(torch.bfloat16)

    fc1_alpha = torch.full((local_experts,), 0.125, dtype=torch.float32)
    fc2_input_scale = torch.tensor([2.0], dtype=torch.float32)
    fc2_alpha = torch.full((local_experts,), 0.125, dtype=torch.float32)
    stub_exec = SimpleNamespace(
        expert_offset=expert_offset, local_experts=local_experts, top_k=top_k
    )

    ref_out = sm103_ultra_moe.reference(
        stub_exec,
        codes,
        scales,
        ids,
        weights,
        cute_fc1_w,
        cute_fc1_s,
        cute_fc2_w,
        cute_fc2_s,
        fc1_alpha,
        fc2_input_scale,
        fc2_alpha,
    )
    raw_out = _raw_nvfp4_swiglu_moe_oracle(
        codes,
        scales,
        ids,
        weights,
        raw_fc1_w,
        raw_fc1_s,
        raw_fc2_w,
        raw_fc2_s,
        fc1_alpha,
        fc2_input_scale,
        fc2_alpha,
        expert_offset=expert_offset,
        local_experts=local_experts,
    )
    assert torch.equal(ref_out, raw_out)
    assert not bool(ref_out[:3].view(torch.int16).any())
    assert bool(ref_out[4].view(torch.int16).any())


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("use_cuda_graph", "spec_config", "max_num_tokens", "ep_size", "expected"),
    [
        (False, None, 16384, 8, True),
        (False, None, 4096, 4, True),
        (False, None, 4095, 8, False),
        (False, None, 2048, 8, False),
        (True, None, 16384, 8, False),
        (False, SimpleNamespace(max_draft_len=3), 16384, 8, False),
        (False, None, 16384, 2, False),
    ],
)
def test_use_sm103_ultra_ctx_moe_gating(
    use_cuda_graph: bool,
    spec_config: object,
    max_num_tokens: int,
    ep_size: int,
    expected: bool,
) -> None:
    """Gate activates only on eager, non-speculative SM103 DEP workers with large max_num_tokens."""
    cfg = SimpleNamespace(
        n_routed_experts=128,
        hidden_size=6144,
        moe_intermediate_size=6144,
    )
    mc = SimpleNamespace(
        pretrained_config=cfg,
        mapping=SimpleNamespace(moe_ep_size=ep_size),
        use_cuda_graph=use_cuda_graph,
        spec_config=spec_config,
        max_num_tokens=max_num_tokens,
    )
    assert M._use_sm103_ultra_ctx_moe(mc) is expected


@pytest.mark.cpu_only
def test_sm103_dep_decode_ultra_binding_and_capped_logits(monkeypatch: pytest.MonkeyPatch) -> None:
    """DecodeTarget matches Ultra MoE layout; _capped_logits reads shell.model._use_pdl."""
    core = SimpleNamespace(
        _sm103_moe=object(), w={"embed": None, "l0_attn_norm": None}, _side_stream=None
    )
    monkeypatch.setattr(M, "_layer_views", lambda _c: ())
    monkeypatch.setattr(M, "step_contract_enabled", lambda: False)
    monkeypatch.setattr(torch.cuda, "Event", lambda: None)
    dec_u = M.DecodeTarget(core)
    assert dec_u._routed_experts_fn is M._routed_experts_ultra and not dec_u._allow_sparse_moe
    core._sm103_moe = None
    dec_f = M.DecodeTarget(core)
    assert dec_f._routed_experts_fn is M._routed_experts_fp4 and dec_f._allow_sparse_moe

    seen = {}
    monkeypatch.setattr(
        M, "triton_widen_softcap", lambda x, c, *, use_pdl=True: (seen.update(pdl=use_pdl) or x)
    )
    shell = SimpleNamespace(
        lm_head=lambda h: h, softcap=30.0, model=SimpleNamespace(_use_pdl=False)
    )
    assert not hasattr(shell, "_use_pdl")
    M._capped_logits(shell, torch.zeros((2, 4)))
    assert seen["pdl"] is False


@_REQUIRES_SM103
@pytest.mark.parametrize("cell", sm103_ultra_moe.CELLS, ids=lambda c: c.why)
def test_sm103_ultra_moe_cells_parity(cell) -> None:
    """Run every declared ``Sm103UltraMoe.CELLS`` entry against both the test-owned raw-weight
    plain-PyTorch oracle and ``Sm103UltraMoe.reference``, plus chunking, empty-local, and
    prefill-to-decode weight reuse checks."""
    device = torch.device("cuda")
    rows = cell.spec["tokens"]
    hidden = cell.spec["hidden"]
    moe_inter = cell.spec["moe_inter"]
    num_experts = cell.spec["num_experts"]
    local_experts = cell.spec["local_experts"]
    expert_offset = cell.spec["expert_offset"]
    top_k = cell.spec["top_k"]

    g = torch.Generator(device=device).manual_seed(2026 + local_experts * 31 + expert_offset)
    x = torch.randn((rows, hidden), generator=g, device=device, dtype=torch.bfloat16) * 0.5
    isc1 = torch.tensor([0.5], dtype=torch.float32, device=device)
    isc2 = torch.tensor([0.5], dtype=torch.float32, device=device)
    ws2_13 = torch.full((local_experts,), 0.25, dtype=torch.float32, device=device)
    ws2_2 = torch.full((local_experts,), 0.25, dtype=torch.float32, device=device)
    gscale = (1.0 / isc1).contiguous()
    gscale2 = (1.0 / isc2).contiguous()
    out1_gate = (isc1 * ws2_13).contiguous()
    out2 = (isc2 * ws2_2).contiguous()

    codes, scales = fp4_quantize(x, gscale, _NVFP4_SF_VEC, False, _NVFP4_SF_LINEAR)

    raw_fc1_w = torch.empty(
        (local_experts, 2 * moe_inter, hidden // 2), dtype=torch.uint8, device=device
    )
    raw_fc1_s = torch.empty(
        (local_experts, 2 * moe_inter, hidden // _NVFP4_SF_VEC),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    raw_fc2_w = torch.empty(
        (local_experts, hidden, moe_inter // 2), dtype=torch.uint8, device=device
    )
    raw_fc2_s = torch.empty(
        (local_experts, hidden, moe_inter // _NVFP4_SF_VEC),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    one = torch.tensor([1.0], dtype=torch.float32, device=device)
    for e in range(local_experts):
        w13_bf16 = (
            torch.randn((2 * moe_inter, hidden), generator=g, device=device, dtype=torch.bfloat16)
            * 0.2
        )
        c13, s13 = fp4_quantize(w13_bf16, one, _NVFP4_SF_VEC, False, _NVFP4_SF_LINEAR)
        raw_fc1_w[e] = c13
        raw_fc1_s[e] = s13.view(torch.float8_e4m3fn).view(2 * moe_inter, hidden // _NVFP4_SF_VEC)
        w2_bf16 = (
            torch.randn((hidden, moe_inter), generator=g, device=device, dtype=torch.bfloat16) * 0.2
        )
        c2, s2 = fp4_quantize(w2_bf16, one, _NVFP4_SF_VEC, False, _NVFP4_SF_LINEAR)
        raw_fc2_w[e] = c2
        raw_fc2_s[e] = s2.view(torch.float8_e4m3fn).view(hidden, moe_inter // _NVFP4_SF_VEC)

    cute_fc1_w = torch.stack([W._cute_fc1_codes(raw_fc1_w[e]) for e in range(local_experts)])
    cute_fc1_s = torch.stack([W._cute_fc1_scales(raw_fc1_s[e]) for e in range(local_experts)])
    cute_fc2_w = raw_fc2_w
    cute_fc2_s = torch.stack([W._cute_fc2_scales(raw_fc2_s[e]) for e in range(local_experts)])

    nonlocal_base = (expert_offset + local_experts) % num_experts
    ids = torch.argsort(torch.rand((rows, num_experts), generator=g, device=device), dim=1)[
        :, :top_k
    ].to(torch.int32)
    ids[:64] = (torch.arange(0, top_k, dtype=torch.int32, device=device) + nonlocal_base) % (
        num_experts
    )
    weights = torch.softmax(torch.randn((rows, top_k), generator=g, device=device), dim=1).to(
        torch.bfloat16
    )

    executor = Sm103UltraMoeExecutor(
        num_experts=num_experts,
        top_k=top_k,
        local_experts=local_experts,
        expert_offset=expert_offset,
    )

    raw_oracle = _raw_nvfp4_swiglu_moe_oracle(
        codes,
        scales,
        ids,
        weights,
        raw_fc1_w,
        raw_fc1_s,
        raw_fc2_w,
        raw_fc2_s,
        out1_gate,
        gscale2,
        out2,
        expert_offset=expert_offset,
        local_experts=local_experts,
    )
    ref_out = sm103_ultra_moe.reference(
        executor,
        codes,
        scales,
        ids,
        weights,
        cute_fc1_w,
        cute_fc1_s,
        cute_fc2_w,
        cute_fc2_s,
        out1_gate,
        gscale2,
        out2,
    )
    assert torch.equal(ref_out, raw_oracle)

    out_single = torch.full((rows, hidden), float("nan"), dtype=torch.bfloat16, device=device)
    sm103_ultra_moe.is_valid(
        executor,
        codes,
        scales,
        ids,
        weights,
        cute_fc1_w,
        cute_fc1_s,
        cute_fc2_w,
        cute_fc2_s,
        out1_gate,
        gscale2,
        out2,
        out=out_single,
        call_tokens=rows,
    )
    sm103_ultra_moe(
        executor,
        codes,
        scales,
        ids,
        weights,
        cute_fc1_w,
        cute_fc1_s,
        cute_fc2_w,
        cute_fc2_s,
        out1_gate,
        gscale2,
        out2,
        out=out_single,
        call_tokens=rows,
    )

    assert torch.isfinite(out_single).all()
    assert not bool(out_single[:64].view(torch.int16).any()), "non-local rows must be zeroed"
    cos = torch.nn.functional.cosine_similarity(
        out_single.float().reshape(1, -1), raw_oracle.float().reshape(1, -1)
    ).item()
    rel_l2 = (
        torch.linalg.norm(out_single.float() - raw_oracle.float())
        / torch.linalg.norm(raw_oracle.float()).clamp_min(1e-6)
    ).item()
    assert cos >= 0.9999, f"cosine similarity too low: {cos}"
    assert rel_l2 <= 0.01, f"relative L2 too high: {rel_l2}"

    if local_experts == 16:
        out_chunked = torch.full((rows, hidden), float("nan"), dtype=torch.bfloat16, device=device)
        sm103_ultra_moe(
            executor,
            codes,
            scales,
            ids,
            weights,
            cute_fc1_w,
            cute_fc1_s,
            cute_fc2_w,
            cute_fc2_s,
            out1_gate,
            gscale2,
            out2,
            out=out_chunked,
            call_tokens=256,
        )
        assert torch.isfinite(out_chunked).all()
        assert not bool(out_chunked[:64].view(torch.int16).any())
        chunk_cos = torch.nn.functional.cosine_similarity(
            out_chunked.float().reshape(1, -1), out_single.float().reshape(1, -1)
        ).item()
        chunk_rel_l2 = (
            torch.linalg.norm(out_chunked.float() - out_single.float())
            / torch.linalg.norm(out_single.float()).clamp_min(1e-6)
        ).item()
        assert chunk_cos >= 0.99999 and chunk_rel_l2 <= 0.01, (
            f"chunked vs single mismatch: cos={chunk_cos}, rel_l2={chunk_rel_l2}"
        )

        empty_ids = (
            torch.arange(0, top_k, dtype=torch.int32, device=device) + nonlocal_base
        ).unsqueeze(0).expand(256, -1).contiguous() % num_experts
        out_empty = torch.full((256, hidden), 7.0, dtype=torch.bfloat16, device=device)
        sm103_ultra_moe(
            executor,
            codes[:256],
            scales[: 256 * (hidden // _NVFP4_SF_VEC)],
            empty_ids,
            weights[:256],
            cute_fc1_w,
            cute_fc1_s,
            cute_fc2_w,
            cute_fc2_s,
            out1_gate,
            gscale2,
            out2,
            out=out_empty,
            call_tokens=256,
        )
        assert not bool(out_empty.view(torch.int16).any())

        d_n, sf_k = 4, hidden // _NVFP4_SF_VEC
        out_d = torch.full((d_n, hidden), float("nan"), dtype=torch.bfloat16, device=device)
        w_args = (cute_fc1_w, cute_fc1_s, cute_fc2_w, cute_fc2_s, out1_gate, gscale2, out2)
        x_args = (codes[64 : 64 + d_n], scales[64 * sf_k : (64 + d_n) * sf_k], ids[64 : 64 + d_n])
        sm103_ultra_moe(
            executor, *x_args, weights[64 : 64 + d_n], *w_args, out=out_d, call_tokens=d_n
        )
        ref_d = raw_oracle[64 : 64 + d_n].float().reshape(1, -1)
        out_df = out_d.float().reshape(1, -1)
        d_cos = torch.nn.functional.cosine_similarity(out_df, ref_d).item()
        d_rel_l2 = (
            torch.linalg.norm(out_df - ref_d) / torch.linalg.norm(ref_d).clamp_min(1e-6)
        ).item()
        assert torch.isfinite(out_d).all() and d_cos >= 0.9999 and d_rel_l2 <= 0.01, (
            f"decode cos={d_cos}, rel_l2={d_rel_l2}"
        )


@_REQUIRES_SM103
@pytest.mark.parametrize(
    "bad_tactic",
    [
        ((128, 128), (1, 1), False),
        ((256, 256), (1, 1), False),
    ],
)
def test_sm103_ultra_moe_rejects_invalid_tactic(
    bad_tactic: tuple[tuple[int, int], tuple[int, int], bool],
) -> None:
    """Invalid MMA tiler / cluster shapes or tile_size mismatch raise ValueError before compile."""
    device = torch.device("cuda")
    executor = Sm103UltraMoeExecutor(
        num_experts=128,
        top_k=4,
        local_experts=16,
        expert_offset=0,
        fc1_tactic=bad_tactic,
    )
    with pytest.raises(ValueError, match="Invalid tactic"):
        executor.warmup(device, 6144, 6144)

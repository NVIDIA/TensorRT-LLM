# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the SM103a 2-CTA Ultra NVFP4 context-only MoE executor and weight layouts."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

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

__extra_import_path__ = ["../../../../.."]
from _validating import certifying  # noqa: E402,F401

_REQUIRES_SM103 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires a GB300/SM103 device",
)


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
def test_sm103_ultra_moe_cells_and_reference_cpu() -> None:
    """``Sm103UltraMoe.CELLS`` cover ML4 DEP4/8/16 shapes and ``reference`` honors raw ``[w3; w1]``
    operands, ``expert_offset``, and non-unit ``fc2_input_scale``."""
    assert tuple(c.spec["local_experts"] for c in sm103_ultra_moe.CELLS) == (32, 16, 8)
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

    ids = torch.randint(0, num_experts, (rows, top_k), generator=g, dtype=torch.int32)
    ids[:3] = torch.arange(0, top_k, dtype=torch.int32)
    ids[3, 0] = -1
    ids[4] = torch.arange(expert_offset, expert_offset + top_k, dtype=torch.int32)
    weights = torch.softmax(torch.randn((rows, top_k), generator=g), dim=1).to(torch.bfloat16)

    fc1_alpha = torch.full((local_experts,), 0.125, dtype=torch.float32)
    fc2_alpha = torch.full((local_experts,), 0.125, dtype=torch.float32)
    stub_exec = SimpleNamespace(
        expert_offset=expert_offset, local_experts=local_experts, top_k=top_k
    )

    ref_s2 = sm103_ultra_moe.reference(
        stub_exec,
        codes,
        scales,
        ids,
        weights,
        raw_fc1_w,
        raw_fc1_s,
        raw_fc2_w,
        raw_fc2_s,
        fc1_alpha,
        torch.tensor([2.0], dtype=torch.float32),
        fc2_alpha,
    )
    ref_s1 = sm103_ultra_moe.reference(
        stub_exec,
        codes,
        scales,
        ids,
        weights,
        raw_fc1_w,
        raw_fc1_s,
        raw_fc2_w,
        raw_fc2_s,
        fc1_alpha,
        torch.tensor([1.0], dtype=torch.float32),
        fc2_alpha,
    )
    assert torch.isfinite(ref_s2).all()
    assert not bool(ref_s2[:3].view(torch.int16).any())
    assert bool(ref_s2[4].view(torch.int16).any())
    assert not torch.equal(ref_s2, ref_s1)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("disagg_role", "use_cuda_graph", "spec_config", "max_num_tokens", "ep_size", "expected"),
    [
        ("context", False, None, 16384, 8, True),
        ("context", False, None, 4096, 4, True),
        ("context", False, SimpleNamespace(max_draft_len=3), 16384, 8, True),
        (None, False, None, 16384, 8, False),
        ("generation", False, None, 16384, 8, False),
        ("context", False, None, 4095, 8, False),
        ("context", False, None, 2048, 8, False),
        ("context", True, None, 16384, 8, False),
        ("context", False, None, 16384, 2, False),
    ],
)
def test_use_sm103_ultra_ctx_moe_gating(
    disagg_role: str | None,
    use_cuda_graph: bool,
    spec_config: object,
    max_num_tokens: int,
    ep_size: int,
    expected: bool,
) -> None:
    """Gate activates only on eager SM103 DEP disaggregated context workers with large
    ``max_num_tokens`` (including DSpark context workers)."""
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
    assert M._use_sm103_ultra_ctx_moe(mc, disagg_role=disagg_role) is expected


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
def test_sm103_ultra_moe_cells_parity(cell, certifying) -> None:  # noqa: F811
    """Run every declared ``Sm103UltraMoe.CELLS`` entry against ``Sm103UltraMoe.reference``
    under ``certifying``, plus chunking, empty-local, and decode checks on each cell's weights."""
    certifying(sm103_ultra_moe)
    device = torch.device("cuda")
    rows = cell.spec["tokens"]
    hidden = cell.spec["hidden"]
    moe_inter = cell.spec["moe_inter"]
    num_experts = cell.spec["num_experts"]
    local_experts = cell.spec["local_experts"]
    expert_offset = cell.spec["expert_offset"]
    top_k = cell.spec["top_k"]

    g = torch.Generator(device=device).manual_seed(cell.seed_base())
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
    # Guarantee rows [64, 68) route into local experts so the 4-row decode parity slice is non-zero.
    ids[64:68] = expert_offset + (
        (
            torch.arange(4, dtype=torch.int32, device=device)[:, None]
            + torch.arange(top_k, dtype=torch.int32, device=device)[None, :]
        )
        % local_experts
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

    ref_out = sm103_ultra_moe.reference(
        executor,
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
    )

    out_single = torch.full((rows, hidden), float("nan"), dtype=torch.bfloat16, device=device)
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
        out_single.float().reshape(1, -1), ref_out.float().reshape(1, -1)
    ).item()
    rel_l2 = (
        torch.linalg.norm(out_single.float() - ref_out.float())
        / torch.linalg.norm(ref_out.float()).clamp_min(1e-6)
    ).item()
    assert cos >= 0.9999, f"cosine similarity too low: {cos}"
    assert rel_l2 <= 0.01, f"relative L2 too high: {rel_l2}"

    chunk_tokens = max(128, rows // 2)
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
        call_tokens=chunk_tokens,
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

    empty_rows = min(256, rows)
    empty_ids = (
        torch.arange(0, top_k, dtype=torch.int32, device=device) + nonlocal_base
    ).unsqueeze(0).expand(empty_rows, -1).contiguous() % num_experts
    out_empty = torch.full((empty_rows, hidden), 7.0, dtype=torch.bfloat16, device=device)
    sm103_ultra_moe(
        executor,
        codes[:empty_rows],
        scales[: empty_rows * (hidden // _NVFP4_SF_VEC)],
        empty_ids,
        weights[:empty_rows],
        cute_fc1_w,
        cute_fc1_s,
        cute_fc2_w,
        cute_fc2_s,
        out1_gate,
        gscale2,
        out2,
        out=out_empty,
        call_tokens=empty_rows,
    )
    assert not bool(out_empty.view(torch.int16).any())

    d_n, sf_k = 4, hidden // _NVFP4_SF_VEC
    out_d = torch.full((d_n, hidden), float("nan"), dtype=torch.bfloat16, device=device)
    w_args = (cute_fc1_w, cute_fc1_s, cute_fc2_w, cute_fc2_s, out1_gate, gscale2, out2)
    x_args = (codes[64 : 64 + d_n], scales[64 * sf_k : (64 + d_n) * sf_k], ids[64 : 64 + d_n])
    sm103_ultra_moe(executor, *x_args, weights[64 : 64 + d_n], *w_args, out=out_d, call_tokens=d_n)
    ref_d = ref_out[64 : 64 + d_n].float().reshape(1, -1)
    out_df = out_d.float().reshape(1, -1)
    d_cos = torch.nn.functional.cosine_similarity(out_df, ref_d).item()
    d_rel_l2 = (torch.linalg.norm(out_df - ref_d) / torch.linalg.norm(ref_d).clamp_min(1e-6)).item()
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

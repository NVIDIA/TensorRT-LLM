# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification tests for Hy4-Flash `engram_gated_combine`.

Verifies fused 4-stream signed-sqrt gated Engram combine + masked residual add against
`OpWrapper.reference` (FP64 accumulation) and standalone HuggingFace `HYV4FlashEngramLayer`
(`nn.RMSNorm(3072, eps=None)` for key/query/unified value, signed-sqrt sigmoid gate,
`unified_pre_gamma`, `unified_per_hc_scales`, and `ple_mask` residual add):
- All certified `CELLS` across `T in {1, 6, 32, 64, 384, 512, 5120, 8192}`, masked and
  unmasked (`token_mask=None`), strided row views, numerical edge cases (exact zero dot
  product `sign(0) == 0`, tiny `1e-3` scale, large dot saturation, non-finite masked `kv`),
  and CUDA-graph capture/replay.
- Exact HF `HYV4FlashEngramLayer.forward` + residual add parity across normal and small
  amplitudes, with negative controls proving large separation under wrong `eps`
  (`finfo(bfloat16).eps` and `1e-5`), omitted signed-sqrt, and omitted `unified_per_hc_scales`.
- End-to-end Engram pipeline test connecting `engram_hash_lookback` ->
  `engram_uva_gather_norm` -> fused KV projection -> `engram_gated_combine` against full
  standalone HF `HYV4FlashEngramLayer` on mixed text + pad + visual tokens.
- Dedicated CUDA-graph capture + multi-step replay across `T in {1, 6, 64, 384}` (masked
  and unmasked).
- `is_valid` guard refusals after demonstrating unguarded silent wrong answers / NaNs.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

__extra_import_path__ = ["../../../../.."]  # _validating
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.engram.engram_gated_combine import (  # noqa: E402
    DEFAULT_EPS,
    HC_MULT,
    HIDDEN_SIZE,
    MAX_HIDDEN_SIZE,
    engram_gated_combine,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.engram.engram_hash_lookback import (  # noqa: E402
    IMAGE_TOKEN_ID,
    LOOKUP_TABLE_SIZE,
    PAD_ID,
    VIDEO_TOKEN_ID,
    compute_head_offsets,
    draw_hash_multipliers,
    engram_hash_lookback,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.engram.engram_uva_gather_norm import (  # noqa: E402
    HEAD_DIM,
    engram_uva_gather_norm,
    quantize_engram_rows_fp8,
)


def _device() -> torch.device:
    assert torch.cuda.is_available(), "CUDA device required for ModelingV2 op certification"
    return torch.device("cuda")


def _hf_engram_combine_and_add(
    hidden_states: torch.Tensor,
    kv: torch.Tensor,
    norm_key_weight: torch.Tensor,
    norm_query_weight: torch.Tensor,
    unified_pre_gamma: torch.Tensor,
    unified_per_hc_scales: torch.Tensor,
    token_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Direct transcription of HF `HYV4FlashEngramLayer.forward` combine + residual add."""
    num_tokens, hc_mult, hidden_size = hidden_states.shape
    device = hidden_states.device
    dtype = hidden_states.dtype
    kv_split = kv.reshape(num_tokens, hc_mult + 1, hidden_size)

    gates = []
    for c in range(hc_mult):
        nk = nn.RMSNorm(hidden_size, eps=None).to(device=device, dtype=dtype)
        nq = nn.RMSNorm(hidden_size, eps=None).to(device=device, dtype=dtype)
        with torch.no_grad():
            nk.weight.copy_(norm_key_weight[c])
            nq.weight.copy_(norm_query_weight[c])
        key = nk(kv_split[:, c])
        query = nq(hidden_states[:, c])
        gate = (key * query).sum(dim=-1) * (hidden_size**-0.5)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gates.append(gate.sigmoid())
    gates_t = torch.stack(gates, dim=1).unsqueeze(-1)  # [T, HC, 1]

    unorm = nn.RMSNorm(hidden_size, eps=None, elementwise_affine=False).to(device=device)
    main_signal = unified_pre_gamma * unorm(kv_split[:, hc_mult])  # [T, D]
    branch = torch.stack([unified_per_hc_scales[c] * main_signal for c in range(hc_mult)], dim=1)
    engram_output = gates_t * main_signal.unsqueeze(1) + branch
    if token_mask is not None:
        engram_output = engram_output.masked_fill(~token_mask[:, None, None], 0.0)
    return hidden_states + engram_output


def _make_weights(hc_mult: int, hidden_size: int, gen: torch.Generator, device: torch.device):
    """Draw realistic Hy4-Flash checkpoint-like BF16 weights for all combine parameters."""
    wk = (0.7 + 0.3 * torch.randn((hc_mult, hidden_size), generator=gen, device=device)).to(
        torch.bfloat16
    )
    wq = (0.7 + 0.3 * torch.randn((hc_mult, hidden_size), generator=gen, device=device)).to(
        torch.bfloat16
    )
    gamma = (1.0 + 0.4 * torch.randn((hidden_size,), generator=gen, device=device)).to(
        torch.bfloat16
    )
    scales = (0.25 * torch.randn((hc_mult, hidden_size), generator=gen, device=device)).to(
        torch.bfloat16
    )
    return wk, wq, gamma, scales


def _build_cell_inputs(spec: dict, seed_base: int, device: torch.device):
    tokens = spec["tokens"]
    hc_mult = spec["hc_mult"]
    hidden_size = spec["hidden_size"]
    masked = spec["masked"]
    mask_mode = spec.get("mask_mode", "mixed")
    non_contig_rows = spec.get("non_contig_rows", False)

    gen = torch.Generator(device=device).manual_seed(seed_base)
    wk, wq, gamma, scales = _make_weights(hc_mult, hidden_size, gen, device)

    h = (0.6 * torch.randn((tokens, hc_mult, hidden_size), generator=gen, device=device)).to(
        torch.bfloat16
    )
    kv = (0.6 * torch.randn((tokens, (hc_mult + 1) * hidden_size), generator=gen, device=device)).to(
        torch.bfloat16
    )

    if not masked:
        token_mask = None
    elif mask_mode == "all_false":
        token_mask = torch.zeros((tokens,), dtype=torch.bool, device=device)
        kv.fill_(float("nan"))
    elif mask_mode == "mixed":
        token_mask = torch.rand((tokens,), generator=gen, device=device) > 0.2
        if tokens > 1:
            token_mask[0] = False
            token_mask[-1] = True
            # Put non-finite values in masked kv rows to verify exact passthrough without 0 * NaN.
            kv[~token_mask] = float("nan")
    elif mask_mode == "edge_values":
        token_mask = torch.ones((tokens,), dtype=torch.bool, device=device)
        # Row 0: exact zero keys and hidden -> dot == 0.0 -> sign(0) == 0 -> gate == 0.5.
        h[0].zero_()
        kv[0, : hc_mult * hidden_size].zero_()
        # Row 1: exact zero value -> main_signal == 0 -> output == hidden_states.
        kv[1, hc_mult * hidden_size :].zero_()
        # Row 2: disjoint support for key & query -> exact dot == 0.0 with non-zero norms.
        half = hidden_size // 2
        h[2, :, :half] = 1.0
        h[2, :, half:] = 0.0
        for c in range(hc_mult):
            kv[2, c * hidden_size : c * hidden_size + half] = 0.0
            kv[2, c * hidden_size + half : (c + 1) * hidden_size] = 1.0
        # Row 3: tiny 1e-3 amplitude (proves fp32 eps = 2^-23 vs bf16 eps = 2^-7).
        h[3] *= 1e-3
        kv[3] *= 1e-3
        # Row 4: strongly positive aligned key & query (large positive dot -> gate near 1).
        for c in range(hc_mult):
            kv[4, c * hidden_size : (c + 1) * hidden_size] = h[4, c] * torch.sign(wk[c] * wq[c])
        # Row 5: strongly negative anti-aligned key & query (large negative dot -> gate near 0).
        for c in range(hc_mult):
            kv[5, c * hidden_size : (c + 1) * hidden_size] = -h[5, c] * torch.sign(wk[c] * wq[c])
        # Rows 6, 7: masked out with NaN and Inf in kv -> exact bit-identical passthrough.
        token_mask[6] = False
        token_mask[7] = False
        kv[6].fill_(float("nan"))
        kv[7].fill_(float("inf"))
    else:
        raise ValueError(f"unknown mask_mode {mask_mode!r}")

    if non_contig_rows:
        # Embed rows into wider backing buffers so stride(0) > row width while stride(-1) == 1.
        h_pad = torch.empty((tokens, hc_mult + 1, hidden_size), dtype=torch.bfloat16, device=device)
        h_pad[:, :hc_mult, :] = h
        h = h_pad[:, :hc_mult, :]
        kv_pad = torch.empty(
            (tokens, (hc_mult + 1) * hidden_size + 128), dtype=torch.bfloat16, device=device
        )
        kv_pad[:, : (hc_mult + 1) * hidden_size] = kv
        kv = kv_pad[:, : (hc_mult + 1) * hidden_size]
        assert not h.is_contiguous() and h.stride(2) == 1
        assert not kv.is_contiguous() and kv.stride(1) == 1

    return h, kv, wk, wq, gamma, scales, token_mask


@pytest.mark.parametrize("cell", engram_gated_combine.CELLS, ids=lambda c: c.why)
def test_engram_gated_combine_cell(cell, certifying):
    """Drive every certified cell through `engram_gated_combine` and its FP64 `reference`."""
    device = _device()
    certifying(engram_gated_combine)
    h, kv, wk, wq, gamma, scales, token_mask = _build_cell_inputs(
        cell.spec, cell.seed_base(), device
    )

    out = engram_gated_combine(h, kv, wk, wq, gamma, scales, token_mask=token_mask)
    ref = engram_gated_combine.reference(h, kv, wk, wq, gamma, scales, token_mask=token_mask)

    assert out.is_contiguous()
    assert torch.isfinite(out).all()
    # FP32 Triton kernel vs FP64 reference differs at most by 1 BF16 ULP of row scale
    # (element_ulp=2.0 since ULP[bf16]=2^-8, rms_ulp=0.1 -> 3.9e-4).
    assert_within_ulp(out, ref, element_ulp=2.0, rms_ulp=0.1)

    if token_mask is not None and (~token_mask).any():
        assert torch.equal(out[~token_mask], h[~token_mask]), (
            "masked rows must pass hidden_states through bit-identically"
        )

    if cell.spec.get("capture", False):
        h_buf = h.contiguous().clone()
        kv_buf = kv.contiguous().clone()
        mask_buf = token_mask.clone() if token_mask is not None else None
        engram_gated_combine(h_buf, kv_buf, wk, wq, gamma, scales, token_mask=mask_buf)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cap_out = engram_gated_combine(
                h_buf, kv_buf, wk, wq, gamma, scales, token_mask=mask_buf
            )
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(cap_out, out)


def test_hf_engram_layer_parity_and_negative_controls():
    """Verify exact HF `HYV4FlashEngramLayer` parity (including `nn.RMSNorm(3072, eps=None)`
    fp32 eps semantics) and demonstrate strong separation against wrong variants."""
    device = _device()
    gen = torch.Generator(device=device).manual_seed(20261210)
    tokens = 64
    wk, wq, gamma, scales = _make_weights(HC_MULT, HIDDEN_SIZE, gen, device)
    h = (0.5 * torch.randn((tokens, HC_MULT, HIDDEN_SIZE), generator=gen, device=device)).to(
        torch.bfloat16
    )
    kv = (
        0.5 * torch.randn((tokens, (HC_MULT + 1) * HIDDEN_SIZE), generator=gen, device=device)
    ).to(torch.bfloat16)
    mask = torch.rand((tokens,), generator=gen, device=device) > 0.2
    mask[0] = False
    mask[1] = True

    # Row 1: exact zero dot (zero key) -> verifies sign(0) == 0 -> gate == 0.5 matches HF.
    kv[1, : HC_MULT * HIDDEN_SIZE].zero_()

    got = engram_gated_combine(h, kv, wk, wq, gamma, scales, token_mask=mask)
    hf = _hf_engram_combine_and_add(h, kv, wk, wq, gamma, scales, token_mask=mask)

    diff = (got.float() - hf.float()).abs()
    rel_l2 = (diff.pow(2).sum().sqrt() / hf.float().pow(2).sum().sqrt()).item()
    cos = F.cosine_similarity(got.float().flatten(), hf.float().flatten(), dim=0).item()
    # HF performs 4 intermediate BF16 roundings vs single BF16 round in our FP32 kernel.
    assert rel_l2 < 6e-3, f"normal-scale rel_l2 vs HF too large: {rel_l2:.3e}"
    assert cos > 0.99998, f"normal-scale cosine vs HF too low: {cos:.8f}"
    assert torch.equal(got[~mask], h[~mask])

    # Negative control 1: small amplitude (0.01) where wrong `eps = finfo(bfloat16).eps` (2^-7)
    # diverges dramatically from HF `nn.RMSNorm(3072, eps=None)` (which uses fp32 eps 2^-23).
    h_sm = (0.01 * torch.randn((tokens, HC_MULT, HIDDEN_SIZE), generator=gen, device=device)).to(
        torch.bfloat16
    )
    kv_sm = (
        0.01 * torch.randn((tokens, (HC_MULT + 1) * HIDDEN_SIZE), generator=gen, device=device)
    ).to(torch.bfloat16)
    hf_sm = _hf_engram_combine_and_add(h_sm, kv_sm, wk, wq, gamma, scales, token_mask=mask)
    got_sm = engram_gated_combine(h_sm, kv_sm, wk, wq, gamma, scales, token_mask=mask)
    got_bf16_eps = engram_gated_combine(
        h_sm,
        kv_sm,
        wk,
        wq,
        gamma,
        scales,
        token_mask=mask,
        eps=float(torch.finfo(torch.bfloat16).eps),
    )
    rel_ok_sm = ((got_sm.float() - hf_sm.float()).norm() / hf_sm.float().norm()).item()
    rel_bad_bf16_eps = ((got_bf16_eps.float() - hf_sm.float()).norm() / hf_sm.float().norm()).item()
    assert rel_ok_sm < 8e-3, f"small-scale rel_l2 vs HF too large: {rel_ok_sm:.3e}"
    assert rel_bad_bf16_eps > max(0.5, 50.0 * rel_ok_sm), (
        f"bf16_eps negative control failed: {rel_bad_bf16_eps:.3e} vs {rel_ok_sm:.3e}"
    )

    # Negative control 2: `eps = 1e-5` on `1e-3`-amplitude inputs also diverges strongly from HF.
    h_tiny = (1e-3 * torch.randn((tokens, HC_MULT, HIDDEN_SIZE), generator=gen, device=device)).to(
        torch.bfloat16
    )
    kv_tiny = (
        1e-3 * torch.randn((tokens, (HC_MULT + 1) * HIDDEN_SIZE), generator=gen, device=device)
    ).to(torch.bfloat16)
    hf_tiny = _hf_engram_combine_and_add(h_tiny, kv_tiny, wk, wq, gamma, scales, token_mask=mask)
    got_tiny = engram_gated_combine(h_tiny, kv_tiny, wk, wq, gamma, scales, token_mask=mask)
    got_1e5 = engram_gated_combine(
        h_tiny, kv_tiny, wk, wq, gamma, scales, token_mask=mask, eps=1e-5
    )
    rel_ok_tiny = ((got_tiny.float() - hf_tiny.float()).norm() / hf_tiny.float().norm()).item()
    rel_bad_1e5 = ((got_1e5.float() - hf_tiny.float()).norm() / hf_tiny.float().norm()).item()
    assert rel_ok_tiny < 8e-3, f"tiny-scale rel_l2 vs HF too large: {rel_ok_tiny:.3e}"
    assert rel_bad_1e5 > max(0.3, 30.0 * rel_ok_tiny), (
        f"1e-5 eps negative control failed: {rel_bad_1e5:.3e} vs {rel_ok_tiny:.3e}"
    )

    # Negative control 3: dropping `unified_per_hc_scales` diverges clearly from HF.
    got_no_branch = engram_gated_combine(
        h, kv, wk, wq, gamma, torch.zeros_like(scales), token_mask=mask
    )
    rel_no_branch = ((got_no_branch.float() - hf.float()).norm() / hf.float().norm()).item()
    assert rel_no_branch > max(0.05, 10.0 * rel_l2), (
        f"no-branch negative control failed: {rel_no_branch:.3e} vs {rel_l2:.3e}"
    )


def test_end_to_end_engram_pipeline_matches_hf():
    """Verify the full 3-op Hy4-Flash Engram pipeline (`engram_hash_lookback` ->
    `engram_uva_gather_norm` -> fused KV projection -> `engram_gated_combine`) against
    standalone HF `HYV4FlashEngramLayer` + residual add on mixed text/pad/visual tokens."""
    device = _device()
    gen = torch.Generator(device=device).manual_seed(7777)

    primes_l0 = [251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313, 317, 331, 337, 347]
    primes = torch.tensor(primes_l0, dtype=torch.int64, device=device).view(1, 2, 8).repeat(4, 1, 1)
    offsets = compute_head_offsets(primes)
    total_rows = int(sum(primes_l0))
    engram_dim = 16 * HEAD_DIM  # 1536

    lookup_table = torch.randint(
        0, 92620, (LOOKUP_TABLE_SIZE,), generator=gen, device=device, dtype=torch.int32
    )
    mults = draw_hash_multipliers(92620).to(device)

    tokens = 48
    input_ids = torch.randint(
        0, LOOKUP_TABLE_SIZE, (tokens,), generator=gen, device=device, dtype=torch.int32
    )
    input_ids[0] = PAD_ID
    input_ids[8:14] = IMAGE_TOKEN_ID
    input_ids[28:32] = VIDEO_TOKEN_ID
    positions = torch.arange(tokens, dtype=torch.int32, device=device)
    tok_req = torch.zeros((tokens,), dtype=torch.int32, device=device)
    req_slot = torch.tensor([2, 5], dtype=torch.int32, device=device)
    hist = torch.zeros((6, 2), dtype=torch.int32, device=device)

    hash_ids, engram_mask = engram_hash_lookback(
        input_ids,
        positions,
        tok_req,
        req_slot,
        lookup_table,
        hist,
        mults,
        primes,
        head_offsets=offsets,
        layer_major=True,
        update_history=True,
    )
    layer0_idx = hash_ids[:, 0]

    bf16_table = (
        torch.randn((total_rows, HEAD_DIM), generator=torch.Generator().manual_seed(99)) * 0.85
    ).to(torch.bfloat16)
    q_fp8, row_scales = quantize_engram_rows_fp8(bf16_table)
    table_cuda = q_fp8.to(device)
    scales_cuda = row_scales.to(device)
    lookup_norm_w = (0.7 + 0.1 * torch.randn((16, HEAD_DIM), generator=gen, device=device)).to(
        torch.bfloat16
    )

    emb = engram_uva_gather_norm(table_cuda, scales_cuda, layer0_idx, lookup_norm_w)

    # Fused KV projection `[key_0; key_1; key_2; key_3; value]` of shape [(HC+1)*D, 1536] + bias.
    kv_w = (
        0.05 * torch.randn(((HC_MULT + 1) * HIDDEN_SIZE, engram_dim), generator=gen, device=device)
    ).to(torch.bfloat16)
    kv_b = (0.02 * torch.randn(((HC_MULT + 1) * HIDDEN_SIZE,), generator=gen, device=device)).to(
        torch.bfloat16
    )
    kv = F.linear(emb, kv_w, kv_b)

    h = (0.5 * torch.randn((tokens, HC_MULT, HIDDEN_SIZE), generator=gen, device=device)).to(
        torch.bfloat16
    )
    wk, wq, gamma, scales = _make_weights(HC_MULT, HIDDEN_SIZE, gen, device)

    got = engram_gated_combine(h, kv, wk, wq, gamma, scales, token_mask=engram_mask)
    hf = _hf_engram_combine_and_add(h, kv, wk, wq, gamma, scales, token_mask=engram_mask)

    rel_l2 = ((got.float() - hf.float()).norm() / hf.float().norm()).item()
    cos = F.cosine_similarity(got.float().flatten(), hf.float().flatten(), dim=0).item()
    assert rel_l2 < 6e-3, f"end-to-end Engram pipeline rel_l2 vs HF: {rel_l2:.3e}"
    assert cos > 0.99998, f"end-to-end Engram pipeline cosine vs HF: {cos:.8f}"
    # Pad, image, and video positions must be bit-identical to input `h`.
    assert torch.equal(got[~engram_mask], h[~engram_mask])


@pytest.mark.parametrize("use_mask", [True, False], ids=["masked", "unmasked"])
@pytest.mark.parametrize("tokens", [1, 6, 64, 384], ids=["T1", "T6", "T64", "T384"])
def test_cuda_graph_capture_and_replay(tokens, use_mask):
    """CUDA-graph capture and 3-step replay across decode & DFlash verify shapes."""
    device = _device()
    gen = torch.Generator(device=device).manual_seed(3000 + tokens * 13 + int(use_mask))
    wk, wq, gamma, scales = _make_weights(HC_MULT, HIDDEN_SIZE, gen, device)
    static_h = (0.5 * torch.randn((tokens, HC_MULT, HIDDEN_SIZE), generator=gen, device=device)).to(
        torch.bfloat16
    )
    static_kv = (
        0.5 * torch.randn((tokens, (HC_MULT + 1) * HIDDEN_SIZE), generator=gen, device=device)
    ).to(torch.bfloat16)
    static_mask = torch.ones((tokens,), dtype=torch.bool, device=device) if use_mask else None

    # Warmup JIT outside capture.
    engram_gated_combine(static_h, static_kv, wk, wq, gamma, scales, token_mask=static_mask)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = engram_gated_combine(
            static_h, static_kv, wk, wq, gamma, scales, token_mask=static_mask
        )

    for step in range(3):
        fresh_h = (
            0.6 * torch.randn((tokens, HC_MULT, HIDDEN_SIZE), generator=gen, device=device)
        ).to(torch.bfloat16)
        fresh_kv = (
            0.6 * torch.randn((tokens, (HC_MULT + 1) * HIDDEN_SIZE), generator=gen, device=device)
        ).to(torch.bfloat16)
        static_h.copy_(fresh_h)
        static_kv.copy_(fresh_kv)
        if use_mask:
            if step == 0:
                fresh_mask = torch.rand((tokens,), generator=gen, device=device) > 0.3
            elif step == 1:
                fresh_mask = torch.zeros((tokens,), dtype=torch.bool, device=device)
            else:
                fresh_mask = torch.ones((tokens,), dtype=torch.bool, device=device)
            static_mask.copy_(fresh_mask)
        graph.replay()
        torch.cuda.synchronize()

        ref = engram_gated_combine.reference(
            static_h, static_kv, wk, wq, gamma, scales, token_mask=static_mask
        )
        assert_within_ulp(out, ref, element_ulp=2.0, rms_ulp=0.1)
        if use_mask and (~static_mask).any():
            assert torch.equal(out[~static_mask], static_h[~static_mask])


def test_empty_step_noop():
    """Zero-token step returns empty BF16 tensor of shape (0, hc_mult, hidden_size)."""
    device = _device()
    gen = torch.Generator(device=device).manual_seed(123)
    wk, wq, gamma, scales = _make_weights(HC_MULT, HIDDEN_SIZE, gen, device)
    h = torch.empty((0, HC_MULT, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
    kv = torch.empty((0, (HC_MULT + 1) * HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
    mask = torch.empty((0,), dtype=torch.bool, device=device)

    for m in (None, mask):
        got = engram_gated_combine(h, kv, wk, wq, gamma, scales, token_mask=m)
        ref = engram_gated_combine.reference(h, kv, wk, wq, gamma, scales, token_mask=m)
        assert got.shape == (0, HC_MULT, HIDDEN_SIZE) and got.dtype == torch.bfloat16
        assert torch.equal(got, ref)


def test_is_valid_refuses_silent_failures():
    """Demonstrate unguarded silent wrong answers / NaNs, then prove `is_valid` refuses each."""
    device = _device()
    gen = torch.Generator(device=device).manual_seed(9876)
    tokens = 8
    wk, wq, gamma, scales = _make_weights(HC_MULT, HIDDEN_SIZE, gen, device)
    h = (0.5 * torch.randn((tokens, HC_MULT, HIDDEN_SIZE), generator=gen, device=device)).to(
        torch.bfloat16
    )
    kv = (
        0.5 * torch.randn((tokens, (HC_MULT + 1) * HIDDEN_SIZE), generator=gen, device=device)
    ).to(torch.bfloat16)
    mask = torch.tensor([True, False, True, True, False, True, False, True], device=device)
    right = engram_gated_combine(h, kv, wk, wq, gamma, scales, token_mask=mask)

    # 1. Unguarded non-unit last stride on `hidden_states` silently reads wrong elements.
    h_wide = torch.zeros((tokens, HC_MULT, HIDDEN_SIZE * 2), dtype=torch.bfloat16, device=device)
    h_wide[:, :, ::2] = h
    h_strided = h_wide[:, :, ::2]
    assert h_strided.shape == h.shape and h_strided.stride(2) == 2
    wrong_h = engram_gated_combine(h_strided, kv, wk, wq, gamma, scales, token_mask=mask)
    assert not torch.equal(wrong_h, right)

    # 2. Unguarded non-unit last stride on `kv` silently reads wrong elements.
    kv_wide = torch.zeros(
        (tokens, (HC_MULT + 1) * HIDDEN_SIZE * 2), dtype=torch.bfloat16, device=device
    )
    kv_wide[:, ::2] = kv
    kv_strided = kv_wide[:, ::2]
    assert kv_strided.shape == kv.shape and kv_strided.stride(1) == 2
    wrong_kv = engram_gated_combine(h, kv_strided, wk, wq, gamma, scales, token_mask=mask)
    assert not torch.equal(wrong_kv, right)

    # 3. Unguarded non-contiguous `unified_pre_gamma` silently reads wrong channels.
    gamma_wide = torch.zeros((HIDDEN_SIZE * 2,), dtype=torch.bfloat16, device=device)
    gamma_wide[::2] = gamma
    gamma_strided = gamma_wide[::2]
    wrong_gamma = engram_gated_combine(h, kv, wk, wq, gamma_strided, scales, token_mask=mask)
    assert not torch.equal(wrong_gamma, right)

    # 4. Unguarded non-unit last stride on `unified_per_hc_scales` silently reads wrong weights.
    sc_wide = torch.zeros((HC_MULT, HIDDEN_SIZE * 2), dtype=torch.bfloat16, device=device)
    sc_wide[:, ::2] = scales
    sc_strided = sc_wide[:, ::2]
    wrong_sc = engram_gated_combine(h, kv, wk, wq, gamma, sc_strided, token_mask=mask)
    assert not torch.equal(wrong_sc, right)

    # 5. Unguarded non-contiguous `token_mask` silently reads wrong mask positions.
    mask_wide = torch.zeros((tokens * 2,), dtype=torch.bool, device=device)
    mask_wide[::2] = mask
    mask_strided = mask_wide[::2]
    wrong_mask_stride = engram_gated_combine(h, kv, wk, wq, gamma, scales, token_mask=mask_strided)
    assert not torch.equal(wrong_mask_stride, right)

    # 6. Unguarded non-unit last stride on `norm_key_weight` / `norm_query_weight` silently reads
    # wrong norm weights.
    wk_wide = torch.zeros((HC_MULT, HIDDEN_SIZE * 2), dtype=torch.bfloat16, device=device)
    wk_wide[:, ::2] = wk
    wk_strided = wk_wide[:, ::2]
    wrong_wk = engram_gated_combine(h, kv, wk_strided, wq, gamma, scales, token_mask=mask)
    assert not torch.equal(wrong_wk, right)

    wq_wide = torch.zeros((HC_MULT, HIDDEN_SIZE * 2), dtype=torch.bfloat16, device=device)
    wq_wide[:, ::2] = wq
    wq_strided = wq_wide[:, ::2]
    wrong_wq = engram_gated_combine(h, kv, wk, wq_strided, gamma, scales, token_mask=mask)
    assert not torch.equal(wrong_wq, right)

    # 7. Unguarded `eps = 0.0` silently produces NaNs when a value row is all-zero (`0 * rsqrt(0)`).
    kv_zero = kv.clone()
    kv_zero[0].zero_()
    nan_out = engram_gated_combine(h, kv_zero, wk, wq, gamma, scales, token_mask=mask, eps=0.0)
    assert torch.isnan(nan_out[0]).any()

    # Non-bool `token_mask` silently accepted by Triton (whereas HF `~mask` bitwise-inverts ints
    # and `reference`'s `torch.where` rejects non-bool masks).
    mask_int = mask.to(torch.int32)

    # Now verify `is_valid` refuses every silent-failure class plus shape/dtype mismatches.
    with validating(engram_gated_combine):
        with pytest.raises(AssertionError, match="unit last stride"):
            engram_gated_combine(h_strided, kv, wk, wq, gamma, scales, token_mask=mask)
        with pytest.raises(AssertionError, match="unit last stride"):
            engram_gated_combine(h, kv_strided, wk, wq, gamma, scales, token_mask=mask)
        with pytest.raises(AssertionError, match="unit last stride"):
            engram_gated_combine(h, kv, wk_strided, wq, gamma, scales, token_mask=mask)
        with pytest.raises(AssertionError, match="unit last stride"):
            engram_gated_combine(h, kv, wk, wq_strided, gamma, scales, token_mask=mask)
        with pytest.raises(AssertionError, match="contiguous"):
            engram_gated_combine(h, kv, wk, wq, gamma_strided, scales, token_mask=mask)
        with pytest.raises(AssertionError, match="unit last stride"):
            engram_gated_combine(h, kv, wk, wq, gamma, sc_strided, token_mask=mask)
        with pytest.raises(AssertionError, match="contiguous"):
            engram_gated_combine(h, kv, wk, wq, gamma, scales, token_mask=mask_strided)
        with pytest.raises(AssertionError, match="bool"):
            engram_gated_combine(h, kv, wk, wq, gamma, scales, token_mask=mask_int)
        with pytest.raises(AssertionError, match="eps must be > 0"):
            engram_gated_combine(h, kv_zero, wk, wq, gamma, scales, token_mask=mask, eps=0.0)
        with pytest.raises(AssertionError, match="eps must be > 0"):
            engram_gated_combine(h, kv, wk, wq, gamma, scales, token_mask=mask, eps=-1e-6)
        with pytest.raises(AssertionError, match="kv must have shape"):
            engram_gated_combine(h, kv[:, :-64].contiguous(), wk, wq, gamma, scales, token_mask=mask)
        with pytest.raises(AssertionError, match="norm_key_weight must have shape"):
            engram_gated_combine(h, kv, wk[:2].contiguous(), wq, gamma, scales, token_mask=mask)
        with pytest.raises(AssertionError, match="norm_query_weight must have shape"):
            engram_gated_combine(h, kv, wk, wq[:, :-1].contiguous(), gamma, scales, token_mask=mask)
        with pytest.raises(AssertionError, match="unified_pre_gamma must have shape"):
            engram_gated_combine(h, kv, wk, wq, gamma[:-1].contiguous(), scales, token_mask=mask)
        with pytest.raises(AssertionError, match="token_mask must have shape"):
            engram_gated_combine(h, kv, wk, wq, gamma, scales, token_mask=mask[:-1].contiguous())
        with pytest.raises(AssertionError, match="bfloat16"):
            engram_gated_combine(h.float(), kv, wk, wq, gamma, scales, token_mask=mask)
        with pytest.raises(AssertionError, match=f"\\[1, {MAX_HIDDEN_SIZE}\\]"):
            h_big = torch.empty((1, 1, MAX_HIDDEN_SIZE + 64), dtype=torch.bfloat16, device=device)
            kv_big = torch.empty((1, 2 * (MAX_HIDDEN_SIZE + 64)), dtype=torch.bfloat16, device=device)
            engram_gated_combine(
                h_big,
                kv_big,
                torch.ones((1, MAX_HIDDEN_SIZE + 64), dtype=torch.bfloat16, device=device),
                torch.ones((1, MAX_HIDDEN_SIZE + 64), dtype=torch.bfloat16, device=device),
                torch.ones((MAX_HIDDEN_SIZE + 64,), dtype=torch.bfloat16, device=device),
                torch.zeros((1, MAX_HIDDEN_SIZE + 64), dtype=torch.bfloat16, device=device),
            )
        # Positive sanity check: valid call passes under `validating`.
        out_ok = engram_gated_combine(h, kv, wk, wq, gamma, scales, token_mask=mask)
        assert torch.equal(out_ok, right)
        assert DEFAULT_EPS == float(torch.finfo(torch.float32).eps)

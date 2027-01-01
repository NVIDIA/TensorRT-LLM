# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Mistral 5 Flash MXFP4 clamped-ReLU-squared routed experts."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.moe.mxfp4_clamped_relu2 import (
    MX_BLOCK_SIZE,
    PackedMxfp4Experts,
    _swizzle_grouped_activation_scales_ref,
    clamped_relu2,
    dequantize_mxfp4,
    linear_to_mma_scales,
    mma_to_linear_scales,
    pack_mxfp4_expert_weights,
    quantize_mxfp8_linear_ref,
    run_mxfp4_clamped_relu2_moe,
)


def _has_blackwell_gpu() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major >= 10


def _make_random_mxfp4_weights(
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    *,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w1_u8 = torch.randint(
        0, 256, (num_experts, intermediate_size, hidden_size // 2), dtype=torch.uint8, generator=gen
    )
    # Keep scales around 2^-5 .. 2^-1 so activations stay inside realistic BF16/tanh range.
    w1_scale_u8 = torch.randint(
        121,
        126,
        (num_experts, intermediate_size, hidden_size // MX_BLOCK_SIZE),
        dtype=torch.uint8,
        generator=gen,
    )
    w2_u8 = torch.randint(
        0, 256, (num_experts, hidden_size, intermediate_size // 2), dtype=torch.uint8, generator=gen
    )
    w2_scale_u8 = torch.randint(
        120,
        125,
        (num_experts, hidden_size, intermediate_size // MX_BLOCK_SIZE),
        dtype=torch.uint8,
        generator=gen,
    )
    dev = torch.device(device)
    return (
        w1_u8.to(dev),
        w1_scale_u8.to(dev),
        w2_u8.to(dev),
        w2_scale_u8.to(dev),
    )


def _independent_vllm_ref_moe(
    x: torch.Tensor,
    w1_u8: torch.Tensor,
    w1_scale_u8: torch.Tensor,
    w2_u8: torch.Tensor,
    w2_scale_u8: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    clamp_value: float = 16.0,
) -> torch.Tensor:
    """Standalone reference matching E2M1 + UE8M0 group-32 Mistral 5 Flash MoE specification."""
    e2m1 = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=x.device,
    )

    def _dequant_2d(w_bytes: torch.Tensor, sf_bytes: torch.Tensor) -> torch.Tensor:
        n_rows, half_k = w_bytes.shape
        out = torch.empty((n_rows, half_k * 2), dtype=torch.float32, device=x.device)
        out[:, 0::2] = e2m1[(w_bytes & 0x0F).long()]
        out[:, 1::2] = e2m1[((w_bytes >> 4) & 0x0F).long()]
        scales = torch.pow(2.0, sf_bytes.float() - 127.0)
        return out * scales.repeat_interleave(32, dim=1)

    num_tokens, hidden = x.shape
    accum = torch.zeros((num_tokens, hidden), dtype=torch.float32, device=x.device)
    for tok in range(num_tokens):
        x_row = x[tok].float()
        for slot in range(topk_ids.shape[1]):
            expert = int(topk_ids[tok, slot].item())
            weight = float(topk_weights[tok, slot].item())
            w1 = _dequant_2d(w1_u8[expert], w1_scale_u8[expert])
            w2 = _dequant_2d(w2_u8[expert], w2_scale_u8[expert])
            h = (x_row @ w1.t()).to(x.dtype)
            h_clamped = (clamp_value * torch.tanh(h.float() / clamp_value)).to(x.dtype)
            act = F.relu(h_clamped).square().float()
            accum[tok] += weight * (act @ w2.t())
    return accum.to(x.dtype)


@pytest.mark.cpu_only
def test_clamped_relu2_exact_formula() -> None:
    x = torch.tensor([-100.0, -1.5, 0.0, 1.0, 8.0, 16.0, 100.0, 1000.0], dtype=torch.bfloat16)
    got = clamped_relu2(x, clamp_value=16.0)
    expected = F.relu((16.0 * torch.tanh(x.float() / 16.0)).to(torch.bfloat16)).square()
    assert torch.equal(got, expected)
    assert got[0].item() == 0.0
    assert got[1].item() == 0.0
    assert got[2].item() == 0.0
    assert got[-1].item() == pytest.approx(256.0, abs=1e-2)

    with pytest.raises(ValueError, match="positive"):
        clamped_relu2(x, clamp_value=0.0)


@pytest.mark.cpu_only
def test_e2m1_ue8m0_dequant_matches_vllm_spec() -> None:
    # Pack all 16 nibble codes into 8 bytes (repeated 2x = 16 bytes -> K=32 = 1 MX block).
    lo = torch.arange(0, 16, 2, dtype=torch.uint8)
    hi = torch.arange(1, 16, 2, dtype=torch.uint8)
    packed_half = lo | (hi << 4)
    w_u8 = torch.cat([packed_half, packed_half], dim=0).unsqueeze(0)  # [1, 16] -> K=32
    # Unit scale (127 -> 2^0 = 1.0) and scale 129 (2^2 = 4.0)
    w_batch = torch.cat([w_u8, w_u8], dim=0)  # [2, 16]
    s_batch = torch.tensor([[127], [129]], dtype=torch.uint8)
    deq = dequantize_mxfp4(w_batch, s_batch)
    expected_16 = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
    )
    expected_row0 = torch.cat([expected_16, expected_16])
    assert torch.equal(deq[0], expected_row0)
    assert torch.equal(deq[1], expected_row0 * 4.0)

    # Sentinel 255 in UE8M0 decodes to NaN.
    deq_nan = dequantize_mxfp4(w_u8, torch.tensor([[255]], dtype=torch.uint8))
    assert torch.isnan(deq_nan).all()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("num_experts", "rows", "k_blocks", "rows_pad", "k_blocks_pad"),
    [
        (4, 256, 8, 256, 8),
        (3, 160, 6, 256, 8),
        (2, 128, 4, 128, 4),
    ],
)
def test_mma_scale_layout_roundtrip_and_cutedsl_strides(
    num_experts: int, rows: int, k_blocks: int, rows_pad: int, k_blocks_pad: int
) -> None:
    gen = torch.Generator().manual_seed(7)
    lin = torch.randint(100, 150, (num_experts, rows, k_blocks), dtype=torch.uint8, generator=gen)
    mma = linear_to_mma_scales(lin, rows_pad=rows_pad, k_blocks_pad=k_blocks_pad)

    n_tiles = rows_pad // 128
    k_tiles = k_blocks_pad // 4
    assert mma.shape == (32, 4, n_tiles, 4, k_tiles, num_experts)
    # Must match FlashInfer CuTe-DSL _mxfp8_weight_scale_shape_and_strides exactly.
    expected_strides = (16, 4, k_tiles * 512, 1, 512, n_tiles * k_tiles * 512)
    assert mma.stride() == expected_strides

    recovered = mma_to_linear_scales(mma, rows=rows, k_blocks=k_blocks)
    assert torch.equal(recovered, lin)


@pytest.mark.cpu_only
def test_swizzle_grouped_activation_scales_matches_cutlass_formula() -> None:
    # 5 experts with counts [0, 4, 0, 132, 8] -> exercises empty groups and multi-128 tiles.
    m_indptr = torch.tensor([0, 0, 4, 4, 136, 144], dtype=torch.int32)
    k_blocks = 8
    gen = torch.Generator().manual_seed(11)
    lin = torch.randint(100, 150, (144, k_blocks), dtype=torch.uint8, generator=gen)
    swizzled = _swizzle_grouped_activation_scales_ref(lin, m_indptr)

    # Verify each non-empty group's 128x4 swizzled entries land at exact CUTLASS sf_m_offset.
    for g in range(5):
        m_start = int(m_indptr[g].item())
        m_end = int(m_indptr[g + 1].item())
        m_len = m_end - m_start
        if m_len == 0:
            continue
        sf_m_offset = ((m_start + g * 127) // 128) * 128
        base = sf_m_offset * k_blocks
        flat = swizzled.reshape(-1)
        for r in range(m_len):
            for c in range(k_blocks):
                off = (
                    (c % 4)
                    + (c // 4) * 512
                    + (r % 32) * 16
                    + ((r % 128) // 32) * 4
                    + (r // 128) * (128 * k_blocks)
                )
                assert int(flat[base + off].item()) == int(lin[m_start + r, c].item())


@pytest.mark.cpu_only
def test_quantize_mxfp8_linear_ref_accuracy() -> None:
    gen = torch.Generator().manual_seed(19)
    x = torch.randn((16, 128), dtype=torch.bfloat16, generator=gen) * 3.0
    x[0, :32] = 0.0  # exercise zero block
    x_fp8, sf_u8 = quantize_mxfp8_linear_ref(x)
    assert x_fp8.dtype == torch.float8_e4m3fn
    assert sf_u8.dtype == torch.uint8
    assert sf_u8.shape == (16, 4)
    assert int(sf_u8[0, 0].item()) == 127
    deq = x_fp8.float() * torch.exp2(sf_u8.float() - 127.0).repeat_interleave(32, dim=-1)
    assert torch.allclose(deq[0, :32], torch.zeros(32))
    rel_err = (deq - x.float()).norm() / x.float().norm()
    assert rel_err.item() < 0.05


@pytest.mark.cpu_only
def test_ref_moe_parity_against_independent_vllm_reference() -> None:
    num_experts, hidden, inter, num_tokens, top_k = 8, 128, 256, 6, 3
    w1_u8, w1_sf, w2_u8, w2_sf = _make_random_mxfp4_weights(num_experts, hidden, inter, seed=101)
    gen = torch.Generator().manual_seed(102)
    x = (torch.randn((num_tokens, hidden), generator=gen) * 0.5).to(torch.bfloat16)
    logits = torch.randn((num_tokens, num_experts), generator=gen)
    topk_vals, topk_ids = torch.topk(logits, top_k, dim=-1)
    topk_weights = F.softmax(topk_vals, dim=-1) * 2.5

    packed = pack_mxfp4_expert_weights(w1_u8, w1_sf, w2_u8, w2_sf)
    assert isinstance(packed, PackedMxfp4Experts)
    got = run_mxfp4_clamped_relu2_moe(
        x, packed, topk_ids.to(torch.int32), topk_weights, clamp_value=16.0, backend="ref"
    )
    expected = _independent_vllm_ref_moe(
        x, w1_u8, w1_sf, w2_u8, w2_sf, topk_ids, topk_weights, clamp_value=16.0
    )
    assert got.dtype == torch.bfloat16
    assert got.shape == (num_tokens, hidden)
    torch.testing.assert_close(got.float(), expected.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.cpu_only
@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_moe_tp_sharding_exact_sum(tp_size: int) -> None:
    num_experts, hidden, inter, num_tokens, top_k = 8, 128, 512, 5, 4
    w1_u8, w1_sf, w2_u8, w2_sf = _make_random_mxfp4_weights(num_experts, hidden, inter, seed=201)
    gen = torch.Generator().manual_seed(202)
    x_f32 = torch.randn((num_tokens, hidden), generator=gen) * 0.4
    x_bf16 = x_f32.to(torch.bfloat16)
    logits = torch.randn((num_tokens, num_experts), generator=gen)
    topk_vals, topk_ids = torch.topk(logits, top_k, dim=-1)
    topk_weights = torch.sigmoid(topk_vals)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True) * 2.5

    full_packed = pack_mxfp4_expert_weights(w1_u8, w1_sf, w2_u8, w2_sf, tp_rank=0, tp_size=1)

    # 1. Exact algebraic linearity in FP32 (verifies zero sharding/offset bugs).
    ref_f32 = run_mxfp4_clamped_relu2_moe(
        x_f32, full_packed, topk_ids.to(torch.int32), topk_weights, backend="ref"
    )
    sum_f32 = torch.zeros_like(ref_f32)
    # 2. BF16 partial sums (rounded per rank to BF16 before reduction).
    ref_bf16 = run_mxfp4_clamped_relu2_moe(
        x_bf16, full_packed, topk_ids.to(torch.int32), topk_weights, backend="ref"
    )
    sum_bf16 = torch.zeros_like(ref_bf16, dtype=torch.float32)

    for tp_rank in range(tp_size):
        sharded = pack_mxfp4_expert_weights(
            w1_u8, w1_sf, w2_u8, w2_sf, tp_rank=tp_rank, tp_size=tp_size
        )
        assert sharded.intermediate_size_local == inter // tp_size
        sum_f32 += run_mxfp4_clamped_relu2_moe(
            x_f32,
            sharded,
            topk_ids.to(torch.int32),
            topk_weights,
            tp_rank=tp_rank,
            tp_size=tp_size,
            backend="ref",
        )
        sum_bf16 += run_mxfp4_clamped_relu2_moe(
            x_bf16,
            sharded,
            topk_ids.to(torch.int32),
            topk_weights,
            tp_rank=tp_rank,
            tp_size=tp_size,
            backend="ref",
        ).float()

    torch.testing.assert_close(sum_f32, ref_f32, atol=1e-4, rtol=1e-4)
    cos = F.cosine_similarity(sum_bf16.flatten(), ref_bf16.float().flatten(), dim=0)
    assert cos.item() > 0.9999
    torch.testing.assert_close(sum_bf16.to(torch.bfloat16), ref_bf16, atol=1e-1, rtol=2e-2)


@pytest.mark.cpu_only
@pytest.mark.parametrize("ep_size", [2, 4])
def test_ep_scatter_reduce_exact_sum(ep_size: int) -> None:
    num_experts, hidden, inter, num_tokens, top_k = 16, 128, 256, 7, 4
    w1_u8, w1_sf, w2_u8, w2_sf = _make_random_mxfp4_weights(num_experts, hidden, inter, seed=301)
    gen = torch.Generator().manual_seed(302)
    x_f32 = torch.randn((num_tokens, hidden), generator=gen) * 0.4
    x_bf16 = x_f32.to(torch.bfloat16)
    logits = torch.randn((num_tokens, num_experts), generator=gen)
    topk_vals, topk_ids = torch.topk(logits, top_k, dim=-1)
    # Force token 0 to only touch experts in rank 0 so other EP ranks see zero slots for token 0.
    topk_ids[0] = torch.arange(top_k, dtype=topk_ids.dtype)
    topk_weights = F.softmax(topk_vals, dim=-1) * 2.5

    full_packed = pack_mxfp4_expert_weights(w1_u8, w1_sf, w2_u8, w2_sf)
    ref_f32 = run_mxfp4_clamped_relu2_moe(
        x_f32, full_packed, topk_ids.to(torch.int32), topk_weights, backend="ref"
    )
    ref_bf16 = run_mxfp4_clamped_relu2_moe(
        x_bf16, full_packed, topk_ids.to(torch.int32), topk_weights, backend="ref"
    )

    e_local = num_experts // ep_size
    ep_sum_f32 = torch.zeros_like(ref_f32)
    ep_sum_bf16 = torch.zeros_like(ref_bf16, dtype=torch.float32)
    for ep_rank in range(ep_size):
        lo = ep_rank * e_local
        hi = lo + e_local
        rank_packed = pack_mxfp4_expert_weights(
            w1_u8[lo:hi], w1_sf[lo:hi], w2_u8[lo:hi], w2_sf[lo:hi]
        )
        ep_sum_f32 += run_mxfp4_clamped_relu2_moe(
            x_f32,
            rank_packed,
            topk_ids.to(torch.int32),
            topk_weights,
            ep_rank=ep_rank,
            ep_size=ep_size,
            backend="ref",
        )
        partial = run_mxfp4_clamped_relu2_moe(
            x_bf16,
            rank_packed,
            topk_ids.to(torch.int32),
            topk_weights,
            ep_rank=ep_rank,
            ep_size=ep_size,
            backend="ref",
        )
        if ep_rank > 0:
            assert torch.equal(partial[0], torch.zeros(hidden, dtype=torch.bfloat16))
        ep_sum_bf16 += partial.float()

    torch.testing.assert_close(ep_sum_f32, ref_f32, atol=1e-4, rtol=1e-4)
    cos = F.cosine_similarity(ep_sum_bf16.flatten(), ref_bf16.float().flatten(), dim=0)
    assert cos.item() > 0.9999
    torch.testing.assert_close(ep_sum_bf16.to(torch.bfloat16), ref_bf16, atol=1e-1, rtol=2e-2)


@pytest.mark.cpu_only
def test_empty_tokens_and_validation_errors() -> None:
    w1_u8, w1_sf, w2_u8, w2_sf = _make_random_mxfp4_weights(4, 128, 256, seed=401)
    packed = pack_mxfp4_expert_weights(w1_u8, w1_sf, w2_u8, w2_sf)

    empty_x = torch.empty((0, 128), dtype=torch.bfloat16)
    empty_ids = torch.empty((0, 2), dtype=torch.int32)
    empty_w = torch.empty((0, 2), dtype=torch.float32)
    out = run_mxfp4_clamped_relu2_moe(empty_x, packed, empty_ids, empty_w, backend="ref")
    assert out.shape == (0, 128)
    assert out.dtype == torch.bfloat16

    x = torch.zeros((2, 128), dtype=torch.bfloat16)
    ids = torch.zeros((2, 2), dtype=torch.int32)
    w = torch.ones((2, 2), dtype=torch.float32)
    with pytest.raises(ValueError, match="Unsupported backend"):
        run_mxfp4_clamped_relu2_moe(x, packed, ids, w, backend="nonexistent")
    with pytest.raises(ValueError, match="TP metadata"):
        run_mxfp4_clamped_relu2_moe(x, packed, ids, w, tp_rank=1, tp_size=2, backend="ref")
    with pytest.raises(ValueError, match="ep_rank"):
        run_mxfp4_clamped_relu2_moe(x, packed, ids, w, ep_rank=2, ep_size=2, backend="ref")


@pytest.mark.skipif(not _has_blackwell_gpu(), reason="Requires Blackwell GPU (SM >= 100)")
@pytest.mark.parametrize("tp_size", [1, 4])
def test_blackwell_gpu_w4a8_vs_ref(tp_size: int) -> None:
    """Compare Blackwell W4A8 fast path and BF16 fallback against exact ref at latent dims."""
    device = torch.device("cuda")
    # Use Mistral 5 Flash latent dim 1536 and intermediate dim 7168 (sharded by tp_size).
    num_experts, hidden, inter, num_tokens, top_k = 16, 1536, 7168, 12, 10
    w1_u8, w1_sf, w2_u8, w2_sf = _make_random_mxfp4_weights(
        num_experts, hidden, inter, seed=501, device=device
    )
    gen = torch.Generator(device="cpu").manual_seed(502)
    x = (torch.randn((num_tokens, hidden), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    logits = torch.randn((num_tokens, num_experts), generator=gen).to(device)
    topk_vals, topk_ids = torch.topk(logits, top_k, dim=-1)
    topk_weights = F.softmax(topk_vals, dim=-1) * 2.5

    packed = pack_mxfp4_expert_weights(
        w1_u8, w1_sf, w2_u8, w2_sf, tp_rank=0, tp_size=tp_size, device=device
    )
    ref_out = run_mxfp4_clamped_relu2_moe(
        x, packed, topk_ids.to(torch.int32), topk_weights, tp_rank=0, tp_size=tp_size, backend="ref"
    )
    bf16_out = run_mxfp4_clamped_relu2_moe(
        x,
        packed,
        topk_ids.to(torch.int32),
        topk_weights,
        tp_rank=0,
        tp_size=tp_size,
        backend="bf16_dequant",
    )
    fast_out = run_mxfp4_clamped_relu2_moe(
        x,
        packed,
        topk_ids.to(torch.int32),
        topk_weights,
        tp_rank=0,
        tp_size=tp_size,
        backend="auto",
    )

    # BF16 dequant fallback matches ref within BF16 GEMM rounding (K=7168).
    bf16_cos = F.cosine_similarity(bf16_out.float().flatten(), ref_out.float().flatten(), dim=0)
    bf16_rel_l2 = (bf16_out.float() - ref_out.float()).norm() / ref_out.float().norm().clamp(
        min=1e-6
    )
    assert bf16_cos.item() > 0.9999
    assert bf16_rel_l2.item() < 0.01
    # W4A8 MXFP8 activation quantization introduces small FP8 rounding; check cosine & relative L2.
    cos = F.cosine_similarity(fast_out.float().flatten(), ref_out.float().flatten(), dim=0)
    rel_l2 = (fast_out.float() - ref_out.float()).norm() / ref_out.float().norm().clamp(min=1e-6)
    assert cos.item() > 0.995
    assert rel_l2.item() < 0.08


@pytest.mark.cpu_only
def test_auto_backend_on_cuda_raises_without_flashinfer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Auto backend on CUDA raises instead of silently falling back to slow bf16_dequant."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.moe import (
        mxfp4_clamped_relu2 as moe_mod,
    )

    w1_u8, w1_sf, w2_u8, w2_sf = _make_random_mxfp4_weights(4, 64, 64, seed=7)
    packed = pack_mxfp4_expert_weights(w1_u8, w1_sf, w2_u8, w2_sf)
    cuda_dev = torch.device("cuda", 0)

    monkeypatch.setattr(moe_mod, "_is_blackwell_device", lambda _dev: True)
    monkeypatch.setattr(
        moe_mod,
        "_probe_flashinfer_cutedsl_clamped_relu2",
        lambda: (None, False, "flashinfer unavailable"),
    )
    monkeypatch.setattr(moe_mod, "_probe_flashinfer_group_gemm", lambda: (None, None))
    with pytest.raises(RuntimeError, match="requires a Blackwell CUDA device with FlashInfer"):
        moe_mod._resolve_backend("auto", cuda_dev, packed)

    monkeypatch.setattr(moe_mod, "_is_blackwell_device", lambda _dev: False)
    with pytest.raises(RuntimeError, match="requires a Blackwell CUDA device with FlashInfer"):
        moe_mod._resolve_backend("auto", cuda_dev, packed)

    # Explicit diagnostic backends and CPU auto-selection remain available.
    assert moe_mod._resolve_backend("bf16_dequant", cuda_dev, packed) == "bf16_dequant"
    assert moe_mod._resolve_backend("ref", cuda_dev, packed) == "ref"
    assert moe_mod._resolve_backend("auto", torch.device("cpu"), packed) == "ref"


@pytest.mark.cpu_only
def test_sm103_w4a8_clamped_relu2_moe_op_wrapper_cells_and_load_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drive Sm103W4a8ClampedRelu2Moe.CELLS and verify load-time MoE backend resolution."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash import decoder as decoder_mod
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.moe import (
        mxfp4_clamped_relu2 as moe_mod,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common import (
        layer_views as lv_mod,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.ops import (
        moe as sm103_moe_ops,
    )

    # 1. Drive Sm103W4a8ClampedRelu2Moe across all declared CELLS.
    assert len(sm103_moe_ops.Sm103W4a8ClampedRelu2Moe.CELLS) > 0
    for idx, cell in enumerate(sm103_moe_ops.Sm103W4a8ClampedRelu2Moe.CELLS):
        spec = cell.spec
        ep_size = spec["ep_size"]
        local_e = spec["num_experts"] // ep_size
        w1_u8, w1_sf, w2_u8, w2_sf = _make_random_mxfp4_weights(
            local_e, spec["hidden"], spec["inter"], seed=100 + idx
        )
        packed = pack_mxfp4_expert_weights(w1_u8, w1_sf, w2_u8, w2_sf)
        gen = torch.Generator(device="cpu").manual_seed(200 + idx)
        x = torch.randn((spec["num_tokens"], spec["hidden"]), generator=gen, dtype=torch.bfloat16)
        ids = torch.randint(
            0,
            spec["num_experts"],
            (spec["num_tokens"], spec["topk"]),
            generator=gen,
            dtype=torch.int32,
        )
        scales = torch.rand((spec["num_tokens"], spec["topk"]), generator=gen, dtype=torch.float32)
        sm103_moe_ops.sm103_w4a8_clamped_relu2_moe.is_valid(
            x,
            packed,
            ids,
            scales,
            clamp_value=7.0,
            ep_rank=0,
            ep_size=ep_size,
            use_cutedsl_kernel=False,
            fallback_backend="ref",
        )
        got = sm103_moe_ops.sm103_w4a8_clamped_relu2_moe(
            x,
            packed,
            ids,
            scales,
            clamp_value=7.0,
            ep_rank=0,
            ep_size=ep_size,
            use_cutedsl_kernel=False,
            fallback_backend="ref",
        )
        ref = sm103_moe_ops.sm103_w4a8_clamped_relu2_moe.reference(
            x,
            packed,
            ids,
            scales,
            clamp_value=7.0,
            ep_rank=0,
            ep_size=ep_size,
        )
        assert got is not None
        torch.testing.assert_close(got.float(), ref.float(), atol=0.0, rtol=0.0)
        out_buf = torch.empty_like(got)
        got_out = sm103_moe_ops.sm103_w4a8_clamped_relu2_moe(
            x,
            packed,
            ids,
            scales,
            clamp_value=7.0,
            ep_rank=0,
            ep_size=ep_size,
            use_cutedsl_kernel=False,
            fallback_backend="ref",
            output=out_buf,
        )
        assert got_out is out_buf
        torch.testing.assert_close(got_out.float(), ref.float(), atol=0.0, rtol=0.0)

    # 1b. Deferred fallback RuntimeError surfaces when the generic fallback path is taken.
    with pytest.raises(RuntimeError, match="fallback unavailable"):
        sm103_moe_ops.sm103_w4a8_clamped_relu2_moe(
            x,
            packed,
            ids,
            scales,
            clamp_value=7.0,
            ep_rank=0,
            ep_size=ep_size,
            use_cutedsl_kernel=False,
            fallback_backend=RuntimeError("fallback unavailable"),
        )

    # 2. Default decoder resolves FlashInfer availability once at post_load_weights (not per step).
    w1_u8, w1_sf, w2_u8, w2_sf = _make_random_mxfp4_weights(4, 64, 64, seed=9)
    packed = pack_mxfp4_expert_weights(w1_u8, w1_sf, w2_u8, w2_sf)
    resolve_calls: list[str] = []
    orig_resolve = moe_mod.resolve_mxfp4_moe_backend

    def _counting_resolve(dev, pk):
        resolve_calls.append(dev.type)
        return orig_resolve(dev, pk)

    monkeypatch.setattr(moe_mod, "resolve_mxfp4_moe_backend", _counting_resolve)
    dec = object.__new__(decoder_mod.Mistral5FlashDecoder)
    dec.packed_experts = {"l0_": packed}
    dec._moe_backends = {}
    dec.post_load_weights()
    assert resolve_calls == ["cpu"]
    assert dec._moe_backend_for("l0_", torch.device("cpu"), packed) == "ref"
    assert dec._moe_backend_for("l0_", torch.device("cpu"), packed) == "ref"
    assert resolve_calls == ["cpu"]

    # 3. SM103 base decoder resolves availability once and delegates shape dispatch to the op.
    avail_calls: list[str] = []
    monkeypatch.setattr(
        lv_mod,
        "is_sm103_cutedsl_moe_available",
        lambda dev, _pk: avail_calls.append(dev.type) or False,
    )
    monkeypatch.setattr(lv_mod, "resolve_mxfp4_moe_backend", _counting_resolve)
    sm103_dec = object.__new__(lv_mod.Sm103BaseDecoder)
    sm103_dec.packed_experts = {"l0_": packed}
    sm103_dec._sm103_cutedsl_moe_available = {}
    sm103_dec._fallback_moe_backends = {}
    sm103_dec.activation_clamp_value = 7.0
    sm103_dec.moe_ep_rank = 0
    sm103_dec.moe_ep_size = 1
    sm103_dec.moe_tp_rank = 0
    sm103_dec.moe_tp_size = 1
    x_small = torch.randn((3, 64), dtype=torch.bfloat16)
    ids_small = torch.zeros((3, 2), dtype=torch.int32)
    scales_small = torch.ones((3, 2), dtype=torch.float32)
    out1 = sm103_dec._run_local_mxfp4_moe("l0_", x_small, ids_small, scales_small)
    out2 = sm103_dec._run_local_mxfp4_moe("l0_", x_small, ids_small, scales_small)
    assert out1 is not None and out2 is not None
    torch.testing.assert_close(out1.float(), out2.float(), atol=0.0, rtol=0.0)
    assert avail_calls == ["cpu"]
    assert resolve_calls == ["cpu", "cpu"]

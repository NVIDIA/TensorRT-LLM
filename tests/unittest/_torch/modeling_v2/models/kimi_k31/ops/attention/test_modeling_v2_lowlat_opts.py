# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 MLA query-chain and gated value parity plus shared-expert split-K."""

from __future__ import annotations

import math

import pytest
import torch


@pytest.mark.parametrize(
    "m,g,h,tpb,preload_latent,num_contexts,layer_in_pool",
    [
        (1, 1, 6, 64, True, 0, 0),
        (6, 1, 6, 64, True, 0, 1),
        (8, 2, 12, 64, False, 1, 0),
        (16, 2, 6, 64, True, 0, 1),
        (24, 4, 3, 32, True, 0, 1),
        (40, 40, 6, 128, False, 0, 0),
        (64, 8, 12, 64, True, 0, 0),
    ],
)
def test_mla_nope_query_chain_gpu_equivalence_vs_bmm_and_rope(
    m: int,
    g: int,
    h: int,
    tpb: int,
    preload_latent: bool,
    num_contexts: int,
    layer_in_pool: int,
) -> None:
    """Fused NoPE query-chain kernel matches bmm_out + mla_rope_generation across all outputs."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("requires SM10x CUDA GPU")
    pytest.importorskip("cutlass.cute")

    from tensorrt_llm._torch.modeling_v2.catalog.attention.mla_rope_generation import (
        mla_rope_generation,
    )
    from tensorrt_llm._torch.modeling_v2.catalog.gemm.bmm_out import bmm_out
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.mla_nope_query_chain import (
        K31MlaNopeQueryChain,
        can_run_mla_nope_query_chain,
        is_mla_nope_query_chain_compiled,
        k31_mla_nope_query_chain,
        k31_mla_nope_query_chain_into,
    )

    assert K31MlaNopeQueryChain.CELLS
    device = torch.device("cuda")
    seq_len = m // g
    num_seqs = num_contexts + g
    gen = torch.Generator(device=device).manual_seed(1000 + m * 31 + g * 7 + h)

    # Non-contiguous q_nope / q_pe views matching K31MLA q_b_proj output split.
    projected = torch.randn(m, h * 192, generator=gen, dtype=torch.bfloat16, device=device) * 0.5
    q_nope, q_pe = projected.view(m, h, 192).split([128, 64], dim=-1)
    k_b_proj_trans = torch.randn(
        h, 512, 128, generator=gen, dtype=torch.bfloat16, device=device
    ) / math.sqrt(128.0)
    latent_cache = torch.randn(m, 576, generator=gen, dtype=torch.bfloat16, device=device) * 0.5

    # Ensure every generation sequence has kv_len >= seq_len and exercises page-boundary crossings.
    gen_kv_lens = [seq_len + ((i * 37 + tpb - 2) % (tpb * 3)) for i in range(g)]
    ctx_kv_lens = [tpb + 5] * num_contexts
    all_kv_lens = ctx_kv_lens + gen_kv_lens
    max_seq_len = max(all_kv_lens) + 16
    max_blocks = (max_seq_len + tpb - 1) // tpb

    # Assign unique physical block IDs per (seq, block_idx) so no two tokens collide.
    num_phys_blocks = num_seqs * max_blocks + layer_in_pool + 2
    block_offsets_cpu = torch.zeros(1, num_seqs, 2, max_blocks, dtype=torch.int32)
    next_blk = 0
    for s_idx in range(num_seqs):
        for b_idx in range(max_blocks):
            block_offsets_cpu[0, s_idx, 0, b_idx] = next_blk
            next_blk += 1
    block_offsets_cuda = block_offsets_cpu.to(device)
    seq_lens_cuda = torch.tensor(all_kv_lens, dtype=torch.int32, device=device)
    host_past_kv_lens = torch.tensor(
        [length - seq_len for length in all_kv_lens], dtype=torch.int32
    )
    host_ctx_lens = torch.ones(num_seqs, dtype=torch.int32)

    # Identity RoPE table (cos=1, sin=0) matching K31MLAAttention (duplicate_data=True -> 128 floats/pos).
    rotary_cos_sin = torch.zeros(max_seq_len, 128, dtype=torch.float32, device=device)
    rotary_cos_sin[:, 0::2] = 1.0

    q_scaling = 1.0 / (0.1 * math.log(40.0) + 1.0) ** 2
    bmm1_scale = 1.0 / (q_scaling * math.sqrt(192.0))

    # Baseline buffers (bmm_out + mla_rope_generation).
    pool_base = torch.randint(0, 255, (num_phys_blocks, tpb, 576), dtype=torch.uint8, device=device)
    pool_fused = pool_base.clone()
    pool_mapping = torch.tensor([[0, 0], [0, layer_in_pool]], dtype=torch.int32)
    local_layer_idx = 1

    fused_q_base = torch.empty(m, h, 576, dtype=torch.bfloat16, device=device)
    quant_q_base = torch.empty(m, h, 576, dtype=torch.uint8, device=device)
    cu_q_base = torch.full((num_seqs + 1,), -1, dtype=torch.int32, device=device)
    cu_kv_base = torch.full((num_seqs + 1,), -1, dtype=torch.int32, device=device)
    counter_base = torch.full((1,), 0xDEADBEEF, dtype=torch.uint32, device=device)
    bmm1_base = torch.full((2,), -1.0, dtype=torch.float32, device=device)
    bmm2_base = torch.full((1,), -1.0, dtype=torch.float32, device=device)

    bmm_out(
        q_nope.transpose(0, 1),
        k_b_proj_trans.transpose(1, 2),
        fused_q_base[:, :, :512].transpose(0, 1),
    )
    mla_rope_generation(
        fused_q_base,
        q_pe,
        latent_cache,
        rotary_cos_sin,
        cu_q_base,
        cu_kv_base,
        counter_base,
        bmm1_base,
        bmm2_base,
        quant_q_base,
        seq_lens_cuda,
        host_past_kv_lens,
        host_ctx_lens,
        num_contexts,
        block_offsets_cuda,
        torch.tensor([[pool_base.data_ptr(), 0]], dtype=torch.int64),
        pool_mapping,
        None,
        None,
        None,
        None,
        None,
        [None, None],
        seq_len,
        local_layer_idx,
        h,
        1,
        576,
        0,
        tpb,
        max_seq_len,
        1,
        128,
        q_scaling,
        1536,
        512,
        128,
        64,
        512,
        True,
    )

    # Fused kernel buffers.
    quant_q_fused = torch.empty(m, h, 576, dtype=torch.uint8, device=device)
    cu_q_fused = torch.full((num_seqs + 1,), -1, dtype=torch.int32, device=device)
    cu_kv_fused = torch.full((num_seqs + 1,), -1, dtype=torch.int32, device=device)
    counter_fused = torch.full((1,), 0xDEADBEEF, dtype=torch.uint32, device=device)
    bmm1_fused = torch.full((2,), -1.0, dtype=torch.float32, device=device)
    bmm2_fused = torch.full((1,), -1.0, dtype=torch.float32, device=device)

    layer_pool_ptr = pool_fused.data_ptr() + layer_in_pool * tpb * 576
    kv_lens_gen = seq_lens_cuda[num_contexts : num_contexts + g]
    block_offsets_gen = block_offsets_cuda[0, num_contexts : num_contexts + g, 0, :]

    assert can_run_mla_nope_query_chain(
        q_nope,
        q_pe,
        k_b_proj_trans,
        latent_cache,
        kv_lens_gen,
        block_offsets_gen,
        quant_q_fused,
        cu_q_fused,
        cu_kv_fused,
        counter_fused,
        bmm1_fused,
        bmm2_fused,
        layer_pool_ptr=layer_pool_ptr,
        tokens_per_block=tpb,
    )
    k31_mla_nope_query_chain_into(
        q_nope,
        q_pe,
        k_b_proj_trans,
        latent_cache,
        kv_lens_gen,
        block_offsets_gen,
        quant_q_fused,
        cu_q_fused,
        cu_kv_fused,
        counter_fused,
        bmm1_fused,
        bmm2_fused,
        layer_pool_ptr=layer_pool_ptr,
        tokens_per_block=tpb,
        bmm1_scale=bmm1_scale,
        preload_latent=preload_latent,
    )
    torch.cuda.synchronize()
    assert is_mla_nope_query_chain_compiled(m, preload_latent=preload_latent)

    # Bit-exact outputs: scheduler buffers, BMM scales, paged FP8 KV pool, and q_pe half.
    assert torch.equal(cu_q_fused[: g + 1], cu_q_base[: g + 1])
    assert torch.equal(cu_kv_fused[: g + 1], cu_kv_base[: g + 1])
    assert torch.equal(counter_fused, counter_base)
    assert torch.equal(bmm1_fused, bmm1_base)
    assert torch.equal(bmm2_fused, bmm2_base)
    assert torch.equal(pool_fused, pool_base)
    assert torch.equal(quant_q_fused[:, :, 512:], quant_q_base[:, :, 512:])

    # Absorbed q_nope FP8 half: FP32 summation order vs cuBLAS BMM matches within 1 FP8 E4M3 ULP
    # (3 mantissa bits -> 1 ULP at a power-of-two boundary like 0.5 vs 0.5625 is 1/8 = 0.125).
    got_f32 = quant_q_fused[:, :, :512].view(torch.float8_e4m3fn).float()
    base_f32 = quant_q_base[:, :, :512].view(torch.float8_e4m3fn).float()
    ref_out = k31_mla_nope_query_chain.reference(
        q_nope, q_pe, k_b_proj_trans, latent_cache, kv_lens_gen, bmm1_scale=bmm1_scale
    )
    ref_f32 = ref_out.quant_q_buffer[:, :, :512].view(torch.float8_e4m3fn).float()
    torch.testing.assert_close(got_f32, base_f32, atol=1e-2, rtol=0.13)
    torch.testing.assert_close(got_f32, ref_f32, atol=1e-2, rtol=0.13)
    # Exact bit match on >99% of FP8 elements (only rare FP32 summation tie-breaks differ by 1 ULP).
    exact_frac = (quant_q_fused[:, :, :512] == quant_q_base[:, :, :512]).float().mean().item()
    assert exact_frac > 0.99, f"expected >99% FP8 bit match, got {exact_frac:.4f}"


@pytest.mark.parametrize("m", [1, 7, 8, 9, 15, 16, 17, 24, 36, 48, 64])
@pytest.mark.parametrize("h", [3, 6, 12])
@pytest.mark.parametrize("preload_gate", [False, True])
def test_mla_vb_gate_tc_gpu_equivalence(
    monkeypatch: pytest.MonkeyPatch, m: int, h: int, preload_gate: bool
) -> None:
    """Tensor-Core mma.sync.m16n8k16 MlaVbGateTCKernel matches FP32 reference & scalar fallback."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("requires SM10x CUDA GPU")
    pytest.importorskip("cutlass.cute")

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import (
        mla_vb_gate as kmod,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.mla_vb_gate import (
        K31MlaVbGate,
        k31_mla_vb_gate,
        k31_mla_vb_gate_into,
    )

    assert K31MlaVbGate.CELLS
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(2026 + m * 17 + h * 3 + int(preload_gate))
    latent = torch.randn((m, h, 512), generator=gen, dtype=torch.bfloat16, device=device) * 0.5
    v_b = torch.randn((h, 128, 512), generator=gen, dtype=torch.bfloat16, device=device) * 0.05
    packed = torch.randn(
        (m, max(3040, h * 128 + 64)), generator=gen, dtype=torch.bfloat16, device=device
    )
    gate = packed[:, : h * 128]
    ref = k31_mla_vb_gate.reference(latent, v_b, gate)

    # Default path (TC single-tile for M <= 16, 2D-grid multi-tile TC for M = 17..64).
    monkeypatch.setenv(kmod.ENV_MLA_VB_GATE_TC, "1")
    out_tc = torch.empty((m, h * 128), dtype=torch.bfloat16, device=device)
    k31_mla_vb_gate_into(latent, v_b, gate, out_tc, preload_gate=preload_gate)
    torch.cuda.synchronize()
    assert kmod.is_compiled(m, preload_gate=preload_gate)
    exact_frac = (out_tc == ref).float().mean().item()
    assert exact_frac >= 0.995, f"M={m} H={h} preload={preload_gate} exact_frac={exact_frac:.4f}"
    mean_diff = (out_tc.float() - ref.float()).abs().mean().item()
    assert mean_diff <= 1e-5, f"M={m} H={h} preload={preload_gate} mean_diff={mean_diff:.3e}"
    torch.testing.assert_close(out_tc.float(), ref.float(), atol=5e-3, rtol=1e-2)

    # Verify opt-out env selects scalar path and matches closely across single & multi-tile M.
    if m in (8, 16, 24, 48) and h in (6, 12):
        monkeypatch.setenv(kmod.ENV_MLA_VB_GATE_TC, "0")
        monkeypatch.setattr(
            kmod, "_compile_tc", lambda *a, **kw: pytest.fail("TC dispatch disabled")
        )
        out_scalar = torch.empty_like(out_tc)
        k31_mla_vb_gate_into(latent, v_b, gate, out_scalar, preload_gate=preload_gate)
        torch.cuda.synchronize()
        assert kmod.is_compiled(m, preload_gate=preload_gate)
        assert (out_tc == out_scalar).float().mean().item() >= 0.995
        torch.testing.assert_close(out_tc.float(), out_scalar.float(), atol=5e-3, rtol=1e-2)


@pytest.mark.parametrize("m", [1, 8, 9, 16])
def test_shared_expert_down_tep16_splitkc_gpu_parity(m: int) -> None:
    """TEP16 shared-expert down (7168, 384) split_k=1 ChunkedSplitKGemm matches F.linear."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("requires SM10x CUDA GPU")
    pytest.importorskip("cutlass.cute")

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_linear import (
        k31_low_m_linear,
        low_m_choice,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_plans import (
        K31_LOW_M_PLAN_TEP16_SHARED,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(9100 + m)
    act = (torch.randn((m, 384), generator=gen, device=device) * 0.25).to(torch.bfloat16)
    weight = (torch.randn((7168, 384), generator=gen, device=device) * 0.05).to(torch.bfloat16)

    want_choice = ("splitkc", 64, 8, 1, 3) if m <= 8 else ("splitkc", 64, 16, 1, 3)
    assert low_m_choice(K31_LOW_M_PLAN_TEP16_SHARED, act, weight) == want_choice

    got = k31_low_m_linear(act, weight, K31_LOW_M_PLAN_TEP16_SHARED, True)
    ref = torch.nn.functional.linear(act, weight)
    torch.cuda.synchronize()
    torch.testing.assert_close(got.float(), ref.float(), atol=5e-2, rtol=2e-2)

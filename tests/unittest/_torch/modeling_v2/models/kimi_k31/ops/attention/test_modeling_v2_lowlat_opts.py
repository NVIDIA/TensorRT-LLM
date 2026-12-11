# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 GPU parity tests for Kimi K3.1 low-latency attention, AttnRes, GVR Top-K, and shared-expert ops."""

from __future__ import annotations

import math

import pytest
import torch

# ---------------------------------------------------------------------------
# 1. GPU equivalence: MlaNopeQueryChainKernel vs bmm_out + mla_rope_generation
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 7. GPU equivalence: MlaVbGateTCKernel & AttnResFastKernel(write_pre_norm)
# ---------------------------------------------------------------------------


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
        out_scalar = torch.empty_like(out_tc)
        k31_mla_vb_gate_into(latent, v_b, gate, out_scalar, preload_gate=preload_gate)
        torch.cuda.synchronize()
        assert kmod.is_compiled(m, preload_gate=preload_gate)
        assert (out_tc == out_scalar).float().mean().item() >= 0.995
        torch.testing.assert_close(out_tc.float(), out_scalar.float(), atol=5e-3, rtol=1e-2)


@pytest.mark.parametrize("m", [1, 8, 16])
@pytest.mark.parametrize("num_snaps", [1, 7, 8])
def test_attn_res_write_pre_norm_and_updated_out_gpu_equivalence(m: int, num_snaps: int) -> None:
    """AttnResFastKernel(write_pre_norm=True) writes exact pre-RMSNorm mixture & updated_out."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("requires SM10x CUDA GPU")
    pytest.importorskip("cutlass.cute")

    from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.norm import attn_res as ar_mod

    device = torch.device("cuda")
    hidden = ar_mod.HIDDEN_SIZE
    gen = torch.Generator(device=device).manual_seed(4200 + m * 13 + num_snaps)
    prefix = torch.randn((m, hidden), generator=gen, dtype=torch.bfloat16, device=device) * 0.5
    addend = torch.randn((m, hidden), generator=gen, dtype=torch.bfloat16, device=device) * 0.5
    # Mailbox holds BF16 with -0 replaced by +0 (same contract as fused latent-MoE tail).
    addend = torch.where(addend == 0, torch.zeros_like(addend), addend)
    mailbox = addend.unsqueeze(0).clone().contiguous()
    block_bank = (
        torch.randn((num_snaps + 1, m, hidden), generator=gen, dtype=torch.bfloat16, device=device)
        * 0.5
    )
    valid_block = block_bank[:num_snaps]
    res_w = torch.randn((hidden,), generator=gen, dtype=torch.bfloat16, device=device) * 0.1
    rms_w = torch.randn((hidden,), generator=gen, dtype=torch.bfloat16, device=device) * 0.1 + 1.0
    out_w = torch.randn((hidden,), generator=gen, dtype=torch.bfloat16, device=device) * 0.1 + 1.0
    eps = 1e-6

    # Baseline (write_pre_norm=False, fresh updated_out).
    mailbox_base = mailbox.clone()
    upd_base, out_base = ar_mod.k31_attn_res_mailbox_add_rmsnorm(
        prefix, mailbox_base, valid_block, res_w, rms_w, out_w, eps, eps
    )

    # Fused capture into a strided [M, 6 * 7168] buffer + zero-copy updated_out into block_bank[num_snaps].
    cap_buf = torch.full((m, 6 * hidden), -7.0, dtype=torch.bfloat16, device=device)
    cap_slice = cap_buf[:, 3 * hidden : 4 * hidden]
    boundary_dst = block_bank[num_snaps]
    upd_fused, out_fused = ar_mod.k31_attn_res_mailbox_add_rmsnorm(
        prefix,
        mailbox,
        valid_block,
        res_w,
        rms_w,
        out_w,
        eps,
        eps,
        updated_out=boundary_dst,
        pre_norm_out=cap_slice,
    )
    torch.cuda.synchronize()

    assert upd_fused is boundary_dst
    assert torch.equal(upd_fused, upd_base)
    assert torch.equal(upd_fused, prefix + addend)
    assert torch.equal(out_fused, out_base)
    # Adjacent columns of the capture buffer must remain untouched.
    assert torch.all(cap_buf[:, : 3 * hidden] == -7.0)
    assert torch.all(cap_buf[:, 4 * hidden :] == -7.0)
    # Applying RMSNorm to the captured pre-norm mixture reproduces out_fused.
    renorm = flashinfer_rmsnorm(cap_slice.contiguous(), out_w, eps)
    torch.testing.assert_close(renorm.float(), out_fused.float(), atol=2e-2, rtol=1e-2)
    # Mailbox rows must be re-armed to -0 (0x8000).
    assert torch.all(mailbox.view(torch.uint16) == 0x8000)

    # Also verify ADD_NONE (k31_attn_res_rmsnorm) with pre_norm_out.
    cap_none = torch.empty((m, hidden), dtype=torch.bfloat16, device=device)
    out_none_base = ar_mod.k31_attn_res_rmsnorm(
        upd_base, valid_block, res_w, rms_w, out_w, eps, eps
    )
    out_none_fused = ar_mod.k31_attn_res_rmsnorm(
        upd_base, valid_block, res_w, rms_w, out_w, eps, eps, pre_norm_out=cap_none
    )
    torch.cuda.synchronize()
    assert torch.equal(out_none_fused, out_none_base)
    if ar_mod.fast_cluster_size(m, num_snaps + 1, mailbox=True) == ar_mod.fast_cluster_size(
        m, num_snaps + 1, mailbox=False
    ):
        assert torch.equal(cap_none, cap_slice)
    else:
        # Mailbox uses c=4 at M=9..16 while plain uses c=8 (1-ULP FP32 reduction order delta).
        torch.testing.assert_close(cap_none.float(), cap_slice.float(), atol=2e-2, rtol=1e-2)
        renorm_none = flashinfer_rmsnorm(cap_none.contiguous(), out_w, eps)
        torch.testing.assert_close(
            renorm_none.float(), out_none_fused.float(), atol=2e-2, rtol=1e-2
        )


# ---------------------------------------------------------------------------
# 6. GvrMainKernel degen B constant-score & tie-storm hardening GPU parity
# ---------------------------------------------------------------------------


def _gvr_fkey_topk_ref(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Exact GVR fkey Top-K reference (ties broken by smaller index, sorted ascending)."""
    n = scores.numel()
    if n <= k:
        out = torch.full((k,), -1, dtype=torch.int32, device=scores.device)
        if n > 0:
            out[:n] = torch.arange(n, dtype=torch.int32, device=scores.device)
        return out
    u = scores.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    neg = torch.where((u >> 31) != 0, 0xFFFFFFFF, 0)
    fk = u ^ (neg | 0x80000000)
    signed_fk = fk - (1 << 31)
    idx = torch.arange(n, dtype=torch.int64, device=scores.device)
    keys = (signed_fk << 32) | (0xFFFFFFFF - idx)
    win = torch.topk(keys, k, largest=True).values
    return ((win & 0xFFFFFFFF) ^ 0xFFFFFFFF).to(torch.int32).sort().values


def _make_gvr_degen_row(
    mode: str, n: int, gen: torch.Generator, device: torch.device
) -> torch.Tensor:
    if mode == "all_qnan":
        return torch.full((n,), 0x7FC00000, dtype=torch.int32, device=device).view(torch.float32)
    if mode == "all_neg_nan":
        return torch.full((n,), -1, dtype=torch.int32, device=device).view(torch.float32)
    if mode == "all_pos_zero":
        return torch.zeros((n,), dtype=torch.float32, device=device)
    if mode == "all_neg_zero":
        return torch.full((n,), -0.0, dtype=torch.float32, device=device)
    if mode == "mixed_pos_neg_zero":
        s = torch.zeros((n,), dtype=torch.float32, device=device)
        s[1::2] = -0.0
        return s
    if mode == "all_neginf":
        return torch.full((n,), float("-inf"), dtype=torch.float32, device=device)
    if mode == "all_posinf":
        return torch.full((n,), float("inf"), dtype=torch.float32, device=device)
    if mode == "all_const_pos":
        return torch.full((n,), 1.5, dtype=torch.float32, device=device)
    if mode == "all_const_neg":
        return torch.full((n,), -2.5, dtype=torch.float32, device=device)
    if mode == "pabove_partial_tie":
        # Triggers pabove=1 with pG < n: half +1.0 (placed after leading -5.0s) and half -5.0.
        s = torch.full((n,), -5.0, dtype=torch.float32, device=device)
        s[3000 : 3000 + n // 2] = 1.0
        return s
    if mode == "heavy_tie_spikes":
        s = torch.full((n,), -1.0, dtype=torch.float32, device=device)
        pos = torch.linspace(0, n - 1, steps=500, device=device).long()
        s[pos] = torch.linspace(1.0, 5.0, steps=500, device=device)
        return s
    if mode == "heavy_tie_posinf_spikes":
        s = torch.randn((n,), generator=gen, dtype=torch.float32, device=device)
        s[2500:] = float("inf")
        return s
    return torch.randn((n,), generator=gen, dtype=torch.float32, device=device)


@pytest.mark.parametrize(
    "mode",
    [
        "all_qnan",
        "all_neg_nan",
        "all_pos_zero",
        "all_neg_zero",
        "mixed_pos_neg_zero",
        "all_neginf",
        "all_posinf",
        "all_const_pos",
        "all_const_neg",
        "pabove_partial_tie",
        "heavy_tie_spikes",
        "heavy_tie_posinf_spikes",
        "randn",
    ],
)
@pytest.mark.parametrize("kv_len", [65_536, 320_000])
def test_gvr_degen_b_constant_and_tie_storm_gpu_parity(mode: str, kv_len: int) -> None:
    """GvrMainKernel degen B matches exact fkey Top-2048 across constant/NaN/tie-storm rows."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("requires SM10x CUDA GPU")
    pytest.importorskip("cutlass.cute")

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import (
        gvr_topk_decode_host as gvr_host,
    )

    device = torch.device("cuda")
    topk = 2048
    next_n = 8
    rows = next_n
    stride = ((kv_len + 255) // 256) * 256
    logits = torch.full((rows, stride), float("-inf"), dtype=torch.float32, device=device)
    gen = torch.Generator(device=device).manual_seed(7700 + kv_len)
    refs = []
    for r in range(rows):
        n_r = kv_len - next_n + 1 + r
        row_s = _make_gvr_degen_row(mode, n_r, gen, device)
        logits[r, :n_r] = row_s
        refs.append(_gvr_fkey_topk_ref(row_s, topk))
    ref = torch.stack(refs, dim=0)

    kv_lens = torch.tensor([kv_len], dtype=torch.int32, device=device)
    out = torch.full((rows, topk), -7, dtype=torch.int32, device=device)
    gvr_host.run_varlen(
        logits[:, :kv_len],
        kv_lens,
        out,
        max_seq_len=kv_len,
        next_n=next_n,
        compress_ratio=1,
    )
    torch.cuda.synchronize()
    got_sorted = torch.where(out < 0, 2**31 - 1, out).sort(dim=1).values
    assert torch.equal(got_sorted, ref), f"decode mismatch for mode={mode}, kv_len={kv_len}"

    # Verify determinism (exact same output, order included, on a second call).
    out2 = torch.full((rows, topk), -9, dtype=torch.int32, device=device)
    gvr_host.run_varlen(
        logits[:, :kv_len],
        kv_lens,
        out2,
        max_seq_len=kv_len,
        next_n=next_n,
        compress_ratio=1,
    )
    torch.cuda.synchronize()
    assert torch.equal(out, out2), f"non-deterministic decode for mode={mode}, kv_len={kv_len}"


@pytest.mark.parametrize(
    "mode",
    ["all_qnan", "all_neginf", "all_const_pos", "pabove_partial_tie", "heavy_tie_spikes"],
)
def test_gvr_degen_b_prefill_lead_gpu_parity(mode: str) -> None:
    """GvrMainKernel prefill degen B with non-zero lead_db (ks % 4 != 0) matches exact reference."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("requires SM10x CUDA GPU")
    pytest.importorskip("cutlass.cute")

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import (
        gvr_topk_decode_host as gvr_host,
    )

    device = torch.device("cuda")
    topk = 2048
    max_col = 40_960
    starts = [0, 1, 2, 3]
    ends = [36_000, 36_001, 36_002, 36_003]
    rows = len(starts)
    logits = torch.full((rows, max_col), 999.0, dtype=torch.float32, device=device)
    gen = torch.Generator(device=device).manual_seed(8800 + len(mode))
    refs = []
    for r, (ks, ke) in enumerate(zip(starts, ends)):
        row_s = _make_gvr_degen_row(mode, ke - ks, gen, device)
        logits[r, ks:ke] = row_s
        refs.append(_gvr_fkey_topk_ref(row_s, topk))
    ref = torch.stack(refs, dim=0)

    out = torch.full((rows, topk), -7, dtype=torch.int32, device=device)
    gvr_host.run_prefill(
        logits,
        torch.tensor(starts, dtype=torch.int32, device=device),
        torch.tensor(ends, dtype=torch.int32, device=device),
        out,
        max_row_len=max_col,
    )
    torch.cuda.synchronize()
    got_sorted = torch.where(out < 0, 2**31 - 1, out).sort(dim=1).values
    assert torch.equal(got_sorted, ref), f"prefill lead_db mismatch for mode={mode}"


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

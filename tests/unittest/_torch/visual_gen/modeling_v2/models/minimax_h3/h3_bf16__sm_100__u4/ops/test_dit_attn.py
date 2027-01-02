# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.kernels import (
    dit_attn_cute as u4_dit_attn_k,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.runtime_state import (
    U4RuntimeState,
    u4_runtime_state_context,
)
from tensorrt_llm._utils import get_sm_version


def _is_sm100() -> bool:
    return torch.cuda.is_available() and get_sm_version() == 100


def _sdpa_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return (
        F.scaled_dot_product_attention(
            q.transpose(1, 2).float(),
            k.transpose(1, 2).float(),
            v.transpose(1, 2).float(),
        )
        .transpose(1, 2)
        .to(torch.bfloat16)
    )


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
def test_u4_dit_attn_cute_online_sfu_normal_extreme_and_asym_cuda() -> None:
    torch.manual_seed(2)
    dev = torch.device("cuda")
    st_u4 = U4RuntimeState()
    with u4_runtime_state_context(st_u4):
        # 1. Normal selective softmax (H=14, S=2048).
        dq = torch.randn(1, 2048, 14, 128, device=dev, dtype=torch.bfloat16)
        dk = torch.randn(1, 2048, 14, 128, device=dev, dtype=torch.bfloat16)
        dv = torch.randn(1, 2048, 14, 128, device=dev, dtype=torch.bfloat16)
        assert u4_dit_attn_k.can_use_dit_attn_cute(dq, dk, dv)
        u4_dit_attn_k._compiled.clear()
        do = u4_dit_attn_k.run_dit_attn_cute(dq, dk, dv)
        assert len(u4_dit_attn_k._compiled) > 0
        dr = _sdpa_ref(dq, dk, dv)
        assert ((do.float() - dr.float()).norm() / dr.float().norm()).item() < 1.5e-2

        # 2. Extreme-norm logits (single-pass exact online SFU handles without NaN/Inf or retry).
        eq = dq * 20.0
        ek = dk * 20.0
        eo = u4_dit_attn_k.run_dit_attn_cute(eq, ek, dv)
        assert torch.isfinite(eo).all()
        er = _sdpa_ref(eq, ek, dv)
        assert ((eo.float() - er.float()).norm() / er.float().norm()).item() < 1.5e-2

        # 3. Asymmetric Split-KV tail (s_q != s_kv, H=2).
        aq = torch.randn(1, 256, 2, 128, device=dev, dtype=torch.bfloat16)
        ak = torch.randn(1, 2048, 2, 128, device=dev, dtype=torch.bfloat16)
        av = torch.randn(1, 2048, 2, 128, device=dev, dtype=torch.bfloat16)
        assert u4_dit_attn_k.can_use_dit_attn_cute(aq, ak, av)
        ao = u4_dit_attn_k.run_dit_attn_cute(aq, ak, av)
        ar = _sdpa_ref(aq, ak, av)
        assert ao.shape == ar.shape
        assert ((ao.float() - ar.float()).norm() / ar.float().norm()).item() < 1.5e-2
    st_u4.cleanup()


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("peer_rows", [(512, 512, 512, 512), (448, 576, 512, 480)])
def test_u4_dit_attn_cute_direct_p2p_scatter_cuda(peer_rows: tuple[int, int, int, int]) -> None:
    torch.manual_seed(7)
    dev = torch.device("cuda")
    st_u4 = U4RuntimeState()
    s_total = sum(peer_rows)
    h_chunk = 12
    full_heads = 56
    dst_head_offset = 16
    r1 = peer_rows[0]
    r2 = r1 + peer_rows[1]
    r3 = r2 + peer_rows[2]
    r4 = s_total
    with u4_runtime_state_context(st_u4):
        q = torch.randn(1, s_total, h_chunk, 128, device=dev, dtype=torch.bfloat16)
        k = torch.randn(1, s_total, h_chunk, 128, device=dev, dtype=torch.bfloat16)
        v = torch.randn(1, s_total, h_chunk, 128, device=dev, dtype=torch.bfloat16)
        # Allocate 4 peer destination buffers with trailing padding rows to verify zero-pad.
        max_rows = max(peer_rows) + 32
        peer_bufs = [
            torch.full((max_rows, full_heads, 128), -7.0, device=dev, dtype=torch.bfloat16)
            for _ in range(4)
        ]
        peer_ptrs = torch.tensor([b.data_ptr() for b in peer_bufs], dtype=torch.int64, device=dev)
        u4_dit_attn_k._compiled_p2p.clear()
        u4_dit_attn_k.run_dit_attn_cute_static_p2p_scatter(
            q,
            k,
            v,
            peer_ptrs,
            r1,
            r2,
            r3,
            r4,
            me_rank=1,
            dst_head_offset=dst_head_offset,
            full_heads=full_heads,
        )
        assert len(u4_dit_attn_k._compiled_p2p) > 0
        ref = _sdpa_ref(q, k, v)[0]
        bounds = [(0, r1), (r1, r2), (r2, r3), (r3, r4)]
        for peer_idx, (lo, hi) in enumerate(bounds):
            n_rows = hi - lo
            got = peer_bufs[peer_idx][:n_rows, dst_head_offset : dst_head_offset + h_chunk, :]
            exp = ref[lo:hi]
            assert ((got.float() - exp.float()).norm() / exp.float().norm()).item() < 1.5e-2
            # Untouched head slices keep sentinel value.
            assert torch.all(peer_bufs[peer_idx][:n_rows, :dst_head_offset, :] == -7.0)
    st_u4.cleanup()


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
def test_u4_dit_attn_hybrid_producer_cert_and_p2p_scatter_cuda() -> None:
    """Verify producer-norm certification and single-pass hybrid TMA + P2P scatter on mixed heads."""
    dev = torch.device("cuda", 0)
    torch.manual_seed(11)
    h0, h1 = 2, 12
    h_tot = h0 + h1
    s_q, s_kv = 1024, 1048
    mt = 4

    q = torch.randn(1, s_q, h_tot, 128, device=dev, dtype=torch.bfloat16) * 0.5
    k = torch.randn(1, s_kv, h_tot, 128, device=dev, dtype=torch.bfloat16) * 0.5
    v = torch.randn(1, s_kv, h_tot, 128, device=dev, dtype=torch.bfloat16) * 0.5
    # Force head 1 (chunk 0) and head 13 (chunk 1) outside fixed-anchor bound so both paths run.
    q[:, :, 1, :] *= 20.0
    k[:, :, 1, :] *= 20.0
    q[:, :, 13, :] *= 20.0
    k[:, :, 13, :] *= 20.0

    prod_partials = torch.zeros((h_tot, 2, 4, mt), device=dev, dtype=torch.float32)
    q_sq = q[0].float().pow(2).sum(dim=-1).amax(dim=0)
    k_sq = k[0].float().pow(2).sum(dim=-1).amax(dim=0)
    prod_partials[:, 0, 0, 0] = q_sq
    prod_partials[:, 1, 0, 0] = k_sq
    # Verify NaN in a producer partial forces uncertified online-SFU fallback.
    prod_partials[12, 0, 2, 1] = float("nan")

    st_u4 = U4RuntimeState()
    with u4_runtime_state_context(st_u4):
        cert0, shift0, cert1, shift1 = u4_dit_attn_k.certify_dit_attn_split_chunks_from_producer(
            prod_partials, s_kv, h0, h1, (mt, mt, mt, mt)
        )
        assert cert0.tolist() == [1, 0]
        assert cert1.tolist() == [1] * 10 + [0, 0]
        assert torch.isfinite(shift0).all() and torch.isfinite(shift1).all()

        out0 = u4_dit_attn_k.run_dit_attn_cute(
            q[:, :, :h0, :].contiguous(),
            k[:, :, :h0, :].contiguous(),
            v[:, :, :h0, :].contiguous(),
            certified=cert0,
            head_shifts=shift0,
        )
        ref0 = _sdpa_ref(q[:, :, :h0, :], k[:, :, :h0, :], v[:, :, :h0, :])
        assert ((out0.float() - ref0.float()).norm() / ref0.float().norm()).item() < 1.5e-2

        full_heads = 56
        dst_head_offset = 16
        peer_bufs = [
            torch.full((288, full_heads, 128), -5.0, device=dev, dtype=torch.bfloat16)
            for _ in range(4)
        ]
        peer_ptrs = torch.tensor([b.data_ptr() for b in peer_bufs], dtype=torch.int64, device=dev)
        u4_dit_attn_k.run_dit_attn_cute_static_p2p_scatter(
            q[:, :, h0:, :].contiguous(),
            k[:, :, h0:, :].contiguous(),
            v[:, :, h0:, :].contiguous(),
            peer_ptrs,
            256,
            512,
            768,
            1024,
            me_rank=0,
            dst_head_offset=dst_head_offset,
            full_heads=full_heads,
            certified=cert1,
            head_shifts=shift1,
        )
        ref1 = _sdpa_ref(q[:, :, h0:, :], k[:, :, h0:, :], v[:, :, h0:, :])[0]
        for peer_idx in range(4):
            lo, hi = peer_idx * 256, (peer_idx + 1) * 256
            got = peer_bufs[peer_idx][:256, dst_head_offset : dst_head_offset + h1, :]
            exp = ref1[lo:hi]
            assert ((got.float() - exp.float()).norm() / exp.float().norm()).item() < 1.5e-2
            assert torch.all(peer_bufs[peer_idx][:256, :dst_head_offset, :] == -5.0)
    st_u4.cleanup()


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
def test_u4_ulysses_overlap_producer_norm_meta_uneven_rows_cuda() -> None:
    """Exercise _run_ulysses_fmha_p2p_out_overlap_impl with producer_norm_meta, uneven rows, and padding."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.kernels import (
        ulysses_p2p_out_overlap as overlap_mod,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.kernels import (
        ulysses_p2p_scatter as scatter_mod,
    )

    PRODUCER_NORM_MAX_M_TILES = scatter_mod.PRODUCER_NORM_MAX_M_TILES
    PRODUCER_NORM_TAIL_BYTES = scatter_mod.PRODUCER_NORM_TAIL_BYTES

    dev = torch.device("cuda", 0)
    torch.manual_seed(17)
    h0, h1 = 2, 12
    h_local = h0 + h1
    full_heads = 56
    head_offset = 14
    rank_rows = (384, 256, 256, 128)
    r_offs = (0, 384, 640, 896, 1024)
    s_valid = 1024
    s_pad = 1048

    qkv = torch.randn(3, 1, s_pad, h_local, 128, device=dev, dtype=torch.bfloat16) * 0.5
    # Distinct head scales + outlier heads (head 1 in chunk 0, head 13 in chunk 1) + garbage tail padding.
    for h_idx in range(h_local):
        qkv[:, :, :s_valid, h_idx, :] *= 0.6 + 0.05 * h_idx
    qkv[:2, :, :s_valid, 1, :] *= 20.0
    qkv[:2, :, :s_valid, h0 + h1 - 1, :] *= 20.0
    qkv[:, :, s_valid:, :, :] = 100.0

    qkv0 = qkv[:, :, :, :h0, :].contiguous()
    qkv1 = qkv[:, :, :, h0:, :].contiguous()

    # Populate producer_norm_tensor from actual QKV squared norms per uneven rank tile at non-zero byte offset.
    norm_byte_offset = 1024
    qkv_slot_bytes = norm_byte_offset + PRODUCER_NORM_TAIL_BYTES
    local_buf = torch.zeros(2 * qkv_slot_bytes, device=dev, dtype=torch.uint8)
    prod_slot = 1
    base_byte = prod_slot * qkv_slot_bytes + norm_byte_offset
    n_bytes = h_local * 2 * 4 * PRODUCER_NORM_MAX_M_TILES * 4
    partials = (
        local_buf[base_byte : base_byte + n_bytes]
        .view(torch.float32)
        .view(h_local, 2, 4, PRODUCER_NORM_MAX_M_TILES)
    )
    for r_idx in range(4):
        lo, hi = r_offs[r_idx], r_offs[r_idx + 1]
        n_tiles = (hi - lo + 127) // 128
        for t_idx in range(n_tiles):
            t_lo = lo + t_idx * 128
            t_hi = min(hi, t_lo + 128)
            partials[:, 0, r_idx, t_idx] = (
                qkv[0, 0, t_lo:t_hi].float().pow(2).sum(dim=-1).amax(dim=0)
            )
            partials[:, 1, r_idx, t_idx] = (
                qkv[1, 0, t_lo:t_hi].float().pow(2).sum(dim=-1).amax(dim=0)
            )

    max_rows = max(rank_rows)
    peer_bufs = [
        torch.full((max_rows, full_heads, 128), -3.0, device=dev, dtype=torch.bfloat16)
        for _ in range(4)
    ]
    ptrs_host = [int(b.data_ptr()) for b in peer_bufs]
    ptrs_gpu = torch.tensor(ptrs_host, device=dev, dtype=torch.int64)

    class _FakeWS:
        rank = 0
        world_size = 4
        out_slot_bytes = max_rows * full_heads * 128 * 2 * 2
        out_peer_ptrs_host = [ptrs_host, ptrs_host]
        out_local_bf16 = peer_bufs[0].reshape(-1)
        handle = SimpleNamespace(barrier=lambda **_kw: None)

        def next_out_slot(self):
            return 0, ptrs_gpu, 0

        def producer_norm_tensor(
            self, slot: int, num_heads: int, *, norm_byte_offset: int | None = None
        ):
            off = norm_byte_offset if norm_byte_offset is not None else 0
            b0 = int(slot) * qkv_slot_bytes + int(off)
            nb = int(num_heads) * 2 * 4 * PRODUCER_NORM_MAX_M_TILES * 4
            return (
                local_buf[b0 : b0 + nb]
                .view(torch.float32)
                .view(int(num_heads), 2, 4, PRODUCER_NORM_MAX_M_TILES)
            )

    fake_ce = SimpleNamespace(available=False)
    st_u4 = U4RuntimeState()
    with (
        u4_runtime_state_context(st_u4),
        patch.object(overlap_mod, "_get_workspace", return_value=_FakeWS()),
        patch.object(overlap_mod, "_get_ce_scatter", return_value=fake_ce),
    ):
        overlap_mod._run_ulysses_fmha_p2p_out_overlap_impl(
            qkv0,
            qkv1,
            "ulysses_test",
            local_rows=rank_rows[0],
            world_size=4,
            valid_seq_len=s_valid,
            scale=1.0 / (128**0.5),
            mode="auto",
            head_offset=head_offset,
            full_heads=full_heads,
            max_rows=max_rows,
            r0=r_offs[0],
            r1=r_offs[1],
            r2=r_offs[2],
            r3=r_offs[3],
            r4=r_offs[4],
            producer_norm_meta=(prod_slot, norm_byte_offset, s_valid),
        )
    torch.cuda.synchronize(dev)

    ref0 = _sdpa_ref(qkv0[0, :, :s_valid], qkv0[1, :, :s_valid], qkv0[2, :, :s_valid])[0]
    ref1 = _sdpa_ref(qkv1[0, :, :s_valid], qkv1[1, :, :s_valid], qkv1[2, :, :s_valid])[0]
    for peer_idx in range(4):
        lo, hi = r_offs[peer_idx], r_offs[peer_idx + 1]
        n_rows = hi - lo
        got0 = peer_bufs[peer_idx][:n_rows, head_offset : head_offset + h0, :]
        got1 = peer_bufs[peer_idx][:n_rows, head_offset + h0 : head_offset + h_local, :]
        exp0 = ref0[lo:hi]
        exp1 = ref1[lo:hi]
        assert ((got0.float() - exp0.float()).norm() / exp0.float().norm()).item() < 1.5e-2
        assert ((got1.float() - exp1.float()).norm() / exp1.float().norm()).item() < 1.5e-2
        assert torch.all(peer_bufs[peer_idx][:n_rows, :head_offset, :] == -3.0)
    st_u4.cleanup()

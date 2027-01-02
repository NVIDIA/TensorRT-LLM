# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from tensorrt_llm._utils import get_sm_version


def _is_sm100_multi_gpu(world_size: int) -> bool:
    return (
        torch.cuda.is_available()
        and torch.cuda.device_count() >= world_size
        and get_sm_version() == 100
    )


def _check_u2_multi_gpu_ops(rank: int, init_method: str) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.components import (
        sequence_sharder as seq_sharder_mod,
    )

    H3SequenceSharder = seq_sharder_mod.H3SequenceSharder
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.components.tiled_vae import (
        _get_vae_ce_pool,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.kernels import (
        qkv_qk_rope_cute as qkv_kernel,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.ops import (
        dit_attn_online_sfu as online_sfu_ops,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.ops.dit_attn import (
        h3_dit_attn_cute,
    )

    h3_dit_attn_hybrid_poly_sfu = online_sfu_ops.h3_dit_attn_hybrid_poly_sfu
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.ops.qkv_qk_rope import (
        h3_qkv_qk_norm_rope_u2_ce,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.ops.ulysses_qkv import (
        register_ulysses_group,
        u2_out_fullk_two_source,
        ulysses_out_all_to_all,
        ulysses_qkv_all_to_all,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.runtime_state import (
        U2RuntimeState,
        u2_runtime_state_context,
    )

    HALF_HEADS, HEAD_DIM = qkv_kernel.HALF_HEADS, qkv_kernel.HEAD_DIM
    K_DIM, N_QKV, ROT = qkv_kernel.K_DIM, qkv_kernel.N_QKV, qkv_kernel.ROT
    NUM_HEADS = qkv_kernel.NUM_HEADS

    dist.init_process_group(
        "nccl", rank=rank, world_size=2, init_method=init_method, timeout=timedelta(seconds=120)
    )
    state = U2RuntimeState()
    try:
        with u2_runtime_state_context(state):
            group = dist.group.WORLD
            group_name = register_ulysses_group(group)

            for cell in ulysses_qkv_all_to_all.CELLS:
                spec = cell.spec
                per_rank = []
                for src in range(2):
                    gen = torch.Generator().manual_seed(10 + src)
                    data = torch.randn(3, 1, 8, spec["heads"], spec["dim"], generator=gen)
                    per_rank.append(data.to(device=device, dtype=spec["dtype"]).unbind(0))
                q, k, v = per_rank[rank]
                for hnd in (False, True):
                    actual = ulysses_qkv_all_to_all(q, k, v, group, hnd)
                    expected = ulysses_qkv_all_to_all.reference(per_rank, rank, hnd)
                    for got, want in zip(actual, expected, strict=True):
                        torch.testing.assert_close(got, want, rtol=0, atol=0)

            for cell in ulysses_out_all_to_all.CELLS:
                spec = cell.spec
                mode = spec["mode"]
                per_rank_out = []
                for src in range(2):
                    gen = torch.Generator().manual_seed(20 + src)
                    t = torch.randn(1, 128, spec["heads"], spec["dim"], generator=gen).to(
                        device=device, dtype=spec["dtype"]
                    )
                    per_rank_out.append(t)
                out_in = per_rank_out[rank]
                assert ulysses_out_all_to_all.can_use(out=out_in, size=2, mode=mode) == (
                    mode == "ce_direct"
                )
                ulysses_out_all_to_all.is_valid(out_in, group, group_name, size=2, mode=mode)
                actual_out = ulysses_out_all_to_all(out_in, group, group_name, size=2, mode=mode)
                expected_out = ulysses_out_all_to_all.reference(per_rank_out, rank)
                torch.testing.assert_close(actual_out, expected_out, rtol=0, atol=0)

            gen_w = torch.Generator().manual_seed(30)
            weight = (torch.randn(N_QKV, K_DIM, generator=gen_w) * 0.02).to(
                device=device, dtype=torch.bfloat16
            )
            norm_q = (torch.randn(HEAD_DIM, generator=gen_w) * 0.5 + 1.0).to(
                device=device, dtype=torch.bfloat16
            )
            norm_k = (torch.randn(HEAD_DIM, generator=gen_w) * 0.5 + 1.0).to(
                device=device, dtype=torch.bfloat16
            )
            for cell in h3_qkv_qk_norm_rope_u2_ce.CELLS:
                tokens = cell.spec["tokens"]
                per_rank_inputs = []
                for src in range(2):
                    gen_i = torch.Generator().manual_seed(40 + src)
                    x_r = (torch.randn(tokens, K_DIM, generator=gen_i) * 0.2).to(
                        device=device, dtype=torch.bfloat16
                    )
                    angles = torch.randn(tokens, ROT, generator=gen_i).to(
                        device=device, dtype=torch.float32
                    )
                    per_rank_inputs.append((x_r, angles.cos(), angles.sin()))
                x, cos, sin = per_rank_inputs[rank]
                h3_qkv_qk_norm_rope_u2_ce.is_valid(x, weight, norm_q, norm_k, cos, sin, group_name)
                expected_q, expected_k, expected_v = h3_qkv_qk_norm_rope_u2_ce.reference(
                    per_rank_inputs, weight, norm_q, norm_k, rank
                )
                q_ce, k_ce, v_ce = h3_qkv_qk_norm_rope_u2_ce(
                    x, weight, norm_q, norm_k, cos, sin, group_name
                )
                for got, want in ((q_ce, expected_q), (k_ce, expected_k), (v_ce, expected_v)):
                    torch.testing.assert_close(got, want, rtol=3e-2, atol=3e-2)

                q_n, k_n, v_n, qk_max = h3_qkv_qk_norm_rope_u2_ce.forward_with_norm(
                    x, weight, norm_q, norm_k, cos, sin, group_name
                )
                for got, want in ((q_n, expected_q), (k_n, expected_k), (v_n, expected_v)):
                    torch.testing.assert_close(got, want, rtol=3e-2, atol=3e-2)
                assert qk_max.shape[:2] == (2, 2) and qk_max.shape[2] >= HALF_HEADS
                assert torch.isfinite(qk_max[:, :, :HALF_HEADS]).all()

            # Cross-rank forward_with_norm -> dit_attn_cute and dit_attn_hybrid_poly_sfu + u2_out_fullk_two_source.
            gen_to = torch.Generator().manual_seed(55)
            to_out_w = (torch.randn(K_DIM, NUM_HEADS * HEAD_DIM, generator=gen_to) * 0.02).to(
                device=device, dtype=torch.bfloat16
            )
            for m0, m1, h0 in ((512, 512, 28), (520, 504, 29)):
                local_m = m0 if rank == 0 else m1
                local_h = h0 if rank == 0 else (NUM_HEADS - h0)
                total_s = m0 + m1
                valid_s = total_s - 13
                per_rank_inputs = []
                for src, m_r in enumerate((m0, m1)):
                    gen_i = torch.Generator().manual_seed(70 + src + h0)
                    x_r = (torch.randn(m_r, K_DIM, generator=gen_i) * 0.15).to(
                        device=device, dtype=torch.bfloat16
                    )
                    angles = torch.randn(m_r, ROT, generator=gen_i).to(
                        device=device, dtype=torch.float32
                    )
                    per_rank_inputs.append((x_r, angles.cos(), angles.sin()))
                x, cos, sin = per_rank_inputs[rank]
                q_n, k_n, v_n, qk_max = h3_qkv_qk_norm_rope_u2_ce.forward_with_norm(
                    x,
                    weight,
                    norm_q,
                    norm_k,
                    cos,
                    sin,
                    group_name,
                    valid_seq_len=valid_s,
                    m0=m0,
                    m1=m1,
                    h0=h0,
                    local_heads=local_h,
                )
                attn_cute = h3_dit_attn_cute(
                    q_n, k_n, v_n, valid_seq_len=valid_s, precomputed_qk_max=qk_max
                )
                attn_hyb = h3_dit_attn_hybrid_poly_sfu(
                    q_n, k_n, v_n, valid_seq_len=valid_s, precomputed_qk_max=qk_max
                )
                attn_ref = h3_dit_attn_cute.reference(q_n, k_n, v_n, valid_seq_len=valid_s)
                torch.testing.assert_close(attn_cute, attn_ref, rtol=2e-2, atol=2e-2)
                torch.testing.assert_close(attn_hyb, attn_ref, rtol=2e-2, atol=2e-2)

                # Local-first two-source full-K output projection + CE exchange against reference.
                proj_actual = u2_out_fullk_two_source(
                    attn_cute.contiguous(),
                    to_out_w,
                    group_name,
                    m0,
                    m1,
                    h0,
                    local_m,
                    row_slabs=1,
                    total_heads=NUM_HEADS,
                )
                gathered_out = ulysses_out_all_to_all(
                    attn_cute.contiguous(),
                    group,
                    group_name,
                    size=2,
                    mode="nccl",
                    m0=m0,
                    m1=m1,
                    h0=h0,
                    local_m=local_m,
                    total_heads=NUM_HEADS,
                )
                proj_ref = (
                    F.linear(
                        gathered_out.reshape(local_m, NUM_HEADS * HEAD_DIM).float(),
                        to_out_w.float(),
                    )
                    .to(torch.bfloat16)
                    .view(1, local_m, K_DIM)
                )
                torch.testing.assert_close(proj_actual, proj_ref, rtol=3e-2, atol=3e-2)

            # Sequence sharder uneven gather across 2 GPUs.
            from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping

            vgm = VisualGenMapping(world_size=2, rank=rank, tp_size=1, ulysses_size=2)
            sharder = H3SequenceSharder(vgm, num_attention_heads=56)
            full_seq = torch.arange(1 * 17 * 8, device=device, dtype=torch.bfloat16).view(1, 17, 8)
            token_counts = (10, 7)
            local_slice = full_seq[:, :10] if rank == 0 else full_seq[:, 10:]
            gathered_seq = sharder.gather(
                local_slice, dim=1, unpad_to=17, token_counts=token_counts
            )
            torch.testing.assert_close(gathered_seq, full_seq, rtol=0, atol=0)

            # 2-rank SymmMem CE VAE ring pool (3 clips wrapping the 2-slot ring).
            vae_pool = _get_vae_ce_pool(group, device)
            clip_shape = (1, 3, 4, 16, 16)
            clip_nbytes = int(torch.empty(clip_shape, dtype=torch.float16).nbytes)
            assert vae_pool.ensure_capacity(clip_nbytes)
            for clip_idx in range(3):
                slot = clip_idx & 1
                gen_c = torch.Generator().manual_seed(100 + clip_idx)
                ref_clip = torch.randn(clip_shape, generator=gen_c).to(
                    device=device, dtype=torch.float16
                )
                if rank == 1:
                    if vae_pool._r1_slot_needs_free_sig[slot]:
                        with torch.cuda.stream(vae_pool.ce_stream):
                            vae_pool.wait_signal(vae_pool.free_channel(slot))
                    vae_pool.ce_stream.wait_stream(torch.cuda.current_stream(device))
                    with torch.cuda.stream(vae_pool.ce_stream):
                        vae_pool.push_clip_async(slot, ref_clip.contiguous(), clip_nbytes)
                        vae_pool.put_signal(vae_pool.data_channel(slot))
                    vae_pool._r1_slot_needs_free_sig[slot] = True
                else:
                    vae_pool.wait_signal(vae_pool.data_channel(slot))
                    recv_clip = vae_pool.local_slot_view(slot, clip_shape, torch.float16).clone()
                    vae_pool.put_signal(vae_pool.free_channel(slot))
                    torch.testing.assert_close(recv_clip, ref_clip, rtol=0, atol=0)
            torch.cuda.synchronize(device)
            dist.barrier()
    finally:
        state.cleanup()
        dist.destroy_process_group()


@pytest.mark.no_xdist
def test_u2_multi_gpu_ops_match_reference(tmp_path, monkeypatch) -> None:
    if not _is_sm100_multi_gpu(2):
        pytest.skip("Requires 2 SM100 CUDA GPUs")
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    mp.spawn(_check_u2_multi_gpu_ops, args=((tmp_path / "u2_rendezvous").as_uri(),), nprocs=2)

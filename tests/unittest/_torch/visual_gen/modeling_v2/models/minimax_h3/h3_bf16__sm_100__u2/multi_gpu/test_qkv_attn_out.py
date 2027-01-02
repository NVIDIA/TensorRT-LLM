# SPDX-FileCopyrightText: Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from ..._multi_gpu_pool import run_sm100_ranks


def _check_u2_qkv_qk_norm_rope_ce(rank: int, world_size: int) -> None:
    assert world_size == 2
    device = torch.device("cuda", rank)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.kernels import (
        qkv_qk_rope_cute as qkv_kernel,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.ops.qkv_qk_rope import (
        h3_qkv_qk_norm_rope_u2_ce,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.ops.ulysses_qkv import (
        register_ulysses_group,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.runtime_state import (
        U2RuntimeState,
        u2_runtime_state_context,
    )

    HALF_HEADS, HEAD_DIM = qkv_kernel.HALF_HEADS, qkv_kernel.HEAD_DIM
    K_DIM, N_QKV, ROT = qkv_kernel.K_DIM, qkv_kernel.N_QKV, qkv_kernel.ROT

    state = U2RuntimeState()
    try:
        with u2_runtime_state_context(state):
            group = dist.group.WORLD
            group_name = register_ulysses_group(group)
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
            torch.cuda.synchronize(device)
            dist.barrier()
    finally:
        state.cleanup()


def _check_u2_cross_rank_dit_attn_and_fullk_out(rank: int, world_size: int) -> None:
    assert world_size == 2
    device = torch.device("cuda", rank)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.kernels import (
        qkv_qk_rope_cute as qkv_kernel,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.ops import (
        dit_attn_online_sfu as online_sfu_ops,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.ops.dit_attn import (
        h3_dit_attn_cute,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.ops.qkv_qk_rope import (
        h3_qkv_qk_norm_rope_u2_ce,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.ops.ulysses_qkv import (
        register_ulysses_group,
        u2_out_fullk_two_source,
        ulysses_out_all_to_all,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.runtime_state import (
        U2RuntimeState,
        u2_runtime_state_context,
    )

    h3_dit_attn_hybrid_poly_sfu = online_sfu_ops.h3_dit_attn_hybrid_poly_sfu
    HEAD_DIM, K_DIM = qkv_kernel.HEAD_DIM, qkv_kernel.K_DIM
    N_QKV, ROT, NUM_HEADS = qkv_kernel.N_QKV, qkv_kernel.ROT, qkv_kernel.NUM_HEADS

    state = U2RuntimeState()
    try:
        with u2_runtime_state_context(state):
            group = dist.group.WORLD
            group_name = register_ulysses_group(group)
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
            torch.cuda.synchronize(device)
            dist.barrier()
    finally:
        state.cleanup()


@pytest.mark.no_xdist
def test_u2_qkv_qk_norm_rope_ce() -> None:
    run_sm100_ranks(2, _check_u2_qkv_qk_norm_rope_ce)


@pytest.mark.no_xdist
def test_u2_cross_rank_dit_attn_and_fullk_out() -> None:
    run_sm100_ranks(2, _check_u2_cross_rank_dit_attn_and_fullk_out)

# SPDX-FileCopyrightText: Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math

import pytest
import torch
import torch.distributed as dist

from ..._multi_gpu_pool import collective_qkv_sdpa_reference, run_sm100_ranks


def _check_u4_qkv_qk_norm_rope_p2p(rank: int, world_size: int) -> None:
    assert world_size == 4
    device = torch.device("cuda", rank)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.kernels import (
        qkv_qk_rope_p2p_cute as qkv_kernel,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.ops.qkv_qk_rope import (
        h3_qkv_qk_norm_rope_p2p,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.ops.ulysses_qkv import (
        cleanup_ulysses_p2p_workspaces,
        register_ulysses_p2p_group,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.runtime_state import (
        U4RuntimeState,
        u4_runtime_state_context,
    )

    HEAD_DIM, K_DIM = qkv_kernel.HEAD_DIM, qkv_kernel.K_DIM
    N_QKV, ROT = qkv_kernel.N_QKV, qkv_kernel.ROT

    state = U4RuntimeState()
    group = dist.group.WORLD
    group_name = group.group_name
    try:
        with u4_runtime_state_context(state):
            register_ulysses_p2p_group(group_name, group)
            gen_w = torch.Generator().manual_seed(50)
            weight = (torch.randn(N_QKV, K_DIM, generator=gen_w) * 0.02).to(
                device=device, dtype=torch.bfloat16
            )
            norm_q = (torch.randn(HEAD_DIM, generator=gen_w) * 0.5 + 1.0).to(
                device=device, dtype=torch.bfloat16
            )
            norm_k = (torch.randn(HEAD_DIM, generator=gen_w) * 0.5 + 1.0).to(
                device=device, dtype=torch.bfloat16
            )
            for cell in h3_qkv_qk_norm_rope_p2p.CELLS:
                tokens = min(cell.spec["tokens"], 256)
                per_rank_inputs = []
                for src in range(world_size):
                    gen_i = torch.Generator().manual_seed(60 + src)
                    x_r = (torch.randn(tokens, K_DIM, generator=gen_i) * 0.2).to(
                        device=device, dtype=torch.bfloat16
                    )
                    angles = torch.randn(tokens, ROT, generator=gen_i).to(
                        device=device, dtype=torch.float32
                    )
                    per_rank_inputs.append((x_r, angles.cos(), angles.sin()))
                x, cos, sin = per_rank_inputs[rank]
                for heads_first in (True, False):
                    h3_qkv_qk_norm_rope_p2p.is_valid(
                        x,
                        weight,
                        norm_q,
                        norm_k,
                        cos,
                        sin,
                        group_name,
                        heads_first=heads_first,
                        world_size=world_size,
                    )
                    actual = h3_qkv_qk_norm_rope_p2p(
                        x,
                        weight,
                        norm_q,
                        norm_k,
                        cos,
                        sin,
                        group_name,
                        heads_first=heads_first,
                        world_size=world_size,
                    )
                    expected = h3_qkv_qk_norm_rope_p2p.reference(
                        per_rank_inputs,
                        weight,
                        norm_q,
                        norm_k,
                        rank,
                        heads_first=heads_first,
                    )
                    torch.testing.assert_close(actual, expected, rtol=3e-2, atol=3e-2)
            dist.barrier()
            cleanup_ulysses_p2p_workspaces(group_name)
    finally:
        state.cleanup()


def _check_u4_split_slot_to_fmha_cute(rank: int, world_size: int) -> None:
    assert world_size == 4
    device = torch.device("cuda", rank)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.components import (
        hetero_fmha as hetero_mod,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.kernels import (
        qkv_qk_rope_p2p_cute as qkv_kernel,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.ops.qkv_qk_rope import (
        h3_qkv_qk_norm_rope_p2p,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.ops.ulysses_qkv import (
        cleanup_ulysses_p2p_workspaces,
        clear_active_ulysses_token_shard,
        clear_active_ulysses_valid_seq_len,
        h3_ulysses_p2p_out_overlap,
        register_ulysses_p2p_group,
        set_active_ulysses_token_shard,
        set_active_ulysses_valid_seq_len,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.runtime_state import (
        U4RuntimeState,
        u4_runtime_state_context,
    )

    HEAD_DIM, K_DIM = qkv_kernel.HEAD_DIM, qkv_kernel.K_DIM
    N_QKV, ROT = qkv_kernel.N_QKV, qkv_kernel.ROT
    scale = 1.0 / math.sqrt(HEAD_DIM)

    state = U4RuntimeState()
    group = dist.group.WORLD
    group_name = group.group_name
    try:
        with u4_runtime_state_context(state):
            register_ulysses_p2p_group(group_name, group)
            gen_w = torch.Generator().manual_seed(50)
            weight = (torch.randn(N_QKV, K_DIM, generator=gen_w) * 0.02).to(
                device=device, dtype=torch.bfloat16
            )
            norm_q = (torch.randn(HEAD_DIM, generator=gen_w) * 0.5 + 1.0).to(
                device=device, dtype=torch.bfloat16
            )
            norm_k = (torch.randn(HEAD_DIM, generator=gen_w) * 0.5 + 1.0).to(
                device=device, dtype=torch.bfloat16
            )
            for rank_rows, head_counts in (
                ((256, 256, 256, 256), (14, 14, 14, 14)),
                ((256, 288, 256, 320), (16, 14, 14, 12)),
            ):
                s_total = sum(rank_rows)
                valid_s = s_total - 17
                o1, o2, o3, local_h, head_off = hetero_mod.head_cutoffs_for_layer(head_counts, rank)
                if len(set(rank_rows)) > 1:
                    set_active_ulysses_token_shard(
                        group_name,
                        rank=rank,
                        world_size=world_size,
                        rank_rows=rank_rows,
                        device=device,
                    )
                else:
                    clear_active_ulysses_token_shard(group_name)
                set_active_ulysses_valid_seq_len(group_name, valid_s)
                per_rank_inputs = []
                for src, m_r in enumerate(rank_rows):
                    gen_i = torch.Generator().manual_seed(80 + src + sum(head_counts[:2]))
                    x_r = (torch.randn(m_r, K_DIM, generator=gen_i) * 0.15).to(
                        device=device, dtype=torch.bfloat16
                    )
                    angles = torch.randn(m_r, ROT, generator=gen_i).to(
                        device=device, dtype=torch.float32
                    )
                    per_rank_inputs.append((x_r, angles.cos(), angles.sin()))
                x, cos, sin = per_rank_inputs[rank]
                qkv_token = h3_qkv_qk_norm_rope_p2p.forward_split_slot(
                    x,
                    weight,
                    norm_q,
                    norm_k,
                    cos,
                    sin,
                    group_name,
                    world_size=world_size,
                    tail_heads=2,
                    local_heads=local_h,
                    o1=o1,
                    o2=o2,
                    o3=o3,
                )
                out_slot = h3_ulysses_p2p_out_overlap.forward_fmha_cute_from_slot(
                    qkv_token,
                    x.unsqueeze(0),
                    group_name,
                    world_size,
                    scale,
                    "ce4_tailv8",
                    head_offset=head_off,
                    full_heads=56,
                    valid_seq_len=valid_s,
                )
                out_ref = collective_qkv_sdpa_reference(
                    per_rank_inputs,
                    weight,
                    norm_q,
                    norm_k,
                    rank=rank,
                    valid_seq_len=valid_s,
                    scale=scale,
                    rank_rows=rank_rows,
                )
                torch.testing.assert_close(out_slot, out_ref, rtol=3e-2, atol=3e-2)
            clear_active_ulysses_token_shard(group_name)
            clear_active_ulysses_valid_seq_len(group_name)
            dist.barrier()
            cleanup_ulysses_p2p_workspaces(group_name)
    finally:
        clear_active_ulysses_token_shard(group_name)
        clear_active_ulysses_valid_seq_len(group_name)
        state.cleanup()


@pytest.mark.no_xdist
def test_u4_qkv_qk_norm_rope_p2p() -> None:
    run_sm100_ranks(4, _check_u4_qkv_qk_norm_rope_p2p)


@pytest.mark.no_xdist
def test_u4_split_slot_to_fmha_cute() -> None:
    run_sm100_ranks(4, _check_u4_split_slot_to_fmha_cute)

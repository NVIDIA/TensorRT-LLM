# SPDX-FileCopyrightText: Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from ..._multi_gpu_pool import collective_qkv_sdpa_reference, run_sm100_ranks


def _check_u8_qkv_qk_norm_rope_p2p(rank: int, world_size: int) -> None:
    assert world_size == 8
    device = torch.device("cuda", rank)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.kernels import (
        qkv_qk_rope_p2p_cute as qkv_kernel,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.ops.qkv_qk_rope import (
        h3_qkv_qk_norm_rope_p2p,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.ops.ulysses_qkv import (
        cleanup_ulysses_p2p_workspaces,
        register_ulysses_p2p_group,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.runtime_state import (
        U8RuntimeState,
        u8_runtime_state_context,
    )

    HEAD_DIM, K_DIM = qkv_kernel.HEAD_DIM, qkv_kernel.K_DIM
    N_QKV, ROT = qkv_kernel.N_QKV, qkv_kernel.ROT

    state = U8RuntimeState()
    group = dist.group.WORLD
    group_name = group.group_name
    try:
        with u8_runtime_state_context(state):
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


def _check_u8_dit_attn_ce_out_p2p(rank: int, world_size: int) -> None:
    assert world_size == 8
    device = torch.device("cuda", rank)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.kernels import (
        dit_attn_ce_scatter as ce_scatter_kernel,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.kernels import (
        qkv_qk_rope_p2p_cute as qkv_kernel,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.ops.dit_attn_cute import (
        SCALE,
        can_dispatch,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.ops.ulysses_qkv import (
        cleanup_ulysses_p2p_workspaces,
        h3_ulysses_p2p_out,
        register_ulysses_p2p_group,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.runtime_state import (
        U8RuntimeState,
        u8_runtime_state_context,
    )

    HEAD_DIM = qkv_kernel.HEAD_DIM
    local_rows = 288
    total_seq = local_rows * world_size
    valid_seq = total_seq - 17

    state = U8RuntimeState()
    group = dist.group.WORLD
    group_name = group.group_name
    try:
        with u8_runtime_state_context(state):
            register_ulysses_p2p_group(group_name, group)
            per_rank_qkv_nhd = []
            for src in range(world_size):
                gen_a = torch.Generator().manual_seed(70 + src)
                qkv_r = (torch.randn(3, 1, total_seq, 7, HEAD_DIM, generator=gen_a) * 0.2).to(
                    device=device, dtype=torch.bfloat16
                )
                per_rank_qkv_nhd.append(qkv_r.unbind(0))
            q_r, k_r, v_r = per_rank_qkv_nhd[rank]
            assert can_dispatch(
                q_r[:, :valid_seq], k_r[:, :valid_seq], v_r[:, :valid_seq], scale=SCALE
            )
            out_ce_p2p = ce_scatter_kernel.h3_dit_attn_ce_out_p2p(
                q_r, k_r, v_r, group_name, local_rows, world_size, SCALE, valid_seq_len=valid_seq
            )
            per_rank_sdpa = []
            for q_s, k_s, v_s in per_rank_qkv_nhd:
                o_s = (
                    F.scaled_dot_product_attention(
                        q_s[:, :valid_seq].transpose(1, 2).float(),
                        k_s[:, :valid_seq].transpose(1, 2).float(),
                        v_s[:, :valid_seq].transpose(1, 2).float(),
                        scale=SCALE,
                    )
                    .transpose(1, 2)
                    .to(torch.bfloat16)
                )
                per_rank_sdpa.append(o_s)
            ref_ce_p2p = h3_ulysses_p2p_out.reference(
                per_rank_sdpa, rank, heads_first=False, local_rows=local_rows
            )
            torch.testing.assert_close(out_ce_p2p, ref_ce_p2p, rtol=2e-2, atol=2e-2)
            dist.barrier()
            cleanup_ulysses_p2p_workspaces(group_name)
    finally:
        state.cleanup()


def _check_u8_fused_qkv_attn_out_and_delegation(rank: int, world_size: int) -> None:
    assert world_size == 8
    device = torch.device("cuda", rank)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.kernels import (
        dit_attn_ce_scatter as ce_scatter_kernel,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.kernels import (
        fmha_delegation as fmha_deleg,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.kernels import (
        qkv_qk_rope_p2p_cute as qkv_kernel,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.ops.dit_attn_cute import (
        SCALE,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.ops.qkv_qk_rope import (
        h3_ulysses_qkv_fmha_out_p2p,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.ops.ulysses_qkv import (
        cleanup_ulysses_p2p_workspaces,
        register_ulysses_p2p_group,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.runtime_state import (
        U8RuntimeState,
        u8_runtime_state_context,
    )

    HEAD_DIM, K_DIM = qkv_kernel.HEAD_DIM, qkv_kernel.K_DIM
    N_QKV, ROT = qkv_kernel.N_QKV, qkv_kernel.ROT

    state = U8RuntimeState()
    group = dist.group.WORLD
    group_name = group.group_name
    try:
        with u8_runtime_state_context(state):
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
            num_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
            fake_times = (1.35, 1.30, 1.00, 0.95, 0.95, 0.95, 0.95, 0.95)
            for shard_rows in (
                (288,) * world_size,
                (288, 320, 288, 256, 288, 320, 288, 256),
            ):
                s_tot = sum(shard_rows)
                v_seq = s_tot - 17
                spec_str = ",".join(str(r) for r in shard_rows) if len(set(shard_rows)) > 1 else ""
                per_rank_inputs = []
                for src, m_r in enumerate(shard_rows):
                    gen_i = torch.Generator().manual_seed(90 + src + (1 if spec_str else 0))
                    x_r = (torch.randn(m_r, K_DIM, generator=gen_i) * 0.15).to(
                        device=device, dtype=torch.bfloat16
                    )
                    angles = torch.randn(m_r, ROT, generator=gen_i).to(
                        device=device, dtype=torch.float32
                    )
                    per_rank_inputs.append((x_r, angles.cos(), angles.sin()))
                x, cos, sin = per_rank_inputs[rank]
                ref_out = collective_qkv_sdpa_reference(
                    per_rank_inputs,
                    weight,
                    norm_q,
                    norm_k,
                    rank=rank,
                    valid_seq_len=v_seq,
                    scale=SCALE,
                    rank_rows=shard_rows,
                )

                state.fmha_active_plans.pop(group_name, None)
                dit_out = ce_scatter_kernel.h3_ulysses_qkv_dit_attn_out_p2p(
                    x,
                    weight,
                    norm_q,
                    norm_k,
                    cos,
                    sin,
                    group_name,
                    SCALE,
                    s_total=s_tot,
                    valid_seq_len=v_seq,
                    shard_rows_spec=spec_str,
                )
                torch.testing.assert_close(dit_out, ref_out, rtol=3e-2, atol=3e-2)

                fmha_uniform_out = h3_ulysses_qkv_fmha_out_p2p(
                    x,
                    weight,
                    norm_q,
                    norm_k,
                    cos,
                    sin,
                    group_name,
                    SCALE,
                    s_total=s_tot,
                    valid_seq_len=v_seq,
                    shard_rows_spec=spec_str,
                )
                torch.testing.assert_close(fmha_uniform_out, ref_out, rtol=3e-2, atol=3e-2)

                cta_2cta = fmha_deleg.compute_optimal_cta_allocation(
                    fake_times,
                    valid_seq_len=v_seq,
                    num_heads=56,
                    num_sms=num_sms,
                    tile_m=256,
                    alloc_mode="powercap",
                    max_donors=2,
                    min_gain_frac=0.0,
                )
                assert cta_2cta is not None
                plan_2cta = fmha_deleg.build_fmha_delegation_plan(
                    rank=rank,
                    world_size=world_size,
                    device=device,
                    valid_seq_len=v_seq,
                    fmha_times_ms=fake_times,
                    cta_allocation=cta_2cta,
                    num_heads=56,
                    head_dim=HEAD_DIM,
                    num_sms=num_sms,
                    tile_m=256,
                    exec_mode="ragged",
                    ce_heads=0,
                    q_pad_align=256,
                    build_2cta_tables=True,
                )
                assert len(plan_2cta.delegated_heads) > 0
                state.fmha_active_plans[group_name] = plan_2cta
                dit_deleg_out = ce_scatter_kernel.h3_ulysses_qkv_dit_attn_out_p2p(
                    x,
                    weight,
                    norm_q,
                    norm_k,
                    cos,
                    sin,
                    group_name,
                    SCALE,
                    s_total=s_tot,
                    valid_seq_len=v_seq,
                    shard_rows_spec=spec_str,
                )
                torch.testing.assert_close(dit_deleg_out, ref_out, rtol=3e-2, atol=3e-2)

                cta_fi = fmha_deleg.compute_optimal_cta_allocation(
                    fake_times,
                    valid_seq_len=v_seq,
                    num_heads=56,
                    num_sms=num_sms,
                    alloc_mode="powercap",
                    max_donors=2,
                    ce_heads=3,
                    min_gain_frac=0.0,
                )
                assert cta_fi is not None
                plan_fi = fmha_deleg.build_fmha_delegation_plan(
                    rank=rank,
                    world_size=world_size,
                    device=device,
                    valid_seq_len=v_seq,
                    fmha_times_ms=fake_times,
                    cta_allocation=cta_fi,
                    num_heads=56,
                    head_dim=HEAD_DIM,
                    num_sms=num_sms,
                    exec_mode="ragged",
                    ce_heads=3,
                )
                assert len(plan_fi.delegated_heads) > 0
                state.fmha_active_plans[group_name] = plan_fi
                fmha_deleg_out = h3_ulysses_qkv_fmha_out_p2p(
                    x,
                    weight,
                    norm_q,
                    norm_k,
                    cos,
                    sin,
                    group_name,
                    SCALE,
                    s_total=s_tot,
                    valid_seq_len=v_seq,
                    shard_rows_spec=spec_str,
                )
                torch.testing.assert_close(fmha_deleg_out, ref_out, rtol=3e-2, atol=3e-2)
                state.fmha_active_plans.pop(group_name, None)

            dist.barrier()
            cleanup_ulysses_p2p_workspaces(group_name)
    finally:
        state.fmha_active_plans.pop(group_name, None)
        state.cleanup()


@pytest.mark.no_xdist
def test_u8_qkv_qk_norm_rope_p2p() -> None:
    run_sm100_ranks(8, _check_u8_qkv_qk_norm_rope_p2p)


@pytest.mark.no_xdist
def test_u8_dit_attn_ce_out_p2p() -> None:
    run_sm100_ranks(8, _check_u8_dit_attn_ce_out_p2p)


@pytest.mark.no_xdist
def test_u8_fused_qkv_attn_out_and_delegation() -> None:
    run_sm100_ranks(8, _check_u8_fused_qkv_attn_out_and_delegation)

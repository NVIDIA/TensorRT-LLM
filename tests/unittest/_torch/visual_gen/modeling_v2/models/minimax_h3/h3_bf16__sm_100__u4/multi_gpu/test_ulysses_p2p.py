# SPDX-FileCopyrightText: Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math

import pytest
import torch
import torch.distributed as dist

from ..._multi_gpu_pool import run_sm100_ranks


def _check_u4_ulysses_qkv_all_to_all(rank: int, world_size: int) -> None:
    assert world_size == 4
    device = torch.device("cuda", rank)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.ops.ulysses_qkv import (
        ulysses_qkv_all_to_all,
    )

    group = dist.group.WORLD
    for cell in ulysses_qkv_all_to_all.CELLS:
        spec = cell.spec
        heads = ((spec["heads"] + world_size - 1) // world_size) * world_size
        per_rank = []
        for src in range(world_size):
            gen = torch.Generator().manual_seed(10 + src)
            data = torch.randn(3, 1, 6, heads, spec["dim"], generator=gen)
            per_rank.append(data.to(device=device, dtype=spec["dtype"]).unbind(0))
        q, k, v = per_rank[rank]
        for hnd in (False, True):
            actual = ulysses_qkv_all_to_all(q, k, v, group, hnd)
            expected = ulysses_qkv_all_to_all.reference(per_rank, rank, hnd)
            for got, want in zip(actual, expected, strict=True):
                torch.testing.assert_close(got, want, rtol=0, atol=0)
    dist.barrier()


def _check_u4_ulysses_p2p_qkv_and_out(rank: int, world_size: int) -> None:
    assert world_size == 4
    device = torch.device("cuda", rank)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.ops.ulysses_qkv import (
        cleanup_ulysses_p2p_workspaces,
        h3_ulysses_p2p_out,
        h3_ulysses_p2p_qkv,
        register_ulysses_p2p_group,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.runtime_state import (
        U4RuntimeState,
        u4_runtime_state_context,
    )

    state = U4RuntimeState()
    group = dist.group.WORLD
    group_name = group.group_name
    try:
        with u4_runtime_state_context(state):
            register_ulysses_p2p_group(group_name, group)
            for cell in h3_ulysses_p2p_qkv.CELLS:
                spec = cell.spec
                heads_first = spec["heads_first"]
                per_rank = []
                for src in range(world_size):
                    gen = torch.Generator().manual_seed(20 + src)
                    data = torch.randn(3, 1, 16, spec["heads"], spec["dim"], generator=gen)
                    per_rank.append(data.to(device=device, dtype=torch.bfloat16).unbind(0))
                q, k, v = per_rank[rank]
                assert h3_ulysses_p2p_qkv.can_use(
                    q, k, v, group_name=group_name, world_size=world_size
                )
                h3_ulysses_p2p_qkv.is_valid(q, k, v, group_name, heads_first, world_size)
                actual = h3_ulysses_p2p_qkv(q, k, v, group_name, heads_first, world_size)
                expected = h3_ulysses_p2p_qkv.reference(per_rank, rank, heads_first)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

            for cell in h3_ulysses_p2p_out.CELLS:
                spec = cell.spec
                heads_first = spec["heads_first"]
                local_rows = 16
                seq = local_rows * world_size
                s_in = seq - 5 if spec["trimmed"] else seq
                per_rank_out = []
                for src in range(world_size):
                    gen = torch.Generator().manual_seed(30 + src)
                    shape = (
                        (1, spec["local_heads"], s_in, spec["dim"])
                        if heads_first
                        else (1, s_in, spec["local_heads"], spec["dim"])
                    )
                    per_rank_out.append(
                        torch.randn(*shape, generator=gen).to(device=device, dtype=torch.bfloat16)
                    )
                out_in = per_rank_out[rank]
                assert h3_ulysses_p2p_out.can_use(
                    out_in, group_name=group_name, world_size=world_size
                )
                h3_ulysses_p2p_out.is_valid(out_in, group_name, heads_first, local_rows, world_size)
                actual = h3_ulysses_p2p_out(out_in, group_name, heads_first, local_rows, world_size)
                expected = h3_ulysses_p2p_out.reference(per_rank_out, rank, heads_first, local_rows)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

            dist.barrier()
            cleanup_ulysses_p2p_workspaces(group_name)
    finally:
        state.cleanup()


def _check_u4_ulysses_p2p_out_overlap(rank: int, world_size: int) -> None:
    assert world_size == 4
    device = torch.device("cuda", rank)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.kernels import (
        ulysses_p2p_out_overlap as overlap_kernel,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.ops.ulysses_qkv import (
        cleanup_ulysses_p2p_workspaces,
        h3_ulysses_p2p_out_overlap,
        register_ulysses_p2p_group,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.runtime_state import (
        U4RuntimeState,
        u4_runtime_state_context,
    )

    state = U4RuntimeState()
    group = dist.group.WORLD
    group_name = group.group_name
    local_rows = overlap_kernel.OVERLAP_MIN_LOCAL_ROWS
    seq = local_rows * world_size
    valid_seq = seq - 17
    try:
        with u4_runtime_state_context(state):
            register_ulysses_p2p_group(group_name, group)
            for cell in h3_ulysses_p2p_out_overlap.CELLS:
                spec = cell.spec
                lh = spec["local_heads"]
                tail = spec["tail_heads"]
                dim = spec["dim"]
                scale = 1.0 / math.sqrt(dim)
                per_rank_chunks = []
                for src in range(world_size):
                    gen = torch.Generator().manual_seed(40 + src)
                    c0 = (torch.randn(3, 1, seq, lh - tail, dim, generator=gen) * 0.2).to(
                        device=device, dtype=torch.bfloat16
                    )
                    c1 = (torch.randn(3, 1, seq, tail, dim, generator=gen) * 0.2).to(
                        device=device, dtype=torch.bfloat16
                    )
                    per_rank_chunks.append((c0, c1))
                qkv0, qkv1 = per_rank_chunks[rank]
                assert h3_ulysses_p2p_out_overlap.can_use(
                    qkv0, qkv1, group_name=group_name, world_size=world_size, local_rows=local_rows
                )
                h3_ulysses_p2p_out_overlap.is_valid(
                    qkv0, qkv1, group_name, local_rows, world_size, valid_seq, scale, spec["mode"]
                )
                actual = h3_ulysses_p2p_out_overlap(
                    qkv0, qkv1, group_name, local_rows, world_size, valid_seq, scale, spec["mode"]
                )
                expected = h3_ulysses_p2p_out_overlap.reference(
                    per_rank_chunks, rank, local_rows, valid_seq, scale
                )
                torch.testing.assert_close(actual, expected, rtol=3e-2, atol=3e-2)
            dist.barrier()
            cleanup_ulysses_p2p_workspaces(group_name)
    finally:
        state.cleanup()


@pytest.mark.no_xdist
def test_u4_ulysses_qkv_all_to_all() -> None:
    run_sm100_ranks(4, _check_u4_ulysses_qkv_all_to_all)


@pytest.mark.no_xdist
def test_u4_ulysses_p2p_qkv_and_out() -> None:
    run_sm100_ranks(4, _check_u4_ulysses_p2p_qkv_and_out)


@pytest.mark.no_xdist
def test_u4_ulysses_p2p_out_overlap() -> None:
    run_sm100_ranks(4, _check_u4_ulysses_p2p_out_overlap)

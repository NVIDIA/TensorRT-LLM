# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tensorrt_llm._utils import get_sm_version


def _is_sm100_multi_gpu(world_size: int) -> bool:
    return (
        torch.cuda.is_available()
        and torch.cuda.device_count() >= world_size
        and get_sm_version() == 100
    )


def _check_u4_multi_gpu_ops(rank: int, init_method: str) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.kernels import (
        qkv_qk_rope_p2p_cute as qkv_kernel,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.kernels import (
        ulysses_p2p_out_overlap as overlap_kernel,
    )

    HEAD_DIM, K_DIM = qkv_kernel.HEAD_DIM, qkv_kernel.K_DIM
    N_QKV, ROT = qkv_kernel.N_QKV, qkv_kernel.ROT
    OVERLAP_MIN_LOCAL_ROWS = overlap_kernel.OVERLAP_MIN_LOCAL_ROWS
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.ops.qkv_qk_rope import (
        h3_qkv_qk_norm_rope_p2p,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.ops.ulysses_qkv import (
        cleanup_ulysses_p2p_workspaces,
        h3_ulysses_p2p_out,
        h3_ulysses_p2p_out_overlap,
        h3_ulysses_p2p_qkv,
        register_ulysses_p2p_group,
        ulysses_qkv_all_to_all,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.runtime_state import (
        U4RuntimeState,
        u4_runtime_state_context,
    )

    world_size = 4
    dist.init_process_group(
        "nccl",
        rank=rank,
        world_size=world_size,
        init_method=init_method,
        timeout=timedelta(seconds=120),
    )
    state = U4RuntimeState()
    group_name = dist.group.WORLD.group_name
    try:
        with u4_runtime_state_context(state):
            group = dist.group.WORLD
            register_ulysses_p2p_group(group_name, group)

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

            local_rows = OVERLAP_MIN_LOCAL_ROWS
            seq = local_rows * world_size
            valid_seq = seq - 17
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
        dist.destroy_process_group()


@pytest.mark.no_xdist
def test_u4_multi_gpu_ops_match_reference(tmp_path, monkeypatch) -> None:
    if not _is_sm100_multi_gpu(4):
        pytest.skip("Requires 4 SM100 CUDA GPUs")
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    mp.spawn(_check_u4_multi_gpu_ops, args=((tmp_path / "u4_rendezvous").as_uri(),), nprocs=4)

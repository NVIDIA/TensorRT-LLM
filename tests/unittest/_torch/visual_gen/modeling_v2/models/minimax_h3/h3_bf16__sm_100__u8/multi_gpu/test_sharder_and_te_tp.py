# SPDX-FileCopyrightText: Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from ..._multi_gpu_pool import run_sm100_ranks


def _check_u8_sequence_sharder_uneven_gather(rank: int, world_size: int) -> None:
    assert world_size == 8
    device = torch.device("cuda", rank)
    from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.components import (
        sequence_sharder as seq_sharder_mod,
    )

    vgm = VisualGenMapping(world_size=8, rank=rank, tp_size=1, ulysses_size=8)
    sharder = seq_sharder_mod.H3SequenceSharder(vgm, num_attention_heads=56)
    counts = (5, 4, 5, 3, 5, 4, 5, 3)
    tot_c = sum(counts)
    full_seq = torch.arange(tot_c * 8, device=device, dtype=torch.bfloat16).view(1, tot_c, 8)
    r0 = sum(counts[:rank])
    gathered_seq = sharder.gather(
        full_seq[:, r0 : r0 + counts[rank]], dim=1, unpad_to=tot_c, shard_rows=counts
    )
    torch.testing.assert_close(gathered_seq, full_seq, rtol=0, atol=0)
    dist.barrier()


def _check_u8_text_encoder_tp4_projection_reduce(rank: int, world_size: int) -> None:
    assert world_size == 8
    device = torch.device("cuda", rank)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.text_encoder_tp import (
        _projection_reduce,
    )

    tp4_groups = [dist.new_group(ranks=[0, 1, 2, 3]), dist.new_group(ranks=[4, 5, 6, 7])]
    tp_group = tp4_groups[rank // 4]
    tp_rank = rank % 4
    gen_tp = torch.Generator().manual_seed(200)
    x_full = (torch.randn(16, 256, generator=gen_tp) * 0.25).to(device=device, dtype=torch.bfloat16)
    w_full = (torch.randn(128, 256, generator=gen_tp) * 0.1).to(device=device, dtype=torch.bfloat16)
    x_shard = x_full.chunk(4, dim=1)[tp_rank].contiguous()
    w_shard = w_full.chunk(4, dim=1)[tp_rank].contiguous()
    reduce_stub = SimpleNamespace(process_group=tp_group)
    tp_out = _projection_reduce(x_shard, w_shard, None, reduce_stub, fp32_partials=True)
    tp_ref = F.linear(x_full.float(), w_full.float()).to(torch.bfloat16)
    torch.testing.assert_close(tp_out, tp_ref, rtol=1e-2, atol=1e-2)
    dist.barrier()


@pytest.mark.no_xdist
def test_u8_sequence_sharder_uneven_gather() -> None:
    run_sm100_ranks(8, _check_u8_sequence_sharder_uneven_gather)


@pytest.mark.no_xdist
def test_u8_text_encoder_tp4_projection_reduce() -> None:
    run_sm100_ranks(8, _check_u8_text_encoder_tp4_projection_reduce)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check both FP8 projection boundaries against the unfused NCCL references."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tensorrt_llm._torch.modules.linear import Linear
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.comm.token_sharded_projection import (
    token_sharded_fp8_gather_gemm as gather,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.comm.token_sharded_projection import (
    token_sharded_fp8_gemm_reduce_scatter as scatter,
)
from tensorrt_llm._torch.visual_gen.parallel.token_sharded_tp import TokenShardedTP
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo


def _run_projections(rank, rendezvous, spec):
    world_size, rows, k = spec["ranks"], spec["rows"], spec["k"]
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=180),
    )
    tp = TokenShardedTP(
        dist.group.WORLD,
        row_align=64,
        gather_mode="copy_engine",
        reduce_scatter_mode="copy_engine",
        control_group=dist.new_group(backend="gloo"),
    )
    try:
        torch.manual_seed(71 + rank)
        linear = Linear(
            k,
            k,
            bias=False,
            dtype=torch.bfloat16,
            quant_config=QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES),
        ).cuda()
        linear.load_weights(
            [
                {
                    "weight": (torch.randn(k, k) * 0.05).to(torch.float8_e4m3fn),
                    "weight_scale": torch.ones(k // 128, k // 128),
                }
            ]
        )
        linear.post_load_weights()
        tp.note_fp8_gather_operands(k)
        tp.note_fp8_row_operands(k, k)
        plan = tp.begin(1, rows)
        operands = (linear.weight, linear.weight_scale, None)

        local = torch.randn(plan.local_rows, k, dtype=torch.bfloat16, device="cuda")
        full = torch.randn(rows, k, dtype=torch.bfloat16, device="cuda")
        assert not gather.can_use(tp, local, eligible=True, low_m_limit=rows)
        assert gather.can_use(tp, local, eligible=True, low_m_limit=rows - 1)
        assert not scatter.can_use(tp, full, eligible=True, low_m_limit=rows)
        assert scatter.can_use(tp, full, eligible=True, low_m_limit=0)
        gathered = gather(tp, local, *operands)
        reduced = scatter(tp, full, *operands)
        expected_gather = gather.reference(tp, local, *operands)
        expected_reduce = scatter.reference(tp, full, *operands)
    finally:
        tp.close()
        dist.destroy_process_group()
    torch.testing.assert_close(gathered, expected_gather, rtol=0.01, atol=0.015625)
    # Allow the rounding of each source rank's BF16 partial.
    torch.testing.assert_close(reduced, expected_reduce, rtol=0.02, atol=0.0625)


@pytest.mark.no_xdist
@pytest.mark.parametrize("gather_cell,scatter_cell", zip(gather.CELLS, scatter.CELLS, strict=True))
def test_token_sharded_projection(gather_cell, scatter_cell, tmp_path, monkeypatch):
    # Use a single process group and transport for the two matching cells.
    assert gather_cell.spec == scatter_cell.spec
    spec = dict(gather_cell.spec)
    ranks = spec["ranks"]
    if torch.cuda.device_count() < ranks:
        pytest.skip(f"Requires {ranks} GPUs")
    caps = {torch.cuda.get_device_capability(i) for i in range(ranks)}
    if len(caps) != 1 or not caps <= {(10, 0), (10, 3)}:
        pytest.skip("Requires matching SM100 or SM103 GPUs")
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    mp.spawn(_run_projections, args=((tmp_path / "rendezvous").as_uri(), spec), nprocs=ranks)

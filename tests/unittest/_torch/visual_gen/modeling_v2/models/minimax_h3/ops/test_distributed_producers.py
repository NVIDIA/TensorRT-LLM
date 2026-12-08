# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real two-rank checks of producer amax ownership and quantized output exchange."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.fp8_qkv import (
    Fp8QkvWorkspace,
    fp8_qkv,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.nvfp4_producers import (
    out_all_to_all_fp4,
)
from tensorrt_llm._utils import get_sm_version


def _distributed_worker(rank: int, init_method: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", rank=rank, world_size=2, init_method=init_method, timeout=timedelta(seconds=90)
    )
    workspace = Fp8QkvWorkspace(128, torch.device("cuda", rank), dist.group.WORLD)
    try:
        # Identical Q/K, different V maxima: missing group reduction changes V codes and descale.
        rows, heads, dim = 4, 2, 128
        qkv = torch.ones(1, rows, 3, heads, dim, device=rank, dtype=torch.bfloat16)
        qkv[:, :, 2] *= rank + 1
        qkv = qkv.flatten(2)
        weight = torch.ones(dim, device=rank, dtype=torch.bfloat16)
        cos, sin = torch.ones(rows, 96, device=rank), torch.zeros(rows, 96, device=rank)
        args = (qkv, weight, weight, cos, sin, None, 1e-5, heads, dim)
        kwargs = dict(
            scale_mode="dynamic",
            group_name=dist.group.WORLD.group_name,
            ulysses=2,
            workspace=workspace,
        )
        codes, descales = fp8_qkv(*args, **kwargs)
        expected, scales = fp8_qkv.reference(*args, **kwargs)
        assert torch.equal(codes.view(torch.uint8), expected.view(torch.uint8))
        assert torch.equal(descales, scales)
        # Both alternating caller-owned symmetric buffers must produce the same result.
        repeated, repeated_scales = fp8_qkv(*args, **kwargs)
        assert torch.equal(repeated.view(torch.uint8), codes.view(torch.uint8))
        assert torch.equal(repeated_scales, descales)
        all_scales = [torch.empty_like(descales) for _ in range(2)]
        dist.all_gather(all_scales, descales)
        assert torch.equal(all_scales[0], all_scales[1])
        torch.testing.assert_close(
            descales[2], torch.tensor(2 / 448, device=rank).bfloat16().float()
        )

        # Quantize and actually exchange each source's heads, then compare gathered BF16 quantization.
        per_rank = [
            torch.full((1, 8, 1, 128), float(source + 1), device=rank, dtype=torch.bfloat16)
            for source in range(2)
        ]
        gs = torch.tensor(32.0, device=rank)
        out_all_to_all_fp4.is_valid(per_rank[rank], gs, dist.group.WORLD)
        actual = out_all_to_all_fp4(per_rank[rank], gs, dist.group.WORLD)
        reference = out_all_to_all_fp4.reference(per_rank, gs, rank)
        for result, expected in zip(actual, reference):
            assert result.shape == expected.shape
            assert torch.equal(result.view(torch.uint8), expected.view(torch.uint8))
    finally:
        workspace.cleanup()
        dist.destroy_process_group()


@pytest.mark.no_xdist
def test_distributed_producer_scales_and_output_exchange(tmp_path, monkeypatch):
    if torch.cuda.device_count() < 2:
        pytest.skip("Two CUDA devices required")
    if get_sm_version() not in (100, 103, 107):
        pytest.skip("NVFP4 producer kernels require Blackwell-class hardware")
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    mp.spawn(_distributed_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)

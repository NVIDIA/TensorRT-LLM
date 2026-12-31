# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""4-GPU GB300 collective tests for SM103 symmetric-memory attention OpWrappers."""

from __future__ import annotations

import os
import socket
import subprocess
import sys

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm.symm_attn_comm import (
    build_symm_attn_comm_workspace,
    symm_attn_a2a_o_from_64h,
    symm_attn_a2a_q_to_64h,
    symm_attn_allgather_u32,
)

_WORLD = 4


def _supported_devices() -> int:
    if not torch.cuda.is_available():
        return 0
    return sum(
        torch.cuda.get_device_capability(i) == (10, 3)
        for i in range(min(torch.cuda.device_count(), _WORLD))
    )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_worker(rank: int, port: int) -> None:
    import torch.distributed as dist

    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        WORLD_SIZE=str(_WORLD),
        LOCAL_RANK=str(rank),
        TLLM_DISABLE_MPI="1",
    )
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=_WORLD)
    try:
        ws = build_symm_attn_comm_workspace(rank, _WORLD, max_rows=512)
        if ws is None:
            return
        dev = torch.device("cuda", rank)

        for cell in symm_attn_allgather_u32.CELLS:
            shard_rows, cols = cell.spec["shard_rows"], cell.spec["cols"]
            sb = cell.seed_base()
            shards = [
                torch.randint(
                    0,
                    65536,
                    (shard_rows, cols),
                    device=dev,
                    dtype=torch.int32,
                    generator=torch.Generator(dev).manual_seed(sb + r),
                )
                for r in range(_WORLD)
            ]
            dst = torch.empty((shard_rows * _WORLD, cols), device=dev, dtype=torch.int32)
            out = symm_attn_allgather_u32(shards[rank], dst, ws)
            ref = symm_attn_allgather_u32.reference(shards, dst, ws)
            assert torch.equal(out, ref)

        for cell in symm_attn_a2a_q_to_64h.CELLS:
            rows = cell.spec["rows"]
            sb = cell.seed_base()
            q_shards = [
                (
                    torch.randn(
                        rows,
                        16,
                        576,
                        device=dev,
                        generator=torch.Generator(dev).manual_seed(sb + r),
                    )
                    * 0.1
                ).to(torch.bfloat16)
                for r in range(_WORLD)
            ]
            out_q = symm_attn_a2a_q_to_64h(q_shards[rank], ws)
            ref_q = symm_attn_a2a_q_to_64h.reference(q_shards, ws)
            assert torch.equal(out_q, ref_q)

        for cell in symm_attn_a2a_o_from_64h.CELLS:
            rows = cell.spec["rows"]
            q_r = rows // _WORLD
            sb = cell.seed_base()
            o_shards = [
                (
                    torch.randn(
                        q_r, 64, 512, device=dev, generator=torch.Generator(dev).manual_seed(sb + r)
                    )
                    * 0.1
                ).to(torch.bfloat16)
                for r in range(_WORLD)
            ]
            out_o = symm_attn_a2a_o_from_64h(o_shards[rank], ws)
            ref_o = symm_attn_a2a_o_from_64h.reference(o_shards, ws)
            assert torch.equal(out_o, ref_o)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.no_xdist
def test_symm_attn_comm_op_cells() -> None:
    if _supported_devices() < _WORLD:
        pytest.skip("requires 4 SM103 GPUs")
    port = _free_port()
    procs = [
        subprocess.Popen(
            [sys.executable, __file__, "--worker", str(rank), str(port)],
            env={
                k: v
                for k, v in os.environ.items()
                if not k.startswith(("PMIX_", "PMI_", "OMPI_", "SLURM_"))
            },
        )
        for rank in range(_WORLD)
    ]
    for p in procs:
        assert p.wait(timeout=180) == 0


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        _run_worker(int(sys.argv[2]), int(sys.argv[3]))

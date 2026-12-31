# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""4-GPU GB300 collective test for SM103 sharp_dual_allreduce_add_rmsnorm_op."""

from __future__ import annotations

import os
import socket
import subprocess
import sys

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm.sharp_dual_allreduce_add_rmsnorm import (  # noqa: E501
    build_sharp_ar_workspace,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm.sharp_dual_allreduce_add_rmsnorm import (  # noqa: E501
    sharp_dual_allreduce_add_rmsnorm_op as op,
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
        max_rows = max(c.spec["rows"] for c in op.CELLS)
        ws = build_sharp_ar_workspace(rank, _WORLD, max_rows=max_rows, eps=1e-5)
        if ws is None:
            return
        dev = torch.device("cuda", rank)
        for cell in op.CELLS:
            rows, h = cell.spec["rows"], cell.spec["hidden"]
            sb = cell.seed_base()
            routed_all = [
                (
                    torch.randn(
                        rows, h, device=dev, generator=torch.Generator(dev).manual_seed(sb + r)
                    )
                    * 0.1
                ).to(torch.bfloat16)
                for r in range(_WORLD)
            ]
            shared_all = [
                (
                    torch.randn(
                        rows,
                        h,
                        device=dev,
                        generator=torch.Generator(dev).manual_seed(sb + 100 + r),
                    )
                    * 0.1
                ).to(torch.bfloat16)
                for r in range(_WORLD)
            ]
            residual = (
                torch.randn(
                    rows, h, device=dev, generator=torch.Generator(dev).manual_seed(sb + 200)
                )
                * 0.1
            ).to(torch.bfloat16)
            weight = (
                torch.randn(h, device=dev, generator=torch.Generator(dev).manual_seed(sb + 300))
                * 0.1
                + 1.0
            ).to(torch.bfloat16)
            ref_out, ref_res = op.reference(routed_all, shared_all, residual, weight, ws)
            res_in = residual.clone()
            out = op(routed_all[rank], shared_all[rank], res_in, weight, ws)
            torch.testing.assert_close(res_in, ref_res, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(out, ref_out, rtol=2e-2, atol=2e-2)
        torch.cuda.synchronize(dev)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.no_xdist
def test_sharp_dual_allreduce_add_rmsnorm_cells() -> None:
    assert len(op.CELLS) > 0
    if _supported_devices() < _WORLD:
        pytest.skip(f"sharp_dual_allreduce_add_rmsnorm requires {_WORLD} sm_103 GPUs")
    port = _free_port()
    env = os.environ.copy()
    env.pop("TLLM_DISABLE_MPI", None)
    code = (
        f"import torch.multiprocessing as mp; "
        f"from tests.unittest._torch.modeling_v2.models.mistral_large4.ops.comm."
        f"test_modeling_v2_sharp_dual_allreduce_add_rmsnorm import _run_worker; "
        f"mp.spawn(_run_worker, args=({port},), nprocs={_WORLD}, join=True)"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, timeout=240)
    assert proc.returncode == 0, f"4-rank SHARP dual AR worker exited with {proc.returncode}"

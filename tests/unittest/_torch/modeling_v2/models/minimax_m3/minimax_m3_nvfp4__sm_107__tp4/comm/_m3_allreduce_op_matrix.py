# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification matrix for the ``m3_allreduce`` entry, 4 ranks: every cell of ``CELLS_BY_TP[4]`` against the
entry's reference, at tp4 shapes (H = 6144, eps = 1e-6).

The draft loop's boundary built on it (``m3_draft_boundary_allreduce_norm``'s built-in path: the plain all-reduce, then
FlashInfer's fused add + RMSNorm) is held bit for bit to stock Eagle3's under every all-reduce strategy by the family
``ops/comm/_m3_draft_boundary_allreduce_norm_op_matrix.py`` (its ``declined`` path runs exactly that boundary).

Its own 4-rank launcher, as ``_m3_mc_allreduce_norm_op_matrix.py`` is; the collected entry point is
``test_modeling_v2_m3_allreduce.py``.

    CUDA_VISIBLE_DEVICES=0,1,2,3 python _m3_allreduce_op_matrix.py
"""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, List, Optional, Tuple

import pytest
import torch
import torch.distributed as dist

if not torch.cuda.is_available():
    pytest.skip("the fused all-reduce + RMSNorm requires CUDA devices", allow_module_level=True)

_WORKER_FLAG = "--rank-worker"
DEADLINE_S = 900

HIDDEN = 6144
EPS = 1e-6
RESULT_TAG = "[ulp]"
"""Prefix of rank 0's result lines; the pytest entry reports them."""

RANK = 0
WORLD = 1

Inputs = Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor]
"""(every rank's [m, H] BF16 partial rows, the [m, H] BF16 residual, the [H] BF16 norm weight)."""


# ---------------------------------------------------------------- inputs (every rank builds every rank's rows)


def _gen(seed: int) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(seed)


def _random(seed: int, m: int, x_scale: float, r_scale: float, unit_w: bool) -> Inputs:
    g = _gen(seed)
    xs = [
        (torch.randn(m, HIDDEN, generator=g, device="cuda") * x_scale).bfloat16()
        for _ in range(WORLD)
    ]
    residual = (torch.randn(m, HIDDEN, generator=g, device="cuda") * r_scale).bfloat16()
    if unit_w:
        w = torch.ones(HIDDEN, device="cuda", dtype=torch.bfloat16)
    else:
        w = (1.0 + 0.25 * torch.randn(HIDDEN, generator=g, device="cuda")).bfloat16()
    return xs, residual, w


# ---------------------------------------------------------------- bands


def _ulp_at(v: torch.Tensor) -> torch.Tensor:
    """BF16's ulp at |v| (fp64): 2^(e - 8) for |v| in [2^(e-1), 2^e), floored at the smallest normal's."""
    _, e = torch.frexp(v.abs().double())
    return torch.ldexp(torch.ones_like(v, dtype=torch.float64), torch.clamp(e - 8, min=-133))


def _ulps(out: torch.Tensor, ref: torch.Tensor) -> float:
    """Max |out - ref| in BF16 ulps at the larger magnitude of the two."""
    o, r = out.double(), ref.double()
    return ((o - r).abs() / _ulp_at(torch.maximum(o.abs(), r.abs()))).max().item()


def _ulps_at(out: torch.Tensor, ref: torch.Tensor, scale: torch.Tensor) -> float:
    """Max |out - ref| in BF16 ulps at the magnitude ``scale`` (the operands'), not at the result's."""
    return ((out.double() - ref.double()).abs() / _ulp_at(scale.abs())).max().item()


def _check_cells(mapping: Any) -> None:
    """Every cell of ``m3_allreduce.CELLS_BY_TP[4]`` (target AUTO strategy) against the entry's reference:
    rank-order fp32 sums with one BF16 rounding of the sum and one of the norm. A strategy may round the cross-rank sum
    to BF16 before adding the residual, so the residual sum is bounded at its operands' magnitude
    u = ulp(max(|residual|, |sum|)): half an ulp for that rounding plus half an output ulp for each of the two final
    roundings, an output ulp being at most 2u, so 2.5u (where the two cancel, the output's own ulp is far smaller).
    The normed rows are the norm of the op's own residual sum, within 2 ulps of the reference norm of that sum."""

    from tensorrt_llm._torch.distributed import AllReduce, AllReduceFusionOp, AllReduceParams
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.comm.m3_allreduce import (  # noqa: E501
        m3_allreduce,
    )
    from tensorrt_llm.functional import AllReduceStrategy

    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from _validating import validating

    ar = AllReduce(mapping=mapping, strategy=AllReduceStrategy.AUTO, dtype=torch.bfloat16)
    for i, cell in enumerate(m3_allreduce.CELLS_BY_TP[4]):
        spec = cell.spec
        xs, residual, w = _random(200 + i, spec["m"], 1.0, 4.0, False)
        params = (
            None
            if spec.get("plain")
            else AllReduceParams(
                fusion_op=AllReduceFusionOp.RESIDUAL_RMS_NORM,
                residual=residual.clone(),
                norm_weight=w,
                eps=EPS,
                trigger_completion_at_end=False,
            )
        )
        # The reference first: the fused path may write the updated residual into ``params.residual``.
        ref = m3_allreduce.reference(xs, ar, params)
        with validating(m3_allreduce):
            out = m3_allreduce(xs[RANK], ar, params)
        torch.cuda.synchronize()
        total = sum(x.double() for x in xs)
        if params is None:
            err = _ulps_at(out, ref, total)
            assert err <= 1.0, (cell.why, err)
        else:
            err = _ulps_at(out[1], ref[1], torch.maximum(total.abs(), residual.double().abs()))
            assert err <= 2.5, (cell.why, "residual", err)
            h = out[1].double()
            own = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + EPS) * w.double()
            assert _ulps(out[0], own) <= 2.0, (cell.why, "normed", _ulps(out[0], own))
        dist.barrier()
        if RANK == 0:
            print(f"{RESULT_TAG} cell {cell.why} passed", flush=True)


# ---------------------------------------------------------------- the matrix


def _single_node_cluster_info() -> None:
    """``TorchDist`` (the communicator under ``TLLM_DISABLE_MPI``) asks Ray for each rank's node and GPU to build its
    node-local group. These ranks are spawned without Ray on one node, so every rank reports the same node and its
    own device."""
    from tensorrt_llm._torch.distributed.communicator import TorchDist

    def cluster_info(self):
        if self.cluster_info is None:
            self.cluster_info = [("127.0.0.1", r) for r in range(dist.get_world_size())]
        return self.cluster_info

    TorchDist._get_cluster_info = cluster_info


def _run_matrix() -> None:
    import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers the trtllm ops the reference may call
    from tensorrt_llm.mapping import Mapping

    _single_node_cluster_info()
    mapping = Mapping(world_size=WORLD, tp_size=WORLD, rank=RANK, gpus_per_node=WORLD)
    _check_cells(mapping)


def _run_one_rank() -> int:
    global RANK, WORLD
    os.environ.setdefault("TLLM_DISABLE_MPI", "1")
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "cpu:gloo,cuda:nccl", init_method="env://", device_id=torch.device("cuda", rank)
    )
    RANK, WORLD = rank, world
    assert WORLD == 4, f"the drafter runs at tp4, got {WORLD} ranks"
    try:
        _run_matrix()
    except BaseException:
        import traceback  # only the rank subprocess's failure path needs it

        print(f"[rank {RANK}] FAILED", flush=True)
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(13)
    dist.barrier()
    torch.cuda.synchronize()
    print(f"[rank {RANK}] passed", flush=True)
    sys.stdout.flush()
    os._exit(0)


def _spawn_ranks() -> None:
    """One worker per claimed device, each in its own session; on the first nonzero exit or the deadline every
    session is killed (as ``_m3_mc_allreduce_norm_op_matrix.py`` does)."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    assert visible, "set CUDA_VISIBLE_DEVICES to the 4 devices this run owns"
    world_size = len([d for d in visible.split(",") if d.strip()])
    assert world_size == 4, (
        f"CUDA_VISIBLE_DEVICES names {world_size} device(s); the matrix runs at 4"
    )
    # The launcher hosts the rendezvous store, so the port stays bound until
    # the ranks are reaped. TORCHELASTIC_USE_AGENT_STORE makes every rank,
    # rank 0 included, join it as a client (the switch torchrun sets).
    store = dist.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
    port = store.port
    env = dict(
        os.environ,
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        WORLD_SIZE=str(world_size),
        TLLM_DISABLE_MPI="1",
        TORCHELASTIC_USE_AGENT_STORE="True",
    )
    env = {k: v for k, v in env.items() if not k.startswith(("PMIX_", "PMI_", "OMPI_", "SLURM_"))}
    children = []

    def _kill_all() -> None:
        for p in children:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for p in children:
            p.wait()

    try:
        for r in range(world_size):
            children.append(
                subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), _WORKER_FLAG],
                    env=dict(env, RANK=str(r), LOCAL_RANK=str(r)),
                    start_new_session=True,
                )
            )
        deadline = time.monotonic() + DEADLINE_S
        live = set(range(world_size))
        failure: Optional[str] = None
        while live and failure is None:
            if time.monotonic() > deadline:
                failure = f"did not finish in {DEADLINE_S}s (wedged)"
                break
            for r in sorted(live):
                code = children[r].poll()
                if code is None:
                    continue
                live.discard(r)
                if code != 0:
                    failure = f"rank {r} exited {code}"
                    break
            time.sleep(0.5)
        if failure is not None:
            raise AssertionError(f"the {world_size}-rank run failed: {failure}")
    finally:
        _kill_all()


if __name__ == "__main__":
    if _WORKER_FLAG in sys.argv:
        sys.exit(_run_one_rank())
    _spawn_ranks()
    print("OK")

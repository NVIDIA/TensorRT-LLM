# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certify the DSpark drafter's collective ops of the MiniMax-M3.1-Flash tp2 / tp4 ModelCores at one world size (the
number of devices in ``CUDA_VISIBLE_DEVICES``): every cell of the entry that names this world against the entry's
reference over every rank's inputs, inside `validating`.

- ``m31_draft_allreduce`` (`ops/dspark/m31_draft_allreduce`): within one bf16 ulp at the sum's magnitude of the fp32
  rank-order sum (the one-shot and the NCCL reduction orders differ from it by at most the final rounding).
- ``m31_verify_logits_gather`` (`ops/dspark/m31_verify_logits_gather`): bit for bit (a gather and an exact widening).

    CUDA_VISIBLE_DEVICES=0,1 python _m31_dspark_comm_op_matrix.py m31_draft_allreduce

The rank harness (one process per device, torch.distributed over gloo + NCCL, ``TLLM_DISABLE_MPI``, a deadline that
kills a wedged collective) is the one of ``ops/comm/_m31_allreduce_op_matrix.py``.
"""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist

assert torch.cuda.is_available(), "these ops require CUDA devices"

_WORKER_FLAG = "--rank-worker"
DEADLINE_S = 900
ENTRIES = ("m31_draft_allreduce", "m31_verify_logits_gather")

RANK = 0
WORLD = 1


def _ulps_at(out: torch.Tensor, ref: torch.Tensor, scale: torch.Tensor) -> float:
    """Max |out - ref| in BF16 ulps at the magnitude ``scale``: 2^(e - 8) for |v| in [2^(e-1), 2^e)."""
    _, e = torch.frexp(scale.abs().double())
    ulp = torch.ldexp(torch.ones_like(scale, dtype=torch.float64), torch.clamp(e - 8, min=-133))
    return ((out.double() - ref.double()).abs() / ulp).max().item()


def _rows(seed: int, m: int, n: int):
    """Every rank's [m, n] BF16 rows (generated alike on every rank)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    return [(torch.randn(m, n, generator=g, device="cuda") * 3).bfloat16() for _ in range(WORLD)]


def check_certified_cells(entry: str) -> None:
    from tensorrt_llm._torch.distributed import AllReduce
    from tensorrt_llm._torch.distributed.communicator import TorchDist
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark import (
        m31_draft_allreduce,
        m31_verify_logits_gather,
    )
    from tensorrt_llm.functional import AllReduceStrategy
    from tensorrt_llm.mapping import Mapping

    # tests/unittest/_torch/modeling_v2, where _validating.py lives.
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from _validating import validating

    # TorchDist (the communicator under TLLM_DISABLE_MPI) asks Ray for each rank's node; these ranks run without Ray
    # on one node, so every rank reports the same node and its own device.
    def cluster_info(self):
        if self.cluster_info is None:
            self.cluster_info = [("127.0.0.1", r) for r in range(dist.get_world_size())]
        return self.cluster_info

    TorchDist._get_cluster_info = cluster_info
    mapping = Mapping(world_size=WORLD, tp_size=WORLD, rank=RANK, gpus_per_node=WORLD)
    if entry == "m31_draft_allreduce":
        op = m31_draft_allreduce.m31_draft_allreduce
        oneshot = AllReduce(
            mapping=mapping, strategy=AllReduceStrategy.ONESHOT, dtype=torch.bfloat16
        )
        auto = AllReduce(mapping=mapping, strategy=AllReduceStrategy.AUTO, dtype=torch.bfloat16)
    else:
        op = m31_verify_logits_gather.m31_verify_logits_gather
    cells = [c for c in op.CELLS if c.spec["world"] == WORLD]
    assert cells, f"no cell of {entry} is certified at world size {WORLD}"
    for i, cell in enumerate(cells):
        spec = cell.spec
        if entry == "m31_draft_allreduce":
            xs = _rows(300 + i, spec["m"], spec["hidden"])
            ref = op.reference(xs)
            with validating(op):
                out = op(xs[RANK], oneshot, auto)
            torch.cuda.synchronize()
            # Tolerance: one bf16 ulp at sum_r |x_r|: the reference sums the ranks in fp32 and rounds once (half an
            # ulp); the op's one-shot / AUTO all-reduce rounds its own fp32 sum, which may take another order (a few
            # fp32 ulps of sum_r |x_r|, half an ulp more at most after the rounding). A missing rank is ~|x| off.
            err = _ulps_at(out, ref, sum(x.double().abs() for x in xs))
            assert err <= 1.0, (cell.why, err)
        else:
            shards = _rows(400 + i, spec["m"], spec["vocab_shard"])
            ref = op.reference(shards)
            with validating(op):
                out = op(shards[RANK], mapping)
            torch.cuda.synchronize()
            # Tolerance: exact; the op does no floating point arithmetic (it gathers every rank's vocab shard and widens
            # it exactly).
            assert out.dtype == ref.dtype and torch.equal(out, ref), cell.why
        dist.barrier()
        if RANK == 0:
            print(f"[{entry}] world={WORLD} {cell.why}: passed", flush=True)


def _run_one_rank(device: int, entry: str) -> int:
    global RANK, WORLD
    os.environ.setdefault("TLLM_DISABLE_MPI", "1")
    RANK, WORLD = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(device)
    dist.init_process_group(
        "cpu:gloo,cuda:nccl", init_method="env://", device_id=torch.device("cuda", device)
    )
    import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

    try:
        check_certified_cells(entry)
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


def _spawn_ranks(entry: str) -> None:
    """One worker per claimed device, each in its own session; on the first nonzero exit or the deadline every
    session is killed."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    assert visible, "set CUDA_VISIBLE_DEVICES to the devices this run owns"
    world_size = len([d for d in visible.split(",") if d.strip()])
    # The launcher hosts the rendezvous store, so the port stays bound until
    # the ranks are reaped. TORCHELASTIC_USE_AGENT_STORE makes every rank,
    # rank 0 included, join it as a client (the switch torchrun sets).
    store = dist.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
    port = store.port
    env = dict(os.environ, MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), WORLD_SIZE=str(world_size),
               TLLM_DISABLE_MPI="1", TORCHELASTIC_USE_AGENT_STORE="True")  # fmt: skip
    env = {k: v for k, v in env.items() if not k.startswith(("PMIX_", "PMI_", "OMPI_", "SLURM_"))}
    children = []
    try:
        for r in range(world_size):
            children.append(
                subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), _WORKER_FLAG, entry],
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
            raise AssertionError(f"the {world_size}-rank {entry} run failed: {failure}")
    finally:
        for p in children:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for p in children:
            p.wait()


if __name__ == "__main__":
    name = sys.argv[-1]
    assert name in ENTRIES, f"usage: {sys.argv[0]} {{{','.join(ENTRIES)}}}"
    if _WORKER_FLAG in sys.argv:
        sys.exit(_run_one_rank(int(os.environ["RANK"]), name))
    _spawn_ranks(name)
    print(f"[{name}] OK")

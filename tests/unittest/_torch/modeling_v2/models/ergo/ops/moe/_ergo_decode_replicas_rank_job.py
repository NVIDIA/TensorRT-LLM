# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certify the cells of `ergo_paired_decode_experts` with one replica slot per rank, against the
op's reference and against the plain launch.

Run one MPI rank per GPU over eight nodes, as the DEP32 generation worker runs. MASTER_ADDR and
MASTER_PORT name the first node for the process group of the op's reference:

    MASTER_ADDR=<first node> MASTER_PORT=<port> srun --nodes=8 --ntasks=32 --ntasks-per-node=4 \\
        --mpi=pmix --kill-on-bad-exit=1 python _ergo_decode_replicas_rank_job.py

Every rank holds a 32-rank workspace with and one without replica slots. A replica slot holds a copy
of a hot expert that another rank owns, and the routes of an expert with copies go to them as the
router sends them: row t of rank r to copy (t + r) % copies. On the rows, routes and pair rows of
_ergo_dep32_decode_experts_rank_job.py, `ergo_paired_decode_experts` with replica slots must give the
plain launch's routed rows and pair partials bit for bit: twice with NaN-poisoned partials, and in
CUDA graph replays with fresh inputs. A route's expert rows do not depend on the slot that computes
them. The outputs must also be within the bands of the op's reference, whose expert weights hold
every slot of the rank. Not a pytest module.
"""

import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ergo_dep32_decode_experts_rank_job import (  # noqa: E402
    CASES,
    Worker,
    _cells,
    _compare,
    _experts,
    _inputs,
    _reference,
    _replays,
    _verdict,
)

from tensorrt_llm._torch.modeling_v2.models.ergo.ergo_mxfp4__sm_103__dep32 import (  # noqa: E402
    native_ops as ops32,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ergo_mxfp4__sm_103__dep32.modeling import (  # noqa: E402
    Dep32DecodeExperts,
    Dep32ReplicaExperts,
)
from tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard import (  # noqa: E402
    set_moe_comm_warmup,
)
from tensorrt_llm._utils import mpi_comm, mpi_rank, mpi_world_size  # noqa: E402
from tensorrt_llm.mapping import Mapping  # noqa: E402

# The router's copy table: [copies, slot 0, ..., slot 3] per expert.
COPIES = 4
# Each case's hot experts (_ergo_dep32_decode_experts_rank_job._routes), copied first.
HOT = {0: list(range(64, 104)), 1: list(range(0, 256, 8)), 2: list(range(24, 32))}


def _replicas(case: int, ranks: int) -> list[int]:
    """The expert in each rank's replica slot: hot experts in turn, never one the rank owns, at most
    COPIES copies of one expert."""
    local, copies, out = 256 // ranks, [1] * 256, []
    order = HOT[case] + [e for e in range(256) if e not in HOT[case]]
    for r in range(ranks):
        e = next(
            e for e in order[r % len(HOT[case]) :] + order if e // local != r and copies[e] < COPIES
        )
        copies[e] += 1
        out.append(e)
    return out


def _table(case: int, ranks: int) -> torch.Tensor:
    """The copy table of `_replicas`: an expert's primary, then its copies in rank order, as slots."""
    local = 256 // ranks
    table = torch.zeros(256, 1 + COPIES, dtype=torch.int32)
    for e in range(256):
        table[e, :2] = torch.tensor([1, e // local * (local + 1) + e % local])
    for r, e in enumerate(_replicas(case, ranks)):
        held = int(table[e, 0])
        table[e, 1 + held] = r * (local + 1) + local
        table[e, 0] = held + 1
    return table.cuda()


class ReplicaWorker(Worker):
    """A workspace of the launch with replica slots: this rank's experts, then its copy."""

    def __init__(self, plan: Dep32ReplicaExperts) -> None:
        super().__init__(plan)
        self.table = None

    def load(self, case: int, rank: int) -> None:
        super().load(case, rank)
        ranks = self.plan.ep_size
        copy, checkpoint = _experts(case, _replicas(case, ranks)[self.plan.ep_rank], 1)
        self.expert = SimpleNamespace(
            **{k: torch.cat([getattr(self.expert, k), getattr(copy, k)]) for k in vars(copy)}
        )
        self.checkpoint = tuple(torch.cat(parts) for parts in zip(self.checkpoint, checkpoint))
        self.table = _table(case, ranks)

    def feed(self, inputs: tuple[torch.Tensor, ...], rows: int) -> None:
        data, scales, ids, weights, x = inputs
        row = torch.arange(rows, device=ids.device)[:, None]
        pick = (row + self.plan.ep_rank) % self.table[ids.clamp(min=0), 0]
        slots = self.table[ids.clamp(min=0), 1 + pick].to(torch.int64)
        super().feed((data, scales, torch.where(ids < 0, ids, slots), weights, x), rows)


def main() -> None:
    rank = mpi_rank()
    assert mpi_world_size() == 32 and ops32 is not None
    device = torch.device("cuda", rank % 4)
    torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl",
        init_method="env://",
        rank=rank,
        world_size=32,
        device_id=device,
        timeout=timedelta(minutes=10),
    )
    mapping = Mapping(
        world_size=32, rank=rank, tp_size=32, moe_ep_size=32, moe_tp_size=1,
        enable_attention_dp=True, gpus_per_node=4,
    )  # fmt: skip
    # A launch's probe sets its kernel's shared memory size, so probe both launches the job runs.
    layout = ops32.paired_decode_expert_layout()
    replica_layout = ops32.paired_replica_decode_expert_layout()
    assert layout and replica_layout
    set_moe_comm_warmup(True)
    plain = Dep32DecodeExperts.prepare(mapping, lambda: (layout, ops32.paired_decode_experts))
    replica = Dep32ReplicaExperts.prepare(
        mapping, lambda: (replica_layout, ops32.paired_replica_decode_experts)
    )
    set_moe_comm_warmup(False)
    assert plain is not None and replica is not None and replica.replicas == 1
    copies, owners = ReplicaWorker(replica), Worker(plain)
    results, references = [], []
    for case, routes in enumerate(CASES):
        copies.load(case, rank)
        owners.load(case, rank)
        for cell in _cells(1):
            if cell.spec["routes"] != routes:
                continue
            rows = 9 * cell.spec["requests"]
            inputs = _inputs(case, rows, 0, rank)
            copies.feed(inputs, rows)
            owners.feed(inputs, rows)
            equal, out = _compare(copies, owners, rows)
            checks = {"eager": equal}
            references.append((case, rows, *_reference(copies, rows, out, routes == "padded")))
            if routes != "padded":
                checks["graph"] = _replays(copies, owners, case, rows, rank)
            results.append((case, rows, checks))
    everyone = mpi_comm().allgather((results, references))
    dist.destroy_process_group()
    bad = sorted(
        {
            (c, r, n)
            for res, _ in everyone
            for c, r, checks in res
            for n, ok in checks.items()
            if not ok
        }
    )
    close, verdict = _verdict([r for _, refs in everyone for r in refs])
    if rank == 0:
        count = sum(len(checks) for res, _ in everyone for *_, checks in res)
        print(
            f"[measure] DEP32 replica slots vs plain paired decode experts, {count} checks over "
            f"32 ranks: {'REPLICA_BITWISE_OK' if not bad else 'REPLICA_BITWISE_FAIL ' + str(bad)}",
            flush=True,
        )
        print(f"[measure] DEP32 replica slots vs reference: {verdict}", flush=True)
    sys.exit(0 if not bad and close else 1)


if __name__ == "__main__":
    with torch.no_grad():
        main()

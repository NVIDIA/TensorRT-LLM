# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certify the 32-rank cells of `ergo_paired_decode_experts` on eight GB300 trays, against the op's
reference and against DEP16's launch on the same tokens.

Run one MPI rank per GPU over eight nodes, as the DEP32 generation worker runs. MASTER_ADDR and
MASTER_PORT name the first node for the process group of the FP32 references:

    MASTER_ADDR=<first node> MASTER_PORT=<port> srun --nodes=8 --ntasks=32 --ntasks-per-node=4 \\
        --mpi=pmix --kill-on-bad-exit=1 python _ergo_dep32_decode_experts_rank_job.py

Every rank holds the 32-rank expert workspace and, in its half of the job, a 16-rank one: ranks
0-15 and 16-31 each run a DEP16 worker. Expert weights follow the global expert id and the shared
halves the pair, so both workspaces serve one model, and every rank feeds them the same MXFP8 rows,
routes and pair rows of each cell. `ergo_paired_decode_experts` must give the same routed rows and
pair partials at 32 ranks as at 16, bit for bit: twice with NaN-poisoned partials, and in CUDA
graph replays of the gather and the launch with fresh inputs and no host synchronization in
between. The 32-rank outputs must also be within the bands of the op's reference. At one to five
requests per rank the unfused sentinel exchange at 32 ranks must match the FP32 reference as
closely as the expert unit test requires. Not a pytest module.
"""

import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from mpi4py import MPI
from mpi4py.util import pkl5

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.ergo.ergo_mxfp4__sm_103__dep16 import (
    native_ops as ops16,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ergo_mxfp4__sm_103__dep32 import (
    native_ops as ops32,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ergo_mxfp4__sm_103__dep32.modeling import (
    Dep32DecodeExperts,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.comm.ergo_pair_exchange import (
    ergo_pair_exchange,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.context_experts import DecodeExperts
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_mxfp4_experts import (
    ergo_mxfp4_experts,
    kernel_scales,
    kernel_weights,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_paired_decode_experts import (
    ergo_paired_decode_experts,
)
from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import NVLinkOneSided
from tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard import set_moe_comm_warmup
from tensorrt_llm._utils import mpi_comm, mpi_rank, mpi_world_size, set_thread_local_mpi_comm
from tensorrt_llm.mapping import Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from _validating import validating  # noqa: E402

# Ergo's rms_norm_eps.
EPS = 1e-12
# The routes of the op's 32-rank cells, in the order of the cases that seed this job's inputs.
CASES = ("skewed", "padded", "concentrated")
# One, three and five requests per rank: the unfused sentinel exchange's range.
UNFUSED_ROWS = (9, 27, 45)
REPLAYS = 4
# The expert unit test's gates against the FP32 reference, which skips the intermediate MXFP8
# rounding.
MAX_REL_L2 = 0.05
MIN_COSINE = 0.998
# The shared-expert bands of _ergo_paired_decode_experts_rank_job.py.
SHARED_MAX_REL_L2 = 2.0**-8
SHARED_MIN_COSINE = 0.9999


def _expert(case: int, expert: int) -> tuple[torch.Tensor, ...]:
    """Global expert `expert`'s checkpoint-layout MXFP4 projections, their scales and its output
    scale."""
    gen = torch.Generator(device="cuda").manual_seed(100_003 * case + expert)

    def u8(*shape: int, low: int = 0, high: int = 256) -> torch.Tensor:
        return torch.randint(low, high, shape, dtype=torch.uint8, device="cuda", generator=gen)

    return (
        u8(4096, 4096),
        u8(4096, 256, low=118, high=121),
        u8(8192, 2048),
        u8(8192, 128, low=117, high=120),
        0.5 + torch.rand(8192, device="cuda", generator=gen),
    )


def _experts(case: int, first: int, count: int) -> tuple[SimpleNamespace, tuple[torch.Tensor, ...]]:
    """Experts [first, first + count) in the kernel's layout, and the checkpoint layout the
    reference reads."""
    fc1_w, fc1_s, fc2_w, fc2_s, norm = (
        torch.stack(parts).contiguous()
        for parts in zip(*(_expert(case, e) for e in range(first, first + count)))
    )
    kernel = SimpleNamespace(
        fc1_w=kernel_weights(fc1_w),
        fc1_s=kernel_scales(fc1_s),
        fc2_w=kernel_weights(fc2_w),
        fc2_s=kernel_scales(fc2_s),
        norm=norm,
    )
    return kernel, (fc1_w, fc1_s, fc2_w, fc2_s)


def _shared(case: int, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """This rank's [out, in] halves of its pair's BF16 shared expert."""
    gen = torch.Generator(device="cuda").manual_seed(500_009 + 1000 * case + rank)
    up = (torch.randn(4096, 8192, device="cuda", generator=gen) * 8192**-0.5).to(torch.bfloat16)
    down = (torch.randn(8192, 4096, device="cuda", generator=gen) * 4096**-0.5).to(torch.bfloat16)
    return up, down


def _routes(case: int, rank: int, rows: int, step: int) -> torch.Tensor:
    """Top-8 over 256 experts: 0 skewed towards 40 experts, 1 uniform with the last request
    padding, 2 concentrated on DEP32 rank 3's eight experts (dozens of M blocks each)."""
    gen = torch.Generator(device="cuda").manual_seed(100 * case + 1000 * step + rank)
    hot = torch.ones(256, device="cuda")
    if case == 0:
        hot[64:104] = 6.0
    if case == 2:
        hot[24:32] = 4.0
    scores = torch.rand(rows, 256, device="cuda", generator=gen) * hot
    ids = scores.topk(8, dim=-1).indices.to(torch.int64)
    if case == 1:
        ids[-9:] = -1
    return ids


def _inputs(case: int, rows: int, step: int, rank: int) -> tuple[torch.Tensor, ...]:
    """One rank's MXFP8 rows, scales, routes, routing weights and BF16 shared-expert rows."""
    gen = torch.Generator(device="cuda").manual_seed(7 + 1000 * step + 10 * case + rank)
    raw = torch.randint(0, 256, (rows, 8192), dtype=torch.uint8, device="cuda", generator=gen)
    data = (raw & 0x80) | (raw & 0x3F)
    scales = torch.randint(120, 128, (rows * 256,), dtype=torch.uint8, device="cuda", generator=gen)
    weights = torch.rand(rows, 8, device="cuda", generator=gen)
    x = (torch.randn(rows, 8192, device="cuda", generator=gen) * 4).to(torch.bfloat16)
    return data, scales, _routes(case, rank, rows, step), weights, x


def _cells(replicas: int) -> list[Cell]:
    """The op's 32-rank cells with `replicas` replica slots per rank."""
    return [
        c
        for c in ergo_paired_decode_experts.CELLS
        if c.spec.get("ranks") == 32 and c.spec.get("replicas", 0) == replicas
    ]


class Worker:
    """One workspace (DEP32, or this rank's DEP16 half) with its experts and pair rows."""

    def __init__(self, plan: DecodeExperts) -> None:
        self.plan = plan
        # A captured gather reads this rank's rows from a fixed address.
        self.x = torch.empty(
            DecodeExperts.verify_rows[-1], 8192, device="cuda", dtype=torch.bfloat16
        )
        self.expert = self.checkpoint = self.up = self.down = self.fed = None

    def load(self, case: int, rank: int) -> None:
        local = 256 // self.plan.ep_size
        self.expert, self.checkpoint = _experts(case, self.plan.ep_rank * local, local)
        self.up, self.down = _shared(case, rank)

    def feed(self, inputs: tuple[torch.Tensor, ...], rows: int) -> None:
        data, scales, ids, weights, x = inputs
        plan = self.plan
        plan.data[:rows].view(torch.uint8).copy_(data)
        plan.scales[: rows * 256].copy_(scales)
        plan.ids[:rows].copy_(ids)
        plan.weights[:rows].copy_(weights)
        self.x[:rows].copy_(x)
        self.fed = (data, scales, ids, weights)

    def gather(self, rows: int) -> None:
        pair, index = self.plan.pair, self.plan.ep_rank % 2
        mine = slice(index * rows, (index + 1) * rows)
        ergo_pair_exchange(
            self.x[:rows],
            self.x[:rows],
            pair.rows[mine],
            pair.peer_rows[mine],
            pair.counters,
            pair.peer_counters,
            self.plan.timeout.timeout_ns,
        )

    def paired(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The generation worker's step: the pair's rows, then the paired launch."""
        plan, e = self.plan, self.expert
        self.gather(rows)
        return ergo_paired_decode_experts(
            plan.inputs(rows),
            plan.ids[:rows],
            plan.weights[:rows],
            e.fc1_w,
            e.fc1_s,
            e.fc2_w,
            e.fc2_s,
            e.norm,
            EPS,
            plan.pair.rows[: 2 * rows],
            self.up,
            self.down,
            exchange=plan,
        )


def _bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return bool(torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)))


def _gap(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    """Relative L2 and lowest row cosine over the rows with routes; a row without routes must be
    exactly zero."""
    o, r = out.float(), ref.float()
    live = r.norm(dim=-1) > 0
    if not torch.isfinite(o).all() or torch.count_nonzero(o[~live]):
        return float("inf"), -1.0
    if not live.any():
        return 0.0, 1.0
    rel = ((o - r).norm() / r.norm()).item()
    cos = torch.nn.functional.cosine_similarity(o[live], r[live], dim=-1).min().item()
    return rel, cos


def _compare(w32: Worker, w16: Worker, rows: int) -> tuple[bool, tuple[torch.Tensor, ...]]:
    """Both workspaces' steps on the inputs both were fed, twice, the pair partials NaN-poisoned
    first. Also returns the first workspace's routed rows and pair partials."""
    runs = []
    for _ in range(2):
        for w in (w32, w16):
            w.plan.pair.partials.view(torch.int16).fill_(-1)
        torch.cuda.synchronize()
        mpi_comm().Barrier()
        outs = []
        for w in (w32, w16):
            with validating(ergo_paired_decode_experts):
                routed, partials = w.paired(rows)
            outs.append((routed.clone(), partials.clone()))
        runs.append(outs)
    torch.cuda.synchronize()
    equal = all(
        _bits(a, b) and bool(torch.isfinite(a.float()).all())
        for r32, r16 in runs
        for a, b in zip(r32, r16, strict=True)
    )
    return equal, runs[-1][0]


def _reference(w: Worker, rows: int, out: tuple[torch.Tensor, ...], padded: bool) -> tuple:
    """The gaps of the routed rows and the pair partials `out` to the op's reference on the inputs
    and pair rows of `w`, whose pair partials hold NaN until the reference stores into them."""
    plan, e = w.plan, w.expert
    data, scales, ids, weights = w.fed
    plan.pair.partials.view(torch.int16).fill_(-1)
    torch.cuda.synchronize()
    mpi_comm().Barrier()
    routed, partials = ergo_paired_decode_experts.reference(
        (data.view(torch.float8_e4m3fn), scales), ids, weights, *w.checkpoint, e.norm, EPS,
        plan.pair.rows[: 2 * rows], w.up, w.down, exchange=plan,
    )  # fmt: skip
    # The partner stores its half into this rank's partials.
    torch.cuda.synchronize()
    mpi_comm().Barrier()
    # A padding request has no route.
    valid = rows - 9 if padded else rows
    return (
        *_gap(out[0][:valid], routed[:valid]),
        *_gap(out[1].flatten(0, 1), partials.flatten(0, 1)),
    )


def _verdict(references: list[tuple]) -> tuple[bool, str]:
    """Whether every cell on every rank is within the bands of the op's reference, and the worst
    gaps."""
    bad = sorted(
        {
            (case, rows)
            for case, rows, routed_rel, routed_cos, shared_rel, shared_cos in references
            if not (
                routed_rel < MAX_REL_L2
                and routed_cos > MIN_COSINE
                and shared_rel < SHARED_MAX_REL_L2
                and shared_cos > SHARED_MIN_COSINE
            )
        }
    )
    _, _, routed_rel, routed_cos, shared_rel, shared_cos = zip(*references)
    worst = (
        f"routed rows worst relative L2 {max(routed_rel):.4f} lowest cosine "
        f"{min(routed_cos):.5f}, pair partials worst relative L2 {max(shared_rel):.6f} lowest "
        f"cosine {min(shared_cos):.7f}"
    )
    return not bad, f"{worst}: {'REFERENCE_OK' if not bad else 'REFERENCE_FAIL ' + str(bad)}"


def _replays(w32: Worker, w16: Worker, case: int, rows: int, rank: int) -> bool:
    """CUDA graph replays of DEP32's gather and paired launch with fresh inputs, against DEP16
    eager steps."""
    for _ in range(2):
        w32.paired(rows)
    torch.cuda.synchronize()
    mpi_comm().Barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_out, g_partials = w32.paired(rows)
    kept = []
    for k in range(REPLAYS):
        w32.feed(_inputs(case, rows, 1 + k, rank), rows)
        graph.replay()
        kept.append((g_out.clone(), g_partials.clone()))
    torch.cuda.synchronize()
    mpi_comm().Barrier()
    del graph, g_out, g_partials
    ok = True
    for k, (out, partials) in enumerate(kept):
        w16.feed(_inputs(case, rows, 1 + k, rank), rows)
        ref_out, ref_partials = w16.paired(rows)
        torch.cuda.synchronize()
        ok = ok and _bits(out, ref_out) and _bits(partials, ref_partials)
    mpi_comm().Barrier()
    return ok


def _unfused(plan: DecodeExperts, exchange: NVLinkOneSided, case: int, rank: int) -> list[tuple]:
    """The generation worker's unfused verification of one to five requests per rank on the
    sentinel exchange against the FP32 reference."""
    local = 256 // plan.ep_size
    offset = plan.ep_rank * local
    expert, checkpoint = _experts(case, offset, local)
    ones = torch.ones(local, dtype=torch.float32, device="cuda")
    results = []
    for rows in UNFUSED_ROWS:
        data, scales, ids, weights, _ = _inputs(case, rows, 0, rank)
        x = (data.view(torch.float8_e4m3fn), scales)
        common = (ones, expert.norm, 256, 8, 4096, offset, local, EPS, torch.bfloat16, None, True)
        out = ergo_mxfp4_experts(
            x, ids.to(torch.int32), weights, expert.fc1_w, expert.fc1_s, expert.fc2_w,
            expert.fc2_s, *common, dep16_verify=True, exchange=exchange,
        )  # fmt: skip
        ref = ergo_mxfp4_experts.reference(
            x, ids, weights, *checkpoint, *common, dep16_verify=True, exchange=exchange
        )
        torch.cuda.synchronize()
        rel, cos = _gap(out, ref)
        results.append((case, rows, rel < MAX_REL_L2 and cos > MIN_COSINE, rel, cos))
    return results


def main() -> None:
    rank = mpi_rank()
    assert mpi_world_size() == 32 and ops16 is not None and ops32 is not None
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

    def mapping(ranks: int, r: int) -> Mapping:
        return Mapping(
            world_size=ranks, rank=r, tp_size=ranks, moe_ep_size=ranks, moe_tp_size=1,
            enable_attention_dp=True, gpus_per_node=4,
        )  # fmt: skip

    layout32, layout16 = ops32.paired_decode_expert_layout(), ops16.paired_decode_expert_layout()
    assert layout32 and layout16
    set_moe_comm_warmup(True)
    m32 = mapping(32, rank)
    plan32 = Dep32DecodeExperts.prepare(m32, lambda: (layout32, ops32.paired_decode_experts))
    # The generation worker's unfused verification exchange (prepare_expert_exchange).
    exchange = NVLinkOneSided(
        m32, num_slots=256, top_k=8, max_num_tokens_per_rank=DecodeExperts.verify_rows[-1],
        hidden_size=8192, dtype=torch.bfloat16, payload_in_workspace=False,
        sentinel_payload_format="MXFP8",
    )  # fmt: skip
    # Each half of the job allocates its own DEP16 workspace over its own communicator.
    set_thread_local_mpi_comm(pkl5.Intracomm(MPI.COMM_WORLD.Split(rank // 16, rank % 16)))
    plan16 = DecodeExperts.prepare(
        mapping(16, rank % 16), lambda: (layout16, ops16.paired_decode_experts)
    )
    set_thread_local_mpi_comm(None)
    set_moe_comm_warmup(False)
    assert plan32 is not None and plan16 is not None and exchange.sentinel_max_tokens >= 144
    assert (plan32.ep_size, plan32.ep_rank, plan16.ep_size, plan16.ep_rank) == (
        32, rank, 16, rank % 16,
    )  # fmt: skip
    w32, w16 = Worker(plan32), Worker(plan16)
    results, references, unfused = [], [], []
    for case, routes in enumerate(CASES):
        for w in (w32, w16):
            w.load(case, rank)
        for cell in _cells(0):
            if cell.spec["routes"] != routes:
                continue
            rows = 9 * cell.spec["requests"]
            inputs = _inputs(case, rows, 0, rank)
            for w in (w32, w16):
                w.feed(inputs, rows)
            equal, out = _compare(w32, w16, rows)
            checks = {"eager": equal}
            references.append((case, rows, *_reference(w32, rows, out, routes == "padded")))
            if routes != "padded":
                checks["graph"] = _replays(w32, w16, case, rows, rank)
            results.append((case, rows, checks))
        if routes != "concentrated":
            unfused += _unfused(plan32, exchange, case, rank)
    everyone = mpi_comm().allgather((results, references, unfused))
    dist.destroy_process_group()
    bad = sorted(
        {
            (case, rows, name)
            for res, _, _ in everyone
            for case, rows, checks in res
            for name, ok in checks.items()
            if not ok
        }
    )
    close, verdict = _verdict([r for _, refs, _ in everyone for r in refs])
    bad_unfused = sorted({(c, r) for _, _, un in everyone for c, r, ok, _, _ in un if not ok})
    if rank == 0:
        count = sum(len(checks) for res, _, _ in everyone for *_, checks in res)
        worst = max(rel for _, _, un in everyone for *_, rel, _ in un)
        lowest = min(cos for _, _, un in everyone for *_, cos in un)
        print(
            f"[measure] DEP32 vs DEP16 paired decode experts, {count} checks over 32 ranks: "
            f"{'DEP32_BITWISE_OK' if not bad else 'DEP32_BITWISE_FAIL ' + str(bad)}",
            flush=True,
        )
        print(f"[measure] DEP32 paired decode experts vs reference: {verdict}", flush=True)
        print(
            "[measure] unfused sentinel exchange at 32 ranks vs FP32 reference: worst relative "
            f"L2 {worst:.4f}, lowest cosine {lowest:.5f}: "
            f"{'UNFUSED_OK' if not bad_unfused else 'UNFUSED_FAIL ' + str(bad_unfused)}",
            flush=True,
        )
    sys.exit(0 if not bad and close and not bad_unfused else 1)


if __name__ == "__main__":
    with torch.no_grad():
        main()

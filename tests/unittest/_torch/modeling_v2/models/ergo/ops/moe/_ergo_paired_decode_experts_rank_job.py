# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certify the 16-rank cells of `ergo_paired_decode_experts` on four GB300 trays.

Run one MPI rank per GPU over four nodes, as the DEP16 generation worker runs. MASTER_ADDR and
MASTER_PORT name the first node for the process group of the op's reference:

    MASTER_ADDR=<first node> MASTER_PORT=<port> srun --nodes=4 --ntasks=16 --ntasks-per-node=4 \\
        --mpi=pmix --kill-on-bad-exit=1 python _ergo_paired_decode_experts_rank_job.py

Each pair gathers its rows with `ergo_pair_exchange`. Each cell runs the exchange path once:
`ergo_shared_decode_experts`, then the partial return through `ergo_pair_exchange`. Then it runs
the op twice on the same inputs, after it sets the pair partials of both ranks to NaN. Cells
without uniform routes then replay a CUDA graph of the gather and the op eight times. Each replay
has fresh inputs, and no host synchronization separates the replays. The routed rows and the pair
partials that the feed-forward join reads must equal the exchange path bit for bit. The op must
also be within the band of its reference. Not a pytest module.
"""

import sys
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import mxfp8_quantize
from tensorrt_llm._torch.modeling_v2.models.ergo.ergo_mxfp4__sm_103__dep16 import native_ops
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.comm.ergo_pair_exchange import (
    ergo_pair_exchange,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.context_experts import DecodeExperts
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_mxfp4_experts import (
    kernel_scales,
    kernel_weights,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_paired_decode_experts import (
    ergo_paired_decode_experts,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_shared_decode_experts import (
    ergo_shared_decode_experts,
)
from tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard import set_moe_comm_warmup
from tensorrt_llm._utils import mpi_comm, mpi_rank, mpi_world_size
from tensorrt_llm.mapping import Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from _validating import validating  # noqa: E402

# Ergo's rms_norm_eps.
EPS = 1e-12
# The bands of _ergo_shared_decode_experts_rank_job.py, whose launch the op runs.
ROUTED_MAX_REL_L2 = 0.05
ROUTED_MIN_COSINE = 0.998
SHARED_MAX_REL_L2 = 2.0**-8
SHARED_MIN_COSINE = 0.9999
# UE8M0 exponents of the random weights that keep the intermediate values of order one.
FC1_EXPONENT = -8
FC2_EXPONENT = -9
# The experts of ranks 4 to 6 that win every route of a skewed cell.
HOT = slice(64, 104)
REPLAYS = 8


def _experts(seed: int):
    """This rank's 16 experts: checkpoint layout for `reference`, kernel layout for the ops."""
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def mxfp4(rows: int, k: int, exponent: int) -> tuple[torch.Tensor, torch.Tensor]:
        packed = torch.randint(
            0, 256, (16, rows, k // 2), dtype=torch.uint8, device="cuda", generator=gen
        )
        scales = torch.randint(
            126 + exponent,
            129 + exponent,
            (16, rows, k // 32),
            dtype=torch.uint8,
            device="cuda",
            generator=gen,
        )
        return packed, scales

    up, up_s = mxfp4(4096, 8192, FC1_EXPONENT)
    down, down_s = mxfp4(8192, 4096, FC2_EXPONENT)
    norm = 1.0 + 0.2 * torch.randn(16, 8192, device="cuda", generator=gen)
    kernel = (kernel_weights(up), kernel_scales(up_s), kernel_weights(down), kernel_scales(down_s))
    return (up, up_s, down, down_s), kernel, norm


def _routes(gen: torch.Generator, rows: int, routes: str, rank: int) -> torch.Tensor:
    """Distinct top-8 int64 expert IDs of 256 for each row. `no_partner` routes to none of the
    partner's 16 experts and gives the last request, as a padding request, no route."""
    hot = torch.ones(256, device="cuda")
    if routes == "skewed":
        hot[HOT] = 6.0
    scores = torch.rand(rows, 256, device="cuda", generator=gen) * hot
    if routes == "no_partner":
        partner = rank ^ 1
        scores[:, partner * 16 : (partner + 1) * 16] = -1.0
    ids = scores.topk(8, dim=-1).indices
    if routes == "no_partner":
        ids[-9:] = -1
    return ids


class Pair:
    """One rank's inputs, and the exchange path and the op on exchanges of their own."""

    def __init__(
        self,
        exchanged: DecodeExperts,
        paired: DecodeExperts,
        experts: tuple[torch.Tensor, ...],
        up: torch.Tensor,
        down: torch.Tensor,
    ):
        self.exchanged, self.paired = exchanged, paired
        self.experts, self.up, self.down = experts, up, down
        self.timeout = paired.timeout.timeout_ns
        # A captured gather reads this rank's rows from a fixed address.
        self.x = torch.empty(
            DecodeExperts.verify_rows[-1], 8192, device="cuda", dtype=torch.bfloat16
        )

    def fill(self, cell: Cell, step: int) -> tuple[torch.Tensor, ...]:
        """Draw one step's inputs into both exchanges and return them for the reference."""
        rank, rows = self.paired.ep_rank, 9 * cell.spec["requests"]
        gen = torch.Generator(device="cuda").manual_seed(cell.seed_base() + 1000 * step + rank)
        x = torch.randn(rows, 8192, device="cuda", generator=gen).to(torch.bfloat16)
        data, scales = mxfp8_quantize.reference(x, False, 32)
        ids = _routes(gen, rows, cell.spec["routes"], rank)
        weights = torch.rand(rows, 8, device="cuda", generator=gen) + 0.1
        for plan in (self.exchanged, self.paired):
            inputs = plan.inputs(rows)
            inputs[0].copy_(data)
            inputs[1].copy_(scales)
            plan.ids[:rows].copy_(ids)
            plan.weights[:rows].copy_(weights)
        self.x[:rows].copy_(torch.randn(rows, 8192, device="cuda", generator=gen))
        return data, scales, ids, weights

    def gather(self, plan: DecodeExperts, rows: int) -> None:
        pair, index = plan.pair, plan.ep_rank % 2
        mine = slice(index * rows, (index + 1) * rows)
        ergo_pair_exchange(
            self.x[:rows],
            self.x[:rows],
            pair.rows[mine],
            pair.peer_rows[mine],
            pair.counters,
            pair.peer_counters,
            self.timeout,
        )

    def exchange_path(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The step without the pair return: the launch, then the return of the partner's rows."""
        plan = self.exchanged
        pair, index = plan.pair, plan.ep_rank % 2
        self.gather(plan, rows)
        with validating(ergo_shared_decode_experts):
            routed, partial = ergo_shared_decode_experts(
                plan.inputs(rows),
                plan.ids[:rows],
                plan.weights[:rows],
                *self.experts,
                EPS,
                pair.rows[: 2 * rows],
                self.up,
                self.down,
                exchange=plan,
            )
        mine = slice(index * rows, (index + 1) * rows)
        theirs = slice((1 - index) * rows, (2 - index) * rows)
        received = pair.partials[: 2 * rows]
        ergo_pair_exchange(
            partial[mine],
            partial[theirs],
            received[mine],
            pair.peer_partials[mine],
            pair.counters,
            pair.peer_counters,
            self.timeout,
        )
        return routed, received.view(2, rows, -1)

    def op(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        plan = self.paired
        self.gather(plan, rows)
        return ergo_paired_decode_experts(
            plan.inputs(rows),
            plan.ids[:rows],
            plan.weights[:rows],
            *self.experts,
            EPS,
            plan.pair.rows[: 2 * rows],
            self.up,
            self.down,
            exchange=plan,
        )


def _poison(plan: DecodeExperts) -> None:
    """Fill both ranks' pair partials with NaN before the op or its reference stores into them."""
    torch.cuda.synchronize()
    plan.pair.partials.view(torch.int16).fill_(-1)
    torch.cuda.synchronize()
    mpi_comm().Barrier()


def _bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return bool(torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)))


def _band(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    """Relative L2 error and the lowest row cosine against the reference."""
    out, ref = out.double(), ref.double()
    rel = ((out - ref).norm() / ref.norm()).item()
    cos = torch.nn.functional.cosine_similarity(out, ref, dim=-1).min().item()
    return rel, cos


def main() -> None:
    rank = mpi_rank()
    assert mpi_world_size() == 16 and native_ops is not None
    device = torch.device("cuda", rank % 4)
    torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl",
        init_method="env://",
        rank=rank,
        world_size=16,
        device_id=device,
        timeout=timedelta(minutes=10),
    )
    mapping = Mapping(
        world_size=16,
        rank=rank,
        tp_size=16,
        moe_ep_size=16,
        moe_tp_size=1,
        enable_attention_dp=True,
        gpus_per_node=4,
    )
    layout = native_ops.paired_decode_expert_layout()
    assert native_ops.shared_decode_expert_layout() == layout
    set_moe_comm_warmup(True)
    exchanged = DecodeExperts.prepare(mapping, lambda: (layout, native_ops.shared_decode_experts))
    paired = DecodeExperts.prepare(mapping, lambda: (layout, native_ops.paired_decode_experts))
    set_moe_comm_warmup(False)
    assert exchanged is not None and paired is not None
    checkpoint, kernel, norm = _experts(1000 + rank)
    # This rank's [out, in] half of its pair's shared expert.
    gen = torch.Generator(device="cuda").manual_seed(5 + rank)
    up = (torch.randn(4096, 8192, device="cuda", generator=gen) * 8192**-0.5).to(torch.bfloat16)
    down = (torch.randn(8192, 4096, device="cuda", generator=gen) * 4096**-0.5).to(torch.bfloat16)
    step = Pair(exchanged, paired, (*kernel, norm), up, down)
    # The 32-rank cells run on eight trays, in the DEP32 rank jobs.
    cells = [c for c in ergo_paired_decode_experts.CELLS if c.spec.get("ranks", 16) == 16]
    checks: list[list[tuple[bool, bool]]] = [[] for _ in cells]
    bands = []
    for i, cell in enumerate(cells):
        rows = 9 * cell.spec["requests"]
        data, scales, ids, weights = step.fill(cell, 0)
        # Holding the exchange path's routed rows keeps the op's output out of their allocation.
        routed, shared = step.exchange_path(rows)
        for _ in range(2):
            _poison(paired)
            with validating(ergo_paired_decode_experts):
                out, partials = step.op(rows)
            torch.cuda.synchronize()
            finite = bool(torch.isfinite(partials.float()).all())
            checks[i].append((_bits(out, routed) and _bits(partials, shared), finite))
        # The reference stores into the same pair partials of both ranks.
        partials = partials.clone()
        _poison(paired)
        ref_routed, ref_shared = ergo_paired_decode_experts.reference(
            (data, scales),
            ids,
            weights,
            *checkpoint,
            norm,
            EPS,
            paired.pair.rows[: 2 * rows],
            up,
            down,
            exchange=paired,
        )
        torch.cuda.synchronize()
        mpi_comm().Barrier()
        # A padding request has no route, so its routed rows are zero in both.
        valid = rows - 9 if cell.spec["routes"] == "no_partner" else rows
        bands.append(
            (
                *_band(out[:valid], ref_routed[:valid]),
                *_band(partials.flatten(0, 1), ref_shared.flatten(0, 1)),
            )
        )
        if cell.spec["routes"] == "uniform":
            continue
        # Replays without host synchronization: each gather writes the partner's rows right after
        # its launch.
        for _ in range(2):
            step.op(rows)
        torch.cuda.synchronize()
        mpi_comm().Barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_out, g_partials = step.op(rows)
        kept = []
        for k in range(REPLAYS):
            step.fill(cell, 1 + k)
            graph.replay()
            kept.append((g_out.clone(), g_partials.clone()))
        torch.cuda.synchronize()
        mpi_comm().Barrier()
        for k, (out, partials) in enumerate(kept):
            step.fill(cell, 1 + k)
            ref_out, ref_partials = step.exchange_path(rows)
            torch.cuda.synchronize()
            finite = bool(torch.isfinite(partials.float()).all())
            checks[i].append((_bits(out, ref_out) and _bits(partials, ref_partials), finite))
        del graph, g_out, g_partials
    everyone = mpi_comm().allgather((checks, bands))
    dist.destroy_process_group()
    ok = True
    for i, cell in enumerate(cells):
        results = [c for ranks, _ in everyone for c in ranks[i]]
        equal = all(same and finite for same, finite in results)
        routed_rel = max(b[i][0] for _, b in everyone)
        routed_cos = min(b[i][1] for _, b in everyone)
        shared_rel = max(b[i][2] for _, b in everyone)
        shared_cos = min(b[i][3] for _, b in everyone)
        ok &= (
            equal
            and routed_rel < ROUTED_MAX_REL_L2
            and routed_cos > ROUTED_MIN_COSINE
            and shared_rel < SHARED_MAX_REL_L2
            and shared_cos > SHARED_MIN_COSINE
        )
        if rank == 0:
            print(
                f"[measure] {cell.why}: {len(results)} checks equal to the exchange path and "
                f"finite {equal}, routed relative L2 {routed_rel:.4f} lowest cosine "
                f"{routed_cos:.5f}, shared relative L2 {shared_rel:.6f} lowest cosine "
                f"{shared_cos:.7f}",
                flush=True,
            )
    if rank == 0:
        print(f"[measure] {'PAIR_RETURN_OK' if ok else 'PAIR_RETURN_FAIL'}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    with torch.no_grad():
        main()

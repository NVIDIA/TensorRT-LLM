# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check DEP8 context steps above one native expert launch on two GB300 trays.

Run one MPI rank per GPU over two nodes, as the DEP8 context worker runs:

    srun --nodes=2 --ntasks=8 --ntasks-per-node=4 --mpi=pmix --kill-on-bad-exit=1 \\
        python _ergo_context_expert_rounds_rank_job.py

A step whose busiest rank holds more than 8,192 rows runs each MoE layer as several launches of
`ergo_shared_context_experts` (`ContextExperts.rounds` and `spans`). Every rank feeds the same
MXFP8 rows, routes, weights and BF16 shared-expert input through those launches and through
another split (the first 8,192 rows, then the rest). The kept routed and shared rows must be
equal bit for bit. Not a pytest module.
"""

import sys
from pathlib import Path

import torch

from tensorrt_llm._torch.modeling_v2.models.ergo.ergo_mxfp4__sm_103__dep8 import native_ops
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.context_experts import ContextExperts
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_shared_context_experts import (
    ergo_shared_context_experts,
)
from tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard import set_moe_comm_warmup
from tensorrt_llm._utils import mpi_comm, mpi_rank, mpi_world_size
from tensorrt_llm.mapping import Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from _validating import validating  # noqa: E402

LIMIT = ContextExperts.max_num_tokens_per_rank
EPS = 1e-12
# Full 16K ranks; uneven ranks with one-row and few-row ranks (dummy launches); 12K ranks.
ROWS = [
    (16384,) * 8,
    (16384, 1, 9000, 8193, 12288, 2, 3, 16383),
    (12288,) * 8,
]


def _experts(seed: int) -> list[torch.Tensor]:
    """This rank's 32 experts in the kernel layout, and their norm scales."""
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def u8(*shape: int, low: int = 0, high: int = 256) -> torch.Tensor:
        return torch.randint(low, high, shape, dtype=torch.uint8, device="cuda", generator=gen)

    return [
        u8(32, 4096, 4096),
        u8(32, 4096, 256, low=118, high=122),
        u8(32, 8192, 2048),
        u8(32, 8192, 128, low=118, high=122),
        0.5 + torch.rand(32, 8192, device="cuda", generator=gen),
    ]


def _routes(case: int, rank: int, rows: int) -> torch.Tensor:
    """Top-8 over 256 experts; case 0 is skewed towards 40 experts, case 1 is uniform."""
    gen = torch.Generator(device="cuda").manual_seed(100 * case + rank)
    hot = torch.ones(256, device="cuda")
    if case == 0:
        hot[64:104] = 6.0
    scores = torch.rand(rows, 256, device="cuda", generator=gen) * hot
    return scores.topk(8, dim=-1).indices.to(torch.int32)


def _fixed_split(counts: list[int], rank: int) -> tuple[list[list[int]], list[tuple[slice, int]]]:
    """The reference split: rows [0, 8192), then the rest; an empty part resends the last row."""
    rows = counts[rank]
    rounds = [[min(c, LIMIT) for c in counts], [max(1, c - LIMIT) for c in counts]]
    first = min(rows, LIMIT)
    rest = rows - first
    tail = slice(LIMIT, rows) if rest else slice(rows - 1, rows)
    return rounds, [(slice(0, first), first), (tail, rest)]


def _run(plan, experts, rounds, spans, inputs) -> torch.Tensor:
    """Launch each part from the plan's own slots and keep the outputs of this rank's rows: the
    routed rows, then the shared rows."""
    data, scales, ids, weights, x, up, down = inputs
    routed, shared = [], []
    for (span, kept), counts in zip(spans, rounds, strict=True):
        part = plan.inputs(span.stop - span.start)
        part[0].copy_(data[span])
        part[1].copy_(scales[span.start * 256 : span.stop * 256])
        with validating(ergo_shared_context_experts):
            out, shared_out = ergo_shared_context_experts(
                part,
                ids[span],
                weights[span],
                *experts,
                EPS,
                x[span],
                up,
                down,
                exchange=plan,
                exchange_rows=counts,
            )
        if kept:
            routed.append(out)
            shared.append(shared_out)
    return torch.cat(routed + shared).view(torch.int16)


def main() -> None:
    rank = mpi_rank()
    assert mpi_world_size() == 8 and native_ops is not None
    torch.cuda.set_device(rank % 4)
    mapping = Mapping(
        world_size=8,
        rank=rank,
        tp_size=8,
        moe_ep_size=8,
        moe_tp_size=1,
        enable_attention_dp=True,
        gpus_per_node=4,
    )
    set_moe_comm_warmup(True)
    plan = ContextExperts.prepare(
        mapping,
        lambda: (native_ops.shared_context_expert_layout(), native_ops.shared_context_experts),
    )
    set_moe_comm_warmup(False)
    assert plan is not None
    results = []
    for case in range(2):
        experts = _experts(1000 * case + rank)
        gen = torch.Generator(device="cuda").manual_seed(5 + case)
        up, down = (
            (torch.randn(8192, 8192, device="cuda", generator=gen) * 8192**-0.5).to(torch.bfloat16)
            for _ in range(2)
        )
        for counts in ROWS:
            rows = counts[rank]
            gen = torch.Generator(device="cuda").manual_seed(7 + 10 * case + rank)
            raw = torch.randint(
                0, 256, (rows, 8192), dtype=torch.uint8, device="cuda", generator=gen
            )
            # E4M3 codes without NaN.
            data = ((raw & 0x80) | (raw & 0x3F)).view(torch.float8_e4m3fn)
            scales = torch.randint(
                120, 128, (rows * 256,), dtype=torch.uint8, device="cuda", generator=gen
            )
            ids = _routes(case, rank, rows)
            weights = torch.rand(rows, 8, device="cuda", generator=gen)
            x = torch.randn(rows, 8192, device="cuda", generator=gen).to(torch.bfloat16)
            inputs = (data, scales, ids, weights, x, up, down)
            rounds = ContextExperts.rounds(list(counts))
            got = _run(plan, experts, rounds, plan.spans(rows, rounds), inputs)
            want = _run(plan, experts, *_fixed_split(list(counts), rank), inputs)
            torch.cuda.synchronize()
            equal = got.shape == (2 * rows, 8192) and torch.equal(got, want)
            finite = bool(torch.isfinite(got.view(torch.bfloat16).float()).all())
            results.append(equal and finite)
    ok = all(all(ranks) for ranks in mpi_comm().allgather(results))
    if rank == 0:
        print(
            "[measure] shared context experts in near-equal launches vs a fixed split, "
            f"2 routes x 3 row sets x 8 ranks: routed and shared rows bitwise equal {ok}"
        )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    with torch.no_grad():
        main()

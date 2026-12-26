# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the DEP8 context expert placement on two GB300 trays.

Run one MPI rank per GPU over two nodes, as the DEP8 context worker runs:

    srun --nodes=2 --ntasks=8 --ntasks-per-node=4 --mpi=pmix --kill-on-bad-exit=1 \\
        python _ergo_expert_placement_rank_job.py

Every rank runs the native context-expert kernel on skewed routes, rebalances the placement
from those routes, and checks that the moved experts give the same output bit for bit and
that the busiest rank's routed load dropped. Not a pytest module.
"""

import sys

import numpy as np
import torch

from tensorrt_llm._torch.modeling_v2.models.ergo.ergo_mxfp4__sm_103__dep8 import native_ops
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.comm.ergo_collective_join import ExpertShard
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.context_experts import ContextExperts
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.expert_placement import ExpertPlacement
from tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard import set_moe_comm_warmup
from tensorrt_llm._utils import mpi_comm, mpi_rank, mpi_world_size
from tensorrt_llm.mapping import Mapping

ROWS = 8192
LAYERS = 2


def _experts(seed: int) -> ExpertShard:
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def u8(*shape: int, low: int = 0, high: int = 256) -> torch.Tensor:
        return torch.randint(low, high, shape, dtype=torch.uint8, device="cuda", generator=gen)

    norm = 0.5 + torch.rand(32, 8192, device="cuda", generator=gen)
    return ExpertShard(
        u8(32, 4096, 4096),
        u8(32, 4096, 256, low=118, high=122),
        u8(32, 8192, 2048),
        u8(32, 8192, 128, low=118, high=122),
        norm,
    )


def _routes(layer: int, rank: int) -> torch.Tensor:
    """Top-8 over 256 experts with popularity skewed towards a few ranks."""
    gen = torch.Generator(device="cuda").manual_seed(100 * layer + rank)
    hot = torch.ones(256, device="cuda")
    hot[(layer * 64) % 256 : (layer * 64) % 256 + 40] = 6.0
    scores = torch.rand(ROWS, 256, device="cuda", generator=gen) * hot
    return scores.topk(8, dim=-1).indices.to(torch.int32)


def _busiest(routes: list[torch.Tensor], slot_of: torch.Tensor) -> int:
    loads = np.zeros(8, dtype=np.int64)
    for r in routes:
        slots = slot_of.index_select(0, r.view(-1)).cpu().numpy()
        loads += np.bincount(slots // 32, minlength=8)
    return int(loads.max())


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
    layout = native_ops.packed_norm_context_expert_layout()
    set_moe_comm_warmup(True)
    plan = ContextExperts.prepare(mapping, lambda: (layout, native_ops.packed_norm_context_experts))
    set_moe_comm_warmup(False)
    assert plan is not None
    # Decoder layer 0 is dense; the routed layers follow it.
    experts = {layer + 1: _experts(1000 * layer + rank) for layer in range(LAYERS)}
    placement = ExpertPlacement(plan, experts, ROWS)
    gen = torch.Generator(device="cuda").manual_seed(7 + rank)
    raw = torch.randint(0, 256, (ROWS, 8192), dtype=torch.uint8, device="cuda", generator=gen)
    plan.data.view(torch.uint8).copy_((raw & 0x80) | (raw & 0x3F))
    plan.scales.fill_(127)
    weights = torch.rand(ROWS, 8, device="cuda", generator=gen)
    timeout = plan.timeout.timeout_ns // 1_000_000_000
    routes = {layer: _routes(layer, rank) for layer in range(LAYERS)}
    all_routes = {layer: mpi_comm().allgather(routes[layer].cpu()) for layer in range(LAYERS)}

    def run(layer: int) -> torch.Tensor:
        plan.ids.copy_(placement.route(layer + 1, routes[layer], True))
        plan.weights.copy_(weights)
        e = experts[layer + 1]
        out = plan.launch(
            plan.peer_buffers,
            plan.ep_rank,
            e.fc1_w,
            e.fc1_s,
            e.fc2_w,
            e.fc2_s,
            e.norm,
            ROWS,
            1e-6,
            timeout,
        )
        torch.cuda.synchronize()
        return out

    def busiest() -> list[int]:
        return [
            _busiest([r.cuda() for r in all_routes[layer]], placement.slot_of[layer])
            for layer in range(LAYERS)
        ]

    before = [run(layer) for layer in range(LAYERS)]
    peak = busiest()
    placement.rebalance()
    after = [run(layer) for layer in range(LAYERS)]
    placed = busiest()
    for layer in range(LAYERS):
        assert placed[layer] < 0.9 * peak[layer], (layer, peak[layer], placed[layer])
        assert torch.equal(after[layer].view(torch.int16), before[layer].view(torch.int16)), layer
    ok = all(mpi_comm().allgather(True))
    if rank == 0:
        print(f"busiest-rank routes {peak} -> {placed}, {placement.moved} experts moved")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    with torch.no_grad():
        main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one-sided MoE all-to-all under own-size attention-DP graphs (``TLLM_ADP_OWN_GRAPH``).

Own-size graphs send each rank's real rows only, with the receive layout fixed at a size
every rank agrees on (``pyexecutor/adp_own_graph.py``). A real token's combined output must
not depend on that: for every rank's real rows these runs give the same bits,

* A: eager, real counts, layout = the largest real count (what an eager step runs);
* D: eager, every rank padded to the largest count with dummy rows (the default graphs);
* B: eager, real counts, a larger layout;
* C: a CUDA graph per rank captured at its own count and the larger layout, replayed on
  new inputs (checked against B on the same inputs).

The expert is a per-row function (each received row is scaled by its local experts' ids and
routing weights in slot order), so any difference would come from the transport.
"""

import pickle
import sys
import traceback

import cloudpickle
import pytest
import torch
from mpi4py import MPI

import tensorrt_llm as tllm
from tensorrt_llm._mnnvl_utils import MnnvlMemory
from tensorrt_llm._torch.moe.fused_moe.communication.moe_alltoall import MoeAlltoAll
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

TOKENS_PER_REQUEST = 8
HIDDEN = 1024
NUM_EXPERTS = 64
TOP_K = 8
INVALID = -1


def _inputs(num_tokens, rank, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed * 131 + rank)
    experts = torch.randint(
        0, NUM_EXPERTS, (num_tokens, TOP_K), dtype=torch.int32, device="cuda", generator=generator
    )
    hidden = torch.randn(
        num_tokens, HIDDEN, dtype=torch.bfloat16, device="cuda", generator=generator
    )
    weights = torch.rand(
        num_tokens, TOP_K, dtype=torch.bfloat16, device="cuda", generator=generator
    )
    return experts, hidden, weights


def _expert(hidden, slots, weights, rank, ep_size):
    """Per-row stand-in for the experts: row r -> sum over its local slots, in slot order."""
    per_rank = NUM_EXPERTS // ep_size
    low = rank * per_rank
    acc = torch.zeros(hidden.shape, dtype=torch.float32, device=hidden.device)
    x = hidden.float()
    for k in range(slots.shape[1]):
        expert = slots[:, k]
        local = (expert >= low) & (expert < low + per_rank)
        scale = (expert - low + 1).float() * weights[:, k].float()
        acc += torch.where(local[:, None], x * scale[:, None], torch.zeros_like(x))
    return acc.to(torch.bfloat16)


def _round(a2a, experts, hidden, weights, layout, rank, ep_size):
    recv = a2a.dispatch(
        experts,
        [hidden, experts, weights],
        layout,
        invalid_token_expert_id=INVALID,
        expert_id_payload_index=1,
    )
    h, s, w = recv[0], recv[1], recv[2]
    out = _expert(
        h.view(ep_size * layout, HIDDEN),
        s.view(ep_size * layout, TOP_K),
        w.view(ep_size * layout, TOP_K),
        rank,
        ep_size,
    )
    return a2a.combine(out.view(ep_size, layout, HIDDEN), layout)


def _worker(ep_size, requests, layout_requests):
    rank = tllm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        counts = [r * TOKENS_PER_REQUEST for r in requests]
        own = counts[rank]
        top = max(counts)
        layout = layout_requests * TOKENS_PER_REQUEST
        mapping = Mapping(rank=rank, tp_size=ep_size, moe_ep_size=ep_size, world_size=ep_size)
        a2a = MoeAlltoAll(
            mapping=mapping,
            max_num_tokens=max(layout, top),
            top_k=TOP_K,
            num_slots=NUM_EXPERTS,
            workspace_size_per_rank=256 * 1024 * 1024,
        )
        experts, hidden, weights = _inputs(own, rank, seed=1)

        a = _round(a2a, experts, hidden, weights, top, rank, ep_size).clone()

        pad_experts, pad_hidden, pad_weights = _inputs(top - own, rank, seed=7)
        d = _round(
            a2a,
            torch.cat([experts, pad_experts]),
            torch.cat([hidden, pad_hidden]),
            torch.cat([weights, pad_weights]),
            top,
            rank,
            ep_size,
        )[:own].clone()

        b = _round(a2a, experts, hidden, weights, layout, rank, ep_size).clone()

        static = [experts.clone(), hidden.clone(), weights.clone()]
        _round(a2a, *static, layout, rank, ep_size)  # warm-up before capture
        torch.cuda.synchronize()
        MPI.COMM_WORLD.Barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_out = _round(a2a, *static, layout, rank, ep_size)
        torch.cuda.synchronize()
        MPI.COMM_WORLD.Barrier()
        replays = []
        for seed in (11, 12):
            fresh = _inputs(own, rank, seed=seed)
            for buffer, value in zip(static, fresh):
                buffer.copy_(value)
            graph.replay()
            torch.cuda.synchronize()
            replayed = graph_out.clone()
            eager = _round(a2a, *fresh, layout, rank, ep_size).clone()
            replays.append((replayed.cpu(), eager.cpu()))
        return a.cpu(), d.cpu(), b.cpu(), replays
    except Exception:
        traceback.print_exc()
        raise


@pytest.mark.threadleak(enabled=False)
@pytest.mark.parametrize(
    "mpi_pool_executor,requests,layout_requests",
    [
        (4, [1, 32, 5, 17], 32),
        (4, [32, 32, 32, 32], 32),
        (4, [1, 1, 1, 1], 32),
        (4, [26, 24, 28, 27], 32),
        (4, [26, 24, 28, 27], 28),
        (4, [3, 7, 2, 8], 8),
        (2, [19, 4], 32),
    ],
    indirect=["mpi_pool_executor"],
)
def test_real_rows_are_bitwise_independent_of_pads_and_layout(
    mpi_pool_executor, requests, layout_requests
):
    try:
        MnnvlMemory.initialize()
        assert MnnvlMemory.supports_mnnvl()
    except Exception:
        pytest.skip("MNNVL not supported on this system")
    ep_size = mpi_pool_executor.num_workers
    if ep_size > torch.cuda.device_count():
        pytest.skip(f"needs {ep_size} GPUs")
    assert len(requests) == ep_size
    results = list(
        mpi_pool_executor.map(_worker, *zip(*[(ep_size, requests, layout_requests)] * ep_size))
    )
    for rank, (a, d, b, replays) in enumerate(results):
        assert a.shape[0] == requests[rank] * TOKENS_PER_REQUEST
        assert torch.equal(a, d), f"rank {rank}: padded run differs from the real-count run"
        assert torch.equal(a, b), f"rank {rank}: the larger layout changes real rows"
        for replayed, eager in replays:
            assert torch.equal(replayed, eager), f"rank {rank}: graph replay differs from eager"
        assert not torch.equal(replays[0][0], replays[1][0]), "replay did not see new inputs"

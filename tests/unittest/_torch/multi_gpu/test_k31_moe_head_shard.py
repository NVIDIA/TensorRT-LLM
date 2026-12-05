# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 sharded MoE head for 33 to 96 rows (``modules/kimi_k31_moe_head_shard``) against the replicated head.

Every rank of the TP group builds the engine MNNVL all-reduce workspace, whose Lamport buffers the head's gather
uses, and runs the sharded head on its slice of the head weight:

* the gathered router logits and routed latent must equal the replicated head's (``dsv3_router_gemm_op`` and
  ``dsv3_fused_a_gemm_op``, the ops the model runs at these rows) bit for bit on every rank, for random inputs at
  two scales, rows of one repeated token, large spikes, exact cancellation (K's second half repeats the first with
  the weight's sign flipped, so every output is the summation order's own rounding) and all-zero rows;
* the routed variant (routing and MXFP8 quantization folded into the all-gather) must give the bits of the sharded
  head followed by ``k31_moe_prologue`` with the runner's weights, for three correction biases (with the zero bias
  every score of an all-zero row ties, so routing takes its exact top-k fallback; that case has no other
  reference), and the same bytes on every rank;
* against what the model runs today (the routing tail ``k3_route_tail.run_k3_route_runner`` on the replicated head),
  for the two random inputs and the two non-zero biases: the same experts in the same order, the same MXFP8 bytes,
  and the routing weights of the TRTLLM-Gen runner's own arithmetic: FP32, with the sigmoid recovered as
  ``(sigmoid + bias) - bias``, so within 2^-7 relative of today's (one BF16 step at the bottom of a binade) plus
  that round trip's error (half an FP32 step of the biased score, over the top-16 total);
* a CUDA graph of several calls replayed on new inputs must return what eager calls return.
"""

import os
import pickle
import sys
import traceback

import cloudpickle
import pytest
import torch
from mpi4py import MPI
from utils.util import skip_pre_blackwell

from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(
    cloudpickle.dumps,
    cloudpickle.loads,
    pickle.HIGHEST_PROTOCOL,
)

pytestmark = pytest.mark.threadleak(enabled=False)

HIDDEN, ROUTER, LATENT = 7168, 896, 3584
# First and last row of each K split of the replicated head, and the row counts of decode steps of 6 to 16 requests.
ROWS = (33, 36, 48, 49, 60, 64, 65, 72, 96)


def _trt():
    """``torch.ops.trtllm``, looked up by name: an attribute named ``ops`` in a function cloudpickle
    ships by value would make it pickle the ``torch.ops`` object."""
    return getattr(getattr(torch, "ops"), "trtllm")


def _battery(rows: int, seed: int):
    """``(x, head weight)`` pairs, identical on every rank."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    weight = (torch.randn(ROUTER + LATENT, HIDDEN, generator=gen, device="cuda") * 0.02).to(
        torch.bfloat16
    )
    cancel = weight.clone()
    cancel[:, HIDDEN // 2 :] = -cancel[:, : HIDDEN // 2]
    pairs = [
        ((torch.randn(rows, HIDDEN, generator=gen, device="cuda") * s).to(torch.bfloat16), weight)
        for s in (0.5, 4.0)
    ]
    one = (torch.randn(1, HIDDEN, generator=gen, device="cuda") * 0.5).to(torch.bfloat16)
    pairs.append((one.repeat(rows, 1), weight))
    spikes = torch.randn(rows, HIDDEN, generator=gen, device="cuda") * 0.01
    spikes[:, ::97] = 30.0
    pairs.append((spikes.to(torch.bfloat16), weight))
    for _ in range(2):
        x = torch.randn(rows, HIDDEN, generator=gen, device="cuda").to(torch.bfloat16)
        x[:, HIDDEN // 2 :] = x[:, : HIDDEN // 2]
        pairs.append((x, cancel))
    pairs.append((torch.zeros(rows, HIDDEN, dtype=torch.bfloat16, device="cuda"), weight))
    return pairs


def _replicated(x, weight):
    """The replicated head, with ``-0.0`` logits and latent pair words ``0x80000000`` as ``+0.0`` (the Lamport
    sentinel's bit pattern; the values compare equal)."""
    logits = _trt().dsv3_router_gemm_op(x, weight[:ROUTER].t(), bias=None, out_dtype=torch.float32)
    latent = _trt().dsv3_fused_a_gemm_op(x, weight[ROUTER:].t(), None, None).contiguous()
    logits = torch.where((logits == 0) & torch.signbit(logits), torch.zeros_like(logits), logits)
    words = latent.view(torch.int32)
    latent = torch.where(words == -(2**31), torch.zeros_like(words), words).view(torch.bfloat16)
    return logits, latent


def _differ(a, b) -> int:
    """Differing bytes of two tuples of tensors."""
    return sum(
        int((u.contiguous().view(torch.uint8) != v.contiguous().view(torch.uint8)).sum())
        for u, v in zip(a, b)
    )


def _blob(tensors) -> bytes:
    return (
        torch.cat([t.contiguous().view(torch.uint8).reshape(-1) for t in tensors])
        .cpu()
        .numpy()
        .tobytes()
    )


def _run_rank(world_size):
    os.environ["TLLM_TEST_MNNVL"] = "1"
    os.environ["TRTLLM_FORCE_MNNVL_AR"] = "1"
    from tensorrt_llm._torch.distributed.ops import get_or_scale_allreduce_mnnvl_workspace
    from tensorrt_llm._torch.kernels.blackwell import k3_lamport_ar
    from tensorrt_llm._torch.modules import kimi_k31_moe_head_shard as head
    from tensorrt_llm._torch.moe.kernels.blackwell import k3_route_tail
    from tensorrt_llm._torch.moe.kernels.blackwell.k31_moe_prologue import k31_moe_prologue
    from tensorrt_llm.mapping import Mapping

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    gpus_per_node = torch.cuda.device_count()
    torch.cuda.set_device(rank % gpus_per_node)
    try:
        assert all(head.shard_serves(rows, world_size) for rows in ROWS)
        mapping = Mapping(
            world_size=world_size, tp_size=world_size, rank=rank, gpus_per_node=gpus_per_node
        )
        # The group's engine all-reduce workspace, grown for the largest all-gather before any call.
        width = 2 * head.gather_bytes(1, world_size) // (4 * world_size)
        need = k3_lamport_ar.required_bytes(max(ROWS), width, world_size, True)
        raw = get_or_scale_allreduce_mnnvl_workspace(
            mapping, torch.bfloat16, buffer_size_bytes=need
        )
        ws = k3_lamport_ar.LamportWorkspace.from_mnnvl(raw, world_size, rank)
        gen = torch.Generator(device="cuda").manual_seed(5)
        biases = [torch.zeros(ROUTER, device="cuda")] + [
            torch.randn(ROUTER, generator=gen, device="cuda") * s for s in (0.05, 2.0)
        ]
        bad = {}
        weight_steps = weights_seen = 0

        def count(check, rows, n):
            if n:
                key = f"{check} at {rows} rows"
                bad[key] = bad.get(key, 0) + int(n)

        # The model's form of the weights: the two projections as parameters, sliced outside inference mode (the
        # model compiles the kernels at load).
        _, weight = _battery(33, 1033)[0]
        param_rows = head.rank_rows(
            torch.nn.Parameter(weight[ROUTER:].contiguous()),
            torch.nn.Parameter(weight[:ROUTER].contiguous()),
            rank,
            world_size,
        )
        assert not any(w.requires_grad for w in param_rows)

        with torch.inference_mode():
            for rows in ROWS:
                for i, (x, weight) in enumerate(_battery(rows, 1000 + rows)):
                    rows_w = head.shard_views(weight, rank, world_size)
                    assert head.check_inputs(x, *rows_w, world_size, biases[1]) is None
                    logits, latent = head.k31_moe_head_shard(x, *rows_w, world_size, ws)
                    torch.cuda.synchronize()
                    ref = _replicated(x, weight)
                    count("head vs replicated", rows, _differ((logits, latent), ref))
                    for b, bias in enumerate(biases):
                        unfused = k31_moe_prologue(logits, bias, 1.0, latent, True)
                        out = head.k31_moe_head_shard_routed(x, *rows_w, bias, world_size, ws)
                        torch.cuda.synchronize()
                        count("routed vs prologue", rows, _differ(out, unfused))
                        if i == 0:
                            blob = _blob(out)
                            others = comm.allgather(blob)
                            count("ranks differ", rows, sum(other != blob for other in others))
                        if i < 2 and b > 0:
                            # What the model runs today on the replicated head: the routing tail (weights rounded
                            # once from FP64 up to 64 rows, the cast of noaux_tc's FP32 weights above) with the
                            # MXFP8 quantization of the routed latent.
                            now = k3_route_tail.run_k3_route_runner(
                                ref[0],
                                rows,
                                bias,
                                1.0,
                                0,
                                ROUTER // 2,
                                ROUTER,
                                16,
                                rows <= 64,
                                ref[1],
                            )
                            torch.cuda.synchronize()
                            count("experts vs routing tail", rows, (out[0] != now[0]).sum())
                            count("MXFP8 vs routing tail", rows, _differ(out[2:], now[3]))
                            a, r = out[1].float(), now[1].float()
                            # (sigmoid + bias) - bias in FP32: each of the 16 sigmoids, and so their total, is
                            # off by at most half an FP32 step of the biased score.
                            total = (
                                torch.sigmoid(ref[0]).gather(1, now[0].long()).sum(1, keepdim=True)
                            )
                            slack = 17 * 2**-24 * (1 + float(bias.abs().max())) / total
                            far = ((a - r).abs() > r.abs() * 2**-7 + slack).sum()
                            count("weights vs routing tail", rows, far)
                            weight_steps += int(
                                (out[1].view(torch.int16) != now[1].view(torch.int16)).sum()
                            )
                            weights_seen += a.numel()

            # One CUDA graph with several calls (every Lamport buffer of the workspace), replayed on new inputs.
            # The model's form: views of the two projection weights instead of a stacked head weight.
            rows_w = param_rows
            bias = biases[1]
            for rows in (48, 60, 72):
                xs = [_battery(rows, 2000 + i)[0][0] for i in range(4)]
                for x in xs:
                    head.k31_moe_head_shard_routed(x, *rows_w, bias, world_size, ws)
                torch.cuda.synchronize()
                comm.Barrier()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    results = [
                        head.k31_moe_head_shard_routed(x, *rows_w, bias, world_size, ws) for x in xs
                    ]
                for rep in range(2):
                    for i, x in enumerate(xs):
                        x.copy_(_battery(rows, 3000 + 10 * rep + i)[0][0])
                    torch.cuda.synchronize()
                    comm.Barrier()
                    graph.replay()
                    torch.cuda.synchronize()
                    for x, got in zip(xs, results):
                        eager = head.k31_moe_head_shard_routed(x, *rows_w, bias, world_size, ws)
                        torch.cuda.synchronize()
                        count("graph replay", rows, _differ(got, eager))
                del graph
                torch.cuda.synchronize()
                comm.Barrier()
        if rank == 0:
            print(
                f"[k31_moe_head_shard] routing weights whose BF16 bits differ from the routing tail's: "
                f"{weight_steps} of {weights_seen}"
            )
        assert comm.allreduce(sum(bad.values())) == 0, f"rank {rank} mismatches: {bad}"
    except Exception:
        traceback.print_exc()
        raise
    return True


def _group(world_size: int):
    """A TP group size, skipped before its worker pool starts where the group cannot run."""
    return pytest.param(
        world_size,
        marks=pytest.mark.skipif(
            torch.cuda.device_count() < world_size
            or torch.cuda.get_device_capability(0) != (10, 3)
            or not MnnvlMemory.supports_mnnvl(),
            reason=f"needs {world_size} SM103 (GB300) GPUs with an MNNVL workspace: the head's K splits are "
            "cuBLAS's there",
        ),
    )


@skip_pre_blackwell
@pytest.mark.parametrize("mpi_pool_executor", [_group(4), _group(8)], indirect=True)
def test_k31_moe_head_shard(mpi_pool_executor):
    world_size = mpi_pool_executor.num_workers
    results = mpi_pool_executor.map(_run_rank, *zip(*[(world_size,)] * world_size))
    for r in results:
        assert r is True

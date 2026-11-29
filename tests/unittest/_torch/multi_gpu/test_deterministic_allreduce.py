# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check NCCL determinism across decode/prefill shapes and graph replays."""

import os
import pickle
import sys
from types import SimpleNamespace

import cloudpickle
import pytest
import torch
from mpi4py import MPI

from tensorrt_llm._torch.distributed import (
    AllReduce,
    AllReduceFusionOp,
    AllReduceParams,
    AllReduceStrategy,
)
from tensorrt_llm._torch.distributed import deterministic as deterministic_ops
from tensorrt_llm._torch.distributed import ops as distributed_ops
from tensorrt_llm._utils import get_sm_version, mpi_rank
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)
pytestmark = [
    pytest.mark.threadleak(enabled=False),
    pytest.mark.skipif(
        get_sm_version() not in (100, 103),
        reason="Deterministic NCCL allreduce is SM100/SM103 only",
    ),
]


@torch.inference_mode()
def run_deterministic_allreduce_rank(world, dtype, fusion_op, with_bias):
    rank = mpi_rank()
    torch.cuda.set_device(rank)
    previous = os.environ.get("FORCE_DETERMINISTIC")
    os.environ["FORCE_DETERMINISTIC"] = "1"
    try:
        generator = torch.Generator().manual_seed(732)
        hidden = 4096
        # Independent rank contributions with cancellation and unequal magnitudes.
        rank_rows = torch.randn(world, hidden, generator=generator).to(dtype)
        rank_rows[0] *= 8
        rank_rows[-1] = -rank_rows[0] + rank_rows[-1] / 8
        reference_sum = rank_rows.double().sum(0).to(dtype).cuda()
        local_row = rank_rows[rank].cuda()
        residual_row = torch.randn(hidden, generator=generator).to(dtype).cuda()
        weight = torch.randn(hidden, generator=generator).to(dtype).cuda()
        bias = (
            torch.randn(hidden, generator=generator).to(dtype).cuda() * 0.01 if with_bias else None
        )
        op = AllReduce(
            Mapping(world_size=world, rank=rank, tp_size=world),
            strategy=AllReduceStrategy.NCCL,
        )

        def params(residual):
            return AllReduceParams(
                fusion_op=fusion_op,
                residual=residual,
                norm_weight=weight,
                bias=bias,
                eps=1e-6,
            )

        def as_tuple(result):
            return result if isinstance(result, tuple) else (result,)

        expected = None
        for tokens in (1, 17, 257, 1025):
            storage = torch.empty(tokens, 2 * hidden, device="cuda", dtype=dtype)
            x = storage[:, ::2]
            x.copy_(local_row)
            residual = residual_row.repeat(tokens, 1)
            actual = as_tuple(op(x, all_reduce_params=params(residual)))
            if expected is None:
                expected = tuple(t[0].clone() for t in actual)
            for value, first in zip(actual, expected, strict=True):
                torch.testing.assert_close(value[-1], first, rtol=0, atol=0)

            # Use FP64 summation as an independent oracle, with explicit stores
            # at the collective, bias and residual boundaries.
            summed = reference_sum
            if fusion_op == AllReduceFusionOp.NONE:
                reference = (summed,)
            else:
                if bias is not None:
                    summed = (summed.double() + bias.double()).to(dtype)
                if fusion_op == AllReduceFusionOp.RESIDUAL_RMS_NORM:
                    summed = (summed.double() + residual_row.double()).to(dtype)
                normalized = summed.double()
                normalized *= torch.rsqrt(normalized.square().mean() + 1e-6)
                normalized = (normalized * weight.double()).to(dtype)
                reference = (
                    (normalized, summed)
                    if fusion_op == AllReduceFusionOp.RESIDUAL_RMS_NORM
                    else (normalized,)
                )
            tolerance = 0.008 if dtype == torch.bfloat16 else 0.001
            if dtype == torch.float32:
                tolerance = 2e-6
            for value, ref in zip(actual, reference, strict=True):
                torch.testing.assert_close(value[-1], ref, rtol=tolerance, atol=tolerance)

        # Chunking the gather bounds the transient buffer; it must not change
        # a single bit, including when the last chunk is a partial one.
        x = local_row.repeat(129, 1)
        whole = as_tuple(op(x, all_reduce_params=params(residual_row.repeat(129, 1))))
        chunked = []
        for chunk_bytes in (4096, 7 * 4096 + 2048):
            monkeypatch_value = deterministic_ops.DETERMINISTIC_ALLREDUCE_CHUNK_BYTES
            deterministic_ops.DETERMINISTIC_ALLREDUCE_CHUNK_BYTES = chunk_bytes
            try:
                chunked.append(
                    as_tuple(op(x, all_reduce_params=params(residual_row.repeat(129, 1))))
                )
            finally:
                deterministic_ops.DETERMINISTIC_ALLREDUCE_CHUNK_BYTES = monkeypatch_value
        for result in chunked:
            for value, ref in zip(result, whole, strict=True):
                torch.testing.assert_close(value, ref, rtol=0, atol=0)

        # Distinct rows: each row of a multi-row call, whole or chunked inside
        # the row, has the bits of the same row reduced alone.
        multi_rows = torch.randn(world, 5, hidden, generator=generator).to(dtype)[rank].cuda()
        multi_residual = torch.randn(5, hidden, generator=generator).to(dtype).cuda()
        together = as_tuple(op(multi_rows, all_reduce_params=params(multi_residual)))
        monkeypatch_value = deterministic_ops.DETERMINISTIC_ALLREDUCE_CHUNK_BYTES
        deterministic_ops.DETERMINISTIC_ALLREDUCE_CHUNK_BYTES = 3 * 4096 + 1024
        try:
            pieces = as_tuple(op(multi_rows, all_reduce_params=params(multi_residual)))
        finally:
            deterministic_ops.DETERMINISTIC_ALLREDUCE_CHUNK_BYTES = monkeypatch_value
        for row in range(5):
            alone = as_tuple(
                op(
                    multi_rows[row : row + 1].contiguous(),
                    all_reduce_params=params(multi_residual[row : row + 1]),
                )
            )
            for value, piece, ref in zip(together, pieces, alone, strict=True):
                torch.testing.assert_close(value[row : row + 1], ref, rtol=0, atol=0)
                torch.testing.assert_close(piece[row : row + 1], ref, rtol=0, atol=0)

        if (
            world == 4
            and fusion_op == AllReduceFusionOp.NONE
            and dtype in (torch.float32, torch.bfloat16)
        ):
            # The documented order, rank by rank in FP32: ((2**25 + 1) - 2**25) + 1
            # is 1. A pairwise order gives 0 and an FP64 sum gives 2.
            contribution = (2.0**25, 1.0, -(2.0**25), 1.0)[rank]
            x = torch.full((3, hidden), contribution, device="cuda", dtype=dtype)
            (ordered,) = as_tuple(op(x, all_reduce_params=params(None)))
            assert torch.equal(ordered, torch.ones_like(ordered))

        x = local_row.repeat(17, 1)
        residual = residual_row.repeat(17, 1)
        op(x, all_reduce_params=params(residual))
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = as_tuple(op(x, all_reduce_params=params(residual)))
        # Replay must consume new buffers, including the fused residual input.
        x.mul_(0.5)
        residual.mul_(0.25)
        graph.replay()
        updated = as_tuple(op(x, all_reduce_params=params(residual)))
        for value, ref in zip(captured, updated, strict=True):
            torch.testing.assert_close(value, ref, rtol=0, atol=0)
        return True
    finally:
        if previous is None:
            os.environ.pop("FORCE_DETERMINISTIC", None)
        else:
            os.environ["FORCE_DETERMINISTIC"] = previous


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Requires four GPUs")
@pytest.mark.parametrize("mpi_pool_executor", [4], indirect=True)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "fusion_op",
    [
        AllReduceFusionOp.NONE,
        AllReduceFusionOp.RMS_NORM,
        AllReduceFusionOp.RESIDUAL_RMS_NORM,
    ],
)
@pytest.mark.parametrize("with_bias", [False, True])
def test_nccl_deterministic_phase_and_graph(mpi_pool_executor, dtype, fusion_op, with_bias):
    world = mpi_pool_executor.num_workers
    results = mpi_pool_executor.map(
        run_deterministic_allreduce_rank,
        *zip(*[(world, dtype, fusion_op, with_bias)] * world),
    )
    assert all(results)


def _dispatch_op(monkeypatch, calls, strategy=AllReduceStrategy.NCCL, **attributes):
    """An AllReduce whose collectives are recorded instead of launched."""
    op = AllReduce.__new__(AllReduce)
    torch.nn.Module.__init__(op)
    op.mapping = SimpleNamespace(tp_size=4, tp_group=[0, 1, 2, 3])
    op.strategy = strategy
    op.workspace = None
    op.symm_mem_allreduce = op.mnnvl_allreduce = op.tp2_allreduce = None
    op._disable_mpi = False
    op._exclude_nccl_symmetric = False
    op.all_reduce_op = lambda **kwargs: calls.append("native") or (kwargs["input"],)
    for name, value in attributes.items():
        setattr(op, name, value)

    def rank_ordered(x, mapping):
        calls.append("rank_ordered")
        return x

    monkeypatch.setattr(deterministic_ops, "allreduce_rank_ordered", rank_ordered)
    return op


@pytest.mark.parametrize(
    "switch, strategy, fusion_op, dtype, expected",
    [
        ("1", AllReduceStrategy.NCCL, AllReduceFusionOp.NONE, torch.bfloat16, "rank_ordered"),
        (None, AllReduceStrategy.NCCL, AllReduceFusionOp.NONE, torch.bfloat16, "native"),
        ("0", AllReduceStrategy.NCCL, AllReduceFusionOp.NONE, torch.bfloat16, "native"),
        (
            "1",
            AllReduceStrategy.NCCL,
            AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_FP8,
            torch.bfloat16,
            "native",
        ),
        ("1", AllReduceStrategy.UB, AllReduceFusionOp.NONE, torch.bfloat16, "native"),
        ("1", AllReduceStrategy.NCCL, AllReduceFusionOp.NONE, torch.float64, "native"),
    ],
    ids=["eligible", "switch_unset", "switch_off", "quantized_fusion", "other_strategy", "fp64"],
)
def test_only_eligible_calls_take_the_rank_ordered_sum(
    monkeypatch, switch, strategy, fusion_op, dtype, expected
):
    if switch is None:
        monkeypatch.delenv("FORCE_DETERMINISTIC", raising=False)
    else:
        monkeypatch.setenv("FORCE_DETERMINISTIC", switch)
    calls = []
    op = _dispatch_op(monkeypatch, calls, strategy=strategy)
    x = torch.ones(3, 64, device="cuda", dtype=dtype)
    residual = torch.ones_like(x) if fusion_op != AllReduceFusionOp.NONE else None
    output = op(x, all_reduce_params=AllReduceParams(fusion_op=fusion_op, residual=residual))
    assert calls == [expected]
    assert torch.equal(output, x)


def test_a_tp_group_without_mpi_keeps_torch_distributed_and_warns(monkeypatch):
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    calls, warnings = [], []
    group = object()
    op = _dispatch_op(monkeypatch, calls, _disable_mpi=True)
    op.mapping = SimpleNamespace(tp_size=4, _tp_group_pg=group, tp_group_pg=group)
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda tensor, group: calls.append(("torch.distributed", group)),
    )
    monkeypatch.setattr(
        distributed_ops.logger, "warning_once", lambda message, key: warnings.append(message)
    )
    x = torch.ones(3, 64, device="cuda", dtype=torch.bfloat16)
    output = op(x)
    assert calls == [("torch.distributed", group)]
    assert torch.equal(output, x) and output is not x
    assert len(warnings) == 1 and "without MPI" in warnings[0]


def test_empty_input_skips_the_collective():
    mapping = Mapping(world_size=4, rank=0, tp_size=4)
    for shape in ((0, 4096), (3, 0)):
        x = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
        output = deterministic_ops.allreduce_rank_ordered(x, mapping)
        assert output.shape == x.shape and output.dtype == x.dtype

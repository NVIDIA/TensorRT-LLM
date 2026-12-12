# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check NCCL determinism across decode/prefill shapes and graph replays."""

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
def run_deterministic_allreduce_rank(
    world, dtype, fusion_op, with_bias, strategy=AllReduceStrategy.NCCL
):
    rank = mpi_rank()
    torch.cuda.set_device(rank)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("FORCE_DETERMINISTIC", "1")
        if strategy == AllReduceStrategy.MNNVL:
            patch.setenv("TRTLLM_FORCE_MNNVL_AR", "1")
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
        mapping = Mapping(world_size=world, rank=rank, tp_size=world)
        op = AllReduce(mapping, strategy=strategy, dtype=dtype)
        nccl_reference = None
        if strategy == AllReduceStrategy.MNNVL:
            assert op.mnnvl_allreduce is not None, "explicit MNNVL workspace was not created"
            op.mnnvl_allreduce.prescale_workspace(1025, hidden)
            nccl_reference = AllReduce(mapping, strategy=AllReduceStrategy.NCCL, dtype=dtype)
            if fusion_op == AllReduceFusionOp.NONE:
                compiled = torch.compile(op, backend="eager", fullgraph=True)
                for offset in (0, rank % 2):
                    x = torch.empty(hidden + offset, dtype=dtype, device="cuda")[offset:].view(
                        1, hidden
                    )
                    x.fill_(rank + 1)
                    assert torch.equal(
                        compiled(x).view(torch.int16), nccl_reference(x).view(torch.int16)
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
            if nccl_reference is not None:
                # Plain and normalized outputs, including each BF16 rounding boundary.
                control = as_tuple(nccl_reference(x, all_reduce_params=params(residual)))
                for value, ref in zip(actual, control, strict=True):
                    assert torch.equal(value.view(torch.int16), ref.view(torch.int16))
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

        # Chunking the collective bounds the transient buffer; it must not change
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


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Requires four GPUs")
@pytest.mark.parametrize("mpi_pool_executor", [4], indirect=True)
@pytest.mark.parametrize("fusion", [AllReduceFusionOp.NONE, AllReduceFusionOp.RESIDUAL_RMS_NORM])
def test_explicit_mnnvl_deterministic_phase_and_graph(mpi_pool_executor, fusion):
    world = mpi_pool_executor.num_workers
    mapping = Mapping(world_size=world, rank=0, tp_size=world)
    if not distributed_ops.MNNVLAllReduce.is_mnnvl(
        mapping, torch.bfloat16, explicitly_requested=True
    ):
        pytest.skip("requires a local MNNVL-capable TP group")
    args = (
        world,
        torch.bfloat16,
        fusion,
        fusion != AllReduceFusionOp.NONE,
        AllReduceStrategy.MNNVL,
    )
    assert all(mpi_pool_executor.map(run_deterministic_allreduce_rank, *zip(*[args] * world)))


@torch.inference_mode()
def run_dynamic_allreduce_rank(world: int) -> bool:
    from torch._dynamo.testing import CompileCounter

    rank = mpi_rank()
    torch.cuda.set_device(rank)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("FORCE_DETERMINISTIC", "1")
        # Limit each all-gather to eight FP32 elements per rank.
        patch.setattr(deterministic_ops, "DETERMINISTIC_ALLREDUCE_CHUNK_BYTES", 8 * 4 * world)
        op = AllReduce(
            Mapping(world_size=world, rank=rank, tp_size=world), strategy=AllReduceStrategy.NCCL
        )
        counter = CompileCounter()
        compiled = torch.compile(op, backend=counter, fullgraph=True)
        # Cross chunk boundaries with zero-, one- and multi-element tails.
        for tokens in (1, *range(23, 43)):
            rows = torch.arange(tokens, dtype=torch.float32, device="cuda").view(-1, 1)
            x = rows + rank
            x[::3] = (2.0**25, 1.0, -(2.0**25), 1.0)[rank]
            expected = rows * world + sum(range(world))
            expected[::3] = 1
            if tokens == 1:
                reduced = op(x)
            else:
                torch._dynamo.mark_dynamic(x, 0)
                reduced = compiled(x)
            torch.testing.assert_close(reduced, expected, rtol=0, atol=0)
        assert counter.frame_count == 1

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = op(x)
        x.mul_(0.5)
        graph.replay()
        torch.testing.assert_close(captured, expected * 0.5, rtol=0, atol=0)

        # TP groups [0, 2] and [1, 3] have group-local and global rank IDs
        # that differ. At TP2 the final chunk holds three of the 67 elements.
        subgroup = Mapping(world_size=world, rank=rank, tp_size=2, cp_size=2)
        subgroup_input = torch.arange(67, device="cuda", dtype=torch.float32) + rank
        reduced = deterministic_ops.allreduce_rank_ordered(subgroup_input, subgroup)
        reference = torch.arange(67, device="cuda") * 2 + sum(subgroup.tp_group)
        torch.testing.assert_close(reduced, reference.float(), rtol=0, atol=0)
    return True


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Requires four GPUs")
@pytest.mark.parametrize("mpi_pool_executor", [4], indirect=True)
def test_deterministic_allreduce_dynamic_lengths_and_one_element_tail(mpi_pool_executor) -> None:
    world = mpi_pool_executor.num_workers
    assert all(mpi_pool_executor.map(run_dynamic_allreduce_rank, [world] * world))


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
        ("1", AllReduceStrategy.MNNVL, AllReduceFusionOp.NONE, torch.bfloat16, "rank_ordered"),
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
    ids=[
        "eligible",
        "mnnvl_unavailable",
        "switch_unset",
        "switch_off",
        "quantized_fusion",
        "other_strategy",
        "fp64",
    ],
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


@pytest.mark.parametrize("tp_size", [4, 8, 16])
def test_mnnvl_qualifies_the_tp_group_size(monkeypatch, tp_size):
    # The second pipeline stage has nonzero global ranks and belongs to a larger WORLD.
    mapping = Mapping(world_size=2 * tp_size, rank=tp_size, tp_size=tp_size, pp_size=2)
    calls = []

    def mnnvl(x, all_reduce_params):
        calls.append(all_reduce_params.fusion_op)
        return x

    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    op = _dispatch_op(
        monkeypatch, calls, strategy=AllReduceStrategy.MNNVL, mapping=mapping, mnnvl_allreduce=mnnvl
    )
    x = torch.ones(3, 64, dtype=torch.bfloat16, device="cuda")
    params = AllReduceParams(fusion_op=AllReduceFusionOp.RMS_NORM, norm_weight=x[0], eps=1e-6)
    op(x, all_reduce_params=params)
    assert calls == [AllReduceFusionOp.NONE if tp_size in (4, 8) else AllReduceFusionOp.RMS_NORM]


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("fusion", [AllReduceFusionOp.NONE, AllReduceFusionOp.RMS_NORM])
def test_tp_without_mpi_keeps_named_process_group(monkeypatch, force, fusion):
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1" if force else "0")
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 5)
    calls, warnings = [], []
    monkeypatch.setattr(
        distributed_ops.logger, "warning_once", lambda message, key: warnings.append(message)
    )

    def native(**kwargs):
        calls.append((kwargs["rank"], kwargs["group_name"], kwargs["group"], kwargs["op"]))
        return (kwargs["input"].clone(),)

    ranks = [4, 5, 6, 7]
    op = _dispatch_op(
        monkeypatch,
        calls,
        _disable_mpi=True,
        _group_name="tp-stage-1",
        mapping=SimpleNamespace(tp_size=4, tp_group=ranks),
        all_reduce_op=native,
    )
    x = torch.ones(3, 64, device="cuda", dtype=torch.bfloat16)
    params = AllReduceParams(
        fusion_op=fusion, norm_weight=x[0] if fusion == AllReduceFusionOp.RMS_NORM else None
    )
    output = op(x, all_reduce_params=params)
    assert calls == [(5, "tp-stage-1", ranks, fusion)]
    assert torch.equal(output, x)
    assert len(warnings) == int(force)
    if force:
        assert "without MPI" in warnings[0]


def test_empty_input_skips_the_collective():
    mapping = Mapping(world_size=4, rank=0, tp_size=4)
    for shape in ((0, 4096), (3, 0)):
        x = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
        output = deterministic_ops.allreduce_rank_ordered(x, mapping)
        assert output.shape == x.shape and output.dtype == x.dtype


@pytest.mark.parametrize("shape", [(0, 64), (3, 0)])
@pytest.mark.parametrize(
    "fusion", [AllReduceFusionOp.RMS_NORM, AllReduceFusionOp.RESIDUAL_RMS_NORM]
)
def test_deterministic_norm_empty_fused_output(monkeypatch, shape, fusion):
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    op = _dispatch_op(monkeypatch, [], strategy=AllReduceStrategy.MNNVL)
    x = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
    params = AllReduceParams(
        fusion_op=fusion,
        norm_weight=x.new_empty(shape[-1]),
        residual=x if fusion == AllReduceFusionOp.RESIDUAL_RMS_NORM else None,
    )
    result = op(x, all_reduce_params=params)
    outputs = (result,) if fusion == AllReduceFusionOp.RMS_NORM else result
    assert len(outputs) == (1 if fusion == AllReduceFusionOp.RMS_NORM else 2)
    assert all(y.shape == x.shape and y.dtype == x.dtype and y.device == x.device for y in outputs)


def test_deterministic_norm_strided_operands_match_contiguous():
    x = torch.randn(2, 2, 7, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn(7, 4, device="cuda", dtype=x.dtype).t()
    weight = torch.randn(1, 14, device="cuda")[:, ::2]
    bias = torch.randn(14, device="cuda", dtype=x.dtype)[::2]
    actual = deterministic_ops.rms_norm_after_allreduce(x, residual, weight, bias, 1e-6)
    expected = deterministic_ops.rms_norm_after_allreduce(
        x, residual.contiguous(), weight.contiguous(), bias.contiguous(), 1e-6
    )
    for value, control in zip(actual, expected, strict=True):
        assert torch.equal(value.view(torch.int16), control.view(torch.int16))


@pytest.mark.parametrize(
    "name,device", [("residual", "cuda"), ("weight", "cuda"), ("bias", "cuda"), ("weight", "cpu")]
)
def test_deterministic_norm_rejects_invalid_operand(name, device):
    x = torch.empty(3, 7, device="cuda", dtype=torch.bfloat16)
    operands = dict(residual=None, weight=None, bias=None)
    operands[name] = torch.empty(7 if device == "cpu" else 6, device=device, dtype=x.dtype)
    with pytest.raises(ValueError, match=name):
        deterministic_ops.rms_norm_after_allreduce(x, **operands, eps=1e-6)


@pytest.mark.parametrize("disable_mpi", [False, True])
def test_llama_deterministic_mnnvl_dtype_requires_mpi(monkeypatch, disable_mpi):
    from tensorrt_llm._torch.models import modeling_llama as llama

    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    monkeypatch.setenv("TLLM_DISABLE_MPI", str(int(disable_mpi)))
    for name in ("LlamaAttention", "GatedMLP", "RMSNorm"):
        monkeypatch.setattr(llama, name, torch.nn.Identity)
    dtypes = []

    def make_reduction(*, mapping, strategy, dtype):
        dtypes.append(dtype)
        return torch.nn.Identity()

    monkeypatch.setattr(llama, "AllReduce", make_reduction)
    config = SimpleNamespace(
        num_hidden_layers=1,
        num_attention_heads=4,
        hidden_size=64,
        intermediate_size=128,
        torch_dtype=torch.bfloat16,
        mlp_bias=False,
        rms_norm_eps=1e-6,
    )
    model = SimpleNamespace(
        pretrained_config=config,
        quant_config=None,
        is_generation=True,
        mapping=Mapping(world_size=4, tp_size=4, rank=0),
        allreduce_strategy=AllReduceStrategy.MNNVL,
    )
    llama.LlamaDecoderLayer(model, layer_idx=0)
    assert dtypes == [None if disable_mpi else torch.bfloat16]


def test_deterministic_mnnvl_aligns_external_storage(monkeypatch):
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    owner = torch.arange(193, device="cuda", dtype=torch.bfloat16)[1:].view(3, 64)
    x = torch.from_dlpack(owner)
    assert x.storage_offset() == 0 and x.data_ptr() % 16 == 2
    offsets = []

    def native(value, all_reduce_params):
        offsets.append(value.data_ptr() % 16)
        return value

    op = _dispatch_op(monkeypatch, [], strategy=AllReduceStrategy.MNNVL, mnnvl_allreduce=native)
    output = op(x)
    assert offsets == [0]
    assert torch.equal(output.view(torch.int16), x.view(torch.int16))

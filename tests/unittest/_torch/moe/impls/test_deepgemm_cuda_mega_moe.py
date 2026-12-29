# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pickle
import sys
from contextlib import contextmanager
from functools import partial
from types import ModuleType
from typing import Iterator

import cloudpickle
import pytest
import torch
import torch.distributed as dist
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor

from tensorrt_llm._torch.distributed.initialization import ensure_deepgemm_torch_distributed
from tensorrt_llm._torch.moe.core.mega_moe.deepgemm import run_deepgemm_mega_moe
from tensorrt_llm._torch.moe.fused_moe.quantization import _import_deep_gemm
from tensorrt_llm._utils import get_sm_version, local_mpi_rank, mpi_rank, mpi_world_size


@contextmanager
def _check_all_ranks() -> Iterator[None]:
    """Propagate a local failure before any peer enters the next collective."""
    error = None
    try:
        yield
    except Exception as exc:
        error = repr(exc)
    errors = MPI.COMM_WORLD.allgather(error)
    assert not any(errors), errors


def _check_dispatch() -> None:
    dg = _import_deep_gemm()
    rank, world_size = mpi_rank(), mpi_world_size()
    torch.cuda.set_device(local_mpi_rank())
    torch.manual_seed(rank)

    ensure_deepgemm_torch_distributed()
    old_pdl, old_sms = dg.get_pdl(), dg.get_num_sms()
    old_timeout = dg.get_barrier_timeout_seconds()
    try:
        dg.set_barrier_timeout_seconds(120)
        dg.set_pdl(True)
        _compare_outputs(dg, rank, world_size, ragged=True)
        dg.set_num_sms(32)
        _compare_outputs(dg, rank, world_size, ragged=False)
        assert dg.get_barrier_timeout_seconds() == 120
    finally:
        dg.set_num_sms(old_sms)
        dg.set_pdl(old_pdl)
        dg.set_barrier_timeout_seconds(old_timeout)
        dist.destroy_process_group()


def _check_graph(graph: torch.cuda.CUDAGraph, pdl: bool, zero_skip: bool) -> None:
    """Check both kernel specializations and their dependency before replay."""
    from cuda.bindings import driver as cu

    handle = cu.CUgraph(init_value=graph.raw_cuda_graph())
    err, nodes, count = cu.cuGraphGetNodes(handle, 2)
    assert err == cu.CUresult.CUDA_SUCCESS and count == 2
    for node in nodes:
        err, params = cu.cuGraphKernelNodeGetParams(node)
        assert err == cu.CUresult.CUDA_SUCCESS
        err, name = (
            cu.cuFuncGetName(params.func) if int(params.func) else cu.cuKernelGetName(params.kern)
        )
        assert err == cu.CUresult.CUDA_SUCCESS
        # The Itanium ABI encodes kZeroSkip as Lb0E or Lb1E right after the weight type.
        assert "sm100_fp8_fp4_mega_moe_impl" in str(name)
        assert f"float_e2m1_unpacksmem_tELb{int(zero_skip)}E" in str(name), name

    err, _, _, edges, count = cu.cuGraphGetEdges(handle, 1)
    assert err == cu.CUresult.CUDA_SUCCESS and count == 1
    programmatic = cu.CUgraphDependencyType.CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC
    assert (edges[0].type == programmatic) == pdl


def _compare_outputs(dg: ModuleType, rank: int, world_size: int, *, ragged: bool) -> None:
    assert dist.group.WORLD is not None
    hidden, intermediate, top_k, experts_per_rank = 512, 256, 2, 4
    tokens = 65 if not ragged or rank % 2 == 0 else 0
    buffer = dg.get_symm_buffer_for_mega_moe(
        dist.group.WORLD, world_size * experts_per_rank, 128, top_k, hidden, intermediate
    )

    def weights(n: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        packed = torch.randint(
            -128, 128, (experts_per_rank, n, k // 2), device="cuda", dtype=torch.int8
        )
        scales = torch.full((experts_per_rank, n, k // 32), 2**-4, device="cuda")
        return packed, dg.transform_sf_into_required_layout(scales, n, k, (1, 32), experts_per_rank)

    l1, l2 = dg.transform_weights_for_mega_moe(
        weights(2 * intermediate, hidden), weights(hidden, intermediate)
    )
    x = torch.randn((tokens, hidden), device="cuda", dtype=torch.bfloat16)
    inputs = [dg.per_token_cast_to_fp8(v, True, 32, True) for v in (x, -x)] if tokens else []
    # Each rank sends to a local and a remote expert, leaving other experts idle.
    local_expert = rank * experts_per_rank
    remote_expert = (rank + 1) % world_size * experts_per_rank
    routes = torch.tensor([local_expert, remote_expert], device="cuda")
    alternate = routes.flip(0).repeat(tokens, 1)
    alternate[::2, 1] = -1
    buffer.topk_weights[:tokens].fill_(0.5)
    y, first_output = torch.empty_like(x), torch.empty_like(x)
    bits, first_bits = y.view(torch.int16), first_output.view(torch.int16)
    enabled = dg.MegaMoEDispatchOptions(zero_skip=True)

    launch = partial(
        run_deepgemm_mega_moe,
        None,
        workspace=buffer,
        fc1=l1,
        fc2=l2,
        activation="swiglu",
        activation_clamp=None,
        fast_math=True,
        situ_beta=None,
        situ_linear_beta=None,
        deep_gemm=dg,
    )

    def stage(index: int) -> None:
        if tokens:
            buffer.topk_idx[:tokens].copy_(alternate if index else routes.expand(tokens, -1))
            buffer.x[:tokens].copy_(inputs[index][0])
            buffer.x_sf[:tokens].copy_(inputs[index][1])

    references = []
    for index in range(2):
        stage(index)
        dg.fp8_fp4_mega_moe(y, l1, l2, buffer)
        references.append(bits.clone())
    torch.cuda.synchronize()
    with _check_all_ranks():
        assert not tokens or not torch.equal(*references)

    # Check global PDL settings and a peer using standard dispatch.
    cases = (
        [(True, None), (True, enabled)]
        if ragged
        else [(False, enabled), (True, enabled), (True, None if rank else enabled)]
    )
    for pdl, dispatch_options in cases:
        dg.set_pdl(pdl)
        stage(0)
        launch(y, dispatch_options=dispatch_options)
        with _check_all_ranks():
            assert torch.equal(bits, references[0]), dispatch_options
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            launch(first_output, dispatch_options=dispatch_options)
            launch(y, dispatch_options=dispatch_options)
        with _check_all_ranks():
            _check_graph(graph, pdl, zero_skip=dispatch_options is not None)
        for replay in range(16):
            index = replay % 2
            stage(index)
            graph.replay()
            with _check_all_ranks():
                assert torch.equal(first_bits, references[index]), (dispatch_options, replay)
                assert torch.equal(bits, references[index]), (dispatch_options, replay)
    if not ragged:
        stats = torch.zeros(experts_per_rank, dtype=torch.int32, device="cuda")
        middle = torch.empty_like(y)

        # Keep a direct PDL edge, then replace inputs and routes inside the same graph.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            stage(0)
            for output in (first_output, middle, y):
                if output is y:
                    stage(1)
                dg.fp8_fp4_mega_moe(
                    output,
                    l1,
                    l2,
                    buffer,
                    cumulative_local_expert_recv_stats=stats,
                    dispatch_options=enabled,
                )
        # Two full routes per row, except for the masked local routes on the last launch.
        expected = torch.zeros_like(stats)
        expected[0] = 5 * tokens + tokens // 2
        for replay in range(16):
            graph.replay()
            with _check_all_ranks():
                assert torch.equal(first_bits, references[0])
                assert torch.equal(middle.view(torch.int16), references[0])
                assert torch.equal(bits, references[1])
                assert torch.equal(stats, expected * (replay + 1))

    torch.cuda.synchronize()
    buffer.destroy()


@pytest.mark.skipif(
    get_sm_version() != 103 or torch.cuda.device_count() < 2, reason="Requires two GB300 GPUs"
)
@pytest.mark.threadleak(enabled=False)
@pytest.mark.parametrize("mpi_pool_executor", [pytest.param(2, id="ep2")], indirect=True)
def test_deepgemm_moe_dispatch_options(mpi_pool_executor: MPIPoolExecutor) -> None:
    # Pickle this module by value because MPI workers cannot import the test file directly.
    cloudpickle.register_pickle_by_value(sys.modules[__name__])
    MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)
    futures = [mpi_pool_executor.submit(_check_dispatch) for _ in range(2)]
    for future in futures:
        future.result()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Piecewise native NCCL isolation across captured hits, eager misses and reset."""

import gc
import pickle
import sys
from weakref import WeakSet

import cloudpickle
import pytest
import torch
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor
from torch.fx.experimental.symbolic_shapes import ShapeEnv

import tensorrt_llm
from tensorrt_llm._torch.compilation.backend import Backend
from tensorrt_llm._torch.compilation.piecewise_optimizer import PiecewiseRunner
from tensorrt_llm._torch.compilation.utils import capture_piecewise_cuda_graph
from tensorrt_llm._torch.nccl_utils import NcclGraphCommunicators
from tensorrt_llm._torch.nccl_window_graph import release_nccl_window_graph_owner
from tensorrt_llm._torch.utils import (
    get_per_request_prefill_cuda_graph_flag,
    model_extra_attrs,
    piecewise_cuda_graph,
    set_per_request_prefill_cuda_graph_flag,
)

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)
pytestmark = pytest.mark.threadleak(enabled=False)


@torch.inference_mode()
def _run_piecewise_nccl(world_size: int) -> int:
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    assert torch.ops.trtllm.nccl_graph_comm_isolation_enabled()
    assert world_size == 2
    comms = NcclGraphCommunicators()
    pool = torch.cuda.graph_pool_handle()

    def reduce(source: torch.Tensor) -> list[torch.Tensor]:
        for _ in range(4):
            output = torch.ops.trtllm.allreduce(
                source, None, None, None, None, None, [0, 1], 0, 0, 1e-6, True
            )[0]
        return [output]

    symbolic_tokens = ShapeEnv().create_unbacked_symint()
    runners = [
        PiecewiseRunner(
            graph=None,
            name=f"piece_{index}",
            compile_time_num_tokens=symbolic_tokens,
            runtime_num_tokens_idx=(0, 0),
            capture_num_tokens=[16],
            graph_pool_handle=pool,
            default_callable=reduce,
            enable_inductor=False,
            is_first_runner=index == 0,
            is_last_runner=index == 1,
            nccl_graph_comms=comms,
        )
        for index in range(2)
    ]
    backend = Backend.__new__(Backend)
    backend._piecewise_runners = WeakSet(runners)
    backend._piecewise_nccl_comms = comms
    graph_stream, eager_stream = torch.cuda.Stream(), torch.cuda.Stream()
    graph_input = torch.full((16, 256), rank + 1, device="cuda", dtype=torch.bfloat16)
    eager_input = torch.full((32, 256), (rank + 1) * 5, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    previous_prefill = get_per_request_prefill_cuda_graph_flag()
    captured_outputs = []
    try:
        with model_extra_attrs({}), piecewise_cuda_graph(True):
            set_per_request_prefill_cuda_graph_flag(True)
            initial_owner = None
            for cycle in range(2):
                with torch.cuda.stream(graph_stream), capture_piecewise_cuda_graph(True):
                    for _ in range(PiecewiseRunner.WARMUP_STEPS + 1):
                        for runner in runners:
                            captured_outputs.append(runner(graph_input))
                assert comms._owner is not None
                if initial_owner is None:
                    initial_owner = comms._owner
                assert comms._owner == initial_owner
                for runner in runners:
                    assert hasattr(runner.entries[16].cuda_graph, "_nccl_communicator_lease")
                for iteration in range(128):
                    with torch.cuda.stream(graph_stream):
                        graph_input.fill_((rank + 1) * (iteration % 3 + 1))
                        for runner in runners:
                            runner(graph_input)
                    with torch.cuda.stream(eager_stream):
                        eager_output = runners[iteration % 2](eager_input)
                torch.cuda.synchronize()
                expected = 3 * ((128 - 1) % 3 + 1)
                for runner in runners:
                    assert bool(torch.all(runner.entries[16].output[0] == expected))
                assert bool(torch.all(eager_output[0] == 15))
                del eager_output
                captured_outputs.clear()
                gc.collect()
                if cycle == 0:
                    backend.clear_piecewise_cuda_graphs(release_nccl_window_owners=False)
                    assert comms._owner == initial_owner
                    assert runners[0].graph_pool_handle == runners[1].graph_pool_handle
                    assert runners[0].graph_pool_handle != pool
            retained = (
                runners[0].entries[16].cuda_graph._nccl_communicator_lease if rank == 0 else None
            )
            release_nccl_window_graph_owner(pool)
            backend.clear_piecewise_cuda_graphs()
            assert comms._owner == initial_owner
            del retained
            gc.collect()
            comms.release()
            assert comms._owner is None
    finally:
        set_per_request_prefill_cuda_graph_flag(previous_prefill)
    return rank


@pytest.mark.parametrize("world_size", [2])
def test_piecewise_native_nccl_graph_eager_miss(
    world_size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    if torch.cuda.device_count() < world_size:
        pytest.skip("Requires two GPUs")
    monkeypatch.setenv("TRTLLM_NCCL_GRAPH_POLICY", "split")
    monkeypatch.delenv("NCCL_GRAPH_MIXING_SUPPORT", raising=False)
    with MPIPoolExecutor(max_workers=world_size) as executor:
        assert sorted(executor.map(_run_piecewise_nccl, [world_size] * world_size)) == list(
            range(world_size)
        )

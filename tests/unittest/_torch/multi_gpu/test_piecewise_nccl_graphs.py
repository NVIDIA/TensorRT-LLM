# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Piecewise native NCCL policies across captured hits, eager misses and reset."""

import gc
import pickle
import sys
from unittest.mock import patch
from weakref import WeakSet

import cloudpickle
import pytest
import torch
from mpi4py import MPI
from torch.fx.experimental.symbolic_shapes import ShapeEnv

import tensorrt_llm
from tensorrt_llm._torch.compilation.backend import Backend
from tensorrt_llm._torch.compilation.piecewise_optimizer import PiecewiseRunner
from tensorrt_llm._torch.compilation.utils import capture_piecewise_cuda_graph
from tensorrt_llm._torch.nccl_utils import NcclGraphCommunicators, nccl_graph_profiling
from tensorrt_llm._torch.nccl_window_graph import (
    nccl_window_graph_capture,
    release_nccl_window_graph_owner,
)
from tensorrt_llm._torch.utils import (
    get_per_request_prefill_cuda_graph_flag,
    model_extra_attrs,
    piecewise_cuda_graph,
    set_per_request_prefill_cuda_graph_flag,
)
from tensorrt_llm.executor.mpi_session import create_mpi_pool_executor

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)
pytestmark = pytest.mark.threadleak(enabled=False)


def _nccl_communicator_usage() -> tuple[int, int, int]:
    import torch

    labels, counts, sizes, unmeasured = torch.ops.trtllm.get_native_memory_usage(
        torch.cuda.current_device()
    )
    index = labels.index("nccl_communicators")
    return counts[index], sizes[index], unmeasured[index]


def _check_unowned_capture_profiling(rank: int) -> None:
    import torch

    source = torch.full((4096,), rank + 1, device="cuda", dtype=torch.float32)

    def reduce() -> torch.Tensor:
        return torch.ops.trtllm.allreduce(
            source, None, None, None, None, None, [0, 1], 0, 0, 1e-6, True
        )[0]

    assert bool(torch.all(reduce() == 3))
    torch.cuda.synchronize()

    def reject_unowned() -> None:
        graph = torch.cuda.CUDAGraph()
        pool = torch.cuda.graph_pool_handle()
        try:
            with pytest.raises(RuntimeError, match="requires a prepared graph communicator owner"):
                with nccl_window_graph_capture(graph, pool):
                    reduce()
        finally:
            graph.reset()

    reject_unowned()
    graph = torch.cuda.CUDAGraph()
    pool = torch.cuda.graph_pool_handle()
    with nccl_graph_profiling():
        with nccl_window_graph_capture(graph, pool):
            output = reduce()
        try:
            graph.replay()
            torch.cuda.synchronize()
            assert bool(torch.all(output == 3))
        finally:
            graph.reset()
            release_nccl_window_graph_owner(pool)
    reject_unowned()


@torch.inference_mode()
def _run_piecewise_nccl(world_size: int, policy: str) -> int:
    # Keep torch.ops out of the serialized worker globals.
    import torch

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    assert policy in {"sync", "split"}
    isolated = policy == "split"
    assert torch.ops.trtllm.nccl_graph_comm_isolation_enabled() == isolated
    assert torch.ops.trtllm.nccl_graph_transition_sync_enabled() == (policy == "sync")
    assert world_size == 2
    initial_usage = None
    if isolated:
        _check_unowned_capture_profiling(rank)
        initial_usage = _nccl_communicator_usage()
    comms = NcclGraphCommunicators()
    pool = torch.cuda.graph_pool_handle()

    def reduce(source: torch.Tensor) -> list[torch.Tensor]:
        for _ in range(4):
            output = torch.ops.trtllm.allreduce(
                source, None, None, None, None, None, [0, 1], 0, 0, 1e-6, True
            )[0]
        return [output]

    capture_tokens = (16, 24)
    symbolic_tokens = ShapeEnv().create_unbacked_symint()
    runners = [
        PiecewiseRunner(
            graph=None,
            name=f"piece_{index}",
            compile_time_num_tokens=symbolic_tokens,
            runtime_num_tokens_idx=(0, 0),
            capture_num_tokens=list(capture_tokens),
            graph_pool_handle=pool,
            default_callable=reduce,
            enable_inductor=False,
            is_first_runner=index == 0,
            is_last_runner=index == 1,
            nccl_graph_comms=comms,
            world_size=2,
        )
        for index in range(2)
    ]
    backend = Backend.__new__(Backend)
    backend._piecewise_runners = WeakSet(runners)
    backend._piecewise_nccl_comms = comms
    graph_stream = torch.cuda.Stream()
    eager_stream = torch.cuda.Stream() if isolated else graph_stream
    graph_inputs = {
        tokens: torch.full((tokens, 256), rank + 1, device="cuda", dtype=torch.bfloat16)
        for tokens in capture_tokens
    }
    eager_input = torch.full((32, 256), (rank + 1) * 5, device="cuda", dtype=torch.bfloat16)
    iterations = 128
    graph_checks = torch.empty((iterations, len(runners)), device="cuda", dtype=torch.bool)
    eager_checks = torch.empty((iterations,), device="cuda", dtype=torch.bool)
    torch.cuda.synchronize()
    previous_prefill = get_per_request_prefill_cuda_graph_flag()
    captured_outputs = []
    try:
        with model_extra_attrs({}), piecewise_cuda_graph(True):
            set_per_request_prefill_cuda_graph_flag(True)
            initial_owner = None
            for cycle in range(2):
                with torch.cuda.stream(graph_stream), capture_piecewise_cuda_graph(True):
                    for graph_input in graph_inputs.values():
                        for _ in range(PiecewiseRunner.WARMUP_STEPS + 1):
                            for runner in runners:
                                captured_outputs.append(runner(graph_input))
                assert (comms._owner is not None) == isolated
                if initial_owner is None:
                    initial_owner = comms._owner
                assert comms._owner == initial_owner
                if initial_usage is not None:
                    assert _nccl_communicator_usage()[0] == initial_usage[0] + 1
                graph_keys = {}
                for runner in runners:
                    for tokens in capture_tokens:
                        graph = runner.entries[tokens].cuda_graph
                        assert graph is not None
                        assert hasattr(graph, "_nccl_communicator_lease") == isolated
                        graph_keys[id(graph)] = tokens
                        del graph
                replay_streams: dict[int, set[int]] = {tokens: set() for tokens in capture_tokens}
                replay_counts = {tokens: 0 for tokens in capture_tokens}
                native_replay = torch.cuda.CUDAGraph.replay

                def record_replay(graph: torch.cuda.CUDAGraph) -> None:
                    tokens = graph_keys[id(graph)]
                    replay_streams[tokens].add(torch.cuda.current_stream().cuda_stream)
                    replay_counts[tokens] += 1
                    native_replay(graph)

                with patch.object(torch.cuda.CUDAGraph, "replay", record_replay):
                    for iteration in range(iterations):
                        with torch.cuda.stream(graph_stream):
                            tokens = capture_tokens[iteration % len(capture_tokens)]
                            graph_input = graph_inputs[tokens]
                            graph_input.fill_((rank + 1) * (iteration % 3 + 1))
                            expected = 3 * (iteration % 3 + 1)
                            for index, runner in enumerate(runners):
                                graph_output = runner(graph_input)
                                torch.all(
                                    graph_output[0] == expected, out=graph_checks[iteration, index]
                                )
                        with torch.cuda.stream(eager_stream):
                            eager_output = runners[iteration % 2](eager_input)
                            torch.all(eager_output[0] == 15, out=eager_checks[iteration])
                    torch.cuda.synchronize()
                assert replay_streams == {
                    tokens: {graph_stream.cuda_stream} for tokens in capture_tokens
                }
                assert replay_counts == {
                    tokens: iterations // len(capture_tokens) * len(runners)
                    for tokens in capture_tokens
                }
                assert bool(torch.all(graph_checks)), f"Incorrect graph output in cycle {cycle}"
                assert bool(torch.all(eager_checks)), f"Incorrect eager output in cycle {cycle}"
                del graph_output, eager_output
                captured_outputs.clear()
                gc.collect()
                if cycle == 0:
                    backend.clear_piecewise_cuda_graphs(release_nccl_window_owners=False)
                    assert comms._owner == initial_owner
                    assert runners[0].graph_pool_handle == runners[1].graph_pool_handle
                    assert runners[0].graph_pool_handle != pool
            retained_graph = runners[0].entries[16].cuda_graph
            assert retained_graph is not None
            retained = (
                getattr(retained_graph, "_nccl_communicator_lease")
                if isolated and rank == 0
                else None
            )
            del retained_graph
            release_nccl_window_graph_owner(pool)
            backend.clear_piecewise_cuda_graphs()
            assert comms._owner == initial_owner
            del retained
            gc.collect()
            comms.release()
            assert comms._owner is None
            if initial_usage is not None:
                assert _nccl_communicator_usage() == initial_usage
    finally:
        set_per_request_prefill_cuda_graph_flag(previous_prefill)
    return rank


@pytest.mark.parametrize("policy", ["split"])
@pytest.mark.parametrize("world_size", [2])
def test_piecewise_native_nccl_graph_eager_miss(
    world_size: int, policy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if torch.cuda.device_count() < world_size:
        pytest.skip("Requires two GPUs")
    monkeypatch.setenv("TRTLLM_NCCL_GRAPH_POLICY", policy)
    monkeypatch.delenv("NCCL_GRAPH_MIXING_SUPPORT", raising=False)
    with create_mpi_pool_executor(max_workers=world_size) as executor:
        assert sorted(
            executor.map(_run_piecewise_nccl, [world_size] * world_size, [policy] * world_size)
        ) == list(range(world_size))

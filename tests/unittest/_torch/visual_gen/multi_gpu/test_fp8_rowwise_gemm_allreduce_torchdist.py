# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Multi-GPU tests for the SM90 FP8 rowwise GEMM + all-reduce.

The op computes ``AllReduce(act_scale[m] * weight_scale[n] * act @ weight.T + bias[n])``
in one kernel, where only rank 0 adds the bias, over a ProcessGroup with Gloo CPU and
NCCL CUDA backends as VisualGen uses.

Every (stream, width, dtype, tactic) and every prepared binding keeps one of the
device's 16 GEMM + all-reduce workspace slots for the life of the process, so the
checks are split across workers that each run on fresh ranks and stay within that budget.
"""

import os
from collections.abc import Callable
from contextlib import ExitStack
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from tensorrt_llm._torch.custom_ops.torch_custom_ops import Fp8RowwiseGemmAllreduceRunner
from tensorrt_llm._torch.modules.linear import FP8RowwiseLinearMethod, Linear, TensorParallelMode
from tensorrt_llm._torch.utils import Fp8PerTokenQuantizedTensor
from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping
from tensorrt_llm.bindings import ipc_nvls_supported
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

from ._worker_pool import run_distributed

_WORKER_ENV = {
    "TLLM_DISABLE_MPI": "1",
    "TRTLLM_GEMM_ALLREDUCE_FUSION_ENABLED": "1",
}

DTYPES = (torch.bfloat16, torch.float16)
# Linear runs rowwise calls with fewer rows (the default tile's token extent) unfused.
FUSED_MIN_ROWS = 128


def _rowwise_config() -> QuantConfig:
    return QuantConfig(quant_algo=QuantAlgo.FP8_PER_CHANNEL_PER_TOKEN)


def _gemm_allreduce(
    act: torch.Tensor,
    weight: torch.Tensor,
    act_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    dtype: torch.dtype,
    bias: torch.Tensor | None = None,
    tactic: int = -1,
    prepared_token: int = -1,
) -> torch.Tensor:
    return torch.ops.trtllm.fp8_rowwise_gemm_allreduce(
        act,
        weight,
        act_scale,
        weight_scale,
        dtype,
        dist.group.WORLD.group_name,
        bias,
        tactic,
        prepared_token,
    )


def _exact_operands(
    m: int, n: int, k: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP8 operands and power-of-two scales for which every sum is exact.

    Each activation row holds at most four +-1 entries and the weights are +-1, so a
    local dot product is an integer of magnitude at most 4. Scales of 1 or 1/2 that
    vary by row, column and rank keep every partial and rank sum a multiple of 1/4
    that BF16 represents, so a swapped broadcast or a misplaced scale changes the
    result while the reduction order does not.
    """
    gen = torch.Generator(device="cuda").manual_seed(seed)
    act = torch.zeros(m, k, device="cuda")
    positions = torch.randint(0, k, (m, 4), generator=gen, device="cuda")
    signs = torch.randint(0, 2, (m, 4), generator=gen, device="cuda") * 2.0 - 1
    act.scatter_(1, positions, signs)
    weight = torch.randint(0, 2, (n, k), generator=gen, device="cuda") * 2 - 1
    act_scale = torch.exp2(-torch.randint(0, 2, (m,), generator=gen, device="cuda").float())
    weight_scale = torch.exp2(-torch.randint(0, 2, (n,), generator=gen, device="cuda").float())
    return (
        act.to(torch.float8_e4m3fn),
        weight.to(torch.float8_e4m3fn),
        act_scale,
        weight_scale,
    )


def _exact_bias(n: int, dtype: torch.dtype) -> torch.Tensor:
    """A replicated bias, identical on every rank, of multiples of 1/4 in [-2, 2]."""
    gen = torch.Generator(device="cuda").manual_seed(n)
    return (torch.randint(-8, 9, (n,), generator=gen, device="cuda") / 4).to(dtype)


def _partial(
    act: torch.Tensor, weight: torch.Tensor, act_scale: torch.Tensor, weight_scale: torch.Tensor
) -> torch.Tensor:
    product = act.double() @ weight.double().t()
    return product * act_scale.double().reshape(-1, 1) * weight_scale.double()


def _reduced(
    partial: torch.Tensor, dtype: torch.dtype, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """The rank sum of FP64 partials plus the bias, added once, in ``dtype``."""
    # Copy: the in-place all-reduce must not overwrite the caller's FP64 partial.
    total = partial.to(torch.float64, copy=True)
    dist.all_reduce(total)
    if bias is not None:
        total += bias.double()
    expected = total.to(dtype)
    # The data must keep the result exact; otherwise rounding order would matter.
    assert torch.equal(expected.double(), total)
    return expected


def _sum_over_ranks(partial: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Each rank's output rounded to dtype, then summed in FP32 and rounded once."""
    gathered = [torch.empty_like(partial) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, partial.contiguous())
    return torch.stack(gathered).float().sum(0).to(dtype)


def _assert_reduced(actual: torch.Tensor, expected: torch.Tensor) -> None:
    # Two ranks add the peer's tile to their own, which rounds once like the reference. Larger
    # groups reduce through NVLS in the output dtype, rounding after each of world_size - 1 adds.
    world_size = dist.get_world_size()
    if world_size == 2:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        return
    eps = torch.finfo(expected.dtype).eps * (world_size - 1)
    atol = eps * expected.float().abs().max().item()
    torch.testing.assert_close(actual, expected, rtol=eps, atol=atol)


def _quantize_rowwise_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = weight.float().abs().amax(dim=1).clamp(min=1e-12) / torch.finfo(torch.float8_e4m3fn).max
    return (weight.float() / scale[:, None]).to(torch.float8_e4m3fn), scale


def _linear_input(rows: int, k: int, seed: int, dtype: torch.dtype) -> torch.Tensor:
    """Rows that per-token FP8 quantization represents exactly.

    Each row holds at most two entries of one magnitude, 0.875 or 0.4375, so its scale
    (row max / 448) is a power of two and every entry quantizes to +-448.
    """
    gen = torch.Generator(device="cuda").manual_seed(seed)
    magnitude = 0.875 * torch.exp2(
        -torch.randint(0, 2, (rows, 1), generator=gen, device="cuda").float()
    )
    positions = torch.randint(0, k, (rows, 2), generator=gen, device="cuda")
    signs = torch.randint(0, 2, (rows, 2), generator=gen, device="cuda") * 2.0 - 1
    values = torch.zeros(rows, k, device="cuda")
    values.scatter_(1, positions, signs * magnitude)
    return values.to(dtype)


def _ones_linear(mapping: VisualGenMapping, local_in: int, out_features: int) -> Linear:
    """A BF16 rowwise Linear with unit weights, weight scale 1/8 and bias 0.5.

    For input 0.875 every entry quantizes to 448 with scale 2**-9, so a rank with a
    144-wide shard contributes 15.75 to each output: two ranks plus the bias give 32.
    """
    linear = Linear(
        local_in * mapping.tp_size,
        out_features,
        bias=True,
        dtype=torch.bfloat16,
        mapping=mapping,
        tensor_parallel_mode=TensorParallelMode.ROW,
        quant_config=_rowwise_config(),
        allreduce_strategy=AllReduceStrategy.NCCL,
    ).cuda()
    linear.weight.data.copy_(
        torch.ones(out_features, local_in, device="cuda").to(torch.float8_e4m3fn)
    )
    linear.weight_scale.data.fill_(0.125)
    linear.bias.data.fill_(0.5)
    return linear


def _run_rejections(rank: int, world_size: int) -> None:
    process_group = dist.group.WORLD
    # Only constructor metadata is exercised: no nine-rank collective is run.
    oversized_group = dist.ProcessGroup(rank, 9)
    oversized_group._register_backend(
        torch.device("cpu"),
        dist.ProcessGroup.BackendType.GLOO,
        process_group._get_backend(torch.device("cpu")),
    )
    with pytest.raises(RuntimeError, match="supports at most eight ranks"):
        torch.classes.trtllm.Fp8RowwiseGemmAllreduceRunner(torch.bfloat16, oversized_group.boxed())
    with pytest.raises(RuntimeError, match="BF16 or FP16 output"):
        torch.classes.trtllm.Fp8RowwiseGemmAllreduceRunner(torch.float32, process_group.boxed())
    group = dist.new_group(backend="nccl")
    assert isinstance(group, dist.ProcessGroup)
    try:
        with pytest.raises(RuntimeError, match="CPU collective backend"):
            torch.classes.trtllm.Fp8RowwiseGemmAllreduceRunner(torch.bfloat16, group.boxed())
    finally:
        dist.destroy_process_group(group)

    # Invalid inputs fail before any workspace binding or host collective.
    act, weight, act_scale, weight_scale = _exact_operands(16, 64, 144, 17 + rank)
    misaligned = []
    for operand in (act, weight):
        storage = torch.empty(operand.numel() + 1, device="cuda", dtype=operand.dtype)
        offset = storage[1:].view_as(operand)
        offset.copy_(operand)
        assert offset.is_contiguous() and offset.data_ptr() % 16 != 0
        misaligned.append(offset)
    peer_device = f"cuda:{(rank + 1) % world_size}"
    for args, bias, message in (
        ((act.bfloat16(), weight, act_scale, weight_scale), None, "float8_e4m3fn"),
        ((act, weight.to(peer_device), act_scale, weight_scale), None, "same CUDA device"),
        ((act.t().contiguous().t(), weight, act_scale, weight_scale), None, "contiguous"),
        (
            (act[:, :136].contiguous(), weight[:, :136].contiguous(), act_scale, weight_scale),
            None,
            "K % 16",
        ),
        ((act, weight[:60].contiguous(), act_scale, weight_scale[:60]), None, "N % 8"),
        ((misaligned[0], weight, act_scale, weight_scale), None, "16-byte aligned"),
        ((act, misaligned[1], act_scale, weight_scale), None, "16-byte aligned"),
        ((act, weight, act_scale[:8], weight_scale), None, "act_scale"),
        ((act, weight, act_scale, weight_scale.half()), None, "weight_scale"),
        ((act, weight, act_scale, weight_scale), torch.zeros(64, device="cuda"), "bias"),
        ((act, weight, act_scale, weight_scale), torch.zeros(32, device="cuda").bfloat16(), "bias"),
    ):
        with pytest.raises(RuntimeError, match=message):
            _gemm_allreduce(*args, torch.bfloat16, bias)

    # Ranks agree on M, so they all skip an empty GEMM without a binding.
    empty = _gemm_allreduce(act[:0], weight, act_scale[:0], weight_scale, torch.bfloat16)
    assert empty.shape == (0, 64) and empty.dtype == torch.bfloat16


def _run_exact(rank: int) -> None:
    runner = torch.classes.trtllm.Fp8RowwiseGemmAllreduceRunner(
        torch.bfloat16, dist.group.WORLD.boxed()
    )
    num_configs = runner.get_num_configs()
    assert num_configs > 1
    act, weight, act_scale, weight_scale = _exact_operands(17, 192, 144, 23 + rank)
    with pytest.raises(RuntimeError, match="launch configurations must match across ranks"):
        runner.run_gemm(act, weight, act_scale, weight_scale, None, rank % 2)

    # Every width runs the default tactic; one width per dtype also runs every tactic.
    # N=320 spans three 128-row tiles in the transposed kernel, the last one partial, and
    # the 2x1x1 cluster adds a row of padding tiles to the odd count. With tactic 0 (the
    # 128x16 tile), M=2048 wraps the persistent grid, so some warp groups end on a padding
    # tile after a valid one. This exercises the end-of-kernel sync on the last valid tile;
    # no test can force the peer stall that the sync guards against.
    for dtype, swept_n in ((torch.bfloat16, 320), (torch.float16, 1024)):
        for n, k in ((320, 144), (1024, 1280)):
            tactics = (-1, *range(num_configs)) if n == swept_n else (-1,)
            bias = _exact_bias(n, dtype)
            for m in (1, 17, 501, 2048):
                act, weight, act_scale, weight_scale = _exact_operands(m, n, k, 100 * m + n + rank)
                partial = _partial(act, weight, act_scale, weight_scale)
                expected = _reduced(partial, dtype)
                expected_with_bias = _reduced(partial, dtype, bias)
                for tactic in tactics:
                    output = _gemm_allreduce(
                        act, weight, act_scale, weight_scale, dtype, tactic=tactic
                    )
                    assert output.shape == (m, n) and output.dtype == dtype
                    torch.testing.assert_close(output, expected, rtol=0, atol=0)
                    # Every rank passes the replicated bias; only rank 0 adds it.
                    output = _gemm_allreduce(
                        act, weight, act_scale, weight_scale, dtype, bias, tactic
                    )
                    torch.testing.assert_close(output, expected_with_bias, rtol=0, atol=0)

    # Other ranks pass a different bias: only rank 0's is added.
    act, weight, act_scale, weight_scale = _exact_operands(17, 320, 144, 29 + rank)
    bias = _exact_bias(320, torch.bfloat16)
    expected = _reduced(_partial(act, weight, act_scale, weight_scale), torch.bfloat16, bias)
    output = _gemm_allreduce(act, weight, act_scale, weight_scale, torch.bfloat16, bias + rank)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


def _run_matches_unfused(rank: int) -> None:
    """The fused op equals fp8_rowwise_gemm followed by an all-reduce of its outputs."""
    torch.manual_seed(2468 + rank)
    m, n, k = 501, 1024, 1280
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    act, act_scale = torch.ops.tensorrt_llm.vectorized_per_token_fp8_quant(x)
    weight, weight_scale = _quantize_rowwise_weight(
        torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    )
    for dtype in DTYPES:
        partial = torch.ops.trtllm.fp8_rowwise_gemm(act, weight, act_scale, weight_scale, dtype)
        expected = _sum_over_ranks(partial, dtype)
        output = _gemm_allreduce(act, weight, act_scale, weight_scale, dtype)
        _assert_reduced(output, expected)


def _run_stream_ordering(rank: int) -> None:
    """Queued launches without a host sync, and launches on two streams, read their own inputs."""
    # 4096 rows give every call a persistent grid that fills all SMs (see the two-stream check).
    act, weight, act_scale, weight_scale = _exact_operands(4096, 1024, 1280, 7 + rank)
    partial = _partial(act, weight, act_scale, weight_scale)
    factors = (1.0, 2.0, -0.5)
    expected = [_reduced(partial * factor, torch.bfloat16) for factor in factors]
    outputs = [
        _gemm_allreduce(act, weight, act_scale * factor, weight_scale, torch.bfloat16)
        for factor in factors
    ]
    for output, reference in zip(outputs, expected):
        torch.testing.assert_close(output, reference, rtol=0, atol=0)

    # Unprepared calls bind a workspace per stream: warm the side stream first.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        output = _gemm_allreduce(act, weight, act_scale, weight_scale, torch.bfloat16)
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(output, expected[0], rtol=0, atol=0)

    # Both streams wait for the inputs, not for each other's call. The delay on even ranks
    # outlasts the host all-gather that every unprepared call runs before it launches. Unless
    # the op orders the launches, even ranks fill the device with the default stream's call
    # while odd ranks fill it with the side stream's, and the ranks hang until the deadline.
    scales = [act_scale * factor for factor in factors[1:]]
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        if rank % 2 == 0:
            torch.cuda._sleep(50_000_000)
        side_output = _gemm_allreduce(act, weight, scales[0], weight_scale, torch.bfloat16)
    default_output = _gemm_allreduce(act, weight, scales[1], weight_scale, torch.bfloat16)
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(side_output, expected[1], rtol=0, atol=0)
    torch.testing.assert_close(default_output, expected[2], rtol=0, atol=0)


def _run_cuda_graph(rank: int, cleanup: ExitStack) -> None:
    act, weight, act_scale, weight_scale = _exact_operands(96, 1024, 1280, 11 + rank)
    partial = _partial(act, weight, act_scale, weight_scale)
    factors = (2.0, -1.0)
    expected = [_reduced(partial * factor, torch.bfloat16) for factor in factors]
    static_scale = act_scale.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Unprepared calls bind a workspace per stream: warm the capture stream first.
        _gemm_allreduce(act, weight, static_scale, weight_scale, torch.bfloat16)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    cleanup.callback(graph.reset)
    with torch.cuda.graph(graph, stream=stream):
        static_output = _gemm_allreduce(act, weight, static_scale, weight_scale, torch.bfloat16)
    for factor, reference in zip(factors, expected):
        static_scale.copy_(act_scale * factor)
        graph.replay()
        torch.testing.assert_close(static_output, reference, rtol=0, atol=0)


def _run_compile(rank: int) -> None:
    act, weight, act_scale, weight_scale = _exact_operands(33, 1024, 1280, 13 + rank)
    group_name = dist.group.WORLD.group_name

    # A compiled forward sees only the op and the group's name: no graph break.
    @torch.compile(fullgraph=True, backend="eager")
    def fused(act: torch.Tensor, act_scale: torch.Tensor) -> torch.Tensor:
        return torch.ops.trtllm.fp8_rowwise_gemm_allreduce(
            act, weight, act_scale, weight_scale, torch.bfloat16, group_name
        )

    expected = _reduced(_partial(act, weight, act_scale, weight_scale), torch.bfloat16)
    torch.testing.assert_close(fused(act, act_scale), expected, rtol=0, atol=0)


def _run_linear_gates(rank: int, world_size: int) -> None:
    mapping = VisualGenMapping(world_size=world_size, rank=rank, tp_size=world_size)

    def rowwise_linear(
        local_in: int, linear_mapping: VisualGenMapping | Mapping = mapping
    ) -> Linear:
        return Linear(
            local_in * world_size,
            64,
            bias=False,
            dtype=torch.bfloat16,
            mapping=linear_mapping,
            tensor_parallel_mode=TensorParallelMode.ROW,
            quant_config=_rowwise_config(),
            allreduce_strategy=AllReduceStrategy.NCCL,
        )

    # FP8 rows need only 16-byte alignment, not the 128 of the other TorchDist runners.
    assert rowwise_linear(144).use_fused_gemm_allreduce
    assert not rowwise_linear(136).use_fused_gemm_allreduce
    # A plain LLM Mapping does not carry the TorchDist GEMM+allreduce capability.
    plain_mapping = Mapping(world_size=world_size, rank=rank, tp_size=world_size)
    assert not rowwise_linear(144, plain_mapping).use_fused_gemm_allreduce

    # Probe eligibility at the boundary without creating an oversized GPU group: the
    # dense collective keeps peer pointers for at most eight ranks.
    linear = rowwise_linear(144)
    for tp_size in (8, 9):
        with (
            patch.object(linear, "tp_size", tp_size),
            patch.object(linear, "_gemm_allreduce_global_in_features", 144 * tp_size),
        ):
            linear._refresh_fused_gemm_allreduce()
            assert linear.use_fused_gemm_allreduce == (tp_size == 8)
            assert (linear._gemm_allreduce_group_name is not None) == (tp_size == 8)


def _run_visual_gen_linear(rank: int, world_size: int, cleanup: ExitStack) -> None:
    mapping = VisualGenMapping(world_size=world_size, rank=rank, tp_size=world_size)
    process_group = mapping.tp_group_pg
    # 144 local input features: 16-byte aligned FP8 rows, but not a multiple of 128.
    local_in, out_features = 144, 256
    linear = Linear(
        in_features=local_in * world_size,
        out_features=out_features,
        bias=True,
        dtype=torch.float16,
        mapping=mapping.to_llm_mapping(),
        tensor_parallel_mode=TensorParallelMode.ROW,
        quant_config=_rowwise_config(),
        allreduce_strategy=AllReduceStrategy.NCCL,
    ).cuda()
    assert linear.use_fused_gemm_allreduce
    assert linear._gemm_allreduce_process_group is process_group
    assert linear._gemm_allreduce_group_name == process_group.group_name

    gen = torch.Generator(device="cuda").manual_seed(31 + rank)
    weight = torch.randint(0, 2, (out_features, local_in), generator=gen, device="cuda") * 2 - 1
    linear.weight.data.copy_(weight.to(torch.float8_e4m3fn))
    # Checkpoints share one scale per output channel across the row shards.
    shared = torch.Generator(device="cuda").manual_seed(37)
    linear.weight_scale.data.copy_(
        torch.exp2(-torch.randint(0, 2, (out_features,), generator=shared, device="cuda").float())
    )
    linear.bias.data.copy_(
        torch.randint(-8, 9, (out_features,), generator=shared, device="cuda") / 8
    )
    # The fused path needs FUSED_MIN_ROWS rows, counted over the leading dimensions.
    input = _linear_input(FUSED_MIN_ROWS, local_in, 41 + rank, torch.float16).reshape(
        2, FUSED_MIN_ROWS // 2, local_in
    )

    assert not hasattr(linear, "_torch_dist_fp8_rowwise_gemm_allreduce_runner")
    linear.prepare_fused_gemm_allreduce(input.device)
    runner = linear._torch_dist_fp8_rowwise_gemm_allreduce_runner
    assert isinstance(runner, Fp8RowwiseGemmAllreduceRunner)
    assert runner._prepared_token is not None
    from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
        CUDAGraphRunner,
        CUDAGraphRunnerConfig,
    )

    # No eager fused forward or manual stream warmup before the first capture.
    graph_runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
    cleanup.callback(graph_runner.clear)
    key = graph_runner.get_graph_key(input)
    fused_forward = linear.apply_linear_allreduce
    capturing = []

    def record_fused_call(*args: Any, **kwargs: Any) -> torch.Tensor:
        capturing.append(torch.cuda.is_current_stream_capturing())
        return fused_forward(*args, **kwargs)

    with patch.object(linear, "apply_linear_allreduce", side_effect=record_fused_call):
        graph_runner.capture(key, linear, (input,), {})
    # The runner's own warmup calls are not captured; the graph must record the fused call.
    assert any(capturing)
    for factor in (1, -1, 2):
        scaled = input * factor
        act, act_scale = linear.quant_method._quantize_input(scaled.reshape(-1, local_in))
        expected = _reduced(
            _partial(act, linear.weight, act_scale, linear.weight_scale),
            torch.float16,
            linear.bias,
        )
        output = graph_runner.replay(key, (scaled,), {})
        assert output.shape == (*input.shape[:-1], out_features)
        torch.testing.assert_close(output.reshape(-1, out_features), expected, rtol=0, atol=0)


def _worker(rank: int, world_size: int) -> None:
    cleanup = ExitStack()
    try:
        _run_rejections(rank, world_size)
        _run_exact(rank)
        _run_matches_unfused(rank)
        _run_stream_ordering(rank)
        _run_cuda_graph(rank, cleanup)
        _run_compile(rank)
        _run_linear_gates(rank, world_size)
        _run_visual_gen_linear(rank, world_size, cleanup)
    finally:
        # The pool destroys the process groups later; NCCL communicator finalization waits for
        # captured graphs to release it.
        cleanup.close()


def _run_prepared_linear(rank: int, world_size: int, n: int, k: int) -> None:
    mapping = VisualGenMapping(world_size=world_size, rank=rank, tp_size=world_size)
    linear = _ones_linear(mapping, k, n)
    assert linear.use_fused_gemm_allreduce
    linear.prepare_fused_gemm_allreduce(linear.weight.device)
    runner = linear._torch_dist_fp8_rowwise_gemm_allreduce_runner
    assert isinstance(runner, Fp8RowwiseGemmAllreduceRunner)
    token = runner._prepared_token
    assert token is not None

    # The op finds the group by name and accepts the token bound by the Linear's runner.
    small = torch.full((FUSED_MIN_ROWS, k), 0.875, device="cuda", dtype=torch.bfloat16)
    act, act_scale = linear.quant_method._quantize_input(small)
    output = torch.ops.trtllm.fp8_rowwise_gemm_allreduce(
        act,
        linear.weight,
        act_scale,
        linear.weight_scale,
        torch.bfloat16,
        linear._gemm_allreduce_group_name,
        linear.bias,
        -1,
        token,
    )
    torch.testing.assert_close(output, torch.full_like(output, 32), rtol=0, atol=0)
    # The forward passes the prepared token: a stale one is rejected.
    with patch.object(runner, "_prepared_token", token + 1000):
        with pytest.raises(RuntimeError, match="prepared binding does not match"):
            linear(small)

    # Pre-quantized rows reach the fused forward with their own scales: distinct per-token
    # ones from a producer, or unit ones for bare FP8 rows (never the static input scale).
    linear.input_scale.data.fill_(2.0)
    linear.inv_input_scale.data.fill_(0.5)
    data = torch.ones(FUSED_MIN_ROWS, k, device="cuda").to(torch.float8_e4m3fn)
    per_token_scale = torch.exp2(-(torch.arange(FUSED_MIN_ROWS, device="cuda") % 3) - 1.0 - rank)
    with patch.object(
        linear.quant_method, "apply", wraps=linear.quant_method.apply
    ) as ordinary_call:
        for value, scale in (
            (Fp8PerTokenQuantizedTensor(data, per_token_scale.reshape(-1, 1)), per_token_scale),
            (data, torch.ones_like(per_token_scale)),
        ):
            reference = _reduced(
                _partial(data, linear.weight, scale, linear.weight_scale),
                torch.bfloat16,
                linear.bias,
            )
            torch.testing.assert_close(linear(value), reference, rtol=0, atol=0)
    assert not ordinary_call.called

    # The rowwise method reads only the token and the group name, so it compiles
    # without a graph break. Linear.forward resolves mapping.tp_group outside it,
    # which may break the graph, so the whole module is checked without
    # fullgraph. The default quantizer has no fake kernel; VisualGen uses the
    # tunable one.
    method = linear.quant_method
    tp_group = linear.mapping.tp_group

    @torch.compile(fullgraph=True, backend="eager")
    def fused(x: torch.Tensor) -> torch.Tensor:
        return method.apply_linear_allreduce(linear, x, linear.bias, rank, tp_group)

    expected = torch.full((FUSED_MIN_ROWS, n), 32.0).to(small)
    with patch.object(FP8RowwiseLinearMethod, "use_tunable_quantize", True):
        torch.testing.assert_close(fused(small), expected, rtol=0, atol=0)
        # The token is read per call, not baked in at trace time.
        with patch.object(runner, "_prepared_token", token + 1000):
            with pytest.raises(RuntimeError, match="prepared binding does not match"):
                fused(small)
        compiled = torch.compile(linear, backend="eager")
        torch.testing.assert_close(compiled(small), expected, rtol=0, atol=0)

    capacity = torch.ops.trtllm.gemm_allreduce_workspace_size()
    rows = capacity // (n * torch.bfloat16.itemsize) + 1
    oversized = torch.full((rows, k), 0.875, device="cuda", dtype=torch.bfloat16)
    with patch.object(
        linear.quant_method, "apply", wraps=linear.quant_method.apply
    ) as ordinary_call:
        # The smaller call must reuse fusion after the real capacity fallback.
        for value in (oversized, small):
            output = linear(value)
            assert output.shape == (value.shape[0], n)
            torch.testing.assert_close(output, torch.full_like(output, 32), rtol=0, atol=0)
            assert ordinary_call.call_count == 1
            assert linear.use_fused_gemm_allreduce

    # Every rank runs a call with fewer than FUSED_MIN_ROWS rows unfused (the rowwise GEMM,
    # then the all-reduce) and keeps the binding, so the next call at the bound runs fused.
    for rows, runs_fused in ((FUSED_MIN_ROWS // 2, False), (FUSED_MIN_ROWS, True)):
        value = _linear_input(rows, k, 71 + rank, torch.bfloat16)
        act, act_scale = method._quantize_input(value)
        reference = _reduced(
            _partial(act, linear.weight, act_scale, linear.weight_scale),
            torch.bfloat16,
            linear.bias,
        )
        with (
            patch.object(method, "apply", wraps=method.apply) as unfused_call,
            patch.object(
                method, "apply_linear_allreduce", wraps=method.apply_linear_allreduce
            ) as fused_call,
        ):
            output = linear(value)
        calls = torch.tensor([unfused_call.call_count, fused_call.call_count], device="cuda")
        gathered = [torch.empty_like(calls) for _ in range(world_size)]
        dist.all_gather(gathered, calls)
        expected_calls = [0, 1] if runs_fused else [1, 0]
        assert all(rank_calls.tolist() == expected_calls for rank_calls in gathered), (
            f"rows={rows}: (apply, fused) calls per rank {[c.tolist() for c in gathered]}"
        )
        torch.testing.assert_close(output, reference, rtol=0, atol=0)
        assert linear.use_fused_gemm_allreduce


def _run_subgroup_bias(rank: int, world_size: int) -> None:
    """On a group of the last two ranks, its rank 0 adds the bias, not global rank 0."""
    members = [world_size - 2, world_size - 1]
    # Every rank creates the group; the runner needs its CPU backend.
    group = dist.new_group(members, backend="cuda:nccl,cpu:gloo")
    if rank not in members:
        return
    assert isinstance(group, dist.ProcessGroup)
    try:
        n = 192
        # Each member builds both members' operands to form the group sum without a
        # collective. Every rank passes its own bias; only the first member's is added.
        operands = [_exact_operands(17, n, 144, 61 + member) for member in members]
        biases = [_exact_bias(n, torch.bfloat16) + member for member in members]
        total = _partial(*operands[0]) + _partial(*operands[1]) + biases[0].double()
        expected = total.to(torch.bfloat16)
        assert torch.equal(expected.double(), total)
        runner = Fp8RowwiseGemmAllreduceRunner(torch.bfloat16, group, torch.device("cuda"))
        assert runner.prepare(n)
        index = members.index(rank)
        output = torch.ops.trtllm.fp8_rowwise_gemm_allreduce(
            *operands[index],
            torch.bfloat16,
            group.group_name,
            biases[index],
            -1,
            runner._prepared_token,
        )
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
    finally:
        dist.destroy_process_group(group)


def _prepared_worker(rank: int, world_size: int) -> None:
    cleanup = ExitStack()
    try:
        group_name = dist.group.WORLD.group_name
        raw = torch.classes.trtllm.Fp8RowwiseGemmAllreduceRunner(
            torch.bfloat16, dist.group.WORLD.boxed()
        )
        num_configs = raw.get_num_configs()
        assert num_configs > 1
        n, k = 1024, 144
        with pytest.raises(RuntimeError, match="launch configurations must match across ranks"):
            raw.prepare_gemm(n, rank, rank % 2)
        # The wrapper resolves an index-less device to the current one.
        runner = Fp8RowwiseGemmAllreduceRunner(
            torch.bfloat16, dist.group.WORLD, torch.device("cuda")
        )
        assert runner.device.index == rank
        assert runner.prepare(n)
        token = runner._prepared_token
        # The default is the largest tile along the tokens, whatever M is. The runner lists its
        # configs in the key order of its std::map registry, which sorts the SM90 tiles by shape,
        # so that tile has the last index.
        assert raw.prepare_gemm(n, rank, num_configs - 1) == token
        assert raw.prepare_gemm(n, rank, 0) != token

        operands = [_exact_operands(m, n, k, 50 * m + rank) for m in (1, 501, 17)]
        expected = [_reduced(_partial(*values), torch.bfloat16) for values in operands]
        # More streams than the workspace limit proves prepared execution does
        # not allocate a new binding per stream. Ranks use different streams.
        streams = [torch.cuda.Stream() for _ in range(18)]
        outputs = []
        for index in range(len(streams)):
            stream = streams[(index + rank) % len(streams)]
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                if index % world_size == rank:
                    torch.cuda._sleep(100_000)
                outputs.append(runner(*operands[index % len(operands)]))
        torch.cuda.synchronize()
        for index, output in enumerate(outputs):
            torch.testing.assert_close(output, expected[index % len(operands)], rtol=0, atol=0)

        # Back-to-back calls on one binding, queued on one stream with no host sync between
        # them. M changes from call to call and every call has new operands, but each call
        # reuses the stage tiles and tile flags of the previous one. N=320 with tactic 0 (the
        # 128x16 tile) leaves cluster padding tiles, and M=2048 makes some warp groups end on
        # one. These calls exercise the end-of-kernel sync; no test can force the peer stall
        # that the sync guards against.
        padded_n = 320
        padded_token = raw.prepare_gemm(padded_n, rank, 0)
        assert padded_token >= 0
        queued = [
            _exact_operands(m, padded_n, k, 60 * index + rank)
            for index, m in enumerate((2048, 1, 501, 2048, 17, 2048))
        ]
        queued_expected = [_reduced(_partial(*values), torch.bfloat16) for values in queued]
        queued_outputs = [raw.run_prepared(*values, None, 0, padded_token) for values in queued]
        for output, reference in zip(queued_outputs, queued_expected):
            torch.testing.assert_close(output, reference, rtol=0, atol=0)

        act, weight, act_scale, weight_scale = operands[0]
        # An empty GEMM still checks its binding.
        empty = raw.run_prepared(act[:0], weight, act_scale[:0], weight_scale, None, -1, token)
        assert empty.shape == (0, n) and empty.dtype == torch.bfloat16
        for rows in (1, 0):
            for bad_tactic, bad_token, bad_n in (
                (0, token, n),
                (-1, token + 1, n),
                (-1, token, 64),
            ):
                with pytest.raises(RuntimeError, match="prepared binding does not match"):
                    raw.run_prepared(
                        act[:rows],
                        weight[:bad_n],
                        act_scale[:rows],
                        weight_scale[:bad_n],
                        None,
                        bad_tactic,
                        bad_token,
                    )

        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        cleanup.callback(graph.reset)
        with pytest.raises(RuntimeError, match="preparation must run before CUDA graph capture"):
            with torch.cuda.graph(graph, stream=capture_stream):
                raw.prepare_gemm(n, rank, -1)
        # No stream-specific preparation is needed before capture.
        act, weight, act_scale, weight_scale = operands[1]
        partial = _partial(act, weight, act_scale, weight_scale)
        factors = (1.0, -2.0)
        replayed = [_reduced(partial * factor, torch.bfloat16) for factor in factors]
        static_scale = act_scale.clone()
        graph = torch.cuda.CUDAGraph()
        cleanup.callback(graph.reset)
        with torch.cuda.graph(graph, stream=capture_stream):
            captured = runner(act, weight, static_scale, weight_scale)
        # A later binding must not invalidate addresses embedded in this graph.
        assert raw.prepare_gemm(192, rank, -1) >= 0
        for factor, reference in zip(factors, replayed):
            static_scale.copy_(act_scale * factor)
            graph.replay()
            torch.testing.assert_close(captured, reference, rtol=0, atol=0)

        # A compiled forward traces the op with the token fixed at setup.
        @torch.compile(fullgraph=True, backend="eager")
        def fused(act: torch.Tensor, act_scale: torch.Tensor) -> torch.Tensor:
            return torch.ops.trtllm.fp8_rowwise_gemm_allreduce(
                act, weight, act_scale, weight_scale, torch.bfloat16, group_name, None, -1, token
            )

        torch.testing.assert_close(fused(act, act_scale), replayed[0], rtol=0, atol=0)

        if world_size >= 4:
            _run_subgroup_bias(rank, world_size)
        if world_size == 2:
            capacity = torch.ops.trtllm.gemm_allreduce_workspace_size()
            row_bytes = n * torch.bfloat16.itemsize
            rows = capacity // row_bytes + 1
            oversized = torch.ones(rows, k, device="cuda").to(torch.float8_e4m3fn)
            with pytest.raises(
                RuntimeError,
                match=f"TRTLLM_GEMM_ALLREDUCE_WORKSPACE_SIZE to at least {rows * row_bytes} bytes",
            ):
                raw.run_prepared(
                    oversized,
                    weight,
                    torch.ones(rows, device="cuda"),
                    weight_scale,
                    None,
                    -1,
                    token,
                )
            del oversized
            _run_prepared_linear(rank, world_size, n, k)
    finally:
        cleanup.close()


def _workspace_limit_worker(rank: int, world_size: int) -> None:
    assert world_size == 2
    cleanup = ExitStack()
    try:
        # Widths 60 and 2**32 + 64 fail to prepare (every run needs N % 8 == 0 and an int N)
        # without taking a slot, so all 16 width-64 bindings below still fit.
        raw = torch.classes.trtllm.Fp8RowwiseGemmAllreduceRunner(
            torch.bfloat16, dist.group.WORLD.boxed()
        )
        with pytest.raises(RuntimeError, match="N % 8"):
            raw.prepare_gemm(60, rank, -1)
        with pytest.raises(RuntimeError, match="INT_MAX"):
            raw.prepare_gemm(2**32 + 64, rank, -1)
        act, weight, act_scale, weight_scale = _exact_operands(1, 64, 128, 3 + rank)
        expected = _reduced(_partial(act, weight, act_scale, weight_scale), torch.bfloat16)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            _gemm_allreduce(act, weight, act_scale, weight_scale, torch.bfloat16)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        cleanup.callback(graph.reset)
        with torch.cuda.graph(graph, stream=stream):
            captured = _gemm_allreduce(act, weight, act_scale, weight_scale, torch.bfloat16)
        streams = [stream]
        for _ in range(16):
            stream = torch.cuda.Stream()
            streams.append(stream)  # Keep CUDA stream IDs distinct.
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                if len(streams) == 17:
                    with pytest.raises(RuntimeError, match="workspace slot limit"):
                        _gemm_allreduce(act, weight, act_scale, weight_scale, torch.bfloat16)
                else:
                    _gemm_allreduce(act, weight, act_scale, weight_scale, torch.bfloat16)
        torch.cuda.synchronize()

        # Preparation agrees on the exhaustion and keeps the Linear unfused.
        linear = _ones_linear(VisualGenMapping(world_size=2, rank=rank, tp_size=2), 144, 64)
        assert linear.use_fused_gemm_allreduce
        # At the row bound, so only the failed preparation keeps these calls unfused.
        input = torch.full((FUSED_MIN_ROWS, 144), 0.875, device="cuda", dtype=torch.bfloat16)
        linear.prepare_fused_gemm_allreduce(input.device)
        assert not linear.use_fused_gemm_allreduce
        torch.testing.assert_close(
            linear(input), torch.full((FUSED_MIN_ROWS, 64), 32.0).to(input), rtol=0, atol=0
        )
        from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
            CUDAGraphRunner,
            CUDAGraphRunnerConfig,
        )

        graph_runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
        cleanup.callback(graph_runner.clear)
        key = graph_runner.get_graph_key(input)
        graph_runner.capture(key, linear, (input,), {})
        torch.testing.assert_close(
            graph_runner.replay(key, (input,), {}),
            torch.full((FUSED_MIN_ROWS, 64), 32.0).to(input),
            rtol=0,
            atol=0,
        )
        # Existing raw graph bindings survive.
        graph.replay()
        torch.testing.assert_close(captured, expected, rtol=0, atol=0)
    finally:
        cleanup.close()


def _run_on_fresh_ranks(world_size: int, worker: Callable[[int, int], None]) -> None:
    # Workspace bindings outlive the pool's reset between tests, so every worker gets fresh
    # ranks with their own slots. Spawned imports inherit these flags; collection and other
    # tests do not.
    with patch.dict(os.environ, _WORKER_ENV):
        run_distributed(
            world_size,
            worker,
            dist_backend="cuda:nccl,cpu:gloo",
            reuse=False,
            preload=("tensorrt_llm",),
        )


def _run_multi_gpu(world_size: int) -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < world_size:
        pytest.skip(f"Requires {world_size} GPUs, have {torch.cuda.device_count()}")
    if torch.cuda.get_device_capability(0) != (9, 0):
        pytest.skip("FP8 rowwise GEMM+allreduce supports SM90 only")
    if not ipc_nvls_supported():
        pytest.skip("NVLS multicast is not supported")

    _run_on_fresh_ranks(world_size, _prepared_worker)
    _run_on_fresh_ranks(world_size, _worker)


@pytest.mark.gpu2
def test_fp8_rowwise_gemm_allreduce_two_ranks() -> None:
    _run_multi_gpu(world_size=2)
    # Exhaust the process-lifetime slots in fresh workers.
    _run_on_fresh_ranks(2, _workspace_limit_worker)


@pytest.mark.gpu4
@pytest.mark.parametrize("world_size", [3, 4])
def test_fp8_rowwise_gemm_allreduce_multicast(world_size: int) -> None:
    _run_multi_gpu(world_size=world_size)

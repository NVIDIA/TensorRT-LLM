# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TorchDist rendezvous tests for fused GEMM + all-reduce.

These tests intentionally use the same multi-backend ProcessGroup configuration
as VisualGen: CPU collectives route through Gloo and CUDA collectives through
NCCL.
"""

# Configure import-time TRT-LLM flags while preserving the caller's environment.
# ruff: noqa: E402

import os
from collections.abc import Iterator

_ORIGINAL_ENV = {
    name: os.environ.get(name)
    for name in ("TLLM_DISABLE_MPI", "TRTLLM_GEMM_ALLREDUCE_FUSION_ENABLED")
}
os.environ["TLLM_DISABLE_MPI"] = "1"
os.environ["TRTLLM_GEMM_ALLREDUCE_FUSION_ENABLED"] = "1"

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils.util import skip_pre_blackwell

from tensorrt_llm._torch.custom_ops.torch_custom_ops import Fp4GemmAllreduceRunner
from tensorrt_llm._torch.modules.linear import Linear, TensorParallelMode
from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping
from tensorrt_llm.bindings import ipc_nvls_supported
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.quantization.utils.fp4_utils import FP4GemmType


@pytest.fixture(autouse=True, scope="module")
def _cleanup_env() -> Iterator[None]:
    yield
    for name, value in _ORIGINAL_ENV.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def _init_dist(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="cuda:nccl,cpu:gloo", rank=rank, world_size=world_size)


def _assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=6.25e-2)


def _run_raw_runner(rank: int, world_size: int) -> None:
    process_group = dist.group.WORLD
    for dtype in (torch.float16, torch.bfloat16):
        torch.manual_seed(1234 + rank)
        input = torch.randn(257, 1024, device="cuda", dtype=dtype)
        weight = torch.randn(512, 1024, device="cuda", dtype=dtype)

        expected = input @ weight.t()
        dist.all_reduce(expected, group=process_group)

        runner = torch.classes.trtllm.GemmAllreduceRunner(dtype, dtype, process_group.boxed())
        assert runner.get_num_configs() > 0

        # Enqueue different generations without a host synchronization between
        # them: an identical second input would hide stale peer-stage reads.
        inputs = [input, -input, input * 2, -input * 2]
        outputs = [runner.run_gemm(value, weight, -1) for value in inputs]
        for output, factor in zip(outputs, (1, -1, 2, -2)):
            _assert_close(output, expected * factor)

        with pytest.raises(RuntimeError, match="same CUDA device"):
            runner.run_gemm(input, weight.to(f"cuda:{(rank + 1) % world_size}"), -1)

        # The operand device, rather than the caller's current device, owns
        # allocations, launches, and the output copy.
        torch.cuda.set_device((rank + 1) % world_size)
        try:
            output = runner.run_gemm(input, weight, -1)
        finally:
            torch.cuda.set_device(rank)
        _assert_close(output, expected)

        if dtype == torch.float16:
            cold_stream = torch.cuda.Stream()
            cold_stream.wait_stream(torch.cuda.current_stream())
            selected_stream = cold_stream if rank == 0 else torch.cuda.current_stream()
            with torch.cuda.stream(selected_stream):
                with pytest.raises(RuntimeError, match="stream bindings differ across ranks"):
                    runner.run_gemm(input, weight, -1)
            # The failed agreement must not change any rank's original binding.
            _assert_close(runner.run_gemm(input, weight, -1), expected)

        streams = [torch.cuda.Stream() for _ in range(2)]
        for stream in streams:
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                runner.run_gemm(input, weight, -1)
        torch.cuda.synchronize()
        outputs = []
        for stream, value in zip(streams, inputs[:2]):
            with torch.cuda.stream(stream):
                if (stream is streams[0]) == (rank == 0):
                    torch.cuda._sleep(1_000_000)
                outputs.append(runner.run_gemm(value, weight, -1))
        torch.cuda.synchronize()
        _assert_close(outputs[0], expected)
        _assert_close(outputs[1], -expected)

        capture_stream = torch.cuda.Stream(priority=-1)
        capture_stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with pytest.raises(RuntimeError, match="warmed up on the capture stream"):
            with torch.cuda.graph(graph, stream=capture_stream):
                runner.run_gemm(input, weight, -1)
        with torch.cuda.stream(capture_stream):
            runner.run_gemm(input, weight, -1)
        torch.cuda.current_stream().wait_stream(capture_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            captured_output = runner.run_gemm(input, weight, -1)
        for _ in range(2):
            graph.replay()
            _assert_close(captured_output, expected)

    for output_dtype in (torch.float16, torch.bfloat16):
        with pytest.raises(RuntimeError, match="Per-tensor FP8.*requires scales"):
            torch.classes.trtllm.GemmAllreduceRunner(
                torch.float8_e4m3fn, output_dtype, process_group.boxed()
            )


def _quantize_weight_128x128(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference FP8 quantization matching FP8_BLOCK_SCALES checkpoints."""
    n, k = weight.shape
    quantized = torch.empty_like(weight, dtype=torch.float8_e4m3fn)
    scales = torch.empty(
        ((n + 127) // 128, (k + 127) // 128), dtype=torch.float32, device=weight.device
    )
    for n_block in range(scales.shape[0]):
        for k_block in range(scales.shape[1]):
            block = weight[n_block * 128 : (n_block + 1) * 128, k_block * 128 : (k_block + 1) * 128]
            scale = block.abs().max().float().clamp_min(torch.finfo(torch.float32).tiny) / 448.0
            scales[n_block, k_block] = scale
            quantized[n_block * 128 : (n_block + 1) * 128, k_block * 128 : (k_block + 1) * 128] = (
                block.float() / scale
            ).to(torch.float8_e4m3fn)
    return quantized, scales


def _run_fp8_blockscale_runner(rank: int) -> None:
    process_group = dist.group.WORLD
    torch.manual_seed(1357 + rank)
    m, n, k = 257, 512, 1024
    # One nonzero per K=128 block makes each partial exactly +/-1. Power-of-two
    # scales keep every local and rank-reduced sum a half-integer of magnitude
    # at most 64 (four ranks), exactly representable in BF16 even under replay
    # scaling. Vary scales along both axes to detect layout/scale mistakes.
    input = torch.zeros(m, k // 128, 128, device="cuda")
    positions = torch.arange(m, device="cuda") % 128
    input.scatter_(2, positions[:, None, None].expand(m, k // 128, 1), 1)
    input_fp8 = input.reshape(m, k).to(torch.float8_e4m3fn)
    weight_fp8 = (torch.randint(0, 2, (n, k), device="cuda") * 2 - 1).to(torch.float8_e4m3fn)
    padded_m = (m + 3) // 4 * 4
    input_scale = 2.0 ** (
        (
            torch.arange(k // 128, device="cuda")[:, None]
            + torch.arange(padded_m, device="cuda")[None, :]
        )
        % 2
    )
    weight_scale = 2.0 ** (
        (
            torch.arange(n // 128, device="cuda")[:, None]
            + torch.arange(k // 128, device="cuda")[None, :]
        )
        % 2
        - 1
    )

    # The Hopper kernel scales every K=128 partial before adding it to the
    # FP32 accumulator. Reproduce that order rather than dequantizing the
    # complete operands and issuing one matmul.
    expected = torch.zeros(m, n, device="cuda", dtype=torch.float32)
    padded_m = (m + 3) // 4 * 4
    input_scale = input_scale.view(k // 128, padded_m)
    for k_block in range(k // 128):
        partial = (
            input_fp8[:, k_block * 128 : (k_block + 1) * 128].float()
            @ weight_fp8[:, k_block * 128 : (k_block + 1) * 128].float().t()
        )
        row_scale = input_scale[k_block, :m, None]
        column_scale = weight_scale[:, k_block].repeat_interleave(128)[:n]
        expected += partial * row_scale * column_scale[None, :]
    expected = expected.to(torch.bfloat16)
    dist.all_reduce(expected, group=process_group)

    runner = torch.classes.trtllm.Fp8BlockScaleGemmAllreduceRunner(
        torch.bfloat16, process_group.boxed()
    )
    assert runner.get_num_configs() > 0
    empty = runner.run_gemm(input_fp8[:0], weight_fp8, input_scale[:, :0], weight_scale, -1)
    assert empty.shape == (0, n)
    assert empty.dtype == torch.bfloat16 and empty.device == input_fp8.device
    for operand in (input_fp8, weight_fp8):
        storage = torch.empty(operand.numel() + 1, device=operand.device, dtype=operand.dtype)
        offset = storage[1:].view_as(operand)
        offset.copy_(operand)
        assert offset.is_contiguous() and offset.data_ptr() % 16 != 0
        with pytest.raises(RuntimeError, match="16-byte aligned"):
            runner.run_gemm(
                offset if operand is input_fp8 else input_fp8,
                offset if operand is weight_fp8 else weight_fp8,
                input_scale,
                weight_scale,
                -1,
            )
    scales = [input_scale, input_scale * 2, input_scale * 4]
    outputs = [runner.run_gemm(input_fp8, weight_fp8, scale, weight_scale, -1) for scale in scales]
    for output, factor in zip(outputs, (1, 2, 4)):
        torch.testing.assert_close(output, expected * factor, rtol=0, atol=0)

    # This output fits 128 MiB but needs more tile flags than the old
    # synthetic 4096x16384 cache shape. Reuse the same N with a larger M.
    n, k = 16320, 128
    weight_fp8 = torch.ones(n, k, device="cuda", dtype=torch.float8_e4m3fn)
    weight_scale = torch.ones((n + 127) // 128, 1, device="cuda")
    for m in (4096, 4097):
        input_fp8 = torch.ones(m, k, device="cuda", dtype=torch.float8_e4m3fn)
        input_scale = torch.ones((m + 3) // 4 * 4, device="cuda")
        output = runner.run_gemm(input_fp8, weight_fp8, input_scale, weight_scale, -1)
        torch.testing.assert_close(
            output, torch.full_like(output, k * process_group.size()), rtol=0, atol=0
        )

    # Full-residency cooperative kernels on different streams must follow the
    # same generation order across ranks, even with opposite local delays.
    streams = [torch.cuda.Stream() for _ in range(2)]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            runner.run_gemm(input_fp8, weight_fp8, input_scale, weight_scale, -1)
    torch.cuda.synchronize()
    doubled_scale = input_scale * 2
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    outputs = []
    for index, stream in enumerate(streams):
        with torch.cuda.stream(stream):
            if index == rank % 2:
                torch.cuda._sleep(1_000_000)
            outputs.append(
                runner.run_gemm(
                    input_fp8,
                    weight_fp8,
                    input_scale if index == 0 else doubled_scale,
                    weight_scale,
                    -1,
                )
            )
    torch.cuda.synchronize()
    for index, output in enumerate(outputs):
        torch.testing.assert_close(
            output,
            torch.full_like(output, k * process_group.size() * (index + 1)),
            rtol=0,
            atol=0,
        )

    # Reuse a warmed lane for capture and replay the cooperative multi-wave
    # tail case with changing scales. Keep replays explicitly ordered.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=streams[0]):
        captured = runner.run_gemm(input_fp8, weight_fp8, input_scale, weight_scale, -1)
    for factor in (1, 2):
        with torch.cuda.stream(streams[0]):
            input_scale.fill_(factor)
            graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            captured,
            torch.full_like(captured, k * process_group.size() * factor),
            rtol=0,
            atol=0,
        )


def _run_distinct_process_groups(rank: int) -> None:
    groups = [dist.new_group([0, 1], backend="cuda:nccl,cpu:gloo") for _ in range(2)]
    torch.manual_seed(4321 + rank)
    input = torch.randn(8, 128, device="cuda", dtype=torch.float16)
    weight = torch.randn(64, 128, device="cuda", dtype=torch.float16)

    for process_group in groups:
        assert isinstance(process_group, dist.ProcessGroup)
        expected = input @ weight.t()
        dist.all_reduce(expected, group=process_group)
        runner = torch.classes.trtllm.GemmAllreduceRunner(
            torch.float16, torch.float16, process_group.boxed()
        )
        output = runner.run_gemm(input, weight, -1)
        _assert_close(output, expected)


def _run_visual_gen_linear(rank: int, world_size: int) -> None:
    mapping = VisualGenMapping(world_size=world_size, rank=rank, tp_size=world_size)

    # VisualGen's CUDA DeviceMesh inherits both backends from the world group.
    process_group = mapping.tp_group_pg
    cpu_token = torch.tensor([rank + 1], dtype=torch.int32)
    dist.all_reduce(cpu_token, group=process_group)
    assert cpu_token.item() == world_size * (world_size + 1) // 2

    linear = Linear(
        in_features=128 * world_size,
        out_features=64,
        bias=True,
        dtype=torch.float16,
        mapping=mapping,
        tensor_parallel_mode=TensorParallelMode.ROW,
        allreduce_strategy=AllReduceStrategy.NCCL,
    ).cuda()
    assert linear.use_fused_gemm_allreduce
    assert linear._gemm_allreduce_process_group is process_group

    torch.manual_seed(9876 + rank)
    input = torch.randn(2, 4, 128, device="cuda", dtype=torch.float16)
    linear.weight.data.normal_()
    linear.bias.data.fill_(0.5)

    expected = torch.nn.functional.linear(input, linear.weight)
    dist.all_reduce(expected, group=process_group)

    # This attribute is created only by
    # UnquantizedLinearMethod.apply_linear_allreduce. Its transition proves the
    # forward did not take the ordinary GEMM + AllReduce fallback.
    assert not hasattr(linear, "_torch_dist_gemm_allreduce_runner")
    from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
        CUDAGraphRunner,
        CUDAGraphRunnerConfig,
    )

    # No eager fused forward or manual stream warmup before the first capture.
    graph_runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
    key = graph_runner.get_graph_key(input)
    graph_runner.capture(key, linear, (input,), {})
    assert linear._torch_dist_gemm_allreduce_runner is not None
    for factor in (1, -1, 2):
        output = graph_runner.replay(key, (input * factor,), {})
        _assert_close(output, expected * factor + linear.bias)


def _run_linear_fallbacks(rank: int, world_size: int) -> None:
    from unittest.mock import PropertyMock, patch

    # Initialize the VisualGen mesh before the generic Mapping fallback probe.
    mapping = VisualGenMapping(world_size=world_size, rank=rank, tp_size=world_size)

    # Exercise the missing-group guard even when Mapping returns DeviceMeshTopology.
    plain = Linear(
        128, 64, dtype=torch.float16, mapping=Mapping(), enable_gemm_allreduce_fusion=False
    )
    assert not plain.use_fused_gemm_allreduce
    plain_mapping = Mapping(world_size=world_size, rank=rank, tp_size=world_size)
    with patch.object(
        type(plain_mapping),
        "tp_group_pg",
        new_callable=PropertyMock,
        side_effect=NotImplementedError("tp_group_pg"),
    ) as missing_group:
        plain_tp = Linear(
            128 * world_size,
            64,
            dtype=torch.float16,
            mapping=plain_mapping,
            tensor_parallel_mode=TensorParallelMode.ROW,
            allreduce_strategy=AllReduceStrategy.NCCL,
            enable_gemm_allreduce_fusion=True,
        )
        missing_group.assert_called()
        assert not plain_tp.use_fused_gemm_allreduce
    linear = Linear(
        in_features=128 * world_size + 1,
        out_features=64,
        bias=False,
        dtype=torch.float16,
        mapping=mapping,
        tensor_parallel_mode=TensorParallelMode.ROW,
        allreduce_strategy=AllReduceStrategy.NCCL,
    ).cuda()
    assert not linear.use_fused_gemm_allreduce
    linear.weight.data.fill_(1)
    input = torch.ones(3, linear.in_features, device="cuda", dtype=torch.float16)
    torch.testing.assert_close(
        linear(input), torch.full((3, 64), 128 * world_size + 1, device="cuda", dtype=torch.float16)
    )

    # Model an OSS_CUTLASS_ALLREDUCE_GEMM=OFF installation at class lookup.

    with patch.object(
        type(torch.classes.trtllm),
        "__getattr__",
        side_effect=RuntimeError("class is not registered"),
    ):
        linear = Linear(
            128 * world_size,
            64,
            bias=False,
            dtype=torch.float16,
            mapping=mapping,
            tensor_parallel_mode=TensorParallelMode.ROW,
            allreduce_strategy=AllReduceStrategy.NCCL,
        )
        assert not linear.use_fused_gemm_allreduce


def _run_nccl_only_rejection() -> None:
    group = dist.new_group(backend="nccl")
    assert isinstance(group, dist.ProcessGroup)
    try:
        with pytest.raises(RuntimeError, match="CPU collective backend"):
            torch.classes.trtllm.GemmAllreduceRunner(torch.float16, torch.float16, group.boxed())
        with pytest.raises(RuntimeError, match="CPU collective backend"):
            torch.classes.trtllm.Fp8BlockScaleGemmAllreduceRunner(torch.bfloat16, group.boxed())
    finally:
        dist.destroy_process_group(group)


def _run_visual_gen_fp8_blockscale_linear(
    rank: int, world_size: int, *, expect_fallback: bool = False
) -> None:
    mapping = VisualGenMapping(world_size=world_size, rank=rank, tp_size=world_size)
    process_group = mapping.tp_group_pg
    linear = Linear(
        in_features=128 * (world_size + 1),
        out_features=256,
        bias=True,
        dtype=torch.bfloat16,
        mapping=mapping,
        tensor_parallel_mode=TensorParallelMode.ROW,
        quant_config=QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES),
        allreduce_strategy=AllReduceStrategy.NCCL,
    ).cuda()
    assert linear.use_fused_gemm_allreduce

    torch.manual_seed(8642 + rank)
    # Uneven row-parallel shards retain aligned but rank-local K (256/128).
    local_k = linear.weight.shape[1]
    assert local_k == (256 if rank == 0 else 128)
    input = torch.randn(2, 5, local_k, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(256, local_k, device="cuda", dtype=torch.bfloat16)
    weight_fp8, weight_scale = _quantize_weight_128x128(weight)
    linear.bias.data.fill_(0.5)
    linear.weight.data.copy_(weight_fp8)
    linear.weight_scale.data.copy_(weight_scale)

    input_2d = input.reshape(-1, input.shape[-1])
    input_fp8, input_scale = torch.ops.trtllm.fp8_quantize_1x128(input_2d)
    expected = torch.zeros(input_2d.shape[0], weight.shape[0], device="cuda", dtype=torch.float32)
    padded_m = (input_2d.shape[0] + 3) // 4 * 4
    input_scale = input_scale[: padded_m * (input_2d.shape[1] // 128)].view(
        input_2d.shape[1] // 128, padded_m
    )
    for k_block in range(input_2d.shape[1] // 128):
        partial = (
            input_fp8[:, k_block * 128 : (k_block + 1) * 128].float()
            @ weight_fp8[:, k_block * 128 : (k_block + 1) * 128].float().t()
        )
        row_scale = input_scale[k_block, : input_2d.shape[0], None]
        column_scale = weight_scale[:, k_block].repeat_interleave(128)
        expected += partial * row_scale * column_scale[None, :]
    expected = expected.to(torch.bfloat16)
    dist.all_reduce(expected, group=process_group)
    expected = expected.reshape(*input.shape[:-1], weight.shape[0]) + linear.bias

    assert not hasattr(linear, "_torch_dist_fp8_blockscale_gemm_allreduce_runner")
    output = linear(input)
    assert linear.use_fused_gemm_allreduce == (not expect_fallback)
    assert linear._torch_dist_fp8_blockscale_gemm_allreduce_runner is not None
    torch.testing.assert_close(output, expected, rtol=2e-2, atol=1.25e-1)


def _worker(rank: int, world_size: int, port: int, include_visual_gen: bool) -> None:
    try:
        _init_dist(rank, world_size, port)
        _run_nccl_only_rejection()
        _run_raw_runner(rank, world_size)
        _run_fp8_blockscale_runner(rank)
        if world_size == 2:
            _run_distinct_process_groups(rank)
        if include_visual_gen:
            _run_linear_fallbacks(rank, world_size)
            _run_visual_gen_linear(rank, world_size)
            _run_visual_gen_fp8_blockscale_linear(rank, world_size)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _workspace_limit_worker(rank: int, port: int) -> None:
    try:
        _init_dist(rank, 2, port)
        runner = torch.classes.trtllm.GemmAllreduceRunner(
            torch.float16, torch.float16, dist.group.WORLD.boxed()
        )
        input = torch.ones(1, 128, device="cuda", dtype=torch.float16)
        weight = torch.ones(64, 128, device="cuda", dtype=torch.float16)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            runner.run_gemm(input, weight, -1)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = runner.run_gemm(input, weight, -1)
        streams = [stream]
        for _ in range(16):
            stream = torch.cuda.Stream()
            streams.append(stream)  # Keep CUDA stream IDs distinct.
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                if len(streams) == 17:
                    with pytest.raises(RuntimeError, match="workspace slot limit"):
                        runner.run_gemm(input, weight, -1)
                else:
                    runner.run_gemm(input, weight, -1)
        torch.cuda.synchronize()
        mapping = VisualGenMapping(world_size=2, rank=rank, tp_size=2)
        linear = Linear(
            256,
            64,
            bias=True,
            dtype=torch.float16,
            mapping=mapping,
            tensor_parallel_mode=TensorParallelMode.ROW,
            allreduce_strategy=AllReduceStrategy.NCCL,
        ).cuda()
        linear.weight.data.fill_(1)
        linear.bias.data.fill_(0.5)
        assert linear.use_fused_gemm_allreduce
        torch.testing.assert_close(linear(input), torch.full_like(captured, 256.5), rtol=0, atol=0)
        assert not linear.use_fused_gemm_allreduce
        from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
            CUDAGraphRunner,
            CUDAGraphRunnerConfig,
        )

        graph_runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
        key = graph_runner.get_graph_key(input)
        graph_runner.capture(key, linear, (input,), {})
        torch.testing.assert_close(
            graph_runner.replay(key, (input,), {}), torch.full_like(captured, 256.5), rtol=0, atol=0
        )
        # Quantized dispatch must fall back too; existing raw graph bindings survive.
        _run_visual_gen_fp8_blockscale_linear(rank, 2, expect_fallback=True)
        graph.replay()
        torch.testing.assert_close(captured, torch.full_like(captured, 256), rtol=0, atol=0)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _run_multi_gpu(world_size: int, include_visual_gen: bool = False) -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < world_size:
        pytest.skip(f"Requires {world_size} GPUs, have {torch.cuda.device_count()}")
    if torch.cuda.get_device_capability(0) != (9, 0):
        pytest.skip("TorchDist fused GEMM+allreduce currently supports SM90 only")
    if not ipc_nvls_supported():
        pytest.skip("NVLS multicast is not supported")

    from ._visual_gen_dist_utils import spawn_with_retry

    spawn_with_retry(
        lambda port: mp.spawn(
            _worker,
            args=(world_size, port, include_visual_gen),
            nprocs=world_size,
            join=True,
        )
    )


@pytest.mark.gpu2
def test_torchdist_gemm_allreduce_and_visual_gen_linear() -> None:
    _run_multi_gpu(world_size=2, include_visual_gen=True)
    # Exhaust the process-lifetime cache in fresh workers so the other cases
    # can still exercise their normal allocations.
    from ._visual_gen_dist_utils import spawn_with_retry

    spawn_with_retry(
        lambda port: mp.spawn(_workspace_limit_worker, args=(port,), nprocs=2, join=True)
    )


@pytest.mark.gpu4
def test_torchdist_gemm_allreduce_four_ranks() -> None:
    _run_multi_gpu(world_size=4)


def _fp4_worker(rank: int, port: int) -> None:
    try:
        _init_dist(rank, 2, port)
        torch.manual_seed(1234 + rank)
        x = torch.randn(256, 512, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(128, 512, dtype=torch.bfloat16, device="cuda")
        x_scale = (448 * 6) / x.abs().max().float()
        w_scale = (448 * 6) / w.abs().max().float()
        x_fp4, x_sf = torch.ops.trtllm.fp4_quantize(x, x_scale, 16, False)
        w_fp4, w_sf = torch.ops.trtllm.fp4_quantize(w, w_scale, 16, False)
        alpha = 1.0 / (x_scale * w_scale)
        assert alpha.item() != 1.0
        expected = torch.ops.trtllm.fp4_gemm(
            x_fp4, w_fp4, x_sf, w_sf, alpha, FP4GemmType.W4A4_NVFP4_NVFP4, torch.bfloat16
        )
        dist.all_reduce(expected)
        runner = Fp4GemmAllreduceRunner(torch.bfloat16, process_group=dist.group.WORLD)
        output = runner.forward([x_fp4, w_fp4, x_sf, w_sf, alpha])
        _assert_close(output, expected)
        group = dist.new_group(backend="nccl")
        try:
            with pytest.raises(RuntimeError, match="CPU collective backend"):
                Fp4GemmAllreduceRunner(torch.bfloat16, process_group=group)
        finally:
            dist.destroy_process_group(group)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@skip_pre_blackwell
@pytest.mark.gpu2
def test_torchdist_fp4_gemm_allreduce() -> None:
    if torch.cuda.device_count() < 2 or not ipc_nvls_supported():
        pytest.skip("Requires two NVLS-capable Blackwell GPUs")
    from ._visual_gen_dist_utils import spawn_with_retry

    spawn_with_retry(lambda port: mp.spawn(_fp4_worker, args=(port,), nprocs=2, join=True))

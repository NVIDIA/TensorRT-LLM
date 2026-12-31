# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TorchDist rendezvous tests for fused GEMM + all-reduce.

These tests intentionally use the same multi-backend ProcessGroup configuration
as VisualGen: CPU collectives route through Gloo and CUDA collectives through
NCCL.
"""

import os
import threading
from collections.abc import Callable
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils.util import skip_pre_blackwell

from tensorrt_llm._torch.custom_ops.torch_custom_ops import (
    Fp4GemmAllreduceRunner,
    GemmAllreduceRunner,
)
from tensorrt_llm._torch.distributed.initialization import init_torch_distributed
from tensorrt_llm._torch.distributed.pg_utils import new_process_group
from tensorrt_llm._torch.modules.linear import Linear, TensorParallelMode
from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping
from tensorrt_llm.bindings import ipc_nvls_supported
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.quantization.utils.fp4_utils import FP4GemmType

_WORKER_ENV = {
    "TLLM_DISABLE_MPI": "1",
    "TRTLLM_GEMM_ALLREDUCE_FUSION_ENABLED": "1",
}


def _init_dist(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    torch.cuda.set_device(rank)
    init_torch_distributed(backend="cuda:nccl,cpu:gloo", rank=rank, world_size=world_size)


def _assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=6.25e-2)


def _gemm_allreduce_reference(
    expected: torch.Tensor,
    absolute_products: torch.Tensor,
    output_dtype: torch.dtype,
    fp32_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Bound FP32 accumulation against the FP64 reference before local output rounding.
    u32 = torch.finfo(torch.float32).eps / 2
    u64 = torch.finfo(torch.float64).eps / 2
    output_info = torch.finfo(output_dtype)
    u_output = output_info.eps / 2
    gamma32 = fp32_steps * u32 / (1 - fp32_steps * u32)
    gamma64 = fp32_steps * u64 / (1 - fp32_steps * u64)
    gemm_error = (gamma32 + gamma64) / (1 - gamma64) * absolute_products
    # Each rank rounds once after GEMM; include half a subnormal spacing.
    underflow_error = output_info.tiny * u_output
    local_error = u_output * expected.abs() + (1 + u_output) * gemm_error + underflow_error
    statistics = torch.stack((expected, expected.abs(), local_error))
    dist.all_reduce(statistics)

    # Sum magnitudes before rank cancellation. Account for both reduction precisions.
    additions = dist.get_world_size() - 1
    gamma_reduce64 = additions * u64 / (1 - additions * u64)
    gamma_reduce_output = additions * u_output / (1 - additions * u_output)
    magnitude = statistics[1] / (1 - gamma_reduce64)
    error = statistics[2] / (1 - gamma_reduce64)
    error += gamma_reduce_output * (magnitude + error) + gamma_reduce64 * magnitude
    error += additions * underflow_error / (1 - additions * u_output)
    return statistics[0], error


def _check_random_fp16_generations(
    run_gemm: Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor], rank: int
) -> None:
    torch.manual_seed(1234 + rank)
    input = torch.randn(257, 1024, device="cuda", dtype=torch.float16)
    weight = torch.randn(512, 1024, device="cuda", dtype=torch.float16)
    expected = input.double() @ weight.double().t()
    absolute_products = input.double().abs() @ weight.double().abs().t()
    expected, error = _gemm_allreduce_reference(
        expected, absolute_products, torch.float16, input.shape[1]
    )

    inputs = [input, -input, input * 2, -input * 2]
    outputs = [run_gemm(value, weight, -1) for value in inputs]
    for output, factor in zip(outputs, (1, -1, 2, -2)):
        # Power-of-two input scaling scales the magnitude bound by the same factor.
        difference = (output.double() - expected * factor).abs()
        scaled_error = error * abs(factor)
        torch.testing.assert_close(
            torch.maximum(difference, scaled_error), scaled_error, rtol=0, atol=0
        )
        torch.testing.assert_close(output, outputs[0] * factor, rtol=0, atol=0)


def _run_raw_runner(rank: int, world_size: int, cleanup: ExitStack) -> None:
    process_group = dist.group.WORLD
    # Only constructor metadata is exercised: no nine-rank collective is run.
    oversized_group = dist.ProcessGroup(rank, 9)
    oversized_group._register_backend(
        torch.device("cpu"),
        dist.ProcessGroup.BackendType.GLOO,
        process_group._get_backend(torch.device("cpu")),
    )
    with pytest.raises(RuntimeError, match="supports at most eight ranks"):
        torch.classes.trtllm.GemmAllreduceRunner(
            torch.float16, torch.float16, oversized_group.boxed()
        )
    with pytest.raises(RuntimeError, match="supports at most eight ranks"):
        torch.classes.trtllm.Fp8BlockScaleGemmAllreduceRunner(
            torch.bfloat16, oversized_group.boxed()
        )
    for dtype in (torch.float16, torch.bfloat16):
        torch.manual_seed(1234 + rank)
        # Eight signed unit contributions per rank remain exactly representable
        # in FP16/BF16, including two/four-rank reduction and replay factors.
        # Fractional BF16 parity below also exercises nonunit accumulation.
        input = torch.zeros(257, 8, 128, device="cuda", dtype=dtype)
        positions = torch.arange(257, device="cuda") % 128
        input.scatter_(2, positions[:, None, None].expand(257, 8, 1), 1)
        input = input.reshape(257, 1024)
        weight = (torch.randint(0, 2, (512, 1024), device="cuda") * 2 - 1).to(dtype)

        expected = input @ weight.t()
        dist.all_reduce(expected, group=process_group)

        runner = torch.classes.trtllm.GemmAllreduceRunner(dtype, dtype, process_group.boxed())
        assert runner.get_num_configs() > 1
        with pytest.raises(RuntimeError, match="launch configurations must match across ranks"):
            runner.run_gemm(input, weight, rank % 2)
        # Retry below with matching default tactics must still prepare successfully.
        assert runner.get_num_configs() > 0

        # Enqueue different generations without a host synchronization between
        # them: an identical second input would hide stale peer-stage reads.
        inputs = [input, -input, input * 2, -input * 2]
        outputs = [runner.run_gemm(value, weight, -1) for value in inputs]
        for output, factor in zip(outputs, (1, -1, 2, -2)):
            torch.testing.assert_close(output, expected * factor, rtol=0, atol=0)

        if dtype == torch.float16 and world_size == 4:
            _check_random_fp16_generations(runner.run_gemm, rank)

        if dtype == torch.bfloat16:
            fractional_input = torch.rand(4, 1024, device="cuda", dtype=dtype)
            fractional_weight = torch.rand(512, 1024, device="cuda", dtype=dtype)
            allow_tf32 = torch.backends.cuda.matmul.allow_tf32
            try:
                torch.backends.cuda.matmul.allow_tf32 = False
                fractional_expected = fractional_input.float() @ fractional_weight.float().t()
            finally:
                torch.backends.cuda.matmul.allow_tf32 = allow_tf32
            dist.all_reduce(fractional_expected, group=process_group)
            fractional_output = runner.run_gemm(fractional_input, fractional_weight, -1)
            # Nonnegative inputs avoid cancellation. For K=1024 and TP<=4,
            # FP32 dot/reference error plus a BF16 cast and up to three BF16
            # additions is <1.6% (u_bf16=2**-8), covered by rtol=2%.
            torch.testing.assert_close(
                fractional_output.float(), fractional_expected, rtol=2e-2, atol=0
            )

        with pytest.raises(RuntimeError, match="same CUDA device"):
            runner.run_gemm(input, weight.to(f"cuda:{(rank + 1) % world_size}"), -1)

        # The operand device, rather than the caller's current device, owns
        # allocations, launches, and the output copy.
        torch.cuda.set_device((rank + 1) % world_size)
        try:
            output = runner.run_gemm(input, weight, -1)
        finally:
            torch.cuda.set_device(rank)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)

        if dtype == torch.float16:
            cold_stream = torch.cuda.Stream()
            cold_stream.wait_stream(torch.cuda.current_stream())
            selected_stream = cold_stream if rank == 0 else torch.cuda.current_stream()
            with torch.cuda.stream(selected_stream):
                with pytest.raises(RuntimeError, match="stream bindings differ across ranks"):
                    runner.run_gemm(input, weight, -1)
            # The failed agreement must not change any rank's original binding.
            torch.testing.assert_close(runner.run_gemm(input, weight, -1), expected, rtol=0, atol=0)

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
        torch.testing.assert_close(outputs[0], expected, rtol=0, atol=0)
        torch.testing.assert_close(outputs[1], -expected, rtol=0, atol=0)

        capture_stream = torch.cuda.Stream(priority=-1)
        capture_stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        cleanup.callback(graph.reset)
        with pytest.raises(RuntimeError, match="warmed up on the capture stream"):
            with torch.cuda.graph(graph, stream=capture_stream):
                runner.run_gemm(input, weight, -1)
        with torch.cuda.stream(capture_stream):
            runner.run_gemm(input, weight, -1)
        torch.cuda.current_stream().wait_stream(capture_stream)
        graph = torch.cuda.CUDAGraph()
        cleanup.callback(graph.reset)
        with pytest.raises(RuntimeError, match="launch config must be warmed up"):
            with torch.cuda.graph(graph, stream=capture_stream):
                runner.run_gemm(input, weight, 1)
        graph = torch.cuda.CUDAGraph()
        cleanup.callback(graph.reset)
        with torch.cuda.graph(graph, stream=capture_stream):
            captured_output = runner.run_gemm(input, weight, -1)
        for _ in range(2):
            graph.replay()
            torch.testing.assert_close(captured_output, expected, rtol=0, atol=0)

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


def _check_random_fp8_blockscale_generations(
    run_gemm: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int], torch.Tensor],
    rank: int,
) -> None:
    torch.manual_seed(1357 + rank)
    m, n, k = 257, 512, 1024
    input = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    input_fp8, input_scale = torch.ops.trtllm.fp8_quantize_1x128(input)
    weight_fp8, weight_scale = _quantize_weight_128x128(weight)
    padded_m = (m + 3) // 4 * 4
    input_scale = input_scale[: padded_m * (k // 128)].view(k // 128, padded_m)
    scales = [input_scale, input_scale * 2, input_scale * 3]
    outputs = [run_gemm(input_fp8, weight_fp8, scale, weight_scale, -1) for scale in scales]
    for output, scale in zip(outputs, scales):
        # Use the actual quantized operands and this generation's FP32 scales.
        # Scaling an already BF16-rounded result is not a reference for factor 3.
        expected = torch.zeros(m, n, device="cuda", dtype=torch.float64)
        absolute_products = torch.zeros_like(expected)
        for k_block in range(k // 128):
            block_input = input_fp8[:, k_block * 128 : (k_block + 1) * 128].double()
            block_weight = weight_fp8[:, k_block * 128 : (k_block + 1) * 128].double()
            row_scale = scale[k_block, :m, None].double()
            column_scale = weight_scale[:, k_block].double().repeat_interleave(128)[None, :n]
            expected += (block_input @ block_weight.t()) * row_scale * column_scale
            absolute_products += (
                (block_input.abs() @ block_weight.abs().t()) * row_scale * column_scale
            )
        # This bound assumes FP32 accumulation within each tensor-core K=128
        # block, then two scale products and one FP32 block accumulation.
        # It checks this seeded case, not the worst-case SM90 rounding error.
        # BF16 conversion occurs only after all K blocks have accumulated.
        expected, error = _gemm_allreduce_reference(
            expected, absolute_products, torch.bfloat16, k + 3 * (k // 128)
        )
        difference = (output.double() - expected).abs()
        torch.testing.assert_close(torch.maximum(difference, error), error, rtol=0, atol=0)


def _run_fp8_blockscale_runner(rank: int, cleanup: ExitStack) -> None:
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

    if process_group.size() == 2:
        _check_random_fp8_blockscale_generations(runner.run_gemm, rank)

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
    cleanup.callback(graph.reset)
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
    groups = [new_process_group([0, 1], backend="cuda:nccl,cpu:gloo") for _ in range(2)]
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


def _run_visual_gen_linear(rank: int, world_size: int, cleanup: ExitStack) -> None:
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
        mapping=mapping.to_llm_mapping(),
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

    assert not hasattr(linear, "_torch_dist_gemm_allreduce_runner")
    linear.prepare_fused_gemm_allreduce(input.device)
    assert linear.use_fused_gemm_allreduce
    assert linear._torch_dist_gemm_allreduce_runner._prepared_token is not None
    from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
        CUDAGraphRunner,
        CUDAGraphRunnerConfig,
    )

    # No eager fused forward or manual stream warmup before the first capture.
    graph_runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
    cleanup.callback(graph_runner.clear)
    key = graph_runner.get_graph_key(input)
    fused_capture_states = []
    apply_linear_allreduce = linear.apply_linear_allreduce

    def record_fused_call(
        value: torch.Tensor, bias: torch.Tensor | None, layer_idx: int | None = None
    ) -> torch.Tensor:
        fused_capture_states.append(torch.cuda.is_current_stream_capturing())
        return apply_linear_allreduce(value, bias, layer_idx)

    with patch.object(linear, "apply_linear_allreduce", side_effect=record_fused_call):
        graph_runner.capture(key, linear, (input,), {})
    assert any(fused_capture_states), "capture must dispatch fused GEMM+allreduce"
    for factor in (1, -1, 2):
        output = graph_runner.replay(key, (input * factor,), {})
        _assert_close(output, expected * factor + linear.bias)


def _run_linear_fallbacks(rank: int, world_size: int) -> None:
    from unittest.mock import PropertyMock

    # Initialize the VisualGen mesh before the generic Mapping fallback probe.
    mapping = VisualGenMapping(world_size=world_size, rank=rank, tp_size=world_size)

    # Exercise the missing-group guard even when Mapping returns DeviceMeshTopology.
    plain = Linear(
        128, 64, dtype=torch.float16, mapping=Mapping(), enable_gemm_allreduce_fusion=False
    )
    assert not plain.use_fused_gemm_allreduce
    plain_mapping = Mapping(world_size=world_size, rank=rank, tp_size=world_size)
    assert plain_mapping.tp_group_pg is mapping.tp_group_pg
    for dtype, quant_config in (
        (torch.float16, None),
        (torch.bfloat16, QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES)),
    ):
        plain_tp = Linear(
            128 * world_size,
            128,
            dtype=dtype,
            mapping=plain_mapping,
            tensor_parallel_mode=TensorParallelMode.ROW,
            quant_config=quant_config,
            allreduce_strategy=AllReduceStrategy.NCCL,
            enable_gemm_allreduce_fusion=True,
        )
        assert not plain_tp.use_fused_gemm_allreduce

    bridged_mapping = mapping.to_llm_mapping()
    with patch.object(
        type(bridged_mapping),
        "tp_group_pg",
        new_callable=PropertyMock,
        side_effect=NotImplementedError("tp_group_pg"),
    ) as missing_group:
        plain_tp = Linear(
            128 * world_size,
            64,
            dtype=torch.float16,
            mapping=bridged_mapping,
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

    # Probe eligibility at the boundary without creating an oversized GPU group.
    for dtype, quant_config in (
        (torch.float16, None),
        (torch.bfloat16, QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES)),
    ):
        linear = Linear(
            128 * world_size,
            128,
            bias=False,
            dtype=dtype,
            mapping=mapping,
            tensor_parallel_mode=TensorParallelMode.ROW,
            quant_config=quant_config,
            allreduce_strategy=AllReduceStrategy.NCCL,
        )
        for tp_size in (8, 9):
            with (
                patch.object(linear, "tp_size", tp_size),
                patch.object(linear, "_gemm_allreduce_global_in_features", 128 * tp_size),
            ):
                linear._refresh_fused_gemm_allreduce()
                assert linear.use_fused_gemm_allreduce == (tp_size == 8)

    # Check the measured FP8 shape exceptions without a large GPU allocation.
    linear = Linear(
        128 * world_size,
        3072,
        bias=False,
        dtype=torch.bfloat16,
        mapping=mapping,
        tensor_parallel_mode=TensorParallelMode.ROW,
        quant_config=QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES),
        allreduce_strategy=AllReduceStrategy.NCCL,
    )
    for tp_size, global_k, fuse_at_4096 in (
        (2, 3072, False),
        (4, 3072, True),
        (2, 12288, False),
        (4, 12288, False),
    ):
        with (
            patch.object(linear, "tp_size", tp_size),
            patch.object(linear, "_gemm_allreduce_global_in_features", global_k),
        ):
            assert linear._fused_gemm_allreduce_applies(4096) is fuse_at_4096
            assert linear._fused_gemm_allreduce_applies(4095)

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
    group = new_process_group(backend="nccl")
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
    # Reserve two rows for exact and near cancellation across paired ranks.
    # Other rows retain independent random inputs; rank zero also has a random
    # second K block, preserving uneven-shard and block-scale coverage.
    shared_rng = torch.Generator(device="cuda").manual_seed(2468)
    input_2d = input.reshape(-1, local_k)
    input_2d[:2, :128] = torch.randn(
        2, 128, device="cuda", dtype=torch.bfloat16, generator=shared_rng
    )
    input_2d[:2, 128:] = 0
    weight[:, :128] = torch.randn(
        256, 128, device="cuda", dtype=torch.bfloat16, generator=shared_rng
    ) * (-1 if rank % 2 else 1)
    if rank == 0:
        input_2d[1, :128] *= 1 + torch.finfo(torch.bfloat16).eps
    # A zero row checks bias exactly for both arithmetic orders. Fallback adds
    # bias to rank zero's local BF16 output before the collective.
    input_2d[2].zero_()
    weight_fp8, weight_scale = _quantize_weight_128x128(weight)
    linear.bias.data.fill_(0.5)
    linear.weight.data.copy_(weight_fp8)
    linear.weight_scale.data.copy_(weight_scale)

    input_2d = input.reshape(-1, input.shape[-1])
    input_fp8, input_scale = torch.ops.trtllm.fp8_quantize_1x128(input_2d)
    expected = torch.zeros(input_2d.shape[0], weight.shape[0], device="cuda", dtype=torch.float32)
    absolute_products = torch.zeros_like(expected)
    padded_m = (input_2d.shape[0] + 3) // 4 * 4
    input_scale = input_scale[: padded_m * (local_k // 128)].view(local_k // 128, padded_m)
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        for k_block in range(local_k // 128):
            block_input = input_fp8[:, k_block * 128 : (k_block + 1) * 128].float()
            block_weight = weight_fp8[:, k_block * 128 : (k_block + 1) * 128].float()
            row_scale = input_scale[k_block, : input_2d.shape[0], None]
            column_scale = weight_scale[:, k_block].repeat_interleave(128)[None, :]
            expected += (block_input @ block_weight.t()) * row_scale * column_scale
            absolute_products += (
                (block_input.abs() @ block_weight.abs().t()) * row_scale * column_scale
            )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32

    # This bound stays local because the reference accumulates in FP32 and
    # includes bias and the different fused and fallback rounding orders.
    # Compare against a FP32 rank sum, not a sum of pre-rounded BF16 references.
    # The kernel still rounds local GEMM results to BF16. Account for that
    # conversion with unit roundoff, plus gamma_n = n*u/(1-n*u) for accumulation.
    u32 = torch.finfo(torch.float32).eps / 2
    u16 = torch.finfo(torch.bfloat16).eps / 2
    fp32_steps = local_k + 3 * (local_k // 128)
    gamma32 = fp32_steps * u32 / (1 - fp32_steps * u32)
    # Cover both kernel/reference FP32 dot products, scale products, and block
    # accumulation; the denominator covers rounding in absolute_products too.
    gemm_error = 2 * gamma32 / (1 - gamma32) * absolute_products
    conversion_error = u16 * expected.abs()
    local_error = conversion_error + (1 + u16) * gemm_error
    if expect_fallback and rank == 0:
        local_error += u16 * (expected.abs() + linear.bias.float().abs() + local_error)
    statistics = torch.stack((expected, expected.abs(), local_error))
    dist.all_reduce(statistics, group=process_group)
    expected = statistics[0].reshape(*input.shape[:-1], weight.shape[0])
    torch.testing.assert_close(statistics[0, 0], torch.zeros_like(statistics[0, 0]), rtol=0, atol=0)
    assert statistics[0, 1].abs().sum() < 0.05 * statistics[1, 1].sum()
    torch.testing.assert_close(statistics[0, 2], torch.zeros_like(statistics[0, 2]), rtol=0, atol=0)
    expected = expected + linear.bias.float()
    rounded_expected = expected.to(torch.bfloat16)

    # At most ranks-1 BF16 additions in the collective. Fallback includes
    # rank zero's bias before reduction; the fused path adds bias afterward.
    # Sum magnitudes before cancellation so a near-zero result has a meaningful
    # bound. Use double precision for the bound arithmetic.
    gamma_reduce32 = (world_size - 1) * u32 / (1 - (world_size - 1) * u32)
    gamma_reduce16 = (world_size - 1) * u16 / (1 - (world_size - 1) * u16)
    magnitude = statistics[1].double() / (1 - gamma_reduce32)
    if expect_fallback:
        magnitude += linear.bias.double().abs()
    error = statistics[2].double() / (1 - gamma_reduce32)
    error += gamma_reduce16 * (magnitude + error) + gamma_reduce32 * magnitude
    error = error.reshape_as(expected)
    error += u32 * (statistics[0].double().reshape_as(expected).abs() + linear.bias.double().abs())
    if not expect_fallback:
        error += u16 * (expected.double().abs() + error)
    error += (rounded_expected.double() - expected.double()).abs()

    assert not hasattr(linear, "_torch_dist_fp8_blockscale_gemm_allreduce_runner")
    linear.prepare_fused_gemm_allreduce(input.device)
    assert linear.use_fused_gemm_allreduce == (not expect_fallback)
    with patch.object(
        linear, "apply_linear_allreduce", wraps=linear.apply_linear_allreduce
    ) as fused_call:
        output = linear(input)
    assert fused_call.call_count == int(not expect_fallback)
    assert linear.use_fused_gemm_allreduce == (not expect_fallback)
    assert linear._torch_dist_fp8_blockscale_gemm_allreduce_runner is not None
    difference = (output.double() - rounded_expected.double()).abs()
    torch.testing.assert_close(torch.maximum(difference, error), error, rtol=0, atol=0)
    output_2d = output.reshape(-1, weight.shape[0])
    torch.testing.assert_close(output_2d[2], linear.bias, rtol=0, atol=0)
    if not expect_fallback:
        torch.testing.assert_close(output_2d[0], linear.bias, rtol=0, atol=0)


def _worker(rank: int, world_size: int, port: int, include_visual_gen: bool) -> None:
    cleanup = ExitStack()
    try:
        _init_dist(rank, world_size, port)
        _run_nccl_only_rejection()
        _run_raw_runner(rank, world_size, cleanup)
        _run_fp8_blockscale_runner(rank, cleanup)
        if world_size == 2:
            _run_distinct_process_groups(rank)
        if include_visual_gen:
            _run_linear_fallbacks(rank, world_size)
            _run_visual_gen_linear(rank, world_size, cleanup)
            _run_visual_gen_fp8_blockscale_linear(rank, world_size)
    finally:
        # NCCL communicator finalization waits for captured graphs to release it.
        cleanup.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def _workspace_limit_worker(rank: int, port: int) -> None:
    cleanup = ExitStack()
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
        cleanup.callback(graph.reset)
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
        linear.prepare_fused_gemm_allreduce(input.device)
        assert not linear.use_fused_gemm_allreduce
        torch.testing.assert_close(linear(input), torch.full_like(captured, 256.5), rtol=0, atol=0)
        from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
            CUDAGraphRunner,
            CUDAGraphRunnerConfig,
        )

        graph_runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
        cleanup.callback(graph_runner.clear)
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
        cleanup.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def _run_visual_gen_fp8_large_m_fallback(rank: int, world_size: int) -> None:
    linear = Linear(
        in_features=12288,
        out_features=3072,
        bias=False,
        dtype=torch.bfloat16,
        mapping=VisualGenMapping(world_size=world_size, rank=rank, tp_size=world_size),
        tensor_parallel_mode=TensorParallelMode.ROW,
        quant_config=QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES),
        allreduce_strategy=AllReduceStrategy.NCCL,
    ).cuda()
    linear.weight.data.fill_(1)
    linear.weight_scale.data.fill_(1 / 128)
    input = torch.full(
        (4096, linear.weight.shape[1]), rank + 1, device="cuda", dtype=torch.bfloat16
    )
    linear.prepare_fused_gemm_allreduce(input.device)
    assert linear.use_fused_gemm_allreduce
    prepared_runner = linear._torch_dist_fp8_blockscale_gemm_allreduce_runner
    token = prepared_runner._prepared_token
    assert token is not None
    output_bytes = input.shape[0] * linear.weight.shape[0] * input.element_size()
    assert output_bytes < linear._fused_gemm_allreduce_workspace_size

    # Use the ordinary native path as the reference for the same quantized operands.
    with patch.object(linear, "use_fused_gemm_allreduce", False):
        expected = linear(input)
    assert expected.shape == (input.shape[0], linear.weight.shape[0])
    assert linear.all_reduce is not None
    with (
        patch.object(linear.quant_method, "apply", wraps=linear.quant_method.apply) as gemm_call,
        patch.object(linear.all_reduce, "forward", wraps=linear.all_reduce.forward) as reduce_call,
        patch.object(
            linear, "apply_linear_allreduce", wraps=linear.apply_linear_allreduce
        ) as fused_call,
    ):
        for index, value in enumerate((input, input[:1])):
            output = linear(value)
            assert gemm_call.call_count == reduce_call.call_count == 1
            assert fused_call.call_count == index
            torch.testing.assert_close(output, expected[: value.shape[0]], rtol=0, atol=0)
            assert linear.use_fused_gemm_allreduce
            assert linear._torch_dist_fp8_blockscale_gemm_allreduce_runner is prepared_runner
            assert prepared_runner._prepared_token == token


class _StreamGate:
    """Hold a CUDA stream on a pinned host flag until release or timeout."""

    def __init__(self, stream: torch.cuda.Stream) -> None:
        from cuda.bindings import driver

        self._flag = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        self._expired = False
        (error,) = driver.cuStreamWaitValue32(
            driver.CUstream(stream.cuda_stream),
            driver.CUdeviceptr(self._flag.data_ptr()),
            1,
            driver.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ,
        )
        assert error == driver.CUresult.CUDA_SUCCESS, error
        self._watchdog = threading.Timer(30.0, self._on_timeout)
        self._watchdog.start()

    def _on_timeout(self) -> None:
        self._expired = True
        self._flag.numpy()[0] = 1

    def release(self) -> None:
        self._flag.numpy()[0] = 1
        self._watchdog.cancel()

    def close(self) -> None:
        self.release()
        self._watchdog.join()
        # Keep the flag alive until the GPU has passed its wait.
        torch.cuda.synchronize()
        assert not self._expired, "stream gate timed out before the next submission"


def _prepared_worker(rank: int, world_size: int, port: int) -> None:
    cleanup = ExitStack()
    try:
        _init_dist(rank, world_size, port)
        runner = torch.classes.trtllm.GemmAllreduceRunner(
            torch.float16, torch.float16, dist.group.WORLD.boxed()
        )
        with pytest.raises(RuntimeError, match="launch configurations must match across ranks"):
            runner.prepare_gemm(512, rank, rank % 2)
        token = runner.prepare_gemm(512, rank, -1)
        weight = torch.ones(512, 128, device="cuda", dtype=torch.float16)
        inputs = [
            torch.full((m, 128), factor, device="cuda", dtype=torch.float16)
            for m, factor in ((1, 1), (257, -1), (31, 2))
        ]
        # More streams than the workspace limit proves prepared execution does
        # not allocate a new binding per stream. Ranks use different streams.
        streams = [torch.cuda.Stream() for _ in range(18)]
        # Warm each stream's output allocation and kernel before holding GPU progress.
        for index in range(len(streams)):
            stream = streams[(index + rank) % len(streams)]
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                runner.run_prepared(inputs[index % len(inputs)], weight, -1, token)
        torch.cuda.synchronize()
        outputs = []
        held_complete = torch.cuda.Event()
        gate = None
        with ExitStack() as gate_cleanup:
            for index in range(len(streams)):
                stream = streams[(index + rank) % len(streams)]
                with torch.cuda.stream(stream):
                    if index == rank:
                        gate = _StreamGate(stream)
                        gate_cleanup.callback(gate.close)
                    value = inputs[index % len(inputs)]
                    outputs.append(runner.run_prepared(value, weight, -1, token))
                    if index == rank:
                        held_complete.record(stream)
                if index == rank + 1:
                    assert gate is not None
                    assert not held_complete.query(), "the held generation must remain pending"
                    gate.release()
        torch.cuda.synchronize()
        for index, output in enumerate(outputs):
            value = inputs[index % len(inputs)]
            assert output.shape == (value.shape[0], weight.shape[0])
            factor = (1, -1, 2)[index % 3]
            torch.testing.assert_close(
                output, torch.full_like(output, 128 * world_size * factor), rtol=0, atol=0
            )
        for bad_tactic, bad_token, bad_weight in (
            (1, token, weight),
            (-1, token + 1, weight),
            (-1, token, weight[:64]),
        ):
            with pytest.raises(RuntimeError, match="prepared binding does not match"):
                runner.run_prepared(inputs[0], bad_weight, bad_tactic, bad_token)

        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        cleanup.callback(graph.reset)
        with pytest.raises(RuntimeError, match="preparation must run before CUDA graph capture"):
            with torch.cuda.graph(graph, stream=capture_stream):
                runner.prepare_gemm(512, rank, -1)
        # No stream-specific preparation is needed before capture.
        graph = torch.cuda.CUDAGraph()
        cleanup.callback(graph.reset)
        with torch.cuda.graph(graph, stream=capture_stream):
            captured = runner.run_prepared(inputs[1], weight, -1, token)
        # A later binding must not invalidate addresses embedded in this graph.
        runner.prepare_gemm(64, rank, -1)
        graph.replay()
        assert captured.shape == (inputs[1].shape[0], weight.shape[0])
        torch.testing.assert_close(
            captured, torch.full_like(captured, -128 * world_size), rtol=0, atol=0
        )
        if world_size == 2:
            capacity = torch.ops.trtllm.gemm_allreduce_workspace_size()
            row_bytes = weight.shape[0] * weight.element_size()
            rows = capacity // row_bytes + 1
            oversized = torch.ones(rows, weight.shape[1], device="cuda", dtype=weight.dtype)
            with pytest.raises(
                RuntimeError,
                match=f"TRTLLM_GEMM_ALLREDUCE_WORKSPACE_SIZE to at least {rows * row_bytes} bytes",
            ):
                runner.run_prepared(oversized, weight, -1, token)

            linear = Linear(
                weight.shape[1] * world_size,
                weight.shape[0],
                bias=True,
                dtype=torch.float16,
                mapping=VisualGenMapping(world_size=world_size, rank=rank, tp_size=world_size),
                tensor_parallel_mode=TensorParallelMode.ROW,
                allreduce_strategy=AllReduceStrategy.NCCL,
            ).cuda()
            linear.weight.data.fill_(1)
            linear.bias.data.fill_(0.5)
            linear.prepare_fused_gemm_allreduce(oversized.device)
            prepared_runner = linear._torch_dist_gemm_allreduce_runner
            assert isinstance(prepared_runner, GemmAllreduceRunner)
            assert prepared_runner._prepared_token is not None
            with patch.object(
                linear.quant_method, "apply", wraps=linear.quant_method.apply
            ) as ordinary_call:
                # The smaller call must reuse fusion after the real capacity failure.
                for value in (oversized, inputs[0]):
                    output = linear(value)
                    assert output.shape == (value.shape[0], weight.shape[0])
                    torch.testing.assert_close(
                        output, torch.full_like(output, 256.5), rtol=0, atol=0
                    )
                    assert ordinary_call.call_count == 1
                    assert linear.use_fused_gemm_allreduce
        _run_visual_gen_fp8_large_m_fallback(rank, world_size)
    finally:
        cleanup.close()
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

    # Spawned imports inherit these flags; collection and other tests do not.
    with patch.dict(os.environ, _WORKER_ENV):
        spawn_with_retry(
            lambda port: mp.spawn(
                _prepared_worker, args=(world_size, port), nprocs=world_size, join=True
            )
        )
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

    with patch.dict(os.environ, _WORKER_ENV):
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
        group = new_process_group(backend="nccl")
        assert isinstance(group, dist.ProcessGroup)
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

    with patch.dict(os.environ, _WORKER_ENV):
        spawn_with_retry(lambda port: mp.spawn(_fp4_worker, args=(port,), nprocs=2, join=True))

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Multi-GPU tests for the SM90 FP8 rowwise GEMM + all-reduce.

The op computes ``sum_ranks(act_scale[m] * weight_scale[n] * act @ weight.T) + bias[n]``
in one kernel, over a ProcessGroup with Gloo CPU and NCCL CUDA backends as VisualGen uses.
"""

import os

os.environ["TLLM_DISABLE_MPI"] = "1"
os.environ["TRTLLM_GEMM_ALLREDUCE_FUSION_ENABLED"] = "1"

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tensorrt_llm._torch.modules.linear import Linear, TensorParallelMode
from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping
from tensorrt_llm.bindings import ipc_nvls_supported
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

DTYPES = (torch.bfloat16, torch.float16)


@pytest.fixture(autouse=True, scope="module")
def _cleanup_env():
    yield
    os.environ.pop("TLLM_DISABLE_MPI", None)
    os.environ.pop("TRTLLM_GEMM_ALLREDUCE_FUSION_ENABLED", None)


def _init_dist(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="cuda:nccl,cpu:gloo", rank=rank, world_size=world_size)


def _gemm_allreduce(act, weight, act_scale, weight_scale, dtype, bias=None, tactic=-1):
    return torch.ops.trtllm.fp8_rowwise_gemm_allreduce(
        act, weight, act_scale, weight_scale, dtype, dist.group.WORLD.group_name, bias, tactic
    )


def _sum_over_ranks(partial: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Each rank's output rounded to dtype, then summed in FP32 and rounded once."""
    gathered = [torch.empty_like(partial) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, partial.contiguous())
    return torch.stack(gathered).float().sum(0).to(dtype)


def _assert_reduced(actual: torch.Tensor, expected: torch.Tensor) -> None:
    # Two ranks add the peer's tile to their own, which rounds once like the reference. Larger
    # groups reduce through NVLS in the output dtype, rounding after each of the world_size - 1 adds.
    world_size = dist.get_world_size()
    if world_size == 2:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        return
    eps = torch.finfo(expected.dtype).eps * (world_size - 1)
    atol = eps * expected.float().abs().max().item()
    torch.testing.assert_close(actual, expected, rtol=eps, atol=atol)


def _exact_operands(m: int, n: int, k: int, seed: int):
    """FP8 integers and power-of-two scales, so every per-rank product is exact in FP32."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    act = torch.randint(-2, 3, (m, k), generator=gen, device="cuda").to(torch.float8_e4m3fn)
    weight = torch.randint(-2, 3, (n, k), generator=gen, device="cuda").to(torch.float8_e4m3fn)
    # Scales differ along both dimensions and across ranks, so a swapped broadcast or a scale
    # applied after the reduction gives a different result.
    act_scale = torch.exp2(-torch.randint(0, 4, (m,), generator=gen, device="cuda").float())
    weight_scale = torch.exp2(-torch.randint(0, 4, (n,), generator=gen, device="cuda").float())
    return act, weight, act_scale, weight_scale


def _run_exact(rank: int) -> None:
    num_configs = torch.classes.trtllm.Fp8RowwiseGemmAllreduceRunner(
        torch.bfloat16, dist.group.WORLD.boxed()
    ).get_num_configs()
    assert num_configs > 1
    for dtype in DTYPES:
        for m in (1, 17, 501):
            # N=192 leaves a partial 128-row tile in the transposed kernel.
            for n, k in ((192, 128), (1024, 1024)):
                act, weight, act_scale, weight_scale = _exact_operands(m, n, k, 100 * m + n + rank)
                # The bias is a replicated Linear parameter: identical on every rank.
                bias = torch.randn(
                    n, generator=torch.Generator(device="cuda").manual_seed(n), device="cuda"
                ).to(dtype)
                partial = (
                    (act.float() @ weight.float().t()) * act_scale[:, None] * weight_scale[None, :]
                )
                expected = _sum_over_ranks(partial.to(dtype), dtype)
                partial_with_bias = partial + bias.float() if rank == 0 else partial
                expected_with_bias = _sum_over_ranks(partial_with_bias.to(dtype), dtype)
                for tactic in (-1, *range(num_configs)):
                    output = _gemm_allreduce(
                        act, weight, act_scale, weight_scale, dtype, tactic=tactic
                    )
                    assert output.shape == (m, n) and output.dtype == dtype
                    _assert_reduced(output, expected)
                    output = _gemm_allreduce(
                        act, weight, act_scale, weight_scale, dtype, bias, tactic
                    )
                    _assert_reduced(output, expected_with_bias)


def _quantize_rowwise_weight(weight: torch.Tensor):
    scale = weight.float().abs().amax(dim=1).clamp(min=1e-12) / torch.finfo(torch.float8_e4m3fn).max
    return (weight.float() / scale[:, None]).to(torch.float8_e4m3fn), scale


def _run_matches_unfused(rank: int) -> None:
    """The fused op equals fp8_rowwise_gemm followed by an all-reduce, up to the reduction's rounding."""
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
    """Back-to-back launches without a host sync, and one on a side stream, read their own inputs."""
    act, weight, act_scale, weight_scale = _exact_operands(64, 256, 256, 7 + rank)
    partial = (act.float() @ weight.float().t()) * act_scale[:, None] * weight_scale[None, :]
    factors = (1.0, 2.0, -0.5)
    outputs = [
        _gemm_allreduce(act, weight, act_scale * f, weight_scale, torch.bfloat16) for f in factors
    ]
    for factor, output in zip(factors, outputs):
        _assert_reduced(
            output, _sum_over_ranks((partial * factor).to(torch.bfloat16), torch.bfloat16)
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        output = _gemm_allreduce(act, weight, act_scale, weight_scale, torch.bfloat16)
    torch.cuda.current_stream().wait_stream(stream)
    _assert_reduced(output, _sum_over_ranks(partial.to(torch.bfloat16), torch.bfloat16))


def _run_cuda_graph(rank: int) -> None:
    act, weight, act_scale, weight_scale = _exact_operands(96, 512, 512, 11 + rank)
    partial = (act.float() @ weight.float().t()) * act_scale[:, None] * weight_scale[None, :]
    static_scale = act_scale.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Warm up on the capture stream: its first call allocates the NVLS buffers.
        _gemm_allreduce(act, weight, static_scale, weight_scale, torch.bfloat16)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        static_output = _gemm_allreduce(act, weight, static_scale, weight_scale, torch.bfloat16)
    replayed = []
    for factor in (2.0, -1.0):
        static_scale.copy_(act_scale * factor)
        graph.replay()
        replayed.append(static_output.clone())
    for factor, output in zip((2.0, -1.0), replayed):
        _assert_reduced(
            output, _sum_over_ranks((partial * factor).to(torch.bfloat16), torch.bfloat16)
        )


def _run_compile(rank: int) -> None:
    act, weight, act_scale, weight_scale = _exact_operands(33, 256, 128, 13 + rank)
    group_name = dist.group.WORLD.group_name

    # A compiled forward sees only the op and the group's name: no graph break.
    @torch.compile(fullgraph=True, backend="eager")
    def fused(act, act_scale):
        return torch.ops.trtllm.fp8_rowwise_gemm_allreduce(
            act, weight, act_scale, weight_scale, torch.bfloat16, group_name
        )

    partial = (act.float() @ weight.float().t()) * act_scale[:, None] * weight_scale[None, :]
    _assert_reduced(
        fused(act, act_scale), _sum_over_ranks(partial.to(torch.bfloat16), torch.bfloat16)
    )


def _run_rejections() -> None:
    act, weight, act_scale, weight_scale = _exact_operands(16, 64, 128, 17)
    with pytest.raises(RuntimeError, match="act_scale"):
        _gemm_allreduce(act, weight, act_scale[:8], weight_scale, torch.bfloat16)
    with pytest.raises(RuntimeError, match="weight_scale"):
        _gemm_allreduce(act, weight, act_scale, weight_scale.half(), torch.bfloat16)
    with pytest.raises(RuntimeError, match="bias"):
        _gemm_allreduce(
            act, weight, act_scale, weight_scale, torch.bfloat16, torch.zeros(64, device="cuda")
        )
    with pytest.raises(RuntimeError, match="float8_e4m3fn"):
        _gemm_allreduce(act.bfloat16(), weight, act_scale, weight_scale, torch.bfloat16)
    group = dist.new_group(backend="nccl")
    try:
        with pytest.raises(RuntimeError, match="CPU collective backend"):
            torch.classes.trtllm.Fp8RowwiseGemmAllreduceRunner(torch.bfloat16, group.boxed())
    finally:
        dist.destroy_process_group(group)


def _run_visual_gen_linear(rank: int, world_size: int) -> None:
    mapping = VisualGenMapping(world_size=world_size, rank=rank, tp_size=world_size)
    # 144 local input features: a multiple of 16 but not of 128, which the rowwise kernel accepts.
    local_in, out_features = 144, 256
    linear = Linear(
        in_features=local_in * world_size,
        out_features=out_features,
        bias=True,
        dtype=torch.bfloat16,
        mapping=mapping,
        tensor_parallel_mode=TensorParallelMode.ROW,
        quant_config=QuantConfig(quant_algo=QuantAlgo.FP8_PER_CHANNEL_PER_TOKEN),
        allreduce_strategy=AllReduceStrategy.NCCL,
    ).cuda()
    assert linear.use_fused_gemm_allreduce

    torch.manual_seed(97 + rank)
    weight, weight_scale = _quantize_rowwise_weight(
        torch.randn(out_features, local_in, device="cuda", dtype=torch.bfloat16)
    )
    linear.weight.data.copy_(weight)
    linear.weight_scale.data.copy_(weight_scale)
    linear.bias.data.copy_(
        torch.randn(
            out_features, generator=torch.Generator(device="cuda").manual_seed(5), device="cuda"
        )
    )
    input = torch.randn(2, 5, local_in, device="cuda", dtype=torch.bfloat16)

    act, act_scale = torch.ops.tensorrt_llm.vectorized_per_token_fp8_quant(
        input.reshape(-1, local_in)
    )
    partial = torch.ops.trtllm.fp8_rowwise_gemm(
        act, weight, act_scale, weight_scale, torch.bfloat16
    ).float()
    if rank == 0:
        partial = partial + linear.bias.float()
    expected = (
        _sum_over_ranks(partial, torch.float32).to(torch.bfloat16).reshape(2, 5, out_features)
    )

    calls = []
    fused = linear.quant_method.apply_linear_allreduce

    def counted(*args, **kwargs):
        calls.append(1)
        return fused(*args, **kwargs)

    linear.quant_method.apply_linear_allreduce = counted
    output = linear(input)
    assert calls, "the Linear did not take the fused GEMM + all-reduce path"
    assert output.shape == (2, 5, out_features)
    torch.testing.assert_close(
        output, expected, rtol=2e-2, atol=2e-2 * expected.float().abs().max().item()
    )


def _worker(rank: int, world_size: int, port: int) -> None:
    try:
        _init_dist(rank, world_size, port)
        _run_rejections()
        _run_exact(rank)
        _run_matches_unfused(rank)
        _run_stream_ordering(rank)
        _run_cuda_graph(rank)
        _run_compile(rank)
        _run_visual_gen_linear(rank, world_size)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _run_multi_gpu(world_size: int) -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < world_size:
        pytest.skip(f"Requires {world_size} GPUs, have {torch.cuda.device_count()}")
    if torch.cuda.get_device_capability(0) != (9, 0):
        pytest.skip("FP8 rowwise GEMM+allreduce supports SM90 only")
    if not ipc_nvls_supported():
        pytest.skip("NVLS multicast is not supported")

    from ._visual_gen_dist_utils import spawn_with_retry

    spawn_with_retry(
        lambda port: mp.spawn(_worker, args=(world_size, port), nprocs=world_size, join=True)
    )


@pytest.mark.gpu2
def test_fp8_rowwise_gemm_allreduce_two_ranks() -> None:
    _run_multi_gpu(world_size=2)


@pytest.mark.gpu4
@pytest.mark.parametrize("world_size", [3, 4])
def test_fp8_rowwise_gemm_allreduce_multicast(world_size: int) -> None:
    _run_multi_gpu(world_size=world_size)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only unit tests for MiniMax-H3 Linear quantization strategies and TP allocation."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.utils import model_extra_attrs
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import (
    linear as h3_linear_mod,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import (
    linear_strategies,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.linear import (
    Linear,
    TensorParallelSum,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.linear_strategies import (
    DEFAULT_NVFP4_BACKENDS,
    H3Bf16LinearStrategy,
    H3Fp8BlockLinearStrategy,
    H3Fp8QdqLinearStrategy,
    H3LinearStrategy,
    H3Nvfp4LinearStrategy,
)
from tensorrt_llm.bindings.internal.thop import BufferKind
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.mapping import Mapping, MpiTopology
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    ("quant_algo", "expected_cls"),
    [
        (None, H3Bf16LinearStrategy),
        (QuantAlgo.FP8, H3Fp8QdqLinearStrategy),
        (QuantAlgo.FP8_BLOCK_SCALES, H3Fp8BlockLinearStrategy),
        (QuantAlgo.NVFP4, H3Nvfp4LinearStrategy),
    ],
)
def test_linear_resolves_strategy_and_ignores_v1_globals(
    monkeypatch: pytest.MonkeyPatch,
    quant_algo: QuantAlgo | None,
    expected_cls: type[H3LinearStrategy],
) -> None:
    monkeypatch.setattr(linear_strategies, "_cuda_sm_version", lambda: 0)
    monkeypatch.setenv("TRTLLM_GEMM_ALLREDUCE_FUSION_ENABLED", "1")
    monkeypatch.setenv("USE_CUTE_DSL_FP8_PER_TENSOR_MM", "1")

    with model_extra_attrs({"nvfp4_gemm_allowed_backends": ["cutlass"]}):
        linear = Linear(
            128,
            128,
            bias=False,
            dtype=torch.bfloat16,
            quant_config=QuantConfig(quant_algo=quant_algo) if quant_algo is not None else None,
        )

    assert isinstance(linear.strategy, expected_cls)
    assert linear.packed_sm100 is False
    if isinstance(linear.strategy, H3Nvfp4LinearStrategy):
        assert linear.strategy.nvfp4_backends == ",".join(DEFAULT_NVFP4_BACKENDS)


@pytest.mark.parametrize(
    ("sm_version", "expected_sm100", "expected_sm120"),
    [
        (0, False, False),
        (100, True, False),
        (120, False, True),
    ],
)
def test_fp8_block_strategy_packed_flags_follow_sm_version(
    monkeypatch: pytest.MonkeyPatch,
    sm_version: int,
    expected_sm100: bool,
    expected_sm120: bool,
) -> None:
    monkeypatch.setattr(linear_strategies, "_cuda_sm_version", lambda: sm_version)
    linear = Linear(
        128,
        128,
        bias=False,
        dtype=torch.bfloat16,
        quant_config=QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES),
    )

    assert isinstance(linear.strategy, H3Fp8BlockLinearStrategy)
    assert linear.strategy.packed_sm100 is expected_sm100
    assert linear.packed_sm100 is expected_sm100
    assert linear.strategy.packed_sm120 is expected_sm120


@pytest.mark.parametrize(
    ("sm_version", "expected_cuda_core"),
    [
        (107, False),
        (89, True),
    ],
)
def test_fp8_qdq_strategy_forward_dispatches_scaled_gemm(
    monkeypatch: pytest.MonkeyPatch,
    sm_version: int,
    expected_cuda_core: bool,
) -> None:
    monkeypatch.setenv("USE_CUTE_DSL_FP8_PER_TENSOR_MM", "1")
    monkeypatch.setattr(linear_strategies, "_cuda_sm_version", lambda: sm_version)
    monkeypatch.setattr(linear_strategies, "low_m_gemm_takes_rows", lambda *_a, **_k: False)
    fp8_qdq = Linear(
        128,
        128,
        bias=False,
        dtype=torch.bfloat16,
        quant_config=QuantConfig(quant_algo=QuantAlgo.FP8),
    )
    fp8_calls: list[tuple[bool, int]] = []
    monkeypatch.setattr(
        linear_strategies,
        "native_static_fp8_per_tensor_quantize",
        lambda x, _scale: x.to(torch.float8_e4m3fn),
    )
    monkeypatch.setattr(
        linear_strategies,
        "fp8_scaled_gemm",
        lambda x, _w, _xs, _ws, dtype, cuda_core, kind, _g: (
            fp8_calls.append((cuda_core, kind)) or torch.zeros(x.shape[0], 128, dtype=dtype)
        ),
    )

    out = fp8_qdq(torch.zeros(4, 128, dtype=torch.bfloat16))
    assert out.shape == (4, 128)
    assert fp8_calls == [(expected_cuda_core, int(BufferKind.DEFAULT))]


def test_nvfp4_row_parallel_forward_uses_default_backends_and_all_reduce(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reduce_calls: list[torch.Tensor] = []

    class _FakeReducer(torch.nn.Module):
        def __init__(self, **_kwargs: object) -> None:
            super().__init__()

        def output_allocation(self) -> tuple[int, list[int] | None]:
            return int(BufferKind.DEFAULT), None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            reduce_calls.append(x)
            return x * 2

    monkeypatch.delenv("TLLM_DISABLE_MPI", raising=False)
    monkeypatch.setenv("TRTLLM_GEMM_ALLREDUCE_FUSION_ENABLED", "1")
    monkeypatch.setattr(h3_linear_mod, "TensorParallelSum", _FakeReducer)
    tp2_mapping = Mapping(world_size=2, tp_size=2, rank=0)

    with model_extra_attrs({"nvfp4_gemm_allowed_backends": ["cutlass"]}):
        nvfp4_row = Linear(
            256,
            128,
            bias=False,
            dtype=torch.bfloat16,
            tensor_parallel_mode="row",
            mapping=tp2_mapping,
            quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4),
        )

    assert isinstance(nvfp4_row.strategy, H3Nvfp4LinearStrategy)
    assert nvfp4_row.all_reduce is not None
    assert nvfp4_row.strategy.nvfp4_backends == ",".join(DEFAULT_NVFP4_BACKENDS)

    gemm_backends: list[str] = []
    monkeypatch.setattr(
        linear_strategies,
        "tunable_fp4_quantize",
        lambda x, _scale, _gs: (
            torch.zeros(x.shape[0], x.shape[1] // 2, dtype=torch.uint8),
            torch.zeros(1, dtype=torch.uint8),
        ),
    )
    monkeypatch.setattr(
        linear_strategies,
        "nvfp4_gemm",
        lambda q, _w, _sf, _ws, _alpha, dtype, _kind, backends, _group, _bias: (
            gemm_backends.append(backends) or torch.ones(q.shape[0], 128, dtype=dtype)
        ),
    )

    out = nvfp4_row(torch.ones(4, 128, dtype=torch.bfloat16))
    assert out.shape == (4, 128)
    assert torch.equal(out, torch.full((4, 128), 2.0, dtype=torch.bfloat16))
    assert gemm_backends == [",".join(DEFAULT_NVFP4_BACKENDS)]
    assert len(reduce_calls) == 1


def test_disable_quantization_resets_strategy_and_state_dict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(linear_strategies, "_cuda_sm_version", lambda: 0)
    nvfp4_linear = Linear(
        128,
        128,
        bias=False,
        dtype=torch.bfloat16,
        quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4),
    )
    assert "weight_scale" in nvfp4_linear.state_dict()

    nvfp4_linear.disable_quantization()
    assert isinstance(nvfp4_linear.strategy, H3Bf16LinearStrategy)
    assert not nvfp4_linear.has_any_quant
    assert set(nvfp4_linear.state_dict()) == {"weight"}
    assert nvfp4_linear.weight.dtype == torch.bfloat16


@pytest.mark.parametrize(
    ("in_features", "quant_config", "match"),
    [
        (128, QuantConfig(quant_algo=QuantAlgo.W4A8_AWQ), "Unsupported H3 projection quantization"),
        (24, QuantConfig(quant_algo=QuantAlgo.NVFP4), "16-wide weight scale blocks"),
        (
            128,
            QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=32),
            "16-wide weight scale blocks",
        ),
    ],
)
def test_linear_rejects_invalid_quantization_configs(
    in_features: int,
    quant_config: QuantConfig,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        Linear(
            in_features,
            128,
            bias=False,
            dtype=torch.bfloat16,
            quant_config=quant_config,
        )


@pytest.mark.parametrize(
    ("disable_mpi", "uses_window", "expected_kind", "expected_group"),
    [
        (False, True, int(BufferKind.NCCL_WINDOW), [0, 1]),
        (True, True, int(BufferKind.DEFAULT), None),
        (False, False, int(BufferKind.DEFAULT), None),
    ],
)
def test_tensor_parallel_sum_output_allocation_guards(
    monkeypatch: pytest.MonkeyPatch,
    disable_mpi: bool,
    uses_window: bool,
    expected_kind: int,
    expected_group: list[int] | None,
) -> None:
    class _FakeAllReduce(torch.nn.Module):
        def __init__(self, *, window: bool) -> None:
            super().__init__()
            self._window = window

        def uses_nccl_symmetric_memory_window(self) -> bool:
            return self._window

    if disable_mpi:
        monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    else:
        monkeypatch.delenv("TLLM_DISABLE_MPI", raising=False)
    monkeypatch.setattr(
        h3_linear_mod,
        "AllReduce",
        lambda **_kwargs: _FakeAllReduce(window=uses_window),
    )

    mapping = Mapping(world_size=2, tp_size=2, rank=0)
    assert isinstance(mapping, MpiTopology) is (not disable_mpi)

    reducer = TensorParallelSum(
        mapping=mapping, strategy=AllReduceStrategy.AUTO, dtype=torch.bfloat16
    )
    assert reducer.output_allocation() == (expected_kind, expected_group)

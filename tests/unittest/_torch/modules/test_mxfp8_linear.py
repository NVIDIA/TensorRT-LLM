# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import sys
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import tensorrt_llm._jit_share as jit_share
import tensorrt_llm._torch.custom_ops.flashinfer_custom_ops as flashinfer_ops_module
import tensorrt_llm._torch.custom_ops.mxfp8_gemm as mxfp8_gemm_module
import tensorrt_llm._torch.custom_ops.torch_custom_ops as custom_ops_module
import tensorrt_llm._torch.modules.linear as linear_module
from tensorrt_llm._torch.autotuner import AutoTuner, autotune
from tensorrt_llm._torch.custom_ops.mxfp8_gemm import (
    FlashInferMXFP8GemmRunner,
    MXFP8GemmUnifiedRunner,
)
from tensorrt_llm._torch.custom_ops.torch_custom_ops import (
    IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE,
    MXFP8GemmRunner,
    MXFP8QuantizeRunner,
    _get_mxfp8_large_m_tuning_buckets,
    _map_to_mxfp8_large_m_bucket,
)
from tensorrt_llm._torch.modules.linear import (
    _CUTE_DSL_MXFP8_QUANTIZE_MIN_ROWS,
    Linear,
    MXFP8LinearMethod,
    TensorParallelMode,
    WeightMode,
    WeightsLoadingConfig,
    _load_kv_cache_scales,
    flashinfer_mxfp8_autotune,
    flashinfer_mxfp8_decode_graph_capture,
    get_quant_method,
    mxfp8_cute_dsl_dispatch,
    mxfp8_native_dispatch,
    mxfp8_quantize_activation,
)
from tensorrt_llm._torch.modules.mxfp8_utils import dequant_mxfp8_weight, quant_bf16_to_mxfp8
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo


def test_quant_dequant_roundtrip_is_close():
    torch.manual_seed(0)
    out_features, in_features = 64, 128  # in_features divisible by 32
    w = torch.randn(out_features, in_features, dtype=torch.bfloat16)

    w_e4m3, scale_ue8m0 = quant_bf16_to_mxfp8(w, block_size=32)
    assert w_e4m3.dtype == torch.float8_e4m3fn
    assert scale_ue8m0.dtype == torch.uint8
    assert scale_ue8m0.shape == (out_features, in_features // 32)

    w_deq = dequant_mxfp8_weight(w_e4m3, scale_ue8m0, block_size=32)
    assert w_deq.shape == (out_features, in_features)
    # MXFP8 is coarse; check relative error of the reconstructed matmul output.
    x = torch.randn(8, in_features, dtype=torch.bfloat16)
    ref = x.float() @ w.float().t()
    got = x.float() @ w_deq.float().t()
    rel = (got - ref).norm() / ref.norm().clamp_min(1e-6)
    assert rel < 0.1, f"relative error too high: {rel}"


def test_mxfp8_dispatch_returns_mxfp8_method(monkeypatch):
    """get_quant_method must dispatch QuantAlgo.MXFP8 to MXFP8LinearMethod.

    This is a pure dispatch check; no CUDA required.
    """
    monkeypatch.delenv("TRTLLM_MXFP8_GEMM_BACKEND", raising=False)
    # GPUs that can only use FlashInfer default to it; check the native default.

    def _mock_mxfp8_flashinfer_only() -> bool:
        return False

    monkeypatch.setattr(linear_module, "_mxfp8_flashinfer_only", _mock_mxfp8_flashinfer_only)
    qc = QuantConfig(quant_algo=QuantAlgo.MXFP8, group_size=32)
    method = get_quant_method(qc)
    assert isinstance(method, MXFP8LinearMethod)
    assert method.backend == "trtllm"
    assert not method.use_native_autotuner


@pytest.mark.cpu_only
def test_mxfp8_fused_qkv_creates_nvfp4_kv_scales(monkeypatch):
    """MXFP8 QKV weights retain the scales required by an NVFP4 KV cache."""

    def _mock_mxfp8_cutlass_op_available() -> bool:
        return False

    monkeypatch.setattr(
        linear_module, "_mxfp8_cutlass_op_available", _mock_mxfp8_cutlass_op_available
    )
    quant_config = QuantConfig(
        quant_algo=QuantAlgo.MXFP8,
        kv_cache_quant_algo=QuantAlgo.NVFP4,
        group_size=32,
    )
    linear = Linear(
        in_features=128,
        out_features=384,
        bias=False,
        dtype=torch.bfloat16,
        quant_config=quant_config,
        weights_loading_config=WeightsLoadingConfig(weight_mode=WeightMode.FUSED_QKV_LINEAR),
    )

    torch.testing.assert_close(linear.kv_scales, torch.ones(3))
    torch.testing.assert_close(linear.inv_kv_scales, torch.ones(3))
    pointers = (linear.kv_scales.data_ptr(), linear.inv_kv_scales.data_ptr())

    linear.quant_method.load_kv_cache_scales(
        linear, [{"k_scale": torch.tensor(0.5)}, {"v_scale": torch.tensor(0.25)}]
    )
    torch.testing.assert_close(linear.kv_scales, torch.tensor([1.0, 0.5, 0.25]))
    torch.testing.assert_close(linear.inv_kv_scales, torch.tensor([1.0, 2.0, 4.0]))
    assert (linear.kv_scales.data_ptr(), linear.inv_kv_scales.data_ptr()) == pointers


@pytest.mark.cpu_only
@pytest.mark.parametrize("loader", ["shared", "mxfp8"])
def test_kv_scale_loading_defaults_validation_and_reload(monkeypatch, loader):
    """Both loader inputs obey the same calibration and storage contract."""
    module = torch.nn.Module()
    module.kv_scales = torch.nn.Parameter(torch.ones(3), requires_grad=False)
    module.inv_kv_scales = torch.nn.Parameter(torch.ones(3), requires_grad=False)
    pointers = (module.kv_scales.data_ptr(), module.inv_kv_scales.data_ptr())

    def load(k, v):
        if loader == "shared":
            _load_kv_cache_scales(module, k, v)
        else:
            MXFP8LinearMethod.load_kv_cache_scales(
                None, module, [{"k_scale": s} for s in k] + [{"v_scale": s} for s in v]
            )

    monkeypatch.setenv("TRTLLM_LOAD_KV_SCALES", "1")
    load([], [])
    torch.testing.assert_close(module.kv_scales, torch.ones(3))
    for k, v in [([torch.tensor(0.5)], []), ([], [torch.tensor(0.25)])]:
        with pytest.raises(AssertionError, match="must be loaded together"):
            load(k, v)
    load([torch.tensor(0.25), torch.tensor(0.5)], [torch.tensor(0.25)])
    torch.testing.assert_close(module.kv_scales, torch.tensor([1.0, 0.5, 0.25]))
    torch.testing.assert_close(module.inv_kv_scales, torch.tensor([1.0, 2.0, 4.0]))
    monkeypatch.setenv("TRTLLM_LOAD_KV_SCALES", "0")
    load([torch.tensor(0.125)], [])
    load([torch.ones(2)], [])
    torch.testing.assert_close(module.kv_scales, torch.tensor([1.0, 0.5, 0.25]))
    monkeypatch.setenv("TRTLLM_LOAD_KV_SCALES", "1")
    load([torch.tensor(0.125)], [torch.tensor(0.5)])
    torch.testing.assert_close(module.kv_scales, torch.tensor([1.0, 0.125, 0.5]))
    torch.testing.assert_close(module.inv_kv_scales, torch.tensor([1.0, 8.0, 2.0]))
    assert (module.kv_scales.data_ptr(), module.inv_kv_scales.data_ptr()) == pointers


def _mock_mxfp8_ops(
    monkeypatch: pytest.MonkeyPatch,
    flashinfer_gemm: Mock | None = None,
    *,
    flashinfer_op_available: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, Mock, Mock, torch.Tensor, Mock, torch.Tensor]:
    """Replace MXFP8 kernels with CPU doubles and optional FlashInfer registration."""
    quantized = torch.empty((2, 4), dtype=torch.float8_e4m3fn)
    activation_scale = torch.empty(512, dtype=torch.uint8)
    quantize = Mock(return_value=(quantized, activation_scale))
    native_output = torch.empty((2, 3), dtype=torch.bfloat16)
    native_gemm = Mock(return_value=native_output)
    autotuned_output = torch.empty((2, 3), dtype=torch.bfloat16)
    autotuned_gemm = Mock(return_value=autotuned_output)
    fake_trtllm_ops = SimpleNamespace(
        mxfp8_quantize=(quantize),
        mxfp8_mxfp8_gemm=(native_gemm),
        mxfp8_mxfp8_gemm_autotuned=(autotuned_gemm),
    )
    if flashinfer_op_available:
        fake_trtllm_ops.flashinfer_mm_mxfp8 = flashinfer_gemm or Mock()
    fake_torch = SimpleNamespace(
        ops=SimpleNamespace(trtllm=fake_trtllm_ops),
        ones=torch.ones,
        float32=torch.float32,
    )
    monkeypatch.setattr(linear_module, "torch", fake_torch)
    return (
        quantized,
        activation_scale,
        quantize,
        native_gemm,
        native_output,
        autotuned_gemm,
        autotuned_output,
    )


@pytest.mark.cpu_only
def test_registered_flashinfer_mxfp8_wrapper_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the real registered wrapper, mocking only the FlashInfer kernel."""
    expected = torch.full((2, 3), 7, dtype=torch.bfloat16)
    kernel = Mock(return_value=expected)
    monkeypatch.setattr(flashinfer_ops_module, "mm_mxfp8", kernel)
    act = torch.empty((2, 4), dtype=torch.float8_e4m3fn)
    weight = torch.arange(12, dtype=torch.float32).reshape(3, 4).to(torch.float8_e4m3fn)
    act_scale = torch.ones(512, dtype=torch.uint8)
    weight_scale = torch.ones(512, dtype=torch.uint8)

    output = torch.ops.trtllm.flashinfer_mm_mxfp8(
        act, act_scale, weight, weight_scale, torch.bfloat16
    )

    torch.testing.assert_close(output, expected)
    kernel.assert_called_once()
    args = kernel.call_args.args
    assert args[0] is act
    assert args[1].shape == (4, 3)
    assert args[1].stride() == weight.t().stride()
    assert args[1].data_ptr() == weight.data_ptr()
    torch.testing.assert_close(args[1].float(), weight.t().float())
    assert args[2] is act_scale and args[3] is weight_scale
    assert kernel.call_args.kwargs == {
        "out_dtype": torch.bfloat16,
        "use_8x4_sf_layout": False,
        "backend": "cutlass",
    }


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend", ["auto", "flashinfer"])
def test_mxfp8_missing_registered_flashinfer_op(
    monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    """Allow automatic fallback but reject an unavailable explicitly chosen op."""
    monkeypatch.setenv("TRTLLM_MXFP8_GEMM_BACKEND", backend)

    def _mock_mxfp8_cutlass_op_available() -> bool:
        return True

    monkeypatch.setattr(
        linear_module, "_mxfp8_cutlass_op_available", _mock_mxfp8_cutlass_op_available
    )
    monkeypatch.setitem(
        sys.modules,
        "flashinfer",
        SimpleNamespace(autotune=(Mock())),
    )
    _mock_mxfp8_ops(monkeypatch, flashinfer_op_available=False)
    if backend == "flashinfer":
        with pytest.raises(
            RuntimeError, match="requires the pinned flashinfer-python package"
        ) as exc:
            MXFP8LinearMethod()
        assert str(exc.value.__cause__) == "trtllm::flashinfer_mm_mxfp8 is unavailable"
    else:
        method = MXFP8LinearMethod()
        assert method.backend == "trtllm"
        assert not method.uses_flashinfer
        assert method._flashinfer_mxfp8 is None


def test_mxfp8_flashinfer_call_contract(monkeypatch):
    """The forced backend passes native-layout tensors to the opaque op."""
    monkeypatch.setenv("TRTLLM_MXFP8_GEMM_BACKEND", "flashinfer")

    def _mock_mxfp8_cutlass_op_available() -> bool:
        return True

    monkeypatch.setattr(
        linear_module, "_mxfp8_cutlass_op_available", _mock_mxfp8_cutlass_op_available
    )

    expected = torch.empty((2, 3), dtype=torch.bfloat16)
    mm_mxfp8 = Mock(return_value=expected)
    monkeypatch.setitem(
        sys.modules,
        "flashinfer",
        SimpleNamespace(
            mm_mxfp8=(mm_mxfp8),
            autotune=(Mock()),
        ),
    )
    quantized, activation_scale, quantize, _, _, _, _ = _mock_mxfp8_ops(monkeypatch, mm_mxfp8)

    weight = torch.empty((3, 4), dtype=torch.float8_e4m3fn)
    weight_scale = torch.empty(512, dtype=torch.uint8)
    module = SimpleNamespace(weight=weight, weight_scale=weight_scale, dtype=torch.bfloat16)
    activation = torch.randn((2, 4), dtype=torch.bfloat16)

    method = MXFP8LinearMethod()
    method.tune_mxfp8_backends = True
    output = method.apply((module), activation, bias=None)

    assert output is expected
    quantize.assert_called_once_with(activation, True)
    args = mm_mxfp8.call_args.args
    kwargs = mm_mxfp8.call_args.kwargs
    assert args[0] is quantized
    assert args[1] is activation_scale
    assert args[2] is weight
    assert args[3] is weight_scale
    assert args[4] == torch.bfloat16
    assert kwargs == {}


def test_mxfp8_auto_keeps_eager_native_and_captures_flashinfer(monkeypatch):
    """Keep native eager GEMM while routing captured work to the opaque wrapper."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import projection

    monkeypatch.delenv("TRTLLM_MXFP8_GEMM_BACKEND", raising=False)

    def _mock_mxfp8_cutlass_op_available() -> bool:
        return True

    monkeypatch.setattr(
        linear_module, "_mxfp8_cutlass_op_available", _mock_mxfp8_cutlass_op_available
    )

    flashinfer_output = torch.empty((2, 3), dtype=torch.bfloat16)
    mm_mxfp8 = Mock(return_value=flashinfer_output)
    monkeypatch.setitem(
        sys.modules,
        "flashinfer",
        SimpleNamespace(mm_mxfp8=(mm_mxfp8), autotune=nullcontext),
    )
    _, _, _, native_gemm, native_output, autotuned_gemm, autotuned_output = _mock_mxfp8_ops(
        monkeypatch, mm_mxfp8
    )

    def _mock_is_torch_compiling() -> bool:
        return False

    monkeypatch.setattr(linear_module, "is_torch_compiling", _mock_is_torch_compiling)

    module = SimpleNamespace(
        weight=torch.empty((3, 4), dtype=torch.float8_e4m3fn),
        weight_scale=torch.empty(512, dtype=torch.uint8),
        _mxfp8_alpha=torch.ones(1, dtype=torch.float32),
        dtype=torch.bfloat16,
    )
    activation = torch.randn((2, 4), dtype=torch.bfloat16)
    method = MXFP8LinearMethod()
    assert method.enable_flashinfer_auto()

    assert (
        method.apply(
            (module),
            activation,
            bias=None,
        )
        is native_output
    )
    native_gemm.assert_called_once()
    autotuned_gemm.assert_not_called()
    mm_mxfp8.assert_not_called()

    method.enable_native_autotune()
    assert (
        method.apply(
            (module),
            activation,
            bias=None,
        )
        is autotuned_output
    )
    autotuned_gemm.assert_called_once()
    method.mark_native_autotuned()
    method.mark_flashinfer_autotuned()
    with flashinfer_mxfp8_decode_graph_capture():
        assert (
            method.apply(
                (module),
                activation,
                bias=None,
            )
            is flashinfer_output
        )
    mm_mxfp8.assert_called_once()

    # Leaving the decode-capture scope restores the eager/native path.
    assert (
        method.apply(
            (module),
            activation,
            bias=None,
        )
        is native_output
    )
    assert native_gemm.call_count == 2

    method.tune_mxfp8_backends = True
    module.quant_method = method
    module.mxfp8_allowed_backends = ("cutedsl_swap_ab",)
    quantize_gemm = Mock(return_value=autotuned_output)
    prequantized_gemm = Mock(return_value=autotuned_output)
    monkeypatch.setattr(
        linear_module,
        "mxfp8_quantize_gemm_autotuned",
        (quantize_gemm),
    )
    monkeypatch.setattr(
        projection,
        "mxfp8_query_gemm",
        (prequantized_gemm),
    )
    monkeypatch.setattr(
        projection,
        "native_mxfp8_gemm",
        (Mock(return_value=native_output)),
    )
    act, scales = torch.empty((2, 4)), torch.empty(512, dtype=torch.uint8)
    for context in (flashinfer_mxfp8_autotune, flashinfer_mxfp8_decode_graph_capture):
        with context():
            assert (
                method.apply(
                    (module),
                    activation,
                    bias=None,
                )
                is autotuned_output
            )
            assert (
                projection.mxfp8_linear_quantized(
                    (module),
                    act,
                    scales,
                )
                is autotuned_output
            )
            assert quantize_gemm.call_args.args[-1] == module.mxfp8_allowed_backends
            assert (
                prequantized_gemm.call_args.kwargs["allowed_backends"]
                == module.mxfp8_allowed_backends
            )
        assert (
            method.apply(
                (module),
                activation,
                bias=None,
            )
            is native_output
        )
        assert projection.mxfp8_linear_quantized((module), act, scales) is native_output


def _auto_linear_module():
    return SimpleNamespace(
        weight=torch.empty((3, 4), dtype=torch.float8_e4m3fn),
        weight_scale=torch.empty(512, dtype=torch.uint8),
        _mxfp8_alpha=torch.ones(1, dtype=torch.float32),
        dtype=torch.bfloat16,
        mxfp8_allowed_backends=None,
    )


def test_mxfp8_native_dispatch_keeps_captured_auto_linears_on_the_native_op(monkeypatch):
    """Inside the native scope a captured auto linear runs the native GEMM; a forced FlashInfer backend stays."""
    monkeypatch.delenv("TRTLLM_MXFP8_GEMM_BACKEND", raising=False)
    monkeypatch.setattr(linear_module, "_mxfp8_cutlass_op_available", lambda: True)
    flashinfer_output = torch.empty((2, 3), dtype=torch.bfloat16)
    mm_mxfp8 = Mock(return_value=flashinfer_output)
    monkeypatch.setitem(
        sys.modules,
        "flashinfer",
        SimpleNamespace(mm_mxfp8=mm_mxfp8, autotune=Mock()),
    )
    _, _, _, native_gemm, native_output, _, _ = _mock_mxfp8_ops(monkeypatch, mm_mxfp8)
    monkeypatch.setattr(linear_module, "is_torch_compiling", lambda: False)
    tuned_output = torch.empty((2, 3), dtype=torch.bfloat16)
    tuned = Mock(return_value=tuned_output)
    monkeypatch.setattr(linear_module, "mxfp8_quantize_gemm_autotuned", tuned)
    module = _auto_linear_module()
    activation = torch.randn((2, 4), dtype=torch.bfloat16)

    method = MXFP8LinearMethod()
    assert method.enable_flashinfer_auto()
    method.tune_mxfp8_backends = True
    method.mark_flashinfer_autotuned()
    with flashinfer_mxfp8_decode_graph_capture():
        assert method.apply(module, activation, bias=None) is tuned_output
        with mxfp8_native_dispatch():
            assert method.apply(module, activation, bias=None) is native_output
    tuned.assert_called_once()
    native_gemm.assert_called_once()
    method.tune_mxfp8_backends = False
    with flashinfer_mxfp8_decode_graph_capture(), mxfp8_native_dispatch():
        assert method.apply(module, activation, bias=None) is native_output
    mm_mxfp8.assert_not_called()

    monkeypatch.setenv("TRTLLM_MXFP8_GEMM_BACKEND", "flashinfer")
    forced = MXFP8LinearMethod()
    with mxfp8_native_dispatch():
        assert forced.apply(module, activation, bias=None) is flashinfer_output
    mm_mxfp8.assert_called_once()


@pytest.mark.parametrize("cute_dsl_available", [True, False])
def test_mxfp8_cute_dsl_dispatch_runs_the_cute_dsl_gemm_on_the_native_quantization(
    monkeypatch, cute_dsl_available
):
    """Inside the CuTe DSL scope an auto linear runs FlashInfer's CuTe DSL GEMM, or the native one without it."""
    monkeypatch.delenv("TRTLLM_MXFP8_GEMM_BACKEND", raising=False)
    monkeypatch.setattr(linear_module, "_mxfp8_cutlass_op_available", lambda: True)
    mm_mxfp8 = Mock()
    monkeypatch.setitem(
        sys.modules, "flashinfer", SimpleNamespace(mm_mxfp8=mm_mxfp8, autotune=Mock())
    )
    quantized, activation_scale, quantize, native_gemm, native_output, _, _ = _mock_mxfp8_ops(
        monkeypatch, mm_mxfp8
    )
    monkeypatch.setattr(linear_module, "is_torch_compiling", lambda: False)
    monkeypatch.setattr(linear_module, "IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE", cute_dsl_available)
    cute_output = torch.empty((2, 3), dtype=torch.bfloat16)
    runner = Mock()
    runner.return_value.forward.return_value = cute_output
    runner.CUTE_DSL = 0
    monkeypatch.setattr(linear_module, "FlashInferMXFP8GemmRunner", runner)
    tuned = Mock()
    monkeypatch.setattr(linear_module, "mxfp8_quantize_gemm_autotuned", tuned)
    module = _auto_linear_module()
    activation = torch.randn((2, 4), dtype=torch.bfloat16)

    method = MXFP8LinearMethod()
    assert method.enable_flashinfer_auto()
    method.tune_mxfp8_backends = True
    method.mark_flashinfer_autotuned()
    with flashinfer_mxfp8_decode_graph_capture(), mxfp8_cute_dsl_dispatch():
        output = method.apply(module, activation, bias=None)
    tuned.assert_not_called()
    mm_mxfp8.assert_not_called()
    if cute_dsl_available:
        assert output is cute_output
        assert runner.return_value.forward.call_args.kwargs["tactic"] == runner.CUTE_DSL
        native_gemm.assert_not_called()
        # Two rows stay under the CuTe DSL quantize threshold: the native quantization feeds it.
        assert quantize.call_args.args[0] is activation
        runner.assert_called_once_with(module.dtype)
        inputs = runner.return_value.forward.call_args.args[0]
        expected = [quantized, activation_scale, module.weight, module.weight_scale]
        assert len(inputs) == 4 and all(a is b for a, b in zip(inputs, expected))
    else:
        assert output is native_output
        runner.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend", ["auto", "flashinfer"])
def test_mxfp8_compile_skips_context_dispatch(
    monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    """Compilation must not read Python ContextVars, even after decode tuning."""
    monkeypatch.setenv("TRTLLM_MXFP8_GEMM_BACKEND", backend)

    def _mock_mxfp8_cutlass_op_available() -> bool:
        return True

    monkeypatch.setattr(
        linear_module, "_mxfp8_cutlass_op_available", _mock_mxfp8_cutlass_op_available
    )

    def _mock_is_torch_compiling() -> bool:
        return True

    monkeypatch.setattr(linear_module, "is_torch_compiling", _mock_is_torch_compiling)
    monkeypatch.setitem(
        sys.modules,
        "flashinfer",
        SimpleNamespace(autotune=(Mock())),
    )
    flashinfer_output = torch.empty((2, 3), dtype=torch.bfloat16)
    flashinfer_gemm = Mock(return_value=flashinfer_output)
    _, _, _, native_gemm, native_output, _, _ = _mock_mxfp8_ops(monkeypatch, flashinfer_gemm)
    for name in (
        "_FLASHINFER_MXFP8_AUTOTUNE_ACTIVE",
        "_FLASHINFER_MXFP8_DECODE_GRAPH_CAPTURE_ACTIVE",
        "_MXFP8_NATIVE_DISPATCH_ACTIVE",
        "_MXFP8_CUTE_DSL_DISPATCH_ACTIVE",
    ):
        monkeypatch.setattr(
            linear_module, name, SimpleNamespace(get=Mock(side_effect=AssertionError))
        )
    method = MXFP8LinearMethod()
    method.tune_mxfp8_backends = True
    method.mark_flashinfer_autotuned()
    module = SimpleNamespace(
        weight=torch.empty((3, 4), dtype=torch.float8_e4m3fn),
        weight_scale=torch.empty(512, dtype=torch.uint8),
        _mxfp8_alpha=torch.ones(1, dtype=torch.float32),
        dtype=torch.bfloat16,
    )
    result = method.apply(
        (module),
        torch.empty((2, 4), dtype=torch.bfloat16),
        bias=None,
    )
    assert result is (native_output if backend == "auto" else flashinfer_output)
    assert native_gemm.call_count == (backend == "auto")
    assert flashinfer_gemm.call_count == (backend == "flashinfer")


def test_mxfp8_auto_fallback_does_not_rearm_native_autotuning(monkeypatch):
    """Falling back after native warmup keeps serving on the plain native op."""
    monkeypatch.delenv("TRTLLM_MXFP8_GEMM_BACKEND", raising=False)

    def _mock_mxfp8_cutlass_op_available() -> bool:
        return True

    monkeypatch.setattr(
        linear_module, "_mxfp8_cutlass_op_available", _mock_mxfp8_cutlass_op_available
    )
    monkeypatch.setitem(
        sys.modules,
        "flashinfer",
        SimpleNamespace(
            mm_mxfp8=(Mock()),
            autotune=(Mock()),
        ),
    )
    _, _, _, native_gemm, native_output, autotuned_gemm, _ = _mock_mxfp8_ops(monkeypatch)

    module = SimpleNamespace(
        weight=torch.empty((3, 4), dtype=torch.float8_e4m3fn),
        weight_scale=torch.empty(512, dtype=torch.uint8),
        _mxfp8_alpha=torch.ones(1, dtype=torch.float32),
        dtype=torch.bfloat16,
    )
    activation = torch.randn((2, 4), dtype=torch.bfloat16)
    method = MXFP8LinearMethod()
    method.mark_native_autotuned()
    assert method.enable_flashinfer_auto()

    method.disable_flashinfer_auto()

    assert method.backend == "trtllm"
    assert not method.needs_native_autotune
    assert (
        method.apply(
            (module),
            activation,
            bias=None,
        )
        is native_output
    )
    native_gemm.assert_called_once()
    autotuned_gemm.assert_not_called()


@pytest.mark.parametrize(
    "num_tokens,expected",
    [
        (1, 1),
        (6552, 6552),
        (6553, 8192),
        (8192, 8192),
        (8193, 8193),
        (13105, 13105),
        (13106, 16384),
        (16384, 16384),
        (16385, 16385),
        (19658, 19658),
        (19659, 32768),
        (32768, 32768),
        (32769, 32769),
    ],
)
def test_mxfp8_large_m_bucket_mapping(num_tokens, expected):
    assert _map_to_mxfp8_large_m_bucket(num_tokens) == expected


@pytest.mark.parametrize(
    "max_num_tokens,expected",
    [
        (4096, ()),
        (6599, (8192,)),
        (14906, (8192, 16384)),
        (29765, (8192, 16384, 32768)),
    ],
)
def test_mxfp8_large_m_tuning_buckets(max_num_tokens, expected):
    assert _get_mxfp8_large_m_tuning_buckets(max_num_tokens) == expected


def test_mxfp8_large_m_cache_profile_maps_act_and_constrains_scale():
    AutoTuner._find_nearest_profile.cache_clear()
    input_shapes = (
        torch.Size((6599, 6144)),
        torch.Size((1277952,)),
        torch.Size((9216, 6144)),
        torch.Size((1769472,)),
        torch.Size((1,)),
    )
    profile = AutoTuner._find_nearest_profile(
        input_shapes,
        MXFP8GemmRunner.tuning_config.dynamic_tensor_specs,
        MXFP8GemmRunner.tuning_config.constraint_specs,
    )
    assert profile == (
        (8192, 6144),
        (-1,),
        (9216, 6144),
        (1769472,),
        (1,),
    )


def test_mxfp8_native_autotuner_dispatch(monkeypatch):
    def _mock_mxfp8_cutlass_op_available() -> bool:
        return True

    monkeypatch.setattr(
        linear_module, "_mxfp8_cutlass_op_available", _mock_mxfp8_cutlass_op_available
    )
    _, _, _, native_gemm, native_output, autotuned_gemm, autotuned_output = _mock_mxfp8_ops(
        monkeypatch
    )

    module = SimpleNamespace(
        weight=torch.empty((3, 4), dtype=torch.float8_e4m3fn),
        weight_scale=torch.empty(512, dtype=torch.uint8),
        _mxfp8_alpha=torch.ones(1, dtype=torch.float32),
        dtype=torch.bfloat16,
    )
    activation = torch.randn((2, 4), dtype=torch.bfloat16)

    method = MXFP8LinearMethod()
    assert not method.use_native_autotuner
    assert not method.needs_native_autotune
    assert (
        method.apply(
            (module),
            activation,
            bias=None,
        )
        is native_output
    )
    native_gemm.assert_called_once()
    autotuned_gemm.assert_not_called()

    method.enable_native_autotune()
    assert method.use_native_autotuner
    assert method.needs_native_autotune
    assert (
        method.apply(
            (module),
            activation,
            bias=None,
        )
        is autotuned_output
    )
    autotuned_gemm.assert_called_once()

    method.mark_native_autotuned()
    assert not method.needs_native_autotune
    assert (
        method.apply(
            (module),
            activation,
            bias=None,
        )
        is native_output
    )
    autotuned_gemm.assert_called_once()
    assert native_gemm.call_count == 2


def test_mxfp8_native_autotuner_syncs_all_profiles(monkeypatch):
    bf16_runner = Mock()
    fp16_runner = Mock()
    monkeypatch.setattr(
        MXFP8GemmRunner,
        "runner_dict",
        {
            (torch.bfloat16, 100): bf16_runner,
            (torch.float16, 100): fp16_runner,
        },
    )
    bf16_profile = (
        (8192, 6144),
        (-1,),
        (9216, 6144),
        (1769472,),
        (1,),
    )
    fp16_profile = (
        (16384, 6144),
        (-1,),
        (9216, 6144),
        (3538944,),
        (1,),
    )
    cache = {
        (
            "trtllm::mxfp8_mxfp8_gemm_autotuned::gemm",
            "MXFP8GemmRunner",
            str((torch.bfloat16, 100)),
            bf16_profile,
        ): (0, 17, 0.25),
        (
            "trtllm::mxfp8_mxfp8_gemm_autotuned::gemm",
            "MXFP8GemmRunner",
            str((torch.float16, 100)),
            fp16_profile,
        ): (0, 23, 0.20),
        (
            "trtllm::mxfp8_mxfp8_gemm_autotuned::gemm",
            "OtherRunner",
            str((torch.bfloat16, 100)),
            bf16_profile,
        ): (0, 29, 0.15),
        (
            "trtllm::mxfp8_mxfp8_gemm_autotuned::gemm",
            "MXFP8GemmRunner",
            str((torch.float32, 100)),
            bf16_profile,
        ): (0, 31, 0.10),
    }
    profiling_cache = Mock()
    profiling_cache.get_specific_custom_op.return_value = cache
    tuner = Mock(profiling_cache=profiling_cache)

    MXFP8GemmRunner.sync_all_tactic_caches((tuner))

    bf16_runner.register_tactic.assert_called_once_with(8192, 9216, 6144, 17)
    fp16_runner.register_tactic.assert_called_once_with(16384, 9216, 6144, 23)


def test_mxfp8_native_autotuner_rejects_mismatched_k(monkeypatch):
    native_runner = Mock()
    monkeypatch.setattr(
        MXFP8GemmRunner,
        "runner_dict",
        {(torch.bfloat16, 100): native_runner},
    )
    cache_key = (
        "trtllm::mxfp8_mxfp8_gemm_autotuned::gemm",
        "MXFP8GemmRunner",
        str((torch.bfloat16, 100)),
        (
            (8192, 6144),
            (-1,),
            (9216, 4096),
            (1769472,),
            (1,),
        ),
    )
    profiling_cache = Mock()
    profiling_cache.get_specific_custom_op.return_value = {cache_key: (0, 17, 0.25)}
    tuner = Mock(profiling_cache=profiling_cache)
    with pytest.raises(ValueError, match="mismatched K dimensions"):
        MXFP8GemmRunner.sync_all_tactic_caches((tuner))


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend", [None, "flashinfer", "trtllm", "auto"])
def test_mxfp8_flashinfer_only_gpu_backend(monkeypatch, backend):
    """Without the native GEMM, FlashInfer is the default and the only accepted backend."""
    if backend is None:
        monkeypatch.delenv("TRTLLM_MXFP8_GEMM_BACKEND", raising=False)
    else:
        monkeypatch.setenv("TRTLLM_MXFP8_GEMM_BACKEND", backend)

    def _mock_mxfp8_cutlass_op_available() -> bool:
        return False

    monkeypatch.setattr(
        linear_module, "_mxfp8_cutlass_op_available", _mock_mxfp8_cutlass_op_available
    )

    def _mock_mxfp8_flashinfer_only() -> bool:
        return True

    monkeypatch.setattr(linear_module, "_mxfp8_flashinfer_only", _mock_mxfp8_flashinfer_only)
    monkeypatch.setitem(
        sys.modules,
        "flashinfer",
        SimpleNamespace(autotune=(Mock())),
    )
    _mock_mxfp8_ops(monkeypatch)
    if backend in ("trtllm", "auto"):
        with pytest.raises(ValueError, match="SM100-family GPUs only"):
            MXFP8LinearMethod()
    else:
        method = MXFP8LinearMethod()
        assert method.use_cutlass
        assert method.backend == "flashinfer"
        assert method._flashinfer_mxfp8 is not None


def test_mxfp8_rejects_unknown_backend(monkeypatch):
    monkeypatch.setenv("TRTLLM_MXFP8_GEMM_BACKEND", "unknown")
    with pytest.raises(ValueError, match="TRTLLM_MXFP8_GEMM_BACKEND"):
        MXFP8LinearMethod()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="MXFP8 Linear load path requires CUDA")
def test_mxfp8_linear_reference_matches_dequant():
    """End-to-end Linear MXFP8 forward (whichever path is active) vs the
    out-of-module dequant reference. Uses norm-relative tolerance because the
    CUTLASS path's per-element error is larger than 2% but the aggregate
    output is still aligned (this is fundamental to MXFP8's coarse 32-element
    block scaling, not a kernel bug).
    """
    torch.manual_seed(0)
    out_f, in_f = 128, 256
    w = torch.randn(out_f, in_f, dtype=torch.bfloat16)
    w_e4m3, scale = quant_bf16_to_mxfp8(w, 32)

    qc = QuantConfig(quant_algo=QuantAlgo.MXFP8, group_size=32)
    lin = Linear(
        in_features=in_f,
        out_features=out_f,
        bias=False,
        dtype=torch.bfloat16,
        quant_config=qc,
    ).cuda()
    # Mirror the checkpoint key naming (`weight_scale_inv`).
    lin.load_weights([{"weight": w_e4m3, "weight_scale_inv": scale}])

    x = torch.randn(4, in_f, dtype=torch.bfloat16, device="cuda")
    got = lin(x)
    w_deq = dequant_mxfp8_weight(w_e4m3, scale, 32).cuda()
    ref = (x.float() @ w_deq.t()).to(torch.bfloat16)
    rel = (got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
    assert rel < 0.1, f"rel err {rel} (got={got.dtype}, ref={ref.dtype})"


def _mxfp8_cutlass_op_available():
    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability()[0] != 10:
        return False
    return hasattr(torch.ops.trtllm, "mxfp8_mxfp8_gemm")


@pytest.mark.skipif(
    not _mxfp8_cutlass_op_available(),
    reason="MXFP8xMXFP8 GEMM op not compiled or not SM100 family",
)
def test_mxfp8_linear_cutlass_matches_reference():
    """End-to-end CUTLASS path: must agree with the dequant reference."""
    torch.manual_seed(0)
    out_f, in_f = 256, 512
    w = torch.randn(out_f, in_f, dtype=torch.bfloat16)
    w_e4m3, scale = quant_bf16_to_mxfp8(w, 32)
    x = torch.randn(16, in_f, dtype=torch.bfloat16, device="cuda")

    qc = QuantConfig(quant_algo=QuantAlgo.MXFP8, group_size=32)
    lin = Linear(
        in_features=in_f,
        out_features=out_f,
        bias=False,
        dtype=torch.bfloat16,
        quant_config=qc,
    ).cuda()
    lin.load_weights([{"weight": w_e4m3, "weight_scale_inv": scale}])

    got = lin(x)
    w_deq = dequant_mxfp8_weight(w_e4m3, scale, 32).cuda()
    ref = (x.float() @ w_deq.t()).to(torch.bfloat16)
    rel = (got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
    assert rel < 0.05, f"CUTLASS vs reference rel err {rel}"


@pytest.mark.skipif(
    not _mxfp8_cutlass_op_available(),
    reason="MXFP8xMXFP8 GEMM op not compiled or not SM100 family",
)
@pytest.mark.parametrize("batch_size", (1, 8, 16, 32))
def test_mxfp8_flashinfer_decode_graph_matches_native(monkeypatch, batch_size):
    """FlashInfer must consume TRT-LLM's swizzled scales like the native op.

    Tune a large-M warmup shape, then replay several decode graph shapes. This
    protects the decode-only path from a silent scale-layout or tactic-cache
    miss during graph capture.
    """
    try:
        import flashinfer  # noqa: F401
    except ImportError:
        pytest.skip("FlashInfer is not installed")

    monkeypatch.delenv("TRTLLM_MXFP8_GEMM_BACKEND", raising=False)
    torch.manual_seed(0)
    out_f, in_f = 256, 512
    weight = torch.randn(out_f, in_f, dtype=torch.bfloat16)
    weight_e4m3, weight_scale = quant_bf16_to_mxfp8(weight, 32)
    warmup_x = torch.randn(128, in_f, dtype=torch.bfloat16, device="cuda")
    x = torch.randn(batch_size, in_f, dtype=torch.bfloat16, device="cuda")
    quant_config = QuantConfig(quant_algo=QuantAlgo.MXFP8, group_size=32)

    native = Linear(
        in_features=in_f,
        out_features=out_f,
        bias=False,
        dtype=torch.bfloat16,
        quant_config=quant_config,
    ).cuda()
    flashinfer_linear = Linear(
        in_features=in_f,
        out_features=out_f,
        bias=False,
        dtype=torch.bfloat16,
        quant_config=quant_config,
    ).cuda()
    weights = [{"weight": weight_e4m3, "weight_scale_inv": weight_scale}]
    native.load_weights(weights)
    flashinfer_linear.load_weights(weights)
    native_output = native(x)
    method = flashinfer_linear.quant_method
    assert isinstance(method, MXFP8LinearMethod)
    assert method.enable_flashinfer_auto()
    with flashinfer_mxfp8_autotune():
        warmup_output = flashinfer_linear(warmup_x)
    method.mark_flashinfer_autotuned()
    torch.testing.assert_close(warmup_output, native(warmup_x), rtol=2e-2, atol=2e-2)

    flashinfer_gemm = Mock(wraps=method._flashinfer_mxfp8)
    method._flashinfer_mxfp8 = flashinfer_gemm
    static_x = x.clone()
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        with flashinfer_mxfp8_decode_graph_capture():
            graph_output = flashinfer_linear(static_x)
    assert flashinfer_gemm.call_count == 1
    graph.replay()
    torch.testing.assert_close(graph_output, native_output, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(
    not _mxfp8_cutlass_op_available(),
    reason="MXFP8xMXFP8 GEMM op not compiled or not SM100 family",
)
@pytest.mark.parametrize("batch_size", (1, 192, 257))
def test_mxfp8_decode_graph_backend_tuning_matches_native(monkeypatch, batch_size):
    """Profile exact shapes through Linear, then reuse the winner during graph replay."""
    from flashinfer.autotuner import AutoTuner as FlashInferAutoTuner

    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    if not IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE:
        pytest.skip("FlashInfer CuTeDSL MXFP8 kernels are not available")

    monkeypatch.delenv("TRTLLM_MXFP8_GEMM_BACKEND", raising=False)
    torch.manual_seed(0)
    out_f, in_f = 256, 512
    weight = torch.randn(out_f, in_f, dtype=torch.bfloat16)
    weight_e4m3, weight_scale = quant_bf16_to_mxfp8(weight, 32)
    x = torch.randn(batch_size, in_f, dtype=torch.bfloat16, device="cuda")
    quant_config = QuantConfig(quant_algo=QuantAlgo.MXFP8, group_size=32)

    native = Linear(
        in_features=in_f,
        out_features=out_f,
        bias=False,
        dtype=torch.bfloat16,
        quant_config=quant_config,
    ).cuda()
    tuned = Linear(
        in_features=in_f,
        out_features=out_f,
        bias=False,
        dtype=torch.bfloat16,
        quant_config=quant_config,
    ).cuda()
    weights = [{"weight": weight_e4m3, "weight_scale_inv": weight_scale}]
    native.load_weights(weights)
    tuned.load_weights(weights)
    native_output = native(x)

    method = tuned.quant_method
    assert isinstance(method, MXFP8LinearMethod)
    assert method.enable_flashinfer_auto()
    method.tune_mxfp8_backends = True

    profiled = []
    profile = tuner._profile_single_kernel

    def record_profile(*, runner, inputs, tactic, **kwargs):
        elapsed = profile(runner=runner, inputs=inputs, tactic=tactic, **kwargs)
        if isinstance(runner, MXFP8GemmUnifiedRunner):
            profiled.append((inputs[0].shape[0], tactic))
        return elapsed

    monkeypatch.setattr(tuner, "_profile_single_kernel", record_profile)
    monkeypatch.setattr(
        FlashInferAutoTuner.get(), "choose_one", Mock(side_effect=AssertionError("Nested tuning"))
    )

    # Both CuTeDSL candidates must run and match, independent of which
    # backend wins the profiling below.
    act, act_scale = MXFP8QuantizeRunner(x.dtype)([x], tactic=MXFP8QuantizeRunner.CUTE_DSL)
    cute_dsl_output = FlashInferMXFP8GemmRunner(tuned.dtype, "flashinfer_cute_dsl")(
        [act, act_scale, tuned.weight, tuned.weight_scale],
    )
    torch.testing.assert_close(cute_dsl_output, native_output, rtol=2e-2, atol=2e-2)

    # Warmup profiles concrete candidates at this exact row count.
    with flashinfer_mxfp8_autotune():
        warmup_output = tuned(x)
    torch.testing.assert_close(warmup_output, native_output, rtol=2e-2, atol=2e-2)
    assert {rows for rows, _ in profiled} == {batch_size}
    assert any(tactic[0].startswith("flashinfer_") for _, tactic in profiled)
    assert any(tactic[0] == "trtllm_cutlass" for _, tactic in profiled)
    assert {tactic[1] for _, tactic in profiled if tactic[0] == "cutedsl_swap_ab"} == set(range(6))
    monkeypatch.setattr(
        tuner,
        "_profile_single_kernel",
        (Mock(side_effect=AssertionError("Unexpected retuning"))),
    )
    with flashinfer_mxfp8_autotune():
        torch.testing.assert_close(tuned(x), warmup_output, rtol=0, atol=0)

    # Capture pass: the in-process winners are reused without profiling.
    static_x = x.clone()
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        with flashinfer_mxfp8_decode_graph_capture():
            graph_output = tuned(static_x)

    # Replay on a fresh input so the check cannot pass on the captured result.
    replay_x = torch.randn_like(x)
    static_x.copy_(replay_x)
    graph.replay()
    torch.testing.assert_close(graph_output, native(replay_x), rtol=2e-2, atol=2e-2)

    tuner._profile_single_kernel.assert_not_called()


@pytest.mark.skipif(
    not _mxfp8_cutlass_op_available(),
    reason="MXFP8xMXFP8 GEMM op not compiled or not SM100 family",
)
def test_mxfp8_decode_graph_pass_times_every_row_count_once_across_ranks(monkeypatch):
    """In a decode-graph warmup pass the GEMM calls of every row count are timed at the pass's
    end: the two ranks of a group time each (rows, tactic) once between them, a swap-AB tile's on
    one rank (its kernel is the same at every row count), and the capture finds every winner."""
    from flashinfer.autotuner import AutoTuner as FlashInferAutoTuner

    if not IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE:
        pytest.skip("FlashInfer CuTeDSL MXFP8 kernels are not available")

    monkeypatch.delenv("TRTLLM_MXFP8_GEMM_BACKEND", raising=False)
    torch.manual_seed(0)
    out_f, in_f, rows = 256, 512, (1, 8, 32)
    weight = torch.randn(out_f, in_f, dtype=torch.bfloat16)
    weight_e4m3, weight_scale = quant_bf16_to_mxfp8(weight, 32)
    quant_config = QuantConfig(quant_algo=QuantAlgo.MXFP8, group_size=32)
    weights = [{"weight": weight_e4m3, "weight_scale_inv": weight_scale}]
    native, tuned = (
        Linear(
            in_features=in_f,
            out_features=out_f,
            bias=False,
            dtype=torch.bfloat16,
            quant_config=quant_config,
        ).cuda()
        for _ in range(2)
    )
    native.load_weights(weights)
    tuned.load_weights(weights)
    method = tuned.quant_method
    assert isinstance(method, MXFP8LinearMethod)
    assert method.enable_flashinfer_auto()
    method.tune_mxfp8_backends = True
    monkeypatch.setattr(
        FlashInferAutoTuner.get(), "choose_one", Mock(side_effect=AssertionError("Nested tuning"))
    )
    xs = {m: torch.randn(m, in_f, dtype=torch.bfloat16, device="cuda") for m in rows}

    gathered = {}

    class SequentialDist:
        """A rank's n-th all-gather returns the n-th objects of the ranks run so far."""

        def __init__(self, rank):
            self.rank = rank

        def tp_cp_allgather(self, obj):
            calls = gathered.setdefault(self.rank, [])
            calls.append(obj)
            n = len(calls) - 1
            return [gathered[r][n] for r in sorted(gathered) if len(gathered[r]) > n]

    profiled = []
    for rank in range(2):
        tuner = AutoTuner()
        tuner.setup_distributed_state(
            Mapping(world_size=2, rank=rank, tp_size=2), dist=SequentialDist(rank)
        )
        monkeypatch.setattr(AutoTuner, "_instance", tuner)
        profile = tuner._profile_single_kernel

        def record_profile(*, runner, inputs, tactic, rank=rank, profile=profile, **kwargs):
            if isinstance(runner, MXFP8GemmUnifiedRunner):
                profiled.append((rank, inputs[0].shape[0], tactic))
            return profile(runner=runner, inputs=inputs, tactic=tactic, **kwargs)

        monkeypatch.setattr(tuner, "_profile_single_kernel", record_profile)
        with flashinfer_mxfp8_autotune(), tuner.tuning_pass("test"):
            for m in rows:
                tuned(xs[m])
            # The GEMM calls of the pass time nothing.
            assert not [entry for entry in profiled if entry[0] == rank]
        assert len(gathered[rank]) == 2  # The agreement and the merge.

    # Between them the ranks timed every (rows, tactic) once, a swap-AB tile on one rank.
    counts = Counter((m, tactic) for _, m, tactic in profiled)
    assert {m for m, _ in counts} == set(rows) and set(counts.values()) == {1}, counts
    swap_ab = {tactic for _, _, tactic in profiled if tactic[0] == "cutedsl_swap_ab"}
    assert swap_ab, profiled
    for tactic in swap_ab:
        assert len({rank for rank, _, timed in profiled if timed == tactic}) == 1, tactic
    runner = MXFP8GemmUnifiedRunner(torch.bfloat16)
    assert runner.build_key([], None, ("trtllm_cutlass", 0)) is None
    assert runner.build_key([], None, ("flashinfer_cutlass", 0)) is None

    # The capture finds the winners the last rank merged, and compiled.
    monkeypatch.setattr(
        tuner, "_profile_single_kernel", Mock(side_effect=AssertionError("Unexpected retuning"))
    )
    for m in rows:
        static_x = xs[m].clone()
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            with flashinfer_mxfp8_decode_graph_capture():
                graph_output = tuned(static_x)
        replay_x = torch.randn_like(xs[m])
        static_x.copy_(replay_x)
        graph.replay()
        torch.testing.assert_close(graph_output, native(replay_x), rtol=2e-2, atol=2e-2)
    tuner._profile_single_kernel.assert_not_called()


def _even_rows(rows: int, rank: int, tp_size: int) -> tuple[int, int]:
    """Row range of `rank` when `rows` are split evenly over `tp_size` ranks."""
    return rank * rows // tp_size, (rank + 1) * rows // tp_size


def test_mxfp8_fused_scales_missing_shard_scale_names_the_shard() -> None:
    """A fused load fails when one shard carries no scale, naming that shard."""
    module = Mock(spec=Linear)
    module.load_shard = Mock(side_effect=lambda weights, label, device, name: weights.get(label))
    scale = torch.ones(32, 8, dtype=torch.uint8)
    weights = [{"weight_scale_inv": scale}, {}, {"weight_scale_inv": scale}]
    with pytest.raises(ValueError, match="weight_scale_inv for shard 'k'"):
        MXFP8LinearMethod()._load_fused_weight_scales(
            (module),
            weights,
            ("q", "k", "v"),
        )
    assert [c.kwargs["name"] for c in module.load_shard.call_args_list] == ["q", "k"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="MXFP8 Linear load path requires CUDA")
@pytest.mark.parametrize(
    "weight_mode,shard_rows,override",
    [
        # Eight Q heads and four K/V heads of 32 rows, evenly split over TP4.
        (WeightMode.FUSED_QKV_LINEAR, {"q": 256, "k": 128, "v": 128}, None),
        # K/V heads duplicated for TP4 (two heads repeated), then split evenly.
        (WeightMode.FUSED_QKV_LINEAR, {"q": 256, "k": 128, "v": 128}, "duplicated_kv"),
        # One K/V head replicated whole on every rank, Q split by override.
        (WeightMode.FUSED_QKV_LINEAR, {"q": 256, "k": 32, "v": 32}, "replicated_kv"),
        (WeightMode.FUSED_GATE_UP_LINEAR, {"gate": 256, "up": 256}, None),
        # Uneven gate rows with an up projection replicated on every rank.
        (WeightMode.FUSED_GATE_UP_LINEAR, {"gate": 256, "up": 32}, "uneven"),
    ],
)
def test_mxfp8_fused_scales_follow_weight_rows_per_tp_rank(weight_mode, shard_rows, override):
    """Each rank keeps the UE8M0 scale rows of exactly the weight rows it loads.

    Scale exponents differ per row, so a scale row paired with another row's
    weights changes the output by powers of two.
    """
    torch.manual_seed(0)
    tp_size, in_f = 4, 256
    names = list(shard_rows)
    # FP8 weights travel as uint8 views: byte-level slicing and comparison.
    sources = {}
    for name, rows in shard_rows.items():
        w = (torch.randn(rows, in_f) * 2).to(torch.float8_e4m3fn).view(torch.uint8)
        exponents = torch.randint(121, 134, (rows, 1)) + torch.randint(-1, 2, (rows, in_f // 32))
        sources[name] = (w, exponents.to(torch.uint8))
    if override == "duplicated_kv":
        # What the HF weight mappers hand the loader for two KV heads on TP4.
        for name in ("k", "v"):
            w, s = sources[name]
            sources[name] = tuple(
                torch.cat([t[head * 32 : (head + 1) * 32] for head in (0, 0, 1, 1)]) for t in (w, s)
            )
    uneven_gate = [(0, 96), (96, 160), (160, 224), (224, 256)]
    x = torch.randn(16, in_f, dtype=torch.bfloat16, device="cuda")
    qc = QuantConfig(quant_algo=QuantAlgo.MXFP8, group_size=32)

    for rank in range(tp_size):
        if override == "replicated_kv":
            ranges = {"q": _even_rows(256, rank, tp_size), "k": (0, 32), "v": (0, 32)}
        elif override == "uneven":
            ranges = {"gate": uneven_gate[rank], "up": (0, 32)}
        else:
            ranges = {name: _even_rows(sources[name][0].shape[0], rank, tp_size) for name in names}
        lin = Linear(
            in_features=in_f,
            out_features=sum(w.shape[0] for w, _ in sources.values()),
            bias=False,
            dtype=torch.bfloat16,
            mapping=Mapping(world_size=tp_size, rank=rank, tp_size=tp_size),
            tensor_parallel_mode=TensorParallelMode.COLUMN,
            quant_config=qc,
            weights_loading_config=WeightsLoadingConfig(weight_mode=weight_mode),
            reduce_output=False,
            override_tp_sharding=ranges if override in ("replicated_kv", "uneven") else None,
        ).cuda()
        lin.load_weights(
            [
                {
                    "weight": sources[name][0].view(torch.float8_e4m3fn),
                    "weight_scale_inv": sources[name][1],
                }
                for name in names
            ]
        )

        expected_w = torch.cat([sources[n][0][slice(*ranges[n])] for n in names])
        expected_s = torch.cat([sources[n][1][slice(*ranges[n])] for n in names])
        assert torch.equal(lin.weight.view(torch.uint8).cpu(), expected_w), rank
        stored = expected_s.cuda()
        if lin.quant_method.use_cutlass:
            stored = torch.ops.trtllm.block_scale_interleave(stored)
        assert torch.equal(lin.weight_scale.view(torch.uint8).flatten(), stored.flatten()), rank

        dequant = dequant_mxfp8_weight(expected_w.view(torch.float8_e4m3fn), expected_s, 32)
        ref = x.float() @ dequant.cuda().t()
        out = lin(x).float()
        rel = (out - ref).norm() / ref.norm().clamp_min(1e-6)
        # Dynamic MXFP8 activations cost about 1% relative error; a scale row
        # on the wrong weight row is off by at least a factor of two.
        assert rel < 0.05, (rank, float(rel))


@pytest.mark.skipif(
    not _mxfp8_cutlass_op_available() or not IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE,
    reason="Needs the native MXFP8 quantizer and FlashInfer's CuTeDSL one",
)
def test_mxfp8_quantize_activation_matches_native():
    x = torch.randn(_CUTE_DSL_MXFP8_QUANTIZE_MIN_ROWS, 1280, dtype=torch.bfloat16, device="cuda")
    act, act_scale = mxfp8_quantize_activation(x)
    native_act, native_scale = torch.ops.trtllm.mxfp8_quantize(x, True)
    assert torch.equal(act.view(torch.uint8), native_act.view(torch.uint8))
    assert torch.equal(act_scale.view(torch.uint8), native_scale.view(torch.uint8))


def _mxfp8_swapab_inputs(rows, n, k):
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
    activation = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
    weight_fp8, weight_scale = torch.ops.trtllm.mxfp8_quantize(weight, True)
    activation_fp8, activation_scale = torch.ops.trtllm.mxfp8_quantize(activation, True)
    return [
        activation_fp8,
        activation_scale.view(torch.uint8),
        weight_fp8,
        weight_scale.view(torch.uint8),
    ]


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="Needs SM100, SM103 or SM107",
)
@pytest.mark.parametrize("tactic", range(6))
@pytest.mark.parametrize("rows,n,k", [(1, 8, 32), (257, 136, 96)])
@torch.inference_mode()
def test_mxfp8_swapab_matches_reference(rows, n, k, tactic):
    """Both tiles handle M/N/K tails against an independent reference."""
    from tensorrt_llm._torch.modules.mxfp8_swapab import MXFP8SwapABGemmRunner
    from tensorrt_llm._torch.utils import unswizzle_sf

    def dequantize(values, scales):
        m, k = values.shape
        linear_scales = unswizzle_sf(
            scales, ((m + 127) // 128) * 128, ((k + 127) // 128) * 128, 32
        )[:m, : k // 32]
        return dequant_mxfp8_weight(values, linear_scales).double()

    inputs = _mxfp8_swapab_inputs(rows, n, k)
    act, act_scale, weight, weight_scale = inputs
    expected = (dequantize(act, act_scale) @ dequantize(weight, weight_scale).t()).bfloat16()
    runner = MXFP8SwapABGemmRunner(torch.bfloat16)
    actual = runner(inputs, tactic=tactic)
    assert actual.shape == (rows, n) and actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(
    not _mxfp8_cutlass_op_available()
    or not IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="Needs SM100/SM103, the native MXFP8 GEMM and FlashInfer's CuTeDSL MXFP8 kernels",
)
@torch.inference_mode()
def test_mxfp8_projection_gemms_keep_the_native_bits(monkeypatch):
    """At the DeepSeek-V4.1 projection shapes, every tactic of the decode-step tuner (ll, mid and
    hi rows) and the decoder pass's dense CuTe DSL GEMM, eager and captured, give the native GEMM's
    bits; the small-M kernel gives the same bits with two tiles per CTA as with one."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import dense_mxfp8_gemm
    from tensorrt_llm._torch.modules.low_m_gemm import mxfp8_lowm_linear

    native = MXFP8GemmRunner(torch.bfloat16).mxfp8_gemm_runner
    runner = MXFP8GemmUnifiedRunner(torch.bfloat16)
    alpha = torch.ones(1, dtype=torch.float32, device="cuda")
    torch.manual_seed(0)

    def quantize(rows, columns, scale=1.0):
        return torch.ops.trtllm.mxfp8_quantize(
            torch.randn(rows, columns, device="cuda", dtype=torch.bfloat16) * scale, True
        )

    def unified_inputs(x, weight, weight_scale):
        act, act_scale = torch.ops.trtllm.mxfp8_quantize(x, True)
        return [act, act_scale.view(torch.uint8), weight, weight_scale.view(torch.uint8)]

    # Decode steps: the fused Q-A + KV and the O-B projection.
    for n, k in ((1792, 5120), (5120, 8192)):
        weight, weight_scale = quantize(n, k, 0.02)
        for rows in (6, 150, 1280):
            x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
            inputs = unified_inputs(x, weight, weight_scale)
            expected = native.run_gemm(*inputs[:2], weight, weight_scale, alpha, -1)
            tactics = runner.get_valid_tactics(inputs, None)
            assert {backend for backend, _ in tactics} == set(
                mxfp8_gemm_module.MXFP8_DEFAULT_BACKENDS
            )
            for tactic in tactics:
                assert torch.equal(runner(inputs, tactic=tactic), expected), (rows, tactic)
            # A row's output does not depend on the other rows.
            one = runner(unified_inputs(x[:1], weight, weight_scale), tactic=tactics[0])
            assert torch.equal(one, expected[:1]), rows

    # The decode-step tuner profiles every tactic with a cold L2; the ranks then agree.
    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    cold = []
    profile = tuner._profile_cold_l2

    def record(*args, **kwargs):
        cold.append(1)
        return profile(*args, **kwargs)

    monkeypatch.setattr(tuner, "_profile_cold_l2", record)
    inputs = unified_inputs(
        torch.randn(150, k, device="cuda", dtype=torch.bfloat16), weight, weight_scale
    )
    with autotune(skip_dynamic_tuning_buckets=True):
        _, tactic = tuner.choose_one("test::mxfp8_unified", [runner], runner.tuning_config, inputs)
    assert cold and tactic in runner.get_valid_tactics(inputs, None)
    mxfp8_gemm_module.agree_mxfp8_tactics("test::mxfp8_unified")
    assert not AutoTuner.L2_FLUSH_BUFFERS

    # An attention-DP context's decoder pass: Q-B and O-B, captured once an eager call compiled it.
    for n, k in ((32768, 1280), (5120, 8192)):
        weight, weight_scale = quantize(n, k, 0.02)
        for rows in (384, 1152):
            act, act_scale = quantize(rows, k)
            expected = native.run_gemm(act, act_scale, weight, weight_scale, alpha, -1)
            operands = (act, act_scale.view(-1), weight, weight_scale.view(-1), alpha)
            eager = dense_mxfp8_gemm(*operands)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = dense_mxfp8_gemm(*operands)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(eager, expected) and torch.equal(captured, expected), (n, rows)

    # Small-M decode steps: fused Q-A + KV, and Q-B with and without the folded q_norm.
    norm = (torch.rand(1280, device="cuda") + 0.5).bfloat16(), 1e-6
    for n, k, kwargs in (
        (1792, 5120, {"split_n": 1280}),
        (4096, 1280, {}),
        (4096, 1280, {"rms_norm": norm}),
    ):
        weight, weight_scale = quantize(n, k, 0.02)
        for rows in (6, 16):
            x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
            one, two = (
                mxfp8_lowm_linear(
                    x, weight, weight_scale.view(-1), scale_swizzled=True, n_tiles=tiles, **kwargs
                )
                for tiles in (1, 2)
            )
            for got, want in zip(*((y,) if torch.is_tensor(y) else y for y in (two, one))):
                assert torch.equal(got, want), (n, rows, kwargs.keys())


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="Needs SM100, SM103 or SM107",
)
@pytest.mark.parametrize(
    "backend,swapab_tile",
    [
        ("flashinfer_cutlass", None),
        ("flashinfer_cute_dsl", None),
        ("cutedsl_swap_ab", 0),
    ],
)
@torch.inference_mode()
def test_mxfp8_loaded_tactic_primes_before_graph_capture(
    monkeypatch, tmp_path, backend, swapab_tile
):
    """Loaded winners compile before capture and replay without either tuner profiling."""
    from flashinfer.autotuner import AutoTuner as FlashInferAutoTuner
    from flashinfer.gemm import gemm_base

    from tensorrt_llm._torch.modules import mxfp8_swapab

    inputs = _mxfp8_swapab_inputs(32, 256, 512)
    runner = MXFP8GemmUnifiedRunner(torch.bfloat16, (backend,))
    tactic = (
        (backend, swapab_tile)
        if swapab_tile is not None
        else runner.get_valid_tactics(inputs, None)[0]
    )
    reference = runner(inputs, tactic=tactic)
    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    key = tuner.profiling_cache.get_cache_key(
        custom_ops_module._MXFP8_GEMM_AUTOTUNED_OP,
        runner,
        tuple(x.shape for x in inputs),
        runner.tuning_config,
    )
    tuner.profiling_cache[key] = (0, tactic, 0.1)
    path = tmp_path / "mxfp8-tactics.json"
    tuner.profiling_cache.save_cache(path, rank=0)
    reloaded = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", reloaded)
    reloaded.profiling_cache.load_cache(path, rank=0)
    monkeypatch.setattr(
        reloaded,
        "_profile_single_kernel",
        (Mock(side_effect=AssertionError("Retuning"))),
    )
    monkeypatch.setattr(
        FlashInferAutoTuner.get(), "choose_one", Mock(side_effect=AssertionError("Nested tuning"))
    )
    monkeypatch.setattr(gemm_base, "_CUTE_DSL_MM_MXFP8_KERNEL_CACHE", {})
    monkeypatch.setattr(mxfp8_swapab, "_COMPILED", {})
    mxfp8_gemm_module._flashinfer_runner.cache_clear()
    with flashinfer_mxfp8_autotune():
        actual = custom_ops_module.mxfp8_gemm_autotuned(
            *inputs, output_dtype=torch.bfloat16, allowed_backends=(backend,)
        )
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = custom_ops_module.mxfp8_gemm_autotuned(
            *inputs, output_dtype=torch.bfloat16, allowed_backends=(backend,)
        )
    new_inputs = _mxfp8_swapab_inputs(32, 256, 512)
    for destination, source in zip(inputs, new_inputs):
        destination.copy_(source)
    graph.replay()
    torch.testing.assert_close(captured, runner(inputs, tactic=tactic), atol=0, rtol=0)
    reloaded._profile_single_kernel.assert_not_called()


@pytest.mark.cpu_only
def test_flashinfer_mxfp8_builds_are_queued_in_the_build_state_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tensorrt_llm._torch.flashinfer_utils as flashinfer_utils
    from tensorrt_llm._torch.autotuner import build_kernels

    def gen_trtllm_utils_module():
        raise AssertionError("only a worker process describes the module")

    monkeypatch.setitem(
        sys.modules,
        "flashinfer.jit.tllm_utils",
        SimpleNamespace(gen_trtllm_utils_module=gen_trtllm_utils_module),
    )
    queued = []
    monkeypatch.setattr(
        flashinfer_utils,
        "queue_flashinfer_module_build",
        lambda name, gen_spec: queued.append((name, gen_spec)),
    )
    # A tuner's profiling cache records the device, which a CPU-only run has none of.
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args, **kwargs: "cpu")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args, **kwargs: (0, 0))
    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    chosen = []
    monkeypatch.setattr(
        tuner,
        "choose_one",
        lambda op, runners, config, inputs, **kwargs: chosen.append((runners, config))
        or (runners[0], -1),
    )
    act = torch.zeros(4, 128, dtype=torch.float8_e4m3fn)
    act_sf = torch.zeros(16, dtype=torch.uint8)
    weight = torch.zeros(64, 128, dtype=torch.float8_e4m3fn)
    weight_sf = torch.zeros(256, dtype=torch.uint8)
    prebuild = custom_ops_module.prebuild_flashinfer_mxfp8_gemm

    prebuild(act, act_sf, weight, weight_sf, torch.bfloat16)
    assert queued == [] and chosen == []
    with build_kernels():
        prebuild(act, act_sf, weight, weight_sf, torch.bfloat16)
    # The warmup tunes the GEMM through FlashInfer, whose tuning loads the delay kernel of
    # FlashInfer's trtllm_utils module.
    assert queued == [("trtllm_utils", gen_trtllm_utils_module)]
    # The build state queues the GEMM's own builds, which its runner declares.
    [([runner], config)] = chosen
    assert type(runner) is custom_ops_module.FlashInferMXFP8GemmRunner
    assert config.use_build_pool_in_rehearsal


@pytest.mark.cpu_only
def test_flashinfer_mxfp8_runner_builds_one_cutlass_module_for_every_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = []
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.gemm.gemm_base",
        SimpleNamespace(get_cutlass_mxfp8_gemm_module=loaded.append),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 3))
    runner = custom_ops_module.FlashInferMXFP8GemmRunner(torch.bfloat16)
    # Its builds read no input: a worker process gets meta tensors.
    assert runner.builds_from_shapes
    inputs = [torch.empty(4, 128, device="meta")]
    runner.build(inputs, tactic=runner.CUTE_DSL)
    assert loaded == []
    runner.build(inputs, tactic=runner.CUTLASS)
    assert loaded == [10]
    # One module per tactic serves every shape, so the builds of every profile are one.
    for tactic in (runner.CUTLASS, runner.CUTE_DSL):
        assert runner.build_key(inputs, Mock(), tactic) == runner.build_key(inputs, Mock(), tactic)
    assert runner.build_key(inputs, Mock(), runner.CUTLASS) != runner.build_key(
        inputs, Mock(), runner.CUTE_DSL
    )


@pytest.mark.cpu_only
def test_flashinfer_mxfp8_kernels_are_named_by_cluster_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FlashInfer keys a CuTe DSL MXFP8 kernel by device index and compiles it for the max active
    clusters of its launch cluster, which the GPU and the SMs sm_reserve() keeps out decide. Its
    shared name holds that count instead of the device index: processes with another count do
    not share it, a key of another layout stays in the process, and a kernel compiled or exported
    for another count is neither exported nor loaded."""
    clusters = {1: 148, 2: 74}
    # The counts FlashInfer's cached get_max_active_clusters gives, without a GPU.
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.cute_dsl.utils",
        SimpleNamespace(get_max_active_clusters=lambda size: clusters[size]),
    )
    exported = []
    monkeypatch.setattr(
        jit_share, "_export_kernel", lambda kernel, *paths, extra=None: exported.append(extra)
    )
    monkeypatch.setattr(jit_share, "_exported_extra", lambda meta: 148)
    monkeypatch.setattr(jit_share, "_load_kernel", lambda obj, name, meta: "kernel")
    cache = mxfp8_gemm_module._FlashInferKernelCache("owner")
    key = (32, (128, 64), (1, 1), True, False, True, torch.bfloat16, 1)
    name = cache._shared_text((0, key))
    assert name is not None
    assert cache._shared_text((1, key)) == name
    assert cache._shared_text((0, (*key[:2], (2, 1), *key[3:]))) not in (None, name)
    assert cache._shared_text(key) is None
    assert cache._shared_text((0, key[:-1])) is None
    cache._export((0, key), ("kernel", 148), "obj", "name", "meta")
    assert exported == [148]
    assert cache._load((0, key), "obj", "name", "meta") == ("kernel", 148)

    clusters[1] = 140  # 8 SMs reserved
    assert cache._shared_text((0, key)) not in (None, name)
    with pytest.raises(ValueError):
        cache._export((0, key), ("kernel", 148), "obj", "name", "meta")
    with pytest.raises(ValueError):
        cache._load((0, key), "obj", "name", "meta")
    assert exported == [148]


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="Needs SM100/SM103 and FlashInfer's CuTeDSL MXFP8 kernels",
)
@torch.inference_mode()
def test_mxfp8_flashinfer_cute_dsl_kernels_are_shared(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With shared JIT builds, tuning the MXFP8 GEMM shares FlashInfer's CuTe DSL kernel cache: the
    kernel one process compiled is exported to the share directory with its cluster count, and
    another process (a new tuner and FlashInfer cache here) loads both instead of compiling it.
    The loaded kernel gives the same bits."""
    from flashinfer.gemm import gemm_base

    monkeypatch.setenv(jit_share.SHARE_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(jit_share._LOG_ENV, "1")
    monkeypatch.setattr(jit_share, "enabled", lambda: True)
    all_tactics = MXFP8GemmUnifiedRunner.get_valid_tactics
    # One tactic: one kernel to compile, then to load.
    monkeypatch.setattr(
        MXFP8GemmUnifiedRunner,
        "get_valid_tactics",
        lambda self, *args, **kwargs: all_tactics(self, *args, **kwargs)[:1],
    )
    inputs = _mxfp8_swapab_inputs(32, 256, 512)

    def tune_in_a_new_process() -> tuple[torch.Tensor, dict]:
        monkeypatch.setattr(AutoTuner, "_instance", AutoTuner())
        # FlashInfer's own cache, which tuning replaces by a shared one; the monkeypatch puts the
        # original back after the test.
        monkeypatch.setattr(gemm_base, "_CUTE_DSL_MM_MXFP8_KERNEL_CACHE", {})
        out = custom_ops_module.mxfp8_gemm_autotuned(
            *inputs, torch.bfloat16, ("flashinfer_cute_dsl",), tune=True
        )
        cache = gemm_base._CUTE_DSL_MM_MXFP8_KERNEL_CACHE
        assert isinstance(cache, jit_share.SharedKernelCache)
        return out, {key: value[1] for key, value in cache.items()}

    compiled, compiled_clusters = tune_in_a_new_process()
    loaded, loaded_clusters = tune_in_a_new_process()
    torch.cuda.synchronize()
    actions = [
        line.split()[2]
        for log in (tmp_path / "log").glob("*.txt")
        for line in log.read_text().splitlines()
    ]
    assert actions == ["cute-built", "cute-loaded"], actions
    ((key, clusters),) = compiled_clusters.items()
    assert loaded_clusters == compiled_clusters
    assert clusters == mxfp8_gemm_module._max_active_clusters(key[1])
    assert torch.equal(loaded, compiled)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="SM107 prefill GEMM requires SM107",
)
@pytest.mark.parametrize(
    "rows,reject_tile", [(1023, False), (1024, False), (1985, False), (1024, True)]
)
@torch.inference_mode()
def test_sm107_mxfp8_prefill_linear_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
    reject_tile: bool,
) -> None:
    """The opted-in Linear runs the prefill kernel or native fallback on quantized operands."""
    from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops
    from tensorrt_llm._torch.utils import unswizzle_sf

    monkeypatch.setenv("TRTLLM_MXFP8_GEMM_BACKEND", "trtllm")
    monkeypatch.delenv("TRTLLM_CUTEDSL_DENSE_GEMM_SCHEDULER", raising=False)
    torch.manual_seed(6312)
    weight, scale = quant_bf16_to_mxfp8(torch.randn(512, 512, dtype=torch.bfloat16) * 0.02, 32)
    linear = Linear(
        512,
        512,
        bias=False,
        dtype=torch.bfloat16,
        quant_config=QuantConfig(quant_algo=QuantAlgo.MXFP8, group_size=32),
    ).cuda()
    linear.load_weights([{"weight": weight, "weight_scale_inv": scale}])
    assert linear.quant_method.use_cutlass
    linear.use_sm107_mxfp8_prefill_gemm = True
    inputs = torch.randn(rows, 512, dtype=torch.bfloat16, device="cuda")
    original = cute_dsl_custom_ops.cute_dsl_mxfp8_prefill_gemm_rubin
    cute_results = []

    def observe(*args: torch.Tensor) -> torch.Tensor | None:
        output = original(*args)
        cute_results.append(output)
        return output

    monkeypatch.setattr(cute_dsl_custom_ops, "cute_dsl_mxfp8_prefill_gemm_rubin", observe)
    # Enumeration is never needed, even on the first shape or a rejected tile.
    monkeypatch.setattr(
        cute_dsl_custom_ops.CuteDSLMXFP8RubinLinear,
        "get_valid_tactics",
        Mock(side_effect=AssertionError("Full tactic enumeration")),
    )
    if reject_tile:
        monkeypatch.setattr(
            cute_dsl_custom_ops.CuteDSLMXFP8RubinLinear.kernel_class,
            "can_implement",
            staticmethod(lambda *args: False),
        )
    actual = linear(inputs)
    assert len(cute_results) == int(rows >= 1024)
    if cute_results:
        assert (cute_results[0] is None) == reject_tile
    if reject_tile:
        linear.use_sm107_mxfp8_prefill_gemm = False
        torch.testing.assert_close(actual, linear(inputs), atol=0, rtol=0)
    quantized, packed = mxfp8_quantize_activation(inputs)
    plain = unswizzle_sf(packed, ((rows + 127) // 128) * 128, 512, 32)[:rows, :16]
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        expected = (
            dequant_mxfp8_weight(quantized, plain).float()
            @ dequant_mxfp8_weight(weight.cuda(), scale.cuda()).float().T
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="SM107 native O-B GEMM requires SM107",
)
@pytest.mark.parametrize("rows", [1024, 1985, 2048])
@torch.inference_mode()
def test_sm107_mxfp8_o_b_loaded_tactic_graph(monkeypatch, tmp_path, rows):
    """A loaded native winner primes before capture and consumes changed values and scales."""
    from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops
    from tensorrt_llm._torch.custom_ops.mxfp8_gemm import Sm107MXFP8GemmRunner
    from tensorrt_llm._torch.utils import unswizzle_sf

    def dequantize(values, scales):
        m, k = values.shape
        plain = unswizzle_sf(scales, ((m + 127) // 128) * 128, k, 32)[:m, : k // 32]
        return dequant_mxfp8_weight(values, plain)

    inputs = _mxfp8_swapab_inputs(rows, 5120, 8192)
    act, act_scale, weight, weight_scale = inputs
    gemm_args = (act, act_scale, weight, weight_scale, torch.bfloat16, ("cutedsl_sm107",))
    native = Sm107MXFP8GemmRunner(torch.bfloat16)
    tactics = native.get_valid_tactics(inputs, None)
    assert len(tactics) == 1
    runner = MXFP8GemmUnifiedRunner(torch.bfloat16, ("cutedsl_sm107",))
    tuner = AutoTuner()
    key = tuner.profiling_cache.get_cache_key(
        custom_ops_module._MXFP8_GEMM_AUTOTUNED_OP,
        runner,
        tuple(x.shape for x in inputs),
        runner.tuning_config,
    )
    tuner.profiling_cache[key] = (0, ("cutedsl_sm107", tactics[0]), 0.1)
    path = tmp_path / "sm107-o-b.json"
    tuner.profiling_cache.save_cache(path, rank=0)
    reloaded = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", reloaded)
    reloaded.profiling_cache.load_cache(path, rank=0)
    monkeypatch.setattr(
        reloaded, "_profile_single_kernel", Mock(side_effect=AssertionError("Retuning"))
    )
    monkeypatch.setattr(cute_dsl_custom_ops.CuteDSLMXFP8RubinLinear, "kernel_cache", {})
    monkeypatch.setattr(Sm107MXFP8GemmRunner, "_ALPHA", {})
    selected = []
    original_forward = Sm107MXFP8GemmRunner.forward

    def observe_forward(self, operands: list[torch.Tensor], tactic=-1) -> torch.Tensor:
        selected.append(tactic)
        return original_forward(self, operands, tactic=tactic)

    monkeypatch.setattr(Sm107MXFP8GemmRunner, "forward", observe_forward)
    with flashinfer_mxfp8_autotune():
        custom_ops_module.mxfp8_gemm_autotuned(*gemm_args)
    assert any(key[1] == "MXFP8GemmUnifiedRunner" for key in reloaded._primed_cached_tactics)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = custom_ops_module.mxfp8_gemm_autotuned(*gemm_args)
    changed = _mxfp8_swapab_inputs(rows, 5120, 8192)
    assert not torch.equal(inputs[0].view(torch.uint8), changed[0].view(torch.uint8))
    for destination, source in zip(inputs, changed):
        destination.copy_(source)
    graph.replay()
    eager = custom_ops_module.mxfp8_gemm_autotuned(*gemm_args)
    assert torch.equal(captured.view(torch.uint8), eager.view(torch.uint8))
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        expected = dequantize(*inputs[:2]) @ dequantize(*inputs[2:]).T
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    torch.testing.assert_close(captured.float(), expected, atol=2e-2, rtol=2e-2)
    assert selected and all(tactic == tactics[0] for tactic in selected)
    reloaded._profile_single_kernel.assert_not_called()


@pytest.mark.skipif(
    not _mxfp8_cutlass_op_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="Needs SM100/SM103 and native MXFP8 GEMM",
)
@pytest.mark.parametrize("rows,n,k", [(24, 1792, 5120), (48, 5120, 8192), (1024, 5120, 8192)])
@torch.inference_mode()
def test_mxfp8_dense_cutedsl_and_tma_pad_bitwise(rows, n, k):
    """All cutedsl_dense tactics (a_evict_first, b_evict_first, PDL, High-M persistent tiles) and
    SM103 zero-copy TMA row padding (24->32, 48->64) match native CUTLASS MXFP8 bit for bit."""
    from tensorrt_llm._torch.modules.mxfp8_swapab import (
        MXFP8DenseCuTeDSLRunner,
        MXFP8SwapABGemmRunner,
        alloc_tma_padded,
        can_tma_pad_input,
        tma_padded_row_target,
    )

    torch.manual_seed(rows + n)
    inputs = _mxfp8_swapab_inputs(rows, n, k)
    act, act_scale, weight, weight_scale = inputs
    alpha = torch.ones(1, dtype=torch.float32, device="cuda")
    native = MXFP8GemmRunner(torch.bfloat16).mxfp8_gemm_runner
    expected = native.run_gemm(act, act_scale, weight, weight_scale, alpha, -1)

    # Test with explicit TMA-padded backing storage whose trailing padding rows are filled with
    # NaN bytes to verify padding rows never leak into output rows 0..rows-1.
    target = tma_padded_row_target(rows)
    padded_act, backed_rows = alloc_tma_padded(
        rows, k, dtype=torch.float8_e4m3fn, device=act.device
    )
    padded_act.copy_(act)
    expected_backed = (
        {24: 32, 48: 64}.get(rows, rows) if torch.cuda.get_device_capability() == (10, 3) else rows
    )
    assert backed_rows == expected_backed
    if backed_rows > rows:
        full_view = torch.empty((0,), dtype=torch.uint8, device=act.device).set_(
            padded_act.untyped_storage(), 0, (backed_rows, k)
        )
        full_view[rows:].fill_(0x7F)
        assert can_tma_pad_input(padded_act, target)
    assert not can_tma_pad_input(act.clone(), target)

    padded_inputs = [padded_act, act_scale, weight, weight_scale]
    dense_runner = MXFP8DenseCuTeDSLRunner(torch.bfloat16)
    tactics = dense_runner.get_valid_tactics(padded_inputs, None)
    assert tactics
    for tactic in tactics:
        out_padded = dense_runner(padded_inputs, tactic=tactic)
        assert torch.equal(out_padded, expected), (rows, n, k, tactic)
        out_unpadded = dense_runner(inputs, tactic=tactic)
        assert torch.equal(out_unpadded, expected), (rows, n, k, tactic)

    # Explicit tactics must still reject invalid operand dtypes before pointer casting.
    bad_inputs = [act.to(torch.bfloat16), act_scale, weight, weight_scale]
    with pytest.raises(ValueError):
        dense_runner(bad_inputs, tactic=tactics[0])

    # Swap-AB with a_evict_first and SM103 TMA pad matches bit for bit under CUDA graph replay.
    swapab_runner = MXFP8SwapABGemmRunner(torch.bfloat16)
    with pytest.raises(ValueError):
        swapab_runner(bad_inputs, tactic=4)
    warm = swapab_runner(padded_inputs, tactic=4)
    assert torch.equal(warm, expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = swapab_runner(padded_inputs, tactic=4)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, expected)

    # Direct dense_mxfp8_gemm with SM103 M=48 padded input vs exact-size caller out tensor.
    if rows == 48 and n % 256 == 0:
        from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import dense_mxfp8_gemm

        dense_padded = dense_mxfp8_gemm(padded_act, act_scale, weight, weight_scale, alpha)
        assert torch.equal(dense_padded, expected)
        exact_out = torch.empty((rows, n), dtype=torch.bfloat16, device=act.device)
        dense_out = dense_mxfp8_gemm(
            padded_act, act_scale, weight, weight_scale, alpha, out=exact_out
        )
        assert dense_out is exact_out
        assert torch.equal(dense_out, expected)


@pytest.mark.skipif(
    not _mxfp8_cutlass_op_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="Needs SM100/SM103 and native MXFP8 GEMM",
)
@torch.inference_mode()
def test_mxfp8_splitk_cutedsl_accuracy_and_determinism_guard(monkeypatch, tmp_path):
    """Low-M Split-K CuTe DSL tactics match native MXFP8 accurately, replay in CUDA graphs,
    and fail closed / fall back deterministically (including loaded-cache CUDA graph replay)
    when FORCE_DETERMINISTIC=1."""
    import torch.nn.functional as F

    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import projection_backends
    from tensorrt_llm._torch.modules.mxfp8_swapab import MXFP8SplitKCuTeDSLRunner, alloc_tma_padded

    torch.manual_seed(24)
    rows, n, k = 24, 1792, 5120
    act, act_scale, weight, weight_scale = _mxfp8_swapab_inputs(rows, n, k)
    padded_act, _ = alloc_tma_padded(rows, k, dtype=torch.float8_e4m3fn, device=act.device)
    padded_act.copy_(act)
    inputs = [padded_act, act_scale, weight, weight_scale]
    alpha = torch.ones(1, dtype=torch.float32, device="cuda")
    expected = MXFP8GemmRunner(torch.bfloat16).mxfp8_gemm_runner.run_gemm(
        act, act_scale, weight, weight_scale, alpha, -1
    )

    # projection_backends is a pure filter and never injects omitted backends.
    monkeypatch.setenv("FORCE_DETERMINISTIC", "0")
    assert projection_backends(rows, ("cutedsl_dense",)) == ("cutedsl_dense",)

    runner = MXFP8SplitKCuTeDSLRunner(torch.bfloat16)
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    assert runner.get_valid_tactics(inputs, None) == []
    monkeypatch.setenv("FORCE_DETERMINISTIC", "0")
    tactics = runner.get_valid_tactics(inputs, None)
    assert tactics
    for tactic in tactics:
        actual = runner(inputs, tactic=tactic)
        cos = F.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0)
        assert cos.item() > 0.9999, (tactic, cos.item())
        rel_l2 = (actual.float() - expected.float()).norm() / expected.float().norm()
        assert rel_l2.item() < 2e-2, (tactic, rel_l2.item())
        torch.testing.assert_close(actual.float(), expected.float(), rtol=5e-2, atol=5e-2)

    # CUDA graph capture and replay on a warmed tactic.
    tactic = tactics[0]
    runner(inputs, tactic=tactic)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = runner(inputs, tactic=tactic)
    graph.replay()
    torch.cuda.synchronize()
    cos = F.cosine_similarity(captured.float().flatten(), expected.float().flatten(), dim=0)
    assert cos.item() > 0.9999
    rel_l2 = (captured.float() - expected.float()).norm() / expected.float().norm()
    assert rel_l2.item() < 2e-2
    torch.testing.assert_close(captured.float(), expected.float(), rtol=5e-2, atol=5e-2)

    # Explicit Split-K tactics must be rejected under FORCE_DETERMINISTIC=1, while a profiling
    # cache written with a Split-K winner falls back deterministically in both eager warmup and
    # captured CUDA graph replay on fresh inputs.
    allowed = ("cutedsl_dense", "cutedsl_splitk")
    unified = MXFP8GemmUnifiedRunner(torch.bfloat16, allowed)
    tuner = AutoTuner()
    key = tuner.profiling_cache.get_cache_key(
        custom_ops_module._MXFP8_GEMM_AUTOTUNED_OP,
        unified,
        tuple(t.shape for t in inputs),
        unified.tuning_config,
    )
    tuner.profiling_cache[key] = (0, ("cutedsl_splitk", tactic), 0.1)
    cache_path = tmp_path / "splitk-cache.json"
    tuner.profiling_cache.save_cache(cache_path, rank=0)

    reloaded = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", reloaded)
    reloaded.profiling_cache.load_cache(cache_path, rank=0)
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    with pytest.raises(ValueError, match="FORCE_DETERMINISTIC"):
        runner(inputs, tactic=tactic)
    det_out = unified(inputs, tactic=("cutedsl_splitk", tactic))
    assert torch.equal(det_out, expected)

    # Under FORCE_DETERMINISTIC=1, tactic_space_key() separates the deterministic cache key from
    # the loaded non-deterministic Split-K entry so warmup tunes the best deterministic winner in
    # a single lockstep choose_one and caches it for CUDA graph capture and fresh-input replay.
    with flashinfer_mxfp8_autotune():
        warm_det = custom_ops_module.mxfp8_gemm_autotuned(
            *inputs, output_dtype=torch.bfloat16, allowed_backends=allowed
        )
    assert torch.equal(warm_det, expected)
    hit, _, new_winner, _ = reloaded.profiling_cache.search_cache(
        custom_ops_module._MXFP8_GEMM_AUTOTUNED_OP,
        [unified],
        tuple(t.shape for t in inputs),
        unified.tuning_config,
        apply_map_to_tuning_buckets=False,
    )
    assert hit and new_winner[0] == "cutedsl_dense"
    det_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(det_graph):
        cap_det = custom_ops_module.mxfp8_gemm_autotuned(
            *inputs, output_dtype=torch.bfloat16, allowed_backends=allowed
        )
    fresh = _mxfp8_swapab_inputs(rows, n, k)
    inputs[0].copy_(fresh[0])
    inputs[1].copy_(fresh[1])
    inputs[2].copy_(fresh[2])
    inputs[3].copy_(fresh[3])
    det_graph.replay()
    torch.cuda.synchronize()
    expected_fresh = MXFP8GemmRunner(torch.bfloat16).mxfp8_gemm_runner.run_gemm(
        fresh[0], fresh[1], fresh[2], fresh[3], alpha, -1
    )
    assert torch.equal(cap_det, expected_fresh)

    # Reverse direction: a cache saved under FORCE_DETERMINISTIC=1 must not block a subsequent
    # non-deterministic warmup run from profiling ("cutedsl_splitk", k) candidates.
    det_cache_path = tmp_path / "det-only-cache.json"
    det_tuner = AutoTuner()
    det_key = det_tuner.profiling_cache.get_cache_key(
        custom_ops_module._MXFP8_GEMM_AUTOTUNED_OP,
        unified,
        tuple(t.shape for t in inputs),
        unified.tuning_config,
    )
    assert det_key != key
    det_tuner.profiling_cache[det_key] = (0, ("cutedsl_dense", 0), 0.1)
    det_tuner.profiling_cache.save_cache(det_cache_path, rank=0)
    reloaded_nondet = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", reloaded_nondet)
    reloaded_nondet.profiling_cache.load_cache(det_cache_path, rank=0)
    monkeypatch.setenv("FORCE_DETERMINISTIC", "0")
    profiled_backends: set[str] = set()
    orig_unified_fwd = MXFP8GemmUnifiedRunner.forward

    def spy_unified_fwd(self, inps, tactic=-1):
        if isinstance(tactic, tuple) and len(tactic) == 2:
            profiled_backends.add(tactic[0])
        return orig_unified_fwd(self, inps, tactic=tactic)

    with monkeypatch.context() as mp:
        mp.setattr(MXFP8GemmUnifiedRunner, "forward", spy_unified_fwd)
        with flashinfer_mxfp8_autotune():
            custom_ops_module.mxfp8_gemm_autotuned(
                *inputs, output_dtype=torch.bfloat16, allowed_backends=allowed
            )
    assert "cutedsl_splitk" in profiled_backends

    # Cover 2-CTA Split-K configurations (indices 3 and 4, 128 < M <= 256) eagerly & in graphs.
    m2, n2, k2 = 192, 512, 4096
    inputs2 = _mxfp8_swapab_inputs(m2, n2, k2)
    expected2 = MXFP8GemmRunner(torch.bfloat16).mxfp8_gemm_runner.run_gemm(
        inputs2[0], inputs2[1], inputs2[2], inputs2[3], alpha, -1
    )
    tactics2 = runner.get_valid_tactics(inputs2, None)
    assert 3 in tactics2 and 4 in tactics2, tactics2
    for tid2 in (3, 4):
        eager2 = runner(inputs2, tactic=tid2)
        assert (
            F.cosine_similarity(eager2.float().flatten(), expected2.float().flatten(), dim=0).item()
            > 0.9999
        )
        assert (
            (eager2.float() - expected2.float()).norm() / expected2.float().norm()
        ).item() < 2e-2
        torch.testing.assert_close(eager2.float(), expected2.float(), rtol=5e-2, atol=5e-2)
        g2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g2):
            cap2 = runner(inputs2, tactic=tid2)
        g2.replay()
        torch.cuda.synchronize()
        assert (
            F.cosine_similarity(cap2.float().flatten(), expected2.float().flatten(), dim=0).item()
            > 0.9999
        )
        assert ((cap2.float() - expected2.float()).norm() / expected2.float().norm()).item() < 2e-2
        torch.testing.assert_close(cap2.float(), expected2.float(), rtol=5e-2, atol=5e-2)


@pytest.mark.skipif(
    not _mxfp8_cutlass_op_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="Needs SM100/SM103 and native MXFP8 GEMM",
)
@torch.inference_mode()
def test_mxfp8_cutedsl_and_grouped_output_cache_occupancy_queries(monkeypatch):
    """Occupancy queries (HardwareInfo.get_max_active_clusters) must be cached per
    (device_id, cluster_size, sm_reserve()) so warm calls and CUDA graph capture perform zero
    probe queries, while changing sm_reserve refreshes the entry."""
    import cutlass.utils

    from tensorrt_llm._torch import cute_dsl_utils
    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import (
        grouped_output_mxfp8,
        mxfp8_weight_scale,
    )
    from tensorrt_llm._torch.modules import mxfp8_swapab

    queries: list[int] = []
    orig_query = cutlass.utils.HardwareInfo.get_max_active_clusters

    def counting_query(self, cluster_size, *args, **kwargs):
        queries.append(cluster_size)
        return orig_query(self, cluster_size, *args, **kwargs)

    monkeypatch.setattr(cutlass.utils.HardwareInfo, "get_max_active_clusters", counting_query)
    monkeypatch.setattr(mxfp8_swapab, "_ACTIVE_CLUSTERS_CACHE", {})

    # 1) MXFP8DenseCuTeDSLRunner warm call + CUDA graph capture must query occupancy once on cold
    # warmup and zero times on subsequent warm calls and graph capture.
    inputs = _mxfp8_swapab_inputs(24, 1792, 5120)
    dense_runner = mxfp8_swapab.MXFP8DenseCuTeDSLRunner(torch.bfloat16)
    dense_runner(inputs, tactic=0)
    assert len(queries) == 1
    queries.clear()
    dense_runner(inputs, tactic=0)
    assert queries == []
    g_dense = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_dense):
        dense_runner(inputs, tactic=0)
    assert queries == []

    # 2) grouped_output_mxfp8 reuses the same cached occupancy for warm calls and graph capture.
    groups, rank, depth, rows = 2, 256, 2048, 24
    gen = torch.Generator(device="cuda").manual_seed(303)
    w = (torch.randn(groups, rank, depth, device="cuda", generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    ws = mxfp8_weight_scale(
        torch.exp2(
            torch.randint(
                -9, -4, (groups, rank // 128, depth // 128), device="cuda", generator=gen
            ).float()
        )
    )
    assert ws is not None
    out = torch.randn(rows, groups * depth, device="cuda", dtype=torch.bfloat16, generator=gen)
    pos = torch.randint(0, 64, (rows,), device="cuda", dtype=torch.int32, generator=gen)
    cos_sin = (torch.rand(64, 2, 32, device="cuda", generator=gen) * 2 - 1).contiguous()
    alpha = torch.ones(1, device="cuda")
    grouped_output_mxfp8(out, pos, cos_sin, w, ws, alpha, quantize_output=True, tune=False)
    queries.clear()
    grouped_output_mxfp8(out, pos, cos_sin, w, ws, alpha, quantize_output=True, tune=False)
    assert queries == []
    g_oa = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_oa):
        cap_oa = grouped_output_mxfp8(
            out, pos, cos_sin, w, ws, alpha, quantize_output=True, tune=False
        )
    assert cap_oa is not None
    assert queries == []

    # 3) Changing sm_reserve keys a distinct occupancy entry instead of hiding the reservation.
    full_clusters = mxfp8_swapab.cached_max_active_clusters(out.device.index, 1)
    assert full_clusters is not None
    monkeypatch.setattr(cute_dsl_utils, "sm_reserve", lambda: 8)
    reserved_clusters = mxfp8_swapab.cached_max_active_clusters(out.device.index, 1)
    assert queries == [1]
    assert reserved_clusters is not None and reserved_clusters < full_clusters


@pytest.mark.cpu_only
def test_mxfp8_splitk_row_window_tactic_space_key_and_sm107_gates(monkeypatch):
    """Pin projection_backends Split-K row window (12..256), MXFP8GemmUnifiedRunner
    tactic_space_key determinism discrimination, untuned fallback order, and SM107 gates."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import projection as csa2_proj
    from tensorrt_llm._torch.custom_ops.mxfp8_gemm import (
        MXFP8_DEFAULT_BACKENDS,
        MXFP8GemmUnifiedRunner,
    )
    from tensorrt_llm._torch.modules import mxfp8_swapab

    with_splitk = (*MXFP8_DEFAULT_BACKENDS, "cutedsl_splitk")
    monkeypatch.setattr(csa2_proj, "mxfp8_splitk_allowed", lambda: True)
    assert "cutedsl_splitk" not in csa2_proj.projection_backends(11, with_splitk)
    assert "cutedsl_splitk" in csa2_proj.projection_backends(12, with_splitk)
    assert "cutedsl_splitk" in csa2_proj.projection_backends(256, with_splitk)
    assert "cutedsl_splitk" not in csa2_proj.projection_backends(257, with_splitk)

    monkeypatch.setattr(csa2_proj, "mxfp8_splitk_allowed", lambda: False)
    for rows in (11, 12, 256, 257):
        assert "cutedsl_splitk" not in csa2_proj.projection_backends(rows, with_splitk)

    unified_default = MXFP8GemmUnifiedRunner(torch.bfloat16, MXFP8_DEFAULT_BACKENDS)
    unified_splitk = MXFP8GemmUnifiedRunner(torch.bfloat16, with_splitk)
    monkeypatch.setenv("FORCE_DETERMINISTIC", "0")
    assert unified_default.tactic_space_key() is None
    assert unified_splitk.tactic_space_key() is None
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    assert unified_default.tactic_space_key() is None
    assert unified_splitk.tactic_space_key() == ("force_deterministic",)

    # Non-datacenter Blackwell (e.g. SM107) must return no tactics from dense / split-K runners.
    monkeypatch.setenv("FORCE_DETERMINISTIC", "0")
    monkeypatch.setattr(mxfp8_swapab, "is_blackwell_datacenter", lambda: False)
    dummy = [torch.empty((24, 256), dtype=torch.float8_e4m3fn)] * 4
    assert mxfp8_swapab.MXFP8DenseCuTeDSLRunner(torch.bfloat16).get_valid_tactics(dummy, None) == []
    assert (
        mxfp8_swapab.MXFP8SplitKCuTeDSLRunner(torch.bfloat16).get_valid_tactics(dummy, None) == []
    )

    # Untuned fallback (tactic=-1) preserves caller backend order, skipping only cutedsl_splitk
    # under FORCE_DETERMINISTIC=1.
    called: list[str] = []

    class _StubRunner:
        def __init__(self, name: str):
            self.name = name

        def get_valid_tactics(self, inputs, profile, **kwargs):
            return [0]

        def __call__(self, inputs, tactic=-1):
            called.append(self.name)
            return torch.empty(1)

    ordered = MXFP8GemmUnifiedRunner(torch.bfloat16, ("trtllm_cutlass", "cutedsl_swap_ab"))
    ordered.runners = {k: _StubRunner(k) for k in ordered.runners}
    ordered(dummy, tactic=-1)
    assert called == ["trtllm_cutlass"]

    called.clear()
    splitk_first = MXFP8GemmUnifiedRunner(torch.bfloat16, ("cutedsl_splitk", "cutedsl_dense"))
    splitk_first.runners = {k: _StubRunner(k) for k in splitk_first.runners}
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    splitk_first(dummy, tactic=-1)
    assert called == ["cutedsl_dense"]

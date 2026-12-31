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

"""SM103 Gate/Up epilogue values, packed scales, reload and block-FP8 dispatch diagnostics."""

from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._torch.autotuner import AutoTuner
from tensorrt_llm._torch.modules.fp8_block_fusion import (
    can_fuse_gdn_norm,
    can_fuse_output_gate,
    can_fuse_residual_norm,
    log_block_fp8_limits,
)
from tensorrt_llm._torch.modules.fp8_block_gate_up import (
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    Fp8BlockGateUp,
)
from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
from tensorrt_llm._torch.modules.linear import Fp8BlockScaleLowMGemmRange, Linear
from tensorrt_llm._torch.utils import Fp4QuantizedTensor, torch_compiling
from tensorrt_llm.logger import logger
from tensorrt_llm.quantization.mode import QuantAlgo


@pytest.mark.cpu_only
def test_sm103_gate_up_build_support() -> None:
    available = torch.ops.trtllm.fp8_block_gate_up_available
    assert available(148) == available(152) == available()
    assert not available(150)


@pytest.fixture
def sm103_gate_up(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRTLLM_QWEN3_EAGER_FUSION_DISABLED", raising=False)
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (device.major, device.minor) != (10, 3) or device.multi_processor_count not in (148, 152):
        pytest.skip("Requires an SM103 GPU with 148 or 152 SMs")
    if not torch.ops.trtllm.fp8_block_gate_up_available():
        pytest.skip("Requires the SM103 specialization")
    assert torch.ops.trtllm.fp8_block_gate_up_available(device.multi_processor_count)
    torch.manual_seed(42)


@pytest.fixture
def projection(
    sm103_gate_up: None, make_fp8_block_linear: Callable[[int, int, str], Linear]
) -> Linear:
    weight_rows = 2 * INTERMEDIATE_SIZE
    module = make_fp8_block_linear(weight_rows, HIDDEN_SIZE, "cuda")
    module._weights_transformed = True
    module.weight.copy_(torch.randn_like(module.weight, dtype=torch.bfloat16).mul_(0.02))
    scale_cols = module.weight_scale.shape[1]
    exponents = torch.randint(
        124, 129, (weight_rows // 128, scale_cols, 4), device="cuda", dtype=torch.int64
    )
    packed = (exponents << (torch.arange(4, device="cuda") * 8)).sum(-1).to(torch.int32)
    module.weight_scale.copy_(packed.repeat_interleave(128, 0))
    return module


def _dequant(quant: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    exponent = scales.contiguous().view(torch.uint8).to(torch.int32)
    scale = torch.exp2(exponent.float() - 127).repeat_interleave(128, -1)
    return quant.float() * scale


class _RecordedDownProjection(nn.Module):
    has_fp8_block_scales = True
    use_cute_dsl_blockscaling_mm = disable_deep_gemm = False

    def forward(
        self, value: tuple[torch.Tensor, torch.Tensor], *, all_reduce_params: object, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.received = (all_reduce_params, layer_idx)
        return value


@pytest.mark.parametrize("rows", [1024, 1025, 4096])
@torch.inference_mode()
def test_native_epilogue_against_gemm_swiglu_block_quant(projection: Linear, rows: int) -> None:
    component = Fp8BlockGateUp()
    x = torch.randn((rows, HIDDEN_SIZE), device="cuda", dtype=torch.bfloat16)
    ld = (rows + 3) // 4 * 4
    amplitude = torch.exp2(torch.arange(HIDDEN_SIZE // 128, device="cuda").remainder(3).float() - 1)
    x *= amplitude.repeat_interleave(128).to(torch.bfloat16)
    qa, sfa = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(x, False)
    h1 = torch.ops.trtllm.fp8_prequantized_swap_ab_gemm(
        qa, sfa, projection.weight, projection.weight_scale, disable_ue8m0_cast=True
    )
    expected, expected_sf = torch.ops.trtllm.silu_and_mul_fp8_quantize_1x128_packed_ue8m0(
        h1, None, False
    )
    actual, actual_sf = component(projection, x)
    assert actual.shape == (rows, INTERMEDIATE_SIZE) and actual.dtype == torch.float8_e4m3fn
    assert actual_sf.shape == (rows, INTERMEDIATE_SIZE // 512) and actual_sf.stride() == (1, ld)
    actual_dequant, expected_dequant = _dequant(actual, actual_sf), _dequant(expected, expected_sf)
    # The two GEMM schedules may round BF16 ties differently before the same
    # BF16 SwiGLU and block quantization. Check both local and aggregate error.
    torch.testing.assert_close(actual_dequant, expected_dequant, rtol=0.15, atol=3e-3)
    relative_rmse = (
        (actual_dequant - expected_dequant).square().mean() / expected_dequant.square().mean()
    ).sqrt()
    assert relative_rmse.item() < 0.01
    mlp = object.__new__(GatedMLP)
    nn.Module.__init__(mlp)
    mlp.split_gate_up = False
    mlp.swiglu_limit = mlp.swiglu_alpha = mlp.swiglu_beta = None
    mlp.activation = F.silu
    mlp.gate_up_proj = projection
    mlp.down_proj = _RecordedDownProjection()
    mlp.layer_idx = 0
    mlp.fp8_block_gate_up = component
    marker = object()
    padded_sfa = torch.zeros((HIDDEN_SIZE // 512, ld), device="cuda", dtype=torch.int32).T
    padded_sfa[:rows].copy_(sfa)
    direct, direct_sf = GatedMLP.forward(
        mlp, (qa, padded_sfa[:rows]), final_all_reduce_params=marker
    )
    assert mlp.down_proj.received == (marker, 0)
    assert torch.equal(direct.view(torch.uint8), actual.view(torch.uint8))
    assert torch.equal(direct_sf, actual_sf)

    offset_scale = torch.empty(padded_sfa.numel() + 1, device=sfa.device, dtype=sfa.dtype)
    offset_scale = offset_scale[1:].view(-1, ld).T[:rows]
    offset_scale.copy_(sfa)
    assert offset_scale.stride() == (1, ld) and offset_scale.data_ptr() % 16 == 4
    assert component(projection, (qa, offset_scale)) is None

    # A slice with unit stride can be contiguous without satisfying TMA alignment.
    storage = torch.empty(qa.numel() + 1, device=qa.device, dtype=qa.dtype)
    offset_qa = storage[1:].view_as(qa)
    offset_qa.copy_(qa)
    assert offset_qa.is_contiguous() and offset_qa.data_ptr() % 16 == 1
    offset_out, offset_sf = torch.ops.trtllm.fp8_block_gate_up_swiglu_gate_first(
        offset_qa, padded_sfa[:rows], projection.weight, projection.weight_scale
    )
    assert torch.equal(offset_out.view(torch.uint8), direct.view(torch.uint8))
    assert torch.equal(offset_sf, direct_sf)


@torch.inference_mode()
def test_gate_up_rejects_mismatched_dimensions(projection: Linear) -> None:
    """Python falls back and direct native calls reject the same unsupported dimensions."""
    component = Fp8BlockGateUp()
    native = torch.ops.trtllm.fp8_block_gate_up_swiglu_gate_first
    rows = 1024
    x = torch.zeros((rows, HIDDEN_SIZE), device="cuda", dtype=torch.float8_e4m3fn)
    scales = torch.zeros((HIDDEN_SIZE // 512, rows), device="cuda", dtype=torch.int32).T
    short = x[:, :-512].contiguous()
    assert component(projection, (short, scales)) is None
    with pytest.raises(RuntimeError, match="input must be contiguous CUDA"):
        native(short, scales, projection.weight, projection.weight_scale)

    assert component(projection, (x, scales[:, :-1])) is None
    with pytest.raises(RuntimeError, match="input scales must be packed"):
        native(x, scales[:, :-1], projection.weight, projection.weight_scale)

    weight_scale = projection.weight_scale
    projection.weight_scale = nn.Parameter(weight_scale[:, :-1], requires_grad=False)
    assert component(projection, (x, scales)) is None
    with pytest.raises(RuntimeError, match="weight scales must be packed"):
        native(x, scales, projection.weight, projection.weight_scale)
    projection.weight_scale = weight_scale

    projection.weight = nn.Parameter(projection.weight[:-256], requires_grad=False)
    assert component(projection, (x, scales)) is None
    with pytest.raises(RuntimeError, match="weight must be contiguous"):
        native(x, scales, projection.weight, projection.weight_scale)


@pytest.mark.cpu_only
@torch.inference_mode()
def test_gate_up_rejects_fp4_wrapper() -> None:
    """Leave NVFP4 activations for the standard Gate/Up projection."""
    x = Fp4QuantizedTensor(
        torch.empty((1, 8), dtype=torch.uint8),
        torch.empty((1, 1), dtype=torch.float8_e4m3fn),
        is_sf_swizzled=False,
    )
    assert Fp8BlockGateUp()(Mock(spec=Linear), x) is None


@pytest.mark.cpu_only
def test_packed_fp8_consumer_respects_backend_and_row_limits(
    monkeypatch: pytest.MonkeyPatch, make_fp8_block_linear: Callable[[int, int, str], Linear]
) -> None:
    from tensorrt_llm._torch.modules import linear

    monkeypatch.setattr(linear, "is_sm_100f", lambda: True)
    projection = make_fp8_block_linear(128, 512, "cpu")
    projection.fp8_low_m_gemm = Fp8BlockScaleLowMGemmRange(max_m=8, kernel_max_m=16)
    x = torch.empty((17, 512), dtype=torch.bfloat16)
    assert projection.accepts_packed_block_fp8(x)
    assert not projection.accepts_packed_block_fp8(x[:16])
    assert not projection.accepts_packed_block_fp8(x[:8])
    assert not projection.accepts_packed_block_fp8(x[:, :256])
    projection.disable_deep_gemm = True
    assert not projection.accepts_packed_block_fp8(x)
    projection.disable_deep_gemm = False
    projection.use_cute_dsl_blockscaling_mm = True
    assert not projection.accepts_packed_block_fp8(x)
    projection.use_cute_dsl_blockscaling_mm = False
    projection.quant_method = None
    assert not projection.accepts_packed_block_fp8(x)


@pytest.fixture
def gate_up_log(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    records = []

    def record(severity: str, message: str, *values: object) -> None:
        records.append((severity, message % values))

    monkeypatch.delenv("TRTLLM_QWEN3_EAGER_FUSION_DISABLED", raising=False)
    monkeypatch.setattr(logger, "_appeared_keys", set())
    monkeypatch.setattr(logger, "log", record)
    return records


@pytest.mark.cpu_only
def test_block_fp8_config_logs_once_per_path_and_reason(
    monkeypatch: pytest.MonkeyPatch, gate_up_log: list[tuple[str, str]]
) -> None:
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.models.modeling_utils import QuantConfig

    quant = QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES)
    tp2 = Mapping(world_size=2, tp_size=2)
    log_block_fp8_limits("attention output gate", QuantConfig(), tp2, 256)
    log_block_fp8_limits("attention output gate", quant, Mapping(), 16 * 256)
    monkeypatch.setenv("TRTLLM_QWEN3_EAGER_FUSION_DISABLED", "1")
    log_block_fp8_limits("attention output gate", quant, tp2, 256)
    assert not gate_up_log
    monkeypatch.delenv("TRTLLM_QWEN3_EAGER_FUSION_DISABLED")
    for _ in range(2):
        log_block_fp8_limits("attention output gate", quant, tp2, 256)
        log_block_fp8_limits("residual RMSNorm", quant, tp2, 5120)
        log_block_fp8_limits("GDN gated norm", quant, tp2, 8192, head_dim=128)
        log_block_fp8_limits("attention output gate", quant, Mapping(), 768)
        log_block_fp8_limits("residual RMSNorm", quant, Mapping(), 32768)
        log_block_fp8_limits("GDN gated norm", quant, Mapping(), 4096, head_dim=64)
    assert all(level == logger.INFO for level, _ in gate_up_log)
    gate, residual, gdn, width, limit, heads = [message for _, message in gate_up_log]
    assert "attention output gate" in gate and "TP=2" in gate
    assert "residual RMSNorm" in residual and "TP=2" in residual
    assert "GDN gated norm" in gdn and "TP=2" in gdn
    assert "divisible by 512. Got 768" in width
    assert "16384 channels. Got 32768" in limit
    assert "128 channels per head. Got 64" in heads


@pytest.mark.cpu_only
@torch.inference_mode()
def test_block_fp8_batch_logs_only_at_debug(
    monkeypatch: pytest.MonkeyPatch,
    gate_up_log: list[tuple[str, str]],
    make_fp8_block_linear: Callable[[int, int, str], Linear],
) -> None:
    from torch._subclasses import FakeTensorMode

    projection = make_fp8_block_linear(512, 512, "meta")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with FakeTensorMode():
        inputs = [
            (
                torch.empty((rows, 512), device="cuda", dtype=torch.bfloat16),
                torch.empty((rows, 4, 128), device="cuda", dtype=torch.bfloat16),
            )
            for rows in (32, 1024)
        ]
        norm = Mock(fp8_scale=None, weight=torch.empty(128, device="cuda", dtype=torch.bfloat16))

    # Small batches and graph capture must return before inspecting the residual norm.
    mlp = Mock(split_gate_up=False, gate_up_proj=projection)
    residual_norm = Mock(spec_set=[])

    def check() -> None:
        for x, gate in inputs:
            assert not can_fuse_residual_norm(residual_norm, mlp, x, x)
            assert not can_fuse_output_gate(projection, x, gate)
            assert not can_fuse_gdn_norm(norm, projection, x.view(-1, 128), gate)

    monkeypatch.setattr(logger, "is_debug_enabled", lambda: False)
    check()
    monkeypatch.setattr(logger, "is_debug_enabled", lambda: True)
    with torch_compiling(True):
        check()
    assert not gate_up_log
    monkeypatch.setenv("TRTLLM_QWEN3_EAGER_FUSION_DISABLED", "1")
    check()
    assert not gate_up_log
    monkeypatch.delenv("TRTLLM_QWEN3_EAGER_FUSION_DISABLED")
    check()
    check()
    assert len(gate_up_log) == 6
    assert all(level == logger.VERBOSE for level, _ in gate_up_log)
    assert sum("CUDA graph capture" in message for _, message in gate_up_log) == 3
    assert sum("1024 rows. Got 32" in message for _, message in gate_up_log) == 2
    assert "GDN gated norm fusion requires at least 768 rows. Got 32" in gate_up_log[2][1]


@pytest.mark.cpu_only
@pytest.mark.parametrize("missing", ["specialization", "probe", "operator"])
@torch.inference_mode()
def test_missing_specialization_preserves_standard_mlp(
    monkeypatch: pytest.MonkeyPatch, missing: str, gate_up_log: list[tuple[str, str]]
) -> None:
    """The normal MLP handles every row without a layout copy or a fused launch."""
    from tensorrt_llm._torch.modules import gated_mlp

    launch = Mock(side_effect=AssertionError("unexpected Gate/Up launch"))
    quantize = Mock(side_effect=lambda h, *args: (h + 1, h))
    ops = SimpleNamespace(silu_and_mul_fp8_quantize_1x128_packed_ue8m0=quantize)
    if missing != "probe":
        ops.fp8_block_gate_up_available = lambda _: missing != "specialization"
    # A library with the old operator alone must never receive the standard layout.
    ops.fp8_block_gate_up_swiglu = launch
    if missing != "operator":
        ops.fp8_block_gate_up_swiglu_gate_first = launch
    monkeypatch.setattr(torch.ops, "trtllm", ops)
    monkeypatch.setattr(gated_mlp, "get_sm_version", lambda: 103)
    monkeypatch.setattr(gated_mlp, "is_sm_100f", lambda: True)
    mlp = object.__new__(GatedMLP)
    nn.Module.__init__(mlp)
    mlp.split_gate_up = False
    mlp.activation = F.silu
    mlp.swiglu_limit = mlp.swiglu_alpha = mlp.swiglu_beta = None
    mlp.layer_idx = 0
    mlp.fp8_block_gate_up = component = Fp8BlockGateUp()
    projection = nn.Module()
    projection.weight = SimpleNamespace(device=torch.device("cuda"))
    device = SimpleNamespace(major=10, minor=3, multi_processor_count=148)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: device)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    transform = Mock(side_effect=AssertionError("unexpected layout copy"))
    projection.transform_weights = transform
    projection.can_use_cute_dsl_nvfp4_swiglu_blackwell = Mock(return_value=False)
    projection.forward = Mock(side_effect=lambda x: x[:, :2])
    mlp.gate_up_proj = projection
    mlp.down_proj = nn.Module()
    mlp.down_proj.has_fp8_block_scales = True
    mlp.down_proj.use_cute_dsl_blockscaling_mm = mlp.down_proj.disable_deep_gemm = False
    mlp.down_proj.prefers_bf16_swiglu_input = Mock(return_value=False)
    mlp.down_proj.forward = Mock(side_effect=lambda value, **kwargs: value[0])

    mlp.post_load_weights()
    x = torch.ones((1025, 5120), dtype=torch.bfloat16)
    torch.testing.assert_close(mlp(x), x[:, :2] + 1)
    [(severity, message)] = gate_up_log
    assert severity == logger.INFO
    reason = "SM103 with 148 SMs" if missing == "specialization" else "library lacks"
    assert reason in message
    assert not list(component.buffers())
    transform.assert_not_called()
    projection.forward.assert_called_once_with(x)
    quantize.assert_called_once()
    mlp.down_proj.forward.assert_called_once()
    launch.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "model_type,hidden,tp,expected,reason",
    [
        ("qwen3_5_text", 5120, 1, True, None),
        ("qwen3_5_text", 5120, 2, False, "TP=2, CP=1, PP=1, attention DP=False"),
        ("qwen3_5_text", 4096, 1, False, "hidden_size=4096 and intermediate_size=17408"),
        ("qwen3_next", 5120, 1, False, None),
        ("qwen3_next", 4096, 1, False, None),
    ],
)
def test_gate_up_selection_is_limited_to_dense_qwen(
    monkeypatch: pytest.MonkeyPatch,
    gate_up_log: list[tuple[str, str]],
    model_type: str,
    hidden: int,
    tp: int,
    expected: bool,
    reason: str | None,
) -> None:
    from tensorrt_llm._torch.models import modeling_qwen3_next as qwen
    from tensorrt_llm.mapping import Mapping

    text = SimpleNamespace(
        model_type=model_type,
        hidden_size=hidden,
        intermediate_size=17408,
        torch_dtype=torch.bfloat16,
    )
    config = SimpleNamespace(
        pretrained_config=text,
        mapping=Mapping(world_size=tp, tp_size=tp),
        quant_config=SimpleNamespace(quant_algo=None),
    )
    # Exercise the model factory without allocating checkpoint weights.
    monkeypatch.setattr(qwen, "GatedMLP", lambda **kwargs: SimpleNamespace(fp8_block_gate_up=None))
    qwen._create_mlp(config, aux_stream=None, layer_idx=0)
    config.quant_config.quant_algo = QuantAlgo.FP8_BLOCK_SCALES
    monkeypatch.setenv("TRTLLM_QWEN3_EAGER_FUSION_DISABLED", "1")
    qwen._create_mlp(config, aux_stream=None, layer_idx=0)
    assert not gate_up_log
    monkeypatch.delenv("TRTLLM_QWEN3_EAGER_FUSION_DISABLED")
    for layer in range(2):
        mlp = qwen._create_mlp(config, aux_stream=None, layer_idx=layer).mlp
        assert isinstance(mlp.fp8_block_gate_up, Fp8BlockGateUp) is expected
    if reason is None:
        assert not gate_up_log
    else:
        [(severity, message)] = gate_up_log
        assert severity == logger.INFO and reason in message


@pytest.mark.cpu_only
@torch.inference_mode()
def test_gate_up_runtime_fallbacks_log_once_per_reason(
    monkeypatch: pytest.MonkeyPatch,
    gate_up_log: list[tuple[str, str]],
    make_fp8_block_linear: Callable[[int, int, str], Linear],
) -> None:
    component = Fp8BlockGateUp()
    projection = make_fp8_block_linear(32768, HIDDEN_SIZE, "meta")
    x = torch.empty((1024, 5120), device="meta", dtype=torch.bfloat16)
    monkeypatch.setattr(Fp8BlockGateUp, "_supports_device", staticmethod(lambda _: True))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(logger, "is_debug_enabled", lambda: False)
    assert component(projection, x[:4]) is None
    assert component(projection, x) is None
    assert not gate_up_log

    monkeypatch.setattr(logger, "is_debug_enabled", lambda: True)
    monkeypatch.setenv("TRTLLM_QWEN3_EAGER_FUSION_DISABLED", "1")
    assert component(projection, x[:8]) is None
    assert component(projection, x) is None
    assert not gate_up_log
    monkeypatch.delenv("TRTLLM_QWEN3_EAGER_FUSION_DISABLED")
    for rows in (4, 8):
        assert component(projection, x[:rows]) is None
        assert component(projection, x) is None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    for _ in range(2):
        assert component(projection, x) is None
    small, capture, weight = gate_up_log
    assert small[0] == logger.VERBOSE and "1024 rows. Got 4" in small[1]
    assert capture[0] == logger.VERBOSE and "CUDA graph capture" in capture[1]
    assert weight[0] == logger.INFO and "(34816, 5120). Got (32768, 5120)" in weight[1]


@torch.inference_mode()
def test_missing_specialization_on_sm103_uses_standard_mlp(
    sm103_gate_up: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check automatic dispatch, the live eager switch and the missing-kernel fallback."""
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_qwen3_next import _create_mlp
    from tensorrt_llm.models.modeling_utils import QuantConfig

    config = ModelConfig(
        pretrained_config=Qwen3_5TextConfig(
            hidden_size=5120, intermediate_size=17408, dtype=torch.bfloat16
        ),
        quant_config=QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES, group_size=128),
    )
    mlp = _create_mlp(config, aux_stream=None, layer_idx=0).mlp.cuda()
    for linear in (mlp.gate_up_proj, mlp.down_proj):
        linear.weight.copy_(torch.randn_like(linear.weight, dtype=torch.bfloat16))
        linear.weight_scale.fill_(1 / 64)
        linear.post_load_weights()

    x = torch.randn((1025, 5120), device="cuda", dtype=torch.bfloat16)
    component = mlp.fp8_block_gate_up
    assert component is not None
    mlp.post_load_weights()
    assert not list(component.buffers())

    # The fused path bypasses the standard Gate/Up projection for this exact input.
    calls: list[torch.Tensor] = []
    with mlp.gate_up_proj.register_forward_pre_hook(lambda _, args: calls.append(args[0])):
        fused = mlp(x)
        assert not calls
        monkeypatch.setenv("TRTLLM_QWEN3_EAGER_FUSION_DISABLED", "1")
        expected = mlp(x)
        assert len(calls) == 1 and calls.pop() is x
        monkeypatch.delenv("TRTLLM_QWEN3_EAGER_FUSION_DISABLED")
        torch.testing.assert_close(mlp(x), fused, rtol=0, atol=0)
        assert not calls
        monkeypatch.setattr(torch.ops.trtllm, "fp8_block_gate_up_available", lambda _: False)
        mlp.post_load_weights()
        assert not list(component.buffers())
        actual = mlp(x)
        assert len(calls) == 1 and calls[0] is x
        assert not list(component.buffers())

    assert torch.isfinite(expected).all() and torch.count_nonzero(expected) > 0
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(fused, expected, rtol=0.02, atol=0.02)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "minor,sms,expected",
    [(3, 148, True), (3, 152, True), (3, 132, False), (3, 150, False), (0, 148, False)],
)
def test_dispatch_requires_matching_grid(
    monkeypatch: pytest.MonkeyPatch, minor: int, sms: int, expected: bool
) -> None:
    def available(num_sms: int | None = None) -> bool:
        return num_sms is None or num_sms in (148, 152)

    monkeypatch.setattr(torch.ops.trtllm, "fp8_block_gate_up_available", available)
    device = SimpleNamespace(major=10, minor=minor, multi_processor_count=sms)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: device)
    assert Fp8BlockGateUp._supports_device(torch.device("cuda")) is expected


@torch.inference_mode()
def test_capture_rejected_before_scale_padding(projection: Linear) -> None:
    x = torch.empty((1025, 5120), device="cuda", dtype=torch.float8_e4m3fn)
    scales = torch.empty_strided((1025, 10), (1, 1028), device="cuda", dtype=torch.int32)
    assert scales.untyped_storage().nbytes() < 1028 * 10 * 4
    marker = torch.zeros(1, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        marker.add_(1)
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        with pytest.raises(RuntimeError, match="eager-only"):
            torch.ops.trtllm.fp8_block_gate_up_swiglu_gate_first(
                x, scales, projection.weight, projection.weight_scale
            )
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
    graph.replay()
    assert marker.item() == 1


@torch.inference_mode()
def test_projection_reload_and_fallback(
    projection: Linear, monkeypatch: pytest.MonkeyPatch
) -> None:
    mlp = object.__new__(GatedMLP)
    nn.Module.__init__(mlp)
    mlp.split_gate_up = False
    mlp.gate_up_proj = projection
    mlp.fp8_block_gate_up = component = Fp8BlockGateUp()
    mlp.activation = F.silu
    mlp.swiglu_alpha = mlp.swiglu_beta = None
    mlp.down_proj = _RecordedDownProjection()
    mlp.swiglu_limit = 7.0
    assert not mlp._can_fuse_fp8_block_gate_up()
    mlp.swiglu_limit = None
    mlp.down_proj.has_fp8_block_scales = False
    assert not mlp._can_fuse_fp8_block_gate_up()
    mlp.down_proj.has_fp8_block_scales = True
    assert mlp._can_fuse_fp8_block_gate_up()

    x = torch.randn((1025, 5120), device="cuda", dtype=torch.bfloat16)
    original, _ = component(projection, x)
    monkeypatch.setenv("TRTLLM_QWEN3_EAGER_FUSION_DISABLED", "1")
    assert component(projection, x) is None
    monkeypatch.delenv("TRTLLM_QWEN3_EAGER_FUSION_DISABLED")
    with monkeypatch.context() as patch:
        patch.setattr(AutoTuner.get(), "is_tuning_mode", True)
        assert component(projection, x) is None
    # Both in-place updates and parameter replacement must be visible without a refresh hook.
    projection.weight.zero_()
    updated, _ = component(projection, x)
    assert torch.count_nonzero(original.float()) > 0
    assert torch.count_nonzero(updated.float()) == 0
    projection.weight = nn.Parameter(torch.ones_like(projection.weight), requires_grad=False)
    projection.weight_scale = nn.Parameter(
        torch.full_like(projection.weight_scale, 0x77777777), requires_grad=False
    )
    actual, actual_sf = component(projection, x)
    qa, sfa = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(x, False)
    expected, expected_sf = torch.ops.trtllm.fp8_block_gate_up_swiglu_gate_first(
        qa, sfa, projection.weight, projection.weight_scale
    )
    assert torch.count_nonzero(actual.float()) > 0
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(actual_sf, expected_sf)
    assert not list(component.buffers()) and not component.state_dict()

    assert component(projection, x[:1023]) is None
    projection.use_cute_dsl_blockscaling_mm = True
    assert component(projection, x) is None
    projection.use_cute_dsl_blockscaling_mm = False
    marker = torch.zeros(1, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        marker.add_(1)
        declined = component(projection, x)
    assert declined is None
    graph.replay()
    assert marker.item() == 1

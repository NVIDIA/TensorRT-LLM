# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-quantization GEMM strategies for MiniMax-H3 ``Linear`` projections."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm
from tensorrt_llm._torch.modules.low_m_gemm import low_m_gemm_dispatcher, low_m_gemm_takes_rows
from tensorrt_llm._torch.utils import Fp4QuantizedTensor
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.gemm.bf16_gemm_quack import bf16_gemm_quack
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.quantization.fp8_block_weight_layout import (
    fp8_block_weight_layout,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.quantization.fp8_quantize import (
    native_fp8_per_tensor_quantize,
    native_static_fp8_per_tensor_quantize,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.quantization.fp8_static_quantize import (
    fp8_static_quantize,
)
from tensorrt_llm._utils import get_sm_version, is_sm_100f
from tensorrt_llm.bindings.internal.thop import BufferKind
from tensorrt_llm.quantization.mode import QuantAlgo

from ..ops.quantized_gemm import fp8_block_gemm, fp8_scaled_gemm, low_m_limit, tunable_fp4_quantize

if TYPE_CHECKING:
    from .linear import Linear

DEFAULT_NVFP4_BACKENDS = ("cutlass", "cublaslt", "cutedsl", "cuda_core")


def _param(tensor: torch.Tensor) -> nn.Parameter:
    return nn.Parameter(tensor, requires_grad=False)


def _cuda_sm_version() -> int:
    return int(get_sm_version()) if torch.cuda.is_available() else 0


def _low_m_runner_for(linear: Linear, x: torch.Tensor):
    if torch.compiler.is_compiling() or x.ndim == 0 or x.shape[-1] == 0:
        return None
    if low_m_gemm_takes_rows(linear, x.numel() // x.shape[-1]):
        return low_m_gemm_dispatcher(linear)
    return None


class H3LinearStrategy:
    """Quantization-specific weight allocation, post-load packing, and GEMM execution.

    Checkpoint loading lives in ``projection_weights.py`` and TP shard alignment lives in
    ``linear.py``.
    """

    packed_sm100: bool = False

    def create_weights(self, linear: Linear) -> None:
        raise NotImplementedError

    def post_load_weights(self, linear: Linear) -> None:
        del linear

    def forward(
        self, linear: Linear, x: torch.Tensor | tuple, bias: torch.Tensor | None
    ) -> torch.Tensor:
        raise NotImplementedError


class H3Bf16LinearStrategy(H3LinearStrategy):
    """Unquantized BF16/FP16/FP32 projection using low-M warp-MMA, QuACK, or ``F.linear``."""

    def __init__(self, linear: Linear) -> None:
        self.use_quack_bf16_gemm = bf16_gemm_quack.supports_linear(
            in_features=linear.in_features,
            out_features=linear.out_features,
            has_quant=False,
            has_bias=linear.has_bias and (linear.tp_mode != "row" or linear.tp_rank == 0),
        )

    def create_weights(self, linear: Linear) -> None:
        linear.weight = _param(
            torch.empty(linear.out_features, linear.in_features, dtype=linear.dtype)
        )

    def forward(
        self, linear: Linear, x: torch.Tensor | tuple, bias: torch.Tensor | None
    ) -> torch.Tensor:
        assert isinstance(x, torch.Tensor)
        runner = _low_m_runner_for(linear, x)
        if runner is not None:
            y = runner.apply(linear, x, linear.weight, bias)
            if y is not None:
                return y
        if bf16_gemm_quack.can_use(
            enabled=self.use_quack_bf16_gemm, x=x, weight=linear.weight, bias=bias
        ):
            orig = x.shape
            return bf16_gemm_quack(x.reshape(-1, orig[-1]), linear.weight).reshape(
                *orig[:-1], linear.out_features
            )
        return F.linear(x, linear.weight, bias)


class H3Fp8QdqLinearStrategy(H3LinearStrategy):
    """Per-tensor FP8 QDQ projection with optional static/dynamic activation quantization."""

    def __init__(self) -> None:
        self.enable_cuda_core = _cuda_sm_version() in (89, 120, 121)

    def create_weights(self, linear: Linear) -> None:
        n, k = linear.out_features, linear.in_features
        linear.weight = _param(torch.empty(n, k, dtype=torch.float8_e4m3fn))
        linear.weight_scale = _param(torch.ones((), dtype=torch.float32))
        linear.input_scale = _param(torch.ones((), dtype=torch.float32))
        linear.inv_input_scale = _param(torch.ones((), dtype=torch.float32))
        linear.kv_scales = _param(torch.ones(3, dtype=torch.float32))
        linear.inv_kv_scales = _param(torch.ones(3, dtype=torch.float32))

    def forward(
        self, linear: Linear, x: torch.Tensor | tuple, bias: torch.Tensor | None
    ) -> torch.Tensor:
        assert isinstance(x, torch.Tensor)
        orig = x.shape
        if (
            linear.input_scale is not None
            and not linear.force_dynamic_quantization
            and bias is None
            and (runner := _low_m_runner_for(linear, x)) is not None
        ):
            result = runner.apply_fp8(
                x, linear.weight, linear.weight_scale, linear.input_scale, linear.dtype
            )
            if result is not None:
                return result
        x = x.reshape(-1, orig[-1])
        scale = linear.input_scale
        if x.dtype != torch.float8_e4m3fn:
            if scale is None or linear.force_dynamic_quantization:
                x, scale = native_fp8_per_tensor_quantize(x)
                scale = scale.float()
            elif (
                not torch.compiler.is_compiling()
                and x.dtype == torch.bfloat16
                and x.is_contiguous()
                and x.numel() >= 1 << 23
            ):
                x = fp8_static_quantize(x, scale)
            else:
                x = native_static_fp8_per_tensor_quantize(x, scale)
        kind, group = linear.output_allocation()
        output = fp8_scaled_gemm(
            x,
            linear.weight,
            scale,
            linear.weight_scale,
            linear.dtype,
            self.enable_cuda_core and x.shape[0] <= 8,
            kind,
            group,
        )
        output = output.reshape(*orig[:-1], linear.out_features)
        return output + bias if bias is not None else output


class H3Fp8BlockLinearStrategy(H3LinearStrategy):
    """Block-scaled FP8 projection with Blackwell packed weight layout and low-M dispatch."""

    def __init__(self) -> None:
        sm = _cuda_sm_version()
        self.packed_sm100 = sm > 0 and is_sm_100f(sm)
        self.packed_sm120 = sm in (120, 121)
        self.fp8_low_m_limit = 0

    def create_weights(self, linear: Linear) -> None:
        n, k = linear.out_features, linear.in_features
        linear.weight = _param(torch.empty(n, k, dtype=torch.float8_e4m3fn))
        linear.weight_scale = _param(
            torch.empty((n + 127) // 128, (k + 127) // 128, dtype=torch.float32)
        )
        linear.input_scale = _param(torch.ones((), dtype=torch.float32))
        linear.inv_input_scale = _param(torch.ones((), dtype=torch.float32))

    def post_load_weights(self, linear: Linear) -> None:
        if self.packed_sm100 or self.packed_sm120:
            weight, scales = linear.weight, linear.weight_scale
            if weight.device.type == "cpu":
                weight, scales = weight.cuda(), scales.cuda()
            weight, scales = fp8_block_weight_layout(weight, scales)
            linear.weight.data = weight
            linear.weight_scale.data = scales
            if self.packed_sm100 and _cuda_sm_version() != 107 and IS_CUTLASS_DSL_AVAILABLE:
                self.fp8_low_m_limit = low_m_limit(linear.out_features, linear.in_features)

    def forward(
        self, linear: Linear, x: torch.Tensor | tuple, bias: torch.Tensor | None
    ) -> torch.Tensor:
        orig = x[0].shape if isinstance(x, tuple) else x.shape
        if not isinstance(x, tuple):
            x = x.reshape(-1, orig[-1])
            if x.dtype == torch.float8_e4m3fn:
                x = x.to(torch.bfloat16) * linear.input_scale
        y = fp8_block_gemm(
            x,
            linear.weight,
            linear.weight_scale,
            self.packed_sm100,
            self.packed_sm120,
            self.fp8_low_m_limit,
        ).reshape(*orig[:-1], linear.out_features)
        return y + bias if bias is not None else y


class H3Nvfp4LinearStrategy(H3LinearStrategy):
    """NVFP4 weight/activation projection."""

    nvfp4_backends: str = ",".join(DEFAULT_NVFP4_BACKENDS)

    def create_weights(self, linear: Linear) -> None:
        n, k = linear.out_features, linear.in_features
        assert linear.quant_config is not None
        group_size = (
            linear.quant_config.group_size
            if "group_size" in linear.quant_config.model_fields_set
            else None
        )
        if group_size not in (None, 16) or k % 16:
            raise ValueError("H3 NVFP4 projections require 16-wide weight scale blocks")
        linear.weight = _param(torch.empty(n, k // 2, dtype=torch.uint8))
        linear.weight_scale = _param(
            torch.empty(
                ((n + 127) // 128 * 128) * ((k // 16 + 3) // 4 * 4),
                dtype=torch.uint8,
            )
        )
        linear.input_scale = _param(torch.empty(1, dtype=torch.float32))
        linear.inv_input_scale = _param(torch.empty(1, dtype=torch.float32))
        linear.weight_scale_2 = _param(torch.empty(1, dtype=torch.float32))
        linear.alpha = _param(torch.empty(1, dtype=torch.float32))
        linear.kv_scales = _param(torch.ones(3, dtype=torch.float32))
        linear.inv_kv_scales = _param(torch.ones(3, dtype=torch.float32))

    def post_load_weights(self, linear: Linear) -> None:
        pad_n, pad_k = (-linear.weight.size(0)) % 32, (-linear.weight.size(1)) % 16
        if pad_n or pad_k:
            linear.weight.data = F.pad(linear.weight, (0, pad_k, 0, pad_n))

    def forward(
        self,
        linear: Linear,
        x: torch.Tensor | tuple | Fp4QuantizedTensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        orig = x.shape
        if isinstance(x, Fp4QuantizedTensor):
            if not linear.has_static_input_scale or linear.force_dynamic_quantization:
                raise ValueError("Packed NVFP4 inputs require a static calibrated consumer")
            if not x.is_sf_swizzled or x.reciprocal_scale is not None:
                raise ValueError("H3 packed NVFP4 inputs require static swizzled scales")
            q = x.fp4_tensor.reshape(-1, orig[-1])
            sf = x.scaling_factor
            alpha = linear.alpha
        else:
            assert isinstance(x, torch.Tensor)
            x = x.reshape(-1, orig[-1])
            if linear.has_static_input_scale and not linear.force_dynamic_quantization:
                scale, alpha = linear.input_scale, linear.alpha
            else:
                amax = x.abs().amax().float()
                scale = (448.0 * 6.0) / amax
                alpha = (amax / (448.0 * 6.0)) * linear.weight_scale_2
            q, sf = tunable_fp4_quantize(x, scale, 16)
        kind, group = linear.output_allocation()
        fuse_bias = (
            bias is not None
            and kind == int(BufferKind.DEFAULT)
            and linear.weight.shape[0] == linear.out_features
        )
        output = nvfp4_gemm(
            q,
            linear.weight,
            sf,
            linear.weight_scale,
            alpha,
            linear.dtype,
            kind,
            self.nvfp4_backends,
            group,
            bias if fuse_bias else None,
        )
        if fuse_bias:
            bias = None
        output = (
            output[..., : linear.out_features].contiguous().reshape(*orig[:-1], linear.out_features)
        )
        return output + bias if bias is not None else output


def build_linear_strategy(linear: Linear) -> H3LinearStrategy:
    """Resolve the quantization GEMM strategy for ``linear`` once at load time."""
    algo = linear.quant_algo
    if algo is None:
        return H3Bf16LinearStrategy(linear)
    if algo == QuantAlgo.FP8:
        return H3Fp8QdqLinearStrategy()
    if algo == QuantAlgo.FP8_BLOCK_SCALES:
        return H3Fp8BlockLinearStrategy()
    if algo == QuantAlgo.NVFP4:
        return H3Nvfp4LinearStrategy()
    raise ValueError(f"Unsupported H3 projection quantization {algo}")

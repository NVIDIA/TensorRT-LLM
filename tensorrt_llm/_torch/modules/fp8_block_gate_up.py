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

"""Owned interleaved weights for the SM103 block-FP8 Gate/Up epilogue."""

import torch
from torch import nn

from tensorrt_llm.logger import logger

from .fp8_block_fusion import HIDDEN_SIZE, INTERMEDIATE_SIZE, can_fuse_fp8_block_input
from .linear import FP8BlockScalesLinearMethod, Linear


def log_gate_up_fallback(reason: str) -> None:
    logger.info_once(
        f"Block-FP8 Gate/Up uses the standard MLP because {reason}",
        key=f"fp8_block_gate_up_fallback_{reason}",
    )


class Fp8BlockGateUp(nn.Module):
    """Retain a layout copy of original FP8 weights. Rebuild it after supported reloads.

    This component owns its buffers without registering the source Linear again.
    The original projection remains available for decode, graph and backend fallback.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("weight", None, persistent=False)
        self.register_buffer("scales", None, persistent=False)
        self._weight_pointer = self._scale_pointer = 0

    def reset(self) -> None:
        """Invalidate derived weights before the source projection is reloaded."""
        self.weight = self.scales = None
        self._weight_pointer = self._scale_pointer = 0

    @torch.no_grad()
    def refresh(self, projection: Linear) -> None:
        """Rebuild the two layout copies from final, transformed source weights."""
        self.reset()
        # Older native libraries can lack the operator or its build capability query.
        available = getattr(torch.ops.trtllm, "fp8_block_gate_up_available", None)
        if available is None or not hasattr(torch.ops.trtllm, "fp8_block_gate_up_swiglu"):
            log_gate_up_fallback("the library lacks the Gate/Up operator or capability query")
            return
        if not available():
            log_gate_up_fallback("the build lacks the SM103 specialization")
            return
        if not self._projection_supported(projection):
            log_gate_up_fallback("the projection does not support DeepGEMM block FP8")
            return
        weight = projection.weight
        if not weight.is_cuda or weight.shape != (2 * INTERMEDIATE_SIZE, HIDDEN_SIZE):
            log_gate_up_fallback(f"the weight has shape {tuple(weight.shape)} on {weight.device}")
            return
        properties = torch.cuda.get_device_properties(weight.device)
        try:
            supported = (properties.major, properties.minor) == (10, 3) and available(
                properties.multi_processor_count
            )
        except (RuntimeError, TypeError):
            # Older builds only accept the no-argument query and cannot confirm the grid size.
            log_gate_up_fallback("the library lacks the per-SM-count capability query")
            return
        if not supported:
            log_gate_up_fallback(
                f"the build does not support SM{properties.major}{properties.minor} "
                f"and {properties.multi_processor_count} SMs"
            )
            return
        projection.transform_weights()
        weight, scales = projection.weight, projection.weight_scale
        if (
            weight.dtype != torch.float8_e4m3fn
            or weight.shape != (2 * INTERMEDIATE_SIZE, HIDDEN_SIZE)
            or not weight.is_contiguous()
            or scales.dtype != torch.int32
            or scales.shape != (2 * INTERMEDIATE_SIZE, HIDDEN_SIZE // 512)
            or scales.stride() != (1, 2 * INTERMEDIATE_SIZE)
            or scales.device != weight.device
            or not self._projection_supported(projection)
        ):
            log_gate_up_fallback("the transformed weight or scale layout is incompatible")
            return
        # Place each 128-row gate tile next to its up tile. Scale rows follow the same order.
        first = torch.arange(INTERMEDIATE_SIZE, device=weight.device).reshape(-1, 128)
        permutation = torch.cat((first, first + INTERMEDIATE_SIZE), 1).flatten()
        self.weight = weight.view(torch.uint8)[permutation].contiguous().view(torch.float8_e4m3fn)
        self.scales = torch.empty_strided(
            scales.shape, scales.stride(), device=scales.device, dtype=scales.dtype
        )
        self.scales.copy_(scales[permutation])
        self._weight_pointer, self._scale_pointer = weight.data_ptr(), scales.data_ptr()
        logger.debug(
            f"SM103 block-FP8 Gate/Up layout buffers: {self.weight.nbytes + self.scales.nbytes} bytes"
        )
        logger.info_once(
            f"SM103 block-FP8 Gate/Up layout cache enabled for {properties.multi_processor_count} SMs. "
            f"{self.weight.nbytes + self.scales.nbytes} extra bytes per eligible projection",
            key="fp8_block_gate_up_cache",
        )

    @staticmethod
    def _projection_supported(projection: Linear) -> bool:
        return (
            type(projection.quant_method) is FP8BlockScalesLinearMethod
            and projection.tp_size == 1
            and projection.dtype == torch.bfloat16
            and not projection.disable_deep_gemm
            and not projection.use_cute_dsl_blockscaling_mm
            and projection._locality_domain_weight_shards is None
            and getattr(projection, "weight_scale_block128", None) is None
            and projection.lora is None
            and projection.bias is None
        )

    def forward(
        self, projection: Linear, input: torch.Tensor | tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Run the epilogue, or leave the original MLP path to consume the input."""
        if (
            torch.compiler.is_compiling()
            or self.weight is None
            or self.scales is None
            or torch.is_grad_enabled()
            or torch.cuda.is_current_stream_capturing()
            or not self._projection_supported(projection)
            or projection.weight.data_ptr() != self._weight_pointer
            or projection.weight_scale.data_ptr() != self._scale_pointer
        ):
            return None
        if isinstance(input, tuple):
            if len(input) != 2:
                return None
            quant, scales = input
            if (
                quant.dtype != torch.float8_e4m3fn
                or quant.ndim != 2
                or not quant.is_contiguous()
                or scales.dtype != torch.int32
                or scales.shape != (quant.shape[0], HIDDEN_SIZE // 512)
                or scales.stride() != (1, (quant.shape[0] + 3) // 4 * 4)
                or scales.device != quant.device
                or scales.data_ptr() % 16 != 0
            ):
                return None
        else:
            if not can_fuse_fp8_block_input(projection, input):
                return None
            quant, scales = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(input, False)
        if (
            quant.device != self.weight.device
            or quant.shape[1] != HIDDEN_SIZE
            or quant.shape[0] < 1024
            or quant.shape[0]
            <= max(projection.fp8_low_m_gemm.max_m, projection.fp8_low_m_gemm.kernel_max_m)
        ):
            return None
        output = torch.ops.trtllm.fp8_block_gate_up_swiglu(quant, scales, self.weight, self.scales)
        logger.info_once(
            "SM103 block-FP8 Gate/Up SwiGLU epilogue selected for eager prefill",
            key="fp8_block_gate_up_runtime",
        )
        return output

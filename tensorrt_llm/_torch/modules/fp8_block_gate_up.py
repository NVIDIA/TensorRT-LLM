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

"""Direct SM103 block-FP8 Gate/Up epilogue on the standard Linear weights."""

import torch
from torch import nn

from tensorrt_llm.logger import logger

from .fp8_block_fusion import HIDDEN_SIZE, INTERMEDIATE_SIZE, qwen_eager_fusion_disabled
from .linear import Linear


def log_gate_up_fallback(reason: str) -> None:
    logger.info_once(
        f"Block-FP8 Gate/Up uses the standard MLP because {reason}",
        key=f"fp8_block_gate_up_fallback_{reason}",
    )


class Fp8BlockGateUp(nn.Module):
    """Read the current projection tensors on each eager prefill, including after reloads."""

    @staticmethod
    def _supports_device(device: torch.device) -> bool:
        # Older kernels expect interleaved rows. Shape and strides cannot distinguish the layouts.
        available = getattr(torch.ops.trtllm, "fp8_block_gate_up_available", None)
        if available is None or not hasattr(
            torch.ops.trtllm, "fp8_block_gate_up_swiglu_gate_first"
        ):
            log_gate_up_fallback("the library lacks the gate-first operator or capability query")
            return False
        if device.type != "cuda":
            return False
        properties = torch.cuda.get_device_properties(device)
        if (properties.major, properties.minor) != (10, 3) or not available(
            properties.multi_processor_count
        ):
            log_gate_up_fallback(
                f"the build does not support SM{properties.major}{properties.minor} "
                f"with {properties.multi_processor_count} SMs"
            )
            return False
        return True

    def forward(
        self, projection: Linear, input: torch.Tensor | tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Run the epilogue, or leave the original MLP path to consume the input."""
        if torch.compiler.is_compiling() or torch.is_grad_enabled():
            return None
        if isinstance(input, tuple) and len(input) != 2:
            return None
        x = input[0] if isinstance(input, tuple) else input
        if (
            x.ndim != 2
            or x.shape[0] < 1024
            or x.shape[1] != HIDDEN_SIZE
            or not x.is_contiguous()
            or torch.cuda.is_current_stream_capturing()
            or qwen_eager_fusion_disabled()
            or not self._supports_device(projection.weight.device)
            or x.device != projection.weight.device
            or projection.lora is not None
            or projection.bias is not None
            or getattr(projection, "weight_scale_block128", None) is not None
            or projection.weight.shape != (2 * INTERMEDIATE_SIZE, HIDDEN_SIZE)
            or not projection.accepts_packed_block_fp8(x)
            or projection.weight.data_ptr() % 16 != 0
            or projection.weight_scale.data_ptr() % 16 != 0
        ):
            return None
        if isinstance(input, tuple):
            quant, scales = input
            if (
                quant.dtype != torch.float8_e4m3fn
                or scales.dtype != torch.int32
                or scales.shape != (quant.shape[0], HIDDEN_SIZE // 512)
                or scales.stride() != (1, (quant.shape[0] + 3) // 4 * 4)
                or scales.device != quant.device
                or scales.data_ptr() % 16 != 0
            ):
                return None
        else:
            if input.dtype != torch.bfloat16:
                return None
            quant, scales = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(input, False)
        output = torch.ops.trtllm.fp8_block_gate_up_swiglu_gate_first(
            quant, scales, projection.weight, projection.weight_scale
        )
        logger.info_once(
            "SM103 block-FP8 Gate/Up SwiGLU epilogue selected for eager prefill",
            key="fp8_block_gate_up_runtime",
        )
        return output

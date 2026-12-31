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

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from tensorrt_llm.logger import logger
from tensorrt_llm.quantization.mode import QuantAlgo

from ..autotuner import AutoTuner
from .fp8_block_fusion import qwen_eager_fusion_disabled, single_rank_projection
from .linear import Linear

if TYPE_CHECKING:
    from ..model_config import ModelConfig

# Only the SM103 Gate/Up GEMM has these dimensions baked into its CUDA template.
HIDDEN_SIZE = 5120
INTERMEDIATE_SIZE = 17408


class Fp8BlockGateUp(nn.Module):
    """Read the current projection tensors on each eager prefill, including after reloads."""

    @classmethod
    def for_config(cls, model_config: ModelConfig) -> Fp8BlockGateUp | None:
        """Select a candidate before the loader assigns per-layer quantization."""
        config = model_config.pretrained_config
        if config is None:
            return None
        mapping = model_config.mapping
        single_rank = single_rank_projection(mapping)
        dims = (config.hidden_size, config.intermediate_size)
        if single_rank and dims == (HIDDEN_SIZE, INTERMEDIATE_SIZE):
            return cls()

        quant = model_config.quant_config
        if (
            quant is None
            or quant.quant_algo != QuantAlgo.FP8_BLOCK_SCALES
            or qwen_eager_fusion_disabled()
        ):
            return None
        if not single_rank:
            logger.info_once(
                "Using the standard MLP. Block-FP8 Gate/Up requires TP=CP=PP=1 "
                "and attention DP off. Got TP=%d, CP=%d, PP=%d, attention DP=%s",
                mapping.tp_size,
                mapping.cp_size,
                mapping.pp_size,
                mapping.enable_attention_dp,
                key="fp8_block_gate_up_parallelism",
            )
        if dims != (HIDDEN_SIZE, INTERMEDIATE_SIZE):
            logger.info_once(
                "Using the standard MLP. Block-FP8 Gate/Up requires hidden_size=%d "
                "and intermediate_size=%d. Got hidden_size=%d and intermediate_size=%d",
                HIDDEN_SIZE,
                INTERMEDIATE_SIZE,
                *dims,
                key="fp8_block_gate_up_dimensions",
            )
        return None

    @staticmethod
    def _supports_device(device: torch.device) -> bool:
        # Older kernels expect interleaved rows. Shape and strides cannot distinguish the layouts.
        available = getattr(torch.ops.trtllm, "fp8_block_gate_up_available", None)
        if available is None or not hasattr(
            torch.ops.trtllm, "fp8_block_gate_up_swiglu_gate_first"
        ):
            logger.info_once(
                "Block-FP8 Gate/Up uses the standard MLP because the library lacks "
                "the gate-first operator or capability query",
                key="fp8_block_gate_up_missing_op",
            )
            return False
        if device.type != "cuda":
            return False
        properties = torch.cuda.get_device_properties(device)
        if (properties.major, properties.minor) != (10, 3) or not available(
            properties.multi_processor_count
        ):
            logger.info_once(
                "Block-FP8 Gate/Up uses the standard MLP because the build does not support "
                "SM%d%d with %d SMs",
                properties.major,
                properties.minor,
                properties.multi_processor_count,
                key="fp8_block_gate_up_unsupported_device",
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
        if not isinstance(x, torch.Tensor) or x.ndim != 2:
            return None
        if x.shape[0] < 1024:
            if logger.is_debug_enabled() and not qwen_eager_fusion_disabled():
                logger.debug_once(
                    "Block-FP8 Gate/Up requires at least 1024 rows. Got %d",
                    x.shape[0],
                    key="fp8_block_gate_up_small_m",
                )
            return None
        if x.shape[1] != HIDDEN_SIZE or not x.is_contiguous():
            return None
        if torch.cuda.is_current_stream_capturing():
            if logger.is_debug_enabled() and not qwen_eager_fusion_disabled():
                logger.debug_once(
                    "Block-FP8 Gate/Up uses the standard MLP during CUDA graph capture",
                    key="fp8_block_gate_up_capture",
                )
            return None
        if (
            qwen_eager_fusion_disabled()
            or not self._supports_device(projection.weight.device)
            or x.device != projection.weight.device
            or projection.lora is not None
            or projection.bias is not None
            or getattr(projection, "weight_scale_block128", None) is not None
        ):
            return None
        if projection.weight.shape != (2 * INTERMEDIATE_SIZE, HIDDEN_SIZE):
            logger.info_once(
                "Using the standard MLP. Block-FP8 Gate/Up requires weight shape (%d, %d). Got %s",
                2 * INTERMEDIATE_SIZE,
                HIDDEN_SIZE,
                tuple(projection.weight.shape),
                key="fp8_block_gate_up_weight_shape",
            )
            return None
        if (
            not projection.accepts_packed_block_fp8(x)
            or projection.weight.data_ptr() % 16 != 0
            or projection.weight_scale.data_ptr() % 16 != 0
        ):
            return None
        if AutoTuner.get().is_tuning_mode:
            # Let the autotuner compile the standard Gate/Up GEMM for smaller prefill batches.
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

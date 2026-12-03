# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The M3.1 targets' opt-in of their TRT-LLM MoE op backends to FlashInfer NVFP4 activation quantization.

``TRTLLMOpBackend.enable_flashinfer_fp4_quantize`` takes FlashInfer's ``fp4_quantize`` from
``FLASHINFER_FP4_QUANTIZE_MIN_ROWS`` rows (byte-exact with the TRT op); its disable switch
``TRTLLM_MOE_DISABLE_FLASHINFER_FP4_QUANTIZE=1`` keeps the TRT op. Each MoE leaf holds its own backend instance, so
another model in the process keeps the TRT op.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.moe.fused_moe.moe_op_backend import TRTLLMOpBackend
from tensorrt_llm.logger import logger


def arm(model: torch.nn.Module) -> int:
    """Opt every TRT-LLM MoE op backend among ``model``'s modules in; returns how many took it."""
    armed = 0
    for module in model.modules():
        backend = getattr(module, "op_backend", None)
        if isinstance(backend, TRTLLMOpBackend) and backend.enable_flashinfer_fp4_quantize():
            armed += 1
    logger.info(f"MoE NVFP4 activation quantization through FlashInfer: {armed} MoE backends")
    return armed

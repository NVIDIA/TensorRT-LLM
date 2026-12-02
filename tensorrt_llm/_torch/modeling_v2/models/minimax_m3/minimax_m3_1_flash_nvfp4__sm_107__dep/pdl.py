# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TRTLLM_ENABLE_PDL for this ModelCore's own launches, read once at load."""

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

#: Whether this ModelCore's hand-off kernels (the add + RMSNorm with the MXFP8 / replicated operand, the SwiGLU with
#: the MXFP8 operand, the drafter's SwiGLU and quantize) launch with programmatic dependent launch.
#:
#: Why it exists: ``TRTLLM_ENABLE_PDL`` is TensorRT-LLM's engine-wide PDL switch
#: (``flashinfer_utils.get_env_enable_pdl``), which the engine's own kernels follow; these launches follow it too, so
#: they chain with the kernels around them the same way. Not a switch of this ModelCore.
#: Default: on (the variable unset or "1").
#: When to turn it off ("0"): together with the engine's kernels, to rule PDL out when debugging a suspected launch
#: ordering problem, or to profile kernels without overlap; the outputs do not change.
#:
#: Read once, when the ModelCore is imported (at load); no step reads the environment.
ENABLE_PDL: bool = get_env_enable_pdl()

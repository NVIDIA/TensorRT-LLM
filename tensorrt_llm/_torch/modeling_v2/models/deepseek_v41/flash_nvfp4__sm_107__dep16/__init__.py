# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash-NVFP4 / sm_107 / dep16 (the generation role at 16 ranks)."""

from tensorrt_llm._torch.modeling_v2._native import load_target_ops

# NoTarget unless the build carries this target, compiled for its ARCHS as the family's SM107 decode is
native_ops = load_target_ops(__name__)  # torch.ops.mv2_deepseek_v41_flash_nvfp4_sm_107_dep16

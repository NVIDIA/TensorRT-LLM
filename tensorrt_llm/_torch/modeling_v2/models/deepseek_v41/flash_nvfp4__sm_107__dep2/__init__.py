# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash-NVFP4 / sm_107 / dep2."""

from tensorrt_llm._torch.modeling_v2._native import load_target_ops

# The family library: the SM107 lineage of the fused sparse decode (ops/attention/csa2_sparse_decode_sc.py).
native_ops = load_target_ops(__name__)  # torch.ops.mv2_deepseek_v41_flash_nvfp4_sm_107_dep2

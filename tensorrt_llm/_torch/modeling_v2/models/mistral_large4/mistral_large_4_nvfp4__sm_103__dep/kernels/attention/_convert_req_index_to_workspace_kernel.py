# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Re-export the promoted family-level SM103 workspace-index offset kernel."""

from __future__ import annotations

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._convert_req_index_to_workspace_kernel import (  # noqa: E501
    offset_kernel,
)

__all__ = ["offset_kernel"]

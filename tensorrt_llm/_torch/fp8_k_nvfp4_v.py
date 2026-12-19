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
"""Byte layout shared by the cache allocator and TRTLLM-Gen attention."""

import torch


def packed_kv_width(key_elements: int) -> int:
    """Account for one FP8 K, half a byte per V, and one E4M3 scale per 16 V."""
    if key_elements % 16:
        raise ValueError("NVFP4 values require complete groups of 16 elements")
    return key_elements + key_elements // 2 + key_elements // 16


def split_kv_pages(
    cache: torch.Tensor, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """View each physical page as three HND planes. Preserve the pool's page stride."""
    pages, planes, heads, tokens, width = cache.shape
    fp8 = torch.float8_e4m3fn
    if (
        planes != 1
        or width != packed_kv_width(head_dim)
        or cache.dtype != fp8
        or head_dim not in (128, 256)
        or tokens != 32
    ):
        raise ValueError(f"Invalid fp8_k_nvfp4_v cache: {cache.shape}, {cache.dtype}")
    n = heads * tokens * head_dim
    raw = cache.view(torch.uint8).view(pages, heads * tokens * width)
    k, v, sf = raw.split((n, n // 2, n // 16), dim=1)
    return (
        k.view(fp8).view(pages, heads, tokens, head_dim),
        v.view(pages, heads, tokens, head_dim // 2),
        sf.view(fp8).view(pages, heads, tokens, head_dim // 16),
    )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake implementations for this target's C++ Torch operators."""

import torch

from tensorrt_llm._torch.modeling_v2._native import namespace_of

_NS = namespace_of(__name__)


@torch.library.register_fake(f"{_NS}::glm_megakernel_info")
def _glm_megakernel_info():
    raise NotImplementedError("glm_megakernel_info must run during setup outside tracing")


@torch.library.register_fake(f"{_NS}::glm_megakernel_indexer_tmap")
def _glm_megakernel_indexer_tmap(pool: torch.Tensor, rows: int):
    return torch.empty((128,), dtype=torch.uint8, device="cpu")


@torch.library.register_fake(f"{_NS}::glm_megakernel_weight_table")
def _glm_megakernel_weight_table(params: torch.Tensor, offset: int):
    return None


@torch.library.register_fake(f"{_NS}::glm_megakernel")
def _glm_megakernel(params, x, residual, topk, block_table, kv_lens, state, kv_cache, pdl):
    return torch.empty_like(x), torch.empty_like(residual)

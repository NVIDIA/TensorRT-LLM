# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Derive the first draft-layer QKV rows from the fixed token and mask embeddings."""

from typing import NamedTuple

import torch

from ..gemm.low_m_gemm import plan_choice
from ..gemm.splitk_chunked import run_chunked_splitk
from .k31_dspark_post_verify import K31GqaBlockPlacement


class ProjectedDraftBlock(NamedTuple):
    placement: K31GqaBlockPlacement
    qkv: torch.Tensor


def token_projection_rows(draft, embeddings, mask, rows):
    if (
        rows != 7
        or embeddings is None
        or mask is None
        or embeddings.dtype != torch.bfloat16
        or embeddings.device.type != "cuda"
    ):
        return None
    first = draft.model.layers[0]
    mod = first.self_attn.qkv_proj
    w = mod.weight
    if (
        w.dtype != torch.bfloat16
        or w.ndim != 2
        or w.device != embeddings.device
        or not w.is_contiguous()
        or mod.bias is not None
        or getattr(mod, "gather_output", False)
        or embeddings.shape != (163840, 7168)
        or w.shape[1] != embeddings.size(1)
        or mask.shape != (7168,)
        or mask.dtype != torch.bfloat16
    ):
        return None
    if w.shape != (512, 7168) or torch.cuda.get_device_capability(w.device) != (10, 3):
        return None
    choice = plan_choice(draft._k31_low_m_plan, rows, w.size(0), w.size(1))
    if choice is None or choice[0] != "splitkc":
        return None
    config = tuple(choice[1:])
    key = (
        embeddings.device,
        embeddings.data_ptr(),
        mask.data_ptr(),
        w.data_ptr(),
        first.input_layernorm.weight.data_ptr(),
        config,
    )
    entry = getattr(draft, "_k31_token_projection_table", None)
    if entry is not None and entry[0] == key:
        return entry[1:]
    if torch.cuda.is_current_stream_capturing():
        return None
    # Each token uses the verify tactic's split-K reduction order for the table and the trained mask.
    with torch.no_grad():
        table = torch.empty((embeddings.size(0), w.size(0)), device=w.device, dtype=w.dtype)
        for i in range(0, embeddings.size(0), 256):
            x = first.input_layernorm(embeddings[i : i + 256])
            run_chunked_splitk(x, w.T, table[i : i + 256], False, config)
        y = first.input_layernorm(mask.view(1, -1).expand(rows, -1).contiguous())
        v = torch.empty((rows, w.size(0)), device=w.device, dtype=w.dtype)
        run_chunked_splitk(y, w.T, v, False, config)
        value = v[0].clone()
    draft._k31_token_projection_table = (key, table, value)
    from tensorrt_llm.logger import logger

    logger.info_once(
        f"Kimi K3.1 prepared fixed draft token projections of shape {tuple(table.shape)}",
        key="k31_draft_fixed_projection",
    )
    return table, value

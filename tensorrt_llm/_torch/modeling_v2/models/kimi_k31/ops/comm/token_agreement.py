# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-kernel MNNVL Lamport draft token agreement for Kimi K3.1 SM103 TEP (MXFP4 and NVFP4) (TP8 / TP16 / TP32)."""

from __future__ import annotations

from typing import Any, Optional

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.distributed import AllReduce
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.comm.allreduce_module import mnnvl_group
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.rubin_dflash2_worker import (
    agree_draft_tokens as _agree_draft_tokens_fallback,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.rubin_dflash2_worker import (
    draft_agreement_mapping,
)
from tensorrt_llm.mapping import Mapping

from .oproj_allreduce_push import lamport_workspace

if IS_CUTLASS_DSL_AVAILABLE:
    from ...kernels.comm import lamport_token_agreement as _kernel
else:  # pragma: no cover - SM10x + CuTe DSL only
    _kernel = None

#: Largest Lamport message (bytes) served by the one-shot agreement kernel; stays well below the
#: engine's 16 MiB minimum MNNVL Lamport buffer so served calls never grow the workspace.
MAX_BYTES = 1 << 20


def token_agreement_serves(
    rows: torch.Tensor,
    mapping: Optional[Mapping],
    all_reduce: Optional[AllReduce],
    max_bytes: int = MAX_BYTES,
) -> bool:
    """Whether the one-kernel MNNVL Lamport agreement serves ``rows`` over ``mapping``'s TP group."""
    if _kernel is None or mapping is None:
        return False
    group = mnnvl_group(all_reduce)
    if group is None:
        return False
    world = group[0].tp_size
    return (
        world > 1
        and world == mapping.tp_size
        and rows.is_cuda
        and rows.dtype == torch.int32
        and rows.is_contiguous()
        and rows.numel() > 0
        and _kernel.required_bytes(rows.numel(), world) <= min(max_bytes, MAX_BYTES)
        and torch.cuda.get_device_capability(rows.device) in ((10, 0), (10, 3))
    )


def agree_token_row(rows: torch.Tensor, all_reduce: AllReduce) -> torch.Tensor:
    """Publish a contiguous int32 token tensor and return the TP group's rank-zero values."""
    if _kernel is None:
        raise RuntimeError("CuTe DSL is required for agree_token_row")
    if rows.dtype != torch.int32 or rows.numel() == 0:
        raise ValueError(
            f"agree_token_row requires a non-empty int32 tensor; got {rows.dtype} {tuple(rows.shape)}"
        )
    if not rows.is_contiguous():
        rows = rows.contiguous()
    tokens = rows.numel()
    width = _kernel.padded_width(tokens)
    ws = lamport_workspace(all_reduce, 1, 2 * width, one_shot=True)
    result = torch.empty_like(rows, memory_format=torch.contiguous_format)
    _kernel.run_lamport_token_agreement(ws, rows, result, get_env_enable_pdl())
    return result


def agree_draft_tokens(outputs: Any, mapping: Any, all_reduce: Optional[AllReduce] = None) -> None:
    """Give ``next_draft_tokens`` and the draft columns of ``next_new_tokens`` rank 0's values.

    Uses the one-kernel MNNVL Lamport agreement when ``all_reduce`` provides an MNNVL workspace
    for ``mapping``'s request-sharing TP group (TP8 / TP16 / TP32 on SM100/SM103), and falls back
    to ``rubin_dflash2_worker.agree_draft_tokens`` otherwise.
    """
    group = draft_agreement_mapping(mapping)
    if group is None or not isinstance(outputs, dict):
        return
    drafts = outputs.get("next_draft_tokens")
    if drafts is None or drafts.numel() == 0:
        return
    if drafts.dim() != 2:
        raise ValueError(
            "next_draft_tokens must be [rows, draft_len] to agree across the TP group; got shape "
            f"{tuple(drafts.shape)}"
        )
    rows, width = drafts.shape
    new_tokens = outputs.get("next_new_tokens")
    if new_tokens is not None and tuple(new_tokens.shape) != (rows, width + 1):
        raise ValueError(
            "next_new_tokens must be [rows, 1 + draft_len] (the last accepted token, then the "
            f"drafts) to agree across the TP group; got {tuple(new_tokens.shape)} for drafts "
            f"{tuple(drafts.shape)}"
        )
    drafts_i32 = drafts.to(torch.int32).contiguous()
    if token_agreement_serves(drafts_i32, group, all_reduce):
        agreed = agree_token_row(drafts_i32, all_reduce)
        outputs["next_draft_tokens"] = agreed.to(drafts.dtype)
        if new_tokens is not None:
            outputs["next_new_tokens"] = torch.cat(
                [new_tokens[:, :1], agreed.to(new_tokens.dtype)], dim=1
            )
        return
    _agree_draft_tokens_fallback(outputs, mapping)


__all__ = [
    "MAX_BYTES",
    "agree_draft_tokens",
    "agree_token_row",
    "token_agreement_serves",
]

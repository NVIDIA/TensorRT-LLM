# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): same code as
# ../../mistral_large_4_nvfp4__sm_107__dep/ops/attention/convert_req_index_to_workspace.py
# (ARCHS=SM_103 vs SM_107); sm_103 and sm_107 are tuned separately and sm_107 is not modified here.
"""Map a DSA request-local KV position to its row in a multi-request context workspace."""

from __future__ import annotations

import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._convert_req_index_to_workspace_kernel import (  # noqa: E501
    offset_kernel,
)

#: Selections per program: half a row of 2048, 8 int32 a thread over 4 warps.
_BLOCK = 1024


class ConvertReqIndexToWorkspace(OpWrapper):
    """``out[r, j] = sel[r, j] + ws_off[req_id[r]]`` where ``sel[r, j] >= 0``, else ``sel[r, j]``::

        request-local KV position (or -1)  ->  its row in the workspace (or -1)

    Maps request-local top-k selections into a multi-request context workspace whose request
    runs start at ``ws_off[req]`` while preserving ``-1`` padding slots.
    ``req_id``: int32 ``[rows]``; ``sel``: int32 ``[rows, topk]``, row stride free; ``ws_off``:
    int32 ``[requests]``; ``out``: int32 ``[rows, topk]``, row stride free. Writes ``out`` and
    returns it.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="packed context chunk: three requests of varying cached lengths, 16384 rows",
            spec=dict(kv=[108192, 64096, 4096], new=[8192, 4096, 4096], topk=2048),
        ),
        Cell(
            why="second workspace group behind leading rows in the selection buffer",
            spec=dict(kv=[152048] * 3, new=[2048] * 3, topk=2048, lead=6144, requests=6, first=3),
        ),
        Cell(
            why="short prompts within topk: dense valid slots with -1 padding",
            spec=dict(kv=[1, 2, 7, 2047], new=[1, 2, 7, 2047], topk=2048),
        ),
        Cell(
            why="max 1M-context workspace offsets and non-block-multiple topk=3000",
            spec=dict(kv=[524288, 524288], new=[33, 17], topk=3000),
        ),
    )

    note = """
    Call sites: SM103 TP, TEP, and DEP context workspace paths
    (``flash_mla_sparse_ctx``) for multi-request context steps. Single-request
    steps skip the launch because ``ws_off`` is zero. Bitwise equal to
    ``reference`` (integer arithmetic). Launch: Triton, grid
    ``(rows, ceil(topk / 1024))``, 4 warps; eager context steps.

    Hard limits (sm_103):
      sel, out    r * row stride + c, int64 in the kernel
      values      int32: workspace rows stay below 2**20, so sel + off < 2**21
      req_id      not bounds-checked on device (is_valid performs no device reads)
    """

    def __call__(
        self,
        req_id: torch.Tensor,
        sel: torch.Tensor,
        ws_off: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        rows, topk = sel.shape
        if rows:
            offset_kernel[(rows, triton.cdiv(topk, _BLOCK))](
                req_id,
                sel,
                sel.stride(0),
                ws_off,
                out,
                out.stride(0),
                topk,
                BLOCK=_BLOCK,
                num_warps=4,
            )
        return out

    def reference(
        self,
        req_id: torch.Tensor,
        sel: torch.Tensor,
        ws_off: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        """A new int32 tensor shaped like ``out``, offset in int64 so it cannot wrap."""
        off = ws_off.long()[req_id.long()][:, None]
        return torch.where(sel >= 0, sel.long() + off, sel.long()).to(torch.int32)

    def is_valid(
        self,
        req_id: torch.Tensor,
        sel: torch.Tensor,
        ws_off: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        if any(t.dtype != torch.int32 for t in (req_id, sel, ws_off, out)):
            raise ValueError("req_id, sel, ws_off and out must be int32")
        if out.shape != sel.shape or req_id.shape != sel.shape[:1]:
            raise ValueError(
                f"out {tuple(out.shape)} and req_id {tuple(req_id.shape)} must match sel "
                f"{tuple(sel.shape)}: the kernel writes a row of out per row of sel"
            )
        if sel.stride(1) != 1 or out.stride(1) != 1:
            raise ValueError("sel and out must have contiguous rows")


convert_req_index_to_workspace = ConvertReqIndexToWorkspace()

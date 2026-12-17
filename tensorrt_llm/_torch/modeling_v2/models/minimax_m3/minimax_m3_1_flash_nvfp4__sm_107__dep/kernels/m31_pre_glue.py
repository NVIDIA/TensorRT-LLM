# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two one-launch forms of the decode step's pre-trunk glue (the DEP target's ops ``minimax_m31_pre_glue_history`` /
``minimax_m31_pre_glue_embed``, ``csrc/preGlueSm107.cu``).

* :func:`history_workspace` builds the Q8KV4 reader's scheduler workspace (``nvfp4_index_k.decode_history_workspace``)
  in one launch: each request's history-page count ``clamp(floor((seq_len - 1) / page), 0, cols)``, the int32 prefix
  sums behind a zero, and (with a grid and two or more requests) the fold reader's CTA page-range table written in
  place (``minimax_m3_sm107_request_split_table``'s arithmetic, line for line). The stock form is five torch launches
  (sub, floor div, clamp, zero, cub scan init + scan), the table op and a copy of the table into the workspace.
* :func:`embed` gathers ``table[id]`` rows and writes a zero row for an id outside ``[0, V)`` in one launch (the stock
  masked-embedding form is clamp, gather, compare and ``masked_fill_``).

Both are integer index math and row copies, so the outputs are the stock ones bit for bit.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from tensorrt_llm.logger import logger

from .. import native_ops

#: Largest request count of the history kernel (kPreGlueMaxBatch).
MAX_BATCH = 1024
_OPS = ("minimax_m31_pre_glue_history", "minimax_m31_pre_glue_embed")
_STATE: dict = {}
_TAKEN: set = set()


def prepare(
    device: Optional[int] = None, stream: Optional[torch.cuda.Stream] = None
) -> Optional[str]:
    """Why the ops cannot run in this installation, or None (checked once, at load)."""
    if "why" not in _STATE:
        try:
            missing = [name for name in _OPS if not hasattr(native_ops, name)]
            _STATE["why"] = f"the target library lacks {missing}" if missing else None
        except (
            ValueError,
            RuntimeError,
            OSError,
        ) as err:  # no target library: the stock launches run
            _STATE["why"] = f"{type(err).__name__}: {err}"
    return _STATE["why"]


def ready(device: Optional[int] = None, stream: Optional[torch.cuda.Stream] = None) -> bool:
    """Whether :func:`prepare` found the ops (no check of its own, capture-safe)."""
    return _STATE.get("why", "not prepared") is None


def _taken(name: str) -> None:
    if name not in _TAKEN:
        _TAKEN.add(name)
        logger.info(f"[M3.1 DEP] pre-trunk glue taken: {name}")


def history_workspace(
    seq_lens: torch.Tensor,
    cols: int,
    page: int,
    scheduler: torch.Tensor,
    grid: int,
    skew: Tuple[int, int, int],
) -> bool:
    """Fill ``scheduler`` (int32, [B + 1] or [B + 1 + grid + 1] with ``grid`` > 0) in one launch: what
    ``decode_history_workspace`` writes. False (nothing launched) when this form does not serve the call."""
    batch = int(seq_lens.shape[0])
    if (
        not ready()
        or not seq_lens.is_cuda
        or seq_lens.dtype != torch.int32
        or not seq_lens.is_contiguous()
        or not 1 <= batch <= MAX_BATCH
        or scheduler.dtype != torch.int32
    ):
        return False
    first, ew, lw = (int(skew[0]), int(skew[1]), int(skew[2]))
    if grid > 0:
        if ew < 1 or lw < 1:
            return False
        if first < 0 or first > grid:
            first = grid
    native_ops.minimax_m31_pre_glue_history(
        seq_lens, int(page), int(cols), int(grid), first, ew, lw, scheduler
    )
    _taken(_OPS[0])
    return True


def embed(ids: torch.Tensor, table: torch.Tensor) -> Optional[torch.Tensor]:
    """``table[id]`` per id, a zero row for an id outside ``[0, V)``, in one launch; None when this form does not
    serve the call (the caller keeps its stock ops)."""
    if (
        not ready()
        or not ids.is_cuda
        or ids.dtype not in (torch.int32, torch.int64)
        or table.dim() != 2
        or not table.is_contiguous()
        or (table.shape[1] * table.element_size()) % 16 != 0
        or table.data_ptr() % 16 != 0
    ):
        return None
    flat = ids.reshape(-1).contiguous()
    if flat.shape[0] > 65535:
        return None
    out = torch.empty((*ids.shape, table.shape[1]), dtype=table.dtype, device=table.device)
    if flat.shape[0] == 0:
        return out
    native_ops.minimax_m31_pre_glue_embed(flat, table, out.view(-1, table.shape[1]))
    _taken(_OPS[1])
    return out

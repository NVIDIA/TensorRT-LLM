# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host side of the MiniMax-M3 decode embedding + first-layer RMSNorm (m3_embedding_firstnorm_kernel.py): H 6144,
1..8 rows (or up to the caller's ``max_rows``; one CTA per row), into caller-owned buffers.

Compiled on the first call per (rows, id dtype, table shape, PDL), which must happen outside CUDA-graph capture
(:class:`DecodeEmbedding` compiles at construction).
"""

import sys
import threading
from typing import Dict, Tuple, cast

import cuda.bindings.driver as cuda_driver  # noqa: F401 — used by the bound family implementation
import cutlass.cute as cute  # noqa: F401 — used by the bound family implementation
import torch
from cutlass.cute.runtime import from_dlpack as from_dlpack

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.embedding import (
    decode_embedding as _embedding_shared,
)

from ...kernels.embedding_firstnorm.m3_embedding_firstnorm_kernel import (  # noqa: F401
    m3_embed_norm as _m3_embed_norm_jit,
)

HIDDEN = 6144  # capacity: fixed: the checkpoint's hidden size
# The rows a call takes unless the caller passes its own cap (``max_rows``): the TP4 / TP8 targets' decode steps. The
# TP2 target passes 32 (its decode layer's 1..8 rows and the batch-4 / batch-8 plans' 9..32).
MAX_ROWS = 8  # capacity: fixed: the kernel's built rows (decode steps)

_lock = threading.Lock()
_compiled: Dict[tuple, object] = {}


def arg(tensor):
    return _embedding_shared.arg(_EMBED_TARGET, tensor)


def _check(ids, table, weight, raw, out, max_rows: int = MAX_ROWS) -> None:
    rows = ids.shape[0] if ids.dim() == 1 else 0
    if not (
        1 <= rows <= max_rows
        and ids.dtype in (torch.int32, torch.int64)
        and ids.is_contiguous()
        and table.dtype == torch.bfloat16
        and table.dim() == 2
        and table.shape[1] == HIDDEN
        and table.is_contiguous()
        and weight.dtype == torch.bfloat16
        and tuple(weight.shape) == (HIDDEN,)
        and all(
            t.dtype == torch.bfloat16 and tuple(t.shape) == (rows, HIDDEN) and t.is_contiguous()
            for t in (raw, out)
        )
    ):
        raise ValueError(
            f"m3_embed_norm: expects ids int32/int64 [1..{max_rows}], a contiguous bf16 table [V, 6144], bf16 weight "
            "[6144] and contiguous bf16 raw / out [rows, 6144]"
        )


def _compile(ids, table, weight, eps, raw, out, use_pdl: bool):
    return _embedding_shared._compile(_EMBED_TARGET, ids, table, weight, eps, raw, out, use_pdl)


def m3_embed_norm(
    ids: torch.Tensor,
    table: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    raw: torch.Tensor,
    out: torch.Tensor,
    use_pdl: bool = True,
    max_rows: int = MAX_ROWS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Write ``table[ids]`` into ``raw`` (a zero row for an id outside ``[0, V)``) and its RMSNorm with ``weight`` /
    ``eps`` into ``out``; returns ``(out, raw)``. ``max_rows``: the most rows the caller's steps embed here."""
    return _embedding_shared.m3_embed_norm(
        _target(max_rows), ids, table, weight, eps, raw, out, use_pdl
    )


class DecodeEmbedding:
    """Caller-owned buffers of one (rows, id dtype) decode embedding: ``raw`` (the gathered rows, the first residual)
    and ``output`` (their RMSNorm), over ``table`` and the first layer's plain (non-Gemma) input norm ``weight`` /
    ``eps``. Built (and compiled) before CUDA-graph capture; ``rows`` at most ``max_rows``."""

    def __init__(self, table, weight, eps, rows, id_dtype, use_pdl=True, max_rows=MAX_ROWS):
        self._target = _target(max_rows)
        _embedding_shared.init_decode_embedding(
            self, self._target, table, weight, eps, rows, id_dtype, use_pdl
        )

    def __call__(self, ids):
        return _embedding_shared.call_decode_embedding(self, self._target, ids)


class _RowCap:
    """This module's state (its one compile cache and lock) with a caller's row cap, as ``_embedding_shared`` reads
    it: ``MAX_ROWS``, ``_check`` and ``m3_embed_norm`` take the cap, everything else is the module's."""

    def __init__(self, max_rows: int):
        self.MAX_ROWS = max_rows

    def __getattr__(self, name):
        return getattr(_EMBED_TARGET, name)

    def _check(self, ids, table, weight, raw, out) -> None:
        _check(ids, table, weight, raw, out, self.MAX_ROWS)

    def m3_embed_norm(self, ids, table, weight, eps, raw, out, use_pdl=True):
        return m3_embed_norm(ids, table, weight, eps, raw, out, use_pdl, self.MAX_ROWS)


_ROW_CAPS: Dict[int, _RowCap] = {}


def _target(max_rows: int) -> _embedding_shared.EmbeddingTarget:
    """The state a call with ``max_rows`` binds: this module itself at the default cap."""
    if max_rows == MAX_ROWS:
        return _EMBED_TARGET
    if max_rows not in _ROW_CAPS:
        _ROW_CAPS[max_rows] = _RowCap(max_rows)
    return cast(_embedding_shared.EmbeddingTarget, _ROW_CAPS[max_rows])


_EMBED_TARGET = cast(_embedding_shared.EmbeddingTarget, sys.modules[__name__])

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Vocab-parallel head, step 3 of 3: every rank's logits rows of every vocab shard, through the epilogue.

After ``lm_head_gather`` and the GEMM, rank ``r``'s Y region holds the logits of all ``tp``
ranks' rows for vocab shard ``r`` (``[tp * slot_rows][Vs]`` BF16). The push exchange: CTA
``(c, j)`` pushes chunk ``c`` of Y's row block ``j`` (rank ``j``'s rows) into slot ``me`` of
rank ``j``'s Z region with posted NVLink stores and a flag, then waits for its incoming
chunk ``c`` from source ``j`` (its own block is read from the local Y) and writes this
rank's ``rows`` full-vocab rows, columns ``[j*Vs, (j+1)*Vs)``, through ``lut`` -- the
production epilogue evaluated on all 65,536 BF16 values (FP32 out) -- or as raw BF16 when
``lut`` is None.

A collective, launched once per round on every rank, after the round's gather and GEMM.
"""

from __future__ import annotations

import ctypes
from types import SimpleNamespace
from typing import Optional

import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, OpWrapper

from .lm_head_gather import CELLS


class LmHeadExchange(OpWrapper):
    """Fill ``out[:rows]`` (this rank's rows, full vocabulary) from every rank's Y; returns ``out``."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = CELLS

    note = """
    Metadata consumed: none. ``_lm_head/lm_head_vp.cu`` ``lmvp_push_kernel`` (``push_chunks``
    x ``tp`` CTAs of 512, co-resident: each stores and flags before it waits), launched
    without PDL. Every flag store is preceded by ``bar.sync`` + ``fence.acq_rel.sys`` and
    every remote read follows an ``ld.acquire.sys`` of its flag (the NVLinkOneSided combine
    pattern); epochs in the workspace header keep successive rounds apart. ``workspace`` as
    for ``lm_head_gather``, plus ``y_off``, ``z_off``, ``vocab_per_rank``, ``push_chunks``.

    Numerics: a copy, then ``lut[bits]`` per element: the epilogue's exact value for every
    BF16 input (bitwise the elementwise epilogue the table was built from).
    """

    def __call__(
        self,
        out: torch.Tensor,
        lut: Optional[torch.Tensor],
        rows: int,
        slot_rows: int,
        workspace: SimpleNamespace,
    ) -> torch.Tensor:
        lib = workspace.lib
        p = lib.PushArgs()
        p.ws0, p.ws_stride = workspace.ws0, workspace.ws_stride
        p.y_off, p.z_off = workspace.y_off, workspace.z_off
        p.out, p.out_ld = out.data_ptr(), out.stride(0)
        p.lut = lut.data_ptr() if lut is not None else None
        p.S, p.Vs, p.tp, p.me, p.rows = (
            slot_rows,
            workspace.vocab_per_rank,
            workspace.tp,
            workspace.me,
            rows,
        )
        p.out_mode = 0 if lut is not None else 1
        p.nchunk, p.pad, p.timeout = workspace.push_chunks, 0, workspace.timeout
        rc = lib.lib.dep8_lmvp_push(
            ctypes.byref(p), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        )
        if rc != 0:
            raise RuntimeError(f"[musespark_open] dep8 lm_head_exchange: launch failed ({rc})")
        return out

    def reference(
        self,
        out: torch.Tensor,
        lut: Optional[torch.Tensor],
        rows: int,
        slot_rows: int,
        workspace: SimpleNamespace,
    ) -> torch.Tensor:
        """A collective: given ``workspace.y_by_rank`` (every rank's Y in rank order), this rank's
        rows of each shard side by side, through ``lut`` when given."""
        me = workspace.me
        blocks = [y[me * slot_rows : me * slot_rows + rows] for y in workspace.y_by_rank]
        logits = torch.cat(blocks, dim=1)
        if lut is None:
            return logits
        return lut[logits.contiguous().view(torch.int16).long() & 0xFFFF]

    def is_valid(
        self,
        out: torch.Tensor,
        lut: Optional[torch.Tensor],
        rows: int,
        slot_rows: int,
        workspace: SimpleNamespace,
    ) -> None:
        if lut is not None and (lut.dtype != torch.float32 or lut.numel() != 65536):
            raise ValueError("lut must hold 65,536 FP32 values")
        if out.dtype != (torch.float32 if lut is not None else torch.bfloat16):
            raise ValueError(f"out dtype {out.dtype} does not match the output mode")
        if out.stride(-1) != 1 or out.shape[-1] != workspace.tp * workspace.vocab_per_rank:
            raise ValueError("out must be [rows, vocab] with unit inner stride")
        if not 0 <= rows <= slot_rows:
            raise ValueError(f"rows {rows} outside 0..{slot_rows}")


lm_head_exchange = LmHeadExchange()

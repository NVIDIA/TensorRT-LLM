# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Quantize the latent columns of a GB300 DEP sparse MLA prefill query."""

import torch
import triton
import triton.language as tl


@triton.jit
def _fill_latent_fp8(dst, src, q_pe, token_stride, head_stride, dim_stride, ROWS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    offsets = row[:, None] * 576 + tl.arange(0, 512)[None, :]
    value = tl.load(src + offsets, mask=(row % 128 < 96)[:, None], other=0.0)
    value = tl.clamp(value.to(tl.float32), -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL)
    tl.store(dst + offsets, value.to(tl.float8e4nv))
    if q_pe is not None:
        head = row % 128
        dims = tl.arange(0, 64)
        base = (row // 128) * token_stride + head * head_stride
        pos = base[:, None] + dims[None, :] * dim_stride
        pe = tl.load(q_pe + pos, mask=(head < 96)[:, None], other=0.0)
        tl.store(src + row[:, None] * 576 + 512 + dims[None, :], pe)


def fill_latent_fp8(dst: torch.Tensor, src: torch.Tensor) -> None:
    if src.shape[0]:
        rows = 16
        _fill_latent_fp8[(src.shape[0] * 128 // rows,)](dst, src, None, 0, 0, 0, ROWS=rows)


def fill_latent_fp8_and_pad_pe(dst: torch.Tensor, src: torch.Tensor, q_pe: torch.Tensor) -> None:
    rows = 8
    _fill_latent_fp8[(src.shape[0] * 128 // rows,)](dst, src, q_pe, *q_pe.stride(), ROWS=rows)

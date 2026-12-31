# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark drafter layer's attention front on this target: the q | k | v projection with the q / k norm + RoPE +
K / V append in its epilogue (`DFlashWorker.enable_fused_qkv_norm_rope_append`) and the block's windowed attention as
one split-KV launch (`DFlashWorker.enable_block_attention`).

When both are installed, the block attention's decode takes its pre-wait form on a call whose query the epilogue
GEMV has just written (ops/attention/m3_draft_swa_decode, `prewait`): that GEMV is the decode's predecessor, writes
only the query and the block's K / V, and releases its dependents only after its own grid wait. The epilogue records
the query it wrote (its address and row count, host only), and the attention compares its query with that record, so
the decision is the same on every rank and in every graph capture.
"""

from __future__ import annotations

from typing import Optional, Tuple

from ..ops.dspark.dspark_qkv_epilogue import qkv_norm_rope_append
from .mxdraft import _epi_log_once
from .ops.attention import m3_draft_swa_decode as _swa


class _QueryMark:
    """The (data_ptr, rows) of the query the last epilogue call wrote, taken by the next block attention."""

    def __init__(self):
        self.q: Optional[Tuple[int, int]] = None

    def take(self, q) -> bool:
        mark, self.q = self.q, None
        return mark is not None and mark == (q.data_ptr(), int(q.shape[0]))


def _marked_qkv(mark: _QueryMark):
    def qkv(*args):
        out = qkv_norm_rope_append(*args)
        mark.q = (out[1].data_ptr(), int(out[1].shape[0])) if out is not None else None
        if out is not None:
            _epi_log_once("drafter qkv GEMV runs the q / k norm + RoPE + K / V append")
        return out

    return qkv


def _block_attention(mark: Optional[_QueryMark]):
    def attention(
        q,
        layer_cache,
        block_tables,
        seq_lens,
        out,
        block_size,
        num_heads,
        scale,
        window_size,
        causal,
    ):
        """The block's windowed attention in one split-KV launch (`q` / `out` [B * blk, H, D] as 2-D rows), or
        False (the trtllm-gen decode and the later-key merge run)."""
        prewait = mark.take(q) if mark is not None else False
        window_left, window_right = window_size
        if (
            window_left < 0
            or q.dim() != 3
            or q.stride(2) != 1
            or q.stride(1) != q.shape[2]
            or out.dim() != 3
            or not out.is_contiguous()
        ):
            return False
        return _swa.m3_draft_swa_decode(
            q.flatten(1),
            layer_cache,
            block_tables,
            seq_lens,
            out.view(out.shape[0], -1),
            block_size,
            num_heads,
            scale,
            window_left,
            window_right,
            causal,
            prewait=prewait,
        )

    return attention

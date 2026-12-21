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

from tensorrt_llm.logger import logger

from ..ops.dspark.dspark_qkv_epilogue import qkv_norm_rope_append, route_mx_qk_norm_rope
from .dspark_s4 import MAX_FAST_BATCH
from .mxdraft import _epi_log_once
from .ops.attention import m3_draft_swa_decode as _swa
from .ops.mx_gemv import op as _gemv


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


def install(worker, draft_model, block_size: int) -> dict:
    """Install both drafter hooks on `worker` for `draft_model` at load (after `route_mx_linears`), and reserve
    the attention's workspace for up to MAX_FAST_BATCH requests of `block_size` rows. Returns what was installed:
    `qkv_layers` (drafter layers whose qkv projection takes the epilogue), `block_attention` and `prewait`."""
    n_qk = route_mx_qk_norm_rope(draft_model, _gemv)
    mark = _QueryMark() if n_qk else None
    qk_on = bool(n_qk) and worker.enable_fused_qkv_norm_rope_append(draft_model, _marked_qkv(mark))
    if not qk_on:
        mark = None
    attn = worker.enable_block_attention(draft_model, _block_attention(mark))
    layers = list(getattr(getattr(draft_model, "model", None), "layers", []) or [])
    if attn and layers and block_size > 0:
        window_left = draft_model._resolve_block_attention(0)[1][0]
        device = next(draft_model.parameters()).device
        _swa.reserve(layers[0].self_attn.num_heads, block_size, window_left, MAX_FAST_BATCH, device)
    rank = getattr(getattr(worker, "mapping", None), "tp_rank", None)
    logger.info(
        f"M3.1 DSpark: drafter qkv GEMV + q / k norm + RoPE + K / V append "
        f"{f'on {n_qk} layers' if qk_on else 'off'}; split-KV block attention {'on' if attn else 'off'}"
        f"{' (pre-wait decode after the qkv epilogue)' if attn and qk_on else ''} on rank {rank}"
    )
    return {
        "qkv_layers": n_qk if qk_on else 0,
        "block_attention": bool(attn),
        "prewait": bool(attn and qk_on),
    }


__all__ = ["install"]

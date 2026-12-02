# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Kept separate: differs from the M3.1 TP4 op in the kernel module it runs (this ModelCore's TP8
# ``kernels/m3_fullctx_decode``, compiled for 8 query heads over one KV head per rank, where TP4 runs the family's
# 16-head module) and in its cells; one module taking the head count from q would merge them, a kernel change.
"""A dense layer's decode attention on its prebuilt PrimTS full-context plan (``kernels/m3_fullctx_decode``), with the
split-KV merge's MXFP8 copy of the output for the o_proj: the decode step of ``DecodeTarget._fullctx_decode`` after
the fused norm + RoPE wrote the FP8 q and stored the step's new K / V rows into the layer's paged pool."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.paged_cache import (
    fp8_e4m3_saturate,
)
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ....kernels import m3_report
from ....ops.attention.m31_dense_decode import dense_attention_reference, gather_paged_kv
from ...kernels import m3_fullctx_decode as kernel
from ...kernels.triton_sparse_decode import MERGE_MXFP8, MERGE_MXFP8_MIN_TOKENS

__all__ = ["MXFP8_PATH", "PATH", "m3_dense_fullctx_decode"]

HEADS = kernel.HEADS
KV_HEADS = kernel.KV_HEADS
HEAD_DIM = kernel.HEAD_DIM
#: The engagement lines (the target's ``FULLCTX_DECODE.path`` and ``FULLCTX_DECODE_MXFP8_PATH``).
PATH = "m3_fullctx_decode"
MXFP8_PATH = "m3_fullctx_merge_mxfp8"


def emits(rows: int, num_tokens: int, emit_mxfp8: bool) -> bool:
    """Whether the merge writes the MXFP8 copy: a merge op that takes it (``emit_mxfp8``, decided at load), an output
    of exactly the step's rows (no padding rows past them) and ``MERGE_MXFP8``'s row range."""
    return (
        emit_mxfp8
        and rows == num_tokens
        and MERGE_MXFP8_MIN_TOKENS <= num_tokens <= MERGE_MXFP8.MAX_ROWS
    )


class M3DenseFullctxDecode(OpWrapper):
    """``(output, mxfp8)``: ``output`` the BF16 [rows, heads * head_dim] decode attention of the step's
    ``num_tokens`` query rows (each attends its request's full causal context in the FP8 pool; rows past
    ``num_tokens``, a padded step's, are left as allocated); ``mxfp8`` the merge's (E4M3 [num_tokens, heads *
    head_dim], 128x4-swizzled UE8M0 scales) copy of those rows for the o_proj when it wrote one, else None. The
    target publishes the copy to ``m3_prequant.SLOT`` itself.

    ``q`` is the fused norm + RoPE kernel's FP8 q [rows, heads * head_dim]; ``plan`` the PrimTS plan prebuilt for the
    step's (query rows per request, requests) (``kernel.plan_for``, looked up at load); ``emit_mxfp8`` whether the
    loaded merge op takes the hand-off buffers (``kernel.emits_mxfp8()``, at load). The MXFP8 buffers are the
    ``MERGE_MXFP8`` ones the sparse layers' merge shares (fixed addresses).
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="hand-off: one request decoding one row (no speculation) over a long-context (165k) cache",
            spec=dict(kv_lens=(165522,), qlen=1, pad=0, emit=True),
        ),
        Cell(
            why="hand-off: two requests, one row each, at unequal lengths (165k, 4.1k)",
            spec=dict(kv_lens=(165522, 4097), qlen=1, pad=0, emit=True),
        ),
        Cell(
            why="hand-off: one request verifying 1 + 3 rows over a short (4.1k) cache: most splits are empty",
            spec=dict(kv_lens=(4104,), qlen=4, pad=0, emit=True),
        ),
        Cell(
            why="hand-off: two requests verifying 1 + 3 rows at unequal lengths (165k, 120k)",
            spec=dict(kv_lens=(165525, 120011), qlen=4, pad=0, emit=True),
        ),
        Cell(
            why="no hand-off: one request's row in a 2-row padded batch (the output has rows past the step's)",
            spec=dict(kv_lens=(4097,), qlen=1, pad=1, emit=True),
        ),
        Cell(
            why="no hand-off: a merge op without the MXFP8 outputs, two requests decoding one row each",
            spec=dict(kv_lens=(165522, 120008), qlen=1, pad=0, emit=False),
        ),
    )

    note = """
    The attention: the PrimTS split-KV decode at the target's pinned recipe and the BF16 merge (the family
    `m3_fullctx_decode` entry's kernels and arithmetic: E4M3 q and K/V, P quantized to E4M3 per split, fp32
    accumulation), held to its fp32 reference within the FP8-KV band of the in-tree dense decode test. The MXFP8 copy
    is the merge's quantization of the BF16 rows it wrote, bit for bit `torch.ops.trtllm.mxfp8_quantize(rows, True)`
    (the o_proj's quantize it replaces): the test holds it to that, bitwise.
    """

    def __call__(
        self,
        q: torch.Tensor,
        kv_cache_manager,
        layer_idx: int,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        sm_scale: float,
        num_tokens: int,
        plan,
        emit_mxfp8: bool,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        pool, subpages = kv_cache_manager.get_kv_subpage_pool(layer_idx, "HND")
        output = q.new_empty((q.shape[0], HEADS * HEAD_DIM), dtype=torch.bfloat16)
        k_pages, v_pages = kernel.kv_page_views(pool, subpages)
        mxfp8 = None
        if emits(int(output.shape[0]), num_tokens, emit_mxfp8):
            mxfp8 = MERGE_MXFP8.buffers(output.shape[1], output.device)
        emitted = plan.run(
            fp8_e4m3_saturate(q[:num_tokens].reshape(num_tokens, HEADS, HEAD_DIM)),
            k_pages,
            v_pages,
            block_table,
            seq_lens,
            sm_scale,
            output[:num_tokens],
            mxfp8=mxfp8,
        )
        copy = None
        if emitted:
            copy = (mxfp8[0][:num_tokens], mxfp8[1])
            m3_report.taken(MXFP8_PATH, num_tokens)
        m3_report.taken(PATH, num_tokens)
        return output, copy

    def reference(
        self,
        q: torch.Tensor,
        kv_cache_manager,
        layer_idx: int,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        sm_scale: float,
        num_tokens: int,
        plan,
        emit_mxfp8: bool,
    ) -> Tuple[torch.Tensor, bool]:
        """(fp32 attention of the ``num_tokens`` rows [num_tokens, heads * head_dim], q rounded to E4M3 first as the
        kernel runs it; whether the merge writes the MXFP8 copy). The copy's values are the quantization of the op's
        own BF16 rows, which the test holds to the stock quantize."""
        rows = int(q.shape[0])
        qlen = num_tokens // int(seq_lens.shape[0])
        keys, values = gather_paged_kv(kv_cache_manager, layer_idx, block_table, seq_lens)
        out = dense_attention_reference(
            fp8_e4m3_saturate(q[:num_tokens].reshape(num_tokens, HEADS, HEAD_DIM)),
            keys,
            values,
            seq_lens,
            qlen,
            sm_scale,
        )
        return out.reshape(num_tokens, HEADS * HEAD_DIM), emits(rows, num_tokens, emit_mxfp8)

    def is_valid(
        self,
        q: torch.Tensor,
        kv_cache_manager,
        layer_idx: int,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        sm_scale: float,
        num_tokens: int,
        plan,
        emit_mxfp8: bool,
    ) -> None:
        pool, _ = kv_cache_manager.get_kv_subpage_pool(layer_idx, "HND")
        assert pool.dtype == torch.float8_e4m3fn, "an FP8 E4M3 pool"
        assert tuple(pool.shape[1:]) == (KV_HEADS, kernel.PAGE, HEAD_DIM), (
            "the TP8 dense-layer pool geometry"
        )
        assert q.dtype == torch.float8_e4m3fn and q.dim() == 2, (
            "the FP8 q rows [rows, heads * head_dim]"
        )
        assert q.shape[1] == HEADS * HEAD_DIM, "8 query heads of 128 per rank"
        assert int(q.shape[0]) >= num_tokens, "q holds every row of the step"
        assert (plan.qlen, plan.nreq) == (
            num_tokens // max(int(seq_lens.shape[0]), 1),
            int(seq_lens.shape[0]),
        ), "the plan was built for another (query rows per request, requests)"
        assert num_tokens == plan.qlen * plan.nreq, "num_tokens covers exactly the batch"
        assert int(block_table.shape[0]) == int(seq_lens.shape[0]), (
            "one block-table row per request"
        )
        if torch.cuda.is_current_stream_capturing():
            return  # the length checks read the device: eager calls only
        assert bool((seq_lens >= plan.qlen).all()), "a request shorter than its query rows"
        assert bool((seq_lens <= plan.max_kv_len).all()), "a request longer than the plan capacity"


m3_dense_fullctx_decode = M3DenseFullctxDecode()

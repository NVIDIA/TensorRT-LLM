# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DFly2 causal block-attention + read-only target-history online-softmax LSE merge.

Implements the dual-source absorbed MLA attention step of Hy4-Flash's 5 bundled DFly2 draft
layers (``model.dfly_layers.0..4`` paired with target sparse layers ``[25, 29, 33, 37, 41]``):

1. The caller first attends each draft block's ``R = B * block_width`` absorbed queries
   (``block_width = 6``: anchor + 5 drafts) against the target sparse layer's read-only paged
   KV cache via ``ops/attention/flashinfer_sparse_mla`` with ``return_lse=True`` (always
   ``return_lse_base="base2"``), obtaining ``hist_out`` (BF16 ``[R, H, 512]``) and base-2
   ``hist_lse`` (FP32 ``[R, H]``).
2. This op computes the ``block_width x block_width`` causal within-block absorbed MLA
   attention over the draft layer's own newly projected latent KV (``block_kv [R, 576]``,
   which is never written into the target's KV cache) and merges it with ``(hist_out, hist_lse)``
   and optional per-head FP32 learnable ``sinks`` via exact FP32 online softmax in one fused
   Triton kernel launch (tier 5).

Both sink placement conventions are supported without double-counting:

- Pass ``sinks=None`` to ``flashinfer_sparse_mla`` and pass ``sinks=sink_fp32`` here:
  ``sinks`` is folded once into the combined softmax denominator.
- Pass ``sinks=sink_fp32`` to ``flashinfer_sparse_mla`` and pass ``sinks=None`` here:
  ``hist_out`` and ``hist_lse`` already incorporate ``sinks``, so no second sink is added.

Origin: newly written Tier 5 Triton kernel matching the dual-source causal-block + sink MLA
semantics of AngelSpec ``angelspec/models/draft/hy4_mla.py`` and SGLang
``sglang/srt/speculative/dfly_utils.py`` without mutating the target KV cache.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

#: Hy4-Flash DFly2 MLA latent geometry and block size.
QK_NOPE_HEAD_DIM = 192
KV_LORA_RANK = 512
QK_ROPE_HEAD_DIM = 64
QK_HEAD_DIM = QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM  # 256
KV_HEAD_DIM = KV_LORA_RANK + QK_ROPE_HEAD_DIM  # 576
DEFAULT_SOFTMAX_SCALE = QK_HEAD_DIM**-0.5  # 0.0625
DEFAULT_BLOCK_WIDTH = 6  # anchor + 5 drafts

_LN2 = math.log(2.0)


@triton.jit
def _dfly_block_attn_merge_kernel(
    q_ptr,
    kv_ptr,
    ho_ptr,
    lse_ptr,
    sinks_ptr,
    out_ptr,
    stride_q_r,
    stride_q_h,
    stride_kv_r,
    stride_ho_r,
    stride_ho_h,
    stride_lse_r,
    stride_lse_h,
    stride_out_r,
    stride_out_h,
    softmax_scale,
    BLOCK_WIDTH: tl.constexpr,
    KV_LORA_RANK: tl.constexpr,
    QK_ROPE_HEAD_DIM: tl.constexpr,
    HAS_SINKS: tl.constexpr,
):
    """One CTA per ``(row, head)``: causal within-block MLA merged with base-2 history LSE."""
    row_i32 = tl.program_id(0)
    row = row_i32.to(tl.int64)
    head = tl.program_id(1).to(tl.int64)

    offs_v = tl.arange(0, KV_LORA_RANK)
    offs_pe = tl.arange(0, QK_ROPE_HEAD_DIM)

    # Load query [512 absorbed nope | 64 rope] once into FP32 registers.
    q_base = q_ptr + row * stride_q_r + head * stride_q_h
    q_nope = tl.load(q_base + offs_v).to(tl.float32)
    q_pe = tl.load(q_base + KV_LORA_RANK + offs_pe).to(tl.float32)

    # Load base-2 history LSE from FlashinferSparseMla and convert to natural log.
    # -inf encodes an empty history row (no prior KV tokens); test `< -FLT_MAX` rather than
    # `> -FLT_MAX` so NaN in hist_lse propagates loudly instead of silently dropping history.
    hist_lse_b2 = tl.load(lse_ptr + row * stride_lse_r + head * stride_lse_h).to(tl.float32)
    is_empty_hist = hist_lse_b2 < -3.402823e38
    m = tl.where(is_empty_hist, -3.4028235e38, hist_lse_b2 * 0.6931471805599453)
    denom = tl.where(is_empty_hist, 0.0, 1.0)

    # Load history attention output [512] into the FP32 online-softmax accumulator.
    ho_base = ho_ptr + row * stride_ho_r + head * stride_ho_h
    ho = tl.load(ho_base + offs_v).to(tl.float32)
    acc = tl.where(is_empty_hist, 0.0, ho)

    # Causal within-block attention over draft keys j = 0 .. pos_in_block.
    pos_in_block = row_i32 % BLOCK_WIDTH
    block_start = row - pos_in_block.to(tl.int64)

    for j in range(0, pos_in_block + 1):
        kv_base = kv_ptr + (block_start + j) * stride_kv_r
        k_nope = tl.load(kv_base + offs_v).to(tl.float32)
        k_pe = tl.load(kv_base + KV_LORA_RANK + offs_pe).to(tl.float32)

        score = (tl.sum(q_nope * k_nope, axis=0) + tl.sum(q_pe * k_pe, axis=0)) * softmax_scale
        m_new = tl.maximum(m, score)
        alpha = tl.where(denom > 0.0, libdevice.exp(m - m_new), 0.0)
        beta = libdevice.exp(score - m_new)
        acc = acc * alpha + k_nope * beta
        denom = denom * alpha + beta
        m = m_new

    if HAS_SINKS:
        sink_logit = tl.load(sinks_ptr + head).to(tl.float32)
        m_new = tl.maximum(m, sink_logit)
        alpha = libdevice.exp(m - m_new)
        beta_sink = libdevice.exp(sink_logit - m_new)
        acc = acc * alpha
        denom = denom * alpha + beta_sink

    out_val = (acc / denom).to(tl.bfloat16)
    out_base = out_ptr + row * stride_out_r + head * stride_out_h
    tl.store(out_base + offs_v, out_val)


class DflyBlockAttnMerge(OpWrapper):
    """Online-softmax merge of read-only history sparse-MLA output and causal draft-block MLA.

    Inputs:
    - ``query``: BF16 ``[R, H, 576]`` (``R = B * block_width``, last dim contiguous), absorbed
      draft query ``[q_absorbed (512) | q_pe (64)]``.
    - ``block_kv``: BF16 ``[R, 576]`` (last dim contiguous), draft block latent KV
      ``[c_kv (512) | k_pe (64)]`` where rows ``[b * W, (b + 1) * W)`` belong to request ``b``.
    - ``hist_out``: BF16 ``[R, H, 512]`` (last dim contiguous), history attention output from
      ``flashinfer_sparse_mla(..., return_lse=True)``.
    - ``hist_lse``: FP32 ``[R, H]``, **base-2** history LSE from ``flashinfer_sparse_mla``
      (``return_lse_base="base2"``). ``-inf`` is also handled cleanly for empty-history rows.
    - ``sinks``: optional FP32 ``[H]`` (contiguous) learnable sink logits. Pass ``None`` if no
      sinks are used or if ``sinks`` were already folded into ``hist_out``/``hist_lse``.
    - ``softmax_scale``: float logit scale (default ``256**-0.5 = 0.0625``).
    - ``block_width``: int tokens per draft block (default ``6`` = anchor + 5 drafts).
    - ``out``: optional pre-allocated BF16 ``[R, H, 512]`` (last dim contiguous) written in-place
      for CUDA-graph capture; may safely alias ``hist_out`` (each CTA reads ``hist_out[r, h]``
      before writing ``out[r, h]``).

    Returns BF16 ``[R, H, 512]`` merged latent attention output.
    """

    ARCHS: frozenset[Arch] = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="tep8 smallest captured batch: B=1 (R=6), H=4, W=6, sinks",
            spec=dict(batch_size=1, heads=4, block_width=6, sinks=True),
        ),
        Cell(
            why="tep8 max captured batch: B=64 (R=384), H=4, W=6, sinks",
            spec=dict(batch_size=64, heads=4, block_width=6, sinks=True),
        ),
        Cell(
            why="tp4/tep4 smallest captured batch: B=1 (R=6), H=8, W=6, sinks, prealloc",
            spec=dict(batch_size=1, heads=8, block_width=6, sinks=True, prealloc=True),
        ),
        Cell(
            why="tp4/tep4 mid batch in-place out=hist_out: B=8 (R=48), H=8, W=6, sinks",
            spec=dict(batch_size=8, heads=8, block_width=6, sinks=True, inplace=True),
        ),
        Cell(
            why="tp4/tep4 max captured batch: B=64 (R=384), H=8, W=6, sinks, prealloc",
            spec=dict(batch_size=64, heads=8, block_width=6, sinks=True, prealloc=True),
        ),
        Cell(
            why="tep2 smallest captured batch: B=1 (R=6), H=16, W=6, sinks",
            spec=dict(batch_size=1, heads=16, block_width=6, sinks=True),
        ),
        Cell(
            why="tep2 max captured batch without extra sinks (sinks=None): B=64 (R=384), H=16, W=6",
            spec=dict(batch_size=64, heads=16, block_width=6, sinks=False),
        ),
        Cell(
            why="dep4 smallest captured batch: B=1 (R=6), H=32, W=6, sinks",
            spec=dict(batch_size=1, heads=32, block_width=6, sinks=True),
        ),
        Cell(
            why="dep4 mid batch strided row views (padded buffer slice): B=24 (R=144), H=32, W=6",
            spec=dict(batch_size=24, heads=32, block_width=6, sinks=True, strided_outer=True),
        ),
        Cell(
            why="dep4 envelope maximum: B=64 (R=384), H=32, W=6, sinks, prealloc",
            spec=dict(batch_size=64, heads=32, block_width=6, sinks=True, prealloc=True),
        ),
        Cell(
            why="extreme LSE + sink regimes (hist-dom, blk-dom, large sinks, -inf empty hist): B=4, H=8",
            spec=dict(batch_size=4, heads=8, block_width=6, sinks=True, extreme_lse=True),
        ),
        Cell(
            why="non-default softmax_scale verification: B=4 (R=24), H=16, W=6, scale=0.125",
            spec=dict(batch_size=4, heads=16, block_width=6, sinks=True, softmax_scale=0.125),
        ),
    )

    note = """
    Sourcing: Tier 5 fused Triton kernel (``_dfly_block_attn_merge_kernel``) JIT-compiled for
    SM_103. Searched in-tree ``torch.ops.trtllm``, the ModelingV2 catalog, FlashInfer, and
    SGLang/AngelSpec before writing: no engine op or FlashInfer kernel fuses causal 6x6
    within-block absorbed MLA with base-2 history LSE merge and learnable sinks (FlashInfer's
    ``cascade.merge_state`` only combines precomputed partial outputs and would still require
    a multi-launch PyTorch composition for the 6x6 block attention and sink fold). A single
    Triton launch eliminates ~15 tiny PyTorch launches per DFly2 layer inside the decode CUDA
    graph and keeps the 6.9 KB ``block_kv`` slice L1-resident across all local heads.

    Contract with ``FlashinferSparseMla``: ``hist_lse`` is always base-2
    (``return_lse=True, return_lse_base="base2"``). Callers ensure ``lengths >= 1`` with packed
    indices (no ``-1`` inside the active prefix) including on CUDA-graph padded rows when
    producing ``(hist_out, hist_lse)``.

    Numerics (measured on SM_103 / NVIDIA GB300):
    - Standalone across all 12 ``CELLS`` vs exact IEEE FP32 ``reference``: min cosine 1.000000,
      max rel RMS 0.000068 (0.017 BF16 ulp), max p99.9 rel abs err 0.000000, max abs err
      0.007812.
    - End-to-end ``flashinfer_sparse_mla`` + ``dfly_block_attn_merge`` vs exact concatenated
      ``[history | causal_block | sink]`` IEEE FP32 attention:
      - BF16 history KV: min cosine 0.999998, max rel RMS 0.002068, max p99.9 rel abs err
        0.006024, max abs err 0.003906.
      - FP8 E4M3 history KV: min cosine 0.999914, max rel RMS 0.013089, max p99.9 rel abs err
        0.028662, max abs err 0.008942.

    Silent failure modes guarded by ``is_valid``:
    - Non-contiguous last dimension (``stride(-1) != 1``) on ``query``, ``block_kv``,
      ``hist_out``, ``out``, or ``sinks`` silently reads/writes wrong strides.
    - ``rows % block_width != 0`` silently computes a truncated last block; ``block_width < 1``
      skips/divides by zero.
    - ``NaN`` or ``+inf`` in ``hist_lse`` or non-finite ``softmax_scale`` poisons online-softmax
      max subtraction to ``NaN``.
    - Passing quantized FP8 ``query`` without dequantizing or BF16 ``hist_lse`` silently degrades
      or corrupts scores/merge weights; wrong trailing dims (not 576/512) or short ``sinks``
      (length < ``heads``) silently read out-of-bounds.

    Index arithmetic: all pointer offsets use 64-bit integer arithmetic (``tl.int64``), avoiding
    int32 overflow past 2^31 elements (at H=32, 576 width: 116,508 rows; Hy4-Flash envelope is
    at most 384 rows = 64 requests x 6 tokens).

    Uncertified: architectures other than SM_103; local head counts outside {4, 8, 16, 32};
    ``block_width != 6``; ``batch_size > 64`` (``rows > 384``); non-BF16 ``query``/``block_kv``/
    ``hist_out`` or non-FP32 ``hist_lse``/``sinks``.
    """

    def __call__(
        self,
        query: torch.Tensor,
        block_kv: torch.Tensor,
        hist_out: torch.Tensor,
        hist_lse: torch.Tensor,
        sinks: torch.Tensor | None = None,
        softmax_scale: float = DEFAULT_SOFTMAX_SCALE,
        block_width: int = DEFAULT_BLOCK_WIDTH,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rows, heads, _ = query.shape
        if out is None:
            out = torch.empty(
                (rows, heads, KV_LORA_RANK), dtype=torch.bfloat16, device=query.device
            )
        if rows == 0:
            return out
        has_sinks = sinks is not None
        sinks_ptr = sinks if has_sinks else hist_lse
        _dfly_block_attn_merge_kernel[(rows, heads)](
            query,
            block_kv,
            hist_out,
            hist_lse,
            sinks_ptr,
            out,
            query.stride(0),
            query.stride(1),
            block_kv.stride(0),
            hist_out.stride(0),
            hist_out.stride(1),
            hist_lse.stride(0),
            hist_lse.stride(1),
            out.stride(0),
            out.stride(1),
            float(softmax_scale),
            BLOCK_WIDTH=block_width,
            KV_LORA_RANK=KV_LORA_RANK,
            QK_ROPE_HEAD_DIM=QK_ROPE_HEAD_DIM,
            HAS_SINKS=has_sinks,
            num_warps=4,
        )
        return out

    def reference(
        self,
        query: torch.Tensor,
        block_kv: torch.Tensor,
        hist_out: torch.Tensor,
        hist_lse: torch.Tensor,
        sinks: torch.Tensor | None = None,
        softmax_scale: float = DEFAULT_SOFTMAX_SCALE,
        block_width: int = DEFAULT_BLOCK_WIDTH,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact IEEE FP32 online-softmax merge reference with one BF16 rounding at the end.

        ``out`` is unused (returns a fresh tensor so caller-provided buffers are not overwritten).
        """
        rows, heads, _ = query.shape
        if rows == 0:
            return torch.empty((0, heads, KV_LORA_RANK), dtype=torch.bfloat16, device=query.device)
        batch_size = rows // block_width
        q = query.float().reshape(batch_size, block_width, heads, KV_HEAD_DIM).transpose(1, 2)
        k = block_kv.float().reshape(batch_size, block_width, KV_HEAD_DIM)
        v = k[..., :KV_LORA_RANK]
        ho = hist_out.float().reshape(batch_size, block_width, heads, KV_LORA_RANK).transpose(1, 2)
        hlse_nat = hist_lse.float().reshape(batch_size, block_width, heads).transpose(1, 2) * _LN2

        with true_fp32_matmul():
            scores = torch.einsum("bhwd,bkd->bhwk", q, k) * float(softmax_scale)
        causal = torch.tril(
            torch.ones((block_width, block_width), dtype=torch.bool, device=query.device)
        )
        scores = scores.masked_fill(~causal[None, None, :, :], float("-inf"))

        parts = [hlse_nat.unsqueeze(-1), scores]
        if sinks is not None:
            sink_col = sinks.float().view(1, heads, 1, 1).expand(batch_size, heads, block_width, 1)
            parts.append(sink_col)
        all_logits = torch.cat(parts, dim=-1)
        probs = torch.softmax(all_logits, dim=-1)

        p_hist = probs[..., 0:1]
        p_blk = probs[..., 1 : 1 + block_width]
        ho_safe = torch.where(torch.isfinite(hlse_nat).unsqueeze(-1), ho, 0.0)
        with true_fp32_matmul():
            blk_out = torch.einsum("bhwk,bkd->bhwd", p_blk, v)
        merged = p_hist * ho_safe + blk_out
        return merged.transpose(1, 2).reshape(rows, heads, KV_LORA_RANK).to(torch.bfloat16)

    def is_valid(
        self,
        query: torch.Tensor,
        block_kv: torch.Tensor,
        hist_out: torch.Tensor,
        hist_lse: torch.Tensor,
        sinks: torch.Tensor | None = None,
        softmax_scale: float = DEFAULT_SOFTMAX_SCALE,
        block_width: int = DEFAULT_BLOCK_WIDTH,
        out: torch.Tensor | None = None,
    ) -> None:
        assert block_width >= 1, f"block_width must be >= 1; got {block_width}"
        assert math.isfinite(float(softmax_scale)), (
            f"softmax_scale must be finite; got {softmax_scale}"
        )
        assert query.dim() == 3 and query.shape[2] == KV_HEAD_DIM, (
            f"query must be [R, H, {KV_HEAD_DIM}]; got {tuple(query.shape)}"
        )
        assert query.dtype == torch.bfloat16, (
            f"query must be bfloat16 (unquantized draft query); got {query.dtype}"
        )
        assert query.stride(-1) == 1, "query last dimension must be contiguous"
        rows, heads, _ = query.shape
        assert rows % block_width == 0, (
            f"rows ({rows}) must be a multiple of block_width ({block_width})"
        )
        assert block_kv.shape == (rows, KV_HEAD_DIM) and block_kv.dtype == torch.bfloat16, (
            f"block_kv must be BF16 [{rows}, {KV_HEAD_DIM}]; got {block_kv.dtype} {tuple(block_kv.shape)}"
        )
        assert block_kv.stride(-1) == 1, "block_kv last dimension must be contiguous"
        assert hist_out.shape == (rows, heads, KV_LORA_RANK) and hist_out.dtype == torch.bfloat16, (
            f"hist_out must be BF16 [{rows}, {heads}, {KV_LORA_RANK}]; "
            f"got {hist_out.dtype} {tuple(hist_out.shape)}"
        )
        assert hist_out.stride(-1) == 1, "hist_out last dimension must be contiguous"
        assert hist_lse.shape == (rows, heads) and hist_lse.dtype == torch.float32, (
            f"hist_lse must be FP32 [{rows}, {heads}]; got {hist_lse.dtype} {tuple(hist_lse.shape)}"
        )
        if sinks is not None:
            assert sinks.dim() == 1 and sinks.shape[0] == heads and sinks.dtype == torch.float32, (
                f"sinks must be 1D FP32 [{heads}]; got {sinks.dtype} {tuple(sinks.shape)}"
            )
            assert sinks.stride(0) == 1, "sinks must be contiguous"
        if out is not None:
            assert out.shape == (rows, heads, KV_LORA_RANK) and out.dtype == torch.bfloat16, (
                f"out must be BF16 [{rows}, {heads}, {KV_LORA_RANK}]; "
                f"got {out.dtype} {tuple(out.shape)}"
            )
            assert out.stride(-1) == 1, "out last dimension must be contiguous"
        if rows > 0:
            # NaN or +inf in hist_lse silently poisons m - m_new -> NaN.
            assert not bool(torch.isnan(hist_lse).any()), "hist_lse contains NaN"
            assert not bool(torch.isposinf(hist_lse).any()), "hist_lse contains +inf"


dfly_block_attn_merge = DflyBlockAttnMerge()

__all__ = [
    "DEFAULT_BLOCK_WIDTH",
    "DEFAULT_SOFTMAX_SCALE",
    "KV_HEAD_DIM",
    "KV_LORA_RANK",
    "QK_HEAD_DIM",
    "QK_NOPE_HEAD_DIM",
    "QK_ROPE_HEAD_DIM",
    "DflyBlockAttnMerge",
    "dfly_block_attn_merge",
]

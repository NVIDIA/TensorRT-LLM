# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 sparse prefill: k2q CSR worklist, generated core into O/LSE partials, packaged combine into the output.

The result matches the packaged `sparse_atten_nvfp4_kv_func`. On calls of at least `C1_MIN_ROWS` rows, a layer with
`msa_sparse_out_mxfp8_sink` also gets o_proj's MXFP8 input from the combine (the bytes of
`mxfp8_quantize(out.view(rows, -1), True)`). The sink contract:

* `sink.m31_c1` is true.
* `sink.m31_c1_skip_bf16(out)` is true when o_proj is the only reader; the combine then skips the BF16 store and LSE.
* The pair is delivered as `sink(out_2d, o_fp8, sf)`, with `bf16_written=False` when the BF16 store was skipped.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa import msa_prefill as _fam_prefill
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.kernels.msa_utils import (
    MSA_REQUIRED_TOPK,
    msa_paged_kv,
    write_msa_phase_kv,
)

from . import core, k2q

__all__ = ["C1_MIN_ROWS", "Dep4ctxMsaPrefillFmha", "c1_pair", "run_nvfp4_sparse_prefill"]

# Below this row count the combine's MXFP8 epilogue costs more than o_proj's own quantize.
C1_MIN_ROWS = 8192


def c1_pair(
    out: torch.Tensor, sink: Optional[Callable]
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Return the (E4M3, swizzled UE8M0) buffers for the combine's MXFP8 copy of `out`, or None if not eligible."""
    if sink is None or not getattr(sink, "m31_c1", False):
        return None
    if (
        out.dtype != torch.bfloat16
        or out.dim() != 3
        or int(out.shape[-1]) != 128
        or not out.is_contiguous()
    ):
        return None
    rows = int(out.shape[0])
    if rows < C1_MIN_ROWS:
        return None
    width = int(out.shape[1]) * int(out.shape[2])
    rows_padded = -(-rows // 128) * 128
    # The combine writes only live rows' scales; padding rows' scales must be zero.
    sf_alloc = torch.empty if rows_padded == rows else torch.zeros
    return (
        torch.empty((rows, width), dtype=torch.uint8, device=out.device),
        sf_alloc((rows_padded * width // 32,), dtype=torch.uint8, device=out.device),
    )


def _combine():
    """Return the packaged combine."""
    parts = _fam_prefill._nvfp4_attention_parts()
    if parts is None:
        raise RuntimeError(
            "MiniMax-M3.1 sparse prefill: the loaded MSA build lacks the NVFP4 sparse forward internals"
        )
    return parts[3]


def _validate_once(
    metadata,
    q,
    k,
    v,
    k_scale,
    v_scale,
    k_global_scale,
    v_global_scale,
    k2q_row_ptr,
    k2q_q_indices,
    schedule,
    topk,
    blk_kv,
    page_table,
    cu_seqlens_q,
    cu_seqlens_k,
    seqused_k,
) -> int:
    """Run the packaged input and schedule validation once per step geometry; returns the KV head count."""
    key = (
        q.device,
        topk,
        int(blk_kv),
        tuple(
            _fam_prefill._tensor_geometry(t)
            for t in (
                q,
                k,
                v,
                k_scale,
                v_scale,
                k_global_scale,
                v_global_scale,
                k2q_row_ptr,
                k2q_q_indices,
                schedule.qsplit_indices,
                schedule.split_counts,
                cu_seqlens_q,
                cu_seqlens_k,
                page_table,
                seqused_k,
            )
        ),
    )
    cached = metadata._msa_nvfp4_attn_validated
    if cached is None or cached[0] != key:
        validate_inputs, validate_schedule, _, _ = _fam_prefill._nvfp4_attention_parts()
        _, head_kv = validate_inputs(
            q,
            k,
            v,
            k_scale,
            v_scale,
            k_global_scale,
            v_global_scale,
            k2q_row_ptr,
            k2q_q_indices,
            topk,
            blk_kv,
            page_table,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_k,
        )
        validate_schedule(schedule, q=q, k2q_q_indices=k2q_q_indices, head_kv=head_kv)
        cached = (key, int(head_kv))
        metadata._msa_nvfp4_attn_validated = cached
    return cached[1]


def run_nvfp4_sparse_prefill(
    q: torch.Tensor,
    k_paged: torch.Tensor,
    v_paged: torch.Tensor,
    scale_buffers: torch.Tensor,
    kv_block_indexes: torch.Tensor,
    metadata,
    *,
    sm_scale: float,
    k_global_scale: torch.Tensor,
    v_global_scale: torch.Tensor,
    num_rows: int,
    out: torch.Tensor,
    mxfp8_sink: Optional[Callable] = None,
) -> None:
    """Sparse attention over the NVFP4 cache for the first `num_rows` context rows, written into BF16 `out`.

    `kv_block_indexes` is the [tokens, KV heads, 16] block selection.
    """
    for name, scale in (("K", k_global_scale), ("V", v_global_scale)):
        if scale.dtype != torch.float32 or scale.numel() != 1 or scale.data_ptr() % 16 != 0:
            raise ValueError(
                f"MiniMax-M3 NVFP4 {name} dequantization scale must be one 16-byte-aligned FP32 value"
            )
    if scale_buffers.shape[:2] != k_paged.shape[:1] + (2,):
        raise ValueError(
            "MiniMax-M3 NVFP4 scale buffers must be [pages, 2, heads, page, D/16]; "
            f"got {tuple(scale_buffers.shape)} for K {tuple(k_paged.shape)}"
        )
    batch = int(getattr(metadata, "_msa_live_batch", 0))
    if not 0 < num_rows <= batch:
        raise ValueError(f"MiniMax-M3 NVFP4 row limit ({num_rows}) must lie in (0, {batch}].")
    max_q_len, max_kv_len, _, total_k_rows = metadata._msa_context_prefix_bounds
    if total_k_rows <= 0:
        raise RuntimeError(
            f"MiniMax-M3 NVFP4 attention covers a context prefix of {num_rows} row(s), but prepare() staged no "
            "bounds for one."
        )
    cu_q = metadata.msa_cu_q_lens[: num_rows + 1]
    cu_kv = metadata.msa_cu_kv_lens[: num_rows + 1]
    topk = int(kv_block_indexes.shape[-1])
    page_size = int(k_paged.shape[2])
    if topk != MSA_REQUIRED_TOPK:
        raise ValueError(f"MiniMax-M3 MSA NVFP4 requires topK={MSA_REQUIRED_TOPK}, got {topk}")
    if out.dtype != torch.bfloat16 or not out.is_contiguous() or tuple(out.shape) != tuple(q.shape):
        raise ValueError(
            f"MiniMax-M3 NVFP4 sparse prefill writes a contiguous BF16 output shaped like q {tuple(q.shape)}; got "
            f"{out.dtype} {tuple(out.shape)}"
        )
    head_kv_cache = int(k_paged.shape[1])
    k2q_row_ptr, k2q_q_indices, schedule = k2q.build(
        kv_block_indexes.permute(1, 0, 2).contiguous(),
        cu_q,
        cu_kv,
        page_size=page_size,
        max_seqlen_k=max_kv_len,
        max_seqlen_q=max_q_len,
        total_rows=total_k_rows,
        qhead_per_kv=int(q.shape[1]) // head_kv_cache,
        metadata=metadata,
    )
    k_data = k_paged.view(torch.uint8)
    v_data = v_paged.view(torch.uint8)
    k_scale = scale_buffers[:, 0].view(torch.uint8)
    v_scale = scale_buffers[:, 1].view(torch.uint8)
    page_table = metadata.msa_block_table[:num_rows]
    seqused_k = metadata.msa_seq_lens_cuda[:num_rows]
    head_kv = _validate_once(
        metadata,
        q,
        k_data,
        v_data,
        k_scale,
        v_scale,
        k_global_scale,
        v_global_scale,
        k2q_row_ptr,
        k2q_q_indices,
        schedule,
        topk,
        page_size,
        page_table,
        cu_q,
        cu_kv,
        seqused_k,
    )
    mxfp8 = c1_pair(out, mxfp8_sink)
    skip_bf16 = mxfp8 is not None and bool(mxfp8_sink.m31_c1_skip_bf16(out))
    total_q, head_q, head_dim = (int(x) for x in q.shape)
    device = q.device
    # Allocated per call: long-prefill partials reach gigabytes that other layers need between attentions.
    o_partial = torch.empty((topk, total_q, head_q, head_dim), dtype=torch.bfloat16, device=device)
    lse_partial = torch.empty((topk, total_q, head_q), dtype=torch.float32, device=device)
    lse_out = (
        None if skip_bf16 else torch.empty((total_q, head_q), dtype=torch.float32, device=device)
    )
    core.launch(
        q.contiguous(),
        k_data,
        v_data,
        k_scale,
        v_scale,
        k_global_scale.contiguous(),
        v_global_scale.contiguous(),
        k2q_row_ptr,
        k2q_q_indices,
        schedule,
        cu_q.contiguous(),
        cu_kv.contiguous(),
        page_table.contiguous(),
        seqused_k.contiguous(),
        o_partial,
        lse_partial,
        softmax_scale=float(sm_scale),
        blk_kv=page_size,
        head_kv=head_kv,
        max_seqlen_q=int(max_q_len),
    )
    _combine()(
        o_partial,
        lse_partial,
        out,
        lse_out,
        lse_temperature_partial=None,
        lse_temperature_out=None,
        cu_seqlens=cu_q,
        split_counts=schedule.split_counts,
        output_scale=None if q.dtype == torch.float8_e4m3fn else v_global_scale,
        use_pdl=True,
        **({"o_fp8": mxfp8[0], "sf_out": mxfp8[1]} if mxfp8 is not None else {}),
        **({"write_bf16": False} if skip_bf16 else {}),
    )
    if mxfp8 is not None:
        mxfp8_sink(
            out.view(out.shape[0], -1),
            mxfp8[0].view(torch.float8_e4m3fn),
            mxfp8[1],
            **({"bf16_written": False} if skip_bf16 else {}),
        )


class Dep4ctxMsaPrefillFmha(_fam_prefill.M31MsaPrefillFmha):
    """Family MSA context FMHA using this module's NVFP4 sparse prefill."""

    def run_context(self, params) -> None:
        attn = params.attn
        metadata = params.meta
        kv_cache_manager = metadata.kv_cache_manager
        kv_block_indexes = params.fwd.sparse_runtime_params.sparse_attn_indices
        if kv_block_indexes is None or not kv_cache_manager.is_nvfp4_layer(attn.layer_idx):
            raise RuntimeError(
                f"MiniMax-M3.1 layer {attn.layer_idx}: the context phase expects a sparse layer over an NVFP4 KV cache"
            )
        write_msa_phase_kv(
            attn,
            params.key_input,
            params.value_input,
            metadata,
            params.fwd.attention_input_type,
            token_offset=params.token_offset,
        )
        num_tokens = int(params.query_input.shape[0])
        if num_tokens == 0:
            return
        kv_scale_quant_orig = params.fwd.kv_scale_quant_orig
        if kv_scale_quant_orig is None:
            raise RuntimeError("NVFP4 sparse prefill requires dequantization scales")
        if params.seq_offset != 0:
            raise ValueError("NVFP4 sparse prefill must cover the context prefix")
        kv_block_indexes = kv_block_indexes[
            params.token_offset : params.token_offset + params.num_tokens
        ]
        head_dim = attn.head_dim
        k_paged, v_paged = msa_paged_kv(kv_cache_manager, attn.layer_idx)
        k_scale, v_scale = _fam_prefill._aligned_nvfp4_dequant_scales(attn, kv_scale_quant_orig)
        run_nvfp4_sparse_prefill(
            params.query_input.view(num_tokens, attn.num_heads, head_dim),
            k_paged,
            v_paged,
            kv_cache_manager.get_block_scale_buffers(attn.layer_idx, "HND"),
            kv_block_indexes,
            metadata,
            sm_scale=(head_dim**-0.5) / float(attn.q_scaling),
            k_global_scale=k_scale,
            v_global_scale=v_scale,
            num_rows=int(metadata.num_contexts),
            out=params.output.view(num_tokens, attn.num_heads, head_dim),
            mxfp8_sink=getattr(attn, "msa_sparse_out_mxfp8_sink", None),
        )

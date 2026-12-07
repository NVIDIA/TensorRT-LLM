# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 attention-DP decode sparse MLA on the CuTe DSL kernel (``kernels/sparse_mla_union_h64``), per query row.

``PerRowSparseMlaFmha`` is an FMHA library the target places ahead of the registry's libraries on every DSA layer. It
serves generation-only calls of 64 local heads with an FP8 latent cache and the native global top-k rows (the DSA
predictor's output, unchanged), at a uniform number of rows per sequence (MTP verify or draft steps). Each query row
attends its own selection in one cluster of ``chunks`` CTAs (64 heads as the N = 64 MMA columns, chunk partials
merged through DSMEM), instead of the TRTLLM-Gen generation kernel plus its split-K reduction kernel. Same inputs,
the same e4m3(448 p) P V protocol; another kernel's fp32 summation order, so the outputs are within the FP8 band of
the native ones, not bitwise.

Measured (GB300, 175k, microbenchmark): 21.1 / 24.2 / 27.7 / 41.1 us per call at 7 / 8 / 12 / 16 sequences x 6 rows
against the native 26.9 / 28.8 / 36.8 / 42.6 (generation kernel + reduction, engine nsys).

The union of a sequence's rows (the same kernel's union mode) is not used here: with 64 heads a CTA holds one row's
columns, so every row would process every union entry (2.1-2.5x the tiles) while the bound is each SM's gather fill
rate, not HBM.
"""

from typing import TYPE_CHECKING, Dict, Optional

import torch

from tensorrt_llm._torch.attention.backends.fmha.interface import Fmha, FmhaPhase
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
)
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import (
        TrtllmAttention,
        TrtllmAttentionMetadata,
    )

NUM_HEADS = 64
KV_LORA_RANK = 512
QK_ROPE_HEAD_DIM = 64
HEAD_DIM_QK = KV_LORA_RANK + QK_ROPE_HEAD_DIM
TOP_K = 2048
MAX_ROWS_PER_SEQ = 8
#: Rows per sequence the target precompiles (MTP5 verify, draft steps).
PRECOMPILED_ROWS = (6, 7, 1)  # MTP5 / MTP6 verify rows, one draft row

_ENGAGED: Dict[int, int] = {}
_DECLINED: Dict[str, int] = {}


#: Largest call (query rows) the library serves. Above it a row gets one CTA (2-CTA clusters no longer fit in one wave),
#: and one CTA per row runs 37.5-39.0 us at 78-96 rows (microbenchmark) against TRTLLM-Gen's 35.3-36.4 in the engine.
MAX_ROWS = 72
#: Smallest call that may come with an in-kernel query preparation (``mla_qrope``: the 33-72-row calls).
QPREP_MIN_ROWS = 33


def chunks_for(num_rows: int) -> int:
    """Chunks (CTAs per row, one cluster) for a call of ``num_rows`` <= ``MAX_ROWS`` query rows on 152 SMs (GB300):
    the most that keep every cluster co-resident in one wave, from microbenchmark sweeps (3-CTA clusters fit 46 at once;
    4-CTA clusters fit 36, so 31-36 rows take 4 chunks of 4 tiles instead of 3 of up to 6: -3.7 us at 36 rows)."""
    for chunks, max_rows in ((8, 12), (6, 18), (4, 36), (3, 42), (2, MAX_ROWS)):
        if num_rows <= max_rows:
            return chunks
    raise ValueError(f"{num_rows} rows exceed MAX_ROWS ({MAX_ROWS})")


#: (max rows, chunks) of the calls that run without a cluster: one-wave chunk CTAs write their normalized partials and
#: (max, sum) to global memory and a merge kernel combines them with the DSMEM merge's arithmetic. Microbenchmark (live
#: rows, vs the clustered kernel at ``chunks_for``): 6 rows x16 -1.0 us, 2-6-row draft calls -1.4..-1.9, 18 rows x8
#: -0.9; at 12, 24 and 30 rows the cluster wins or ties. Every other call runs the clustered kernel at ``chunks_for``.
PARTIALS_PLAN = ((6, 16), (12, 0), (18, 8))


def plan_for(num_rows: int) -> "tuple[int, bool]":
    """(chunks, partials) of a call of ``num_rows`` rows."""
    for max_rows, chunks in PARTIALS_PLAN:
        if num_rows <= max_rows:
            return (chunks, True) if chunks else (chunks_for(num_rows), False)
    return chunks_for(num_rows), False


def _kernel():
    from .kernels import sparse_mla_union_h64 as kernel

    return kernel


def precompile(device_index: int) -> None:
    kernel = _kernel()
    for rows in PRECOMPILED_ROWS:
        for chunks in (2, 3, 4, 6, 8):
            kernel.compile_union_h64(
                kernel.UnionH64Specialization(
                    rows_per_seq=rows, rows_per_cluster=1, num_chunks=chunks, per_row=True
                ),
                device_index,
            )
        for chunks in sorted({c for _, c in PARTIALS_PLAN if c}):
            kernel.compile_union_h64(
                kernel.UnionH64Specialization(
                    rows_per_seq=rows,
                    rows_per_cluster=1,
                    num_chunks=chunks,
                    per_row=True,
                    partials=True,
                ),
                device_index,
            )
        # Calls above 32 rows (mla_qrope's in-kernel query preparation): every plan from 33 rows to MAX_ROWS.
        for chunks, partials in sorted({plan_for(n) for n in range(QPREP_MIN_ROWS, MAX_ROWS + 1)}):
            kernel.compile_union_h64(
                kernel.UnionH64Specialization(
                    rows_per_seq=rows,
                    rows_per_cluster=1,
                    num_chunks=chunks,
                    per_row=True,
                    partials=partials,
                    qrope=True,
                    qnope=True,
                ),
                device_index,
            )
        kernel.compile_qrope_fp8(rows, device_index, qnope=True)
    for chunks in sorted({c for _, c in PARTIALS_PLAN if c}):
        kernel.compile_merge_partials(chunks, device_index)
    # The partials workspace exists before any CUDA-graph capture.
    kernel.partials_workspace(device_index)


def static_ineligibility(attn: "TrtllmAttention") -> Optional[str]:
    if getattr(attn.sparse_params, "algorithm", None) != "dsa":
        return "not a DSA layer"
    if not attn.is_mla_enable:
        return "not MLA"
    if attn.num_heads != NUM_HEADS or attn.num_kv_heads != 1:
        return f"local heads {attn.num_heads}/{attn.num_kv_heads}"
    if attn.kv_lora_rank != KV_LORA_RANK or attn.qk_rope_head_dim != QK_ROPE_HEAD_DIM:
        return "latent dims"
    if not getattr(attn, "has_fp8_kv_cache", False) or getattr(attn, "has_fp4_kv_cache", False):
        return "KV cache is not FP8"
    if getattr(attn, "kv_cache_dtype", None) == "fp8_ds_mla":
        return "fp8_ds_mla cache layout"
    if attn.attention_chunk_size is not None:
        return "chunked attention"
    if get_sm_version() != 103:
        return f"SM {get_sm_version()}"
    return None


def request_ineligibility(
    q: torch.Tensor,
    k: Optional[torch.Tensor],
    v: Optional[torch.Tensor],
    metadata: "TrtllmAttentionMetadata",
    forward_args: AttentionForwardArgs,
) -> Optional[str]:
    if forward_args.attention_input_type != AttentionInputType.generation_only:
        return "not generation-only"
    if k is not None or v is not None:
        return "separate K/V"
    if metadata.num_generations <= 0 or metadata.num_contexts != 0:
        return "not a pure generation batch"
    if metadata.effective_beam_width != 1:
        return "beam search"
    if metadata.helix_position_offsets is not None:
        return "helix"
    if metadata.is_spec_dec_tree:
        return "tree speculative decoding"
    if metadata.num_sparse_topk != TOP_K:
        return f"top-k {metadata.num_sparse_topk}"
    if q.dim() != 2 or q.shape[1] != NUM_HEADS * HEAD_DIM_QK:
        return "query shape"
    num_rows = q.shape[0]
    if (
        forward_args.quant_q_buffer is None
        or forward_args.mla_bmm1_scale is None
        or forward_args.mla_bmm2_scale is None
    ):
        return "no FP8 query"
    if forward_args.quant_scale_qkv is not None:
        return "pre-quantized query path"
    if forward_args.quant_q_buffer.numel() != num_rows * NUM_HEADS * HEAD_DIM_QK:
        return "query buffer shape"
    output = forward_args.output
    if (
        output is None
        or output.dtype != torch.bfloat16
        or forward_args.output_sf is not None
        or not output.is_contiguous()
        or output.numel() != num_rows * NUM_HEADS * KV_LORA_RANK
    ):
        return "output format"
    if forward_args.softmax_stats_tensor is not None or forward_args.attention_sinks is not None:
        return "softmax statistics or sinks requested"
    if getattr(forward_args, "enable_dsv4_epilogue_fusion", False):
        return "epilogue fusion"
    sparse = forward_args.sparse_runtime_params
    indices = sparse.sparse_attn_indices
    if indices is None or indices.dtype != torch.int32 or indices.dim() != 2:
        return "no sparse indices"
    if indices.shape[0] != num_rows or indices.shape[1] != TOP_K or not indices.is_contiguous():
        return "sparse index layout"
    if (
        sparse.sparse_attn_kv_lens is not None
        or sparse.aux_kv_cache_pool_ptr is not None
        or sparse.sparse_kv_indices is not None
    ):
        return "dynamic or auxiliary-pool sparse attention"
    kv_lens = metadata.kv_lens_cuda_runtime
    if kv_lens.dtype != torch.int32 or not kv_lens.is_contiguous():
        return "KV length layout"
    gen_seqs = kv_lens.shape[0] - metadata.num_contexts
    if gen_seqs <= 0 or num_rows % gen_seqs != 0 or num_rows // gen_seqs > MAX_ROWS_PER_SEQ:
        return "rows do not tile the generation sequences"
    if num_rows > MAX_ROWS:
        return f"more than {MAX_ROWS} rows (TRTLLM-Gen is faster at one CTA per row)"
    if num_rows // gen_seqs not in PRECOMPILED_ROWS:
        # Only precompiled specializations: a first compile could land inside a CUDA-graph capture.
        return f"{num_rows // gen_seqs} rows per sequence not precompiled"
    if getattr(metadata, "_cached_pool_view", None) is None and not hasattr(
        metadata, "_ensure_pool_view_cached"
    ):
        return "no pool view"
    return None


#: The RoPE -> sparse MLA hand-off (``mla_qrope``): the aux-stream event of the MLA RoPE's KV half (or the whole RoPE),
#: joined right before the sparse MLA launch, and the query RoPE inputs (q_b output, RoPE table) when the kernel
#: rotates the query itself (the RoPE segment of ``quant_q_buffer`` then is not written by anyone else).
_PENDING_JOIN = []
_PENDING_QROPE = []


def defer_join(event) -> None:
    _PENDING_JOIN.append(event)


def defer_qrope(
    q: torch.Tensor, cos_sin: torch.Tensor, q_nope: Optional[torch.Tensor] = None
) -> None:
    _PENDING_QROPE.append((q, cos_sin, q_nope))


def join_pending() -> None:
    while _PENDING_JOIN:
        _PENDING_JOIN.pop().wait()


def finish_pending(
    quant_q_buffer: Optional[torch.Tensor], kv_lens: Optional[torch.Tensor], rows_per_seq: int
) -> None:
    """No sparse MLA launch consumes the hand-off (another library serves the call, or none ran): join the RoPE's aux
    stream and write the query RoPE segment into ``quant_q_buffer`` (``qrope_fp8``: the bytes the kernel would have
    computed), so every reader finds the native preprocessing's bytes."""
    join_pending()
    while _PENDING_QROPE:
        q, cos_sin, q_nope = _PENDING_QROPE.pop()
        if quant_q_buffer is None or kv_lens is None:
            raise RuntimeError(
                "GLM-5.3 sparse MLA: a deferred query preparation has no query buffer to land in"
            )
        _kernel().qrope_fp8(q, cos_sin, kv_lens, quant_q_buffer, rows_per_seq, q_nope=q_nope)


class PerRowSparseMlaFmha(Fmha):
    """Generation-only sparse MLA library for GLM-5.3 DSA layers with an FP8 cache under attention DP."""

    @classmethod
    def _is_available(cls, attn: "TrtllmAttention") -> bool:
        reason = static_ineligibility(attn)
        if reason is not None:
            logger.info(
                f"modeling_v2 GLM-5.3 DEP16 sparse MLA: layer {attn.layer_idx} keeps the native kernel ({reason})"
            )
            return False
        return True

    def __init__(self, attn: "TrtllmAttention"):
        super().__init__(attn)
        precompile(torch.cuda.current_device())

    def _is_supported(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
        *,
        phase: Optional[FmhaPhase] = None,
    ) -> bool:
        if phase is not None and phase != FmhaPhase.GENERATION:
            return False
        reason = request_ineligibility(q, k, v, metadata, forward_args)
        if reason is not None:
            if _PENDING_JOIN or _PENDING_QROPE:
                gen = metadata.kv_lens_cuda_runtime[metadata.num_contexts :]
                finish_pending(
                    forward_args.quant_q_buffer, gen, max(1, q.shape[0] // max(1, gen.shape[0]))
                )
            if reason not in _DECLINED:
                logger.info(
                    f"modeling_v2 GLM-5.3 DEP16 sparse MLA: declined ({reason}), first at layer "
                    f"{self.attn.layer_idx} with {q.shape[0]} rows"
                )
            _DECLINED[reason] = _DECLINED.get(reason, 0) + 1
            return False
        return True

    def forward(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
    ) -> None:
        attn = self.attn
        num_rows = q.shape[0]
        gen_lens = metadata.kv_lens_cuda_runtime[metadata.num_contexts :]
        rows_per_seq = num_rows // gen_lens.shape[0]
        metadata._ensure_pool_view_cached()
        pool = metadata._cached_pool_view
        chunks, partials = plan_for(num_rows)
        calls = _ENGAGED.get(attn.layer_idx, 0)
        _ENGAGED[attn.layer_idx] = calls + 1
        if calls == 0:
            logger.info(
                f"modeling_v2 GLM-5.3 DEP16 sparse MLA: per-row CuTe kernel at layer "
                f"{attn.layer_idx}, {num_rows} rows, "
                f"{rows_per_seq} per sequence, {chunks} chunks{' (partials + merge)' if partials else ''}"
            )
        q_prep = _PENDING_QROPE.pop() if _PENDING_QROPE else None
        join_pending()
        _kernel().prepare_per_row_runner(
            forward_args.quant_q_buffer.view(num_rows, NUM_HEADS, HEAD_DIM_QK),
            pool.view(-1, HEAD_DIM_QK),
            forward_args.sparse_runtime_params.sparse_attn_indices,
            gen_lens,
            forward_args.output,
            forward_args.mla_bmm1_scale,
            forward_args.mla_bmm2_scale,
            rows_per_seq=rows_per_seq,
            num_chunks=chunks,
            refresh_stream=True,
            partials=partials,
            q_rope=None if q_prep is None else q_prep[:2],
            q_nope=None if q_prep is None else q_prep[2],
        )()


def adopt_attention_libraries(model: torch.nn.Module) -> int:
    """Put ``PerRowSparseMlaFmha`` ahead of the registry's libraries on every DSA attention backend of ``model``
    (rebuilding a backend's FMHA manager if it was already built). Returns the number of backends.

    The backends are plain objects held by the attention modules (``mha`` / ``mqa`` of an MLA module), not
    submodules, so they are reached through those attributes."""
    from tensorrt_llm._torch.attention.backends.fmha.manager import FmhaManager
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention

    count = 0
    seen = set()
    for module in model.modules():
        for name in ("mqa", "mha", "attn"):
            backend = getattr(module, name, None)
            if not isinstance(backend, TrtllmAttention) or id(backend) in seen:
                continue
            seen.add(id(backend))
            sparse_params = getattr(backend, "sparse_params", None)
            if sparse_params is None or getattr(sparse_params, "algorithm", None) != "dsa":
                continue
            backend.prepended_fmha_lib_classes = (PerRowSparseMlaFmha,)
            if getattr(backend, "_fmha_manager", None) is not None:
                backend._fmha_manager = FmhaManager(backend)
            count += 1
    return count

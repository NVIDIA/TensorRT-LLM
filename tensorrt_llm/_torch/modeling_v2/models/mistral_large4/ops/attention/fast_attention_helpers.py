# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 OpWrappers and shape-aware dispatch helpers for Mistral Large 4 attention."""

from __future__ import annotations

import math
import os
from typing import Optional, Protocol, Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._fast_attention_sm103 import (
    launch_ctx_idx_offset,
    launch_strided_ix_k_cache_update,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_indexer_k_cache_update import (  # noqa: E501
    cute_dsl_indexer_k_cache_update,
)


class _SymmAttnCommLike(Protocol):
    def can_fit_rows(self, rows: int) -> bool: ...


_SM_COUNT = 152
_TOP_K = 2048
_DEFAULT_GRAPH_BATCHES = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 24, 28, 32)


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


# Load-time toggle for single-pass Triton context index offsetting.
# Why it exists: replaces torch.where+broadcast allocation with 1 Triton pass.
# Default on ("1"): enabled on all CUDA prefill context steps.
# When to change: set TRTLLM_ML4_FAST_CTX_IDX_OFFSET=0 to use torch.where reference indexing.
FAST_CTX_IDX_OFFSET = _env_flag("TRTLLM_ML4_FAST_CTX_IDX_OFFSET", True)

# Load-time toggle for zero-copy strided indexer K-cache update.
# Why it exists: eliminates kw[:, :128].contiguous() D2D copy on every indexer layer.
# Default on ("1"): enabled when kw has unit inner stride and k_cache is contiguous or 4D strided.
# When to change: set TRTLLM_ML4_STRIDED_IX_K_UPDATE=0 to revert to contiguous slice + CuTe DSL.
STRIDED_IX_K_UPDATE = _env_flag("TRTLLM_ML4_STRIDED_IX_K_UPDATE", True)

# Load-time toggle for self-sampling varlen Top-K on decode/verify indexer logits.
# Why it exists: eliminates the DSpark next_n=4 Top-K bottleneck and respects dynamic col_width.
# Default on ("1"): enabled for top_k == 2048 on CUDA float32 logits.
# When to change: set TRTLLM_ML4_VARLEN_DECODE_TOPK=0 to fall back to indexer_topk_decode.
VARLEN_DECODE_TOPK = _env_flag("TRTLLM_ML4_VARLEN_DECODE_TOPK", True)

# Load-time toggle for SM-wave-aligned prefill GVR Top-K tile sizing.
# Why it exists: maximizes K-cache reuse without adding MQA passes.
# Default on ("1"): enabled for GVR prefill tiling.
# When to change: set TRTLLM_ML4_PREFILL_IDX_TUNED=0 for raw budget // n_kv tile sizing.
PREFILL_IDX_TUNED = _env_flag("TRTLLM_ML4_PREFILL_IDX_TUNED", True)

# Load-time toggle for Pareto-based BF16 context workspace bypass to FP8 paged decode.
# Why it exists: avoids linear O(n_kv) BF16 dequantize-gather when paged sparse decode is faster.
# Default on ("1"): enabled on TP4 and DEP4 prefill layers.
# When to change: set TRTLLM_ML4_PAGED_DIRECT_BYPASS=0 to always materialize BF16 workspace.
PAGED_DIRECT_BYPASS = _env_flag("TRTLLM_ML4_PAGED_DIRECT_BYPASS", True)

# Load-time toggle for TP4 sequence-sharded decode indexing.
# Why it exists: divides replicated KV indexer work by 4 across NVLink-5 symmetric memory.
# Default on ("1"): enabled for batch_size >= 4 when SymmAttnCommWorkspace is built.
# When to change: set TRTLLM_ML4_TP4_SEQ_SPLIT_DECODE=0 to run replicated indexing per rank.
TP4_SEQ_SPLIT_DECODE = _env_flag("TRTLLM_ML4_TP4_SEQ_SPLIT_DECODE", True)

# Load-time toggle for TP4 head<->sequence AllToAll 64-head native Sparse MLA.
# Why it exists: eliminates 75% zero-head padding waste in FlashMLA SM100 64-head sparse kernels.
# Default on ("1"): enabled on prefill rows >= 208 and decode rows >= 128 when SymmAttnComm is built.
# When to change: set TRTLLM_ML4_TP4_A2A_64H=0 to keep local 16-head sparse MLA.
TP4_A2A_64H = _env_flag("TRTLLM_ML4_TP4_A2A_64H", True)

# Load-time toggle for 2-stream overlap of indexer vs Q/KV projections in decode.
# Why it exists: hides Q/K-cache/SSMax latency behind indexer scoring within each layer.
# Default on ("1"): enabled on DecodeTarget when side stream is built.
# When to change: set TRTLLM_ML4_TWO_STREAM_OVERLAP=0 to run attention strictly sequentially.
TWO_STREAM_OVERLAP = _env_flag("TRTLLM_ML4_TWO_STREAM_OVERLAP", True)


def _ctx_idx_offset_ref(
    idx: torch.Tensor,
    req_idx: torch.Tensor,
    ws_off: torch.Tensor,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    res = torch.where(idx >= 0, idx + ws_off[req_idx.long()][:, None], idx).to(torch.int32)
    if inplace:
        idx.copy_(res)
        return idx
    return res


def _strided_ix_k_cache_update_ref(
    kw: torch.Tensor,
    norm_w: torch.Tensor,
    norm_b: torch.Tensor,
    pos: torch.Tensor,
    rope_cos_sin: torch.Tensor,
    k_cache: torch.Tensor,
    slot_fp8: torch.Tensor,
    slot_scale: torch.Tensor,
    num_tokens: int,
    *,
    is_neox: bool = False,
) -> torch.Tensor:
    k = kw[:, :128].contiguous()
    rope_3d = rope_cos_sin.view(-1, 2, 32)
    return cute_dsl_indexer_k_cache_update.reference(
        k,
        norm_w,
        norm_b,
        pos,
        rope_3d,
        k_cache,
        slot_fp8,
        slot_scale,
        num_tokens,
        is_neox=is_neox,
        compiled=None,
    )


def _decode_topk_varlen_ref(
    logits: torch.Tensor,
    kv_lens: torch.Tensor,
    topk_out: torch.Tensor,
    next_n: int,
) -> torch.Tensor:
    rows, k = topk_out.shape
    out = torch.full((rows, k), -1, dtype=torch.int32, device=topk_out.device)
    for r in range(rows):
        n = int(kv_lens[r // next_n].item()) - next_n + (r % next_n) + 1
        valid = min(max(n, 0), logits.shape[1])
        if valid <= 0:
            continue
        take = min(valid, k)
        out[r, :take] = torch.topk(logits[r, :valid].float(), take, largest=True).indices.to(
            torch.int32
        )
    topk_out.copy_(out)
    return topk_out


class CtxIdxOffset(OpWrapper):
    """Apply per-request workspace base offsets to context top-k indices."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(why="Single context request (fast identity path)", spec=dict(m=256, k=2048, n_ctx=1)),
        Cell(why="Multi-request packed prefill chunk", spec=dict(m=512, k=2048, n_ctx=4)),
    )

    def __call__(
        self,
        idx: torch.Tensor,
        req_idx: torch.Tensor,
        ws_off: torch.Tensor,
        n_ctx: int,
        *,
        inplace: bool = False,
    ) -> torch.Tensor:
        if FAST_CTX_IDX_OFFSET and idx.is_cuda:
            if n_ctx == 1:
                return idx
            out = idx if inplace else torch.empty_like(idx)
            return launch_ctx_idx_offset(idx, req_idx, ws_off, out)
        return _ctx_idx_offset_ref(idx, req_idx, ws_off, inplace=inplace)

    def reference(
        self,
        idx: torch.Tensor,
        req_idx: torch.Tensor,
        ws_off: torch.Tensor,
        n_ctx: int,
        *,
        inplace: bool = False,
    ) -> torch.Tensor:
        del n_ctx
        return _ctx_idx_offset_ref(idx, req_idx, ws_off, inplace=inplace)

    def is_valid(
        self,
        idx: torch.Tensor,
        req_idx: torch.Tensor,
        ws_off: torch.Tensor,
        n_ctx: int,
        *,
        inplace: bool = False,
    ) -> None:
        del inplace
        assert idx.dim() == 2 and idx.dtype == torch.int32
        assert req_idx.shape[0] == idx.shape[0] and n_ctx >= 1
        assert ws_off.shape[0] >= n_ctx


def _k_cache_layout(k_cache: torch.Tensor) -> tuple[bool, bool, int, int]:
    is_contig = k_cache.is_contiguous()
    is_4d_strided = (
        not is_contig
        and k_cache.dim() == 4
        and k_cache.stride(3) == 1
        and k_cache.stride(2) == k_cache.shape[3]
        and k_cache.stride(1) == k_cache.shape[2] * k_cache.shape[3]
    )
    page_bytes = k_cache.shape[1] * k_cache.shape[2] * k_cache.shape[3] if is_4d_strided else 1
    cache_stride0 = k_cache.stride(0) if is_4d_strided else 1
    return is_contig, is_4d_strided, page_bytes, cache_stride0


class StridedIndexerKCacheUpdate(OpWrapper):
    """Fused strided K-slice LayerNorm + RoPE + UE8M0 FP8 quantize + paged K-cache update."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="Contiguous paged K-pool with strided kw[:, :128]",
            spec=dict(tokens=16, kw_cols=160, strided_cache=False, is_neox=False),
        ),
        Cell(
            why="4D strided V2 paged K-pool with strided kw[:, :128]",
            spec=dict(tokens=64, kw_cols=160, strided_cache=True, is_neox=False),
        ),
    )

    def __call__(
        self,
        kw: torch.Tensor,
        norm_w: torch.Tensor,
        norm_b: torch.Tensor,
        pos: torch.Tensor,
        rope_cos_sin: torch.Tensor,
        k_cache: torch.Tensor,
        slot_fp8: torch.Tensor,
        slot_scale: torch.Tensor,
        num_tokens: int,
        *,
        is_neox: bool = False,
    ) -> torch.Tensor:
        is_contig, is_4d_strided, page_bytes, cache_stride0 = _k_cache_layout(k_cache)
        rope_2d = rope_cos_sin.reshape(-1, 64)
        if not (kw.is_cuda and (is_contig or is_4d_strided) and rope_2d.is_contiguous()):
            return _strided_ix_k_cache_update_ref(
                kw,
                norm_w,
                norm_b,
                pos,
                rope_cos_sin,
                k_cache,
                slot_fp8,
                slot_scale,
                num_tokens,
                is_neox=is_neox,
            )
        return launch_strided_ix_k_cache_update(
            kw,
            norm_w,
            norm_b,
            pos,
            rope_2d,
            k_cache,
            slot_fp8,
            slot_scale,
            num_tokens,
            is_4d_strided=is_4d_strided,
            page_bytes=page_bytes,
            cache_stride0=cache_stride0,
            is_neox=is_neox,
        )

    def reference(
        self,
        kw: torch.Tensor,
        norm_w: torch.Tensor,
        norm_b: torch.Tensor,
        pos: torch.Tensor,
        rope_cos_sin: torch.Tensor,
        k_cache: torch.Tensor,
        slot_fp8: torch.Tensor,
        slot_scale: torch.Tensor,
        num_tokens: int,
        *,
        is_neox: bool = False,
    ) -> torch.Tensor:
        return _strided_ix_k_cache_update_ref(
            kw,
            norm_w,
            norm_b,
            pos,
            rope_cos_sin,
            k_cache,
            slot_fp8,
            slot_scale,
            num_tokens,
            is_neox=is_neox,
        )

    def is_valid(
        self,
        kw: torch.Tensor,
        norm_w: torch.Tensor,
        norm_b: torch.Tensor,
        pos: torch.Tensor,
        rope_cos_sin: torch.Tensor,
        k_cache: torch.Tensor,
        slot_fp8: torch.Tensor,
        slot_scale: torch.Tensor,
        num_tokens: int,
        *,
        is_neox: bool = False,
    ) -> None:
        del pos, rope_cos_sin, slot_fp8, slot_scale, is_neox
        assert kw.dim() == 2 and kw.stride(1) == 1 and kw.shape[1] >= 128
        assert kw.dtype == torch.bfloat16 and k_cache.dtype == torch.uint8
        assert norm_w.shape == (128,) and norm_b.shape == (128,)
        assert num_tokens >= 0


class DecodeTopkVarlen(OpWrapper):
    """Self-sampling Blackwell varlen Top-K for decode/DSpark verify indexer logits."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="DSpark next_n=4 TP4 decode batch 4", spec=dict(batch=4, next_n=4, col_width=16384)
        ),
        Cell(
            why="DSpark next_n=4 DEP4 decode batch 16",
            spec=dict(batch=16, next_n=4, col_width=32768),
        ),
    )

    def __call__(
        self,
        logits: torch.Tensor,
        kv_lens: torch.Tensor,
        topk_out: torch.Tensor,
        next_n: int,
        max_ctx_len: int,
    ) -> torch.Tensor:
        if not logits.is_cuda:
            return _decode_topk_varlen_ref(logits, kv_lens, topk_out, next_n)
        from tensorrt_llm._torch.kernels.blackwell.top_k import selfsampling_topk_run_varlen

        selfsampling_topk_run_varlen(
            logits,
            kv_lens,
            topk_out,
            next_n=next_n,
            compress_ratio=1,
            max_seq_len=max_ctx_len,
        )
        return topk_out

    def reference(
        self,
        logits: torch.Tensor,
        kv_lens: torch.Tensor,
        topk_out: torch.Tensor,
        next_n: int,
        max_ctx_len: int,
    ) -> torch.Tensor:
        del max_ctx_len
        return _decode_topk_varlen_ref(logits, kv_lens, topk_out, next_n)

    def is_valid(
        self,
        logits: torch.Tensor,
        kv_lens: torch.Tensor,
        topk_out: torch.Tensor,
        next_n: int,
        max_ctx_len: int,
    ) -> None:
        assert logits.dim() == 2 and topk_out.dim() == 2
        assert logits.dtype == torch.float32 and topk_out.dtype == torch.int32
        assert topk_out.shape[0] == logits.shape[0] and topk_out.shape[1] == _TOP_K
        assert next_n >= 1 and logits.shape[0] % next_n == 0
        assert kv_lens.shape[0] >= logits.shape[0] // next_n and max_ctx_len >= 1


ctx_idx_offset = CtxIdxOffset()
strided_indexer_k_cache_update = StridedIndexerKCacheUpdate()
decode_topk_varlen = DecodeTopkVarlen()


def try_strided_indexer_k_cache_update(
    kw: torch.Tensor,
    norm_w: torch.Tensor,
    norm_b: torch.Tensor,
    pos: torch.Tensor,
    rope_cos_sin: torch.Tensor,
    k_cache: torch.Tensor,
    slot_fp8: torch.Tensor,
    slot_scale: torch.Tensor,
    num_tokens: int,
    *,
    is_neox: bool = False,
) -> bool:
    """Update paged FP8 indexer K-cache directly from strided ``kw[:, :128]`` without copying."""
    if (
        not STRIDED_IX_K_UPDATE
        or kw.dim() != 2
        or kw.stride(1) != 1
        or kw.shape[1] < 128
        or kw.dtype != torch.bfloat16
        or k_cache.dtype != torch.uint8
        or not kw.is_cuda
    ):
        return False
    is_contig, is_4d_strided, _, _ = _k_cache_layout(k_cache)
    if not (is_contig or is_4d_strided):
        return False
    if num_tokens <= 0:
        return True
    if not rope_cos_sin.reshape(-1, 64).is_contiguous():
        return False
    strided_indexer_k_cache_update(
        kw,
        norm_w,
        norm_b,
        pos,
        rope_cos_sin,
        k_cache,
        slot_fp8,
        slot_scale,
        num_tokens,
        is_neox=is_neox,
    )
    return True


def run_decode_topk_varlen(
    logits: torch.Tensor,
    kv_lens: torch.Tensor,
    topk_out: torch.Tensor,
    next_n: int,
    max_ctx_len: int,
) -> bool:
    """Run FlashInfer/Blackwell varlen self-sampling Top-K for decode/verify logits."""
    if not VARLEN_DECODE_TOPK:
        return False
    if (
        not isinstance(logits, torch.Tensor)
        or not logits.is_cuda
        or logits.dtype != torch.float32
        or topk_out.shape[1] != _TOP_K
    ):
        return False
    from tensorrt_llm._torch.kernels.blackwell.top_k import selfsampling_topk_varlen_ready

    if torch.cuda.is_current_stream_capturing() and not selfsampling_topk_varlen_ready(
        logits,
        topk_out,
        next_n=next_n,
        compress_ratio=1,
        max_seq_len=max_ctx_len,
    ):
        return False
    decode_topk_varlen(logits, kv_lens, topk_out, next_n, max_ctx_len)
    return True


def warmup_decode_topk_varlen(
    top_k: int,
    max_seq_len: int,
    *,
    max_batch_size: int = 32,
    max_num_tokens: int = 16384,
    tp_size: int = 1,
    batch_sizes: Sequence[int] | None = None,
) -> None:
    """Pre-warm ``selfsampling_topk_run_varlen`` across captured CUDA-graph batch sizes."""
    if not VARLEN_DECODE_TOPK or top_k != _TOP_K or max_seq_len <= 0:
        return
    from tensorrt_llm._torch.kernels.blackwell.top_k.gvr_topk_decode_self_sampling_host import (
        warmup_varlen,
    )

    batches = list(batch_sizes or _DEFAULT_GRAPH_BATCHES)
    batches = [b for b in batches if 1 <= b <= max_batch_size]
    if not batches:
        batches = [1]
    row_stride = ((max_seq_len + 255) // 256) * 256
    for next_n in (4, 1):
        valid_b = [b for b in batches if b * next_n <= max_num_tokens]
        if not valid_b:
            continue
        rows_set = {b * next_n for b in valid_b}
        if tp_size == 4:
            for b in valid_b:
                if b >= 4 and (b % 4) == 0:
                    rows_set.add((b // 4) * next_n)
        warmup_varlen(
            top_k=top_k,
            max_seq_len=max_seq_len,
            compress_ratio=1,
            next_n=next_n,
            num_rows_list=sorted(rows_set),
            row_stride=row_stride,
        )


def effective_gen_col_width(step: dict, ctx: int, num_gens: int, max_ctx_len: int) -> int:
    """Use tight 256-aligned host max gen KV length in eager steps; keep static cap in capture."""
    if not VARLEN_DECODE_TOPK or torch.cuda.is_current_stream_capturing():
        return max_ctx_len
    kv_lens_host = step.get("kv_lens_host")
    if kv_lens_host is None or num_gens <= 0:
        return max_ctx_len
    max_gen_kv = int(kv_lens_host[ctx : ctx + num_gens].max().item())
    return min(max_ctx_len, max(256, ((max_gen_kv + 255) // 256) * 256))


def optimal_gvr_prefill_tile(
    tc_rows: int,
    n_kv: int,
    logits_budget: int,
    sm_count: int = _SM_COUNT,
) -> int:
    """Pick the largest prefill MQA+TopK tile within budget, snapping to SM waves if lossless."""
    max_t = max(1, min(tc_rows, logits_budget // max(n_kv, 1)))
    if not PREFILL_IDX_TUNED or max_t >= tc_rows:
        return max_t
    n_passes = math.ceil(tc_rows / max_t)
    t_wave = (max_t // sm_count) * sm_count
    if t_wave >= sm_count and math.ceil(tc_rows / t_wave) == n_passes:
        return t_wave
    return max_t


def should_bypass_ctx_workspace(
    tc: int,
    n_kv_total: int,
    *,
    is_tp4: bool,
    is_shared_source: bool = False,
    has_kept_ws: bool = False,
    ws_max_rows: int = 524_288,
) -> bool:
    """Choose FP8 paged direct sparse decode vs BF16 context workspace prefill."""
    if n_kv_total > ws_max_rows:
        return True
    if not PAGED_DIRECT_BYPASS:
        return False
    if has_kept_ws:
        return tc <= 256
    if is_shared_source:
        return tc <= 512 and n_kv_total >= 131_072
    if is_tp4:
        return tc <= 512 and n_kv_total >= max(32_768, 700 * tc)
    return tc <= 1024 and n_kv_total >= max(131_072, 512 * tc)


def should_use_tp4_a2a_64h(
    rows: int,
    *,
    is_prefill: bool,
    symm_comm: Optional[_SymmAttnCommLike],
) -> bool:
    """Choose NVLink-5 head<->sequence AllToAll 64-head Sparse MLA on TP4."""
    if not TP4_A2A_64H or symm_comm is None:
        return False
    if not symm_comm.can_fit_rows(rows):
        return False
    return rows >= 208 if is_prefill else rows >= 128


def should_use_tp4_seq_split_decode(
    batch_size: int,
    total_rows: int,
    n_kv_est: int,
    *,
    symm_comm: Optional[_SymmAttnCommLike],
) -> bool:
    """Choose TP4 sequence-sharded decode indexing via symmetric allgather."""
    if not TP4_SEQ_SPLIT_DECODE or symm_comm is None:
        return False
    if batch_size < 4 or (batch_size % 4) != 0 or not symm_comm.can_fit_rows(total_rows):
        return False
    if batch_size >= 32:
        return True
    if batch_size >= 16:
        return n_kv_est >= 65_536
    if batch_size >= 8:
        return n_kv_est >= 262_144
    return batch_size * n_kv_est >= 1_500_000

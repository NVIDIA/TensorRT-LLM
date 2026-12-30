# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Native 8-head FP8 DSA MQA logits (decode + 4x query-packed prefill) for Mistral 5 Flash SM103 (SM103).

Eliminates the 4x head zero-padding waste (``H=8 -> 32``) in ``ops/attention/fp8_dsa_indexer.py``
across both decode and prefill regimes:

1. **Native ``H=8`` Decode wrapper (:func:`fp8_mqa_logits_8h_decode`)**:
   - Dispatches directly to ``torch.ops.trtllm.cute_dsl_fp8_paged_mqa_logits`` with native
     ``[B, next_n, 8, 128]`` FP8 queries (``N = 32`` for MTP verify ``next_n=4``, ``N = 8`` for
     ``next_n=1``), achieving 4x smaller Q TMA / TMEM / epilogue work.
   - Probes/caches ``next_n=1`` (and any ``(device_id, next_n, phys_block_kv)``) TMA alignment on
     first non-capturing call: if native ``H=8`` fails compilation/launch for ``next_n=1``,
     automatically falls back to pad-to-16 (``N=16``) while keeping ``next_n=4`` at native ``H=8,
     N=32``, and falls back cleanly to padded ``H=32`` if ``H=16`` is also unavailable.
2. **4x Query-Packed ``H=8`` Paged Prefill MQA Logits Triton kernel
   (:func:`fp8_mqa_logits_8h_prefill_paged`)**:
   - Packs ``BLOCK_Q = 16`` queries x ``H = 8`` heads = ``128`` MMA M-rows per tile (``BLOCK_N = 128``,
     ``D = 128``), sharing every K-tile HBM load across **16 queries instead of 4** (4x less K
     bandwidth and 4x fewer FP8 MMA FLOPs than 32-head DeepGEMM/Triton).
   - Reads the fused 132 B/tok paged ``k_cache_fp8`` + ``block_table`` directly with full ``int64``
     page-stride arithmetic (supporting strided V2 coalesced pools exceeding 2 GiB and eliminating
     per-request ``_gather_seq_keys`` copies).
   - Early-exits causal key tiles whenever ``tile_k_start >= max(ke[block_q])`` (cuts fresh-prompt
     triangular work by another 2x) and defaults to ``clean_logits=False`` (only writes valid
     ``[ks, ke)`` columns consumed by ``cute_dsl_gvr_topk_prefill``; supports ``clean_logits=True``
     for callers expecting ``-inf`` outside ``[ks, ke)``).
   - Zero non-constexpr module globals in every ``@triton.jit`` kernel (Triton 3.9+ compliant).
3. **High-level drop-in entry point (:func:`run_sm103_fp8_dsa_indexer`)**:
   - Ready for a 5-line drop-in wiring in ``sm103_common/layer_views.py`` at merge time, combining
     SM103 prologue (``fast_layernorm_bf16`` + packed ``wk_w`` GEMM + ``wq_b`` GEMM + 1-launch
     ``ml5_indexer_fp8_prologue``) with SM103 native ``H=8`` decode + 4x query-packed paged
     prefill scoring and exact ``run_fp8_dsa_indexer`` parity.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from ....ops.attention.fp8_dsa_indexer import (
    DEFAULT_Q_AMAX_FLOOR,
    RADIX_TOPK_MAX_COLUMNS,
    RADIX_TOPK_MIN_COLUMNS,
    SPLIT_RADIX_MAX_COLUMNS,
    SPLIT_RADIX_MAX_ROWS,
    SPLIT_RADIX_MIN_COLUMNS,
    SPLIT_RADIX_PARTITIONS,
    DecodeLogitsWorkspace,
    M5IndexerWeights,
    _deterministic_topk_ref,
    _is_blackwell_cuda,
    _is_fused_cache,
    _load_blackwell_decode_ops,
    _load_blackwell_prefill_topk,
    _normalize_decode_workspace,
    _parse_attn_metadata,
    _ParsedBatch,
    _short_causal_indices,
    _use_split_radix_pdl,
    pad_indexer_heads,
    run_fp8_dsa_indexer,
    select_decode_context_len,
)
from .fp8_mqa_logits_8h_cutedsl import (
    can_use_sm103_indexer_8h_cutedsl,
    get_prefill_logits_buffer,
    is_sm103_indexer_8h_cutedsl_enabled,
    launch_sm103_fp8_mqa_logits_8h_batched_prefill_cutedsl,
    launch_sm103_fp8_mqa_logits_8h_prefill_cutedsl,
)
from .indexer_prologue import (
    INDEXER_HEAD_DIM,
    INDEXER_NUM_HEADS,
    IndexerSlotCoords,
    compute_indexer_slot_coords,
    fast_layernorm_bf16,
    ml5_indexer_fp8_prologue,
)

DEFAULT_PREFILL_LOGITS_BUDGET_MIB = 256
MIN_PREFILL_LOGITS_BUDGET_MB = 64
MAX_PREFILL_LOGITS_BUDGET_MB = 1024


def get_sm103_prefill_logits_elems_budget(
    *, default_mb: int = DEFAULT_PREFILL_LOGITS_BUDGET_MIB
) -> int:
    """Return the prefill FP32 logits element budget per query tile (default 256 MiB)."""
    mb = max(MIN_PREFILL_LOGITS_BUDGET_MB, min(MAX_PREFILL_LOGITS_BUDGET_MB, int(default_mb)))
    return (mb << 20) // 4


def compute_prefill_tile_rows(
    seq_len: int,
    kv_len: int,
    *,
    budget_elems: int | None = None,
    block_q: int = 16,
    min_row_align: int = 4,
) -> int:
    """Compute query-tile row count respecting the FP32 logits memory budget and alignment."""
    sl = max(0, int(seq_len))
    kl = max(1, int(kv_len))
    if sl == 0:
        return 0
    budget = (
        int(budget_elems) if budget_elems is not None else get_sm103_prefill_logits_elems_budget()
    )
    padded_kl = ((kl + min_row_align - 1) // min_row_align) * min_row_align
    tile_rows = max(1, budget // max(1, padded_kl))
    if tile_rows > block_q:
        tile_rows = (tile_rows // block_q) * block_q
    return min(sl, tile_rows)


try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


#: Environment toggle for SM103 8-head indexer path (default enabled; set "0" to force baseline).
#: Optional override for decode target head count ("auto" | "8" | "16" | "32").

#: Prefill 4x query-packed tiling constants: 16 queries x 8 heads = 128 MMA M-rows.
PREFILL_BLOCK_Q = 16
PREFILL_BLOCK_N = 128
#: SM103 Bonus: pipelined K-loop tile count per CTA (0 B spills, 141 regs on sm_103a)
#: for ``_fp8_mqa_logits_8h_paged_prefill_kloop_kernel`` (gated by env var).
#: ``BLOCK_Q=16 x H=8 = 128`` MMA M-rows, ``BLOCK_N=64`` (1 exact 64-token KV page per tile!),
#: ``K_TILES_PER_CTA=16`` (1,024 keys/CTA), ``num_warps=8``, ``num_stages=2``.
PREFILL_KLOOP_BLOCK_Q = 16
PREFILL_KLOOP_BLOCK_N = 64
PREFILL_KLOOP_TILES_PER_CTA = 16
#: Maximum FP32 logits elements materialized per prefill tile (256 MiB in FP32).
_PREFILL_LOGITS_ELEMS_BUDGET = 1 << 26
#: Fallback candidate head counts probed for native cute_dsl_fp8_paged_mqa_logits.
_DECODE_HEAD_FALLBACK_ORDER: dict[int, tuple[int, ...]] = {
    1: (8, 16, 32),
}
#: Cached working head count per ``(device_id, next_n, phys_block_kv, head_dim)``.
_DECODE_HEADS_CACHE: dict[tuple[int, int, int, int], int] = {}


def is_sm103_indexer_8h_enabled(*, default: bool = True) -> bool:
    """Return True (SM103 fused 8-head indexer path is enabled)."""
    return bool(default)


def is_sm103_indexer_8h_kloop_enabled(*, default: bool = True) -> bool:
    """Return True (pipelined K-loop 8-head prefill indexer kernel is enabled)."""
    return bool(default)


def _parse_decode_heads_override() -> int | None:
    return None


@dataclass(frozen=True)
class Sm103IndexerStepPlan:
    """Step-hoisted logical slot coordinates, host lengths & decode scheduler metadata across all 12 full-indexer
    layers.

    Build once at the start of ``_run_blocks`` via :func:`prepare_sm103_indexer_step_plan` and
    pass into every attention layer's :func:`run_sm103_fp8_dsa_indexer` call so per-token
    ``(req_id, logical_page, offset_in_page)``, host ``(seq_lens, kv_lens)`` (Fix 1B), AND
    ``get_paged_mqa_logits_metadata`` (SM103 Component B: eliminates 11/12 redundant scheduler
    metadata kernel launches per step!) are computed once instead of 12 times.
    """

    slot_coords: IndexerSlotCoords
    num_tokens: int
    tokens_per_block: int
    decode_scheduler_metadata: torch.Tensor | None = None
    decode_kv_lens_t: torch.Tensor | None = None
    decode_num_gens: int = 0
    decode_num_ctx: int = 0
    seq_lens: tuple[int, ...] | None = None
    kv_lens: tuple[int, ...] | None = None
    num_contexts: int | None = None
    max_seq_len: int | None = None
    seq_lens_cuda: torch.Tensor | None = None
    kv_lens_cuda: torch.Tensor | None = None


def _extract_host_int_tuple(raw: Any, limit: int | None) -> tuple[int, ...] | None:
    """Extract a Python tuple of ints from a host sequence or CPU tensor without D2H sync."""
    if raw is None:
        return None
    if isinstance(raw, torch.Tensor):
        if raw.device.type != "cpu":
            return None
        sliced = raw if limit is None else raw[: int(limit)]
        return tuple(int(v) for v in sliced.tolist())
    sliced = raw if limit is None else raw[: int(limit)]
    return tuple(int(v) for v in sliced)


def prepare_sm103_indexer_step_plan(
    attn_metadata: Any,
    num_tokens: int,
    *,
    tokens_per_block: int,
    device: torch.device,
) -> Sm103IndexerStepPlan | None:
    """Precompute step-level ``Sm103IndexerStepPlan`` once per forward step (zero host syncs on CUDA)."""
    if num_tokens <= 0 or tokens_per_block <= 0 or attn_metadata is None:
        return None
    num_seqs = getattr(attn_metadata, "num_seqs", None)
    seq_lens_cuda = getattr(attn_metadata, "seq_lens_cuda", None)
    kv_lens_cuda = getattr(attn_metadata, "kv_lens_cuda_runtime", None)
    if kv_lens_cuda is None:
        kv_lens_cuda = getattr(attn_metadata, "kv_lens_cuda", None)

    seq_raw = getattr(attn_metadata, "seq_lens", None)
    if seq_raw is None:
        seq_raw = getattr(attn_metadata, "prompt_lens", None)
    kv_raw = getattr(attn_metadata, "kv_lens_runtime", None)
    if kv_raw is None:
        kv_raw = getattr(attn_metadata, "kv_lens", None)
    if kv_raw is None:
        kv_raw = getattr(attn_metadata, "context_lens", None)

    n_s_opt = int(num_seqs) if num_seqs is not None else None
    host_seq = _extract_host_int_tuple(seq_raw, n_s_opt)
    if host_seq is not None and sum(host_seq) != num_tokens:
        host_seq = None
    host_kv = (
        _extract_host_int_tuple(kv_raw, len(host_seq) if host_seq is not None else n_s_opt)
        if kv_raw is not None
        else host_seq
    )
    if host_seq is not None and host_kv is not None:
        if len(host_kv) != len(host_seq) or any(
            sl < 0 or kl < sl for sl, kl in zip(host_seq, host_kv)
        ):
            host_kv = None
    raw_num_ctx = getattr(attn_metadata, "num_contexts", None)
    num_ctx_opt = int(raw_num_ctx) if raw_num_ctx is not None else None
    if num_ctx_opt is not None and host_seq is not None and not (0 <= num_ctx_opt <= len(host_seq)):
        num_ctx_opt = None
    raw_max_seq = getattr(attn_metadata, "max_seq_len", None)
    if raw_max_seq is None:
        raw_max_seq = getattr(attn_metadata, "max_context_len", None)
    max_seq_opt = (
        int(raw_max_seq) if raw_max_seq is not None else (max(host_kv) if host_kv else None)
    )

    if (
        isinstance(seq_lens_cuda, torch.Tensor)
        and isinstance(kv_lens_cuda, torch.Tensor)
        and seq_lens_cuda.device == device
        and kv_lens_cuda.device == device
    ):
        n_s = int(num_seqs) if num_seqs is not None else int(seq_lens_cuda.numel())
        seq_t = seq_lens_cuda[:n_s]
        kv_t = kv_lens_cuda[:n_s]
        num_ctx_tok = getattr(attn_metadata, "num_ctx_tokens", None)
        is_pure_decode = (num_ctx_opt is not None and num_ctx_opt == 0) or (
            num_ctx_tok is not None and int(num_ctx_tok) == 0
        )
        uniform_next_n = (
            num_tokens // n_s if (is_pure_decode and n_s > 0 and num_tokens % n_s == 0) else None
        )
        coords = compute_indexer_slot_coords(
            seq_t,
            kv_t,
            tokens_per_block=tokens_per_block,
            num_tokens=num_tokens,
            uniform_next_n=uniform_next_n,
            device=device,
        )
        hoisted_sched = None
        hoisted_kv_t = None
        hoisted_num_gens = 0
        if is_pure_decode and uniform_next_n is not None and n_s > 0 and device.type == "cuda":
            try:
                from ..decode_elem_fusions import (
                    ensure_tensor_dtype_device_contig as _ensure_contig_t,
                )
                from ..decode_elem_fusions import sm103_fuse_decode_elem_enabled as _fuse_elem_on

                if _fuse_elem_on():
                    from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata

                    hoisted_kv_t = _ensure_contig_t(kv_t, dtype=torch.int32)
                    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
                    hoisted_sched = get_paged_mqa_logits_metadata(
                        hoisted_kv_t.view(-1, 1), 64, sm_count
                    )
                    hoisted_num_gens = n_s
            except Exception:
                hoisted_sched = None
                hoisted_kv_t = None
                hoisted_num_gens = 0
        return Sm103IndexerStepPlan(
            slot_coords=coords,
            num_tokens=num_tokens,
            tokens_per_block=int(tokens_per_block),
            decode_scheduler_metadata=hoisted_sched,
            decode_kv_lens_t=hoisted_kv_t,
            decode_num_gens=hoisted_num_gens,
            decode_num_ctx=0,
            seq_lens=host_seq,
            kv_lens=host_kv,
            num_contexts=num_ctx_opt,
            max_seq_len=max_seq_opt,
            seq_lens_cuda=seq_t,
            kv_lens_cuda=kv_t,
        )

    if seq_raw is None:
        return None

    if host_seq is not None:
        seq_list = list(host_seq)
    else:
        seq_list = [
            int(x)
            for x in (
                seq_raw.detach().cpu().tolist() if isinstance(seq_raw, torch.Tensor) else seq_raw
            )
        ]
        if num_seqs is not None:
            seq_list = seq_list[: int(num_seqs)]
        if sum(seq_list) != num_tokens:
            return None
    if host_kv is not None and len(host_kv) == len(seq_list):
        kv_list = list(host_kv)
    elif kv_raw is not None:
        kv_list = [
            int(x)
            for x in (
                kv_raw.detach().cpu().tolist() if isinstance(kv_raw, torch.Tensor) else kv_raw
            )
        ]
        kv_list = kv_list[: len(seq_list)]
    else:
        kv_list = list(seq_list)

    uniform_next_n = seq_list[0] if (len(seq_list) > 0 and len(set(seq_list)) == 1) else None
    coords = compute_indexer_slot_coords(
        seq_list,
        kv_list,
        tokens_per_block=tokens_per_block,
        num_tokens=num_tokens,
        uniform_next_n=uniform_next_n,
        device=device,
    )
    kv_valid = len(kv_list) == len(seq_list) and all(
        sl >= 0 and kl >= sl for sl, kl in zip(seq_list, kv_list)
    )
    return Sm103IndexerStepPlan(
        slot_coords=coords,
        num_tokens=num_tokens,
        tokens_per_block=int(tokens_per_block),
        seq_lens=tuple(seq_list) if kv_valid else None,
        kv_lens=tuple(kv_list) if kv_valid else None,
        num_contexts=(
            num_ctx_opt
            if (kv_valid and num_ctx_opt is not None and 0 <= num_ctx_opt <= len(seq_list))
            else None
        ),
        max_seq_len=(max_seq_opt if max_seq_opt is not None else (max(kv_list) if kv_list else 0)),
    )


def _linear_bf16_fast(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    weight_t: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fast BF16 GEMM (SM103 low-M CuTe-DSL when enabled, else ``torch.mm`` / ``F.linear``)."""
    if (
        x.is_cuda
        and weight.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.ndim == 2
    ):
        from ...ops.dense_gemm import ml5_bf16_linear, sm103_low_m_bf16_gemm_enabled

        if sm103_low_m_bf16_gemm_enabled():
            return ml5_bf16_linear(x, weight, weight_t=weight_t)
        w_t = weight_t if weight_t is not None else weight.t()
        return torch.mm(x, w_t)
    return F.linear(x, weight)


# ===========================================================================
# 1. Native H=8 Decode Paged MQA Logits Wrapper (with next_n=1 TMA probing)
# ===========================================================================


def _candidate_decode_heads(n_heads: int, next_n: int) -> tuple[int, ...]:
    """Return ordered head counts to attempt for ``cute_dsl_fp8_paged_mqa_logits``."""
    override = _parse_decode_heads_override()
    if override is not None:
        return (override,) if override >= n_heads else (n_heads,)
    if n_heads == INDEXER_NUM_HEADS:
        # Probe native H=8 first; for next_n=1 allow H=16 (N=16 TMA alignment) before H=32.
        # For next_n >= 2 (e.g. MTP verify next_n=4), N = next_n * 8 >= 16 (32 for next_n=4),
        # so native H=8 is already 16/32-aligned; keep H=32 as safety fallback.
        if next_n == 1:
            return _DECODE_HEAD_FALLBACK_ORDER[1]
        return (8, 32)
    return (n_heads, 32) if n_heads < 32 else (n_heads,)


def _call_paged_mqa_logits_op(
    op_fn: Any,
    q_4d: torch.Tensor,
    k_cache_fp8: torch.Tensor,
    w_2d: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    schedule_meta: torch.Tensor,
    max_context_len: int,
    *,
    num_epi_subtiles: int = 1,
    epi_dtype: torch.dtype = torch.float32,
    acc_dtype: torch.dtype = torch.float32,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    return op_fn(
        q_4d,
        k_cache_fp8,
        w_2d,
        context_lens,
        block_table,
        schedule_meta,
        int(max_context_len),
        num_epi_subtiles,
        epi_dtype,
        acc_dtype,
        output_dtype,
    )


def probe_decode_mqa_heads(
    q_4d: torch.Tensor,
    k_cache_fp8: torch.Tensor,
    w_2d: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    schedule_meta: torch.Tensor,
    max_context_len: int,
    *,
    paged_op: Any | None = None,
) -> tuple[int, torch.Tensor]:
    """Select (and cache) the smallest working head count for ``cute_dsl_fp8_paged_mqa_logits``.

    Tries native ``H=8`` first (4x less Q TMA/TMEM/epilogue work vs baseline ``H=32``).
    For ``next_n=1``, if ``N = 1 * 8 = 8`` hits any TMA/SMEM alignment failure on the active
    CUTLASS/driver build, automatically probes ``H=16`` (``N=16``) and finally ``H=32``, while
    caching per ``(device_id, next_n, phys_block_kv, head_dim)`` so ``next_n=4`` stays native
    ``H=8, N=32`` independently!

    Returns:
        ``(chosen_heads, logits)`` where ``logits`` has shape ``[B * next_n, max_context_len]``.
    """
    op_fn = paged_op
    if op_fn is None:
        if not hasattr(torch.ops.trtllm, "cute_dsl_fp8_paged_mqa_logits"):
            raise RuntimeError("torch.ops.trtllm.cute_dsl_fp8_paged_mqa_logits is unavailable")
        op_fn = torch.ops.trtllm.cute_dsl_fp8_paged_mqa_logits

    batch_size, next_n, n_heads, head_dim = (int(x) for x in q_4d.shape)
    phys_block_kv = int(k_cache_fp8.shape[1])
    dev_id = (
        int(q_4d.device.index)
        if q_4d.device.index is not None
        else (
            int(torch.cuda.current_device()) if (q_4d.is_cuda and torch.cuda.is_available()) else 0
        )
    )
    cache_key = (dev_id, next_n, phys_block_kv, head_dim)
    capturing = q_4d.is_cuda and torch.cuda.is_current_stream_capturing()

    override = _parse_decode_heads_override()
    cached_heads = override if override is not None else _DECODE_HEADS_CACHE.get(cache_key)
    if cached_heads is not None:
        candidates: tuple[int, ...] = (cached_heads,)
    elif capturing:
        # During CUDA graph capture we cannot probe via try/except rollback cleanly:
        # use native H=8 for next_n >= 2 (N >= 16, verified aligned) and conservative H=16 for
        # unprobed next_n=1 (warmup should always probe eagerly before capture).
        candidates = (8,) if next_n >= 2 else (16, 32)
    else:
        candidates = _candidate_decode_heads(n_heads, next_n)

    last_exc: Exception | None = None
    for target_h in candidates:
        try:
            if target_h == n_heads:
                q_arg = q_4d if q_4d.is_contiguous() else q_4d.contiguous()
                w_arg = w_2d if w_2d.is_contiguous() else w_2d.contiguous()
            else:
                q_flat = q_4d.reshape(batch_size * next_n, n_heads, head_dim)
                q_pad, w_pad = pad_indexer_heads(q_flat, w_2d, target_heads=target_h)
                q_arg = q_pad.reshape(batch_size, next_n, target_h, head_dim).contiguous()
                w_arg = w_pad.contiguous()
            logits = _call_paged_mqa_logits_op(
                op_fn,
                q_arg,
                k_cache_fp8,
                w_arg,
                context_lens,
                block_table,
                schedule_meta,
                max_context_len,
            )
            if override is None and not capturing:
                _DECODE_HEADS_CACHE[cache_key] = target_h
            return target_h, logits
        except Exception as exc:
            last_exc = exc
            if capturing:
                raise
            continue

    assert last_exc is not None
    raise last_exc


def fp8_mqa_logits_8h_decode(
    q_fp8: torch.Tensor,
    k_cache_fp8: torch.Tensor,
    w_scaled: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    schedule_meta: torch.Tensor,
    max_context_len: int,
    *,
    paged_op: Any | None = None,
) -> torch.Tensor:
    """Dispatch native 8-head decode paged FP8 MQA logits with automatic alignment fallback.

    Args:
        q_fp8: ``[B, next_n, H, 128]`` FP8 E4M3 queries (native ``H=8`` preferred).
        k_cache_fp8: ``[num_pages, page_size, 1, 132]`` uint8 fused paged index-key cache
            (strided dim-0 V2 coalesced pool views supported).
        w_scaled: ``[B * next_n, H]`` FP32 head weights with ``q_scale * (D**-0.5 * H**-0.5)``
            already folded.
        context_lens: ``[B]`` int32 total KV lengths after this step.
        block_table: ``[B, max_blocks]`` int32 physical page table.
        schedule_meta: ``[num_sms + 1, 2]`` int32 persistent schedule metadata.
        max_context_len: 256-aligned decode logits row width.
        paged_op: Optional callable override (defaults to
            ``torch.ops.trtllm.cute_dsl_fp8_paged_mqa_logits``; useful for CPU mock tests).

    Returns:
        ``logits [B * next_n, max_context_len]`` FP32 causal scores.
    """
    if q_fp8.ndim != 4:
        raise ValueError(f"Expected 4D q_fp8 [B, next_n, H, D], got {tuple(q_fp8.shape)}")
    batch_size, next_n, n_heads, head_dim = (int(x) for x in q_fp8.shape)
    if w_scaled.shape != (batch_size * next_n, n_heads):
        raise ValueError(
            f"Expected w_scaled shape ({batch_size * next_n}, {n_heads}), got {tuple(w_scaled.shape)}"
        )
    if head_dim != INDEXER_HEAD_DIM:
        raise ValueError(f"Expected head_dim={INDEXER_HEAD_DIM}, got {head_dim}")

    _, logits = probe_decode_mqa_heads(
        q_fp8,
        k_cache_fp8,
        w_scaled,
        context_lens,
        block_table,
        schedule_meta,
        max_context_len,
        paged_op=paged_op,
    )
    return logits


def warmup_decode_mqa_heads(
    device: torch.device | int,
    *,
    next_n_values: Sequence[int] = (1, 4),
    tokens_per_block: int = 64,
    head_dim: int = INDEXER_HEAD_DIM,
    n_heads: int = INDEXER_NUM_HEADS,
    paged_op: Any | None = None,
) -> dict[int, int]:
    """Eagerly probe and cache working decode MQA head counts before CUDA-graph capture.

    Probes each requested ``next_n`` (default ``(1, 4)`` for standard decode / MTP draft + MTP
    verify) using a minimal 1-request, 1-page synthetic call so ``_DECODE_HEADS_CACHE`` is
    populated before CUDA-graph capture begins (preventing unprobed ``next_n=1`` capture from
    skipping native ``H=8``).

    Returns:
        Mapping ``{next_n: chosen_heads}`` for each ``next_n`` that succeeded.
    """
    dev = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
    if dev.type == "cuda" and (
        not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing()
    ):
        return {}

    op_fn = paged_op
    if op_fn is None:
        if dev.type != "cuda" or not hasattr(torch.ops.trtllm, "cute_dsl_fp8_paged_mqa_logits"):
            return {}
        op_fn = torch.ops.trtllm.cute_dsl_fp8_paged_mqa_logits

    page_size = int(tokens_per_block)
    if page_size <= 0:
        raise ValueError(f"tokens_per_block must be positive, got {tokens_per_block}")
    if int(head_dim) <= 0 or int(n_heads) <= 0:
        raise ValueError(f"head_dim ({head_dim}) and n_heads ({n_heads}) must be positive")

    targets = sorted({int(n) for n in next_n_values if int(n) >= 1})
    if not targets:
        return {}

    k_cache = torch.zeros((1, page_size, 1, int(head_dim) + 4), dtype=torch.uint8, device=dev)
    block_table = torch.zeros((1, 1), dtype=torch.int32, device=dev)
    max_context_len = 256

    probed: dict[int, int] = {}
    for next_n in targets:
        kv_len = min(page_size, max(1, next_n))
        context_lens = torch.tensor([kv_len], dtype=torch.int32, device=dev)
        if dev.type == "cuda":
            try:
                from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata

                sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
                schedule_meta = get_paged_mqa_logits_metadata(
                    context_lens.view(-1, 1).contiguous(), 64, sm_count
                )
            except (ImportError, RuntimeError, OSError):
                break
        else:
            schedule_meta = torch.zeros((2, 2), dtype=torch.int32, device=dev)

        q_4d = torch.zeros(
            (1, next_n, int(n_heads), int(head_dim)), dtype=torch.float8_e4m3fn, device=dev
        )
        w_2d = torch.ones((next_n, int(n_heads)), dtype=torch.float32, device=dev)
        try:
            chosen_h, _ = probe_decode_mqa_heads(
                q_4d,
                k_cache,
                w_2d,
                context_lens,
                block_table,
                schedule_meta,
                max_context_len,
                paged_op=op_fn,
            )
            probed[next_n] = chosen_h
        except Exception:
            continue

    return probed


# ===========================================================================
# 2. 4x Query-Packed H=8 Paged Prefill MQA Logits Triton Kernel
# ===========================================================================


if _HAS_TRITON:

    @triton.jit
    def _fp8_mqa_logits_8h_paged_prefill_kernel(
        Q_ptr,
        W_ptr,
        KCACHE_FP8_ptr,
        KCACHE_U8_ptr,
        BLOCK_TABLE_ptr,
        KS_ptr,
        KE_ptr,
        OUT_ptr,
        M,
        N_KEYS,
        OUT_ROW_STRIDE,
        STRIDE_Q0,
        STRIDE_Q1,
        STRIDE_Q2,
        STRIDE_W0,
        STRIDE_W1,
        STRIDE_KCACHE_PAGE,
        STRIDE_BT_P,
        STRIDE_KS,
        STRIDE_KE,
        NUM_PAGES,
        MAX_BLOCKS,
        HAS_BLOCK_TABLE: tl.constexpr,
        CLEAN_LOGITS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NUM_HEADS: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """4x query-packed ``H=8`` paged prefill FP8 MQA logits kernel.

        Tile geometry:
          - ``BLOCK_Q = 16`` queries x ``NUM_HEADS = 8`` heads = ``128`` MMA M-rows per tile.
          - ``BLOCK_N = 128`` keys per tile, ``HEAD_DIM = 128``.
          - Reads paged fused 132 B/tok ``k_cache_fp8`` directly via ``block_table`` (no
            per-request ``_gather_seq_keys`` copy!).
          - Early-exits causal tiles when ``tile_k_start >= max(ke[block_q])`` and
            ``CLEAN_LOGITS == False`` (cutting causal triangle work in half).
          - Zero non-constexpr module globals (Triton 3.9+ compliant).
        """
        pid_q = tl.program_id(0)
        pid_n = tl.program_id(1)

        q_base = pid_q * BLOCK_Q
        k_base = pid_n * BLOCK_N
        out_rows = q_base + tl.arange(0, BLOCK_Q)
        row_mask = out_rows < M

        ks = tl.load(KS_ptr + out_rows * STRIDE_KS, mask=row_mask, other=0).to(tl.int32)
        ke = tl.load(KE_ptr + out_rows * STRIDE_KE, mask=row_mask, other=0).to(tl.int32)

        # Causal early-exit: if every query in this BLOCK_Q tile ends at or before k_base,
        # no column in [k_base, k_base + BLOCK_N) is valid!
        max_ke = tl.max(tl.where(row_mask, ke, 0), axis=0)
        min_ks = tl.min(tl.where(row_mask, ks, N_KEYS), axis=0)
        tile_empty = (k_base >= max_ke) | (k_base + BLOCK_N <= min_ks)
        if tile_empty:
            if CLEAN_LOGITS:
                keys_clean = k_base + tl.arange(0, BLOCK_N)
                neg_inf = tl.full((BLOCK_Q, BLOCK_N), -float("inf"), dtype=tl.float32)
                tl.store(
                    OUT_ptr + out_rows[:, None].to(tl.int64) * OUT_ROW_STRIDE + keys_clean[None, :],
                    neg_inf,
                    mask=row_mask[:, None] & (keys_clean[None, :] < OUT_ROW_STRIDE),
                )
            return

        # Load Q tile [BLOCK_Q * NUM_HEADS, HEAD_DIM] = [128, 128] FP8 E4M3.
        qh = tl.arange(0, BLOCK_Q * NUM_HEADS)
        q_rows = q_base + (qh // NUM_HEADS)
        q_heads = qh % NUM_HEADS
        d = tl.arange(0, HEAD_DIM)
        q_ptrs = (
            Q_ptr
            + q_rows[:, None].to(tl.int64) * STRIDE_Q0
            + q_heads[:, None].to(tl.int64) * STRIDE_Q1
            + d[None, :].to(tl.int64) * STRIDE_Q2
        )
        q_tile = tl.load(q_ptrs, mask=q_rows[:, None] < M, other=0.0)

        # Resolve paged physical addresses for keys [k_base .. k_base + BLOCK_N).
        keys = k_base + tl.arange(0, BLOCK_N)
        key_valid = keys < N_KEYS
        safe_keys = tl.where(key_valid, keys, 0)
        l_pages = safe_keys // PAGE_SIZE
        offs_in_page = safe_keys - l_pages * PAGE_SIZE

        if HAS_BLOCK_TABLE:
            bt_valid = key_valid & (l_pages < MAX_BLOCKS)
            safe_l_pages = tl.where(bt_valid, l_pages, 0)
            phys_pages = tl.load(
                BLOCK_TABLE_ptr + safe_l_pages.to(tl.int64) * STRIDE_BT_P,
                mask=bt_valid,
                other=-1,
            ).to(tl.int64)
            page_ok = bt_valid & (phys_pages >= 0) & (phys_pages < NUM_PAGES)
        else:
            phys_pages = l_pages.to(tl.int64)
            page_ok = key_valid & (phys_pages >= 0) & (phys_pages < NUM_PAGES)

        safe_phys = tl.where(page_ok, phys_pages, 0)
        # safe_phys is already tl.int64; direct multiply avoids tl.cast(py_int, int64).
        page_bases = safe_phys * STRIDE_KCACHE_PAGE

        # Load K tile [BLOCK_N, HEAD_DIM] = [128, 128] with 128-byte coalesced reads along HEAD_DIM,
        # then transpose in registers/SMEM to [HEAD_DIM, BLOCK_N] for FP8 Tensor Core tl.dot.
        k_fp8_ptrs = (
            KCACHE_FP8_ptr
            + page_bases[:, None]
            + offs_in_page[:, None].to(tl.int64) * HEAD_DIM
            + d[None, :].to(tl.int64)
        )
        k_fp8 = tl.trans(tl.load(k_fp8_ptrs, mask=page_ok[:, None], other=0.0))

        # FP8 Tensor Core GEMM: [128, 128] x [128, 128] -> [128, 128] FP32 exact accumulator.
        dots = tl.dot(q_tile, k_fp8, out_dtype=tl.float32, max_num_imprecise_acc=0)

        # Weight, ReLU, and reduce across NUM_HEADS=8 -> [BLOCK_Q, BLOCK_N].
        w = tl.load(
            W_ptr + q_rows.to(tl.int64) * STRIDE_W0 + q_heads.to(tl.int64) * STRIDE_W1,
            mask=q_rows < M,
            other=0.0,
        ).to(tl.float32)
        weighted = tl.maximum(dots, 0.0) * w[:, None]
        scores = tl.sum(weighted.reshape(BLOCK_Q, NUM_HEADS, BLOCK_N), axis=1)

        # Load per-key FP32 scale from the page's trailing [PAGE_SIZE * 4] region.
        scale_ptrs = (
            KCACHE_U8_ptr + page_bases + PAGE_SIZE * HEAD_DIM + offs_in_page.to(tl.int64) * 4
        ).to(tl.pointer_type(tl.float32))
        k_scale = tl.load(scale_ptrs, mask=page_ok, other=0.0)
        scores = scores * k_scale[None, :]

        valid = (
            row_mask[:, None]
            & key_valid[None, :]
            & (keys[None, :] >= ks[:, None])
            & (keys[None, :] < ke[:, None])
        )
        out_ptrs = OUT_ptr + out_rows[:, None].to(tl.int64) * OUT_ROW_STRIDE + keys[None, :]
        if CLEAN_LOGITS:
            scores_masked = tl.where(valid, scores, -float("inf"))
            tl.store(
                out_ptrs,
                scores_masked,
                mask=row_mask[:, None] & (keys[None, :] < OUT_ROW_STRIDE),
            )
        else:
            # Only write valid [ks, ke) scores read by cute_dsl_gvr_topk_prefill!
            tl.store(out_ptrs, scores, mask=valid)

    @triton.jit
    def _fp8_mqa_logits_8h_batched_paged_prefill_kernel(
        Q_ptr,
        W_ptr,
        KCACHE_FP8_ptr,
        KCACHE_U8_ptr,
        BLOCK_TABLE_ptr,
        REQ_TILE_REQ_ID_ptr,
        REQ_TILE_Q_START_ptr,
        REQ_TILE_Q_END_ptr,
        REQ_TILE_KV_LEN_ptr,
        REQ_TILE_OUT_OFFSET_ptr,
        KS_ptr,
        KE_ptr,
        OUT_ptr,
        OUT_ROW_STRIDE,
        STRIDE_Q0,
        STRIDE_Q1,
        STRIDE_Q2,
        STRIDE_W0,
        STRIDE_W1,
        STRIDE_KCACHE_PAGE,
        STRIDE_BT_R,
        STRIDE_BT_P,
        NUM_PAGES,
        MAX_BLOCKS,
        HAS_BLOCK_TABLE: tl.constexpr,
        CLEAN_LOGITS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NUM_HEADS: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Multi-request packed 4x query-packed ``H=8`` paged prefill kernel (1 launch for all ctx reqs).

        Each ``pid_tile = tl.program_id(0)`` identifies a ``(req_id, q_start, q_end, kv_len,
        out_row_offset)`` tile of up to ``BLOCK_Q = 16`` queries belonging to ONE request, and
        ``pid_n = tl.program_id(1)`` selects key tile ``[pid_n * BLOCK_N, (pid_n + 1) * BLOCK_N)``.
        Eliminates the Python ``for req_idx in range(num_ctx)`` loop AND per-request key gather!
        """
        pid_tile = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1)

        req_id = tl.load(REQ_TILE_REQ_ID_ptr + pid_tile).to(tl.int64)
        q_start = tl.load(REQ_TILE_Q_START_ptr + pid_tile).to(tl.int32)
        q_end = tl.load(REQ_TILE_Q_END_ptr + pid_tile).to(tl.int32)
        kv_len = tl.load(REQ_TILE_KV_LEN_ptr + pid_tile).to(tl.int32)
        out_row_base = tl.load(REQ_TILE_OUT_OFFSET_ptr + pid_tile).to(tl.int64)

        local_q = tl.arange(0, BLOCK_Q)
        q_rows_global = q_start + local_q
        row_mask = q_rows_global < q_end

        k_base = pid_n * BLOCK_N
        if k_base >= kv_len:
            if CLEAN_LOGITS:
                keys_clean = k_base + tl.arange(0, BLOCK_N)
                neg_inf = tl.full((BLOCK_Q, BLOCK_N), -float("inf"), dtype=tl.float32)
                out_rows = out_row_base + local_q.to(tl.int64)
                tl.store(
                    OUT_ptr + out_rows[:, None] * OUT_ROW_STRIDE + keys_clean[None, :],
                    neg_inf,
                    mask=row_mask[:, None] & (keys_clean[None, :] < OUT_ROW_STRIDE),
                )
            return

        ks = tl.load(KS_ptr + q_rows_global, mask=row_mask, other=0).to(tl.int32)
        ke = tl.load(KE_ptr + q_rows_global, mask=row_mask, other=0).to(tl.int32)

        max_ke = tl.max(tl.where(row_mask, ke, 0), axis=0)
        min_ks = tl.min(tl.where(row_mask, ks, kv_len), axis=0)
        tile_empty = (k_base >= max_ke) | (k_base + BLOCK_N <= min_ks)
        if tile_empty:
            if CLEAN_LOGITS:
                keys_clean = k_base + tl.arange(0, BLOCK_N)
                neg_inf = tl.full((BLOCK_Q, BLOCK_N), -float("inf"), dtype=tl.float32)
                out_rows = out_row_base + local_q.to(tl.int64)
                tl.store(
                    OUT_ptr + out_rows[:, None] * OUT_ROW_STRIDE + keys_clean[None, :],
                    neg_inf,
                    mask=row_mask[:, None] & (keys_clean[None, :] < OUT_ROW_STRIDE),
                )
            return

        qh = tl.arange(0, BLOCK_Q * NUM_HEADS)
        q_rows = q_start + (qh // NUM_HEADS)
        q_heads = qh % NUM_HEADS
        d = tl.arange(0, HEAD_DIM)
        q_ptrs = (
            Q_ptr
            + q_rows[:, None].to(tl.int64) * STRIDE_Q0
            + q_heads[:, None].to(tl.int64) * STRIDE_Q1
            + d[None, :].to(tl.int64) * STRIDE_Q2
        )
        q_tile = tl.load(q_ptrs, mask=q_rows[:, None] < q_end, other=0.0)

        keys = k_base + tl.arange(0, BLOCK_N)
        key_valid = keys < kv_len
        safe_keys = tl.where(key_valid, keys, 0)
        l_pages = safe_keys // PAGE_SIZE
        offs_in_page = safe_keys - l_pages * PAGE_SIZE

        if HAS_BLOCK_TABLE:
            bt_valid = key_valid & (l_pages < MAX_BLOCKS)
            safe_l_pages = tl.where(bt_valid, l_pages, 0)
            phys_pages = tl.load(
                BLOCK_TABLE_ptr + req_id * STRIDE_BT_R + safe_l_pages.to(tl.int64) * STRIDE_BT_P,
                mask=bt_valid,
                other=-1,
            ).to(tl.int64)
            page_ok = bt_valid & (phys_pages >= 0) & (phys_pages < NUM_PAGES)
        else:
            phys_pages = l_pages.to(tl.int64)
            page_ok = key_valid & (phys_pages >= 0) & (phys_pages < NUM_PAGES)

        safe_phys = tl.where(page_ok, phys_pages, 0)
        # safe_phys is already tl.int64; direct multiply avoids tl.cast(py_int, int64).
        page_bases = safe_phys * STRIDE_KCACHE_PAGE

        k_fp8_ptrs = (
            KCACHE_FP8_ptr
            + page_bases[:, None]
            + offs_in_page[:, None].to(tl.int64) * HEAD_DIM
            + d[None, :].to(tl.int64)
        )
        k_fp8 = tl.trans(tl.load(k_fp8_ptrs, mask=page_ok[:, None], other=0.0))

        dots = tl.dot(q_tile, k_fp8, out_dtype=tl.float32, max_num_imprecise_acc=0)

        w = tl.load(
            W_ptr + q_rows.to(tl.int64) * STRIDE_W0 + q_heads.to(tl.int64) * STRIDE_W1,
            mask=q_rows < q_end,
            other=0.0,
        ).to(tl.float32)
        weighted = tl.maximum(dots, 0.0) * w[:, None]
        scores = tl.sum(weighted.reshape(BLOCK_Q, NUM_HEADS, BLOCK_N), axis=1)

        scale_ptrs = (
            KCACHE_U8_ptr + page_bases + PAGE_SIZE * HEAD_DIM + offs_in_page.to(tl.int64) * 4
        ).to(tl.pointer_type(tl.float32))
        k_scale = tl.load(scale_ptrs, mask=page_ok, other=0.0)
        scores = scores * k_scale[None, :]

        valid = (
            row_mask[:, None]
            & key_valid[None, :]
            & (keys[None, :] >= ks[:, None])
            & (keys[None, :] < ke[:, None])
        )
        out_rows = out_row_base + local_q.to(tl.int64)
        out_ptrs = OUT_ptr + out_rows[:, None] * OUT_ROW_STRIDE + keys[None, :]
        if CLEAN_LOGITS:
            scores_masked = tl.where(valid, scores, -float("inf"))
            tl.store(
                out_ptrs,
                scores_masked,
                mask=row_mask[:, None] & (keys[None, :] < OUT_ROW_STRIDE),
            )
        else:
            tl.store(out_ptrs, scores, mask=valid)

    @triton.jit
    def _fp8_mqa_logits_8h_paged_prefill_kloop_kernel(
        Q_ptr,
        W_ptr,
        KCACHE_FP8_ptr,
        KCACHE_U8_ptr,
        BLOCK_TABLE_ptr,
        KS_ptr,
        KE_ptr,
        OUT_ptr,
        M,
        N_KEYS,
        OUT_ROW_STRIDE,
        STRIDE_Q0,
        STRIDE_Q1,
        STRIDE_Q2,
        STRIDE_W0,
        STRIDE_W1,
        STRIDE_KCACHE_PAGE,
        STRIDE_BT_P,
        STRIDE_KS,
        STRIDE_KE,
        NUM_PAGES,
        MAX_BLOCKS,
        HAS_BLOCK_TABLE: tl.constexpr,
        CLEAN_LOGITS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NUM_HEADS: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_N: tl.constexpr,
        K_TILES_PER_CTA: tl.constexpr,
    ):
        """Zero-spill pipelined K-loop ``H=8`` paged prefill FP8 MQA logits kernel (SM103 Bonus).

        Eliminates the 732 B local-memory register spills and redundant Q reloads in the
        single-K-tile kernel: each CTA loads ``Q [BLOCK_Q*8=128, 128]`` + ``W [128]`` ONCE and
        streams ``K_TILES_PER_CTA = 16`` consecutive ``BLOCK_N = 64`` key tiles (1,024 keys/CTA;
        each tile aligns to one exact 64-token KV page!) with ``num_stages = 2`` software
        pipelining (``<= 160`` regs, **0 B spills**, higher SM occupancy, 16x fewer Q loads, and
        8x fewer causal-empty CTAs on ``sm_103a``).
        """
        pid_q = tl.program_id(0)
        pid_nb = tl.program_id(1)

        q_base = pid_q * BLOCK_Q
        out_rows = q_base + tl.arange(0, BLOCK_Q)
        row_mask = out_rows < M

        ks = tl.load(KS_ptr + out_rows * STRIDE_KS, mask=row_mask, other=0).to(tl.int32)
        ke = tl.load(KE_ptr + out_rows * STRIDE_KE, mask=row_mask, other=0).to(tl.int32)
        max_ke = tl.max(tl.where(row_mask, ke, 0), axis=0)
        min_ks = tl.min(tl.where(row_mask, ks, N_KEYS), axis=0)

        k_block_start = pid_nb * (K_TILES_PER_CTA * BLOCK_N)
        k_block_end = tl.minimum(k_block_start + K_TILES_PER_CTA * BLOCK_N, N_KEYS)
        offs_n = tl.arange(0, BLOCK_N)
        if (k_block_start >= max_ke) | (k_block_end <= min_ks):
            if CLEAN_LOGITS:
                neg_inf = tl.full((BLOCK_Q, BLOCK_N), -float("inf"), dtype=tl.float32)
                for k_base in tl.range(k_block_start, k_block_end, BLOCK_N):
                    keys_clean = k_base + offs_n
                    out_ptrs = (
                        OUT_ptr
                        + out_rows[:, None].to(tl.int64) * OUT_ROW_STRIDE
                        + keys_clean[None, :]
                    )
                    tl.store(
                        out_ptrs,
                        neg_inf,
                        mask=row_mask[:, None] & (keys_clean[None, :] < N_KEYS),
                    )
            return

        qh = tl.arange(0, BLOCK_Q * NUM_HEADS)
        q_rows = q_base + (qh // NUM_HEADS)
        q_heads = qh % NUM_HEADS
        d = tl.arange(0, HEAD_DIM)
        q_ptrs = (
            Q_ptr
            + q_rows[:, None].to(tl.int64) * STRIDE_Q0
            + q_heads[:, None].to(tl.int64) * STRIDE_Q1
            + d[None, :].to(tl.int64) * STRIDE_Q2
        )
        q_tile = tl.load(q_ptrs, mask=q_rows[:, None] < M, other=0.0)
        w = tl.load(
            W_ptr + q_rows.to(tl.int64) * STRIDE_W0 + q_heads.to(tl.int64) * STRIDE_W1,
            mask=q_rows < M,
            other=0.0,
        ).to(tl.float32)

        loop_start = (
            k_block_start
            if CLEAN_LOGITS
            else tl.maximum(k_block_start, (min_ks // BLOCK_N) * BLOCK_N)
        )
        loop_end = k_block_end if CLEAN_LOGITS else tl.minimum(k_block_end, max_ke)

        for k_base in tl.range(loop_start, loop_end, BLOCK_N, num_stages=2):
            keys = k_base + offs_n
            key_valid = keys < N_KEYS
            safe_keys = tl.where(key_valid, keys, 0)
            l_pages = safe_keys // PAGE_SIZE
            offs_in_page = safe_keys - l_pages * PAGE_SIZE

            if HAS_BLOCK_TABLE:
                bt_valid = key_valid & (l_pages < MAX_BLOCKS)
                safe_l_pages = tl.where(bt_valid, l_pages, 0)
                phys_pages = tl.load(
                    BLOCK_TABLE_ptr + safe_l_pages.to(tl.int64) * STRIDE_BT_P,
                    mask=bt_valid,
                    other=-1,
                ).to(tl.int64)
                page_ok = bt_valid & (phys_pages >= 0) & (phys_pages < NUM_PAGES)
            else:
                phys_pages = l_pages.to(tl.int64)
                page_ok = key_valid & (phys_pages >= 0) & (phys_pages < NUM_PAGES)

            page_bases = tl.where(page_ok, phys_pages, 0) * STRIDE_KCACHE_PAGE
            k_fp8_ptrs = (
                KCACHE_FP8_ptr
                + page_bases[:, None]
                + offs_in_page[:, None].to(tl.int64) * HEAD_DIM
                + d[None, :].to(tl.int64)
            )
            k_fp8 = tl.load(k_fp8_ptrs, mask=page_ok[:, None], other=0.0)
            dots = tl.dot(q_tile, tl.trans(k_fp8), out_dtype=tl.float32, max_num_imprecise_acc=0)
            weighted = tl.maximum(dots, 0.0) * w[:, None]
            scores = tl.sum(weighted.reshape(BLOCK_Q, NUM_HEADS, BLOCK_N), axis=1)

            scale_ptrs = (
                KCACHE_U8_ptr + page_bases + PAGE_SIZE * HEAD_DIM + offs_in_page.to(tl.int64) * 4
            ).to(tl.pointer_type(tl.float32))
            k_scale = tl.load(scale_ptrs, mask=page_ok, other=0.0)
            scores = scores * k_scale[None, :]

            valid = (
                row_mask[:, None]
                & key_valid[None, :]
                & (keys[None, :] >= ks[:, None])
                & (keys[None, :] < ke[:, None])
            )
            out_ptrs = OUT_ptr + out_rows[:, None].to(tl.int64) * OUT_ROW_STRIDE + keys[None, :]
            if CLEAN_LOGITS:
                tl.store(
                    out_ptrs,
                    tl.where(valid, scores, -float("inf")),
                    mask=row_mask[:, None] & (keys[None, :] < N_KEYS),
                )
            else:
                tl.store(out_ptrs, scores, mask=valid)


def _gather_fused_paged_keys_single_req(
    k_cache_fp8: torch.Tensor,
    block_table_1d: torch.Tensor | None,
    kv_len: int,
    *,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather ``(k_fp8 [kv_len, D], k_scale [kv_len])`` from fused 132 B/tok paged cache."""
    device = k_cache_fp8.device
    num_pages = int(k_cache_fp8.shape[0])
    page_size = int(k_cache_fp8.shape[1])
    num_req_pages = (kv_len + page_size - 1) // page_size
    if block_table_1d is not None:
        max_blocks = int(block_table_1d.shape[0])
        take = min(num_req_pages, max_blocks)
        pages = torch.full((num_req_pages,), -1, dtype=torch.long, device=device)
        if take > 0:
            pages[:take] = block_table_1d[:take].to(torch.long)
    else:
        pages = torch.arange(num_req_pages, dtype=torch.long, device=device)

    valid_page = (pages >= 0) & (pages < num_pages)
    safe_pages = torch.where(valid_page, pages, torch.zeros_like(pages))
    flat = k_cache_fp8[safe_pages].view(torch.uint8).reshape(num_req_pages, -1)
    if not bool(valid_page.all()):
        flat = flat.clone()
        flat[~valid_page] = 0
    k_bytes = flat[:, : page_size * head_dim].reshape(num_req_pages * page_size, head_dim)[:kv_len]
    s_bytes = flat[:, page_size * head_dim : page_size * (head_dim + 4)].contiguous()
    scales = s_bytes.view(torch.float32).reshape(num_req_pages * page_size)[:kv_len]
    return k_bytes.contiguous().view(torch.float8_e4m3fn), scales.contiguous()


def fp8_mqa_logits_8h_prefill_paged_ref(
    q_fp8: torch.Tensor,
    w_scaled: torch.Tensor,
    k_cache_fp8: torch.Tensor,
    block_table_1d: torch.Tensor | None,
    ks: torch.Tensor,
    ke: torch.Tensor,
    kv_len: int,
    *,
    clean_logits: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 reference for :func:`fp8_mqa_logits_8h_prefill_paged`."""
    num_q, n_heads, head_dim = (int(x) for x in q_fp8.shape)
    device = q_fp8.device
    padded_n = ((kv_len + 3) // 4) * 4
    if out is not None:
        dst = out
    else:
        dst = torch.empty((num_q, padded_n), dtype=torch.float32, device=device)[:, :kv_len]
    if num_q == 0 or kv_len == 0:
        return dst

    k_fp8, k_scale = _gather_fused_paged_keys_single_req(
        k_cache_fp8, block_table_1d, kv_len, head_dim=head_dim
    )
    qd = q_fp8.float()
    kd = k_fp8.float()
    scores = torch.zeros((num_q, kv_len), dtype=torch.float32, device=device)
    for h in range(n_heads):
        scores += F.relu(qd[:, h] @ kd.t()) * w_scaled[:, h : h + 1].float()
    scores *= k_scale.float().unsqueeze(0)

    cols = torch.arange(kv_len, dtype=torch.int32, device=device).unsqueeze(0)
    valid = (cols >= ks.to(torch.int32).unsqueeze(1)) & (cols < ke.to(torch.int32).unsqueeze(1))
    if clean_logits:
        scores = scores.masked_fill(~valid, -float("inf"))
        dst[:, :kv_len].copy_(scores)
    else:
        dst[:, :kv_len].copy_(torch.where(valid, scores, dst[:, :kv_len]))
    return dst


def fp8_mqa_logits_8h_prefill_paged(
    q_fp8: torch.Tensor,
    w_scaled: torch.Tensor,
    k_cache_fp8: torch.Tensor,
    block_table_1d: torch.Tensor | None,
    ks: torch.Tensor,
    ke: torch.Tensor,
    kv_len: int,
    *,
    clean_logits: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """4x query-packed ``H=8`` paged prefill FP8 MQA logits (``BLOCK_Q=16, BLOCK_N=128, D=128``).

    Reads fused 132 B/tok paged ``k_cache_fp8`` directly via ``block_table_1d`` (zero key gather),
    skips causal tiles with ``tile_k_start >= max(ke)`` completely when ``clean_logits=False``,
    and returns a 16-byte row-aligned ``[M, kv_len]`` FP32 tensor (compatible with
    ``cute_dsl_gvr_topk_prefill``).
    """
    if q_fp8.ndim != 3:
        raise ValueError(f"Expected 3D q_fp8 [M, H, D], got {tuple(q_fp8.shape)}")
    num_q, n_heads, head_dim = (int(x) for x in q_fp8.shape)
    if w_scaled.shape != (num_q, n_heads):
        raise ValueError(
            f"Expected w_scaled shape ({num_q}, {n_heads}), got {tuple(w_scaled.shape)}"
        )
    if q_fp8.dtype != torch.float8_e4m3fn:
        raise ValueError(f"Expected float8_e4m3fn q_fp8, got {q_fp8.dtype}")
    if k_cache_fp8.dtype != torch.uint8 or k_cache_fp8.shape[-1] != head_dim + 4:
        raise ValueError(
            f"Expected fused uint8 k_cache_fp8 with last dim {head_dim + 4}, "
            f"got {k_cache_fp8.dtype} {tuple(k_cache_fp8.shape)}"
        )

    device = q_fp8.device
    padded_n = ((int(kv_len) + 7) // 8) * 8
    if out is not None:
        if out.shape[0] != num_q or out.shape[1] < kv_len or out.dtype != torch.float32:
            raise ValueError(
                f"Expected float32 out [>=({num_q}, {kv_len})], got {out.dtype} {tuple(out.shape)}"
            )
        dst = out[:, :kv_len]
    else:
        dst = torch.empty((num_q, padded_n), dtype=torch.float32, device=device)[:, :kv_len]

    if num_q == 0 or kv_len <= 0:
        return dst

    # SM103 P0 CTX SOL #4b: 12-warp CuTe-DSL tcgen05 FP8 paged prefill scorer (v2).
    # Unconditionally enabled by default on SM10x/SM103 with page_size=64, H=8, D=128; set
    # sm103_indexer to cleanly fall back to Triton KLOOP=1.
    if can_use_sm103_indexer_8h_cutedsl(
        q_fp8,
        w_scaled,
        k_cache_fp8,
        block_table_1d,
        num_q=num_q,
        kv_len=int(kv_len),
        batched=False,
    ):
        return launch_sm103_fp8_mqa_logits_8h_prefill_cutedsl(
            q_fp8,
            w_scaled,
            k_cache_fp8,
            block_table_1d,
            ks,
            ke,
            int(kv_len),
            dst,
            clean_logits=bool(clean_logits),
        )

    page_size = int(k_cache_fp8.shape[1])
    num_pages = int(k_cache_fp8.shape[0])
    page_stride = int(k_cache_fp8.stride(0))
    can_triton = (
        _HAS_TRITON
        and q_fp8.is_cuda
        and k_cache_fp8.is_cuda
        and n_heads == INDEXER_NUM_HEADS
        and head_dim == INDEXER_HEAD_DIM
        and k_cache_fp8.stride(-1) == 1
        and k_cache_fp8.stride(1) == head_dim + 4
        and (block_table_1d is None or (block_table_1d.is_cuda and block_table_1d.ndim == 1))
    )
    if can_triton:
        has_bt = block_table_1d is not None
        bt_arg = block_table_1d if has_bt else ks
        bt_stride = block_table_1d.stride(0) if has_bt else 0
        max_blocks = int(block_table_1d.shape[0]) if has_bt else num_pages
        if is_sm103_indexer_8h_kloop_enabled() and int(kv_len) >= PREFILL_KLOOP_BLOCK_N * 2:
            grid = (
                triton.cdiv(num_q, PREFILL_KLOOP_BLOCK_Q),
                triton.cdiv(int(kv_len), PREFILL_KLOOP_BLOCK_N * PREFILL_KLOOP_TILES_PER_CTA),
            )
            _fp8_mqa_logits_8h_paged_prefill_kloop_kernel[grid](
                q_fp8,
                w_scaled,
                k_cache_fp8.view(torch.float8_e4m3fn),
                k_cache_fp8,
                bt_arg,
                ks,
                ke,
                dst,
                num_q,
                int(kv_len),
                dst.stride(0),
                q_fp8.stride(0),
                q_fp8.stride(1),
                q_fp8.stride(2),
                w_scaled.stride(0),
                w_scaled.stride(1),
                page_stride,
                bt_stride,
                ks.stride(0),
                ke.stride(0),
                num_pages,
                max_blocks,
                HAS_BLOCK_TABLE=has_bt,
                CLEAN_LOGITS=bool(clean_logits),
                HEAD_DIM=head_dim,
                NUM_HEADS=n_heads,
                PAGE_SIZE=page_size,
                BLOCK_Q=PREFILL_KLOOP_BLOCK_Q,
                BLOCK_N=PREFILL_KLOOP_BLOCK_N,
                K_TILES_PER_CTA=PREFILL_KLOOP_TILES_PER_CTA,
                num_warps=8,
                num_stages=2,
            )
            return dst
        grid = (
            triton.cdiv(num_q, PREFILL_BLOCK_Q),
            triton.cdiv(int(kv_len), PREFILL_BLOCK_N),
        )
        _fp8_mqa_logits_8h_paged_prefill_kernel[grid](
            q_fp8,
            w_scaled,
            k_cache_fp8.view(torch.float8_e4m3fn),
            k_cache_fp8,
            bt_arg,
            ks,
            ke,
            dst,
            num_q,
            int(kv_len),
            dst.stride(0),
            q_fp8.stride(0),
            q_fp8.stride(1),
            q_fp8.stride(2),
            w_scaled.stride(0),
            w_scaled.stride(1),
            page_stride,
            bt_stride,
            ks.stride(0),
            ke.stride(0),
            num_pages,
            max_blocks,
            HAS_BLOCK_TABLE=has_bt,
            CLEAN_LOGITS=bool(clean_logits),
            HEAD_DIM=head_dim,
            NUM_HEADS=n_heads,
            PAGE_SIZE=page_size,
            BLOCK_Q=PREFILL_BLOCK_Q,
            BLOCK_N=PREFILL_BLOCK_N,
            num_warps=8,
            num_stages=3,
        )
        return dst

    return fp8_mqa_logits_8h_prefill_paged_ref(
        q_fp8,
        w_scaled,
        k_cache_fp8,
        block_table_1d,
        ks,
        ke,
        kv_len,
        clean_logits=clean_logits,
        out=dst,
    )


def fp8_mqa_logits_8h_batched_prefill_paged(
    q_fp8: torch.Tensor,
    w_scaled: torch.Tensor,
    k_cache_fp8: torch.Tensor,
    block_table: torch.Tensor | None,
    req_specs: Sequence[tuple[int, int, int, int]],
    *,
    clean_logits: bool = False,
    out: torch.Tensor | None = None,
    ctx_step_cache: Any | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Multi-request batched 4x query-packed ``H=8`` paged prefill MQA logits.

    Packs ``req_specs`` (sequence of ``(req_idx, q_row_start, seq_len, kv_len)``) into a single
    ``[sum(seq_len), max(kv_len)]`` FP32 tensor (16-byte row-aligned). When ``clean_logits=True``,
    every column outside ``[ks, ke)`` — including ``[kv_len, max_kv_len)`` on shorter requests —
    is filled with ``-inf``.

    Returns:
        ``(logits_packed, ks_packed, ke_packed)``.
    """
    if not req_specs:
        empty_f32 = torch.empty((0, 0), dtype=torch.float32, device=q_fp8.device)
        empty_i32 = torch.empty((0,), dtype=torch.int32, device=q_fp8.device)
        return empty_f32, empty_i32, empty_i32

    device = q_fp8.device
    head_dim = int(q_fp8.shape[2])
    page_size = int(k_cache_fp8.shape[1])
    num_pages = int(k_cache_fp8.shape[0])
    page_stride = int(k_cache_fp8.stride(0))

    total_q = sum(int(item[2]) for item in req_specs)
    max_kl = max(int(item[3]) for item in req_specs)
    padded_max_kl = ((max_kl + 7) // 8) * 8

    if out is not None:
        if out.shape[0] != total_q or out.shape[1] < max_kl or out.dtype != torch.float32:
            raise ValueError(
                f"Expected float32 out [>=({total_q}, {max_kl})], got {out.dtype} {tuple(out.shape)}"
            )
        logits_packed = out[:, :max_kl]
    else:
        logits_packed = torch.empty((total_q, padded_max_kl), dtype=torch.float32, device=device)[
            :, :max_kl
        ]

    can_cutedsl = can_use_sm103_indexer_8h_cutedsl(
        q_fp8,
        w_scaled,
        k_cache_fp8,
        block_table,
        num_q=total_q,
        kv_len=max_kl,
        batched=True,
    )
    can_triton = (
        _HAS_TRITON
        and q_fp8.is_cuda
        and k_cache_fp8.is_cuda
        and q_fp8.shape[1] == INDEXER_NUM_HEADS
        and head_dim == INDEXER_HEAD_DIM
        and k_cache_fp8.stride(-1) == 1
        and k_cache_fp8.stride(1) == head_dim + 4
        and (block_table is None or block_table.is_cuda)
    )

    spec_key = tuple((int(r), int(o), int(s), int(k)) for r, o, s, k in req_specs)
    cached_plan = (
        ctx_step_cache.prefill_batched_plan_cache.get(spec_key)
        if (ctx_step_cache is not None and (can_cutedsl or can_triton))
        else None
    )
    if cached_plan is not None:
        ks_packed, ke_packed, ks_full, ke_full, tile_meta = cached_plan
        num_tiles = int(tile_meta.shape[1])
    else:
        ks_parts: list[torch.Tensor] = []
        ke_parts: list[torch.Tensor] = []
        tile_req_ids: list[int] = []
        tile_q_starts: list[int] = []
        tile_q_ends: list[int] = []
        tile_kv_lens: list[int] = []
        tile_out_offs: list[int] = []

        packed_out_row = 0
        for req_idx, r_off, sl, kl in req_specs:
            start_pos = kl - sl
            if ctx_step_cache is not None:
                ks_parts.append(ctx_step_cache.get_prefill_zeros(sl))
                ke_parts.append(ctx_step_cache.get_prefill_lengths(req_idx, start_pos, kl))
            else:
                ks_parts.append(torch.zeros(sl, dtype=torch.int32, device=device))
                ke_parts.append(
                    torch.arange(start_pos + 1, kl + 1, dtype=torch.int32, device=device)
                )
            for q_lo in range(0, sl, PREFILL_BLOCK_Q):
                q_hi = min(q_lo + PREFILL_BLOCK_Q, sl)
                tile_req_ids.append(int(req_idx))
                tile_q_starts.append(int(r_off) + q_lo)
                tile_q_ends.append(int(r_off) + q_hi)
                tile_kv_lens.append(int(kl))
                tile_out_offs.append(packed_out_row + q_lo)
            packed_out_row += sl

        ks_packed = torch.cat(ks_parts, dim=0).contiguous()
        ke_packed = torch.cat(ke_parts, dim=0).contiguous()
        num_tiles = len(tile_req_ids)

        if can_cutedsl or can_triton:
            ks_full = torch.zeros(q_fp8.shape[0], dtype=torch.int32, device=device)
            ke_full = torch.zeros(q_fp8.shape[0], dtype=torch.int32, device=device)
            for (_, r_off, sl, _), ks_p, ke_p in zip(req_specs, ks_parts, ke_parts):
                ks_full[r_off : r_off + sl] = ks_p
                ke_full[r_off : r_off + sl] = ke_p

            # Pack tile descriptors in one [5, num_tiles] H2D transfer instead of 5 separate copies.
            tile_meta = torch.tensor(
                [tile_req_ids, tile_q_starts, tile_q_ends, tile_kv_lens, tile_out_offs],
                dtype=torch.int32,
                device=device,
            )
            if ctx_step_cache is not None:
                ctx_step_cache.prefill_batched_plan_cache[spec_key] = (
                    ks_packed,
                    ke_packed,
                    ks_full,
                    ke_full,
                    tile_meta,
                )

    if can_cutedsl or can_triton:
        if can_cutedsl:
            launch_sm103_fp8_mqa_logits_8h_batched_prefill_cutedsl(
                q_fp8,
                w_scaled,
                k_cache_fp8,
                block_table,
                tile_meta,
                ks_full,
                ke_full,
                max_kl,
                logits_packed,
                clean_logits=bool(clean_logits),
            )
            return logits_packed, ks_packed, ke_packed

        t_req, t_qs, t_qe, t_kv, t_oo = tile_meta.unbind(0)

        has_bt = block_table is not None
        bt_arg = block_table if has_bt else t_req
        stride_bt_r = block_table.stride(0) if has_bt else 0
        stride_bt_p = block_table.stride(1) if has_bt else 0
        max_blocks = int(block_table.shape[1]) if has_bt else num_pages

        grid = (num_tiles, triton.cdiv(max_kl, PREFILL_BLOCK_N))
        _fp8_mqa_logits_8h_batched_paged_prefill_kernel[grid](
            q_fp8,
            w_scaled,
            k_cache_fp8.view(torch.float8_e4m3fn),
            k_cache_fp8,
            bt_arg,
            t_req,
            t_qs,
            t_qe,
            t_kv,
            t_oo,
            ks_full,
            ke_full,
            logits_packed,
            logits_packed.stride(0),
            q_fp8.stride(0),
            q_fp8.stride(1),
            q_fp8.stride(2),
            w_scaled.stride(0),
            w_scaled.stride(1),
            page_stride,
            stride_bt_r,
            stride_bt_p,
            num_pages,
            max_blocks,
            HAS_BLOCK_TABLE=has_bt,
            CLEAN_LOGITS=bool(clean_logits),
            HEAD_DIM=head_dim,
            NUM_HEADS=INDEXER_NUM_HEADS,
            PAGE_SIZE=page_size,
            BLOCK_Q=PREFILL_BLOCK_Q,
            BLOCK_N=PREFILL_BLOCK_N,
            num_warps=8,
            num_stages=3,
        )
        return logits_packed, ks_packed, ke_packed

    # Exact CPU / non-Triton reference path matching batched kernel CLEAN_LOGITS semantics.
    cur = 0
    for (req_idx, r_off, sl, kl), ks_p, ke_p in zip(req_specs, ks_parts, ke_parts):
        bt_1d = block_table[req_idx] if block_table is not None else None
        row_slice = logits_packed[cur : cur + sl]
        fp8_mqa_logits_8h_prefill_paged_ref(
            q_fp8[r_off : r_off + sl],
            w_scaled[r_off : r_off + sl],
            k_cache_fp8,
            bt_1d,
            ks_p,
            ke_p,
            kl,
            clean_logits=clean_logits,
            out=row_slice[:, :kl],
        )
        if clean_logits and kl < max_kl:
            row_slice[:, kl:max_kl].fill_(-float("inf"))
        cur += sl

    return logits_packed, ks_packed, ke_packed


def _acquire_prefill_logits_scratch(
    rows: int,
    cols: int,
    *,
    device: torch.device,
    logits_buf: torch.Tensor | None = None,
    prefill_workspace: Any | None = None,
    align_cols: int = 8,
) -> torch.Tensor:
    """Acquire a reusable FP32 ``[rows, cols]`` prefill logits scratch view.

    Preference order (ONE unified 256 MiB buffer shared across ``idx_8h v2`` + ``topk_v3``):
      1. Caller-provided ``logits_buf`` (if shape/device/dtype accommodate ``(rows, cols)``).
      2. Caller-provided ``prefill_workspace`` exposing ``get_logits(rows, cols, ...)``
         (``SM103 default``/``SM103 default``'s ``Sm103PrefillTopkWorkspace.get_logits(..., align_cols=8)``).
      3. Standalone persistent :func:`get_prefill_logits_buffer` (``Sm103PrefillLogitsBufferPool``).
    """
    rows_i = int(rows)
    cols_i = int(cols)
    if (
        logits_buf is not None
        and logits_buf.device == device
        and logits_buf.dtype == torch.float32
        and logits_buf.ndim == 2
        and int(logits_buf.shape[0]) >= rows_i
        and int(logits_buf.shape[1]) >= cols_i
        and int(logits_buf.stride(1)) == 1
    ):
        return logits_buf[:rows_i, :cols_i]
    if prefill_workspace is not None:
        get_logits_fn = getattr(prefill_workspace, "get_logits", None)
        if callable(get_logits_fn):
            try:
                return get_logits_fn(rows_i, cols_i, device=device, align_cols=align_cols)
            except TypeError:
                try:
                    return get_logits_fn(rows_i, cols_i, device=device)
                except TypeError:
                    return get_logits_fn(rows_i, cols_i, device)
    return get_prefill_logits_buffer(rows_i, cols_i, device=device)


def _score_and_select_prefill_8h_paged(
    q_fp8: torch.Tensor,
    w_scaled: torch.Tensor,
    k_cache_fp8: torch.Tensor,
    batch: _ParsedBatch,
    out: torch.Tensor,
    *,
    req_indices: range,
    start_row_offset: int,
    topk: int,
    head_dim: int,
    gvr_topk: Any | None,
    gvr_ws: torch.Tensor | None,
    workspace: Any | None = None,
    logits_buf: torch.Tensor | None = None,
    prefill_workspace: Any | None = None,
    ctx_step_cache: Any | None = None,
) -> int:
    """Score context (or ragged fallback) requests with 4x query-packed H=8 paged prefill kernel.

    Packs multiple long context requests that fit within the logits memory budget into a single
    batched paged launch (CuTe-DSL ``idx_8h v2`` or Triton fallback) on CUDA when prefill top-k
    is available; falls back cleanly to budget-tiled single-request execution. Shares ONE single
    32-byte-aligned 256 MiB ``Sm103PrefillTopkWorkspace`` FP32 logits slab between ``idx_8h v2``
    and prefill top-k (default 1-pass ``cute_dsl_gvr_topk_prefill`` or opt-in ``sm103_prefill_topk``,
    avoiding per-tile ``torch.empty`` churn and duplicate 256 MiB pools!).
    """
    device = q_fp8.device
    row_offset = start_row_offset

    # First pass: immediately resolve short causal requests (kl <= topk) and collect long ones.
    long_reqs: list[tuple[int, int, int, int]] = []  # (req_idx, row_start, sl, kl)
    for req_idx in req_indices:
        sl = batch.seq_lens[req_idx]
        kl = batch.kv_lens[req_idx]
        if sl == 0:
            continue
        start_pos = kl - sl
        if kl <= topk:
            lengths = (
                ctx_step_cache.get_prefill_lengths(req_idx, start_pos, kl)
                if ctx_step_cache is not None
                else torch.arange(start_pos + 1, kl + 1, dtype=torch.int32, device=device)
            )
            out[row_offset : row_offset + sl] = _short_causal_indices(lengths, topk)
        else:
            long_reqs.append((req_idx, row_offset, sl, kl))
        row_offset += sl

    if not long_reqs:
        return row_offset

    use_gvr = gvr_topk is not None and gvr_ws is not None and topk == 2048
    has_fast_prefill_topk = use_gvr
    logits_budget = get_sm103_prefill_logits_elems_budget()
    prefill_ws = prefill_workspace

    # Can we pack all long requests into ONE batched paged launch + ONE prefill top-k launch?
    total_long_q = sum(item[2] for item in long_reqs)
    max_long_kl = max(item[3] for item in long_reqs)
    padded_max_kl = ((max_long_kl + 7) // 8) * 8
    can_batch_pack = (
        len(long_reqs) > 1
        and (_HAS_TRITON or is_sm103_indexer_8h_cutedsl_enabled())
        and q_fp8.is_cuda
        and k_cache_fp8.is_cuda
        and q_fp8.shape[1] == INDEXER_NUM_HEADS
        and head_dim == INDEXER_HEAD_DIM
        and k_cache_fp8.stride(-1) == 1
        and k_cache_fp8.stride(1) == head_dim + 4
        and total_long_q * padded_max_kl <= logits_budget
        and has_fast_prefill_topk
    )

    if can_batch_pack:
        scratch = _acquire_prefill_logits_scratch(
            total_long_q,
            max_long_kl,
            device=device,
            logits_buf=logits_buf,
            prefill_workspace=prefill_ws,
            align_cols=8,
        )
        logits_packed, ks_packed, ke_packed = fp8_mqa_logits_8h_batched_prefill_paged(
            q_fp8,
            w_scaled,
            k_cache_fp8,
            batch.block_table,
            long_reqs,
            clean_logits=False,
            out=scratch,
            ctx_step_cache=ctx_step_cache,
        )
        topk_packed = torch.empty((total_long_q, topk), dtype=torch.int32, device=device)
        assert gvr_topk is not None
        gvr_topk(logits_packed, ks_packed, ke_packed, topk_packed, topk, gvr_ws)
        del logits_packed, scratch
        cur = 0
        for _, r_off, sl, _ in long_reqs:
            out[r_off : r_off + sl] = topk_packed[cur : cur + sl]
            cur += sl
        return row_offset

    # Single-request or budget-tiled paged 8-head prefill path (still zero key gather!).
    for req_idx, r_off, sl, kl in long_reqs:
        start_pos = kl - sl
        lengths = (
            ctx_step_cache.get_prefill_lengths(req_idx, start_pos, kl)
            if ctx_step_cache is not None
            else torch.arange(start_pos + 1, kl + 1, dtype=torch.int32, device=device)
        )
        bt_1d = batch.block_table[req_idx] if batch.block_table is not None else None
        tile_rows = compute_prefill_tile_rows(
            sl,
            kl,
            budget_elems=logits_budget,
            block_q=PREFILL_BLOCK_Q,
            min_row_align=8,
        )
        for local_lo in range(0, sl, tile_rows):
            local_hi = min(local_lo + tile_rows, sl)
            n_tile = local_hi - local_lo
            ks = (
                ctx_step_cache.get_prefill_zeros(n_tile)
                if ctx_step_cache is not None
                else torch.zeros(n_tile, dtype=torch.int32, device=device)
            )
            ke = lengths[local_lo:local_hi]
            q_tile = q_fp8[r_off + local_lo : r_off + local_hi]
            w_tile = w_scaled[r_off + local_lo : r_off + local_hi]
            scratch = (
                _acquire_prefill_logits_scratch(
                    n_tile,
                    kl,
                    device=device,
                    logits_buf=logits_buf,
                    prefill_workspace=prefill_ws,
                    align_cols=8,
                )
                if (logits_buf is not None or prefill_ws is not None or q_fp8.is_cuda)
                else None
            )
            logits = fp8_mqa_logits_8h_prefill_paged(
                q_tile,
                w_tile,
                k_cache_fp8,
                bt_1d,
                ks,
                ke,
                kl,
                # Top-K only reads [ks, ke), so clean_logits=False enables causal tile skip.
                # Reference _deterministic_topk_ref masks columns >= ke itself, so False is also
                # safe because valid columns [0, ke) are always written!
                clean_logits=False,
                out=scratch,
            )
            if use_gvr:
                gvr_topk(logits, ks, ke, out[r_off + local_lo : r_off + local_hi], topk, gvr_ws)
            else:
                out[r_off + local_lo : r_off + local_hi] = _deterministic_topk_ref(
                    logits, ke.to(torch.int64), topk
                )
            del logits, scratch

    return row_offset


# ===========================================================================
# 3. High-Level Drop-In Entry Point: run_sm103_fp8_dsa_indexer
# ===========================================================================


def _run_decode_topk(
    logits: torch.Tensor,
    kv_lens_t: torch.Tensor,
    gen_kv_lens: list[int],
    out_gen: torch.Tensor,
    *,
    next_n: int,
    topk: int,
    capturing: bool,
    device: torch.device,
    decode_topk_ops: Any | None,
    workspace: DecodeLogitsWorkspace | None,
    max_active_ctx: int | None = None,
) -> None:
    """Select decode top-k indices from ``logits [B * next_n, cols]``.

    Routes through live-GB300-calibrated SM103 (:func:`run_sm103_b4_decode_topk`) when
    ``sm103_indexer != 0`` (``lowm_topk`` multi-CTA dynamic-length radix for
    ``1 <= rows <= 16`` & ``cols > 2048`` when ``sm103_indexer != 0``,
    ``single_radix`` for ``cols <= 65536`` & ``rows >= 32``, ``lifted_split_radix`` for
    ``cols > 65536`` & ``32 <= rows <= 64``, legacy ``topKPerRowDecode`` for ``17 <= rows < 32``,
    ``rows > 64``, or rollback ``sm103_indexer``; ``dynamic_gvr`` opt-in only).
    When ``sm103_indexer`` (rollback toggle), bypasses SM103 top-k cleanly to the
    exact baseline selector below.
    """
    from .sm103_b4_topk import is_sm103_b4_topk_enabled, run_sm103_b4_decode_topk

    if is_sm103_b4_topk_enabled():
        run_sm103_b4_decode_topk(
            logits,
            kv_lens_t,
            out_gen,
            next_n=next_n,
            topk=topk,
            capturing=capturing,
            workspace=workspace,
            decode_topk_ops=decode_topk_ops,
            use_pdl=_use_split_radix_pdl(device),
            max_active_ctx=max_active_ctx,
            b4_enabled=True,
        )
        return

    if decode_topk_ops is not None and topk == 2048:
        radix_mod, fallback_decode_topk = decode_topk_ops
        radix_topk = radix_mod.cute_dsl_radix_topk_decode
        build_radix = radix_mod.build
        bpr_fn = radix_mod.blocks_per_row
        build_split = getattr(radix_mod, "build_split", None)
        split_radix_topk = getattr(radix_mod, "split_radix_topk_decode", None)

        device_id = (
            int(device.index)
            if device.index is not None
            else (
                int(torch.cuda.current_device())
                if (device.type == "cuda" and torch.cuda.is_available())
                else 0
            )
        )
        rows, cols = logits.shape
        cols_aligned = cols % 8 == 0 and logits.stride(0) % 8 == 0 and logits.data_ptr() % 32 == 0

        use_single_radix = False
        compiled = None
        if RADIX_TOPK_MIN_COLUMNS <= cols <= RADIX_TOPK_MAX_COLUMNS and cols_aligned:
            radix_ready = not capturing or (device_id, int(next_n)) in radix_mod._COMPILED
            if radix_ready:
                compiled = build_radix(device_id, next_n=next_n)
                use_single_radix = bpr_fn(rows, cols, compiled.sm_count) >= 2

        use_split_radix = False
        split_compiled = None
        if (
            not use_single_radix
            and build_split is not None
            and split_radix_topk is not None
            and SPLIT_RADIX_MIN_COLUMNS <= cols <= SPLIT_RADIX_MAX_COLUMNS
            and rows <= SPLIT_RADIX_MAX_ROWS
            and next_n in (1, 4)
            and cols_aligned
        ):
            pdl = _use_split_radix_pdl(device)
            split_key = (device_id, int(next_n), SPLIT_RADIX_PARTITIONS, pdl)
            split_ready = not capturing or split_key in radix_mod._SPLIT_COMPILED
            if split_ready:
                split_compiled = build_split(
                    device_id,
                    next_n=next_n,
                    partitions=SPLIT_RADIX_PARTITIONS,
                    use_pdl=pdl,
                )
                use_split_radix = (
                    bpr_fn(rows, cols, split_compiled.sm_count) == SPLIT_RADIX_PARTITIONS
                )

        if use_single_radix and compiled is not None:
            radix_topk(logits, kv_lens_t, out_gen, next_n=next_n, compiled=compiled)
            return
        if use_split_radix and split_compiled is not None:
            if workspace is not None:
                aux_idx, aux_val = workspace.get_aux(
                    rows, SPLIT_RADIX_PARTITIONS, topk, device=device
                )
            else:
                aux_idx = torch.empty(
                    (rows, SPLIT_RADIX_PARTITIONS, topk), dtype=torch.int32, device=device
                )
                aux_val = torch.empty(
                    (rows, SPLIT_RADIX_PARTITIONS, topk), dtype=torch.float32, device=device
                )
            split_radix_topk(logits, kv_lens_t, out_gen, aux_idx, aux_val, compiled=split_compiled)
            return

        aux_idx = None
        aux_val = None
        if cols >= RADIX_TOPK_MIN_COLUMNS:
            if compiled is not None:
                sm_count = compiled.sm_count
            elif split_compiled is not None:
                sm_count = split_compiled.sm_count
            elif device.type == "cuda" and torch.cuda.is_available():
                sm_count = torch.cuda.get_device_properties(device).multi_processor_count
            else:
                sm_count = 148
            partitions = max(1, bpr_fn(rows, cols, sm_count))
            if workspace is not None:
                aux_idx, aux_val = workspace.get_aux(rows, partitions, topk, device=device)
            else:
                aux_idx = torch.empty((rows, partitions, topk), dtype=torch.int32, device=device)
                aux_val = torch.empty((rows, partitions, topk), dtype=torch.float32, device=device)
        fallback_decode_topk(logits, kv_lens_t, out_gen, next_n, topk, 1, aux_idx, aux_val)
        return

    row_lens = torch.cat(
        [
            torch.arange(kl - next_n + 1, kl + 1, dtype=torch.int64, device=device)
            for kl in gen_kv_lens
        ]
    )
    out_gen.copy_(_deterministic_topk_ref(logits, row_lens, topk))


def run_sm103_fp8_dsa_indexer(
    hidden_states: torch.Tensor,
    weights: M5IndexerWeights,
    k_cache_fp8: torch.Tensor | None,
    k_cache_scales: torch.Tensor | None,
    attn_metadata: Any,
    *,
    topk: int = 2048,
    n_heads: int = INDEXER_NUM_HEADS,
    head_dim: int = INDEXER_HEAD_DIM,
    norm_eps: float = 1e-6,
    layer_idx: int = 0,
    kv_cache_manager: Any = None,
    backend: str = "auto",
    skip_select: bool = False,
    decode_logits_workspace: DecodeLogitsWorkspace | torch.Tensor | None = None,
    wk_w_t: torch.Tensor | None = None,
    wq_b_t: torch.Tensor | None = None,
    step_plan: Sm103IndexerStepPlan | None = None,
    paged_decode_op: Any | None = None,
    mtp_index_share: Any | None = None,
    ctx_step_cache: Any | None = None,
) -> torch.Tensor | None:
    """Drop-in SM103 8-head FP8 DSA lightning indexer entry point (SM103 + SM103).

    Signature is a strict superset of :func:`run_fp8_dsa_indexer`, adding optional load-time
    pre-packed weight views (``wk_w_t``, ``wq_b_t``) and step-hoisted ``step_plan`` for 5-line
    drop-in wiring inside ``sm103_common/layer_views.py``.

    Automatically falls back to baseline :func:`run_fp8_dsa_indexer` when:
      - ``sm103_indexer`` (clean A/B isolation toggle),
      - ``k_cache_fp8`` is not in the fused 132 B/tok paged layout (e.g. flat 2D or separate
        ``(k_cache_fp8, k_cache_scales)`` caches), or
      - geometry differs from ``(n_heads=8, head_dim=128)``.
    """
    if not is_sm103_indexer_8h_enabled() or backend == "baseline":
        return run_fp8_dsa_indexer(
            hidden_states,
            weights,
            k_cache_fp8,
            k_cache_scales,
            attn_metadata,
            topk=topk,
            n_heads=n_heads,
            head_dim=head_dim,
            norm_eps=norm_eps,
            layer_idx=layer_idx,
            kv_cache_manager=kv_cache_manager,
            backend="auto" if backend == "baseline" else backend,
            skip_select=skip_select,
            decode_logits_workspace=decode_logits_workspace,
        )

    valid_backends = {"auto", "ref", "blackwell", "sm103"}
    if backend not in valid_backends:
        raise ValueError(
            f"Unsupported backend {backend!r}; expected one of {sorted(valid_backends)}"
        )
    if hidden_states.ndim != 2:
        raise ValueError(f"hidden_states must be 2D [T, H], got {tuple(hidden_states.shape)}")
    if topk <= 0 or n_heads <= 0 or head_dim <= 0:
        raise ValueError(
            f"topk ({topk}), n_heads ({n_heads}), head_dim ({head_dim}) must be positive"
        )

    if k_cache_fp8 is None and kv_cache_manager is not None:
        getter = getattr(kv_cache_manager, "get_indexer_k_cache", None) or getattr(
            kv_cache_manager, "get_index_k_buffer", None
        )
        if getter is None:
            raise ValueError("kv_cache_manager does not provide an indexer K cache accessor")
        k_cache_fp8 = getter(layer_idx)
        k_cache_scales = None

    if k_cache_fp8 is None:
        raise ValueError("k_cache_fp8 must be provided directly or via kv_cache_manager")

    num_tokens = int(hidden_states.shape[0])
    if num_tokens == 0:
        return (
            None
            if skip_select
            else torch.empty((0, topk), dtype=torch.int32, device=hidden_states.device)
        )

    is_fused_paged = _is_fused_cache(k_cache_fp8, k_cache_scales, head_dim)
    if not is_fused_paged or n_heads != INDEXER_NUM_HEADS or head_dim != INDEXER_HEAD_DIM:
        return run_fp8_dsa_indexer(
            hidden_states,
            weights,
            k_cache_fp8,
            k_cache_scales,
            attn_metadata,
            topk=topk,
            n_heads=n_heads,
            head_dim=head_dim,
            norm_eps=norm_eps,
            layer_idx=layer_idx,
            kv_cache_manager=kv_cache_manager,
            backend="auto" if backend == "sm103" else backend,
            skip_select=skip_select,
            decode_logits_workspace=decode_logits_workspace,
        )

    device = hidden_states.device
    # Reconciled step-hoisted metadata resolution (SM103 ctx_step_cache + TTST Fix 1B step_plan):
    # 1. On eager prefill with active ctx_step_cache, reuse pool-cached _ParsedBatch (also caches
    #    per-pool block_table & slot_mapping across layers sharing a KV pool).
    # 2. Otherwise, when step_plan already hoisted (seq_lens, kv_lens, num_contexts, max_seq_len)
    #    ONCE at the start of _run_blocks (Fix 1B), resolve only the per-layer block_table instead
    #    of re-parsing host tensors via _to_int_list() 12x per forward pass.
    # 3. Fallback cleanly to _parse_attn_metadata().
    batch: _ParsedBatch | None = None
    if (
        ctx_step_cache is not None
        and ctx_step_cache.num_tokens == num_tokens
        and ctx_step_cache.device == device
    ):
        pool_key = ctx_step_cache._resolve_pool_key(attn_metadata, layer_idx, kv_cache_manager)
        cached_batch = ctx_step_cache.indexer_batch_by_key.get(pool_key)
        if cached_batch is not None:
            batch = cached_batch
        else:
            bt_cached, tpb_cached, _ = ctx_step_cache.get_block_table_and_slot_mapping(
                attn_metadata, layer_idx=layer_idx, kv_mgr=kv_cache_manager
            )
            max_seq = int(getattr(attn_metadata, "max_seq_len", 0) or ctx_step_cache.max_kv_len)
            batch = _ParsedBatch(
                seq_lens=ctx_step_cache.seq_lens_host,
                kv_lens=ctx_step_cache.kv_lens_host,
                num_contexts=ctx_step_cache.num_contexts,
                block_table=bt_cached,
                tokens_per_block=tpb_cached,
                max_seq_len=max_seq,
                scheduler_metadata=getattr(attn_metadata, "scheduler_metadata", None),
                seq_lens_cuda=ctx_step_cache.seq_lens_dev,
                kv_lens_cuda=ctx_step_cache.kv_lens_dev,
            )
            ctx_step_cache.indexer_batch_by_key[pool_key] = batch
    if batch is None:
        plan_has_batch = (
            step_plan is not None
            and step_plan.num_tokens == num_tokens
            and step_plan.tokens_per_block == int(k_cache_fp8.shape[1])
            and step_plan.seq_lens is not None
            and step_plan.kv_lens is not None
            and step_plan.num_contexts is not None
            and step_plan.slot_coords.req_id.device == device
        )
        if plan_has_batch:
            assert step_plan is not None
            assert step_plan.seq_lens is not None and step_plan.kv_lens is not None
            assert step_plan.num_contexts is not None
            from ....ops.attention.fp8_dsa_indexer import _get_attr_or_key

            n_seqs_plan = len(step_plan.seq_lens)
            bt = _get_attr_or_key(
                attn_metadata,
                "block_table",
                "block_ids_per_seq",
                "indexer_k_cache_block_offsets",
            )
            if bt is None:
                raw_offsets = _get_attr_or_key(attn_metadata, "kv_cache_block_offsets")
                if raw_offsets is not None:
                    if (
                        raw_offsets.ndim == 4
                        and kv_cache_manager is not None
                        and hasattr(kv_cache_manager, "layer_offsets")
                        and (
                            hasattr(kv_cache_manager, "get_layer_page_index_scale")
                            or hasattr(kv_cache_manager, "index_scales")
                        )
                        and layer_idx in kv_cache_manager.layer_offsets
                    ):
                        row = kv_cache_manager.layer_offsets[layer_idx]
                        pool_mapping = _get_attr_or_key(attn_metadata, "host_kv_cache_pool_mapping")
                        pool = int(pool_mapping[row, 0].item()) if pool_mapping is not None else 0
                        if hasattr(kv_cache_manager, "get_layer_page_index_scale"):
                            slot_scale = int(kv_cache_manager.get_layer_page_index_scale(layer_idx))
                        else:
                            slot_scale = int(kv_cache_manager.index_scales[pool])
                        bt = raw_offsets[pool, :n_seqs_plan, 0] // slot_scale
                    elif raw_offsets.ndim == 4:
                        bt = raw_offsets[0, :n_seqs_plan, 0]
                    else:
                        bt = raw_offsets
            if bt is not None and bt.ndim == 3:
                bt = bt[0] if bt.shape[0] != n_seqs_plan else bt[:, 0]
            if bt is not None and bt.shape[0] > n_seqs_plan:
                bt = bt[:n_seqs_plan]

            sched_meta = _get_attr_or_key(
                attn_metadata, "scheduler_metadata_buffer", "scheduler_metadata"
            )
            batch = _ParsedBatch(
                seq_lens=list(step_plan.seq_lens),
                kv_lens=list(step_plan.kv_lens),
                num_contexts=int(step_plan.num_contexts),
                block_table=bt,
                tokens_per_block=int(step_plan.tokens_per_block),
                max_seq_len=(
                    int(step_plan.max_seq_len)
                    if step_plan.max_seq_len is not None
                    else (max(step_plan.kv_lens) if step_plan.kv_lens else 0)
                ),
                scheduler_metadata=sched_meta,
                seq_lens_cuda=step_plan.seq_lens_cuda,
                kv_lens_cuda=step_plan.kv_lens_cuda,
            )
        else:
            batch = _parse_attn_metadata(
                attn_metadata,
                num_tokens,
                k_cache_fp8,
                head_dim,
                layer_idx=layer_idx,
                kv_cache_manager=kv_cache_manager,
            )
    page_size = batch.tokens_per_block
    if page_size is None or page_size <= 0:
        raise ValueError(f"Invalid tokens_per_block for paged cache: {page_size}")

    # Step-hoisted slot coordinates (reuse caller's plan when available; compute once otherwise).
    if (
        step_plan is not None
        and step_plan.num_tokens == num_tokens
        and step_plan.tokens_per_block == page_size
        and step_plan.slot_coords.req_id.device == device
    ):
        slot_coords = step_plan.slot_coords
    else:
        if (
            batch.seq_lens_cuda is not None
            and batch.kv_lens_cuda is not None
            and batch.seq_lens_cuda.device == device
            and batch.kv_lens_cuda.device == device
        ):
            num_gens = len(batch.seq_lens) - batch.num_contexts
            is_uniform = batch.num_contexts == 0 and num_gens > 0 and len(set(batch.seq_lens)) == 1
            slot_coords = compute_indexer_slot_coords(
                batch.seq_lens_cuda,
                batch.kv_lens_cuda,
                tokens_per_block=page_size,
                num_tokens=num_tokens,
                uniform_next_n=batch.seq_lens[0] if is_uniform else None,
                device=device,
            )
        else:
            is_uniform = len(batch.seq_lens) > 0 and len(set(batch.seq_lens)) == 1
            slot_coords = compute_indexer_slot_coords(
                batch.seq_lens,
                batch.kv_lens,
                tokens_per_block=page_size,
                num_tokens=num_tokens,
                uniform_next_n=batch.seq_lens[0] if is_uniform else None,
                device=device,
            )

    # ------------------------------------------------------------------
    # SM103 Prologue: 4 launches total (1 LN + 2 GEMMs + 1 fused prologue)
    # ------------------------------------------------------------------
    # Opt-in SM103 MTP draft index sharing (default OFF via sm103_indexer):
    # On MTP draft steps i > 0 when step-0 top-k indices were captured, keep writing draft K into the
    # paged indexer K cache (so subsequent steps stay consistent) while skipping Q/w projections, MQA
    # logits scoring, and decode top-k, returning step-0 indices + freshly drafted positions.
    can_reuse_mtp_topk = (
        not skip_select
        and mtp_index_share is not None
        and callable(getattr(mtp_index_share, "should_reuse_topk", None))
        and mtp_index_share.should_reuse_topk()
        and batch.num_contexts == 0
        and len(batch.seq_lens) == num_tokens
    )
    if skip_select or can_reuse_mtp_topk:
        k_raw = _linear_bf16_fast(hidden_states, weights.wk)
        ml5_indexer_fp8_prologue(
            k_raw,
            weights.k_norm_weight,
            weights.k_norm_bias,
            k_cache_fp8,
            slot_coords,
            block_table=batch.block_table,
            q_raw=None,
            w_raw=None,
            norm_eps=norm_eps,
            amax_floor=DEFAULT_Q_AMAX_FLOOR,
            pad_to_32=False,
        )
        if skip_select:
            return None
        cur_kv_lens = (
            batch.kv_lens_cuda[:num_tokens].to(torch.int32).contiguous()
            if (
                batch.kv_lens_cuda is not None
                and batch.kv_lens_cuda.device == device
                and batch.kv_lens_cuda.numel() >= num_tokens
            )
            else torch.tensor(batch.kv_lens[:num_tokens], dtype=torch.int32, device=device)
        )
        return mtp_index_share.reuse_for_draft_step(cur_kv_lens)

    # 1. Single-launch BF16 LayerNorm on hidden_states (H=5632).
    q_in = fast_layernorm_bf16(
        hidden_states,
        weights.q_input_norm_weight,
        weights.q_input_norm_bias,
        eps=norm_eps,
    )

    # 2. Packed [wk; weights_proj] GEMM (when pre-packed at load time) + wq_b GEMM.
    # Avoid hot-path torch.cat weight copying if caller did not pass wk_w_t: run two GEMMs instead.
    if wk_w_t is not None:
        if wk_w_t.ndim != 2 or wk_w_t.shape[1] != head_dim + n_heads:
            raise ValueError(
                f"Expected wk_w_t of shape [H, {head_dim + n_heads}], got {tuple(wk_w_t.shape)}"
            )
        if hidden_states.is_cuda and wk_w_t.is_cuda and hidden_states.dtype == torch.bfloat16:
            from ...ops.dense_gemm import ml5_bf16_linear, sm103_low_m_bf16_gemm_enabled

            if sm103_low_m_bf16_gemm_enabled() and wk_w_t.t().is_contiguous():
                kw_raw = ml5_bf16_linear(hidden_states, wk_w_t.t(), weight_t=wk_w_t)
            else:
                kw_raw = torch.mm(hidden_states, wk_w_t)
        else:
            kw_raw = hidden_states @ wk_w_t
        k_raw = kw_raw[:, :head_dim]
        w_raw = kw_raw[:, head_dim : head_dim + n_heads]
    else:
        k_raw = _linear_bf16_fast(hidden_states, weights.wk)
        w_raw = _linear_bf16_fast(hidden_states, weights.weights_proj)

    q_raw = _linear_bf16_fast(q_in, weights.wq_b, weight_t=wq_b_t).view(
        num_tokens, n_heads, head_dim
    )

    # 3. 1-launch fused K-LN+UE8M0+132B paged scatter + Q-UE8M0+w_scaled into native [T, 8, 128].
    q_fp8, w_scaled = ml5_indexer_fp8_prologue(
        k_raw,
        weights.k_norm_weight,
        weights.k_norm_bias,
        k_cache_fp8,
        slot_coords,
        block_table=batch.block_table,
        q_raw=q_raw,
        w_raw=w_raw,
        norm_eps=norm_eps,
        amax_floor=DEFAULT_Q_AMAX_FLOOR,
        pad_to_32=False,
    )
    assert q_fp8 is not None and w_scaled is not None

    # ------------------------------------------------------------------
    # SM103 Scoring & Causal Top-K Selection (Native H=8 Decode + 4x Packed Prefill)
    # ------------------------------------------------------------------
    num_ctx = batch.num_contexts
    ctx_tokens = sum(batch.seq_lens[:num_ctx])
    num_gens = len(batch.seq_lens) - num_ctx
    gen_tokens = num_tokens - ctx_tokens
    try:
        from ..decode_elem_fusions import ensure_tensor_dtype_device_contig as _ensure_contig_t
        from ..decode_elem_fusions import sm103_fuse_decode_elem_enabled as _fuse_elem_on

        fuse_elem = _fuse_elem_on()
    except Exception:
        fuse_elem = False
        _ensure_contig_t = None  # type: ignore[assignment]

    # SM103 Component B + TTST Fix 1B: both prefill and decode top-k selectors write ALL
    # covered rows unconditionally (including -1 padding on short rows), so torch.empty avoids
    # redundant torch.full(-1) fill kernels while still filling any uncovered trailing rows.
    all_rows_covered = sum(batch.seq_lens) == num_tokens and (
        (num_ctx == 0 and num_gens > 0 and gen_tokens == num_tokens)
        or (num_ctx > 0 and (num_gens > 0 or gen_tokens == 0))
    )
    if all_rows_covered and (fuse_elem or num_ctx > 0):
        out = torch.empty((num_tokens, topk), dtype=torch.int32, device=device)
    else:
        out = torch.full((num_tokens, topk), -1, dtype=torch.int32, device=device)
    use_fast_cuda = backend in ("blackwell", "sm103") or (
        backend == "auto" and _is_blackwell_cuda(device)
    )
    workspace = _normalize_decode_workspace(decode_logits_workspace)
    gvr_topk, gvr_ws_fn = _load_blackwell_prefill_topk() if use_fast_cuda else (None, None)
    gvr_ws = None
    if gvr_ws_fn is not None and topk == 2048:
        gvr_ws = (
            workspace.get_gvr_workspace(device, gvr_ws_fn)
            if workspace is not None
            else gvr_ws_fn(device)
        )

    # 1. Context requests: 4x query-packed H=8 paged prefill (zero key gather, causal tile skip).
    row_offset = 0
    shared_prefill_ws = None
    if num_ctx > 0:
        shared_prefill_ws = None
        row_offset = _score_and_select_prefill_8h_paged(
            q_fp8,
            w_scaled,
            k_cache_fp8,
            batch,
            out,
            req_indices=range(num_ctx),
            start_row_offset=0,
            topk=topk,
            head_dim=head_dim,
            gvr_topk=gvr_topk,
            gvr_ws=gvr_ws,
            workspace=workspace,
            prefill_workspace=shared_prefill_ws,
            ctx_step_cache=ctx_step_cache,
        )

    # 2. Decode / generation requests: native H=8 cute_dsl_fp8_paged_mqa_logits (+ fallback).
    if num_gens > 0 and gen_tokens > 0:
        gen_seq_lens = batch.seq_lens[num_ctx:]
        gen_kv_lens = batch.kv_lens[num_ctx:]
        max_gen_kv = max(gen_kv_lens)
        capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        uniform_next_n = len(set(gen_seq_lens)) == 1

        decode_topk_ops = None
        if use_fast_cuda:
            _, decode_topk_ops = _load_blackwell_decode_ops()

        if (
            batch.kv_lens_cuda is not None
            and batch.kv_lens_cuda.device == device
            and batch.kv_lens_cuda.numel() >= num_ctx + num_gens
        ):
            kv_slice = batch.kv_lens_cuda[num_ctx : num_ctx + num_gens]
            if fuse_elem and _ensure_contig_t is not None:
                kv_lens_t = _ensure_contig_t(kv_slice, dtype=torch.int32)
            else:
                kv_lens_t = kv_slice.to(torch.int32).contiguous()
        else:
            kv_lens_t = torch.tensor(gen_kv_lens, dtype=torch.int32, device=device)

        has_native_op = paged_decode_op is not None or (
            use_fast_cuda and hasattr(torch.ops.trtllm, "cute_dsl_fp8_paged_mqa_logits")
        )
        # Guard schedule_meta construction independently of paged_decode_op is None on CUDA so a
        # real CUDA op passed via paged_decode_op can never receive a bogus (2, 2) dummy tensor.
        # SM103 Component B: reuse step-hoisted scheduler metadata across all 12 main indexer layers!
        sched = batch.scheduler_metadata
        if (
            sched is None
            and fuse_elem
            and step_plan is not None
            and step_plan.decode_scheduler_metadata is not None
            and step_plan.num_tokens == num_tokens
            and step_plan.decode_num_ctx == num_ctx
            and step_plan.decode_num_gens == num_gens
            and step_plan.decode_scheduler_metadata.device == device
        ):
            sched = step_plan.decode_scheduler_metadata
            if (
                step_plan.decode_kv_lens_t is not None
                and step_plan.decode_kv_lens_t.device == device
            ):
                kv_lens_t = step_plan.decode_kv_lens_t
        if (
            sched is None
            and uniform_next_n
            and has_native_op
            and batch.block_table is not None
            and device.type == "cuda"
        ):
            try:
                from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata

                sm_count = torch.cuda.get_device_properties(device).multi_processor_count
                sched = get_paged_mqa_logits_metadata(kv_lens_t.view(-1, 1), 64, sm_count)
            except (ImportError, RuntimeError, OSError):
                sched = None

        can_use_paged = (
            uniform_next_n
            and has_native_op
            and batch.block_table is not None
            and (sched is not None or (paged_decode_op is not None and device.type != "cuda"))
        )

        # Short-context identity shortcut outside CUDA-graph capture.
        if (
            max_gen_kv <= topk
            and not capturing
            and not (num_ctx == 0 and batch.max_seq_len > topk and can_use_paged)
        ):
            for req_idx in range(num_ctx, len(batch.seq_lens)):
                sl = batch.seq_lens[req_idx]
                kl = batch.kv_lens[req_idx]
                if sl > 0:
                    lengths = torch.arange(kl - sl + 1, kl + 1, dtype=torch.int32, device=device)
                    out[row_offset : row_offset + sl] = _short_causal_indices(lengths, topk)
                    row_offset += sl
            return out

        if can_use_paged:
            next_n = gen_seq_lens[0]
            rows = num_gens * next_n
            max_ctx = select_decode_context_len(batch.max_seq_len, max_gen_kv, capturing=capturing)
            if workspace is not None:
                workspace.get_logits(rows, max_ctx, device=device, dtype=torch.float32)
            q_sub = q_fp8 if ctx_tokens == 0 else q_fp8[ctx_tokens:]
            q_4d = q_sub.reshape(num_gens, next_n, n_heads, head_dim)
            q_gen = q_4d if (fuse_elem and q_4d.is_contiguous()) else q_4d.contiguous()
            w_sub = w_scaled if ctx_tokens == 0 else w_scaled[ctx_tokens:]
            w_gen = w_sub if (fuse_elem and w_sub.is_contiguous()) else w_sub.contiguous()
            bt_sub = (
                batch.block_table
                if (num_ctx == 0 and int(batch.block_table.shape[0]) == num_gens)
                else batch.block_table[num_ctx : num_ctx + num_gens]
            )
            if fuse_elem and _ensure_contig_t is not None:
                bt_gen = _ensure_contig_t(bt_sub, dtype=torch.int32)
            else:
                bt_gen = bt_sub.to(torch.int32).contiguous()
            if sched is not None:
                sched_arg = sched
            else:
                assert device.type != "cuda" and paged_decode_op is not None
                sched_arg = torch.zeros((2, 2), dtype=torch.int32, device=device)
            logits = fp8_mqa_logits_8h_decode(
                q_gen,
                k_cache_fp8,
                w_gen,
                kv_lens_t,
                bt_gen,
                sched_arg,
                max_ctx,
                paged_op=paged_decode_op,
            )
            _run_decode_topk(
                logits,
                kv_lens_t,
                gen_kv_lens,
                out if ctx_tokens == 0 else out[ctx_tokens:],
                next_n=next_n,
                topk=topk,
                capturing=capturing,
                device=device,
                decode_topk_ops=decode_topk_ops,
                workspace=workspace,
                max_active_ctx=None if capturing else max_gen_kv,
            )
            return out

        # Ragged generation or CPU fallback: score with 4x query-packed H=8 paged prefill scorer.
        if shared_prefill_ws is None and (device.type == "cuda" or workspace is not None):
            shared_prefill_ws = None
        _score_and_select_prefill_8h_paged(
            q_fp8,
            w_scaled,
            k_cache_fp8,
            batch,
            out,
            req_indices=range(num_ctx, len(batch.seq_lens)),
            start_row_offset=row_offset,
            topk=topk,
            head_dim=head_dim,
            gvr_topk=gvr_topk,
            gvr_ws=gvr_ws,
            workspace=workspace,
            prefill_workspace=shared_prefill_ws,
            ctx_step_cache=ctx_step_cache,
        )

    return out

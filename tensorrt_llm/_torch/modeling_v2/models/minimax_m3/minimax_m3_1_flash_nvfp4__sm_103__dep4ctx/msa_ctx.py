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
"""The MSA sparse attention of the sm_103 DEP4 context worker: the family's backend with this target's context phase.

The family's MSA classes (`..msa`) run the indexer and the cache writes. This module adds:

* `Dep4ctxMsaPrefillFmha`: the NVFP4 sparse prefill of the context phase. The k2q CSR worklist is built into the
  per-step workspace with the work-item size capped at `PREFILL2_TARGET_Q` queries and its items issued heaviest
  first (LPT) wherever the packaged C++ or Triton sort takes the schedule; past that cap the builder's order stays
  (the torch fallback sort costs more than the order saves). The forward runs the generated core
  (`msa_core`). With a sink on the layer (`msa_sparse_out_mxfp8_sink`), eager calls of at least `C1_MIN_ROWS`
  rows have the combine also write the output as MXFP8 for o_proj. Every item keeps each (query, block) partial and
  the combine unchanged, so the BF16 output is the packaged entry point's.
* `Dep4ctxMsaMetadata`: the context proxy plan takes 128-row query tiles and the KV-split ladder
  `PROXY_LADDER` (a max score is per (row, KV block), so the score table bits do not depend on the tile or the
  split), and a KV-split segmented proxy plan over an NVFP4 index-K cache addresses the step's compact E4M3 copy.
* `Dep4ctxMsaSparseAttention`: the family backend with the two above.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3 import runtime_hooks_compat
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa import engine as _msa_engine
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa import msa_indexer as _msa_indexer
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa import msa_prefill as _fam_prefill
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.cache_manager import (
    MiniMaxM31KVCacheManagerV2,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.msa_backend import (
    MiniMaxM31MsaSparseAttention,
    MiniMaxM31MsaSparseAttentionMetadata,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.msa_decode import M31MsaDecodeFmha
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.msa_indexer import (
    MsaIndexer,
    proxy_plan_kwargs,
)
from tensorrt_llm._torch.utils import is_torch_compiling
from tensorrt_llm._utils import maybe_pin_memory
from tensorrt_llm.logger import logger

from . import msa_core

__all__ = [
    "C1_MIN_ROWS",
    "MSA_POLICY",
    "PREFILL2_TARGET_Q",
    "PROXY_LADDER",
    "Dep4ctxMsaMetadata",
    "Dep4ctxMsaPrefillFmha",
    "Dep4ctxMsaSparseAttention",
    "arm_target_paths",
    "c1_pair",
    "lpt_sort_path",
    "prefill2_target_q",
    "run_hooks",
    "segment_page_table",
    "target_backend_enabled",
    "use_target_backend",
]

# The sparse prefill's work-item cap (queries per (KV block, KV head) item).
PREFILL2_TARGET_Q = 512
# The combine writes o_proj's MXFP8 copy only for calls of at least this many rows: below it the extra epilogue costs
# more than o_proj's quantize saves.
C1_MIN_ROWS = 12288
# The context proxy plan's KV splits by the step's longest query span: (max rows, top split, min KV pages per split).
PROXY_LADDER = ((128, 64, 1), (2048, 32, 20), (4096, 16, 20), (16384, 8, 40))
# The prefill proxy plan policy (MsaRuntimePolicy fields). An engine whose policy lacks the fields drops them; the
# target's metadata applies the same plan either way (Dep4ctxMsaMetadata._msa_proxy_plan_kwargs).
MSA_POLICY: Dict[str, object] = dict(
    prefill_proxy_qo_tile=128,
    prefill_proxy_kv_splits=4,
    prefill_proxy_kv_splits_by_rows=PROXY_LADDER,
)
# Scheduler rows one Triton program of the packaged LPT sort takes; key bits the packaged sorts pack.
_LPT_MAX_ROWS = 16384
_LPT_KEY_BITS = 61


@dataclasses.dataclass(frozen=True)
class _ProxyPolicy:
    """The prefill proxy fields proxy_plan_kwargs reads."""

    prefill_proxy_qo_tile: int
    prefill_proxy_kv_splits: int
    prefill_proxy_kv_splits_by_rows: tuple


_PROXY_POLICY = _ProxyPolicy(**MSA_POLICY)


# ------------------------------------------------------------------------------------------------------------------
# k2q CSR worklist: work-item cap and LPT order.
# ------------------------------------------------------------------------------------------------------------------


def prefill2_target_q(default_target: int, qhead_per_kv: int) -> int:
    """The work-item size the forward schedule uses: at most PREFILL2_TARGET_Q queries, rounded up to the kernel's
    query-group granularity (128 // qhead_per_kv)."""
    group = max(1, 128 // max(1, int(qhead_per_kv)))
    target = min(int(default_target), PREFILL2_TARGET_Q)
    return max(group, -(-target // group) * group)


def _lpt_key_layout(n_rows: int, q_cap: int, q_bound: int, total_rows: int, head_kv: int):
    """(fits, block, shifts) of the packaged LPT sort key for a schedule of `n_rows` rows."""
    bq = max(int(q_bound), 1).bit_length()
    br = max(int(total_rows), 1).bit_length()
    bh = max(int(head_kv), 1).bit_length()
    bc = max(int(q_cap), 1).bit_length() + 1
    block = 1 << max(int(n_rows) - 1, 1).bit_length()
    bi = block.bit_length()
    fits = bc + bh + br + bq + bi <= _LPT_KEY_BITS
    s_q = bi
    s_r = s_q + bq
    s_h = s_r + br
    s_c = s_h + bh
    return fits, block, ((1 << bc) - 1, s_c, s_h, s_r, s_q)


def lpt_sort_path(
    n_rows: int,
    *,
    q_cap: int,
    q_bound: int,
    total_rows: int,
    head_kv: int,
    has_ext: bool,
    has_triton: bool,
) -> Optional[str]:
    """Which packaged LPT sort takes a schedule: "ext" (the builder extension), "triton" (one program, at most
    _LPT_MAX_ROWS rows), or None to keep the builder's order. Host-side shapes only."""
    fits, block, _ = _lpt_key_layout(n_rows, q_cap, q_bound, total_rows, head_kv)
    if not fits:
        return None
    if has_ext:
        return "ext"
    if has_triton and block <= _LPT_MAX_ROWS:
        return "triton"
    return None


@functools.lru_cache(maxsize=1)
def _lpt_parts():
    """(prepare_k2q_csr module, builder extension with run_lpt_reorder or None) of the loaded MSA build, or None."""
    _fam_prefill._msa_sparse_api()  # the fmha_sm100 package and its CuTe DSL name shim
    try:
        from fmha_sm100.cute.src.sm100 import prepare_k2q_csr
    except ImportError:
        return None
    ext_getter = getattr(prepare_k2q_csr, "_lpt_ext", None)
    return prepare_k2q_csr, (ext_getter() if ext_getter is not None else None)


_LPT_COUNTS = {"ordered": 0, "kept": 0}


def _lpt_order(schedule, *, q_cap: int, q_bound: int, total_rows: int, head_kv: int) -> None:
    """Issue the schedule's live work items heaviest first where the packaged C++ or Triton sort takes it; past the
    Triton sort's row cap (without the extension) the builder's emission order stays. Only the issue order changes:
    every partial's slot is assigned before, so no output bit changes."""
    md = schedule.scheduler_metadata
    parts = _lpt_parts()
    module, ext = parts if parts is not None else (None, None)
    triton_kernel = getattr(module, "_lpt_sort_rows_kernel", None) if module is not None else None
    path = lpt_sort_path(
        int(md.shape[0]),
        q_cap=q_cap,
        q_bound=q_bound,
        total_rows=total_rows,
        head_kv=head_kv,
        has_ext=ext is not None and md.is_cuda and md.is_contiguous(),
        has_triton=triton_kernel is not None and md.is_cuda and md.is_contiguous(),
    )
    _, block, (cap_mask, s_c, s_h, s_r, s_q) = _lpt_key_layout(
        int(md.shape[0]), q_cap, q_bound, total_rows, head_kv
    )
    if path == "ext" and not ext.run_lpt_reorder(
        md, schedule.work_count, cap_mask, s_c, s_h, s_r, s_q
    ):
        path = "triton" if triton_kernel is not None and block <= _LPT_MAX_ROWS else None
    if path == "triton":
        out = torch.empty_like(md)
        triton_kernel[(1,)](
            md,
            out,
            schedule.work_count,
            int(md.shape[0]),
            cap_mask,
            s_c,
            s_h,
            s_r,
            s_q,
            BLOCK=block,
            num_warps=16 if block >= 8192 else 8,
        )
        md.copy_(out)
    key = "kept" if path is None else "ordered"
    _LPT_COUNTS[key] += 1
    if _LPT_COUNTS[key] == 1:
        logger.info(
            f"[M3.1 dep4ctx] sparse-prefill LPT order {key} (first: {int(md.shape[0])} scheduler rows, "
            f"target_q_per_cta {int(schedule.target_q_per_cta)})"
        )


def _k2q_csr(
    sparse,
    q2k: torch.Tensor,
    cu_q: torch.Tensor,
    cu_kv: torch.Tensor,
    page_size: int,
    *,
    total_k: int,
    max_seqlen_k: int,
    max_seqlen_q: int,
    total_rows: int,
    qhead_per_kv: int,
    metadata,
) -> tuple:
    """The k2q CSR worklist (row_ptr, q_indices, schedule) with the PREFILL2 cap and the LPT order, built into the
    per-step workspace kept on the metadata (sized by the step geometry; the builder writes it whole on every call).
    A build without the packaged internals takes build_k2q_csr(schedule_order="lpt") itself."""
    head_kv, total_q, topk = (int(x) for x in q2k.shape)
    parts = _fam_prefill._k2q_csr_parts() if _msa_indexer.PREFILL_HOST_TRIMS else None
    if (
        parts is None
        or page_size != 128
        or topk not in (4, 8, 16, 32)
        or total_rows <= 0
        or total_q <= 0
        or head_kv <= 0
        or not q2k.is_contiguous()
    ):
        return sparse.build_k2q_csr(
            q2k,
            cu_q,
            cu_kv,
            page_size,
            total_k=total_k,
            max_seqlen_k=max_seqlen_k,
            max_seqlen_q=max_seqlen_q,
            total_rows=total_rows,
            qhead_per_kv=qhead_per_kv,
            return_schedule=True,
            **(
                {"schedule_order": "lpt"}
                if _fam_prefill._csr_builder_takes_order(sparse.build_k2q_csr)
                else {}
            ),
        )
    run, model, schedule_type = parts
    device = q2k.device
    key = (device, head_kv, total_q, topk, total_rows, qhead_per_kv)
    cached = metadata._msa_csr_workspace
    if cached is None or cached[0] != key:
        target_q_per_cta = prefill2_target_q(
            model.balanced_target_q_per_cta(
                total_q=total_q,
                topk=topk,
                blk_kv=page_size,
                head_kv=head_kv,
                qhead_per_kv=qhead_per_kv,
                device=device,
            ),
            qhead_per_kv,
        )
        capacity = model.flat_schedule_capacity(
            total_rows=total_rows,
            total_q=total_q,
            topk=topk,
            head_kv=head_kv,
            target_q_per_cta=target_q_per_cta,
        )
        q_indices = torch.empty((head_kv, total_q * topk), dtype=torch.int32, device=device)
        schedule = schedule_type(
            enabled=True,
            scheduler_metadata=torch.empty((capacity, 6), dtype=torch.int32, device=device),
            work_count=torch.empty((1,), dtype=torch.int32, device=device),
            qsplit_indices=torch.empty_like(q_indices),
            split_counts=torch.empty((total_q, head_kv), dtype=torch.int32, device=device),
            target_q_per_cta=target_q_per_cta,
        )
        row_ptr = torch.empty((head_kv, total_rows + 1), dtype=torch.int32, device=device)
        cached = (key, row_ptr, q_indices, schedule)
        metadata._msa_csr_workspace = cached
    _, row_ptr, q_indices, schedule = cached
    max_kv_blocks = (max(int(max_seqlen_k), page_size) + page_size - 1) // page_size
    run(
        q2k,
        cu_q,
        cu_kv,
        row_ptr,
        q_indices,
        schedule.scheduler_metadata,
        schedule.work_count,
        schedule.qsplit_indices,
        schedule.split_counts,
        topk,
        page_size,
        total_rows,
        max_kv_blocks,
        schedule.target_q_per_cta,
        schedule.work_capacity,
        int(max_seqlen_q),
    )
    _lpt_order(
        schedule,
        q_cap=int(schedule.target_q_per_cta),
        q_bound=total_q * topk,
        total_rows=total_rows,
        head_kv=head_kv,
    )
    return row_ptr, q_indices, schedule


# ------------------------------------------------------------------------------------------------------------------
# Forward + combine (with o_proj's MXFP8 copy).
# ------------------------------------------------------------------------------------------------------------------


def c1_pair(
    out: torch.Tensor, sink: Optional[Callable], *, combine_takes_o_fp8: bool
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The (E4M3 [rows, width] uint8, swizzled UE8M0 uint8 1-D) pair the combine fills beside `out` for `sink`,
    or None (o_proj quantizes). Eager calls of at least C1_MIN_ROWS rows of bf16 [rows, heads, 128] output only."""
    if (
        sink is None
        or not combine_takes_o_fp8
        or is_torch_compiling()
        or torch.cuda.is_current_stream_capturing()
        or out.dtype != torch.bfloat16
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
    # The combine writes the live rows' scales; the padding rows' scale bytes must be zero (MSA contract).
    sf_alloc = torch.empty if rows_padded == rows else torch.zeros
    return (
        torch.empty((rows, width), dtype=torch.uint8, device=out.device),
        sf_alloc((rows_padded * width // 32,), dtype=torch.uint8, device=out.device),
    )


def _sparse_attention_into(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    k_global_scale: torch.Tensor,
    v_global_scale: torch.Tensor,
    k2q_row_ptr: torch.Tensor,
    k2q_q_indices: torch.Tensor,
    schedule,
    topk: int,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    blk_kv: int,
    softmax_scale: float,
    page_table: torch.Tensor,
    seqused_k: torch.Tensor,
    out: torch.Tensor,
    metadata,
    mxfp8: Optional[Tuple[torch.Tensor, torch.Tensor]],
) -> bool:
    """sparse_atten_nvfp4_kv_func(..., causal=True) combined straight into `out` (and, with `mxfp8`, its MXFP8
    copy), the forward on the generated core. Validates the inputs once per step geometry. Returns False, having done
    nothing, where it does not apply."""
    parts = _fam_prefill._nvfp4_attention_parts()
    if (
        parts is None
        or schedule is None
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or tuple(out.shape) != tuple(q.shape)
    ):
        return False
    validate_inputs, validate_schedule, launch_forward, combine = parts
    total_q, head_q, head_dim = (int(x) for x in q.shape)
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
    head_kv = cached[1]
    # Allocated per call: a long prefill's partials run to gigabytes, which the layers between two attentions need back.
    device = q.device
    o_partial = torch.empty((topk, total_q, head_q, head_dim), dtype=torch.bfloat16, device=device)
    lse_partial = torch.empty((topk, total_q, head_q), dtype=torch.float32, device=device)
    lse_out = torch.empty((total_q, head_q), dtype=torch.float32, device=device)
    msa_core.core_launcher(launch_forward)(
        q.contiguous(),
        k,
        v,
        k_scale,
        v_scale,
        k_global_scale.contiguous(),
        v_global_scale.contiguous(),
        k2q_row_ptr.contiguous(),
        k2q_q_indices.contiguous(),
        schedule.qsplit_indices.contiguous(),
        schedule.split_counts.contiguous(),
        cu_seqlens_q.contiguous(),
        cu_seqlens_k.contiguous(),
        page_table.contiguous(),
        seqused_k.contiguous(),
        o_partial,
        lse_partial,
        None,
        float(softmax_scale),
        1.0,
        False,
        int(k2q_row_ptr.shape[1] - 1),
        int(blk_kv),
        head_kv,
        int(max_seqlen_q),
        causal=True,
        schedule=schedule,
    )
    combine(
        o_partial,
        lse_partial,
        out,
        lse_out,
        lse_temperature_partial=None,
        lse_temperature_out=None,
        cu_seqlens=cu_seqlens_q,
        split_counts=schedule.split_counts,
        output_scale=None if q.dtype == torch.float8_e4m3fn else v_global_scale,
        use_pdl=True,
        **({"o_fp8": mxfp8[0], "sf_out": mxfp8[1]} if mxfp8 is not None else {}),
    )
    return True


_C1_LOGGED: list = []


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
    num_rows: Optional[int],
    out: torch.Tensor,
    mxfp8_sink: Optional[Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]] = None,
) -> None:
    """Sparse attention over the packed NVFP4 cache with the MSA CSR kernel, the context prefix of `num_rows` batch
    rows, into `out`. `mxfp8_sink(out_2d, o_fp8, sf)`: receives the combine's MXFP8 copy where c1_pair takes the
    call."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.kernels.msa_utils import (
        MSA_REQUIRED_TOPK,
    )

    sparse = _fam_prefill._msa_sparse_api()
    for name, scale in (("K", k_global_scale), ("V", v_global_scale)):
        if scale.dtype != torch.float32 or scale.numel() != 1:
            raise ValueError(f"MiniMax-M3 NVFP4 {name} dequantization scale must be one FP32 value")
        if scale.data_ptr() % 16 != 0:
            raise ValueError(
                f"MiniMax-M3 NVFP4 {name} dequantization scale must be 16-byte aligned"
            )
    if scale_buffers.shape[:2] != k_paged.shape[:1] + (2,):
        raise ValueError(
            "MiniMax-M3 NVFP4 scale buffers must be [pages, 2, heads, page, D/16]; "
            f"got {tuple(scale_buffers.shape)} for K {tuple(k_paged.shape)}"
        )
    batch = int(getattr(metadata, "_msa_live_batch", 0))
    if batch <= 0:
        raise RuntimeError("MiniMax-M3 NVFP4 sparse attention metadata was not prepared")
    max_q_len = int(metadata._msa_max_q_len)
    max_kv_len = int(metadata._msa_max_kv_len_all)
    total_k = int(metadata._msa_total_k)
    total_k_rows = int(metadata._msa_total_k_rows)
    if num_rows is not None:
        if not 0 < num_rows <= batch:
            raise ValueError(f"MiniMax-M3 NVFP4 row limit ({num_rows}) must lie in (0, {batch}].")
        batch = num_rows
        max_q_len, max_kv_len, total_k, total_k_rows = metadata._msa_context_prefix_bounds
        if total_k_rows <= 0:
            raise RuntimeError(
                "MiniMax-M3 NVFP4 attention was narrowed to a context prefix of "
                f"{num_rows} row(s), but prepare() staged no bounds for one."
            )
    cu_q = metadata.msa_cu_q_lens[: batch + 1]
    cu_kv = metadata.msa_cu_kv_lens[: batch + 1]
    topk = int(kv_block_indexes.shape[-1])
    page_size = int(k_paged.shape[2])
    if topk != MSA_REQUIRED_TOPK:
        raise ValueError(f"MiniMax-M3 MSA NVFP4 requires topK={MSA_REQUIRED_TOPK}, got {topk}")

    # A short pure-prefill step hands every layer the same identity selection, so its worklist is layer-invariant.
    identity = metadata._msa_prefill_identity
    csr_key = (batch, int(kv_block_indexes.shape[0]))
    cached = metadata._msa_identity_csr
    if (
        identity is not None
        and cached is not None
        and cached[0] is identity
        and cached[1] == csr_key
    ):
        k2q_row_ptr, k2q_q_indices, schedule = cached[2]
    else:
        k2q_row_ptr, k2q_q_indices, schedule = _k2q_csr(
            sparse,
            kv_block_indexes.permute(1, 0, 2).contiguous(),
            cu_q,
            cu_kv,
            page_size,
            total_k=total_k,
            max_seqlen_k=max_kv_len,
            max_seqlen_q=max_q_len,
            total_rows=total_k_rows,
            qhead_per_kv=int(q.shape[1]) // int(k_paged.shape[1]),
            metadata=metadata,
        )
        if identity is not None:
            metadata._msa_identity_csr = (identity, csr_key, (k2q_row_ptr, k2q_q_indices, schedule))
    k_data = k_paged.view(torch.uint8)
    v_data = v_paged.view(torch.uint8)
    k_scale = scale_buffers[:, 0].view(torch.uint8)
    v_scale = scale_buffers[:, 1].view(torch.uint8)
    page_table = metadata.msa_block_table[:batch]
    seqused_k = metadata.msa_seq_lens_cuda[:batch]
    if _msa_indexer.PREFILL_HOST_TRIMS:
        parts = _fam_prefill._nvfp4_attention_parts()
        mxfp8 = c1_pair(
            out,
            mxfp8_sink,
            combine_takes_o_fp8=parts is not None
            and _fam_prefill._combine_takes(parts[3], "o_fp8"),
        )
        if _sparse_attention_into(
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
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_kv,
            max_seqlen_q=max_q_len,
            blk_kv=page_size,
            softmax_scale=sm_scale,
            page_table=page_table,
            seqused_k=seqused_k,
            out=out,
            metadata=metadata,
            mxfp8=mxfp8,
        ):
            if mxfp8 is not None:
                if not _C1_LOGGED:
                    _C1_LOGGED.append(True)
                    logger.info(
                        f"[M3.1 dep4ctx] the sparse prefill combine writes o_proj's MXFP8 input (first: "
                        f"{int(out.shape[0])} rows, min rows {C1_MIN_ROWS})"
                    )
                mxfp8_sink(out.view(out.shape[0], -1), mxfp8[0].view(torch.float8_e4m3fn), mxfp8[1])
            return
    result = sparse.sparse_atten_nvfp4_kv_func(
        q,
        k_data,
        v_data,
        k_scale,
        v_scale,
        k_global_scale,
        v_global_scale,
        k2q_row_ptr,
        k2q_q_indices,
        topk,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_kv,
        max_seqlen_q=max_q_len,
        max_seqlen_k=max_kv_len,
        blk_kv=page_size,
        causal=True,
        softmax_scale=sm_scale,
        partial_dtype=torch.bfloat16,
        return_softmax_lse=False,
        page_table=page_table,
        seqused_k=seqused_k,
        schedule=schedule,
    )
    out.copy_(result)


class Dep4ctxMsaPrefillFmha(_fam_prefill.M31MsaPrefillFmha):
    """The family's MSA context FMHA, with this target's NVFP4 sparse prefill (see the module docstring)."""

    def run_context(self, params) -> None:
        from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.kernels.msa_utils import (
            msa_paged_kv,
            write_msa_phase_kv,
        )

        attn = params.attn
        metadata = params.meta
        kv_cache_manager = metadata.kv_cache_manager
        kv_block_indexes = params.fwd.sparse_runtime_params.sparse_attn_indices
        nvfp4 = getattr(kv_cache_manager, "is_nvfp4_layer", lambda _: False)(attn.layer_idx)
        if not nvfp4 or kv_block_indexes is None:
            super().run_context(params)
            return
        write_msa_phase_kv(
            attn,
            params.key_input,
            params.value_input,
            metadata,
            params.fwd.attention_input_type,
            token_offset=params.token_offset,
        )
        kv_block_indexes = kv_block_indexes[
            params.token_offset : params.token_offset + params.num_tokens
        ]
        kv_scale_quant_orig = params.fwd.kv_scale_quant_orig
        if kv_scale_quant_orig is None:
            raise RuntimeError("NVFP4 sparse prefill requires dequantization scales")
        if params.seq_offset != 0:
            raise ValueError("NVFP4 sparse prefill must cover the context prefix")
        num_tokens = int(params.query_input.shape[0])
        if num_tokens == 0:
            return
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
            num_rows=metadata.num_contexts,
            out=params.output.view(num_tokens, attn.num_heads, head_dim),
            mxfp8_sink=getattr(attn, "msa_sparse_out_mxfp8_sink", None),
        )


# ------------------------------------------------------------------------------------------------------------------
# Proxy plan: the ladder, and the segmented plan over an NVFP4 index-K cache.
# ------------------------------------------------------------------------------------------------------------------


def segment_page_table(
    qo_lens: list, qo_offsets: list, page_size: int, segment_len: int
) -> np.ndarray:
    """The page table a KV-split segmented proxy plan reads over the step's compact index-K copy (page `i` of the
    copy is the step's `i`-th page in flattened page-table order): each segment of at most `segment_len` queries
    gets its row's pages up to its own causal end, as msa_indexer's segmented plan gathers them. int32 [pages]."""
    parts = []
    row_first_page = 0
    for qo_len, prefix in zip(qo_lens, qo_offsets):
        for first in range(0, int(qo_len), segment_len):
            n = min(segment_len, int(qo_len) - first)
            pages = (int(prefix) + first + n + page_size - 1) // page_size
            parts.append(np.arange(row_first_page, row_first_page + pages, dtype=np.int32))
        row_first_page += (int(prefix) + int(qo_len) + page_size - 1) // page_size
    return np.concatenate(parts) if parts else np.zeros((0,), dtype=np.int32)


_SEGMENT_LOGGED: list = []


class Dep4ctxMsaMetadata(MiniMaxM31MsaSparseAttentionMetadata):
    """The family's MSA step metadata, with this target's context proxy plan."""

    _msa_lean_tables = True
    # (segmented proxy plan, the page table it reads over the compact NVFP4 index-K copy) of this step, or None.
    _dep4ctx_nvfp4_segment: Optional[tuple] = None

    def _msa_proxy_plan_kwargs(
        self,
        fmha_sm100,
        qo_lens_cpu: torch.Tensor,
        kv_lens_cpu: torch.Tensor,
        rows: Optional[Tuple[int, int]],
        page_size: int,
    ) -> dict:
        """The plain proxy plan at 128-row query tiles with the PROXY_LADDER KV splits."""
        return proxy_plan_kwargs(
            _PROXY_POLICY, fmha_sm100, qo_lens_cpu, kv_lens_cpu, rows, page_size
        )

    def _build_step_plans(self) -> None:
        self._dep4ctx_nvfp4_segment = None
        super()._build_step_plans()
        if str(getattr(self.kv_cache_manager, "indexer_kv_dtype", "")) != "nvfp4":
            return
        thunk = self._msa_prefill_proxy_plan_thunk
        if thunk is not None:

            def build() -> tuple:
                plan, kv_indices = thunk()
                self._note_nvfp4_segments(plan, kv_indices)
                return plan, kv_indices

            self._msa_prefill_proxy_plan_thunk = build
        else:
            self._note_nvfp4_segments(
                self._msa_prefill_proxy_plan, self._msa_prefill_proxy_kv_indices
            )

    def _note_nvfp4_segments(self, plan, kv_indices) -> None:
        """For a segmented proxy plan (the only kind with its own page table), the table it reads over the compact
        NVFP4 index-K copy: the family's run_indexer scores the copy through its identity table, which addresses the
        unsplit plan only."""
        if plan is None or kv_indices is None:
            return
        rows = self._msa_proxy_plan_rows()
        if rows is None:
            return
        last = rows[1]
        table = segment_page_table(
            self.msa_qo_lens_cpu[:last].tolist(),
            self.msa_qo_offset_cpu[:last].tolist(),
            int(self.kv_cache_manager.tokens_per_block),
            _msa_indexer._PROXY_SEGMENT_LEN,
        )
        if int(table.shape[0]) != int(kv_indices.shape[0]):
            raise RuntimeError(
                f"MiniMax-M3.1 dep4ctx: the segmented proxy plan reads {int(kv_indices.shape[0])} pages, the compact "
                f"index-K copy table has {int(table.shape[0])}"
            )
        device_table = maybe_pin_memory(torch.from_numpy(table)).to(
            kv_indices.device, non_blocking=True
        )
        self._dep4ctx_nvfp4_segment = (plan, device_table)
        if not _SEGMENT_LOGGED:
            _SEGMENT_LOGGED.append(True)
            logger.info(
                "[M3.1 dep4ctx] the segmented proxy plan reads the compact NVFP4 index-K copy "
                f"(first: {int(table.shape[0])} pages)"
            )


class _Dep4ctxMsaIndexer(MsaIndexer):
    """The family's indexer; a segmented proxy plan over an NVFP4 index-K cache reads its own compact-copy table."""

    def __init__(self, config):
        super().__init__(config)
        # (segmented proxy plan, its compact-copy page table) of the current step, set by the backend per call.
        self.nvfp4_segment: Optional[tuple] = None

    def select_blocks(self, *args, **kwargs):
        segment = self.nvfp4_segment
        if segment is not None and kwargs.get("proxy_plan") is segment[0]:
            kwargs["kv_indices"] = segment[1]
        return super().select_blocks(*args, **kwargs)


class Dep4ctxMsaSparseAttention(MiniMaxM31MsaSparseAttention):
    """The family's MSA sparse attention with this target's context phase and proxy plan."""

    Metadata = Dep4ctxMsaMetadata
    prepended_fmha_lib_classes = (M31MsaDecodeFmha, Dep4ctxMsaPrefillFmha)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.indexer = _Dep4ctxMsaIndexer(self.m3_config)

    def run_indexer(self, idx_q, idx_k, metadata, **kwargs):
        self.indexer.nvfp4_segment = getattr(metadata, "_dep4ctx_nvfp4_segment", None)
        try:
            return super().run_indexer(idx_q, idx_k, metadata, **kwargs)
        finally:
            self.indexer.nvfp4_segment = None


# ------------------------------------------------------------------------------------------------------------------
# How the target puts the backend in front of the engine.
# ------------------------------------------------------------------------------------------------------------------


def run_hooks() -> Dict[str, object]:
    """The RuntimeHooks fields that make the engine build this backend's metadata and the family's KV cache manager:
    `attention_backend_cls` / `kv_cache_manager_cls` on an engine with them, else `sparse_attention`; empty
    (main's MSA classes keep the model) on an engine with neither."""
    if runtime_hooks_compat.has_hook("attention_backend_cls") and runtime_hooks_compat.has_hook(
        "kv_cache_manager_cls"
    ):
        return dict(
            attention_backend_cls=Dep4ctxMsaSparseAttention,
            kv_cache_manager_cls=MiniMaxM31KVCacheManagerV2,
        )
    if _msa_engine.family_msa_enabled():
        from tensorrt_llm._torch.pyexecutor.runtime_hooks import SparseAttentionClasses

        return dict(
            sparse_attention=SparseAttentionClasses(
                backend=Dep4ctxMsaSparseAttention,
                kv_cache_manager=MiniMaxM31KVCacheManagerV2,
                warmup_scope=_msa_engine.warmup_scope,
                indexer_prewarm=_msa_engine.indexer_prewarm,
            )
        )
    return {}


def target_backend_enabled() -> bool:
    """Whether the engine builds this target's MSA backend (run_hooks is not empty)."""
    return bool(run_hooks())


_ARMED: list = []


def arm_target_paths() -> None:
    """Process-wide state of the family MSA paths for this worker. The family defaults are this worker's paths
    (segmented proxy plans, the sm_103 prefill top-16 tile select, host trims, MSA prewarm, poolless NVFP4 index-K,
    the proxy max-score buffer allocated per step), so nothing is changed; this records that the target armed them."""
    if not _ARMED:
        _ARMED.append(True)
        logger.info(
            "[M3.1 dep4ctx] MSA paths: proxy split "
            f"{'on' if _msa_indexer.PREFILL_PROXY_SPLIT else 'off'}, prefill tile select "
            f"{'on' if _msa_indexer.PREFILL_SELECT_TILE else 'off'}, host trims "
            f"{'on' if _msa_indexer.PREFILL_HOST_TRIMS else 'off'}"
        )


def use_target_backend(module) -> bool:
    """Rebuild `module.attn` (an `Attention` whose backend main's registry resolved to the MiniMax-M3 MSA backend)
    as this target's backend with the same arguments, when target_backend_enabled; whether it did."""
    if not target_backend_enabled():
        return False
    from tensorrt_llm._torch.attention.backends.sparse.minimax_m3 import MiniMaxM3MsaSparseAttention

    stock = getattr(module, "attn", None)
    if not isinstance(stock, MiniMaxM3MsaSparseAttention) or isinstance(
        stock, Dep4ctxMsaSparseAttention
    ):
        return False
    backend = Dep4ctxMsaSparseAttention(
        stock.layer_idx,
        stock.num_heads,
        stock.head_dim,
        stock.num_kv_heads,
        quant_config=stock.quant_config,
        q_scaling=stock.q_scaling,
        pos_embd_params=None,
        skip_create_weights_in_init=True,
        sparse_params=stock.sparse_params,
        mla_params=None,
        attention_chunk_size=stock.attention_chunk_size,
        dtype=None,
        aux_stream=None,
        kv_cache_dtype=stock.kv_cache_dtype,
        skip_correction_threshold=0.0,
        gqa_decode=None,
        cache_context_plan=bool(getattr(stock, "cache_context_plan", False)),
    )
    backend.update_quant_config(stock.quant_config)
    arm_target_paths()
    module.attn = backend
    return True

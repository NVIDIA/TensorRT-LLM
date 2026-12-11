# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sparse and SWA absorbed MLA attention over a paged BF16 or FP8 latent cache.

Wraps FlashInfer's TRTLLM-GEN sparse MLA decode kernel
(``flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla``, ``backend="trtllm-gen"``, tier 3)
with native FP32 learnable attention sinks and optional base-2 log-sum-exp (LSE) output for
DFly2 read-only history attention. Adapted in pattern from the in-tree
``glm5_next``/``kimi_k31`` sparse-MLA OpWrappers and extended for Hy4-Flash's absorbed
``qk_nope_head_dim=192, kv_lora_rank=512, qk_rope_head_dim=64`` geometry, 64-token pages,
native FP32 ``sinks``, base-2 ``return_lse``, and dual BF16/E4M3 Q/KV dtypes.

Every query row ``r`` (decode, prefill-as-batch, or DFly2 verify/draft alike) attends with its
``H`` local heads to the flat latent cache rows ``indices[r, :min(lengths[r], top_k)]`` of
``kv_cache`` (``[num_pages, 1, 64, 576]``, contiguous). The full 576-wide row ``[c_kv | k_pe]``
serves as the key and its leading 512-wide ``c_kv`` slice serves as the value. Softmax runs in
FP32 with optional per-head FP32 sink logits appended to the denominator (and dropped from the
value sum). Output is BF16 ``[R, H, 512]``; when ``return_lse=True``, the op also returns FP32
``[R, H]`` base-2 log-sum-exp (including ``sinks`` when provided).

Caller-owned buffers passed on every call (allocated once before CUDA-graph capture):

- ``workspace``: contiguous uint8, at least ``WORKSPACE_BYTES`` (32 MiB), zero-initialized
  before first use. Holds TRTLLM-GEN multi-CTA split-KV scratch.
- ``counter``: contiguous uint8, 16-byte aligned, zero-initialized once, at least
  ``counter_bytes(rows, heads, sm_count)`` bytes. The kernel resets its semaphores to zero
  after every launch, so sequential launches on one stream (and replays of one CUDA graph)
  share it.
"""

from __future__ import annotations

import math

import torch
from flashinfer.mla import trtllm_batch_decode_with_kv_cache_mla
from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

#: Workspace bytes required for TRTLLM-GEN split-KV scratch (32 MiB).
WORKSPACE_BYTES = 32 * 1024 * 1024

#: Hy4-Flash MLA latent geometry and KV cache page size.
QK_NOPE_HEAD_DIM = 192
KV_LORA_RANK = 512
QK_ROPE_HEAD_DIM = 64
QK_HEAD_DIM = QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM  # 256
KV_HEAD_DIM = KV_LORA_RANK + QK_ROPE_HEAD_DIM  # 576
TOKENS_PER_BLOCK = 64
DEFAULT_SOFTMAX_SCALE = QK_HEAD_DIM**-0.5  # 0.0625

_INV_LN2 = 1.0 / math.log(2.0)


def counter_bytes(rows: int, num_heads: int, sm_count: int) -> int:
    """Bytes of multi-CTA semaphores needed for ``rows`` query rows of ``num_heads`` heads."""
    return get_trtllm_gen_multi_ctas_kv_counter_bytes(rows, num_heads, sm_count)


class FlashinferSparseMla(OpWrapper):
    """Absorbed sparse/SWA MLA: ``query`` ``[R, H, 576]`` (BF16 or E4M3) over contiguous
    ``kv_cache`` ``[P, 1, 64, 576]`` (matching dtype) -> BF16 ``[R, H, 512]`` (plus FP32
    ``[R, H]`` base-2 LSE when ``return_lse=True``).

    ``indices`` int32 ``[R, top_k]`` (``top_k`` in ``{512, 2048}``) stores flat token-row ids
    in ``[0, P * 64)`` in columns ``0 .. min(lengths[r], top_k) - 1`` and ``-1`` padding after.
    ``lengths`` int32 ``[R]`` holds each row's active KV length (``>= 1``). ``bmm1_scale`` and
    ``bmm2_scale`` may be Python floats or 1-element FP32 CUDA tensors. ``sinks`` is an optional
    contiguous 1D FP32 CUDA tensor of shape ``[H]``. Optional pre-allocated ``out`` (BF16
    ``[R, H, 512]``) and ``lse`` (FP32 ``[R, H]``) are written in-place for CUDA-graph capture.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="tep8 sparse decode BF16: 1 row, 4 heads, top_k=2048, sinks, 256 pages",
            spec=dict(
                rows=1,
                heads=4,
                top_k=2048,
                dtype=torch.bfloat16,
                num_pages=256,
                sinks=True,
                return_lse=False,
            ),
        ),
        Cell(
            why="tep8 SWA decode BF16: 64 rows, 8 heads, top_k=512, sinks, 256 pages",
            spec=dict(
                rows=64,
                heads=8,
                top_k=512,
                dtype=torch.bfloat16,
                num_pages=256,
                sinks=True,
                return_lse=False,
            ),
        ),
        Cell(
            why="tep4/tp4 sparse decode BF16: 64 rows, 8 heads, top_k=2048, sinks, 512 pages",
            spec=dict(
                rows=64,
                heads=8,
                top_k=2048,
                dtype=torch.bfloat16,
                num_pages=512,
                sinks=True,
                return_lse=False,
            ),
        ),
        Cell(
            why="tep4/tp4 SWA dflash verify BF16: 384 rows, 16 heads, top_k=512, sinks, 256 pages",
            spec=dict(
                rows=384,
                heads=16,
                top_k=512,
                dtype=torch.bfloat16,
                num_pages=256,
                sinks=True,
                return_lse=False,
            ),
        ),
        Cell(
            why="tep2 disagg-ctx sparse prefill BF16: 512 rows, 16 heads, top_k=2048, sinks",
            spec=dict(
                rows=512,
                heads=16,
                top_k=2048,
                dtype=torch.bfloat16,
                num_pages=512,
                sinks=True,
                return_lse=False,
            ),
        ),
        Cell(
            why="tep2 disagg-ctx SWA prefill BF16: 512 rows, 32 heads, top_k=512, sinks",
            spec=dict(
                rows=512,
                heads=32,
                top_k=512,
                dtype=torch.bfloat16,
                num_pages=256,
                sinks=True,
                return_lse=False,
            ),
        ),
        Cell(
            why="dep4 sparse max-envelope prefill BF16: 8192 rows, 32 heads, top_k=2048, sinks",
            spec=dict(
                rows=8192,
                heads=32,
                top_k=2048,
                dtype=torch.bfloat16,
                num_pages=512,
                sinks=True,
                return_lse=False,
            ),
        ),
        Cell(
            why="dep4 SWA max-envelope prefill BF16: 8192 rows, 64 heads, top_k=512, sinks",
            spec=dict(
                rows=8192,
                heads=64,
                top_k=512,
                dtype=torch.bfloat16,
                num_pages=512,
                sinks=True,
                return_lse=False,
            ),
        ),
        Cell(
            why="DFly2 history BF16 with sinks + base-2 LSE + prealloc: 6 rows, 8 heads, top_k=2048",
            spec=dict(
                rows=6,
                heads=8,
                top_k=2048,
                dtype=torch.bfloat16,
                num_pages=256,
                sinks=True,
                return_lse=True,
                prealloc=True,
            ),
        ),
        Cell(
            why="DFly2 history BF16 max batch without sinks + base-2 LSE: 384 rows, 32 heads",
            spec=dict(
                rows=384,
                heads=32,
                top_k=2048,
                dtype=torch.bfloat16,
                num_pages=512,
                sinks=False,
                return_lse=True,
            ),
        ),
        Cell(
            why="tep8 sparse decode FP8: 1 row, 4 heads, top_k=2048, sinks, tensor scales",
            spec=dict(
                rows=1,
                heads=4,
                top_k=2048,
                dtype=torch.float8_e4m3fn,
                num_pages=256,
                sinks=True,
                return_lse=False,
                tensor_scales=True,
            ),
        ),
        Cell(
            why="tep4/tp4 sparse decode FP8: 64 rows, 8 heads, top_k=2048, sinks, tensor scales",
            spec=dict(
                rows=64,
                heads=8,
                top_k=2048,
                dtype=torch.float8_e4m3fn,
                num_pages=512,
                sinks=True,
                return_lse=False,
                tensor_scales=True,
            ),
        ),
        Cell(
            why="tep4/tp4 SWA dflash verify FP8: 384 rows, 16 heads, top_k=512, sinks, tensor scales",
            spec=dict(
                rows=384,
                heads=16,
                top_k=512,
                dtype=torch.float8_e4m3fn,
                num_pages=256,
                sinks=True,
                return_lse=False,
                tensor_scales=True,
            ),
        ),
        Cell(
            why="dep4 sparse max-envelope prefill FP8: 8192 rows, 32 heads, top_k=2048, sinks",
            spec=dict(
                rows=8192,
                heads=32,
                top_k=2048,
                dtype=torch.float8_e4m3fn,
                num_pages=512,
                sinks=True,
                return_lse=False,
                tensor_scales=True,
            ),
        ),
        Cell(
            why="dep4 SWA max-envelope prefill FP8: 8192 rows, 64 heads, top_k=512, sinks",
            spec=dict(
                rows=8192,
                heads=64,
                top_k=512,
                dtype=torch.float8_e4m3fn,
                num_pages=512,
                sinks=True,
                return_lse=False,
                tensor_scales=True,
            ),
        ),
        Cell(
            why="DFly2 history FP8 with sinks + base-2 LSE + prealloc: 6 rows, 8 heads, top_k=2048",
            spec=dict(
                rows=6,
                heads=8,
                top_k=2048,
                dtype=torch.float8_e4m3fn,
                num_pages=256,
                sinks=True,
                return_lse=True,
                tensor_scales=True,
                prealloc=True,
            ),
        ),
        Cell(
            why="DFly2 history FP8 max batch without sinks + base-2 LSE: 384 rows, 16 heads",
            spec=dict(
                rows=384,
                heads=16,
                top_k=2048,
                dtype=torch.float8_e4m3fn,
                num_pages=512,
                sinks=False,
                return_lse=True,
                tensor_scales=False,
            ),
        ),
        Cell(
            why="coalesced 4-layer pool view + seq_lens > top_k capping: 16 rows, 64 heads, SWA",
            spec=dict(
                rows=16,
                heads=64,
                top_k=512,
                dtype=torch.bfloat16,
                num_pages=512,
                sinks=True,
                return_lse=True,
                coalesced_layers=4,
                seq_lens_gt_topk=True,
            ),
        ),
    )

    note = """
    Sourcing: FlashInfer TRTLLM-GEN prebuilt SM100f FMHA cubins loaded via
    ``flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla(..., backend="trtllm-gen")``
    (``fmhaSm100fKernel_Qkv{Bfloat16,E4m3}OBfloat16HQk576HV512...TokenSparseP1...``),
    certified on SM_103 (GB300).

    Numerics: scores and softmax accumulate in FP32, then probabilities are rounded to the
    input dtype (BF16 for BF16 Q/KV, E4M3 for FP8 Q/KV) before the P @ V product and final
    BF16 output rounding. Measured across all 18 cells on SM_103: BF16 min cosine 0.999995,
    max rel RMS 0.00301, max p99.9 rel abs err 0.00559, max abs err 0.00781; FP8 E4M3 min
    cosine 0.999673, max rel RMS 0.02558, max p99.9 rel abs err 0.02821, max abs err 0.03125.
    Base-2 LSE (``return_lse_base="base2"``) stays in FP32 on both paths and matches exact
    FP32 ``logsumexp(...) / ln(2)`` with max abs err 1.91e-06 (including ``sinks`` when
    provided).

    Silent failure modes guarded by ``is_valid``:
    - Any negative (``-1``) index inside ``indices[r, :min(lengths[r], top_k)]`` is NOT masked
      to -inf by the TRTLLM-GEN ``qk_rope_head_dim=64`` kernel: it loads zero K/V, adding
      ``exp(0) = 1`` to the softmax denominator and corrupting both ``out`` and ``lse``.
      Callers must pack valid indices contiguously before ``lengths[r]``.
    - ``lengths[r] == 0`` silently returns ``lse = log2(top_k)`` instead of ``sink / ln(2)``
      or ``-inf``.
    - Non-contiguous/strided ``kv_cache`` views (e.g. an unflattened slice of a layer-interleaved
      ``KVCacheManagerV2`` pool) are indexed as flat contiguous 576-element token rows from
      ``kv_cache.data_ptr()``, silently reading unrelated layers (NaN). Coalesced pools must pass
      the contiguous storage view ``[total_pages, 1, 64, 576]`` with global row ids
      ``base_row + slot * rows_per_slot + offset``.
    - ``sinks`` shorter than ``num_heads`` is silently accepted and reads out-of-bounds.
    - ``workspace`` smaller than ``WORKSPACE_BYTES`` (32 MiB) can silently overrun split-KV
      scratch; ``counter`` left nonzero desynchronizes split-KV CTAs.

    Index boundaries: ``indices`` is int32 (max 2^31 - 1 token rows). The 2^31-element /
    576-width boundary (3,728,270 rows) was probed on SM_103 at 3,840,000 rows (2.21B elements,
    both FP8 and BF16) with no int32 offset overflow.

    Uncertified: architectures other than SM_103; head counts outside {4, 8, 16, 32, 64}
    (note 64 < H < 128 has no TRTLLM-GEN kernel and raises); ``sparse_mla_top_k`` values
    outside {512, 2048}; ``rows > 8192``; ``return_lse_base="basee"`` (this wrapper fixes
    ``"base2"`` for DFly2).
    """

    def __call__(
        self,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        indices: torch.Tensor,
        lengths: torch.Tensor,
        workspace: torch.Tensor,
        counter: torch.Tensor,
        bmm1_scale: float | torch.Tensor,
        bmm2_scale: float | torch.Tensor = 1.0,
        sinks: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        lse: torch.Tensor | None = None,
        return_lse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        result = trtllm_batch_decode_with_kv_cache_mla(
            query=query.unsqueeze(1),
            kv_cache=kv_cache,
            workspace_buffer=workspace,
            qk_nope_head_dim=QK_NOPE_HEAD_DIM,
            kv_lora_rank=KV_LORA_RANK,
            qk_rope_head_dim=QK_ROPE_HEAD_DIM,
            block_tables=indices.unsqueeze(1),
            seq_lens=lengths,
            max_seq_len=indices.shape[1],
            sparse_mla_top_k=indices.shape[1],
            out=out.unsqueeze(1) if out is not None else None,
            bmm1_scale=bmm1_scale,
            bmm2_scale=bmm2_scale,
            sinks=sinks,
            enable_pdl=get_env_enable_pdl(),
            backend="trtllm-gen",
            lse=lse,
            return_lse=return_lse,
            multi_ctas_kv_counter_buffer=counter,
            return_lse_base="base2" if return_lse else None,
        )
        if return_lse:
            attn_out, attn_lse = result
            return attn_out.squeeze(1), attn_lse
        return result.squeeze(1)

    def reference(
        self,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        indices: torch.Tensor,
        lengths: torch.Tensor,
        workspace: torch.Tensor,
        counter: torch.Tensor,
        bmm1_scale: float | torch.Tensor,
        bmm2_scale: float | torch.Tensor = 1.0,
        sinks: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        lse: torch.Tensor | None = None,
        return_lse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Exact IEEE FP32 absorbed sparse MLA reference with one BF16 output rounding.

        ``workspace``, ``counter``, ``out`` and ``lse`` are unused (fresh tensors are returned
        so callers passing pre-allocated buffers to ``__call__`` are not overwritten).
        """
        rows, heads, dim = query.shape
        top_k = indices.shape[1]
        # Gather as uint8 bytes so FP8 advanced indexing works uniformly across torch builds.
        kv_bytes = kv_cache.reshape(-1, dim).view(torch.uint8)
        scale1 = bmm1_scale.float() if isinstance(bmm1_scale, torch.Tensor) else float(bmm1_scale)
        scale2 = bmm2_scale.float() if isinstance(bmm2_scale, torch.Tensor) else float(bmm2_scale)
        ref_out = torch.empty(rows, heads, KV_LORA_RANK, dtype=torch.bfloat16, device=query.device)
        ref_lse = (
            torch.empty(rows, heads, dtype=torch.float32, device=query.device)
            if return_lse
            else None
        )
        col = torch.arange(top_k, device=query.device)
        chunk = 64 if top_k <= 512 else 32
        for r0 in range(0, rows, chunk):
            r1 = min(r0 + chunk, rows)
            part = slice(r0, r1)
            eff_len = lengths[part].long().clamp(max=top_k)
            selected = col[None, :] < eff_len[:, None]
            ids = indices[part].long().clamp(min=0)
            kv = kv_bytes[ids].view(kv_cache.dtype).float()  # [c, top_k, 576]
            kv = kv.masked_fill(~selected[:, :, None], 0.0)
            with true_fp32_matmul():
                logits = torch.einsum("rhd,rkd->rhk", query[part].float(), kv) * scale1
            logits = logits.masked_fill(~selected[:, None, :], float("-inf"))
            if sinks is not None:
                sink_col = sinks.float().view(1, heads, 1).expand(r1 - r0, -1, 1)
                logits_s = torch.cat([logits, sink_col], dim=-1)
                lse_nat = torch.logsumexp(logits_s, dim=-1)
                probs = torch.softmax(logits_s, dim=-1)[..., :-1]
            else:
                lse_nat = torch.logsumexp(logits, dim=-1)
                probs = torch.softmax(logits, dim=-1)
            with true_fp32_matmul():
                attended = torch.einsum("rhk,rkd->rhd", probs, kv[..., :KV_LORA_RANK]) * scale2
            ref_out[part] = attended.to(torch.bfloat16)
            if ref_lse is not None:
                ref_lse[part] = lse_nat * _INV_LN2
        if return_lse:
            assert ref_lse is not None
            return ref_out, ref_lse
        return ref_out

    def is_valid(
        self,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        indices: torch.Tensor,
        lengths: torch.Tensor,
        workspace: torch.Tensor,
        counter: torch.Tensor,
        bmm1_scale: float | torch.Tensor,
        bmm2_scale: float | torch.Tensor = 1.0,
        sinks: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        lse: torch.Tensor | None = None,
        return_lse: bool = False,
    ) -> None:
        assert query.dtype == kv_cache.dtype and query.dtype in (
            torch.bfloat16,
            torch.float8_e4m3fn,
        ), f"query and kv_cache must share BF16 or E4M3 dtype; got {query.dtype}, {kv_cache.dtype}"
        assert query.dim() == 3 and query.shape[2] == KV_HEAD_DIM and query.is_contiguous(), (
            f"query must be contiguous [R, H, {KV_HEAD_DIM}]; got {tuple(query.shape)}"
        )
        rows, heads, _ = query.shape
        assert heads in (4, 8, 16, 32, 64), (
            f"heads={heads} outside Hy4-Flash certified set {{4, 8, 16, 32, 64}}"
        )
        assert (
            kv_cache.dim() == 4
            and kv_cache.shape[1] == 1
            and kv_cache.shape[2] == TOKENS_PER_BLOCK
            and kv_cache.shape[3] == KV_HEAD_DIM
        ), (
            f"kv_cache must be [P, 1, {TOKENS_PER_BLOCK}, {KV_HEAD_DIM}]; got {tuple(kv_cache.shape)}"
        )
        # Strided kv_cache views are indexed as flat contiguous 576-element rows from data_ptr(),
        # silently reading across sibling layers/pages.
        assert kv_cache.is_contiguous(), (
            "kv_cache must be contiguous; strided views silently read unrelated pages"
        )
        assert (
            indices.dtype == torch.int32
            and indices.dim() == 2
            and indices.shape[0] == rows
            and indices.is_contiguous()
        ), f"indices must be contiguous int32 [{rows}, top_k]; got {tuple(indices.shape)}"
        assert (
            lengths.dtype == torch.int32 and lengths.shape == (rows,) and lengths.is_contiguous()
        ), f"lengths must be contiguous int32 [{rows}]; got {tuple(lengths.shape)}"
        assert workspace.dtype == torch.uint8 and workspace.is_contiguous()
        # Split-KV scratch uses the workspace tail; a short workspace is silently overrun.
        assert workspace.numel() >= WORKSPACE_BYTES, (
            f"workspace of {workspace.numel()} bytes < {WORKSPACE_BYTES}"
        )
        sm_count = torch.cuda.get_device_properties(query.device).multi_processor_count
        need_counter = counter_bytes(rows, heads, sm_count)
        assert counter.dtype == torch.uint8 and counter.is_contiguous()
        assert counter.numel() >= need_counter, (
            f"counter of {counter.numel()} bytes < {need_counter}"
        )
        # Semaphores left nonzero desynchronize split-KV CTAs.
        assert not bool(counter.any()), "multi-CTA counter must be zero between launches"
        if sinks is not None:
            # Kernel does not check sinks length and silently reads OOB if len(sinks) < heads.
            assert sinks.dim() == 1 and sinks.shape[0] == heads and sinks.is_contiguous(), (
                f"sinks must be contiguous 1D [{heads}]; got {tuple(sinks.shape)}"
            )
        if out is not None:
            assert (
                out.shape == (rows, heads, KV_LORA_RANK)
                and out.dtype == torch.bfloat16
                and out.is_contiguous()
            ), f"out must be contiguous BF16 [{rows}, {heads}, {KV_LORA_RANK}]"
        if lse is not None:
            assert (
                lse.shape == (rows, heads) and lse.dtype == torch.float32 and lse.is_contiguous()
            ), f"lse must be contiguous FP32 [{rows}, {heads}]"
        if rows == 0:
            return
        # Length 0 silently produces bogus LSE = log2(top_k).
        assert int(lengths.min()) >= 1, (
            "lengths must be >= 1; zero length silently produces bogus LSE"
        )
        top_k = indices.shape[1]
        eff_len = lengths.long().clamp(max=top_k)
        col = torch.arange(top_k, device=indices.device)
        selected = indices[col[None, :] < eff_len[:, None]]
        # Negative (-1) entries inside the active prefix silently load zero K/V -> exp(0)=1 in
        # the softmax denominator; indices >= total_rows silently read out-of-bounds.
        assert int(selected.min()) >= 0, (
            "active indices[:min(length, top_k)] must be >= 0; -1 corrupts softmax denominator"
        )
        total_rows = kv_cache.shape[0] * TOKENS_PER_BLOCK
        assert int(selected.max()) < total_rows, (
            f"active index {int(selected.max())} >= kv_cache row count {total_rows}"
        )


flashinfer_sparse_mla = FlashinferSparseMla()

__all__ = [
    "DEFAULT_SOFTMAX_SCALE",
    "KV_HEAD_DIM",
    "KV_LORA_RANK",
    "QK_HEAD_DIM",
    "QK_NOPE_HEAD_DIM",
    "QK_ROPE_HEAD_DIM",
    "TOKENS_PER_BLOCK",
    "WORKSPACE_BYTES",
    "FlashinferSparseMla",
    "counter_bytes",
    "flashinfer_sparse_mla",
]

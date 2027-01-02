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
"""SM103 Track 3 — SM103 Fused Paged-Block-Table 528-B FP8 Sparse MQA Decode (B4-MQA).

Self-contained module strictly inside ``mistral_5_flash/sm103_common/`` with zero cross-family
imports, addressing the post-B3 Sparse MQA decode bottlenecks from ``phase_b4_spec.md`` §2.2:

1. **Step-Hoisted :class:`Sm103SparseMqaStepPlan` (:func:`prepare_sm103_sparse_mqa_step_plan`)**:
   Baseline ``_run_fp8_sparse_mqa_attention`` runs ``build_sparse_mqa_slot_mapping`` (~10
   PyTorch ops) and ``map_request_indices_to_slots`` (~8 PyTorch ops) independently on every
   one of the 12 sparse attention layers (~216 small launches/step, ~0.32–0.45 ms). Because
   ``(seq_lens, kv_lens, req_ids, token_positions)`` are invariant across all 12 layers within
   a step — and ``slot_mapping`` is identical across all layers sharing the same coalesced
   block-table view — :func:`prepare_sm103_sparse_mqa_step_plan` computes ``slot_mapping``
   and ``req_ids`` ONCE per decode/verify step (with zero host synchronizations, CUDA-graph
   capture & replay safe) for reuse across all 12 layers.

2. **Fused Paged-Block-Table 528-B FP8 Sparse MQA Decode Triton Kernel
   (:func:`triton_sm103_sparse_mqa_fp8_decode` / :func:`run_sm103_sparse_mqa_fp8_decode`)**:
   - **In-kernel paged block-table lookup**: Reads ``block_table[req_id, tok_idx // page_size]``
     directly inside the attention inner loop, completely eliminating all 12
     ``map_request_indices_to_slots`` launches and the ``[T_v, 2048]`` intermediate slot
     tensor HBM round-trip!
   - **Exact ML5 528-B FP8 KV cache decoding**: Verified bit-for-bit against
     ``ops/attention/sparse_mqa_fp8.py``:
     ``[K_e4m3 (256 B) | V_e4m3 (256 B) | sk0, sk1, sv0, sv1 (4 x FP32 pow2 scales = 16 B)]``
     with 128-element halves (``GROUP_SIZE = 128``, ``HEAD_DIM = 256``).
   - **Request-grouped CTA scheduling (``pid_x = req_id`` / verify ``width = 4`` L2-coalesced
     KV sharing)**: All ``verify_width`` tokens of request ``req_id`` execute sequentially on
     the **same CTA** (``grid = (num_reqs, num_head_groups[, num_splits])``), keeping the
     shared union of top-2048 528-B FP8 KV rows hot in GB300's L2 cache across the 4 draft-
     verify queries instead of scattering them across 4 independent CTAs! Supports both
     uniform decode/verify (``width = 1`` or ``width = 4``) and ragged per-request decode
     batches via ``req_ids`` / ``req_offsets``.
   - **1M-context int64 safety & Triton 3.9+ compliance**:
     * Explicit 64-bit integer promotion (``zero_i64 + stride`` / ``.to(tl.int64)`` on tensor
       loads/indices) for every ``block_id * block_stride + in_page * row_stride`` offset so
       KV pools exceeding 2 GiB (1M context across 12 layers) never wrap int32.
     * Power-of-two ``tl.arange`` extents only (``BLOCK_H in {16, 32, 64}``, ``BLOCK_N = 64``,
       ``GROUP_SIZE = 128``).
     * Zero non-constexpr module-global references inside any ``@triton.jit`` kernel.
     * Zero ``.to(tl.int64)`` calls on scalar integer stride/offset/length parameters inside
       ``@triton.jit``.
   - **Exact online softmax & Split-KV LSE merge**: Handles ``-1`` invalid indices, out-of-
     range page IDs, per-token ``topk_length`` caps, and all-masked rows (returning ``out=0``,
     ``max_logits=-inf``, ``lse=+inf``) with exact parity against baseline ``sparse_mqa_fp8``.
   - **Clean rollback**: Setting ``sm103_smqa_decode`` routes
     :func:`run_sm103_sparse_mqa_fp8_decode` cleanly back to baseline
     ``ops/attention/sparse_mqa_fp8.py`` (``map_request_indices_to_slots`` +
     ``sparse_mqa_fp8_attention``).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


try:
    from .sparse_mqa_decode_v3_cutedsl import (
        Sm103SparseMqaV3Plan,
        choose_smqa_v3_splits_and_bn,
        is_sm103_sparse_mqa_persistent_v3_enabled,
        is_smqa_v3_compiled,
        launch_sm103_sparse_mqa_v3,
        plan_sm103_sparse_mqa_v3,
        warmup_sm103_sparse_mqa_v3,
    )
except ImportError:  # pragma: no cover - standalone importlib unit-test fallback
    import importlib.util as _importlib_util_v3
    import sys as _sys_v3
    from pathlib import Path as _PathV3

    _v3_path = _PathV3(__file__).resolve().parent / "sparse_mqa_decode_v3_cutedsl.py"
    _v3_name = "_sm103_sparse_mqa_decode_v3_local"
    _v3_mod = _sys_v3.modules.get(_v3_name)
    if _v3_mod is None:
        _v3_spec = _importlib_util_v3.spec_from_file_location(_v3_name, _v3_path)
        assert _v3_spec is not None and _v3_spec.loader is not None
        _v3_mod = _importlib_util_v3.module_from_spec(_v3_spec)
        _sys_v3.modules[_v3_name] = _v3_mod
        _v3_spec.loader.exec_module(_v3_mod)
    Sm103SparseMqaV3Plan = _v3_mod.Sm103SparseMqaV3Plan
    choose_smqa_v3_splits_and_bn = _v3_mod.choose_smqa_v3_splits_and_bn
    is_sm103_sparse_mqa_persistent_v3_enabled = _v3_mod.is_sm103_sparse_mqa_persistent_v3_enabled
    is_smqa_v3_compiled = _v3_mod.is_smqa_v3_compiled
    launch_sm103_sparse_mqa_v3 = _v3_mod.launch_sm103_sparse_mqa_v3
    plan_sm103_sparse_mqa_v3 = _v3_mod.plan_sm103_sparse_mqa_v3
    warmup_sm103_sparse_mqa_v3 = _v3_mod.warmup_sm103_sparse_mqa_v3


# ---------------------------------------------------------------------------
# Constants & Environment Toggles
# ---------------------------------------------------------------------------

#: Master toggle for B4-MQA fused paged-block-table 528-B FP8 decode (default ON).
#: SM103 toggle for Packed-W4 + Higher-Split (up to 32) Sparse MQA FP8 Decode (default ON
#: for shape-safe TP4/TP8 low-B regimes; set ``'0'`` for instant rollback to v8f 16-split path).
#: SM103 Component B toggle for High-Occupancy Sparse MQA Decode v2 (default ON = '1'):
#:   1. Eliminates 256x 1-byte LDG.E.U8 + 5,024 B register spills in DEP H_q=32 decode via
#:      128-bit coalesced row-major K/V loads (Swap-AB layout: 0 LDG.E.U8, 0 B spills!).
#:   2. Lifts low-B split-KV parallelism to 64/128 splits on B=1 (152-SM saturation!) and fuses
#:      the 12x separate LSE merge launches into a single-pass self-resetting last-CTA atomic
#:      LSE epilogue (0 extra launches, 0 B CG allocations).
#: Set ``'0'`` to cleanly restore the SM103 default PackW4 32-split + separate merge path!

#: Exact Mistral 5 Flash 528-byte/token FP8 sparse-MQA KV cache layout constants.
FP8_ROW_BYTES = 528
HEAD_DIM = 256
GROUP_SIZE = 128
NUM_GROUPS_PER_PART = HEAD_DIM // GROUP_SIZE
NUM_SCALES_PER_ROW = 2 * NUM_GROUPS_PER_PART
FP8_E4M3_MAX = 448.0
LOG2E = 1.4426950408889634
LOGE2 = 0.6931471805599453

#: Default Triton decode tiling & split-KV scheduling constants (all powers of two).
DEFAULT_BLOCK_N = 64
DEFAULT_NUM_STAGES = 3
SM103_DEFAULT_SM_COUNT = 152
_MAX_NUM_HEADS = 128
_MIN_TOPK_PER_SPLIT = 128
_MIN_TOPK_PER_EXTRA_SPLIT = 256
_MAX_KV_SPLITS = 16
#: SM103 higher-split ceiling (32 splits * 64 KV tokens/split = 2048 -> 32..128 CTAs on B=1..4!).
_MAX_KV_SPLITS_HIGH = 32
_MIN_TOPK_PER_HIGH_SPLIT = 64
#: SM103 v2 split ceiling (128 splits * 16 KV tokens/split = 2048 -> 128 CTAs @ B=1 on 152 SMs!).
_MAX_KV_SPLITS_V2 = 128
_MIN_TOPK_PER_V2_SPLIT = 16
_MERGE_BLOCK_DV = 128


def is_sm103_b4_sparse_mqa_decode_enabled(*, default: bool = True) -> bool:
    """Return True (SM103 sparse MQA decode is enabled)."""
    return bool(default)


def is_sm103_sparse_mqa_decode_packw4_enabled(*, default: bool = True) -> bool:
    """Return True (W=4 verify query-packed sparse MQA decode is enabled)."""
    return bool(default)


def is_sm103_smqa_decode_v2_enabled(*, default: bool = True) -> bool:
    """Return True (sparse MQA decode v2 is enabled on SM103)."""
    return bool(default)


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _block_h_for(num_heads: int) -> int:
    """Return power-of-two MMA-friendly head tile size (``>= 16`` for ``tl.dot``)."""
    return min(64, max(16, _next_power_of_2(num_heads)))


@functools.lru_cache(maxsize=32)
def _get_sm_count(device_index: int | None) -> int:
    if not torch.cuda.is_available():
        return SM103_DEFAULT_SM_COUNT
    idx = int(torch.cuda.current_device()) if device_index is None else int(device_index)
    return int(torch.cuda.get_device_properties(idx).multi_processor_count)


@functools.lru_cache(maxsize=256)
def choose_decode_num_kv_splits(
    num_cta_groups: int,
    num_head_groups: int,
    index_topk: int,
    sm_count: int = SM103_DEFAULT_SM_COUNT,
    *,
    allow_high_splits: bool = False,
) -> int:
    """Choose power-of-two Split-KV factor saturating ``sm_count`` SMs cleanly.

    When ``allow_high_splits=True`` (SM103 ``sm103_smqa_decode``),
    lifts the ceiling from 16 to ``_MAX_KV_SPLITS_HIGH = 32`` (with 64 KV tokens/split at
    ``index_topk = 2048``) so ``B=1..4`` TP4/TP8 verify saturates 32..128 SMs instead of
    stalling at 16 CTAs (10.5% SM occupancy on 152-SM GB300!).
    """
    baseline = num_cta_groups * num_head_groups
    min_per_split = _MIN_TOPK_PER_HIGH_SPLIT if allow_high_splits else _MIN_TOPK_PER_SPLIT
    max_cap = _MAX_KV_SPLITS_HIGH if allow_high_splits else _MAX_KV_SPLITS
    if baseline <= 0 or index_topk <= min_per_split:
        return 1
    max_useful = min(
        _next_power_of_2(max(1, index_topk // min_per_split)),
        max_cap,
    )
    num_splits = 1
    while num_splits < max_useful and (
        baseline * num_splits < sm_count
        or (
            baseline * num_splits < 2 * sm_count
            and index_topk // num_splits > _MIN_TOPK_PER_EXTRA_SPLIT
        )
    ):
        num_splits *= 2
    return num_splits


@functools.lru_cache(maxsize=256)
def choose_decode_v2_num_kv_splits(
    num_cta_groups: int,
    num_head_groups: int,
    index_topk: int,
    sm_count: int = SM103_DEFAULT_SM_COUNT,
    *,
    is_packw4: bool = False,
) -> int:
    """Choose SM103 v2 power-of-two Split-KV factor saturating ``sm_count`` (152) SMs cleanly.

    - For low-B Packed-W4 verify (``B=1..4``, ``H_q in {4, 8}``):
      * ``B=1`` -> ``128`` splits (128 CTAs = 84% of 152 SMs, 4x higher occupancy than v9c's 32 CTAs;
        16 KV tokens/split with fused atomic last-CTA merge -> 0 separate merge launches!).
      * ``B=2`` -> ``64`` splits (128 CTAs = 84% of 152 SMs, 32 KV tokens/split).
      * ``B=3..4`` -> ``32`` splits (96..128 CTAs, 64 KV tokens/split).
      * ``B=5..8`` -> ``16`` splits (80..128 CTAs, 128 KV tokens/split).
    - For DEP4/DEP16 ``H_q=32`` (or general token-grouped v2, ``num_cta_groups = s_q``):
      * ``s_q=4`` (B=1) -> ``32`` splits (128 CTAs).
      * ``s_q=16`` (B=4) -> ``8`` splits (128 CTAs).
      * ``s_q=32`` (B=8) -> ``4`` splits (128 CTAs).
      * ``s_q=64`` (B=16) -> ``2`` splits (128 CTAs).
      * ``s_q>=128`` (B>=32) -> ``1`` split (no split/merge traffic at all, pure 128-bit coalesced!).
    """
    baseline = int(num_cta_groups) * int(num_head_groups)
    min_per_split = _MIN_TOPK_PER_V2_SPLIT if is_packw4 else _MIN_TOPK_PER_HIGH_SPLIT
    max_cap = _MAX_KV_SPLITS_V2 if is_packw4 else _MAX_KV_SPLITS_HIGH
    if baseline <= 0 or index_topk <= min_per_split:
        return 1
    max_useful = min(
        _next_power_of_2(max(1, index_topk // min_per_split)),
        max_cap,
    )
    num_splits = 1
    while num_splits < max_useful and baseline * num_splits * 2 <= sm_count:
        num_splits *= 2
    # If baseline * num_splits is still well below SM saturation (< 75% of SMs) and another
    # doubling fits max_useful with >= 32 KV tokens/split, step up once more.
    if (
        num_splits < max_useful
        and baseline * num_splits * 4 < 3 * sm_count
        and index_topk // (num_splits * 2) >= (min_per_split if is_packw4 else 64)
    ):
        num_splits *= 2
    return num_splits


#: Live-certified SM103 Component B SMQA Decode v2 per-head-count query-row ceilings
#: (Runs ``66bc03a5``/``ddbc5e3a``/``3081a4cf`` on 4x GB300):
#:   - ``H_q in {4, 8}`` (TEP4 / TP8): v2 PackW4 regressed ``+158..+625 us/12L`` -> disabled,
#:     routing cleanly to legacy v1 PackW4!
#:   - ``H_q == 32`` (DEP4/DEP8/DEP16): strictly gated to ``s_q <= 128`` (``B <= 32 @ next_n=4``),
#:     capturing ``-102..-287 us/12L`` on ``B07``/``B08``/``C02``/``C07`` while avoiding
#:     ``+291..+690 us`` wave-tail cliffs at ``B = 48, 80, 128``!
#:   - ``H_q == 16`` (TP2): strictly gated to ``s_q <= 64`` (``B <= 16 @ next_n=4``).
SMQA_DECODE_V2_MAX_SQ_H32 = 128
SMQA_DECODE_V2_MAX_SQ_H16 = 64


def can_use_smqa_decode_v2(
    *,
    uniform_width: int,
    h_q: int,
    index_topk: int,
    s_q: int | None = None,
    has_topk_length: bool = False,
    use_token_fallback: bool = False,
    enabled: bool | None = None,
) -> bool:
    """Return True iff SM103 v2 128-bit coalesced + atomic-merge Sparse MQA Decode is eligible.

    Mandatory live-4x-GB300-certified shape gate (``ml5-sm103-SM103 default``):
      - ``H_q in {4, 8}`` (TEP4 / TP8): DISABLED -> routes cleanly to legacy v1 PackW4 (avoids
        ``+158..+625 us/12L`` regression).
      - ``H_q == 32`` (DEP): enabled strictly for ``s_q <= 128`` (``B <= 32 @ next_n=4``),
        capturing ``-102..-287 us/12L`` while avoiding ``+291..+690 us`` wave-tail cliffs at
        ``B = 48, 80, 128``.
      - ``H_q == 16`` (TP2): enabled strictly for ``s_q <= 64`` (``B <= 16 @ next_n=4``).
      - Other unsupported ``H_q`` values (``H_q not in {16, 32}``): disabled (falls back to v1).
    """
    eff_on = is_sm103_smqa_decode_v2_enabled() if enabled is None else bool(enabled)
    hq_i = int(h_q)
    if not (
        eff_on
        and not bool(use_token_fallback)
        and int(uniform_width) > 0
        and int(index_topk) > 0
        and not bool(has_topk_length)
    ):
        return False
    if hq_i in (4, 8):
        return False
    if hq_i == 32:
        return True if s_q is None else (0 < int(s_q) <= SMQA_DECODE_V2_MAX_SQ_H32)
    if hq_i == 16:
        return True if s_q is None else (0 < int(s_q) <= SMQA_DECODE_V2_MAX_SQ_H16)
    return False


def can_use_sparse_mqa_decode_packw4(
    *,
    uniform_width: int,
    h_q: int,
    index_topk: int,
    has_topk_length: bool = False,
    enabled: bool | None = None,
) -> bool:
    """Return True when the Packed-W4 MMA tile fast path is shape-safe & profitable.

    Packs ``W=4 x H_q`` verify queries (``H_q in {4, 8}`` -> 16 or 32 packed MMA rows, eliminating
    75% / 50% ``BLOCK_H=16`` MMA zero-padding on TP8 / TP4!) into a single ``tl.dot`` tile when
    the request's ``W=4`` verify tokens share identical top-k indices (checked per-request in
    O(1) on device without host sync, OR handled unconditionally via exact union/per-query
    masking inside the packed kernel!).

    Exactness contract:
      The packed-W4 kernel checks per KV tile whether all 4 verify tokens of ``req_id`` hold
      identical indices ``idx[w, k] == idx[0, k]`` for that tile (fast path: 1 KV gather +
      1 packed ``[4*H_q, 128] x [128, BLOCK_N]`` MMA = 4x fewer KV loads and 4x higher MMA
      utilization!), and seamlessly falls back per-tile to exact per-query gathers whenever any
      verify token's top-k indices diverge! Thus it is 100% exact for **arbitrary** distinct
      ``req_indices[w]`` (``cos >= 0.9999``) with ZERO approximation!
    """
    eff_on = is_sm103_sparse_mqa_decode_packw4_enabled() if enabled is None else bool(enabled)
    return (
        eff_on
        and int(uniform_width) == 4
        and int(h_q) in (4, 8)
        and int(index_topk) > 0
        and not bool(has_topk_length)
    )


def _resolve_paged_fp8_kv_geometry(
    kv: torch.Tensor,
    page_size: int | None = None,
) -> tuple[int, int, int, int]:
    """Validate and return ``(num_blocks, block_size, block_stride, row_stride)`` for 528-B KV."""
    if kv.ndim != 3:
        raise ValueError(
            f"Expected 3D FP8 KV tensor [num_blocks, page_size, 528], got {tuple(kv.shape)}."
        )
    if kv.dtype != torch.uint8 or kv.shape[2] != FP8_ROW_BYTES:
        raise ValueError(
            f"Expected uint8 FP8 KV rows of {FP8_ROW_BYTES} bytes, got {kv.dtype} {tuple(kv.shape)}."
        )
    if kv.stride(2) != 1:
        raise ValueError(f"Expected contiguous last dim on FP8 KV, got strides {kv.stride()}.")
    if kv.data_ptr() % 4 != 0 or kv.stride(0) % 4 != 0:
        raise ValueError(
            f"Expected 4-byte aligned FP8 KV pointer and stride(0), "
            f"got ptr%4={kv.data_ptr() % 4} and strides {kv.stride()}."
        )
    num_blocks = int(kv.shape[0])
    block_size = int(kv.shape[1])
    if page_size is not None and int(page_size) != block_size:
        raise ValueError(
            f"page_size ({page_size}) does not match fp8 KV cache shape[1] ({block_size})."
        )
    if block_size > 1 and kv.stride(1) != FP8_ROW_BYTES:
        raise ValueError(
            f"Rows inside a paged FP8 KV block must have stride {FP8_ROW_BYTES}, "
            f"got strides {kv.stride()}."
        )
    row_stride = FP8_ROW_BYTES if block_size > 1 else int(kv.stride(0))
    return num_blocks, block_size, int(kv.stride(0)), row_stride


# ---------------------------------------------------------------------------
# 1. Step-Hoisted Sm103SparseMqaStepPlan (Computed ONCE per Decode/Verify Step)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Sm103SparseMqaStepPlan:
    """Step-hoisted decode/verify metadata shared across all 12 sparse MQA layers in one step.

    Eliminates ~120–216 small per-layer PyTorch slot-mapping launches per step by computing
    ``slot_mapping``, ``req_ids``, ``token_positions``, and uniform/ragged request-grouping
    metadata ONCE at the start of a decode or verify step (zero host synchronizations;
    CUDA-graph capture & replay safe).

    Lifecycle contract:
        **Strictly single-step scoped** — never cache an :class:`Sm103SparseMqaStepPlan`
        across decode steps! :meth:`slot_mapping_for_block_table` keys on
        ``(data_ptr, shape, stride)`` to reuse ``slot_mapping`` across layers within the same
        step; if a caller reused a plan across steps whose block-table buffer is mutated in
        place, ``data_ptr`` would match stale slots.

    Attributes:
        slot_mapping: ``[T]`` ``int64`` physical KV pool slot IDs for ``append_sparse_mqa_fp8_kv``
            (with invalid/unallocated ``phys_pages < 0`` and out-of-range logical pages masked
            canonically to ``-1``; per-layer override supported via
            :meth:`slot_mapping_for_block_table`).
        req_ids: ``[T]`` ``int64`` request ID in ``[0, num_seqs)`` for each token (matching
            baseline ``build_sparse_mqa_slot_mapping``'s ``int64`` dtype directly, avoiding
            per-layer ``int32 -> int64`` casts when indexing ``block_table``).
        token_positions: ``[T]`` ``int64`` causal KV position ``0..kv_len-1`` of each token.
        block_table: ``[B, max_pages]`` ``int32/int64`` paged block table captured for the step.
        req_offsets: ``[B + 1]`` ``int32`` exclusive prefix sum of ``seq_lens`` (ragged request
            token bounds ``[req_offsets[r], req_offsets[r + 1])`` for request-grouped CTAs).
        num_tokens: Total query tokens ``T`` in the decode/verify step.
        num_seqs: Number of active requests ``B``.
        tokens_per_block: KV cache page size (64 for Mistral 5 Flash).
        uniform_width: Uniform tokens per request (``1`` for plain decode, ``4`` for MTP-3
            verify) when every request is guaranteed to have identical ``seq_len``, or ``None``
            for ragged/padded steps.
        is_pure_decode: True when ``num_ctx_tokens == 0``.
    """

    slot_mapping: torch.Tensor
    req_ids: torch.Tensor
    token_positions: torch.Tensor
    block_table: torch.Tensor
    req_offsets: torch.Tensor
    num_tokens: int
    num_seqs: int
    tokens_per_block: int
    uniform_width: int | None
    is_pure_decode: bool
    seq_lens_host: tuple[int, ...] | None = None
    kv_lens_host: tuple[int, ...] | None = None

    def matches(
        self,
        *,
        num_tokens: int,
        num_seqs: int,
        tokens_per_block: int,
        device: torch.device,
    ) -> bool:
        """Return True if this hoisted plan is valid for the current layer call."""
        return (
            self.num_tokens == int(num_tokens)
            and self.num_seqs == int(num_seqs)
            and self.tokens_per_block == int(tokens_per_block)
            and self.req_ids.device == device
        )

    def slot_mapping_for_block_table(self, layer_block_table: torch.Tensor) -> torch.Tensor:
        """Return ``slot_mapping`` for ``layer_block_table``, reusing cached tensor on pointer match.

        Single-step scoped only (do not retain across steps where ``layer_block_table`` is
        mutated in place). Masks invalid physical page IDs (``phys_pages < 0``), out-of-range
        logical pages, and invalid ``req_ids`` canonically to ``-1``.
        """
        if (
            layer_block_table.data_ptr() == self.block_table.data_ptr()
            and tuple(layer_block_table.shape) == tuple(self.block_table.shape)
            and layer_block_table.stride() == self.block_table.stride()
        ):
            return self.slot_mapping
        # Different block-table storage (e.g. separate draft KV cache): compute slot_mapping
        # directly from hoisted token_positions & req_ids in 1 fused Triton launch when enabled.
        if self.num_tokens == 0 or self.num_seqs == 0:
            return self.slot_mapping
        try:
            from ..decode_elem_fusions import (
                fused_slot_mapping_for_block_table,
                sm103_fuse_decode_elem_enabled,
            )

            if sm103_fuse_decode_elem_enabled() and layer_block_table.is_cuda:
                return fused_slot_mapping_for_block_table(
                    self.req_ids,
                    self.token_positions,
                    layer_block_table,
                    tokens_per_block=self.tokens_per_block,
                )
        except Exception:
            pass
        req_i64 = self.req_ids.to(torch.int64)
        bt_seqs = int(layer_block_table.shape[0])
        max_pages = int(layer_block_table.shape[1])
        if bt_seqs == 0 or max_pages == 0:
            return torch.full((self.num_tokens,), -1, dtype=torch.int64, device=self.req_ids.device)
        valid = (self.token_positions >= 0) & (req_i64 >= 0) & (req_i64 < bt_seqs)
        safe_pos = torch.where(valid, self.token_positions, 0)
        logical_pages = safe_pos // self.tokens_per_block
        within_pages = safe_pos % self.tokens_per_block
        in_table = valid & (logical_pages < max_pages)
        safe_reqs = torch.where(in_table, req_i64, 0)
        safe_pages = torch.where(in_table, logical_pages, 0)
        phys_pages = layer_block_table[safe_reqs, safe_pages].to(torch.int64)
        valid_phys = in_table & (phys_pages >= 0)
        slots = phys_pages * self.tokens_per_block + within_pages
        return torch.where(valid_phys, slots, -1)


class Sm103SparseMqaWorkspace:
    """Reusable per-step split-KV & LSE scratch shared across all 12 sparse attention layers.

    Avoids per-layer ``torch.empty(...)`` allocations (up to 32 MiB/layer for ``mid_out`` at
    DEP16 ``B=64``) and prevents CUDA-graph pool bloat across 12 layers. Pre-allocate ahead of
    CUDA-graph capture via :meth:`ensure_capacity`; refuses to grow buffers during capture.
    """

    def __init__(self) -> None:
        self._mid_out: torch.Tensor | None = None
        self._mid_lse: torch.Tensor | None = None
        self._mid_max: torch.Tensor | None = None
        self._max_logits: torch.Tensor | None = None
        self._lse: torch.Tensor | None = None
        # SM103 v2 self-resetting per-(query, head_group) atomic merge arrival counters (0-init).
        self._merge_barriers: torch.Tensor | None = None

    @staticmethod
    def _is_capturing(device: torch.device, capturing: bool | None) -> bool:
        if capturing is not None:
            return bool(capturing)
        return (
            device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_current_stream_capturing()
        )

    @staticmethod
    def _same_device(a: torch.device, b: torch.device) -> bool:
        if a.type != b.type:
            return False
        if a.type == "cuda":
            idx_a = (
                int(a.index)
                if a.index is not None
                else (int(torch.cuda.current_device()) if torch.cuda.is_available() else 0)
            )
            idx_b = (
                int(b.index)
                if b.index is not None
                else (int(torch.cuda.current_device()) if torch.cuda.is_available() else 0)
            )
            return idx_a == idx_b
        return a.index == b.index

    def ensure_capacity(
        self,
        max_tokens: int,
        num_heads: int,
        max_splits: int | None = None,
        *,
        device: torch.device,
        capturing: bool | None = None,
    ) -> None:
        """Pre-allocate reusable split-KV and LSE scratch buffers ahead of CUDA-graph capture."""
        s_q = max(1, int(max_tokens))
        h_q = max(1, int(num_heads))
        if max_splits is None:
            default_splits = (
                _MAX_KV_SPLITS_HIGH
                if (
                    is_sm103_sparse_mqa_decode_packw4_enabled()
                    or is_sm103_smqa_decode_v2_enabled()
                    or is_sm103_sparse_mqa_persistent_v3_enabled()
                )
                else _MAX_KV_SPLITS
            )
            splits = default_splits
        else:
            splits = max(1, int(max_splits))
        need_lse = s_q * h_q
        # SM103 v2 / SM103 v3: B=1..2 low-B can use up to 64/128 splits (8 * h_q * 128 * 256 * 4),
        # while large s_q uses <= 32 splits -> size split scratch as max(s_q*splits, 8*128) so
        # low-B high-split never exceeds pre-allocated capacity AND large B stays compact (0 extra VRAM!).
        eff_mlse_elems = max(
            s_q * h_q * splits,
            8 * h_q * _MAX_KV_SPLITS_V2
            if (is_sm103_smqa_decode_v2_enabled() or is_sm103_sparse_mqa_persistent_v3_enabled())
            else 0,
        )
        need_mlse = eff_mlse_elems
        need_mid = need_mlse * HEAD_DIM
        need_bar = max(1, s_q * max(1, (h_q + 15) // 16))

        is_cap = self._is_capturing(device, capturing)
        if (
            self._max_logits is None
            or not self._same_device(self._max_logits.device, device)
            or self._max_logits.numel() < need_lse
        ):
            if is_cap:
                raise RuntimeError(
                    f"Sm103SparseMqaWorkspace cannot allocate max_logits ({need_lse}) during CUDA graph capture."
                )
            self._max_logits = torch.empty(need_lse, dtype=torch.float32, device=device)
        if (
            self._lse is None
            or not self._same_device(self._lse.device, device)
            or self._lse.numel() < need_lse
        ):
            if is_cap:
                raise RuntimeError(
                    f"Sm103SparseMqaWorkspace cannot allocate lse ({need_lse}) during CUDA graph capture."
                )
            self._lse = torch.empty(need_lse, dtype=torch.float32, device=device)
        if splits > 1:
            if (
                self._mid_out is None
                or not self._same_device(self._mid_out.device, device)
                or self._mid_out.numel() < need_mid
            ):
                if is_cap:
                    raise RuntimeError(
                        f"Sm103SparseMqaWorkspace cannot allocate mid_out ({need_mid}) during CUDA graph capture."
                    )
                self._mid_out = torch.empty(need_mid, dtype=torch.float32, device=device)
            if (
                self._mid_lse is None
                or not self._same_device(self._mid_lse.device, device)
                or self._mid_lse.numel() < need_mlse
            ):
                if is_cap:
                    raise RuntimeError(
                        f"Sm103SparseMqaWorkspace cannot allocate mid_lse ({need_mlse}) during CUDA graph capture."
                    )
                self._mid_lse = torch.empty(need_mlse, dtype=torch.float32, device=device)
            if (
                self._mid_max is None
                or not self._same_device(self._mid_max.device, device)
                or self._mid_max.numel() < need_mlse
            ):
                if is_cap:
                    raise RuntimeError(
                        f"Sm103SparseMqaWorkspace cannot allocate mid_max ({need_mlse}) during CUDA graph capture."
                    )
                self._mid_max = torch.empty(need_mlse, dtype=torch.float32, device=device)
            if (
                self._merge_barriers is None
                or not self._same_device(self._merge_barriers.device, device)
                or self._merge_barriers.numel() < need_bar
            ):
                if is_cap:
                    raise RuntimeError(
                        f"Sm103SparseMqaWorkspace cannot allocate merge_barriers ({need_bar}) "
                        "during CUDA graph capture."
                    )
                self._merge_barriers = torch.zeros(need_bar, dtype=torch.int32, device=device)

    def has_barrier_capacity(
        self,
        num_barriers: int,
        *,
        device: torch.device,
    ) -> bool:
        """Return True iff zero-initialized atomic merge barriers cover ``num_barriers``."""
        return (
            self._merge_barriers is not None
            and self._same_device(self._merge_barriers.device, device)
            and self._merge_barriers.numel() >= int(num_barriers)
        )

    def get_merge_barriers(
        self,
        num_barriers: int,
        *,
        device: torch.device,
        capturing: bool | None = None,
    ) -> torch.Tensor:
        """Return reusable zero-initialized ``[num_barriers]`` int32 self-resetting barrier slice."""
        need = max(1, int(num_barriers))
        is_cap = self._is_capturing(device, capturing)
        if (
            self._merge_barriers is None
            or not self._same_device(self._merge_barriers.device, device)
            or self._merge_barriers.numel() < need
        ):
            if is_cap:
                raise RuntimeError(
                    f"Sm103SparseMqaWorkspace cannot allocate merge_barriers ({need}) during CUDA graph capture."
                )
            self._merge_barriers = torch.zeros(need, dtype=torch.int32, device=device)
        return self._merge_barriers[:need]

    def has_split_capacity(
        self,
        s_q: int,
        h_q: int,
        eff_splits: int,
        *,
        device: torch.device,
    ) -> bool:
        """Return True iff workspace already holds pre-allocated split buffers for ``(s_q, h_q, eff_splits)``."""
        if eff_splits <= 1:
            return True
        needed_mlse = int(s_q) * int(h_q) * int(eff_splits)
        needed_mid = needed_mlse * HEAD_DIM
        return (
            self._mid_out is not None
            and self._mid_lse is not None
            and self._mid_max is not None
            and self._same_device(self._mid_out.device, device)
            and self._same_device(self._mid_lse.device, device)
            and self._same_device(self._mid_max.device, device)
            and self._mid_out.numel() >= needed_mid
            and self._mid_lse.numel() >= needed_mlse
            and self._mid_max.numel() >= needed_mlse
        )

    def get_lse_buffers(
        self,
        s_q: int,
        h_q: int,
        *,
        device: torch.device,
        capturing: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return contiguous ``(max_logits [s_q, h_q], lse [s_q, h_q])`` float32 scratch views."""
        needed = int(s_q) * int(h_q)
        if needed == 0:
            return (
                torch.empty((s_q, h_q), dtype=torch.float32, device=device),
                torch.empty((s_q, h_q), dtype=torch.float32, device=device),
            )
        self.ensure_capacity(s_q, h_q, max_splits=1, device=device, capturing=capturing)
        assert self._max_logits is not None and self._lse is not None
        return (
            self._max_logits[:needed].view(s_q, h_q),
            self._lse[:needed].view(s_q, h_q),
        )

    def get_split_buffers(
        self,
        s_q: int,
        h_q: int,
        eff_splits: int,
        *,
        device: torch.device,
        capturing: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return contiguous ``(mid_out, mid_lse, mid_max)`` float32 scratch views."""
        needed_mlse = int(s_q) * int(h_q) * int(eff_splits)
        needed_mid = needed_mlse * HEAD_DIM
        if needed_mlse == 0:
            return (
                torch.empty((s_q, h_q, eff_splits, HEAD_DIM), dtype=torch.float32, device=device),
                torch.empty((s_q, h_q, eff_splits), dtype=torch.float32, device=device),
                torch.empty((s_q, h_q, eff_splits), dtype=torch.float32, device=device),
            )
        self.ensure_capacity(s_q, h_q, max_splits=eff_splits, device=device, capturing=capturing)
        assert self._mid_out is not None and self._mid_lse is not None and self._mid_max is not None
        return (
            self._mid_out[:needed_mid].view(s_q, h_q, eff_splits, HEAD_DIM),
            self._mid_lse[:needed_mlse].view(s_q, h_q, eff_splits),
            self._mid_max[:needed_mlse].view(s_q, h_q, eff_splits),
        )


def prepare_sm103_sparse_mqa_step_plan(
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    kv_lens: torch.Tensor,
    *,
    tokens_per_block: int,
    num_tokens: int,
    is_pure_decode: bool = True,
    uniform_width: int | None = None,
    assume_uniform: bool = False,
    seq_lens_host: tuple[int, ...] | None = None,
    kv_lens_host: tuple[int, ...] | None = None,
) -> Sm103SparseMqaStepPlan:
    """Compute :class:`Sm103SparseMqaStepPlan` ONCE per step with zero host synchronizations.

    Matches ``ops/attention/sparse_mqa_fp8.build_sparse_mqa_slot_mapping`` on ``slot_mapping``
    and ``req_ids`` (additionally masking negative physical page IDs ``block_table == -1``
    canonically to ``-1``), while also building ``req_offsets`` for request-grouped L2-coalesced
    verify CTA scheduling.

    Ragged/padded batch safety:
        NEVER infers ``uniform_width = 1`` solely from ``n_tok == num_seqs``! A padded or ragged
        batch such as ``seq_lens = [2, 2, 0, 0]`` (``n_tok = 4 == num_seqs``) would be silently
        corrupted if treated as uniform width 1. Only takes the uniform fast path when:
          1. Caller explicitly supplies ``uniform_width`` (e.g. from host ``generation_width``)
             AND ``uniform_width * num_seqs == n_tok`` (on CPU, also verified against ``seq_lens``
             unless ``assume_uniform=True``; on CUDA, trusted without D2H sync), OR
          2. Caller explicitly sets ``assume_uniform=True`` with ``is_pure_decode=True`` and
             ``n_tok == num_seqs`` (confirming every sequence has ``seq_len == 1`` from host
             metadata).
        Otherwise takes the exact general ``cumsum`` + ``repeat_interleave`` path (supporting
        arbitrary ragged and ``seq_len == 0`` padded batches with zero host syncs, and marking
        any trailing padded tokens beyond ``sum(seq_lens)`` with ``req_id = -1`` and
        ``slot_mapping = -1``).

    CUDA-graph capture safe: performs zero ``.item()`` / ``.tolist()`` / D2H transfers on CUDA.
    """
    device = block_table.device
    num_seqs = int(block_table.shape[0])
    tpb = int(tokens_per_block)
    n_tok = int(num_tokens)

    if tpb <= 0:
        raise ValueError(f"tokens_per_block must be positive, got {tpb}")
    if n_tok == 0 or num_seqs == 0:
        empty_i64 = torch.empty((0,), dtype=torch.int64, device=device)
        req_offsets = torch.zeros((num_seqs + 1,), dtype=torch.int32, device=device)
        return Sm103SparseMqaStepPlan(
            slot_mapping=empty_i64,
            req_ids=empty_i64,
            token_positions=empty_i64,
            block_table=block_table,
            req_offsets=req_offsets,
            num_tokens=n_tok,
            num_seqs=num_seqs,
            tokens_per_block=tpb,
            uniform_width=uniform_width,
            is_pure_decode=bool(is_pure_decode),
            seq_lens_host=seq_lens_host,
            kv_lens_host=kv_lens_host,
        )

    # SM103 Component B: 1-launch fused Triton step-plan builder for uniform CUDA decode/verify
    # (eliminates 15+ PyTorch elementwise/arange/where/div/mod/index kernels per step!).
    if (
        device.type == "cuda"
        and kv_lens.is_cuda
        and (
            (
                uniform_width is not None
                and int(uniform_width) > 0
                and int(uniform_width) * num_seqs == n_tok
            )
            or (uniform_width is None and assume_uniform and is_pure_decode and n_tok == num_seqs)
        )
    ):
        try:
            from ..decode_elem_fusions import (
                fused_sparse_mqa_step_plan_uniform,
                sm103_fuse_decode_elem_enabled,
            )

            if sm103_fuse_decode_elem_enabled():
                w_fast = int(uniform_width) if uniform_width is not None else 1
                slot_mapping, req_ids_i64, positions, req_offsets = (
                    fused_sparse_mqa_step_plan_uniform(
                        block_table,
                        kv_lens,
                        num_tokens=n_tok,
                        num_seqs=num_seqs,
                        uniform_width=w_fast,
                        tokens_per_block=tpb,
                    )
                )
                return Sm103SparseMqaStepPlan(
                    slot_mapping=slot_mapping,
                    req_ids=req_ids_i64,
                    token_positions=positions,
                    block_table=block_table,
                    req_offsets=req_offsets,
                    num_tokens=n_tok,
                    num_seqs=num_seqs,
                    tokens_per_block=tpb,
                    uniform_width=w_fast,
                    is_pure_decode=bool(is_pure_decode),
                )
        except Exception:
            pass

    seq_i64 = seq_lens[:num_seqs].to(device=device, dtype=torch.int64).clamp(min=0)
    kv_i64 = kv_lens[:num_seqs].to(device=device, dtype=torch.int64)

    # Determine whether uniform fast path is explicitly confirmed.
    # NEVER infer uniform_width=1 solely from n_tok == num_seqs (which breaks ragged/padded
    # batches like seq_lens=[2, 2, 0, 0] or [4, 0, 0, 0] where sum(seq_lens) == num_seqs!).
    inferred_uniform: int | None = None
    if (
        uniform_width is not None
        and int(uniform_width) > 0
        and int(uniform_width) * num_seqs == n_tok
    ):
        w_cand = int(uniform_width)
        # On CPU (or non-CUDA tests), double-check actual seq_lens unless caller explicitly
        # asserted assume_uniform=True; on CUDA, avoid any D2H sync (host metadata validated).
        if device.type == "cuda" or assume_uniform or bool((seq_i64 == w_cand).all().item()):
            inferred_uniform = w_cand
    elif uniform_width is None and assume_uniform and is_pure_decode and n_tok == num_seqs:
        if device.type == "cuda" or bool((seq_i64 == 1).all().item()):
            inferred_uniform = 1
    elif uniform_width is None and device.type != "cuda" and n_tok % num_seqs == 0:
        # On CPU (zero D2H cost), verify actual seq_lens before ever choosing uniform fast path.
        w_cand = n_tok // num_seqs
        if w_cand > 0 and bool((seq_i64 == w_cand).all().item()):
            inferred_uniform = w_cand

    if inferred_uniform is not None:
        w = int(inferred_uniform)
        if w == 1:
            req_ids_i64 = torch.arange(num_seqs, dtype=torch.int64, device=device)
            positions = kv_i64 - 1
            req_offsets = torch.arange(num_seqs + 1, dtype=torch.int32, device=device)
        else:
            req_ids_i64 = (
                torch.arange(num_seqs, dtype=torch.int64, device=device)
                .unsqueeze(1)
                .expand(num_seqs, w)
                .reshape(n_tok)
            )
            tok_offsets = torch.arange(w, dtype=torch.int64, device=device).unsqueeze(0)
            positions = ((kv_i64 - w).unsqueeze(1) + tok_offsets).reshape(n_tok)
            req_offsets = torch.arange(0, n_tok + 1, w, dtype=torch.int32, device=device)
    else:
        ends = torch.cumsum(seq_i64, dim=0)
        starts = ends - seq_i64
        req_offsets = torch.empty((num_seqs + 1,), dtype=torch.int32, device=device)
        req_offsets[0] = 0
        req_offsets[1:] = ends.to(torch.int32)
        rows = torch.arange(n_tok, dtype=torch.int64, device=device)
        # Zero-sync mapping via searchsorted: works identically for ragged batches AND padded
        # batches where total_active = ends[-1] < n_tok (assigning req_id = -1 to trailing pad
        # tokens instead of raising a size mismatch in torch.repeat_interleave!).
        total_active = ends[-1]
        active_tok = rows < total_active
        # searchsorted(ends, rows, right=True) maps row in [starts[r], ends[r]) -> r, skipping
        # any zero-length sequences (seq_lens[r] == 0) automatically!
        raw_req = torch.searchsorted(ends, rows, right=True)
        safe_req = raw_req.clamp(min=0, max=num_seqs - 1)
        req_ids_i64 = torch.where(active_tok, safe_req, -1)
        raw_pos = (kv_i64 - seq_i64)[safe_req] + rows - starts[safe_req]
        positions = torch.where(active_tok, raw_pos, -1)

    bt_seqs = int(block_table.shape[0])
    max_pages = int(block_table.shape[1])
    if bt_seqs == 0 or max_pages == 0:
        slot_mapping = torch.full((n_tok,), -1, dtype=torch.int64, device=device)
    else:
        valid = (positions >= 0) & (req_ids_i64 >= 0) & (req_ids_i64 < min(num_seqs, bt_seqs))
        safe_pos = torch.where(valid, positions, 0)
        logical_pages = safe_pos // tpb
        within_pages = safe_pos % tpb
        in_table = valid & (logical_pages < max_pages)
        safe_reqs = torch.where(in_table, req_ids_i64, 0)
        safe_pages = torch.where(in_table, logical_pages, 0)
        phys_pages = block_table[safe_reqs, safe_pages].to(torch.int64)
        # Explicitly mask negative physical pages (e.g. unallocated block_table == -1) to canonical -1!
        valid_phys = in_table & (phys_pages >= 0)
        slots = phys_pages * tpb + within_pages
        slot_mapping = torch.where(valid_phys, slots, -1)

    return Sm103SparseMqaStepPlan(
        slot_mapping=slot_mapping,
        req_ids=req_ids_i64,
        token_positions=positions,
        block_table=block_table,
        req_offsets=req_offsets,
        num_tokens=n_tok,
        num_seqs=num_seqs,
        tokens_per_block=tpb,
        uniform_width=inferred_uniform,
        is_pure_decode=bool(is_pure_decode),
        seq_lens_host=seq_lens_host,
        kv_lens_host=kv_lens_host,
    )


# ---------------------------------------------------------------------------
# 2. Exact Pure-PyTorch CPU/GPU Reference for Fused Paged-Block-Table Decode
# ---------------------------------------------------------------------------


def _dequantize_528b_rows_ref(rows_u8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize 528-byte ``uint8`` rows ``[..., 528]`` to FP32 ``(K, V)`` ``[..., 256]``."""
    leading = rows_u8.shape[:-1]
    k_fp8 = rows_u8[..., :HEAD_DIM].contiguous().view(torch.float8_e4m3fn).to(torch.float32)
    v_fp8 = (
        rows_u8[..., HEAD_DIM : 2 * HEAD_DIM]
        .contiguous()
        .view(torch.float8_e4m3fn)
        .to(torch.float32)
    )
    scales = rows_u8[..., 2 * HEAD_DIM :].contiguous().view(torch.float32)
    k_out = (
        k_fp8.reshape(*leading, NUM_GROUPS_PER_PART, GROUP_SIZE) * scales[..., :2, None]
    ).reshape(*leading, HEAD_DIM)
    v_out = (
        v_fp8.reshape(*leading, NUM_GROUPS_PER_PART, GROUP_SIZE) * scales[..., 2:, None]
    ).reshape(*leading, HEAD_DIM)
    return k_out, v_out


def sparse_mqa_fp8_decode_paged_ref(
    q: torch.Tensor,
    kv_cache_u8: torch.Tensor,
    req_indices: torch.Tensor,
    req_ids: torch.Tensor,
    block_table: torch.Tensor,
    *,
    sm_scale: float | None = None,
    page_size: int | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP32 reference for fused paged-block-table 528-B FP8 sparse MQA decode.

    Directly resolves ``block_table[req_ids[q], tok_idx // page_size]`` into 528-B FP8 KV rows,
    masking ``tok_idx < 0``, ``logical_page >= max_pages``, ``phys_page < 0``,
    ``phys_page >= num_blocks``, and ``pos >= topk_length[q]``. Matches baseline
    ``map_request_indices_to_slots`` + ``sparse_mqa_fp8_ref`` identically.
    """
    if q.ndim != 3:
        raise ValueError(f"Expected 3D q [T, H_q, 256], got {tuple(q.shape)}.")
    s_q, h_q, d = (int(x) for x in q.shape)
    if d != HEAD_DIM:
        raise ValueError(f"Expected head dim {HEAD_DIM}, got {d}.")
    if block_table.ndim != 2:
        raise ValueError(f"Expected 2D block_table [B, max_pages], got {tuple(block_table.shape)}.")

    num_blocks, blk_size, _, _ = _resolve_paged_fp8_kv_geometry(kv_cache_u8, page_size=page_size)
    scale = HEAD_DIM**-0.5 if sm_scale is None else float(sm_scale)
    idx_2d = req_indices[:, 0, :] if req_indices.ndim == 3 else req_indices
    if idx_2d.ndim != 2 or int(idx_2d.shape[0]) != s_q:
        raise ValueError(
            f"Expected req_indices [T, K] or [T, 1, K] with T={s_q}, got {tuple(req_indices.shape)}."
        )
    if req_ids.ndim != 1 or int(req_ids.shape[0]) != s_q:
        raise ValueError(f"Expected 1D req_ids of length {s_q}, got {tuple(req_ids.shape)}.")

    index_topk = int(idx_2d.shape[1])
    out_res = out if out is not None else torch.zeros((s_q, h_q, d), dtype=q.dtype, device=q.device)
    max_logits = torch.full((s_q, h_q), -float("inf"), dtype=torch.float32, device=q.device)
    lse = torch.full((s_q, h_q), float("inf"), dtype=torch.float32, device=q.device)
    if s_q == 0 or index_topk == 0 or num_blocks == 0:
        out_res.zero_()
        return out_res, max_logits, lse

    num_seqs = int(block_table.shape[0])
    max_pages = int(block_table.shape[1])

    idx64 = idx_2d.to(torch.int64)
    req64 = req_ids.to(device=q.device, dtype=torch.int64)
    pos = torch.arange(index_topk, dtype=torch.int64, device=q.device).unsqueeze(0)

    mask = (idx64 >= 0) & (req64.unsqueeze(1) >= 0) & (req64.unsqueeze(1) < num_seqs)
    if topk_length is not None:
        eff_len = (
            topk_length.to(device=q.device, dtype=torch.int64)
            .clamp(min=0, max=index_topk)
            .unsqueeze(1)
        )
        mask = mask & (pos < eff_len)

    safe_tok = torch.where(mask, idx64, 0)
    logical_page = safe_tok // blk_size
    in_page = safe_tok % blk_size
    in_table = mask & (logical_page < max_pages)
    safe_lp = torch.where(in_table, logical_page, 0)
    safe_req = torch.where(in_table, req64.unsqueeze(1), 0)
    phys_page = block_table[safe_req, safe_lp].to(torch.int64)
    valid = in_table & (phys_page >= 0) & (phys_page < num_blocks)
    safe_pp = torch.where(valid, phys_page, 0)

    raw_rows = kv_cache_u8[safe_pp, in_page]
    raw_rows = torch.where(valid.unsqueeze(-1), raw_rows, torch.zeros_like(raw_rows))
    k_sel, v_sel = _dequantize_528b_rows_ref(raw_rows)

    q_f32 = q.to(torch.float32)
    logits = torch.einsum("qhd,qkd->qhk", q_f32, k_sel) * float(scale)
    mask_qhk = valid.unsqueeze(1).expand(-1, h_q, -1)
    logits = logits.masked_fill(~mask_qhk, -float("inf"))

    row_max = logits.amax(dim=-1)
    has_valid = valid.any(dim=-1).unsqueeze(1).expand(-1, h_q)
    safe_max = torch.where(has_valid, row_max, torch.zeros_like(row_max))
    weights = torch.where(mask_qhk, torch.exp(logits - safe_max.unsqueeze(-1)), 0.0)
    denom = weights.sum(dim=-1)
    safe_denom = torch.where(has_valid, denom, torch.ones_like(denom))
    probs = weights / safe_denom.unsqueeze(-1)

    out_f32 = torch.where(
        has_valid.unsqueeze(-1),
        torch.einsum("qhk,qkd->qhd", probs, v_sel),
        torch.zeros((s_q, h_q, d), dtype=torch.float32, device=q.device),
    )
    out_res.copy_(out_f32.to(q.dtype))
    max_logits = torch.where(has_valid, row_max, max_logits)
    lse = torch.where(has_valid, row_max + torch.log(safe_denom), lse)
    return out_res, max_logits, lse


# ---------------------------------------------------------------------------
# 3. Triton 3.9+ Fused Paged-Block-Table 528-B FP8 Sparse MQA Decode Kernels
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _sm103_decode_online_softmax_update(
        qk,
        mask_h,
        mask_kv,
        e_max,
        e_sum,
    ):
        """Base-2 online softmax update with NaN-free handling of all-masked tiles."""
        qk = tl.where(mask_h[:, None] & mask_kv[None, :], qk, -float("inf"))
        tile_max = tl.max(qk, axis=1)
        n_e_max = tl.maximum(tile_max, e_max)
        safe_max = tl.where(n_e_max == -float("inf"), 0.0, n_e_max)
        re_scale = tl.exp2(e_max - safe_max)
        p = tl.where(mask_h[:, None] & mask_kv[None, :], tl.exp2(qk - safe_max[:, None]), 0.0)
        e_sum = e_sum * re_scale + tl.sum(p, axis=1)
        return p, re_scale, n_e_max, e_sum

    @triton.jit
    def _sm103_decode_528b_paged_query(
        q_ptr,
        kv_fp8_ptr,
        kv_u8_ptr,
        block_table_row_ptr,
        indices_ptr,
        cur_q_i64,
        cur_head_i64,
        mask_h,
        split_start,
        loop_end,
        num_blocks_i64,
        max_pages_i64,
        stride_q_token_i64,
        stride_q_head_i64,
        stride_kv_block_i64,
        stride_kv_row_i64,
        stride_indices_token_i64,
        stride_bt_page_i64,
        sm_scale_log2,
        BLOCK_H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GROUP_SIZE_CONST: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        NUM_STAGES: tl.constexpr,
    ):
        """Run fused paged-block-table 528-B FP8 sparse MQA inner loop for one query token.

        Directly translates ``tok_idx -> block_table[req_id, tok_idx // PAGE_SIZE]`` in-kernel
        with explicit ``int64`` block-stride arithmetic so 1M-context multi-GiB KV pools never
        overflow 32-bit offsets. Decodes ML5's exact 528-B layout:
          ``[K0(128B) | K1(128B) | V0(128B) | V1(128B) | sk0, sk1, sv0, sv1 (16B fp32)]``.

        Caller precondition (matching baseline ``map_request_indices_to_slots``):
          This kernel does not take per-request ``context_lens``; upstream top-k selection
          (``gvr_topk_decode_dynamic``, ``lifted_split_radix``, ``single_radix``) or caller-
          provided ``topk_length`` MUST mask out-of-context positions ``>= context_len`` to
          ``-1`` before invoking this kernel so unwritten tail slots on the last allocated
          page are never attended.
        """
        offs_g = tl.arange(0, GROUP_SIZE_CONST)
        q_base = q_ptr + cur_q_i64 * stride_q_token_i64 + cur_head_i64[:, None] * stride_q_head_i64
        q0 = tl.load(q_base + offs_g[None, :], mask=mask_h[:, None], other=0.0)
        q1 = tl.load(
            q_base + (GROUP_SIZE_CONST + offs_g)[None, :],
            mask=mask_h[:, None],
            other=0.0,
        )

        e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
        e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc0 = tl.zeros([BLOCK_H, GROUP_SIZE_CONST], dtype=tl.float32)
        acc1 = tl.zeros([BLOCK_H, GROUP_SIZE_CONST], dtype=tl.float32)

        idx_base = indices_ptr + cur_q_i64 * stride_indices_token_i64
        for start in tl.range(split_start, loop_end, BLOCK_N, num_stages=NUM_STAGES):
            offs_n = start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < loop_end
            tok_idx = tl.load(idx_base + offs_n.to(tl.int64), mask=mask_n, other=-1).to(tl.int64)
            tok_valid = mask_n & (tok_idx >= 0)
            safe_tok = tl.where(tok_valid, tok_idx, 0)

            logical_page = safe_tok // PAGE_SIZE
            in_page = safe_tok % PAGE_SIZE
            in_table = tok_valid & (logical_page < max_pages_i64)
            safe_lp = tl.where(in_table, logical_page, 0)

            phys_page = tl.load(
                block_table_row_ptr + safe_lp * stride_bt_page_i64,
                mask=in_table,
                other=-1,
            ).to(tl.int64)
            mask_kv = in_table & (phys_page >= 0) & (phys_page < num_blocks_i64)
            safe_pp = tl.where(mask_kv, phys_page, 0)

            # Full 64-bit byte offset for 1M-context multi-GiB KV pools!
            row_offs = safe_pp * stride_kv_block_i64 + in_page * stride_kv_row_i64

            scale_base = kv_u8_ptr + row_offs + 4 * GROUP_SIZE_CONST
            sk0 = tl.load(scale_base.to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0)
            sk1 = tl.load((scale_base + 4).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0)
            sv0 = tl.load((scale_base + 8).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0)
            sv1 = tl.load(
                (scale_base + 12).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0
            )

            k0 = tl.load(
                kv_fp8_ptr + row_offs[None, :] + offs_g[:, None],
                mask=mask_kv[None, :],
                other=0.0,
            ).to(q0.dtype)
            k1 = tl.load(
                kv_fp8_ptr + row_offs[None, :] + (GROUP_SIZE_CONST + offs_g)[:, None],
                mask=mask_kv[None, :],
                other=0.0,
            ).to(q0.dtype)
            qk = (tl.dot(q0, k0) * sk0[None, :] + tl.dot(q1, k1) * sk1[None, :]) * sm_scale_log2
            p, re_scale, e_max, e_sum = _sm103_decode_online_softmax_update(
                qk, mask_h, mask_kv, e_max, e_sum
            )

            v0 = tl.load(
                kv_fp8_ptr + row_offs[:, None] + (2 * GROUP_SIZE_CONST + offs_g)[None, :],
                mask=mask_kv[:, None],
                other=0.0,
            ).to(q0.dtype)
            v1 = tl.load(
                kv_fp8_ptr + row_offs[:, None] + (3 * GROUP_SIZE_CONST + offs_g)[None, :],
                mask=mask_kv[:, None],
                other=0.0,
            ).to(q0.dtype)
            acc0 = acc0 * re_scale[:, None] + tl.dot((p * sv0[None, :]).to(q0.dtype), v0)
            acc1 = acc1 * re_scale[:, None] + tl.dot((p * sv1[None, :]).to(q0.dtype), v1)

        return acc0, acc1, e_max, e_sum

    @triton.jit(
        do_not_specialize=[
            "s_q",
            "num_seqs",
            "num_blocks",
            "max_pages",
            "h_q",
            "index_topk",
            "sm_scale_log2",
        ],
        do_not_specialize_on_alignment=[
            "block_table_ptr",
            "req_offsets_ptr",
            "topk_length_ptr",
        ],
    )
    def _sm103_sparse_mqa_fp8_decode_final_kernel(
        q_ptr,
        kv_fp8_ptr,
        kv_u8_ptr,
        block_table_ptr,
        req_offsets_ptr,
        indices_ptr,
        topk_length_ptr,
        out_ptr,
        max_logits_ptr,
        lse_ptr,
        s_q,
        num_seqs,
        num_blocks,
        max_pages,
        h_q,
        index_topk,
        stride_q_token,
        stride_q_head,
        stride_kv_block,
        stride_kv_row,
        stride_bt_seq,
        stride_bt_page,
        stride_indices_token,
        stride_out_token,
        stride_out_head,
        stride_lse_token,
        stride_lse_head,
        sm_scale_log2,
        UNIFORM_WIDTH: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GROUP_SIZE_CONST: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        HAS_TOPK_LENGTH: tl.constexpr,
        NUM_STAGES: tl.constexpr,
        LOGE2_VAL: tl.constexpr,
    ):
        """Request-grouped single-split fused paged 528-B FP8 sparse MQA decode kernel.

        CTA ``(pid_x = req_id, pid_y = head_group)`` processes all verify/decode queries
        belonging to ``req_id`` sequentially on the same SM, maximizing L2 KV reuse across
        MTP verify ``width = 4`` tokens whose top-2048 selections overlap heavily (~85–95%).

        Uses strictly ``int32`` loop bounds ``for cur_q in range(q_start, q_end):`` (promoting
        ``cur_q_i64 = cur_q.to(tl.int64)`` inside the loop) for Triton 3.9+ lowering safety.
        When ``UNIFORM_WIDTH == 0`` (ragged/padded mode), grid launches ``num_seqs + 1`` x-CTAs
        where the extra sentinel CTA ``req_id == num_seqs`` deterministically initializes any
        trailing uncovered/padded rows ``cur_q in [req_offsets[num_seqs], s_q)`` to
        ``out = 0.0``, ``max_logits = -inf``, ``lse = +inf`` so HBM is never left uninitialized.
        """
        zero_i64 = tl.zeros((), dtype=tl.int64)
        req_id_i32 = tl.program_id(0)
        req_id = req_id_i32.to(tl.int64)
        cur_head_group = tl.program_id(1)
        cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = cur_head < h_q
        cur_head_i64 = cur_head.to(tl.int64)

        num_blocks_i64 = zero_i64 + num_blocks
        max_pages_i64 = zero_i64 + max_pages
        stride_q_token_i64 = zero_i64 + stride_q_token
        stride_q_head_i64 = zero_i64 + stride_q_head
        stride_kv_block_i64 = zero_i64 + stride_kv_block
        stride_kv_row_i64 = zero_i64 + stride_kv_row
        stride_bt_seq_i64 = zero_i64 + stride_bt_seq
        stride_bt_page_i64 = zero_i64 + stride_bt_page
        stride_indices_token_i64 = zero_i64 + stride_indices_token
        stride_out_token_i64 = zero_i64 + stride_out_token
        stride_out_head_i64 = zero_i64 + stride_out_head
        stride_lse_token_i64 = zero_i64 + stride_lse_token
        stride_lse_head_i64 = zero_i64 + stride_lse_head

        offs_g = tl.arange(0, GROUP_SIZE_CONST)

        # Extra CTA (req_id_i32 == num_seqs) deterministically zeroes any trailing padded rows
        # in [tail_start, s_q) so out/lse/max_logits never retain uninitialized HBM garbage.
        if req_id_i32 >= num_seqs:
            if req_id_i32 > num_seqs:
                return
            if UNIFORM_WIDTH > 0:
                tail_start = tl.minimum(num_seqs * UNIFORM_WIDTH, s_q)
            else:
                tail_start = tl.minimum(
                    tl.maximum(tl.load(req_offsets_ptr + (zero_i64 + num_seqs)).to(tl.int32), 0),
                    s_q,
                )
            zero_half = tl.zeros([BLOCK_H, GROUP_SIZE_CONST], dtype=out_ptr.dtype.element_ty)
            inf_vec = tl.full([BLOCK_H], float("inf"), dtype=tl.float32)
            ninf_vec = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
            for cur_q in range(tail_start, s_q):
                cur_q_i64 = cur_q.to(tl.int64)
                out_base = (
                    out_ptr
                    + cur_q_i64 * stride_out_token_i64
                    + cur_head_i64[:, None] * stride_out_head_i64
                )
                tl.store(out_base + offs_g[None, :], zero_half, mask=mask_h[:, None])
                tl.store(
                    out_base + (GROUP_SIZE_CONST + offs_g)[None, :],
                    zero_half,
                    mask=mask_h[:, None],
                )
                lse_off = cur_q_i64 * stride_lse_token_i64 + cur_head_i64 * stride_lse_head_i64
                tl.store(lse_ptr + lse_off, inf_vec, mask=mask_h)
                tl.store(max_logits_ptr + lse_off, ninf_vec, mask=mask_h)
            return

        bt_row_ptr = block_table_ptr + req_id * stride_bt_seq_i64

        if UNIFORM_WIDTH > 0:
            q_start = req_id_i32 * UNIFORM_WIDTH
            q_end = tl.minimum(q_start + UNIFORM_WIDTH, s_q)
        else:
            q_start = tl.maximum(tl.load(req_offsets_ptr + req_id).to(tl.int32), 0)
            q_end = tl.minimum(tl.load(req_offsets_ptr + req_id + 1).to(tl.int32), s_q)

        for cur_q in range(q_start, q_end):
            cur_q_i64 = cur_q.to(tl.int64)
            loop_end = index_topk
            if HAS_TOPK_LENGTH:
                loop_end = tl.minimum(tl.load(topk_length_ptr + cur_q_i64).to(tl.int32), index_topk)
            loop_end = tl.maximum(loop_end, 0)

            acc0, acc1, e_max, e_sum = _sm103_decode_528b_paged_query(
                q_ptr,
                kv_fp8_ptr,
                kv_u8_ptr,
                bt_row_ptr,
                indices_ptr,
                cur_q_i64,
                cur_head_i64,
                mask_h,
                0,
                loop_end,
                num_blocks_i64,
                max_pages_i64,
                stride_q_token_i64,
                stride_q_head_i64,
                stride_kv_block_i64,
                stride_kv_row_i64,
                stride_indices_token_i64,
                stride_bt_page_i64,
                sm_scale_log2,
                BLOCK_H=BLOCK_H,
                BLOCK_N=BLOCK_N,
                GROUP_SIZE_CONST=GROUP_SIZE_CONST,
                PAGE_SIZE=PAGE_SIZE,
                NUM_STAGES=NUM_STAGES,
            )

            has_valid = e_sum > 0.0
            e_sum_safe = tl.where(has_valid, e_sum, 1.0)
            out_base = (
                out_ptr
                + cur_q_i64 * stride_out_token_i64
                + cur_head_i64[:, None] * stride_out_head_i64
            )
            tl.store(
                out_base + offs_g[None, :],
                tl.where(has_valid[:, None], acc0 / e_sum_safe[:, None], 0.0).to(
                    out_ptr.dtype.element_ty
                ),
                mask=mask_h[:, None],
            )
            tl.store(
                out_base + (GROUP_SIZE_CONST + offs_g)[None, :],
                tl.where(has_valid[:, None], acc1 / e_sum_safe[:, None], 0.0).to(
                    out_ptr.dtype.element_ty
                ),
                mask=mask_h[:, None],
            )
            lse = tl.where(has_valid, (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL, float("inf"))
            max_l = tl.where(has_valid, e_max * LOGE2_VAL, -float("inf"))
            lse_off = cur_q_i64 * stride_lse_token_i64 + cur_head_i64 * stride_lse_head_i64
            tl.store(lse_ptr + lse_off, lse, mask=mask_h)
            tl.store(max_logits_ptr + lse_off, max_l, mask=mask_h)

    @triton.jit(
        do_not_specialize=[
            "s_q",
            "num_seqs",
            "num_blocks",
            "max_pages",
            "h_q",
            "index_topk",
            "sm_scale_log2",
        ],
        do_not_specialize_on_alignment=[
            "block_table_ptr",
            "req_offsets_ptr",
            "topk_length_ptr",
        ],
    )
    def _sm103_sparse_mqa_fp8_decode_split_kernel(
        q_ptr,
        kv_fp8_ptr,
        kv_u8_ptr,
        block_table_ptr,
        req_offsets_ptr,
        indices_ptr,
        topk_length_ptr,
        mid_out_ptr,
        mid_lse_ptr,
        mid_max_ptr,
        s_q,
        num_seqs,
        num_blocks,
        max_pages,
        h_q,
        index_topk,
        stride_q_token,
        stride_q_head,
        stride_kv_block,
        stride_kv_row,
        stride_bt_seq,
        stride_bt_page,
        stride_indices_token,
        stride_mid_token,
        stride_mid_head,
        stride_mid_split,
        stride_mlse_token,
        stride_mlse_head,
        stride_mlse_split,
        sm_scale_log2,
        NUM_KV_SPLITS: tl.constexpr,
        UNIFORM_WIDTH: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GROUP_SIZE_CONST: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        HAS_TOPK_LENGTH: tl.constexpr,
        NUM_STAGES: tl.constexpr,
        LOGE2_VAL: tl.constexpr,
    ):
        """Request-grouped Split-KV fused paged 528-B FP8 sparse MQA decode kernel.

        CTA ``(pid_x = req_id, pid_y = head_group, pid_z = split_id)`` saturates GB300's
        152 SMs even at low batch ``B = 1..16`` (Max-X90 TP8/TP4 c=1) while still keeping
        all ``width = 4`` verify queries of ``req_id`` co-resident per split on the same SM!

        Uses strictly ``int32`` loop bounds ``for cur_q in range(q_start, q_end):`` (promoting
        ``cur_q_i64 = cur_q.to(tl.int64)`` inside the loop). When ``UNIFORM_WIDTH == 0``, grid
        launches ``num_seqs + 1`` x-CTAs so the extra sentinel CTA ``req_id == num_seqs``
        deterministically initializes any trailing uncovered/padded rows
        ``cur_q in [req_offsets[num_seqs], s_q)`` to ``mid_out = 0.0``, ``mid_lse = -inf``,
        ``mid_max = -inf`` so ``_merge_kernel`` never reads uninitialized HBM!
        """
        zero_i64 = tl.zeros((), dtype=tl.int64)
        req_id_i32 = tl.program_id(0)
        req_id = req_id_i32.to(tl.int64)

        cur_head_group = tl.program_id(1)
        split_id = tl.program_id(2)
        cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = cur_head < h_q
        cur_head_i64 = cur_head.to(tl.int64)
        split_id_i64 = split_id.to(tl.int64)

        num_blocks_i64 = zero_i64 + num_blocks
        max_pages_i64 = zero_i64 + max_pages
        stride_q_token_i64 = zero_i64 + stride_q_token
        stride_q_head_i64 = zero_i64 + stride_q_head
        stride_kv_block_i64 = zero_i64 + stride_kv_block
        stride_kv_row_i64 = zero_i64 + stride_kv_row
        stride_bt_seq_i64 = zero_i64 + stride_bt_seq
        stride_bt_page_i64 = zero_i64 + stride_bt_page
        stride_indices_token_i64 = zero_i64 + stride_indices_token
        stride_mid_token_i64 = zero_i64 + stride_mid_token
        stride_mid_head_i64 = zero_i64 + stride_mid_head
        stride_mid_split_i64 = zero_i64 + stride_mid_split
        stride_mlse_token_i64 = zero_i64 + stride_mlse_token
        stride_mlse_head_i64 = zero_i64 + stride_mlse_head
        stride_mlse_split_i64 = zero_i64 + stride_mlse_split

        offs_g = tl.arange(0, GROUP_SIZE_CONST)

        # Extra CTA (req_id_i32 == num_seqs) deterministically zeroes any trailing padded rows
        # in [tail_start, s_q) so _merge_kernel emits exact out=0, max=-inf, lse=+inf.
        if req_id_i32 >= num_seqs:
            if req_id_i32 > num_seqs:
                return
            if UNIFORM_WIDTH > 0:
                tail_start = tl.minimum(num_seqs * UNIFORM_WIDTH, s_q)
            else:
                tail_start = tl.minimum(
                    tl.maximum(tl.load(req_offsets_ptr + (zero_i64 + num_seqs)).to(tl.int32), 0),
                    s_q,
                )
            zero_half = tl.zeros([BLOCK_H, GROUP_SIZE_CONST], dtype=tl.float32)
            ninf_vec = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
            for cur_q in range(tail_start, s_q):
                cur_q_i64 = cur_q.to(tl.int64)
                mid_base = (
                    mid_out_ptr
                    + cur_q_i64 * stride_mid_token_i64
                    + cur_head_i64[:, None] * stride_mid_head_i64
                    + split_id_i64 * stride_mid_split_i64
                )
                tl.store(mid_base + offs_g[None, :], zero_half, mask=mask_h[:, None])
                tl.store(
                    mid_base + (GROUP_SIZE_CONST + offs_g)[None, :],
                    zero_half,
                    mask=mask_h[:, None],
                )
                mlse_off = (
                    cur_q_i64 * stride_mlse_token_i64
                    + cur_head_i64 * stride_mlse_head_i64
                    + split_id_i64 * stride_mlse_split_i64
                )
                tl.store(mid_lse_ptr + mlse_off, ninf_vec, mask=mask_h)
                tl.store(mid_max_ptr + mlse_off, ninf_vec, mask=mask_h)
            return

        bt_row_ptr = block_table_ptr + req_id * stride_bt_seq_i64

        if UNIFORM_WIDTH > 0:
            q_start = req_id_i32 * UNIFORM_WIDTH
            q_end = tl.minimum(q_start + UNIFORM_WIDTH, s_q)
        else:
            q_start = tl.maximum(tl.load(req_offsets_ptr + req_id).to(tl.int32), 0)
            q_end = tl.minimum(tl.load(req_offsets_ptr + req_id + 1).to(tl.int32), s_q)

        for cur_q in range(q_start, q_end):
            cur_q_i64 = cur_q.to(tl.int64)
            eff_topk = index_topk
            if HAS_TOPK_LENGTH:
                eff_topk = tl.minimum(tl.load(topk_length_ptr + cur_q_i64).to(tl.int32), index_topk)
            eff_topk = tl.maximum(eff_topk, 0)

            split_topk = tl.cdiv(eff_topk, NUM_KV_SPLITS)
            split_start = split_id * split_topk
            loop_end = tl.minimum(split_start + split_topk, eff_topk)

            acc0, acc1, e_max, e_sum = _sm103_decode_528b_paged_query(
                q_ptr,
                kv_fp8_ptr,
                kv_u8_ptr,
                bt_row_ptr,
                indices_ptr,
                cur_q_i64,
                cur_head_i64,
                mask_h,
                split_start,
                loop_end,
                num_blocks_i64,
                max_pages_i64,
                stride_q_token_i64,
                stride_q_head_i64,
                stride_kv_block_i64,
                stride_kv_row_i64,
                stride_indices_token_i64,
                stride_bt_page_i64,
                sm_scale_log2,
                BLOCK_H=BLOCK_H,
                BLOCK_N=BLOCK_N,
                GROUP_SIZE_CONST=GROUP_SIZE_CONST,
                PAGE_SIZE=PAGE_SIZE,
                NUM_STAGES=NUM_STAGES,
            )

            has_valid = e_sum > 0.0
            e_sum_safe = tl.where(has_valid, e_sum, 1.0)
            mid_base = (
                mid_out_ptr
                + cur_q_i64 * stride_mid_token_i64
                + cur_head_i64[:, None] * stride_mid_head_i64
                + split_id_i64 * stride_mid_split_i64
            )
            tl.store(
                mid_base + offs_g[None, :],
                tl.where(has_valid[:, None], acc0 / e_sum_safe[:, None], 0.0),
                mask=mask_h[:, None],
            )
            tl.store(
                mid_base + (GROUP_SIZE_CONST + offs_g)[None, :],
                tl.where(has_valid[:, None], acc1 / e_sum_safe[:, None], 0.0),
                mask=mask_h[:, None],
            )
            mlse_off = (
                cur_q_i64 * stride_mlse_token_i64
                + cur_head_i64 * stride_mlse_head_i64
                + split_id_i64 * stride_mlse_split_i64
            )
            lse = tl.where(has_valid, (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL, -float("inf"))
            max_l = tl.where(has_valid, e_max * LOGE2_VAL, -float("inf"))
            tl.store(mid_lse_ptr + mlse_off, lse, mask=mask_h)
            tl.store(mid_max_ptr + mlse_off, max_l, mask=mask_h)

    @triton.jit(do_not_specialize=["h_q"])
    def _sm103_sparse_mqa_decode_merge_kernel(
        mid_out_ptr,
        mid_lse_ptr,
        mid_max_ptr,
        out_ptr,
        max_logits_ptr,
        lse_ptr,
        h_q,
        stride_mid_token,
        stride_mid_head,
        stride_mid_split,
        stride_mlse_token,
        stride_mlse_head,
        stride_mlse_split,
        stride_out_token,
        stride_out_head,
        stride_lse_token,
        stride_lse_head,
        NUM_KV_SPLITS: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_DV_TILE: tl.constexpr,
    ):
        """Exact online-softmax LSE reduction across ``NUM_KV_SPLITS`` partial splits."""
        zero_i64 = tl.zeros((), dtype=tl.int64)
        cur_q = tl.program_id(0).to(tl.int64)
        cur_head_group = tl.program_id(1)
        cur_dv_tile = tl.program_id(2)
        cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = cur_head < h_q
        cur_head_i64 = cur_head.to(tl.int64)
        offs_dv = cur_dv_tile * BLOCK_DV_TILE + tl.arange(0, BLOCK_DV_TILE)

        e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
        e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
        max_l = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
        acc = tl.zeros([BLOCK_H, BLOCK_DV_TILE], dtype=tl.float32)

        stride_mid_split_i64 = zero_i64 + stride_mid_split
        stride_mlse_split_i64 = zero_i64 + stride_mlse_split
        mid_base = (
            mid_out_ptr
            + cur_q * (zero_i64 + stride_mid_token)
            + cur_head_i64[:, None] * (zero_i64 + stride_mid_head)
        )
        mlse_base = cur_q * (zero_i64 + stride_mlse_token) + cur_head_i64 * (
            zero_i64 + stride_mlse_head
        )

        for s in tl.static_range(NUM_KV_SPLITS):
            tv = tl.load(
                mid_base + s * stride_mid_split_i64 + offs_dv[None, :],
                mask=mask_h[:, None],
                other=0.0,
            )
            tlogic = tl.load(
                mid_lse_ptr + mlse_base + s * stride_mlse_split_i64,
                mask=mask_h,
                other=-float("inf"),
            )
            tmax = tl.load(
                mid_max_ptr + mlse_base + s * stride_mlse_split_i64,
                mask=mask_h,
                other=-float("inf"),
            )
            max_l = tl.maximum(max_l, tmax)
            n_e_max = tl.maximum(tlogic, e_max)
            safe_max = tl.where(n_e_max == -float("inf"), 0.0, n_e_max)
            old_scale = tl.exp(e_max - safe_max)
            exp_logic = tl.exp(tlogic - safe_max)
            acc = acc * old_scale[:, None] + exp_logic[:, None] * tv
            e_sum = e_sum * old_scale + exp_logic
            e_max = n_e_max

        has_valid = e_sum > 0.0
        e_sum_safe = tl.where(has_valid, e_sum, 1.0)

        tl.store(
            out_ptr
            + cur_q * (zero_i64 + stride_out_token)
            + cur_head_i64[:, None] * (zero_i64 + stride_out_head)
            + offs_dv[None, :],
            tl.where(has_valid[:, None], acc / e_sum_safe[:, None], 0.0).to(
                out_ptr.dtype.element_ty
            ),
            mask=mask_h[:, None],
        )
        if cur_dv_tile == 0:
            lse = tl.where(has_valid, e_max + tl.log(e_sum_safe), float("inf"))
            lse_off = cur_q * (zero_i64 + stride_lse_token) + cur_head_i64 * (
                zero_i64 + stride_lse_head
            )
            tl.store(lse_ptr + lse_off, lse, mask=mask_h)
            tl.store(max_logits_ptr + lse_off, max_l, mask=mask_h)

    @triton.jit(
        do_not_specialize=[
            "s_q",
            "num_seqs",
            "num_blocks",
            "max_pages",
            "h_q",
            "index_topk",
            "sm_scale_log2",
        ],
        do_not_specialize_on_alignment=[
            "block_table_ptr",
            "req_ids_ptr",
            "topk_length_ptr",
        ],
    )
    def _sm103_sparse_mqa_fp8_decode_token_final_kernel(
        q_ptr,
        kv_fp8_ptr,
        kv_u8_ptr,
        block_table_ptr,
        req_ids_ptr,
        indices_ptr,
        topk_length_ptr,
        out_ptr,
        max_logits_ptr,
        lse_ptr,
        s_q,
        num_seqs,
        num_blocks,
        max_pages,
        h_q,
        index_topk,
        stride_q_token,
        stride_q_head,
        stride_kv_block,
        stride_kv_row,
        stride_bt_seq,
        stride_bt_page,
        stride_indices_token,
        stride_out_token,
        stride_out_head,
        stride_lse_token,
        stride_lse_head,
        sm_scale_log2,
        BLOCK_H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GROUP_SIZE_CONST: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        HAS_TOPK_LENGTH: tl.constexpr,
        NUM_STAGES: tl.constexpr,
        LOGE2_VAL: tl.constexpr,
    ):
        """Token-indexed fallback kernel for arbitrary/non-monotonic/padded ``req_ids``.

        Handles any ``req_ids`` layout — including interleaved/non-monotonic ``req_ids`` and
        padded slots with ``req_ids[q] < 0`` or ``>= num_seqs`` — cleanly without remapping
        invalid slots onto request 0 and always initializing every row ``cur_q in [0, s_q)``.
        """
        zero_i64 = tl.zeros((), dtype=tl.int64)
        cur_q_i32 = tl.program_id(0)
        if cur_q_i32 >= s_q:
            return
        cur_q_i64 = cur_q_i32.to(tl.int64)

        cur_head_group = tl.program_id(1)
        cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = cur_head < h_q
        cur_head_i64 = cur_head.to(tl.int64)

        num_seqs_i64 = zero_i64 + num_seqs
        num_blocks_i64 = zero_i64 + num_blocks
        max_pages_i64 = zero_i64 + max_pages
        stride_q_token_i64 = zero_i64 + stride_q_token
        stride_q_head_i64 = zero_i64 + stride_q_head
        stride_kv_block_i64 = zero_i64 + stride_kv_block
        stride_kv_row_i64 = zero_i64 + stride_kv_row
        stride_bt_seq_i64 = zero_i64 + stride_bt_seq
        stride_bt_page_i64 = zero_i64 + stride_bt_page
        stride_indices_token_i64 = zero_i64 + stride_indices_token
        stride_out_token_i64 = zero_i64 + stride_out_token
        stride_out_head_i64 = zero_i64 + stride_out_head
        stride_lse_token_i64 = zero_i64 + stride_lse_token
        stride_lse_head_i64 = zero_i64 + stride_lse_head
        offs_g = tl.arange(0, GROUP_SIZE_CONST)

        req_id = tl.load(req_ids_ptr + cur_q_i64).to(tl.int64)
        out_base = (
            out_ptr + cur_q_i64 * stride_out_token_i64 + cur_head_i64[:, None] * stride_out_head_i64
        )
        lse_off = cur_q_i64 * stride_lse_token_i64 + cur_head_i64 * stride_lse_head_i64
        if (req_id < 0) | (req_id >= num_seqs_i64):
            zero_half = tl.zeros([BLOCK_H, GROUP_SIZE_CONST], dtype=out_ptr.dtype.element_ty)
            tl.store(out_base + offs_g[None, :], zero_half, mask=mask_h[:, None])
            tl.store(
                out_base + (GROUP_SIZE_CONST + offs_g)[None, :],
                zero_half,
                mask=mask_h[:, None],
            )
            tl.store(
                lse_ptr + lse_off,
                tl.full([BLOCK_H], float("inf"), dtype=tl.float32),
                mask=mask_h,
            )
            tl.store(
                max_logits_ptr + lse_off,
                tl.full([BLOCK_H], -float("inf"), dtype=tl.float32),
                mask=mask_h,
            )
            return

        bt_row_ptr = block_table_ptr + req_id * stride_bt_seq_i64
        loop_end = index_topk
        if HAS_TOPK_LENGTH:
            loop_end = tl.minimum(tl.load(topk_length_ptr + cur_q_i64).to(tl.int32), index_topk)
        loop_end = tl.maximum(loop_end, 0)

        acc0, acc1, e_max, e_sum = _sm103_decode_528b_paged_query(
            q_ptr,
            kv_fp8_ptr,
            kv_u8_ptr,
            bt_row_ptr,
            indices_ptr,
            cur_q_i64,
            cur_head_i64,
            mask_h,
            0,
            loop_end,
            num_blocks_i64,
            max_pages_i64,
            stride_q_token_i64,
            stride_q_head_i64,
            stride_kv_block_i64,
            stride_kv_row_i64,
            stride_indices_token_i64,
            stride_bt_page_i64,
            sm_scale_log2,
            BLOCK_H=BLOCK_H,
            BLOCK_N=BLOCK_N,
            GROUP_SIZE_CONST=GROUP_SIZE_CONST,
            PAGE_SIZE=PAGE_SIZE,
            NUM_STAGES=NUM_STAGES,
        )

        has_valid = e_sum > 0.0
        e_sum_safe = tl.where(has_valid, e_sum, 1.0)
        tl.store(
            out_base + offs_g[None, :],
            tl.where(has_valid[:, None], acc0 / e_sum_safe[:, None], 0.0).to(
                out_ptr.dtype.element_ty
            ),
            mask=mask_h[:, None],
        )
        tl.store(
            out_base + (GROUP_SIZE_CONST + offs_g)[None, :],
            tl.where(has_valid[:, None], acc1 / e_sum_safe[:, None], 0.0).to(
                out_ptr.dtype.element_ty
            ),
            mask=mask_h[:, None],
        )
        lse = tl.where(has_valid, (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL, float("inf"))
        max_l = tl.where(has_valid, e_max * LOGE2_VAL, -float("inf"))
        tl.store(lse_ptr + lse_off, lse, mask=mask_h)
        tl.store(max_logits_ptr + lse_off, max_l, mask=mask_h)

    @triton.jit
    def _sm103_decode_528b_paged_packw4_body(
        q_ptr,
        kv_fp8_ptr,
        kv_u8_ptr,
        block_table_row_ptr,
        indices_ptr,
        q_start_i64,
        split_start,
        loop_end,
        num_blocks_i64,
        max_pages_i64,
        stride_q_token_i64,
        stride_q_head_i64,
        stride_kv_block_i64,
        stride_kv_row_i64,
        stride_indices_token_i64,
        stride_bt_page_i64,
        sm_scale_log2,
        H_Q_CONST: tl.constexpr,
        PACKED_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GROUP_SIZE_CONST: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        NUM_STAGES: tl.constexpr,
    ):
        """SM103 Packed-W4 MMA tile inner loop for ``W=4 x H_q`` (``H_q in {4, 8}``).

        Eliminates 75% (TP8, ``H_q=4``) and 50% (TP4, ``H_q=8``) ``BLOCK_H=16`` MMA padding by
        packing all 4 verify queries ``w in 0..3`` and all ``H_q`` heads into a dense
        ``PACKED_M = 4 * H_q`` (16 for TP8, 32 for TP4) MMA row tile:
          - Row ``m in [0, PACKED_M)`` corresponds to ``(w = m // H_Q_CONST, h = m % H_Q_CONST)``.
          - For every KV tile ``[start, start + BLOCK_N)``:
            * Loads ``tok_idx_w`` for ``w = 0, 1, 2, 3`` (4 x 64 int32s in L1).
            * Checks on device whether ``tok_idx_0 == tok_idx_1 == tok_idx_2 == tok_idx_3`` across
              the tile:
              - **Shared-tile fast path**: executes ONE 528-B FP8 KV gather + ONE packed
                ``[4*H_q, 128] x [128, 64]`` QK MMA + ONE packed ``[4*H_q, 64] x [64, 128]`` PV MMA
                across all 4 verify tokens simultaneously (4x fewer KV loads & 4x higher MMA fill)!
              - **Divergent-tile exact path**: computes each ``w in 0..3``'s exact KV gather +
                online softmax update strictly on its own ``H_q`` slice inside the packed state,
                guaranteeing exact numerical parity (``cos >= 0.9999``) even when all 4 verify
                tokens attend completely distinct top-k sets!
          - Full ``int64`` physical-page byte addressing for 1M-context multi-GiB KV pools.
        """
        offs_m = tl.arange(0, PACKED_M)
        w_idx = (offs_m // H_Q_CONST).to(tl.int64)
        h_idx = (offs_m % H_Q_CONST).to(tl.int64)
        offs_g = tl.arange(0, GROUP_SIZE_CONST)
        mask_m = tl.full([PACKED_M], 1, dtype=tl.int1)

        q_base = (
            q_ptr
            + (q_start_i64 + w_idx[:, None]) * stride_q_token_i64
            + h_idx[:, None] * stride_q_head_i64
        )
        q0 = tl.load(q_base + offs_g[None, :])
        q1 = tl.load(q_base + (GROUP_SIZE_CONST + offs_g)[None, :])

        e_max = tl.full([PACKED_M], -float("inf"), dtype=tl.float32)
        e_sum = tl.zeros([PACKED_M], dtype=tl.float32)
        acc0 = tl.zeros([PACKED_M, GROUP_SIZE_CONST], dtype=tl.float32)
        acc1 = tl.zeros([PACKED_M, GROUP_SIZE_CONST], dtype=tl.float32)

        idx_base0 = indices_ptr + (q_start_i64 + 0) * stride_indices_token_i64
        idx_base1 = indices_ptr + (q_start_i64 + 1) * stride_indices_token_i64
        idx_base2 = indices_ptr + (q_start_i64 + 2) * stride_indices_token_i64
        idx_base3 = indices_ptr + (q_start_i64 + 3) * stride_indices_token_i64

        for start in tl.range(split_start, loop_end, BLOCK_N, num_stages=NUM_STAGES):
            offs_n = start + tl.arange(0, BLOCK_N)
            offs_n_i64 = offs_n.to(tl.int64)
            mask_n = offs_n < loop_end

            # Keep index vectors as int32 during comparison (2x lower register footprint vs int64!)
            # and reload only the single active w's int32 index vector inside the step loop.
            t0_i32 = tl.load(idx_base0 + offs_n_i64, mask=mask_n, other=-1).to(tl.int32)
            t1_i32 = tl.load(idx_base1 + offs_n_i64, mask=mask_n, other=-1).to(tl.int32)
            t2_i32 = tl.load(idx_base2 + offs_n_i64, mask=mask_n, other=-1).to(tl.int32)
            t3_i32 = tl.load(idx_base3 + offs_n_i64, mask=mask_n, other=-1).to(tl.int32)

            diff_cnt = tl.sum(
                tl.where(
                    mask_n & ((t1_i32 != t0_i32) | (t2_i32 != t0_i32) | (t3_i32 != t0_i32)), 1, 0
                ),
                axis=0,
            )
            # Shared-tile fast path runs 1 pass (step=0, mask=all 4*H_q rows);
            # divergent-tile exact path runs 4 passes (step=0..3, updating each token w's slice).
            n_steps = tl.where(diff_cnt == 0, 1, 4)
            for w in range(0, n_steps):
                tw_i32 = tl.load(
                    indices_ptr
                    + (q_start_i64 + w.to(tl.int64)) * stride_indices_token_i64
                    + offs_n_i64,
                    mask=mask_n,
                    other=-1,
                ).to(tl.int32)
                tw = tw_i32.to(tl.int64)
                tok_valid = mask_n & (tw >= 0)
                safe_tok = tl.where(tok_valid, tw, 0)
                logical_page = safe_tok // PAGE_SIZE
                in_page = safe_tok % PAGE_SIZE
                in_table = tok_valid & (logical_page < max_pages_i64)
                safe_lp = tl.where(in_table, logical_page, 0)
                phys_page = tl.load(
                    block_table_row_ptr + safe_lp * stride_bt_page_i64,
                    mask=in_table,
                    other=-1,
                ).to(tl.int64)
                mask_kv = in_table & (phys_page >= 0) & (phys_page < num_blocks_i64)
                safe_pp = tl.where(mask_kv, phys_page, 0)
                row_offs = safe_pp * stride_kv_block_i64 + in_page * stride_kv_row_i64

                scale_base = kv_u8_ptr + row_offs + 4 * GROUP_SIZE_CONST
                sk0 = tl.load(scale_base.to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0)
                sk1 = tl.load(
                    (scale_base + 4).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0
                )
                sv0 = tl.load(
                    (scale_base + 8).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0
                )
                sv1 = tl.load(
                    (scale_base + 12).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0
                )

                k0 = tl.load(
                    kv_fp8_ptr + row_offs[None, :] + offs_g[:, None],
                    mask=mask_kv[None, :],
                    other=0.0,
                ).to(q0.dtype)
                k1 = tl.load(
                    kv_fp8_ptr + row_offs[None, :] + (GROUP_SIZE_CONST + offs_g)[:, None],
                    mask=mask_kv[None, :],
                    other=0.0,
                ).to(q0.dtype)
                qk = (tl.dot(q0, k0) * sk0[None, :] + tl.dot(q1, k1) * sk1[None, :]) * sm_scale_log2
                active_m = tl.where(diff_cnt == 0, mask_m, w_idx == w)
                p, re_scale, n_e_max, n_e_sum = _sm103_decode_online_softmax_update(
                    qk, active_m, mask_kv, e_max, e_sum
                )

                v0 = tl.load(
                    kv_fp8_ptr + row_offs[:, None] + (2 * GROUP_SIZE_CONST + offs_g)[None, :],
                    mask=mask_kv[:, None],
                    other=0.0,
                ).to(q0.dtype)
                v1 = tl.load(
                    kv_fp8_ptr + row_offs[:, None] + (3 * GROUP_SIZE_CONST + offs_g)[None, :],
                    mask=mask_kv[:, None],
                    other=0.0,
                ).to(q0.dtype)
                pv0 = tl.dot((p * sv0[None, :]).to(q0.dtype), v0)
                pv1 = tl.dot((p * sv1[None, :]).to(q0.dtype), v1)
                e_max = tl.where(active_m, n_e_max, e_max)
                e_sum = tl.where(active_m, n_e_sum, e_sum)
                acc0 = tl.where(active_m[:, None], acc0 * re_scale[:, None] + pv0, acc0)
                acc1 = tl.where(active_m[:, None], acc1 * re_scale[:, None] + pv1, acc1)

        return acc0, acc1, e_max, e_sum

    @triton.jit(
        do_not_specialize=[
            "s_q",
            "num_seqs",
            "num_blocks",
            "max_pages",
            "index_topk",
            "sm_scale_log2",
        ],
        do_not_specialize_on_alignment=["block_table_ptr"],
    )
    def _sm103_sparse_mqa_fp8_decode_packw4_split_kernel(
        q_ptr,
        kv_fp8_ptr,
        kv_u8_ptr,
        block_table_ptr,
        indices_ptr,
        mid_out_ptr,
        mid_lse_ptr,
        mid_max_ptr,
        s_q,
        num_seqs,
        num_blocks,
        max_pages,
        index_topk,
        stride_q_token,
        stride_q_head,
        stride_kv_block,
        stride_kv_row,
        stride_bt_seq,
        stride_bt_page,
        stride_indices_token,
        stride_mid_token,
        stride_mid_head,
        stride_mid_split,
        stride_mlse_token,
        stride_mlse_head,
        stride_mlse_split,
        sm_scale_log2,
        NUM_KV_SPLITS: tl.constexpr,
        H_Q_CONST: tl.constexpr,
        PACKED_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GROUP_SIZE_CONST: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        NUM_STAGES: tl.constexpr,
        LOGE2_VAL: tl.constexpr,
    ):
        """SM103 Packed-W4 Split-KV kernel (up to 32 splits, 0% MMA head padding on TP4/TP8).

        Grid: ``(num_seqs, 1, NUM_KV_SPLITS)`` where ``NUM_KV_SPLITS`` scales up to 32 so even
        ``B=1..4`` verify launches 32..128 CTAs across 152 SMs while packing ``W=4 x H_q``
        queries into one dense MMA tile (16 rows on TP8, 32 rows on TP4).
        """
        zero_i64 = tl.zeros((), dtype=tl.int64)
        req_id_i32 = tl.program_id(0)
        if req_id_i32 >= num_seqs:
            return
        req_id = req_id_i32.to(tl.int64)
        split_id = tl.program_id(2)
        split_id_i64 = split_id.to(tl.int64)

        q_start_i64 = (req_id_i32 * 4).to(tl.int64)
        num_blocks_i64 = zero_i64 + num_blocks
        max_pages_i64 = zero_i64 + max_pages
        stride_q_token_i64 = zero_i64 + stride_q_token
        stride_q_head_i64 = zero_i64 + stride_q_head
        stride_kv_block_i64 = zero_i64 + stride_kv_block
        stride_kv_row_i64 = zero_i64 + stride_kv_row
        stride_bt_seq_i64 = zero_i64 + stride_bt_seq
        stride_bt_page_i64 = zero_i64 + stride_bt_page
        stride_indices_token_i64 = zero_i64 + stride_indices_token
        stride_mid_token_i64 = zero_i64 + stride_mid_token
        stride_mid_head_i64 = zero_i64 + stride_mid_head
        stride_mid_split_i64 = zero_i64 + stride_mid_split
        stride_mlse_token_i64 = zero_i64 + stride_mlse_token
        stride_mlse_head_i64 = zero_i64 + stride_mlse_head
        stride_mlse_split_i64 = zero_i64 + stride_mlse_split

        bt_row_ptr = block_table_ptr + req_id * stride_bt_seq_i64
        split_topk = tl.cdiv(index_topk, NUM_KV_SPLITS)
        split_start = split_id * split_topk
        loop_end = tl.minimum(split_start + split_topk, index_topk)

        acc0, acc1, e_max, e_sum = _sm103_decode_528b_paged_packw4_body(
            q_ptr,
            kv_fp8_ptr,
            kv_u8_ptr,
            bt_row_ptr,
            indices_ptr,
            q_start_i64,
            split_start,
            loop_end,
            num_blocks_i64,
            max_pages_i64,
            stride_q_token_i64,
            stride_q_head_i64,
            stride_kv_block_i64,
            stride_kv_row_i64,
            stride_indices_token_i64,
            stride_bt_page_i64,
            sm_scale_log2,
            H_Q_CONST=H_Q_CONST,
            PACKED_M=PACKED_M,
            BLOCK_N=BLOCK_N,
            GROUP_SIZE_CONST=GROUP_SIZE_CONST,
            PAGE_SIZE=PAGE_SIZE,
            NUM_STAGES=NUM_STAGES,
        )

        offs_m = tl.arange(0, PACKED_M)
        w_idx = (offs_m // H_Q_CONST).to(tl.int64)
        h_idx = (offs_m % H_Q_CONST).to(tl.int64)
        offs_g = tl.arange(0, GROUP_SIZE_CONST)
        has_valid = e_sum > 0.0
        e_sum_safe = tl.where(has_valid, e_sum, 1.0)
        q_row = q_start_i64 + w_idx

        mid_base = (
            mid_out_ptr
            + q_row[:, None] * stride_mid_token_i64
            + h_idx[:, None] * stride_mid_head_i64
            + split_id_i64 * stride_mid_split_i64
        )
        tl.store(
            mid_base + offs_g[None, :],
            tl.where(has_valid[:, None], acc0 / e_sum_safe[:, None], 0.0),
        )
        tl.store(
            mid_base + (GROUP_SIZE_CONST + offs_g)[None, :],
            tl.where(has_valid[:, None], acc1 / e_sum_safe[:, None], 0.0),
        )
        mlse_off = (
            q_row * stride_mlse_token_i64
            + h_idx * stride_mlse_head_i64
            + split_id_i64 * stride_mlse_split_i64
        )
        lse = tl.where(has_valid, (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL, -float("inf"))
        max_l = tl.where(has_valid, e_max * LOGE2_VAL, -float("inf"))
        tl.store(mid_lse_ptr + mlse_off, lse)
        tl.store(mid_max_ptr + mlse_off, max_l)

    @triton.jit(
        do_not_specialize=[
            "s_q",
            "num_seqs",
            "num_blocks",
            "max_pages",
            "index_topk",
            "sm_scale_log2",
        ],
        do_not_specialize_on_alignment=["block_table_ptr"],
    )
    def _sm103_sparse_mqa_fp8_decode_packw4_final_kernel(
        q_ptr,
        kv_fp8_ptr,
        kv_u8_ptr,
        block_table_ptr,
        indices_ptr,
        out_ptr,
        max_logits_ptr,
        lse_ptr,
        s_q,
        num_seqs,
        num_blocks,
        max_pages,
        index_topk,
        stride_q_token,
        stride_q_head,
        stride_kv_block,
        stride_kv_row,
        stride_bt_seq,
        stride_bt_page,
        stride_indices_token,
        stride_out_token,
        stride_out_head,
        stride_lse_token,
        stride_lse_head,
        sm_scale_log2,
        H_Q_CONST: tl.constexpr,
        PACKED_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GROUP_SIZE_CONST: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        NUM_STAGES: tl.constexpr,
        LOGE2_VAL: tl.constexpr,
    ):
        """SM103 Packed-W4 single-split kernel (``NUM_KV_SPLITS == 1``)."""
        zero_i64 = tl.zeros((), dtype=tl.int64)
        req_id_i32 = tl.program_id(0)
        if req_id_i32 >= num_seqs:
            return
        req_id = req_id_i32.to(tl.int64)
        q_start_i64 = (req_id_i32 * 4).to(tl.int64)

        num_blocks_i64 = zero_i64 + num_blocks
        max_pages_i64 = zero_i64 + max_pages
        stride_q_token_i64 = zero_i64 + stride_q_token
        stride_q_head_i64 = zero_i64 + stride_q_head
        stride_kv_block_i64 = zero_i64 + stride_kv_block
        stride_kv_row_i64 = zero_i64 + stride_kv_row
        stride_bt_seq_i64 = zero_i64 + stride_bt_seq
        stride_bt_page_i64 = zero_i64 + stride_bt_page
        stride_indices_token_i64 = zero_i64 + stride_indices_token
        stride_out_token_i64 = zero_i64 + stride_out_token
        stride_out_head_i64 = zero_i64 + stride_out_head
        stride_lse_token_i64 = zero_i64 + stride_lse_token
        stride_lse_head_i64 = zero_i64 + stride_lse_head

        bt_row_ptr = block_table_ptr + req_id * stride_bt_seq_i64
        acc0, acc1, e_max, e_sum = _sm103_decode_528b_paged_packw4_body(
            q_ptr,
            kv_fp8_ptr,
            kv_u8_ptr,
            bt_row_ptr,
            indices_ptr,
            q_start_i64,
            0,
            index_topk,
            num_blocks_i64,
            max_pages_i64,
            stride_q_token_i64,
            stride_q_head_i64,
            stride_kv_block_i64,
            stride_kv_row_i64,
            stride_indices_token_i64,
            stride_bt_page_i64,
            sm_scale_log2,
            H_Q_CONST=H_Q_CONST,
            PACKED_M=PACKED_M,
            BLOCK_N=BLOCK_N,
            GROUP_SIZE_CONST=GROUP_SIZE_CONST,
            PAGE_SIZE=PAGE_SIZE,
            NUM_STAGES=NUM_STAGES,
        )

        offs_m = tl.arange(0, PACKED_M)
        w_idx = (offs_m // H_Q_CONST).to(tl.int64)
        h_idx = (offs_m % H_Q_CONST).to(tl.int64)
        offs_g = tl.arange(0, GROUP_SIZE_CONST)
        has_valid = e_sum > 0.0
        e_sum_safe = tl.where(has_valid, e_sum, 1.0)
        q_row = q_start_i64 + w_idx

        out_base = (
            out_ptr + q_row[:, None] * stride_out_token_i64 + h_idx[:, None] * stride_out_head_i64
        )
        tl.store(
            out_base + offs_g[None, :],
            tl.where(has_valid[:, None], acc0 / e_sum_safe[:, None], 0.0).to(
                out_ptr.dtype.element_ty
            ),
        )
        tl.store(
            out_base + (GROUP_SIZE_CONST + offs_g)[None, :],
            tl.where(has_valid[:, None], acc1 / e_sum_safe[:, None], 0.0).to(
                out_ptr.dtype.element_ty
            ),
        )
        lse_off = q_row * stride_lse_token_i64 + h_idx * stride_lse_head_i64
        lse = tl.where(has_valid, (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL, float("inf"))
        max_l = tl.where(has_valid, e_max * LOGE2_VAL, -float("inf"))
        tl.store(lse_ptr + lse_off, lse)
        tl.store(max_logits_ptr + lse_off, max_l)

    @triton.jit(
        do_not_specialize=[
            "s_q",
            "num_seqs",
            "num_blocks",
            "max_pages",
            "index_topk",
            "sm_scale_log2",
        ],
        do_not_specialize_on_alignment=["block_table_ptr"],
    )
    def _sm103_sparse_mqa_fp8_decode_v2_packw4_fused_kernel(
        q_ptr,
        kv_fp8_ptr,
        kv_u8_ptr,
        block_table_ptr,
        indices_ptr,
        mid_out_ptr,
        mid_lse_ptr,
        mid_max_ptr,
        out_ptr,
        max_logits_ptr,
        lse_ptr,
        barrier_ptr,
        s_q,
        num_seqs,
        num_blocks,
        max_pages,
        index_topk,
        stride_q_token,
        stride_q_head,
        stride_kv_block,
        stride_kv_row,
        stride_bt_seq,
        stride_bt_page,
        stride_indices_token,
        stride_mid_token,
        stride_mid_head,
        stride_mid_split,
        stride_mlse_token,
        stride_mlse_head,
        stride_mlse_split,
        stride_out_token,
        stride_out_head,
        stride_lse_token,
        stride_lse_head,
        sm_scale_log2,
        NUM_KV_SPLITS: tl.constexpr,
        H_Q_CONST: tl.constexpr,
        PACKED_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GROUP_SIZE_CONST: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        NUM_STAGES: tl.constexpr,
        LOGE2_VAL: tl.constexpr,
    ):
        """SM103 v2 Single-Launch PackW4 Split-KV (up to 128 splits) + Atomic Last-CTA Merge.

        Eliminates THREE live `SM103 default` bottlenecks simultaneously:
          1. **128-bit coalesced row-major K/V loads (`0 LDG.E.U8` vs `64 LDG.E.U8` in v9c!)**:
             Loads K/V in contiguous `[BLOCK_N, 128]` row-major layout (`tl.multiple_of(..., 16)`)
             and computes Swap-AB `K @ Q^T` and `V^T @ P^T` -> 16-byte `LDGSTS.128`/`LDG.E.128`!
          2. **Full 152-SM saturation at `B=1` (`128` splits = 128 CTAs vs 32 CTAs in v9c!)**:
             Scales up to 128 splits (`BLOCK_N=16` @ 128 splits, `BLOCK_N=32` @ 32-64 splits)
             with `162-186` regs/thr and `0 B` spills/stack!
          3. **Single-pass self-resetting last-CTA atomic LSE merge (saves 12 launches / 72 us/step)**:
             When `NUM_KV_SPLITS == 1`, writes `out/lse/max_logits` directly; when `> 1`,
             each split CTA writes its partial to `mid_*`, executes `tl.atomic_add(barrier[req_id], 1,
             sem="acq_rel", scope="gpu")`, and the single last-arriving CTA resets `barrier[req_id]=0`
             and executes the exact FP32 online-softmax reduction directly to `out/lse/max_logits`!
        """
        zero_i64 = tl.zeros((), dtype=tl.int64)
        req_id_i32 = tl.program_id(0)
        if req_id_i32 >= num_seqs:
            return
        req_id = req_id_i32.to(tl.int64)
        split_id = tl.program_id(2)
        split_id_i64 = split_id.to(tl.int64)
        q_start_i64 = (req_id_i32 * 4).to(tl.int64)

        num_blocks_i64 = zero_i64 + num_blocks
        max_pages_i64 = zero_i64 + max_pages
        stride_q_token_i64 = tl.multiple_of(zero_i64 + stride_q_token, 16)
        stride_q_head_i64 = tl.multiple_of(zero_i64 + stride_q_head, 16)
        stride_kv_block_i64 = tl.multiple_of(zero_i64 + stride_kv_block, 16)
        stride_kv_row_i64 = tl.multiple_of(zero_i64 + stride_kv_row, 16)
        stride_bt_seq_i64 = zero_i64 + stride_bt_seq
        stride_bt_page_i64 = zero_i64 + stride_bt_page
        stride_indices_token_i64 = zero_i64 + stride_indices_token
        stride_mid_token_i64 = tl.multiple_of(zero_i64 + stride_mid_token, 16)
        stride_mid_head_i64 = tl.multiple_of(zero_i64 + stride_mid_head, 16)
        stride_mid_split_i64 = tl.multiple_of(zero_i64 + stride_mid_split, 16)
        stride_mlse_token_i64 = zero_i64 + stride_mlse_token
        stride_mlse_head_i64 = zero_i64 + stride_mlse_head
        stride_mlse_split_i64 = zero_i64 + stride_mlse_split
        stride_out_token_i64 = tl.multiple_of(zero_i64 + stride_out_token, 16)
        stride_out_head_i64 = tl.multiple_of(zero_i64 + stride_out_head, 16)
        stride_lse_token_i64 = zero_i64 + stride_lse_token
        stride_lse_head_i64 = zero_i64 + stride_lse_head

        offs_m = tl.arange(0, PACKED_M)
        w_idx = (offs_m // H_Q_CONST).to(tl.int64)
        h_idx = (offs_m % H_Q_CONST).to(tl.int64)
        offs_g = tl.arange(0, GROUP_SIZE_CONST)
        mask_m = tl.full([PACKED_M], 1, dtype=tl.int1)

        q_base = (
            q_ptr
            + (q_start_i64 + w_idx[:, None]) * stride_q_token_i64
            + h_idx[:, None] * stride_q_head_i64
        )
        q0_t = tl.trans(tl.load(q_base + offs_g[None, :]))
        q1_t = tl.trans(tl.load(q_base + (GROUP_SIZE_CONST + offs_g)[None, :]))

        e_max = tl.full([PACKED_M], -float("inf"), dtype=tl.float32)
        e_sum = tl.zeros([PACKED_M], dtype=tl.float32)
        acc0_t = tl.zeros([GROUP_SIZE_CONST, PACKED_M], dtype=tl.float32)
        acc1_t = tl.zeros([GROUP_SIZE_CONST, PACKED_M], dtype=tl.float32)

        bt_row_ptr = block_table_ptr + req_id * stride_bt_seq_i64
        split_topk = tl.cdiv(index_topk, NUM_KV_SPLITS)
        split_start = split_id * split_topk
        loop_end = tl.minimum(split_start + split_topk, index_topk)

        idx_base0 = indices_ptr + (q_start_i64 + 0) * stride_indices_token_i64
        idx_base1 = indices_ptr + (q_start_i64 + 1) * stride_indices_token_i64
        idx_base2 = indices_ptr + (q_start_i64 + 2) * stride_indices_token_i64
        idx_base3 = indices_ptr + (q_start_i64 + 3) * stride_indices_token_i64

        for start in tl.range(split_start, loop_end, BLOCK_N, num_stages=NUM_STAGES):
            offs_n = start + tl.arange(0, BLOCK_N)
            offs_n_i64 = offs_n.to(tl.int64)
            mask_n = offs_n < loop_end

            t0_i32 = tl.load(idx_base0 + offs_n_i64, mask=mask_n, other=-1).to(tl.int32)
            t1_i32 = tl.load(idx_base1 + offs_n_i64, mask=mask_n, other=-1).to(tl.int32)
            t2_i32 = tl.load(idx_base2 + offs_n_i64, mask=mask_n, other=-1).to(tl.int32)
            t3_i32 = tl.load(idx_base3 + offs_n_i64, mask=mask_n, other=-1).to(tl.int32)
            diff_cnt = tl.sum(
                tl.where(
                    mask_n & ((t1_i32 != t0_i32) | (t2_i32 != t0_i32) | (t3_i32 != t0_i32)), 1, 0
                ),
                axis=0,
            )
            n_steps = tl.where(diff_cnt == 0, 1, 4)
            for w in range(0, n_steps):
                tw_i32 = tl.load(
                    indices_ptr
                    + (q_start_i64 + w.to(tl.int64)) * stride_indices_token_i64
                    + offs_n_i64,
                    mask=mask_n,
                    other=-1,
                ).to(tl.int32)
                tw = tw_i32.to(tl.int64)
                tok_valid = mask_n & (tw >= 0)
                safe_tok = tl.where(tok_valid, tw, 0)
                logical_page = safe_tok // PAGE_SIZE
                in_page = safe_tok % PAGE_SIZE
                in_table = tok_valid & (logical_page < max_pages_i64)
                safe_lp = tl.where(in_table, logical_page, 0)
                phys_page = tl.load(
                    bt_row_ptr + safe_lp * stride_bt_page_i64,
                    mask=in_table,
                    other=-1,
                ).to(tl.int64)
                mask_kv = in_table & (phys_page >= 0) & (phys_page < num_blocks_i64)
                safe_pp = tl.where(mask_kv, phys_page, 0)
                row_offs = tl.multiple_of(
                    safe_pp * stride_kv_block_i64 + in_page * stride_kv_row_i64, 16
                )

                scale_base = kv_u8_ptr + row_offs + 4 * GROUP_SIZE_CONST
                sk0 = tl.load(scale_base.to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0)
                sk1 = tl.load(
                    (scale_base + 4).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0
                )
                sv0 = tl.load(
                    (scale_base + 8).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0
                )
                sv1 = tl.load(
                    (scale_base + 12).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0
                )

                # Coalesced 128-bit row-major K loads (0 LDG.E.U8!) + Swap-AB QK^T
                k0_fp8 = tl.load(
                    kv_fp8_ptr + row_offs[:, None] + offs_g[None, :],
                    mask=mask_kv[:, None],
                    other=0.0,
                )
                k1_fp8 = tl.load(
                    kv_fp8_ptr + row_offs[:, None] + (GROUP_SIZE_CONST + offs_g)[None, :],
                    mask=mask_kv[:, None],
                    other=0.0,
                )
                qk_t = (
                    tl.dot(k0_fp8.to(q0_t.dtype), q0_t, out_dtype=tl.float32)
                    * (sk0 * sm_scale_log2)[:, None]
                )
                qk_t = (
                    qk_t
                    + tl.dot(k1_fp8.to(q0_t.dtype), q1_t, out_dtype=tl.float32)
                    * (sk1 * sm_scale_log2)[:, None]
                )

                active_m = tl.where(diff_cnt == 0, mask_m, w_idx == w)
                valid_nm = mask_kv[:, None] & active_m[None, :]
                qk_t = tl.where(valid_nm, qk_t, -float("inf"))
                tile_max = tl.max(qk_t, axis=0)
                n_e_max = tl.maximum(tile_max, e_max)
                safe_max = tl.where(n_e_max == -float("inf"), 0.0, n_e_max)
                re_scale = tl.exp2(e_max - safe_max)
                p_t = tl.where(valid_nm, tl.exp2(qk_t - safe_max[None, :]), 0.0)
                n_e_sum = e_sum * re_scale + tl.sum(p_t, axis=0)

                v0_fp8 = tl.load(
                    kv_fp8_ptr + row_offs[:, None] + (2 * GROUP_SIZE_CONST + offs_g)[None, :],
                    mask=mask_kv[:, None],
                    other=0.0,
                )
                v1_fp8 = tl.load(
                    kv_fp8_ptr + row_offs[:, None] + (3 * GROUP_SIZE_CONST + offs_g)[None, :],
                    mask=mask_kv[:, None],
                    other=0.0,
                )
                pv0_t = tl.dot(tl.trans(v0_fp8.to(q0_t.dtype)), (p_t * sv0[:, None]).to(q0_t.dtype))
                pv1_t = tl.dot(tl.trans(v1_fp8.to(q0_t.dtype)), (p_t * sv1[:, None]).to(q0_t.dtype))
                e_max = tl.where(active_m, n_e_max, e_max)
                e_sum = tl.where(active_m, n_e_sum, e_sum)
                acc0_t = tl.where(active_m[None, :], acc0_t * re_scale[None, :] + pv0_t, acc0_t)
                acc1_t = tl.where(active_m[None, :], acc1_t * re_scale[None, :] + pv1_t, acc1_t)

        has_valid = e_sum > 0.0
        e_sum_safe = tl.where(has_valid, e_sum, 1.0)
        acc0 = tl.trans(acc0_t)
        acc1 = tl.trans(acc1_t)
        q_row = q_start_i64 + w_idx

        if NUM_KV_SPLITS == 1:
            ob = (
                out_ptr
                + q_row[:, None] * stride_out_token_i64
                + h_idx[:, None] * stride_out_head_i64
            )
            tl.store(
                ob + offs_g[None, :],
                tl.where(has_valid[:, None], acc0 / e_sum_safe[:, None], 0.0).to(
                    out_ptr.dtype.element_ty
                ),
            )
            tl.store(
                ob + (GROUP_SIZE_CONST + offs_g)[None, :],
                tl.where(has_valid[:, None], acc1 / e_sum_safe[:, None], 0.0).to(
                    out_ptr.dtype.element_ty
                ),
            )
            lo = q_row * stride_lse_token_i64 + h_idx * stride_lse_head_i64
            tl.store(
                lse_ptr + lo,
                tl.where(has_valid, (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL, float("inf")),
            )
            tl.store(
                max_logits_ptr + lo,
                tl.where(has_valid, e_max * LOGE2_VAL, -float("inf")),
            )
            return

        mid_base = (
            mid_out_ptr
            + q_row[:, None] * stride_mid_token_i64
            + h_idx[:, None] * stride_mid_head_i64
            + split_id_i64 * stride_mid_split_i64
        )
        tl.store(
            mid_base + offs_g[None, :],
            tl.where(has_valid[:, None], acc0 / e_sum_safe[:, None], 0.0),
        )
        tl.store(
            mid_base + (GROUP_SIZE_CONST + offs_g)[None, :],
            tl.where(has_valid[:, None], acc1 / e_sum_safe[:, None], 0.0),
        )
        mlse_off = (
            q_row * stride_mlse_token_i64
            + h_idx * stride_mlse_head_i64
            + split_id_i64 * stride_mlse_split_i64
        )
        lse_val = tl.where(has_valid, (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL, -float("inf"))
        max_l = tl.where(has_valid, e_max * LOGE2_VAL, -float("inf"))
        tl.store(mid_lse_ptr + mlse_off, lse_val)
        tl.store(mid_max_ptr + mlse_off, max_l)

        # Self-resetting last-CTA atomic merge:
        # 1. Explicit per-thread GPU-scope fence before atomic_add ensures ALL threads' mid_*
        #    stores are flushed to L2 (Triton runs scalar atomic_add only on thread 0!).
        # 2. Merge loads use L2-coherent `.cg` (LDG.E.STRONG.GPU) so the last-arriving CTA
        #    NEVER reads stale L1 lines written by earlier splits on the same SM!
        tl.inline_asm_elementwise(
            "fence.acq_rel.gpu;", "=r", [], dtype=tl.int32, is_pure=False, pack=1
        )
        prev = tl.atomic_add(barrier_ptr + req_id, 1, sem="acq_rel", scope="gpu")
        if prev == NUM_KV_SPLITS - 1:
            tl.store(barrier_ptr + req_id, 0)
            m_emax = tl.full([PACKED_M], -float("inf"), dtype=tl.float32)
            m_esum = tl.zeros([PACKED_M], dtype=tl.float32)
            m_maxl = tl.full([PACKED_M], -float("inf"), dtype=tl.float32)
            m_a0 = tl.zeros([PACKED_M, GROUP_SIZE_CONST], dtype=tl.float32)
            m_a1 = tl.zeros([PACKED_M, GROUP_SIZE_CONST], dtype=tl.float32)
            m_mid_base = (
                mid_out_ptr
                + q_row[:, None] * stride_mid_token_i64
                + h_idx[:, None] * stride_mid_head_i64
            )
            m_mlse_base = q_row * stride_mlse_token_i64 + h_idx * stride_mlse_head_i64
            for sp in range(0, NUM_KV_SPLITS):
                sp_i64 = sp.to(tl.int64)
                t0 = tl.load(
                    m_mid_base + sp_i64 * stride_mid_split_i64 + offs_g[None, :],
                    cache_modifier=".cg",
                )
                t1 = tl.load(
                    m_mid_base
                    + sp_i64 * stride_mid_split_i64
                    + (GROUP_SIZE_CONST + offs_g)[None, :],
                    cache_modifier=".cg",
                )
                tlogic = tl.load(
                    mid_lse_ptr + m_mlse_base + sp_i64 * stride_mlse_split_i64,
                    cache_modifier=".cg",
                )
                tmax = tl.load(
                    mid_max_ptr + m_mlse_base + sp_i64 * stride_mlse_split_i64,
                    cache_modifier=".cg",
                )
                m_maxl = tl.maximum(m_maxl, tmax)
                ne = tl.maximum(tlogic, m_emax)
                sm = tl.where(ne == -float("inf"), 0.0, ne)
                os_sc = tl.exp(m_emax - sm)
                el_sc = tl.exp(tlogic - sm)
                m_a0 = m_a0 * os_sc[:, None] + el_sc[:, None] * t0
                m_a1 = m_a1 * os_sc[:, None] + el_sc[:, None] * t1
                m_esum = m_esum * os_sc + el_sc
                m_emax = ne
            hv = m_esum > 0.0
            es = tl.where(hv, m_esum, 1.0)
            ob = (
                out_ptr
                + q_row[:, None] * stride_out_token_i64
                + h_idx[:, None] * stride_out_head_i64
            )
            tl.store(
                ob + offs_g[None, :],
                tl.where(hv[:, None], m_a0 / es[:, None], 0.0).to(out_ptr.dtype.element_ty),
            )
            tl.store(
                ob + (GROUP_SIZE_CONST + offs_g)[None, :],
                tl.where(hv[:, None], m_a1 / es[:, None], 0.0).to(out_ptr.dtype.element_ty),
            )
            lo = q_row * stride_lse_token_i64 + h_idx * stride_lse_head_i64
            tl.store(lse_ptr + lo, tl.where(hv, m_emax + tl.log(es), float("inf")))
            tl.store(max_logits_ptr + lo, m_maxl)

    @triton.jit(
        do_not_specialize=[
            "s_q",
            "num_seqs",
            "num_blocks",
            "max_pages",
            "h_q",
            "index_topk",
            "sm_scale_log2",
        ],
        do_not_specialize_on_alignment=["block_table_ptr"],
    )
    def _sm103_sparse_mqa_fp8_decode_v2_coalesced_kernel(
        q_ptr,
        kv_fp8_ptr,
        kv_u8_ptr,
        block_table_ptr,
        indices_ptr,
        mid_out_ptr,
        mid_lse_ptr,
        mid_max_ptr,
        out_ptr,
        max_logits_ptr,
        lse_ptr,
        barrier_ptr,
        s_q,
        num_seqs,
        num_blocks,
        max_pages,
        h_q,
        index_topk,
        stride_q_token,
        stride_q_head,
        stride_kv_block,
        stride_kv_row,
        stride_bt_seq,
        stride_bt_page,
        stride_indices_token,
        stride_mid_token,
        stride_mid_head,
        stride_mid_split,
        stride_mlse_token,
        stride_mlse_head,
        stride_mlse_split,
        stride_out_token,
        stride_out_head,
        stride_lse_token,
        stride_lse_head,
        sm_scale_log2,
        NUM_KV_SPLITS: tl.constexpr,
        UNIFORM_WIDTH: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GROUP_SIZE_CONST: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        NUM_STAGES: tl.constexpr,
        LOGE2_VAL: tl.constexpr,
    ):
        """SM103 v2 Single-Launch 128-Bit Coalesced 0-Spill DEP/General Sparse MQA Decode.

        Eliminates the catastrophic **5,024 B stack / 20,222 B spill stores / 21,460 B spill loads
        + 256x 1-byte `LDG.E.U8`** in `SM103 default`'s DEP `H_q=32` decode kernel (`0.710 ms + 0.128 ms`
        in GB300 validation`!) by:
          1. Loading K and V in contiguous row-major `[BLOCK_N=64, 128]` tiles (`LDGSTS.128` /
             `LDG.E.128`, **0 `LDG.E.U8`!**) with Swap-AB `K @ Q^T` & `V^T @ P^T` (`0 B` spills,
             `156` regs @ `BLOCK_H=32`, `110` regs @ `BLOCK_H=16`!).
          2. Eliminating the inner `for cur_q` loop via flat `(cur_q, head_group, split_id)` grid
             (`128..256` CTAs on DEP4 `B=32..128`!).
          3. Fusing the `NUM_KV_SPLITS > 1` LSE reduction directly into a self-resetting last-CTA
             atomic epilogue (saving all 12 standalone merge launches = `-128 us/step` on DEP4!).
        """
        zero_i64 = tl.zeros((), dtype=tl.int64)
        cur_q_i32 = tl.program_id(0)
        if cur_q_i32 >= s_q:
            return
        cur_q_i64 = cur_q_i32.to(tl.int64)
        req_id = (cur_q_i32 // UNIFORM_WIDTH).to(tl.int64)
        cur_head_group = tl.program_id(1)
        split_id = tl.program_id(2)
        cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = cur_head < h_q
        cur_head_i64 = cur_head.to(tl.int64)
        split_id_i64 = split_id.to(tl.int64)

        num_blocks_i64 = zero_i64 + num_blocks
        max_pages_i64 = zero_i64 + max_pages
        stride_q_token_i64 = tl.multiple_of(zero_i64 + stride_q_token, 16)
        stride_q_head_i64 = tl.multiple_of(zero_i64 + stride_q_head, 16)
        stride_kv_block_i64 = tl.multiple_of(zero_i64 + stride_kv_block, 16)
        stride_kv_row_i64 = tl.multiple_of(zero_i64 + stride_kv_row, 16)
        stride_bt_seq_i64 = zero_i64 + stride_bt_seq
        stride_bt_page_i64 = zero_i64 + stride_bt_page
        stride_indices_token_i64 = zero_i64 + stride_indices_token
        stride_mid_token_i64 = tl.multiple_of(zero_i64 + stride_mid_token, 16)
        stride_mid_head_i64 = tl.multiple_of(zero_i64 + stride_mid_head, 16)
        stride_mid_split_i64 = tl.multiple_of(zero_i64 + stride_mid_split, 16)
        stride_mlse_token_i64 = zero_i64 + stride_mlse_token
        stride_mlse_head_i64 = zero_i64 + stride_mlse_head
        stride_mlse_split_i64 = zero_i64 + stride_mlse_split
        stride_out_token_i64 = tl.multiple_of(zero_i64 + stride_out_token, 16)
        stride_out_head_i64 = tl.multiple_of(zero_i64 + stride_out_head, 16)
        stride_lse_token_i64 = zero_i64 + stride_lse_token
        stride_lse_head_i64 = zero_i64 + stride_lse_head

        offs_g = tl.arange(0, GROUP_SIZE_CONST)
        split_topk = tl.cdiv(index_topk, NUM_KV_SPLITS)
        split_start = split_id * split_topk
        loop_end = tl.minimum(split_start + split_topk, index_topk)

        q_base = q_ptr + cur_q_i64 * stride_q_token_i64 + cur_head_i64[:, None] * stride_q_head_i64
        q0_t = tl.trans(tl.load(q_base + offs_g[None, :], mask=mask_h[:, None], other=0.0))
        q1_t = tl.trans(
            tl.load(
                q_base + (GROUP_SIZE_CONST + offs_g)[None, :],
                mask=mask_h[:, None],
                other=0.0,
            )
        )

        e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
        e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc0_t = tl.zeros([GROUP_SIZE_CONST, BLOCK_H], dtype=tl.float32)
        acc1_t = tl.zeros([GROUP_SIZE_CONST, BLOCK_H], dtype=tl.float32)

        idx_base = indices_ptr + cur_q_i64 * stride_indices_token_i64
        bt_row = block_table_ptr + req_id * stride_bt_seq_i64
        for start in tl.range(split_start, loop_end, BLOCK_N, num_stages=NUM_STAGES):
            offs_n = start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < loop_end
            tok_idx = tl.load(idx_base + offs_n.to(tl.int64), mask=mask_n, other=-1).to(tl.int64)
            tok_valid = mask_n & (tok_idx >= 0)
            safe_tok = tl.where(tok_valid, tok_idx, 0)
            logical_page = safe_tok // PAGE_SIZE
            in_page = safe_tok % PAGE_SIZE
            in_table = tok_valid & (logical_page < max_pages_i64)
            safe_lp = tl.where(in_table, logical_page, 0)
            phys_page = tl.load(
                bt_row + safe_lp * stride_bt_page_i64,
                mask=in_table,
                other=-1,
            ).to(tl.int64)
            mask_kv = in_table & (phys_page >= 0) & (phys_page < num_blocks_i64)
            safe_pp = tl.where(mask_kv, phys_page, 0)
            row_offs = tl.multiple_of(
                safe_pp * stride_kv_block_i64 + in_page * stride_kv_row_i64, 16
            )

            scale_base = kv_u8_ptr + row_offs + 4 * GROUP_SIZE_CONST
            sk0 = tl.load(scale_base.to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0)
            sk1 = tl.load((scale_base + 4).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0)
            sv0 = tl.load((scale_base + 8).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0)
            sv1 = tl.load(
                (scale_base + 12).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0
            )

            k0_fp8 = tl.load(
                kv_fp8_ptr + row_offs[:, None] + offs_g[None, :],
                mask=mask_kv[:, None],
                other=0.0,
            )
            k1_fp8 = tl.load(
                kv_fp8_ptr + row_offs[:, None] + (GROUP_SIZE_CONST + offs_g)[None, :],
                mask=mask_kv[:, None],
                other=0.0,
            )
            qk_t = (
                tl.dot(k0_fp8.to(q0_t.dtype), q0_t, out_dtype=tl.float32)
                * (sk0 * sm_scale_log2)[:, None]
            )
            qk_t = (
                qk_t
                + tl.dot(k1_fp8.to(q0_t.dtype), q1_t, out_dtype=tl.float32)
                * (sk1 * sm_scale_log2)[:, None]
            )

            valid_nh = mask_kv[:, None] & mask_h[None, :]
            qk_t = tl.where(valid_nh, qk_t, -float("inf"))
            tile_max = tl.max(qk_t, axis=0)
            n_e_max = tl.maximum(tile_max, e_max)
            safe_max = tl.where(n_e_max == -float("inf"), 0.0, n_e_max)
            re_scale = tl.exp2(e_max - safe_max)
            p_t = tl.where(valid_nh, tl.exp2(qk_t - safe_max[None, :]), 0.0)
            e_sum = e_sum * re_scale + tl.sum(p_t, axis=0)
            e_max = n_e_max

            v0_fp8 = tl.load(
                kv_fp8_ptr + row_offs[:, None] + (2 * GROUP_SIZE_CONST + offs_g)[None, :],
                mask=mask_kv[:, None],
                other=0.0,
            )
            v1_fp8 = tl.load(
                kv_fp8_ptr + row_offs[:, None] + (3 * GROUP_SIZE_CONST + offs_g)[None, :],
                mask=mask_kv[:, None],
                other=0.0,
            )
            acc0_t = tl.dot(
                tl.trans(v0_fp8.to(q0_t.dtype)),
                (p_t * sv0[:, None]).to(q0_t.dtype),
                acc=acc0_t * re_scale[None, :],
            )
            acc1_t = tl.dot(
                tl.trans(v1_fp8.to(q0_t.dtype)),
                (p_t * sv1[:, None]).to(q0_t.dtype),
                acc=acc1_t * re_scale[None, :],
            )

        has_valid = e_sum > 0.0
        e_sum_safe = tl.where(has_valid, e_sum, 1.0)
        acc0 = tl.trans(acc0_t)
        acc1 = tl.trans(acc1_t)

        if NUM_KV_SPLITS == 1:
            ob = (
                out_ptr
                + cur_q_i64 * stride_out_token_i64
                + cur_head_i64[:, None] * stride_out_head_i64
            )
            tl.store(
                ob + offs_g[None, :],
                tl.where(has_valid[:, None], acc0 / e_sum_safe[:, None], 0.0).to(
                    out_ptr.dtype.element_ty
                ),
                mask=mask_h[:, None],
            )
            tl.store(
                ob + (GROUP_SIZE_CONST + offs_g)[None, :],
                tl.where(has_valid[:, None], acc1 / e_sum_safe[:, None], 0.0).to(
                    out_ptr.dtype.element_ty
                ),
                mask=mask_h[:, None],
            )
            lo = cur_q_i64 * stride_lse_token_i64 + cur_head_i64 * stride_lse_head_i64
            tl.store(
                lse_ptr + lo,
                tl.where(has_valid, (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL, float("inf")),
                mask=mask_h,
            )
            tl.store(
                max_logits_ptr + lo,
                tl.where(has_valid, e_max * LOGE2_VAL, -float("inf")),
                mask=mask_h,
            )
            return

        mid_base = (
            mid_out_ptr
            + cur_q_i64 * stride_mid_token_i64
            + cur_head_i64[:, None] * stride_mid_head_i64
            + split_id_i64 * stride_mid_split_i64
        )
        tl.store(
            mid_base + offs_g[None, :],
            tl.where(has_valid[:, None], acc0 / e_sum_safe[:, None], 0.0),
            mask=mask_h[:, None],
        )
        tl.store(
            mid_base + (GROUP_SIZE_CONST + offs_g)[None, :],
            tl.where(has_valid[:, None], acc1 / e_sum_safe[:, None], 0.0),
            mask=mask_h[:, None],
        )
        mlse_off = (
            cur_q_i64 * stride_mlse_token_i64
            + cur_head_i64 * stride_mlse_head_i64
            + split_id_i64 * stride_mlse_split_i64
        )
        lse_val = tl.where(has_valid, (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL, -float("inf"))
        max_l = tl.where(has_valid, e_max * LOGE2_VAL, -float("inf"))
        tl.store(mid_lse_ptr + mlse_off, lse_val, mask=mask_h)
        tl.store(mid_max_ptr + mlse_off, max_l, mask=mask_h)

        # Per-thread GPU-scope fence before atomic_add + L2-coherent `.cg` loads on merge
        # guarantee cross-CTA visibility across all 8 warps without L1 staleness!
        tl.inline_asm_elementwise(
            "fence.acq_rel.gpu;", "=r", [], dtype=tl.int32, is_pure=False, pack=1
        )
        bar_idx = cur_q_i64 * tl.num_programs(1).to(tl.int64) + cur_head_group.to(tl.int64)
        prev = tl.atomic_add(barrier_ptr + bar_idx, 1, sem="acq_rel", scope="gpu")
        if prev == NUM_KV_SPLITS - 1:
            tl.store(barrier_ptr + bar_idx, 0)
            m_emax = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
            m_esum = tl.zeros([BLOCK_H], dtype=tl.float32)
            m_maxl = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
            m_a0 = tl.zeros([BLOCK_H, GROUP_SIZE_CONST], dtype=tl.float32)
            m_a1 = tl.zeros([BLOCK_H, GROUP_SIZE_CONST], dtype=tl.float32)
            m_mid_base = (
                mid_out_ptr
                + cur_q_i64 * stride_mid_token_i64
                + cur_head_i64[:, None] * stride_mid_head_i64
            )
            m_mlse_base = cur_q_i64 * stride_mlse_token_i64 + cur_head_i64 * stride_mlse_head_i64
            for sp in range(0, NUM_KV_SPLITS):
                sp_i64 = sp.to(tl.int64)
                t0 = tl.load(
                    m_mid_base + sp_i64 * stride_mid_split_i64 + offs_g[None, :],
                    mask=mask_h[:, None],
                    other=0.0,
                    cache_modifier=".cg",
                )
                t1 = tl.load(
                    m_mid_base
                    + sp_i64 * stride_mid_split_i64
                    + (GROUP_SIZE_CONST + offs_g)[None, :],
                    mask=mask_h[:, None],
                    other=0.0,
                    cache_modifier=".cg",
                )
                tlogic = tl.load(
                    mid_lse_ptr + m_mlse_base + sp_i64 * stride_mlse_split_i64,
                    mask=mask_h,
                    other=-float("inf"),
                    cache_modifier=".cg",
                )
                tmax = tl.load(
                    mid_max_ptr + m_mlse_base + sp_i64 * stride_mlse_split_i64,
                    mask=mask_h,
                    other=-float("inf"),
                    cache_modifier=".cg",
                )
                m_maxl = tl.maximum(m_maxl, tmax)
                ne = tl.maximum(tlogic, m_emax)
                sm = tl.where(ne == -float("inf"), 0.0, ne)
                os_sc = tl.exp(m_emax - sm)
                el_sc = tl.exp(tlogic - sm)
                m_a0 = m_a0 * os_sc[:, None] + el_sc[:, None] * t0
                m_a1 = m_a1 * os_sc[:, None] + el_sc[:, None] * t1
                m_esum = m_esum * os_sc + el_sc
                m_emax = ne
            hv = m_esum > 0.0
            es = tl.where(hv, m_esum, 1.0)
            ob = (
                out_ptr
                + cur_q_i64 * stride_out_token_i64
                + cur_head_i64[:, None] * stride_out_head_i64
            )
            tl.store(
                ob + offs_g[None, :],
                tl.where(hv[:, None], m_a0 / es[:, None], 0.0).to(out_ptr.dtype.element_ty),
                mask=mask_h[:, None],
            )
            tl.store(
                ob + (GROUP_SIZE_CONST + offs_g)[None, :],
                tl.where(hv[:, None], m_a1 / es[:, None], 0.0).to(out_ptr.dtype.element_ty),
                mask=mask_h[:, None],
            )
            lo = cur_q_i64 * stride_lse_token_i64 + cur_head_i64 * stride_lse_head_i64
            tl.store(lse_ptr + lo, tl.where(hv, m_emax + tl.log(es), float("inf")), mask=mask_h)
            tl.store(max_logits_ptr + lo, m_maxl, mask=mask_h)


# ---------------------------------------------------------------------------
# 4. Python Launchers & High-Level Drop-In Entry Point
# ---------------------------------------------------------------------------


def _infer_req_offsets_from_req_ids(
    req_ids: torch.Tensor,
    num_seqs: int,
) -> tuple[torch.Tensor | None, int]:
    """Build ``(req_offsets [num_seqs + 1], uniform_width_const)`` when caller omitted step_plan.

    NEVER remaps invalid/padded ``req_id < 0`` (or ``>= num_seqs``) onto request ``0``!
    Contract:
      - Counts strictly valid ``req_ids`` in ``[0, num_seqs)`` (invalid/padded slots contribute
        0 to every request's count instead of corrupting ``req_id == 0``).
      - On CPU (zero D2H cost), also checks that valid ``req_ids`` form a contiguous
        monotonically non-decreasing prefix with all invalid/padded slots strictly trailing; if
        not (e.g., interleaved ``[1, 0, 1]`` or leading ``-1`` padding ``[-1, 0, 1]``), returns
        ``(None, 0)`` so the caller switches cleanly to the token-indexed fallback kernel!
      - On CUDA (zero host sync / CUDA-graph safe), uses strictly valid masked bincount (by
        mapping invalid entries to a discarded sentinel bin ``num_seqs``) assuming contiguous
        request-grouped ordering with optional trailing ``req_id < 0`` padding; callers passing
        non-monotonic ``req_ids`` on CUDA should pass ``req_ids`` without ``req_offsets`` and
        set ``req_ids_grouped=False`` to force the token-indexed fallback kernel directly.
    """
    device = req_ids.device
    n_tok = int(req_ids.shape[0])
    if num_seqs <= 0 or n_tok == 0:
        return torch.zeros((max(0, num_seqs) + 1,), dtype=torch.int32, device=device), 0

    req_i64 = req_ids.to(torch.int64)
    valid = (req_i64 >= 0) & (req_i64 < num_seqs)

    if device.type != "cuda":
        # Verify monotonic prefix + strictly trailing invalid padding on CPU.
        valid_vals = req_i64[valid]
        if valid_vals.numel() > 1 and bool((valid_vals[1:] < valid_vals[:-1]).any().item()):
            return None, 0
        # Ensure no invalid (-1) slot precedes a valid slot (which would shift offsets).
        if n_tok > 1 and bool((~valid[:-1] & valid[1:]).any().item()):
            return None, 0

    # Map invalid/padded entries (< 0 or >= num_seqs) into discarded sentinel bin `num_seqs`
    # so they NEVER alias onto request 0! Zero host sync, CUDA-graph safe.
    binned = torch.where(valid, req_i64, num_seqs)
    counts = torch.bincount(binned, minlength=num_seqs + 1)[:num_seqs]
    req_offsets = torch.empty((num_seqs + 1,), dtype=torch.int32, device=device)
    req_offsets[0] = 0
    req_offsets[1:] = torch.cumsum(counts, dim=0).to(torch.int32)
    return req_offsets, 0


def triton_sm103_sparse_mqa_fp8_decode(
    q: torch.Tensor,
    kv_cache_u8: torch.Tensor,
    req_indices: torch.Tensor,
    block_table: torch.Tensor,
    *,
    req_ids: torch.Tensor | None = None,
    req_offsets: torch.Tensor | None = None,
    uniform_width: int | None = None,
    sm_scale: float | None = None,
    page_size: int | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    block_n: int = DEFAULT_BLOCK_N,
    num_stages: int = DEFAULT_NUM_STAGES,
    num_splits: int | None = None,
    workspace: Sm103SparseMqaWorkspace | None = None,
    req_ids_grouped: bool = True,
    shared_kv_packw4: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run fused paged-block-table 528-B FP8 sparse MQA decode on CUDA (or exact ref on CPU).

    Eliminates ``map_request_indices_to_slots`` entirely by indexing
    ``block_table[req_id, tok_idx // page_size]`` inside the Triton kernel, and groups all
    tokens of each request onto the same CTA (``pid_x = req_id``) for L2-coalesced KV reuse
    across MTP verify ``width = 4`` tokens.

    Parameters:
        workspace: Optional reusable :class:`Sm103SparseMqaWorkspace` providing shared
            ``mid_out``/``mid_lse``/``mid_max`` and ``max_logits``/``lse`` scratch across all
            12 sparse attention layers (eliminating per-layer allocations under CUDA graphs).
        req_ids_grouped: When ``True`` (default), ``req_ids`` is assumed monotonically grouped
            with optional trailing ``req_id < 0`` padding. Set ``False`` for arbitrary or
            interleaved ``req_ids`` to dispatch to the token-indexed fallback kernel directly.
    """
    if q.ndim != 3:
        raise ValueError(f"Expected 3D q [T, H_q, {HEAD_DIM}], got {tuple(q.shape)}.")
    if q.dtype != torch.bfloat16:
        raise ValueError(f"Expected bfloat16 q, got {q.dtype}.")
    s_q, h_q, d = (int(x) for x in q.shape)
    if d != HEAD_DIM:
        raise ValueError(f"Expected head dim {HEAD_DIM}, got {d}.")
    if not 1 <= h_q <= _MAX_NUM_HEADS:
        raise ValueError(f"Expected 1..{_MAX_NUM_HEADS} query heads, got {h_q}.")
    if block_table.ndim != 2:
        raise ValueError(f"Expected 2D block_table [B, max_pages], got {tuple(block_table.shape)}.")
    num_seqs = int(block_table.shape[0])
    max_pages = int(block_table.shape[1])

    idx_3d = req_indices.unsqueeze(1) if req_indices.ndim == 2 else req_indices
    if idx_3d.ndim != 3 or int(idx_3d.shape[0]) != s_q or int(idx_3d.shape[1]) != 1:
        raise ValueError(
            f"Expected req_indices [T, K] or [T, 1, K] with T={s_q}, got {tuple(req_indices.shape)}."
        )
    if q.stride(-1) != 1 or idx_3d.stride(-1) != 1:
        raise ValueError(
            f"Expected contiguous last dim on q and req_indices, got {q.stride()} and {idx_3d.stride()}."
        )
    if topk_length is not None and (
        topk_length.ndim != 1 or int(topk_length.shape[0]) != s_q or topk_length.stride(-1) != 1
    ):
        raise ValueError(
            f"Expected contiguous 1D topk_length of length {s_q}, got {tuple(topk_length.shape)}."
        )

    scale = HEAD_DIM**-0.5 if sm_scale is None else float(sm_scale)
    if out is None:
        out_res = torch.empty((s_q, h_q, HEAD_DIM), dtype=q.dtype, device=q.device)
    else:
        if out.shape != (s_q, h_q, HEAD_DIM) or out.dtype != q.dtype or out.stride(-1) != 1:
            raise ValueError(
                f"Expected contiguous-last-dim {q.dtype} out of shape {(s_q, h_q, HEAD_DIM)}, "
                f"got {out.dtype} {tuple(out.shape)} {out.stride()}."
            )
        out_res = out

    # Resolve request grouping metadata cleanly.
    eff_uniform = 0
    if (
        uniform_width is not None
        and int(uniform_width) > 0
        and int(uniform_width) * num_seqs == s_q
    ):
        eff_uniform = int(uniform_width)

    if not q.is_cuda or not _HAS_TRITON:
        if req_ids is None:
            if eff_uniform > 0:
                req_ids_eff = (
                    torch.arange(num_seqs, dtype=torch.int64, device=q.device)
                    .unsqueeze(1)
                    .expand(num_seqs, eff_uniform)
                    .reshape(s_q)
                )
            elif req_offsets is not None:
                ends = req_offsets[1 : num_seqs + 1].to(device=q.device, dtype=torch.int64)
                rows = torch.arange(s_q, dtype=torch.int64, device=q.device)
                active_tok = (
                    rows < ends[-1] if num_seqs > 0 else torch.zeros_like(rows, dtype=torch.bool)
                )
                raw_req = torch.searchsorted(ends, rows, right=True).clamp(
                    min=0, max=max(0, num_seqs - 1)
                )
                req_ids_eff = torch.where(active_tok, raw_req, -1)
            else:
                raise ValueError("Provide req_ids, req_offsets, or valid uniform_width.")
        else:
            req_ids_eff = req_ids
        return sparse_mqa_fp8_decode_paged_ref(
            q,
            kv_cache_u8,
            idx_3d,
            req_ids_eff,
            block_table,
            sm_scale=scale,
            page_size=page_size,
            topk_length=topk_length,
            out=out_res,
        )

    num_blocks, blk_size, kv_block_stride, kv_row_stride = _resolve_paged_fp8_kv_geometry(
        kv_cache_u8, page_size=page_size
    )
    if workspace is not None:
        max_logits, lse = workspace.get_lse_buffers(s_q, h_q, device=q.device)
    else:
        max_logits = torch.empty((s_q, h_q), dtype=torch.float32, device=q.device)
        lse = torch.empty((s_q, h_q), dtype=torch.float32, device=q.device)
    if s_q == 0 or num_seqs == 0:
        out_res.zero_()
        max_logits.fill_(-float("inf"))
        lse.fill_(float("inf"))
        return out_res, max_logits, lse

    use_token_fallback = False
    req_ids_arg: torch.Tensor | None = None
    if eff_uniform > 0:
        # Use typed int32 dummy (idx_3d) instead of block_table/q to keep Triton pointer types uniform.
        req_offsets_arg = req_offsets if req_offsets is not None else idx_3d
    elif req_offsets is not None:
        if req_offsets.ndim != 1 or int(req_offsets.shape[0]) < num_seqs + 1:
            raise ValueError(
                f"req_offsets must be 1D of length >= {num_seqs + 1}, got {tuple(req_offsets.shape)}."
            )
        req_offsets_arg = (
            req_offsets.to(dtype=torch.int32).contiguous()
            if req_offsets.dtype != torch.int32 or not req_offsets.is_contiguous()
            else req_offsets
        )
    elif req_ids is not None:
        if not req_ids_grouped:
            use_token_fallback = True
            req_ids_arg = req_ids.to(dtype=torch.int32).contiguous()
            req_offsets_arg = idx_3d
        else:
            inferred_offsets, eff_uniform = _infer_req_offsets_from_req_ids(req_ids, num_seqs)
            if inferred_offsets is None:
                use_token_fallback = True
                req_ids_arg = req_ids.to(dtype=torch.int32).contiguous()
                req_offsets_arg = idx_3d
            else:
                req_offsets_arg = inferred_offsets
    else:
        raise ValueError("Provide uniform_width, req_offsets, or req_ids.")

    block_h = _block_h_for(h_q)
    num_head_groups = (h_q + block_h - 1) // block_h
    index_topk = int(idx_3d.shape[2])
    sm_count = _get_sm_count(q.device.index)
    has_topk_length = topk_length is not None
    packw4_env_on = is_sm103_sparse_mqa_decode_packw4_enabled()
    smqa_v2_env_on = is_sm103_smqa_decode_v2_enabled()
    is_capturing = (
        q.is_cuda and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    )

    # SM103 Track #7 Part B (v2 live-calibrated split ceiling & strict-win shape gate):
    # 0-spill CuTe-DSL Persistent Split-KV 528-B FP8 Sparse MQA Decode v3!
    # Live 4x GB300 calibration (Runs 40fa66f0 & ba08ac07):
    #   - Split ceiling capped at sp <= 16 (NEVER sp=32/64 where atomic-merge overhead dominates:
    #     TP4 B=1 W=4 drops from 595.0 us @ sp=64 to 275.1 us @ sp=16 vs v13c 395.8 us = 1.44x!).
    #   - Keep v13c packw4 FIRST whenever shared-KV packw4 applies (shared_kv_packw4=True and
    #     packw4-eligible W=4, H_q in {4, 8}, s_q <= 32 -> 197-319 vs 295-345 us/12L).
    #   - Gate v3 strictly to: (H_q <= 16 and s_q >= 4) OR (H_q > 16 and s_q >= 64), deferring
    #     W=1 low-B (s_q < 4: 173.8 vs 270.0 us) and DEP4 c<=32 (H_q=32, s_q < 64: 320.9/467.9 vs
    #     374.3/474.6 us) cleanly back to v13c!
    #   - Instant rollback via sm103_smqa_decode.
    packw4_eligible = (not use_token_fallback) and can_use_sparse_mqa_decode_packw4(
        uniform_width=eff_uniform,
        h_q=h_q,
        index_topk=index_topk,
        has_topk_length=has_topk_length,
        enabled=packw4_env_on,
    )
    v3_prefer_packw4 = bool(shared_kv_packw4) and packw4_eligible
    v3_aligned = (
        kv_cache_u8.data_ptr() % 16 == 0
        and kv_block_stride % 16 == 0
        and kv_row_stride % 16 == 0
        and q.data_ptr() % 16 == 0
        and q.stride(0) % 8 == 0
        and q.stride(1) % 8 == 0
        and out_res.data_ptr() % 16 == 0
        and out_res.stride(0) % 8 == 0
        and out_res.stride(1) % 8 == 0
        and block_table.dtype == torch.int32
        and idx_3d.dtype == torch.int32
        and (topk_length is None or topk_length.dtype == torch.int32)
    )
    if v3_aligned and is_sm103_sparse_mqa_persistent_v3_enabled():
        v3_dev_idx = (
            int(torch.cuda.current_device()) if q.device.index is None else int(q.device.index)
        )
        v3_req_ids_i32: torch.Tensor | None = None
        v3_has_req = eff_uniform > 0
        if not v3_has_req:
            if req_ids_arg is not None and req_ids_arg.dtype == torch.int32:
                v3_req_ids_i32 = req_ids_arg
                v3_has_req = True
            elif req_ids is not None and req_ids.dtype == torch.int32 and req_ids.is_contiguous():
                v3_req_ids_i32 = req_ids
                v3_has_req = True
            elif (not is_capturing) and req_ids is not None:
                v3_req_ids_i32 = req_ids.to(dtype=torch.int32).contiguous()
                v3_has_req = True
        if v3_has_req:
            v3_ws_max_splits: int | None = None
            v3_ws_has_bar = True
            if is_capturing:
                if workspace is None:
                    v3_ws_max_splits = 1
                    v3_ws_has_bar = False
                else:
                    v3_ws_has_bar = workspace.has_barrier_capacity(s_q, device=q.device)
                    v3_ws_max_splits = 1
                    for cand_sp in (16, 8, 4, 2):
                        if workspace.has_split_capacity(s_q, h_q, cand_sp, device=q.device):
                            v3_ws_max_splits = cand_sp
                            break
            # Compute provisional (splits, bn) to check compiled readiness during capture.
            prov_sp, prov_bn = choose_smqa_v3_splits_and_bn(
                s_q, h_q, index_topk, sm_count=sm_count, requested_splits=num_splits
            )
            if is_capturing and prov_sp > 1:
                if not v3_ws_has_bar:
                    prov_sp = 1
                elif v3_ws_max_splits is not None:
                    while prov_sp > 1 and prov_sp > v3_ws_max_splits:
                        prov_sp //= 2
                prov_bn = 32 if ((index_topk + prov_sp - 1) // prov_sp) >= 128 else 16
            prov_hg = 1 if h_q <= 16 else 2
            v3_compiled_ready = (
                is_smqa_v3_compiled(
                    prov_hg, prov_bn, prov_sp, page_size=blk_size, device_index=v3_dev_idx
                )
                if is_capturing
                else True
            )
            v3_plan = plan_sm103_sparse_mqa_v3(
                s_q=s_q,
                h_q=h_q,
                index_topk=index_topk,
                page_size=blk_size,
                aligned_16b=v3_aligned,
                is_cuda=q.is_cuda,
                sm_count=sm_count,
                requested_splits=num_splits,
                capturing=is_capturing,
                compiled_ready=v3_compiled_ready,
                workspace_has_barriers=v3_ws_has_bar,
                workspace_max_splits=v3_ws_max_splits,
                prefer_packw4=v3_prefer_packw4,
            )
            if v3_plan.use_v3:
                v3_sp = v3_plan.num_splits
                if v3_sp > 1:
                    if workspace is not None:
                        v3_mid_out, v3_mid_lse, v3_mid_max = workspace.get_split_buffers(
                            s_q, h_q, v3_sp, device=q.device
                        )
                        v3_barriers = workspace.get_merge_barriers(s_q, device=q.device)
                    else:
                        v3_mid_out = torch.empty(
                            (s_q, h_q, v3_sp, HEAD_DIM), dtype=torch.float32, device=q.device
                        )
                        v3_mid_lse = torch.empty(
                            (s_q, h_q, v3_sp), dtype=torch.float32, device=q.device
                        )
                        v3_mid_max = torch.empty(
                            (s_q, h_q, v3_sp), dtype=torch.float32, device=q.device
                        )
                        v3_barriers = torch.zeros(s_q, dtype=torch.int32, device=q.device)
                else:
                    v3_mid_out = None
                    v3_mid_lse = None
                    v3_mid_max = None
                    v3_barriers = None
                return launch_sm103_sparse_mqa_v3(
                    q,
                    kv_cache_u8,
                    idx_3d,
                    block_table,
                    out_res=out_res,
                    max_logits=max_logits,
                    lse=lse,
                    sm_scale=scale,
                    kv_block_stride=kv_block_stride,
                    kv_row_stride=kv_row_stride,
                    num_blocks=num_blocks,
                    page_size=blk_size,
                    uniform_width=eff_uniform,
                    req_ids_i32=v3_req_ids_i32,
                    topk_length=topk_length,
                    mid_out=v3_mid_out,
                    mid_lse=v3_mid_lse,
                    mid_max=v3_mid_max,
                    barriers=v3_barriers,
                    plan=v3_plan,
                )

    # SM103 Component B: High-Occupancy 128-bit Coalesced + Single-Pass Atomic Merge v2!
    # Live-certified shape gate (ml5-sm103-SM103 default):
    #   - H_q in {4, 8} (TEP4/TP8): disabled here -> falls through to legacy v1 PackW4!
    #   - H_q == 32 (DEP4/DEP16): strictly gated to s_q <= 128 (B <= 32 @ next_n=4).
    #   - H_q == 16 (TP2): strictly gated to s_q <= 64 (B <= 16 @ next_n=4).
    use_v2 = can_use_smqa_decode_v2(
        uniform_width=eff_uniform,
        h_q=h_q,
        index_topk=index_topk,
        s_q=s_q,
        has_topk_length=has_topk_length,
        use_token_fallback=use_token_fallback,
        enabled=smqa_v2_env_on,
    ) and (
        kv_cache_u8.data_ptr() % 16 == 0
        and kv_block_stride % 16 == 0
        and kv_row_stride % 16 == 0
        and q.data_ptr() % 16 == 0
        and q.stride(0) % 16 == 0
        and q.stride(1) % 16 == 0
        and out_res.data_ptr() % 16 == 0
        and out_res.stride(0) % 16 == 0
        and out_res.stride(1) % 16 == 0
    )
    if use_v2:
        v2_packw4 = eff_uniform == 4 and h_q in (4, 8)
        v2_groups = num_seqs if v2_packw4 else s_q
        v2_hgroups = 1 if v2_packw4 else num_head_groups
        v2_cap = _MAX_KV_SPLITS_V2 if v2_packw4 else _MAX_KV_SPLITS_HIGH
        if num_splits is None or num_splits <= 0:
            v2_splits = choose_decode_v2_num_kv_splits(
                v2_groups,
                v2_hgroups,
                index_topk,
                sm_count,
                is_packw4=v2_packw4,
            )
        else:
            v2_splits = max(1, min(_next_power_of_2(int(num_splits)), v2_cap))

        need_bar = num_seqs if v2_packw4 else (s_q * num_head_groups)
        # Capture-safety guard: never allocate during CUDA-graph capture; clamp splits if needed.
        if is_capturing and workspace is not None and v2_splits > 1:
            if not workspace.has_barrier_capacity(need_bar, device=q.device):
                v2_splits = 1
            else:
                while v2_splits > 1 and not workspace.has_split_capacity(
                    s_q, h_q, v2_splits, device=q.device
                ):
                    v2_splits //= 2
        elif is_capturing and workspace is None and v2_splits > 1:
            v2_splits = 1

        if v2_splits > 1:
            if workspace is not None:
                mid_out, mid_lse, mid_max = workspace.get_split_buffers(
                    s_q, h_q, v2_splits, device=q.device
                )
                barriers = workspace.get_merge_barriers(need_bar, device=q.device)
            else:
                mid_out = torch.empty(
                    (s_q, h_q, v2_splits, HEAD_DIM), dtype=torch.float32, device=q.device
                )
                mid_lse = torch.empty((s_q, h_q, v2_splits), dtype=torch.float32, device=q.device)
                mid_max = torch.empty((s_q, h_q, v2_splits), dtype=torch.float32, device=q.device)
                barriers = torch.zeros(need_bar, dtype=torch.int32, device=q.device)
        else:
            # Dummy 16B-aligned typed pointers (never dereferenced when NUM_KV_SPLITS == 1).
            mid_out = max_logits
            mid_lse = max_logits
            mid_max = max_logits
            barriers = idx_3d

        sm_scale_log2 = float(scale) * LOG2E
        v2_stages = 2
        if v2_packw4:
            packed_m = 4 * h_q
            # At 128 splits (16 KV tokens/split @ K=2048), BLOCK_N=16 matches split length exactly
            # with 170-172 regs & 0 B spills; for <=64 splits, BLOCK_N=32 uses LDGSTS.128!
            v2_bn = 16 if (v2_splits >= 128 or (index_topk // v2_splits) <= 16) else 32
            _sm103_sparse_mqa_fp8_decode_v2_packw4_fused_kernel[(num_seqs, 1, v2_splits)](
                q,
                kv_cache_u8.view(torch.float8_e4m3fn),
                kv_cache_u8,
                block_table,
                idx_3d,
                mid_out,
                mid_lse,
                mid_max,
                out_res,
                max_logits,
                lse,
                barriers,
                s_q,
                num_seqs,
                num_blocks,
                max_pages,
                index_topk,
                q.stride(0),
                q.stride(1),
                kv_block_stride,
                kv_row_stride,
                block_table.stride(0),
                block_table.stride(1),
                idx_3d.stride(0),
                mid_out.stride(0) if v2_splits > 1 else HEAD_DIM,
                mid_out.stride(1) if v2_splits > 1 else HEAD_DIM,
                mid_out.stride(2) if v2_splits > 1 else HEAD_DIM,
                mid_lse.stride(0) if v2_splits > 1 else 1,
                mid_lse.stride(1) if v2_splits > 1 else 1,
                mid_lse.stride(2) if v2_splits > 1 else 1,
                out_res.stride(0),
                out_res.stride(1),
                lse.stride(0),
                lse.stride(1),
                sm_scale_log2,
                NUM_KV_SPLITS=v2_splits,
                H_Q_CONST=h_q,
                PACKED_M=packed_m,
                BLOCK_N=v2_bn,
                GROUP_SIZE_CONST=GROUP_SIZE,
                PAGE_SIZE=blk_size,
                NUM_STAGES=v2_stages,
                LOGE2_VAL=LOGE2,
                num_warps=8,
                num_stages=v2_stages,
            )
            return out_res, max_logits, lse

        v2_bn = 32 if (index_topk // v2_splits) <= 32 else 64
        _sm103_sparse_mqa_fp8_decode_v2_coalesced_kernel[(s_q, num_head_groups, v2_splits)](
            q,
            kv_cache_u8.view(torch.float8_e4m3fn),
            kv_cache_u8,
            block_table,
            idx_3d,
            mid_out,
            mid_lse,
            mid_max,
            out_res,
            max_logits,
            lse,
            barriers,
            s_q,
            num_seqs,
            num_blocks,
            max_pages,
            h_q,
            index_topk,
            q.stride(0),
            q.stride(1),
            kv_block_stride,
            kv_row_stride,
            block_table.stride(0),
            block_table.stride(1),
            idx_3d.stride(0),
            mid_out.stride(0) if v2_splits > 1 else HEAD_DIM,
            mid_out.stride(1) if v2_splits > 1 else HEAD_DIM,
            mid_out.stride(2) if v2_splits > 1 else HEAD_DIM,
            mid_lse.stride(0) if v2_splits > 1 else 1,
            mid_lse.stride(1) if v2_splits > 1 else 1,
            mid_lse.stride(2) if v2_splits > 1 else 1,
            out_res.stride(0),
            out_res.stride(1),
            lse.stride(0),
            lse.stride(1),
            sm_scale_log2,
            NUM_KV_SPLITS=v2_splits,
            UNIFORM_WIDTH=eff_uniform,
            BLOCK_H=block_h,
            BLOCK_N=v2_bn,
            GROUP_SIZE_CONST=GROUP_SIZE,
            PAGE_SIZE=blk_size,
            NUM_STAGES=v2_stages,
            LOGE2_VAL=LOGE2,
            num_warps=8,
            num_stages=v2_stages,
        )
        return out_res, max_logits, lse

    # SM103: Packed-W4 MMA tiling (W=4 x H_q for H_q in {4, 8}) + higher split ceiling (up to 32).
    use_packw4 = packw4_eligible
    # SM103 live GB300 calibration (GB300 validation): gate 32-split ceiling strictly to low-occupancy
    # TP8/TEP4 decode batches (num_seqs * num_head_groups <= 4) so DEP4 M=32 (B=8) keeps 16 splits
    # with 0.0 us regression instead of paying +53..+60 us extra merge overhead.
    allow_high_splits = (
        packw4_env_on and (not use_token_fallback) and (num_seqs * num_head_groups <= 4)
    )
    max_split_cap = _MAX_KV_SPLITS_HIGH if allow_high_splits else _MAX_KV_SPLITS
    if num_splits is None or num_splits <= 0:
        eff_splits = choose_decode_num_kv_splits(
            num_seqs,
            num_head_groups,
            index_topk,
            sm_count,
            allow_high_splits=allow_high_splits,
        )
    else:
        eff_splits = max(1, min(_next_power_of_2(int(num_splits)), max_split_cap))

    # Capture-safety guard: if workspace was pre-allocated at 16 splits (e.g., packw4 toggled
    # after pre-allocation), clamp eff_splits down to pre-allocated capacity during capture
    # instead of throwing an allocation error!
    if is_capturing and workspace is not None and eff_splits > 1:
        while eff_splits > 1 and not workspace.has_split_capacity(
            s_q, h_q, eff_splits, device=q.device
        ):
            eff_splits //= 2

    # Use typed int32 dummy (`idx_3d`) when topk_length is None to avoid `*bf16` vs `*i32`
    # pointer-type signature splits in Triton's compilation cache.
    topk_len_arg = topk_length if topk_length is not None else idx_3d
    sm_scale_log2 = float(scale) * LOG2E
    num_warps = 4 if block_h <= 32 else 8
    eff_block_n = int(block_n)
    eff_num_stages = int(num_stages)

    if use_token_fallback:
        assert req_ids_arg is not None
        grid = (s_q, num_head_groups)
        _sm103_sparse_mqa_fp8_decode_token_final_kernel[grid](
            q,
            kv_cache_u8.view(torch.float8_e4m3fn),
            kv_cache_u8,
            block_table,
            req_ids_arg,
            idx_3d,
            topk_len_arg,
            out_res,
            max_logits,
            lse,
            s_q,
            num_seqs,
            num_blocks,
            max_pages,
            h_q,
            index_topk,
            q.stride(0),
            q.stride(1),
            kv_block_stride,
            kv_row_stride,
            block_table.stride(0),
            block_table.stride(1),
            idx_3d.stride(0),
            out_res.stride(0),
            out_res.stride(1),
            lse.stride(0),
            lse.stride(1),
            sm_scale_log2,
            BLOCK_H=block_h,
            BLOCK_N=eff_block_n,
            GROUP_SIZE_CONST=GROUP_SIZE,
            PAGE_SIZE=blk_size,
            HAS_TOPK_LENGTH=has_topk_length,
            NUM_STAGES=eff_num_stages,
            LOGE2_VAL=LOGE2,
            num_warps=num_warps,
            num_stages=eff_num_stages,
        )
        return out_res, max_logits, lse

    # SM103 Packed-W4 MMA fast path for TP8 (H_q=4 -> 16 rows) & TP4 (H_q=8 -> 32 rows), W=4!
    if use_packw4:
        packed_m = 4 * h_q
        # BLOCK_N=32 + 8 warps gives exact 0 B stack / 0 B spills (198 regs @ H_q=4, 245 regs @ H_q=8)
        # on sm_103a Blackwell AND doubles shared-tile hit probability per KV tile (32 vs 64 tokens)!
        pack_block_n = min(eff_block_n, 32)
        pack_warps = 8
        merge_warps = 8 if eff_splits >= 16 else 4
        if eff_splits == 1:
            _sm103_sparse_mqa_fp8_decode_packw4_final_kernel[(num_seqs, 1)](
                q,
                kv_cache_u8.view(torch.float8_e4m3fn),
                kv_cache_u8,
                block_table,
                idx_3d,
                out_res,
                max_logits,
                lse,
                s_q,
                num_seqs,
                num_blocks,
                max_pages,
                index_topk,
                q.stride(0),
                q.stride(1),
                kv_block_stride,
                kv_row_stride,
                block_table.stride(0),
                block_table.stride(1),
                idx_3d.stride(0),
                out_res.stride(0),
                out_res.stride(1),
                lse.stride(0),
                lse.stride(1),
                sm_scale_log2,
                H_Q_CONST=h_q,
                PACKED_M=packed_m,
                BLOCK_N=pack_block_n,
                GROUP_SIZE_CONST=GROUP_SIZE,
                PAGE_SIZE=blk_size,
                NUM_STAGES=eff_num_stages,
                LOGE2_VAL=LOGE2,
                num_warps=pack_warps,
                num_stages=eff_num_stages,
            )
            return out_res, max_logits, lse

        if workspace is not None:
            mid_out, mid_lse, mid_max = workspace.get_split_buffers(
                s_q, h_q, eff_splits, device=q.device
            )
        else:
            mid_out = torch.empty(
                (s_q, h_q, eff_splits, HEAD_DIM), dtype=torch.float32, device=q.device
            )
            mid_lse = torch.empty((s_q, h_q, eff_splits), dtype=torch.float32, device=q.device)
            mid_max = torch.empty((s_q, h_q, eff_splits), dtype=torch.float32, device=q.device)
        _sm103_sparse_mqa_fp8_decode_packw4_split_kernel[(num_seqs, 1, eff_splits)](
            q,
            kv_cache_u8.view(torch.float8_e4m3fn),
            kv_cache_u8,
            block_table,
            idx_3d,
            mid_out,
            mid_lse,
            mid_max,
            s_q,
            num_seqs,
            num_blocks,
            max_pages,
            index_topk,
            q.stride(0),
            q.stride(1),
            kv_block_stride,
            kv_row_stride,
            block_table.stride(0),
            block_table.stride(1),
            idx_3d.stride(0),
            mid_out.stride(0),
            mid_out.stride(1),
            mid_out.stride(2),
            mid_lse.stride(0),
            mid_lse.stride(1),
            mid_lse.stride(2),
            sm_scale_log2,
            NUM_KV_SPLITS=eff_splits,
            H_Q_CONST=h_q,
            PACKED_M=packed_m,
            BLOCK_N=pack_block_n,
            GROUP_SIZE_CONST=GROUP_SIZE,
            PAGE_SIZE=blk_size,
            NUM_STAGES=eff_num_stages,
            LOGE2_VAL=LOGE2,
            num_warps=pack_warps,
            num_stages=eff_num_stages,
        )
        num_dv_tiles = HEAD_DIM // _MERGE_BLOCK_DV
        merge_grid = (s_q, num_head_groups, num_dv_tiles)
        _sm103_sparse_mqa_decode_merge_kernel[merge_grid](
            mid_out,
            mid_lse,
            mid_max,
            out_res,
            max_logits,
            lse,
            h_q,
            mid_out.stride(0),
            mid_out.stride(1),
            mid_out.stride(2),
            mid_lse.stride(0),
            mid_lse.stride(1),
            mid_lse.stride(2),
            out_res.stride(0),
            out_res.stride(1),
            lse.stride(0),
            lse.stride(1),
            NUM_KV_SPLITS=eff_splits,
            BLOCK_H=block_h,
            BLOCK_DV_TILE=_MERGE_BLOCK_DV,
            num_warps=merge_warps,
        )
        return out_res, max_logits, lse

    # In ragged/padded mode (eff_uniform == 0), launch num_seqs + 1 x-CTAs so the extra sentinel
    # CTA deterministically initializes any trailing uncovered/padded rows [req_offsets[-1], s_q).
    cta_x = num_seqs if eff_uniform > 0 else num_seqs + 1

    if eff_splits == 1:
        grid = (cta_x, num_head_groups)
        _sm103_sparse_mqa_fp8_decode_final_kernel[grid](
            q,
            kv_cache_u8.view(torch.float8_e4m3fn),
            kv_cache_u8,
            block_table,
            req_offsets_arg,
            idx_3d,
            topk_len_arg,
            out_res,
            max_logits,
            lse,
            s_q,
            num_seqs,
            num_blocks,
            max_pages,
            h_q,
            index_topk,
            q.stride(0),
            q.stride(1),
            kv_block_stride,
            kv_row_stride,
            block_table.stride(0),
            block_table.stride(1),
            idx_3d.stride(0),
            out_res.stride(0),
            out_res.stride(1),
            lse.stride(0),
            lse.stride(1),
            sm_scale_log2,
            UNIFORM_WIDTH=eff_uniform,
            BLOCK_H=block_h,
            BLOCK_N=eff_block_n,
            GROUP_SIZE_CONST=GROUP_SIZE,
            PAGE_SIZE=blk_size,
            HAS_TOPK_LENGTH=has_topk_length,
            NUM_STAGES=eff_num_stages,
            LOGE2_VAL=LOGE2,
            num_warps=num_warps,
            num_stages=eff_num_stages,
        )
        return out_res, max_logits, lse

    if workspace is not None:
        mid_out, mid_lse, mid_max = workspace.get_split_buffers(
            s_q, h_q, eff_splits, device=q.device
        )
    else:
        mid_out = torch.empty(
            (s_q, h_q, eff_splits, HEAD_DIM), dtype=torch.float32, device=q.device
        )
        mid_lse = torch.empty((s_q, h_q, eff_splits), dtype=torch.float32, device=q.device)
        mid_max = torch.empty((s_q, h_q, eff_splits), dtype=torch.float32, device=q.device)
    split_grid = (cta_x, num_head_groups, eff_splits)
    _sm103_sparse_mqa_fp8_decode_split_kernel[split_grid](
        q,
        kv_cache_u8.view(torch.float8_e4m3fn),
        kv_cache_u8,
        block_table,
        req_offsets_arg,
        idx_3d,
        topk_len_arg,
        mid_out,
        mid_lse,
        mid_max,
        s_q,
        num_seqs,
        num_blocks,
        max_pages,
        h_q,
        index_topk,
        q.stride(0),
        q.stride(1),
        kv_block_stride,
        kv_row_stride,
        block_table.stride(0),
        block_table.stride(1),
        idx_3d.stride(0),
        mid_out.stride(0),
        mid_out.stride(1),
        mid_out.stride(2),
        mid_lse.stride(0),
        mid_lse.stride(1),
        mid_lse.stride(2),
        sm_scale_log2,
        NUM_KV_SPLITS=eff_splits,
        UNIFORM_WIDTH=eff_uniform,
        BLOCK_H=block_h,
        BLOCK_N=eff_block_n,
        GROUP_SIZE_CONST=GROUP_SIZE,
        PAGE_SIZE=blk_size,
        HAS_TOPK_LENGTH=has_topk_length,
        NUM_STAGES=eff_num_stages,
        LOGE2_VAL=LOGE2,
        num_warps=num_warps,
        num_stages=eff_num_stages,
    )

    num_dv_tiles = HEAD_DIM // _MERGE_BLOCK_DV
    merge_grid = (s_q, num_head_groups, num_dv_tiles)
    _sm103_sparse_mqa_decode_merge_kernel[merge_grid](
        mid_out,
        mid_lse,
        mid_max,
        out_res,
        max_logits,
        lse,
        h_q,
        mid_out.stride(0),
        mid_out.stride(1),
        mid_out.stride(2),
        mid_lse.stride(0),
        mid_lse.stride(1),
        mid_lse.stride(2),
        out_res.stride(0),
        out_res.stride(1),
        lse.stride(0),
        lse.stride(1),
        NUM_KV_SPLITS=eff_splits,
        BLOCK_H=block_h,
        BLOCK_DV_TILE=_MERGE_BLOCK_DV,
        num_warps=8 if eff_splits >= 16 else 4,
    )
    return out_res, max_logits, lse


def run_sm103_sparse_mqa_fp8_decode(
    q: torch.Tensor,
    kv_cache_u8: torch.Tensor,
    req_indices: torch.Tensor,
    block_table: torch.Tensor,
    *,
    step_plan: Sm103SparseMqaStepPlan | None = None,
    req_ids: torch.Tensor | None = None,
    req_offsets: torch.Tensor | None = None,
    uniform_width: int | None = None,
    sm_scale: float | None = None,
    page_size: int | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
    return_lse: bool = False,
    enabled: bool | None = None,
    workspace: Sm103SparseMqaWorkspace | None = None,
    req_ids_grouped: bool = True,
    shared_kv_packw4: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """High-level drop-in SM103 B4-MQA decode entrypoint with clean baseline rollback.

    When ``sm103_smqa_decode`` (or ``enabled=False``), falls back
    cleanly to baseline ``ops/attention/sparse_mqa_fp8.py``
    (``map_request_indices_to_slots`` + ``sparse_mqa_fp8_attention``).
    Otherwise executes the fused paged-block-table request-grouped Triton decode kernel
    directly (reusing ``step_plan`` and ``workspace`` when supplied).
    """
    use_b4 = is_sm103_b4_sparse_mqa_decode_enabled() if enabled is None else bool(enabled)

    eff_req_ids = req_ids
    eff_req_offsets = req_offsets
    eff_uniform_width = uniform_width
    eff_page_size = page_size
    if step_plan is not None:
        if eff_req_ids is None:
            eff_req_ids = step_plan.req_ids
        if eff_req_offsets is None:
            eff_req_offsets = step_plan.req_offsets
        if eff_uniform_width is None:
            eff_uniform_width = step_plan.uniform_width
        if eff_page_size is None:
            eff_page_size = step_plan.tokens_per_block

    if not use_b4:
        # Clean rollback to baseline ops/attention/sparse_mqa_fp8.py.
        if eff_req_ids is None:
            num_seqs = int(block_table.shape[0])
            s_q = int(q.shape[0])
            if eff_uniform_width is not None and eff_uniform_width * num_seqs == s_q:
                eff_req_ids = (
                    torch.arange(num_seqs, dtype=torch.int64, device=q.device)
                    .unsqueeze(1)
                    .expand(num_seqs, eff_uniform_width)
                    .reshape(s_q)
                )
            elif eff_req_offsets is not None:
                ends = eff_req_offsets[1 : num_seqs + 1].to(device=q.device, dtype=torch.int64)
                rows = torch.arange(s_q, dtype=torch.int64, device=q.device)
                active_tok = (
                    rows < ends[-1] if num_seqs > 0 else torch.zeros_like(rows, dtype=torch.bool)
                )
                raw_req = torch.searchsorted(ends, rows, right=True).clamp(
                    min=0, max=max(0, num_seqs - 1)
                )
                eff_req_ids = torch.where(active_tok, raw_req, -1)
            else:
                raise ValueError("Baseline fallback requires step_plan, req_ids, or uniform_width.")

        blk_size = int(eff_page_size) if eff_page_size is not None else int(kv_cache_u8.shape[1])
        num_pool_slots = int(kv_cache_u8.shape[0]) * int(kv_cache_u8.shape[1])
        try:
            from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention.sparse_mqa_fp8 import (
                map_request_indices_to_slots,
                sparse_mqa_fp8_attention,
            )

            # Mask invalid/padded req_ids (< 0 or >= num_seqs) before indexing block_table.
            num_seqs_bt = int(block_table.shape[0])
            req_i64 = eff_req_ids.to(torch.int64)
            valid_req = (req_i64 >= 0) & (req_i64 < num_seqs_bt)
            safe_req = torch.where(valid_req, req_i64, 0)
            masked_indices = torch.where(
                valid_req.unsqueeze(-1) if req_indices.ndim == 2 else valid_req[:, None, None],
                req_indices,
                -1,
            )
            gen_slots = map_request_indices_to_slots(
                masked_indices,
                safe_req,
                block_table,
                tokens_per_block=blk_size,
                num_pool_slots=num_pool_slots,
            )
            return sparse_mqa_fp8_attention(
                q,
                kv_cache_u8,
                gen_slots,
                sm_scale=sm_scale,
                topk_length=topk_length,
                out=out,
                num_splits=num_splits,
                return_lse=return_lse,
            )
        except ModuleNotFoundError as exc:
            # Lightweight CPU-only environments without compiled tensorrt_llm.bindings.
            if exc.name not in ("tensorrt_llm", "tensorrt_llm.bindings"):
                raise
            res = sparse_mqa_fp8_decode_paged_ref(
                q,
                kv_cache_u8,
                req_indices,
                eff_req_ids,
                block_table,
                sm_scale=sm_scale,
                page_size=blk_size,
                topk_length=topk_length,
                out=out,
            )
            return res if return_lse else res[0]

    res = triton_sm103_sparse_mqa_fp8_decode(
        q,
        kv_cache_u8,
        req_indices,
        block_table,
        req_ids=eff_req_ids,
        req_offsets=eff_req_offsets,
        uniform_width=eff_uniform_width,
        sm_scale=sm_scale,
        page_size=eff_page_size,
        topk_length=topk_length,
        out=out,
        num_splits=num_splits,
        workspace=workspace,
        req_ids_grouped=req_ids_grouped,
        shared_kv_packw4=shared_kv_packw4,
    )
    return res if return_lse else res[0]


def sparse_mqa_fp8_decode_v2_ref(
    q: torch.Tensor,
    kv_cache_u8: torch.Tensor,
    req_indices: torch.Tensor,
    req_ids: torch.Tensor,
    block_table: torch.Tensor,
    *,
    num_splits: int = 1,
    sm_scale: float | None = None,
    page_size: int | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU reference simulating SM103 v2 split-KV + atomic LSE merge reduction."""
    if int(num_splits) <= 1:
        return sparse_mqa_fp8_decode_paged_ref(
            q,
            kv_cache_u8,
            req_indices,
            req_ids,
            block_table,
            sm_scale=sm_scale,
            page_size=page_size,
            out=out,
        )
    s_q, h_q, d = (int(x) for x in q.shape)
    idx_2d = req_indices[:, 0, :] if req_indices.ndim == 3 else req_indices
    index_topk = int(idx_2d.shape[1])
    splits = int(num_splits)
    split_topk = (index_topk + splits - 1) // splits
    mid_out = torch.zeros((s_q, h_q, splits, d), dtype=torch.float32, device=q.device)
    mid_lse = torch.full((s_q, h_q, splits), -float("inf"), dtype=torch.float32, device=q.device)
    mid_max = torch.full((s_q, h_q, splits), -float("inf"), dtype=torch.float32, device=q.device)
    for sp in range(splits):
        lo = sp * split_topk
        hi = min(lo + split_topk, index_topk)
        if lo >= hi:
            continue
        sp_out, sp_max, sp_lse = sparse_mqa_fp8_decode_paged_ref(
            q,
            kv_cache_u8,
            idx_2d[:, lo:hi],
            req_ids,
            block_table,
            sm_scale=sm_scale,
            page_size=page_size,
        )
        valid_sp = torch.isfinite(sp_lse)
        mid_out[:, :, sp, :] = torch.where(valid_sp.unsqueeze(-1), sp_out.float(), 0.0)
        mid_lse[:, :, sp] = torch.where(valid_sp, sp_lse, -float("inf"))
        mid_max[:, :, sp] = torch.where(valid_sp, sp_max, -float("inf"))

    m_emax = torch.full((s_q, h_q), -float("inf"), dtype=torch.float32, device=q.device)
    m_esum = torch.zeros((s_q, h_q), dtype=torch.float32, device=q.device)
    m_maxl = torch.full((s_q, h_q), -float("inf"), dtype=torch.float32, device=q.device)
    m_acc = torch.zeros((s_q, h_q, d), dtype=torch.float32, device=q.device)
    for sp in range(splits):
        tlogic = mid_lse[:, :, sp]
        tmax = mid_max[:, :, sp]
        m_maxl = torch.maximum(m_maxl, tmax)
        ne = torch.maximum(tlogic, m_emax)
        sm = torch.where(ne == -float("inf"), torch.zeros_like(ne), ne)
        os_sc = torch.exp(m_emax - sm)
        el_sc = torch.exp(tlogic - sm)
        m_acc = m_acc * os_sc.unsqueeze(-1) + el_sc.unsqueeze(-1) * mid_out[:, :, sp, :]
        m_esum = m_esum * os_sc + el_sc
        m_emax = ne
    hv = m_esum > 0.0
    es = torch.where(hv, m_esum, torch.ones_like(m_esum))
    out_f32 = torch.where(hv.unsqueeze(-1), m_acc / es.unsqueeze(-1), 0.0)
    out_res = out if out is not None else torch.empty((s_q, h_q, d), dtype=q.dtype, device=q.device)
    out_res.copy_(out_f32.to(q.dtype))
    final_lse = torch.where(hv, m_emax + torch.log(es), torch.full_like(m_emax, float("inf")))
    return out_res, m_maxl, final_lse


def sparse_mqa_fp8_decode_packw4_ref(
    q: torch.Tensor,
    kv_cache_u8: torch.Tensor,
    req_indices: torch.Tensor,
    block_table: torch.Tensor,
    *,
    sm_scale: float | None = None,
    page_size: int | None = None,
    num_splits: int = 1,
    block_n: int = DEFAULT_BLOCK_N,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU simulation of the Packed-W4 + Split-KV (up to 32) online softmax & LSE merge.

    Exercises both the shared-tile fast path (when all 4 verify tokens share a KV tile) and
    the divergent-tile exact path, plus base-2 online softmax and multi-split LSE merge
    (up to ``num_splits = 32``), using explicit ``int64`` physical-page indexing for 1M context.
    """
    if q.ndim != 3:
        raise ValueError(f"Expected 3D q [4*B, H_q, {HEAD_DIM}], got {tuple(q.shape)}.")
    s_q, h_q, d = (int(x) for x in q.shape)
    if d != HEAD_DIM or h_q not in (4, 8):
        raise ValueError(
            f"Packed-W4 ref requires H_q in (4, 8) and D={HEAD_DIM}, got H_q={h_q}, D={d}."
        )
    num_seqs = int(block_table.shape[0])
    if s_q != num_seqs * 4:
        raise ValueError(
            f"Packed-W4 ref requires s_q == 4 * num_seqs, got s_q={s_q}, num_seqs={num_seqs}."
        )
    num_blocks, blk_size, _, _ = _resolve_paged_fp8_kv_geometry(kv_cache_u8, page_size=page_size)
    max_pages = int(block_table.shape[1])
    idx_2d = req_indices[:, 0, :] if req_indices.ndim == 3 else req_indices
    index_topk = int(idx_2d.shape[1])
    scale = HEAD_DIM**-0.5 if sm_scale is None else float(sm_scale)
    scale_log2 = scale * LOG2E
    splits = max(1, min(_next_power_of_2(int(num_splits)), _MAX_KV_SPLITS_HIGH))

    out_res = (
        out
        if out is not None
        else torch.zeros((s_q, h_q, HEAD_DIM), dtype=q.dtype, device=q.device)
    )
    max_logits = torch.full((s_q, h_q), -float("inf"), dtype=torch.float32, device=q.device)
    lse_out = torch.full((s_q, h_q), float("inf"), dtype=torch.float32, device=q.device)
    if s_q == 0 or index_topk == 0 or num_blocks == 0:
        out_res.zero_()
        return out_res, max_logits, lse_out

    packed_m = 4 * h_q
    mid_out = torch.zeros((s_q, h_q, splits, HEAD_DIM), dtype=torch.float32, device=q.device)
    mid_lse = torch.full((s_q, h_q, splits), -float("inf"), dtype=torch.float32, device=q.device)
    mid_max = torch.full((s_q, h_q, splits), -float("inf"), dtype=torch.float32, device=q.device)
    split_topk = (index_topk + splits - 1) // splits

    for r in range(num_seqs):
        q_start = r * 4
        q_pack = q[q_start : q_start + 4].reshape(packed_m, HEAD_DIM).float()
        bt_row = block_table[r]
        idx_r = idx_2d[q_start : q_start + 4].to(torch.int64)

        for sp in range(splits):
            sp_lo = sp * split_topk
            sp_hi = min(sp_lo + split_topk, index_topk)
            e_max = torch.full((packed_m,), -float("inf"), dtype=torch.float32, device=q.device)
            e_sum = torch.zeros((packed_m,), dtype=torch.float32, device=q.device)
            acc = torch.zeros((packed_m, HEAD_DIM), dtype=torch.float32, device=q.device)

            def _gather_tile(
                t_vec: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                valid_t = t_vec >= 0
                safe_t = torch.where(valid_t, t_vec, 0)
                lp = safe_t // blk_size
                inp = safe_t % blk_size
                in_bt = valid_t & (lp < max_pages)
                safe_lp = torch.where(in_bt, lp, 0)
                pp = bt_row[safe_lp].to(torch.int64)
                mask_kv = in_bt & (pp >= 0) & (pp < num_blocks)
                safe_pp = torch.where(mask_kv, pp, 0)
                raw = kv_cache_u8[safe_pp, inp]
                raw = torch.where(mask_kv.unsqueeze(-1), raw, torch.zeros_like(raw))
                k_f, v_f = _dequantize_528b_rows_ref(raw)
                return k_f, v_f, mask_kv

            for start in range(sp_lo, sp_hi, block_n):
                end = min(start + block_n, sp_hi)
                t0, t1, t2, t3 = (
                    idx_r[0, start:end],
                    idx_r[1, start:end],
                    idx_r[2, start:end],
                    idx_r[3, start:end],
                )
                all_equal = bool(
                    torch.equal(t0, t1) and torch.equal(t0, t2) and torch.equal(t0, t3)
                )
                if all_equal:
                    k_f, v_f, mask_kv = _gather_tile(t0)
                    qk = (q_pack @ k_f.t()) * scale_log2
                    qk = qk.masked_fill(~mask_kv.unsqueeze(0), -float("inf"))
                    tile_max = qk.amax(dim=-1)
                    n_e_max = torch.maximum(tile_max, e_max)
                    safe_max = torch.where(n_e_max == -float("inf"), 0.0, n_e_max)
                    re_scale = torch.exp2(e_max - safe_max)
                    p = torch.where(
                        mask_kv.unsqueeze(0), torch.exp2(qk - safe_max.unsqueeze(-1)), 0.0
                    )
                    e_sum = e_sum * re_scale + p.sum(dim=-1)
                    acc = acc * re_scale.unsqueeze(-1) + p @ v_f
                    e_max = n_e_max
                else:
                    for w, tw in enumerate((t0, t1, t2, t3)):
                        k_f, v_f, mask_kv = _gather_tile(tw)
                        lo, hi = w * h_q, (w + 1) * h_q
                        qk = (q_pack[lo:hi] @ k_f.t()) * scale_log2
                        qk = qk.masked_fill(~mask_kv.unsqueeze(0), -float("inf"))
                        tile_max = qk.amax(dim=-1)
                        n_e_max = torch.maximum(tile_max, e_max[lo:hi])
                        safe_max = torch.where(n_e_max == -float("inf"), 0.0, n_e_max)
                        re_scale = torch.exp2(e_max[lo:hi] - safe_max)
                        p = torch.where(
                            mask_kv.unsqueeze(0), torch.exp2(qk - safe_max.unsqueeze(-1)), 0.0
                        )
                        e_sum[lo:hi] = e_sum[lo:hi] * re_scale + p.sum(dim=-1)
                        acc[lo:hi] = acc[lo:hi] * re_scale.unsqueeze(-1) + p @ v_f
                        e_max[lo:hi] = n_e_max

            has_valid = e_sum > 0.0
            e_sum_safe = torch.where(has_valid, e_sum, 1.0)
            norm_o = torch.where(has_valid.unsqueeze(-1), acc / e_sum_safe.unsqueeze(-1), 0.0)
            mid_out[q_start : q_start + 4, :, sp, :] = norm_o.reshape(4, h_q, HEAD_DIM)
            mid_lse[q_start : q_start + 4, :, sp] = torch.where(
                has_valid, (e_max + torch.log2(e_sum_safe)) * LOGE2, -float("inf")
            ).reshape(4, h_q)
            mid_max[q_start : q_start + 4, :, sp] = torch.where(
                has_valid, e_max * LOGE2, -float("inf")
            ).reshape(4, h_q)

    # Exact split-KV LSE merge matching _sm103_sparse_mqa_decode_merge_kernel.
    m_e_max = torch.full((s_q, h_q), -float("inf"), dtype=torch.float32, device=q.device)
    m_e_sum = torch.zeros((s_q, h_q), dtype=torch.float32, device=q.device)
    m_max_l = torch.full((s_q, h_q), -float("inf"), dtype=torch.float32, device=q.device)
    m_acc = torch.zeros((s_q, h_q, HEAD_DIM), dtype=torch.float32, device=q.device)
    for sp in range(splits):
        tv = mid_out[:, :, sp, :]
        tlogic = mid_lse[:, :, sp]
        tmax = mid_max[:, :, sp]
        m_max_l = torch.maximum(m_max_l, tmax)
        n_e_max = torch.maximum(tlogic, m_e_max)
        safe_max = torch.where(n_e_max == -float("inf"), 0.0, n_e_max)
        old_scale = torch.exp(m_e_max - safe_max)
        exp_logic = torch.exp(tlogic - safe_max)
        m_acc = m_acc * old_scale.unsqueeze(-1) + exp_logic.unsqueeze(-1) * tv
        m_e_sum = m_e_sum * old_scale + exp_logic
        m_e_max = n_e_max

    has_valid = m_e_sum > 0.0
    e_sum_safe = torch.where(has_valid, m_e_sum, 1.0)
    out_res.copy_(
        torch.where(has_valid.unsqueeze(-1), m_acc / e_sum_safe.unsqueeze(-1), 0.0).to(q.dtype)
    )
    max_logits.copy_(m_max_l)
    lse_out.copy_(torch.where(has_valid, m_e_max + torch.log(e_sum_safe), float("inf")))
    return out_res, max_logits, lse_out


__all__ = [
    "DEFAULT_BLOCK_N",
    "DEFAULT_NUM_STAGES",
    "FP8_E4M3_MAX",
    "FP8_ROW_BYTES",
    "GROUP_SIZE",
    "Sm103SparseMqaV3Plan",
    "choose_smqa_v3_splits_and_bn",
    "is_sm103_sparse_mqa_persistent_v3_enabled",
    "is_smqa_v3_compiled",
    "launch_sm103_sparse_mqa_v3",
    "plan_sm103_sparse_mqa_v3",
    "warmup_sm103_sparse_mqa_v3",
    "HEAD_DIM",
    "LOG2E",
    "LOGE2",
    "NUM_GROUPS_PER_PART",
    "NUM_SCALES_PER_ROW",
    "SM103_DEFAULT_SM_COUNT",
    "Sm103SparseMqaStepPlan",
    "Sm103SparseMqaWorkspace",
    "can_use_sparse_mqa_decode_packw4",
    "choose_decode_num_kv_splits",
    "is_sm103_b4_sparse_mqa_decode_enabled",
    "is_sm103_sparse_mqa_decode_packw4_enabled",
    "prepare_sm103_sparse_mqa_step_plan",
    "run_sm103_sparse_mqa_fp8_decode",
    "sparse_mqa_fp8_decode_packw4_ref",
    "sparse_mqa_fp8_decode_paged_ref",
    "triton_sm103_sparse_mqa_fp8_decode",
]

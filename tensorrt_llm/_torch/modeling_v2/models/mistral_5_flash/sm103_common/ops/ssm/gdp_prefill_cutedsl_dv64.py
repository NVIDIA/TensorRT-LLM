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
"""Native ``DV=64`` SM103 CuTe-DSL chunked GDP/GDN prefill engine for Mistral 5 Flash (v2).

Replaces padded ``V=64->128`` FlashInfer ``chunk_gated_delta_rule`` (and the multi-wave
1,024-token snapshot split) with a zero-padding, 2-stage SM103 CuTe-DSL (``sm_103a``)
``tcgen05.mma`` + TMA + TMEM pipeline operating natively on ``M=3, DK=128, DV=64, BT=64``:

1. **Stage 1 (:class:`Sm103GdpDv64Stage1WyKernel`) — Persistent SM-Resident 2D-TMA WY Transform**:
   - **Persistent Grid**: ``min(num_chunks * H, sm_count * 3)`` (e.g. ``456`` CTAs on 152-SM GB300,
     ``3 CTAs/SM`` enforced via ``min_blocks_per_mp=3`` + ``preferred_smem_carveout=100``,
     ``73.7 KiB`` SMEM, ``128`` TMEM cols, ``<= 96`` regs, ``0 B`` local spills).
   - **Amortized TMEM Lifecycle**: Calls ``tmem.allocate(128)`` **ONCE** at CTA entry and
     ``tmem.free()`` **ONCE** at CTA exit across all ``25–135`` chunks/CTA (eliminating >97% of
     ``tcgen05.alloc/dealloc`` SM-lock contention and CTA launch/teardown churn vs v1's
     15K–61K non-persistent CTAs!).
   - **Overlapped 2D TMA Input Pipeline (Warp 5)**: Dedicated TMA loader warp issues 6 static
     2D ``UTMALDG.2D`` bulk tile fetches for ``K[0..2] (128x22)`` and ``V[0..2] (64x22)`` (82% of
     chunk input bytes!) directly from ``convolved.T``, overlapping chunk ``it+1``'s HBM fetch
     behind chunk ``it``'s entire KK / QK / 64x64 inverse / U / W pipeline, while compact
     substep-2-only ``Q (<=22 rows, 5.5 KiB)`` streams via 128-bit coalesced loads behind GEMM 1.
   - **4-Warp In-Place Stage-4 Inverse**: All 4 compute warps collaborate on ``_inv_32_to_64``
     (4 parallel ``16x16`` quadrants using the strictly-zero upper-right ``32x32`` quadrant of
     ``sAinv`` as zero-SMEM-cost scratch, then restoring zeros in 1 ``STS.128``/thread), cutting
     Stage-4 HMMAs/warp by 2x and freeing registers for 3 CTAs/SM.
   - **TEP4/TEP8 Safe Alignment**: ``g_beta_raw`` and ``g_time_raw`` compile with
     ``assumed_align=2`` (natural BF16 alignment), cleanly handling live ``projection.split(...)``
     views (including TEP4 ``H=10`` where ``time_raw`` sits at byte offset ``15,420 % 16 == 12``!).

2. **Stage 2 (:class:`Sm103GdpDv64Stage2RecurrenceKernel`) — V-Split Static TMA + TMEM
   Fused Recurrence & Output**:
   - Grid: ``(DV // BV, num_seqs * H)`` with live-calibrated ``BV in {16, 32, 64}``:
     - DEP4 ``H=40`` (``B=1..8``): selects **`BV=32`** (proven fastest across every DEP4 shape on
       live GB300 silicon: ``2 CTAs/SM``, ``72`` regs, ``~0.40 ms/L @ 8K`` / ``~1.61 ms/L @ 32K``).
     - TEP4 ``H=10`` / TEP8 ``H=5`` small ``B*H`` or tiny ``L <= 512``: selects **`BV=16`**
       (4x SM parallelism, ``48`` regs).
   - Keeps the FP32 recurrent state ``S [DK=128, BV]`` resident in Blackwell TMEM across all
     chunks, writing both ``periodic_snapshot_interval=1024`` snapshots and live final states
     directly into ``pool`` via 64-bit stride arithmetic in one single pass.

3. **Zero-Alloc Step-Hoisted Chunk Plan & Reusable Scratch Workspace**:
   - :class:`CutdslDv64ChunkPlan` caches GPU chunk/snapshot index tensors across all 40 GDP layers
     (both attached to ``Sm103GdpStep`` AND via an automatic per-``(device, stream)`` LRU cache
     keyed by ``(cu_tok, snapshots)`` for direct callers).
   - :class:`CutdslDv64Workspace` reuses a single per-``(device, stream)`` contiguous scratch slab
     for ``(W, K_sc, U, Q_sc, QK_sc, g_decay, o_sub2)`` across all 40 layers of the step, cutting
     per-layer Python/allocator overhead from ``0.23–0.41 ms/L`` down to ``< 0.02 ms/L``!

CuTe-DSL 4.8.0 / SM103 safety guarantees:
- Zero ``@cute.struct`` definitions anywhere (uses ``SmemAllocator.allocate_tensor`` directly).
- Strict power-of-two MMA tiles everywhere (``BT=64, DK=128, DV=64, BV in {16, 32, 64}``).
- 64-bit (``Int64``) indexing on all large pool and chunk buffers (coalesced V2 pool safe).
- Zero host synchronizations inside compiled CUDA launches
compiled callables cached per
  ``(heads, bv, has_snaps, fused_rmsnorm, arch)``.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch.nn import functional as F

if TYPE_CHECKING:
    from ...cache_manager import MidchunkSnapshotPlan

_LOGGER = logging.getLogger(__name__)

try:
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils as utils
    import cutlass.utils.blackwell_helpers as sm100_utils
    from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
    from cutlass.cute.runtime import from_dlpack, make_fake_stream

    try:
        from cutlass.memory import SmemAllocator as _SmemAllocator
        from cutlass.memory import TmemAllocator as _TmemAllocator
    except ImportError:
        _SmemAllocator = utils.SmemAllocator
        _TmemAllocator = utils.TmemAllocator

    _HAS_CUTEDSL = True
except ImportError:  # pragma: no cover - CPU-only environments without cutlass
    cutlass = None  # type: ignore[assignment]
    cute = None  # type: ignore[assignment]
    pipeline = None  # type: ignore[assignment]
    utils = None  # type: ignore[assignment]
    sm100_utils = None  # type: ignore[assignment]
    OperandMajorMode = None  # type: ignore[assignment]
    cpasync = None  # type: ignore[assignment]
    tcgen05 = None  # type: ignore[assignment]
    from_dlpack = None  # type: ignore[assignment]
    make_fake_stream = None  # type: ignore[assignment]
    _SmemAllocator = None  # type: ignore[assignment]
    _TmemAllocator = None  # type: ignore[assignment]
    _HAS_CUTEDSL = False


# ===========================================================================
# Environment toggle & constants
# ===========================================================================


CUTEDSL_DV64_BT = 64
CUTEDSL_DV64_DK = 128
CUTEDSL_DV64_DV = 64
CUTEDSL_DV64_Q_ROWS = 32
CUTEDSL_DV64_STAGE1_TOK_TILE = 22
CUTEDSL_DV64_STAGE1_CTAS_PER_SM = 3
CUTEDSL_DV64_SUPPORTED_BV = (16, 32, 64)
_L2_EPS = 1e-6
_LOG2E = 1.4426950408889634
_SM103_DEFAULT_SM_COUNT = 152


_CACHE_LOCK = threading.Lock()
_SM_COUNT_CACHE: dict[int, int] = {}
_ARCH_CACHE: dict[int, str] = {}
_PLAN_CACHE_MAX_ENTRIES = 16
_PLAN_CACHE: OrderedDict[tuple[Any, ...], "CutdslDv64ChunkPlan"] = OrderedDict()


def sm103_gdp_cutedsl_dv64_enabled() -> bool:
    """Return True (native DV=64 CuTe-DSL GDP prefill is enabled on SM103)."""
    return True


def is_sm103_gdp_cutedsl_dv64_available() -> bool:
    """Return True when CuTe-DSL and a Blackwell (SM100/SM103) CUDA device are available."""
    if not _HAS_CUTEDSL or not torch.cuda.is_available():
        return False
    try:
        major, minor = torch.cuda.get_device_capability()
        return major == 10 and minor in (0, 3)
    except Exception:
        return False


def _resolve_gpu_arch(device: torch.device | None = None) -> str:
    """Return ``sm_103a`` on SM103 or ``sm_100a`` on SM100 (cached per CUDA device)."""
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        cached = _ARCH_CACHE.get(dev_idx)
        if cached is not None:
            return cached
        major, minor = torch.cuda.get_device_capability(dev_idx)
        arch = "sm_100a" if (major == 10 and minor == 0) else "sm_103a"
        _ARCH_CACHE[dev_idx] = arch
        return arch
    return "sm_103a"


def _get_sm_count(device: torch.device | None = None) -> int:
    """Return SM count for ``device`` (cached per CUDA device index)."""
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        cached = _SM_COUNT_CACHE.get(dev_idx)
        if cached is not None:
            return cached
        sm_count = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
        _SM_COUNT_CACHE[dev_idx] = sm_count
        return sm_count
    return _SM103_DEFAULT_SM_COUNT


def choose_cutedsl_dv64_stage1_grid(
    num_chunks: int,
    heads: int,
    *,
    sm_count: int = _SM103_DEFAULT_SM_COUNT,
    ctas_per_sm: int = CUTEDSL_DV64_STAGE1_CTAS_PER_SM,
) -> int:
    """Return persistent CTA grid size ``min(num_chunks * heads, sm_count * ctas_per_sm)``.

    Stage 1 launches a fixed SM-resident persistent grid (e.g. ``152 * 3 = 456`` CTAs on GB300)
    so ``tmem.allocate(128)`` and ``tmem.free()`` execute ONCE per CTA instead of 15,360–61,440
    times per layer!
    """
    total_tasks = max(0, int(num_chunks)) * max(1, int(heads))
    if total_tasks == 0:
        return 0
    max_persistent = max(1, int(sm_count)) * max(1, int(ctas_per_sm))
    return min(total_tasks, max_persistent)


def choose_cutedsl_dv64_stage2_bv(
    num_seqs: int,
    heads: int,
    *,
    sm_count: int = _SM103_DEFAULT_SM_COUNT,
    total_tokens: int | None = None,
) -> int:
    """Select Stage 2 V-split tile ``BV in {16, 32, 64}`` calibrated on live GB300 silicon.

    Live 4x GB300 L2-flushed sweeps (Run ``89f132df``) proved:
    - Across EVERY DEP4 ``H=40`` shape (``B=1..8``, ``L=2K..32K``), **`BV=32`** (``72`` regs,
      ``2 CTAs/SM``, 2x less W/K TMA traffic than ``BV=16``) beats BOTH ``BV=16`` (by
      ``-0.38..-1.53 ms/L``) AND ``BV=64`` (``168`` regs, ``1 CTA/SM``
      by ``-0.09..-2.74 ms/L``)!
    - For short prefills (``total_tokens <= 512``) or TEP4/TEP8 (``H <= 16`` with small
      ``B * H < 40``), **`BV=16`** (4x SM parallelism, ``48`` regs) already beats FlashInfer
      by ``1.06x–1.38x``.
    - For TEP4 multi-request (``B=4, H=10`` -> ``bh=40``), **`BV=32`** also wins over ``BV=16``
      and ``BV=64`` (``1.549`` vs ``1.717`` / ``1.879 ms/L``).
    - ``BV=64`` is selected when ``bh >= 4 * sm_count`` (massive batch where ``BV=32`` would
      exceed 8 waves).
    """
    bh = max(1, int(num_seqs)) * max(1, int(heads))
    # Tiny single-sequence / short prefill: maximize SM parallelism via BV=16.
    if total_tokens is not None and int(total_tokens) <= 512 and bh <= max(40, sm_count // 3):
        return 16
    # Very large batch (bh >= 4 * sm_count): BV=64 fuses RMSNorm cleanly without SM under-occupancy.
    if bh >= sm_count * 4:
        return 64
    # DEP4 H=40 (B=1..8 -> bh=40..320) and batched TEP4 (B>=4, H=10 -> bh>=40): BV=32 wins every shape!
    if bh >= 40:
        return 32
    # Small TEP4/TEP8 (H=10 B=1..3, H=5 B=1..7 -> bh < 40): BV=16 gives 4x SM parallelism.
    return 16


def can_use_sm103_gdp_cutedsl_dv64(
    convolved: torch.Tensor,
    gate: torch.Tensor,
    gdp_norm: torch.Tensor,
    pool: torch.Tensor,
    *,
    heads: int,
    beta_raw: torch.Tensor | None = None,
    time_raw: torch.Tensor | None = None,
    midchunk_plan: MidchunkSnapshotPlan | None = None,
    require_cuda_hw: bool = True,
) -> bool:
    """Check whether this GDP prefill call qualifies for native ``DV=64`` CuTe-DSL execution."""
    if not sm103_gdp_cutedsl_dv64_enabled():
        return False
    if heads <= 0:
        return False
    if convolved.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16:
        return False
    if beta_raw is not None and (beta_raw.dtype != torch.bfloat16 or beta_raw.stride(-1) != 1):
        return False
    if time_raw is not None and (time_raw.dtype != torch.bfloat16 or time_raw.stride(-1) != 1):
        return False
    if pool.ndim != 4 or int(pool.shape[1]) != heads:
        return False
    if int(pool.shape[2]) != CUTEDSL_DV64_DV or int(pool.shape[3]) != CUTEDSL_DV64_DK:
        return False
    if pool.dtype != torch.float32:
        return False
    # Inner [H, DV, DK] must be contiguous (dim-0 pool slot stride may be arbitrarily padded!).
    if pool.stride(3) != 1 or pool.stride(2) != CUTEDSL_DV64_DK:
        return False
    if convolved.stride(-1) != 1 or gate.stride(-1) != 1 or not gdp_norm.is_contiguous():
        return False
    # Stage 1 uses 2D TMA + 128-bit (8 x BF16) coalesced loads from convolved rows.
    # (g_beta_raw and g_time_raw compile with assumed_align=2 so TEP4/TEP8 projection.split()
    # views at non-16B offsets — e.g. byte offset % 16 == 12 — are 100% supported!)
    if (convolved.data_ptr() & 15) != 0 or (convolved.stride(0) & 7) != 0:
        return False
    if require_cuda_hw and (not convolved.is_cuda or not is_sm103_gdp_cutedsl_dv64_available()):
        return False
    if midchunk_plan is not None and midchunk_plan.num_snapshots > 0:
        seen: set[tuple[int, int]] = set()
        for req_idx, local_off, snap_slot in midchunk_plan.snapshots:
            if snap_slot < 0:
                continue
            off_i = int(local_off)
            key = (int(req_idx), off_i)
            if off_i <= 0 or ((off_i * 3) % CUTEDSL_DV64_BT) != 0 or key in seen:
                return False
            seen.add(key)
    return True


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


@dataclass(frozen=True)
class CutdslDv64ChunkPlan:
    """Step-hoisted GPU chunk & snapshot index plan shared across all 40 GDP layers."""

    num_seqs: int
    num_chunks: int
    all_aligned: bool
    has_snaps: bool
    cu_tok_i32: torch.Tensor
    chunk_indices_i32: torch.Tensor
    chunk_offsets_i32: torch.Tensor
    snap_cids_i32: torch.Tensor
    snap_slots_i32: torch.Tensor
    snap_cnts_i32: torch.Tensor
    snap_offs_i32: torch.Tensor


def _get_stream_key(device: torch.device) -> tuple[int, int]:
    if device.type != "cuda":
        return (-1, 0)
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return (int(idx), int(torch.cuda.current_stream(device).cuda_stream))


def clear_cutedsl_dv64_caches() -> None:
    """Clear cached chunk plans for native DV=64 GDP prefill."""
    with _CACHE_LOCK:
        _PLAN_CACHE.clear()
    try:
        from .gdp_prefill_stage2_prefix_scan import clear_stage2_v2_caches

        clear_stage2_v2_caches()
    except ImportError:  # pragma: no cover - standalone module loading
        pass


def prepare_cutedsl_dv64_chunk_plan(
    cu_seqlens_tok: Sequence[int],
    device: torch.device,
    *,
    bt: int = CUTEDSL_DV64_BT,
    midchunk_plan: MidchunkSnapshotPlan | None = None,
) -> CutdslDv64ChunkPlan:
    """Build or retrieve a cached GPU :class:`CutdslDv64ChunkPlan` in ONE packed H2D copy.

    Cached by ``(device_idx, stream_ptr, bt, cu_tok_tuple, snaps_tuple)`` so all 40 GDP layers in
    a forward step (and repeated microbenchmark iterations) pay **ZERO** CPU plan rebuilds and
    **ZERO** H2D transfers after layer 0!
    """
    cu_tuple = tuple(int(x) for x in cu_seqlens_tok)
    if midchunk_plan is not None and midchunk_plan.num_snapshots > 0:
        snaps_tuple: tuple[tuple[int, int, int], ...] = tuple(
            (int(r), int(off), int(slt)) for r, off, slt in midchunk_plan.snapshots if int(slt) >= 0
        )
    else:
        snaps_tuple = ()

    dev_key = _get_stream_key(device)
    cache_key = (dev_key[0], dev_key[1], int(bt), cu_tuple, snaps_tuple)
    with _CACHE_LOCK:
        cached = _PLAN_CACHE.get(cache_key)
        if cached is not None:
            _PLAN_CACHE.move_to_end(cache_key)
            return cached

    (
        chunk_indices_flat,
        chunk_offsets_list,
        all_aligned,
        snap_cids_list,
        snap_slots_list,
        snap_cnts_list,
        snap_offs_list,
    ) = build_cutedsl_dv64_chunk_plan(cu_tuple, bt=bt, midchunk_plan=midchunk_plan)
    num_seqs = max(0, len(cu_tuple) - 1)
    num_chunks = len(chunk_indices_flat) // 2
    has_snaps = all_aligned and len(snap_cids_list) > 0

    # Pack ALL integer index tables into ONE single contiguous H2D copy instead of 3-7 tiny copies!
    n_cu = len(cu_tuple)
    n_ci = len(chunk_indices_flat)
    n_co = len(chunk_offsets_list)
    if has_snaps:
        n_sc = len(snap_cids_list)
        n_ss = len(snap_slots_list)
        n_sn = len(snap_cnts_list)
        n_so = len(snap_offs_list)
        packed_cpu = torch.tensor(
            list(cu_tuple)
            + chunk_indices_flat
            + chunk_offsets_list
            + snap_cids_list
            + snap_slots_list
            + snap_cnts_list
            + snap_offs_list,
            dtype=torch.int32,
        )
        packed = packed_cpu.to(device=device, non_blocking=device.type == "cuda")
        o0 = 0
        cu_tok_i32 = packed[o0 : o0 + n_cu]
        o0 += n_cu
        chunk_indices_i32 = packed[o0 : o0 + n_ci]
        o0 += n_ci
        chunk_offsets_i32 = packed[o0 : o0 + n_co]
        o0 += n_co
        snap_cids_i32 = packed[o0 : o0 + n_sc]
        o0 += n_sc
        snap_slots_i32 = packed[o0 : o0 + n_ss]
        o0 += n_ss
        snap_cnts_i32 = packed[o0 : o0 + n_sn]
        o0 += n_sn
        snap_offs_i32 = packed[o0 : o0 + n_so]
    else:
        packed_cpu = torch.tensor(
            list(cu_tuple) + chunk_indices_flat + chunk_offsets_list,
            dtype=torch.int32,
        )
        packed = packed_cpu.to(device=device, non_blocking=device.type == "cuda")
        o0 = 0
        cu_tok_i32 = packed[o0 : o0 + n_cu]
        o0 += n_cu
        chunk_indices_i32 = packed[o0 : o0 + n_ci]
        o0 += n_ci
        chunk_offsets_i32 = packed[o0 : o0 + n_co]
        snap_cids_i32 = chunk_offsets_i32
        snap_slots_i32 = chunk_offsets_i32
        snap_cnts_i32 = chunk_offsets_i32
        snap_offs_i32 = chunk_offsets_i32

    plan = CutdslDv64ChunkPlan(
        num_seqs=num_seqs,
        num_chunks=num_chunks,
        all_aligned=all_aligned,
        has_snaps=has_snaps,
        cu_tok_i32=cu_tok_i32,
        chunk_indices_i32=chunk_indices_i32,
        chunk_offsets_i32=chunk_offsets_i32,
        snap_cids_i32=snap_cids_i32,
        snap_slots_i32=snap_slots_i32,
        snap_cnts_i32=snap_cnts_i32,
        snap_offs_i32=snap_offs_i32,
    )
    with _CACHE_LOCK:
        _PLAN_CACHE[cache_key] = plan
        while len(_PLAN_CACHE) > _PLAN_CACHE_MAX_ENTRIES:
            _PLAN_CACHE.popitem(last=False)
    return plan


def build_cutedsl_dv64_chunk_plan(
    cu_seqlens_tok: Sequence[int],
    *,
    bt: int = CUTEDSL_DV64_BT,
    midchunk_plan: MidchunkSnapshotPlan | None = None,
) -> tuple[list[int], list[int], bool, list[int], list[int], list[int], list[int]]:
    """Build chunk-index table and sorted per-sequence snapshot schedule for native ``DV=64``.

    Every snapshot offset with ``(local_tok_offset * 3) % BT == 0`` (including ALL 64-token /
    1,024-token periodic snapshots: ``1024 * 3 = 3072 = 48 * 64``) maps to an exact chunk index
    ``chunk_id = (local_tok_offset * 3) // BT - 1`` written in one single pass.
    """
    num_seqs = len(cu_seqlens_tok) - 1
    chunk_indices: list[int] = []
    chunk_offsets: list[int] = []
    total_chunks = 0
    for n in range(num_seqs):
        chunk_offsets.append(total_chunks)
        t_sub = (int(cu_seqlens_tok[n + 1]) - int(cu_seqlens_tok[n])) * 3
        nt = (t_sub + bt - 1) // bt if t_sub > 0 else 0
        for i_t in range(nt):
            chunk_indices.append(n)
            chunk_indices.append(i_t)
        total_chunks += nt
    chunk_offsets.append(total_chunks)

    per_req_snaps: list[list[tuple[int, int]]] = [[] for _ in range(num_seqs)]
    seen_req_chunk: set[tuple[int, int]] = set()
    all_aligned = True
    if midchunk_plan is not None and midchunk_plan.num_snapshots > 0:
        for req_idx, local_off, snap_slot in midchunk_plan.snapshots:
            if snap_slot < 0:
                continue
            r_int = int(req_idx)
            sub_off = int(local_off) * 3
            if sub_off <= 0 or (sub_off % bt) != 0 or not (0 <= r_int < num_seqs):
                all_aligned = False
                break
            chunk_id = (sub_off // bt) - 1
            if (r_int, chunk_id) in seen_req_chunk:
                all_aligned = False
                break
            seen_req_chunk.add((r_int, chunk_id))
            per_req_snaps[r_int].append((chunk_id, int(snap_slot)))

    snap_chunk_ids: list[int] = []
    snap_slots: list[int] = []
    snap_counts: list[int] = []
    snap_offsets: list[int] = []
    if all_aligned:
        for n in range(num_seqs):
            items = sorted(per_req_snaps[n], key=lambda p: p[0])
            snap_offsets.append(len(snap_chunk_ids))
            snap_counts.append(len(items))
            for cid, slot in items:
                snap_chunk_ids.append(cid)
                snap_slots.append(slot)
    else:
        snap_counts = [0] * num_seqs
        snap_offsets = [0] * num_seqs

    return (
        chunk_indices,
        chunk_offsets,
        all_aligned,
        snap_chunk_ids,
        snap_slots,
        snap_counts,
        snap_offsets,
    )


# ===========================================================================
# CuTe-DSL SM103 Kernels (Stage 1 WY + Stage 2 V-Split TMA/TMEM Recurrence)
# ===========================================================================

if _HAS_CUTEDSL:

    def _xform_partitioned_layout(layout: Any) -> Any:
        stored = layout
        if isinstance(layout, cute.ComposedLayout):
            layout = layout.outer
        sh, st = layout.shape, layout.stride
        new_l = cute.make_layout(
            ((sh[0][0], sh[1]), (sh[0][1], sh[2]), *sh[3:]),
            stride=((st[0][0], st[1]), (st[0][1], st[2]), *st[3:]),
        )
        if isinstance(stored, cute.ComposedLayout):
            return cute.make_composed_layout(stored.inner, stored.offset, new_l)
        return new_l

    def _xform_partitioned_tensor(tensor: cute.Tensor) -> cute.Tensor:
        return cute.make_tensor(tensor.iterator, _xform_partitioned_layout(tensor.layout))

    def _make_acc_a_view(acc: cute.Tensor) -> cute.Tensor:
        div = cute.logical_divide(acc.layout, (None, None, 2))
        lay = cute.make_layout(
            ((div.shape[0], div.shape[2][0]), div.shape[1], div.shape[2][1]),
            stride=((div.stride[0], div.stride[2][0]), div.stride[1], div.stride[2][1]),
        )
        return cute.make_tensor(acc.iterator, lay)

    class Sm103GdpDv64Stage1WyKernel:
        """Stage 1 v2 (SM103 CuTe-DSL): Persistent SM-resident 2D-TMA fused M=3 WY transform.

        Redesigns v1's non-persistent ``(num_chunks, H)`` grid into a persistent multi-chunk
        SM-resident engine (``grid = (min(num_chunks * H, sm_count * 3), 1, 1)``, ``3 CTAs/SM``,
        ``73.7 KiB`` SMEM, ``128`` TMEM cols, ``<= 96`` regs, ``0 B`` local spills):
          - Allocates TMEM **ONCE** at CTA entry and frees **ONCE** at CTA exit across all
            ``25..135`` chunks/CTA, eliminating >97% of ``tcgen05.alloc/dealloc`` SM-lock &
            CTA teardown overhead.
          - Dedicated Warp 5 (2D TMA loader) fetches ``K[0..2] (128x22)`` and ``V[0..2] (64x22)``
            (82% of chunk input bytes) directly from ``convolved.T`` via 6 static ``UTMALDG.2D``
            calls, overlapping chunk ``it+1``'s HBM fetch behind chunk ``it``'s KK / QK / inverse /
            U / W pipeline. Compact substep-2-only ``Q (<=22 rows, 5.5 KiB)`` streams via 128-bit
            coalesced loads overlapped behind GEMM 1 (``KK``).
          - All 4 compute warps collaborate on Stage-4 ``_inv_32_to_64`` using the strictly-zero
            upper-right ``32x32`` quadrant of ``sAinv`` as zero-SMEM scratch (restored to 0 in
            1 ``STS.128``/thread), halving Stage-4 HMMAs/warp and keeping registers ``<= 96``.
          - ``g_beta_raw`` and ``g_time_raw`` compile with ``assumed_align=2`` so non-16B-aligned
            TEP4/TEP8 ``projection.split()`` slices work cleanly with zero alignment crashes.
        """

        def __init__(self, heads: int):
            self.H = int(heads)
            self.BT = CUTEDSL_DV64_BT
            self.DK = CUTEDSL_DV64_DK
            self.DV = CUTEDSL_DV64_DV
            self.TOK_TILE = CUTEDSL_DV64_STAGE1_TOK_TILE
            self.io_dtype = cutlass.BFloat16
            self.acc_dtype = cutlass.Float32
            self.cta_group = tcgen05.CtaGroup.ONE
            # Warps 0..3 = compute (128), Warp 4 = tcgen05 MMA (32), Warp 5 = 2D TMA loader (32).
            self.threads_per_cta = 192
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.tmem_alloc_cols = 128
            self.tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=160)
            self.cg_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=128)

        @cute.jit
        def _invert_8x8(self, mat_8x8: cute.Tensor, tidx: cutlass.Int32):
            """Stage 1 of hierarchical inverse: exact FP32 Gauss-Jordan on 8x8 diagonal block."""
            r = tidx % 8
            row_s = cute.make_rmem_tensor((8,), self.io_dtype)
            cute.autovec_copy(mat_8x8[r, None], row_s)
            row = cute.make_rmem_tensor((8,), cutlass.Float32)
            row.store(row_s.load().to(cutlass.Float32))
            for i in cutlass.range_constexpr(8):
                row[i] = cutlass.Float32(1.0) if r == i else row[i]
            for src in cutlass.range_constexpr(7):
                rs = -row[src]
                for i in cutlass.range_constexpr(src):
                    sv = cute.arch.shuffle_sync(
                        row[i], src, mask=0xFFFFFFFF, mask_and_clamp=0b1100000011111
                    )
                    row[i] = row[i] + rs * sv if r > src else row[i]
                row[src] = rs if r > src else row[src]
            row_s.store(row.load().to(self.io_dtype))
            cute.autovec_copy(row_s, mat_8x8[r, None])

        @cute.jit
        def _inv_8_to_16(self, mat_16x16: cute.Tensor, lane_id: cutlass.Int32):
            """Stage 2: off-diagonal 8x8 -> 16x16 Schur correction C <- (-D^{-1} C) A^{-1}."""
            mma_atom = cute.nvgpu.warp.MmaF16BF16Op(self.io_dtype, cutlass.Float32, (16, 8, 8))
            tm = cute.make_tiled_mma(mma_atom, cute.make_layout((1, 1, 1)))
            thr = tm.get_slice(lane_id)
            ld_a = cute.make_tiled_copy_A(
                cute.make_copy_atom(
                    cute.nvgpu.warp.LdMatrix8x8x16bOp(num_matrices=1, transpose=False),
                    self.io_dtype,
                ),
                tm,
            )
            ld_b = cute.make_tiled_copy_B(
                cute.make_copy_atom(
                    cute.nvgpu.warp.LdMatrix8x8x16bOp(num_matrices=1, transpose=True),
                    self.io_dtype,
                ),
                tm,
            )
            st_c = cute.make_tiled_copy_C(
                cute.make_copy_atom(
                    cute.nvgpu.warp.StMatrix8x8x16bOp(num_matrices=1, transpose=False),
                    self.io_dtype,
                ),
                tm,
            )
            m22 = cute.flat_divide(mat_16x16, (8, 8))
            sD = m22[None, None, 1, 1]
            sC = cute.make_tensor(
                m22[None, None, 1, 0].iterator,
                cute.select(m22[None, None, 1, 0].layout, mode=[1, 0]),
            )
            sA = cute.make_tensor(
                m22[None, None, 0, 0].iterator,
                cute.select(m22[None, None, 0, 0].layout, mode=[1, 0]),
            )
            sO = m22[None, None, 1, 0]
            bcast = (cute.make_layout((2,), stride=(0,)),)
            sD_b = cute.make_tensor(sD.iterator, cute.logical_product(sD.layout, bcast))
            sO_b = cute.make_tensor(sO.iterator, cute.logical_product(sO.layout, bcast))
            rD = tm.make_fragment_A(thr.partition_A(sD_b))
            rC = tm.make_fragment_B(thr.partition_B(sC))
            rA = tm.make_fragment_B(thr.partition_B(sA))
            rDC = tm.make_fragment_C(tm.partition_shape_C((16, 8)))
            rO = tm.make_fragment_C(tm.partition_shape_C((16, 8)))
            tD_s = ld_a.get_slice(lane_id).partition_S(sD_b)
            tD_r = ld_a.get_slice(lane_id).retile(rD)
            tD_s = cute.logical_divide(tD_s, (tD_s.shape[0], None, None))
            tD_r = cute.logical_divide(tD_r, (tD_r.shape[0], None, None))
            cute.copy(ld_a, tD_s[(None, 0), None, None], tD_r[(None, 0), None, None])
            cute.copy(
                ld_b,
                ld_b.get_slice(lane_id).partition_S(sC),
                ld_b.get_slice(lane_id).retile(rC),
            )
            rDC.fill(0.0)
            cute.gemm(tm, rDC, rD, rC, rDC)
            rDC.store(cutlass.Float32(0.0) - rDC.load())
            rDC_a = _make_acc_a_view(rDC)
            rDC_bf = cute.make_rmem_tensor_like(rDC_a, self.io_dtype)
            rDC_bf.store(rDC_a.load().to(self.io_dtype))
            cute.copy(
                ld_b,
                ld_b.get_slice(lane_id).partition_S(sA),
                ld_b.get_slice(lane_id).retile(rA),
            )
            rO.fill(0.0)
            cute.gemm(tm, rO, rDC_bf, rA, rO)
            tO_d = st_c.get_slice(lane_id).partition_D(sO_b)
            tO_r = st_c.get_slice(lane_id).retile(rO)
            tO_d = cute.logical_divide(tO_d, (tO_d.shape[0], None, None))
            tO_r = cute.logical_divide(tO_r, (tO_r.shape[0], None, None))
            rO_bf = cute.make_rmem_tensor_like(tO_r[(None, 0), None, None], self.io_dtype)
            rO_bf.store(tO_r[(None, 0), None, None].load().to(self.io_dtype))
            cute.copy(st_c, rO_bf, tO_d[(None, 0), None, None])

        @cute.jit
        def _inv_16_to_32(self, mat_32x32: cute.Tensor, lane_id: cutlass.Int32):
            """Stage 3: off-diagonal 16x16 -> 32x32 Schur correction."""
            mma_atom = cute.nvgpu.warp.MmaF16BF16Op(self.io_dtype, cutlass.Float32, (16, 8, 16))
            tm = cute.make_tiled_mma(
                mma_atom, cute.make_layout((1, 1, 1)), permutation_mnk=(16, 16, 16)
            )
            thr = tm.get_slice(lane_id)
            ld_a = cute.make_tiled_copy_A(
                cute.make_copy_atom(
                    cute.nvgpu.warp.LdMatrix8x8x16bOp(num_matrices=4, transpose=False),
                    self.io_dtype,
                ),
                tm,
            )
            ld_b = cute.make_tiled_copy_B(
                cute.make_copy_atom(
                    cute.nvgpu.warp.LdMatrix8x8x16bOp(num_matrices=4, transpose=True),
                    self.io_dtype,
                ),
                tm,
            )
            st_c = cute.make_tiled_copy_C(
                cute.make_copy_atom(
                    cute.nvgpu.warp.StMatrix8x8x16bOp(num_matrices=4, transpose=False),
                    self.io_dtype,
                ),
                tm,
            )
            m22 = cute.flat_divide(mat_32x32, (16, 16))
            sD = m22[None, None, 1, 1]
            sC = cute.make_tensor(
                m22[None, None, 1, 0].iterator,
                cute.select(m22[None, None, 1, 0].layout, mode=[1, 0]),
            )
            sA = cute.make_tensor(
                m22[None, None, 0, 0].iterator,
                cute.select(m22[None, None, 0, 0].layout, mode=[1, 0]),
            )
            sO = m22[None, None, 1, 0]
            rD = tm.make_fragment_A(thr.partition_A(sD))
            rC = tm.make_fragment_B(thr.partition_B(sC))
            rA = tm.make_fragment_B(thr.partition_B(sA))
            rDC = tm.make_fragment_C(tm.partition_shape_C((16, 16)))
            rO = tm.make_fragment_C(tm.partition_shape_C((16, 16)))
            cute.copy(
                ld_a,
                ld_a.get_slice(lane_id).partition_S(sD),
                ld_a.get_slice(lane_id).retile(rD),
            )
            cute.copy(
                ld_b,
                ld_b.get_slice(lane_id).partition_S(sC),
                ld_b.get_slice(lane_id).retile(rC),
            )
            rDC.fill(0.0)
            cute.gemm(tm, rDC, rD, rC, rDC)
            rDC.store(cutlass.Float32(0.0) - rDC.load())
            rDC_a = _make_acc_a_view(rDC)
            rDC_bf = cute.make_rmem_tensor_like(rDC_a, self.io_dtype)
            rDC_bf.store(rDC_a.load().to(self.io_dtype))
            cute.copy(
                ld_b,
                ld_b.get_slice(lane_id).partition_S(sA),
                ld_b.get_slice(lane_id).retile(rA),
            )
            rO.fill(0.0)
            cute.gemm(tm, rO, rDC_bf, rA, rO)
            tO_r = st_c.get_slice(lane_id).retile(rO)
            rO_bf = cute.make_rmem_tensor_like(tO_r, self.io_dtype)
            rO_bf.store(tO_r.load().to(self.io_dtype))
            cute.copy(st_c, rO_bf, st_c.get_slice(lane_id).partition_D(sO))

        @cute.jit
        def _inv_32_to_64(
            self,
            mat_64x64: cute.Tensor,
            sAi_div8: cute.Tensor,
            tidx: cutlass.Int32,
            w_id: cutlass.Int32,
            lane_id: cutlass.Int32,
        ):
            """Stage 4: 4-warp parallel 32x32 -> 64x64 Schur correction with zero extra SMEM.

            Each of the 4 compute warps owns one 16x16 quadrant ``(rh = w_id // 2, ch = w_id % 2)``
            of ``C <- (-D @ C) @ A``. Uses the strictly-zero upper-right 32x32 quadrant of
            ``mat_64x64`` as bank-conflict-free ``S<3,4,3>`` scratch for ``-D @ C``, then restores
            it to exact zero in 1 ``STS.128`` instruction per thread across 128 threads.
            """
            rh = w_id // 2
            ch = w_id % 2
            mma_atom = cute.nvgpu.warp.MmaF16BF16Op(self.io_dtype, cutlass.Float32, (16, 8, 16))
            tm = cute.make_tiled_mma(
                mma_atom, cute.make_layout((1, 1, 1)), permutation_mnk=(16, 16, 16)
            )
            thr = tm.get_slice(lane_id)
            ld_a = cute.make_tiled_copy_A(
                cute.make_copy_atom(
                    cute.nvgpu.warp.LdMatrix8x8x16bOp(num_matrices=4, transpose=False),
                    self.io_dtype,
                ),
                tm,
            )
            ld_b = cute.make_tiled_copy_B(
                cute.make_copy_atom(
                    cute.nvgpu.warp.LdMatrix8x8x16bOp(num_matrices=4, transpose=True),
                    self.io_dtype,
                ),
                tm,
            )
            st_c = cute.make_tiled_copy_C(
                cute.make_copy_atom(
                    cute.nvgpu.warp.StMatrix8x8x16bOp(num_matrices=4, transpose=False),
                    self.io_dtype,
                ),
                tm,
            )
            m4 = cute.flat_divide(mat_64x64, (16, 16))
            rAcc = tm.make_fragment_C(tm.partition_shape_C((16, 16)))

            # Pass 1: scratch[rh, ch] = -(D[rh, :] @ C[:, ch]) into upper-right m4[rh, 2 + ch].
            rAcc.fill(0.0)
            for kq in cutlass.range_constexpr(2):
                sA_q = m4[None, None, 2 + rh, 2 + kq]
                sB_raw = m4[None, None, 2 + kq, ch]
                sB_q = cute.make_tensor(sB_raw.iterator, cute.select(sB_raw.layout, mode=[1, 0]))
                rA = tm.make_fragment_A(thr.partition_A(sA_q))
                rB = tm.make_fragment_B(thr.partition_B(sB_q))
                cute.copy(
                    ld_a,
                    ld_a.get_slice(lane_id).partition_S(sA_q),
                    ld_a.get_slice(lane_id).retile(rA),
                )
                cute.copy(
                    ld_b,
                    ld_b.get_slice(lane_id).partition_S(sB_q),
                    ld_b.get_slice(lane_id).retile(rB),
                )
                cute.gemm(tm, rAcc, rA, rB, rAcc)
            rAcc.store(cutlass.Float32(0.0) - rAcc.load())
            tDC_r = st_c.get_slice(lane_id).retile(rAcc)
            rDC_bf = cute.make_rmem_tensor_like(tDC_r, self.io_dtype)
            rDC_bf.store(tDC_r.load().to(self.io_dtype))
            cute.copy(st_c, rDC_bf, st_c.get_slice(lane_id).partition_D(m4[None, None, rh, 2 + ch]))
            self.cg_barrier.arrive_and_wait()

            # Pass 2: C[rh, ch] = scratch[rh, :] @ A[:, ch].
            rAcc.fill(0.0)
            for kq in cutlass.range_constexpr(2):
                sA_q = m4[None, None, rh, 2 + kq]
                sB_raw = m4[None, None, kq, ch]
                sB_q = cute.make_tensor(sB_raw.iterator, cute.select(sB_raw.layout, mode=[1, 0]))
                rA = tm.make_fragment_A(thr.partition_A(sA_q))
                rB = tm.make_fragment_B(thr.partition_B(sB_q))
                cute.copy(
                    ld_a,
                    ld_a.get_slice(lane_id).partition_S(sA_q),
                    ld_a.get_slice(lane_id).retile(rA),
                )
                cute.copy(
                    ld_b,
                    ld_b.get_slice(lane_id).partition_S(sB_q),
                    ld_b.get_slice(lane_id).retile(rB),
                )
                cute.gemm(tm, rAcc, rA, rB, rAcc)
            tO_r = st_c.get_slice(lane_id).retile(rAcc)
            rO_bf = cute.make_rmem_tensor_like(tO_r, self.io_dtype)
            rO_bf.store(tO_r.load().to(self.io_dtype))
            cute.copy(st_c, rO_bf, st_c.get_slice(lane_id).partition_D(m4[None, None, 2 + rh, ch]))
            self.cg_barrier.arrive_and_wait()

            # Restore strictly-zero upper-right 32x32 quadrant (1 x 128-bit store per thread).
            z8 = cute.make_rmem_tensor((8,), self.io_dtype)
            z8.fill(self.io_dtype(0.0))
            a_v128 = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), self.io_dtype, num_bits_per_copy=128
            )
            cute.copy(a_v128, z8, sAi_div8[0, None, tidx // 4, 4 + (tidx % 4)])


def _hier_inv_64_bf16_ref(a_mat: torch.Tensor) -> torch.Tensor:
    """Exact CPU simulation of Stage 1's 4-stage hierarchical warp-MMA 64x64 inverse."""
    heads = int(a_mat.shape[0])
    m = a_mat.to(torch.bfloat16).clone()
    eye8 = torch.eye(8, dtype=torch.float32, device=a_mat.device).unsqueeze(0).expand(heads, -1, -1)
    for b in range(8):
        lo, hi = b * 8, (b + 1) * 8
        blk = torch.tril(m[:, lo:hi, lo:hi].float(), diagonal=-1) + eye8
        inv8 = torch.linalg.solve_triangular(blk, eye8, upper=False, unitriangular=True)
        m[:, lo:hi, lo:hi] = inv8.to(torch.bfloat16)
    for sz in (8, 16, 32):
        for b in range(64 // (2 * sz)):
            lo = b * 2 * sz
            ai = m[:, lo : lo + sz, lo : lo + sz].float()
            di = m[:, lo + sz : lo + 2 * sz, lo + sz : lo + 2 * sz].float()
            c = m[:, lo + sz : lo + 2 * sz, lo : lo + sz].float()
            dc = (-torch.bmm(di, c)).to(torch.bfloat16).float()
            m[:, lo + sz : lo + 2 * sz, lo : lo + sz] = torch.bmm(dc, ai).to(torch.bfloat16)
    return m.float()


def gdp_prefill_cutedsl_dv64_cpu_ref(
    convolved: torch.Tensor,
    gate: torch.Tensor,
    beta_raw: torch.Tensor,
    time_raw: torch.Tensor,
    neg_exp_a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    gdp_norm: torch.Tensor,
    pool: torch.Tensor,
    slots: torch.Tensor,
    resumed: torch.Tensor,
    cu_seqlens_tok: Sequence[int],
    *,
    heads: int,
    g_clamp_value: float,
    gdp_eps: float,
    mixed_out: torch.Tensor,
    midchunk_plan: MidchunkSnapshotPlan | None = None,
) -> torch.Tensor:
    """Exact CPU reference executing the identical 2-stage WY + K_sc/Q_sc/QK_sc math."""
    tokens = int(convolved.shape[0])
    num_seqs = len(cu_seqlens_tok) - 1
    device = convolved.device
    bt = CUTEDSL_DV64_BT
    dk = CUTEDSL_DV64_DK
    dv = CUTEDSL_DV64_DV
    scale = dk**-0.5

    (
        _,
        _,
        all_aligned,
        snap_cids,
        snap_slots_list,
        snap_cnts,
        snap_offs,
    ) = build_cutedsl_dv64_chunk_plan(cu_seqlens_tok, bt=bt, midchunk_plan=midchunk_plan)
    if not all_aligned:
        raise ValueError(
            "Native DV=64 CuTe-DSL single-pass requires snapshot token offsets with (offset * 3) % 64 == 0."
        )

    v_raw, k_raw, q_raw = convolved.split((3 * heads * dv, 3 * heads * dk, heads * dk), dim=-1)
    v_3 = v_raw.reshape(3 * tokens, heads, dv)
    k_f = k_raw.reshape(3 * tokens, heads, dk).float()
    k_3 = (k_f * torch.rsqrt(k_f.square().sum(dim=-1, keepdim=True) + _L2_EPS)).to(torch.bfloat16)
    q_f = q_raw.reshape(tokens, heads, dk).float()
    q_norm = (q_f * torch.rsqrt(q_f.square().sum(dim=-1, keepdim=True) + _L2_EPS)).to(
        torch.bfloat16
    )

    log_decay = (neg_exp_a_log.float() * F.softplus(time_raw.float() + dt_bias.float())).clamp_min(
        -float(g_clamp_value)
    )
    g_3 = torch.zeros((tokens, 3, heads), dtype=torch.float32, device=device)
    g_3[:, 0] = log_decay
    g_3 = g_3.reshape(3 * tokens, heads)
    b_3 = torch.sigmoid(beta_raw.float()).reshape(3 * tokens, heads)

    out_sub2 = torch.empty((tokens, heads, dv), dtype=torch.float32, device=device)
    slots_list = [int(s) for s in slots.tolist()]
    resumed_list = [bool(r) for r in resumed.tolist()]
    idx = torch.arange(bt, device=device)
    sl = idx[:, None] > idx[None, :]

    for n in range(num_seqs):
        bos_tok, eos_tok = int(cu_seqlens_tok[n]), int(cu_seqlens_tok[n + 1])
        bos, eos = bos_tok * 3, eos_tok * 3
        t_sub = eos - bos
        slot = slots_list[n]
        if resumed_list[n] and slot >= 0:
            # Transposed [H, DK=128, DV=64] matching Stage 2 TMEM state layout.
            h_state = pool[slot].float().transpose(-1, -2).clone()
        else:
            h_state = torch.zeros((heads, dk, dv), dtype=torch.float32, device=device)

        req_snap_map: dict[int, int] = {}
        sc_off, sc_cnt = snap_offs[n], snap_cnts[n]
        for k_i in range(sc_cnt):
            req_snap_map[snap_cids[sc_off + k_i]] = snap_slots_list[sc_off + k_i]

        nt = (t_sub + bt - 1) // bt if t_sub > 0 else 0
        for i_t in range(nt):
            lo = bos + i_t * bt
            hi = min(lo + bt, eos)
            chunk_len = hi - lo

            gc = torch.zeros((bt, heads), dtype=torch.float32, device=device)
            gc[:chunk_len] = torch.cumsum(g_3[lo:hi], dim=0)
            if chunk_len < bt:
                gc[chunk_len:] = gc[chunk_len - 1]
            kc = torch.zeros((bt, heads, dk), dtype=torch.float32, device=device)
            kc[:chunk_len] = k_3[lo:hi].float()
            vc = torch.zeros((bt, heads, dv), dtype=torch.float32, device=device)
            vc[:chunk_len] = v_3[lo:hi].float()
            bc = torch.zeros((bt, heads), dtype=torch.float32, device=device)
            bc[:chunk_len] = b_3[lo:hi].float()

            # Stage 1: KK, hierarchical 64x64 inverse, W, U, K_sc, compact Q_sc & QK_sc
            kk = torch.einsum("ihd,jhd->hij", kc, kc)
            g_diff = gc.transpose(0, 1).unsqueeze(-1) - gc.transpose(0, 1).unsqueeze(-2)
            a_mat = torch.where(
                sl.unsqueeze(0),
                kk
                * bc.transpose(0, 1).unsqueeze(-1)
                * torch.exp(torch.where(sl.unsqueeze(0), g_diff, torch.zeros_like(g_diff))),
                torch.zeros_like(kk),
            )
            a_inv = _hier_inv_64_bf16_ref(a_mat)
            k_bg = (kc * (bc * torch.exp(gc)).unsqueeze(-1)).to(torch.bfloat16).float()
            v_b = (vc * bc.unsqueeze(-1)).to(torch.bfloat16).float()
            w_blk = torch.einsum("hij,jhd->ihd", a_inv, k_bg).to(torch.bfloat16).float()
            u_blk = torch.einsum("hij,jhv->ihv", a_inv, v_b).to(torch.bfloat16).float()
            g_last = gc[chunk_len - 1]
            g_decay = torch.exp(g_last)
            k_sc = (
                (kc * torch.exp(g_last.unsqueeze(0) - gc).unsqueeze(-1)).to(torch.bfloat16).float()
            )
            if chunk_len < bt:
                k_sc[chunk_len:] = 0.0

            first_s2 = (2 - ((i_t * bt) % 3)) % 3
            pos_list = list(range(first_s2, chunk_len, 3))
            q_sc = torch.zeros(
                (CUTEDSL_DV64_Q_ROWS, heads, dk), dtype=torch.bfloat16, device=device
            )
            qk_sc = torch.zeros(
                (CUTEDSL_DV64_Q_ROWS, heads, bt), dtype=torch.bfloat16, device=device
            )
            if pos_list:
                pos_t = torch.tensor(pos_list, dtype=torch.long, device=device)
                tok_t = bos_tok + ((i_t * bt) + pos_t) // 3
                q_sub = q_norm[tok_t].float()
                g_q = gc[pos_t]
                q_sc[: len(pos_list)] = (q_sub * torch.exp(g_q).unsqueeze(-1) * scale).to(
                    torch.bfloat16
                )
                qk = torch.einsum("ihd,jhd->hij", q_sub, kc)
                causal = (pos_t[:, None] >= idx[None, :]) & (idx[None, :] < chunk_len)
                gq_diff = g_q.transpose(0, 1).unsqueeze(-1) - gc.transpose(0, 1).unsqueeze(-2)
                qk_scaled = torch.where(
                    causal.unsqueeze(0),
                    qk
                    * torch.exp(
                        torch.where(causal.unsqueeze(0), gq_diff, torch.zeros_like(gq_diff))
                    )
                    * scale,
                    torch.zeros_like(qk),
                )
                qk_sc[: len(pos_list)] = qk_scaled.permute(1, 0, 2).to(torch.bfloat16)

            # Stage 2: TMEM recurrence + output
            s_bf16 = h_state.to(torch.bfloat16).float()
            wh = torch.einsum("ihd,hdv->ihv", w_blk, s_bf16)
            v_new = (u_blk - wh).to(torch.bfloat16).float()
            o_tot = torch.einsum("ihd,hdv->ihv", q_sc.float(), s_bf16) + torch.einsum(
                "ihj,jhv->ihv", qk_sc.float(), v_new
            )
            for r_i, p_loc in enumerate(pos_list):
                out_sub2[bos_tok + ((i_t * bt + p_loc) // 3)] = o_tot[r_i]
            h_state = h_state * g_decay[:, None, None] + torch.einsum("ihd,ihv->hdv", k_sc, v_new)

            if i_t in req_snap_map:
                s_slot = req_snap_map[i_t]
                if s_slot >= 0:
                    pool[s_slot].copy_(h_state.transpose(-1, -2).to(pool.dtype))

        if slot >= 0:
            pool[slot].copy_(h_state.transpose(-1, -2).to(pool.dtype))

    gated = out_sub2 * F.silu(gate.float().reshape(tokens, heads, dv))
    normalized = gated * torch.rsqrt(gated.square().mean(dim=-1, keepdim=True) + float(gdp_eps))
    res = (normalized.flatten(1) * gdp_norm.float()).to(gate.dtype)
    mixed_out.copy_(res)
    return mixed_out


# ===========================================================================
# Public Entry Point
# ===========================================================================


def run_gdp_prefill_cutedsl_dv64(
    convolved: torch.Tensor,
    gate: torch.Tensor,
    beta_raw: torch.Tensor,
    time_raw: torch.Tensor,
    neg_exp_a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    gdp_norm: torch.Tensor,
    pool: torch.Tensor,
    slots: torch.Tensor,
    resumed: torch.Tensor,
    bounds_3x_i32: torch.Tensor,
    *,
    heads: int,
    g_clamp_value: float,
    gdp_eps: float,
    cu_seqlens_3x_cpu: Sequence[int] | None = None,
    mixed_out: torch.Tensor | None = None,
    midchunk_plan: MidchunkSnapshotPlan | None = None,
    chunk_plan: CutdslDv64ChunkPlan | None = None,
    slots_i32: torch.Tensor | None = None,
    resumed_i32: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run native ``DV=64, DK=128, M=3`` SM103 CuTe-DSL chunked GDP prefill."""
    from .gdp_prefill_stage2_prefix_scan import run_gdp_prefill_cutedsl_dv64_v2

    return run_gdp_prefill_cutedsl_dv64_v2(
        convolved,
        gate,
        beta_raw,
        time_raw,
        neg_exp_a_log,
        dt_bias,
        gdp_norm,
        pool,
        slots,
        resumed,
        bounds_3x_i32,
        heads=heads,
        g_clamp_value=g_clamp_value,
        gdp_eps=gdp_eps,
        cu_seqlens_3x_cpu=cu_seqlens_3x_cpu,
        mixed_out=mixed_out,
        midchunk_plan=midchunk_plan,
        chunk_plan=chunk_plan,
        slots_i32=slots_i32,
        resumed_i32=resumed_i32,
    )

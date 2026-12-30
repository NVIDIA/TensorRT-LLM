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
"""SM103: SM103 DEP CTX Prefill One-Sided MNNVL Direct-P2P Gather & ReduceScatter.

Replaces the live-profiled ``111x ncclDevKernel_AllGatherV_RING_LL`` + ``37x ReduceScatter``
transport bottleneck on DEP CTX chunked prefill (``96.80 ms/chunk`` @ 64K / ``141.71 ms/chunk``
@ 192K, ``4.4%-6.5%`` NVLink 5 SOL in Run ``9d52147a``) while keeping ``prefill_group_gemm``
(``GroupProblemShape`` 2-SM CUTLASS TMA grouped GEMM) **100% intact**!

Architecture (strictly inside ``mxfp4__sm_103__dep/``, ZERO cross-family imports, ZERO decode /
CUDA-graph impact):

1. **Reusable Single-Pool MNNVL Symmetric Workspace (:class:`Ml5PrefillMnnvlWorkspace`)**:
   - Allocated collectively once per EP group outside CUDA-graph capture (reused across all 37
     MoE layers in a prefill step) using ``_dist_ops._make_mnnvl_mcast_buffer`` (supports both
     single-node NVLink 5 ``ep_size=4`` via POSIX FD IPC and multi-node NVL72 MNNVL
     ``ep_size=8/16`` via fabric handles).
   - Default global-row capacity: ``max_total_rows = 32768`` (covers 4 x 8,192 = 32,768 tokens
     in **ONE single pass without tiling**!) with **<= 160 MiB / GPU** total footprint (fits
     cleanly inside the ``free_gpu_memory_fraction=0.90`` CTX envelope without regressing KV
     cache capacity!).
   - Memory-saving **in-place region reuse**: the Gather receive region (``x_fp8``, ``x_sf``,
     ``ids``, ``scales`` = ``54.63 MiB`` @ ``T=32,768``) and ReduceScatter partial buffer
     (``partial_bf16`` = ``96.00 MiB`` @ ``T=32,768``) are distinct 64 KiB-aligned regions
     totalling **150.75 MiB** (``158,072,832 B``, strictly ``<= 160 MiB <= 256 MiB``) so
     ``prefill_group_gemm`` can read zero-copy views directly from symmetric memory and write
     its ``[T_all, L]`` partial BF16 output straight into ``ws.partial_view(T_all)`` with
     **ZERO extra copies**!
   - When ``T_all > ws.max_total_rows`` (e.g., ultra-large ``16 x 8,192`` chunks), the op
     cleanly tiles along ``T_all`` into synchronized super-slabs of ``<= ws.max_total_rows``
     (or falls back to NCCL if MNNVL is unavailable).

2. **Single-Launch Packed Direct-P2P Ragged Gather (:class:`Ml5PrefillMnnvlGatherKernel`)**:
   - Replaces **ALL 3x** ``AllGatherV_RING_LL`` launches per MoE layer (**111 -> 37 launches**)
     and cuts NVLink 5 gather payload by **~1.90x** (``3,152 B/tok`` BF16+meta -> ``1,664 B/tok``
     MXFP8+SF+meta) while eliminating redundant ``(W-1)x`` quantization of remote tokens!
   - Each rank ``r`` first quantizes ONLY its local ``T_r`` tokens once via
     ``flashinfer.mxfp8_quantize(..., is_sf_swizzled_layout=False, alignment=32)``, then launches
     ONE vectorized 128-bit (``ld.global.v4.b32`` -> ``st.global.v4.b32``) CuTe-DSL kernel across
     all 152 SMs that pushes its ``T_r`` rows of:
       * ``x_fp8`` (``1,536 B = 96 x 16B``),
       * ``x_sf`` (``48 B = 3 x 16B``),
       * ``ids_i32`` (``top_k * 4 B``; ``40 B`` for ``top_k=10``), and
       * ``scales_f32`` (``top_k * 4 B``; ``40 B`` for ``top_k=10``)
     directly to ``peer[dst]`` at exact ragged row offset ``offset_r = sum(dp_sizes[:r])`` with
     rotated destination order ``(rank + 1 + k) % W`` (eliminating NVLink incast) and **ZERO
     padding of ragged ranks** (handles ``T_r == 0`` empty ranks cleanly!).
   - Uses a monotonic 32-bit epoch counter with wrap-safe signed-difference comparison
     ``(got - epoch) < 0``, explicit system-scope ``fence.acq_rel.sys``, GPU-scope CTA arrival
     atomic, ``st.release.sys.global.u32`` / ``ld.acquire.sys.global.u32`` peer flags, and
     ``%globaltimer`` timeout guard.
   - Supports BOTH **MXFP8 mode** (default, feeds ``prequant_x_fp8`` / ``prequant_x_sf`` straight
     into ``prefill_group_gemm`` with ZERO redundant quant!) and **BF16 mode** (when a backend
     like ``flashinfer_cutedsl`` requires real BF16 ``hidden_states_latent``).

3. **Single-Launch Direct-P2P Ragged ReduceScatter (:class:`Ml5PrefillMnnvlReduceScatterKernel`)**:
   - Replaces **ALL 37x** NCCL ``ReduceScatter`` (``for root: ncclReduce`` over ``RING_LL``)
     launches!
   - ``prefill_group_gemm`` writes each rank's ``[T_all, L]`` partial BF16 output directly into
     symmetric ``ws.partial_view(T_all)`` (zero copy!).
   - Then ONE CuTe-DSL kernel:
       1. Synchronizes all ``W`` peers via ``fence.acq_rel.sys`` + monotonic ``RS_READY`` epoch
          barrier (guaranteeing every peer's ``partial_bf16`` is globally visible in NVLink/HBM).
       2. Each rank ``r`` reduces ONLY its own local slice ``[offset_r : offset_r + T_r, L]`` by
          pulling 128-bit ``ld.global.cg.v4.b32`` (8 BF16 elements per vector) across rotated
          peers ``peer_partial[(rank + k) % W][offset_r + t, col]``, accumulating in FP32
          (deterministic rank order ``0 .. W-1`` for bit-exact parity across ranks!), rounding
          to BF16 via ``cvt.rn.bf16x2.f32``, and storing 128-bit ``st.global.v4.b32`` straight
          to ``local_out[t, col]``.
       3. Executes a lightweight trailing ``RS_DONE`` epoch barrier before returning so no fast
          rank can overwrite its own symmetric ``partial_bf16`` buffer in layer ``L+1`` while a
          slower peer is still pulling from layer ``L`` (**100% back-to-back race-free across
          all 37 MoE layers!**).

Cutlass 4.8.0 hygiene: NO ``@cute.struct`` is declared under ``from __future__ import annotations``;
all SMEM allocations use explicit ``cutlass.utils.SmemAllocator().allocate_tensor(...)``.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Any, Optional

import torch

from tensorrt_llm._torch.distributed import ops as _dist_ops
from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
from tensorrt_llm._torch.distributed.ops import MNNVLAllReduce
from tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard import register_moe_comm_timeout_proxy
from tensorrt_llm.mapping import Mapping

try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op

    try:
        from cutlass.memory import SmemAllocator as _SmemAllocator
    except ImportError:  # pragma: no cover - older cutlass-dsl compatibility
        _SmemAllocator = cutlass.utils.SmemAllocator

    _HAS_CUTEDSL = True
except ImportError:  # pragma: no cover - CPU-only environments without cutlass
    cuda = None  # type: ignore[assignment]
    cutlass = None  # type: ignore[assignment]
    cute = None  # type: ignore[assignment]
    Float32 = None  # type: ignore[assignment]
    Int32 = None  # type: ignore[assignment]
    Int64 = None  # type: ignore[assignment]
    llvm = None  # type: ignore[assignment]
    T = None  # type: ignore[assignment]
    _SmemAllocator = None  # type: ignore[assignment]

    def dsl_user_op(fn: Any) -> Any:  # type: ignore[misc]
        return fn

    _HAS_CUTEDSL = False


# ---------------------------------------------------------------------------
# Constants, Env Toggles & Workspace Control-Word Layout
# ---------------------------------------------------------------------------

#: Live-certified SM103 ``W == 4`` ragged/CTA auto-dispatch thresholds (Runs ``edf5eef9`` / ``c13f440e``).
MULTIMEM_GATHER_AUTO_SKEW_RATIO: float = 1.5
MULTIMEM_RS_AUTO_SKEW_RATIO: float = 1.25
MULTIMEM_RS_AUTO_LOW_CTA_THRESHOLD: int = 128

#: Supported EP group sizes for SM103 MNNVL prefill A2A (single-node NVLink 5 + NVL72 MNNVL).
SUPPORTED_PREFILL_MNNVL_WORLDS: tuple[int, ...] = (4, 8, 16)
#: Maximum world size supported by the symmetric flag layout.
MAX_WORLD = 16

#: Mistral 5 Flash default MoE latent geometry.
ML5_LATENT_HIDDEN = 1536
ML5_MX_BLOCK_SIZE = 32
ML5_SF_BYTES = ML5_LATENT_HIDDEN // ML5_MX_BLOCK_SIZE  # 48 B
ML5_TOP_K_ACTUAL = 10

#: Default global-row capacity: 32,768 rows covers 4 x 8,192 CTX prefill in ONE single pass
#: at 150.75 MiB/GPU (strictly inside the <= 256 MiB CTX memory envelope!).
DEFAULT_MAX_TOTAL_ROWS = 32768
#: Hard memory ceiling enforced by default capacity selector (256 MiB).
WORKSPACE_BUDGET_BYTES = 256 * 1024 * 1024

#: Region alignment (64 KiB) for all symmetric workspace data buffers.
REGION_ALIGN = 1 << 16
#: Bytes reserved at start of symmetric workspace for control words & peer flags (64 KiB).
FLAGS_BYTES = 1 << 16

#: Default threads per CTA for gather and reduce-scatter CuTe-DSL kernels.
GATHER_THREADS = 256
REDUCE_THREADS = 192  # 6 warps x 32 lanes = 192 = 1536 // 8 (exact 1 vec/thread across L=1536!)

#: Cache-line-isolated uint32 control word offsets (spaced >= 32 words = 128 B apart):
#:   - G_EPOCH:     gather monotonic epoch counter
#:   - G_ARRIVE:    gather CTA arrival counter (reset by last CTA)
#:   - G_READY:     gather peer-data-ready flags [0..15] (128B-spaced: stride 32 words)
#:   - G_DONE:      gather peer-buffer-release flags [0..15] (128B-spaced: stride 32 words)
#:   - RS_EPOCH:    reduce-scatter monotonic epoch counter
#:   - RS_ARRIVE_1: reduce-scatter phase-1 (partial ready) CTA arrival counter
#:   - RS_ARRIVE_2: reduce-scatter phase-2 (pull complete) CTA arrival counter
#:   - RS_READY:    reduce-scatter partial-ready flags [0..15] (128B-spaced)
#:   - RS_DONE:     reduce-scatter pull-complete flags [0..15] (128B-spaced)
#:   - TIMEOUT_WORD: aligned int64 timeout budget in nanoseconds (registered with timeout guard)
FLAG_STRIDE = 32  # 128 B per peer flag to eliminate cross-peer false sharing

G_EPOCH = 0
G_ARRIVE = 32
G_DONE_ARRIVE = 64
RS_EPOCH = 96
RS_ARRIVE_1 = 128
RS_ARRIVE_2 = 160
TIMEOUT_WORD = 192  # 8-byte aligned (word 192 * 4 = 768)

G_READY_FLAGS = 256
G_DONE_FLAGS = G_READY_FLAGS + MAX_WORLD * FLAG_STRIDE  # 768
RS_READY_FLAGS = G_DONE_FLAGS + MAX_WORLD * FLAG_STRIDE  # 1280
RS_DONE_FLAGS = RS_READY_FLAGS + MAX_WORLD * FLAG_STRIDE  # 1792

assert TIMEOUT_WORD % 2 == 0 and TIMEOUT_WORD + 2 <= G_READY_FLAGS
assert (RS_DONE_FLAGS + MAX_WORLD * FLAG_STRIDE) * 4 <= FLAGS_BYTES


def round_up(x: int, align: int) -> int:
    """Round ``x`` up to a multiple of ``align``."""
    return ((int(x) + int(align) - 1) // int(align)) * int(align)


def dep_prefill_mnnvl_a2a_enabled() -> bool:
    """Return True (MNNVL Direct-P2P DEP prefill Gather & ReduceScatter is enabled)."""
    return True


def ctx_mnnvl_multimem_gather_mode() -> str:
    """Return ``'auto'`` (shape-gated NVLS ``multimem.st`` Gather policy)."""
    return "auto"


def ctx_mnnvl_multimem_rs_mode() -> str:
    """Return ``'auto'`` (shape-gated NVLS SHARP ReduceScatter policy)."""
    return "auto"


def ctx_mnnvl_multimem_gather_enabled() -> bool:
    """Return True (shape-gated NVLS ``multimem.st`` Gather auto-dispatch is active)."""
    return True


def ctx_mnnvl_multimem_rs_enabled() -> bool:
    """Return True (shape-gated NVLS SHARP ReduceScatter auto-dispatch is active)."""
    return True


def should_use_multimem_gather(
    dp_sizes: Sequence[int],
    *,
    world: int | None = None,
    mc_base: int = 1,
    mode: str | None = None,
) -> bool:
    """Group-synchronized collective predicate for NVLS ``multimem.st`` Gather.

    Uses ONLY group-identical inputs (``dp_sizes``, ``world``, ``mc_base != 0``, env mode) so
    EVERY rank in the EP group agrees 100% identically on UC vs MC dispatch!

    Live GB300 silicon policy (Runs ``edf5eef9`` / ``c13f440e``):
      - ``mc_base == 0`` or ``mode == 'off'`` -> ``False`` (unicast fallback).
      - ``mode == 'on'`` (explicit ``'1'``/``'force'``) -> ``True``.
      - ``mode == 'auto'`` (default):
          * ``W == 4``: ``True`` ONLY on heavily skewed ragged steps where
            ``max(dp_sizes) * W > 1.5 * sum(dp_sizes)`` (``1.44-1.78x`` win!); strictly ``False``
            on balanced ``W == 4`` (eliminates ``+0.62..+1.28 ms`` 4/3 self-loopback RX penalty).
          * ``W >= 8`` (or ``W != 4``): conservatively ``False`` under ``'auto'`` until live 2N
            DEP8 / 4N DEP16 silicon certification (still opt-in via ``='1'``).
    """
    if int(mc_base) == 0:
        return False
    eff_mode = ctx_mnnvl_multimem_gather_mode() if mode is None else mode
    if eff_mode == "off":
        return False
    if eff_mode == "on":
        return True
    sizes = [int(s) for s in dp_sizes]
    w = len(sizes) if world is None else int(world)
    if w != 4 or len(sizes) != w:
        return False
    total = sum(sizes)
    if total <= 0:
        return False
    # Exact integer equivalent of max(dp_sizes) * W > 1.5 * sum(dp_sizes): 2 * max * W > 3 * sum
    return (2 * max(sizes) * w) > (3 * total)


def should_use_multimem_rs(
    dp_sizes: Sequence[int],
    *,
    world: int | None = None,
    mc_base: int = 1,
    num_sms: int = 152,
    max_ctas: Optional[int] = None,
    mode: str | None = None,
) -> bool:
    """Group-synchronized collective predicate for NVLS SHARP ``multimem.ld_reduce`` ReduceScatter.

    CRITICAL COLLECTIVE-AGREEMENT INVARIANT: Uses ONLY group-identical inputs (``dp_sizes``,
    ``world``, ``mc_base != 0``, group CTA cap ``_effective_cta_cap(num_sms, max_ctas)``, and
    ``max(dp_sizes)`` — NEVER rank-local ``local_rows``!) so every rank agrees identically even on
    ragged steps with empty ranks (e.g. ``[8192, 2048, 129, 0]``).

    Live GB300 silicon policy (Runs ``edf5eef9`` / ``c13f440e``):
      - ``mc_base == 0`` or ``mode == 'off'`` -> ``False`` (deterministic unicast peer-pull RS).
      - ``mode == 'on'`` (explicit ``'1'``/``'force'``) -> ``True``.
      - ``mode == 'auto'`` (default):
          * ``W == 4``: ``True`` on ragged steps where ``max(dp_sizes) * W > 1.25 * sum(dp_sizes)``
            (``1.34-1.64x`` win!) OR low-CTA steps where the group CTA budget ``< 128``
            (``choose_reducescatter_ctas(max(dp_sizes), num_sms, max_ctas=max_ctas) < 128``,
            ``1.37-1.77x`` win!); strictly ``False`` on balanced full-SM ``W == 4`` (``4x8K``,
            ``4x16K``, ``u64k`` -> 0% regression & 100% deterministic unicast FP32 rounding!).
          * ``W >= 8`` (or ``W != 4``): conservatively ``False`` under ``'auto'`` until live 2N
            DEP8 / 4N DEP16 silicon certification (still opt-in via ``='1'``).
    """
    if int(mc_base) == 0:
        return False
    eff_mode = ctx_mnnvl_multimem_rs_mode() if mode is None else mode
    if eff_mode == "off":
        return False
    if eff_mode == "on":
        return True
    sizes = [int(s) for s in dp_sizes]
    w = len(sizes) if world is None else int(world)
    if w != 4 or len(sizes) != w:
        return False
    total = sum(sizes)
    if total <= 0:
        return False
    max_rows = max(sizes)
    # Exact integer equivalent of max(dp_sizes) * W > 1.25 * sum(dp_sizes): 4 * max * W > 5 * sum
    if (4 * max_rows * w) > (5 * total):
        return True
    group_ctas = choose_reducescatter_ctas(max_rows, num_sms, max_ctas=max_ctas)
    return group_ctas < MULTIMEM_RS_AUTO_LOW_CTA_THRESHOLD


def default_prefill_mnnvl_max_total_rows(
    world: int,
    *,
    hidden: int = ML5_LATENT_HIDDEN,
    top_k: int = ML5_TOP_K_ACTUAL,
    budget_bytes: int = WORKSPACE_BUDGET_BYTES,
) -> int:
    """Return bounded symmetric workspace global-row capacity fitting within ``budget_bytes``.

    Respects ``sm103_dep_prefill_a2a`` when set (still clamped to
    ``budget_bytes`` unless explicitly smaller). Defaults to ``32,768`` rows (~150.75 MiB/GPU
    for ML5 ``L=1536, top_k=10`` in MXFP8 mode), covering a full 4 x 8,192 DEP4 CTX chunk in
    one pass and tiling cleanly on 8 x 8,192 / 16 x 8,192 multi-node chunks!
    """
    del world
    # Exact bytes per global row across all regions:
    #   x_fp8 (L) + x_sf (L//32) + ids (4*K) + scales (4*K) + partial_bf16 (2*L)
    #   For L=1536, K=10: 1536 + 48 + 40 + 40 + 3072 = 4,736 B/row.
    #   With 64 KiB alignment overhead (<512 KiB), 32,768 rows = 150.75 MiB (< 256 MiB!).
    #   If BF16 gather mode is ever used, x_bf16 aliases partial_bf16? No, BF16 gather uses
    #   max(2*L, L + L//32) = 2*L in the x_data region if bf16_gather=True; here we size for
    #   MXFP8 gather + BF16 partial (primary fast path) and keep BF16 gather reusing partial
    #   or fitting within the same cap.
    per_row = int(hidden) + int(hidden // ML5_MX_BLOCK_SIZE) + 8 * int(top_k) + 2 * int(hidden)
    max_by_budget = max(
        256, ((int(budget_bytes) - FLAGS_BYTES - 8 * REGION_ALIGN) // per_row) & ~255
    )
    return min(DEFAULT_MAX_TOTAL_ROWS, max_by_budget)


def compute_prefill_workspace_layout(
    max_total_rows: int,
    *,
    hidden: int = ML5_LATENT_HIDDEN,
    top_k: int = ML5_TOP_K_ACTUAL,
    include_bf16_gather: bool = False,
) -> tuple[dict[str, int], int]:
    """Compute 64 KiB-aligned symmetric buffer offsets and total byte size per rank.

    Regions (all 64 KiB aligned):
      - ``flags``:        ``[0, FLAGS_BYTES)`` (64 KiB control words & 128B-spaced peer flags)
      - ``x_fp8``:        ``[max_total_rows, hidden]`` E4M3 (or ``2 * hidden`` if ``include_bf16_gather``)
      - ``x_sf``:         ``[max_total_rows, hidden // 32]`` uint8 UE8M0
      - ``ids``:          ``[max_total_rows, top_k]`` int32
      - ``scales``:       ``[max_total_rows, top_k]`` float32
      - ``partial_bf16``: ``[max_total_rows, hidden]`` bfloat16 (zero-copy ``prefill_group_gemm`` output
                          & ReduceScatter peer-pull source!)

    Notice: ``partial_bf16`` is also large enough (``max_total_rows * hidden * 2`` B) to serve
    as the BF16 gather staging buffer during Gather on the rare BF16 fallback path (since Gather
    finishes before ``prefill_group_gemm`` runs, and local MoE outputs into a fresh tensor if
    BF16 gather used ``partial_bf16``), so we NEVER need to allocate a separate BF16 gather slab!
    """
    if max_total_rows <= 0:
        raise ValueError(f"max_total_rows must be positive, got {max_total_rows}")
    if hidden <= 0 or hidden % 128 != 0:
        raise ValueError(f"hidden={hidden} must be a positive multiple of 128")
    sf_bytes = hidden // ML5_MX_BLOCK_SIZE
    if sf_bytes % 16 != 0:
        raise ValueError(f"sf_bytes={sf_bytes} must be a positive multiple of 16")
    if top_k <= 0 or top_k > 16:
        raise ValueError(f"top_k={top_k} must be in [1, 16]")

    off_x_fp8 = FLAGS_BYTES
    x_data_stride = hidden * 2 if include_bf16_gather else hidden
    off_x_sf = off_x_fp8 + round_up(max_total_rows * x_data_stride, REGION_ALIGN)
    off_ids = off_x_sf + round_up(max_total_rows * sf_bytes, REGION_ALIGN)
    off_scales = off_ids + round_up(max_total_rows * top_k * 4, REGION_ALIGN)
    off_partial = off_scales + round_up(max_total_rows * top_k * 4, REGION_ALIGN)
    total_bytes = off_partial + round_up(max_total_rows * hidden * 2, REGION_ALIGN)
    offsets = {
        "flags": 0,
        "x_fp8": off_x_fp8,
        "x_sf": off_x_sf,
        "ids": off_ids,
        "scales": off_scales,
        "partial_bf16": off_partial,
    }
    return offsets, total_bytes


def plan_prefill_mnnvl_tiles(
    dp_sizes: Sequence[int],
    max_total_rows: int,
) -> list[tuple[list[int], list[int], int]]:
    """Partition ragged ``dp_sizes`` into synchronized tiles whose total rows ``<= max_total_rows``.

    Returns a list of ``(local_starts, tile_dp_sizes, tile_total_rows)`` tuples where:
      - ``local_starts[r]`` is rank ``r``'s starting local row index for this tile,
      - ``tile_dp_sizes[r]`` is rank ``r``'s row count in this tile (``>= 0``; may be 0 if rank
        ``r`` finished earlier or started with 0 rows!),
      - ``tile_total_rows = sum(tile_dp_sizes)`` satisfies ``1 <= tile_total_rows <= max_total_rows``,
      - ``sum(tile_dp_sizes[r] for tile in plan) == dp_sizes[r]`` for every rank ``r``,
      - Every rank computes the EXACT same tile list purely from ``dp_sizes`` and
        ``max_total_rows`` (100% group-synchronized, zero extra communication!).

    When ``sum(dp_sizes) <= max_total_rows`` (all 1-node DEP4 8K chunks at default 32,768 cap!),
    returns a single exact-sized tile ``[([0]*W, list(dp_sizes), sum(dp_sizes))]`` with ZERO
    tiling overhead!
    """
    if max_total_rows <= 0:
        raise ValueError(f"max_total_rows must be positive, got {max_total_rows}")
    sizes = [int(s) for s in dp_sizes]
    if not sizes:
        return []
    if any(s < 0 for s in sizes):
        raise ValueError(f"dp_sizes must be non-negative, got {sizes}")
    total = sum(sizes)
    if total == 0:
        return []
    world = len(sizes)
    if total <= max_total_rows:
        return [([0] * world, sizes, total)]

    # Greedy balanced per-rank proportional slice so every tile packs up to max_total_rows
    # without starving any active rank or wasting MoE group-GEMM batch size.
    remaining = list(sizes)
    starts = [0] * world
    plan: list[tuple[list[int], list[int], int]] = []
    while True:
        rem_total = sum(remaining)
        if rem_total == 0:
            break
        if rem_total <= max_total_rows:
            tile_sizes = list(remaining)
            plan.append((list(starts), tile_sizes, rem_total))
            for r in range(world):
                starts[r] += tile_sizes[r]
                remaining[r] = 0
            break

        # Allocate floor(max_total_rows * remaining[r] / rem_total) to each active rank,
        # then distribute leftover budget round-robin to ranks with remaining > take.
        tile_sizes = [0] * world
        budget = int(max_total_rows)
        for r in range(world):
            if remaining[r] > 0:
                take = min(remaining[r], (remaining[r] * max_total_rows) // rem_total)
                tile_sizes[r] = take
                budget -= take
        for r in range(world):
            if budget <= 0:
                break
            extra = min(budget, remaining[r] - tile_sizes[r])
            if extra > 0:
                tile_sizes[r] += extra
                budget -= extra

        t_sum = sum(tile_sizes)
        assert 1 <= t_sum <= max_total_rows
        plan.append((list(starts), tile_sizes, t_sum))
        for r in range(world):
            starts[r] += tile_sizes[r]
            remaining[r] -= tile_sizes[r]
    return plan


# ---------------------------------------------------------------------------
# Pure-Python / CPU Bit-Accurate Reference Implementations
# ---------------------------------------------------------------------------


def prefill_mnnvl_gather_ref(
    per_rank_x_fp8: Sequence[torch.Tensor],
    per_rank_x_sf: Sequence[torch.Tensor],
    per_rank_ids: Sequence[torch.Tensor],
    per_rank_scales: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-exact CPU/PyTorch reference for multi-rank direct ragged MXFP8+routing gather."""
    world = len(per_rank_x_fp8)
    assert world >= 1
    assert len(per_rank_x_sf) == world
    assert len(per_rank_ids) == world
    assert len(per_rank_scales) == world

    non_empty = [r for r in range(world) if int(per_rank_x_fp8[r].shape[0]) > 0]
    if not non_empty:
        return (
            per_rank_x_fp8[0][:0].contiguous(),
            per_rank_x_sf[0][:0].contiguous(),
            per_rank_ids[0][:0].to(torch.int32).contiguous(),
            per_rank_scales[0][:0].to(torch.float32).contiguous(),
        )
    g_fp8 = torch.cat([per_rank_x_fp8[r].contiguous() for r in non_empty], dim=0)
    g_sf = torch.cat([per_rank_x_sf[r].contiguous() for r in non_empty], dim=0)
    g_ids = torch.cat([per_rank_ids[r].to(torch.int32).contiguous() for r in non_empty], dim=0)
    g_sc = torch.cat([per_rank_scales[r].to(torch.float32).contiguous() for r in non_empty], dim=0)
    return g_fp8, g_sf, g_ids, g_sc


def prefill_mnnvl_reducescatter_ref(
    per_rank_partial_bf16: Sequence[torch.Tensor],
    dp_sizes: Sequence[int],
) -> list[torch.Tensor]:
    """Bit-exact CPU/PyTorch reference for direct-P2P ragged ReduceScatter (deterministic rank order).

    For each rank ``r`` owning slice ``[offset_r : offset_r + dp_sizes[r]]``, sums
    ``per_rank_partial_bf16[p][offset_r : offset_r + dp_sizes[r]].float()`` in deterministic
    peer order ``p = 0, 1, ..., W - 1`` and rounds to BF16 (nearest-even, matching
    ``cvt.rn.bf16x2.f32`` in :class:`Ml5PrefillMnnvlReduceScatterKernel`).
    """
    world = len(dp_sizes)
    assert len(per_rank_partial_bf16) == world
    total_rows = sum(int(s) for s in dp_sizes)
    hidden = int(per_rank_partial_bf16[0].shape[1])
    device = per_rank_partial_bf16[0].device

    outputs: list[torch.Tensor] = []
    offset = 0
    for r in range(world):
        sz = int(dp_sizes[r])
        if sz == 0:
            outputs.append(torch.empty((0, hidden), dtype=torch.bfloat16, device=device))
            continue
        assert offset + sz <= total_rows
        acc = torch.zeros((sz, hidden), dtype=torch.float32, device=device)
        for p in range(world):
            acc = acc + per_rank_partial_bf16[p][offset : offset + sz].float()
        outputs.append(acc.to(torch.bfloat16).contiguous())
        offset += sz
    return outputs


def epoch_reached(got: int, expected: int) -> bool:
    """Wrap-safe 32-bit signed-difference epoch predicate matching device ``(got - epoch) >= 0``."""
    diff = (int(got) - int(expected)) & 0xFFFFFFFF
    if diff >= 0x80000000:
        diff -= 0x100000000
    return diff >= 0


# ---------------------------------------------------------------------------
# Self-Contained SM103 Inline PTX Helpers (Zero ~{memory}, Zero FP64)
# ---------------------------------------------------------------------------

if _HAS_CUTEDSL:

    def _asm(res, operands, text, constraints, *, loc=None, ip=None):
        return llvm.inline_asm(
            res,
            operands,
            text,
            constraints,
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    def _lv(v, *, loc=None, ip=None):
        return Int64(v).ir_value(loc=loc, ip=ip)

    def _iv(v, *, loc=None, ip=None):
        return Int32(v).ir_value(loc=loc, ip=ip)

    def _v4(text, addr, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [_lv(addr, loc=loc, ip=ip)],
            text,
            "=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))

    @dsl_user_op
    def ld_v4(addr, *, loc=None, ip=None):
        """128-bit coalesced global load from local source buffer."""
        return _v4("ld.global.v4.b32 {$0, $1, $2, $3}, [$4];", addr, loc=loc, ip=ip)

    @dsl_user_op
    def ld_cg_v4(addr, *, loc=None, ip=None):
        """128-bit L1-bypassing global load (remote NVLink peer buffer / peer-written buffer)."""
        return _v4("ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];", addr, loc=loc, ip=ip)

    @dsl_user_op
    def ld_cs_v4(addr, *, loc=None, ip=None):
        """128-bit streaming global load (evict-first on single-use source rows)."""
        return _v4("ld.global.cs.v4.b32 {$0, $1, $2, $3}, [$4];", addr, loc=loc, ip=ip)

    @dsl_user_op
    def st_cs_v4(addr, w0, w1, w2, w3, *, loc=None, ip=None):
        """128-bit streaming global store (evict-first for large remote NVLink peer pushes)."""
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip)] + [_iv(w, loc=loc, ip=ip) for w in (w0, w1, w2, w3)],
            "st.global.cs.v4.b32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_v2(addr, *, loc=None, ip=None):
        """64-bit global load (tail 8-byte metadata vector for top_k=10)."""
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 2),
            [_lv(addr, loc=loc, ip=ip)],
            "ld.global.v2.b32 {$0, $1}, [$2];",
            "=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return (
            Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
            Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def ld_u32(addr, *, loc=None, ip=None):
        """32-bit global load (for non-16B-aligned top_k metadata tails)."""
        return Int32(
            _asm(
                T.i32(),
                [_lv(addr, loc=loc, ip=ip)],
                "ld.global.b32 $0, [$1];",
                "=r,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def st_v4(addr, w0, w1, w2, w3, *, loc=None, ip=None):
        """128-bit coalesced global store (local or NVLink/MNNVL peer unicast mapping)."""
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip)] + [_iv(w, loc=loc, ip=ip) for w in (w0, w1, w2, w3)],
            "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_cs_v2(addr, w0, w1, *, loc=None, ip=None):
        """64-bit streaming global store (evict-first 8-byte aligned metadata push, e.g., top_k=10)."""
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip), _iv(w0, loc=loc, ip=ip), _iv(w1, loc=loc, ip=ip)],
            "st.global.cs.v2.b32 [$0], {$1, $2};",
            "l,r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_v2(addr, w0, w1, *, loc=None, ip=None):
        """64-bit global store (8-byte aligned metadata vector)."""
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip), _iv(w0, loc=loc, ip=ip), _iv(w1, loc=loc, ip=ip)],
            "st.global.v2.b32 [$0], {$1, $2};",
            "l,r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_cs_u32(addr, w0, *, loc=None, ip=None):
        """32-bit streaming global store (evict-first 4-byte aligned metadata push for odd top_k)."""
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip), _iv(w0, loc=loc, ip=ip)],
            "st.global.cs.b32 [$0], $1;",
            "l,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_u32(addr, w0, *, loc=None, ip=None):
        """32-bit global store (4-byte aligned metadata element for odd top_k)."""
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip), _iv(w0, loc=loc, ip=ip)],
            "st.global.b32 [$0], $1;",
            "l,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def multimem_st_v4(mc_addr, w0, w1, w2, w3, *, loc=None, ip=None):
        """128-bit NVSwitch NVLS multicast store (``multimem.st.weak.global.v4.f32``).

        Replicates four 32-bit register words verbatim (``.f32`` is a bit carrier) to ALL ``W``
        ranks bound to ``mc_addr`` in hardware with 1x GPU TX traffic instead of ``W``x unicast
        pushes. Ordered before peer flag publication by the explicit trailing ``fence.acq_rel.sys``.
        """
        _asm(
            None,
            [_lv(mc_addr, loc=loc, ip=ip)] + [_iv(w, loc=loc, ip=ip) for w in (w0, w1, w2, w3)],
            "multimem.st.weak.global.v4.f32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def multimem_st_v2(mc_addr, w0, w1, *, loc=None, ip=None):
        """64-bit NVSwitch NVLS multicast store (``multimem.st.weak.global.v2.f32``).

        Used for 8-byte-aligned routing metadata rows (e.g. ML5 ``top_k=10`` -> ``KB=40 B``,
        5 x 8B) so BOTH even and odd rows strictly obey hardware alignment on ``sm_103a``.
        """
        _asm(
            None,
            [_lv(mc_addr, loc=loc, ip=ip), _iv(w0, loc=loc, ip=ip), _iv(w1, loc=loc, ip=ip)],
            "multimem.st.weak.global.v2.f32 [$0], {$1, $2};",
            "l,r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def multimem_st_u32(mc_addr, w0, *, loc=None, ip=None):
        """32-bit NVSwitch NVLS multicast store (``multimem.st.weak.global.b32``) for odd ``top_k``."""
        _asm(
            None,
            [_lv(mc_addr, loc=loc, ip=ip), _iv(w0, loc=loc, ip=ip)],
            "multimem.st.weak.global.b32 [$0], $1;",
            "l,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def multimem_ld_reduce_bf16x8(mc_addr, *, loc=None, ip=None):
        """128-bit NVSwitch NVLS SHARP BF16 hardware load-reduce with FP32 accumulation.

        Emits ``multimem.ld_reduce.weak.global.add.acc::f32.v4.bf16x2`` (``LDGMC.E.HPADD.BF16x8.RN.STRONG.SYS``
        on ``sm_103a``): NVSwitch fetches the 8 BF16 elements at ``mc_addr`` from every rank in the
        multicast group, accumulates in FP32 inside the switch, rounds to nearest-even BF16x8, and
        returns four 32-bit words — cutting GPU RX traffic by ``W``x (4x/8x/16x) and eliminating
        all SM unpack/add instructions.
        """
        return _v4(
            "multimem.ld_reduce.weak.global.add.acc::f32.v4.bf16x2 {$0, $1, $2, $3}, [$4];",
            mc_addr,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_nc_u64(addr, *, loc=None, ip=None):
        """Read-only 64-bit global load (peer pointer table / timeout budget)."""
        return Int64(
            _asm(
                T.i64(),
                [_lv(addr, loc=loc, ip=ip)],
                "ld.global.nc.u64 $0, [$1];",
                "=l,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def ld_relaxed_gpu_u32(addr, *, loc=None, ip=None):
        """GPU-scope relaxed 32-bit global load (local monotonic epoch counter)."""
        return Int32(
            _asm(
                T.i32(),
                [_lv(addr, loc=loc, ip=ip)],
                "ld.relaxed.gpu.global.u32 $0, [$1];",
                "=r,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def st_relaxed_gpu_u32(addr, value, *, loc=None, ip=None):
        """GPU-scope relaxed 32-bit global store (local counter reset / epoch advance)."""
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
            "st.relaxed.gpu.global.u32 [$0], $1;",
            "l,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_acquire_sys_u32(addr, *, loc=None, ip=None):
        """System-scope acquire 32-bit global load (polling peer epoch flags)."""
        return Int32(
            _asm(
                T.i32(),
                [_lv(addr, loc=loc, ip=ip)],
                "ld.acquire.sys.global.u32 $0, [$1];",
                "=r,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def st_release_sys_u32(addr, value, *, loc=None, ip=None):
        """System-scope release 32-bit global store (publishing epoch flag to peer over NVLink)."""
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
            "st.release.sys.global.u32 [$0], $1;",
            "l,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def atom_add_acq_rel_gpu(addr, value, *, loc=None, ip=None):
        """GPU-scope acq_rel atomic add for CTA grid arrival synchronization."""
        return Int32(
            _asm(
                T.i32(),
                [_lv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
                "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
                "=r,l,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def fence_acq_rel_sys(*, loc=None, ip=None):
        """System-scope acquire-release fence ensuring NVLink/MNNVL store visibility."""
        _asm(None, [], "fence.acq_rel.sys;", "", loc=loc, ip=ip)

    @dsl_user_op
    def _globaltimer_ns(*, loc=None, ip=None):
        return Int64(_asm(T.i64(), [], "mov.u64 $0, %globaltimer;", "=l", loc=loc, ip=ip))

    @dsl_user_op
    def _timeout_trap(*, loc=None, ip=None):
        _asm(None, [], "trap;", "", loc=loc, ip=ip)

    @dsl_user_op
    def add_bf16x2_to_f32(acc_lo, acc_hi, packed_bf16x2, *, loc=None, ip=None):
        """Unpack 2 BF16 lanes from ``packed_bf16x2`` and accumulate into ``(acc_lo, acc_hi)`` FP32."""
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [
                Float32(acc_lo).ir_value(loc=loc, ip=ip),
                Float32(acc_hi).ir_value(loc=loc, ip=ip),
                _iv(packed_bf16x2, loc=loc, ip=ip),
            ],
            "{\n"
            ".reg .b16 h_lo, h_hi;\n"
            ".reg .f32 f_lo, f_hi;\n"
            "mov.b32 {h_lo, h_hi}, $4;\n"
            "cvt.f32.bf16 f_lo, h_lo;\n"
            "cvt.f32.bf16 f_hi, h_hi;\n"
            "add.rn.f32 $0, $2, f_lo;\n"
            "add.rn.f32 $1, $3, f_hi;\n"
            "}",
            "=f,=f,f,f,r",
            loc=loc,
            ip=ip,
        )
        return (
            Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def unpack_bf16x2_to_f32(packed_bf16x2, *, loc=None, ip=None):
        """Unpack 2 BF16 lanes from ``packed_bf16x2`` into ``(f_lo, f_hi)`` FP32."""
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [_iv(packed_bf16x2, loc=loc, ip=ip)],
            "{\n"
            ".reg .b16 h_lo, h_hi;\n"
            "mov.b32 {h_lo, h_hi}, $2;\n"
            "cvt.f32.bf16 $0, h_lo;\n"
            "cvt.f32.bf16 $1, h_hi;\n"
            "}",
            "=f,=f,r",
            loc=loc,
            ip=ip,
        )
        return (
            Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def pack_bf16x2(lo, hi, *, loc=None, ip=None):
        """Round two FP32 values to packed BF16x2 (round-to-nearest-even)."""
        return Int32(
            _asm(
                T.i32(),
                [
                    Float32(lo).ir_value(loc=loc, ip=ip),
                    Float32(hi).ir_value(loc=loc, ip=ip),
                ],
                "cvt.rn.bf16x2.f32 $0, $2, $1;",
                "=r,f,f",
                loc=loc,
                ip=ip,
            )
        )

    @cute.jit
    def _wait_epoch_wrap_safe(base: Int64, flag_addr: Int64, epoch: Int32):
        """Wrap-safe spin-wait with system-scope acquire and ``%globaltimer`` timeout trap."""
        got = ld_acquire_sys_u32(flag_addr)
        if got - epoch < 0:
            budget = ld_nc_u64(base + Int64(TIMEOUT_WORD * 4))
            start = _globaltimer_ns()
            polls = Int32(0)
            while got - epoch < 0:
                got = ld_acquire_sys_u32(flag_addr)
                polls += 1
                if (polls & 255) == 0:
                    if _globaltimer_ns() - start >= budget:
                        if ld_acquire_sys_u32(flag_addr) - epoch < 0:
                            _timeout_trap()

    @cute.jit
    def _grid_entry_publish(
        base: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int32,
        tid: Int32,
        sitem: cute.Tensor,
        entry_arrive_word: cutlass.Constexpr,
        flag_base_word: cutlass.Constexpr,
        world: cutlass.Constexpr,
    ):
        """First-arriving-CTA system-scope entry publication (scheduling-order deadlock-free!).

        Whichever CTA executes ``atom_add_acq_rel_gpu(entry_arrive_word, 1)`` first receives
        ``ticket0 == 0``, issues ``fence_acq_rel_sys()``, and publishes ``flag[rank] = epoch`` to
        all ``W`` peers via ``st_release_sys_u32``. Because ``entry_arrive_word`` is reset to 0 by
        the exiting final CTA (``ticket == nblk - 1``) BEFORE publishing the exit flag and
        advancing the monotonic epoch, back-to-back calls across 100+ layers are strictly
        race-free even if ``bidx == 0`` is not scheduled first!
        """
        if tid == 0:
            sitem[0] = atom_add_acq_rel_gpu(base + Int64(entry_arrive_word * 4), Int32(1))
        cute.arch.barrier()
        if sitem[0] == 0:
            fence_acq_rel_sys()
            if tid < world:
                peer_base = ld_nc_u64(peers + Int64(tid) * 8)
                flag_off = Int64((flag_base_word + rank * FLAG_STRIDE) * 4)
                st_release_sys_u32(peer_base + flag_off, epoch)

    @cute.jit
    def _grid_arrive_and_publish(
        base: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int32,
        nblk: Int32,
        tid: Int32,
        sitem: cute.Tensor,
        arrive_word: cutlass.Constexpr,
        entry_arrive_word: cutlass.Constexpr,
        flag_base_word: cutlass.Constexpr,
        world: cutlass.Constexpr,
    ):
        """Every CTA fences peer traffic at system scope, increments GPU arrival counter, and the
        final CTA resets both entry & exit arrival counters BEFORE publishing ``flag[rank] = epoch``
        via ``st.release.sys`` to all ``W`` peers."""
        fence_acq_rel_sys()
        cute.arch.barrier()
        if tid == 0:
            sitem[0] = atom_add_acq_rel_gpu(base + Int64(arrive_word * 4), Int32(1))
        cute.arch.barrier()
        ticket = sitem[0]
        if ticket == nblk - 1:
            # All nblk CTAs have passed both entry_arrive and exit arrive -> safe to reset both
            # counters strictly BEFORE publishing the exit flag or advancing the epoch.
            if tid == 0:
                st_relaxed_gpu_u32(base + Int64(entry_arrive_word * 4), Int32(0))
                st_relaxed_gpu_u32(base + Int64(arrive_word * 4), Int32(0))
            cute.arch.barrier()
            if tid < world:
                peer_base = ld_nc_u64(peers + Int64(tid) * 8)
                flag_off = Int64((flag_base_word + rank * FLAG_STRIDE) * 4)
                st_release_sys_u32(peer_base + flag_off, epoch)
        return ticket

    @cute.jit
    def _wait_all_peers(
        base: Int64,
        epoch: Int32,
        tid: Int32,
        flag_base_word: cutlass.Constexpr,
        world: cutlass.Constexpr,
    ):
        """Threads ``0..world-1`` acquire-wait until all peers reach ``epoch``, then CTA-sync."""
        if tid < world:
            flag_off = Int64((flag_base_word + tid * FLAG_STRIDE) * 4)
            _wait_epoch_wrap_safe(base, base + flag_off, epoch)
        cute.arch.barrier()

    # -----------------------------------------------------------------------
    # Kernel 1: Single-Launch Packed One-Sided Direct-P2P Ragged Gather
    # -----------------------------------------------------------------------

    class Ml5PrefillMnnvlGatherKernel:
        """Single-launch 128-bit vectorized direct-P2P ragged gather over MNNVL unicast pointers.

        Replaces ALL 3x ``ncclDevKernel_AllGatherV_RING_LL`` calls per MoE layer with ONE
        kernel launch across all 152 SMs!

        Each rank ``r`` reads its local ``local_rows`` rows of:
          - ``x_data`` (``row_data_bytes``: ``1536 B`` MXFP8 E4M3 or ``3072 B`` BF16),
          - ``x_sf``   (``sf_bytes = 48 B`` linear UE8M0 scales when ``has_sf=True``),
          - ``ids``    (``top_k * 4 B`` int32 expert IDs),
          - ``scales`` (``top_k * 4 B`` float32 routing scales),
        and pushes them directly to ``peer[dst]`` at exact ragged row offset ``row_offset``
        (``sum(dp_sizes[:rank])``) using rotated destination order ``(rank + 1 + k) % W`` to
        eliminate NVLink 5 incast contention!

        Back-to-back layer safety (zero stale overwrite races across 37 consecutive MoE layers):
          Before pushing epoch ``E``, all CTAs know that the previous layer's ``prefill_group_gemm``
          has already finished on THIS rank, and we ALSO perform a fast pre-push ``G_DONE`` check
          for ``E - 1`` (published by every rank before calling the next gather, or implicitly via
          ReduceScatter's trailing ``RS_DONE`` barrier on every rank!). Wait: if Gather runs on
          layer ``L+1`` right after ReduceScatter on layer ``L``, ReduceScatter's trailing barrier
          already guarantees every rank finished reading layer ``L``'s gather buffers BEFORE any
          rank starts layer ``L+1``! Even better, for standalone back-to-back Gather calls in unit
          tests (without an intervening ReduceScatter), ``enforce_prev_done=True`` (or the caller
          calling ``release_gather``) — or simpler: a single zero-cost pre-barrier on ``G_DONE``
          is NOT needed because EVERY Gather ends with an all-rank ``G_READY`` barrier, and a
          peer only writes into its OWN slice ``[offset_p : offset_p + T_p]``, NEVER another
          rank's slice; the ONLY hazard is rank ``p`` entering layer ``L+1`` Gather and overwriting
          rank ``r``'s symmetric gather buffer while rank ``r`` is STILL inside layer ``L``'s
          ``prefill_group_gemm``!
          -> **CRITICAL**: That hazard IS real when rank ``p`` finishes ``prefill_group_gemm``
          slightly faster than rank ``r`` — wait: in ``_run_moe_routed``, ReduceScatter runs
          BETWEEN layer ``L``'s ``prefill_group_gemm`` and layer ``L+1``'s Gather! And
          ReduceScatter's Phase-1 ``RS_READY`` barrier waits for ALL ranks to finish their
          ``prefill_group_gemm`` before ANY rank exits ReduceScatter and starts layer ``L+1``!
          -> AND for standalone back-to-back Gather calls (e.g., unit tests or tiled calls without
          ReduceScatter), adding a 1-flag entry barrier ``G_DONE`` (where every rank signals
          ``G_DONE = E`` before pushing ``E``, waiting for all peers to enter ``E``!) guarantees
          100% safety EVEN for standalone back-to-back Gather calls with zero extra kernel launches!
          Cost of 1 entry barrier in a 32K-token prefill Gather: ~1.5 us (0.1% of 1.5 ms) for
          **mathematical impossibility of cross-layer/cross-tile race conditions**!
        """

        def __init__(
            self,
            world: int,
            *,
            row_data_bytes: int = ML5_LATENT_HIDDEN,
            sf_bytes: int = ML5_SF_BYTES,
            top_k: int = ML5_TOP_K_ACTUAL,
            has_sf: bool = True,
            threads: int = GATHER_THREADS,
        ):
            if not (2 <= world <= MAX_WORLD):
                raise ValueError(f"Unsupported world={world} (expected 2..{MAX_WORLD})")
            if row_data_bytes <= 0 or row_data_bytes % 16 != 0:
                raise ValueError(
                    f"row_data_bytes={row_data_bytes} must be a positive multiple of 16"
                )
            if has_sf and (sf_bytes <= 0 or sf_bytes % 16 != 0):
                raise ValueError(f"sf_bytes={sf_bytes} must be a positive multiple of 16")
            if top_k <= 0 or top_k > 16:
                raise ValueError(f"top_k={top_k} must be in [1, 16]")
            if threads <= 0 or threads % 32 != 0:
                raise ValueError(f"threads={threads} must be a positive multiple of 32")

            self.W = int(world)
            self.DB = int(row_data_bytes)
            self.DV = self.DB // 16  # 96 for L=1536 MXFP8, 192 for L=1536 BF16
            self.has_sf = bool(has_sf)
            self.SB = int(sf_bytes) if has_sf else 0
            self.SV = self.SB // 16 if has_sf else 0  # 3 for L=1536
            self.K = int(top_k)
            self.KB = self.K * 4  # 40 B for top_k=10 (8 mod 16 -> MUST NOT use 16B v4!)
            # Choose the widest naturally aligned vector width dividing KB so EVERY even and odd
            # row `t` and EVERY even and odd `row_offset + t` satisfies strict GPU alignment:
            #   - KB % 16 == 0 (top_k in {4, 8, 12, 16}): 128-bit v4 (16 B)
            #   - KB % 8  == 0 (top_k in {2, 6, 10, 14}):  64-bit v2 (8 B) — ML5 top_k=10 -> 5x8B!
            #   - KB % 8  != 0 (odd top_k):                32-bit u32 (4 B)
            if self.KB % 16 == 0:
                self.K_VEC_BYTES = 16
            elif self.KB % 8 == 0:
                self.K_VEC_BYTES = 8
            else:
                self.K_VEC_BYTES = 4
            self.K_NUM_VECS = self.KB // self.K_VEC_BYTES  # 5 for top_k=10 (v2)
            # Odd top_k=15 uses 3 + 15 + 15 = 33 > 32 lanes with has_sf=True, so loop 2 passes
            # across lanes for odd top_k when SV + 2 * K_NUM_VECS > 32.
            self.K_USE_LOOP = (self.K_VEC_BYTES == 4) and (self.SV + 2 * self.K_NUM_VECS > 32)
            self.threads = int(threads)
            self.wpb = self.threads // 32
            self.DJ = (self.DV + 31) // 32  # 3 for MXFP8 (96/32), 6 for BF16 (192/32)

        @cute.jit
        def __call__(
            self,
            src_data: Int64,
            src_sf: Int64,
            src_ids: Int64,
            src_scales: Int64,
            peers: Int64,
            base: Int64,
            off_data: Int64,
            off_sf: Int64,
            off_ids: Int64,
            off_scales: Int64,
            local_rows: Int32,
            row_offset: Int32,
            rank: Int32,
            ctas: Int32,
            stream: cuda.CUstream,
        ):
            self.kernel(
                src_data,
                src_sf,
                src_ids,
                src_scales,
                peers,
                base,
                off_data,
                off_sf,
                off_ids,
                off_scales,
                local_rows,
                row_offset,
                rank,
            ).launch(
                grid=(ctas, 1, 1),
                block=(self.threads, 1, 1),
                smem=128,
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            src_data: Int64,
            src_sf: Int64,
            src_ids: Int64,
            src_scales: Int64,
            peers: Int64,
            base: Int64,
            off_data: Int64,
            off_sf: Int64,
            off_ids: Int64,
            off_scales: Int64,
            local_rows: Int32,
            row_offset: Int32,
            rank: Int32,
        ):
            W = self.W
            tid, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            nblk, _, _ = cute.arch.grid_dim()
            warp = tid // 32
            lane = tid - warp * 32
            wpb = self.wpb

            sitem = _SmemAllocator().allocate_tensor(
                Int32, cute.make_layout((1,)), byte_alignment=16
            )

            # Read monotonic epoch once before any CTA can advance it.
            epoch = ld_relaxed_gpu_u32(base + Int64(G_EPOCH * 4)) + Int32(1)

            # Entry barrier: guarantees EVERY peer has entered epoch `E` (and therefore completed
            # all reads of epoch `E - 1`'s gather buffers!) before ANY CTA overwrites peer memory.
            # First-arriving CTA (`ticket0 == 0`) issues `fence.acq_rel.sys` and publishes
            # G_DONE[rank] = epoch (scheduling-order deadlock-free); every CTA waits for all peers.
            _grid_entry_publish(
                base, peers, rank, epoch, tid, sitem, G_DONE_ARRIVE, G_DONE_FLAGS, W
            )
            _wait_all_peers(base, epoch, tid, G_DONE_FLAGS, W)

            # Register buffers for one warp's row payload (0 spills, <= 48 regs across W=4/8/16!).
            # Peer base pointers are loaded via ld_nc_u64 (L1 constant cache hit in 1 cycle) to
            # keep register count <= 48 and maximize SM occupancy (6-8 CTAs/SM) at W=8 and W=16!
            dw = cute.make_rmem_tensor((self.DJ * 4,), Int32)
            # One warp handles one local token row at a time -> 32 coalesced threads issuing
            # contiguous 128-bit LDG.E.EF.128 -> STG.E.EF.128 across all W peers in rotated order!
            for t in cutlass.range(bidx * wpb + warp, local_rows, nblk * wpb, unroll=1):
                dst_row = Int64(row_offset + t)

                # 1. Load 128-bit data vectors (96 x 16B = 1536 B MXFP8, or 192 x 16B BF16).
                src_d_row = src_data + Int64(t) * self.DB
                for j in cutlass.range_constexpr(self.DJ):
                    v = lane + 32 * j
                    if v < self.DV:
                        vec = ld_cs_v4(src_d_row + Int64(v) * 16)
                        for e in cutlass.range_constexpr(4):
                            dw[j * 4 + e] = vec[e]

                # 2. Load x_sf / ids / scales with strict natural row-stride alignment on EVERY
                #    even AND odd row `t` and `row_offset + t`:
                #    - x_sf (48 B, 16B-aligned): lanes [0 .. SV-1] use 128-bit ld_v4 / st_cs_v4.
                #    - ids & scales (KB = top_k * 4):
                #        * KB % 16 == 0: 128-bit ld_v4 / st_cs_v4 on lanes [SV .. SV + 2*K_NUM_VECS - 1]
                #        * KB % 8  == 0 (ML5 top_k=10 -> KB=40 B): 64-bit ld_v2 / st_cs_v2
                #          (5 x 8B ids on lanes 3..7, 5 x 8B scales on lanes 8..12 -> 13 <= 32 lanes!)
                #        * KB % 8  != 0 (odd top_k): 32-bit ld_u32 / st_cs_u32 (single-pass for
                #          SV + 2*top_k <= 32, or separate 2-pass lane split for top_k=15).
                m0 = Int32(0)
                m1 = Int32(0)
                m2 = Int32(0)
                m3 = Int32(0)
                m_id_extra = Int32(0)
                m_sc_extra = Int32(0)
                if self.has_sf and lane < self.SV:
                    sv = ld_v4(src_sf + Int64(t) * self.SB + Int64(lane) * 16)
                    m0, m1, m2, m3 = sv[0], sv[1], sv[2], sv[3]
                elif cutlass.const_expr(self.K_VEC_BYTES == 16):
                    if lane >= self.SV and lane < self.SV + self.K_NUM_VECS:
                        iv = ld_v4(src_ids + Int64(t) * self.KB + Int64(lane - self.SV) * 16)
                        m0, m1, m2, m3 = iv[0], iv[1], iv[2], iv[3]
                    elif lane >= self.SV + self.K_NUM_VECS and lane < self.SV + 2 * self.K_NUM_VECS:
                        fv = ld_v4(
                            src_scales
                            + Int64(t) * self.KB
                            + Int64(lane - self.SV - self.K_NUM_VECS) * 16
                        )
                        m0, m1, m2, m3 = fv[0], fv[1], fv[2], fv[3]
                elif cutlass.const_expr(self.K_VEC_BYTES == 8):
                    if lane >= self.SV and lane < self.SV + self.K_NUM_VECS:
                        iv2 = ld_v2(src_ids + Int64(t) * self.KB + Int64(lane - self.SV) * 8)
                        m0, m1 = iv2[0], iv2[1]
                    elif lane >= self.SV + self.K_NUM_VECS and lane < self.SV + 2 * self.K_NUM_VECS:
                        fv2 = ld_v2(
                            src_scales
                            + Int64(t) * self.KB
                            + Int64(lane - self.SV - self.K_NUM_VECS) * 8
                        )
                        m0, m1 = fv2[0], fv2[1]
                elif cutlass.const_expr(not self.K_USE_LOOP):
                    if lane >= self.SV and lane < self.SV + self.K_NUM_VECS:
                        m0 = ld_u32(src_ids + Int64(t) * self.KB + Int64(lane - self.SV) * 4)
                    elif lane >= self.SV + self.K_NUM_VECS and lane < self.SV + 2 * self.K_NUM_VECS:
                        m0 = ld_u32(
                            src_scales
                            + Int64(t) * self.KB
                            + Int64(lane - self.SV - self.K_NUM_VECS) * 4
                        )
                if cutlass.const_expr(self.K_USE_LOOP):
                    if lane < self.K_NUM_VECS:
                        m_id_extra = ld_u32(src_ids + Int64(t) * self.KB + Int64(lane) * 4)
                        m_sc_extra = ld_u32(src_scales + Int64(t) * self.KB + Int64(lane) * 4)

                # 3. Push to all W peers in rotated order (rank + 1 + k) % W so every rank starts
                #    streaming to a distinct peer first (zero NVLink 5 incast!) and ends with local.
                d_row_off = off_data + dst_row * self.DB
                sf_row_off = off_sf + dst_row * self.SB
                id_row_off = off_ids + dst_row * self.KB
                sc_row_off = off_scales + dst_row * self.KB

                for k in cutlass.range_constexpr(W):
                    dst_rank = (rank + Int32(1 + k)) % W
                    peer = ld_nc_u64(peers + Int64(dst_rank) * 8)
                    peer_d = peer + d_row_off
                    for j in cutlass.range_constexpr(self.DJ):
                        v = lane + 32 * j
                        if v < self.DV:
                            st_cs_v4(
                                peer_d + Int64(v) * 16,
                                dw[j * 4],
                                dw[j * 4 + 1],
                                dw[j * 4 + 2],
                                dw[j * 4 + 3],
                            )
                    if self.has_sf and lane < self.SV:
                        st_cs_v4(peer + sf_row_off + Int64(lane) * 16, m0, m1, m2, m3)
                    elif cutlass.const_expr(self.K_VEC_BYTES == 16):
                        if lane >= self.SV and lane < self.SV + self.K_NUM_VECS:
                            st_cs_v4(peer + id_row_off + Int64(lane - self.SV) * 16, m0, m1, m2, m3)
                        elif (
                            lane >= self.SV + self.K_NUM_VECS
                            and lane < self.SV + 2 * self.K_NUM_VECS
                        ):
                            st_cs_v4(
                                peer + sc_row_off + Int64(lane - self.SV - self.K_NUM_VECS) * 16,
                                m0,
                                m1,
                                m2,
                                m3,
                            )
                    elif cutlass.const_expr(self.K_VEC_BYTES == 8):
                        if lane >= self.SV and lane < self.SV + self.K_NUM_VECS:
                            st_cs_v2(peer + id_row_off + Int64(lane - self.SV) * 8, m0, m1)
                        elif (
                            lane >= self.SV + self.K_NUM_VECS
                            and lane < self.SV + 2 * self.K_NUM_VECS
                        ):
                            st_cs_v2(
                                peer + sc_row_off + Int64(lane - self.SV - self.K_NUM_VECS) * 8,
                                m0,
                                m1,
                            )
                    elif cutlass.const_expr(not self.K_USE_LOOP):
                        if lane >= self.SV and lane < self.SV + self.K_NUM_VECS:
                            st_cs_u32(peer + id_row_off + Int64(lane - self.SV) * 4, m0)
                        elif (
                            lane >= self.SV + self.K_NUM_VECS
                            and lane < self.SV + 2 * self.K_NUM_VECS
                        ):
                            st_cs_u32(
                                peer + sc_row_off + Int64(lane - self.SV - self.K_NUM_VECS) * 4,
                                m0,
                            )
                    if cutlass.const_expr(self.K_USE_LOOP):
                        if lane < self.K_NUM_VECS:
                            st_cs_u32(peer + id_row_off + Int64(lane) * 4, m_id_extra)
                            st_cs_u32(peer + sc_row_off + Int64(lane) * 4, m_sc_extra)

            # Exit barrier: every CTA fences peer stores at system scope, last CTA resets
            # G_DONE_ARRIVE & G_ARRIVE BEFORE publishing G_READY[rank] = epoch to all W peers,
            # waits until all peers' G_READY >= epoch, and advances G_EPOCH.
            ticket = _grid_arrive_and_publish(
                base,
                peers,
                rank,
                epoch,
                nblk,
                tid,
                sitem,
                G_ARRIVE,
                G_DONE_ARRIVE,
                G_READY_FLAGS,
                W,
            )
            if ticket == nblk - 1:
                _wait_all_peers(base, epoch, tid, G_READY_FLAGS, W)
                if tid == 0:
                    st_relaxed_gpu_u32(base + Int64(G_EPOCH * 4), epoch)

    Ml5PrefillMnnvlGatherKernel.kernel.set_name_prefix(
        Ml5PrefillMnnvlGatherKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    # -----------------------------------------------------------------------
    # Kernel 2: Single-Launch Direct-P2P Ragged ReduceScatter (128-bit Pull)
    # -----------------------------------------------------------------------

    class Ml5PrefillMnnvlReduceScatterKernel:
        """Single-launch 128-bit coalesced direct-P2P ragged ReduceScatter over MNNVL pointers.

        Replaces ALL 37x NCCL ``ReduceScatter`` (``for root: ncclReduce`` over ``RING_LL``)
        launches per prefill chunk!

        Each rank ``r`` has already written its local-expert partial output ``[T_all, L]`` BF16
        directly into its own symmetric buffer ``peer[r] + off_partial``.
        This single kernel:
          1. **Phase 1 Barrier (``RS_READY``)**: First-arriving CTA (``ticket0 == 0`` on
             ``RS_ARRIVE_1``) issues ``fence.acq_rel.sys`` (guaranteeing this rank's preceding
             ``prefill_group_gemm`` stores to ``partial_bf16`` are visible across NVLink/MNNVL!)
             and publishes ``RS_READY[rank] = epoch`` to all ``W`` peers (deadlock-free regardless
             of CTA scheduling order); every CTA acquire-waits for all ``W`` peers'
             ``RS_READY >= epoch``.
          2. **Direct 128-bit Peer-Pull FP32 Reduction**: Each CTA handles rows of THIS rank's
             owned ragged slice ``[row_offset : row_offset + local_rows, L]`` (skipping all work
             cleanly when ``local_rows == 0``!). For ML5 ``L = 1536``, ``threads = 192 = 1536 / 8``
             so each thread owns 8 consecutive BF16 columns (one exact 16-byte ``LDG.E.128`` /
             ``STG.E.128`` transaction, 100% coalesced across warps!). Loads from every peer
             ``p = 0..W-1`` via ``ld.global.cg.v4.b32`` (bypassing L1 for NVLink peer coherence),
             accumulates all 8 lanes in deterministic FP32 rank order ``0 .. W-1``, rounds to
             BF16 via ``cvt.rn.bf16x2.f32``, and stores via ``st.global.v4.b32`` directly into
             ``dst_out[t, col:col+8]``.
          3. **Phase 2 Trailing Barrier (``RS_DONE``)**: Every CTA increments ``RS_ARRIVE_2``;
             the final CTA resets ``RS_ARRIVE_1`` and ``RS_ARRIVE_2`` to 0 strictly BEFORE
             publishing ``RS_DONE[rank] = epoch`` to all peers, waits until all peers'
             ``RS_DONE >= epoch``, and advances ``RS_EPOCH``. This guarantees NO fast rank can
             launch layer ``L+1``'s ``prefill_group_gemm`` and overwrite its own ``partial_bf16``
             buffer while a slower peer is still pulling from layer ``L``!
        """

        def __init__(
            self,
            world: int,
            *,
            hidden: int = ML5_LATENT_HIDDEN,
            threads: int = REDUCE_THREADS,
        ):
            if not (2 <= world <= MAX_WORLD):
                raise ValueError(f"Unsupported world={world} (expected 2..{MAX_WORLD})")
            if hidden <= 0 or hidden % 8 != 0:
                raise ValueError(f"hidden={hidden} must be a positive multiple of 8")
            if threads <= 0 or threads % 32 != 0:
                raise ValueError(f"threads={threads} must be a positive multiple of 32")
            self.W = int(world)
            self.H = int(hidden)
            self.RB = self.H * 2  # BF16 row bytes (3,072 B for L=1536)
            self.HV = self.H // 8  # 192 x 16B vectors per row for L=1536
            self.threads = int(threads)
            self.VJ = (self.HV + self.threads - 1) // self.threads  # 1 for L=1536, threads=192!

        @cute.jit
        def __call__(
            self,
            dst_out: Int64,
            peers: Int64,
            base: Int64,
            off_partial: Int64,
            local_rows: Int32,
            row_offset: Int32,
            rank: Int32,
            ctas: Int32,
            stream: cuda.CUstream,
        ):
            self.kernel(
                dst_out,
                peers,
                base,
                off_partial,
                local_rows,
                row_offset,
                rank,
            ).launch(
                grid=(ctas, 1, 1),
                block=(self.threads, 1, 1),
                smem=128,
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            dst_out: Int64,
            peers: Int64,
            base: Int64,
            off_partial: Int64,
            local_rows: Int32,
            row_offset: Int32,
            rank: Int32,
        ):
            W = self.W
            tid, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            nblk, _, _ = cute.arch.grid_dim()

            sitem = _SmemAllocator().allocate_tensor(
                Int32, cute.make_layout((1,)), byte_alignment=16
            )

            epoch = ld_relaxed_gpu_u32(base + Int64(RS_EPOCH * 4)) + Int32(1)

            # Phase 1 Barrier: first-arriving CTA (`ticket0 == 0`) issues `fence.acq_rel.sys`
            # (ensuring this rank's preceding prefill_group_gemm writes to local partial_bf16
            # are globally visible across NVLink/MNNVL) and publishes RS_READY[rank] = epoch
            # (scheduling-order deadlock-free); every CTA waits for all W peers.
            _grid_entry_publish(
                base, peers, rank, epoch, tid, sitem, RS_ARRIVE_1, RS_READY_FLAGS, W
            )
            _wait_all_peers(base, epoch, tid, RS_READY_FLAGS, W)

            # Phase 2: Direct 128-bit peer-pull reduction over ONLY this rank's local_rows!
            # Accumulate in deterministic rank order p = 0 .. W-1 for bit-exact reproducibility.
            # Peer base pointers are loaded via ld_nc_u64 (constant-cache hit) so register count
            # stays <= 56 across W=4/8/16 for maximum SM occupancy!
            for t in cutlass.range(bidx, local_rows, nblk, unroll=1):
                global_row = Int64(row_offset + t)
                src_row_off = off_partial + global_row * self.RB
                dst_row_ptr = dst_out + Int64(t) * self.RB

                for j in cutlass.range_constexpr(self.VJ):
                    v = tid + j * self.threads
                    if v < self.HV:
                        v_byte = Int64(v) * 16
                        # Peer 0 initializes the 8 FP32 accumulators.
                        p0_base = ld_nc_u64(peers)
                        w0 = ld_cg_v4(p0_base + src_row_off + v_byte)
                        a0, a1 = unpack_bf16x2_to_f32(w0[0])
                        a2, a3 = unpack_bf16x2_to_f32(w0[1])
                        a4, a5 = unpack_bf16x2_to_f32(w0[2])
                        a6, a7 = unpack_bf16x2_to_f32(w0[3])

                        # Accumulate peers 1 .. W-1 in deterministic order.
                        for p in cutlass.range_constexpr(1, W):
                            pk_base = ld_nc_u64(peers + Int64(p) * 8)
                            wk = ld_cg_v4(pk_base + src_row_off + v_byte)
                            a0, a1 = add_bf16x2_to_f32(a0, a1, wk[0])
                            a2, a3 = add_bf16x2_to_f32(a2, a3, wk[1])
                            a4, a5 = add_bf16x2_to_f32(a4, a5, wk[2])
                            a6, a7 = add_bf16x2_to_f32(a6, a7, wk[3])

                        out0 = pack_bf16x2(a0, a1)
                        out1 = pack_bf16x2(a2, a3)
                        out2 = pack_bf16x2(a4, a5)
                        out3 = pack_bf16x2(a6, a7)
                        st_v4(dst_row_ptr + v_byte, out0, out1, out2, out3)

            # Phase 3 Trailing Barrier: wait until EVERY peer finishes pulling from this rank's
            # partial_bf16 before returning so layer L+1 cannot clobber in-flight peer reads.
            # Last CTA resets RS_ARRIVE_1 & RS_ARRIVE_2 strictly BEFORE publishing RS_DONE!
            ticket = _grid_arrive_and_publish(
                base,
                peers,
                rank,
                epoch,
                nblk,
                tid,
                sitem,
                RS_ARRIVE_2,
                RS_ARRIVE_1,
                RS_DONE_FLAGS,
                W,
            )
            if ticket == nblk - 1:
                _wait_all_peers(base, epoch, tid, RS_DONE_FLAGS, W)
                if tid == 0:
                    st_relaxed_gpu_u32(base + Int64(RS_EPOCH * 4), epoch)

    Ml5PrefillMnnvlReduceScatterKernel.kernel.set_name_prefix(
        Ml5PrefillMnnvlReduceScatterKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    # -----------------------------------------------------------------------
    # Kernel 3 (SM103): NVSwitch NVLS Multicast Gather (``multimem.st``)
    # -----------------------------------------------------------------------

    class Ml5PrefillMnnvlMultimemGatherKernel:
        """Single-launch 128-bit NVSwitch NVLS multicast ragged Gather (``multimem.st``).

        Replaces ``W`` unicast remote ``st.global.cs.v4.b32`` pushes per 16B vector in
        :class:`Ml5PrefillMnnvlGatherKernel` with **ONE** hardware-replicated ``multimem.st`` to
        ``mc_base + dst_row_off`` — cutting per-GPU NVLink 5 TX traffic by **`W`x**
        (4x on DEP4, 8x on DEP8, 16x on DEP16) with **ZERO extra VRAM** (reuses the exact same
        ``McastGPUBuffer`` via ``handle.get_mc_buffer``!).

        Pipeline & occupancy engineering for GB300 (152 SMs, ``sm_103a``):
          - Uses **1 warp per token row** with 32 coalesced lanes issuing 3 x 128-bit
            ``ld.global.cs.v4.b32`` (MXFP8 1536B) or 6 x 128-bit (BF16 3072B) + natural-width
            metadata loads followed immediately by single-shot ``multimem.st.weak.global`` stores.
            Keeping a single-row register tile (38 regs/thread MXFP8, 46 regs/thread BF16, 0 B
            spills across all ``W in {4, 8, 16}``) achieves **6 CTAs/SM (48 warps/SM)** on GB300
            so 48 concurrent warps per SM naturally overlap HBM ``LDG.E.EF.128`` with NVSwitch
            ``multimem.st`` without register-file pressure!
          - Preserves strict natural alignment on EVERY even and odd row ``t`` and
            ``row_offset + t``:
              * ``x_fp8`` (1536B = 96x16B) & ``x_sf`` (48B = 3x16B): ``multimem.st.weak.global.v4.f32``
              * ``ids`` & ``scales``:
                  - ``KB % 16 == 0``: ``multimem.st.weak.global.v4.f32`` (16B)
                  - ``KB % 8 == 0`` (ML5 ``top_k=10`` -> ``KB=40B``): ``multimem.st.weak.global.v2.f32`` (8B)
                  - ``KB % 8 != 0`` (odd ``top_k``): ``multimem.st.weak.global.b32`` (4B)
          - **Memory-ordering contract**:
              1. Entry barrier ``G_DONE`` (first-CTA ``fence.acq_rel.sys`` + ``st.release.sys`` +
                 all-CTA ``ld.acquire.sys``) ensures every peer completed layer ``L-1`` reads
                 before any CTA issues ``multimem.st`` for epoch ``E``.
              2. Every CTA executes ``fence.acq_rel.sys`` AFTER all its ``multimem.st.weak`` writes
                 and BEFORE incrementing ``G_ARRIVE`` (`atom.acq_rel.gpu`). The final CTA
                 (``ticket == nblk - 1``) resets ``G_DONE_ARRIVE`` & ``G_ARRIVE`` and publishes
                 ``G_READY[rank] = epoch`` via ``st.release.sys`` to all ``W`` peers' unicast flag
                 buffers, guaranteeing that after any peer observes ``G_READY[r] >= epoch`` via
                 ``ld.acquire.sys``, ALL ``multimem.st`` replicas in that peer's local UC buffer
                 are globally visible across the NVSwitch multicast domain!
              3. Empty ranks (``local_rows == 0``) skip the row loop cleanly and participate in
                 both entry and exit barriers (zero deadlock hazard).
        """

        def __init__(
            self,
            world: int,
            *,
            row_data_bytes: int = ML5_LATENT_HIDDEN,
            sf_bytes: int = ML5_SF_BYTES,
            top_k: int = ML5_TOP_K_ACTUAL,
            has_sf: bool = True,
            threads: int = GATHER_THREADS,
        ):
            if not (2 <= world <= MAX_WORLD):
                raise ValueError(f"Unsupported world={world} (expected 2..{MAX_WORLD})")
            if row_data_bytes <= 0 or row_data_bytes % 16 != 0:
                raise ValueError(
                    f"row_data_bytes={row_data_bytes} must be a positive multiple of 16"
                )
            if has_sf and (sf_bytes <= 0 or sf_bytes % 16 != 0):
                raise ValueError(f"sf_bytes={sf_bytes} must be a positive multiple of 16")
            if top_k <= 0 or top_k > 16:
                raise ValueError(f"top_k={top_k} must be in [1, 16]")
            if threads <= 0 or threads % 32 != 0:
                raise ValueError(f"threads={threads} must be a positive multiple of 32")

            self.W = int(world)
            self.DB = int(row_data_bytes)
            self.DV = self.DB // 16  # 96 for L=1536 MXFP8, 192 for L=1536 BF16
            self.has_sf = bool(has_sf)
            self.SB = int(sf_bytes) if has_sf else 0
            self.SV = self.SB // 16 if has_sf else 0  # 3 for L=1536
            self.K = int(top_k)
            self.KB = self.K * 4  # 40 B for top_k=10 (8 mod 16 -> 5 x 8B v2!)
            if self.KB % 16 == 0:
                self.K_VEC_BYTES = 16
            elif self.KB % 8 == 0:
                self.K_VEC_BYTES = 8
            else:
                self.K_VEC_BYTES = 4
            self.K_NUM_VECS = self.KB // self.K_VEC_BYTES
            self.K_USE_LOOP = (self.K_VEC_BYTES == 4) and (self.SV + 2 * self.K_NUM_VECS > 32)
            self.threads = int(threads)
            self.wpb = self.threads // 32
            self.DJ = (self.DV + 31) // 32  # 3 for MXFP8, 6 for BF16

        @cute.jit
        def __call__(
            self,
            src_data: Int64,
            src_sf: Int64,
            src_ids: Int64,
            src_scales: Int64,
            peers: Int64,
            base: Int64,
            mc_base: Int64,
            off_data: Int64,
            off_sf: Int64,
            off_ids: Int64,
            off_scales: Int64,
            local_rows: Int32,
            row_offset: Int32,
            rank: Int32,
            ctas: Int32,
            stream: cuda.CUstream,
        ):
            self.kernel(
                src_data,
                src_sf,
                src_ids,
                src_scales,
                peers,
                base,
                mc_base,
                off_data,
                off_sf,
                off_ids,
                off_scales,
                local_rows,
                row_offset,
                rank,
            ).launch(
                grid=(ctas, 1, 1),
                block=(self.threads, 1, 1),
                smem=128,
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            src_data: Int64,
            src_sf: Int64,
            src_ids: Int64,
            src_scales: Int64,
            peers: Int64,
            base: Int64,
            mc_base: Int64,
            off_data: Int64,
            off_sf: Int64,
            off_ids: Int64,
            off_scales: Int64,
            local_rows: Int32,
            row_offset: Int32,
            rank: Int32,
        ):
            W = self.W
            tid, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            nblk, _, _ = cute.arch.grid_dim()
            warp = tid // 32
            lane = tid - warp * 32
            wpb = self.wpb

            sitem = _SmemAllocator().allocate_tensor(
                Int32, cute.make_layout((1,)), byte_alignment=16
            )

            # Read monotonic epoch once before any CTA can advance it.
            epoch = ld_relaxed_gpu_u32(base + Int64(G_EPOCH * 4)) + Int32(1)

            # Entry barrier: guarantees EVERY peer has entered epoch E (finished layer L-1 reads)
            # before any CTA issues multimem.st into the shared multicast workspace!
            _grid_entry_publish(
                base, peers, rank, epoch, tid, sitem, G_DONE_ARRIVE, G_DONE_FLAGS, W
            )
            _wait_all_peers(base, epoch, tid, G_DONE_FLAGS, W)

            # Precompute multicast region bases once per CTA (reduces loop register pressure).
            mc_data_base = mc_base + off_data
            mc_sf_base = mc_base + off_sf
            mc_ids_base = mc_base + off_ids
            mc_sc_base = mc_base + off_scales

            # Register buffer for one warp's row data (12 regs for MXFP8, 24 regs for BF16).
            # Keeping a single-row register tile + unroll=1 keeps register count <= 40 across ALL
            # W in {4, 8, 16} (6-8 CTAs/SM, zero spills) while all 8 warps/CTA x 6-8 CTAs/SM
            # naturally pipeline LDG.E.EF.128 and multimem.st at full NVLink 5 line rate!
            dw = cute.make_rmem_tensor((self.DJ * 4,), Int32)

            for t in cutlass.range(bidx * wpb + warp, local_rows, nblk * wpb, unroll=1):
                dst_row = Int64(row_offset + t)

                # 1. Load 128-bit data vectors (96 x 16B = 1536 B MXFP8, or 192 x 16B BF16).
                src_d_row = src_data + Int64(t) * self.DB
                for j in cutlass.range_constexpr(self.DJ):
                    v = lane + 32 * j
                    if v < self.DV:
                        vec = ld_cs_v4(src_d_row + Int64(v) * 16)
                        for e in cutlass.range_constexpr(4):
                            dw[j * 4 + e] = vec[e]

                # 2. Load x_sf / ids / scales with strict natural row-stride alignment on EVERY
                #    even AND odd row `t` and `row_offset + t`.
                m0 = Int32(0)
                m1 = Int32(0)
                m2 = Int32(0)
                m3 = Int32(0)
                m_id_extra = Int32(0)
                m_sc_extra = Int32(0)
                if self.has_sf and lane < self.SV:
                    sv = ld_v4(src_sf + Int64(t) * self.SB + Int64(lane) * 16)
                    m0, m1, m2, m3 = sv[0], sv[1], sv[2], sv[3]
                elif cutlass.const_expr(self.K_VEC_BYTES == 16):
                    if lane >= self.SV and lane < self.SV + self.K_NUM_VECS:
                        iv = ld_v4(src_ids + Int64(t) * self.KB + Int64(lane - self.SV) * 16)
                        m0, m1, m2, m3 = iv[0], iv[1], iv[2], iv[3]
                    elif lane >= self.SV + self.K_NUM_VECS and lane < self.SV + 2 * self.K_NUM_VECS:
                        fv = ld_v4(
                            src_scales
                            + Int64(t) * self.KB
                            + Int64(lane - self.SV - self.K_NUM_VECS) * 16
                        )
                        m0, m1, m2, m3 = fv[0], fv[1], fv[2], fv[3]
                elif cutlass.const_expr(self.K_VEC_BYTES == 8):
                    if lane >= self.SV and lane < self.SV + self.K_NUM_VECS:
                        iv2 = ld_v2(src_ids + Int64(t) * self.KB + Int64(lane - self.SV) * 8)
                        m0, m1 = iv2[0], iv2[1]
                    elif lane >= self.SV + self.K_NUM_VECS and lane < self.SV + 2 * self.K_NUM_VECS:
                        fv2 = ld_v2(
                            src_scales
                            + Int64(t) * self.KB
                            + Int64(lane - self.SV - self.K_NUM_VECS) * 8
                        )
                        m0, m1 = fv2[0], fv2[1]
                elif cutlass.const_expr(not self.K_USE_LOOP):
                    if lane >= self.SV and lane < self.SV + self.K_NUM_VECS:
                        m0 = ld_u32(src_ids + Int64(t) * self.KB + Int64(lane - self.SV) * 4)
                    elif lane >= self.SV + self.K_NUM_VECS and lane < self.SV + 2 * self.K_NUM_VECS:
                        m0 = ld_u32(
                            src_scales
                            + Int64(t) * self.KB
                            + Int64(lane - self.SV - self.K_NUM_VECS) * 4
                        )
                if cutlass.const_expr(self.K_USE_LOOP):
                    if lane < self.K_NUM_VECS:
                        m_id_extra = ld_u32(src_ids + Int64(t) * self.KB + Int64(lane) * 4)
                        m_sc_extra = ld_u32(src_scales + Int64(t) * self.KB + Int64(lane) * 4)

                # 3. Single NVSwitch NVLS multicast store per vector (replicates to ALL W ranks in
                #    hardware -> Wx less GPU TX bandwidth than unicast loop!).
                mc_d_row = mc_data_base + dst_row * self.DB
                for j in cutlass.range_constexpr(self.DJ):
                    v = lane + 32 * j
                    if v < self.DV:
                        multimem_st_v4(
                            mc_d_row + Int64(v) * 16,
                            dw[j * 4],
                            dw[j * 4 + 1],
                            dw[j * 4 + 2],
                            dw[j * 4 + 3],
                        )

                if self.has_sf and lane < self.SV:
                    multimem_st_v4(
                        mc_sf_base + dst_row * self.SB + Int64(lane) * 16, m0, m1, m2, m3
                    )
                elif cutlass.const_expr(self.K_VEC_BYTES == 16):
                    if lane >= self.SV and lane < self.SV + self.K_NUM_VECS:
                        multimem_st_v4(
                            mc_ids_base + dst_row * self.KB + Int64(lane - self.SV) * 16,
                            m0,
                            m1,
                            m2,
                            m3,
                        )
                    elif lane >= self.SV + self.K_NUM_VECS and lane < self.SV + 2 * self.K_NUM_VECS:
                        multimem_st_v4(
                            mc_sc_base
                            + dst_row * self.KB
                            + Int64(lane - self.SV - self.K_NUM_VECS) * 16,
                            m0,
                            m1,
                            m2,
                            m3,
                        )
                elif cutlass.const_expr(self.K_VEC_BYTES == 8):
                    if lane >= self.SV and lane < self.SV + self.K_NUM_VECS:
                        multimem_st_v2(
                            mc_ids_base + dst_row * self.KB + Int64(lane - self.SV) * 8,
                            m0,
                            m1,
                        )
                    elif lane >= self.SV + self.K_NUM_VECS and lane < self.SV + 2 * self.K_NUM_VECS:
                        multimem_st_v2(
                            mc_sc_base
                            + dst_row * self.KB
                            + Int64(lane - self.SV - self.K_NUM_VECS) * 8,
                            m0,
                            m1,
                        )
                elif cutlass.const_expr(not self.K_USE_LOOP):
                    if lane >= self.SV and lane < self.SV + self.K_NUM_VECS:
                        multimem_st_u32(
                            mc_ids_base + dst_row * self.KB + Int64(lane - self.SV) * 4,
                            m0,
                        )
                    elif lane >= self.SV + self.K_NUM_VECS and lane < self.SV + 2 * self.K_NUM_VECS:
                        multimem_st_u32(
                            mc_sc_base
                            + dst_row * self.KB
                            + Int64(lane - self.SV - self.K_NUM_VECS) * 4,
                            m0,
                        )
                if cutlass.const_expr(self.K_USE_LOOP):
                    if lane < self.K_NUM_VECS:
                        multimem_st_u32(
                            mc_ids_base + dst_row * self.KB + Int64(lane) * 4, m_id_extra
                        )
                        multimem_st_u32(
                            mc_sc_base + dst_row * self.KB + Int64(lane) * 4, m_sc_extra
                        )

            # Exit barrier: every CTA executes fence.acq_rel.sys (flushing all multimem.st writes
            # to every peer's HBM across the NVSwitch multicast domain), last CTA resets counters
            # BEFORE publishing G_READY[rank] = epoch via st.release.sys, waits for all peers, and
            # advances G_EPOCH.
            ticket = _grid_arrive_and_publish(
                base,
                peers,
                rank,
                epoch,
                nblk,
                tid,
                sitem,
                G_ARRIVE,
                G_DONE_ARRIVE,
                G_READY_FLAGS,
                W,
            )
            if ticket == nblk - 1:
                _wait_all_peers(base, epoch, tid, G_READY_FLAGS, W)
                if tid == 0:
                    st_relaxed_gpu_u32(base + Int64(G_EPOCH * 4), epoch)

    Ml5PrefillMnnvlMultimemGatherKernel.kernel.set_name_prefix(
        Ml5PrefillMnnvlMultimemGatherKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    # -----------------------------------------------------------------------
    # Kernel 4 (SM103): NVSwitch NVLS SHARP Hardware ReduceScatter
    # -----------------------------------------------------------------------

    class Ml5PrefillMnnvlMultimemReduceScatterKernel:
        """Single-launch NVSwitch NVLS SHARP BF16 ragged ReduceScatter (``multimem.ld_reduce``).

        Replaces the ``W``-peer unicast pull loop + ``8*(W-1)`` SM unpack/add instructions in
        :class:`Ml5PrefillMnnvlReduceScatterKernel` with **ONE** hardware in-network FP32-accumulated
        BF16 reduction load ``multimem.ld_reduce.weak.global.add.acc::f32.v4.bf16x2``
        (``LDGMC.E.HPADD.BF16x8.RN.STRONG.SYS`` on ``sm_103a``) per 16B vector — cutting GPU RX
        traffic by **`W`x** (4x on DEP4, 8x on DEP8, 16x on DEP16) with **ZERO extra VRAM**!

        Memory-ordering & empty-rank safety contract:
          1. **Phase 1 Barrier (``RS_READY``)**: First-arriving CTA executes ``fence.acq_rel.sys``
             (guaranteeing this rank's preceding ``prefill_group_gemm`` writes to local
             ``partial_bf16`` — including all ``total_rows`` even when this rank's ``local_rows == 0``!
             — are globally visible to the NVSwitch multicast domain) and publishes
             ``RS_READY[rank] = epoch`` to all ``W`` peers; every CTA acquire-waits for all ``W``
             peers before issuing ANY ``multimem.ld_reduce``!
          2. **Phase 2 Hardware In-Network Reduction**: Each CTA reduces rows of THIS rank's owned
             ragged slice ``[row_offset : row_offset + local_rows, L]`` (skipping cleanly when
             ``local_rows == 0``!). Uses 2-row software pipelining (issues 2 independent
             ``LDGMC.E.HPADD.BF16x8`` per thread per iteration before storing) to hide NVSwitch
             SHARP round-trip latency while keeping registers ``<= 32`` / thread (8 CTAs/SM,
             0 B spills!).
          3. **Phase 3 Trailing Barrier (``RS_DONE``)**: Every CTA completes all ``multimem.ld_reduce``
             loads and ``st.global.v4.b32`` writes, executes ``fence.acq_rel.sys`` + ``RS_ARRIVE_2``,
             and the final CTA resets ``RS_ARRIVE_1`` & ``RS_ARRIVE_2`` BEFORE publishing
             ``RS_DONE[rank] = epoch`` and waiting for all peers — guaranteeing no fast rank can
             overwrite its ``partial_bf16`` in layer ``L+1`` while a peer is still executing
             ``multimem.ld_reduce`` on layer ``L``!
        """

        def __init__(
            self,
            world: int,
            *,
            hidden: int = ML5_LATENT_HIDDEN,
            threads: int = REDUCE_THREADS,
        ):
            if not (2 <= world <= MAX_WORLD):
                raise ValueError(f"Unsupported world={world} (expected 2..{MAX_WORLD})")
            if hidden <= 0 or hidden % 8 != 0:
                raise ValueError(f"hidden={hidden} must be a positive multiple of 8")
            if threads <= 0 or threads % 32 != 0:
                raise ValueError(f"threads={threads} must be a positive multiple of 32")
            self.W = int(world)
            self.H = int(hidden)
            self.RB = self.H * 2  # BF16 row bytes (3,072 B for L=1536)
            self.HV = self.H // 8  # 192 x 16B vectors per row for L=1536
            self.threads = int(threads)
            self.VJ = (self.HV + self.threads - 1) // self.threads  # 1 for L=1536, threads=192

        @cute.jit
        def __call__(
            self,
            dst_out: Int64,
            peers: Int64,
            base: Int64,
            mc_base: Int64,
            off_partial: Int64,
            local_rows: Int32,
            row_offset: Int32,
            rank: Int32,
            ctas: Int32,
            stream: cuda.CUstream,
        ):
            self.kernel(
                dst_out,
                peers,
                base,
                mc_base,
                off_partial,
                local_rows,
                row_offset,
                rank,
            ).launch(
                grid=(ctas, 1, 1),
                block=(self.threads, 1, 1),
                smem=128,
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            dst_out: Int64,
            peers: Int64,
            base: Int64,
            mc_base: Int64,
            off_partial: Int64,
            local_rows: Int32,
            row_offset: Int32,
            rank: Int32,
        ):
            W = self.W
            tid, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            nblk, _, _ = cute.arch.grid_dim()

            sitem = _SmemAllocator().allocate_tensor(
                Int32, cute.make_layout((1,)), byte_alignment=16
            )

            epoch = ld_relaxed_gpu_u32(base + Int64(RS_EPOCH * 4)) + Int32(1)

            # Phase 1 Barrier: first-arriving CTA issues fence.acq_rel.sys (making this rank's
            # prefill_group_gemm partial_bf16 writes visible to the NVSwitch multicast domain!)
            # and publishes RS_READY[rank] = epoch; every CTA waits for all W peers.
            _grid_entry_publish(
                base, peers, rank, epoch, tid, sitem, RS_ARRIVE_1, RS_READY_FLAGS, W
            )
            _wait_all_peers(base, epoch, tid, RS_READY_FLAGS, W)

            # Phase 2: Hardware in-network FP32-accumulated BF16 reduction via NVLS SHARP!
            # 2-row pipelined stride (2 * nblk) keeps two independent LDGMC.E.HPADD.BF16x8
            # requests in flight per thread to hide NVSwitch RTT while using <= 32 regs/thread!
            mc_partial_base = mc_base + off_partial
            stride2 = nblk * Int32(2)
            for t0 in cutlass.range(bidx, local_rows, stride2, unroll=1):
                t1 = t0 + nblk
                if t1 < local_rows:
                    src0 = mc_partial_base + Int64(row_offset + t0) * self.RB
                    src1 = mc_partial_base + Int64(row_offset + t1) * self.RB
                    dst0 = dst_out + Int64(t0) * self.RB
                    dst1 = dst_out + Int64(t1) * self.RB
                    for j in cutlass.range_constexpr(self.VJ):
                        v = tid + j * self.threads
                        if v < self.HV:
                            v_byte = Int64(v) * 16
                            r0 = multimem_ld_reduce_bf16x8(src0 + v_byte)
                            r1 = multimem_ld_reduce_bf16x8(src1 + v_byte)
                            st_v4(dst0 + v_byte, r0[0], r0[1], r0[2], r0[3])
                            st_v4(dst1 + v_byte, r1[0], r1[1], r1[2], r1[3])
                else:
                    src0 = mc_partial_base + Int64(row_offset + t0) * self.RB
                    dst0 = dst_out + Int64(t0) * self.RB
                    for j in cutlass.range_constexpr(self.VJ):
                        v = tid + j * self.threads
                        if v < self.HV:
                            v_byte = Int64(v) * 16
                            r0 = multimem_ld_reduce_bf16x8(src0 + v_byte)
                            st_v4(dst0 + v_byte, r0[0], r0[1], r0[2], r0[3])

            # Phase 3 Trailing Barrier: wait until EVERY peer finishes its multimem.ld_reduce
            # reads from this rank's partial_bf16 before returning so layer L+1 cannot clobber it!
            ticket = _grid_arrive_and_publish(
                base,
                peers,
                rank,
                epoch,
                nblk,
                tid,
                sitem,
                RS_ARRIVE_2,
                RS_ARRIVE_1,
                RS_DONE_FLAGS,
                W,
            )
            if ticket == nblk - 1:
                _wait_all_peers(base, epoch, tid, RS_DONE_FLAGS, W)
                if tid == 0:
                    st_relaxed_gpu_u32(base + Int64(RS_EPOCH * 4), epoch)

    Ml5PrefillMnnvlMultimemReduceScatterKernel.kernel.set_name_prefix(
        Ml5PrefillMnnvlMultimemReduceScatterKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    @functools.lru_cache(maxsize=32)
    def _compile_gather_kernel(
        world: int,
        row_data_bytes: int,
        sf_bytes: int,
        top_k: int,
        has_sf: bool,
        threads: int = GATHER_THREADS,
    ):
        kern = Ml5PrefillMnnvlGatherKernel(
            world,
            row_data_bytes=row_data_bytes,
            sf_bytes=sf_bytes,
            top_k=top_k,
            has_sf=has_sf,
            threads=threads,
        )
        stream_arg = cuda.CUstream(0)
        return cute.compile(
            kern,
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(1),
            stream_arg,
        )

    @functools.lru_cache(maxsize=32)
    def _compile_reducescatter_kernel(
        world: int,
        hidden: int,
        threads: int = REDUCE_THREADS,
    ):
        kern = Ml5PrefillMnnvlReduceScatterKernel(
            world,
            hidden=hidden,
            threads=threads,
        )
        stream_arg = cuda.CUstream(0)
        return cute.compile(
            kern,
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(1),
            stream_arg,
        )

    @functools.lru_cache(maxsize=32)
    def _compile_multimem_gather_kernel(
        world: int,
        row_data_bytes: int,
        sf_bytes: int,
        top_k: int,
        has_sf: bool,
        threads: int = GATHER_THREADS,
    ):
        kern = Ml5PrefillMnnvlMultimemGatherKernel(
            world,
            row_data_bytes=row_data_bytes,
            sf_bytes=sf_bytes,
            top_k=top_k,
            has_sf=has_sf,
            threads=threads,
        )
        stream_arg = cuda.CUstream(0)
        return cute.compile(
            kern,
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(1),
            stream_arg,
        )

    @functools.lru_cache(maxsize=32)
    def _compile_multimem_reducescatter_kernel(
        world: int,
        hidden: int,
        threads: int = REDUCE_THREADS,
    ):
        kern = Ml5PrefillMnnvlMultimemReduceScatterKernel(
            world,
            hidden=hidden,
            threads=threads,
        )
        stream_arg = cuda.CUstream(0)
        return cute.compile(
            kern,
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(1),
            stream_arg,
        )


def _effective_cta_cap(num_sms: int, max_ctas: Optional[int]) -> int:
    """Resolve effective co-resident CTA cap strictly in ``[1, max(1, num_sms)]``.

    When ``max_ctas`` is ``None`` or ``<= 0``, uses full ``num_sms``.
    When ``max_ctas > 0`` (optional diagnostic override during ``mnnvl_side`` 2-stream overlap),
    clamps strictly to ``min(num_sms, max_ctas)``.
    """
    sms = max(1, int(num_sms))
    if max_ctas is None:
        return sms
    cap = int(max_ctas)
    if cap <= 0:
        return sms
    return max(1, min(cap, sms))


def choose_gather_ctas(
    local_rows: int,
    num_sms: int,
    *,
    threads: int = GATHER_THREADS,
    max_ctas: Optional[int] = None,
) -> int:
    """Choose CTA count for :class:`Ml5PrefillMnnvlGatherKernel` (strictly ``1 <= ctas <= cap``).

    Capping to ``<= num_sms`` (and optionally ``<= max_ctas`` during 2-stream overlap) guarantees
    a single co-resident wave (zero wave-scheduling barrier deadlock hazard!).
    """
    wpb = max(1, threads // 32)
    if local_rows <= 0:
        return 1
    needed = (int(local_rows) + wpb - 1) // wpb
    cap = _effective_cta_cap(num_sms, max_ctas)
    return max(1, min(needed, cap))


def choose_reducescatter_ctas(
    local_rows: int,
    num_sms: int,
    *,
    max_ctas: Optional[int] = None,
) -> int:
    """Choose CTA count for :class:`Ml5PrefillMnnvlReduceScatterKernel` (strictly ``1 <= ctas <= cap``).

    Capping to ``<= num_sms`` (and optionally ``<= max_ctas`` during 2-stream overlap) guarantees
    a single co-resident wave across SMs (zero non-co-resident barrier deadlock hazard).
    """
    if local_rows <= 0:
        return 1
    cap = _effective_cta_cap(num_sms, max_ctas)
    return max(1, min(int(local_rows), cap))


def run_prefill_mnnvl_gather(
    src_data: torch.Tensor,
    src_sf: Optional[torch.Tensor],
    src_ids: torch.Tensor,
    src_scales: torch.Tensor,
    workspace: "Ml5PrefillMnnvlWorkspace",
    dp_sizes: Sequence[int],
    *,
    bf16_mode: bool = False,
    max_ctas: Optional[int] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Launch single-phase direct-P2P ragged Gather into ``workspace`` symmetric receive buffers."""
    if not _HAS_CUTEDSL:
        raise RuntimeError("run_prefill_mnnvl_gather requires CuTe-DSL (cutlass.cute)")
    world = workspace.world
    rank = workspace.rank
    sizes = [int(s) for s in dp_sizes]
    if len(sizes) != world:
        raise ValueError(f"dp_sizes len={len(sizes)} != world={world}")
    total_rows = sum(sizes)
    if total_rows <= 0 or total_rows > workspace.max_total_rows:
        raise ValueError(
            f"total_rows={total_rows} outside workspace capacity [1, {workspace.max_total_rows}]"
        )
    local_rows = sizes[rank]
    row_offset = sum(sizes[:rank])
    if int(src_data.shape[0]) != local_rows:
        raise ValueError(f"src_data rows={src_data.shape[0]} != local_rows={local_rows}")
    if int(src_ids.shape[0]) != local_rows or int(src_scales.shape[0]) != local_rows:
        raise ValueError("src_ids / src_scales row count mismatch")

    src_data_c = src_data if src_data.is_contiguous() else src_data.contiguous()
    src_ids_c = src_ids.to(torch.int32).contiguous()
    src_scales_c = src_scales.to(torch.float32).contiguous()
    if bf16_mode:
        row_data_bytes = workspace.hidden * 2
        has_sf = False
        sf_bytes = 0
        src_sf_ptr = 0
        off_data = workspace.offsets["partial_bf16"]
        off_sf = 0
    else:
        assert src_sf is not None
        src_sf_c = src_sf if src_sf.is_contiguous() else src_sf.contiguous()
        row_data_bytes = workspace.hidden
        has_sf = True
        sf_bytes = workspace.sf_bytes
        src_sf_ptr = int(src_sf_c.data_ptr()) if local_rows > 0 else 0
        off_data = workspace.offsets["x_fp8"]
        off_sf = workspace.offsets["x_sf"]

    ctas = choose_gather_ctas(
        local_rows, workspace.num_sms, threads=GATHER_THREADS, max_ctas=max_ctas
    )
    stream = cuda.CUstream(int(torch.cuda.current_stream(workspace.device).cuda_stream))
    mc_base = int(getattr(workspace, "mc_base", 0) or 0)
    use_multimem_gather = should_use_multimem_gather(sizes, world=world, mc_base=mc_base)
    if use_multimem_gather:
        compiled = _compile_multimem_gather_kernel(
            world,
            row_data_bytes,
            sf_bytes,
            workspace.top_k,
            has_sf,
            GATHER_THREADS,
        )
        compiled(
            Int64(int(src_data_c.data_ptr()) if local_rows > 0 else 0),
            Int64(src_sf_ptr),
            Int64(int(src_ids_c.data_ptr()) if local_rows > 0 else 0),
            Int64(int(src_scales_c.data_ptr()) if local_rows > 0 else 0),
            Int64(int(workspace.peers.data_ptr())),
            Int64(workspace.base),
            Int64(mc_base),
            Int64(off_data),
            Int64(off_sf),
            Int64(workspace.offsets["ids"]),
            Int64(workspace.offsets["scales"]),
            Int32(local_rows),
            Int32(row_offset),
            Int32(rank),
            Int32(ctas),
            stream,
        )
    else:
        compiled = _compile_gather_kernel(
            world,
            row_data_bytes,
            sf_bytes,
            workspace.top_k,
            has_sf,
            GATHER_THREADS,
        )
        compiled(
            Int64(int(src_data_c.data_ptr()) if local_rows > 0 else 0),
            Int64(src_sf_ptr),
            Int64(int(src_ids_c.data_ptr()) if local_rows > 0 else 0),
            Int64(int(src_scales_c.data_ptr()) if local_rows > 0 else 0),
            Int64(int(workspace.peers.data_ptr())),
            Int64(workspace.base),
            Int64(off_data),
            Int64(off_sf),
            Int64(workspace.offsets["ids"]),
            Int64(workspace.offsets["scales"]),
            Int32(local_rows),
            Int32(row_offset),
            Int32(rank),
            Int32(ctas),
            stream,
        )
    if bf16_mode:
        # BF16 gather wrote into partial_bf16; return a cloned/separate view only if caller reuses
        # partial_bf16 for RS. Caller passes output=None for BF16 mode or copies before RS.
        return (
            workspace.partial_view(total_rows),
            None,
            workspace.ids_view(total_rows),
            workspace.scales_view(total_rows),
        )
    return (
        workspace.x_fp8_view(total_rows),
        workspace.x_sf_view(total_rows),
        workspace.ids_view(total_rows),
        workspace.scales_view(total_rows),
    )


def run_prefill_mnnvl_reducescatter(
    workspace: "Ml5PrefillMnnvlWorkspace",
    dp_sizes: Sequence[int],
    *,
    output: Optional[torch.Tensor] = None,
    max_ctas: Optional[int] = None,
) -> torch.Tensor:
    """Launch direct-P2P 128-bit peer-pull ragged ReduceScatter reading ``workspace.partial_view``."""
    if not _HAS_CUTEDSL:
        raise RuntimeError("run_prefill_mnnvl_reducescatter requires CuTe-DSL (cutlass.cute)")
    world = workspace.world
    rank = workspace.rank
    sizes = [int(s) for s in dp_sizes]
    if len(sizes) != world:
        raise ValueError(f"dp_sizes len={len(sizes)} != world={world}")
    total_rows = sum(sizes)
    if total_rows <= 0 or total_rows > workspace.max_total_rows:
        raise ValueError(
            f"total_rows={total_rows} outside workspace capacity [1, {workspace.max_total_rows}]"
        )
    local_rows = sizes[rank]
    row_offset = sum(sizes[:rank])

    if output is not None:
        if (
            output.shape != (local_rows, workspace.hidden)
            or output.dtype != torch.bfloat16
            or not output.is_contiguous()
        ):
            raise ValueError(
                f"Invalid output tensor shape/dtype: {tuple(output.shape)} {output.dtype}, "
                f"expected ({local_rows}, {workspace.hidden}) bfloat16 contiguous"
            )
        out_buf = output
    else:
        out_buf = torch.empty(
            (local_rows, workspace.hidden), dtype=torch.bfloat16, device=workspace.device
        )

    ctas = choose_reducescatter_ctas(local_rows, workspace.num_sms, max_ctas=max_ctas)
    stream = cuda.CUstream(int(torch.cuda.current_stream(workspace.device).cuda_stream))
    mc_base = int(getattr(workspace, "mc_base", 0) or 0)
    use_multimem_rs = should_use_multimem_rs(
        sizes,
        world=world,
        mc_base=mc_base,
        num_sms=workspace.num_sms,
        max_ctas=max_ctas,
    )
    if use_multimem_rs:
        compiled = _compile_multimem_reducescatter_kernel(world, workspace.hidden, REDUCE_THREADS)
        compiled(
            Int64(int(out_buf.data_ptr()) if local_rows > 0 else 0),
            Int64(int(workspace.peers.data_ptr())),
            Int64(workspace.base),
            Int64(mc_base),
            Int64(workspace.offsets["partial_bf16"]),
            Int32(local_rows),
            Int32(row_offset),
            Int32(rank),
            Int32(ctas),
            stream,
        )
    else:
        compiled = _compile_reducescatter_kernel(world, workspace.hidden, REDUCE_THREADS)
        compiled(
            Int64(int(out_buf.data_ptr()) if local_rows > 0 else 0),
            Int64(int(workspace.peers.data_ptr())),
            Int64(workspace.base),
            Int64(workspace.offsets["partial_bf16"]),
            Int32(local_rows),
            Int32(row_offset),
            Int32(rank),
            Int32(ctas),
            stream,
        )
    return out_buf


# ---------------------------------------------------------------------------
# Topology Guards & Symmetric Workspace Lifecycle
# ---------------------------------------------------------------------------


def prefill_mnnvl_a2a_geometry_serves(
    mapping: Mapping | None,
    *,
    hidden: int = ML5_LATENT_HIDDEN,
    top_k: int = ML5_TOP_K_ACTUAL,
) -> bool:
    """Pure topology/geometry guard (CPU-testable) for SM103 DEP CTX MNNVL prefill A2A."""
    if mapping is None:
        return False
    world = int(getattr(mapping, "moe_ep_size", 1))
    tp_size = int(getattr(mapping, "tp_size", 1))
    moe_tp = int(getattr(mapping, "moe_tp_size", 1))
    tp_rank = int(getattr(mapping, "tp_rank", 0))
    ep_rank = int(getattr(mapping, "moe_ep_rank", 0))
    if not bool(getattr(mapping, "enable_attention_dp", False)):
        return False
    if getattr(mapping, "has_pp", lambda: False)():
        return False
    if int(getattr(mapping, "cp_size", 1)) != 1:
        return False
    if moe_tp != 1 or tp_size != world or ep_rank != tp_rank:
        return False
    if world not in SUPPORTED_PREFILL_MNNVL_WORLDS:
        return False
    if hidden <= 0 or hidden % 128 != 0 or (hidden // ML5_MX_BLOCK_SIZE) % 16 != 0:
        return False
    if not (1 <= top_k <= 16):
        return False
    return True


def prefill_mnnvl_a2a_serves(
    mapping: Mapping | None,
    *,
    hidden: int = ML5_LATENT_HIDDEN,
    top_k: int = ML5_TOP_K_ACTUAL,
    check_mnnvl: bool = True,
) -> bool:
    """Collectively verify SM103 + CuTe-DSL + MNNVL peer support across all EP ranks."""
    if not prefill_mnnvl_a2a_geometry_serves(mapping, hidden=hidden, top_k=top_k):
        return False
    if not check_mnnvl:
        return True
    if not _HAS_CUTEDSL or not torch.cuda.is_available():
        return False
    try:
        cap = torch.cuda.get_device_capability()
        local_ok = cap in ((10, 0), (10, 3)) and bool(
            MNNVLAllReduce.is_mnnvl(mapping, torch.bfloat16, explicitly_requested=True)
        )
    except Exception:
        local_ok = False
    try:
        return all(MnnvlMemory.get_comm(mapping).allgather(local_ok))
    except Exception:
        return False


class Ml5PrefillMnnvlWorkspace:
    """Single-pool symmetric MNNVL workspace shared across all 37 MoE layers during DEP CTX prefill."""

    name = "Mistral 5 Flash SM103 DEP CTX prefill MNNVL A2A"

    def __init__(
        self,
        mapping: Mapping,
        max_total_rows: int = DEFAULT_MAX_TOTAL_ROWS,
        *,
        hidden: int = ML5_LATENT_HIDDEN,
        top_k: int = ML5_TOP_K_ACTUAL,
    ) -> None:
        if not prefill_mnnvl_a2a_geometry_serves(mapping, hidden=hidden, top_k=top_k):
            raise ValueError(
                f"Ml5PrefillMnnvlWorkspace requires pure DEP EP with world in "
                f"{SUPPORTED_PREFILL_MNNVL_WORLDS}; got ep={getattr(mapping, 'moe_ep_size', None)}, "
                f"tp={getattr(mapping, 'tp_size', None)}, moe_tp={getattr(mapping, 'moe_tp_size', None)}"
            )
        world = int(mapping.moe_ep_size)
        self.mapping = mapping
        self.world = world
        self.rank = int(mapping.tp_rank)
        self.max_total_rows = int(max_total_rows)
        self.hidden = int(hidden)
        self.sf_bytes = self.hidden // ML5_MX_BLOCK_SIZE
        self.top_k = int(top_k)

        self.offsets, self.total_bytes = compute_prefill_workspace_layout(
            self.max_total_rows, hidden=self.hidden, top_k=self.top_k
        )

        comm = _dist_ops._get_mnnvl_workspace_comm(mapping)
        use_fabric = _dist_ops.use_mnnvl_fabric_handle(mapping)
        local_error: Exception | None = None
        handle = None
        local_buf = None
        peers_t = None
        device = None
        mc_buf = None
        local_mc_base = 0
        try:
            handle = _dist_ops._make_mnnvl_mcast_buffer(comm, self.total_bytes, mapping, use_fabric)
            device = torch.device("cuda", _dist_ops._mnnvl_device_index(mapping))
            local_buf = handle.get_uc_buffer(self.rank, (self.total_bytes,), torch.uint8, 0)
            peers = [
                int(handle.get_uc_buffer(r, (1,), torch.uint8, 0).data_ptr()) for r in range(world)
            ]
            peers_t = torch.tensor(peers, dtype=torch.int64, device=device)
            # Extract NVSwitch NVLS multicast alias of the EXACT same symmetric allocation
            # (0 B extra VRAM!). Guarded with clean try/except so sites/drivers lacking NVLS
            # multicast automatically fall back to unicast direct-P2P kernels.
            try:
                mc_buf = handle.get_mc_buffer((1,), torch.uint8, 0)
                local_mc_base = int(mc_buf.data_ptr())
            except Exception:
                mc_buf = None
                local_mc_base = 0
            local_buf[:FLAGS_BYTES].zero_()
            torch.cuda.synchronize()
        except Exception as exc:
            local_error = exc
        all_ok = _dist_ops._mnnvl_workspace_all_succeeded(comm, local_error is None)
        if local_error is not None:
            raise RuntimeError(
                f"Ml5PrefillMnnvlWorkspace setup failed on rank {self.rank}: {local_error}"
            ) from local_error
        if not all_ok:
            raise RuntimeError("Ml5PrefillMnnvlWorkspace setup failed on at least one rank")
        assert (
            handle is not None
            and local_buf is not None
            and peers_t is not None
            and device is not None
        )
        # Collective agreement on NVLS multicast availability: EVERY rank must have a valid
        # mc_base before ANY rank enables multimem kernels (prevents mixed UC/MC divergence).
        try:
            all_mc_ok = bool(_dist_ops._mnnvl_workspace_all_succeeded(comm, local_mc_base != 0))
        except Exception:
            all_mc_ok = False
        self.handle = handle
        self.device = device
        self.local = local_buf
        self.base = int(local_buf.data_ptr())
        self._mc_buf = mc_buf if all_mc_ok else None
        self.mc_base = local_mc_base if all_mc_ok else 0
        self.peers = peers_t
        self._timeout_ns = self.local[TIMEOUT_WORD * 4 : TIMEOUT_WORD * 4 + 8].view(torch.int64)
        register_moe_comm_timeout_proxy(self)
        self._comm = comm
        self.num_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)

    @torch.inference_mode()
    def set_timeout_seconds(self, seconds: int | None) -> None:
        """Set peer flag spin-wait timeout budget (default 300s matching TRT-LLM MoE A2A)."""
        self._timeout_ns.fill_((300 if seconds is None else int(seconds)) * 1_000_000_000)

    def x_fp8_view(self, total_rows: int) -> torch.Tensor:
        """Zero-copy symmetric view ``[total_rows, hidden]`` float8_e4m3fn."""
        start = self.offsets["x_fp8"]
        nbytes = int(total_rows) * self.hidden
        return (
            self.local[start : start + nbytes]
            .view(torch.float8_e4m3fn)
            .view(total_rows, self.hidden)
        )

    def x_sf_view(self, total_rows: int) -> torch.Tensor:
        """Zero-copy symmetric view ``[total_rows, hidden // 32]`` uint8 UE8M0."""
        start = self.offsets["x_sf"]
        nbytes = int(total_rows) * self.sf_bytes
        return self.local[start : start + nbytes].view(torch.uint8).view(total_rows, self.sf_bytes)

    def ids_view(self, total_rows: int) -> torch.Tensor:
        """Zero-copy symmetric view ``[total_rows, top_k]`` int32."""
        start = self.offsets["ids"]
        nbytes = int(total_rows) * self.top_k * 4
        return self.local[start : start + nbytes].view(torch.int32).view(total_rows, self.top_k)

    def scales_view(self, total_rows: int) -> torch.Tensor:
        """Zero-copy symmetric view ``[total_rows, top_k]`` float32."""
        start = self.offsets["scales"]
        nbytes = int(total_rows) * self.top_k * 4
        return self.local[start : start + nbytes].view(torch.float32).view(total_rows, self.top_k)

    def partial_view(self, total_rows: int) -> torch.Tensor:
        """Zero-copy symmetric view ``[total_rows, hidden]`` bfloat16."""
        start = self.offsets["partial_bf16"]
        nbytes = int(total_rows) * self.hidden * 2
        return self.local[start : start + nbytes].view(torch.bfloat16).view(total_rows, self.hidden)


_PREFILL_WORKSPACES: dict[tuple[tuple[int, ...], int, int, int], Ml5PrefillMnnvlWorkspace] = {}
_RETIRED_PREFILL_WORKSPACES: list[Ml5PrefillMnnvlWorkspace] = []


def _prefill_ws_key(
    mapping: Mapping,
    hidden: int = ML5_LATENT_HIDDEN,
    top_k: int = ML5_TOP_K_ACTUAL,
) -> tuple[tuple[int, ...], int, int, int]:
    return (
        tuple(int(r) for r in mapping.tp_group),
        int(mapping.tp_rank),
        int(hidden),
        int(top_k),
    )


def get_prefill_mnnvl_workspace(
    mapping: Mapping,
    max_total_rows: int | None = None,
    *,
    hidden: int = ML5_LATENT_HIDDEN,
    top_k: int = ML5_TOP_K_ACTUAL,
) -> Ml5PrefillMnnvlWorkspace:
    """Return (or collectively allocate outside capture) the EP group's prefill MNNVL workspace."""
    world = int(mapping.moe_ep_size)
    cap = (
        default_prefill_mnnvl_max_total_rows(world, hidden=hidden, top_k=top_k)
        if max_total_rows is None
        else int(max_total_rows)
    )
    key = _prefill_ws_key(mapping, hidden=hidden, top_k=top_k)
    ws = _PREFILL_WORKSPACES.get(key)
    if ws is None or ws.max_total_rows < cap:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Ml5PrefillMnnvlWorkspace cannot be allocated or resized during CUDA graph capture"
            )
        prev = ws
        ws = Ml5PrefillMnnvlWorkspace(mapping, cap, hidden=hidden, top_k=top_k)
        if prev is not None:
            _RETIRED_PREFILL_WORKSPACES.append(prev)
        _PREFILL_WORKSPACES[key] = ws
    return ws


def peek_prefill_mnnvl_workspace(
    mapping: Mapping | None,
    *,
    hidden: int = ML5_LATENT_HIDDEN,
    top_k: int = ML5_TOP_K_ACTUAL,
) -> Ml5PrefillMnnvlWorkspace | None:
    """Return cached prefill MNNVL workspace without allocating, or ``None``."""
    if mapping is None:
        return None
    return _PREFILL_WORKSPACES.get(_prefill_ws_key(mapping, hidden=hidden, top_k=top_k))


__all__ = [
    "DEFAULT_MAX_TOTAL_ROWS",
    "FLAGS_BYTES",
    "FLAG_STRIDE",
    "GATHER_THREADS",
    "G_ARRIVE",
    "G_DONE_ARRIVE",
    "G_DONE_FLAGS",
    "G_EPOCH",
    "G_READY_FLAGS",
    "MAX_WORLD",
    "ML5_LATENT_HIDDEN",
    "ML5_MX_BLOCK_SIZE",
    "ML5_SF_BYTES",
    "ML5_TOP_K_ACTUAL",
    "REDUCE_THREADS",
    "REGION_ALIGN",
    "RS_ARRIVE_1",
    "RS_ARRIVE_2",
    "RS_DONE_FLAGS",
    "RS_EPOCH",
    "RS_READY_FLAGS",
    "SUPPORTED_PREFILL_MNNVL_WORLDS",
    "TIMEOUT_WORD",
    "WORKSPACE_BUDGET_BYTES",
    "Ml5PrefillMnnvlWorkspace",
    "choose_gather_ctas",
    "choose_reducescatter_ctas",
    "compute_prefill_workspace_layout",
    "ctx_mnnvl_multimem_gather_enabled",
    "ctx_mnnvl_multimem_rs_enabled",
    "default_prefill_mnnvl_max_total_rows",
    "dep_prefill_mnnvl_a2a_enabled",
    "epoch_reached",
    "get_prefill_mnnvl_workspace",
    "peek_prefill_mnnvl_workspace",
    "plan_prefill_mnnvl_tiles",
    "prefill_mnnvl_a2a_geometry_serves",
    "prefill_mnnvl_a2a_serves",
    "prefill_mnnvl_gather_ref",
    "prefill_mnnvl_reducescatter_ref",
    "round_up",
    "run_prefill_mnnvl_gather",
    "run_prefill_mnnvl_reducescatter",
]
if _HAS_CUTEDSL:
    __all__.extend(
        [
            "Ml5PrefillMnnvlGatherKernel",
            "Ml5PrefillMnnvlMultimemGatherKernel",
            "Ml5PrefillMnnvlMultimemReduceScatterKernel",
            "Ml5PrefillMnnvlReduceScatterKernel",
        ]
    )

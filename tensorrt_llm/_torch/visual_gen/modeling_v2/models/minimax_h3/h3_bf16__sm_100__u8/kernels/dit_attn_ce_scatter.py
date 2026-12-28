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
"""Copy-Engine overlapped Ulysses P2P scatter and hardened combine-v7b2 QKV->2-CTA-Attn->Out op.

Winning combine-v7b2 configuration (backed by 8xGB200 probe_v7b_dist_v5.json):
  - Fix #1 (default ON): Safe cluster-uniform Pass-1 early-exit + adaptive per-head MUFU.EX2 shift.
  - Fix #2 shared-only (default ON): Single-pass 7-head certification shared across the 5+2 CE
            overlap split; fused QKV norm trailer disabled by default so stock H3QkvP2PCute runs
            bit-for-bit identical to combine-v7d2 with zero QKV epilogue tax (-9.9 us/L).
  - Fix #3 (default OFF): Opt-in 2-CTA ragged delegation via H3_PR24441_DELEG_ENABLE=1.
  - Coexists cleanly with H3AsymShard SwPowerCap alpha=0.60 warmup calibration (Steps 10..44).
"""

from __future__ import annotations

import array
import ctypes
import math
from dataclasses import dataclass
from typing import Optional

import torch

from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger

from ..ops.dit_attn_cute import (
    MIN_DISPATCH_SEQ_LEN,
    PAIR_M,
    SCALE,
    D,
    can_dispatch,
    dit_attn_cute_available,
    get_default_dit_attn_cute_cache,
    pr24441_ce_overlap_enabled,
    pr24441_ce_tail_heads,
    r4_attn_p2p_epilogue_enabled,
    r4_ce_sm_self_copy_enabled,
    r4_fused_qk_norm_v2_enabled,
    resolve_ce_tail_heads,
)
from .dit_attn_cute import (
    get_warmup_pass2_active_blocks,
    is_warmup_pass2_locked,
    r5_bypass_pass2_blocks_enabled,
    r5_ragged_inline_exact_enabled,
)
from .fmha_delegation import (
    dit_attn_2cta_deleg_ce_overlap_enabled,
    get_active_fmha_delegation_plan,
    get_calibrated_fmha_times,
    hot_fmha_record_end,
    hot_fmha_record_start,
    is_warmup_fmha_step_recording,
    r5_ragged_p2p_deleg_enabled,
    record_fmha_execution,
    resolve_dit_attn_2cta_delegation_plan,
)
from .qkv_qk_rope_p2p_cute import _CUTE_DSL_AVAILABLE as _QKV_CUTE_AVAILABLE
from .qkv_qk_rope_p2p_cute import (
    HEAD_DIM,
    HEADS_PER_RANK,
    NORM_TRAILER_BYTES,
    NUM_HEADS,
    ROT,
    WORLD_SIZE,
    R4P2PPreflightUnavailableError,
    launch_qkv_qk_rope_p2p_deleg,
    launch_qkv_qk_rope_p2p_deleg_r5,
    qkv_qk_rope_p2p_cute,
    qkv_qk_rope_p2p_cute_r4,
)
from .ulysses_p2p_scatter import (
    _DEFAULT_TIMEOUT_MS,
    _GROUPS,
    _TRITON_AVAILABLE,
    _get_workspace,
    _hot_timing_out_post_barrier,
    _hot_timing_out_pre_barrier,
    _launch_out_scatter_kernel,
    _parse_shard_rows_spec,
    h3_ulysses_p2p_out,
    h3_ulysses_p2p_out_deleg,
    h3_ulysses_p2p_out_var_heads,
)
from .whole_head_balance import (
    cleanup_whole_head_caches,
    r4_head_balance_enabled,
    resolve_active_whole_head_plan,
)

if _TRITON_AVAILABLE:
    import inspect as _triton_inspect

    import triton
    import triton.language as tl

    def _triton_jit_symbolic(no_spec_names: tuple[str, ...]):
        """Disable Triton scalar specialization on runtime shape/rank args."""
        params = _triton_inspect.signature(triton.jit).parameters
        if "do_not_specialize" in params:
            return triton.jit(do_not_specialize=list(no_spec_names))
        return triton.jit

    @_triton_jit_symbolic(
        ("dst_h_off_heads", "src_row_start", "src_row_end", "zero_pad_after", "only_peer")
    )
    def _ulysses_p2p_out_head_slice_kernel(
        src_ptr,
        peer_ptrs_ptr,
        peer_rows_ptr,
        peer_offs_ptr,
        dst_h_off_heads,
        full_heads: tl.constexpr,
        h_cnt: tl.constexpr,
        src_row_start,
        src_row_end,
        zero_pad_after,
        only_peer,
        BLOCK_M: tl.constexpr,
        HEAD_DIM_C: tl.constexpr,
    ):
        """Scatter contiguous head slice ``[src_rows, h_cnt, 128]`` + inline zero-pad to peers."""
        row_blk = tl.program_id(0)
        peer = tl.program_id(1)
        if only_peer >= 0 and peer != only_peer:
            return

        m_peer = tl.load(peer_rows_ptr + peer)
        row_base = row_blk * BLOCK_M
        if row_base >= m_peer:
            return

        dst_base_i64 = tl.load(peer_ptrs_ptr + peer)
        dst_base_ptr = tl.cast(dst_base_i64, tl.pointer_type(tl.bfloat16))
        g_off = tl.load(peer_offs_ptr + peer)

        dst_row_stride = full_heads * HEAD_DIM_C
        dst_h_off = dst_h_off_heads * HEAD_DIM_C
        src_row_stride = h_cnt * HEAD_DIM_C
        cols = tl.arange(0, HEAD_DIM_C)

        for r_i in tl.static_range(BLOCK_M):
            local_r = row_base + r_i
            if local_r < m_peer:
                local_r_i64 = local_r.to(tl.int64)
                g_row = g_off + local_r
                if g_row >= src_row_start and g_row < src_row_end:
                    s_row_i64 = (g_row - src_row_start).to(tl.int64)
                    for h_i in tl.static_range(h_cnt):
                        val = tl.load(
                            src_ptr + s_row_i64 * src_row_stride + h_i * HEAD_DIM_C + cols
                        )
                        tl.store(
                            dst_base_ptr
                            + local_r_i64 * dst_row_stride
                            + dst_h_off
                            + h_i * HEAD_DIM_C
                            + cols,
                            val,
                        )
                elif zero_pad_after >= 0 and g_row >= zero_pad_after:
                    zeros = tl.zeros((HEAD_DIM_C,), dtype=tl.bfloat16)
                    for h_i in tl.static_range(h_cnt):
                        tl.store(
                            dst_base_ptr
                            + local_r_i64 * dst_row_stride
                            + dst_h_off
                            + h_i * HEAD_DIM_C
                            + cols,
                            zeros,
                        )


@dataclass(frozen=True)
class PeerRowSlicePlan:
    """Exact row ranges for one peer rank across main, tail, and zero-padding segments."""

    peer: int
    global_row_start: int
    peer_rows: int
    main_dst_row: int
    main_src_row: int
    main_rows: int
    tail_dst_row: int
    tail_src_row: int
    tail_rows: int
    pad_dst_row: int
    pad_rows: int


def ring_peer_order(rank: int, world_size: int) -> tuple[int, ...]:
    """Ring-swizzled peer ordering to avoid NVLink incast when all ranks DMA concurrently."""
    if world_size <= 0:
        return ()
    return tuple((rank + 1 + step) % world_size for step in range(world_size))


def plan_peer_row_slices(
    shard_rows: tuple[int, ...],
    rows_valid: int,
    rows_main: int,
) -> tuple[PeerRowSlicePlan, ...]:
    """Compute exact non-overlapping (main, tail, pad) row partitions for every peer."""
    if rows_main < 0 or rows_valid < 0 or rows_main > rows_valid:
        raise ValueError(f"Invalid row bounds: rows_main={rows_main}, rows_valid={rows_valid}.")
    plans: list[PeerRowSlicePlan] = []
    cursor = 0
    for peer, m_p in enumerate(shard_rows):
        g_lo = cursor
        g_hi = cursor + m_p
        cursor = g_hi

        m_lo = max(g_lo, 0)
        m_hi = min(g_hi, rows_main)
        n_main = max(0, m_hi - m_lo)
        main_dst_row = m_lo - g_lo if n_main > 0 else 0
        main_src_row = m_lo if n_main > 0 else 0

        t_lo = max(g_lo, rows_main)
        t_hi = min(g_hi, rows_valid)
        n_tail = max(0, t_hi - t_lo)
        tail_dst_row = t_lo - g_lo if n_tail > 0 else n_main
        tail_src_row = t_lo - rows_main if n_tail > 0 else 0

        p_lo = max(g_lo, rows_valid)
        p_hi = g_hi
        n_pad = max(0, p_hi - p_lo)
        pad_dst_row = p_lo - g_lo if n_pad > 0 else n_main + n_tail

        plans.append(
            PeerRowSlicePlan(
                peer=peer,
                global_row_start=g_lo,
                peer_rows=m_p,
                main_dst_row=main_dst_row,
                main_src_row=main_src_row,
                main_rows=n_main,
                tail_dst_row=tail_dst_row,
                tail_src_row=tail_src_row,
                tail_rows=n_tail,
                pad_dst_row=pad_dst_row,
                pad_rows=n_pad,
            )
        )
    return tuple(plans)


class _CudaRuntime:
    """Thin ctypes wrapper for cudaMemcpy2DAsync / cudaMemset2DAsync on MNNVL symm_mem pointers."""

    _MEMCPY_D2D = 3

    def __init__(self) -> None:
        self._lib: Optional[ctypes.CDLL] = None
        self._init_attempted = False
        self._available = False

    def _ensure_loaded(self) -> bool:
        if self._init_attempted:
            return self._available
        self._init_attempted = True
        candidates = ("libcudart.so", "libcudart.so.12", "libcudart.so.13", None)
        for name in candidates:
            try:
                lib = ctypes.CDLL(name)
                memcpy2d = lib.cudaMemcpy2DAsync
                memset2d = lib.cudaMemset2DAsync
                memcpy2d.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_size_t,
                    ctypes.c_size_t,
                    ctypes.c_int,
                    ctypes.c_void_p,
                ]
                memcpy2d.restype = ctypes.c_int
                memset2d.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_int,
                    ctypes.c_size_t,
                    ctypes.c_size_t,
                    ctypes.c_void_p,
                ]
                memset2d.restype = ctypes.c_int
                self._lib = lib
                self._available = True
                return True
            except (OSError, AttributeError):
                continue
        return False

    @property
    def available(self) -> bool:
        return self._ensure_loaded()

    def memcpy2d_async(
        self,
        dst: int,
        dpitch: int,
        src: int,
        spitch: int,
        width: int,
        height: int,
        stream_ptr: int,
    ) -> None:
        if height <= 0 or width <= 0:
            return
        if not self._ensure_loaded() or self._lib is None:
            raise RuntimeError("libcudart cudaMemcpy2DAsync is unavailable.")
        rc = self._lib.cudaMemcpy2DAsync(
            ctypes.c_void_p(dst),
            ctypes.c_size_t(dpitch),
            ctypes.c_void_p(src),
            ctypes.c_size_t(spitch),
            ctypes.c_size_t(width),
            ctypes.c_size_t(height),
            ctypes.c_int(self._MEMCPY_D2D),
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise RuntimeError(f"cudaMemcpy2DAsync failed with cudaError={rc}")

    def memset2d_async(
        self,
        dst: int,
        pitch: int,
        value: int,
        width: int,
        height: int,
        stream_ptr: int,
    ) -> None:
        if height <= 0 or width <= 0:
            return
        if not self._ensure_loaded() or self._lib is None:
            raise RuntimeError("libcudart cudaMemset2DAsync is unavailable.")
        rc = self._lib.cudaMemset2DAsync(
            ctypes.c_void_p(dst),
            ctypes.c_size_t(pitch),
            ctypes.c_int(value),
            ctypes.c_size_t(width),
            ctypes.c_size_t(height),
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise RuntimeError(f"cudaMemset2DAsync failed with cudaError={rc}")


_CUDART = _CudaRuntime()


class _CeScatterState:
    """Per-device Copy-Engine stream and synchronization events."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        with torch.cuda.device(device):
            self.ce_stream = torch.cuda.Stream(device=device)
            self.first_ready_event = torch.cuda.Event(enable_timing=False)
            self.ce_done_event = torch.cuda.Event(enable_timing=False)


_CE_STATES: dict[int, _CeScatterState] = {}
_DELEG_REM_META_CACHE: dict[tuple[object, ...], tuple[torch.Tensor, int]] = {}
_R4_WS_PREFLIGHT_CACHE: dict[tuple[str, int], bool] = {}


def _get_ce_state(device: torch.device) -> _CeScatterState:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    state = _CE_STATES.get(idx)
    if state is None:
        state = _CeScatterState(device)
        _CE_STATES[idx] = state
    return state


_CE_INT32_ARRAY_CODE = "i" if array.array("i").itemsize == 4 else "l"
_CE_REM_PINNED_RING_SLOTS = 4
_CE_REM_PINNED_RINGS: dict[int, tuple[list[torch.Tensor | None], int]] = {}


def _stage_int32_vector(values: list[int], device: torch.device) -> torch.Tensor:
    total_len = len(values)
    if total_len == 0:
        return torch.empty(0, dtype=torch.int32, device=device)
    packed_values = array.array(_CE_INT32_ARRAY_CODE, values)
    src_view = torch.frombuffer(packed_values, dtype=torch.int32)
    if device.type == "cuda" and torch.cuda.is_available():
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        ring_entry = _CE_REM_PINNED_RINGS.get(int(dev_idx))
        if ring_entry is None:
            ring_slots: list[torch.Tensor | None] = [None] * _CE_REM_PINNED_RING_SLOTS
            ring_cursor = 0
        else:
            ring_slots, ring_cursor = ring_entry
        slot_idx = ring_cursor % _CE_REM_PINNED_RING_SLOTS
        host_slot = ring_slots[slot_idx]
        if host_slot is None or int(host_slot.numel()) < total_len:
            host_slot = torch.empty(
                max(512, total_len), dtype=torch.int32, pin_memory=prefer_pinned()
            )
            ring_slots[slot_idx] = host_slot
        _CE_REM_PINNED_RINGS[int(dev_idx)] = (ring_slots, ring_cursor + 1)
        host_slice = host_slot.narrow(0, 0, total_len)
        host_slice.copy_(src_view)
        out_dev = torch.empty(total_len, dtype=torch.int32, device=device)
        out_dev.copy_(host_slice, non_blocking=True)
        return out_dev
    return src_view.clone().to(device=device)


def _get_cached_deleg_rem_meta(
    rem_tasks,
    *,
    eff_valid_seq: int,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    """Return cached ``(rem_meta_dev, max_rows)`` for Option-Z tail slice scatter (0 per-step H2D)."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    sig = tuple(
        (int(t.global_head), int(t.q_lo), int(t.q_hi), int(t.q_base_tok)) for t in rem_tasks
    )
    key = (dev_idx, int(eff_valid_seq), sig)
    cached = _DELEG_REM_META_CACHE.get(key)
    if cached is not None:
        return cached
    rem_meta: list[int] = []
    max_rows = 0
    for gh, q_lo, q_hi, q_base_tok in sig:
        is_tail = 1 if q_hi == eff_valid_seq else 0
        rem_meta.extend([gh, q_lo, q_hi, q_base_tok, is_tail])
        rows = q_hi - q_lo
        if rows > max_rows:
            max_rows = rows
    with torch.inference_mode(False):
        rem_meta_dev = _stage_int32_vector(rem_meta, device)
    entry = (rem_meta_dev, max_rows)
    _DELEG_REM_META_CACHE[key] = entry
    return entry


_WEIGHT_PTR_TO_BLOCK_IDX: dict[int, dict[int, int]] = {}
_MAX_TRACKED_WEIGHT_BLOCKS = 64


def _resolve_block_idx_from_weight(weight: torch.Tensor, eff_valid_seq: int) -> int:
    """Deterministically map DiT block QKV weight pointers to 0..N-1 opaque to TorchDynamo.

    All 8 ranks visit ``transformer_blocks[0..N-1]`` in identical sequential order on Step 0, so
    each rank assigns identical block indices without passing ``layer_idx`` through ``torch.compile``
    (which would otherwise specialize 50 separate Inductor graphs instead of sharing 1 graph).
    """
    if eff_valid_seq < MIN_DISPATCH_SEQ_LEN:
        return -1
    dev_idx = weight.device.index if weight.device.index is not None else -1
    tbl = _WEIGHT_PTR_TO_BLOCK_IDX.get(int(dev_idx))
    if tbl is None:
        tbl = {}
        _WEIGHT_PTR_TO_BLOCK_IDX[int(dev_idx)] = tbl
    ptr = int(weight.data_ptr())
    idx = tbl.get(ptr)
    if idx is not None:
        return idx
    if len(tbl) >= _MAX_TRACKED_WEIGHT_BLOCKS:
        return -1
    idx = len(tbl)
    tbl[ptr] = idx
    return idx


def cleanup_ce_scatter_states() -> None:
    _CE_STATES.clear()
    _DELEG_REM_META_CACHE.clear()
    _R4_WS_PREFLIGHT_CACHE.clear()
    _WEIGHT_PTR_TO_BLOCK_IDX.clear()
    cleanup_whole_head_caches()


def _launch_head_slice_scatter(
    src: torch.Tensor,
    *,
    peer_ptrs: torch.Tensor,
    peer_rows_dev: torch.Tensor,
    peer_offsets_dev: torch.Tensor,
    cached_max_rows: int,
    rank: int,
    world_size: int,
    heads_per_rank: int,
    h_start: int,
    h_cnt: int,
    src_row_start: int,
    src_row_end: int,
    zero_pad_after: int,
    global_head_offset: int | None = None,
    full_heads: int | None = None,
    only_peer: int = -1,
) -> None:
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is required for partial head-slice SM P2P scatter.")
    if not src.is_contiguous():
        src = src.contiguous()
    eff_full_heads = heads_per_rank * world_size if full_heads is None else int(full_heads)
    eff_dst_h = (
        rank * heads_per_rank + h_start
        if global_head_offset is None
        else int(global_head_offset) + h_start
    )
    block_m = 8
    grid = ((cached_max_rows + block_m - 1) // block_m, world_size)
    _ulysses_p2p_out_head_slice_kernel[grid](
        src,
        peer_ptrs,
        peer_rows_dev,
        peer_offsets_dev,
        dst_h_off_heads=eff_dst_h,
        full_heads=eff_full_heads,
        h_cnt=h_cnt,
        src_row_start=src_row_start,
        src_row_end=src_row_end,
        zero_pad_after=zero_pad_after,
        only_peer=int(only_peer),
        BLOCK_M=block_m,
        HEAD_DIM_C=D,
        num_warps=4,
    )


def simulate_ce_split_and_self_copy_cpu(
    attn_out_per_rank: list[torch.Tensor],
    shard_rows: tuple[int, ...],
    head_counts: tuple[int, ...],
    *,
    ce_split_heads: int = 0,
    tail_heads_default: int = 2,
    sm_self_copy: bool = False,
) -> tuple[list[torch.Tensor], dict[str, object]]:
    """Bit-exact pure-CPU simulator for Feature 1 Option B (5+2 / 6+1 CE split + SM local self-copy).

    Verifies that every peer's ``[M_p, 56, 128]`` output tensor (including tail zero-padding)
    matches the monolithic reference regardless of split boundary, ``sm_self_copy``, or whole-head
    counts ``H_r in {6, 7, 8}``, and reports exact CE DMA vs SM byte transfers.
    """
    world = len(shard_rows)
    full_heads = sum(head_counts)
    s_valid = int(attn_out_per_rank[0].shape[0])
    peer_bufs = [
        torch.full((int(m), full_heads, D), -99.0, dtype=torch.bfloat16) for m in shard_rows
    ]
    ce_bytes = 0
    sm_self_bytes = 0
    sm_tail_bytes = 0
    head_offset = 0
    for r in range(world):
        h_r = int(head_counts[r])
        src_r = attn_out_per_rank[r]
        assert src_r.shape == (s_valid, h_r, D)
        if ce_split_heads > 0 and h_r > 1:
            first_h = min(int(ce_split_heads), h_r - 1)
            tail_h = h_r - first_h
        else:
            tail_h = min(int(tail_heads_default), max(1, h_r - 1))
            first_h = h_r - tail_h
        plans = plan_peer_row_slices(shard_rows, s_valid, s_valid)
        # Leading first_h heads: CE DMA for remote peers (and self iff not sm_self_copy).
        for peer in ring_peer_order(r, world):
            p = plans[peer]
            if sm_self_copy and peer == r:
                if p.main_rows > 0:
                    peer_bufs[peer][
                        p.main_dst_row : p.main_dst_row + p.main_rows,
                        head_offset : head_offset + first_h,
                        :,
                    ] = src_r[p.main_src_row : p.main_src_row + p.main_rows, :first_h, :]
                    sm_self_bytes += p.main_rows * first_h * D * 2
                if p.pad_rows > 0:
                    peer_bufs[peer][
                        p.pad_dst_row : p.pad_dst_row + p.pad_rows,
                        head_offset : head_offset + first_h,
                        :,
                    ] = 0
            else:
                if p.main_rows > 0:
                    peer_bufs[peer][
                        p.main_dst_row : p.main_dst_row + p.main_rows,
                        head_offset : head_offset + first_h,
                        :,
                    ] = src_r[p.main_src_row : p.main_src_row + p.main_rows, :first_h, :]
                    ce_bytes += p.main_rows * first_h * D * 2
                if p.pad_rows > 0:
                    peer_bufs[peer][
                        p.pad_dst_row : p.pad_dst_row + p.pad_rows,
                        head_offset : head_offset + first_h,
                        :,
                    ] = 0
        # Trailing tail_h heads: SM scatter to all peers.
        for peer in range(world):
            p = plans[peer]
            if p.main_rows > 0:
                peer_bufs[peer][
                    p.main_dst_row : p.main_dst_row + p.main_rows,
                    head_offset + first_h : head_offset + h_r,
                    :,
                ] = src_r[p.main_src_row : p.main_src_row + p.main_rows, first_h:, :]
                sm_tail_bytes += p.main_rows * tail_h * D * 2
            if p.pad_rows > 0:
                peer_bufs[peer][
                    p.pad_dst_row : p.pad_dst_row + p.pad_rows,
                    head_offset + first_h : head_offset + h_r,
                    :,
                ] = 0
        head_offset += h_r
    stats: dict[str, object] = {
        "ce_bytes": ce_bytes,
        "sm_self_bytes": sm_self_bytes,
        "sm_tail_bytes": sm_tail_bytes,
        "sm_self_copy": sm_self_copy,
    }
    return peer_bufs, stats


def dit_attn_p2p_epilogue_forward(
    qt: torch.Tensor,
    kt: torch.Tensor,
    vt: torch.Tensor,
    *,
    group_name: str,
    local_rows: int,
    world_size: int,
    shard_rows: tuple[int, ...],
    global_head_offset: int | None = None,
    full_heads: int = NUM_HEADS,
    use_polynomial: bool | None = None,
    early_exit: bool | None = None,
    adaptive_shift: bool | None = None,
    persistent_pass1: bool | None = None,
    fused_norm_partials: torch.Tensor | None = None,
    rank_m_tiles: torch.Tensor | None = None,
    on_before_barrier: object = None,
    block_idx: int = -1,
    record_warmup_pass2: bool = False,
) -> torch.Tensor | None:
    """Feature 1 Option A: direct MNNVL P2P output epilogue inside 2-CTA dit_attn_cute.

    Writes BF16 attention output directly into peer symmetric memory from Pass-1/Pass-2 epilogues
    (zero local HBM O buffer, zero CE DMA stream, zero SM tail scatter kernel).
    """
    if world_size != WORLD_SIZE or full_heads != NUM_HEADS:
        return None
    max_peer_rows = max(shard_rows) if shard_rows else 0
    if max_peer_rows == 0:
        return qt.new_empty((1, local_rows, full_heads, D))
    max_out_bytes = max_peer_rows * full_heads * D * 2
    ws = _get_workspace(group_name, qt.device, req_out_bytes=max_out_bytes)
    if ws is None or ws.world_size != world_size or max_out_bytes > ws.out_slot_bytes:
        return None

    heads = int(qt.shape[2])
    eff_gh_off = ws.rank * heads if global_head_offset is None else int(global_head_offset)
    eff_valid_seq = int(qt.shape[1])
    pad_end = sum(int(r) for r in shard_rows)

    slot, peer_ptrs, elem_offset = ws.next_out_slot()
    _, peer_offsets_dev, _ = ws.get_peer_shard_meta(shard_rows)
    cache = get_default_dit_attn_cute_cache()
    cache.forward_p2p(
        qt,
        kt,
        vt,
        peer_ptrs=peer_ptrs,
        peer_offsets=peer_offsets_dev,
        me_rank=ws.rank,
        global_head_offset=eff_gh_off,
        pad_end=pad_end,
        valid_seq_len=eff_valid_seq,
        use_polynomial=use_polynomial,
        early_exit=early_exit,
        adaptive_shift=adaptive_shift,
        persistent_pass1=persistent_pass1,
        fused_norm_partials=fused_norm_partials,
        rank_m_tiles=rank_m_tiles,
        block_idx=block_idx,
        record_warmup_pass2=record_warmup_pass2,
    )
    if callable(on_before_barrier):
        on_before_barrier()
    _hot_timing_out_pre_barrier(qt.device)
    ws.handle.barrier(channel=2 + slot, timeout_ms=_DEFAULT_TIMEOUT_MS)
    _hot_timing_out_post_barrier(qt.device)
    n_elems = local_rows * full_heads * D
    return ws.local_bf16[elem_offset : elem_offset + n_elems].view(1, local_rows, full_heads, D)


def dit_attn_ce_scatter_forward(
    qt: torch.Tensor,
    kt: torch.Tensor,
    vt: torch.Tensor,
    *,
    group_name: str,
    local_rows: int,
    world_size: int,
    shard_rows: tuple[int, ...],
    tail_split_mode: str | None = None,
    tail_heads: int | None = None,
    force_apart: bool = False,
    global_head_offset: int | None = None,
    full_heads: int | None = None,
    sm_self_copy: bool | None = None,
    use_polynomial: bool | None = None,
    runtime_weight_shift: bool | None = None,
    early_exit: bool | None = None,
    adaptive_shift: bool | None = None,
    shared_certify: bool | None = None,
    fused_norm_partials: torch.Tensor | None = None,
    rank_m_tiles: torch.Tensor | None = None,
    on_before_barrier: object = None,
) -> torch.Tensor | None:
    """Run ``forward_last_head_apart`` with Copy-Engine DMA + Fix #1/#2 shared certification.

    Supports Round-4 Feature 1 Option B (6+1 split via ``H3_R4_CE_SPLIT_HEADS=6`` and SM local
    self-copy via ``H3_R4_CE_SM_SELF_COPY=1``) and Feature 2 Mode A (variable ``H_r in {6,7,8}``
    via ``global_head_offset`` / ``full_heads``).
    """
    if not _CUDART.available or not _TRITON_AVAILABLE:
        return None
    heads = int(qt.shape[2])
    eff_tail_heads = resolve_ce_tail_heads(heads, tail_heads=tail_heads)
    if eff_tail_heads < 1 or heads <= eff_tail_heads:
        return None
    eff_full_heads = heads * world_size if full_heads is None else int(full_heads)
    eff_sm_self_copy = r4_ce_sm_self_copy_enabled() if sm_self_copy is None else bool(sm_self_copy)
    max_peer_rows = max(shard_rows) if shard_rows else 0
    if max_peer_rows == 0:
        return qt.new_empty((1, local_rows, eff_full_heads, D))
    max_out_bytes = max_peer_rows * eff_full_heads * D * 2
    ws = _get_workspace(group_name, qt.device, req_out_bytes=max_out_bytes)
    if ws is None or ws.world_size != world_size or max_out_bytes > ws.out_slot_bytes:
        return None

    eff_gh_off = ws.rank * heads if global_head_offset is None else int(global_head_offset)
    eff_valid_seq = int(qt.shape[1])
    cache = get_default_dit_attn_cute_cache()
    ce_state = _get_ce_state(qt.device)
    compute_stream = torch.cuda.current_stream(qt.device)

    slot_holder: list[tuple[int, torch.Tensor, int]] = []
    ce_error: list[Exception] = []
    plans_holder: list[tuple[PeerRowSlicePlan, ...]] = []

    def _between(first_out: torch.Tensor) -> None:
        slot, peer_ptrs, elem_offset = ws.next_out_slot()
        slot_holder.append((slot, peer_ptrs, elem_offset))
        rows_main = int(first_out.shape[1])
        first_heads = int(first_out.shape[2])
        plans = plan_peer_row_slices(shard_rows, eff_valid_seq, rows_main)
        plans_holder.append(plans)

        dpitch = eff_full_heads * D * 2
        spitch = first_heads * D * 2
        width = first_heads * D * 2
        dst_head_byte_off = eff_gh_off * D * 2
        out_slot_byte_off = 2 * ws.qkv_slot_bytes + slot * ws.out_slot_bytes
        src_base = first_out.data_ptr()
        ce_stream = ce_state.ce_stream
        ce_stream_ptr = int(ce_stream.cuda_stream)

        ce_state.first_ready_event.record(compute_stream)
        ce_stream.wait_event(ce_state.first_ready_event)
        first_out.record_stream(ce_stream)

        try:
            for peer in ring_peer_order(ws.rank, world_size):
                if eff_sm_self_copy and peer == ws.rank:
                    # Offload local self-copy from CE to 8 TB/s SM local HBM copy (frees 1/8 CE time).
                    continue
                p_plan = plans[peer]
                peer_slot_base = ws.peer_bufs[peer].data_ptr() + out_slot_byte_off
                if p_plan.main_rows > 0:
                    dst_ptr = peer_slot_base + p_plan.main_dst_row * dpitch + dst_head_byte_off
                    src_ptr = src_base + p_plan.main_src_row * spitch
                    _CUDART.memcpy2d_async(
                        dst_ptr,
                        dpitch,
                        src_ptr,
                        spitch,
                        width,
                        p_plan.main_rows,
                        ce_stream_ptr,
                    )
                if rows_main == eff_valid_seq and p_plan.pad_rows > 0:
                    pad_ptr = peer_slot_base + p_plan.pad_dst_row * dpitch + dst_head_byte_off
                    _CUDART.memset2d_async(
                        pad_ptr,
                        dpitch,
                        0,
                        width,
                        p_plan.pad_rows,
                        ce_stream_ptr,
                    )
        except Exception as exc:  # noqa: BLE001
            ce_error.append(exc)
        finally:
            ce_state.ce_done_event.record(ce_stream)

    res = cache.forward_last_head_apart(
        qt,
        kt,
        vt,
        between=_between,
        valid_seq_len=eff_valid_seq,
        tail_split_mode=tail_split_mode,
        tail_heads=eff_tail_heads,
        force_apart=force_apart,
        use_polynomial=use_polynomial,
        runtime_weight_shift=runtime_weight_shift,
        early_exit=early_exit,
        adaptive_shift=adaptive_shift,
        shared_certify=shared_certify,
        fused_norm_partials=fused_norm_partials,
        rank_m_tiles=rank_m_tiles,
    )
    if res is None:
        return None

    first_out, last_out, tail_out, rows_main = res
    first_heads = heads - eff_tail_heads
    slot, peer_ptrs, elem_offset = slot_holder[0]
    peer_rows_dev, peer_offsets_dev, cached_max = ws.get_peer_shard_meta(shard_rows)

    if ce_error:
        compute_stream.wait_event(ce_state.ce_done_event)
        logger.warning(
            f"PR #24441 CE cudaMemcpy2DAsync failed ({ce_error[0]}); "
            f"falling back to SM scatter for heads 0..{first_heads - 1} in this step."
        )
        if rows_main == eff_valid_seq and first_out.ndim == 4:
            _launch_out_scatter_kernel(
                first_out,
                ws,
                peer_ptrs,
                peer_rows_dev,
                peer_offsets_dev,
                heads_first=False,
                max_peer_rows=cached_max,
                world_size=world_size,
                h_start=0,
                heads_per_rank=heads,
                global_head_offset=eff_gh_off,
                full_heads=eff_full_heads,
            )
        else:
            _launch_head_slice_scatter(
                first_out,
                peer_ptrs=peer_ptrs,
                peer_rows_dev=peer_rows_dev,
                peer_offsets_dev=peer_offsets_dev,
                cached_max_rows=cached_max,
                rank=ws.rank,
                world_size=world_size,
                heads_per_rank=heads,
                h_start=0,
                h_cnt=first_heads,
                src_row_start=0,
                src_row_end=rows_main,
                zero_pad_after=eff_valid_seq if rows_main == eff_valid_seq else -1,
                global_head_offset=eff_gh_off,
                full_heads=eff_full_heads,
            )
    elif eff_sm_self_copy:
        # Execute local self-peer copy for first_out on SM (~1.8 us at 8 TB/s HBM) while remote
        # CE DMAs finish in parallel on ce_stream.
        if rows_main == eff_valid_seq and first_out.ndim == 4:
            _launch_out_scatter_kernel(
                first_out,
                ws,
                peer_ptrs,
                peer_rows_dev,
                peer_offsets_dev,
                heads_first=False,
                max_peer_rows=cached_max,
                world_size=world_size,
                h_start=0,
                heads_per_rank=heads,
                global_head_offset=eff_gh_off,
                full_heads=eff_full_heads,
                only_peer=ws.rank,
            )
        else:
            _launch_head_slice_scatter(
                first_out,
                peer_ptrs=peer_ptrs,
                peer_rows_dev=peer_rows_dev,
                peer_offsets_dev=peer_offsets_dev,
                cached_max_rows=cached_max,
                rank=ws.rank,
                world_size=world_size,
                heads_per_rank=heads,
                h_start=0,
                h_cnt=first_heads,
                src_row_start=0,
                src_row_end=rows_main,
                zero_pad_after=eff_valid_seq if rows_main == eff_valid_seq else -1,
                global_head_offset=eff_gh_off,
                full_heads=eff_full_heads,
                only_peer=ws.rank,
            )

    if rows_main == eff_valid_seq and last_out.ndim == 4:
        # SM100 CuTe-DSL 256-bit v8 SMEM-transpose peer-first scatter with inline zero-pad
        # (beats 16-row Triton head-slice scatter by ~9-12 us/layer = ~22-28 ms/video).
        _launch_out_scatter_kernel(
            last_out,
            ws,
            peer_ptrs,
            peer_rows_dev,
            peer_offsets_dev,
            heads_first=False,
            max_peer_rows=cached_max,
            world_size=world_size,
            h_start=first_heads,
            heads_per_rank=heads,
            global_head_offset=eff_gh_off,
            full_heads=eff_full_heads,
        )
    else:
        _launch_head_slice_scatter(
            last_out,
            peer_ptrs=peer_ptrs,
            peer_rows_dev=peer_rows_dev,
            peer_offsets_dev=peer_offsets_dev,
            cached_max_rows=cached_max,
            rank=ws.rank,
            world_size=world_size,
            heads_per_rank=heads,
            h_start=first_heads,
            h_cnt=eff_tail_heads,
            src_row_start=0,
            src_row_end=rows_main,
            zero_pad_after=eff_valid_seq if rows_main == eff_valid_seq else -1,
            global_head_offset=eff_gh_off,
            full_heads=eff_full_heads,
        )

    if tail_out is not None and rows_main < eff_valid_seq:
        _launch_head_slice_scatter(
            tail_out,
            peer_ptrs=peer_ptrs,
            peer_rows_dev=peer_rows_dev,
            peer_offsets_dev=peer_offsets_dev,
            cached_max_rows=cached_max,
            rank=ws.rank,
            world_size=world_size,
            heads_per_rank=heads,
            h_start=0,
            h_cnt=heads,
            src_row_start=rows_main,
            src_row_end=eff_valid_seq,
            zero_pad_after=eff_valid_seq,
            global_head_offset=eff_gh_off,
            full_heads=eff_full_heads,
        )

    compute_stream.wait_event(ce_state.ce_done_event)

    if callable(on_before_barrier):
        on_before_barrier()
    _hot_timing_out_pre_barrier(qt.device)
    ws.handle.barrier(channel=2 + slot, timeout_ms=_DEFAULT_TIMEOUT_MS)
    _hot_timing_out_post_barrier(qt.device)
    n_elems = local_rows * eff_full_heads * D
    return ws.local_bf16[elem_offset : elem_offset + n_elems].view(1, local_rows, eff_full_heads, D)


_deleg_2cta_failed = False


def _dit_attn_deleg_ce_scatter_forward(
    q_rag: torch.Tensor,
    k_rag: torch.Tensor,
    v_rag: torch.Tensor,
    *,
    ws,
    plan,
    shard_rows: tuple[int, ...],
    local_rows: int,
    fused_norm_partials: torch.Tensor | None = None,
    rank_m_tiles: torch.Tensor | None = None,
    on_before_barrier: object = None,
) -> torch.Tensor | None:
    """Option-Z: 5+2 Copy-Engine overlap inside delegated 2-CTA ragged mode (H3_PR24441_DELEG_CE_OVERLAP=1).

    Prefix tasks ``0..ce_prefix-1`` (full native heads) DMA over Copy Engine during Call 2;
    remaining tasks ``ce_prefix..B_r-1`` scatter via Triton deleg-slices kernel. 100% write-once.
    """
    if not _CUDART.available or not _TRITON_AVAILABLE:
        return None
    eff_tail = pr24441_ce_tail_heads()
    ce_prefix = HEADS_PER_RANK - eff_tail
    if (
        ce_prefix <= 0
        or len(plan.local_tasks) < ce_prefix
        or plan.dit_2cta_table_call1_dev is None
        or plan.dit_2cta_table_call2_dev is None
        or plan.dit_2cta_call1_clusters <= 0
        or plan.dit_2cta_call2_clusters <= 0
    ):
        return None
    eff_valid_seq = plan.valid_seq_len
    for idx in range(ce_prefix):
        t = plan.local_tasks[idx]
        if (
            t.global_head != ws.rank * HEADS_PER_RANK + idx
            or t.q_lo != 0
            or t.q_hi != eff_valid_seq
        ):
            return None

    from .ulysses_p2p_scatter import _ulysses_p2p_out_deleg_slices_kernel

    ce_state = _get_ce_state(q_rag.device)
    compute_stream = torch.cuda.current_stream(q_rag.device)
    slot_holder: list[tuple[int, torch.Tensor, int]] = []
    ce_error: list[Exception] = []

    def _between_deleg(o_rag_buf: torch.Tensor) -> None:
        slot, peer_ptrs, elem_offset = ws.next_out_slot()
        slot_holder.append((slot, peer_ptrs, elem_offset))
        plans = plan_peer_row_slices(shard_rows, eff_valid_seq, eff_valid_seq)
        dpitch = NUM_HEADS * D * 2
        spitch = D * 2
        width = D * 2
        out_slot_byte_off = 2 * ws.qkv_slot_bytes + slot * ws.out_slot_bytes
        o_base = o_rag_buf.data_ptr()
        ce_stream = ce_state.ce_stream
        ce_stream_ptr = int(ce_stream.cuda_stream)
        ce_state.first_ready_event.record(compute_stream)
        ce_stream.wait_event(ce_state.first_ready_event)
        o_rag_buf.record_stream(ce_stream)
        try:
            for peer in ring_peer_order(ws.rank, WORLD_SIZE):
                p_plan = plans[peer]
                peer_slot_base = ws.peer_bufs[peer].data_ptr() + out_slot_byte_off
                for idx in range(ce_prefix):
                    t = plan.local_tasks[idx]
                    dst_h_off = t.global_head * D * 2
                    if p_plan.main_rows > 0:
                        _CUDART.memcpy2d_async(
                            peer_slot_base + p_plan.main_dst_row * dpitch + dst_h_off,
                            dpitch,
                            o_base + (t.q_base_tok + p_plan.main_src_row) * spitch,
                            spitch,
                            width,
                            p_plan.main_rows,
                            ce_stream_ptr,
                        )
                    if p_plan.pad_rows > 0:
                        _CUDART.memset2d_async(
                            peer_slot_base + p_plan.pad_dst_row * dpitch + dst_h_off,
                            dpitch,
                            0,
                            width,
                            p_plan.pad_rows,
                            ce_stream_ptr,
                        )
        except Exception as exc:  # noqa: BLE001
            ce_error.append(exc)
        finally:
            ce_state.ce_done_event.record(ce_stream)

    cache = get_default_dit_attn_cute_cache()
    o_rag = cache.forward_ragged(
        q_rag,
        k_rag,
        v_rag,
        plan=plan,
        fused_norm_partials=fused_norm_partials,
        rank_m_tiles=rank_m_tiles,
        between=_between_deleg,
        use_ce_split=True,
    )
    slot, peer_ptrs, elem_offset = slot_holder[0]
    peer_rows_dev, peer_offsets_dev, cached_max = ws.get_peer_shard_meta(shard_rows)
    out_rag_2d = o_rag.view(plan.local_total_q, D)
    s_padded = sum(shard_rows)

    if ce_error:
        compute_stream.wait_event(ce_state.ce_done_event)
    rem_start = 0 if ce_error else ce_prefix
    rem_tasks = plan.local_tasks[rem_start:]
    if rem_tasks:
        rem_meta_dev, max_rows = _get_cached_deleg_rem_meta(
            rem_tasks, eff_valid_seq=eff_valid_seq, device=q_rag.device
        )
        block_m = 16
        tail_pad = max(0, s_padded - eff_valid_seq)
        max_ov = min(cached_max, max_rows + tail_pad)
        if max_ov > 0:
            grid = (WORLD_SIZE, len(rem_tasks), (max_ov + block_m - 1) // block_m)
            _ulysses_p2p_out_deleg_slices_kernel[grid](
                out_rag_2d,
                peer_ptrs,
                peer_rows_dev,
                peer_offsets_dev,
                rem_meta_dev,
                ws.rank,
                s_padded,
                WORLD=WORLD_SIZE,
                H_FULL=NUM_HEADS,
                D=D,
                BLOCK_M=block_m,
                num_warps=4,
            )

    compute_stream.wait_event(ce_state.ce_done_event)
    if callable(on_before_barrier):
        on_before_barrier()
    _hot_timing_out_pre_barrier(q_rag.device)
    ws.handle.barrier(channel=2 + slot, timeout_ms=_DEFAULT_TIMEOUT_MS)
    _hot_timing_out_post_barrier(q_rag.device)
    n_elems = local_rows * NUM_HEADS * D
    return ws.local_bf16[elem_offset : elem_offset + n_elems].view(1, local_rows, NUM_HEADS, D)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_ulysses_qkv_dit_attn_out_p2p_u8",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def h3_ulysses_qkv_dit_attn_out_p2p(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    group_name: str,
    scale: float,
    row_offset: int = -1,
    s_total: int = -1,
    valid_seq_len: int = -1,
    shard_rows_spec: str = "",
    block_idx: int = -1,
) -> torch.Tensor:
    """Zero-recompile Ulysses-8 BF16 attention core (combine-v8b + Round-5 overlay_v9).

    Dispatches cleanly to:
      1. Round-5 Wave-Bounded Ragged Direct-MNNVL P2P Delegation (``H3_R5_RAGGED_P2P_DELEG=1``)
         and/or static head-to-rank permutation (``H3_R5_HEAD_PERM``): keeps fused QK-norm v2,
         direct-MNNVL P2P epilogue (zero local O buffer, zero extra barrier), Pass-2 certification,
         and clean stacking with ``H3_R5_TAIL_SPLIT``.
      2. Legacy Fix #3 delegated 2-CTA ragged attention (``H3_PR24441_DELEG_ENABLE=1``).
      3. Combine-v8b uniform 2-CTA attention with direct-MNNVL P2P epilogue + fused QK-norm v2 +
         optional ``H3_R5_TAIL_SPLIT=1`` symbolic split-KV P2P tail kernel (0 recompiles).
      4. Automatic fallback to stock FlashInfer / SDPA for short sequences or non-SM100/103.
    """
    global _deleg_2cta_failed
    local_rows = x.shape[0]
    shard_rows = _parse_shard_rows_spec(shard_rows_spec, local_rows, WORLD_SIZE, group_name)
    total_seq = s_total if s_total >= 0 else sum(shard_rows)
    if total_seq == 0:
        return x.new_empty((1, local_rows, NUM_HEADS, HEAD_DIM))

    eff_valid_seq = total_seq if valid_seq_len < 0 else min(valid_seq_len, total_seq)
    scale_ok = math.isclose(float(scale), SCALE, rel_tol=1e-5, abs_tol=1e-7)
    eff_block_idx = (
        int(block_idx)
        if int(block_idx) >= 0
        else _resolve_block_idx_from_weight(weight, eff_valid_seq)
    )
    r5_p2p_on = r5_ragged_p2p_deleg_enabled()
    is_pass2_active_block = (
        r5_p2p_on
        and eff_block_idx >= 0
        and eff_block_idx in get_warmup_pass2_active_blocks(group_name, WORLD_SIZE)
        and r5_bypass_pass2_blocks_enabled()
    )
    use_ragged_inline_exact = is_pass2_active_block and r5_ragged_inline_exact_enabled()
    bypass_deleg_for_pass2 = is_pass2_active_block and not use_ragged_inline_exact

    # --- Round-5 Ragged Direct-P2P Delegation / Head-Perm / Legacy Fix #3 Delegation ---
    deleg_plan = None if bypass_deleg_for_pass2 else get_active_fmha_delegation_plan(group_name)
    if (
        not bypass_deleg_for_pass2
        and (deleg_plan is None or deleg_plan.dit_2cta_table_all_dev is None)
        and not _deleg_2cta_failed
        and eff_valid_seq >= MIN_DISPATCH_SEQ_LEN
        and scale_ok
        and dit_attn_cute_available(x.device)
    ):
        group = _GROUPS.get(group_name)
        if group is not None:
            deleg_plan = resolve_dit_attn_2cta_delegation_plan(
                group,
                x.device,
                valid_seq_len=eff_valid_seq,
                num_heads=NUM_HEADS,
                head_dim=HEAD_DIM,
                group_name=group_name,
                ce_tail_heads=pr24441_ce_tail_heads(),
            )

    if (
        deleg_plan is not None
        and not _deleg_2cta_failed
        and deleg_plan.valid_seq_len == eff_valid_seq
        and deleg_plan.world_size == WORLD_SIZE
        and deleg_plan.q_pad_align >= PAIR_M
        and deleg_plan.dit_2cta_table_all_dev is not None
        and scale_ok
        and _QKV_CUTE_AVAILABLE
        and dit_attn_cute_available(x.device)
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight_q.dtype == torch.bfloat16
        and weight_k.dtype == torch.bfloat16
        and weight.device == x.device
        and weight_q.device == x.device
        and weight_k.device == x.device
        and cos.device == x.device
        and sin.device == x.device
        and weight_q.shape == (HEAD_DIM,)
        and weight_k.shape == (HEAD_DIM,)
        and cos.shape == (local_rows, ROT)
        and sin.shape == (local_rows, ROT)
    ):
        use_r5_p2p = (
            (r5_p2p_on or bool(deleg_plan.head_perm))
            and deleg_plan.dit_2cta_p2p_table_dev is not None
            and deleg_plan.dit_2cta_p2p_total_clusters > 0
        )
        use_r5_norm_v2 = use_r5_p2p and r4_fused_qk_norm_v2_enabled()
        max_peer_rows = max(shard_rows) if shard_rows else 0
        max_out_bytes = max_peer_rows * NUM_HEADS * HEAD_DIM * 2
        req_qkv_bytes = deleg_plan.max_slot_bytes + (NORM_TRAILER_BYTES if use_r5_norm_v2 else 0)
        ws = _get_workspace(
            group_name,
            x.device,
            req_qkv_bytes=req_qkv_bytes,
            req_out_bytes=max_out_bytes,
        )
        if (
            ws is not None
            and ws.world_size == WORLD_SIZE
            and deleg_plan.max_slot_bytes <= ws.qkv_slot_bytes
            and max_out_bytes <= ws.out_slot_bytes
        ):
            try:
                eff_row_offset = sum(shard_rows[: ws.rank]) if row_offset < 0 else row_offset
                exec_ctx = record_fmha_execution(
                    group_name=group_name,
                    world_size=WORLD_SIZE,
                    valid_seq_len=eff_valid_seq,
                    num_heads=NUM_HEADS,
                    num_sms=deleg_plan.num_sms,
                    plan=deleg_plan,
                    alloc_mode=deleg_plan.alloc_mode,
                    wave_beta=deleg_plan.wave_beta,
                )
                cache = get_default_dit_attn_cute_cache()
                if use_r5_p2p:
                    (q_rag, k_rag, v_rag), fused_partials, rank_m_tiles = (
                        launch_qkv_qk_rope_p2p_deleg_r5(
                            x,
                            weight,
                            weight_q,
                            weight_k,
                            cos,
                            sin,
                            ws,
                            deleg_plan,
                            eff_row_offset,
                            shard_rows,
                            emit_norm_v2=use_r5_norm_v2,
                        )
                    )
                    slot, out_peer_ptrs, elem_offset = ws.next_out_slot()
                    _, peer_offsets_dev, _ = ws.get_peer_shard_meta(shard_rows)
                    pad_end = sum(int(r) for r in shard_rows)
                    hot_fmha_record_start(x.device)
                    cache.forward_ragged_p2p(
                        q_rag,
                        k_rag,
                        v_rag,
                        plan=deleg_plan,
                        peer_ptrs=out_peer_ptrs,
                        peer_offsets=peer_offsets_dev,
                        pad_end=pad_end,
                        fused_norm_partials=fused_partials,
                        rank_m_tiles=rank_m_tiles,
                        block_idx=eff_block_idx,
                        inline_exact=use_ragged_inline_exact,
                    )
                    hot_fmha_record_end(x.device, exec_ctx)
                    _hot_timing_out_pre_barrier(x.device)
                    ws.handle.barrier(channel=2 + slot, timeout_ms=_DEFAULT_TIMEOUT_MS)
                    _hot_timing_out_post_barrier(x.device)
                    n_elems = local_rows * NUM_HEADS * D
                    return ws.local_bf16[elem_offset : elem_offset + n_elems].view(
                        1, local_rows, NUM_HEADS, D
                    )

                q_rag, k_rag, v_rag = launch_qkv_qk_rope_p2p_deleg(
                    x,
                    weight,
                    weight_q,
                    weight_k,
                    cos,
                    sin,
                    ws,
                    deleg_plan,
                    eff_row_offset,
                )
                fused_partials = None
                rank_m_tiles = None
                if dit_attn_2cta_deleg_ce_overlap_enabled():
                    hot_fmha_record_start(x.device)
                    rec_end = [False]

                    def _end_deleg_timer() -> None:
                        if not rec_end[0]:
                            rec_end[0] = True
                            hot_fmha_record_end(x.device, exec_ctx)

                    ce_deleg_out = _dit_attn_deleg_ce_scatter_forward(
                        q_rag,
                        k_rag,
                        v_rag,
                        ws=ws,
                        plan=deleg_plan,
                        shard_rows=shard_rows,
                        local_rows=local_rows,
                        fused_norm_partials=fused_partials,
                        rank_m_tiles=rank_m_tiles,
                        on_before_barrier=_end_deleg_timer,
                    )
                    if ce_deleg_out is not None:
                        _end_deleg_timer()
                        return ce_deleg_out

                hot_fmha_record_start(x.device)
                o_rag = cache.forward_ragged(
                    q_rag,
                    k_rag,
                    v_rag,
                    plan=deleg_plan,
                    fused_norm_partials=fused_partials,
                    rank_m_tiles=rank_m_tiles,
                    use_ce_split=False,
                )
                hot_fmha_record_end(x.device, exec_ctx)
                return h3_ulysses_p2p_out_deleg(o_rag, ws, deleg_plan, shard_rows, local_rows)
            except Exception as exc:  # noqa: BLE001
                _deleg_2cta_failed = True
                if ws.world_size > 1:
                    logger.error(
                        f"H3DitAttn2CTADelegation failed on rank {ws.rank}/{ws.world_size}; "
                        f"failing coherently instead of local fallback that changes collective order: {exc}"
                    )
                    raise RuntimeError(
                        f"H3DitAttn2CTADelegation failed on rank {ws.rank}/{ws.world_size}: {exc}"
                    ) from exc
                logger.warning(
                    f"H3DitAttn2CTADelegation failed; falling back to uniform 2-CTA path: {exc}"
                )

    # --- Uniform / Round-4 Contiguous Whole-Head + Feature 1/2/3 Path ---
    whole_head_plan = None
    if r4_head_balance_enabled() and eff_valid_seq >= MIN_DISPATCH_SEQ_LEN and scale_ok:
        group = _GROUPS.get(group_name)
        cal_times = (
            get_calibrated_fmha_times(group, group_name=group_name) if group is not None else None
        )
        whole_head_plan = resolve_active_whole_head_plan(
            group_name,
            seq_len=eff_valid_seq,
            calibrated_rank_times_ms=cal_times,
        )

    exec_ctx = record_fmha_execution(
        group_name=group_name,
        world_size=WORLD_SIZE,
        valid_seq_len=eff_valid_seq,
        num_heads=NUM_HEADS,
        plan=None,
    )
    use_fused_norm_v2 = r4_fused_qk_norm_v2_enabled()
    fused_partials = None
    rank_m_tiles = None
    global_head_offset: int | None = None
    r4_eligible = (whole_head_plan is not None or use_fused_norm_v2) and _QKV_CUTE_AVAILABLE
    hc_tuple = (
        whole_head_plan.head_counts
        if whole_head_plan is not None
        else (HEADS_PER_RANK,) * WORLD_SIZE
    )
    if r4_eligible:
        max_h_r4 = max(int(c) for c in hc_tuple)
        max_payload_r4 = 3 * 1 * max_h_r4 * total_seq * HEAD_DIM * 2
        req_qkv_r4 = max_payload_r4 + (NORM_TRAILER_BYTES if use_fused_norm_v2 else 0)
        ws_pre = _get_workspace(group_name, x.device, req_qkv_bytes=req_qkv_r4)
        local_ws_ok = (
            ws_pre is not None
            and ws_pre.world_size == WORLD_SIZE
            and req_qkv_r4 <= ws_pre.qkv_slot_bytes
        )
        pre_cache_key = (group_name, req_qkv_r4)
        cached_ws_ok = _R4_WS_PREFLIGHT_CACHE.get(pre_cache_key)
        if cached_ws_ok is not None:
            local_ws_ok = cached_ws_ok
        else:
            if (
                torch.distributed.is_available()
                and torch.distributed.is_initialized()
                and group_name in _GROUPS
            ):
                pg = _GROUPS[group_name]
                if pg is not None and torch.distributed.get_world_size(pg) > 1:
                    ok_flag = torch.tensor(
                        [1 if local_ws_ok else 0], dtype=torch.int32, device=x.device
                    )
                    torch.distributed.all_reduce(
                        ok_flag, op=torch.distributed.ReduceOp.MIN, group=pg
                    )
                    local_ws_ok = bool(int(ok_flag.item()) == 1)
            _R4_WS_PREFLIGHT_CACHE[pre_cache_key] = local_ws_ok
        if not local_ws_ok:
            r4_eligible = False
            whole_head_plan = None
            global_head_offset = None
            use_fused_norm_v2 = False
    if r4_eligible:
        try:
            qkv, fused_partials, rank_m_tiles = qkv_qk_rope_p2p_cute_r4(
                x,
                weight,
                weight_q,
                weight_k,
                cos,
                sin,
                group_name,
                head_counts=hc_tuple,
                emit_norm_v2=use_fused_norm_v2,
                row_offset=row_offset,
                s_total=total_seq,
                shard_rows_spec=shard_rows_spec,
            )
            if whole_head_plan is not None:
                ws_rank_chk = _get_workspace(group_name, x.device)
                if ws_rank_chk is not None:
                    global_head_offset = whole_head_plan.rank_offset(ws_rank_chk.rank)
        except R4P2PPreflightUnavailableError as exc:
            logger.warning(
                f"H3Round4 qkv_qk_rope_p2p_cute_r4 preflight unavailable before slot reservation ({exc}); "
                "falling back cleanly to stock QKV+collective."
            )
            whole_head_plan = None
            global_head_offset = None
            fused_partials = None
            rank_m_tiles = None
            qkv = qkv_qk_rope_p2p_cute(
                x,
                weight,
                weight_q,
                weight_k,
                cos,
                sin,
                group_name,
                False,
                row_offset,
                total_seq,
                shard_rows_spec,
            )
        except Exception as exc:  # noqa: BLE001
            if WORLD_SIZE > 1 and (whole_head_plan is not None or use_fused_norm_v2):
                logger.error(
                    f"H3Round4 qkv_qk_rope_p2p_cute_r4 failed ({exc}); "
                    "failing coherently instead of local fallback that changes collective layout."
                )
                raise RuntimeError(f"H3Round4 qkv_qk_rope_p2p_cute_r4 failed: {exc}") from exc
            logger.warning(
                f"H3Round4 qkv_qk_rope_p2p_cute_r4 failed ({exc}); falling back to stock uniform QKV+P2P."
            )
            whole_head_plan = None
            global_head_offset = None
            fused_partials = None
            rank_m_tiles = None
            qkv = qkv_qk_rope_p2p_cute(
                x,
                weight,
                weight_q,
                weight_k,
                cos,
                sin,
                group_name,
                False,
                row_offset,
                total_seq,
                shard_rows_spec,
            )
    else:
        qkv = qkv_qk_rope_p2p_cute(
            x,
            weight,
            weight_q,
            weight_k,
            cos,
            sin,
            group_name,
            False,  # heads_first=False -> contiguous NHD [1, S_total, 7, 128]
            row_offset,
            total_seq,
            shard_rows_spec,
        )

    qt = qkv[0][:, :eff_valid_seq, :, :]
    kt = qkv[1][:, :eff_valid_seq, :, :]
    vt = qkv[2][:, :eff_valid_seq, :, :]

    if can_dispatch(qt, kt, vt, scale=scale):
        if r4_attn_p2p_epilogue_enabled():
            hot_fmha_record_start(x.device)
            recorded_p2p_end = [False]

            def _end_p2p_timer() -> None:
                if not recorded_p2p_end[0]:
                    recorded_p2p_end[0] = True
                    hot_fmha_record_end(x.device, exec_ctx)

            record_pass2_warmup = (
                r5_ragged_p2p_deleg_enabled()
                and r5_bypass_pass2_blocks_enabled()
                and eff_block_idx >= 0
                and not is_warmup_pass2_locked(group_name, WORLD_SIZE)
                and is_warmup_fmha_step_recording(x.device)
            )
            p2p_out = dit_attn_p2p_epilogue_forward(
                qt,
                kt,
                vt,
                group_name=group_name,
                local_rows=local_rows,
                world_size=WORLD_SIZE,
                shard_rows=shard_rows,
                global_head_offset=global_head_offset,
                full_heads=NUM_HEADS,
                fused_norm_partials=fused_partials,
                rank_m_tiles=rank_m_tiles,
                on_before_barrier=_end_p2p_timer,
                block_idx=eff_block_idx,
                record_warmup_pass2=record_pass2_warmup,
            )
            if p2p_out is not None:
                _end_p2p_timer()
                return p2p_out

        if pr24441_ce_overlap_enabled():
            hot_fmha_record_start(x.device)
            recorded_end = [False]

            def _end_fmha_timer() -> None:
                if not recorded_end[0]:
                    recorded_end[0] = True
                    hot_fmha_record_end(x.device, exec_ctx)

            ce_out = dit_attn_ce_scatter_forward(
                qt,
                kt,
                vt,
                group_name=group_name,
                local_rows=local_rows,
                world_size=WORLD_SIZE,
                shard_rows=shard_rows,
                global_head_offset=global_head_offset,
                full_heads=NUM_HEADS,
                fused_norm_partials=fused_partials,
                rank_m_tiles=rank_m_tiles,
                on_before_barrier=_end_fmha_timer,
            )
            if ce_out is not None:
                _end_fmha_timer()
                return ce_out

        cache = get_default_dit_attn_cute_cache()
        hot_fmha_record_start(x.device)
        out = cache.forward(
            qt,
            kt,
            vt,
            fused_norm_partials=fused_partials,
            rank_m_tiles=rank_m_tiles,
        )
        hot_fmha_record_end(x.device, exec_ctx)
        if whole_head_plan is not None and global_head_offset is not None:
            max_peer_rows = max(shard_rows) if shard_rows else 0
            ws_out = _get_workspace(
                group_name, x.device, req_out_bytes=max_peer_rows * NUM_HEADS * HEAD_DIM * 2
            )
            if ws_out is not None:
                return h3_ulysses_p2p_out_var_heads(
                    out,
                    ws_out,
                    shard_rows,
                    local_rows,
                    global_head_offset=global_head_offset,
                    full_heads=NUM_HEADS,
                    heads_first=False,
                )
        return h3_ulysses_p2p_out(
            out,
            group_name,
            False,
            local_rows,
            WORLD_SIZE,
            shard_rows_spec,
        )

    # Short sequence or non-SM100/103 fallback: stock FlashInfer / SDPA path.
    from ..ops.sdpa import h3_flashinfer_cute_dsl_sdpa

    hot_fmha_record_start(x.device)
    if h3_flashinfer_cute_dsl_sdpa.can_use(qt, kt, vt):
        out = h3_flashinfer_cute_dsl_sdpa(qt, kt, vt, scale)
    else:
        out = (
            torch.nn.functional.scaled_dot_product_attention(
                qt.transpose(1, 2),
                kt.transpose(1, 2),
                vt.transpose(1, 2),
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
                scale=scale,
            )
            .transpose(1, 2)
            .contiguous()
        )
    hot_fmha_record_end(x.device, exec_ctx)
    if whole_head_plan is not None and global_head_offset is not None:
        max_peer_rows = max(shard_rows) if shard_rows else 0
        ws_out = _get_workspace(
            group_name, x.device, req_out_bytes=max_peer_rows * NUM_HEADS * HEAD_DIM * 2
        )
        if ws_out is not None:
            return h3_ulysses_p2p_out_var_heads(
                out,
                ws_out,
                shard_rows,
                local_rows,
                global_head_offset=global_head_offset,
                full_heads=NUM_HEADS,
                heads_first=False,
            )
    return h3_ulysses_p2p_out(
        out,
        group_name,
        False,
        local_rows,
        WORLD_SIZE,
        shard_rows_spec,
    )


@h3_ulysses_qkv_dit_attn_out_p2p.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    group_name: str,
    scale: float,
    row_offset: int = -1,
    s_total: int = -1,
    valid_seq_len: int = -1,
    shard_rows_spec: str = "",
    block_idx: int = -1,
) -> torch.Tensor:
    del weight, weight_q, weight_k, cos, sin, group_name, scale
    del row_offset, s_total, valid_seq_len, shard_rows_spec, block_idx
    return x.new_empty((1, x.shape[0], NUM_HEADS, HEAD_DIM))


def _ensure_non_aliasing_out(
    res: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    """Guard ``custom_op`` outputs against PyTorch's input-storage aliasing check.

    Zero-copy when ``res`` does not share ``untyped_storage()`` with ``q/k/v``; only clones if
    a caller passed ``ws.local_bf16``-backed views directly into ``h3_dit_attn_ce_out_p2p``.
    """
    res_storage = res.untyped_storage().data_ptr()
    if (
        res_storage == q.untyped_storage().data_ptr()
        or res_storage == k.untyped_storage().data_ptr()
        or res_storage == v.untyped_storage().data_ptr()
    ):
        return res.clone()
    return res


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_dit_attn_ce_out_p2p_u8",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def h3_dit_attn_ce_out_p2p(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    group_name: str,
    local_rows: int,
    world_size: int,
    scale: float,
    valid_seq_len: int = -1,
    shard_rows_spec: str = "",
) -> torch.Tensor:
    """TorchDynamo-opaque 2-CTA attention + CE overlap P2P out-scatter (with automatic fallback)."""
    shard_rows = _parse_shard_rows_spec(shard_rows_spec, local_rows, world_size, group_name)
    total_seq = int(q.shape[1])
    eff_valid = total_seq if valid_seq_len < 0 else min(int(valid_seq_len), total_seq)
    qt = q[:, :eff_valid, :, :]
    kt = k[:, :eff_valid, :, :]
    vt = v[:, :eff_valid, :, :]
    if can_dispatch(qt, kt, vt, scale=scale):
        if r4_attn_p2p_epilogue_enabled():
            p2p_out = dit_attn_p2p_epilogue_forward(
                qt,
                kt,
                vt,
                group_name=group_name,
                local_rows=local_rows,
                world_size=world_size,
                shard_rows=shard_rows,
            )
            if p2p_out is not None:
                return _ensure_non_aliasing_out(p2p_out, q, k, v)
        if pr24441_ce_overlap_enabled():
            ce_out = dit_attn_ce_scatter_forward(
                qt,
                kt,
                vt,
                group_name=group_name,
                local_rows=local_rows,
                world_size=world_size,
                shard_rows=shard_rows,
            )
            if ce_out is not None:
                return _ensure_non_aliasing_out(ce_out, q, k, v)
        out = get_default_dit_attn_cute_cache().forward(qt, kt, vt)
        return _ensure_non_aliasing_out(
            h3_ulysses_p2p_out(
                out,
                group_name,
                False,
                local_rows,
                world_size,
                shard_rows_spec,
            ),
            q,
            k,
            v,
        )
    from ..ops.sdpa import h3_flashinfer_cute_dsl_sdpa

    if h3_flashinfer_cute_dsl_sdpa.can_use(qt, kt, vt):
        out = h3_flashinfer_cute_dsl_sdpa(qt, kt, vt, scale)
    else:
        out = (
            torch.nn.functional.scaled_dot_product_attention(
                qt.transpose(1, 2),
                kt.transpose(1, 2),
                vt.transpose(1, 2),
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
                scale=scale,
            )
            .transpose(1, 2)
            .contiguous()
        )
    return _ensure_non_aliasing_out(
        h3_ulysses_p2p_out(
            out,
            group_name,
            False,
            local_rows,
            world_size,
            shard_rows_spec,
        ),
        q,
        k,
        v,
    )


@h3_dit_attn_ce_out_p2p.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    group_name: str,
    local_rows: int,
    world_size: int,
    scale: float,
    valid_seq_len: int = -1,
    shard_rows_spec: str = "",
) -> torch.Tensor:
    del k, v, group_name, scale, valid_seq_len, shard_rows_spec
    return q.new_empty((q.shape[0], local_rows, q.shape[2] * world_size, q.shape[3]))


__all__ = [
    "PeerRowSlicePlan",
    "cleanup_ce_scatter_states",
    "dit_attn_ce_scatter_forward",
    "dit_attn_2cta_deleg_ce_overlap_enabled",
    "h3_dit_attn_ce_out_p2p",
    "h3_ulysses_qkv_dit_attn_out_p2p",
    "plan_peer_row_slices",
    "ring_peer_order",
]

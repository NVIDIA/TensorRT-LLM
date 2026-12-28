# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Target-local kernel: specialized for 4-GPU (Ulysses=4) SM100 BF16 hetero-FMHA / P2P-overlap path.

"""Direct symmetric-memory P2P scatter kernels for MiniMax-H3 Ulysses attention.

Replaces Ulysses QKV pack + NCCL all-to-all + post-unscatter with a single
rank-swizzled, 128-bit coalesced Triton peer-scatter directly into each peer's
receive layout ([3, B, H_loc, S, D] for heads_first=True or [3, B, S, H_loc, D]
for heads_first=False), followed by one ~6 us symmetric-memory device barrier.

Replaces output F.pad + transpose/pack + NCCL all-to-all + unpack with a single
peer-first SM100 CuTe-DSL 256-bit peer-scatter supporting Ulysses-4 (``H_loc=14``) and
Ulysses-8 (``H_loc=7``): zero-SMEM direct NHD (``_UlyssesP2POutNhdCute``) when input is
contiguous NHD and 0-bank-conflict SMEM-transpose HND (``_UlyssesP2POutCute``) otherwise,
with peer-first Triton fallback for non-Ulysses-4/8 or non-SM100 shapes.
"""

import statistics
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import torch
import torch.distributed as dist
import torch.nn.functional as F

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - CPU/login environments without Triton
    triton = None
    tl = None
    _TRITON_AVAILABLE = False

_CUTE_DSL_AVAILABLE = False
cute = None
dsl_user_op = None
if IS_CUTLASS_DSL_AVAILABLE:
    try:
        import cuda.bindings.driver as cuda
        import cutlass
        import cutlass.cute as cute
        import cutlass.utils as cute_utils
        import tvm_ffi  # noqa: F401
        from cutlass import Int32, Int64, Uint32
        from cutlass._mlir.dialects import llvm
        from cutlass.cute.runtime import (
            make_fake_compact_tensor,
            make_fake_stream,
            make_fake_tensor,
        )
        from cutlass.cutlass_dsl import T, dsl_user_op

        _CUTE_DSL_AVAILABLE = True
    except ImportError:  # pragma: no cover - CPU/login environments without CuTe-DSL
        _CUTE_DSL_AVAILABLE = False

ULYSSES_P2P_HEAD_DIM = 128

_ALIGN_BYTES = 256
PRODUCER_NORM_TAIL_BYTES = (
    131072  # 128 KB 256B-aligned tail per qkv_slot (>= 20 * 2 * 4 * 128 * 4 = 80 KB)
)
PRODUCER_NORM_MAX_HEADS = 20
PRODUCER_NORM_MAX_M_TILES = 128
_DEFAULT_QKV_SLOT_BYTES = (
    608 * 1024 * 1024
)  # 608 MiB/slot (covers W=4 frac-Q h_shared<=6 up to S<=42,000)
_DEFAULT_OUT_SLOT_BYTES = 192 * 1024 * 1024  # 192 MiB/slot (covers M_max <= 14,043 at H=56, D=128)
_DEFAULT_TIMEOUT_MS = 600_000  # 10 min hang detector (tolerates cross-rank torch.compile skew)
_REQUIRED_CHANNELS = 4  # channels 0,1 for QKV double-buffer; channels 2,3 for O double-buffer
_MARKER_BYTES = 8

_CUTE_OUT_SUPPORTED_WORLDS = (4, 8)
_CUTE_OUT_WORLD = 8
_CUTE_OUT_H_LOC = 7
_CUTE_OUT_H_FULL = _CUTE_OUT_WORLD * _CUTE_OUT_H_LOC  # 56
_CUTE_OUT_HEAD_DIM = 128
_CUTE_OUT_BLOCK_M = 4  # SMEM transpose tile rows (7 KB for W=8/H_loc=7; 14 KB for W=4/H_loc=14)
_CUTE_OUT_ROW_HEADS_BYTES = _CUTE_OUT_H_LOC * _CUTE_OUT_HEAD_DIM * 2  # 1,792 B (W=8 default)
_CUTE_OUT_DST_ROW_BYTES = _CUTE_OUT_H_FULL * _CUTE_OUT_HEAD_DIM * 2  # 14,336 B (112 x 128 B lines)
_CUTE_OUT_THREADS = 224  # 7 warps (W=8 HND default; NHD direct uses 224 for both W=4 and W=8)
_CUTE_OUT_SMEM_U32S = _CUTE_OUT_BLOCK_M * _CUTE_OUT_ROW_HEADS_BYTES // 4  # 1,792 uint32 = 7,168 B

_UNAVAILABLE = object()
_GROUPS: dict[str, dist.ProcessGroup] = {}
_WORKSPACES: dict[str, object] = {}
_OUT_CUTE_CACHE: dict[tuple[int, int, int, bool, bool], object] = {}
# Opaque per-group runtime request context read EXCLUSIVELY inside @torch.library.custom_op
# implementations (never during Dynamo tracing) so unseen (S_valid, S_padded, rank_rows,
# row_offsets) never invalidate compiled transformer block guards.
_RUNTIME_TOKEN_SHARDS: dict[str, Any] = {}
_RUNTIME_VALID_SEQ_LEN: dict[str, int] = {}
_PENDING_SPLIT_QKV_SLOTS: dict[str, tuple[Any, ...]] = {}


@dataclass(frozen=True)
class H3RuntimeLayerFmhaPlan:
    """Opaque per-layer Ulysses-4 FMHA head/Q-slice plan read strictly inside custom ops.

    Supports both pure-integer Ulysses heads (``h_shared == 0``, ``o4 == 56``) and
    hybrid fractional-Q shared-head splitting (``h_shared in {2, 4, 6}``, ``o4 == 56 - h_shared``)
    with either Option A (``q_mode == "option_a"``, Q slices follow Phase-A ``rank_offsets``)
    or Option B (``q_mode == "option_b"``, Q slices follow independent continuous ``q_fracs``
    aligned to ``q_align`` tokens). Swapping plans updates runtime behavior with 0 Dynamo
    guards and 0 recompiles.
    """

    o1: int
    o2: int
    o3: int
    o4: int
    h_shared: int
    h_int_per_rank: tuple[int, int, int, int]
    local_h_int: int
    local_head_offset: int
    h_int_max: int
    tail_heads: int
    q_mode: str = "option_b"
    q_fracs: tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25)
    q_align: int = 128
    explicit_q_offsets: Optional[tuple[int, int, int, int, int]] = None

    def resolve_q_offsets(
        self,
        s_valid: int,
        rank_offsets: Optional[Sequence[int]] = None,
    ) -> tuple[int, int, int, int, int]:
        """Resolve exact monotone Q-slice boundaries ``(0, q1, q2, q3, s_valid)``."""
        sv = int(s_valid)
        if sv <= 0:
            return (0, 0, 0, 0, 0)
        if (
            self.explicit_q_offsets is not None
            and len(self.explicit_q_offsets) == 5
            and int(self.explicit_q_offsets[4]) == sv
        ):
            return self.explicit_q_offsets

        ro_key = tuple(int(x) for x in rank_offsets) if rank_offsets is not None else None
        cache_key = (id(self), sv, ro_key)
        cached = _Q_OFFSETS_CACHE.get(cache_key)
        if cached is not None:
            return cached

        if self.q_mode == "option_a" and ro_key is not None and len(ro_key) == 5:
            q1 = max(1, min(ro_key[1], sv - 3))
            q2 = max(q1 + 1, min(ro_key[2], sv - 2))
            q3 = max(q2 + 1, min(ro_key[3], sv - 1))
            out = (0, q1, q2, q3, sv)
        else:
            align = max(1, int(self.q_align))
            fracs = self.q_fracs
            f_sum = sum(fracs)
            if f_sum <= 0.0:
                norm_fracs = (0.25, 0.25, 0.25, 0.25)
            else:
                norm_fracs = tuple(max(0.0, float(f) / f_sum) for f in fracs)
            # Keep every rank >= min_q tokens so FlashInfer CuTe-DSL (min 64) always engages.
            min_q = min(max(64, align), max(1, sv // 4))
            cum = 0.0
            cuts: list[int] = [0]
            for r in range(3):
                cum += norm_fracs[r]
                raw = int(round((cum * sv) / align)) * align
                lo = cuts[-1] + min_q
                hi = sv - (3 - r) * min_q
                if lo > hi:
                    raw = min(sv, cuts[-1] + max(1, (sv - cuts[-1]) // (4 - r)))
                else:
                    raw = max(lo, min(hi, raw))
                cuts.append(raw)
            cuts.append(sv)
            out = (cuts[0], cuts[1], cuts[2], cuts[3], cuts[4])

        if len(_Q_OFFSETS_CACHE) > 2048:
            _Q_OFFSETS_CACHE.clear()
        _Q_OFFSETS_CACHE[cache_key] = out
        return out


_RUNTIME_FMHA_PLANS: dict[str, tuple[H3RuntimeLayerFmhaPlan, ...]] = {}
_Q_OFFSETS_CACHE: dict[
    tuple[int, int, Optional[tuple[int, ...]]], tuple[int, int, int, int, int]
] = {}


def set_runtime_fmha_plans(
    group_name: str,
    plans: Sequence[H3RuntimeLayerFmhaPlan],
) -> None:
    """Install opaque per-layer runtime FMHA plans for ``group_name`` (0 Dynamo recompiles)."""
    if group_name:
        _RUNTIME_FMHA_PLANS[group_name] = tuple(plans)
        _Q_OFFSETS_CACHE.clear()


def get_runtime_fmha_plan(
    group_name: str | None,
    layer_idx: int,
) -> Optional[H3RuntimeLayerFmhaPlan]:
    """Return active opaque FMHA plan for ``(group_name, layer_idx)`` inside custom ops."""
    if not group_name or layer_idx < 0:
        return None
    plans = _RUNTIME_FMHA_PLANS.get(group_name)
    if plans is None or layer_idx >= len(plans):
        return None
    return plans[layer_idx]


def clear_runtime_fmha_plans(group_name: str | None = None) -> None:
    """Clear opaque runtime FMHA plans (all groups when ``group_name`` is None)."""
    if group_name is None:
        _RUNTIME_FMHA_PLANS.clear()
    else:
        _RUNTIME_FMHA_PLANS.pop(group_name, None)
    _Q_OFFSETS_CACHE.clear()


def frac_qkv_slot_layout(
    *,
    s_total: int,
    h_int_local: int,
    h_int_max: int,
    h_shared: int,
    q_len_local: int,
    q_max: int,
    head_dim: int = ULYSSES_P2P_HEAD_DIM,
) -> tuple[int, int, int, int, int, int]:
    """Compute 256B-aligned element offsets & required slot bytes for fractional-Q QKV symm_mem.

    Slot layout on peer ``p`` (all sections exact multiples of ``head_dim * 2 = 256 B``):
      - ``[0, main_elems)``: ``qkv_main`` ``[3, 1, s_total, h_int_local, head_dim]``
      - ``[sh_base, sh_base + kv_sh_elems)``: ``k_sh`` ``[1, s_total, h_shared, head_dim]``
      - ``[sh_base + kv_sh_elems, sh_base + 2*kv_sh_elems)``: ``v_sh`` ``[1, s_total, h_shared, head_dim]``
      - ``[sh_base + 2*kv_sh_elems, sh_base + 2*kv_sh_elems + q_sh_elems)``:
        ``q_sh`` ``[1, q_len_local, h_shared, head_dim]``

    ``sh_base = 3 * s_total * h_int_max * head_dim`` is identical across all 4 peers so the
    QKV+P2P epilogue writes shared K/V/Q with a single uniform peer offset.

    Returns ``(main_elems, sh_base_elems, kv_sh_elems, q_sh_elems, total_local_elems, req_qkv_bytes)``.
    """
    main_elems = 3 * int(s_total) * int(h_int_local) * int(head_dim)
    sh_base_elems = 3 * int(s_total) * int(h_int_max) * int(head_dim)
    kv_sh_elems = int(s_total) * int(h_shared) * int(head_dim)
    q_sh_elems = int(q_len_local) * int(h_shared) * int(head_dim)
    q_max_elems = int(q_max) * int(h_shared) * int(head_dim)
    total_local_elems = sh_base_elems + 2 * kv_sh_elems + q_sh_elems
    req_qkv_bytes = (sh_base_elems + 2 * kv_sh_elems + q_max_elems) * 2
    return (
        main_elems,
        sh_base_elems,
        kv_sh_elems,
        q_sh_elems,
        total_local_elems,
        req_qkv_bytes,
    )


def unpack_frac_qkv_slot(
    buf_1d: torch.Tensor,
    *,
    s_total: int,
    h_int_local: int,
    h_int_max: int,
    h_shared: int,
    q_len_local: int,
    head_dim: int = ULYSSES_P2P_HEAD_DIM,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-copy unpack of fractional-Q symm_mem QKV slot into ``(qkv_main, q_sh, k_sh, v_sh)``."""
    main_elems, sh_base, kv_sh_elems, q_sh_elems, _, _ = frac_qkv_slot_layout(
        s_total=s_total,
        h_int_local=h_int_local,
        h_int_max=h_int_max,
        h_shared=h_shared,
        q_len_local=q_len_local,
        q_max=q_len_local,
        head_dim=head_dim,
    )
    qkv_main = buf_1d[:main_elems].view(3, 1, s_total, h_int_local, head_dim)
    k_sh = buf_1d[sh_base : sh_base + kv_sh_elems].view(1, s_total, h_shared, head_dim)
    v_start = sh_base + kv_sh_elems
    v_sh = buf_1d[v_start : v_start + kv_sh_elems].view(1, s_total, h_shared, head_dim)
    q_start = v_start + kv_sh_elems
    q_sh = buf_1d[q_start : q_start + q_sh_elems].view(1, q_len_local, h_shared, head_dim)
    return qkv_main, q_sh, k_sh, v_sh


# Lightweight 4-event closed-loop step timing hooks (gated by one bool; <50 ns when inactive).
_TIMING_ACTIVE: bool = False
_TIMING_RECORDERS: dict[str, "_H3StepTimingRecorder"] = {}
_WINDOW_TIMING_RECORDERS: dict[str, "_H3WindowTimingRecorder"] = {}


class _H3StepTimingRecorder:
    """Pre-allocated per-layer CUDA event recorder for closed-loop steady-state calibration."""

    def __init__(self, num_layers: int, device: torch.device) -> None:
        self.num_layers = int(num_layers)
        self.device = device
        with torch.cuda.device(device):
            self.a_end = [torch.cuda.Event(enable_timing=True) for _ in range(self.num_layers)]
            self.b_start = [torch.cuda.Event(enable_timing=True) for _ in range(self.num_layers)]
            self.b_end = [torch.cuda.Event(enable_timing=True) for _ in range(self.num_layers)]
            self.a_start = [torch.cuda.Event(enable_timing=True) for _ in range(self.num_layers)]
        self.reset()

    def reset(self) -> None:
        n = self.num_layers
        self.a_end_seen = [False] * n
        self.b_start_seen = [False] * n
        self.b_end_seen = [False] * n
        self.a_start_seen = [False] * n

    def last_recorded_event(self) -> Optional[torch.cuda.Event]:
        for idx in range(self.num_layers - 1, -1, -1):
            if self.a_start_seen[idx]:
                return self.a_start[idx]
            if self.b_end_seen[idx]:
                return self.b_end[idx]
            if self.b_start_seen[idx]:
                return self.b_start[idx]
            if self.a_end_seen[idx]:
                return self.a_end[idx]
        return None

    def summarize(self, *, sync: bool = True) -> Optional[dict[str, float]]:
        if sync:
            torch.cuda.current_stream(self.device).synchronize()
        phase_a: list[float] = []
        phase_b: list[float] = []
        bar1: list[float] = []
        bar2: list[float] = []
        for idx in range(self.num_layers):
            if idx > 0 and self.a_start_seen[idx - 1] and self.a_end_seen[idx]:
                dt = float(self.a_start[idx - 1].elapsed_time(self.a_end[idx]))
                if dt > 0.0:
                    phase_a.append(dt)
            if self.b_start_seen[idx] and self.b_end_seen[idx]:
                dt = float(self.b_start[idx].elapsed_time(self.b_end[idx]))
                if dt > 0.0:
                    phase_b.append(dt)
            if idx > 0 and self.a_end_seen[idx] and self.b_start_seen[idx]:
                dt = float(self.a_end[idx].elapsed_time(self.b_start[idx]))
                if dt >= 0.0:
                    bar1.append(dt)
            if self.b_end_seen[idx] and self.a_start_seen[idx]:
                dt = float(self.b_end[idx].elapsed_time(self.a_start[idx]))
                if dt >= 0.0:
                    bar2.append(dt)
        if not phase_b and not phase_a:
            return None

        def _trimmed_mean(vals: list[float], trim_frac: float = 0.10) -> float:
            if not vals:
                return 0.0
            if len(vals) < 10:
                return float(statistics.fmean(vals))
            s_vals = sorted(vals)
            k = max(1, int(len(s_vals) * trim_frac))
            if 2 * k >= len(s_vals):
                return float(statistics.fmean(s_vals))
            return float(statistics.fmean(s_vals[k:-k]))

        phase_b_sum = float(sum(phase_b))
        layers_b = len(phase_b)
        phase_a_sum = float(sum(phase_a))
        layers_a = len(phase_a)
        return {
            # Exact full-step Phase-A mean (phase_a_sum / layers_a) preserves total 49-layer
            # wall-clock contribution; 10%-trimmed per-layer mean is also retained for diagnostics.
            "phase_a_ms": (phase_a_sum / float(layers_a)) if layers_a > 0 else 0.0,
            "phase_a_layer_trimmed_ms": _trimmed_mean(phase_a, 0.10),
            # Phase B is bimodal under mixed 50-layer integer schedules (e.g. 26x15h + 24x14h);
            # exact arithmetic mean (phase_b_sum / layers_b) matches h_eff = sum(h_int) / L with zero bias!
            "phase_b_ms": (phase_b_sum / float(layers_b)) if layers_b > 0 else 0.0,
            "bar1_ms": float(statistics.fmean(bar1)) if bar1 else 0.0,
            "bar2_ms": float(statistics.fmean(bar2)) if bar2 else 0.0,
            "phase_a_sum_ms": phase_a_sum,
            "phase_b_sum_ms": phase_b_sum,
            "bar1_sum_ms": float(sum(bar1)),
            "bar2_sum_ms": float(sum(bar2)),
            "layers_a": float(layers_a),
            "layers_b": float(layers_b),
        }


class _H3WindowTimingRecorder:
    """Multi-step deferred CUDA event ring for zero-mid-step-sync steady-window probing.

    Records up to ``num_slots`` consecutive or strided denoising steps (e.g. 16 steps ``31..46``)
    without ANY host synchronization between steps, performing ONE single ``stream.synchronize()``
    at the end of the final window step (< 0.2 ms total overhead on warmup request 0).
    """

    def __init__(self, num_layers: int, device: torch.device, num_slots: int) -> None:
        self.num_layers = int(num_layers)
        self.device = device
        self.num_slots = max(1, int(num_slots))
        self.slots = [_H3StepTimingRecorder(self.num_layers, device) for _ in range(self.num_slots)]
        self.recorded_slots: list[int] = []

    def reset_window(self) -> None:
        self.recorded_slots.clear()

    def arm_slot(self, slot_idx: int) -> _H3StepTimingRecorder:
        idx = int(slot_idx)
        if idx < 0:
            raise ValueError(f"slot_idx must be non-negative, got {slot_idx}.")
        while idx >= len(self.slots):
            self.slots.append(_H3StepTimingRecorder(self.num_layers, self.device))
            self.num_slots = len(self.slots)
        rec = self.slots[idx]
        rec.reset()
        if idx not in self.recorded_slots:
            self.recorded_slots.append(idx)
        return rec

    def flush(self) -> list[dict[str, float]]:
        if not self.recorded_slots:
            return []
        last_ev = None
        for idx in reversed(self.recorded_slots):
            last_ev = self.slots[idx].last_recorded_event()
            if last_ev is not None:
                break
        if last_ev is not None:
            last_ev.synchronize()
        else:
            torch.cuda.current_stream(self.device).synchronize()
        out: list[dict[str, float]] = []
        for idx in self.recorded_slots:
            stats = self.slots[idx].summarize(sync=False)
            if stats is not None:
                stats["slot_idx"] = float(idx)
                out.append(stats)
        self.recorded_slots.clear()
        return out


def start_closed_loop_window_step(
    group_name: str,
    num_layers: int,
    device: torch.device,
    *,
    slot_idx: int,
    total_slots: int = 16,
) -> None:
    """Arm one slot of the deferred multi-step steady-window recorder (ZERO host sync)."""
    global _TIMING_ACTIVE
    if not group_name or num_layers <= 0:
        return
    win = _WINDOW_TIMING_RECORDERS.get(group_name)
    if win is None or win.num_layers != int(num_layers) or win.device != device:
        win = _H3WindowTimingRecorder(num_layers, device, max(int(total_slots), int(slot_idx) + 1))
        _WINDOW_TIMING_RECORDERS[group_name] = win
    elif int(slot_idx) == 0:
        win.reset_window()
    rec = win.arm_slot(int(slot_idx))
    _TIMING_RECORDERS[group_name] = rec
    _TIMING_ACTIVE = True


def end_closed_loop_window_step(group_name: str) -> None:
    """Disarm per-layer CUDA event recording after a non-final window step (ZERO host sync)."""
    global _TIMING_ACTIVE
    del group_name
    _TIMING_ACTIVE = False


def flush_closed_loop_window_timing(group_name: str) -> list[dict[str, float]]:
    """Disarm timing, perform ONE single stream sync, and return all window step summaries."""
    global _TIMING_ACTIVE
    _TIMING_ACTIVE = False
    win = _WINDOW_TIMING_RECORDERS.get(group_name)
    if win is None:
        return []
    return win.flush()


def start_closed_loop_step_timing(
    group_name: str,
    num_layers: int,
    device: torch.device,
) -> None:
    """Arm per-layer CUDA event recording for one denoising step (zero-overhead when disarmed)."""
    global _TIMING_ACTIVE
    if not group_name or num_layers <= 0:
        return
    rec = _TIMING_RECORDERS.get(group_name)
    if rec is None or rec.num_layers != int(num_layers) or rec.device != device:
        rec = _H3StepTimingRecorder(num_layers, device)
        _TIMING_RECORDERS[group_name] = rec
    else:
        rec.reset()
    _TIMING_ACTIVE = True


def stop_closed_loop_step_timing(group_name: str) -> Optional[dict[str, float]]:
    """Disarm timing and return per-layer active Phase-A/B & Barrier-1/2 durations (ms)."""
    global _TIMING_ACTIVE
    _TIMING_ACTIVE = False
    rec = _TIMING_RECORDERS.get(group_name)
    if rec is None:
        return None
    return rec.summarize(sync=True)


def record_phase_a_end(group_name: str, layer_idx: int) -> None:
    """Record CUDA event immediately before Barrier 1 (end of Phase A for ``layer_idx``)."""
    if not _TIMING_ACTIVE or layer_idx < 0:
        return
    rec = _TIMING_RECORDERS.get(group_name)
    if rec is not None and layer_idx < rec.num_layers:
        rec.a_end[layer_idx].record(torch.cuda.current_stream(rec.device))
        rec.a_end_seen[layer_idx] = True


def record_phase_b_start(group_name: str, layer_idx: int) -> None:
    """Record CUDA event immediately after Barrier 1 (start of Phase B for ``layer_idx``)."""
    if not _TIMING_ACTIVE or layer_idx < 0:
        return
    rec = _TIMING_RECORDERS.get(group_name)
    if rec is not None and layer_idx < rec.num_layers:
        rec.b_start[layer_idx].record(torch.cuda.current_stream(rec.device))
        rec.b_start_seen[layer_idx] = True


def record_phase_b_end(group_name: str, layer_idx: int) -> None:
    """Record CUDA event immediately before Barrier 2 (end of Phase B for ``layer_idx``)."""
    if not _TIMING_ACTIVE or layer_idx < 0:
        return
    rec = _TIMING_RECORDERS.get(group_name)
    if rec is not None and layer_idx < rec.num_layers:
        rec.b_end[layer_idx].record(torch.cuda.current_stream(rec.device))
        rec.b_end_seen[layer_idx] = True


def record_phase_a_start(group_name: str, layer_idx: int) -> None:
    """Record CUDA event immediately after Barrier 2 (start of next Phase A)."""
    if not _TIMING_ACTIVE or layer_idx < 0:
        return
    rec = _TIMING_RECORDERS.get(group_name)
    if rec is not None and layer_idx < rec.num_layers:
        rec.a_start[layer_idx].record(torch.cuda.current_stream(rec.device))
        rec.a_start_seen[layer_idx] = True


def set_runtime_token_shard(group_name: str, spec: Any) -> None:
    """Install opaque per-group token-shard spec for custom-op runtime lookup."""
    if group_name:
        _RUNTIME_TOKEN_SHARDS[group_name] = spec


def clear_runtime_token_shard(group_name: str | None = None) -> None:
    """Clear opaque per-group token-shard spec (all groups when ``group_name`` is None)."""
    if group_name is None:
        _RUNTIME_TOKEN_SHARDS.clear()
    else:
        _RUNTIME_TOKEN_SHARDS.pop(group_name, None)


def get_runtime_token_shard(
    group_name: str | None,
    *,
    local_rows: int,
    batch: int,
    world_size: int,
) -> Any:
    """Return active uneven token-shard spec inside custom ops (never call during Dynamo trace)."""
    if not group_name or batch != 1 or world_size <= 1:
        return None
    spec = _RUNTIME_TOKEN_SHARDS.get(group_name)
    if (
        spec is None
        or not spec.is_uneven
        or spec.world_size != world_size
        or spec.local_rows != local_rows
    ):
        return None
    return spec


def set_runtime_valid_seq_len(group_name: str | None, valid_seq_len: int | None) -> None:
    """Record request-active valid_seq_len for opaque custom-op lookup (-1 = unpadded/full)."""
    if not group_name:
        return
    _RUNTIME_VALID_SEQ_LEN[group_name] = -1 if valid_seq_len is None else int(valid_seq_len)


def clear_runtime_valid_seq_len(group_name: str | None = None) -> None:
    """Clear request-active valid_seq_len (all groups when ``group_name`` is None)."""
    if group_name is None:
        _RUNTIME_VALID_SEQ_LEN.clear()
    else:
        _RUNTIME_VALID_SEQ_LEN.pop(group_name, None)


def get_runtime_valid_seq_len(group_name: str | None) -> int:
    """Return active valid_seq_len (>= 0) or -1 if unpadded/unset (call inside custom ops)."""
    if not group_name:
        return -1
    return int(_RUNTIME_VALID_SEQ_LEN.get(group_name, -1))


def set_pending_split_qkv_slot(
    group_name: str,
    entry: tuple[Any, ...],
) -> None:
    """Record pending split- or frac-QKV P2P slot metadata for immediate overlap FMHA consumption."""
    _PENDING_SPLIT_QKV_SLOTS[group_name] = entry


def pop_pending_split_qkv_slot(
    group_name: str,
) -> Optional[tuple[Any, ...]]:
    """Pop pending split- or frac-QKV P2P slot metadata produced by the preceding QKV+P2P op."""
    return _PENDING_SPLIT_QKV_SLOTS.pop(group_name, None)


def ulysses_p2p_out_cute_available() -> bool:
    """Return True when the SM100+ CuTe-DSL 256-bit v8 P2P out-scatter kernels can run."""
    return _CUTE_DSL_AVAILABLE and torch.cuda.is_available() and get_sm_version() >= 100


def _align_up(n: int, align: int = _ALIGN_BYTES) -> int:
    return ((n + align - 1) // align) * align


def register_ulysses_group(group_name: str, group: dist.ProcessGroup) -> None:
    """Register a Ulysses ProcessGroup by name (pure host dict; MetaInitMode-safe)."""
    _GROUPS[group_name] = group


def _resolve_process_group(group_name: str) -> dist.ProcessGroup:
    """Resolve a registered Ulysses ProcessGroup by name."""
    pg = _GROUPS.get(group_name)
    if pg is not None:
        return pg
    if hasattr(dist, "distributed_c10d") and hasattr(
        dist.distributed_c10d, "_resolve_process_group"
    ):
        return dist.distributed_c10d._resolve_process_group(group_name)
    raise KeyError(f"Unregistered Ulysses ProcessGroup {group_name!r}.")


def get_registered_group(group_name: str) -> dist.ProcessGroup | None:
    """Return the registered Ulysses ProcessGroup for ``group_name``, or ``None`` if absent."""
    pg = _GROUPS.get(group_name)
    if pg is not None:
        return pg
    if hasattr(dist, "distributed_c10d") and hasattr(
        dist.distributed_c10d, "_resolve_process_group"
    ):
        try:
            return dist.distributed_c10d._resolve_process_group(group_name)
        except Exception:  # noqa: BLE001
            return None
    return None


def cleanup_ulysses_workspaces(group_name: str | None = None) -> None:
    """Release cached symmetric-memory P2P workspaces and group registrations.

    When ``group_name`` is ``None``, releases every cached workspace; otherwise
    releases only the workspace registered for ``group_name``.
    """
    names = list(_WORKSPACES.keys()) if group_name is None else [group_name]
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        synced_devices: set[torch.device] = set()
        for name in names:
            ws = _WORKSPACES.get(name)
            if isinstance(ws, _UlyssesP2PWorkspace) and ws.device not in synced_devices:
                torch.cuda.current_stream(ws.device).synchronize()
                synced_devices.add(ws.device)
    if group_name is None:
        global _TIMING_ACTIVE
        _TIMING_ACTIVE = False
        _WORKSPACES.clear()
        _GROUPS.clear()
        _RUNTIME_TOKEN_SHARDS.clear()
        _RUNTIME_VALID_SEQ_LEN.clear()
        _PENDING_SPLIT_QKV_SLOTS.clear()
        _RUNTIME_FMHA_PLANS.clear()
        _Q_OFFSETS_CACHE.clear()
        _TIMING_RECORDERS.clear()
        try:
            from .ulysses_p2p_out_overlap import cleanup_ulysses_out_overlap_caches

            cleanup_ulysses_out_overlap_caches()
        except Exception:  # noqa: BLE001
            pass
        try:
            from .qkv_qk_rope_p2p_cute import reset_qkv_p2p_compile_state

            reset_qkv_p2p_compile_state()
        except Exception:  # noqa: BLE001
            pass
    else:
        _WORKSPACES.pop(group_name, None)
        _GROUPS.pop(group_name, None)
        _RUNTIME_TOKEN_SHARDS.pop(group_name, None)
        _RUNTIME_VALID_SEQ_LEN.pop(group_name, None)
        _PENDING_SPLIT_QKV_SLOTS.pop(group_name, None)
        _RUNTIME_FMHA_PLANS.pop(group_name, None)
        _Q_OFFSETS_CACHE.clear()
        _TIMING_RECORDERS.pop(group_name, None)
        try:
            from .qkv_qk_rope_p2p_cute import reset_qkv_p2p_compile_state

            reset_qkv_p2p_compile_state(group_name)
        except Exception:  # noqa: BLE001
            pass


def cleanup_ulysses_p2p_caches(group_name: str | None = None) -> None:
    """Release cached Ulysses P2P workspaces, overlap caches, and QKV compile verification state."""
    cleanup_ulysses_workspaces(group_name)


def _agree_group(
    group: dist.ProcessGroup, ok: bool, reason: str, extra: object = None
) -> tuple[bool, str, list[object]]:
    world_size = dist.get_world_size(group)
    gathered: list[tuple[bool, str, object]] = [None] * world_size  # type: ignore[list-item]
    dist.all_gather_object(gathered, (bool(ok), str(reason), extra), group=group)
    failures = [f"rank {r}: {why}" for r, (good, why, _) in enumerate(gathered) if not good]
    extras = [item for _, _, item in gathered]
    return (not failures), "; ".join(failures), extras


class _UlyssesP2PWorkspace:
    """Persistent double-buffered symmetric-memory receive workspace for one Ulysses group.

    Uses two disjoint ``symm_mem`` allocations (``local_buf`` for QKV receive slots and
    ``out_local_buf`` for attention-output receive slots) so custom ops that consume a
    QKV slot view and return an output slot view never alias the same underlying PyTorch
    storage under ``torch._library.utils._c_check_aliasing_constraint``.
    """

    def __init__(
        self,
        *,
        group_name: str,
        rank: int,
        world_size: int,
        device: torch.device,
        qkv_slot_bytes: int,
        out_slot_bytes: int,
        local_buf: torch.Tensor,
        handle: object,
        peer_bufs: list[torch.Tensor],
        out_local_buf: torch.Tensor,
        out_handle: object,
        out_peer_bufs: list[torch.Tensor],
        qkv_peer_ptrs: tuple[torch.Tensor, torch.Tensor],
        out_peer_ptrs: tuple[torch.Tensor, torch.Tensor],
        out_peer_ptrs_host: tuple[list[int], list[int]] | None = None,
    ) -> None:
        self.group_name = group_name
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.qkv_slot_bytes = qkv_slot_bytes
        self.out_slot_bytes = out_slot_bytes
        self.local_buf = local_buf
        self.local_bf16 = local_buf.view(torch.bfloat16)
        self.handle = handle
        self.peer_bufs = peer_bufs
        self.out_local_buf = out_local_buf
        self.out_local_bf16 = out_local_buf.view(torch.bfloat16)
        self.out_handle = out_handle
        self.out_peer_bufs = out_peer_bufs
        self.qkv_peer_ptrs = qkv_peer_ptrs
        self.out_peer_ptrs = out_peer_ptrs
        if out_peer_ptrs_host is None:
            out_peer_ptrs_host = (
                [t.data_ptr() for t in out_peer_bufs],
                [t.data_ptr() + out_slot_bytes for t in out_peer_bufs],
            )
        self.out_peer_ptrs_host = out_peer_ptrs_host
        self._qkv_slot_elem_offsets = (0, qkv_slot_bytes // 2)
        self._out_slot_elem_offsets = (0, out_slot_bytes // 2)
        self.qkv_slot = 0
        self.out_slot = 0

    def next_qkv_slot(self) -> tuple[int, torch.Tensor, int]:
        slot = self.qkv_slot
        self.qkv_slot = slot ^ 1
        return slot, self.qkv_peer_ptrs[slot], self._qkv_slot_elem_offsets[slot]

    def next_out_slot(self) -> tuple[int, torch.Tensor, int]:
        slot = self.out_slot
        self.out_slot = slot ^ 1
        return slot, self.out_peer_ptrs[slot], self._out_slot_elem_offsets[slot]

    def producer_norm_byte_offset(self, req_qkv_bytes: int) -> int:
        """Return 256B-aligned byte offset of the 128 KB producer norm tail inside each qkv_slot, or -1."""
        if (
            self.qkv_slot_bytes >= PRODUCER_NORM_TAIL_BYTES
            and int(req_qkv_bytes) + PRODUCER_NORM_TAIL_BYTES <= self.qkv_slot_bytes
        ):
            return self.qkv_slot_bytes - PRODUCER_NORM_TAIL_BYTES
        return -1

    def producer_norm_tensor(
        self,
        slot: int,
        num_heads: int,
        *,
        norm_byte_offset: int | None = None,
    ) -> torch.Tensor:
        """Zero-copy float32[num_heads, 2, world_size, PRODUCER_NORM_MAX_M_TILES] view in qkv_slot tail."""
        off = (
            self.qkv_slot_bytes - PRODUCER_NORM_TAIL_BYTES
            if norm_byte_offset is None
            else int(norm_byte_offset)
        )
        base_byte = int(slot) * self.qkv_slot_bytes + off
        n_bytes = int(num_heads) * 2 * self.world_size * PRODUCER_NORM_MAX_M_TILES * 4
        return (
            self.local_buf[base_byte : base_byte + n_bytes]
            .view(torch.float32)
            .view(int(num_heads), 2, self.world_size, PRODUCER_NORM_MAX_M_TILES)
        )


def unpack_split_qkv(
    packed: torch.Tensor,
    batch: int,
    seq: int,
    split_h0: int,
    local_heads: int,
    dim: int = ULYSSES_P2P_HEAD_DIM,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy view unpack of a packed split-QKV 1D tensor into ``(qkv0, qkv1)``."""
    h1 = local_heads - split_h0
    n0 = 3 * batch * seq * split_h0 * dim
    qkv0 = packed[:n0].view(3, batch, seq, split_h0, dim)
    qkv1 = packed[n0:].view(3, batch, seq, h1, dim)
    return qkv0, qkv1


def _try_create_workspace(
    group: dist.ProcessGroup,
    device: torch.device,
    req_qkv_bytes: int,
    req_out_bytes: int,
) -> _UlyssesP2PWorkspace | None:
    """Collectively probe, allocate, rendezvous, and verify a P2P workspace for ``group``."""
    group_name = group.group_name
    with torch.inference_mode(False):
        detail = ""
        symm_mem = None
        world_size = dist.get_world_size(group)
        rank = dist.get_rank(group)
        # QKV receive buffer is 3 * B * H_loc * S_total * D * 2; output receive buffer is
        # B * (S_total / W) * (H_loc * W) * D * 2 == QKV_bytes / 3. Pair both slot sizes so
        # whichever scatter runs first allocates enough capacity for both QKV and output.
        paired_out = (req_qkv_bytes + 2) // 3 if req_qkv_bytes > 0 else 0
        paired_qkv = req_out_bytes * 3 if req_out_bytes > 0 else 0
        qkv_req = _align_up(
            max(
                _DEFAULT_QKV_SLOT_BYTES,
                req_qkv_bytes + PRODUCER_NORM_TAIL_BYTES,
                (paired_qkv + PRODUCER_NORM_TAIL_BYTES) if paired_qkv > 0 else 0,
            )
        )
        out_req = _align_up(max(_DEFAULT_OUT_SLOT_BYTES, req_out_bytes, paired_out))

        if not _TRITON_AVAILABLE and not _CUTE_DSL_AVAILABLE:
            detail = "neither triton nor CuTe-DSL is available"
        elif world_size < 2:
            detail = f"world_size={world_size} < 2"
        elif device.type != "cuda" or not torch.cuda.is_available():
            detail = f"non-CUDA device {device}"
        else:
            current = torch.cuda.current_device()
            index = current if device.index is None else device.index
            if index != current:
                detail = f"device {device} != current cuda:{current}"
            else:
                try:
                    import torch.distributed._symmetric_memory as _sm

                    symm_mem = _sm
                    backend = symm_mem.get_backend(device)
                    if backend != "CUDA":
                        detail = f"symm_mem backend is {backend!r}, expected 'CUDA'"
                except Exception as exc:  # noqa: BLE001
                    detail = f"symm_mem unavailable: {type(exc).__name__}: {exc}"
            if not detail:
                pg_nccl = getattr(dist, "ProcessGroupNCCL", None)
                try:
                    pg_backend = group._get_backend(device)
                    if pg_nccl is None or not isinstance(pg_backend, pg_nccl):
                        detail = (
                            f"group backend {type(pg_backend).__name__} is not ProcessGroupNCCL"
                        )
                except Exception as exc:  # noqa: BLE001
                    detail = f"group backend check failed: {type(exc).__name__}: {exc}"

        ok, reason, extras = _agree_group(group, not detail, detail, (qkv_req, out_req))
        if not ok:
            logger.warning(
                f"H3UlyssesP2P[{group_name}]: unavailable ({reason}); falling back to NCCL."
            )
            return None

        assert symm_mem is not None
        qkv_slot_bytes = max(int(x[0]) for x in extras)  # type: ignore[index]
        out_slot_bytes = max(int(x[1]) for x in extras)  # type: ignore[index]
        qkv_total_bytes = 2 * qkv_slot_bytes
        out_total_bytes = 2 * out_slot_bytes

        buf = None
        out_buf = None
        detail = ""
        try:
            if hasattr(symm_mem, "enable_symm_mem_for_group"):
                symm_mem.enable_symm_mem_for_group(group_name)
            buf = symm_mem.empty(qkv_total_bytes, dtype=torch.uint8, device=device)
            out_buf = symm_mem.empty(out_total_bytes, dtype=torch.uint8, device=device)
            if buf.untyped_storage().data_ptr() == out_buf.untyped_storage().data_ptr():
                detail = "symm_mem returned aliased storage for qkv_buf and out_buf"
        except Exception as exc:  # noqa: BLE001
            detail = (
                f"symm_mem.empty({qkv_total_bytes}, {out_total_bytes}) failed: "
                f"{type(exc).__name__}: {exc}"
            )

        ok, reason, _ = _agree_group(group, not detail, detail)
        if not ok:
            logger.warning(
                f"H3UlyssesP2P[{group_name}]: allocation failed ({reason}); falling back to NCCL."
            )
            return None

        assert buf is not None and out_buf is not None
        handle = None
        out_handle = None
        base_offset = 0
        out_base_offset = 0
        pad_nbytes = 0
        detail = ""
        try:
            handle = symm_mem.rendezvous(buf, group_name)
            out_handle = symm_mem.rendezvous(out_buf, group_name)
            pad_nbytes = int(handle.signal_pad_size)
            base_offset = int(handle.offset)
            out_base_offset = int(out_handle.offset)
            channels = pad_nbytes // (4 * world_size)
            if int(handle.world_size) != world_size or int(handle.rank) != rank:
                detail = (
                    f"handle rank/world {handle.rank}/{handle.world_size} != {rank}/{world_size}"
                )
            elif int(out_handle.world_size) != world_size or int(out_handle.rank) != rank:
                detail = (
                    f"out_handle rank/world {out_handle.rank}/{out_handle.world_size} "
                    f"!= {rank}/{world_size}"
                )
            elif base_offset < 0 or base_offset % _ALIGN_BYTES != 0:
                detail = f"unaligned qkv symm_mem offset {base_offset}"
            elif out_base_offset < 0 or out_base_offset % _ALIGN_BYTES != 0:
                detail = f"unaligned out symm_mem offset {out_base_offset}"
            elif base_offset + qkv_total_bytes > int(handle.buffer_size):
                detail = f"qkv buffer_size {handle.buffer_size} < offset {base_offset} + {qkv_total_bytes}"
            elif out_base_offset + out_total_bytes > int(out_handle.buffer_size):
                detail = (
                    f"out buffer_size {out_handle.buffer_size} < "
                    f"offset {out_base_offset} + {out_total_bytes}"
                )
            elif channels < _REQUIRED_CHANNELS:
                detail = f"signal pad offers {channels} channels, need {_REQUIRED_CHANNELS}"
            else:
                handle.get_signal_pad(rank, (pad_nbytes,), torch.uint8).zero_()
                out_pad = int(out_handle.signal_pad_size)
                if out_pad > 0:
                    out_handle.get_signal_pad(rank, (out_pad,), torch.uint8).zero_()
                torch.cuda.synchronize(device)
        except Exception as exc:  # noqa: BLE001
            detail = f"rendezvous failed: {type(exc).__name__}: {exc}"

        ok, reason, pad_sizes = _agree_group(group, not detail, detail, pad_nbytes)
        if ok and len(set(pad_sizes)) > 1:
            ok = False
            reason = f"signal_pad_size differs across ranks: {pad_sizes}"
        if not ok:
            logger.warning(
                f"H3UlyssesP2P[{group_name}]: rendezvous failed ({reason}); falling back to NCCL."
            )
            return None

        assert handle is not None and out_handle is not None
        peer_bufs: list[torch.Tensor] = []
        out_peer_bufs: list[torch.Tensor] = []
        detail = ""
        try:
            for p in range(world_size):
                if p == rank:
                    peer_bufs.append(buf)
                    out_peer_bufs.append(out_buf)
                else:
                    peer_bufs.append(
                        handle.get_buffer(p, (qkv_total_bytes,), torch.uint8, base_offset)
                    )
                    out_peer_bufs.append(
                        out_handle.get_buffer(p, (out_total_bytes,), torch.uint8, out_base_offset)
                    )
            if any(t.data_ptr() % 32 != 0 for t in peer_bufs) or any(
                t.data_ptr() % 32 != 0 for t in out_peer_bufs
            ):
                detail = "peer buffer data_ptr is not 32-byte aligned"
        except Exception as exc:  # noqa: BLE001
            detail = f"get_buffer failed: {type(exc).__name__}: {exc}"

        ok, reason, _ = _agree_group(group, not detail, detail)
        if not ok:
            torch.cuda.synchronize(device)
            dist.barrier(group=group)
            logger.warning(
                f"H3UlyssesP2P[{group_name}]: peer mapping failed ({reason}); falling back to NCCL."
            )
            return None

        # Collective marker verification proving both QKV and Out peer pointers land in exact peer memory.
        marker = (rank + 1) * 1_000_003
        out_marker = (rank + 1) * 2_000_003
        detail = ""
        try:
            for p in range(world_size):
                peer_bufs[p][rank * _MARKER_BYTES : (rank + 1) * _MARKER_BYTES].view(
                    torch.int64
                ).fill_(marker)
                out_peer_bufs[p][rank * _MARKER_BYTES : (rank + 1) * _MARKER_BYTES].view(
                    torch.int64
                ).fill_(out_marker)
            torch.cuda.synchronize(device)
        except Exception as exc:  # noqa: BLE001
            detail = f"marker push failed: {type(exc).__name__}: {exc}"

        ok, reason, _ = _agree_group(group, not detail, detail)
        if not ok:
            torch.cuda.synchronize(device)
            dist.barrier(group=group)
            logger.warning(f"H3UlyssesP2P[{group_name}]: {reason}; falling back to NCCL.")
            return None
        dist.barrier(group=group)

        detail = ""
        try:
            seen = buf[: world_size * _MARKER_BYTES].view(torch.int64).tolist()
            expected = [(src + 1) * 1_000_003 for src in range(world_size)]
            seen_out = out_buf[: world_size * _MARKER_BYTES].view(torch.int64).tolist()
            expected_out = [(src + 1) * 2_000_003 for src in range(world_size)]
            if seen != expected:
                detail = f"qkv marker mismatch: seen {seen}, expected {expected}"
            elif seen_out != expected_out:
                detail = f"out marker mismatch: seen {seen_out}, expected {expected_out}"
            buf[: world_size * _MARKER_BYTES].zero_()
            out_buf[: world_size * _MARKER_BYTES].zero_()
            torch.cuda.synchronize(device)
        except Exception as exc:  # noqa: BLE001
            detail = f"marker check failed: {type(exc).__name__}: {exc}"

        ok, reason, _ = _agree_group(group, not detail, detail)
        dist.barrier(group=group)
        if not ok:
            logger.warning(f"H3UlyssesP2P[{group_name}]: {reason}; falling back to NCCL.")
            return None

        # Verify device barrier works across the group.
        detail = ""
        qkv_peer_ptrs: tuple[torch.Tensor, torch.Tensor] | None = None
        out_peer_ptrs: tuple[torch.Tensor, torch.Tensor] | None = None
        out_peer_ptrs_host: tuple[list[int], list[int]] | None = None
        try:
            handle.barrier(channel=0, timeout_ms=_DEFAULT_TIMEOUT_MS)
            torch.cuda.synchronize(device)
            qkv_peer_ptrs = (
                torch.tensor([t.data_ptr() for t in peer_bufs], dtype=torch.int64, device=device),
                torch.tensor(
                    [t.data_ptr() + qkv_slot_bytes for t in peer_bufs],
                    dtype=torch.int64,
                    device=device,
                ),
            )
            out_peer_ptrs_host = (
                [t.data_ptr() for t in out_peer_bufs],
                [t.data_ptr() + out_slot_bytes for t in out_peer_bufs],
            )
            out_peer_ptrs = (
                torch.tensor(out_peer_ptrs_host[0], dtype=torch.int64, device=device),
                torch.tensor(out_peer_ptrs_host[1], dtype=torch.int64, device=device),
            )
        except Exception as exc:  # noqa: BLE001
            detail = f"barrier/ptr setup failed: {type(exc).__name__}: {exc}"

        ok, reason, _ = _agree_group(group, not detail, detail)
        if not ok:
            torch.cuda.synchronize(device)
            dist.barrier(group=group)
            logger.warning(f"H3UlyssesP2P[{group_name}]: {reason}; falling back to NCCL.")
            return None

        logger.info(
            f"H3UlyssesP2P[{group_name}]: enabled direct symm_mem P2P scatter "
            f"(world={world_size}, qkv_slot={qkv_slot_bytes // (1024 * 1024)}MiB x2, "
            f"out_slot={out_slot_bytes // (1024 * 1024)}MiB x2, "
            f"qkv_offset={base_offset}, out_offset={out_base_offset}, "
            f"channels={pad_nbytes // (4 * world_size)})."
        )
        assert qkv_peer_ptrs is not None and out_peer_ptrs is not None
        return _UlyssesP2PWorkspace(
            group_name=group_name,
            rank=rank,
            world_size=world_size,
            device=device,
            qkv_slot_bytes=qkv_slot_bytes,
            out_slot_bytes=out_slot_bytes,
            local_buf=buf,
            handle=handle,
            peer_bufs=peer_bufs,
            out_local_buf=out_buf,
            out_handle=out_handle,
            out_peer_bufs=out_peer_bufs,
            qkv_peer_ptrs=qkv_peer_ptrs,
            out_peer_ptrs=out_peer_ptrs,
            out_peer_ptrs_host=out_peer_ptrs_host,
        )


def _get_workspace(
    group_name: str,
    device: torch.device,
    req_qkv_bytes: int = 0,
    req_out_bytes: int = 0,
) -> _UlyssesP2PWorkspace | None:
    ws = _WORKSPACES.get(group_name)
    if ws is _UNAVAILABLE:
        return None
    if isinstance(ws, _UlyssesP2PWorkspace):
        return ws
    if torch.cuda.is_current_stream_capturing():
        return None
    group = _GROUPS.get(group_name)
    if group is None:
        return None
    created = _try_create_workspace(group, device, req_qkv_bytes, req_out_bytes)
    if created is None:
        _WORKSPACES[group_name] = _UNAVAILABLE
        return None
    _WORKSPACES[group_name] = created
    return created


if _TRITON_AVAILABLE:

    @triton.jit
    def _scatter_one_qkv_plane(
        src_ptr,
        dst_base,
        stride_b,
        stride_m,
        stride_h,
        b_i64,
        m_start,
        M,
        S_TOTAL,
        peer_i64,
        row_offset_i64,
        qkv_i64,
        zero64,
        B,
        H_LOC: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ITEMS: tl.constexpr,
        HEADS_FIRST: tl.constexpr,
        SPLIT_H0: tl.constexpr = 0,
    ):
        offs_d = tl.arange(0, D)
        src_b_off = b_i64 * stride_b + (peer_i64 * H_LOC) * stride_h

        if HEADS_FIRST:
            # Destination layout on peer: [3, B, H_LOC, S_TOTAL, D]
            dst_qb_off = (qkv_i64 * B + b_i64) * H_LOC * S_TOTAL * D
            for h in range(H_LOC):
                h_i64 = zero64 + h
                src_h_base = src_b_off + h_i64 * stride_h
                dst_h_base = dst_qb_off + h_i64 * S_TOTAL * D + row_offset_i64 * D
                for i in tl.static_range(ITEMS):
                    offs_m = m_start + i * BLOCK_M + tl.arange(0, BLOCK_M)
                    mask = (offs_m < M)[:, None]
                    offs_m_i64 = offs_m.to(tl.int64)
                    s_idx = src_h_base + offs_m_i64[:, None] * stride_m + offs_d[None, :]
                    d_idx = dst_h_base + offs_m_i64[:, None] * D + offs_d[None, :]
                    val = tl.load(src_ptr + s_idx, mask=mask)
                    tl.store(dst_base + d_idx, val, mask=mask, cache_modifier=".cs")
        elif SPLIT_H0 > 0:
            # Zero-copy 2-chunk contiguous NHD layout inside the same qkv_slot:
            #   chunk0 [3, B, S_TOTAL, SPLIT_H0, D] at dst_base + 0
            #   chunk1 [3, B, S_TOTAL, H_LOC - SPLIT_H0, D] at dst_base + 3*B*S_TOTAL*SPLIT_H0*D
            dst0_qb_off = (qkv_i64 * B + b_i64) * S_TOTAL * (SPLIT_H0 * D)
            dst0_m_base = dst0_qb_off + row_offset_i64 * (SPLIT_H0 * D)
            for h in range(SPLIT_H0):
                h_i64 = zero64 + h
                src_h_base = src_b_off + h_i64 * stride_h
                dst_h_off = dst0_m_base + h_i64 * D
                for i in tl.static_range(ITEMS):
                    offs_m = m_start + i * BLOCK_M + tl.arange(0, BLOCK_M)
                    mask = (offs_m < M)[:, None]
                    offs_m_i64 = offs_m.to(tl.int64)
                    s_idx = src_h_base + offs_m_i64[:, None] * stride_m + offs_d[None, :]
                    d_idx = dst_h_off + offs_m_i64[:, None] * (SPLIT_H0 * D) + offs_d[None, :]
                    val = tl.load(src_ptr + s_idx, mask=mask)
                    tl.store(dst_base + d_idx, val, mask=mask, cache_modifier=".cs")

            H1: tl.constexpr = H_LOC - SPLIT_H0
            chunk1_base_off = (zero64 + 3) * B * S_TOTAL * (SPLIT_H0 * D)
            dst1_qb_off = chunk1_base_off + (qkv_i64 * B + b_i64) * S_TOTAL * (H1 * D)
            dst1_m_base = dst1_qb_off + row_offset_i64 * (H1 * D)
            for h in range(H1):
                h_i64 = zero64 + h
                src_h_base = src_b_off + (zero64 + SPLIT_H0 + h) * stride_h
                dst_h_off = dst1_m_base + h_i64 * D
                for i in tl.static_range(ITEMS):
                    offs_m = m_start + i * BLOCK_M + tl.arange(0, BLOCK_M)
                    mask = (offs_m < M)[:, None]
                    offs_m_i64 = offs_m.to(tl.int64)
                    s_idx = src_h_base + offs_m_i64[:, None] * stride_m + offs_d[None, :]
                    d_idx = dst_h_off + offs_m_i64[:, None] * (H1 * D) + offs_d[None, :]
                    val = tl.load(src_ptr + s_idx, mask=mask)
                    tl.store(dst_base + d_idx, val, mask=mask, cache_modifier=".cs")
        else:
            # Destination layout on peer: [3, B, S_TOTAL, H_LOC, D]
            dst_qb_off = (qkv_i64 * B + b_i64) * H_LOC * S_TOTAL * D
            dst_m_base = dst_qb_off + row_offset_i64 * (H_LOC * D)
            for h in range(H_LOC):
                h_i64 = zero64 + h
                src_h_base = src_b_off + h_i64 * stride_h
                dst_h_off = dst_m_base + h_i64 * D
                for i in tl.static_range(ITEMS):
                    offs_m = m_start + i * BLOCK_M + tl.arange(0, BLOCK_M)
                    mask = (offs_m < M)[:, None]
                    offs_m_i64 = offs_m.to(tl.int64)
                    s_idx = src_h_base + offs_m_i64[:, None] * stride_m + offs_d[None, :]
                    d_idx = dst_h_off + offs_m_i64[:, None] * (H_LOC * D) + offs_d[None, :]
                    val = tl.load(src_ptr + s_idx, mask=mask)
                    tl.store(dst_base + d_idx, val, mask=mask, cache_modifier=".cs")

    @triton.jit(do_not_specialize=["me_rank", "B", "M", "num_m_tiles", "S_TOTAL", "row_offset"])
    def _ulysses_p2p_qkv_scatter_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        peer_ptrs_ptr,
        stride_qb,
        stride_qm,
        stride_qh,
        stride_kb,
        stride_km,
        stride_kh,
        stride_vb,
        stride_vm,
        stride_vh,
        me_rank,
        B,
        M,
        num_m_tiles,
        S_TOTAL,
        row_offset,
        WORLD: tl.constexpr,
        H_LOC: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ITEMS: tl.constexpr,
        HEADS_FIRST: tl.constexpr,
        SPLIT_H0: tl.constexpr = 0,
    ):
        tile_bm = tl.program_id(0)
        qkv_idx = tl.program_id(1)
        peer_idx = tl.program_id(2)

        b = tile_bm // num_m_tiles
        m_tile = tile_bm % num_m_tiles
        swizzled_peer = (peer_idx + me_rank) % WORLD

        b_i64 = b.to(tl.int64)
        qkv_i64 = qkv_idx.to(tl.int64)
        peer_i64 = swizzled_peer.to(tl.int64)
        zero64 = b_i64 * 0
        row_offset_i64 = zero64 + row_offset

        dst_base = tl.load(peer_ptrs_ptr + swizzled_peer).to(tl.pointer_type(tl.bfloat16))
        m_start = m_tile * (BLOCK_M * ITEMS)

        if qkv_idx == 0:
            _scatter_one_qkv_plane(
                q_ptr,
                dst_base,
                stride_qb,
                stride_qm,
                stride_qh,
                b_i64,
                m_start,
                M,
                S_TOTAL,
                peer_i64,
                row_offset_i64,
                qkv_i64,
                zero64,
                B,
                H_LOC=H_LOC,
                D=D,
                BLOCK_M=BLOCK_M,
                ITEMS=ITEMS,
                HEADS_FIRST=HEADS_FIRST,
                SPLIT_H0=SPLIT_H0,
            )
        elif qkv_idx == 1:
            _scatter_one_qkv_plane(
                k_ptr,
                dst_base,
                stride_kb,
                stride_km,
                stride_kh,
                b_i64,
                m_start,
                M,
                S_TOTAL,
                peer_i64,
                row_offset_i64,
                qkv_i64,
                zero64,
                B,
                H_LOC=H_LOC,
                D=D,
                BLOCK_M=BLOCK_M,
                ITEMS=ITEMS,
                HEADS_FIRST=HEADS_FIRST,
                SPLIT_H0=SPLIT_H0,
            )
        else:
            _scatter_one_qkv_plane(
                v_ptr,
                dst_base,
                stride_vb,
                stride_vm,
                stride_vh,
                b_i64,
                m_start,
                M,
                S_TOTAL,
                peer_i64,
                row_offset_i64,
                qkv_i64,
                zero64,
                B,
                H_LOC=H_LOC,
                D=D,
                BLOCK_M=BLOCK_M,
                ITEMS=ITEMS,
                HEADS_FIRST=HEADS_FIRST,
                SPLIT_H0=SPLIT_H0,
            )

    @triton.jit(do_not_specialize=["me_rank", "head_offset", "M", "num_m_tiles", "S_IN"])
    def _ulysses_p2p_out_scatter_kernel(
        out_ptr,
        peer_ptrs_ptr,
        stride_ob,
        stride_oh,
        stride_os,
        me_rank,
        head_offset,
        M,
        num_m_tiles,
        S_IN,
        WORLD: tl.constexpr,
        H_LOC: tl.constexpr,
        H_FULL: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        peer_idx = tl.program_id(0)
        tile_bm = tl.program_id(1)

        b = tile_bm // num_m_tiles
        m_tile = tile_bm % num_m_tiles
        swizzled_peer = (me_rank + 1 + peer_idx) % WORLD

        b_i64 = b.to(tl.int64)
        peer_i64 = swizzled_peer.to(tl.int64)
        zero64 = b_i64 * 0
        head_off_i64 = zero64 + head_offset

        dst_base = tl.load(peer_ptrs_ptr + swizzled_peer).to(tl.pointer_type(tl.bfloat16))

        offs_m = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)
        m_mask = offs_m < M
        offs_m_i64 = offs_m.to(tl.int64)
        tok_i64 = peer_i64 * M + offs_m_i64
        in_mask = m_mask & (tok_i64 < S_IN)

        out_b_off = b_i64 * stride_ob
        dst_bm_off = (b_i64 * M + offs_m_i64) * (H_FULL * D) + head_off_i64 * D

        for h in tl.static_range(H_LOC):
            h_i64 = zero64 + h
            o_idx = out_b_off + h_i64 * stride_oh + tok_i64[:, None] * stride_os + offs_d[None, :]
            d_idx = dst_bm_off[:, None] + h_i64 * D + offs_d[None, :]
            val = tl.load(
                out_ptr + o_idx,
                mask=in_mask[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            tl.store(dst_base + d_idx, val, mask=m_mask[:, None], cache_modifier=".cs")

    @triton.jit(do_not_specialize=["me_rank", "head_offset", "num_m_tiles", "S_IN"])
    def _ulysses_p2p_out_scatter_uneven_kernel(
        out_ptr,
        peer_ptrs_ptr,
        rank_offsets_ptr,
        stride_ob,
        stride_oh,
        stride_os,
        me_rank,
        head_offset,
        num_m_tiles,
        S_IN,
        WORLD: tl.constexpr,
        H_LOC: tl.constexpr,
        H_FULL: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        peer_idx = tl.program_id(0)
        tile_bm = tl.program_id(1)

        b = tile_bm // num_m_tiles
        m_tile = tile_bm % num_m_tiles
        swizzled_peer = (me_rank + 1 + peer_idx) % WORLD

        peer_start = tl.load(rank_offsets_ptr + swizzled_peer).to(tl.int64)
        peer_end = tl.load(rank_offsets_ptr + swizzled_peer + 1).to(tl.int64)
        peer_rows = peer_end - peer_start
        m_start = m_tile * BLOCK_M
        if m_start >= peer_rows:
            return

        b_i64 = b.to(tl.int64)
        zero64 = b_i64 * 0
        head_off_i64 = zero64 + head_offset

        dst_base = tl.load(peer_ptrs_ptr + swizzled_peer).to(tl.pointer_type(tl.bfloat16))

        offs_m = m_start + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)
        offs_m_i64 = offs_m.to(tl.int64)
        m_mask = offs_m_i64 < peer_rows
        tok_i64 = peer_start + offs_m_i64
        in_mask = m_mask & (tok_i64 < S_IN)

        out_b_off = b_i64 * stride_ob
        dst_bm_off = (b_i64 * peer_rows + offs_m_i64) * (H_FULL * D) + head_off_i64 * D

        for h in tl.static_range(H_LOC):
            h_i64 = zero64 + h
            o_idx = out_b_off + h_i64 * stride_oh + tok_i64[:, None] * stride_os + offs_d[None, :]
            d_idx = dst_bm_off[:, None] + h_i64 * D + offs_d[None, :]
            val = tl.load(
                out_ptr + o_idx,
                mask=in_mask[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            tl.store(dst_base + d_idx, val, mask=m_mask[:, None], cache_modifier=".cs")


if _CUTE_DSL_AVAILABLE and cute is not None and dsl_user_op is not None:

    def _cute_asm(ret, args, s, cons, side=False, loc=None, ip=None):
        return llvm.inline_asm(
            ret,
            args,
            s,
            cons,
            has_side_effects=side,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    def _cute_ext(res, ty, n, cls, loc=None, ip=None):
        return [cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n)]

    @dsl_user_op
    def _ld_global_v8_ef(addr: Int64, *, loc=None, ip=None):
        res = _cute_asm(
            llvm.StructType.get_literal([T.i32()] * 8),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.L1::no_allocate.L2::evict_first.v8.u32 "
            "{$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _cute_ext(res, T.i32(), 8, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def _st_shared_v4(addr: Int32, v, *, loc=None, ip=None):
        _cute_asm(
            None,
            [Int32(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
            "r,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _ld_shared_v4(addr: Int32, *, loc=None, ip=None):
        res = _cute_asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,r",
            side=True,
            loc=loc,
            ip=ip,
        )
        return _cute_ext(res, T.i32(), 4, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def _st_global_v8_cs(addr: Int64, v, *, loc=None, ip=None):
        _cute_asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.global.cs.v8.u32 [$0], {$1, $2, $3, $4, $5, $6, $7, $8};",
            "l,r,r,r,r,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    class _UlyssesP2POutCute:
        """SM100 CuTe-DSL SMEM-transpose 256-bit v8 peer-first P2P out-scatter (HND / strided NHD).

        Supports world_size in (4, 8) with H_full=56, D=128 and arbitrary local head count
        ``h_loc`` (e.g. ``13, 14, 15`` for Ulysses-4 heterogeneous head rotation; ``7`` for W=8)
        placed at runtime ``head_offset`` inside the 56-head destination row.
        """

        def __init__(self, world_size: int = _CUTE_OUT_WORLD, h_loc: int | None = None):
            ws_int = int(world_size)
            if ws_int not in _CUTE_OUT_SUPPORTED_WORLDS:
                raise ValueError(
                    f"Unsupported world_size={world_size}; expected one of "
                    f"{_CUTE_OUT_SUPPORTED_WORLDS}."
                )
            h_loc_int = (_CUTE_OUT_H_FULL // ws_int) if h_loc is None else int(h_loc)
            if h_loc_int <= 0 or h_loc_int > 32:
                raise ValueError(f"Unsupported h_loc={h_loc_int}; expected 1..32.")
            self.world_size = ws_int
            self.h_loc = h_loc_int
            self.h_full = _CUTE_OUT_H_FULL
            self.block_m = _CUTE_OUT_BLOCK_M
            self.row_v8 = self.h_loc * 8  # 104/112/120 (W=4) or 56 (W=8)
            self.row_heads_bytes = self.h_loc * _CUTE_OUT_HEAD_DIM * 2
            self.dst_row_bytes = _CUTE_OUT_DST_ROW_BYTES  # 14,336 B
            self.threads = self.h_loc * 32  # 416/448/480 (W=4) or 224 (W=8) == block_m * row_v8
            self.smem_u32s = self.block_m * self.row_heads_bytes // 4

        @cute.jit
        def __call__(
            self,
            mOut: cute.Tensor,
            mPeerPtrs: cute.Tensor,
            me_rank: Int32,
            local_rows: Int32,
            head_offset: Int32,
            stream: cuda.CUstream,
        ):
            batch = mOut.shape[0]
            s_in = mOut.shape[2]
            stride_ob_bytes = Int64(mOut.stride[0]) * Int64(2)
            stride_oh_bytes = Int64(mOut.stride[1]) * Int64(2)
            stride_os_bytes = Int64(mOut.stride[2]) * Int64(2)
            num_m_tiles = (local_rows + self.block_m - 1) // self.block_m
            tiles_per_peer = batch * num_m_tiles
            self._ulysses_p2p_out_cute_pf_kernel(
                mOut,
                mPeerPtrs,
                stride_ob_bytes,
                stride_oh_bytes,
                stride_os_bytes,
                me_rank,
                local_rows,
                head_offset,
                num_m_tiles,
                s_in,
            ).launch(
                grid=[self.world_size, tiles_per_peer, 1],
                block=[self.threads, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def _ulysses_p2p_out_cute_pf_kernel(
            self,
            mOut: cute.Tensor,
            mPeerPtrs: cute.Tensor,
            stride_ob_bytes: Int64,
            stride_oh_bytes: Int64,
            stride_os_bytes: Int64,
            me_rank: Int32,
            local_rows: Int32,
            head_offset: Int32,
            num_m_tiles: Int32,
            s_in: Int32,
        ):
            peer_idx, tile_bm, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()
            warp_id = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane_id = cute.arch.lane_idx()

            smem = cute_utils.SmemAllocator()
            s_buf = smem.allocate_tensor(
                element_type=Uint32,
                layout=cute.make_layout(self.smem_u32s),
                byte_alignment=128,
            )
            smem_base = s_buf.iterator.toint()
            out_base = mOut.iterator.toint()  # pyrefly: ignore[missing-attribute]
            peer = (me_rank + 1 + peer_idx) % self.world_size

            b = tile_bm // num_m_tiles
            m_tile = tile_bm - b * num_m_tiles
            m_start = m_tile * self.block_m
            tok_base = Int64(peer) * Int64(local_rows) + Int64(m_start)
            s_in_i64 = Int64(s_in)

            # Load phase: H_loc warps = H_loc heads (warp_id = h_in), 32 lanes = 4 rows x 8 v8.
            # Swizzle c16 = 2*c32 + (half ^ (c32 >> 2)) yields 0-way bank conflicts for both
            # 128-bit SMEM writes (Load -> SMEM) and 128-bit SMEM reads (SMEM -> v8 Store).
            r_in = lane_id // 8
            c32_in = lane_id - r_in * 8
            flip_in = c32_in // 4
            c16_in_lo = c32_in * 2 + flip_in
            c16_in_hi = c32_in * 2 + (1 - flip_in)
            smem_in_lo = smem_base + r_in * self.row_heads_bytes + warp_id * 256 + c16_in_lo * 16
            smem_in_hi = smem_base + r_in * self.row_heads_bytes + warp_id * 256 + c16_in_hi * 16
            src_tile_h_base = (
                out_base
                + Int64(b) * stride_ob_bytes
                + Int64(warp_id) * stride_oh_bytes
                + Int64(c32_in * 32)
            )

            # Store phase: threads = 4 rows x row_v8 contiguous 32 B v8 bursts (row_heads_bytes/row).
            r_out = tidx // self.row_v8
            col32 = tidx - r_out * self.row_v8
            h_out = col32 // 8
            c32_out = col32 - h_out * 8
            flip_out = c32_out // 4
            c16_out_lo = c32_out * 2 + flip_out
            c16_out_hi = c32_out * 2 + (1 - flip_out)
            smem_out_lo = smem_base + r_out * self.row_heads_bytes + h_out * 256 + c16_out_lo * 16
            smem_out_hi = smem_base + r_out * self.row_heads_bytes + h_out * 256 + c16_out_hi * 16
            dst_peer_base = Int64(mPeerPtrs[peer])
            dst_out = (
                dst_peer_base
                + (Int64(b) * Int64(local_rows) + Int64(m_start + r_out))
                * Int64(self.dst_row_bytes)
                + Int64(head_offset) * Int64(_CUTE_OUT_HEAD_DIM * 2)
                + Int64(col32 * 32)
            )

            # CTA-uniform interior fast path (>99.96% of CTAs) vs bounds-checked zero-pad boundary.
            if m_start + self.block_m <= local_rows and tok_base + Int64(self.block_m) <= s_in_i64:
                v0 = _ld_global_v8_ef(src_tile_h_base + (tok_base + Int64(r_in)) * stride_os_bytes)
                _st_shared_v4(smem_in_lo, [v0[0], v0[1], v0[2], v0[3]])
                _st_shared_v4(smem_in_hi, [v0[4], v0[5], v0[6], v0[7]])
                cute.arch.barrier()
                lo0 = _ld_shared_v4(smem_out_lo)
                hi0 = _ld_shared_v4(smem_out_hi)
                _st_global_v8_cs(dst_out, lo0 + hi0)
            else:
                m_row_in = m_start + r_in
                tok = tok_base + Int64(r_in)
                if m_row_in < local_rows and tok < s_in_i64:
                    v0 = _ld_global_v8_ef(src_tile_h_base + tok * stride_os_bytes)
                    _st_shared_v4(smem_in_lo, [v0[0], v0[1], v0[2], v0[3]])
                    _st_shared_v4(smem_in_hi, [v0[4], v0[5], v0[6], v0[7]])
                else:
                    z = Uint32(0)
                    _st_shared_v4(smem_in_lo, [z, z, z, z])
                    _st_shared_v4(smem_in_hi, [z, z, z, z])
                cute.arch.barrier()
                if m_start + r_out < local_rows:
                    lo0 = _ld_shared_v4(smem_out_lo)
                    hi0 = _ld_shared_v4(smem_out_hi)
                    _st_global_v8_cs(dst_out, lo0 + hi0)

    _UlyssesP2POutCute._ulysses_p2p_out_cute_pf_kernel.set_name_prefix(
        _UlyssesP2POutCute.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    class _UlyssesP2POutNhdCute:
        """SM100 CuTe-DSL zero-SMEM direct 256-bit v8 peer-first P2P out-scatter for contiguous NHD.

        When input layout is contiguous NHD ``[B, S_in, H_loc, 128]`` (stride(2)==128, stride(3)==1),
        each row's ``H_loc`` heads are already contiguous in memory (``H_loc * 256 B``, exact multiple
        of 256 B cache-line pairs for any ``H_loc``), matching the peer destination slice at
        ``head_offset * 256 B`` 1-to-1 with zero SMEM staging, zero CTA barriers, and 2x ILP unrolling.
        """

        def __init__(self, world_size: int = _CUTE_OUT_WORLD, h_loc: int | None = None):
            ws_int = int(world_size)
            if ws_int not in _CUTE_OUT_SUPPORTED_WORLDS:
                raise ValueError(
                    f"Unsupported world_size={world_size}; expected one of "
                    f"{_CUTE_OUT_SUPPORTED_WORLDS}."
                )
            h_loc_int = (_CUTE_OUT_H_FULL // ws_int) if h_loc is None else int(h_loc)
            if h_loc_int <= 0 or h_loc_int > 32:
                raise ValueError(f"Unsupported h_loc={h_loc_int}; expected 1..32.")
            self.world_size = ws_int
            self.h_loc = h_loc_int
            self.h_full = _CUTE_OUT_H_FULL
            self.row_v8 = self.h_loc * 8  # 104/112/120 (W=4) or 56 (W=8)
            # Keep thread count a warp-exact multiple of 32:
            # H=14 -> 2 rows x 112 = 224 (7 warps); H=7 -> 4 rows x 56 = 224 (7 warps);
            # H=13 -> 4 rows x 104 = 416 (13 warps); H=15 -> 4 rows x 120 = 480 (15 warps).
            self.rows_per_step = 2 if (self.h_loc % 2 == 0 and self.h_loc >= 10) else 4
            self.threads = self.rows_per_step * self.row_v8
            self.items = 2  # 2x unrolled v8 loads/stores
            self.block_m = self.rows_per_step * self.items  # 4 (H=14) or 8 (H=7,13,15)
            self.row_heads_bytes = self.h_loc * _CUTE_OUT_HEAD_DIM * 2
            self.dst_row_bytes = _CUTE_OUT_DST_ROW_BYTES  # 14,336 B

        @cute.jit
        def __call__(
            self,
            mOut: cute.Tensor,
            mPeerPtrs: cute.Tensor,
            me_rank: Int32,
            local_rows: Int32,
            head_offset: Int32,
            stream: cuda.CUstream,
        ):
            batch = mOut.shape[0]
            s_in = mOut.shape[1]
            stride_ob_bytes = Int64(mOut.stride[0]) * Int64(2)
            stride_os_bytes = Int64(mOut.stride[1]) * Int64(2)
            num_m_tiles = (local_rows + self.block_m - 1) // self.block_m
            tiles_per_peer = batch * num_m_tiles
            self._ulysses_p2p_out_nhd_cute_kernel(
                mOut,
                mPeerPtrs,
                stride_ob_bytes,
                stride_os_bytes,
                me_rank,
                local_rows,
                head_offset,
                num_m_tiles,
                s_in,
            ).launch(
                grid=[self.world_size, tiles_per_peer, 1],
                block=[self.threads, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def _ulysses_p2p_out_nhd_cute_kernel(
            self,
            mOut: cute.Tensor,
            mPeerPtrs: cute.Tensor,
            stride_ob_bytes: Int64,
            stride_os_bytes: Int64,
            me_rank: Int32,
            local_rows: Int32,
            head_offset: Int32,
            num_m_tiles: Int32,
            s_in: Int32,
        ):
            peer_idx, tile_bm, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()

            out_base = mOut.iterator.toint()  # pyrefly: ignore[missing-attribute]
            peer = (me_rank + 1 + peer_idx) % self.world_size

            b = tile_bm // num_m_tiles
            m_tile = tile_bm - b * num_m_tiles
            m_start = m_tile * self.block_m
            tok_base = Int64(peer) * Int64(local_rows) + Int64(m_start)
            s_in_i64 = Int64(s_in)

            r_sub = tidx // self.row_v8
            col32 = tidx - r_sub * self.row_v8

            src_base = out_base + Int64(b) * stride_ob_bytes + Int64(col32 * 32)
            dst_peer_base = Int64(mPeerPtrs[peer])
            dst_base = (
                dst_peer_base
                + Int64(b) * Int64(local_rows) * Int64(self.dst_row_bytes)
                + Int64(head_offset) * Int64(_CUTE_OUT_HEAD_DIM * 2)
                + Int64(col32 * 32)
            )

            # CTA-uniform interior fast path (>99.95% of CTAs): 2x unrolled 256-bit v8 copy.
            if m_start + self.block_m <= local_rows and tok_base + Int64(self.block_m) <= s_in_i64:
                r0 = r_sub
                r1 = r_sub + self.rows_per_step
                v0 = _ld_global_v8_ef(src_base + (tok_base + Int64(r0)) * stride_os_bytes)
                v1 = _ld_global_v8_ef(src_base + (tok_base + Int64(r1)) * stride_os_bytes)
                _st_global_v8_cs(dst_base + Int64(m_start + r0) * Int64(self.dst_row_bytes), v0)
                _st_global_v8_cs(dst_base + Int64(m_start + r1) * Int64(self.dst_row_bytes), v1)
            else:
                z = Uint32(0)
                for it in cutlass.range_constexpr(self.items):
                    r_cur = r_sub + it * self.rows_per_step
                    m_cur = m_start + r_cur
                    if m_cur < local_rows:
                        tok_cur = tok_base + Int64(r_cur)
                        dst_cur = dst_base + Int64(m_cur) * Int64(self.dst_row_bytes)
                        if tok_cur < s_in_i64:
                            v = _ld_global_v8_ef(src_base + tok_cur * stride_os_bytes)
                            _st_global_v8_cs(dst_cur, v)
                        else:
                            _st_global_v8_cs(dst_cur, [z, z, z, z, z, z, z, z])

    _UlyssesP2POutNhdCute._ulysses_p2p_out_nhd_cute_kernel.set_name_prefix(
        _UlyssesP2POutNhdCute.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    class _UlyssesP2POutCuteUneven:
        """SM100 CuTe-DSL SMEM-transpose 256-bit v8 peer-first P2P out-scatter for uneven shards.

        Supports both uneven sequence row shards (via ``mRankOffsets``) and uneven per-layer
        local head counts (``h_loc`` placed at runtime ``head_offset`` inside the 56-head row).
        """

        def __init__(self, world_size: int = _CUTE_OUT_WORLD, h_loc: int | None = None):
            ws_int = int(world_size)
            if ws_int not in _CUTE_OUT_SUPPORTED_WORLDS:
                raise ValueError(
                    f"Unsupported world_size={world_size}; expected one of "
                    f"{_CUTE_OUT_SUPPORTED_WORLDS}."
                )
            h_loc_int = (_CUTE_OUT_H_FULL // ws_int) if h_loc is None else int(h_loc)
            if h_loc_int <= 0 or h_loc_int > 32:
                raise ValueError(f"Unsupported h_loc={h_loc_int}; expected 1..32.")
            self.world_size = ws_int
            self.h_loc = h_loc_int
            self.h_full = _CUTE_OUT_H_FULL
            self.block_m = _CUTE_OUT_BLOCK_M
            self.row_v8 = self.h_loc * 8
            self.row_heads_bytes = self.h_loc * _CUTE_OUT_HEAD_DIM * 2
            self.dst_row_bytes = _CUTE_OUT_DST_ROW_BYTES
            self.threads = self.h_loc * 32
            self.smem_u32s = self.block_m * self.row_heads_bytes // 4

        @cute.jit
        def __call__(
            self,
            mOut: cute.Tensor,
            mPeerPtrs: cute.Tensor,
            mRankOffsets: cute.Tensor,
            me_rank: Int32,
            max_rows: Int32,
            head_offset: Int32,
            stream: cuda.CUstream,
        ):
            batch = mOut.shape[0]
            s_in = mOut.shape[2]
            stride_ob_bytes = Int64(mOut.stride[0]) * Int64(2)
            stride_oh_bytes = Int64(mOut.stride[1]) * Int64(2)
            stride_os_bytes = Int64(mOut.stride[2]) * Int64(2)
            num_m_tiles = (max_rows + self.block_m - 1) // self.block_m
            tiles_per_peer = batch * num_m_tiles
            self._ulysses_p2p_out_cute_pf_uneven_kernel(
                mOut,
                mPeerPtrs,
                mRankOffsets,
                stride_ob_bytes,
                stride_oh_bytes,
                stride_os_bytes,
                me_rank,
                head_offset,
                num_m_tiles,
                s_in,
            ).launch(
                grid=[self.world_size, tiles_per_peer, 1],
                block=[self.threads, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def _ulysses_p2p_out_cute_pf_uneven_kernel(
            self,
            mOut: cute.Tensor,
            mPeerPtrs: cute.Tensor,
            mRankOffsets: cute.Tensor,
            stride_ob_bytes: Int64,
            stride_oh_bytes: Int64,
            stride_os_bytes: Int64,
            me_rank: Int32,
            head_offset: Int32,
            num_m_tiles: Int32,
            s_in: Int32,
        ):
            peer_idx, tile_bm, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()
            warp_id = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane_id = cute.arch.lane_idx()

            smem = cute_utils.SmemAllocator()
            s_buf = smem.allocate_tensor(
                element_type=Uint32,
                layout=cute.make_layout(self.smem_u32s),
                byte_alignment=128,
            )
            smem_base = s_buf.iterator.toint()
            out_base = mOut.iterator.toint()  # pyrefly: ignore[missing-attribute]
            peer = (me_rank + 1 + peer_idx) % self.world_size
            peer_start = Int32(mRankOffsets[peer])
            peer_rows = Int32(mRankOffsets[peer + 1]) - peer_start

            b = tile_bm // num_m_tiles
            m_tile = tile_bm - b * num_m_tiles
            m_start = m_tile * self.block_m

            if m_start < peer_rows:
                tok_base = Int64(peer_start) + Int64(m_start)
                s_in_i64 = Int64(s_in)

                r_in = lane_id // 8
                c32_in = lane_id - r_in * 8
                flip_in = c32_in // 4
                c16_in_lo = c32_in * 2 + flip_in
                c16_in_hi = c32_in * 2 + (1 - flip_in)
                smem_in_lo = (
                    smem_base + r_in * self.row_heads_bytes + warp_id * 256 + c16_in_lo * 16
                )
                smem_in_hi = (
                    smem_base + r_in * self.row_heads_bytes + warp_id * 256 + c16_in_hi * 16
                )
                src_tile_h_base = (
                    out_base
                    + Int64(b) * stride_ob_bytes
                    + Int64(warp_id) * stride_oh_bytes
                    + Int64(c32_in * 32)
                )

                r_out = tidx // self.row_v8
                col32 = tidx - r_out * self.row_v8
                h_out = col32 // 8
                c32_out = col32 - h_out * 8
                flip_out = c32_out // 4
                c16_out_lo = c32_out * 2 + flip_out
                c16_out_hi = c32_out * 2 + (1 - flip_out)
                smem_out_lo = (
                    smem_base + r_out * self.row_heads_bytes + h_out * 256 + c16_out_lo * 16
                )
                smem_out_hi = (
                    smem_base + r_out * self.row_heads_bytes + h_out * 256 + c16_out_hi * 16
                )
                dst_peer_base = Int64(mPeerPtrs[peer])
                dst_out = (
                    dst_peer_base
                    + (Int64(b) * Int64(peer_rows) + Int64(m_start + r_out))
                    * Int64(self.dst_row_bytes)
                    + Int64(head_offset) * Int64(_CUTE_OUT_HEAD_DIM * 2)
                    + Int64(col32 * 32)
                )

                if (
                    m_start + self.block_m <= peer_rows
                    and tok_base + Int64(self.block_m) <= s_in_i64
                ):
                    v0 = _ld_global_v8_ef(
                        src_tile_h_base + (tok_base + Int64(r_in)) * stride_os_bytes
                    )
                    _st_shared_v4(smem_in_lo, [v0[0], v0[1], v0[2], v0[3]])
                    _st_shared_v4(smem_in_hi, [v0[4], v0[5], v0[6], v0[7]])
                    cute.arch.barrier()
                    lo0 = _ld_shared_v4(smem_out_lo)
                    hi0 = _ld_shared_v4(smem_out_hi)
                    _st_global_v8_cs(dst_out, lo0 + hi0)
                else:
                    m_row_in = m_start + r_in
                    tok = tok_base + Int64(r_in)
                    if m_row_in < peer_rows and tok < s_in_i64:
                        v0 = _ld_global_v8_ef(src_tile_h_base + tok * stride_os_bytes)
                        _st_shared_v4(smem_in_lo, [v0[0], v0[1], v0[2], v0[3]])
                        _st_shared_v4(smem_in_hi, [v0[4], v0[5], v0[6], v0[7]])
                    else:
                        z = Uint32(0)
                        _st_shared_v4(smem_in_lo, [z, z, z, z])
                        _st_shared_v4(smem_in_hi, [z, z, z, z])
                    cute.arch.barrier()
                    if m_start + r_out < peer_rows:
                        lo0 = _ld_shared_v4(smem_out_lo)
                        hi0 = _ld_shared_v4(smem_out_hi)
                        _st_global_v8_cs(dst_out, lo0 + hi0)

    _UlyssesP2POutCuteUneven._ulysses_p2p_out_cute_pf_uneven_kernel.set_name_prefix(
        _UlyssesP2POutCuteUneven.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    class _UlyssesP2POutNhdCuteUneven:
        """SM100 CuTe-DSL zero-SMEM direct 256-bit v8 NHD P2P out-scatter for uneven shards.

        Supports both uneven sequence row shards (via ``mRankOffsets``) and uneven per-layer
        local head counts (``h_loc`` placed at runtime ``head_offset`` inside the 56-head row).
        """

        def __init__(self, world_size: int = _CUTE_OUT_WORLD, h_loc: int | None = None):
            ws_int = int(world_size)
            if ws_int not in _CUTE_OUT_SUPPORTED_WORLDS:
                raise ValueError(
                    f"Unsupported world_size={world_size}; expected one of "
                    f"{_CUTE_OUT_SUPPORTED_WORLDS}."
                )
            h_loc_int = (_CUTE_OUT_H_FULL // ws_int) if h_loc is None else int(h_loc)
            if h_loc_int <= 0 or h_loc_int > 32:
                raise ValueError(f"Unsupported h_loc={h_loc_int}; expected 1..32.")
            self.world_size = ws_int
            self.h_loc = h_loc_int
            self.h_full = _CUTE_OUT_H_FULL
            self.row_v8 = self.h_loc * 8  # 104/112/120 (W=4) or 56 (W=8)
            self.rows_per_step = 2 if (self.h_loc % 2 == 0 and self.h_loc >= 10) else 4
            self.threads = self.rows_per_step * self.row_v8
            self.items = 2
            self.block_m = self.rows_per_step * self.items
            self.row_heads_bytes = self.h_loc * _CUTE_OUT_HEAD_DIM * 2
            self.dst_row_bytes = _CUTE_OUT_DST_ROW_BYTES

        @cute.jit
        def __call__(
            self,
            mOut: cute.Tensor,
            mPeerPtrs: cute.Tensor,
            mRankOffsets: cute.Tensor,
            me_rank: Int32,
            max_rows: Int32,
            head_offset: Int32,
            stream: cuda.CUstream,
        ):
            batch = mOut.shape[0]
            s_in = mOut.shape[1]
            stride_ob_bytes = Int64(mOut.stride[0]) * Int64(2)
            stride_os_bytes = Int64(mOut.stride[1]) * Int64(2)
            num_m_tiles = (max_rows + self.block_m - 1) // self.block_m
            tiles_per_peer = batch * num_m_tiles
            self._ulysses_p2p_out_nhd_cute_uneven_kernel(
                mOut,
                mPeerPtrs,
                mRankOffsets,
                stride_ob_bytes,
                stride_os_bytes,
                me_rank,
                head_offset,
                num_m_tiles,
                s_in,
            ).launch(
                grid=[self.world_size, tiles_per_peer, 1],
                block=[self.threads, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def _ulysses_p2p_out_nhd_cute_uneven_kernel(
            self,
            mOut: cute.Tensor,
            mPeerPtrs: cute.Tensor,
            mRankOffsets: cute.Tensor,
            stride_ob_bytes: Int64,
            stride_os_bytes: Int64,
            me_rank: Int32,
            head_offset: Int32,
            num_m_tiles: Int32,
            s_in: Int32,
        ):
            peer_idx, tile_bm, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()

            out_base = mOut.iterator.toint()  # pyrefly: ignore[missing-attribute]
            peer = (me_rank + 1 + peer_idx) % self.world_size
            peer_start = Int32(mRankOffsets[peer])
            peer_rows = Int32(mRankOffsets[peer + 1]) - peer_start

            b = tile_bm // num_m_tiles
            m_tile = tile_bm - b * num_m_tiles
            m_start = m_tile * self.block_m

            if m_start < peer_rows:
                tok_base = Int64(peer_start) + Int64(m_start)
                s_in_i64 = Int64(s_in)

                r_sub = tidx // self.row_v8
                col32 = tidx - r_sub * self.row_v8

                src_base = out_base + Int64(b) * stride_ob_bytes + Int64(col32 * 32)
                dst_peer_base = Int64(mPeerPtrs[peer])
                dst_base = (
                    dst_peer_base
                    + Int64(b) * Int64(peer_rows) * Int64(self.dst_row_bytes)
                    + Int64(head_offset) * Int64(_CUTE_OUT_HEAD_DIM * 2)
                    + Int64(col32 * 32)
                )

                if (
                    m_start + self.block_m <= peer_rows
                    and tok_base + Int64(self.block_m) <= s_in_i64
                ):
                    r0 = r_sub
                    r1 = r_sub + self.rows_per_step
                    v0 = _ld_global_v8_ef(src_base + (tok_base + Int64(r0)) * stride_os_bytes)
                    v1 = _ld_global_v8_ef(src_base + (tok_base + Int64(r1)) * stride_os_bytes)
                    _st_global_v8_cs(dst_base + Int64(m_start + r0) * Int64(self.dst_row_bytes), v0)
                    _st_global_v8_cs(dst_base + Int64(m_start + r1) * Int64(self.dst_row_bytes), v1)
                else:
                    z = Uint32(0)
                    for it in cutlass.range_constexpr(self.items):
                        r_cur = r_sub + it * self.rows_per_step
                        m_cur = m_start + r_cur
                        if m_cur < peer_rows:
                            tok_cur = tok_base + Int64(r_cur)
                            dst_cur = dst_base + Int64(m_cur) * Int64(self.dst_row_bytes)
                            if tok_cur < s_in_i64:
                                v = _ld_global_v8_ef(src_base + tok_cur * stride_os_bytes)
                                _st_global_v8_cs(dst_cur, v)
                            else:
                                _st_global_v8_cs(dst_cur, [z, z, z, z, z, z, z, z])

    _UlyssesP2POutNhdCuteUneven._ulysses_p2p_out_nhd_cute_uneven_kernel.set_name_prefix(
        _UlyssesP2POutNhdCuteUneven.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    def _get_compiled_out_cute(
        device: torch.device, world_size: int = _CUTE_OUT_WORLD, h_loc: int | None = None
    ):
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        ws_int = int(world_size)
        h_loc_int = (_CUTE_OUT_H_FULL // ws_int) if h_loc is None else int(h_loc)
        key = (dev_idx, ws_int, h_loc_int, False, False)
        fn = _OUT_CUTE_CACHE.get(key)
        if fn is None:
            with torch.cuda.device(device):
                op = _UlyssesP2POutCute(world_size=ws_int, h_loc=h_loc_int)
                b_sym = cute.sym_int()
                s_sym = cute.sym_int()
                sb_sym = cute.sym_int(divisibility=16)
                sh_sym = cute.sym_int(divisibility=16)
                ss_sym = cute.sym_int(divisibility=16)
                m_out_f = make_fake_tensor(
                    cutlass.BFloat16,
                    (b_sym, op.h_loc, s_sym, _CUTE_OUT_HEAD_DIM),
                    stride=(sb_sym, sh_sym, ss_sym, 1),
                    assumed_align=32,
                )
                peer_ptrs_f = make_fake_compact_tensor(
                    Int64, (ws_int,), stride_order=(0,), assumed_align=16
                )
                stream = make_fake_stream(use_tvm_ffi_env_stream=True)
                fn = cute.compile(
                    op,
                    m_out_f,
                    peer_ptrs_f,
                    Int32(0),
                    Int32(0),
                    Int32(0),
                    stream,
                    options="--enable-tvm-ffi",
                )
                _OUT_CUTE_CACHE[key] = fn
                logger.info(
                    f"H3UlyssesP2POutCute[dev={dev_idx}]: compiled SM100 "
                    f"{op.smem_u32s * 4 // 1024} KB SMEM-transpose "
                    f"(world={ws_int}, h_loc={op.h_loc}, block_m={op.block_m}, "
                    f"threads={op.threads}, v8, cs, peer-first, dynamic_head_offset=True)."
                )
        return fn

    def _get_compiled_out_nhd_cute(
        device: torch.device, world_size: int = _CUTE_OUT_WORLD, h_loc: int | None = None
    ):
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        ws_int = int(world_size)
        h_loc_int = (_CUTE_OUT_H_FULL // ws_int) if h_loc is None else int(h_loc)
        key = (dev_idx, ws_int, h_loc_int, True, False)
        fn = _OUT_CUTE_CACHE.get(key)
        if fn is None:
            with torch.cuda.device(device):
                op = _UlyssesP2POutNhdCute(world_size=ws_int, h_loc=h_loc_int)
                b_sym = cute.sym_int()
                s_sym = cute.sym_int()
                sb_sym = cute.sym_int(divisibility=16)
                ss_sym = cute.sym_int(divisibility=16)
                m_out_f = make_fake_tensor(
                    cutlass.BFloat16,
                    (b_sym, s_sym, op.h_loc, _CUTE_OUT_HEAD_DIM),
                    stride=(sb_sym, ss_sym, _CUTE_OUT_HEAD_DIM, 1),
                    assumed_align=32,
                )
                peer_ptrs_f = make_fake_compact_tensor(
                    Int64, (ws_int,), stride_order=(0,), assumed_align=16
                )
                stream = make_fake_stream(use_tvm_ffi_env_stream=True)
                fn = cute.compile(
                    op,
                    m_out_f,
                    peer_ptrs_f,
                    Int32(0),
                    Int32(0),
                    Int32(0),
                    stream,
                    options="--enable-tvm-ffi",
                )
                _OUT_CUTE_CACHE[key] = fn
                logger.info(
                    f"H3UlyssesP2POutNhdCute[dev={dev_idx}]: compiled SM100 zero-SMEM direct NHD "
                    f"(world={ws_int}, h_loc={op.h_loc}, block_m={op.block_m}, "
                    f"threads={op.threads}, items={op.items}, v8, cs, peer-first, dynamic_head_offset=True)."
                )
        return fn

    def _get_compiled_out_cute_uneven(
        device: torch.device, world_size: int = _CUTE_OUT_WORLD, h_loc: int | None = None
    ):
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        ws_int = int(world_size)
        h_loc_int = (_CUTE_OUT_H_FULL // ws_int) if h_loc is None else int(h_loc)
        key = (dev_idx, ws_int, h_loc_int, False, True)
        fn = _OUT_CUTE_CACHE.get(key)
        if fn is None:
            with torch.cuda.device(device):
                op = _UlyssesP2POutCuteUneven(world_size=ws_int, h_loc=h_loc_int)
                b_sym = cute.sym_int()
                s_sym = cute.sym_int()
                sb_sym = cute.sym_int(divisibility=16)
                sh_sym = cute.sym_int(divisibility=16)
                ss_sym = cute.sym_int(divisibility=16)
                m_out_f = make_fake_tensor(
                    cutlass.BFloat16,
                    (b_sym, op.h_loc, s_sym, _CUTE_OUT_HEAD_DIM),
                    stride=(sb_sym, sh_sym, ss_sym, 1),
                    assumed_align=32,
                )
                peer_ptrs_f = make_fake_compact_tensor(
                    Int64, (ws_int,), stride_order=(0,), assumed_align=16
                )
                rank_offsets_f = make_fake_compact_tensor(
                    Int32, (ws_int + 1,), stride_order=(0,), assumed_align=4
                )
                stream = make_fake_stream(use_tvm_ffi_env_stream=True)
                fn = cute.compile(
                    op,
                    m_out_f,
                    peer_ptrs_f,
                    rank_offsets_f,
                    Int32(0),
                    Int32(0),
                    Int32(0),
                    stream,
                    options="--enable-tvm-ffi",
                )
                _OUT_CUTE_CACHE[key] = fn
                logger.info(
                    f"H3UlyssesP2POutCuteUneven[dev={dev_idx}]: compiled SM100 uneven "
                    f"{op.smem_u32s * 4 // 1024} KB SMEM-transpose "
                    f"(world={ws_int}, h_loc={op.h_loc}, block_m={op.block_m}, "
                    f"threads={op.threads}, v8, cs, peer-first, dynamic_head_offset=True)."
                )
        return fn

    def _get_compiled_out_nhd_cute_uneven(
        device: torch.device, world_size: int = _CUTE_OUT_WORLD, h_loc: int | None = None
    ):
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        ws_int = int(world_size)
        h_loc_int = (_CUTE_OUT_H_FULL // ws_int) if h_loc is None else int(h_loc)
        key = (dev_idx, ws_int, h_loc_int, True, True)
        fn = _OUT_CUTE_CACHE.get(key)
        if fn is None:
            with torch.cuda.device(device):
                op = _UlyssesP2POutNhdCuteUneven(world_size=ws_int, h_loc=h_loc_int)
                b_sym = cute.sym_int()
                s_sym = cute.sym_int()
                sb_sym = cute.sym_int(divisibility=16)
                ss_sym = cute.sym_int(divisibility=16)
                m_out_f = make_fake_tensor(
                    cutlass.BFloat16,
                    (b_sym, s_sym, op.h_loc, _CUTE_OUT_HEAD_DIM),
                    stride=(sb_sym, ss_sym, _CUTE_OUT_HEAD_DIM, 1),
                    assumed_align=32,
                )
                peer_ptrs_f = make_fake_compact_tensor(
                    Int64, (ws_int,), stride_order=(0,), assumed_align=16
                )
                rank_offsets_f = make_fake_compact_tensor(
                    Int32, (ws_int + 1,), stride_order=(0,), assumed_align=4
                )
                stream = make_fake_stream(use_tvm_ffi_env_stream=True)
                fn = cute.compile(
                    op,
                    m_out_f,
                    peer_ptrs_f,
                    rank_offsets_f,
                    Int32(0),
                    Int32(0),
                    Int32(0),
                    stream,
                    options="--enable-tvm-ffi",
                )
                _OUT_CUTE_CACHE[key] = fn
                logger.info(
                    f"H3UlyssesP2POutNhdCuteUneven[dev={dev_idx}]: compiled SM100 uneven "
                    f"zero-SMEM direct NHD (world={ws_int}, h_loc={op.h_loc}, "
                    f"block_m={op.block_m}, threads={op.threads}, items={op.items}, "
                    f"v8, cs, peer-first, dynamic_head_offset=True)."
                )
        return fn


def _exchange_shards_nccl(
    tensor: torch.Tensor, group: dist.ProcessGroup, *, scatter_dim: int, gather_dim: int
) -> torch.Tensor:
    """Self-contained NCCL all-to-all shard exchange fallback (no reverse ops/ import)."""
    size = dist.get_world_size(group)
    if size == 1:
        return tensor
    send = tensor.unflatten(scatter_dim, (size, -1)).movedim(scatter_dim, 0).contiguous()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv.flatten(), send.flatten(), group=group)
    return recv.movedim(0, gather_dim).contiguous().flatten(gather_dim, gather_dim + 1)


def _fallback_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    group_name: str,
    heads_first: bool,
    *,
    local_heads: int = 0,
    o1: int = 0,
    o2: int = 0,
    o3: int = 0,
    uneven_rows: bool = False,
) -> torch.Tensor:
    group = _GROUPS[group_name]
    world_size = dist.get_world_size(group)
    batch, local_rows, heads, dim = q.shape
    base_heads = heads // world_size
    uneven_heads = (
        world_size == 4
        and (o1 > 0 or o2 > 0 or o3 > 0)
        and (o1, o2, o3) != (base_heads, 2 * base_heads, 3 * base_heads)
    )
    if not uneven_rows and not uneven_heads:

        def _exchange(x: torch.Tensor) -> torch.Tensor:
            out = _exchange_shards_nccl(x, group, scatter_dim=2, gather_dim=1)
            return out.transpose(1, 2) if heads_first else out

        return torch.stack((_exchange(q), _exchange(k), _exchange(v)), dim=0)

    rank = dist.get_rank(group)
    if uneven_heads:
        head_ranges = ((0, o1), (o1, o2), (o2, o3), (o3, heads))
        head_counts = (o1, o2 - o1, o3 - o2, heads - o3)
        my_h = head_counts[rank] if local_heads <= 0 else local_heads
    else:
        head_ranges = tuple((p * base_heads, (p + 1) * base_heads) for p in range(world_size))
        my_h = base_heads if local_heads <= 0 else local_heads

    if uneven_rows:
        rank_rows: list[int] = [0] * world_size
        dist.all_gather_object(rank_rows, int(local_rows), group=group)
    else:
        rank_rows = [int(local_rows)] * world_size

    def _exchange_uneven(x: torch.Tensor) -> torch.Tensor:
        send_list = [x[:, :, s:e, :].contiguous() for s, e in head_ranges]
        recv_list = [x.new_empty((batch, int(rank_rows[p]), my_h, dim)) for p in range(world_size)]
        dist.all_to_all(recv_list, send_list, group=group)
        out = torch.cat(recv_list, dim=1)
        return out.transpose(1, 2).contiguous() if heads_first else out.contiguous()

    return torch.stack((_exchange_uneven(q), _exchange_uneven(k), _exchange_uneven(v)), dim=0)


def _fallback_out(
    out: torch.Tensor,
    group_name: str,
    heads_first: bool,
    local_rows: int,
    world_size: int,
    *,
    head_offset: int = -1,
    full_heads: int = 0,
    rank_offsets: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    group = _GROUPS[group_name]
    if rank_offsets is None:
        seq = local_rows * world_size
        offs = [p * local_rows for p in range(world_size + 1)]
    else:
        offs = [int(v) for v in rank_offsets.detach().cpu().tolist()]
        seq = offs[-1]

    if heads_first:
        batch, local_heads, s_in, dim = out.shape
        if s_in < seq:
            out = F.pad(out, (0, 0, 0, seq - s_in))
        out = out.transpose(1, 2).contiguous()
    else:
        batch, s_in, local_heads, dim = out.shape
        if s_in < seq:
            out = F.pad(out, (0, 0, 0, 0, 0, seq - s_in))
        out = out.contiguous()

    eff_full_heads = full_heads if full_heads > 0 else local_heads * world_size
    uneven_heads = eff_full_heads != local_heads * world_size or head_offset >= 0
    if rank_offsets is None and not uneven_heads:
        out = out.reshape(batch, seq, local_heads, dim).contiguous()
        return _exchange_shards_nccl(out, group, scatter_dim=1, gather_dim=2)

    if uneven_heads:
        rank = dist.get_rank(group)
        my_off = head_offset if head_offset >= 0 else rank * local_heads
        peer_meta: list[tuple[int, int]] = [(0, 0)] * world_size
        dist.all_gather_object(peer_meta, (int(local_heads), int(my_off)), group=group)
        head_counts = [c for c, _ in peer_meta]
        order = sorted(range(world_size), key=lambda p: peer_meta[p][1])
    else:
        head_counts = [int(local_heads)] * world_size
        order = list(range(world_size))

    send_list = [out[:, offs[p] : offs[p + 1], :, :].contiguous() for p in range(world_size)]
    recv_list = [out.new_empty((batch, local_rows, head_counts[p], dim)) for p in range(world_size)]
    dist.all_to_all(recv_list, send_list, group=group)
    return torch.cat([recv_list[p] for p in order], dim=2).contiguous()


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_ulysses_p2p_qkv_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def h3_ulysses_p2p_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    group_name: str,
    heads_first: bool,
    world_size: int,
    local_heads: int = 0,
    o1: int = 0,
    o2: int = 0,
    o3: int = 0,
    s_total: int = 0,
    row_offset: int = -1,
) -> torch.Tensor:
    """Direct symm_mem P2P scatter for Ulysses QKV A2A (torch.compile-safe, zero graph breaks)."""
    batch, local_rows, heads, dim = q.shape
    base_heads = heads // world_size
    eff_local_heads = local_heads if local_heads > 0 else base_heads
    uneven_heads = (
        world_size == 4
        and (o1 > 0 or o2 > 0 or o3 > 0)
        and (o1, o2, o3) != (base_heads, 2 * base_heads, 3 * base_heads)
    )
    seq = int(s_total) if s_total > 0 else local_rows * world_size
    uneven_rows = (s_total > 0 and seq != local_rows * world_size) or (row_offset >= 0)
    if batch == 0 or local_rows == 0:
        shape = (
            (3, batch, eff_local_heads, seq, dim)
            if heads_first
            else (3, batch, seq, eff_local_heads, dim)
        )
        return q.new_empty(shape)

    if uneven_heads:
        return _fallback_qkv(
            q,
            k,
            v,
            group_name,
            heads_first,
            local_heads=eff_local_heads,
            o1=o1,
            o2=o2,
            o3=o3,
            uneven_rows=uneven_rows,
        )

    n_elems = 3 * batch * eff_local_heads * seq * dim
    n_bytes = n_elems * 2
    req_out_bytes = max((n_bytes + 2) // 3, batch * local_rows * heads * dim * 2)
    ws = _get_workspace(group_name, q.device, req_qkv_bytes=n_bytes, req_out_bytes=req_out_bytes)
    if (
        ws is None
        or not _TRITON_AVAILABLE
        or ws.world_size != world_size
        or n_bytes > ws.qkv_slot_bytes
        or dim != 128
    ):
        return _fallback_qkv(
            q,
            k,
            v,
            group_name,
            heads_first,
            local_heads=eff_local_heads,
            o1=o1,
            o2=o2,
            o3=o3,
            uneven_rows=uneven_rows,
        )

    eff_row_offset = int(row_offset) if row_offset >= 0 else ws.rank * local_rows
    if eff_row_offset < 0 or eff_row_offset + local_rows > seq:
        raise ValueError(
            f"Invalid QKV P2P slice [{eff_row_offset}, {eff_row_offset + local_rows}) "
            f"for s_total={seq}."
        )

    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()

    slot, peer_ptrs, elem_offset = ws.next_qkv_slot()
    block_m, items = 16, 2
    num_m_tiles = (local_rows + block_m * items - 1) // (block_m * items)
    grid = (batch * num_m_tiles, 3, world_size)
    _ulysses_p2p_qkv_scatter_kernel[grid](
        q,
        k,
        v,
        peer_ptrs,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        ws.rank,
        batch,
        local_rows,
        num_m_tiles,
        seq,
        eff_row_offset,
        WORLD=world_size,
        H_LOC=eff_local_heads,
        D=dim,
        BLOCK_M=block_m,
        ITEMS=items,
        HEADS_FIRST=heads_first,
        num_warps=8,
    )
    ws.handle.barrier(channel=slot, timeout_ms=_DEFAULT_TIMEOUT_MS)
    recv = ws.local_bf16[elem_offset : elem_offset + n_elems]
    if heads_first:
        return recv.view(3, batch, eff_local_heads, seq, dim)
    return recv.view(3, batch, seq, eff_local_heads, dim)


@h3_ulysses_p2p_qkv.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    group_name: str,
    heads_first: bool,
    world_size: int,
    local_heads: int = 0,
    o1: int = 0,
    o2: int = 0,
    o3: int = 0,
    s_total: int = 0,
    row_offset: int = -1,
) -> torch.Tensor:
    batch, local_rows, heads, dim = q.shape
    eff_local_heads = local_heads if local_heads > 0 else (heads // world_size)
    seq = s_total if s_total > 0 else local_rows * world_size
    if heads_first:
        return q.new_empty((3, batch, eff_local_heads, seq, dim))
    return q.new_empty((3, batch, seq, eff_local_heads, dim))


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_ulysses_p2p_qkv_split_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def h3_ulysses_p2p_qkv_split(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    group_name: str,
    world_size: int,
    tail_heads: int,
    local_heads: int = 0,
    o1: int = 0,
    o2: int = 0,
    o3: int = 0,
    s_total: int = 0,
    row_offset: int = -1,
) -> torch.Tensor:
    """Zero-copy 2-chunk contiguous NHD symm_mem P2P scatter returning one packed 1D buffer.

    Supports both uniform and heterogeneous Ulysses-4 per-layer head partitions ``(o1, o2, o3)``
    as well as uneven per-rank sequence shards ``(s_total, row_offset)``. Each peer ``p`` with
    ``h_p`` heads receives two back-to-back contiguous NHD buffers:
      - ``qkv0``: ``[3, B, S_total, h_p - tail_heads, D]``
      - ``qkv1``: ``[3, B, S_total, tail_heads, D]``
    Returned as one flat ``(3 * B * S_total * eff_local_heads * D,)`` view (unpacked outside
    the custom op via ``unpack_split_qkv`` to avoid custom-op return aliasing with zero copies).
    """
    batch, local_rows, heads, dim = q.shape
    base_heads = heads // world_size
    eff_local_heads = local_heads if local_heads > 0 else base_heads
    if not (0 < tail_heads < eff_local_heads):
        raise ValueError(
            f"Expected 0 < tail_heads < eff_local_heads={eff_local_heads}, got {tail_heads}."
        )
    split_h0 = eff_local_heads - tail_heads
    uneven_heads = (
        world_size == 4
        and (o1 > 0 or o2 > 0 or o3 > 0)
        and (o1, o2, o3) != (base_heads, 2 * base_heads, 3 * base_heads)
    )
    seq = int(s_total) if s_total > 0 else local_rows * world_size
    uneven_rows = (s_total > 0 and seq != local_rows * world_size) or (row_offset >= 0)
    if batch == 0 or local_rows == 0:
        return q.new_empty((0,))

    if uneven_heads:
        qkv = _fallback_qkv(
            q,
            k,
            v,
            group_name,
            False,
            local_heads=eff_local_heads,
            o1=o1,
            o2=o2,
            o3=o3,
            uneven_rows=uneven_rows,
        )
        qkv0 = qkv[:, :, :, :split_h0, :].contiguous()
        qkv1 = qkv[:, :, :, split_h0:, :].contiguous()
        return torch.cat((qkv0.reshape(-1), qkv1.reshape(-1)), dim=0)

    n_elems = 3 * batch * eff_local_heads * seq * dim
    n_bytes = n_elems * 2
    req_out_bytes = max((n_bytes + 2) // 3, batch * local_rows * heads * dim * 2)
    ws = _get_workspace(group_name, q.device, req_qkv_bytes=n_bytes, req_out_bytes=req_out_bytes)
    if (
        ws is None
        or not _TRITON_AVAILABLE
        or ws.world_size != world_size
        or n_bytes > ws.qkv_slot_bytes
        or dim != 128
    ):
        qkv = _fallback_qkv(
            q,
            k,
            v,
            group_name,
            False,
            local_heads=eff_local_heads,
            o1=o1,
            o2=o2,
            o3=o3,
            uneven_rows=uneven_rows,
        )
        qkv0 = qkv[:, :, :, :split_h0, :].contiguous()
        qkv1 = qkv[:, :, :, split_h0:, :].contiguous()
        return torch.cat((qkv0.reshape(-1), qkv1.reshape(-1)), dim=0)

    eff_row_offset = int(row_offset) if row_offset >= 0 else ws.rank * local_rows
    if eff_row_offset < 0 or eff_row_offset + local_rows > seq:
        raise ValueError(
            f"Invalid QKV split P2P slice [{eff_row_offset}, {eff_row_offset + local_rows}) "
            f"for s_total={seq}."
        )

    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()

    slot, peer_ptrs, elem_offset = ws.next_qkv_slot()
    block_m, items = 16, 2
    num_m_tiles = (local_rows + block_m * items - 1) // (block_m * items)
    grid = (batch * num_m_tiles, 3, world_size)
    _ulysses_p2p_qkv_scatter_kernel[grid](
        q,
        k,
        v,
        peer_ptrs,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        ws.rank,
        batch,
        local_rows,
        num_m_tiles,
        seq,
        eff_row_offset,
        WORLD=world_size,
        H_LOC=eff_local_heads,
        D=dim,
        BLOCK_M=block_m,
        ITEMS=items,
        HEADS_FIRST=False,
        SPLIT_H0=split_h0,
        num_warps=8,
    )
    ws.handle.barrier(channel=slot, timeout_ms=_DEFAULT_TIMEOUT_MS)
    return ws.local_bf16[elem_offset : elem_offset + n_elems]


@h3_ulysses_p2p_qkv_split.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    group_name: str,
    world_size: int,
    tail_heads: int,
    local_heads: int = 0,
    o1: int = 0,
    o2: int = 0,
    o3: int = 0,
    s_total: int = 0,
    row_offset: int = -1,
) -> torch.Tensor:
    del tail_heads, o1, o2, o3, row_offset
    batch, local_rows, heads, dim = q.shape
    eff_local_heads = local_heads if local_heads > 0 else (heads // world_size)
    seq = s_total if s_total > 0 else local_rows * world_size
    return q.new_empty((3 * batch * seq * eff_local_heads * dim,))


def _launch_out_scatter_kernel(
    out: torch.Tensor,
    ws: _UlyssesP2PWorkspace,
    peer_ptrs: torch.Tensor,
    heads_first: bool,
    local_rows: int,
    world_size: int,
    head_offset: int,
    full_heads: int,
    rank_offsets: Optional[torch.Tensor] = None,
    max_rows: int = 0,
) -> None:
    """Dispatch SM100 CuTe-DSL ``cute_pf_m4_v8_cs`` or peer-first Triton fallback."""
    if out.stride(-1) != 1:
        out = out.contiguous()

    if heads_first:
        batch, local_heads, s_in, dim = out.shape
        out_bhsd = out
        stride_ob, stride_oh, stride_os = out.stride(0), out.stride(1), out.stride(2)
    else:
        batch, s_in, local_heads, dim = out.shape
        out_bhsd = out.transpose(1, 2)
        stride_ob, stride_os, stride_oh = out.stride(0), out.stride(1), out.stride(2)

    eff_max_rows = int(max_rows) if max_rows > 0 else int(local_rows)

    if (
        _CUTE_DSL_AVAILABLE
        and world_size in _CUTE_OUT_SUPPORTED_WORLDS
        and full_heads == _CUTE_OUT_H_FULL
        and 1 <= local_heads <= 32
        and dim == _CUTE_OUT_HEAD_DIM
        and s_in > 0
        and out.is_cuda
        and out.dtype == torch.bfloat16
        and (out.data_ptr() % 32 == 0)
        and torch.cuda.get_device_capability(out.device)[0] >= 10
    ):
        use_nhd_direct = (
            not heads_first
            and out.stride(3) == 1
            and out.stride(2) == _CUTE_OUT_HEAD_DIM
            and (out.stride(0) % 16 == 0)
            and (out.stride(1) % 16 == 0)
        )
        use_hnd_smem = (
            not use_nhd_direct
            and out_bhsd.stride(3) == 1
            and (out_bhsd.stride(0) % 16 == 0)
            and (out_bhsd.stride(1) % 16 == 0)
            and (out_bhsd.stride(2) % 16 == 0)
        )
        if use_nhd_direct or use_hnd_smem:
            if rank_offsets is None:
                if use_nhd_direct:
                    fn = _get_compiled_out_nhd_cute(
                        out.device, world_size=world_size, h_loc=local_heads
                    )
                    with torch.cuda.device(out.device):
                        fn(out, peer_ptrs, int(ws.rank), int(local_rows), int(head_offset))
                else:
                    fn = _get_compiled_out_cute(
                        out_bhsd.device, world_size=world_size, h_loc=local_heads
                    )
                    with torch.cuda.device(out_bhsd.device):
                        fn(
                            out_bhsd,
                            peer_ptrs,
                            int(ws.rank),
                            int(local_rows),
                            int(head_offset),
                        )
            else:
                if use_nhd_direct:
                    fn = _get_compiled_out_nhd_cute_uneven(
                        out.device, world_size=world_size, h_loc=local_heads
                    )
                    with torch.cuda.device(out.device):
                        fn(
                            out,
                            peer_ptrs,
                            rank_offsets,
                            int(ws.rank),
                            eff_max_rows,
                            int(head_offset),
                        )
                else:
                    fn = _get_compiled_out_cute_uneven(
                        out_bhsd.device, world_size=world_size, h_loc=local_heads
                    )
                    with torch.cuda.device(out_bhsd.device):
                        fn(
                            out_bhsd,
                            peer_ptrs,
                            rank_offsets,
                            int(ws.rank),
                            eff_max_rows,
                            int(head_offset),
                        )
            return

    if not _TRITON_AVAILABLE:
        raise RuntimeError("Neither CuTe-DSL nor Triton is available for Ulysses P2P out scatter.")

    block_m = 16
    if rank_offsets is None:
        num_m_tiles = (local_rows + block_m - 1) // block_m
        grid = (world_size, batch * num_m_tiles)
        _ulysses_p2p_out_scatter_kernel[grid](
            out,
            peer_ptrs,
            stride_ob,
            stride_oh,
            stride_os,
            ws.rank,
            head_offset,
            local_rows,
            num_m_tiles,
            s_in,
            WORLD=world_size,
            H_LOC=local_heads,
            H_FULL=full_heads,
            D=dim,
            BLOCK_M=block_m,
            num_warps=8,
        )
    else:
        num_m_tiles = (eff_max_rows + block_m - 1) // block_m
        grid = (world_size, batch * num_m_tiles)
        _ulysses_p2p_out_scatter_uneven_kernel[grid](
            out,
            peer_ptrs,
            rank_offsets,
            stride_ob,
            stride_oh,
            stride_os,
            ws.rank,
            head_offset,
            num_m_tiles,
            s_in,
            WORLD=world_size,
            H_LOC=local_heads,
            H_FULL=full_heads,
            D=dim,
            BLOCK_M=block_m,
            num_warps=8,
        )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_ulysses_p2p_out_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def h3_ulysses_p2p_out(
    out: torch.Tensor,
    group_name: str,
    heads_first: bool,
    local_rows: int,
    world_size: int,
    head_offset: int = -1,
    full_heads: int = 0,
    rank_offsets: Optional[torch.Tensor] = None,
    max_rows: int = 0,
) -> torch.Tensor:
    """Direct symm_mem P2P scatter for Ulysses output A2A with inline trailing zero-padding."""
    if heads_first:
        batch, local_heads, s_in, dim = out.shape
    else:
        batch, s_in, local_heads, dim = out.shape
    eff_full_heads = full_heads if full_heads > 0 else (local_heads * world_size)
    if batch == 0 or local_rows == 0:
        return out.new_empty((batch, local_rows, eff_full_heads, dim))

    rank_offsets_i32: Optional[torch.Tensor] = None
    if rank_offsets is not None:
        if rank_offsets.ndim != 1 or rank_offsets.numel() != world_size + 1:
            raise ValueError(
                f"Expected rank_offsets shape ({world_size + 1},), got {tuple(rank_offsets.shape)}."
            )
        rank_offsets_i32 = rank_offsets.to(device=out.device, dtype=torch.int32).contiguous()
        eff_max_rows = (
            int(max_rows)
            if max_rows > 0
            else int((rank_offsets_i32[1:] - rank_offsets_i32[:-1]).max().item())
        )
    else:
        eff_max_rows = int(local_rows)

    n_elems = batch * local_rows * eff_full_heads * dim
    req_out_bytes = batch * max(int(local_rows), eff_max_rows) * eff_full_heads * dim * 2
    req_qkv_bytes = max(
        req_out_bytes * 3,
        3
        * batch
        * max(local_heads, eff_full_heads // world_size + 1)
        * max(s_in, eff_max_rows * world_size)
        * dim
        * 2,
    )
    ws = _get_workspace(
        group_name, out.device, req_qkv_bytes=req_qkv_bytes, req_out_bytes=req_out_bytes
    )
    if (
        ws is None
        or (not _TRITON_AVAILABLE and not ulysses_p2p_out_cute_available())
        or ws.world_size != world_size
        or req_out_bytes > ws.out_slot_bytes
        or dim != 128
    ):
        return _fallback_out(
            out,
            group_name,
            heads_first,
            local_rows,
            world_size,
            head_offset=head_offset,
            full_heads=eff_full_heads,
            rank_offsets=rank_offsets_i32,
        )

    eff_head_offset = head_offset if head_offset >= 0 else (ws.rank * local_heads)
    slot, peer_ptrs, elem_offset = ws.next_out_slot()
    _launch_out_scatter_kernel(
        out,
        ws,
        peer_ptrs,
        heads_first,
        local_rows,
        world_size,
        head_offset=eff_head_offset,
        full_heads=eff_full_heads,
        rank_offsets=rank_offsets_i32,
        max_rows=eff_max_rows,
    )
    ws.handle.barrier(channel=2 + slot, timeout_ms=_DEFAULT_TIMEOUT_MS)
    recv = ws.out_local_bf16[elem_offset : elem_offset + n_elems]
    return recv.view(batch, local_rows, eff_full_heads, dim)


@h3_ulysses_p2p_out.register_fake
def _(
    out: torch.Tensor,
    group_name: str,
    heads_first: bool,
    local_rows: int,
    world_size: int,
    head_offset: int = -1,
    full_heads: int = 0,
    rank_offsets: Optional[torch.Tensor] = None,
    max_rows: int = 0,
) -> torch.Tensor:
    if heads_first:
        batch, local_heads, _, dim = out.shape
    else:
        batch, _, local_heads, dim = out.shape
    eff_full_heads = full_heads if full_heads > 0 else (local_heads * world_size)
    return out.new_empty((batch, local_rows, eff_full_heads, dim))

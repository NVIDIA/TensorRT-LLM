# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._utils import mpi_disabled, prefer_pinned
from tensorrt_llm.logger import logger

from ..kernels.qkv_qk_rope_cute import (
    HALF_HD,
    HALF_HEADS,
    HEAD_DIM,
    NUM_HEADS,
    TILE_M,
    qkv_qk_rope_cute,
    qkv_qk_rope_u2_cute_available,
    qkv_qk_rope_u2_half_cute_available,
    qkv_qk_rope_u2_half_norm_cute_available,
    qkv_qk_rope_u2_peer_first_available,
    qkv_qk_rope_u2_peer_first_norm_available,
    run_u2_half_into,
    run_u2_half_norm_into,
    run_u2_into,
    run_u2_peer_first_into,
    run_u2_peer_first_norm_into,
)
from ..kernels.u2_comm_sync_cute import (
    compute_slab_edges,
    next_seq_s32,
    put_slab_signal_i32,
    run_sm_p2p_copy_norm_512b,
    u2_comm_sync_cute_available,
)

_ALIGN = 256
_TIMEOUT_MS = 600_000
_SIGNAL_BYTES = 4
_MIN_CHANNELS = 4  # channels 0/1: QKV ping-pong, channels 2/3: Out ping-pong
_MIN_CE_OUT_BYTES = 256 * 1024  # skip tiny refiner calls; engage smoke (924 KiB) and DiT (135 MiB)
_QKV_OVERLAP_MIN_M = 2 * TILE_M  # require >= 2 full 2-CTA M-tiles (512 rows) for M-split pipeline
_QKV_3CHUNK_MIN_M = 16384  # asymmetric 3-chunk M-split threshold (stock fallback mode)
_QKV_3CHUNK_C0 = 12800  # 50 * TILE_M (256): DMA hidden behind chunk 1 compute
_QKV_3CHUNK_C1 = 4352  # 17 * TILE_M (256): DMA hidden behind chunk 2 compute
_QKV_2CHUNK_C0 = 15360  # 60 * TILE_M (256): tuned 2-chunk M-split ablation

# 512 B per rank: [2 (Q, K), 64 stride] FP32 (256-byte aligned; supports 1..56 heads/rank).
_NORM_STRIDE = 64
_NORM_RANK_BYTES = 2 * _NORM_STRIDE * 4
_NORM_SLOT_BYTES = ((2 * _NORM_RANK_BYTES + _ALIGN - 1) // _ALIGN) * _ALIGN
# Dedicated 4 KiB symm_mem buffer for ping-pong norm slots so local_norm_pair_f32 and qkv_full
# have strictly disjoint UntypedStorage backing (required by torch.compile custom-op aliasing check).
# Byte layout of _norm_symm_buf (4096 B, 256B-aligned regions):
#   [0    .. 2047] : qk_max ping-pong norm slots 0 & 1 (2 x 1024 B)
#   [2048 .. 2303] : 4-channel %globaltimer telemetry ring:
#                    int64[4 (slots), 4 (ch: 0=bar_wait, 1=ws_wait, 2=seg_a, 3=seg_b), 2 (ranks)] = 256 B
#   [2304 .. 2559] : reserved (256 B)
#   [2560 .. 2591] : per-step %globaltimer scratch (int64[4] = 32 B: t0, last_bar_e, last_ws_e, pad)
#   [3072 .. 3199] : local-first 3-slab monotonic int32 signals (2 ping-pong slots x 64 B stride = 128 B)
_NORM_SYMM_BYTES = max(4096, 2 * _NORM_SLOT_BYTES)
_TELEM_RING_SLOTS = 4
_TELEM_NUM_CHANNELS = 4  # 0=bar_wait, 1=ws_wait, 2=seg_a, 3=seg_b
_TELEM_WAIT_OFFSET = 2048
_TELEM_WAIT_BYTES = _TELEM_RING_SLOTS * _TELEM_NUM_CHANNELS * 2 * 8  # 256 B (ends at 2304)
_TELEM_SCRATCH_OFFSET = 2560
_TELEM_SCRATCH_BYTES = 4 * 8  # 32 B
_SLAB_SIG_OFFSET = 3072
_SLAB_SIG_SLOT_STRIDE_BYTES = (
    64  # 1 cacheline per ping-pong slot (16 int32s; first 4 used as int32[4])
)
_SLAB_SIG_BYTES = 2 * _SLAB_SIG_SLOT_STRIDE_BYTES  # 128 B (ends at 3200 <= 4096)

_TRITON_TELEM_AVAILABLE = False
try:
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["ring_slot", "rank"])
    def _triton_telem_pre_barrier(scratch_ptr, acc_ptr, ring_slot, rank):
        """Record barrier start ``t0`` and close prior Segment-A interval ``t0 - last_ws_end``."""
        idx = tl.arange(0, 1)
        dummy = tl.zeros([1], dtype=tl.int32)
        t0 = tl.inline_asm_elementwise(
            asm="{\n.reg .u32 _u;\nmov.u32 _u, $1;\nmov.u64 $0, %globaltimer;\n}",
            constraints="=l,r",
            args=[dummy],
            dtype=tl.uint64,
            is_pure=False,
            pack=1,
        ).to(tl.int64)
        tl.store(scratch_ptr + idx, t0)
        last_bar_e = tl.load(scratch_ptr + 1 + idx)
        last_ws_e = tl.load(scratch_ptr + 2 + idx)
        prev_e = tl.where(last_ws_e > 0, last_ws_e, last_bar_e)
        has_prev = prev_e > 0
        dt_a = tl.where(has_prev, tl.maximum(t0 - prev_e, 0), 0)
        # ch=2 (seg_a): offset = ((ring_slot * 4 + 2) * 2 + rank)
        off_a = (ring_slot * 8 + 4 + rank) + idx
        prev_a = tl.load(acc_ptr + off_a)
        tl.store(acc_ptr + off_a, prev_a + dt_a)
        zero64 = tl.zeros([1], dtype=tl.int64)
        tl.store(scratch_ptr + 1 + idx, zero64)
        tl.store(scratch_ptr + 2 + idx, zero64)

    @triton.jit(do_not_specialize=["ring_slot", "rank"])
    def _triton_telem_post_barrier(scratch_ptr, acc_ptr, ring_slot, rank):
        """Accumulate barrier wait ``t1 - t0`` (ch=0) and record ``last_bar_end = t1``."""
        idx = tl.arange(0, 1)
        t0 = tl.load(scratch_ptr + idx)
        dummy = tl.zeros([1], dtype=tl.int32)
        t1 = tl.inline_asm_elementwise(
            asm="{\n.reg .u32 _u;\nmov.u32 _u, $1;\nmov.u64 $0, %globaltimer;\n}",
            constraints="=l,r",
            args=[dummy],
            dtype=tl.uint64,
            is_pure=False,
            pack=1,
        ).to(tl.int64)
        dt = tl.maximum(t1 - t0, 0)
        # ch=0 (bar_wait): offset = (ring_slot * 8 + 0 + rank)
        off = (ring_slot * 8 + rank) + idx
        prev = tl.load(acc_ptr + off)
        tl.store(acc_ptr + off, prev + dt)
        tl.store(scratch_ptr + 1 + idx, t1)

    @triton.jit(do_not_specialize=["ring_slot", "next_zero_slot", "rank"])
    def _triton_publish_4ch_and_zero_next(
        local_acc_ptr, peer_acc_ptr, scratch_ptr, ring_slot, next_zero_slot, rank
    ):
        """Mirror all 4 channels for ``rank`` to peer SymmMem, zero ``next_zero_slot`` and scratch."""
        idx = tl.arange(0, 1)
        z = tl.zeros([1], dtype=tl.int64)
        base_self = ring_slot * 8 + rank
        base_next = next_zero_slot * 8
        for ch in tl.static_range(4):
            off_s = base_self + ch * 2 + idx
            val = tl.load(local_acc_ptr + off_s)
            tl.store(peer_acc_ptr + off_s, val)
            tl.store(local_acc_ptr + base_next + ch * 2 + idx, z)
            tl.store(local_acc_ptr + base_next + ch * 2 + 1 + idx, z)
        for s_i in tl.static_range(4):
            tl.store(scratch_ptr + s_i + idx, z)

    _TRITON_TELEM_AVAILABLE = True
except Exception:  # noqa: BLE001
    _TRITON_TELEM_AVAILABLE = False

# Verified GB200 defaults:
# - Single-launch direct-peer NVLink TMA S2G for QKV+RoPE+Norm
# - Decoupled receiver-ready out-signal (put_signal on ce_stream + wait_signal on compute_stream)
#   avoids CE-stream barrier SM-spin preemption (+40.84 us) AND avoids forcing the faster rank to
#   wait for the slower rank's local split-K GEMM before starting addmm/FFN.
# - Async Copy-Engine cudaMemsetAsync for ping-pong qk_max norm buffers eliminates all 4,802
#   FillFunctor<float> .zero_() SM kernel launches on compute_stream per request.
_U2_QKV_MODE = os.environ.get("H3_U2_QKV_MODE", "direct_peer_tma").strip().lower()
_U2_BARRIER_ON_CE = os.environ.get("H3_U2_BARRIER_ON_CE", "0").strip() != "0"
_U2_DECOUPLED_OUT_SIGNAL = (
    os.environ.get(
        "TRTLLM_H3_U2_DECOUPLED_OUT_SIGNAL",
        os.environ.get("H3_U2_DECOUPLED_OUT_SIGNAL", "1"),
    ).strip()
    != "0"
)
_U2_ASYNC_NORM_ZERO = (
    os.environ.get(
        "TRTLLM_H3_U2_ASYNC_NORM_ZERO",
        os.environ.get("H3_U2_ASYNC_NORM_ZERO", "1"),
    ).strip()
    != "0"
)
_U2_SM_P2P_NORM_COPY = (
    os.environ.get(
        "TRTLLM_H3_U2_SM_P2P_NORM_COPY",
        os.environ.get("H3_U2_SM_P2P_NORM_COPY", "1"),
    ).strip()
    != "0"
)
_U2_FULLK_LOCAL_FIRST = (
    os.environ.get(
        "TRTLLM_H3_U2_FULLK_LOCAL_FIRST",
        os.environ.get("H3_U2_FULLK_LOCAL_FIRST", "1"),
    ).strip()
    != "0"
)

try:
    from cuda.bindings import runtime as _cudart_runtime

    _CUDART_MEMSET_ASYNC = getattr(_cudart_runtime, "cudaMemsetAsync", None)
except Exception:  # noqa: BLE001
    _CUDART_MEMSET_ASYNC = None


def _try_cudart_memset_zero_async(tensor: torch.Tensor, stream: torch.cuda.Stream) -> bool:
    """Issue native Copy-Engine ``cudaMemsetAsync(ptr, 0, nbytes, stream)``; return False if unavailable."""
    if _CUDART_MEMSET_ASYNC is None:
        return False
    try:
        res = _CUDART_MEMSET_ASYNC(
            int(tensor.data_ptr()),
            0,
            int(tensor.nbytes),
            int(stream.cuda_stream),
        )
        err = res[0] if isinstance(res, tuple) else res
        return int(err) == 0
    except Exception:  # noqa: BLE001
        return False


def get_u2_out_sync_mode() -> str:
    """Return active U2 output sync mode: ``decoupled_signal|ce_barrier|post_gemm_barrier``."""
    if _U2_DECOUPLED_OUT_SIGNAL:
        return "decoupled_signal"
    if _U2_BARRIER_ON_CE:
        return "ce_barrier"
    return "post_gemm_barrier"


def set_u2_out_sync_mode(mode: str) -> str:
    """Switch U2 output sync mode at runtime."""
    global _U2_DECOUPLED_OUT_SIGNAL, _U2_BARRIER_ON_CE
    m = mode.strip().lower()
    if m in ("decoupled_signal", "decoupled", "signal"):
        _U2_DECOUPLED_OUT_SIGNAL = True
        _U2_BARRIER_ON_CE = False
    elif m in ("post_gemm_barrier", "compute_barrier", "barrier"):
        _U2_DECOUPLED_OUT_SIGNAL = False
        _U2_BARRIER_ON_CE = False
    elif m in ("ce_barrier", "copy_barrier"):
        _U2_DECOUPLED_OUT_SIGNAL = False
        _U2_BARRIER_ON_CE = True
    else:
        raise ValueError(
            f"Unknown u2_out sync mode {mode!r}; expected decoupled_signal|post_gemm_barrier|ce_barrier."
        )
    return get_u2_out_sync_mode()


def get_u2_async_norm_zero() -> bool:
    """Return whether async CE ``qk_max`` norm zeroing is currently enabled."""
    return bool(_U2_ASYNC_NORM_ZERO)


def set_u2_async_norm_zero(enabled: bool) -> bool:
    """Toggle async CE ``qk_max`` norm zeroing at runtime."""
    global _U2_ASYNC_NORM_ZERO
    _U2_ASYNC_NORM_ZERO = bool(enabled)
    return _U2_ASYNC_NORM_ZERO


def get_u2_sm_p2p_norm_copy() -> bool:
    """Return whether 1-CTA SM P2P 512 B norm copy+zero (Fix C) is currently enabled."""
    return bool(_U2_SM_P2P_NORM_COPY)


def set_u2_sm_p2p_norm_copy(enabled: bool) -> bool:
    """Toggle 1-CTA SM P2P 512 B norm copy+zero at runtime."""
    global _U2_SM_P2P_NORM_COPY
    _U2_SM_P2P_NORM_COPY = bool(enabled)
    return _U2_SM_P2P_NORM_COPY


def get_u2_fullk_local_first() -> bool:
    """Return whether single-launch local-first 3-slab FullK (``lf3``) is currently enabled."""
    return bool(_U2_FULLK_LOCAL_FIRST)


def set_u2_fullk_local_first(enabled: bool) -> bool:
    """Toggle single-launch local-first 3-slab FullK at runtime."""
    global _U2_FULLK_LOCAL_FIRST
    _U2_FULLK_LOCAL_FIRST = bool(enabled)
    return _U2_FULLK_LOCAL_FIRST


_ULYSSES_PROCESS_GROUPS: dict[str, dist.ProcessGroup] = {}
_U2_CE_POOLS: dict[tuple[str, int], _Ulysses2CePool] = {}


def register_ulysses_group(group: dist.ProcessGroup) -> str:
    """Register ``group`` by name for compile-safe opaque custom ops."""
    name = group.group_name
    _ULYSSES_PROCESS_GROUPS[name] = group
    return name


def _resolve_ulysses_pg(group_name: str) -> dist.ProcessGroup:
    pg = _ULYSSES_PROCESS_GROUPS.get(group_name)
    if pg is not None:
        return pg
    return dist.distributed_c10d._resolve_process_group(group_name)


def _align_up(value: int, align: int = _ALIGN) -> int:
    return ((value + align - 1) // align) * align


# Row-bucketed pool capacity avoids repeated ~40 ms cuMulticastBindMem / symm_mem.rendezvous
# stalls across monotonically growing cold prompts (e.g. warmup S=37757 -> VGX 37886..37912
# all fit inside the single >=20480-row (140+ MiB/slice) bucket allocated once on warmup,
# for both symmetric 28/28 and asymmetric head/token splits such as 29/27 or 30/26).
_ROW_BYTES = HALF_HD * 2
_SMALL_BUCKET_BYTES = 256 * _ROW_BYTES  # 1.75 MiB (keeps smoke/unit tests lightweight)
_LARGE_BUCKET_BYTES = 2048 * _ROW_BYTES  # 14.0 MiB (exact multiple of 2 MiB & _ALIGN=256)
_LARGE_HEADROOM_BYTES = (
    2 * _SMALL_BUCKET_BYTES
)  # 3.5 MiB (512 sym-rows) margin against bucket edges


def _bucket_slice_bytes(req_bytes: int, prev_cap: int = 0) -> int:
    """Round requested slice bytes up to a clean 2048-row / geometric capacity bucket."""
    target = max(int(req_bytes), _ALIGN)
    if prev_cap > 0 and target > prev_cap:
        target = max(target, prev_cap + (prev_cap >> 2))
    if target >= _LARGE_BUCKET_BYTES:
        return _align_up(target + _LARGE_HEADROOM_BYTES, _LARGE_BUCKET_BYTES)
    return _align_up(target, _SMALL_BUCKET_BYTES)


def prune_split_out_weights(
    weights: list[torch.Tensor] | tuple[torch.Tensor, ...],
    *,
    keep_split_heads: set[int] | frozenset[int] | tuple[int, ...] = (),
) -> int:
    """No-op compatibility hook retained for callers pruning split-K ``to_out`` caches."""
    del weights, keep_split_heads
    return 0


def _resolve_u2_qkv_chunks(seq_len: int, *, mode: str = "stock_3chunk") -> tuple[int, ...]:
    """Choose 256-aligned M-row splits for M-split QKV+CE overlap modes."""
    if seq_len < _QKV_OVERLAP_MIN_M:
        return (seq_len,)
    if mode == "msplit_2chunk":
        if seq_len >= _QKV_3CHUNK_MIN_M and seq_len > _QKV_2CHUNK_C0:
            return (_QKV_2CHUNK_C0, seq_len - _QKV_2CHUNK_C0)
        c0 = ((int(seq_len * 0.80) + TILE_M - 1) // TILE_M) * TILE_M
        if c0 >= seq_len:
            c0 = (seq_len // TILE_M) * TILE_M
        c1 = seq_len - c0
        if c0 > 0 and c1 > 0:
            return (c0, c1)
        return (seq_len,)
    if seq_len >= _QKV_3CHUNK_MIN_M:
        if seq_len > _QKV_3CHUNK_C0 + _QKV_3CHUNK_C1:
            return (_QKV_3CHUNK_C0, _QKV_3CHUNK_C1, seq_len - _QKV_3CHUNK_C0 - _QKV_3CHUNK_C1)
        c0 = ((int(seq_len * 0.68) + TILE_M - 1) // TILE_M) * TILE_M
        c1 = ((int(seq_len * 0.23) + TILE_M - 1) // TILE_M) * TILE_M
        c2 = seq_len - c0 - c1
        if c0 > 0 and c1 > 0 and c2 > 0:
            return (c0, c1, c2)
    m0 = ((seq_len // 2 + TILE_M - 1) // TILE_M) * TILE_M
    if m0 >= seq_len:
        m0 = (seq_len // TILE_M) * TILE_M
    m1 = seq_len - m0
    if m0 > 0 and m1 > 0:
        return (m0, m1)
    return (seq_len,)


def _agree(
    group: dist.ProcessGroup,
    ok: bool,
    reason: str,
    *,
    same: tuple[str, int] | None = None,
) -> tuple[bool, str]:
    verdicts: list[tuple[bool, str, int | None] | None] = [None] * dist.get_world_size(group)
    dist.all_gather_object(
        verdicts, (bool(ok), reason, same[1] if same is not None else None), group=group
    )
    failures = [
        f"rank {r}: {entry[1]}"
        for r, entry in enumerate(verdicts)
        if entry is not None and not entry[0]
    ]
    if not failures and same is not None:
        values = [entry[2] for entry in verdicts if entry is not None]
        if len(set(values)) > 1:
            failures = [f"ranks differ on {same[0]}: {values}"]
    return (True, "") if not failures else (False, "; ".join(failures))


def _peer_atomics_error(group: dist.ProcessGroup, device: torch.device) -> str:
    """Verify both ranks are distinct locally visible GPUs supporting native peer atomics."""
    world_size = dist.get_world_size(group)
    members: list[str] = [""] * world_size
    try:
        uuid = str(torch.cuda.get_device_properties(device).uuid)
    except (AttributeError, RuntimeError):
        uuid = ""
    dist.all_gather_object(members, uuid, group=group)
    if not all(members) or len(set(members)) != len(members):
        return "group does not identify distinct CUDA devices"
    try:
        from cuda.bindings import runtime as cudart

        visible = {
            str(torch.cuda.get_device_properties(i).uuid): i
            for i in range(torch.cuda.device_count())
        }
        src = torch.cuda.current_device()
        for rank, peer_uuid in enumerate(members):
            dst = visible.get(peer_uuid)
            if dst is None:
                return f"rank {rank} GPU not visible locally; CE requires single-node P2P"
            if src != dst:
                err, supported = cudart.cudaDeviceGetP2PAttribute(
                    cudart.cudaDeviceP2PAttr.cudaDevP2PAttrNativeAtomicSupported, src, dst
                )
                if int(err) != 0 or not supported:
                    return f"native peer atomics unavailable to rank {rank}"
    except (ImportError, AttributeError, RuntimeError, ValueError) as exc:
        return f"cannot query native peer atomics: {exc}"
    return ""


def _local_preconditions(group: dist.ProcessGroup, device: torch.device) -> list[str]:
    reasons: list[str] = []
    if not mpi_disabled():
        reasons.append("torch distributed mode required (TLLM_DISABLE_MPI=1)")
    if dist.get_world_size(group) != 2:
        reasons.append(f"world_size={dist.get_world_size(group)} != 2")
    if device.type != "cuda" or not torch.cuda.is_available():
        reasons.append(f"device {device} is not CUDA")
    else:
        current = torch.cuda.current_device()
        idx = current if device.index is None else device.index
        if idx != current:
            reasons.append(f"device {device} is not current CUDA device cuda:{current}")
    try:
        import torch.distributed._symmetric_memory as symm_mem

        if device.type == "cuda" and torch.cuda.is_available():
            backend = symm_mem.get_backend(device)
            if backend != "CUDA":
                reasons.append(f"symmetric-memory backend is {backend!r}, need CUDA")
    except ImportError as exc:
        reasons.append(f"torch.distributed._symmetric_memory unavailable ({exc})")
    pg_nccl = getattr(dist, "ProcessGroupNCCL", None)
    if pg_nccl is None:
        reasons.append("ProcessGroupNCCL unavailable")
    else:
        try:
            pg_backend = group._get_backend(device)
            if not isinstance(pg_backend, pg_nccl):
                reasons.append(
                    f"group backend is {type(pg_backend).__name__}, need ProcessGroupNCCL"
                )
        except RuntimeError as exc:
            reasons.append(f"group has no backend for {device}: {exc}")
    return reasons


class _Ulysses2CePool:
    """Single-node 2-rank symmetric-memory pool for pipelined Copy-Engine Ulysses A2A.

    Layout of the main symmetric block (identical on both ranks, 256-byte aligned):
      - QKV ping-pong slots ``0, 1``: each holds ``3`` contiguous ``[2*M, H/2, D]`` BF16 tensors.
      - Out ping-pong slots ``0, 1``: each holds ``1`` contiguous ``[M, H/2, D]`` receive slice.

    Separate fixed-size symmetric block (``_norm_symm_buf``, 4 KiB, strictly disjoint storage so
    ``u2_qkv_qk_norm_rope_ce_with_norm`` returns ``(qkv_full, local_norm_pair_f32)`` with zero
    storage aliasing under ``torch.compile``):
      - Norm ping-pong slots ``0, 1``: each holds ``[2 (src_rank), 2 (Q/K), 28]`` FP32 squared-norm
        maxes (512 B/slot, 256B aligned; rank 0 slice at +0 B, rank 1 slice at +224 B).
    Channels ``0, 1`` fence QKV+Norm slots ``0, 1``; channels ``2, 3`` fence Out slots ``0, 1``.
    """

    def __init__(self, group: dist.ProcessGroup, device: torch.device) -> None:
        self.group = group
        self.group_name = group.group_name
        self.rank = dist.get_rank(group)
        self.peer = 1 - self.rank
        self.device = torch.device(device)
        self.timeout_ms = _TIMEOUT_MS

        self._declined = False
        self._probed = False
        self._generation = 0

        self._buf: torch.Tensor | None = None
        self._handle = None
        self._peer_buf: torch.Tensor | None = None
        self._send_buf: torch.Tensor | None = None
        self._norm_symm_buf: torch.Tensor | None = None
        self._slab_sig_seq: int = 0
        self._norm_symm_hdl = None
        self._norm_peer_buf: torch.Tensor | None = None

        self._cap_slice_bytes = 0
        self._qkv_tensor_stride = 0
        self._qkv_slot_bytes = 0
        self._out_base = 0
        self._out_slot_bytes = 0
        self._qkv_slot = 0
        self._out_slot = 0

        self.ce_stream = torch.cuda.Stream(device=self.device, priority=-1)
        self.ev_qkv_ready = tuple(torch.cuda.Event() for _ in range(3))
        self.ev_qkv_done = torch.cuda.Event()
        self.ev_out_ready = (torch.cuda.Event(), torch.cuda.Event())
        self.ev_out_done = torch.cuda.Event()
        self.ev_out_slab_done = (
            (torch.cuda.Event(), torch.cuda.Event()),
            (torch.cuda.Event(), torch.cuda.Event()),
        )
        self.ev_send_norm_copied = (torch.cuda.Event(), torch.cuda.Event())
        self.ev_send_norm_zero_done = (torch.cuda.Event(), torch.cuda.Event())
        self.ev_local_norm_zero_done = (torch.cuda.Event(), torch.cuda.Event())

        self._supports_decoupled_signal = False
        self._num_channels = 0
        self._use_cudart_memset = False
        self._send_norm_dirty = [False, False]
        self._send_norm_zero_pending = [False, False]
        self._local_norm_self_dirty = [False, False]
        self._local_norm_zero_pending = [False, False]
        self._last_norm_slot = -1

        # Zero-bubble %globaltimer wait-time telemetry ring (backed by _norm_symm_buf[2048:])
        self._wait_telem_active = False
        self._wait_telem_step = -1
        self._wait_telem_ring_slot = 0
        self._wait_telem_need_d2h_prev = False
        self._wait_telem_prev_slot = -1
        self._host_wait_telem: torch.Tensor | None = None
        self._ev_wait_telem_d2h = tuple(torch.cuda.Event() for _ in range(_TELEM_RING_SLOTS))
        self._wait_telem_d2h_recorded = [False] * _TELEM_RING_SLOTS
        self._wait_telem_sample_seq = 0
        self._wait_telem_last_sampled_step = -1
        self._wait_telem_last_sampled_slot = -1
        self._wait_telem_slot_for_step: dict[int, int] = {}
        self._wait_telem_warmed = False

    @property
    def supports_decoupled_signal(self) -> bool:
        return self._supports_decoupled_signal

    @property
    def num_channels(self) -> int:
        return self._num_channels

    def _reset_norm_zero_state(self) -> None:
        self._send_norm_dirty = [False, False]
        self._send_norm_zero_pending = [False, False]
        self._local_norm_self_dirty = [False, False]
        self._local_norm_zero_pending = [False, False]
        self._last_norm_slot = -1

    def _drop_buffers(self, *, drop_norm: bool = False) -> None:
        self._peer_buf = None
        self._handle = None
        self._buf = None
        self._send_buf = None
        self._supports_decoupled_signal = False
        self._num_channels = 0
        if drop_norm:
            self._norm_peer_buf = None
            self._norm_symm_hdl = None
            self._norm_symm_buf = None
            self._use_cudart_memset = False
            self._slab_sig_seq = 0
        self._reset_norm_zero_state()
        self._cap_slice_bytes = 0
        self._qkv_tensor_stride = 0
        self._qkv_slot_bytes = 0
        self._out_base = 0
        self._out_slot_bytes = 0

    def ensure_capacity(self, slice_bytes: int) -> bool:
        """Collectively ensure the pool holds slices up to ``slice_bytes`` bytes (grow-only)."""
        if self._declined:
            return False
        if (
            self._handle is not None
            and self._norm_symm_hdl is not None
            and slice_bytes <= self._cap_slice_bytes
        ):
            return True
        if torch.cuda.is_current_stream_capturing():
            return False

        with torch.inference_mode(False), torch.no_grad():
            if not self._probed:
                reasons = _local_preconditions(self.group, self.device)
                ok, why = _agree(self.group, not reasons, "; ".join(reasons))
                if ok:
                    atomics_err = _peer_atomics_error(self.group, self.device)
                    ok, why = _agree(self.group, not atomics_err, atomics_err)
                self._probed = True
                if not ok:
                    self._declined = True
                    logger.warning(
                        f"H3 Ulysses-2 CE transport disabled for {self.group_name} ({why}); "
                        "falling back to NCCL."
                    )
                    return False

            req_list: list[int | None] = [None, None]
            dist.all_gather_object(req_list, int(slice_bytes), group=self.group)
            req_max = max(max(int(x) for x in req_list if x is not None), _ALIGN)
            aligned_slice = _bucket_slice_bytes(req_max, self._cap_slice_bytes)

            if self._handle is not None:
                if req_max <= self._cap_slice_bytes and self._norm_symm_hdl is not None:
                    return True
                torch.cuda.synchronize(self.device)
                dist.barrier(group=self.group)
                self._drop_buffers(drop_norm=False)
                dist.barrier(group=self.group)

            return self._allocate(aligned_slice)

    def _ensure_norm_symm(self, symm_mem) -> bool:
        """Allocate dedicated fixed-size 4 KiB symm_mem buffer for ping-pong norm slots once."""
        if self._norm_symm_hdl is not None:
            return True

        norm_buf = None
        detail = ""
        try:
            norm_buf = symm_mem.empty(_NORM_SYMM_BYTES, dtype=torch.uint8, device=self.device)
        except Exception as exc:  # noqa: BLE001
            detail = f"norm symm_mem.empty({_NORM_SYMM_BYTES}) failed: {type(exc).__name__}: {exc}"
        ok, why = _agree(self.group, not detail, detail)
        if not ok:
            del norm_buf
            dist.barrier(group=self.group)
            logger.warning(
                f"H3 Ulysses-2 CE norm pool alloc declined ({why}); falling back to NCCL."
            )
            return False

        norm_hdl = None
        norm_offset = 0
        detail = ""
        try:
            norm_hdl = symm_mem.rendezvous(norm_buf, self.group)
            norm_offset = int(norm_hdl.offset)
            if norm_hdl.world_size != 2 or norm_hdl.rank != self.rank:
                detail = f"unexpected norm handle rank {norm_hdl.rank}/{norm_hdl.world_size}"
            elif norm_offset < 0 or (norm_offset % 32) != 0 or (norm_buf.data_ptr() & 31) != 0:
                detail = f"unaligned norm symm_mem base offset {norm_offset}"
            elif norm_offset + _NORM_SYMM_BYTES > int(norm_hdl.buffer_size):
                detail = (
                    f"norm symm_mem buffer_size {norm_hdl.buffer_size} < "
                    f"{norm_offset + _NORM_SYMM_BYTES}"
                )
        except Exception as exc:  # noqa: BLE001
            detail = f"norm symm_mem.rendezvous failed: {type(exc).__name__}: {exc}"

        ok, why = _agree(self.group, not detail, detail)
        if not ok:
            del norm_hdl, norm_buf
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.group)
            logger.warning(
                f"H3 Ulysses-2 CE norm rendezvous declined ({why}); falling back to NCCL."
            )
            return False

        assert norm_buf is not None and norm_hdl is not None
        norm_peer_buf = None
        detail = ""
        marker_mine = (self.rank + 1) * 2_000_003 + 7
        marker_peer = (self.peer + 1) * 2_000_003 + 7
        try:
            norm_peer_buf = norm_hdl.get_buffer(
                self.peer, (_NORM_SYMM_BYTES,), torch.uint8, norm_offset
            )
            src_marker = torch.tensor([marker_mine], dtype=torch.int64, device=self.device).view(
                torch.uint8
            )
            norm_peer_buf[:8].copy_(src_marker)
            torch.cuda.synchronize(self.device)
        except Exception as exc:  # noqa: BLE001
            detail = f"norm peer CE marker push failed: {type(exc).__name__}: {exc}"
        ok, why = _agree(self.group, not detail, detail)
        if not ok:
            del norm_peer_buf, norm_hdl, norm_buf
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.group)
            logger.warning(
                f"H3 Ulysses-2 CE norm peer check declined ({why}); falling back to NCCL."
            )
            return False

        dist.barrier(group=self.group)
        detail = ""
        try:
            seen = int(norm_buf[:8].view(torch.int64).item())
            if seen != marker_peer:
                detail = f"norm peer marker mismatch: got {seen}, expected {marker_peer}"
        except Exception as exc:  # noqa: BLE001
            detail = f"norm peer marker read failed: {type(exc).__name__}: {exc}"
        ok, why = _agree(self.group, not detail, detail)
        norm_buf.zero_()
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)
        if not ok:
            del norm_peer_buf, norm_hdl, norm_buf
            dist.barrier(group=self.group)
            logger.warning(
                f"H3 Ulysses-2 CE norm addressing check declined ({why}); falling back to NCCL."
            )
            return False

        # Probe native Copy-Engine cudaMemsetAsync once on both symm_mem and local device tensor.
        memset_ok = False
        if _CUDART_MEMSET_ASYNC is not None:
            try:
                norm_probe = norm_buf[:_NORM_RANK_BYTES]
                local_probe = torch.full(
                    (_NORM_RANK_BYTES,), 0x5A, dtype=torch.uint8, device=self.device
                )
                norm_probe.fill_(0x5A)
                torch.cuda.synchronize(self.device)
                ok_symm = _try_cudart_memset_zero_async(norm_probe, self.ce_stream)
                ok_loc = _try_cudart_memset_zero_async(local_probe, self.ce_stream)
                self.ce_stream.synchronize()
                memset_ok = (
                    ok_symm
                    and ok_loc
                    and int(norm_probe.sum().item()) == 0
                    and int(local_probe.sum().item()) == 0
                )
                del local_probe
            except Exception:  # noqa: BLE001
                memset_ok = False
        norm_buf.zero_()
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)

        self._norm_symm_buf = norm_buf
        self._norm_symm_hdl = norm_hdl
        self._norm_peer_buf = norm_peer_buf
        self._use_cudart_memset = memset_ok
        self._slab_sig_seq = 0
        return True

    def _allocate(self, aligned_slice: int) -> bool:
        import torch.distributed._symmetric_memory as symm_mem

        if not self._ensure_norm_symm(symm_mem):
            self._drop_buffers(drop_norm=True)
            self._declined = True
            return False

        tensor_stride = _align_up(2 * aligned_slice, _ALIGN)
        qkv_slot_bytes = 3 * tensor_stride
        out_base = 2 * qkv_slot_bytes
        out_slot_bytes = aligned_slice
        total_symm_bytes = out_base + 2 * out_slot_bytes

        buf = None
        detail = ""
        try:
            buf = symm_mem.empty(total_symm_bytes, dtype=torch.uint8, device=self.device)
        except Exception as exc:  # noqa: BLE001
            detail = f"symm_mem.empty({total_symm_bytes}) failed: {type(exc).__name__}: {exc}"
        ok, why = _agree(self.group, not detail, detail)
        if not ok:
            del buf
            self._drop_buffers(drop_norm=True)
            dist.barrier(group=self.group)
            self._declined = True
            logger.warning(f"H3 Ulysses-2 CE pool alloc declined ({why}); falling back to NCCL.")
            return False

        handle = None
        pad_nbytes = 0
        base_offset = 0
        detail = ""
        try:
            handle = symm_mem.rendezvous(buf, self.group)
            pad_nbytes = int(handle.signal_pad_size)
            base_offset = int(handle.offset)
            channels = pad_nbytes // (_SIGNAL_BYTES * 2)
            assert self._norm_symm_buf is not None
            if handle.world_size != 2 or handle.rank != self.rank:
                detail = f"unexpected handle rank {handle.rank}/{handle.world_size}"
            elif base_offset < 0 or (base_offset % 16) != 0 or (buf.data_ptr() & 15) != 0:
                detail = f"unaligned symm_mem base offset {base_offset}"
            elif base_offset + total_symm_bytes > int(handle.buffer_size):
                detail = (
                    f"symm_mem buffer_size {handle.buffer_size} < {base_offset + total_symm_bytes}"
                )
            elif channels < _MIN_CHANNELS:
                detail = f"signal pad offers {channels} channels, need {_MIN_CHANNELS}"
            elif (
                buf.untyped_storage().data_ptr() == self._norm_symm_buf.untyped_storage().data_ptr()
            ):
                detail = "qkv and norm symm_mem buffers share underlying storage"
            else:
                handle.get_signal_pad(self.rank, (pad_nbytes,), torch.uint8).zero_()
                torch.cuda.synchronize(self.device)
        except Exception as exc:  # noqa: BLE001
            detail = f"symm_mem.rendezvous failed: {type(exc).__name__}: {exc}"

        ok, why = _agree(self.group, not detail, detail, same=("signal_pad_size", pad_nbytes))
        if not ok:
            del handle, buf
            self._drop_buffers(drop_norm=True)
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.group)
            self._declined = True
            logger.warning(f"H3 Ulysses-2 CE rendezvous declined ({why}); falling back to NCCL.")
            return False

        assert buf is not None and handle is not None
        peer_buf = None
        detail = ""
        gen = self._generation + 1
        marker_mine = (self.rank + 1) * 1_000_003 + gen
        marker_peer = (self.peer + 1) * 1_000_003 + gen
        try:
            peer_buf = handle.get_buffer(self.peer, (total_symm_bytes,), torch.uint8, base_offset)
            src_marker = torch.tensor([marker_mine], dtype=torch.int64, device=self.device).view(
                torch.uint8
            )
            peer_buf[:8].copy_(src_marker)
            torch.cuda.synchronize(self.device)
        except Exception as exc:  # noqa: BLE001
            detail = f"peer CE marker push failed: {type(exc).__name__}: {exc}"
        ok, why = _agree(self.group, not detail, detail)
        if not ok:
            del peer_buf, handle, buf
            self._drop_buffers(drop_norm=True)
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.group)
            self._declined = True
            logger.warning(f"H3 Ulysses-2 CE peer check declined ({why}); falling back to NCCL.")
            return False

        dist.barrier(group=self.group)
        detail = ""
        try:
            seen = int(buf[:8].view(torch.int64).item())
            if seen != marker_peer:
                detail = f"peer marker mismatch: got {seen}, expected {marker_peer}"
        except Exception as exc:  # noqa: BLE001
            detail = f"peer marker read failed: {type(exc).__name__}: {exc}"
        ok, why = _agree(self.group, not detail, detail)
        buf[:8].zero_()
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)
        if not ok:
            del peer_buf, handle, buf
            self._drop_buffers(drop_norm=True)
            dist.barrier(group=self.group)
            self._declined = True
            logger.warning(
                f"H3 Ulysses-2 CE addressing check declined ({why}); falling back to NCCL."
            )
            return False

        send_buf = None
        detail = ""
        send_total_bytes = 3 * aligned_slice + 2 * _NORM_RANK_BYTES
        try:
            send_buf = torch.empty((send_total_bytes,), dtype=torch.uint8, device=self.device)
            # Pre-zero ping-pong send_norm[0..1] and norm symm_mem once at alloc/realloc so steady
            # state needs zero synchronous compute-stream .zero_() launches.
            send_buf[3 * aligned_slice :].zero_()
            assert self._norm_symm_buf is not None
            self._norm_symm_buf.zero_()
            torch.cuda.synchronize(self.device)
        except Exception as exc:  # noqa: BLE001
            detail = f"local send buffer alloc failed: {type(exc).__name__}: {exc}"
        ok, why = _agree(self.group, not detail, detail)
        if not ok:
            del send_buf, peer_buf, handle, buf
            self._drop_buffers(drop_norm=True)
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.group)
            self._declined = True
            logger.warning(f"H3 Ulysses-2 CE send alloc declined ({why}); falling back to NCCL.")
            return False

        # Collectively agree on whether handle supports decoupled put_signal / wait_signal.
        sig_local = callable(getattr(handle, "put_signal", None)) and callable(
            getattr(handle, "wait_signal", None)
        )
        sig_ok, _ = _agree(self.group, sig_local, "put_signal/wait_signal unavailable")

        self._buf = buf
        self._handle = handle
        self._peer_buf = peer_buf
        self._send_buf = send_buf
        self._supports_decoupled_signal = sig_ok
        self._num_channels = int(pad_nbytes // (_SIGNAL_BYTES * 2))
        self._reset_norm_zero_state()
        if self._norm_symm_buf is not None:
            self._norm_symm_buf[_SLAB_SIG_OFFSET : _SLAB_SIG_OFFSET + _SLAB_SIG_BYTES].zero_()
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.group)
        self._slab_sig_seq = 0
        self._cap_slice_bytes = aligned_slice
        self._qkv_tensor_stride = tensor_stride
        self._qkv_slot_bytes = qkv_slot_bytes
        self._out_base = out_base
        self._out_slot_bytes = out_slot_bytes
        self._qkv_slot = 0
        self._out_slot = 0
        self._generation = gen
        self.prewarm_wait_telemetry()

        logger.info(
            f"H3 Ulysses-2 CE pool[{self.group_name}]: reserved "
            f"{total_symm_bytes / 2**30:.3f} GiB symm_mem + {_NORM_SYMM_BYTES} B norm symm_mem + "
            f"{send_total_bytes / 2**30:.3f} GiB send scratch per rank "
            f"(slice_cap={aligned_slice} B, channels={pad_nbytes // (_SIGNAL_BYTES * 2)}, "
            f"qkv_mode={_U2_QKV_MODE}, out_sync={get_u2_out_sync_mode()}, "
            f"decoupled_sig_avail={sig_ok}, async_norm_zero={_U2_ASYNC_NORM_ZERO}, "
            f"cudart_memset={self._use_cudart_memset}, sm_p2p_norm={_U2_SM_P2P_NORM_COPY}, "
            f"fullk_lf3={_U2_FULLK_LOCAL_FIRST}, fused_norm_cert=True)."
        )
        return True

    def next_qkv_slot(self) -> int:
        slot = self._qkv_slot
        self._qkv_slot ^= 1
        return slot

    def acquire_qkv_slot(self, slot_override: int | None = None) -> int:
        """Return ``slot_override`` unchanged when provided, otherwise advance ping-pong QKV slot."""
        if slot_override is not None:
            return int(slot_override) & 1
        return self.next_qkv_slot()

    def next_out_slot(self) -> int:
        slot = self._out_slot
        self._out_slot ^= 1
        return slot

    def local_qkv_packed_view(
        self,
        slot: int,
        total_seq_len: int,
        local_heads: int = HALF_HEADS,
    ) -> torch.Tensor:
        """Single contiguous ``[3, total_seq_len, local_heads, HEAD_DIM]`` BF16 view in ``slot``."""
        assert self._buf is not None
        tensor_bytes = total_seq_len * local_heads * HEAD_DIM * 2
        total_bytes = 3 * tensor_bytes
        base = slot * self._qkv_slot_bytes
        return (
            self._buf[base : base + total_bytes]
            .view(torch.bfloat16)
            .view(3, total_seq_len, local_heads, HEAD_DIM)
        )

    def local_send_qkv_u8(
        self,
        local_m: int,
        peer_heads: int = HALF_HEADS,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self._send_buf is not None
        send_bytes = local_m * peer_heads * HEAD_DIM * 2
        s = self._cap_slice_bytes
        return (
            self._send_buf[0:send_bytes],
            self._send_buf[s : s + send_bytes],
            self._send_buf[2 * s : 2 * s + send_bytes],
        )

    def peer_qkv_dst_u8(
        self,
        slot: int,
        total_seq_len: int,
        row_offset: int,
        local_m: int,
        peer_heads: int = HALF_HEADS,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self._peer_buf is not None
        row_bytes = peer_heads * HEAD_DIM * 2
        tensor_bytes = total_seq_len * row_bytes
        send_bytes = local_m * row_bytes
        base = slot * self._qkv_slot_bytes + row_offset * row_bytes
        return (
            self._peer_buf[base : base + send_bytes],
            self._peer_buf[base + tensor_bytes : base + tensor_bytes + send_bytes],
            self._peer_buf[base + 2 * tensor_bytes : base + 2 * tensor_bytes + send_bytes],
        )

    def local_send_norm_u8(self, slot: int = 0) -> torch.Tensor:
        assert self._send_buf is not None
        base = 3 * self._cap_slice_bytes + (slot & 1) * _NORM_RANK_BYTES
        return self._send_buf[base : base + _NORM_RANK_BYTES]

    def local_send_norm_f32(self, slot: int = 0) -> torch.Tensor:
        return self.local_send_norm_u8(slot).view(torch.float32).view(2, _NORM_STRIDE)

    def local_norm_pair_f32(self, slot: int) -> torch.Tensor:
        """Contiguous ``[2 (src_rank), 2 (Q/K), _NORM_STRIDE]`` FP32 view in dedicated norm symm_mem."""
        assert self._norm_symm_buf is not None
        base = slot * _NORM_SLOT_BYTES
        return (
            self._norm_symm_buf[base : base + 2 * _NORM_RANK_BYTES]
            .view(torch.float32)
            .view(2, 2, _NORM_STRIDE)
        )

    def local_norm_self_u8(self, slot: int) -> torch.Tensor:
        """This rank's ``512 B`` raw uint8 slice inside ``slot`` (256B aligned)."""
        assert self._norm_symm_buf is not None
        base = slot * _NORM_SLOT_BYTES + self.rank * _NORM_RANK_BYTES
        return self._norm_symm_buf[base : base + _NORM_RANK_BYTES]

    def local_norm_self_f32(self, slot: int) -> torch.Tensor:
        """This rank's ``[2, _NORM_STRIDE]`` FP32 slice inside ``slot`` (256B aligned)."""
        return self.local_norm_pair_f32(slot)[self.rank]

    def peer_norm_dst_u8(self, slot: int) -> torch.Tensor:
        """Peer destination ``512 B`` slice in peer's dedicated norm symm_mem."""
        assert self._norm_peer_buf is not None
        base = slot * _NORM_SLOT_BYTES + self.rank * _NORM_RANK_BYTES
        return self._norm_peer_buf[base : base + _NORM_RANK_BYTES]

    def _zero_u8_on_stream(self, buf_u8: torch.Tensor, stream: torch.cuda.Stream) -> None:
        """Zero a 512 B norm buffer via native CE ``cudaMemsetAsync`` (or ``zero_()`` fallback)."""
        if self._use_cudart_memset and _try_cudart_memset_zero_async(buf_u8, stream):
            return
        with torch.cuda.stream(stream):
            buf_u8.zero_()

    def prepare_norm_slot_zeroed(self, slot: int, compute_stream: torch.cuda.Stream) -> None:
        """Ensure ``send_norm[slot]`` and ``local_norm_self[slot]`` are zeroed with 0 SM kernels."""
        s = slot & 1
        if self._send_norm_zero_pending[s]:
            compute_stream.wait_event(self.ev_send_norm_zero_done[s])
            self._send_norm_zero_pending[s] = False
        if self._send_norm_dirty[s]:
            self._zero_u8_on_stream(self.local_send_norm_u8(s), compute_stream)
            self._send_norm_dirty[s] = False

        if self._local_norm_zero_pending[s]:
            compute_stream.wait_event(self.ev_local_norm_zero_done[s])
            self._local_norm_zero_pending[s] = False
        if self._local_norm_self_dirty[s]:
            self._zero_u8_on_stream(self.local_norm_self_u8(s), compute_stream)
            self._local_norm_self_dirty[s] = False

    def drain_and_sync_zero_norm_slot(self, slot: int, compute_stream: torch.cuda.Stream) -> None:
        """Legacy synchronous compute-stream ``.zero_()`` path (used when async zeroing is off/capturing)."""
        s = slot & 1
        if self._send_norm_zero_pending[s]:
            compute_stream.wait_event(self.ev_send_norm_zero_done[s])
            self._send_norm_zero_pending[s] = False
        if self._local_norm_zero_pending[s]:
            compute_stream.wait_event(self.ev_local_norm_zero_done[s])
            self._local_norm_zero_pending[s] = False
        self.local_send_norm_f32(s).zero_()
        self.local_norm_self_f32(s).zero_()
        self._send_norm_dirty[s] = True
        self._local_norm_self_dirty[s] = True
        self._last_norm_slot = -1

    def mark_norm_slot_used_and_zero_send(
        self, slot: int, compute_stream: torch.cuda.Stream
    ) -> None:
        """Queue async CE reset of ``send_norm[slot]`` right after ``peer_norm_u8.copy_``."""
        s = slot & 1
        self._local_norm_self_dirty[s] = True
        self._last_norm_slot = s
        self.ev_send_norm_copied[s].record(compute_stream)
        ce = self.ce_stream
        ce.wait_event(self.ev_send_norm_copied[s])
        self._zero_u8_on_stream(self.local_send_norm_u8(s), ce)
        self.ev_send_norm_zero_done[s].record(ce)
        self._send_norm_zero_pending[s] = True
        self._send_norm_dirty[s] = False

    def mark_norm_slot_used_send_already_zeroed(self, slot: int) -> None:
        """Mark ``local_norm_self[slot]`` dirty after SM P2P copy already zeroed ``send_norm[slot]``."""
        s = slot & 1
        self._local_norm_self_dirty[s] = True
        self._last_norm_slot = s
        self._send_norm_dirty[s] = False
        self._send_norm_zero_pending[s] = False

    def next_slab_sig_seq(self) -> int:
        """Advance and return the next signed-32 monotonic slab-arrival sequence number."""
        self._slab_sig_seq = next_seq_s32(self._slab_sig_seq)
        return self._slab_sig_seq

    def local_slab_sig_slot_i32(self, slot: int) -> torch.Tensor:
        """Local ``int32[4]`` slab-arrival signal slice (64B-aligned inside ``_norm_symm_buf``)."""
        assert self._norm_symm_buf is not None
        base = _SLAB_SIG_OFFSET + (slot & 1) * _SLAB_SIG_SLOT_STRIDE_BYTES
        return self._norm_symm_buf[base : base + 16].view(torch.int32)

    def peer_slab_sig_slot_i32(self, slot: int) -> torch.Tensor:
        """Peer ``int32[4]`` slab-arrival signal slice (64B-aligned inside ``_norm_peer_buf``)."""
        assert self._norm_peer_buf is not None
        base = _SLAB_SIG_OFFSET + (slot & 1) * _SLAB_SIG_SLOT_STRIDE_BYTES
        return self._norm_peer_buf[base : base + 16].view(torch.int32)

    def put_slab_signal(self, slot: int, slab_idx: int, seq: int) -> None:
        """Emit a ``st.release.sys.global.u32`` slab signal to peer's signal slot on current stream."""
        put_slab_signal_i32(self.peer_slab_sig_slot_i32(slot), slab_idx, seq)

    def maybe_async_zero_last_local_norm_on_ce(self) -> None:
        """Piggyback 512 B CE reset of ``local_norm_self[last_s]`` during output CE push on ``ce_stream``.

        Must be called on ``self.ce_stream`` AFTER ``ce_stream.wait_event(ev_out_ready[slot])`` so
        ``dit_attn_cute(..., precomputed_qk_max=...)`` on ``compute_stream`` has guaranteed
        completed reading the norm pair.
        """
        last_s = self._last_norm_slot
        if last_s < 0:
            return
        self._last_norm_slot = -1
        if self._local_norm_self_dirty[last_s] and not self._local_norm_zero_pending[last_s]:
            self._zero_u8_on_stream(self.local_norm_self_u8(last_s), self.ce_stream)
            self.ev_local_norm_zero_done[last_s].record(self.ce_stream)
            self._local_norm_zero_pending[last_s] = True
            self._local_norm_self_dirty[last_s] = False

    def local_out_u8(self, slot: int, slice_bytes: int) -> torch.Tensor:
        assert self._buf is not None
        start = self._out_base + slot * self._out_slot_bytes
        return self._buf[start : start + slice_bytes]

    def peer_out_u8(self, slot: int, slice_bytes: int) -> torch.Tensor:
        assert self._peer_buf is not None
        start = self._out_base + slot * self._out_slot_bytes
        return self._peer_buf[start : start + slice_bytes]

    def _local_wait_acc_i64(self) -> torch.Tensor:
        assert self._norm_symm_buf is not None
        return (
            self._norm_symm_buf[_TELEM_WAIT_OFFSET : _TELEM_WAIT_OFFSET + _TELEM_WAIT_BYTES]
            .view(torch.int64)
            .view(_TELEM_RING_SLOTS, _TELEM_NUM_CHANNELS, 2)
        )

    def _peer_wait_acc_i64(self) -> torch.Tensor:
        assert self._norm_peer_buf is not None
        return (
            self._norm_peer_buf[_TELEM_WAIT_OFFSET : _TELEM_WAIT_OFFSET + _TELEM_WAIT_BYTES]
            .view(torch.int64)
            .view(_TELEM_RING_SLOTS, _TELEM_NUM_CHANNELS, 2)
        )

    def _wait_scratch_i64(self) -> torch.Tensor:
        assert self._norm_symm_buf is not None
        return self._norm_symm_buf[
            _TELEM_SCRATCH_OFFSET : _TELEM_SCRATCH_OFFSET + _TELEM_SCRATCH_BYTES
        ].view(torch.int64)

    def prewarm_wait_telemetry(self) -> bool:
        """Pre-compile/load the 3 active Triton ``%globaltimer`` telemetry kernels ONCE each.

        All scalar slot/rank arguments are marked ``do_not_specialize``, so a single pre-warm pass
        eliminates 100% of cold Triton JIT latency across all ring slots and prompts.
        """
        if self._wait_telem_warmed:
            return True
        if (
            not _TRITON_TELEM_AVAILABLE
            or self._norm_symm_buf is None
            or self._norm_peer_buf is None
            or torch.cuda.is_current_stream_capturing()
        ):
            return False
        if self._host_wait_telem is None:
            self._host_wait_telem = torch.zeros(
                (_TELEM_RING_SLOTS, _TELEM_NUM_CHANNELS, 2),
                dtype=torch.int64,
                pin_memory=prefer_pinned(),
            )
        scratch = self._wait_scratch_i64()
        local_acc = self._local_wait_acc_i64().view(-1)
        _triton_telem_pre_barrier[(1,)](scratch, local_acc, 0, self.rank)
        _triton_telem_post_barrier[(1,)](scratch, local_acc, 0, self.rank)
        _triton_publish_4ch_and_zero_next[(1,)](local_acc, local_acc, scratch, 0, 2, self.rank)
        self._norm_symm_buf[_TELEM_WAIT_OFFSET : _TELEM_WAIT_OFFSET + _TELEM_WAIT_BYTES].zero_()
        self._norm_symm_buf[
            _TELEM_SCRATCH_OFFSET : _TELEM_SCRATCH_OFFSET + _TELEM_SCRATCH_BYTES
        ].zero_()
        self._host_wait_telem.zero_()
        torch.cuda.synchronize(self.device)
        self._wait_telem_warmed = True
        return True

    def reset_wait_telemetry(self) -> None:
        """Reset all 4 telemetry ring slots & scratch before starting a new denoising request."""
        self._wait_telem_active = False
        self._wait_telem_step = -1
        self._wait_telem_need_d2h_prev = False
        self._wait_telem_prev_slot = -1
        self._wait_telem_d2h_recorded = [False] * _TELEM_RING_SLOTS
        self._wait_telem_sample_seq = 0
        self._wait_telem_last_sampled_step = -1
        self._wait_telem_last_sampled_slot = -1
        self._wait_telem_slot_for_step.clear()
        if self._norm_symm_buf is not None:
            self._norm_symm_buf[_TELEM_WAIT_OFFSET : _TELEM_WAIT_OFFSET + _TELEM_WAIT_BYTES].zero_()
            self._norm_symm_buf[
                _TELEM_SCRATCH_OFFSET : _TELEM_SCRATCH_OFFSET + _TELEM_SCRATCH_BYTES
            ].zero_()
        if self._host_wait_telem is not None:
            self._host_wait_telem.zero_()

    def begin_step_wait_telemetry(self, step: int, *, sample_wait: bool = True) -> bool:
        """Configure zero-bubble 4-channel GPU ``%globaltimer`` telemetry for ``step``.

        Channels per ``(ring_slot, rank)``:
          - ``0``: ``bar_wait_ns`` (QKV barrier spin wait)
          - ``1``: ``ws_wait_ns``  (Out ``wait_signal`` / Out barrier spin wait)
          - ``2``: ``seg_a_ns``    (pure Segment-A: ``to_out_peer + FFN + next_QKV``)
          - ``3``: ``seg_b_ns``    (pure Segment-B: ``dit_attn + to_out_local``)

        When ``sample_wait`` is False (settled sparse-monitoring mode), Triton timers are skipped
        for all blocks on this step while still enqueuing the non-blocking D2H copy of
        ``step - 1`` right after Block 0's barrier if ``step - 1`` was sampled.
        """
        if (
            not _TRITON_TELEM_AVAILABLE
            or self._norm_symm_buf is None
            or self._norm_peer_buf is None
        ):
            self._wait_telem_active = False
            self._wait_telem_need_d2h_prev = False
            return False
        if self._host_wait_telem is None:
            self._host_wait_telem = torch.zeros(
                (_TELEM_RING_SLOTS, _TELEM_NUM_CHANNELS, 2),
                dtype=torch.int64,
                pin_memory=prefer_pinned(),
            )
        s = int(step)
        self._wait_telem_step = s
        if (
            s > 0
            and self._wait_telem_last_sampled_step == (s - 1)
            and self._wait_telem_last_sampled_slot >= 0
        ):
            self._wait_telem_prev_slot = self._wait_telem_last_sampled_slot
            self._wait_telem_need_d2h_prev = True
        else:
            self._wait_telem_prev_slot = -1
            self._wait_telem_need_d2h_prev = False

        if not sample_wait:
            self._wait_telem_active = False
            return False

        ring_slot = self._wait_telem_sample_seq & (_TELEM_RING_SLOTS - 1)
        self._wait_telem_sample_seq += 1
        self._wait_telem_ring_slot = ring_slot
        self._wait_telem_slot_for_step[s] = ring_slot
        self._wait_telem_d2h_recorded[ring_slot] = False
        self._wait_telem_active = True
        return True

    def end_step_wait_telemetry(self, step: int) -> None:
        """Mirror all 4 channels for ``self.rank`` to peer SymmMem, zero ``(ring+2)&3`` and scratch."""
        if not self._wait_telem_active or not _TRITON_TELEM_AVAILABLE:
            return
        self._wait_telem_active = False
        if self._norm_symm_buf is None or self._norm_peer_buf is None:
            return
        if torch.cuda.is_current_stream_capturing():
            return
        s = int(step)
        ring_slot = self._wait_telem_ring_slot
        next_zero_slot = (ring_slot + 2) & (_TELEM_RING_SLOTS - 1)
        local_acc = self._local_wait_acc_i64().view(-1)
        peer_acc = self._peer_wait_acc_i64().view(-1)
        scratch = self._wait_scratch_i64()
        _triton_publish_4ch_and_zero_next[(1,)](
            local_acc, peer_acc, scratch, ring_slot, next_zero_slot, self.rank
        )
        self._wait_telem_last_sampled_step = s
        self._wait_telem_last_sampled_slot = ring_slot

    def read_lagged_telem_4ch(
        self, step: int, *, lag: int = 2
    ) -> tuple[int, int, int, int, int, int, int, int] | None:
        """Read bit-identical 4-channel telemetry from ``step - lag`` with zero GPU bubble.

        Returns ``(bar_r0, bar_r1, ws_r0, ws_r1, seg_a_r0, seg_a_r1, seg_b_r0, seg_b_r1)`` in ns,
        guaranteed bit-identical across both ranks without any NCCL collective.
        """
        s = int(step)
        if s < int(lag) or self._host_wait_telem is None:
            return None
        obs_slot = self._wait_telem_slot_for_step.pop(s - int(lag), None)
        if obs_slot is None or not self._wait_telem_d2h_recorded[obs_slot]:
            return None
        self._ev_wait_telem_d2h[obs_slot].synchronize()
        blk = self._host_wait_telem[obs_slot]
        return (
            int(blk[0, 0].item()),
            int(blk[0, 1].item()),
            int(blk[1, 0].item()),
            int(blk[1, 1].item()),
            int(blk[2, 0].item()),
            int(blk[2, 1].item()),
            int(blk[3, 0].item()),
            int(blk[3, 1].item()),
        )

    def read_lagged_wait_ns(self, step: int, *, lag: int = 2) -> tuple[int, int] | None:
        """Backward-compatible wrapper returning ``(bar_wait_r0_ns, bar_wait_r1_ns)``."""
        t4 = self.read_lagged_telem_4ch(step, lag=lag)
        if t4 is None:
            return None
        return t4[0], t4[1]

    def _should_time_compute_wait(self) -> bool:
        if (
            not self._wait_telem_active
            or not _TRITON_TELEM_AVAILABLE
            or self._norm_symm_buf is None
            or torch.cuda.is_current_stream_capturing()
        ):
            return False
        cur = torch.cuda.current_stream(self.device)
        return cur.cuda_stream != self.ce_stream.cuda_stream

    def _maybe_enqueue_prev_step_d2h(self) -> None:
        """Right after Step k+1 Block 0's barrier, both ranks' Step k peer writes are globally visible."""
        if not self._wait_telem_need_d2h_prev:
            return
        if torch.cuda.is_current_stream_capturing():
            return
        cur = torch.cuda.current_stream(self.device)
        if cur.cuda_stream == self.ce_stream.cuda_stream:
            return
        prev_slot = self._wait_telem_prev_slot
        self._wait_telem_need_d2h_prev = False
        if prev_slot < 0 or self._host_wait_telem is None or self._norm_symm_buf is None:
            return
        self._host_wait_telem[prev_slot].copy_(
            self._local_wait_acc_i64()[prev_slot], non_blocking=True
        )
        self._ev_wait_telem_d2h[prev_slot].record(cur)
        self._wait_telem_d2h_recorded[prev_slot] = True

    def barrier(self, channel: int) -> None:
        assert self._handle is not None
        is_out_ch = int(channel) >= 2
        if not is_out_ch and self._should_time_compute_wait():
            scratch = self._wait_scratch_i64()
            acc = self._local_wait_acc_i64().view(-1)
            _triton_telem_pre_barrier[(1,)](scratch, acc, self._wait_telem_ring_slot, self.rank)
            self._handle.barrier(channel, self.timeout_ms)
            _triton_telem_post_barrier[(1,)](scratch, acc, self._wait_telem_ring_slot, self.rank)
            self._maybe_enqueue_prev_step_d2h()
            return
        self._handle.barrier(channel, self.timeout_ms)
        if not is_out_ch and self._wait_telem_need_d2h_prev:
            self._maybe_enqueue_prev_step_d2h()

    def put_signal(self, channel: int) -> None:
        """Set receiver-ready flag ``(channel, me -> peer)`` on ``peer``'s signal pad (current stream)."""
        assert self._handle is not None
        self._handle.put_signal(self.peer, channel, self.timeout_ms)

    def wait_signal(self, channel: int, *, record_telem: bool = True) -> None:
        """Wait for receiver-ready flag ``(channel, peer -> me)`` on local signal pad (current stream)."""
        del record_telem
        assert self._handle is not None
        self._handle.wait_signal(self.peer, channel, self.timeout_ms)


def prewarm_u2_wait_telemetry(
    group: dist.ProcessGroup,
    device: torch.device,
    *,
    seq_len: int = 37757,
) -> bool:
    """Ensure the U2 CE pool is allocated and pre-warm the active Triton telemetry kernels."""
    pool = _get_u2_ce_pool(group, device)
    if pool._norm_symm_buf is None or pool._norm_peer_buf is None:
        # Allocate the standard >=20480-row bucket once up front so warmup/prompts never realloc.
        half_hi = (int(seq_len) + 1) // 2
        m_hi = half_hi + 1024
        m_lo = max(1, int(seq_len) - m_hi)
        req_bytes = _required_u2_slice_bytes(m_hi, m_lo, HALF_HEADS)
        if not pool.ensure_capacity(req_bytes):
            return False
    return pool.prewarm_wait_telemetry()


def begin_u2_wait_telemetry(
    group: dist.ProcessGroup, device: torch.device, step: int, *, sample_wait: bool = True
) -> bool:
    """Start zero-bubble 4-channel GPU telemetry accumulation on the U2 CE pool for ``step``."""
    return _get_u2_ce_pool(group, device).begin_step_wait_telemetry(step, sample_wait=sample_wait)


def end_u2_wait_telemetry(group: dist.ProcessGroup, device: torch.device, step: int) -> None:
    """Finalize and publish this rank's 4-channel telemetry accumulation for ``step``."""
    _get_u2_ce_pool(group, device).end_step_wait_telemetry(step)


def read_u2_lagged_wait_ns(
    group: dist.ProcessGroup, device: torch.device, step: int, *, lag: int = 2
) -> tuple[int, int] | None:
    """Read bit-identical ``(bar_wait_r0_ns, bar_wait_r1_ns)`` from ``step - lag``."""
    return _get_u2_ce_pool(group, device).read_lagged_wait_ns(step, lag=lag)


def read_u2_lagged_telem_4ch(
    group: dist.ProcessGroup, device: torch.device, step: int, *, lag: int = 2
) -> tuple[int, int, int, int, int, int, int, int] | None:
    """Read bit-identical 4-channel telemetry ``(bar0, bar1, ws0, ws1, a0, a1, b0, b1)`` in ns."""
    return _get_u2_ce_pool(group, device).read_lagged_telem_4ch(step, lag=lag)


def read_u2_lagged_telem_ns(
    group: dist.ProcessGroup, device: torch.device, step: int, *, lag: int = 2
) -> tuple[int, int, int, int, int, int, int, int] | None:
    """Alias for ``read_u2_lagged_telem_4ch`` used by ``transformer.py``."""
    return _get_u2_ce_pool(group, device).read_lagged_telem_4ch(step, lag=lag)


def reset_u2_wait_telemetry(group: dist.ProcessGroup, device: torch.device) -> None:
    """Clear all telemetry ring slots on the U2 CE pool."""
    _get_u2_ce_pool(group, device).reset_wait_telemetry()


def _get_u2_ce_pool(group: dist.ProcessGroup, device: torch.device) -> _Ulysses2CePool:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (group.group_name, idx)
    pool = _U2_CE_POOLS.get(key)
    if pool is None or pool.group is not group:
        pool = _Ulysses2CePool(group, torch.device("cuda", idx))
        _U2_CE_POOLS[key] = pool
    return pool


def exchange_shards(
    tensor: torch.Tensor, group: dist.ProcessGroup, *, scatter_dim: int, gather_dim: int
) -> torch.Tensor:
    """Split one axis across ranks and concatenate incoming shards along another axis."""
    if not mpi_disabled():
        raise NotImplementedError("H3 Ulysses all-to-all requires torch distributed mode.")
    size = dist.get_world_size(group)
    if size == 1:
        return tensor
    assert tensor.size(scatter_dim) % size == 0
    send = tensor.unflatten(scatter_dim, (size, -1)).movedim(scatter_dim, 0).contiguous()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv.flatten(), send.flatten(), group=group)
    return recv.movedim(0, gather_dim).contiguous().flatten(gather_dim, gather_dim + 1)


def _resolve_u2_dims(
    local_m: int,
    rank: int,
    m0: int,
    m1: int,
    h0: int,
) -> tuple[int, int, int, int, int, int, int, int]:
    """Resolve ``(r_m0, r_m1, total_s, row_offset, r_h0, r_h1, local_h, peer_h)`` for 2-rank U2."""
    r_m0 = local_m if m0 < 0 else int(m0)
    r_m1 = local_m if m1 < 0 else int(m1)
    total_s = r_m0 + r_m1
    row_offset = 0 if rank == 0 else r_m0
    r_h0 = HALF_HEADS if h0 < 0 else int(h0)
    r_h1 = NUM_HEADS - r_h0
    local_h = r_h0 if rank == 0 else r_h1
    peer_h = r_h1 if rank == 0 else r_h0
    return r_m0, r_m1, total_s, row_offset, r_h0, r_h1, local_h, peer_h


def _resolve_u2_out_heads(
    local_h: int,
    h0: int | None,
    total_heads: int | None = None,
) -> tuple[int, int, int]:
    """Resolve ``(r_h0, r_h1, r_total_h)`` for 2-rank Ulysses output exchange.

    When ``total_heads`` is omitted, defaults to ``2 * local_h`` when ``h0`` matches ``local_h``
    (symmetric heads, covering both standard 28/28 and mixed TP/Ulysses layouts such as 14/14),
    or ``h0 + local_h`` when ``h0 != local_h``.
    """
    r_h0 = local_h if (h0 is None or int(h0) < 0) else int(h0)
    if total_heads is not None and int(total_heads) > 0:
        r_total_h = int(total_heads)
    elif r_h0 == local_h:
        r_total_h = 2 * local_h
    else:
        r_total_h = r_h0 + local_h
    r_h1 = r_total_h - r_h0
    return r_h0, r_h1, r_total_h


def _required_u2_slice_bytes(
    m0: int,
    m1: int,
    h0: int,
    head_dim: int = HEAD_DIM,
    elem_bytes: int = 2,
    total_heads: int = NUM_HEADS,
) -> int:
    """Minimum symmetric ``slice_bytes`` capacity covering QKV, send scratch, and Out slots."""
    h1 = int(total_heads) - h0
    total_s = m0 + m1
    row_unit = head_dim * elem_bytes
    req_qkv = ((total_s + 1) // 2) * max(h0, h1) * row_unit
    req_out = max(m0 * h1, m1 * h0) * row_unit
    return max(req_qkv, req_out)


def _exchange_u2_asym_qkv_single(
    x: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    m0: int,
    m1: int,
    h0: int,
) -> torch.Tensor:
    """2-rank asymmetric Q/K/V exchange: ``[1, local_m, H, D]`` -> ``[1, m0+m1, local_h, D]``."""
    rank = dist.get_rank(group)
    batch, local_m, total_h, dim = x.shape
    h1 = total_h - h0
    if rank == 0:
        local = x[:, :, :h0, :].contiguous()
        send = x[:, :, h0:, :].contiguous()
        recv = torch.empty((batch, m1, h0, dim), dtype=x.dtype, device=x.device)
        in_splits = [0, send.numel()]
        out_splits = [0, recv.numel()]
    else:
        local = x[:, :, h0:, :].contiguous()
        send = x[:, :, :h0, :].contiguous()
        recv = torch.empty((batch, m0, h1, dim), dtype=x.dtype, device=x.device)
        in_splits = [send.numel(), 0]
        out_splits = [recv.numel(), 0]
    dist.all_to_all_single(
        recv.view(-1),
        send.view(-1),
        output_split_sizes=out_splits,
        input_split_sizes=in_splits,
        group=group,
    )
    return torch.cat((local, recv), dim=1) if rank == 0 else torch.cat((recv, local), dim=1)


def exchange_u2_asym_out(
    out: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    m0: int,
    m1: int,
    h0: int,
    total_heads: int | None = None,
) -> torch.Tensor:
    """2-rank asymmetric Out exchange: ``[B, m0+m1, local_h, D]`` -> ``[B, local_m, H, D]``."""
    rank = dist.get_rank(group)
    batch, total_s, local_h, dim = out.shape
    assert total_s == m0 + m1
    r_h0, h1, _ = _resolve_u2_out_heads(local_h, h0, total_heads)
    assert r_h0 > 0 and h1 > 0
    if rank == 0:
        assert local_h == r_h0
        local = out[:, :m0, :, :].contiguous()
        send = out[:, m0:, :, :].contiguous()
        recv = torch.empty((batch, m0, h1, dim), dtype=out.dtype, device=out.device)
        in_splits = [0, send.numel()]
        out_splits = [0, recv.numel()]
    else:
        assert local_h == h1
        local = out[:, m0:, :, :].contiguous()
        send = out[:, :m0, :, :].contiguous()
        recv = torch.empty((batch, m1, r_h0, dim), dtype=out.dtype, device=out.device)
        in_splits = [send.numel(), 0]
        out_splits = [recv.numel(), 0]
    dist.all_to_all_single(
        recv.view(-1),
        send.view(-1),
        output_split_sizes=out_splits,
        input_split_sizes=in_splits,
        group=group,
    )
    return torch.cat((local, recv), dim=2) if rank == 0 else torch.cat((recv, local), dim=2)


def _compute_fallback_qk_max(qkv_full: torch.Tensor, valid_seq_len: int) -> torch.Tensor:
    """Compute exact ``[2, 2, _NORM_STRIDE]`` FP32 Q/K max squared norms on fallback path."""
    full_s = qkv_full.shape[1]
    local_h = qkv_full.shape[2]
    vlen = full_s if valid_seq_len < 0 else max(0, min(valid_seq_len, full_s))
    out = torch.zeros((2, 2, _NORM_STRIDE), dtype=torch.float32, device=qkv_full.device)
    if vlen == 0:
        return out
    # The generic torch.sum tree is not the deployed certificate reduction.
    from ..kernels.dit_attn_cute import deployed_norm_partials

    partials = deployed_norm_partials(
        qkv_full[0, :vlen].contiguous(), qkv_full[1, :vlen].contiguous()
    )
    maxima = partials.amax(dim=0)
    q_m, k_m = maxima[:, 0], maxima[:, 1]
    out[0, 0, :local_h] = q_m
    out[0, 1, :local_h] = k_m
    out[1, 0, :local_h] = q_m
    out[1, 1, :local_h] = k_m
    return out


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_u2_qkv_ce_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def u2_qkv_qk_norm_rope_ce(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    group_name: str,
    overlap_qkv: bool = True,
    m0: int = -1,
    m1: int = -1,
    h0: int = HALF_HEADS,
    local_heads: int = HALF_HEADS,
    slot_override: int | None = None,
) -> torch.Tensor:
    """Fused 2-rank Ulysses QKV+QK-Norm+RoPE directly into NHD recv buffers + pipelined CE push."""
    seq_len = x.shape[0]
    if seq_len == 0:
        return torch.empty((3, 0, local_heads, HEAD_DIM), dtype=x.dtype, device=x.device)

    group = _resolve_ulysses_pg(group_name)
    pool = _get_u2_ce_pool(group, x.device)
    rank = pool.rank
    peer = pool.peer
    r_m0, r_m1, total_s, row_offset, r_h0, r_h1, local_h, peer_h = _resolve_u2_dims(
        seq_len, rank, m0, m1, h0
    )
    local_hd = local_h * HEAD_DIM
    peer_hd = peer_h * HEAD_DIM
    is_symmetric = (r_m0 == r_m1) and (r_h0 == HALF_HEADS)
    req_slice_bytes = _required_u2_slice_bytes(r_m0, r_m1, r_h0)
    capturing = torch.cuda.is_current_stream_capturing()
    can_try_u2_cute = qkv_qk_rope_u2_peer_first_available() or (
        is_symmetric and (qkv_qk_rope_u2_half_cute_available() or qkv_qk_rope_u2_cute_available())
    )
    pool_already_active = pool._handle is not None and pool._norm_symm_hdl is not None
    if (
        slot_override is not None or (not capturing and (can_try_u2_cute or pool_already_active))
    ) and pool.ensure_capacity(req_slice_bytes):
        with torch.inference_mode(False), torch.no_grad():
            slot = pool.acquire_qkv_slot(slot_override)
            qkv_full = pool.local_qkv_packed_view(slot, total_s, local_h)
            q_full_2d = qkv_full[0].view(total_s, local_hd)
            k_full_2d = qkv_full[1].view(total_s, local_hd)
            v_full_2d = qkv_full[2].view(total_s, local_hd)
            q_local = q_full_2d.narrow(0, row_offset, seq_len)
            k_local = k_full_2d.narrow(0, row_offset, seq_len)
            v_local = v_full_2d.narrow(0, row_offset, seq_len)
            sq_u8, sk_u8, sv_u8 = pool.local_send_qkv_u8(seq_len, peer_h)
            pq_u8, pk_u8, pv_u8 = pool.peer_qkv_dst_u8(slot, total_s, row_offset, seq_len, peer_h)
            q_send = sq_u8.view(torch.bfloat16).view(seq_len, peer_hd)
            k_send = sk_u8.view(torch.bfloat16).view(seq_len, peer_hd)
            v_send = sv_u8.view(torch.bfloat16).view(seq_len, peer_hd)

            if (
                (overlap_qkv or not is_symmetric)
                and (_U2_QKV_MODE == "direct_peer_tma" or not is_symmetric)
                and qkv_qk_rope_u2_peer_first_available()
            ):
                q_peer_dst = pq_u8.view(torch.bfloat16).view(seq_len, peer_hd)
                k_peer_dst = pk_u8.view(torch.bfloat16).view(seq_len, peer_hd)
                v_peer_dst = pv_u8.view(torch.bfloat16).view(seq_len, peer_hd)
                outs_dp = (
                    (q_local, q_peer_dst, k_local, k_peer_dst, v_local, v_peer_dst)
                    if rank == 0
                    else (q_peer_dst, q_local, k_peer_dst, k_local, v_peer_dst, v_local)
                )
                try:
                    ok_pf = run_u2_peer_first_into(
                        x,
                        weight,
                        weight_q,
                        weight_k,
                        cos,
                        sin,
                        *outs_dp,
                        peer_half=peer,
                        split_heads=r_h0,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        f"H3 Ulysses-2 peer-first QKV kernel raised on rank {rank} ({exc}); "
                        f"completing CE exchange on slot {slot}."
                    )
                    ok_pf = False
                if ok_pf:
                    pool.barrier(channel=slot)
                    return qkv_full

            if (
                is_symmetric
                and overlap_qkv
                and _U2_QKV_MODE in ("direct_peer_tma", "head_split_2chunk")
                and qkv_qk_rope_u2_half_cute_available()
            ):
                compute_stream = torch.cuda.current_stream(x.device)
                ce_stream = pool.ce_stream
                try:
                    ok_peer_half = run_u2_half_into(
                        x, weight, weight_q, weight_k, cos, sin, q_send, k_send, v_send, peer
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        f"H3 Ulysses-2 head-split peer QKV raised on rank {rank} ({exc}); "
                        f"falling back on slot {slot}."
                    )
                    ok_peer_half = False
                if ok_peer_half:
                    ev_ready = pool.ev_qkv_ready[0]
                    ev_ready.record(compute_stream)
                    use_ce_barrier = _U2_BARRIER_ON_CE and not capturing
                    with torch.cuda.stream(ce_stream):
                        ce_stream.wait_event(ev_ready)
                        pq_u8.copy_(sq_u8)
                        pk_u8.copy_(sk_u8)
                        pv_u8.copy_(sv_u8)
                        if use_ce_barrier:
                            pool.barrier(channel=slot)
                        pool.ev_qkv_done.record(ce_stream)

                    try:
                        ok_local_half = run_u2_half_into(
                            x, weight, weight_q, weight_k, cos, sin, q_local, k_local, v_local, rank
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            f"H3 Ulysses-2 head-split local QKV raised on rank {rank} ({exc}); "
                            f"falling back on slot {slot}."
                        )
                        ok_local_half = False
                    if ok_local_half:
                        compute_stream.wait_event(pool.ev_qkv_done)
                        if not use_ce_barrier:
                            pool.barrier(channel=slot)
                        return qkv_full
                    q_2d, k_2d, v_2d = qkv_qk_rope_cute(x, weight, weight_q, weight_k, cos, sin)
                    h0_hd = r_h0 * HEAD_DIM
                    if rank == 0:
                        q_local.copy_(q_2d[:, :h0_hd])
                        k_local.copy_(k_2d[:, :h0_hd])
                        v_local.copy_(v_2d[:, :h0_hd])
                    else:
                        q_local.copy_(q_2d[:, h0_hd:])
                        k_local.copy_(k_2d[:, h0_hd:])
                        v_local.copy_(v_2d[:, h0_hd:])
                    compute_stream.wait_event(pool.ev_qkv_done)
                    if not use_ce_barrier:
                        pool.barrier(channel=slot)
                    return qkv_full

            if (
                is_symmetric
                and overlap_qkv
                and seq_len >= _QKV_OVERLAP_MIN_M
                and qkv_qk_rope_u2_cute_available()
            ):
                msplit_mode = "msplit_2chunk" if _U2_QKV_MODE == "msplit_2chunk" else "stock_3chunk"
                chunk_sizes = _resolve_u2_qkv_chunks(seq_len, mode=msplit_mode)
                if len(chunk_sizes) > 1:
                    compute_stream = torch.cuda.current_stream(x.device)
                    ce_stream = pool.ce_stream
                    row_start = 0
                    all_ok = True
                    launched_ce = False
                    last_idx = len(chunk_sizes) - 1
                    for idx, m_c in enumerate(chunk_sizes):
                        row_end = row_start + m_c
                        b_start = row_start * HALF_HD * 2
                        b_end = row_end * HALF_HD * 2
                        q_loc_c = q_local.narrow(0, row_start, m_c)
                        k_loc_c = k_local.narrow(0, row_start, m_c)
                        v_loc_c = v_local.narrow(0, row_start, m_c)

                        sq_c = sq_u8[b_start:b_end]
                        sk_c = sk_u8[b_start:b_end]
                        sv_c = sv_u8[b_start:b_end]
                        q_s_c = sq_c.view(torch.bfloat16).view(m_c, HALF_HD)
                        k_s_c = sk_c.view(torch.bfloat16).view(m_c, HALF_HD)
                        v_s_c = sv_c.view(torch.bfloat16).view(m_c, HALF_HD)
                        if rank == 0:
                            outs_c = (q_loc_c, q_s_c, k_loc_c, k_s_c, v_loc_c, v_s_c)
                        else:
                            outs_c = (q_s_c, q_loc_c, k_s_c, k_loc_c, v_s_c, v_loc_c)

                        try:
                            chunk_ok = run_u2_into(
                                x.narrow(0, row_start, m_c),
                                weight,
                                weight_q,
                                weight_k,
                                cos.narrow(0, row_start, m_c),
                                sin.narrow(0, row_start, m_c),
                                *outs_c,
                            )
                        except Exception as exc:  # noqa: BLE001
                            logger.warning(
                                f"H3 Ulysses-2 msplit QKV raised on rank {rank} ({exc}); "
                                f"falling back on slot {slot}."
                            )
                            chunk_ok = False
                        if not chunk_ok:
                            all_ok = False
                            break

                        ev_ready = pool.ev_qkv_ready[idx]
                        ev_ready.record(compute_stream)
                        with torch.cuda.stream(ce_stream):
                            ce_stream.wait_event(ev_ready)
                            pq_u8[b_start:b_end].copy_(sq_c)
                            pk_u8[b_start:b_end].copy_(sk_c)
                            pv_u8[b_start:b_end].copy_(sv_c)
                            if idx == last_idx:
                                pool.ev_qkv_done.record(ce_stream)
                        launched_ce = True
                        row_start = row_end

                    if all_ok:
                        compute_stream.wait_event(pool.ev_qkv_done)
                        pool.barrier(channel=slot)
                        return qkv_full
                    if launched_ce:
                        compute_stream.wait_stream(ce_stream)

            if is_symmetric and qkv_qk_rope_u2_cute_available():
                if rank == 0:
                    q0, q1 = q_local, q_send
                    k0, k1 = k_local, k_send
                    v0, v1 = v_local, v_send
                else:
                    q0, q1 = q_send, q_local
                    k0, k1 = k_send, k_local
                    v0, v1 = v_send, v_local

                try:
                    ok_u2 = run_u2_into(
                        x, weight, weight_q, weight_k, cos, sin, q0, q1, k0, k1, v0, v1
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        f"H3 Ulysses-2 QKV kernel raised on rank {rank} ({exc}); "
                        f"completing CE exchange on slot {slot}."
                    )
                    ok_u2 = False
                if ok_u2:
                    pq_u8.copy_(sq_u8)
                    pk_u8.copy_(sk_u8)
                    pv_u8.copy_(sv_u8)
                    pool.barrier(channel=slot)
                    return qkv_full

            # Complete CE exchange on the already-reserved slot so both ranks always synchronize
            # on the exact same channel (never diverging to NCCL when the peer succeeded on CE).
            q_2d, k_2d, v_2d = qkv_qk_rope_cute(x, weight, weight_q, weight_k, cos, sin)
            h0_hd = r_h0 * HEAD_DIM
            if rank == 0:
                q_local.copy_(q_2d[:, :h0_hd])
                k_local.copy_(k_2d[:, :h0_hd])
                v_local.copy_(v_2d[:, :h0_hd])
                q_send.copy_(q_2d[:, h0_hd:])
                k_send.copy_(k_2d[:, h0_hd:])
                v_send.copy_(v_2d[:, h0_hd:])
            else:
                q_send.copy_(q_2d[:, :h0_hd])
                k_send.copy_(k_2d[:, :h0_hd])
                v_send.copy_(v_2d[:, :h0_hd])
                q_local.copy_(q_2d[:, h0_hd:])
                k_local.copy_(k_2d[:, h0_hd:])
                v_local.copy_(v_2d[:, h0_hd:])
            pq_u8.copy_(sq_u8)
            pk_u8.copy_(sk_u8)
            pv_u8.copy_(sv_u8)
            pool.barrier(channel=slot)
            return qkv_full

    q_2d, k_2d, v_2d = qkv_qk_rope_cute(x, weight, weight_q, weight_k, cos, sin)
    q4 = q_2d.view(1, seq_len, NUM_HEADS, HEAD_DIM)
    k4 = k_2d.view(1, seq_len, NUM_HEADS, HEAD_DIM)
    v4 = v_2d.view(1, seq_len, NUM_HEADS, HEAD_DIM)
    if is_symmetric:
        q_ex, k_ex, v_ex = ulysses_qkv_all_to_all(q4, k4, v4, group, False)
    else:
        q_ex = _exchange_u2_asym_qkv_single(q4, group, m0=r_m0, m1=r_m1, h0=r_h0)
        k_ex = _exchange_u2_asym_qkv_single(k4, group, m0=r_m0, m1=r_m1, h0=r_h0)
        v_ex = _exchange_u2_asym_qkv_single(v4, group, m0=r_m0, m1=r_m1, h0=r_h0)
    return torch.cat((q_ex, k_ex, v_ex), dim=0)


@u2_qkv_qk_norm_rope_ce.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    group_name: str,
    overlap_qkv: bool = True,
    m0: int = -1,
    m1: int = -1,
    h0: int = HALF_HEADS,
    local_heads: int = HALF_HEADS,
    slot_override: int | None = None,
) -> torch.Tensor:
    del weight, weight_q, weight_k, cos, sin, group_name, overlap_qkv, h0, slot_override
    total_s = (m0 + m1) if (m0 >= 0 and m1 >= 0) else (2 * x.shape[0])
    return torch.empty((3, total_s, local_heads, HEAD_DIM), dtype=x.dtype, device=x.device)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_u2_qkv_ce_with_norm_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def u2_qkv_qk_norm_rope_ce_with_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    group_name: str,
    overlap_qkv: bool = True,
    valid_seq_len: int = -1,
    m0: int = -1,
    m1: int = -1,
    h0: int = HALF_HEADS,
    local_heads: int = HALF_HEADS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Peer-first Ulysses-2 QKV+CE with fused in-register Q/K norm certification.

    Supports arbitrary 2-rank token splits ``(m0, m1)`` and head splits ``(h0, 56 - h0)``.
    Returns ``(qkv_full, qk_max)`` where:
      - ``qkv_full`` is ``[3, m0+m1, local_heads, 128]`` BF16 in the current ping-pong symm_mem slot
      - ``qk_max`` is ``[2 (src_rank), 2 (Q/K), 64]`` FP32 per-head max squared L2 norms over
        valid rows ``[0, valid_seq_len)`` with explicit ``NaN/Inf -> +Inf`` nonfinite guarding.
    """
    seq_len = x.shape[0]
    if seq_len == 0:
        return (
            torch.empty((3, 0, local_heads, HEAD_DIM), dtype=x.dtype, device=x.device),
            torch.zeros((2, 2, _NORM_STRIDE), dtype=torch.float32, device=x.device),
        )

    group = _resolve_ulysses_pg(group_name)
    pool = _get_u2_ce_pool(group, x.device)
    rank = pool.rank
    peer = pool.peer
    r_m0, r_m1, total_s, row_offset, r_h0, r_h1, local_h, peer_h = _resolve_u2_dims(
        seq_len, rank, m0, m1, h0
    )
    local_hd = local_h * HEAD_DIM
    peer_hd = peer_h * HEAD_DIM
    is_symmetric = (r_m0 == r_m1) and (r_h0 == HALF_HEADS)
    req_slice_bytes = _required_u2_slice_bytes(r_m0, r_m1, r_h0)
    capturing = torch.cuda.is_current_stream_capturing()
    mode_eligible = (overlap_qkv or not is_symmetric) and (
        _U2_QKV_MODE in ("direct_peer_tma", "head_split_2chunk") or not is_symmetric
    )
    can_try_norm_cute = mode_eligible and (
        qkv_qk_rope_u2_peer_first_norm_available()
        or (is_symmetric and qkv_qk_rope_u2_half_norm_cute_available())
    )
    pool_already_active = mode_eligible and (
        pool._handle is not None and pool._norm_symm_hdl is not None
    )
    reserved_slot: int | None = None
    if (
        not capturing
        and (can_try_norm_cute or pool_already_active)
        and pool.ensure_capacity(req_slice_bytes)
    ):
        with torch.inference_mode(False), torch.no_grad():
            slot = pool.acquire_qkv_slot()
            reserved_slot = slot
            qkv_full = pool.local_qkv_packed_view(slot, total_s, local_h)
            q_full_2d = qkv_full[0].view(total_s, local_hd)
            k_full_2d = qkv_full[1].view(total_s, local_hd)
            v_full_2d = qkv_full[2].view(total_s, local_hd)
            q_local = q_full_2d.narrow(0, row_offset, seq_len)
            k_local = k_full_2d.narrow(0, row_offset, seq_len)
            v_local = v_full_2d.narrow(0, row_offset, seq_len)
            sq_u8, sk_u8, sv_u8 = pool.local_send_qkv_u8(seq_len, peer_h)
            pq_u8, pk_u8, pv_u8 = pool.peer_qkv_dst_u8(slot, total_s, row_offset, seq_len, peer_h)
            q_send = sq_u8.view(torch.bfloat16).view(seq_len, peer_hd)
            k_send = sk_u8.view(torch.bfloat16).view(seq_len, peer_hd)
            v_send = sv_u8.view(torch.bfloat16).view(seq_len, peer_hd)

            send_norm_u8 = pool.local_send_norm_u8(slot)
            send_norm_f32 = pool.local_send_norm_f32(slot)
            peer_norm_u8 = pool.peer_norm_dst_u8(slot)
            local_norm_pair_f32 = pool.local_norm_pair_f32(slot)
            local_norm_self_f32 = pool.local_norm_self_f32(slot)

            if valid_seq_len < 0:
                valid_local_rows = seq_len
            else:
                valid_local_rows = max(0, min(seq_len, valid_seq_len - row_offset))

            compute_stream = torch.cuda.current_stream(x.device)
            ce_stream = pool.ce_stream
            use_async_norm_zero = _U2_ASYNC_NORM_ZERO and not capturing

            # Strictly local zeroing before launches: peer slice is overwritten verbatim by CE.
            # In steady-state async mode, both 512 B buffers were already reset via Copy-Engine
            # cudaMemsetAsync on ce_stream (0 FillFunctor<float> SM kernels on compute_stream).
            if use_async_norm_zero:
                pool.prepare_norm_slot_zeroed(slot, compute_stream)
            else:
                pool.drain_and_sync_zero_norm_slot(slot, compute_stream)

            if (
                _U2_QKV_MODE == "direct_peer_tma" or not is_symmetric
            ) and qkv_qk_rope_u2_peer_first_norm_available():
                q_peer_dst = pq_u8.view(torch.bfloat16).view(seq_len, peer_hd)
                k_peer_dst = pk_u8.view(torch.bfloat16).view(seq_len, peer_hd)
                v_peer_dst = pv_u8.view(torch.bfloat16).view(seq_len, peer_hd)
                outs_dp = (
                    (q_local, q_peer_dst, k_local, k_peer_dst, v_local, v_peer_dst)
                    if rank == 0
                    else (q_peer_dst, q_local, k_peer_dst, k_local, v_peer_dst, v_local)
                )
                try:
                    ok_pf_norm = run_u2_peer_first_norm_into(
                        x,
                        weight,
                        weight_q,
                        weight_k,
                        cos,
                        sin,
                        *outs_dp,
                        local_norm_self_f32,
                        send_norm_f32,
                        peer,
                        valid_local_rows,
                        split_heads=r_h0,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        f"H3 Ulysses-2 peer-first QKV+norm raised on rank {rank} ({exc}); "
                        f"falling back on reserved slot {slot}."
                    )
                    ok_pf_norm = False
                if ok_pf_norm:
                    if _U2_SM_P2P_NORM_COPY and not capturing and u2_comm_sync_cute_available():
                        run_sm_p2p_copy_norm_512b(
                            send_norm_u8, peer_norm_u8, zero_src=use_async_norm_zero
                        )
                        if use_async_norm_zero:
                            pool.mark_norm_slot_used_send_already_zeroed(slot)
                    else:
                        peer_norm_u8.copy_(send_norm_u8)
                        if use_async_norm_zero:
                            pool.mark_norm_slot_used_and_zero_send(slot, compute_stream)
                    pool.barrier(channel=slot)
                    return qkv_full, local_norm_pair_f32

            if is_symmetric and qkv_qk_rope_u2_half_norm_cute_available():
                tmp_send_norm = torch.zeros((2, HALF_HEADS), dtype=torch.float32, device=x.device)
                tmp_local_norm = torch.zeros((2, HALF_HEADS), dtype=torch.float32, device=x.device)
                try:
                    ok_half_peer = run_u2_half_norm_into(
                        x,
                        weight,
                        weight_q,
                        weight_k,
                        cos,
                        sin,
                        q_send,
                        k_send,
                        v_send,
                        tmp_send_norm,
                        peer,
                        valid_local_rows,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        f"H3 Ulysses-2 half-norm peer QKV raised on rank {rank} ({exc}); "
                        f"falling back on reserved slot {slot}."
                    )
                    ok_half_peer = False
                if ok_half_peer:
                    send_norm_f32[:, :HALF_HEADS].copy_(tmp_send_norm)
                    ev_ready = pool.ev_qkv_ready[0]
                    ev_ready.record(compute_stream)
                    use_ce_barrier = _U2_BARRIER_ON_CE and not capturing
                    with torch.cuda.stream(ce_stream):
                        ce_stream.wait_event(ev_ready)
                        pq_u8.copy_(sq_u8)
                        pk_u8.copy_(sk_u8)
                        pv_u8.copy_(sv_u8)
                        peer_norm_u8.copy_(send_norm_u8)
                        if use_ce_barrier:
                            pool.barrier(channel=slot)
                        pool.ev_qkv_done.record(ce_stream)

                    try:
                        ok_half_local = run_u2_half_norm_into(
                            x,
                            weight,
                            weight_q,
                            weight_k,
                            cos,
                            sin,
                            q_local,
                            k_local,
                            v_local,
                            tmp_local_norm,
                            rank,
                            valid_local_rows,
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            f"H3 Ulysses-2 half-norm local QKV raised on rank {rank} ({exc}); "
                            f"falling back on reserved slot {slot}."
                        )
                        ok_half_local = False
                    if ok_half_local:
                        local_norm_self_f32[:, :HALF_HEADS].copy_(tmp_local_norm)
                        pool._send_norm_dirty[slot & 1] = True
                        pool._local_norm_self_dirty[slot & 1] = True
                        compute_stream.wait_event(pool.ev_qkv_done)
                        if not use_ce_barrier:
                            pool.barrier(channel=slot)
                        return qkv_full, local_norm_pair_f32
                    q_2d, k_2d, v_2d = qkv_qk_rope_cute(x, weight, weight_q, weight_k, cos, sin)
                    h0_hd = r_h0 * HEAD_DIM
                    if rank == 0:
                        q_local.copy_(q_2d[:, :h0_hd])
                        k_local.copy_(k_2d[:, :h0_hd])
                        v_local.copy_(v_2d[:, :h0_hd])
                    else:
                        q_local.copy_(q_2d[:, h0_hd:])
                        k_local.copy_(k_2d[:, h0_hd:])
                        v_local.copy_(v_2d[:, h0_hd:])
                    pool._send_norm_dirty[slot & 1] = True
                    pool._local_norm_self_dirty[slot & 1] = True
                    compute_stream.wait_event(pool.ev_qkv_done)
                    if not use_ce_barrier:
                        pool.barrier(channel=slot)
                    return qkv_full, _compute_fallback_qk_max(qkv_full, valid_seq_len)

            # Peer may have succeeded on the norm-cert path for ``slot``; write +inf to its
            # norm receive slice before the fallback barrier so it never falsely certifies heads.
            send_norm_f32.fill_(float("inf"))
            peer_norm_u8.copy_(send_norm_u8)
            pool._send_norm_dirty[slot & 1] = True
            pool._local_norm_self_dirty[slot & 1] = True

    qkv_full = u2_qkv_qk_norm_rope_ce(
        x,
        weight,
        weight_q,
        weight_k,
        cos,
        sin,
        group_name,
        overlap_qkv,
        m0,
        m1,
        h0,
        local_heads,
        slot_override=reserved_slot,
    )
    return qkv_full, _compute_fallback_qk_max(qkv_full, valid_seq_len)


@u2_qkv_qk_norm_rope_ce_with_norm.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    group_name: str,
    overlap_qkv: bool = True,
    valid_seq_len: int = -1,
    m0: int = -1,
    m1: int = -1,
    h0: int = HALF_HEADS,
    local_heads: int = HALF_HEADS,
) -> tuple[torch.Tensor, torch.Tensor]:
    del weight, weight_q, weight_k, cos, sin, group_name, overlap_qkv, valid_seq_len, h0
    total_s = (m0 + m1) if (m0 >= 0 and m1 >= 0) else (2 * x.shape[0])
    return (
        torch.empty((3, total_s, local_heads, HEAD_DIM), dtype=x.dtype, device=x.device),
        torch.empty((2, 2, _NORM_STRIDE), dtype=torch.float32, device=x.device),
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_u2_out_ce_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def u2_out_ce(
    out: torch.Tensor,
    group_name: str,
    m0: int = -1,
    m1: int = -1,
    h0: int = -1,
    local_m: int = -1,
    total_heads: int | None = None,
) -> torch.Tensor:
    """Zero-copy 2-rank Copy-Engine output all-to-all from contiguous ``[1, m0+m1, local_h, D]``."""
    del local_m
    group = _resolve_ulysses_pg(group_name)
    out_c = out if out.is_contiguous() else out.contiguous()
    batch, seq, local_h, head_dim = out_c.shape
    r_m0 = (seq // 2) if m0 < 0 else int(m0)
    r_m1 = (seq - r_m0) if m1 < 0 else int(m1)
    r_h0, r_h1, r_total_h = _resolve_u2_out_heads(local_h, h0, total_heads)
    is_symmetric = (r_m0 == r_m1) and (r_h0 == r_h1) and (seq % 2 == 0)

    def _nccl_out_fallback() -> torch.Tensor:
        if is_symmetric and r_m0 + r_m1 == seq:
            return exchange_shards(out_c, group, scatter_dim=1, gather_dim=2)
        if r_m0 + r_m1 == seq and r_h0 > 0 and r_h1 > 0:
            return exchange_u2_asym_out(
                out_c, group, m0=r_m0, m1=r_m1, h0=r_h0, total_heads=r_total_h
            )
        return exchange_shards(out_c, group, scatter_dim=1, gather_dim=2)

    if (
        batch != 1
        or seq == 0
        or (r_m0 + r_m1 != seq)
        or r_h0 <= 0
        or r_h1 <= 0
        or r_total_h != NUM_HEADS
        or head_dim != HEAD_DIM
        or torch.cuda.is_current_stream_capturing()
    ):
        return _nccl_out_fallback()

    pool = _get_u2_ce_pool(group, out_c.device)
    rank = pool.rank
    r_local_m = r_m0 if rank == 0 else r_m1
    r_peer_m = r_m1 if rank == 0 else r_m0
    r_peer_h = r_h1 if rank == 0 else r_h0
    elem_bytes = out_c.element_size()
    send_bytes = r_peer_m * local_h * head_dim * elem_bytes
    recv_bytes = r_local_m * r_peer_h * head_dim * elem_bytes
    req_slice_bytes = _required_u2_slice_bytes(
        r_m0, r_m1, r_h0, head_dim, elem_bytes, total_heads=r_total_h
    )
    if not pool.ensure_capacity(req_slice_bytes):
        return _nccl_out_fallback()

    with torch.inference_mode(False), torch.no_grad():
        local_off = 0 if rank == 0 else r_m0
        peer_off = r_m0 if rank == 0 else 0
        out_local = out_c.narrow(1, local_off, r_local_m)
        out_for_peer = out_c.narrow(1, peer_off, r_peer_m)

        slot = pool.next_out_slot()
        ch = 2 + slot
        pool.peer_out_u8(slot, send_bytes).copy_(out_for_peer.reshape(-1).view(torch.uint8))
        pool.barrier(channel=ch)

        out_peer = (
            pool.local_out_u8(slot, recv_bytes)
            .view(out_c.dtype)
            .view(1, r_local_m, r_peer_h, head_dim)
        )
        local_2d = out_local.view(r_local_m, local_h * head_dim)
        peer_2d = out_peer.view(r_local_m, r_peer_h * head_dim)
        if rank == 0:
            merged = torch.cat((local_2d, peer_2d), dim=1)
        else:
            merged = torch.cat((peer_2d, local_2d), dim=1)
        return merged.view(1, r_local_m, local_h + r_peer_h, head_dim)


@u2_out_ce.register_fake
def _(
    out: torch.Tensor,
    group_name: str,
    m0: int = -1,
    m1: int = -1,
    h0: int = -1,
    local_m: int = -1,
    total_heads: int | None = None,
) -> torch.Tensor:
    del group_name, m0, m1
    b, s, local_h, d = out.shape
    out_m = local_m if local_m >= 0 else (s // 2)
    _, _, r_total_h = _resolve_u2_out_heads(local_h, h0, total_heads)
    return torch.empty((b, out_m, r_total_h, d), dtype=out.dtype, device=out.device)


def _can_use_ulysses_out_all_to_all(
    *,
    out: torch.Tensor,
    size: int,
    mode: str,
    m0: int | None = None,
    m1: int | None = None,
    h0: int | None = None,
    total_heads: int | None = None,
) -> bool:
    if mode != "ce_direct" or size != 2:
        return False
    if not out.is_cuda or out.ndim != 4 or out.shape[0] != 1 or out.shape[1] <= 0:
        return False
    local_h = int(out.shape[2])
    head_dim = int(out.shape[3])
    r_h0, r_h1, r_total_h = _resolve_u2_out_heads(local_h, h0, total_heads)
    if r_total_h != NUM_HEADS or head_dim != HEAD_DIM:
        return False
    if r_h0 <= 0 or r_h1 <= 0:
        return False
    has_asym = (m0 is not None and m1 is not None) or (r_h0 != r_h1)
    if has_asym:
        r_m0 = out.shape[1] // 2 if m0 is None else m0
        r_m1 = (out.shape[1] - r_m0) if m1 is None else m1
        if r_m0 <= 0 or r_m1 <= 0 or r_m0 + r_m1 != out.shape[1]:
            return False
        # Symmetric across ranks without min(r_m0, r_m1) so torch.compile never installs
        # a sign-flip Dynamo guard (r_m0 < r_m1) when online rebalancing crosses symmetry.
        head_unit_bytes = min(r_h0, r_h1) * head_dim * out.element_size()
        if r_m0 * head_unit_bytes < _MIN_CE_OUT_BYTES or r_m1 * head_unit_bytes < _MIN_CE_OUT_BYTES:
            return False
        slice_bytes = _MIN_CE_OUT_BYTES
    else:
        if out.shape[1] % 2 != 0:
            return False
        slice_bytes = (out.shape[1] // 2) * local_h * head_dim * out.element_size()
    if slice_bytes < _MIN_CE_OUT_BYTES:
        return False
    if torch.is_grad_enabled() and out.requires_grad:
        return False
    return True


class UlyssesOutAllToAll(OpWrapper):
    """Scatter sequence rows and gather heads on NHD attention output."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            why="2-rank BF16 NHD attention output CE push",
            spec=dict(heads=28, dim=128, dtype=torch.bfloat16, mode="ce_direct"),
        ),
        Cell(
            why="NCCL fallback path",
            spec=dict(heads=28, dim=128, dtype=torch.bfloat16, mode="nccl"),
        ),
    )

    def can_use(
        self,
        *,
        out: torch.Tensor,
        size: int,
        mode: str = "ce_direct",
        m0: int | None = None,
        m1: int | None = None,
        h0: int | None = None,
        total_heads: int | None = None,
    ) -> bool:
        return _can_use_ulysses_out_all_to_all(
            out=out,
            size=size,
            mode=mode,
            m0=m0,
            m1=m1,
            h0=h0,
            total_heads=total_heads,
        )

    def __call__(
        self,
        out: torch.Tensor,
        group: dist.ProcessGroup,
        group_name: str | None = None,
        *,
        size: int | None = None,
        mode: str = "ce_direct",
        m0: int = -1,
        m1: int = -1,
        h0: int = -1,
        local_m: int = -1,
        total_heads: int | None = None,
    ) -> torch.Tensor:
        world = dist.get_world_size(group) if size is None else size
        asym_m0 = None if m0 < 0 else m0
        asym_m1 = None if m1 < 0 else m1
        r_h0, r_h1, r_total_h = _resolve_u2_out_heads(int(out.shape[2]), h0, total_heads)
        is_asym_heads = r_h0 != r_h1
        asym_h0 = None if (asym_m0 is None and asym_m1 is None and not is_asym_heads) else r_h0
        if _can_use_ulysses_out_all_to_all(
            out=out,
            size=world,
            mode=mode,
            m0=asym_m0,
            m1=asym_m1,
            h0=r_h0,
            total_heads=r_total_h,
        ):
            gname = register_ulysses_group(group) if group_name is None else group_name
            return u2_out_ce(out, gname, m0, m1, r_h0, local_m, r_total_h)
        if world == 2 and (asym_m0 is not None or asym_h0 is not None):
            r_m0 = out.shape[1] // 2 if asym_m0 is None else asym_m0
            r_m1 = (out.shape[1] - r_m0) if asym_m1 is None else asym_m1
            return exchange_u2_asym_out(
                out, group, m0=r_m0, m1=r_m1, h0=r_h0, total_heads=r_total_h
            )
        return exchange_shards(out, group, scatter_dim=1, gather_dim=2)

    def reference(
        self,
        per_rank_out: list[torch.Tensor],
        rank: int,
    ) -> torch.Tensor:
        world = len(per_rank_out)
        shards = [t.chunk(world, dim=1)[rank] for t in per_rank_out]
        return torch.cat(shards, dim=2)

    def is_valid(
        self,
        out: torch.Tensor,
        group: dist.ProcessGroup,
        group_name: str | None = None,
        *,
        size: int | None = None,
        mode: str = "ce_direct",
        m0: int = -1,
        m1: int = -1,
        h0: int = -1,
        local_m: int = -1,
        total_heads: int | None = None,
    ) -> None:
        del group_name, mode, m0, m1, h0, local_m, total_heads
        world = dist.get_world_size(group) if size is None else size
        assert out.ndim == 4 and out.size(1) % world == 0


def _fits_unscatter_kernel(heads: int, dim: int) -> bool:
    # One CUDA block copies a row using eight BF16 elements per thread.
    return dim % 8 == 0 and heads * (dim // 8) <= 1024


class UlyssesQKVAllToAll(OpWrapper):
    """Scatter heads and gather rows from NHD Q/K/V in group-rank order."""

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (
        Cell(
            why="packed BF16 head exchange",
            spec=dict(heads=32, dim=128, dtype=torch.bfloat16, fused=True),
        ),
        Cell(
            why="separate FP32 exchanges",
            spec=dict(heads=4, dim=16, dtype=torch.float32, fused=False),
        ),
        Cell(
            why="wide BF16 head shard",
            spec=dict(heads=130, dim=128, dtype=torch.bfloat16, fused=False),
        ),
    )

    def __call__(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, group: dist.ProcessGroup, hnd: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        size = dist.get_world_size(group)
        batch, rows, heads, dim = q.shape
        if (
            q.is_cuda
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and q.shape == k.shape == v.shape
            and _fits_unscatter_kernel(heads // size, dim)
        ):
            qkv = torch.stack((q, k, v), dim=2)
            send = qkv.view(batch, rows, 3, size, heads // size, dim).permute(3, 0, 1, 2, 4, 5)
            send = send.contiguous()
            recv = torch.empty_like(send)
            dist.all_to_all_single(recv.flatten(), send.flatten(), group=group)
            return torch.ops.trtllm.ulysses_packed_qkv_post_unscatter(recv, 0 if hnd else 1)

        def exchange(x: torch.Tensor) -> torch.Tensor:
            out = exchange_shards(x, group, scatter_dim=2, gather_dim=1)
            return out.transpose(1, 2) if hnd else out

        return exchange(q), exchange(k), exchange(v)

    def reference(
        self,
        per_rank_qkv: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        rank: int,
        hnd: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Take the destination rank's heads from each source rank, then concatenate rows."""

        def gather(index: int) -> torch.Tensor:
            shards = [qkv[index].chunk(len(per_rank_qkv), dim=2)[rank] for qkv in per_rank_qkv]
            out = torch.cat(shards, dim=1)
            return out.transpose(1, 2) if hnd else out

        return gather(0), gather(1), gather(2)


def _use_fused_unscatter(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    return (
        q.is_cuda
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and all(t.is_contiguous() for t in (q, k, v))
        and _fits_unscatter_kernel(max(q.size(3), k.size(3), v.size(3)), q.size(4))
    )


class UlyssesUnscatterQKV(OpWrapper):
    """Convert [rank, batch, rows, heads, dim] receives to NHD or HND."""

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (
        Cell(
            why="BF16 vectorized stores",
            spec=dict(heads=16, dim=128, dtype=torch.bfloat16, fused=True),
        ),
        Cell(
            why="FP32 receive buffers", spec=dict(heads=2, dim=16, dtype=torch.float32, fused=False)
        ),
        Cell(
            why="unaligned head dimension",
            spec=dict(heads=2, dim=12, dtype=torch.bfloat16, fused=False),
        ),
        Cell(
            why="strided receive views",
            spec=dict(heads=2, dim=16, dtype=torch.bfloat16, stride=2, fused=False),
        ),
    )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        hnd: bool,
        *,
        aligned_receives: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if aligned_receives and _use_fused_unscatter(q, k, v):
            return torch.ops.trtllm.ulysses_post_unscatter_qkv(q, k, v, 0 if hnd else 1)

        def unscatter(x: torch.Tensor) -> torch.Tensor:
            out = x.permute(1, 0, 2, 3, 4).contiguous().flatten(1, 2)
            return out.transpose(1, 2).contiguous() if hnd else out

        return unscatter(q), unscatter(k), unscatter(v)

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        hnd: bool,
        *,
        aligned_receives: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        def gather_rows(x: torch.Tensor) -> torch.Tensor:
            out = torch.cat(x.unbind(0), dim=1)
            return out.transpose(1, 2) if hnd else out

        return gather_rows(q), gather_rows(k), gather_rows(v)

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        hnd: bool,
        *,
        aligned_receives: bool = False,
    ) -> None:
        assert q.device == k.device == v.device
        if aligned_receives and _use_fused_unscatter(q, k, v):
            assert all(t.data_ptr() % 16 == 0 for t in (q, k, v)), (
                "BF16 receives require 16-byte alignment"
            )


ulysses_out_all_to_all = UlyssesOutAllToAll()
ulysses_qkv_all_to_all = UlyssesQKVAllToAll()
ulysses_unscatter_qkv = UlyssesUnscatterQKV()


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_u2_out_fullk_two_source_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def u2_out_fullk_two_source(
    out: torch.Tensor,
    weight: torch.Tensor,
    group_name: str,
    m0: int,
    m1: int,
    h0: int,
    local_m: int,
    row_slabs: int = 1,
    total_heads: int | None = None,
) -> torch.Tensor:
    """Direct full-K two-source projection with back-to-back CE and 2-channel decoupled signaling.

    Uses SM100 cluster=(2, 1) Mode-0 / local-first two-source CuTe-DSL with ping-pong 2-slot
    SymmMem buffers. Falls back cleanly to standard NCCL exchange + ``F.linear`` when capturing
    a CUDA Graph, when ``total_heads != 56``, or when SM100 CuTe-DSL FullK kernels are unavailable.
    """
    from ..kernels.ffn_down_c21_cute import (
        DEFAULT_FULLK_LF3_SLAB_EDGES,
        gemm_c21_two_source_local_first,
        gemm_c21_two_source_mode0,
        to_out_c21_cute_available,
        to_out_fullk_lf3_cute_available,
    )

    group = _resolve_ulysses_pg(group_name)
    rank = dist.get_rank(group)
    if out.ndim != 4 or out.shape[0] != 1 or weight.ndim != 2:
        raise ValueError("unsupported two-source output-exchange input")
    head_dim = int(out.shape[3])
    local_h = int(out.shape[2])
    if total_heads is not None and int(total_heads) > 0:
        r_total_h = int(total_heads)
    elif head_dim > 0 and int(weight.shape[1]) % head_dim == 0:
        r_total_h = int(weight.shape[1]) // head_dim
    else:
        _, _, r_total_h = _resolve_u2_out_heads(local_h, h0, None)
    r_h0, r_h1, r_total_h = _resolve_u2_out_heads(local_h, h0, r_total_h)
    if (
        m0 + m1 != out.shape[1]
        or min(m0, m1) <= 0
        or local_m != (m0 if rank == 0 else m1)
        or r_h0 <= 0
        or r_h1 <= 0
        or local_h != (r_h0 if rank == 0 else r_h1)
        or weight.shape[1] != r_total_h * head_dim
        or row_slabs not in (1, 2)
    ):
        raise ValueError("unsupported two-source output-exchange input")

    def _nccl_linear_fallback() -> torch.Tensor:
        out_c = out if out.is_contiguous() else out.contiguous()
        if m0 == m1 and r_h0 == r_h1:
            merged = exchange_shards(out_c, group, scatter_dim=1, gather_dim=2)
        else:
            merged = exchange_u2_asym_out(
                out_c, group, m0=m0, m1=m1, h0=r_h0, total_heads=r_total_h
            )
        return F.linear(merged.reshape(local_m, r_total_h * head_dim), weight).view(
            1, local_m, weight.shape[0]
        )

    use_c21 = to_out_c21_cute_available() and (weight.shape[0] % 384 == 0)
    if (
        torch.cuda.is_current_stream_capturing()
        or r_total_h != NUM_HEADS
        or head_dim != HEAD_DIM
        or out.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not out.is_contiguous()
        or not use_c21
        or not to_out_fullk_lf3_cute_available()
    ):
        return _nccl_linear_fallback()

    pool = _get_u2_ce_pool(group, out.device)
    peer_h = r_total_h - local_h
    peer_m = m1 if rank == 0 else m0
    local_off, send_off = (0, m0) if rank == 0 else (m0, 0)
    local = out.narrow(1, local_off, local_m).view(local_m, local_h * head_dim)
    send = out.narrow(1, send_off, peer_m).reshape(-1).view(torch.uint8)
    send_bytes, recv_bytes = send.numel(), local_m * peer_h * head_dim * 2
    required = _required_u2_slice_bytes(m0, m1, r_h0, head_dim, 2, total_heads=r_total_h)
    if not pool.ensure_capacity(required):
        return _nccl_linear_fallback()

    slab0 = 2560

    with torch.inference_mode(False), torch.no_grad():
        slot = pool.next_out_slot()
        ch0 = 2 + slot
        ch1 = 4 + slot
        dst = pool.peer_out_u8(slot, send_bytes)
        peer = (
            pool.local_out_u8(slot, recv_bytes)
            .view(torch.bfloat16)
            .view(local_m, peer_h * head_dim)
        )
        result = out.new_empty((local_m, weight.shape[0]))
        compute = torch.cuda.current_stream(out.device)
        ce = pool.ce_stream
        use_decoupled = (
            _U2_DECOUPLED_OUT_SIGNAL and pool.supports_decoupled_signal and pool.num_channels >= 6
        )
        ev_ready = pool.ev_out_ready[slot]

        use_lf3 = (
            use_c21
            and use_decoupled
            and _U2_FULLK_LOCAL_FIRST
            and to_out_fullk_lf3_cute_available()
            and u2_comm_sync_cute_available()
            and pool._norm_symm_buf is not None
            and pool._norm_peer_buf is not None
            and row_slabs > 1
            and min(m0, m1) > slab0
        )

        if row_slabs == 1 or min(m0, m1) <= slab0:
            ev_ready.record(compute)
            ce.wait_event(ev_ready)
            with torch.cuda.stream(ce):
                dst.copy_(send)
                if use_decoupled:
                    pool.put_signal(ch0)
                else:
                    pool.barrier(channel=ch0)
                    pool.ev_out_slab_done[slot][0].record(ce)
                pool.maybe_async_zero_last_local_norm_on_ce()
            if use_decoupled:
                pool.wait_signal(ch0, record_telem=True)
            else:
                compute.wait_event(pool.ev_out_slab_done[slot][0])
            a0, a1 = (local, peer) if rank == 0 else (peer, local)
            gemm_c21_two_source_mode0(a0, a1, weight, out=result)
            out.record_stream(ce)
        elif use_lf3:
            seq = pool.next_slab_sig_seq()
            boundaries = DEFAULT_FULLK_LF3_SLAB_EDGES
            send_edges = compute_slab_edges(peer_m, boundaries)
            row_bytes = local_h * head_dim * 2
            ev_ready.record(compute)
            ce.wait_event(ev_ready)
            with torch.cuda.stream(ce):
                for slab_idx in range(3):
                    lo_b = send_edges[slab_idx] * row_bytes
                    hi_b = send_edges[slab_idx + 1] * row_bytes
                    if hi_b > lo_b:
                        dst[lo_b:hi_b].copy_(send[lo_b:hi_b])
                    pool.put_slab_signal(slot, slab_idx, seq)
                pool.maybe_async_zero_last_local_norm_on_ce()
            gemm_c21_two_source_local_first(
                local,
                peer,
                weight,
                pool.local_slab_sig_slot_i32(slot),
                target_seq=seq,
                local_is_first=(rank == 0),
                slab0_end=int(boundaries[0]),
                slab1_end=int(boundaries[1]),
                out=result,
            )
            out.record_stream(ce)
        else:
            ev_done = pool.ev_out_slab_done[slot]
            ev_ready.record(compute)
            ce.wait_event(ev_ready)
            send_edges = (0, slab0, peer_m)
            recv_edges = (0, slab0, local_m)
            row_bytes = local_h * head_dim * 2
            chs = (ch0, ch1)
            with torch.cuda.stream(ce):
                for slab_idx in range(2):
                    lo_b = send_edges[slab_idx] * row_bytes
                    hi_b = send_edges[slab_idx + 1] * row_bytes
                    dst[lo_b:hi_b].copy_(send[lo_b:hi_b])
                    if use_decoupled:
                        pool.put_signal(chs[slab_idx])
                    else:
                        pool.barrier(channel=ch0)
                        ev_done[slab_idx].record(ce)
                pool.maybe_async_zero_last_local_norm_on_ce()
            for slab_idx in range(2):
                if use_decoupled:
                    pool.wait_signal(chs[slab_idx], record_telem=(slab_idx == 0))
                else:
                    compute.wait_event(ev_done[slab_idx])
                lo, hi = recv_edges[slab_idx], recv_edges[slab_idx + 1]
                a0, a1 = (local[lo:hi], peer[lo:hi]) if rank == 0 else (peer[lo:hi], local[lo:hi])
                gemm_c21_two_source_mode0(a0, a1, weight, out=result[lo:hi])
            out.record_stream(ce)
        return result.view(1, local_m, weight.shape[0])


@u2_out_fullk_two_source.register_fake
def _(
    out: torch.Tensor,
    weight: torch.Tensor,
    group_name: str,
    m0: int,
    m1: int,
    h0: int,
    local_m: int,
    row_slabs: int = 1,
    total_heads: int | None = None,
) -> torch.Tensor:
    del group_name, m0, m1, h0, row_slabs, total_heads
    return out.new_empty((1, local_m, weight.shape[0]))

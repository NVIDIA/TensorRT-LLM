# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-shot Lamport packed AllGather and ReduceScatter for single-node attention-DP MoE.

Under single-node DEP2 / DEP4 with uniform per-rank token count `m` (every CUDA-graph decode
step), each MoE layer exchanges:
  1. `(latent [m, L] BF16, ids [m, K] int32, weights [m, K] FP32)` across all DP ranks:
     one Triton launch packs and pushes all three slices into peers' 3-slot CUDA IPC buffers
     and unpacks peers' slices directly into `(out_latent, out_ids, out_weights)`, replacing
     three separate NCCL AllGather calls per layer.
  2. `mixed [world * m, L] FP32` -> `out [m, L] FP32`:
     one Triton launch pushes each peer's own `m`-row slice into that peer's 3-slot IPC buffer
     and sums all ranks' contributions in deterministic rank order `0 .. world - 1` into `out`,
     replacing NCCL ReduceScatter.

Collective contract:
  - Every rank in the TP group must join every call, including zero-row ranks in ragged ops.
  - All ranks must issue calls on each ring in identical order with matching `sizes` and
    `wire_bf16` values.
  - All ranks must build and warm up each handle collectively before CUDA graph capture.
  - Pre-launch preparation and Triton compilation are consensus-gated across all ranks; hardware
    or driver faults occurring inside an active GPU spin kernel cannot self-heal in user space.
  - Handles own their CUDA IPC peer mappings via `PeerBuffers`. Callers must keep every handle
    alive past destruction of all CUDA graphs referencing it and synchronize all ranks before
    calling `close(mapping)` or dropping the handle.
  - All ranks and downstream consumers must pass the identical calibrated scalar scale
    (`inv_input_scale` / `fp8_scale`) on quantized collectives.
  - Calls sharing one ring must execute sequentially on one CUDA stream (or via explicit stream
    events) on every rank.
  - If ragged ReduceScatter ring setup fails, `build_dep_lamport_ragged` returns an AG-only
    handle (`rs=None`, `max_rs_rank_rows=0`), and callers fall back to NCCL for ReduceScatter.

Sentinel: `0xFFC08000` (signed int32 `-4161536`; negative quiet NaN in FP32, `(-0.0, -qNaN)` in
BF16x2 and FP16x2, `(+0.0, -0.0, -2.0, -NaN)` in FP8 E4M3x4, negative as int32 so disjoint from
non-negative expert IDs). Before storing to both local output and peer slots, matching words are
escaped identically across ranks:
  - FP32, BF16x2, FP16x2, and FP8 E4M3x4 streams map `0xFFC08000` to `0x7FC08000`, flipping only
    the sign bit of the NaN lane while preserving every finite lane bit-exact.
  - Packed NVFP4 E2M1x8 maps `0xFFC08000` to `0xFFC00000` (signed int32 `-4194304`), flipping only
    one `-0.0` nibble (nibble 3) to `+0.0` with zero decoded numerical error.
  - LM-head argmax uses out-of-domain sentinel `0xFFFFFFFE`, which never collides with any
    order-preserving float32 key or non-negative vocabulary ID.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.kernels.nvfp4_quant import _e2m1x2
from tensorrt_llm._torch.kernels.nvfp4_quant import _rcp_approx_ftz as _rcp_approx
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber
from tensorrt_llm.logger import logger

from ..dense.aten_reduce import VECTOR as _RUBIN_VEC
from ..rubin_tcgen05 import is_sm107
from .rubin_dep_lamport import (
    _ag_v2_split_and_block,
    _compile_dep_ragged_sc_ag_nvfp4,
    _compile_dep_sc_rs_rmsnorm,
    _nvls_poll_block,
    build_rubin_dep_ragged_sc_ag,
    build_rubin_dep_ragged_sc_rs_bf16,
    build_rubin_dep_sc_rings,
    rubin_dep_allgather_ragged_nvfp4,
    rubin_dep_reducescatter_ragged_bf16_rmsnorm,
    rubin_dep_reducescatter_rmsnorm,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.distributed.peer_buffers import PeerBuffers
    from tensorrt_llm.mapping import Mapping


def _aq_padded_rows(rows: int) -> int:
    return -(-rows // 128) * 128


def _aq_padded_scale_cols(k: int) -> int:
    return -(-(k // 16) // 4) * 4


SLOTS = 3
_SLOTS_C = tl.constexpr(SLOTS)
_PREV_SLOT_DELTA_C = tl.constexpr(SLOTS - 1)

# Per-ring int32 metadata layout shared by host allocation and device kernels:
#   [0]                          current slot index in [0, SLOTS)
#   [1]                          previous share word count (uniform and LM-head rings)
#   [2]                          CTA completion ticket counter
#   [3 .. 3 + SLOTS)             per-slot word count (ragged rings)
#   [3 + SLOTS .. 3 + 2 * SLOTS) per-slot own start word offset (ragged AG)
#   [3 + 2*S .. 3 + 3 * SLOTS)   per-slot own end word offset (ragged AG)
_STATE_SLOT = 0
_STATE_PREV_SHARE = 1
_STATE_TICKET = 2
_STATE_SLOT_WORDS_BASE = 3
_STATE_OWN_START_BASE = _STATE_SLOT_WORDS_BASE + SLOTS
_STATE_OWN_END_BASE = _STATE_OWN_START_BASE + SLOTS
_RING_STATE_WORDS = _STATE_OWN_END_BASE + SLOTS

_STATE_SLOT_C = tl.constexpr(_STATE_SLOT)
_STATE_PREV_SHARE_C = tl.constexpr(_STATE_PREV_SHARE)
_STATE_TICKET_C = tl.constexpr(_STATE_TICKET)
_STATE_SLOT_WORDS_BASE_C = tl.constexpr(_STATE_SLOT_WORDS_BASE)
_STATE_OWN_START_BASE_C = tl.constexpr(_STATE_OWN_START_BASE)
_STATE_OWN_END_BASE_C = tl.constexpr(_STATE_OWN_END_BASE)

# Negative quiet NaN in FP32 / high half of BF16x2 & FP16x2 / byte 3 of FP8x4; lossless in NVFP4.
SENTINEL = 0xFFC08000

# Diagnostic A/B switches (default on): enable SM107 1-hop self-clean ragged AG and BF16 RS rings.
_RUBIN_RAGGED_SC_AG = os.environ.get("TLLM_SHORTCUT_RUBIN_RAGGED_SC_AG", "1") == "1"
_RUBIN_RAGGED_SC_RS_BF16 = os.environ.get("TLLM_SHORTCUT_RUBIN_RAGGED_SC_RS_BF16", "1") == "1"

SENTINEL_I32 = -4161536
_SENTINEL_C = tl.constexpr(SENTINEL_I32)
# Flips only the sign bit of the NaN lane (0xFFC08000 -> 0x7FC08000), preserving all finite lanes.
_FALLBACK_C = tl.constexpr(0x7FC08000)
# Signed int32 representation of 0xFFC00000: clears bit 15 (-0.0 -> +0.0) in packed E2M1x8.
_FALLBACK_FP4_C = tl.constexpr(-4194304)
_FALLBACK_FP8_C = _FALLBACK_C
# Out-of-domain argmax sentinel 0xFFFFFFFE (signed int32: -2), unused by keys and non-negative IDs.
_ARGMAX_SENTINEL = 0xFFFFFFFE
_ARGMAX_SENTINEL_I32_C = tl.constexpr(-2)
# Non-sentinel 1-word ACK payload written when a ragged direction has zero data rows.
_ACK_VAL_C = tl.constexpr(1)
_E4M3_MAX_C = tl.constexpr(448.0)
_ENABLE_PDL = bool(get_env_enable_pdl())

_BLOCK = 256
_PROGRAMS = 128
# Adaptive SM budgets for ragged decode, medium, and large prefill batches (CTA count only).
_RAGGED_SMALL_CTAS = 32
_RAGGED_LARGE_CTAS = 96
_RAGGED_SYNC_CTAS = 148
_RAGGED_LARGE_THRESH = 1024
_RAGGED_SYNC_THRESH = 4096

_LMHEAD_LOGIT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SM_COUNT_CACHE: dict[int, int] = {}

_RING_INIT_ERRORS: tuple[type[BaseException], ...] = (RuntimeError, OSError, ImportError)
_TRITON_RUNTIME_ERRORS = getattr(getattr(triton, "runtime", None), "errors", None)
_TRITON_COMPILER_ERRORS = getattr(getattr(triton, "compiler", None), "errors", None)
_WARMUP_PREP_ERRORS: tuple[type[BaseException], ...] = tuple(
    dict.fromkeys(
        exc
        for exc in (
            RuntimeError,
            OSError,
            ImportError,
            getattr(triton, "CompilationError", None),
            getattr(triton, "OutOfResources", None),
            getattr(triton, "PTXASError", None),
            getattr(_TRITON_RUNTIME_ERRORS, "OutOfResources", None),
            getattr(_TRITON_RUNTIME_ERRORS, "PTXASError", None),
            getattr(_TRITON_RUNTIME_ERRORS, "TritonError", None),
            getattr(_TRITON_COMPILER_ERRORS, "CompilationError", None),
        )
        if isinstance(exc, type) and issubclass(exc, BaseException)
    )
)

_WarmupSpec = tuple[Any, tuple[int, ...], tuple[Any, ...], dict[str, Any]]


def _device_sm_count(device: torch.device) -> int:
    """Return cached multiprocessor count for `device` (host-only, zero GPU sync)."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sm_count = _SM_COUNT_CACHE.get(idx)
    if sm_count is None:
        sm_count = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = sm_count
    return sm_count


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return whether two contiguous tensors on the same device share any storage byte."""
    if a.device != b.device or a.numel() == 0 or b.numel() == 0:
        return False
    a0 = a.data_ptr()
    a1 = a0 + a.numel() * a.element_size()
    b0 = b.data_ptr()
    b1 = b0 + b.numel() * b.element_size()
    return a0 < b1 and b0 < a1


def _lmhead_argmax_splits(total_rows: int) -> int:
    """Return the split-V parallelism factor for `total_rows` LM-head argmax rows."""
    if total_rows <= 16:
        return 8
    if total_rows <= 32:
        return 4
    if total_rows <= 64:
        return 2
    return 1


def _lmhead_argmax_max_words(world: int, max_rows: int) -> int:
    """Return exact argmax candidate ring capacity across all split-policy regime endpoints."""
    endpoints = {1, max_rows}
    for total_cap in (16, 32, 64):
        m_cap = total_cap // world
        if 1 <= m_cap <= max_rows:
            endpoints.add(m_cap)
    return max(world * _lmhead_argmax_splits(world * m) * m * 2 for m in endpoints)


def _lmhead_argmax_warm_rows(world: int, max_rows: int) -> list[int]:
    """Return the smallest local row count that selects each reachable split value."""
    rows: dict[int, int] = {}
    for m in range(1, min(max_rows, 65) + 1):
        rows.setdefault(_lmhead_argmax_splits(world * m), m)
    return sorted(rows.values())


def _cuda_device_ctx(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    return torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()


def _ragged_grid(total_rows: int) -> int:
    if total_rows > _RAGGED_SYNC_THRESH:
        return _RAGGED_SYNC_CTAS
    return _RAGGED_LARGE_CTAS if total_rows > _RAGGED_LARGE_THRESH else _RAGGED_SMALL_CTAS


def _as_i32_view(t: torch.Tensor) -> torch.Tensor:
    """Return a contiguous 4-byte-aligned int32 view, cloning only when alignment fails."""
    t = t.contiguous()
    if (t.storage_offset() * t.element_size()) % 4 != 0 or t.data_ptr() % 4 != 0:
        t = t.clone()
    return (
        t.reshape(-1).view(torch.int32).view(*t.shape[:-1], (t.shape[-1] * t.element_size()) // 4)
    )


def _select_ragged_warm_sizes(world: int, max_rank_rows: int, max_total_rows: int) -> list[int]:
    """Choose the richest valid ragged warmup split that fits `(max_rank_rows, max_total_rows)`."""
    if max_rank_rows >= 2 and max_total_rows >= world + 1:
        return [2 if r == 0 else 1 for r in range(world)]
    if max_total_rows >= world:
        return [1] * world
    return [1 if r < max_total_rows else 0 for r in range(world)]


def _dispatch_or_record(
    kernel: Any,
    grid: tuple[int, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    warmup_specs: list[_WarmupSpec] | None,
) -> None:
    if warmup_specs is not None:
        warmup_specs.append((kernel, grid, args, kwargs))
    else:
        kernel[grid](*args, **kwargs)


def _run_warmup_specs(
    dist: Any,
    rank: int,
    label: str,
    prepare: Callable[[list[_WarmupSpec]], None],
) -> bool:
    """Preallocate warmup tensors, compile and load CUDA modules, vote, then launch."""
    specs: list[_WarmupSpec] = []
    prep_ok = False
    try:
        prepare(specs)
        for kernel, grid, args, kwargs in specs:
            compiled = kernel.warmup(*args, grid=grid, **kwargs)
            if compiled is not None:
                if getattr(compiled, "module", None) is None:
                    init_handles = getattr(compiled, "_init_handles", None)
                    if callable(init_handles):
                        init_handles()
                _ = getattr(compiled, "run", None)
        prep_ok = True
    except _WARMUP_PREP_ERRORS as error:
        logger.warning(f"{label} warmup disabled on rank {rank} ({type(error).__name__}: {error})")
    if not all(dist.tp_allgather(prep_ok)):
        return False
    dist.tp_barrier()
    for kernel, grid, args, kwargs in specs:
        kernel[grid](*args, **kwargs)
    torch.cuda.synchronize()
    dist.tp_barrier()
    return True


@triton.jit
def _st_release_sys_i32(addr, val):
    """Aligned 32-bit system-scope release store without remote RMW atomics."""
    val_i32 = tl.full([], 0, tl.int32) + val
    tl.inline_asm_elementwise(
        "st.release.sys.global.b32 [$1], $2; mov.u32 $0, 0;",
        "=r,l,r,~{memory}",
        [addr, val_i32],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _st_relaxed_sys_i32(addr, val):
    """Aligned 32-bit system-scope relaxed store without remote RMW atomics."""
    val_i32 = tl.full([], 0, tl.int32) + val
    tl.inline_asm_elementwise(
        "st.relaxed.sys.global.b32 [$1], $2; mov.u32 $0, 0;",
        "=r,l,r,~{memory}",
        [addr, val_i32],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _ld_acquire_sys_i32(addr):
    """Aligned 32-bit system-scope acquire load matching `_st_release_sys_i32`."""
    return tl.inline_asm_elementwise(
        "ld.acquire.sys.global.b32 $0, [$1];",
        "=r,l,~{memory}",
        [addr],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _f32_to_e4m3_preserve_nan(x):
    """Clamp finite and infinite FP32 values to E4M3 range while preserving NaNs."""
    clamped = tl.clamp(x, -_E4M3_MAX_C, _E4M3_MAX_C)
    return tl.where(x == x, clamped, x).to(tl.float8e4nv)


@triton.jit
def _nvfp4_quant_row(
    x_f,
    gs,
    inv_gs,
    rcp_6,
    N_BLK_PAD: tl.constexpr,
    HALF_L_PAD: tl.constexpr,
):
    """Quantize one padded FP32 row to E2M1x2 bytes (in int32) and E4M3 block scale bytes.

    Uses `rcp.approx.ftz` and `block_max != 0.0` to match native CUDA `fp4_quantize` byte-for-byte,
    including subnormal block scales that round to zero in E4M3FN.
    """
    v_blk = tl.reshape(x_f, [N_BLK_PAD, 16])
    block_max = tl.max(tl.abs(v_blk), axis=1)
    sf_val = tl.minimum(gs * (block_max * rcp_6), _E4M3_MAX_C)
    sf_code = sf_val.to(tl.float8e4nv)
    sf_rnd = sf_code.to(tl.float32)
    out_sc = tl.where(block_max != 0.0, _rcp_approx(sf_rnd * inv_gs), 0.0)
    v_sc = v_blk * out_sc[:, None]
    v_even, v_odd = tl.split(tl.reshape(v_sc, [HALF_L_PAD, 2]))
    codes = _e2m1x2(v_even, v_odd) & 0xFF
    sf_u8 = sf_code.to(tl.uint8, bitcast=True)
    return codes, sf_u8


@triton.jit
def _pack_u8_to_i32(vals_i32, N_WORDS: tl.constexpr):
    """Pack groups of four int32 values carrying byte payloads into little-endian int32 words."""
    v4 = tl.reshape(vals_i32, [N_WORDS, 4])
    v_even, v_odd = tl.split(tl.reshape(v4, [N_WORDS, 2, 2]))
    b0, b2 = tl.split(v_even)
    b1, b3 = tl.split(v_odd)
    return (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)).to(tl.int32)


@triton.jit
def _sf_swizzle_offset(row64, blk, N_BLK: tl.constexpr):
    """Return the 128x4 swizzled scale-factor byte offset for `(row64, blk)`."""
    return (
        (blk % 4)
        + (blk // 4) * 512
        + (row64 % 32) * 16
        + ((row64 % 128) // 32) * 4
        + (row64 // 128) * (128 * N_BLK)
    )


@dataclass
class _Ring:
    rank: int
    world: int
    max_words: int
    buffers: PeerBuffers | None
    state: torch.Tensor
    args: torch.Tensor

    def _release(self) -> None:
        self.buffers = None


def _close_rings(rings: tuple[_Ring | None, ...], mapping: Mapping | None = None) -> None:
    """Synchronize on the ring device, bracket drops with rank barriers, and release peer buffers.

    In-process teardown uses shared `PeerBuffers` and `IpcMemory`, whose finalizer closes imports
    and frees exports per rank until `IpcMemory` supports two-phase collective release.
    """
    owner_device = next((r.state.device for r in rings if r is not None), None)
    ctx = _cuda_device_ctx(owner_device) if owner_device is not None else contextlib.nullcontext()
    with ctx:
        if owner_device is not None and owner_device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(owner_device)
        elif owner_device is None and torch.cuda.is_available():
            torch.cuda.synchronize()
        dist = None
        if mapping is not None:
            from tensorrt_llm._torch.distributed.communicator import Distributed

            dist = Distributed.get(mapping)
            dist.tp_barrier()
        for ring in rings:
            if ring is not None:
                ring._release()
        if dist is not None:
            dist.tp_barrier()


@dataclass(frozen=True)
class DepLamport:
    """Per-rank IPC rings for attention-DP MoE packed AllGather and FP32 ReduceScatter.

    Keep this handle alive past destruction of every CUDA graph referencing it and synchronize
    all ranks before calling `close(mapping)` or dropping the handle.
    """

    rank: int
    world: int
    max_rows: int
    latent: int
    topk: int
    ag: _Ring
    rs: _Ring
    rubin_sc: Any = None

    def fits_rows(self, rows: int) -> bool:
        return 0 < rows <= self.max_rows

    def close(self, mapping: Mapping | None = None) -> None:
        """Synchronize the ring device and release `PeerBuffers` and self-clean mappings.

        In-process teardown keeps `IpcMemory`'s per-rank close/free order until `IpcMemory`
        supports two-phase collective unmap-before-free release.
        """
        sc = (self.rubin_sc.ag, self.rubin_sc.rs) if self.rubin_sc is not None else ()
        _close_rings((self.ag, self.rs, *sc), mapping=mapping)


def _build_ring(
    mapping: Mapping,
    max_words: int,
    device: torch.device,
    *,
    sentinel: int = SENTINEL,
) -> _Ring | None:
    if max_words <= 0 or max_words > 0x7FFFFFFF:
        return None
    from tensorrt_llm._ipc_utils import can_access_peer, cuda
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.distributed.peer_buffers import PeerBuffers, PeerTransport

    rank, world = mapping.tp_rank, mapping.tp_size
    dist = Distributed.get(mapping)
    p2p_ok = False
    try:
        p2p_ok = bool(can_access_peer(mapping))
    except _RING_INIT_ERRORS as exc:
        logger.warning(f"DEP Lamport P2P check failed on rank {rank}: {exc}")
    if not all(dist.tp_allgather(p2p_ok)):
        return None
    buffers = PeerBuffers.create(mapping, SLOTS * max_words * 4, transport=PeerTransport.IPC)
    if buffers is None:
        return None
    fill_ok = False
    state: torch.Tensor | None = None
    args: torch.Tensor | None = None
    try:
        (err,) = cuda.cuMemsetD32(buffers.local_ptr, sentinel, SLOTS * max_words)
        if err != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuMemsetD32 of DEP Lamport ring failed: {err!r}")
        state = torch.zeros(_RING_STATE_WORDS, dtype=torch.int32, device=device)
        peers = [int(ptr) for ptr in buffers.peer_ptrs]
        args = torch.tensor(peers + [0] * (8 - world), dtype=torch.int64, device=device)
        torch.cuda.synchronize()
        fill_ok = True
    except _RING_INIT_ERRORS as exc:
        logger.warning(f"DEP Lamport ring init failed on rank {rank}: {exc}")
    if not all(dist.tp_allgather(fill_ok)) or state is None or args is None:
        return None
    dist.tp_barrier()
    return _Ring(
        rank=rank,
        world=world,
        max_words=max_words,
        buffers=buffers,
        state=state,
        args=args,
    )


@triton.jit(do_not_specialize=["n_lat", "n_kw", "share", "rank", "slot_words"])
def _dep_lamport_allgather_kernel(
    src_lat,
    src_ids,
    src_w,
    dst_lat,
    dst_ids,
    dst_w,
    args,
    state,
    n_lat,
    n_kw,
    share,
    rank,
    slot_words,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state + _STATE_SLOT_C)
    prev_share = tl.load(state + _STATE_PREV_SHARE_C)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    own0 = rank.to(tl.int64) * share
    n_lat64 = n_lat.to(tl.int64)
    n_kw64 = n_kw.to(tl.int64)

    n_lat_kw = n_lat + n_kw

    # 1. Push own (latent | ids | weights) as one flat share to own outputs and peers' slots.
    own_lat_dst = dst_lat + rank.to(tl.int64) * n_lat64
    own_ids_dst = dst_ids + rank.to(tl.int64) * n_kw64
    own_w_dst = dst_w + rank.to(tl.int64) * n_kw64
    for start in range(pid * BLOCK, share, nprog * BLOCK):
        w = start + offs
        m = w < share
        m_lat = w < n_lat
        m_ids = (w >= n_lat) & (w < n_lat_kw)
        m_w = (w >= n_lat_kw) & m
        v_lat = tl.load(src_lat + w, mask=m_lat, other=0)
        v_ids = tl.load(src_ids + (w - n_lat), mask=m_ids, other=0)
        v_w = tl.load(src_w + (w - n_lat_kw), mask=m_w, other=0)
        v = tl.where(m_lat, v_lat, tl.where(m_ids, v_ids, v_w))
        vp = tl.where(v == _SENTINEL_C, _FALLBACK_C, v)
        tl.store(own_lat_dst + w, vp, mask=m_lat)
        tl.store(own_ids_dst + (w - n_lat), vp, mask=m_ids)
        tl.store(own_w_dst + (w - n_lat_kw), vp, mask=m_w)
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                tl.store(peer + slot_off + own0 + w, vp, mask=m)

    # 2. Clear previous slot's peer shares back to SENTINEL and advance slot state.
    prev_off = ((slot + _PREV_SLOT_DELTA_C) % _SLOTS_C).to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_share.to(tl.int64)
            for start in range(pid * BLOCK, prev_share, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_share,
                )
    tl.debug_barrier()
    ticket = tl.atomic_add(state + _STATE_TICKET_C, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + _STATE_SLOT_C, (slot + 1) % _SLOTS_C)
        tl.store(state + _STATE_PREV_SHARE_C, share)
        tl.store(state + _STATE_TICKET_C, 0)

    # 3. Poll each peer's flat share (one while per loop) and unpack to (dst_lat, dst_ids, dst_w).
    for q in tl.static_range(WORLD):
        if q != rank:
            q_base = local + slot_off + q * share.to(tl.int64)
            q_lat_dst = dst_lat + q * n_lat64
            q_ids_dst = dst_ids + q * n_kw64
            q_w_dst = dst_w + q * n_kw64
            for start in range(pid * BLOCK, share, nprog * BLOCK):
                w = start + offs
                m = w < share
                v = tl.load(q_base + w, mask=m, other=0, volatile=True)
                pending = tl.sum(((v == _SENTINEL_C) & m).to(tl.int32), axis=0)
                while pending > 0:
                    v = tl.load(q_base + w, mask=m, other=0, volatile=True)
                    pending = tl.sum(((v == _SENTINEL_C) & m).to(tl.int32), axis=0)
                m_lat = w < n_lat
                m_ids = (w >= n_lat) & (w < n_lat_kw)
                m_w = (w >= n_lat_kw) & m
                tl.store(q_lat_dst + w, v, mask=m_lat)
                tl.store(q_ids_dst + (w - n_lat), v, mask=m_ids)
                tl.store(q_w_dst + (w - n_lat_kw), v, mask=m_w)


@triton.jit(do_not_specialize=["share", "rank", "slot_words"])
def _dep_lamport_reducescatter_kernel(
    src_i32,
    dst_f32,
    args,
    state,
    share,
    rank,
    slot_words,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state + _STATE_SLOT_C)
    prev_share = tl.load(state + _STATE_PREV_SHARE_C)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    share64 = share.to(tl.int64)
    own_slot_off = rank.to(tl.int64) * share64

    # 1. Push each peer q's row slice src[q * share : (q + 1) * share] into peer q's slot.
    for q in tl.static_range(WORLD):
        if q != rank:
            peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
            src_q = src_i32 + q * share64
            dst_p = peer + slot_off + own_slot_off
            for start in range(pid * BLOCK, share, nprog * BLOCK):
                w = start + offs
                m = w < share
                v = tl.load(src_q + w, mask=m, other=0)
                vp = tl.where(v == _SENTINEL_C, _FALLBACK_C, v)
                tl.store(dst_p + w, vp, mask=m)

    # 2. Clear previous slot's peer shares back to SENTINEL and advance slot state.
    prev_off = ((slot + _PREV_SLOT_DELTA_C) % _SLOTS_C).to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_share.to(tl.int64)
            for start in range(pid * BLOCK, prev_share, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_share,
                )
    tl.debug_barrier()
    ticket = tl.atomic_add(state + _STATE_TICKET_C, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + _STATE_SLOT_C, (slot + 1) % _SLOTS_C)
        tl.store(state + _STATE_PREV_SHARE_C, share)
        tl.store(state + _STATE_TICKET_C, 0)

    # 3. Poll and accumulate ranks 0..WORLD-1 in deterministic rank order from +0.0.
    own_src = src_i32 + rank.to(tl.int64) * share64
    for start in range(pid * BLOCK, share, nprog * BLOCK):
        w = start + offs
        m = w < share
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for q in tl.static_range(WORLD):
            if q == rank:
                v = tl.load(own_src + w, mask=m, other=0)
            else:
                q_ptr = local + slot_off + q * share64 + w
                v = tl.load(q_ptr, mask=m, other=0, volatile=True)
                pending = tl.sum(((v == _SENTINEL_C) & m).to(tl.int32), axis=0)
                while pending > 0:
                    v = tl.load(q_ptr, mask=m, other=0, volatile=True)
                    pending = tl.sum(((v == _SENTINEL_C) & m).to(tl.int32), axis=0)
            acc = acc + tl.where(m, v.to(tl.float32, bitcast=True), 0.0)
        tl.store(dst_f32 + w, acc, mask=m)


@triton.jit(do_not_specialize=["m", "n_fp4", "n_sf", "n_kw", "share", "rank", "slot_words"])
def _dep_lamport_allgather_nvfp4_kernel(
    src_lat,
    gs_ptr,
    src_ids,
    src_w,
    dst_fp4,
    dst_sf,
    dst_ids,
    dst_w,
    args,
    state,
    m,
    n_fp4,
    n_sf,
    n_kw,
    share,
    rank,
    slot_words,
    L: tl.constexpr,
    L_PAD: tl.constexpr,
    ROW_POLL: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_WARPS: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    tl.static_assert(BLOCK >= NUM_WARPS * 32)
    tl.static_assert(ROW_POLL >= NUM_WARPS * 32)
    N_FP4_ROW: tl.constexpr = L // 8
    N_SF_ROW: tl.constexpr = L // 64
    N_ROW_WORDS: tl.constexpr = N_FP4_ROW + N_SF_ROW
    Q_PAD: tl.constexpr = L_PAD // 8
    SF_PAD: tl.constexpr = L_PAD // 64
    N_BLK_PAD: tl.constexpr = L_PAD // 16
    HALF_L_PAD: tl.constexpr = L_PAD // 2
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state + _STATE_SLOT_C)
    prev_share = tl.load(state + _STATE_PREV_SHARE_C)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    own0 = rank.to(tl.int64) * share
    n_fp4_64 = n_fp4.to(tl.int64)
    n_sf_64 = n_sf.to(tl.int64)
    n_kw_64 = n_kw.to(tl.int64)

    gs = tl.load(gs_ptr)
    inv_gs = _rcp_approx(gs)
    rcp_6 = _rcp_approx(tl.full([N_BLK_PAD], 6.0, tl.float32))
    cols = tl.arange(0, L_PAD)
    col_ok = cols < L
    q_idx = tl.arange(0, Q_PAD)
    q_ok = q_idx < N_FP4_ROW
    sf_idx = tl.arange(0, SF_PAD)
    sf_ok = sf_idx < N_SF_ROW

    # 1a. Full-row vectorized BF16->NVFP4 quantize + coalesced NVLink burst push (100% warp active).
    own_dst_base = rank.to(tl.int64) * m
    for row in range(pid, m, nprog):
        row64 = row.to(tl.int64)
        x_f = tl.load(src_lat + row64 * L + cols, mask=col_ok, other=0.0).to(tl.float32)
        codes, sf_u8 = _nvfp4_quant_row(x_f, gs, inv_gs, rcp_6, N_BLK_PAD, HALF_L_PAD)
        q_w = _pack_u8_to_i32(codes, Q_PAD)
        q_w = tl.where(q_w == _SENTINEL_C, _FALLBACK_FP4_C, q_w)
        sf_w = _pack_u8_to_i32(sf_u8.to(tl.int32), SF_PAD)
        sf_w = tl.where(sf_w == _SENTINEL_C, _FALLBACK_C, sf_w)

        dst_row = own_dst_base + row64
        row_peer_off = row64 * N_ROW_WORDS
        tl.store(dst_fp4 + dst_row * N_FP4_ROW + q_idx, q_w, mask=q_ok)
        tl.store(dst_sf + dst_row * N_SF_ROW + sf_idx, sf_w, mask=sf_ok)
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                p_row = peer + slot_off + own0 + row_peer_off
                tl.store(p_row + q_idx, q_w, mask=q_ok)
                tl.store(p_row + N_FP4_ROW + sf_idx, sf_w, mask=sf_ok)

    # 1b. Push own ids and router weights to local output and peers' slots.
    own_ids_dst = dst_ids + rank.to(tl.int64) * n_kw_64
    own_w_dst = dst_w + rank.to(tl.int64) * n_kw_64
    for start in range(pid * BLOCK, n_kw, nprog * BLOCK):
        w = start + offs
        mw = w < n_kw
        vi = tl.load(src_ids + w, mask=mw, other=0)
        vw = tl.load(src_w + w, mask=mw, other=0)
        vip = tl.where(vi == _SENTINEL_C, _FALLBACK_C, vi)
        vwp = tl.where(vw == _SENTINEL_C, _FALLBACK_C, vw)
        tl.store(own_ids_dst + w, vip, mask=mw)
        tl.store(own_w_dst + w, vwp, mask=mw)
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                pbase = peer + slot_off + own0
                tl.store(pbase + n_fp4_64 + n_sf_64 + w, vip, mask=mw)
                tl.store(pbase + n_fp4_64 + n_sf_64 + n_kw_64 + w, vwp, mask=mw)

    # 2. Clear previous slot's peer shares back to SENTINEL and advance slot state.
    prev_off = ((slot + _PREV_SLOT_DELTA_C) % _SLOTS_C).to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_share.to(tl.int64)
            for start in range(pid * BLOCK, prev_share, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_share,
                )
    tl.debug_barrier()
    ticket = tl.atomic_add(state + _STATE_TICKET_C, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + _STATE_SLOT_C, (slot + 1) % _SLOTS_C)
        tl.store(state + _STATE_PREV_SHARE_C, share)
        tl.store(state + _STATE_TICKET_C, 0)

    # 3a. Poll each peer's rows owned by this CTA (matches phase 1a CTA-to-row ownership).
    row_t = tl.arange(0, ROW_POLL)
    is_q_t = row_t < N_FP4_ROW
    is_sf_t = (row_t >= N_FP4_ROW) & (row_t < N_ROW_WORDS)
    row_ok = row_t < N_ROW_WORDS
    for q in tl.static_range(WORLD):
        if q != rank:
            q_base = local + slot_off + q * share.to(tl.int64)
            q_fp4_dst = dst_fp4 + q * n_fp4_64
            q_sf_dst = dst_sf + q * n_sf_64
            for row in range(pid, m, nprog):
                row64 = row.to(tl.int64)
                row_ptr = q_base + row64 * N_ROW_WORDS + row_t
                vr = tl.load(row_ptr, mask=row_ok, other=0, volatile=True)
                while tl.sum(((vr == _SENTINEL_C) & row_ok).to(tl.int32), axis=0) > 0:
                    vr = tl.load(row_ptr, mask=row_ok, other=0, volatile=True)
                tl.store(q_fp4_dst + row64 * N_FP4_ROW + row_t, vr, mask=is_q_t)
                tl.store(q_sf_dst + row64 * N_SF_ROW + (row_t - N_FP4_ROW), vr, mask=is_sf_t)

    # 3b. Poll each peer's id and weight tiles owned by this CTA (matches phase 1b ownership).
    for q in tl.static_range(WORLD):
        if q != rank:
            q_base = local + slot_off + q * share.to(tl.int64)
            q_ids_dst = dst_ids + q * n_kw_64
            q_w_dst = dst_w + q * n_kw_64
            for start in range(pid * BLOCK, n_kw, nprog * BLOCK):
                w = start + offs
                mw = w < n_kw
                ids_ptr = q_base + n_fp4_64 + n_sf_64 + w
                vi = tl.load(ids_ptr, mask=mw, other=0, volatile=True)
                while tl.sum(((vi == _SENTINEL_C) & mw).to(tl.int32), axis=0) > 0:
                    vi = tl.load(ids_ptr, mask=mw, other=0, volatile=True)
                tl.store(q_ids_dst + w, vi, mask=mw)

                w_ptr = q_base + n_fp4_64 + n_sf_64 + n_kw_64 + w
                vw = tl.load(w_ptr, mask=mw, other=0, volatile=True)
                while tl.sum(((vw == _SENTINEL_C) & mw).to(tl.int32), axis=0) > 0:
                    vw = tl.load(w_ptr, mask=mw, other=0, volatile=True)
                tl.store(q_w_dst + w, vw, mask=mw)


def _launch_allgather_nvfp4(
    latent: torch.Tensor,
    inv_input_scale: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    lam: DepLamport,
    warmup_specs: list[_WarmupSpec] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, lat = latent.shape
    topk = ids.shape[1]
    assert latent.dtype == torch.bfloat16 and lat == lam.latent and lat % 64 == 0
    assert ids.dtype == torch.int32 and ids.shape == (rows, topk) and topk == lam.topk
    assert weights.dtype == torch.float32 and weights.shape == (rows, topk)
    latent = latent.contiguous()
    ids = ids.contiguous()
    weights = weights.contiguous()
    n_fp4 = rows * (lat // 8)
    n_sf = rows * (lat // 64)
    n_kw = rows * topk
    share = n_fp4 + n_sf + 2 * n_kw
    assert share * lam.world <= lam.ag.max_words
    dev = latent.device
    total_rows = lam.world * rows
    out_fp4 = torch.empty((total_rows, lat // 2), dtype=torch.uint8, device=dev)
    out_sf = torch.empty((total_rows * (lat // 16),), dtype=torch.uint8, device=dev)
    out_ids = torch.empty((total_rows, topk), dtype=torch.int32, device=dev)
    out_w = torch.empty((total_rows, topk), dtype=torch.float32, device=dev)
    l_pad = triton.next_power_of_2(lat)
    num_warps = 8
    row_poll = triton.next_power_of_2(max(32 * num_warps, lat // 8 + lat // 64))
    # Clamp grid to device SM count; matching CTA ownership keeps polling deadlock-free at any cap.
    grid_ctas = max(1, min(_PROGRAMS, _device_sm_count(dev)))
    pdl = _ENABLE_PDL
    _dispatch_or_record(
        _dep_lamport_allgather_nvfp4_kernel,
        (grid_ctas,),
        (
            latent,
            inv_input_scale,
            ids,
            weights.view(torch.int32),
            out_fp4.view(torch.int32),
            out_sf.view(torch.int32),
            out_ids,
            out_w.view(torch.int32),
            lam.ag.args,
            lam.ag.state,
            rows,
            n_fp4,
            n_sf,
            n_kw,
            share,
            lam.rank,
            lam.ag.max_words,
        ),
        dict(
            L=lat,
            L_PAD=l_pad,
            ROW_POLL=row_poll,
            WORLD=lam.world,
            BLOCK=_BLOCK,
            NUM_WARPS=num_warps,
            USE_PDL=pdl,
            num_warps=num_warps,
            launch_pdl=pdl,
        ),
        warmup_specs,
    )
    return out_fp4, out_sf, out_ids, out_w


def dep_lamport_allgather_nvfp4(
    latent: torch.Tensor,
    inv_input_scale: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    lam: DepLamport,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `latent` to NVFP4 inline and gather `(x_q, x_sf, ids, weights)` in one launch.

    Returns `x_sf` as flattened unpadded row-major `[world * rows, latent // 16]` E4M3 bytes.
    All TP ranks and consumers must pass the identical calibrated `inv_input_scale`.
    """
    return _launch_allgather_nvfp4(latent, inv_input_scale, ids, weights, lam)


def _launch_allgather(
    latent: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    lam: DepLamport,
    warmup_specs: list[_WarmupSpec] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, lat = latent.shape
    topk = ids.shape[1]
    assert latent.dtype == torch.bfloat16 and lat == lam.latent and lat % 2 == 0
    assert ids.dtype == torch.int32 and ids.shape == (rows, topk) and topk == lam.topk
    assert weights.dtype == torch.float32 and weights.shape == (rows, topk)
    latent_i32 = _as_i32_view(latent)
    ids = ids.contiguous()
    weights = weights.contiguous()
    half_lat = lat // 2
    n_lat = rows * half_lat
    n_kw = rows * topk
    share = n_lat + 2 * n_kw
    assert share * lam.world <= lam.ag.max_words
    dev = latent.device
    out_lat = torch.empty((lam.world * rows, lat), dtype=torch.bfloat16, device=dev)
    out_ids = torch.empty((lam.world * rows, topk), dtype=torch.int32, device=dev)
    out_w = torch.empty((lam.world * rows, topk), dtype=torch.float32, device=dev)
    grid_ctas = max(1, min(_PROGRAMS, triton.cdiv(lam.ag.max_words // lam.world, _BLOCK)))
    pdl = _ENABLE_PDL
    _dispatch_or_record(
        _dep_lamport_allgather_kernel,
        (grid_ctas,),
        (
            latent_i32,
            ids,
            weights.view(torch.int32),
            out_lat.view(torch.int32),
            out_ids,
            out_w.view(torch.int32),
            lam.ag.args,
            lam.ag.state,
            n_lat,
            n_kw,
            share,
            lam.rank,
            lam.ag.max_words,
        ),
        dict(
            WORLD=lam.world,
            BLOCK=_BLOCK,
            USE_PDL=pdl,
            num_warps=4,
            launch_pdl=pdl,
        ),
        warmup_specs,
    )
    return out_lat, out_ids, out_w


def dep_lamport_allgather(
    latent: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    lam: DepLamport,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather `(latent, ids, weights)` across `lam.world` DEP ranks in one launch."""
    return _launch_allgather(latent, ids, weights, lam)


@triton.jit(do_not_specialize=["share", "rank", "slot_words"])
def _dep_lamport_reducescatter_rmsnorm_publish_kernel(
    src_i32,
    args,
    state,
    share,
    rank,
    slot_words,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Phase-1 publisher for uniform fused Lamport ReduceScatter + RMSNorm."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state + _STATE_SLOT_C)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.arange(0, BLOCK)
    slot_off = slot.to(tl.int64) * slot_words
    share64 = share.to(tl.int64)
    own_slot_off = rank.to(tl.int64) * share64
    for q in tl.static_range(WORLD):
        if q != rank:
            peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
            src_q = src_i32 + q * share64
            dst_p = peer + slot_off + own_slot_off
            for start in range(pid * BLOCK, share, nprog * BLOCK):
                w = start + offs
                m = w < share
                v = tl.load(src_q + w, mask=m, other=0)
                vp = tl.where(v == _SENTINEL_C, _FALLBACK_C, v)
                tl.store(dst_p + w, vp, mask=m)


@triton.jit(do_not_specialize=["rows", "padded_rows", "share", "rank", "slot_words"])
def _dep_lamport_reducescatter_rmsnorm_consume_kernel(
    src_i32,
    norm_w,
    gs_ptr,
    dst_bf16,
    dst_quant_bytes,
    dst_sf,
    args,
    state,
    rows,
    padded_rows,
    share,
    rank,
    slot_words,
    eps,
    L: tl.constexpr,
    L_PAD: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    QUANT_NVFP4: tl.constexpr,
    QUANT_FP8: tl.constexpr,
    NUM_WARPS: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Phase-2 consumer for uniform fused Lamport ReduceScatter + BF16-rounded RMSNorm."""
    N_BLK: tl.constexpr = L // 16
    N_BLK_PAD: tl.constexpr = L_PAD // 16
    HALF_L: tl.constexpr = L // 2
    HALF_L_PAD: tl.constexpr = L_PAD // 2
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state + _STATE_SLOT_C)
    prev_share = tl.load(state + _STATE_PREV_SHARE_C)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    share64 = share.to(tl.int64)

    # 1. Clear previous slot's peer shares back to SENTINEL and advance slot state once.
    prev_off = ((slot + _PREV_SLOT_DELTA_C) % _SLOTS_C).to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_share.to(tl.int64)
            for start in range(pid * BLOCK, prev_share, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_share,
                )
    tl.debug_barrier()
    ticket = tl.atomic_add(state + _STATE_TICKET_C, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + _STATE_SLOT_C, (slot + 1) % _SLOTS_C)
        tl.store(state + _STATE_PREV_SHARE_C, share)
        tl.store(state + _STATE_TICKET_C, 0)

    # 2. Row-owned poll + deterministic rank-order sum + RMSNorm (+ optional inline NVFP4/FP8 quant).
    cols = tl.arange(0, L_PAD)
    col_ok = cols < L
    wn = tl.load(norm_w + cols, mask=col_ok, other=0.0).to(tl.float32)
    own_src = src_i32 + rank.to(tl.int64) * share64
    if QUANT_NVFP4:
        gs = tl.load(gs_ptr)
        inv_gs = _rcp_approx(gs)
        rcp_6 = _rcp_approx(tl.full([N_BLK_PAD], 6.0, tl.float32))
        blk = tl.arange(0, N_BLK_PAD)
        blk_ok = blk < N_BLK
        half_cols = tl.arange(0, HALF_L_PAD)
        half_ok = half_cols < HALF_L
    if QUANT_FP8:
        inv_fp8_s = tl.math.div_rn(1.0, tl.load(gs_ptr))

    for row in range(pid, rows, nprog):
        row64 = row.to(tl.int64)
        row_off = row64 * L
        acc = tl.zeros([L_PAD], tl.float32)
        for q in tl.static_range(WORLD):
            if q == rank:
                v = tl.load(own_src + row_off + cols, mask=col_ok, other=0)
            else:
                q_ptr = local + slot_off + q * share64 + row_off + cols
                v = tl.load(q_ptr, mask=col_ok, other=0, volatile=True)
                pending = tl.sum(((v == _SENTINEL_C) & col_ok).to(tl.int32), axis=0)
                while pending > 0:
                    v = tl.load(q_ptr, mask=col_ok, other=0, volatile=True)
                    pending = tl.sum(((v == _SENTINEL_C) & col_ok).to(tl.int32), axis=0)
                if L_PAD < NUM_WARPS * 32:
                    tl.debug_barrier()
                    v = tl.load(q_ptr, mask=col_ok, other=0, volatile=True)
            acc = acc + tl.where(col_ok, v.to(tl.float32, bitcast=True), 0.0)
        x_bf = tl.where(col_ok, acc.to(tl.bfloat16).to(tl.float32), 0.0)
        inv = tl.math.rsqrt(tl.sum(x_bf * x_bf, axis=0) * (1.0 / L) + eps)
        normed = (x_bf * inv).to(tl.bfloat16).to(tl.float32)
        out_bf = (normed * wn).to(tl.bfloat16)
        tl.store(dst_bf16 + row_off + cols, out_bf, mask=col_ok)
        if QUANT_FP8:
            q_fp8 = _f32_to_e4m3_preserve_nan(out_bf.to(tl.float32) * inv_fp8_s)
            tl.store(
                dst_quant_bytes + row_off + cols, q_fp8.to(tl.uint8, bitcast=True), mask=col_ok
            )
        if QUANT_NVFP4:
            codes, sf_u8 = _nvfp4_quant_row(
                tl.where(col_ok, out_bf.to(tl.float32), 0.0),
                gs,
                inv_gs,
                rcp_6,
                N_BLK_PAD,
                HALF_L_PAD,
            )
            tl.store(dst_quant_bytes + row64 * HALF_L + half_cols, codes.to(tl.uint8), mask=half_ok)
            tl.store(dst_sf + _sf_swizzle_offset(row64, blk, N_BLK), sf_u8, mask=blk_ok)

    if QUANT_NVFP4:
        z_sf = tl.zeros([N_BLK_PAD], tl.uint8)
        for prow in range(rows + pid, padded_rows, nprog):
            p64 = prow.to(tl.int64)
            tl.store(dst_sf + _sf_swizzle_offset(p64, blk, N_BLK), z_sf, mask=blk_ok)


def _launch_reducescatter_rmsnorm(
    mixed: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    lam: DepLamport,
    quant_kind: str = "none",
    scale: torch.Tensor | None = None,
    warmup_specs: list[_WarmupSpec] | None = None,
) -> (
    torch.Tensor
    | tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
):
    total_rows, lat = mixed.shape
    assert mixed.dtype == torch.float32 and lat == lam.latent and total_rows % lam.world == 0
    own_rows_chk = total_rows // lam.world
    assert lam.fits_rows(own_rows_chk) and lat % 64 == 0
    if warmup_specs is None and lam.rubin_sc is not None and lam.rubin_sc.rs is not None:
        return rubin_dep_reducescatter_rmsnorm(
            mixed, norm_weight, eps, lam.rubin_sc.rs, quant_kind=quant_kind, scale=scale
        )
    assert lat > 0 and lat % 64 == 0
    mixed = mixed.contiguous()
    norm_weight = norm_weight.contiguous()
    rows = total_rows // lam.world
    share = rows * lat
    assert share * lam.world <= lam.rs.max_words
    dev = mixed.device
    out_bf16 = torch.empty((rows, lat), dtype=torch.bfloat16, device=dev)
    quant_nvfp4 = quant_kind == "nvfp4"
    quant_fp8 = quant_kind == "fp8"
    if quant_nvfp4:
        assert scale is not None
        out_q = torch.empty((rows, lat // 2), dtype=torch.uint8, device=dev)
        out_sf = torch.empty(
            _aq_padded_rows(rows) * _aq_padded_scale_cols(lat), dtype=torch.uint8, device=dev
        )
        dst_quant_bytes = out_q
        dst_sf = out_sf
        gs_ptr = scale
        p_rows = _aq_padded_rows(rows)
    elif quant_fp8:
        assert scale is not None
        out_q = torch.empty((rows, lat), dtype=torch.float8_e4m3fn, device=dev)
        out_sf = None
        dst_quant_bytes = out_q.view(torch.uint8)
        dst_sf = out_bf16.view(torch.uint8)
        gs_ptr = scale
        p_rows = rows
    else:
        out_q = None
        out_sf = None
        dst_quant_bytes = out_bf16.view(torch.uint8)
        dst_sf = out_bf16.view(torch.uint8)
        gs_ptr = norm_weight
        p_rows = rows
    l_pad = triton.next_power_of_2(lat)
    n_warps = min(8, max(1, l_pad // 32))
    mixed_i32 = mixed.view(torch.int32)
    pub_block = 1024
    pub_ctas = max(1, min(_PROGRAMS, triton.cdiv(share, pub_block)))
    pdl = _ENABLE_PDL
    # Publish never polls peers or consumer; consume reads ring state only after all publish CTAs
    # exit (enforced by stream launch order without PDL, and gdc_wait_with_memory_clobber with PDL).
    _dispatch_or_record(
        _dep_lamport_reducescatter_rmsnorm_publish_kernel,
        (pub_ctas,),
        (
            mixed_i32,
            lam.rs.args,
            lam.rs.state,
            share,
            lam.rank,
            lam.rs.max_words,
        ),
        dict(
            WORLD=lam.world,
            BLOCK=pub_block,
            USE_PDL=pdl,
            num_warps=8,
            launch_pdl=pdl,
        ),
        warmup_specs,
    )
    _dispatch_or_record(
        _dep_lamport_reducescatter_rmsnorm_consume_kernel,
        (_PROGRAMS,),
        (
            mixed_i32,
            norm_weight,
            gs_ptr,
            out_bf16,
            dst_quant_bytes,
            dst_sf,
            lam.rs.args,
            lam.rs.state,
            rows,
            p_rows,
            share,
            lam.rank,
            lam.rs.max_words,
            float(eps),
        ),
        dict(
            L=lat,
            L_PAD=l_pad,
            WORLD=lam.world,
            BLOCK=1024,
            QUANT_NVFP4=quant_nvfp4,
            QUANT_FP8=quant_fp8,
            NUM_WARPS=n_warps,
            USE_PDL=pdl,
            num_warps=n_warps,
            launch_pdl=pdl,
        ),
        warmup_specs,
    )
    if quant_nvfp4:
        return out_bf16, out_q, out_sf
    if quant_fp8:
        return out_bf16, out_q
    return out_bf16


def dep_lamport_reducescatter_rmsnorm(
    mixed: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    lam: DepLamport,
) -> torch.Tensor:
    """Fused Lamport ReduceScatter + BF16-rounded RMSNorm."""
    return _launch_reducescatter_rmsnorm(mixed, norm_weight, eps, lam, quant_kind="none")


def dep_lamport_reducescatter_rmsnorm_fp8(
    mixed: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    fp8_scale: torch.Tensor,
    lam: DepLamport,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Lamport ReduceScatter + BF16-rounded RMSNorm + FP8 E4M3 quantization."""
    return _launch_reducescatter_rmsnorm(
        mixed, norm_weight, eps, lam, quant_kind="fp8", scale=fp8_scale
    )


def dep_lamport_reducescatter_rmsnorm_nvfp4(
    mixed: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    nvfp4_inv_scale: torch.Tensor,
    lam: DepLamport,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Lamport ReduceScatter + BF16-rounded RMSNorm + 128x4-swizzled NVFP4 quantization."""
    return _launch_reducescatter_rmsnorm(
        mixed, norm_weight, eps, lam, quant_kind="nvfp4", scale=nvfp4_inv_scale
    )


def _launch_reducescatter(
    mixed: torch.Tensor,
    lam: DepLamport,
    warmup_specs: list[_WarmupSpec] | None = None,
) -> torch.Tensor:
    total_rows, lat = mixed.shape
    assert mixed.dtype == torch.float32 and lat == lam.latent and total_rows % lam.world == 0
    mixed = mixed.contiguous()
    rows = total_rows // lam.world
    share = rows * lat
    assert share * lam.world <= lam.rs.max_words
    out = torch.empty((rows, lat), dtype=torch.float32, device=mixed.device)
    pdl = _ENABLE_PDL
    _dispatch_or_record(
        _dep_lamport_reducescatter_kernel,
        (_PROGRAMS,),
        (
            mixed.view(torch.int32),
            out,
            lam.rs.args,
            lam.rs.state,
            share,
            lam.rank,
            lam.rs.max_words,
        ),
        dict(
            WORLD=lam.world,
            BLOCK=_BLOCK,
            USE_PDL=pdl,
            num_warps=4,
            launch_pdl=pdl,
        ),
        warmup_specs,
    )
    return out


def dep_lamport_reducescatter(mixed: torch.Tensor, lam: DepLamport) -> torch.Tensor:
    """Sum `mixed` `[world * rows, latent]` FP32 across ranks and return this rank's `[rows, latent]`."""
    return _launch_reducescatter(mixed, lam)


@dataclass(frozen=True)
class DepLamportRagged:
    """Dedicated per-rank IPC rings for ragged attention-DP MoE prefill / mixed-step AG & RS.

    Every TP rank must participate in each collective call in the same order with matching
    `sizes` and `wire_bf16`, including ranks with zero local rows. Calls on the same ring must
    be serialized on a single CUDA stream per rank, and handles must be built and warmed up
    before CUDA graph capture. If RS ring creation fails, `rs` is `None` (`max_rs_rank_rows == 0`)
    and callers fall back to NCCL for ReduceScatter while retaining Lamport AllGather.
    """

    rank: int
    world: int
    max_rank_rows: int
    max_total_rows: int
    latent: int
    topk: int
    ag: _Ring
    rs: _Ring | None = None
    max_rs_rank_rows: int = 0
    rubin_rs_bf16: Any = None
    rubin_ag: Any = None

    def fits_sizes(self, sizes: list[int]) -> bool:
        if (
            len(sizes) != self.world
            or not all(s >= 0 for s in sizes)
            or not any(s > 0 for s in sizes)
        ):
            return False
        total = sum(sizes)
        return total <= self.max_total_rows and max(sizes) <= self.max_rank_rows

    def fits_rs_sizes(self, sizes: list[int], *, wire_bf16: bool = False) -> bool:
        if not self.fits_sizes(sizes):
            return False
        if wire_bf16 and self.rubin_rs_bf16 is not None:
            return max(sizes) <= self.rubin_rs_bf16.max_rows
        if self.rs is None:
            return False
        return max(sizes) <= self.max_rs_rank_rows

    def close(self, mapping: Mapping | None = None) -> None:
        """Synchronize the ring device and release `PeerBuffers` and self-clean mappings.

        In-process teardown keeps `IpcMemory`'s per-rank close/free order until `IpcMemory`
        supports two-phase collective unmap-before-free release.
        """
        _close_rings((self.ag, self.rs, self.rubin_ag, self.rubin_rs_bf16), mapping=mapping)


@triton.jit(
    do_not_specialize=[
        "s0",
        "s1",
        "s2",
        "s3",
        "half_lat",
        "topk",
        "rank",
        "slot_words",
    ]
)
def _dep_lamport_allgather_ragged_kernel(
    src_lat,
    src_ids,
    src_w,
    dst_lat,
    dst_ids,
    dst_w,
    args,
    state,
    s0,
    s1,
    s2,
    s3,
    half_lat,
    topk,
    rank,
    slot_words,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state + _STATE_SLOT_C)
    prev_slot = (slot + _PREV_SLOT_DELTA_C) % _SLOTS_C
    prev_tot_words = tl.load(state + _STATE_SLOT_WORDS_BASE_C + prev_slot)
    prev_own_start = tl.load(state + _STATE_OWN_START_BASE_C + prev_slot)
    prev_own_end = tl.load(state + _STATE_OWN_END_BASE_C + prev_slot)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.arange(0, BLOCK)
    local_addr = tl.load(args + rank)
    local = local_addr.to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    ack_off = slot_words.to(tl.int64) - WORLD
    row_words = half_lat + 2 * topk

    off0 = s0 * 0
    off1 = s0
    off2 = s0 + s1
    off3 = s0 + s1 + s2
    tot_rows = (s0 + s1) if WORLD == 2 else (off3 + s3)
    tot_words = tot_rows * row_words

    own_rows = tl.where(rank == 0, s0, tl.where(rank == 1, s1, tl.where(rank == 2, s2, s3)))
    own_off = tl.where(rank == 0, off0, tl.where(rank == 1, off1, tl.where(rank == 2, off2, off3)))
    own_lat = own_rows * half_lat
    own_kw = own_rows * topk
    own_lat_kw = own_lat + own_kw
    own_words = own_rows * row_words

    # 1. Push own (latent | ids | weights) share, or a 1-word IPC ACK when own_rows == 0.
    if own_rows > 0:
        own_lat_dst = dst_lat + own_off.to(tl.int64) * half_lat
        own_ids_dst = dst_ids + own_off.to(tl.int64) * topk
        own_w_dst = dst_w + own_off.to(tl.int64) * topk
        own_slot_base = own_off.to(tl.int64) * row_words
        for start in range(pid * BLOCK, own_words, nprog * BLOCK):
            w = start + offs
            m = w < own_words
            m_lat = w < own_lat
            m_ids = (w >= own_lat) & (w < own_lat_kw)
            m_w = (w >= own_lat_kw) & m
            v_lat = tl.load(src_lat + w, mask=m_lat, other=0)
            v_ids = tl.load(src_ids + (w - own_lat), mask=m_ids, other=0)
            v_w = tl.load(src_w + (w - own_lat_kw), mask=m_w, other=0)
            v = tl.where(m_lat, v_lat, tl.where(m_ids, v_ids, v_w))
            vp = tl.where(v == _SENTINEL_C, _FALLBACK_C, v)
            tl.store(own_lat_dst + w, vp, mask=m_lat)
            tl.store(own_ids_dst + (w - own_lat), vp, mask=m_ids)
            tl.store(own_w_dst + (w - own_lat_kw), vp, mask=m_w)
            for q in tl.static_range(WORLD):
                if q != rank:
                    peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                    tl.store(peer + slot_off + own_slot_base + w, vp, mask=m)
    elif pid == 0:
        for q in tl.static_range(WORLD):
            if q != rank:
                peer_addr = tl.load(args + q)
                _st_release_sys_i32(peer_addr + (slot_off + ack_off + rank) * 4, _ACK_VAL_C)

    # 2. Clear previous slot's peer ranges (skipping own unwritten range) and ACK tail back to SENTINEL.
    prev_off = prev_slot.to(tl.int64) * slot_words
    for start in range(pid * BLOCK, prev_own_start, nprog * BLOCK):
        w = start + offs
        tl.store(
            local + prev_off + w,
            tl.full([BLOCK], _SENTINEL_C, tl.int32),
            mask=w < prev_own_start,
        )
    tail_words = prev_tot_words - prev_own_end
    for start in range(pid * BLOCK, tail_words, nprog * BLOCK):
        w = start + offs
        tl.store(
            local + prev_off + prev_own_end.to(tl.int64) + w,
            tl.full([BLOCK], _SENTINEL_C, tl.int32),
            mask=w < tail_words,
        )
    if pid == 0:
        for q in tl.static_range(WORLD):
            if q != rank:
                _st_relaxed_sys_i32(local_addr + (prev_off + ack_off + q) * 4, _SENTINEL_C)
    tl.debug_barrier()
    ticket = tl.atomic_add(state + _STATE_TICKET_C, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        own_start_w = own_off * row_words
        own_end_w = (own_off + own_rows) * row_words
        tl.store(state + _STATE_SLOT_C, (slot + 1) % _SLOTS_C)
        tl.store(state + _STATE_SLOT_WORDS_BASE_C + slot, tot_words)
        tl.store(state + _STATE_OWN_START_BASE_C + slot, own_start_w)
        tl.store(state + _STATE_OWN_END_BASE_C + slot, own_end_w)
        tl.store(state + _STATE_TICKET_C, 0)

    # 3. Poll each peer q != rank (payload when sq > 0, or 1-word ACK when sq == 0).
    for q in tl.static_range(WORLD):
        if q != rank:
            sq = s0 if q == 0 else (s1 if q == 1 else (s2 if q == 2 else s3))
            oq = off0 if q == 0 else (off1 if q == 1 else (off2 if q == 2 else off3))
            if sq > 0:
                q_lat = sq * half_lat
                q_kw = sq * topk
                q_lat_kw = q_lat + q_kw
                q_words = sq * row_words
                q_base = local + slot_off + oq.to(tl.int64) * row_words
                q_lat_dst = dst_lat + oq.to(tl.int64) * half_lat
                q_ids_dst = dst_ids + oq.to(tl.int64) * topk
                q_w_dst = dst_w + oq.to(tl.int64) * topk
                for start in range(pid * BLOCK, q_words, nprog * BLOCK):
                    w = start + offs
                    m = w < q_words
                    v = tl.load(q_base + w, mask=m, other=0, volatile=True)
                    pending = tl.sum(((v == _SENTINEL_C) & m).to(tl.int32), axis=0)
                    while pending > 0:
                        v = tl.load(q_base + w, mask=m, other=0, volatile=True)
                        pending = tl.sum(((v == _SENTINEL_C) & m).to(tl.int32), axis=0)
                    m_lat = w < q_lat
                    m_ids = (w >= q_lat) & (w < q_lat_kw)
                    m_w = (w >= q_lat_kw) & m
                    tl.store(q_lat_dst + w, v, mask=m_lat)
                    tl.store(q_ids_dst + (w - q_lat), v, mask=m_ids)
                    tl.store(q_w_dst + (w - q_lat_kw), v, mask=m_w)
            elif pid == 0:
                ack_addr = local_addr + (slot_off + ack_off + q) * 4
                av = _ld_acquire_sys_i32(ack_addr)
                while av == _SENTINEL_C:
                    av = _ld_acquire_sys_i32(ack_addr)


@triton.jit(do_not_specialize=["s0", "s1", "s2", "s3", "lat", "rank", "slot_words"])
def _dep_lamport_reducescatter_ragged_kernel(
    src_i32,
    dst_f32,
    args,
    state,
    s0,
    s1,
    s2,
    s3,
    lat,
    rank,
    slot_words,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state + _STATE_SLOT_C)
    prev_slot = (slot + _PREV_SLOT_DELTA_C) % _SLOTS_C
    prev_own_words = tl.load(state + _STATE_SLOT_WORDS_BASE_C + prev_slot)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.arange(0, BLOCK)
    local_addr = tl.load(args + rank)
    local = local_addr.to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    ack_off = slot_words.to(tl.int64) - WORLD

    off0 = s0 * 0
    off1 = s0
    off2 = s0 + s1
    off3 = s0 + s1 + s2
    own_rows = tl.where(rank == 0, s0, tl.where(rank == 1, s1, tl.where(rank == 2, s2, s3)))
    own_off = tl.where(rank == 0, off0, tl.where(rank == 1, off1, tl.where(rank == 2, off2, off3)))
    own_words = own_rows * lat

    # 1. Push each peer q's slice when sq > 0, or a 1-word IPC ACK when sq == 0.
    for q in tl.static_range(WORLD):
        if q != rank:
            sq = s0 if q == 0 else (s1 if q == 1 else (s2 if q == 2 else s3))
            oq = off0 if q == 0 else (off1 if q == 1 else (off2 if q == 2 else off3))
            if sq > 0:
                q_words = sq * lat
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                src_q = src_i32 + oq.to(tl.int64) * lat
                dst_p = peer + slot_off + rank.to(tl.int64) * q_words.to(tl.int64)
                for start in range(pid * BLOCK, q_words, nprog * BLOCK):
                    w = start + offs
                    m = w < q_words
                    v = tl.load(src_q + w, mask=m, other=0)
                    vp = tl.where(v == _SENTINEL_C, _FALLBACK_C, v)
                    tl.store(dst_p + w, vp, mask=m)
            elif pid == 0:
                peer_addr = tl.load(args + q)
                _st_release_sys_i32(peer_addr + (slot_off + ack_off + rank) * 4, _ACK_VAL_C)

    # 2. Clear previous slot's peer slices and ACK tail back to SENTINEL and advance state.
    prev_off = prev_slot.to(tl.int64) * slot_words
    prev_own64 = prev_own_words.to(tl.int64)
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_own64
            for start in range(pid * BLOCK, prev_own_words, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_own_words,
                )
    if pid == 0:
        for q in tl.static_range(WORLD):
            if q != rank:
                _st_relaxed_sys_i32(local_addr + (prev_off + ack_off + q) * 4, _SENTINEL_C)
    tl.debug_barrier()
    ticket = tl.atomic_add(state + _STATE_TICKET_C, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + _STATE_SLOT_C, (slot + 1) % _SLOTS_C)
        tl.store(state + _STATE_SLOT_WORDS_BASE_C + slot, own_words)
        tl.store(state + _STATE_TICKET_C, 0)

    # 3. Accumulate ranks 0..WORLD-1 in deterministic rank order from +0.0, or poll peer ACKs.
    if own_rows > 0:
        own_words64 = own_words.to(tl.int64)
        own_src = src_i32 + own_off.to(tl.int64) * lat
        for start in range(pid * BLOCK, own_words, nprog * BLOCK):
            w = start + offs
            m = w < own_words
            acc = tl.zeros([BLOCK], dtype=tl.float32)
            for q in tl.static_range(WORLD):
                if q == rank:
                    v = tl.load(own_src + w, mask=m, other=0)
                else:
                    q_ptr = local + slot_off + q * own_words64 + w
                    v = tl.load(q_ptr, mask=m, other=0, volatile=True)
                    pending = tl.sum(((v == _SENTINEL_C) & m).to(tl.int32), axis=0)
                    while pending > 0:
                        v = tl.load(q_ptr, mask=m, other=0, volatile=True)
                        pending = tl.sum(((v == _SENTINEL_C) & m).to(tl.int32), axis=0)
                acc = acc + tl.where(m, v.to(tl.float32, bitcast=True), 0.0)
            tl.store(dst_f32 + w, acc, mask=m)
    elif pid == 0:
        for q in tl.static_range(WORLD):
            if q != rank:
                ack_addr = local_addr + (slot_off + ack_off + q) * 4
                av = _ld_acquire_sys_i32(ack_addr)
                while av == _SENTINEL_C:
                    av = _ld_acquire_sys_i32(ack_addr)


def _launch_allgather_ragged(
    latent: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    sizes: list[int],
    lam: DepLamportRagged,
    warmup_specs: list[_WarmupSpec] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, lat = latent.shape
    topk = ids.shape[1]
    assert lam.fits_sizes(sizes) and sizes[lam.rank] == rows
    assert latent.dtype == torch.bfloat16 and lat == lam.latent and lat % 2 == 0
    assert ids.dtype == torch.int32 and ids.shape == (rows, topk) and topk == lam.topk
    assert weights.dtype == torch.float32 and weights.shape == (rows, topk)
    latent_i32 = _as_i32_view(latent)
    ids = ids.contiguous()
    weights = weights.contiguous()
    total_rows = sum(sizes)
    s0 = sizes[0]
    s1 = sizes[1]
    s2 = sizes[2] if lam.world > 2 else 0
    s3 = sizes[3] if lam.world > 3 else 0
    dev = latent.device
    out_lat = torch.empty((total_rows, lat), dtype=torch.bfloat16, device=dev)
    out_ids = torch.empty((total_rows, topk), dtype=torch.int32, device=dev)
    out_w = torch.empty((total_rows, topk), dtype=torch.float32, device=dev)
    pdl = _ENABLE_PDL
    _dispatch_or_record(
        _dep_lamport_allgather_ragged_kernel,
        (64,),
        (
            latent_i32,
            ids,
            weights.view(torch.int32),
            out_lat.view(torch.int32),
            out_ids,
            out_w.view(torch.int32),
            lam.ag.args,
            lam.ag.state,
            s0,
            s1,
            s2,
            s3,
            lat // 2,
            topk,
            lam.rank,
            lam.ag.max_words,
        ),
        dict(
            WORLD=lam.world,
            BLOCK=1024,
            USE_PDL=pdl,
            num_warps=8,
            launch_pdl=pdl,
        ),
        warmup_specs,
    )
    return out_lat, out_ids, out_w


def dep_lamport_allgather_ragged(
    latent: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    sizes: list[int],
    lam: DepLamportRagged,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ragged NVLink P2P packed AllGather of `(latent, ids, weights)` across `lam.world` ranks."""
    return _launch_allgather_ragged(latent, ids, weights, sizes, lam)


def _launch_reducescatter_ragged(
    mixed: torch.Tensor,
    sizes: list[int],
    lam: DepLamportRagged,
    warmup_specs: list[_WarmupSpec] | None = None,
) -> torch.Tensor:
    total_rows, lat = mixed.shape
    assert lam.rs is not None and lam.fits_rs_sizes(sizes)
    assert mixed.dtype == torch.float32 and lat == lam.latent and total_rows == sum(sizes)
    mixed = mixed.contiguous()
    s0 = sizes[0]
    s1 = sizes[1]
    s2 = sizes[2] if lam.world > 2 else 0
    s3 = sizes[3] if lam.world > 3 else 0
    own_rows = sizes[lam.rank]
    out = torch.empty((own_rows, lat), dtype=torch.float32, device=mixed.device)
    pdl = _ENABLE_PDL
    _dispatch_or_record(
        _dep_lamport_reducescatter_ragged_kernel,
        (_ragged_grid(total_rows),),
        (
            mixed.view(torch.int32),
            out,
            lam.rs.args,
            lam.rs.state,
            s0,
            s1,
            s2,
            s3,
            lat,
            lam.rank,
            lam.rs.max_words,
        ),
        dict(
            WORLD=lam.world,
            BLOCK=1024,
            USE_PDL=pdl,
            num_warps=8,
            launch_pdl=pdl,
        ),
        warmup_specs,
    )
    return out


def dep_lamport_reducescatter_ragged(
    mixed: torch.Tensor, sizes: list[int], lam: DepLamportRagged
) -> torch.Tensor:
    """Ragged NVLink P2P FP32 ReduceScatter across `lam.world` DEP ranks."""
    return _launch_reducescatter_ragged(mixed, sizes, lam)


@triton.jit(do_not_specialize=["s0", "s1", "s2", "s3", "rank", "slot_words", "eps", "padded_rows"])
def _dep_lamport_reducescatter_ragged_rmsnorm_kernel(
    src_i32,
    norm_w,
    gs_ptr,
    dst_bf16,
    dst_quant_bytes,
    dst_sf,
    args,
    state,
    s0,
    s1,
    s2,
    s3,
    padded_rows,
    rank,
    slot_words,
    eps,
    L: tl.constexpr,
    L_PAD: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    QUANT_NVFP4: tl.constexpr,
    QUANT_FP8: tl.constexpr,
    WIRE_BF16: tl.constexpr,
    USE_PDL: tl.constexpr,
    NUM_WARPS: tl.constexpr,
):
    """Fused ragged Lamport ReduceScatter + BF16-rounded RMSNorm (+ inline FP8/NVFP4 quant)."""
    N_BLK: tl.constexpr = L // 16
    N_BLK_PAD: tl.constexpr = L_PAD // 16
    HALF_L: tl.constexpr = L // 2
    HALF_L_PAD: tl.constexpr = L_PAD // 2
    ROW_W: tl.constexpr = HALF_L if WIRE_BF16 else L
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state + _STATE_SLOT_C)
    prev_slot = (slot + _PREV_SLOT_DELTA_C) % _SLOTS_C
    prev_own_words = tl.load(state + _STATE_SLOT_WORDS_BASE_C + prev_slot)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.arange(0, BLOCK)
    local_addr = tl.load(args + rank)
    local = local_addr.to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    ack_off = slot_words.to(tl.int64) - WORLD

    off0 = s0 * 0
    off1 = s0
    off2 = s0 + s1
    off3 = s0 + s1 + s2
    own_rows = tl.where(rank == 0, s0, tl.where(rank == 1, s1, tl.where(rank == 2, s2, s3)))
    own_off = tl.where(rank == 0, off0, tl.where(rank == 1, off1, tl.where(rank == 2, off2, off3)))
    own_words = own_rows * ROW_W

    # 1. Push each peer q's slice in row-strided order when sq > 0, or a 1-word ACK when sq == 0.
    cols = tl.arange(0, L_PAD)
    col_ok = cols < L
    half_cols = tl.arange(0, HALF_L_PAD)
    half_ok = half_cols < HALF_L
    for q in tl.static_range(WORLD):
        if q != rank:
            sq = s0 if q == 0 else (s1 if q == 1 else (s2 if q == 2 else s3))
            oq = off0 if q == 0 else (off1 if q == 1 else (off2 if q == 2 else off3))
            if sq > 0:
                q_words64 = sq.to(tl.int64) * ROW_W
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                src_q = src_i32 + oq.to(tl.int64) * L
                dst_p = peer + slot_off + rank.to(tl.int64) * q_words64
                for row in range(pid, sq, nprog):
                    row64 = row.to(tl.int64)
                    v = tl.load(src_q + row64 * L + cols, mask=col_ok, other=0)
                    if WIRE_BF16:
                        v_bf = v.to(tl.float32, bitcast=True).to(tl.bfloat16)
                        v_e, v_o = tl.split(tl.reshape(v_bf, [HALF_L_PAD, 2]))
                        lo = v_e.to(tl.uint16, bitcast=True).to(tl.int32)
                        hi = v_o.to(tl.uint16, bitcast=True).to(tl.int32)
                        vp = lo | (hi << 16)
                        vp = tl.where(vp == _SENTINEL_C, _FALLBACK_C, vp)
                        tl.store(dst_p + row64 * HALF_L + half_cols, vp, mask=half_ok)
                    else:
                        vp = tl.where(v == _SENTINEL_C, _FALLBACK_C, v)
                        tl.store(dst_p + row64 * L + cols, vp, mask=col_ok)
            elif pid == 0:
                peer_addr = tl.load(args + q)
                _st_release_sys_i32(peer_addr + (slot_off + ack_off + rank) * 4, _ACK_VAL_C)

    # 2. Clear previous slot's peer slices and ACK tail back to SENTINEL and advance state.
    prev_off = prev_slot.to(tl.int64) * slot_words
    prev_own64 = prev_own_words.to(tl.int64)
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_own64
            for start in range(pid * BLOCK, prev_own_words, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_own_words,
                )
    if pid == 0:
        for q in tl.static_range(WORLD):
            if q != rank:
                _st_relaxed_sys_i32(local_addr + (prev_off + ack_off + q) * 4, _SENTINEL_C)
    tl.debug_barrier()
    ticket = tl.atomic_add(state + _STATE_TICKET_C, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + _STATE_SLOT_C, (slot + 1) % _SLOTS_C)
        tl.store(state + _STATE_SLOT_WORDS_BASE_C + slot, own_words)
        tl.store(state + _STATE_TICKET_C, 0)

    # 3. Poll + deterministic rank-order sum + RMSNorm (+ inline quant), or poll peer ACKs.
    if own_rows > 0:
        wn = tl.load(norm_w + cols, mask=col_ok, other=0.0).to(tl.float32)
        own_words64 = own_words.to(tl.int64)
        own_src = src_i32 + own_off.to(tl.int64) * L
        if QUANT_NVFP4:
            gs = tl.load(gs_ptr)
            inv_gs = _rcp_approx(gs)
            rcp_6 = _rcp_approx(tl.full([N_BLK_PAD], 6.0, tl.float32))
            blk = tl.arange(0, N_BLK_PAD)
            blk_ok = blk < N_BLK
        if QUANT_FP8:
            inv_fp8_s = tl.math.div_rn(1.0, tl.load(gs_ptr))

        for row in range(pid, own_rows, nprog):
            row64 = row.to(tl.int64)
            row_off = row64 * L
            acc = tl.zeros([L_PAD], tl.float32)
            for q in tl.static_range(WORLD):
                if q == rank:
                    v = tl.load(own_src + row_off + cols, mask=col_ok, other=0)
                    acc = acc + tl.where(col_ok, v.to(tl.float32, bitcast=True), 0.0)
                elif WIRE_BF16:
                    q_ptr = local + slot_off + q * own_words64 + row64 * HALF_L + half_cols
                    vp = tl.load(q_ptr, mask=half_ok, other=0, volatile=True)
                    pending = tl.sum(((vp == _SENTINEL_C) & half_ok).to(tl.int32), axis=0)
                    while pending > 0:
                        vp = tl.load(q_ptr, mask=half_ok, other=0, volatile=True)
                        pending = tl.sum(((vp == _SENTINEL_C) & half_ok).to(tl.int32), axis=0)
                    if HALF_L_PAD < NUM_WARPS * 32:
                        tl.debug_barrier()
                        vp = tl.load(q_ptr, mask=half_ok, other=0, volatile=True)
                    lo_f = (vp & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                    hi_f = (
                        ((vp >> 16) & 0xFFFF)
                        .to(tl.uint16)
                        .to(tl.bfloat16, bitcast=True)
                        .to(tl.float32)
                    )
                    vf = tl.reshape(tl.join(lo_f, hi_f), [L_PAD])
                    acc = acc + tl.where(col_ok, vf, 0.0)
                else:
                    q_ptr = local + slot_off + q * own_words64 + row_off + cols
                    v = tl.load(q_ptr, mask=col_ok, other=0, volatile=True)
                    pending = tl.sum(((v == _SENTINEL_C) & col_ok).to(tl.int32), axis=0)
                    while pending > 0:
                        v = tl.load(q_ptr, mask=col_ok, other=0, volatile=True)
                        pending = tl.sum(((v == _SENTINEL_C) & col_ok).to(tl.int32), axis=0)
                    if L_PAD < NUM_WARPS * 32:
                        tl.debug_barrier()
                        v = tl.load(q_ptr, mask=col_ok, other=0, volatile=True)
                    acc = acc + tl.where(col_ok, v.to(tl.float32, bitcast=True), 0.0)
            x_bf = tl.where(col_ok, acc.to(tl.bfloat16).to(tl.float32), 0.0)
            inv = tl.math.rsqrt(tl.sum(x_bf * x_bf, axis=0) * (1.0 / L) + eps)
            normed = (x_bf * inv).to(tl.bfloat16).to(tl.float32)
            out_bf = (normed * wn).to(tl.bfloat16)
            tl.store(dst_bf16 + row_off + cols, out_bf, mask=col_ok)
            if QUANT_FP8:
                q_fp8 = _f32_to_e4m3_preserve_nan(out_bf.to(tl.float32) * inv_fp8_s)
                tl.store(
                    dst_quant_bytes + row_off + cols, q_fp8.to(tl.uint8, bitcast=True), mask=col_ok
                )
            if QUANT_NVFP4:
                codes, sf_u8 = _nvfp4_quant_row(
                    tl.where(col_ok, out_bf.to(tl.float32), 0.0),
                    gs,
                    inv_gs,
                    rcp_6,
                    N_BLK_PAD,
                    HALF_L_PAD,
                )
                tl.store(
                    dst_quant_bytes + row64 * HALF_L + half_cols, codes.to(tl.uint8), mask=half_ok
                )
                tl.store(dst_sf + _sf_swizzle_offset(row64, blk, N_BLK), sf_u8, mask=blk_ok)

        if QUANT_NVFP4:
            z_sf = tl.zeros([N_BLK_PAD], tl.uint8)
            for prow in range(own_rows + pid, padded_rows, nprog):
                p64 = prow.to(tl.int64)
                tl.store(dst_sf + _sf_swizzle_offset(p64, blk, N_BLK), z_sf, mask=blk_ok)
    elif pid == 0:
        for q in tl.static_range(WORLD):
            if q != rank:
                ack_addr = local_addr + (slot_off + ack_off + q) * 4
                av = _ld_acquire_sys_i32(ack_addr)
                while av == _SENTINEL_C:
                    av = _ld_acquire_sys_i32(ack_addr)


def _launch_reducescatter_ragged_rmsnorm(
    mixed: torch.Tensor,
    sizes: list[int],
    norm_weight: torch.Tensor,
    eps: float,
    lam: DepLamportRagged,
    quant_kind: str = "none",
    scale: torch.Tensor | None = None,
    wire_bf16: bool = False,
    warmup_specs: list[_WarmupSpec] | None = None,
) -> (
    torch.Tensor
    | tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
):
    total_rows, lat = mixed.shape
    assert lam.fits_rs_sizes(sizes, wire_bf16=wire_bf16)
    assert mixed.dtype == torch.float32 and lat == lam.latent and total_rows == sum(sizes)
    assert lat > 0 and lat % 64 == 0
    if (
        wire_bf16
        and warmup_specs is None
        and lam.rubin_rs_bf16 is not None
        and max(sizes) <= lam.rubin_rs_bf16.max_rows
    ):
        rs_ctas = 848 if max(sizes) >= 4096 else 424
        return rubin_dep_reducescatter_ragged_bf16_rmsnorm(
            mixed,
            sizes,
            norm_weight,
            eps,
            lam.rubin_rs_bf16,
            quant_kind=quant_kind,
            scale=scale,
            max_ctas=rs_ctas,
        )
    assert lam.rs is not None
    mixed = mixed.contiguous()
    norm_weight = norm_weight.contiguous()
    s0 = sizes[0]
    s1 = sizes[1]
    s2 = sizes[2] if lam.world > 2 else 0
    s3 = sizes[3] if lam.world > 3 else 0
    own_rows = sizes[lam.rank]
    dev = mixed.device
    out_bf16 = torch.empty((own_rows, lat), dtype=torch.bfloat16, device=dev)
    quant_nvfp4 = quant_kind == "nvfp4"
    quant_fp8 = quant_kind == "fp8"
    if quant_nvfp4:
        assert scale is not None
        out_q = torch.empty((own_rows, lat // 2), dtype=torch.uint8, device=dev)
        out_sf = torch.empty(
            _aq_padded_rows(own_rows) * _aq_padded_scale_cols(lat), dtype=torch.uint8, device=dev
        )
        dst_quant_bytes = out_q
        dst_sf = out_sf
        gs_ptr = scale
        p_rows = _aq_padded_rows(own_rows)
    elif quant_fp8:
        assert scale is not None
        out_q = torch.empty((own_rows, lat), dtype=torch.float8_e4m3fn, device=dev)
        out_sf = None
        dst_quant_bytes = out_q.view(torch.uint8)
        dst_sf = out_bf16.view(torch.uint8)
        gs_ptr = scale
        p_rows = own_rows
    else:
        out_q = None
        out_sf = None
        dst_quant_bytes = out_bf16.view(torch.uint8)
        dst_sf = out_bf16.view(torch.uint8)
        gs_ptr = norm_weight
        p_rows = own_rows
    l_pad = triton.next_power_of_2(lat)
    pdl = _ENABLE_PDL
    use_wire_bf16 = bool(wire_bf16)
    poll_elems = (l_pad // 2) if use_wire_bf16 else l_pad
    n_warps = min(8, max(1, poll_elems // 32))
    _dispatch_or_record(
        _dep_lamport_reducescatter_ragged_rmsnorm_kernel,
        (_ragged_grid(total_rows),),
        (
            mixed.view(torch.int32),
            norm_weight,
            gs_ptr,
            out_bf16,
            dst_quant_bytes,
            dst_sf,
            lam.rs.args,
            lam.rs.state,
            s0,
            s1,
            s2,
            s3,
            p_rows,
            lam.rank,
            lam.rs.max_words,
            float(eps),
        ),
        dict(
            L=lat,
            L_PAD=l_pad,
            WORLD=lam.world,
            BLOCK=1024,
            QUANT_NVFP4=quant_nvfp4,
            QUANT_FP8=quant_fp8,
            WIRE_BF16=use_wire_bf16,
            USE_PDL=pdl,
            NUM_WARPS=n_warps,
            num_warps=n_warps,
            launch_pdl=pdl,
        ),
        warmup_specs,
    )
    if quant_nvfp4:
        return out_bf16, out_q, out_sf
    if quant_fp8:
        return out_bf16, out_q
    return out_bf16


def dep_lamport_reducescatter_ragged_rmsnorm(
    mixed: torch.Tensor,
    sizes: list[int],
    norm_weight: torch.Tensor,
    eps: float,
    lam: DepLamportRagged,
    *,
    wire_bf16: bool = False,
) -> torch.Tensor:
    """Fused ragged Lamport ReduceScatter + BF16-rounded RMSNorm."""
    return _launch_reducescatter_ragged_rmsnorm(
        mixed, sizes, norm_weight, eps, lam, quant_kind="none", wire_bf16=wire_bf16
    )


def dep_lamport_reducescatter_ragged_rmsnorm_fp8(
    mixed: torch.Tensor,
    sizes: list[int],
    norm_weight: torch.Tensor,
    eps: float,
    fp8_scale: torch.Tensor,
    lam: DepLamportRagged,
    *,
    wire_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ragged Lamport ReduceScatter + BF16-rounded RMSNorm + FP8 E4M3 quantization."""
    return _launch_reducescatter_ragged_rmsnorm(
        mixed,
        sizes,
        norm_weight,
        eps,
        lam,
        quant_kind="fp8",
        scale=fp8_scale,
        wire_bf16=wire_bf16,
    )


def dep_lamport_reducescatter_ragged_rmsnorm_nvfp4(
    mixed: torch.Tensor,
    sizes: list[int],
    norm_weight: torch.Tensor,
    eps: float,
    nvfp4_inv_scale: torch.Tensor,
    lam: DepLamportRagged,
    *,
    wire_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused ragged Lamport ReduceScatter + BF16-rounded RMSNorm + 128x4 NVFP4 quantization."""
    return _launch_reducescatter_ragged_rmsnorm(
        mixed,
        sizes,
        norm_weight,
        eps,
        lam,
        quant_kind="nvfp4",
        scale=nvfp4_inv_scale,
        wire_bf16=wire_bf16,
    )


@triton.jit(
    do_not_specialize=[
        "s0",
        "s1",
        "s2",
        "s3",
        "topk",
        "rank",
        "slot_words",
    ]
)
def _dep_lamport_allgather_ragged_nvfp4_kernel(
    src_bf16,
    gs_ptr,
    src_ids,
    src_w,
    dst_q_i32,
    dst_sf_i32,
    dst_ids,
    dst_w,
    args,
    state,
    s0,
    s1,
    s2,
    s3,
    topk,
    rank,
    slot_words,
    L: tl.constexpr,
    L_PAD: tl.constexpr,
    ROW_TILE: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_WARPS: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Ragged NVLink P2P fused BF16->NVFP4 quantize + packed AllGather(x_q, x_sf, ids, weights)."""
    tl.static_assert(ROW_TILE >= NUM_WARPS * 32)
    Q_WORDS: tl.constexpr = L // 8
    SF_WORDS: tl.constexpr = L // 64
    Q_PAD: tl.constexpr = L_PAD // 8
    SF_PAD: tl.constexpr = L_PAD // 64
    N_BLK_PAD: tl.constexpr = L_PAD // 16
    HALF_L_PAD: tl.constexpr = L_PAD // 2
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state + _STATE_SLOT_C)
    prev_slot = (slot + _PREV_SLOT_DELTA_C) % _SLOTS_C
    prev_tot_words = tl.load(state + _STATE_SLOT_WORDS_BASE_C + prev_slot)
    prev_own_start = tl.load(state + _STATE_OWN_START_BASE_C + prev_slot)
    prev_own_end = tl.load(state + _STATE_OWN_END_BASE_C + prev_slot)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    local_addr = tl.load(args + rank)
    local = local_addr.to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    ack_off = slot_words.to(tl.int64) - WORLD
    row_words = Q_WORDS + SF_WORDS + 2 * topk

    off0 = s0 * 0
    off1 = s0
    off2 = s0 + s1
    off3 = s0 + s1 + s2
    tot_rows = (s0 + s1) if WORLD == 2 else (off3 + s3)
    tot_words = tot_rows * row_words

    own_rows = tl.where(rank == 0, s0, tl.where(rank == 1, s1, tl.where(rank == 2, s2, s3)))
    own_off = tl.where(rank == 0, off0, tl.where(rank == 1, off1, tl.where(rank == 2, off2, off3)))

    q_idx = tl.arange(0, Q_PAD)
    q_ok = q_idx < Q_WORDS
    sf_idx = tl.arange(0, SF_PAD)
    sf_ok = sf_idx < SF_WORDS
    k_offs = tl.arange(0, 32)
    k_ok = k_offs < topk

    # 1. Quantize own rows and push to peers, or send a 1-word IPC ACK when own_rows == 0.
    if own_rows > 0:
        gs = tl.load(gs_ptr)
        inv_gs = _rcp_approx(gs)
        rcp_6 = _rcp_approx(tl.full([N_BLK_PAD], 6.0, tl.float32))
        cols = tl.arange(0, L_PAD)
        col_ok = cols < L
        for r in range(pid, own_rows, nprog):
            r64 = r.to(tl.int64)
            gr = own_off.to(tl.int64) + r64
            x_f = tl.load(src_bf16 + r64 * L + cols, mask=col_ok, other=0.0).to(tl.float32)
            codes, sf_u8 = _nvfp4_quant_row(x_f, gs, inv_gs, rcp_6, N_BLK_PAD, HALF_L_PAD)
            q_w = _pack_u8_to_i32(codes, Q_PAD)
            sf_w = _pack_u8_to_i32(sf_u8.to(tl.int32), SF_PAD)
            iv = tl.load(src_ids + r64 * topk + k_offs, mask=k_ok, other=0)
            wv = tl.load(src_w + r64 * topk + k_offs, mask=k_ok, other=0)
            qp = tl.where(q_w == _SENTINEL_C, _FALLBACK_FP4_C, q_w)
            sfp = tl.where(sf_w == _SENTINEL_C, _FALLBACK_C, sf_w)
            ip = tl.where(iv == _SENTINEL_C, _FALLBACK_C, iv)
            wp = tl.where(wv == _SENTINEL_C, _FALLBACK_C, wv)
            tl.store(dst_q_i32 + gr * Q_WORDS + q_idx, qp, mask=q_ok)
            tl.store(dst_sf_i32 + gr * SF_WORDS + sf_idx, sfp, mask=sf_ok)
            tl.store(dst_ids + gr * topk + k_offs, ip, mask=k_ok)
            tl.store(dst_w + gr * topk + k_offs, wp, mask=k_ok)
            row_base = gr * row_words
            for q in tl.static_range(WORLD):
                if q != rank:
                    peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                    p_row = peer + slot_off + row_base
                    tl.store(p_row + q_idx, qp, mask=q_ok)
                    tl.store(p_row + Q_WORDS + sf_idx, sfp, mask=sf_ok)
                    tl.store(p_row + Q_WORDS + SF_WORDS + k_offs, ip, mask=k_ok)
                    tl.store(p_row + Q_WORDS + SF_WORDS + topk + k_offs, wp, mask=k_ok)
    elif pid == 0:
        for q in tl.static_range(WORLD):
            if q != rank:
                peer_addr = tl.load(args + q)
                _st_release_sys_i32(peer_addr + (slot_off + ack_off + rank) * 4, _ACK_VAL_C)

    # 2. Clear previous slot's peer ranges and ACK tail back to SENTINEL and advance state.
    offs = tl.arange(0, BLOCK)
    prev_off = prev_slot.to(tl.int64) * slot_words
    for start in range(pid * BLOCK, prev_own_start, nprog * BLOCK):
        w = start + offs
        tl.store(
            local + prev_off + w,
            tl.full([BLOCK], _SENTINEL_C, tl.int32),
            mask=w < prev_own_start,
        )
    tail_words = prev_tot_words - prev_own_end
    for start in range(pid * BLOCK, tail_words, nprog * BLOCK):
        w = start + offs
        tl.store(
            local + prev_off + prev_own_end.to(tl.int64) + w,
            tl.full([BLOCK], _SENTINEL_C, tl.int32),
            mask=w < tail_words,
        )
    if pid == 0:
        for q in tl.static_range(WORLD):
            if q != rank:
                _st_relaxed_sys_i32(local_addr + (prev_off + ack_off + q) * 4, _SENTINEL_C)
    tl.debug_barrier()
    ticket = tl.atomic_add(state + _STATE_TICKET_C, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        own_start_w = own_off * row_words
        own_end_w = (own_off + own_rows) * row_words
        tl.store(state + _STATE_SLOT_C, (slot + 1) % _SLOTS_C)
        tl.store(state + _STATE_SLOT_WORDS_BASE_C + slot, tot_words)
        tl.store(state + _STATE_OWN_START_BASE_C + slot, own_start_w)
        tl.store(state + _STATE_OWN_END_BASE_C + slot, own_end_w)
        tl.store(state + _STATE_TICKET_C, 0)

    # 3. Poll each peer q != rank with one unified CTA-wide tile (one owner per word, zero warp
    #    divergence across bar.sync), then unpack all four fields from registers.
    row_offs = tl.arange(0, ROW_TILE)
    row_ok = row_offs < row_words
    m_q = row_offs < Q_WORDS
    m_sf = (row_offs >= Q_WORDS) & (row_offs < Q_WORDS + SF_WORDS)
    m_ids = (row_offs >= Q_WORDS + SF_WORDS) & (row_offs < Q_WORDS + SF_WORDS + topk)
    m_w = (row_offs >= Q_WORDS + SF_WORDS + topk) & row_ok
    for q in tl.static_range(WORLD):
        if q != rank:
            sq = s0 if q == 0 else (s1 if q == 1 else (s2 if q == 2 else s3))
            oq = off0 if q == 0 else (off1 if q == 1 else (off2 if q == 2 else off3))
            if sq > 0:
                for r in range(pid, sq, nprog):
                    gr = oq.to(tl.int64) + r.to(tl.int64)
                    p_row = local + slot_off + gr * row_words
                    v = tl.load(p_row + row_offs, mask=row_ok, other=0, volatile=True)
                    pending = tl.sum(((v == _SENTINEL_C) & row_ok).to(tl.int32), axis=0)
                    while pending > 0:
                        v = tl.load(p_row + row_offs, mask=row_ok, other=0, volatile=True)
                        pending = tl.sum(((v == _SENTINEL_C) & row_ok).to(tl.int32), axis=0)
                    tl.store(dst_q_i32 + gr * Q_WORDS + row_offs, v, mask=m_q)
                    tl.store(dst_sf_i32 + gr * SF_WORDS + (row_offs - Q_WORDS), v, mask=m_sf)
                    tl.store(dst_ids + gr * topk + (row_offs - (Q_WORDS + SF_WORDS)), v, mask=m_ids)
                    tl.store(
                        dst_w + gr * topk + (row_offs - (Q_WORDS + SF_WORDS + topk)), v, mask=m_w
                    )
            elif pid == 0:
                ack_addr = local_addr + (slot_off + ack_off + q) * 4
                av = _ld_acquire_sys_i32(ack_addr)
                while av == _SENTINEL_C:
                    av = _ld_acquire_sys_i32(ack_addr)


def _launch_allgather_ragged_nvfp4(
    latent: torch.Tensor,
    inv_scale_1: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    sizes: list[int],
    lam: DepLamportRagged,
    warmup_specs: list[_WarmupSpec] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, lat = latent.shape
    topk = ids.shape[1]
    assert lam.fits_sizes(sizes) and sizes[lam.rank] == rows
    assert latent.dtype == torch.bfloat16 and lat == lam.latent and lat % 64 == 0 and topk <= 32
    assert ids.dtype == torch.int32 and ids.shape == (rows, topk) and topk == lam.topk
    assert weights.dtype == torch.float32 and weights.shape == (rows, topk)
    if (
        warmup_specs is None
        and lam.rubin_ag is not None
        and lat % 256 == 0
        and max(sizes) <= lam.rubin_ag.max_rows
    ):
        return rubin_dep_allgather_ragged_nvfp4(
            latent, inv_scale_1, ids, weights, sizes, lam.rubin_ag
        )
    latent = latent.contiguous()
    ids = ids.contiguous()
    weights = weights.contiguous()
    total_rows = sum(sizes)
    s0 = sizes[0]
    s1 = sizes[1]
    s2 = sizes[2] if lam.world > 2 else 0
    s3 = sizes[3] if lam.world > 3 else 0
    dev = latent.device
    out_q = torch.empty((total_rows, lat // 2), dtype=torch.uint8, device=dev)
    out_sf = torch.empty((total_rows, lat // 16), dtype=torch.uint8, device=dev)
    out_ids = torch.empty((total_rows, topk), dtype=torch.int32, device=dev)
    out_w = torch.empty((total_rows, topk), dtype=torch.float32, device=dev)
    num_warps = 8
    row_tile = triton.next_power_of_2(max(32 * num_warps, lat // 8 + lat // 64 + 64))
    pdl = _ENABLE_PDL
    _dispatch_or_record(
        _dep_lamport_allgather_ragged_nvfp4_kernel,
        (_ragged_grid(total_rows),),
        (
            latent,
            inv_scale_1,
            ids,
            weights.view(torch.int32),
            out_q.view(torch.int32),
            out_sf.view(torch.int32),
            out_ids,
            out_w.view(torch.int32),
            lam.ag.args,
            lam.ag.state,
            s0,
            s1,
            s2,
            s3,
            topk,
            lam.rank,
            lam.ag.max_words,
        ),
        dict(
            L=lat,
            L_PAD=triton.next_power_of_2(lat),
            ROW_TILE=row_tile,
            WORLD=lam.world,
            BLOCK=1024,
            NUM_WARPS=num_warps,
            USE_PDL=pdl,
            num_warps=num_warps,
            launch_pdl=pdl,
        ),
        warmup_specs,
    )
    return out_q, out_sf.view(-1), out_ids, out_w


def dep_lamport_allgather_ragged_nvfp4(
    latent: torch.Tensor,
    inv_scale_1: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    sizes: list[int],
    lam: DepLamportRagged,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ragged fused BF16->NVFP4 quantize + NVLink P2P AllGather(x_q, x_sf, ids, weights).

    Returns `x_sf` as flattened unpadded row-major `[sum(sizes), latent // 16]` E4M3 bytes.
    All TP ranks and consumers must pass the identical calibrated `inv_scale_1`.
    """
    return _launch_allgather_ragged_nvfp4(latent, inv_scale_1, ids, weights, sizes, lam)


def build_dep_lamport_ragged(
    mapping: Mapping,
    latent: int,
    topk: int,
    max_rank_rows: int,
    max_total_rows: int,
    device: torch.device,
) -> DepLamportRagged | None:
    """Build and warm up dedicated IPC rings for ragged DEP packed AllGather and ReduceScatter.

    All TP ranks must invoke this function collectively with identical arguments before CUDA
    graph capture, and keep the handle alive past destruction of every referencing CUDA graph.
    Returns `None` if geometry disagrees across ranks, AG ring setup fails, or consensus warmup
    fails. If only RS ring setup fails, returns an AG-only handle (`rs=None`, `max_rs_rank_rows=0`).
    """
    rank, world = mapping.tp_rank, mapping.tp_size
    if world not in (2, 4):
        return None
    from tensorrt_llm._torch.distributed.communicator import Distributed

    dist = Distributed.get(mapping)
    local_valid = latent % 2 == 0 and topk > 0 and max_rank_rows > 0 and max_total_rows > 0
    geom = (world, latent, topk, max_rank_rows, max_total_rows, local_valid)
    all_geoms = dist.tp_allgather(geom)
    if not local_valid or any(g != geom for g in all_geoms):
        return None
    with _cuda_device_ctx(device):
        ag = None
        rs = None
        max_rs_rank = min(max_rank_rows, max_total_rows, 8192)
        alloc_ok = False
        try:
            max_ag_words = max_total_rows * (latent // 2 + 2 * topk) + world
            ag = _build_ring(mapping, max_ag_words, device)
            if ag is not None:
                max_rs_words = world * max_rs_rank * latent + world
                try:
                    rs = _build_ring(mapping, max_rs_words, device)
                except _RING_INIT_ERRORS as rs_err:
                    logger.warning(
                        f"Nemotron Shortcut DEP Ragged RS ring disabled ({type(rs_err).__name__}: {rs_err})"
                    )
                    rs = None
                torch.cuda.synchronize()
                alloc_ok = True
        except _RING_INIT_ERRORS as error:
            logger.warning(
                f"Nemotron Shortcut DEP Ragged Lamport init disabled ({type(error).__name__}: {error})"
            )
        all_ok = all(dist.tp_allgather(alloc_ok))
        all_rs = all(dist.tp_allgather(rs is not None)) if all_ok else False
        if not all_ok or ag is None:
            _close_rings((ag, rs), mapping=mapping)
            return None
        if not all_rs:
            _close_rings((rs,), mapping=mapping)
            rs = None
        rubin_ag = None
        rubin_rs_bf16 = None
        rubin_cap = min(max_rank_rows, max_total_rows, 16384)
        sm107_local = is_sm107(device) and torch.cuda.get_device_capability(0) == (10, 7)
        want_ag_local = bool(
            sm107_local
            and _RUBIN_RAGGED_SC_AG
            and latent % 256 == 0
            and topk <= 32
            and rubin_cap > 0
        )
        want_rs_local = bool(
            sm107_local
            and rs is not None
            and _RUBIN_RAGGED_SC_RS_BF16
            and latent % 64 == 0
            and rubin_cap > 0
        )
        from .rubin_dep_lamport import _SM107_RAGGED_RS_V2 as _v2_pref

        prefs = dist.tp_allgather((want_ag_local, want_rs_local, bool(_v2_pref)))
        agree_ag = all(p[0] for p in prefs)
        agree_rs = all(p[1] for p in prefs)
        agree_v2 = all(p[2] for p in prefs)
        if agree_ag:
            ag_compile_ok = False
            try:
                seen_sb = {
                    _ag_v2_split_and_block(latent, topk, pr, max_ctas=424)
                    for pr in range(1, rubin_cap + 1)
                }
                for rs_v, blk_v in sorted(seen_sb):
                    _compile_dep_ragged_sc_ag_nvfp4(latent, topk, world, rs_v, blk_v, 424, phase=1)
                    _compile_dep_ragged_sc_ag_nvfp4(latent, topk, world, rs_v, blk_v, 424, phase=2)
                ag_compile_ok = True
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"Rubin ragged self-clean AG compile disabled: {exc}")
            if all(dist.tp_allgather(ag_compile_ok)):
                rubin_ag = build_rubin_dep_ragged_sc_ag(mapping, latent, topk, rubin_cap, device)
                if not all(dist.tp_allgather(rubin_ag is not None)):
                    _close_rings((rubin_ag,), mapping=mapping)
                    rubin_ag = None
        if agree_rs:
            rubin_rs_bf16 = build_rubin_dep_ragged_sc_rs_bf16(
                mapping, latent, rubin_cap, device, use_v2=agree_v2
            )
            if not all(dist.tp_allgather(rubin_rs_bf16 is not None)):
                _close_rings((rubin_rs_bf16,), mapping=mapping)
                rubin_rs_bf16 = None
        eff_rs_rows = max_rs_rank if rs is not None else 0
        lam = DepLamportRagged(
            rank=rank,
            world=world,
            max_rank_rows=max_rank_rows,
            max_total_rows=max_total_rows,
            latent=latent,
            topk=topk,
            ag=ag,
            rs=rs,
            max_rs_rank_rows=eff_rs_rows,
            rubin_rs_bf16=rubin_rs_bf16,
            rubin_ag=rubin_ag,
        )

        def _prepare_warmup(specs: list[_WarmupSpec]) -> None:
            warm_sizes = _select_ragged_warm_sizes(world, max_rank_rows, max_total_rows)
            w_r = warm_sizes[rank]
            w_lat = torch.zeros((w_r, latent), dtype=torch.bfloat16, device=device)
            w_ids = torch.zeros((w_r, topk), dtype=torch.int32, device=device)
            w_w = torch.zeros((w_r, topk), dtype=torch.float32, device=device)
            _launch_allgather_ragged(w_lat, w_ids, w_w, warm_sizes, lam, warmup_specs=specs)
            if latent % 64 == 0 and topk <= 32:
                w_gs = torch.ones((1,), dtype=torch.float32, device=device)
                _launch_allgather_ragged_nvfp4(
                    w_lat, w_gs, w_ids, w_w, warm_sizes, lam, warmup_specs=specs
                )
            if rs is not None:
                w_mix = torch.zeros((sum(warm_sizes), latent), dtype=torch.float32, device=device)
                _launch_reducescatter_ragged(w_mix, warm_sizes, lam, warmup_specs=specs)
                if latent % 64 == 0:
                    w_nw = torch.ones((latent,), dtype=torch.bfloat16, device=device)
                    w_gs = torch.ones((1,), dtype=torch.float32, device=device)
                    for wire_bf16 in (False, True):
                        _launch_reducescatter_ragged_rmsnorm(
                            w_mix,
                            warm_sizes,
                            w_nw,
                            1e-6,
                            lam,
                            quant_kind="none",
                            wire_bf16=wire_bf16,
                            warmup_specs=specs,
                        )
                        _launch_reducescatter_ragged_rmsnorm(
                            w_mix,
                            warm_sizes,
                            w_nw,
                            1e-6,
                            lam,
                            quant_kind="fp8",
                            scale=w_gs,
                            wire_bf16=wire_bf16,
                            warmup_specs=specs,
                        )
                        _launch_reducescatter_ragged_rmsnorm(
                            w_mix,
                            warm_sizes,
                            w_nw,
                            1e-6,
                            lam,
                            quant_kind="nvfp4",
                            scale=w_gs,
                            wire_bf16=wire_bf16,
                            warmup_specs=specs,
                        )

        if not _run_warmup_specs(
            dist, rank, "Nemotron Shortcut DEP Ragged Lamport", _prepare_warmup
        ):
            _close_rings((ag, rs, rubin_ag, rubin_rs_bf16), mapping=mapping)
            return None
    mode = "packed AG/RS" if rs is not None else "packed AG-only"
    logger.info(
        f"Nemotron Shortcut DEP{world} Ragged Lamport {mode} active "
        f"(rank {rank}, max_rank_rows={max_rank_rows}, max_total_rows={max_total_rows}, "
        f"max_rs_rank={lam.max_rs_rank_rows})"
    )
    return lam


def build_dep_lamport(
    mapping: Mapping, latent: int, topk: int, max_rows: int, device: torch.device
) -> DepLamport | None:
    """Build and warm up per-rank IPC rings for attention-DP MoE exchange.

    All TP ranks must pass identical geometry arguments before CUDA graph capture, and keep the
    returned handle alive past destruction of every CUDA graph referencing it.
    """
    rank, world = mapping.tp_rank, mapping.tp_size
    if world not in (2, 4):
        return None
    from tensorrt_llm._torch.distributed.communicator import Distributed

    dist = Distributed.get(mapping)
    local_valid = latent % 2 == 0 and topk > 0 and max_rows > 0
    geom = (world, latent, topk, max_rows, local_valid)
    all_geoms = dist.tp_allgather(geom)
    if not local_valid or any(g != geom for g in all_geoms):
        return None
    with _cuda_device_ctx(device):
        ag = None
        rs = None
        alloc_ok = False
        try:
            max_ag_words = world * max_rows * (latent // 2 + 2 * topk)
            max_rs_words = world * max_rows * latent
            ag = _build_ring(mapping, max_ag_words, device)
            if ag is not None:
                rs = _build_ring(mapping, max_rs_words, device)
            if ag is not None and rs is not None:
                torch.cuda.synchronize()
                alloc_ok = True
        except _RING_INIT_ERRORS as error:
            logger.warning(
                f"Nemotron Shortcut DEP Lamport init disabled ({type(error).__name__}: {error})"
            )
        if not all(dist.tp_allgather(alloc_ok)) or ag is None or rs is None:
            _close_rings((ag, rs), mapping=mapping)
            return None
        rubin_sc = (
            build_rubin_dep_sc_rings(mapping, latent, topk, max_rows, device)
            if is_sm107(device)
            else None
        )
        sc_ok = rubin_sc is not None and rubin_sc.rs is not None
        if not all(dist.tp_allgather(sc_ok)):
            sc_pair = (rubin_sc.ag, rubin_sc.rs) if rubin_sc is not None else (None, None)
            _close_rings(sc_pair, mapping=mapping)
            rubin_sc = None
        if rubin_sc is not None and rubin_sc.rs is not None:
            sc_compile_ok = False
            try:
                rs_blk = _nvls_poll_block(latent, _RUBIN_VEC)
                for cap in (128, 192, 212):
                    for qk in (0, 1, 2):
                        _compile_dep_sc_rs_rmsnorm(latent, world, rs_blk, cap, qk, False)
                sc_compile_ok = True
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"Rubin uniform self-clean RS compile disabled: {exc}")
            if not all(dist.tp_allgather(sc_compile_ok)):
                _close_rings((rubin_sc.ag, rubin_sc.rs), mapping=mapping)
                rubin_sc = None
        lam = DepLamport(
            rank=rank,
            world=world,
            max_rows=max_rows,
            latent=latent,
            topk=topk,
            ag=ag,
            rs=rs,
            rubin_sc=rubin_sc,
        )

        def _prepare_warmup(specs: list[_WarmupSpec]) -> None:
            w_lat = torch.zeros((1, latent), dtype=torch.bfloat16, device=device)
            w_gs = torch.ones((1,), dtype=torch.float32, device=device)
            w_ids = torch.zeros((1, topk), dtype=torch.int32, device=device)
            w_w = torch.zeros((1, topk), dtype=torch.float32, device=device)
            _launch_allgather(w_lat, w_ids, w_w, lam, warmup_specs=specs)
            if latent % 64 == 0:
                _launch_allgather_nvfp4(w_lat, w_gs, w_ids, w_w, lam, warmup_specs=specs)
            w_mix = torch.zeros((world, latent), dtype=torch.float32, device=device)
            _launch_reducescatter(w_mix, lam, warmup_specs=specs)
            if latent % 64 == 0:
                w_nw = torch.ones((latent,), dtype=torch.bfloat16, device=device)
                _launch_reducescatter_rmsnorm(w_mix, w_nw, 1e-6, lam, warmup_specs=specs)
                _launch_reducescatter_rmsnorm(
                    w_mix, w_nw, 1e-6, lam, quant_kind="nvfp4", scale=w_gs, warmup_specs=specs
                )
                _launch_reducescatter_rmsnorm(
                    w_mix, w_nw, 1e-6, lam, quant_kind="fp8", scale=w_gs, warmup_specs=specs
                )

        if not _run_warmup_specs(dist, rank, "Nemotron Shortcut DEP Lamport", _prepare_warmup):
            sc_pair = (rubin_sc.ag, rubin_sc.rs) if rubin_sc is not None else (None, None)
            _close_rings((ag, rs, *sc_pair), mapping=mapping)
            return None
    logger.info(
        f"Nemotron Shortcut DEP{world} Lamport MoE comm active "
        f"(rank {rank}, max_rows={max_rows}, nvfp4_ag={latent % 64 == 0})"
    )
    return lam


@dataclass(frozen=True)
class DepLmHeadLamport:
    """Per-rank IPC rings for vocab-sharded FP8 LMHead (FP8 AG + optional A2A + draft argmax).

    Keep this handle alive past destruction of every CUDA graph referencing it and synchronize
    all ranks before calling `close(mapping)` or dropping the handle.
    """

    rank: int
    world: int
    max_rows: int
    hidden: int
    vocab_shard: int
    elem_bytes: int
    ag: _Ring
    a2a: _Ring | None
    arg: _Ring

    def fits_rows(self, rows: int, elem_bytes: int) -> bool:
        return 0 < rows <= self.max_rows and elem_bytes <= self.elem_bytes

    def close(self, mapping: Mapping | None = None) -> None:
        """Synchronize the ring device and release `PeerBuffers` mappings.

        In-process teardown keeps `IpcMemory`'s per-rank close/free order until `IpcMemory`
        supports two-phase collective unmap-before-free release.
        """
        _close_rings((self.ag, self.a2a, self.arg), mapping=mapping)


@triton.jit(do_not_specialize=["m", "share", "rank", "slot_words"])
def _dep_lmhead_allgather_fp8_kernel(
    src_bf16,
    scale_ptr,
    dst_i32,
    args,
    state,
    m,
    share,
    rank,
    slot_words,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state + _STATE_SLOT_C)
    prev_share = tl.load(state + _STATE_PREV_SHARE_C)
    inv_scale = tl.math.div_rn(1.0, tl.load(scale_ptr))
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    share64 = share.to(tl.int64)
    own0 = rank.to(tl.int64) * share64
    own_dst = dst_i32 + own0

    # 1. Quantize own [m, H] BF16 -> FP8 E4M3 packed as int32 quads; store locally & push to peers.
    for start in range(pid * BLOCK, share, nprog * BLOCK):
        w = start + offs
        mw = w < share
        base = w.to(tl.int64) * 4
        v0 = tl.load(src_bf16 + base, mask=mw, other=0.0).to(tl.float32) * inv_scale
        v1 = tl.load(src_bf16 + base + 1, mask=mw, other=0.0).to(tl.float32) * inv_scale
        v2 = tl.load(src_bf16 + base + 2, mask=mw, other=0.0).to(tl.float32) * inv_scale
        v3 = tl.load(src_bf16 + base + 3, mask=mw, other=0.0).to(tl.float32) * inv_scale
        q0 = _f32_to_e4m3_preserve_nan(v0).to(tl.uint8, bitcast=True).to(tl.int32)
        q1 = _f32_to_e4m3_preserve_nan(v1).to(tl.uint8, bitcast=True).to(tl.int32)
        q2 = _f32_to_e4m3_preserve_nan(v2).to(tl.uint8, bitcast=True).to(tl.int32)
        q3 = _f32_to_e4m3_preserve_nan(v3).to(tl.uint8, bitcast=True).to(tl.int32)
        word = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24)
        wp = tl.where(word == _SENTINEL_C, _FALLBACK_FP8_C, word)
        tl.store(own_dst + w, wp, mask=mw)
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                tl.store(peer + slot_off + own0 + w, wp, mask=mw)

    # 2. Clear previous slot's peer shares back to SENTINEL.
    prev_off = ((slot + _PREV_SLOT_DELTA_C) % _SLOTS_C).to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_share.to(tl.int64)
            for start in range(pid * BLOCK, prev_share, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_share,
                )

    # 3. Poll each peer's quantized share and store into dst_i32[q].
    for q in tl.static_range(WORLD):
        if q != rank:
            q_base = local + slot_off + q * share64
            q_dst = dst_i32 + q * share64
            for start in range(pid * BLOCK, share, nprog * BLOCK):
                w = start + offs
                mw = w < share
                v = tl.load(q_base + w, mask=mw, other=0, volatile=True)
                pending = tl.sum(((v == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                while pending > 0:
                    v = tl.load(q_base + w, mask=mw, other=0, volatile=True)
                    pending = tl.sum(((v == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                tl.store(q_dst + w, v, mask=mw)

    tl.debug_barrier()
    ticket = tl.atomic_add(state + _STATE_TICKET_C, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + _STATE_SLOT_C, (slot + 1) % _SLOTS_C)
        tl.store(state + _STATE_PREV_SHARE_C, share)
        tl.store(state + _STATE_TICKET_C, 0)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["m", "vw", "share", "rank", "slot_words"])
def _dep_lmhead_alltoall_transpose_kernel(
    src_i32,
    dst_i32,
    args,
    state,
    m,
    vw,
    share,
    rank,
    slot_words,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """AllToAll + direct [world, m, vw] -> [m, world * vw] transpose over NVLink IPC."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state + _STATE_SLOT_C)
    prev_share = tl.load(state + _STATE_PREV_SHARE_C)
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    share64 = share.to(tl.int64)
    vw64 = vw.to(tl.int64)
    full_vw64 = WORLD * vw64

    # 1a. Push each peer q's slice src[q, 0..m, 0..vw] into peer q's (WORLD-1)-share slot.
    for q in tl.static_range(WORLD):
        if q != rank:
            peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
            sender_idx = (rank - (rank > q).to(tl.int32)).to(tl.int64)
            src_q = src_i32 + q * share64
            dst_p = peer + slot_off + sender_idx * share64
            for start in range(pid * BLOCK, share, nprog * BLOCK):
                w = start + offs
                mw = w < share
                v = tl.load(src_q + w, mask=mw, other=0)
                vp = tl.where(v == _SENTINEL_C, _FALLBACK_C, v)
                tl.store(dst_p + w, vp, mask=mw)

    # 1b. Copy own slice src[rank, row, col] directly into dst[row, rank * vw + col].
    src_own = src_i32 + rank.to(tl.int64) * share64
    own_col0 = rank.to(tl.int64) * vw64
    for start in range(pid * BLOCK, share, nprog * BLOCK):
        w = start + offs
        mw = w < share
        row = w // vw
        col = w - row * vw
        v = tl.load(src_own + w, mask=mw, other=0)
        vp = tl.where(v == _SENTINEL_C, _FALLBACK_C, v)
        tl.store(dst_i32 + row.to(tl.int64) * full_vw64 + own_col0 + col.to(tl.int64), vp, mask=mw)

    # 2. Clear previous slot's (WORLD - 1) peer shares back to SENTINEL.
    prev_off = ((slot + _PREV_SLOT_DELTA_C) % _SLOTS_C).to(tl.int64) * slot_words
    for clear_idx in tl.static_range(WORLD - 1):
        p0 = clear_idx * prev_share.to(tl.int64)
        for start in range(pid * BLOCK, prev_share, nprog * BLOCK):
            w = start + offs
            tl.store(
                local + prev_off + p0 + w,
                tl.full([BLOCK], _SENTINEL_C, tl.int32),
                mask=w < prev_share,
            )

    # 3. Poll each peer q's slice and scatter directly into dst[row, q * vw + col].
    for q in tl.static_range(WORLD):
        if q != rank:
            peer_idx = (tl.full([], q, tl.int32) - (q > rank).to(tl.int32)).to(tl.int64)
            q_base = local + slot_off + peer_idx * share64
            q_col0 = q * vw64
            for start in range(pid * BLOCK, share, nprog * BLOCK):
                w = start + offs
                mw = w < share
                v = tl.load(q_base + w, mask=mw, other=0, volatile=True)
                pending = tl.sum(((v == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                while pending > 0:
                    v = tl.load(q_base + w, mask=mw, other=0, volatile=True)
                    pending = tl.sum(((v == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                row = w // vw
                col = w - row * vw
                tl.store(
                    dst_i32 + row.to(tl.int64) * full_vw64 + q_col0 + col.to(tl.int64),
                    v,
                    mask=mw,
                )

    tl.debug_barrier()
    ticket = tl.atomic_add(state + _STATE_TICKET_C, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + _STATE_SLOT_C, (slot + 1) % _SLOTS_C)
        tl.store(state + _STATE_PREV_SHARE_C, share)
        tl.store(state + _STATE_TICKET_C, 0)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _launch_lmhead_allgather_fp8(
    x: torch.Tensor,
    input_scale: torch.Tensor,
    lam: DepLmHeadLamport,
    warmup_specs: list[_WarmupSpec] | None = None,
) -> torch.Tensor:
    assert x.ndim == 2 and x.dtype == torch.bfloat16
    m, h = x.shape
    assert h == lam.hidden and h % 4 == 0 and 0 < m <= lam.max_rows
    x = x.contiguous()
    h_quads = h // 4
    share = m * h_quads
    assert share * lam.world <= lam.ag.max_words
    dst = torch.empty((lam.world * m, h), dtype=torch.float8_e4m3fn, device=x.device)
    pdl = _ENABLE_PDL
    _dispatch_or_record(
        _dep_lmhead_allgather_fp8_kernel,
        (_PROGRAMS,),
        (
            x,
            input_scale,
            dst.view(torch.int32),
            lam.ag.args,
            lam.ag.state,
            m,
            share,
            lam.rank,
            lam.ag.max_words,
        ),
        dict(
            WORLD=lam.world,
            BLOCK=_BLOCK,
            USE_PDL=pdl,
            num_warps=4,
            launch_pdl=pdl,
        ),
        warmup_specs,
    )
    return dst


def dep_lmhead_allgather_fp8(
    x: torch.Tensor, input_scale: torch.Tensor, lam: DepLmHeadLamport
) -> torch.Tensor:
    """Quantize [m, H] BF16 -> FP8 E4M3 and all-gather to [world * m, H] FP8 via NVLink IPC."""
    return _launch_lmhead_allgather_fp8(x, input_scale, lam)


def _launch_lmhead_alltoall_transpose(
    shard_out: torch.Tensor,
    lam: DepLmHeadLamport,
    warmup_specs: list[_WarmupSpec] | None = None,
) -> torch.Tensor:
    assert lam.a2a is not None, "DepLmHeadLamport was built with include_transpose=False"
    assert shard_out.ndim == 2 and shard_out.shape[0] % lam.world == 0
    assert shard_out.dtype in _LMHEAD_LOGIT_DTYPES
    m = shard_out.shape[0] // lam.world
    v_shard = shard_out.shape[1]
    assert v_shard == lam.vocab_shard and lam.fits_rows(m, shard_out.element_size())
    assert (v_shard * shard_out.element_size()) % 4 == 0
    shard_i32 = _as_i32_view(shard_out)
    vw = (v_shard * shard_out.element_size()) // 4
    share = m * vw
    assert share * (lam.world - 1) <= lam.a2a.max_words
    out = torch.empty((m, lam.world * v_shard), dtype=shard_out.dtype, device=shard_out.device)
    pdl = _ENABLE_PDL
    _dispatch_or_record(
        _dep_lmhead_alltoall_transpose_kernel,
        (_PROGRAMS,),
        (
            shard_i32,
            out.view(torch.int32),
            lam.a2a.args,
            lam.a2a.state,
            m,
            vw,
            share,
            lam.rank,
            lam.a2a.max_words,
        ),
        dict(
            WORLD=lam.world,
            BLOCK=1024,
            USE_PDL=pdl,
            num_warps=8,
            launch_pdl=pdl,
        ),
        warmup_specs,
    )
    return out


def dep_lmhead_alltoall_transpose(shard_out: torch.Tensor, lam: DepLmHeadLamport) -> torch.Tensor:
    """AllToAll [world * m, V_shard] -> [m, world * V_shard] directly transposed via NVLink IPC."""
    return _launch_lmhead_alltoall_transpose(shard_out, lam)


@triton.jit(do_not_specialize=["m", "v_shard", "rank", "slot_words"])
def _dep_lmhead_argmax_publish_kernel(
    shard_ptr,
    args,
    state,
    m,
    v_shard,
    rank,
    slot_words,
    WORLD: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Phase-1 publisher for split-V local shard argmax candidates over NVLink P2P."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state + _STATE_SLOT_C)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.arange(0, BLOCK)
    slot_off = slot.to(tl.int64) * slot_words
    share = m * 2
    share64 = share.to(tl.int64)
    v64 = v_shard.to(tl.int64)
    gbase = rank.to(tl.int64) * v64
    total_rows = WORLD * m
    total_tasks = total_rows * SPLITS
    chunk_v = (v_shard + SPLITS - 1) // SPLITS

    for task in range(pid, total_tasks, nprog):
        row_idx = task // SPLITS
        s_idx = task - row_idx * SPLITS
        q = row_idx // m
        r = row_idx - q * m
        c_start = s_idx * chunk_v
        c_end = tl.minimum(c_start + chunk_v, v_shard)
        row_ptr = shard_ptr + row_idx.to(tl.int64) * v64
        best_val = tl.full([], -float("inf"), tl.float32)
        best_col = tl.full([], 0x7FFFFFFF, tl.int32)
        has_nan_any = tl.full([], 0, tl.int32)
        for c0 in range(c_start, c_end, BLOCK):
            col = c0 + offs
            mc = col < c_end
            val = tl.load(row_ptr + col, mask=mc, other=-float("inf")).to(tl.float32)
            if has_nan_any == 0:
                is_nan = (val != val) & mc
                if tl.sum(is_nan.to(tl.int32), axis=0) > 0:
                    has_nan_any = tl.full([], 1, tl.int32)
                    best_col = tl.min(tl.where(is_nan, col, 0x7FFFFFFF), axis=0)
                else:
                    cmax = tl.max(val, axis=0)
                    if cmax > best_val:
                        best_val = cmax
                        best_col = tl.min(tl.where((val == cmax) & mc, col, 0x7FFFFFFF), axis=0)
                    elif (cmax == best_val) & (best_col == 0x7FFFFFFF):
                        best_col = tl.min(tl.where((val == cmax) & mc, col, 0x7FFFFFFF), axis=0)
        best_val = tl.where(best_val == 0.0, 0.0, best_val)
        v_bits = best_val.to(tl.uint32, bitcast=True)
        v_neg = (v_bits >> 31) != 0
        v_flip = tl.where(
            v_neg, tl.full([], 0xFFFFFFFF, tl.uint32), tl.full([], 0x80000000, tl.uint32)
        )
        best_key_u = tl.where(has_nan_any != 0, tl.full([], 0xFFFFFFFF, tl.uint32), v_bits ^ v_flip)
        best_key = best_key_u.to(tl.int32, bitcast=True)
        best_gidx = tl.where(
            best_col == 0x7FFFFFFF,
            tl.full([], 0x7FFFFFFF, tl.int32),
            (gbase + best_col.to(tl.int64)).to(tl.int32),
        )
        peer_addr = tl.load(args + q)
        dst_addr = (
            peer_addr
            + (slot_off + (rank * SPLITS + s_idx).to(tl.int64) * share64 + r.to(tl.int64) * 2) * 4
        )
        _st_release_sys_i32(dst_addr, best_key)
        _st_release_sys_i32(dst_addr + 4, best_gidx)


@triton.jit(do_not_specialize=["m", "rank", "slot_words"])
def _dep_lmhead_argmax_consume_kernel(
    out_i32,
    args,
    state,
    m,
    rank,
    slot_words,
    WORLD: tl.constexpr,
    SPLITS: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Phase-2 consumer that clears the prior argmax slot, advances state, and reduces partials."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state + _STATE_SLOT_C)
    prev_tot = tl.load(state + _STATE_PREV_SHARE_C)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    local_addr = tl.load(args + rank)
    slot_off = slot.to(tl.int64) * slot_words
    share = m * 2
    share64 = share.to(tl.int64)

    # 1. Clear previous slot back to out-of-domain argmax sentinel and advance slot state once.
    prev_off = ((slot + _PREV_SLOT_DELTA_C) % _SLOTS_C).to(tl.int64) * slot_words
    for w in range(pid, prev_tot, nprog):
        _st_relaxed_sys_i32(local_addr + (prev_off + w.to(tl.int64)) * 4, _ARGMAX_SENTINEL_I32_C)
    cur_tot = WORLD * SPLITS * share
    tl.debug_barrier()
    ticket = tl.atomic_add(state + _STATE_TICKET_C, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state + _STATE_SLOT_C, (slot + 1) % _SLOTS_C)
        tl.store(state + _STATE_PREV_SHARE_C, cur_tot)
        tl.store(state + _STATE_TICKET_C, 0)

    # 2. For each own row r in [0..m), poll all WORLD*SPLITS partials and write global argmax.
    for r in range(pid, m, nprog):
        r2 = r.to(tl.int64) * 2
        best_pack = tl.full([], 0, tl.uint64)
        for ps in tl.static_range(WORLD * SPLITS):
            p_addr = local_addr + (slot_off + ps * share64 + r2) * 4
            kv = _ld_acquire_sys_i32(p_addr)
            while kv == _ARGMAX_SENTINEL_I32_C:
                kv = _ld_acquire_sys_i32(p_addr)
            iv = _ld_acquire_sys_i32(p_addr + 4)
            while iv == _ARGMAX_SENTINEL_I32_C:
                iv = _ld_acquire_sys_i32(p_addr + 4)
            ku = kv.to(tl.uint32, bitcast=True)
            iu = iv.to(tl.uint32, bitcast=True)
            pack = (ku.to(tl.uint64) << 32) | (0xFFFFFFFF - iu).to(tl.uint64)
            best_pack = tl.maximum(best_pack, pack)
        final_idx = (0xFFFFFFFF - (best_pack & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
        tl.store(out_i32 + r, final_idx)


def _launch_lmhead_argmax_exchange(
    shard_out: torch.Tensor,
    lam: DepLmHeadLamport,
    out: torch.Tensor | None = None,
    warmup_specs: list[_WarmupSpec] | None = None,
) -> torch.Tensor:
    assert shard_out.ndim == 2 and shard_out.shape[0] % lam.world == 0
    assert shard_out.dtype in _LMHEAD_LOGIT_DTYPES
    m = shard_out.shape[0] // lam.world
    v_shard = shard_out.shape[1]
    assert v_shard == lam.vocab_shard and 0 < m <= lam.max_rows
    shard_out = shard_out.contiguous()
    aliased_out: torch.Tensor | None = None
    if out is None:
        kernel_out = torch.empty((m,), dtype=torch.int32, device=shard_out.device)
    else:
        assert out.dtype == torch.int32 and out.is_contiguous() and out.shape == (m,)
        if _tensors_overlap(shard_out, out):
            aliased_out = out
            kernel_out = torch.empty((m,), dtype=torch.int32, device=shard_out.device)
        else:
            kernel_out = out
    total_rows = lam.world * m
    splits = _lmhead_argmax_splits(total_rows)
    assert lam.world * splits * m * 2 <= lam.arg.max_words
    pub_ctas = min(_PROGRAMS, total_rows * splits)
    con_ctas = min(_PROGRAMS, max(m, 32))
    pdl = _ENABLE_PDL
    # Publish finishes all local candidates before consume reads ring state or polls (stream order
    # without PDL, gdc_wait_with_memory_clobber with PDL), avoiding cross-CTA residency deadlocks.
    _dispatch_or_record(
        _dep_lmhead_argmax_publish_kernel,
        (pub_ctas,),
        (
            shard_out,
            lam.arg.args,
            lam.arg.state,
            m,
            v_shard,
            lam.rank,
            lam.arg.max_words,
        ),
        dict(
            WORLD=lam.world,
            SPLITS=splits,
            BLOCK=2048,
            USE_PDL=pdl,
            num_warps=8,
            launch_pdl=pdl,
        ),
        warmup_specs,
    )
    _dispatch_or_record(
        _dep_lmhead_argmax_consume_kernel,
        (con_ctas,),
        (
            kernel_out,
            lam.arg.args,
            lam.arg.state,
            m,
            lam.rank,
            lam.arg.max_words,
        ),
        dict(
            WORLD=lam.world,
            SPLITS=splits,
            USE_PDL=pdl,
            num_warps=1,
            launch_pdl=pdl,
        ),
        warmup_specs,
    )
    if aliased_out is not None:
        aliased_out.copy_(kernel_out)
        return aliased_out
    return kernel_out


def dep_lmhead_argmax_exchange(
    shard_out: torch.Tensor, lam: DepLmHeadLamport, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Split-V local shard argmax + NVLink P2P reduction -> [m] int32 greedy tokens (zero full-vocab A2A)."""
    return _launch_lmhead_argmax_exchange(shard_out, lam, out=out)


def build_dep_lmhead_lamport(
    mapping: Mapping,
    hidden: int,
    vocab_shard: int,
    elem_bytes: int,
    max_rows: int,
    device: torch.device,
    *,
    include_transpose: bool = True,
) -> DepLmHeadLamport | None:
    """Build and warm up dedicated IPC rings for DEP vocab-sharded FP8 LMHead.

    Set `include_transpose=False` to skip allocating the full-vocabulary AllToAll transpose ring
    for greedy-only callers. All TP ranks must pass identical arguments before CUDA graph capture,
    and keep the handle alive past destruction of every referencing CUDA graph.
    """
    rank, world = mapping.tp_rank, mapping.tp_size
    if world not in (2, 4):
        return None
    from tensorrt_llm._torch.distributed.communicator import Distributed

    dist = Distributed.get(mapping)
    local_valid = (
        hidden > 0
        and hidden % 4 == 0
        and vocab_shard > 0
        and elem_bytes in (2, 4)
        and (not include_transpose or (vocab_shard * elem_bytes) % 4 == 0)
        and max_rows > 0
    )
    geom = (world, hidden, vocab_shard, elem_bytes, max_rows, bool(include_transpose), local_valid)
    all_geoms = dist.tp_allgather(geom)
    if not local_valid or any(g != geom for g in all_geoms):
        return None
    with _cuda_device_ctx(device):
        ag = a2a = arg = None
        alloc_ok = False
        try:
            max_ag_words = world * max_rows * (hidden // 4)
            max_a2a_words = (
                (world - 1) * max_rows * ((vocab_shard * elem_bytes) // 4)
                if include_transpose
                else 0
            )
            max_arg_words = _lmhead_argmax_max_words(world, max_rows)
            ag = _build_ring(mapping, max_ag_words, device)
            if ag is not None and include_transpose:
                a2a = _build_ring(mapping, max_a2a_words, device)
            a2a_ready = (a2a is not None) if include_transpose else True
            if ag is not None and a2a_ready:
                arg = _build_ring(mapping, max_arg_words, device, sentinel=_ARGMAX_SENTINEL)
            if ag is not None and a2a_ready and arg is not None:
                torch.cuda.synchronize()
                alloc_ok = True
        except _RING_INIT_ERRORS as error:
            logger.warning(
                f"Nemotron Shortcut DEP Lamport LMHead init disabled ({type(error).__name__}: {error})"
            )
        a2a_ok = (a2a is not None) if include_transpose else True
        if not all(dist.tp_allgather(alloc_ok)) or ag is None or not a2a_ok or arg is None:
            _close_rings((ag, a2a, arg), mapping=mapping)
            return None
        lam = DepLmHeadLamport(
            rank=rank,
            world=world,
            max_rows=max_rows,
            hidden=hidden,
            vocab_shard=vocab_shard,
            elem_bytes=elem_bytes,
            ag=ag,
            a2a=a2a,
            arg=arg,
        )

        def _prepare_warmup(specs: list[_WarmupSpec]) -> None:
            w_x = torch.zeros((1, hidden), dtype=torch.bfloat16, device=device)
            w_s = torch.ones((1,), dtype=torch.float32, device=device)
            _launch_lmhead_allgather_fp8(w_x, w_s, lam, warmup_specs=specs)
            out_dtype = torch.float32 if elem_bytes == 4 else torch.bfloat16
            warm_rows = _lmhead_argmax_warm_rows(world, max_rows)
            max_wm = warm_rows[-1]
            # Share one zero-initialized scratch buffer across transpose and argmax warmup slices.
            w_m_buf = torch.zeros((world * max_wm, vocab_shard), dtype=out_dtype, device=device)
            w_m16_buf = (
                w_m_buf.view(torch.bfloat16)
                .reshape(-1)[: world * max_wm * vocab_shard]
                .view(world * max_wm, vocab_shard)
                if elem_bytes == 4
                else None
            )
            if include_transpose:
                _launch_lmhead_alltoall_transpose(w_m_buf[:world], lam, warmup_specs=specs)
            for wm in warm_rows:
                _launch_lmhead_argmax_exchange(w_m_buf[: world * wm], lam, warmup_specs=specs)
                if w_m16_buf is not None:
                    _launch_lmhead_argmax_exchange(w_m16_buf[: world * wm], lam, warmup_specs=specs)
            if include_transpose and w_m16_buf is not None and vocab_shard % 2 == 0:
                _launch_lmhead_alltoall_transpose(w_m16_buf[:world], lam, warmup_specs=specs)

        if not _run_warmup_specs(
            dist, rank, "Nemotron Shortcut DEP Lamport LMHead", _prepare_warmup
        ):
            _close_rings((ag, a2a, arg), mapping=mapping)
            return None
    logger.info(
        f"Nemotron Shortcut DEP{world} Lamport LMHead active "
        f"(rank {rank}, max_rows={max_rows}, vocab_shard={vocab_shard}, "
        f"transpose={include_transpose}, draft_argmax=True)"
    )
    return lam

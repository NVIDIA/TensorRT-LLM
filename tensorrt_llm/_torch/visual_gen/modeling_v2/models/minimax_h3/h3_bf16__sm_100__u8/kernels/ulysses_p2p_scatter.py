# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Target-local kernel: specialized for 8-GPU (Ulysses=8) SM100 BF16 ragged-delegation / direct-P2P path.

"""Direct symmetric-memory P2P scatter kernels for MiniMax-H3 Ulysses attention.

Replaces Ulysses QKV pack + NCCL all-to-all + post-unscatter with a single
rank-swizzled, 128-bit coalesced Triton peer-scatter directly into each peer's
receive layout ([3, B, H_loc, S, D] for heads_first=True or [3, B, S, H_loc, D]
for heads_first=False), followed by one ~6 us symmetric-memory device barrier.

Replaces output F.pad + transpose/pack + NCCL all-to-all + unpack with a single
peer-first SM100 CuTe-DSL SMEM-transpose 256-bit peer-scatter (``block_m=4``, 7 KB
0-bank-conflict SMEM, ``evict_first`` dead SDPA reads, 1,792 B contiguous
``st.global.cs.v8.u32`` bursts, with peer-first Triton fallback for non-Ulysses-8 /
non-SM100 shapes) reading directly from maskless SDPA output with inline trailing
zero-padding into each peer's contiguous [B, M_peer, H, D] buffer (supporting both
uniform and asymmetric per-rank ``M_peer`` shards), followed by one barrier.

Also provides asymmetric FMHA Q-row delegation output scatter (``h3_ulysses_p2p_out_deleg``):
non-donor ranks run the unmodified ``_UlyssesP2POutCute`` for their 7 full native heads,
donor ranks run the per-head masked ``_UlyssesP2POutDelegNativeCute`` (7 KB SMEM transpose,
zero write races with helper-owned slices), and helper ranks append a ~2-4 us peer-first
Triton scatter for their delegated output slices before the single Barrier 2.
"""

from __future__ import annotations

import contextlib
import ctypes
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.nn.functional as F

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

from ..runtime_state import ensure_u8_runtime_state, get_u8_runtime_state

if TYPE_CHECKING:
    from .fmha_delegation import H3FmhaDelegationPlan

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
_FALLBACK_QKV_SLOT_BYTES = 288 * 1024 * 1024
_FALLBACK_OUT_SLOT_BYTES = 96 * 1024 * 1024
_CROSS_HOST_PACKED_ROWS_BUDGET = 115_200
_DEFAULT_QKV_SLOT_BYTES = int(27.1 * 256 * _CROSS_HOST_PACKED_ROWS_BUDGET) + 48 * 1024
_DEFAULT_OUT_SLOT_BYTES = ((_CROSS_HOST_PACKED_ROWS_BUDGET + 7) // 8 + 16) * 56 * 256
_DEFAULT_TIMEOUT_MS = 600_000  # 10 min hang detector (tolerates cross-rank torch.compile skew)
_REQUIRED_CHANNELS = 4  # channels 0,1 for QKV double-buffer; channels 2,3 for O double-buffer
_MARKER_BYTES = 8

_CUTE_OUT_WORLD = 8
_CUTE_OUT_H_LOC = 7
_CUTE_OUT_H_FULL = _CUTE_OUT_WORLD * _CUTE_OUT_H_LOC  # 56
_CUTE_OUT_HEAD_DIM = 128
_CUTE_OUT_BLOCK_M = 4  # 7 KB SMEM transpose tile (4 rows x 7 heads x 256 B)
_CUTE_OUT_ROW_HEADS_BYTES = _CUTE_OUT_H_LOC * _CUTE_OUT_HEAD_DIM * 2  # 1,792 B (14 x 128 B lines)
_CUTE_OUT_DST_ROW_BYTES = _CUTE_OUT_H_FULL * _CUTE_OUT_HEAD_DIM * 2  # 14,336 B (112 x 128 B lines)
_CUTE_OUT_THREADS = 224  # 7 warps (1 warp/head load; 4 rows x 56 v8 store)
_CUTE_OUT_SMEM_U32S = _CUTE_OUT_BLOCK_M * _CUTE_OUT_ROW_HEADS_BYTES // 4  # 1,792 uint32 = 7,168 B

_UNAVAILABLE = object()
_OUT_CUTE_CACHE: dict[tuple[int, int, int], object] = {}
_OUT_DELEG_NATIVE_CUTE_CACHE: dict[tuple[int, int, int], object] = {}


def set_hot_timing_recorder(recorder: object | None) -> object | None:
    state = ensure_u8_runtime_state()
    prev = state.hot_timing_recorder
    state.hot_timing_recorder = recorder
    return prev


def _hot_timing_qkv_pre_barrier(device: torch.device) -> None:
    state = get_u8_runtime_state()
    rec = state.hot_timing_recorder if state is not None else None
    if rec is not None:
        rec.on_qkv_pre_barrier(device)  # type: ignore[attr-defined]


def _hot_timing_qkv_post_barrier(device: torch.device) -> None:
    state = get_u8_runtime_state()
    rec = state.hot_timing_recorder if state is not None else None
    if rec is not None:
        rec.on_qkv_post_barrier(device)  # type: ignore[attr-defined]


def _hot_timing_out_pre_barrier(device: torch.device) -> None:
    state = get_u8_runtime_state()
    rec = state.hot_timing_recorder if state is not None else None
    if rec is not None:
        rec.on_out_pre_barrier(device)  # type: ignore[attr-defined]


def _hot_timing_out_post_barrier(device: torch.device) -> None:
    state = get_u8_runtime_state()
    rec = state.hot_timing_recorder if state is not None else None
    if rec is not None:
        rec.on_out_post_barrier(device)  # type: ignore[attr-defined]


def set_active_ulysses_shard_rows(
    group_name: str | None,
    shard_rows: tuple[int, ...] | None,
) -> tuple[int, ...] | None:
    """Set the active variable-row partition for ``group_name`` outside ``torch.compile`` guards."""
    if not group_name:
        return None
    state = ensure_u8_runtime_state()
    prev = state.active_shard_rows.get(group_name)
    if shard_rows is None:
        state.active_shard_rows.pop(group_name, None)
    else:
        state.active_shard_rows[group_name] = tuple(int(r) for r in shard_rows)
    return prev


def get_active_ulysses_shard_rows(group_name: str | None) -> tuple[int, ...] | None:
    """Return the active variable-row partition for ``group_name``, if any."""
    if not group_name:
        return None
    state = get_u8_runtime_state()
    return state.active_shard_rows.get(group_name) if state is not None else None


def ulysses_p2p_out_cute_available() -> bool:
    """Return True when the SM100+ CuTe-DSL 7 KB SMEM-transpose v8 P2P out-scatter can run."""
    return _CUTE_DSL_AVAILABLE and torch.cuda.is_available() and get_sm_version() in (100, 103)


def _align_up(n: int, align: int = _ALIGN_BYTES) -> int:
    return ((n + align - 1) // align) * align


@lru_cache(maxsize=128)
def _parse_shard_spec_cached(shard_rows_spec: str) -> tuple[int, ...]:
    return tuple(int(tok) for tok in shard_rows_spec.split(","))


def _parse_shard_rows_spec(
    shard_rows_spec: str,
    local_rows: int,
    world_size: int,
    group_name: str = "",
) -> tuple[int, ...]:
    """Resolve per-rank row counts from ``shard_rows_spec``, active partition state, or uniform."""
    if not shard_rows_spec:
        if group_name:
            state = get_u8_runtime_state()
            active = state.active_shard_rows.get(group_name) if state is not None else None
            if active is not None and len(active) == world_size:
                return active
        return (local_rows,) * world_size
    parsed = _parse_shard_spec_cached(shard_rows_spec)
    if len(parsed) != world_size:
        raise ValueError(
            f"shard_rows_spec={shard_rows_spec!r} has {len(parsed)} entries, "
            f"expected world_size={world_size}."
        )
    return parsed


def register_ulysses_group(group_name: str, group: dist.ProcessGroup) -> None:
    """Register a Ulysses ProcessGroup by name on the active ``U8RuntimeState``."""
    ensure_u8_runtime_state().groups[group_name] = group


def get_registered_group(group_name: str) -> dist.ProcessGroup | None:
    """Return the registered Ulysses ProcessGroup for ``group_name``, or None."""
    state = get_u8_runtime_state()
    return state.groups.get(group_name) if state is not None else None


def cleanup_ulysses_workspaces(group_name: str | None = None) -> None:
    """Release cached symmetric-memory P2P workspaces and group registrations."""
    state = get_u8_runtime_state()
    if state is None:
        return
    names = list(state.workspaces.keys()) if group_name is None else [group_name]
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        for ce in list(state.ce_states.values()):
            if hasattr(ce, "synchronize"):
                with contextlib.suppress(RuntimeError, OSError):
                    ce.synchronize()
            for s_attr in ("ce_stream", "stream", "aux_stream"):
                st_obj = getattr(ce, s_attr, None)
                if st_obj is not None and hasattr(st_obj, "synchronize"):
                    with contextlib.suppress(RuntimeError, OSError):
                        st_obj.synchronize()
        synced_devices: set[torch.device] = set()
        for name in names:
            ws = state.workspaces.get(name)
            if ws is None:
                continue
            ce_stream = getattr(ws, "ce_stream", None)
            if ce_stream is not None:
                ce_stream.synchronize()
            dev = getattr(ws, "device", None)
            if (
                dev is not None
                and getattr(dev, "type", None) == "cuda"
                and dev not in synced_devices
            ):
                torch.cuda.current_stream(dev).synchronize()
                synced_devices.add(dev)
    if dist.is_available() and dist.is_initialized():
        seen_groups: set[int] = set()
        for name in names:
            if name not in state.workspaces:
                continue
            grp = state.groups.get(name)
            if grp is not None and id(grp) not in seen_groups:
                seen_groups.add(id(grp))
                with contextlib.suppress(RuntimeError, ValueError):
                    dist.barrier(group=grp)
    if group_name is None:
        state.workspaces.clear()
        state.groups.clear()
        state.active_shard_rows.clear()
        state.r4_ws_preflight_cache.clear()
        from .fmha_delegation import clear_fmha_delegation_cache

        clear_fmha_delegation_cache()
    else:
        state.workspaces.pop(group_name, None)
        state.groups.pop(group_name, None)
        state.active_shard_rows.pop(group_name, None)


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
    """Persistent double-buffered symmetric-memory receive workspace for one Ulysses group."""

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
        qkv_peer_ptrs: tuple[torch.Tensor, torch.Tensor],
        out_peer_ptrs: tuple[torch.Tensor, torch.Tensor],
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
        self.qkv_peer_ptrs = qkv_peer_ptrs
        self.out_peer_ptrs = out_peer_ptrs
        self._qkv_slot_elem_offsets = (0, qkv_slot_bytes // 2)
        self._out_slot_elem_offsets = (
            (2 * qkv_slot_bytes) // 2,
            (2 * qkv_slot_bytes + out_slot_bytes) // 2,
        )
        self.qkv_slot = 0
        self.out_slot = 0
        self._peer_shard_cache: dict[tuple[int, ...], tuple[torch.Tensor, torch.Tensor, int]] = {}
        self._rank_m_tiles_cache: dict[tuple[int, ...], torch.Tensor] = {}

    def next_qkv_slot(self) -> tuple[int, torch.Tensor, int]:
        slot = self.qkv_slot
        self.qkv_slot = slot ^ 1
        return slot, self.qkv_peer_ptrs[slot], self._qkv_slot_elem_offsets[slot]

    def next_out_slot(self) -> tuple[int, torch.Tensor, int]:
        slot = self.out_slot
        self.out_slot = slot ^ 1
        return slot, self.out_peer_ptrs[slot], self._out_slot_elem_offsets[slot]

    def get_peer_shard_meta(
        self, shard_rows: tuple[int, ...]
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Return cached device ``(peer_rows_i32, peer_offsets_i32, max_peer_rows)``."""
        cached = self._peer_shard_cache.get(shard_rows)
        if cached is not None:
            return cached
        offsets: list[int] = []
        cursor = 0
        for rows in shard_rows:
            offsets.append(cursor)
            cursor += rows
        max_rows = max(shard_rows) if shard_rows else 0
        with torch.inference_mode(False):
            rows_t = torch.tensor(shard_rows, dtype=torch.int32, device=self.device)
            offs_t = torch.tensor(offsets, dtype=torch.int32, device=self.device)
        entry = (rows_t, offs_t, max_rows)
        if len(self._peer_shard_cache) >= 256:
            self._peer_shard_cache.clear()
        self._peer_shard_cache[shard_rows] = entry
        return entry

    def get_rank_m_tiles(self, shard_rows: tuple[int, ...]) -> torch.Tensor:
        """Return cached device ``int32[world_size]`` of 128-row QKV CTA tile counts per rank."""
        cached = self._rank_m_tiles_cache.get(shard_rows)
        if cached is not None:
            return cached
        tiles = [(int(r) + 127) // 128 for r in shard_rows]
        with torch.inference_mode(False):
            t = torch.tensor(tiles, dtype=torch.int32, device=self.device)
        if len(self._rank_m_tiles_cache) >= 256:
            self._rank_m_tiles_cache.clear()
        self._rank_m_tiles_cache[shard_rows] = t
        return t


def _try_create_workspace(
    group: dist.ProcessGroup,
    device: torch.device,
    req_qkv_bytes: int,
    req_out_bytes: int,
    *,
    default_qkv_bytes: int = _DEFAULT_QKV_SLOT_BYTES,
    default_out_bytes: int = _DEFAULT_OUT_SLOT_BYTES,
) -> _UlyssesP2PWorkspace | None:
    """Collectively probe, allocate, rendezvous, and verify a P2P workspace for ``group``."""
    group_name = group.group_name
    with torch.inference_mode(False):
        detail = ""
        symm_mem = None
        world_size = dist.get_world_size(group)
        rank = dist.get_rank(group)
        qkv_req = _align_up(max(default_qkv_bytes, req_qkv_bytes))
        out_req = _align_up(max(default_out_bytes, req_out_bytes))

        if not _TRITON_AVAILABLE:
            detail = "triton is unavailable"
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
                except (ImportError, RuntimeError) as exc:
                    detail = f"symm_mem unavailable: {type(exc).__name__}: {exc}"
            if not detail:
                pg_nccl = getattr(dist, "ProcessGroupNCCL", None)
                try:
                    pg_backend = group._get_backend(device)
                    if pg_nccl is None or not isinstance(pg_backend, pg_nccl):
                        detail = (
                            f"group backend {type(pg_backend).__name__} is not ProcessGroupNCCL"
                        )
                except (AttributeError, RuntimeError) as exc:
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
        total_bytes = 2 * qkv_slot_bytes + 2 * out_slot_bytes

        buf = None
        detail = ""
        try:
            if hasattr(symm_mem, "enable_symm_mem_for_group"):
                symm_mem.enable_symm_mem_for_group(group_name)
            buf = symm_mem.empty(total_bytes, dtype=torch.uint8, device=device)
        except (OSError, RuntimeError) as exc:
            detail = f"symm_mem.empty({total_bytes}) failed: {type(exc).__name__}: {exc}"

        ok, reason, _ = _agree_group(group, not detail, detail)
        if not ok:
            logger.warning(
                f"H3UlyssesP2P[{group_name}]: allocation failed ({reason}); falling back to NCCL."
            )
            return None

        assert buf is not None
        handle = None
        base_offset = 0
        pad_nbytes = 0
        detail = ""
        try:
            handle = symm_mem.rendezvous(buf, group_name)
            pad_nbytes = int(handle.signal_pad_size)
            base_offset = int(handle.offset)
            channels = pad_nbytes // (4 * world_size)
            if int(handle.world_size) != world_size or int(handle.rank) != rank:
                detail = (
                    f"handle rank/world {handle.rank}/{handle.world_size} != {rank}/{world_size}"
                )
            elif base_offset < 0 or base_offset % _ALIGN_BYTES != 0:
                detail = f"unaligned symm_mem offset {base_offset}"
            elif base_offset + total_bytes > int(handle.buffer_size):
                detail = f"buffer_size {handle.buffer_size} < offset {base_offset} + {total_bytes}"
            elif channels < _REQUIRED_CHANNELS:
                detail = f"signal pad offers {channels} channels, need {_REQUIRED_CHANNELS}"
            else:
                handle.get_signal_pad(rank, (pad_nbytes,), torch.uint8).zero_()
                torch.cuda.synchronize(device)
        except (OSError, RuntimeError) as exc:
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

        assert handle is not None
        peer_bufs: list[torch.Tensor] = []
        detail = ""
        try:
            for p in range(world_size):
                if p == rank:
                    peer_bufs.append(buf)
                else:
                    peer_bufs.append(handle.get_buffer(p, (total_bytes,), torch.uint8, base_offset))
            if any(t.data_ptr() % 32 != 0 for t in peer_bufs):
                detail = "peer buffer data_ptr is not 32-byte aligned"
        except RuntimeError as exc:
            detail = f"get_buffer failed: {type(exc).__name__}: {exc}"

        ok, reason, _ = _agree_group(group, not detail, detail)
        if not ok:
            torch.cuda.synchronize(device)
            dist.barrier(group=group)
            logger.warning(
                f"H3UlyssesP2P[{group_name}]: peer mapping failed ({reason}); falling back to NCCL."
            )
            return None

        # Collective marker verification proving peer pointers land in exact peer memory.
        marker = (rank + 1) * 1_000_003
        detail = ""
        try:
            for p in range(world_size):
                peer_bufs[p][rank * _MARKER_BYTES : (rank + 1) * _MARKER_BYTES].view(
                    torch.int64
                ).fill_(marker)
            torch.cuda.synchronize(device)
        except RuntimeError as exc:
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
            if seen != expected:
                detail = f"marker mismatch: seen {seen}, expected {expected}"
            buf[: world_size * _MARKER_BYTES].zero_()
            torch.cuda.synchronize(device)
        except RuntimeError as exc:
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
            out_base = 2 * qkv_slot_bytes
            out_peer_ptrs = (
                torch.tensor(
                    [t.data_ptr() + out_base for t in peer_bufs],
                    dtype=torch.int64,
                    device=device,
                ),
                torch.tensor(
                    [t.data_ptr() + out_base + out_slot_bytes for t in peer_bufs],
                    dtype=torch.int64,
                    device=device,
                ),
            )
        except RuntimeError as exc:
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
            f"out_slot={out_slot_bytes // (1024 * 1024)}MiB x2, offset={base_offset}, "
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
            qkv_peer_ptrs=qkv_peer_ptrs,
            out_peer_ptrs=out_peer_ptrs,
        )


def _get_workspace(
    group_name: str,
    device: torch.device,
    req_qkv_bytes: int = 0,
    req_out_bytes: int = 0,
) -> _UlyssesP2PWorkspace | None:
    state = ensure_u8_runtime_state()
    ws = state.workspaces.get(group_name)
    if ws is _UNAVAILABLE:
        return None
    if isinstance(ws, _UlyssesP2PWorkspace):
        return ws
    if torch.cuda.is_current_stream_capturing():
        return None
    group = state.groups.get(group_name)
    if group is None:
        return None
    created = _try_create_workspace(group, device, req_qkv_bytes, req_out_bytes)
    if created is None and device.type == "cuda":
        torch.cuda.empty_cache()
        created = _try_create_workspace(
            group,
            device,
            req_qkv_bytes,
            req_out_bytes,
            default_qkv_bytes=_FALLBACK_QKV_SLOT_BYTES,
            default_out_bytes=_FALLBACK_OUT_SLOT_BYTES,
        )
    if created is None:
        state.workspaces[group_name] = _UNAVAILABLE
        return None
    state.workspaces[group_name] = created
    return created


if _TRITON_AVAILABLE:
    import inspect as _triton_inspect

    def _triton_jit_symbolic(no_spec_names: tuple[str, ...]):
        """Disable Triton scalar specialization on runtime shape/rank args."""
        params = _triton_inspect.signature(triton.jit).parameters
        if "do_not_specialize" in params:
            return triton.jit(do_not_specialize=list(no_spec_names))
        return triton.jit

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
    ):
        offs_d = tl.arange(0, D)
        src_b_off = b_i64 * stride_b + (peer_i64 * H_LOC) * stride_h
        dst_qb_off = (qkv_i64 * B + b_i64) * H_LOC * S_TOTAL * D

        if HEADS_FIRST:
            # Destination layout on peer: [3, B, H_LOC, S_TOTAL, D]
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
        else:
            # Destination layout on peer: [3, B, S_TOTAL, H_LOC, D]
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

    @_triton_jit_symbolic(("me_rank", "row_offset", "B", "M", "num_m_tiles", "S_TOTAL"))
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
        row_offset,
        B,
        M,
        num_m_tiles,
        S_TOTAL,
        WORLD: tl.constexpr,
        H_LOC: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ITEMS: tl.constexpr,
        HEADS_FIRST: tl.constexpr,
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
            )

    @_triton_jit_symbolic(("me_rank", "dst_head_start", "only_peer", "num_m_tiles", "S_IN"))
    def _ulysses_p2p_out_scatter_kernel(
        out_ptr,
        peer_ptrs_ptr,
        peer_rows_ptr,
        peer_offsets_ptr,
        stride_ob,
        stride_oh,
        stride_os,
        me_rank,
        dst_head_start,
        only_peer,
        num_m_tiles,
        S_IN,
        WORLD: tl.constexpr,
        H_FULL: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        H_COUNT: tl.constexpr = 7,
    ):
        peer_idx = tl.program_id(0)
        tile_bm = tl.program_id(1)

        b = tile_bm // num_m_tiles
        m_tile = tile_bm % num_m_tiles
        swizzled_peer = tl.where(only_peer >= 0, only_peer, (me_rank + 1 + peer_idx) % WORLD)

        peer_m = tl.load(peer_rows_ptr + swizzled_peer)
        m_start = m_tile * BLOCK_M
        if m_start < peer_m:
            peer_off = tl.load(peer_offsets_ptr + swizzled_peer)
            b_i64 = b.to(tl.int64)
            zero64 = b_i64 * 0
            dst_h0_i64 = zero64 + dst_head_start
            peer_m_i64 = peer_m.to(tl.int64)
            peer_off_i64 = peer_off.to(tl.int64)

            dst_base = tl.load(peer_ptrs_ptr + swizzled_peer).to(tl.pointer_type(tl.bfloat16))

            offs_m = m_start + tl.arange(0, BLOCK_M)
            offs_d = tl.arange(0, D)
            m_mask = offs_m < peer_m
            offs_m_i64 = offs_m.to(tl.int64)
            tok_i64 = peer_off_i64 + offs_m_i64
            in_mask = m_mask & (tok_i64 < S_IN)

            out_b_off = b_i64 * stride_ob
            dst_bm_off = (b_i64 * peer_m_i64 + offs_m_i64) * (H_FULL * D) + dst_h0_i64 * D

            for h in tl.static_range(H_COUNT):
                h_i64 = zero64 + h
                o_idx = (
                    out_b_off + h_i64 * stride_oh + tok_i64[:, None] * stride_os + offs_d[None, :]
                )
                d_idx = dst_bm_off[:, None] + h_i64 * D + offs_d[None, :]
                val = tl.load(
                    out_ptr + o_idx,
                    mask=in_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                )
                tl.store(dst_base + d_idx, val, mask=m_mask[:, None], cache_modifier=".cs")

    @_triton_jit_symbolic(("me_rank", "S_VALID"))
    def _ulysses_p2p_out_deleg_native_triton_kernel(
        out_rag_ptr,
        peer_ptrs_ptr,
        peer_rows_ptr,
        peer_offsets_ptr,
        native_meta_ptr,
        me_rank,
        S_VALID,
        WORLD: tl.constexpr,
        H_LOC: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        H_START: tl.constexpr = 0,
        H_COUNT: tl.constexpr = 0,
    ):
        """Triton fallback for donor rank's Wave-1 native heads with per-head [q_lo, q_hi) guard."""
        peer_idx = tl.program_id(0)
        m_tile = tl.program_id(1)
        swizzled_peer = (me_rank + 1 + peer_idx) % WORLD

        peer_m = tl.load(peer_rows_ptr + swizzled_peer)
        m_start = m_tile * BLOCK_M
        if m_start < peer_m:
            peer_off = tl.load(peer_offsets_ptr + swizzled_peer)
            dst_base = tl.load(peer_ptrs_ptr + swizzled_peer).to(tl.pointer_type(tl.bfloat16))

            offs_m = m_start + tl.arange(0, BLOCK_M)
            offs_d = tl.arange(0, D)
            m_mask = offs_m < peer_m
            offs_m_i64 = offs_m.to(tl.int64)
            peer_off_i64 = peer_off.to(tl.int64)
            zero64 = peer_off_i64 * 0
            tok_i64 = peer_off_i64 + offs_m_i64
            s_valid_i64 = zero64 + S_VALID

            H_FULL = WORLD * H_LOC
            EFF_H_CNT: tl.constexpr = H_LOC if H_COUNT == 0 else H_COUNT
            me_i64 = zero64 + me_rank
            dst_m_off = offs_m_i64 * (H_FULL * D) + (me_i64 * H_LOC + H_START) * D

            for h in tl.static_range(EFF_H_CNT):
                q_lo = tl.load(native_meta_ptr + h * 4 + 0).to(tl.int64)
                q_hi = tl.load(native_meta_ptr + h * 4 + 1).to(tl.int64)
                src_off = tl.load(native_meta_ptr + h * 4 + 2).to(tl.int64)
                is_tail = tl.load(native_meta_ptr + h * 4 + 3)

                in_range = m_mask & (tok_i64 >= q_lo) & (tok_i64 < q_hi)
                tail_mask = m_mask & (tok_i64 >= s_valid_i64) & (is_tail != 0)
                store_mask = in_range | tail_mask

                src_tok = src_off + tok_i64
                s_idx = src_tok[:, None] * D + offs_d[None, :]
                d_idx = dst_m_off[:, None] + h * D + offs_d[None, :]
                val = tl.load(
                    out_rag_ptr + s_idx,
                    mask=in_range[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                )
                tl.store(dst_base + d_idx, val, mask=store_mask[:, None], cache_modifier=".cs")

    @_triton_jit_symbolic(("me_rank", "S_PADDED"))
    def _ulysses_p2p_out_deleg_slices_kernel(
        out_rag_ptr,
        peer_ptrs_ptr,
        peer_rows_ptr,
        peer_offsets_ptr,
        deleg_meta_ptr,
        me_rank,
        S_PADDED,
        WORLD: tl.constexpr,
        H_FULL: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Peer-first coalesced scatter for helper rank's delegated Q-row output slices (~2-4 us)."""
        peer_idx = tl.program_id(0)
        task_idx = tl.program_id(1)
        m_tile = tl.program_id(2)
        swizzled_peer = (me_rank + 1 + peer_idx) % WORLD

        tb = task_idx * 5
        global_head = tl.load(deleg_meta_ptr + tb + 0)
        q_lo = tl.load(deleg_meta_ptr + tb + 1)
        q_hi = tl.load(deleg_meta_ptr + tb + 2)
        src_tok_base = tl.load(deleg_meta_ptr + tb + 3)
        is_tail = tl.load(deleg_meta_ptr + tb + 4)

        peer_off = tl.load(peer_offsets_ptr + swizzled_peer)
        peer_m = tl.load(peer_rows_ptr + swizzled_peer)

        end_tok = tl.where(is_tail != 0, S_PADDED, q_hi)
        ov_lo = tl.maximum(q_lo, peer_off)
        ov_hi = tl.minimum(end_tok, peer_off + peer_m)
        ov_len = ov_hi - ov_lo

        m_start = m_tile * BLOCK_M
        if m_start < ov_len:
            dst_base = tl.load(peer_ptrs_ptr + swizzled_peer).to(tl.pointer_type(tl.bfloat16))
            offs_m = m_start + tl.arange(0, BLOCK_M)
            tok = ov_lo + offs_m
            m_mask = tok < ov_hi
            in_mask = m_mask & (tok < q_hi)

            src_tok = (src_tok_base + (tok - q_lo)).to(tl.int64)
            dst_row = (tok - peer_off).to(tl.int64)
            offs_d = tl.arange(0, D)

            s_idx = src_tok[:, None] * D + offs_d[None, :]
            d_idx = (dst_row * (H_FULL * D) + global_head.to(tl.int64) * D)[:, None] + offs_d[
                None, :
            ]
            val = tl.load(
                out_rag_ptr + s_idx,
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
        """SM100 CuTe-DSL SMEM-transpose 256-bit v8 peer-first P2P out-scatter for ``h_count`` heads.

        Supports arbitrary runtime ``dst_head_start`` (covering both uniform H=7 and Mode A
        whole-head redistribution H_r in {6,7,8}) and optional ``only_peer >= 0`` single-peer
        launch (for Round-4 Option B non-CE local SM self-copy).
        """

        def __init__(self, h_count: int = _CUTE_OUT_H_LOC) -> None:
            self.h_count = int(h_count)
            self.smem_row_bytes = self.h_count * _CUTE_OUT_HEAD_DIM * 2
            self.cols_per_row = self.h_count * 8
            self.threads = self.h_count * 32
            self.smem_u32s = _CUTE_OUT_BLOCK_M * self.smem_row_bytes // 4

        @cute.jit
        def __call__(
            self,
            mOut: cute.Tensor,
            mPeerPtrs: cute.Tensor,
            mPeerRows: cute.Tensor,
            mPeerOffsets: cute.Tensor,
            me_rank: Int32,
            dst_head_start: Int32,
            only_peer: Int32,
            max_peer_rows: Int32,
            stream: cuda.CUstream,
        ):
            batch = mOut.shape[0]
            s_in = mOut.shape[2]
            stride_ob_bytes = Int64(mOut.stride[0]) * Int64(2)
            stride_oh_bytes = Int64(mOut.stride[1]) * Int64(2)
            stride_os_bytes = Int64(mOut.stride[2]) * Int64(2)
            num_m_tiles = (max_peer_rows + _CUTE_OUT_BLOCK_M - 1) // _CUTE_OUT_BLOCK_M
            tiles_per_peer = batch * num_m_tiles
            grid_peers = Int32(_CUTE_OUT_WORLD)
            if only_peer >= Int32(0):
                grid_peers = Int32(1)
            self._ulysses_p2p_out_cute_pf_kernel(
                mOut,
                mPeerPtrs,
                mPeerRows,
                mPeerOffsets,
                stride_ob_bytes,
                stride_oh_bytes,
                stride_os_bytes,
                me_rank,
                dst_head_start,
                only_peer,
                num_m_tiles,
                s_in,
            ).launch(
                grid=[grid_peers, tiles_per_peer, 1],
                block=[self.threads, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def _ulysses_p2p_out_cute_pf_kernel(
            self,
            mOut: cute.Tensor,
            mPeerPtrs: cute.Tensor,
            mPeerRows: cute.Tensor,
            mPeerOffsets: cute.Tensor,
            stride_ob_bytes: Int64,
            stride_oh_bytes: Int64,
            stride_os_bytes: Int64,
            me_rank: Int32,
            dst_head_start: Int32,
            only_peer: Int32,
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
            peer = (me_rank + 1 + peer_idx) % _CUTE_OUT_WORLD
            if only_peer >= Int32(0):
                peer = only_peer

            b = tile_bm // num_m_tiles
            m_tile = tile_bm - b * num_m_tiles
            m_start = m_tile * _CUTE_OUT_BLOCK_M
            peer_rows = Int32(mPeerRows[peer])

            # CTA-uniform guard skips excess tiles when peer_rows < max_peer_rows.
            if m_start < peer_rows:
                peer_offset = Int32(mPeerOffsets[peer])
                tok_base = Int64(peer_offset) + Int64(m_start)
                s_in_i64 = Int64(s_in)

                # Load phase: h_count warps = h_count heads (warp_id = h_in), 32 lanes = 4 rows x 8 v8 chunks.
                # Swizzle c16 = 2*c32 + (half ^ (c32 >> 2)) yields 0-way bank conflicts for both
                # 128-bit SMEM writes (Load -> SMEM) and 128-bit SMEM reads (SMEM -> v8 Store).
                r_in = lane_id // 8
                c32_in = lane_id - r_in * 8
                flip_in = c32_in // 4
                c16_in_lo = c32_in * 2 + flip_in
                c16_in_hi = c32_in * 2 + (1 - flip_in)
                smem_in_lo = smem_base + r_in * self.smem_row_bytes + warp_id * 256 + c16_in_lo * 16
                smem_in_hi = smem_base + r_in * self.smem_row_bytes + warp_id * 256 + c16_in_hi * 16
                src_tile_h_base = (
                    out_base
                    + Int64(b) * stride_ob_bytes
                    + Int64(warp_id) * stride_oh_bytes
                    + Int64(c32_in * 32)
                )

                # Store phase: (32 * h_count) threads = 4 rows x (8 * h_count) contiguous 32 B v8 bursts.
                r_out = tidx // self.cols_per_row
                col32 = tidx - r_out * self.cols_per_row
                h_out = col32 // 8
                c32_out = col32 - h_out * 8
                flip_out = c32_out // 4
                c16_out_lo = c32_out * 2 + flip_out
                c16_out_hi = c32_out * 2 + (1 - flip_out)
                smem_out_lo = (
                    smem_base + r_out * self.smem_row_bytes + h_out * 256 + c16_out_lo * 16
                )
                smem_out_hi = (
                    smem_base + r_out * self.smem_row_bytes + h_out * 256 + c16_out_hi * 16
                )
                dst_peer_base = Int64(mPeerPtrs[peer])
                dst_out = (
                    dst_peer_base
                    + (Int64(b) * Int64(peer_rows) + Int64(m_start + r_out))
                    * Int64(_CUTE_OUT_DST_ROW_BYTES)
                    + Int64(dst_head_start) * Int64(_CUTE_OUT_HEAD_DIM * 2)
                    + Int64(col32 * 32)
                )

                # CTA-uniform interior fast path (>99.96% of CTAs) vs bounds-checked zero-pad boundary.
                if (
                    m_start + _CUTE_OUT_BLOCK_M <= peer_rows
                    and tok_base + Int64(_CUTE_OUT_BLOCK_M) <= s_in_i64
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

    _UlyssesP2POutCute._ulysses_p2p_out_cute_pf_kernel.set_name_prefix(
        _UlyssesP2POutCute.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    class _UlyssesP2POutDelegNativeCute:
        """SM100 CuTe-DSL SMEM-transpose P2P out-scatter for donor Wave-1 native heads.

        Applies per-head ``[q_lo, q_hi)`` ownership masks (from ``mNativeMeta``) over
        ``h_count`` heads starting at local head ``h_start`` so delegated query rows of
        donated head(s) are skipped and Copy-Engine Wave-0 heads ``[0, h_start)`` are
        never touched while remaining native heads stream at full 256-bit ``st.global.cs.v8.u32``
        burst throughput with zero idle warps and zero write races.
        """

        def __init__(self, h_start: int = 0, h_count: int = _CUTE_OUT_H_LOC) -> None:
            self.h_start = int(h_start)
            self.h_count = int(h_count)
            self.smem_row_bytes = self.h_count * _CUTE_OUT_HEAD_DIM * 2
            self.cols_per_row = self.h_count * 8
            self.threads = self.h_count * 32
            self.smem_u32s = _CUTE_OUT_BLOCK_M * self.smem_row_bytes // 4
            self.dst_h_byte_off = self.h_start * _CUTE_OUT_HEAD_DIM * 2

        @cute.jit
        def __call__(
            self,
            mOutRag: cute.Tensor,
            mPeerPtrs: cute.Tensor,
            mPeerRows: cute.Tensor,
            mPeerOffsets: cute.Tensor,
            mNativeMeta: cute.Tensor,
            me_rank: Int32,
            max_peer_rows: Int32,
            s_valid: Int32,
            stream: cuda.CUstream,
        ):
            num_m_tiles = (max_peer_rows + _CUTE_OUT_BLOCK_M - 1) // _CUTE_OUT_BLOCK_M
            self._ulysses_p2p_out_deleg_native_kernel(
                mOutRag,
                mPeerPtrs,
                mPeerRows,
                mPeerOffsets,
                mNativeMeta,
                me_rank,
                s_valid,
            ).launch(
                grid=[_CUTE_OUT_WORLD, num_m_tiles, 1],
                block=[self.threads, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def _ulysses_p2p_out_deleg_native_kernel(
            self,
            mOutRag: cute.Tensor,
            mPeerPtrs: cute.Tensor,
            mPeerRows: cute.Tensor,
            mPeerOffsets: cute.Tensor,
            mNativeMeta: cute.Tensor,
            me_rank: Int32,
            s_valid: Int32,
        ):
            peer_idx, m_tile, _ = cute.arch.block_idx()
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
            out_base = mOutRag.iterator.toint()  # pyrefly: ignore[missing-attribute]
            peer = (me_rank + 1 + peer_idx) % _CUTE_OUT_WORLD

            m_start = m_tile * _CUTE_OUT_BLOCK_M
            peer_rows = Int32(mPeerRows[peer])

            if m_start < peer_rows:
                peer_offset = Int32(mPeerOffsets[peer])
                tok_base = Int64(peer_offset) + Int64(m_start)
                s_valid_i64 = Int64(s_valid)

                # Load phase: h_count warps = h_count native heads, 32 lanes = 4 rows x 8 v8 chunks.
                r_in = lane_id // 8
                c32_in = lane_id - r_in * 8
                flip_in = c32_in // 4
                c16_in_lo = c32_in * 2 + flip_in
                c16_in_hi = c32_in * 2 + (1 - flip_in)
                smem_in_lo = smem_base + r_in * self.smem_row_bytes + warp_id * 256 + c16_in_lo * 16
                smem_in_hi = smem_base + r_in * self.smem_row_bytes + warp_id * 256 + c16_in_hi * 16

                q_lo_in = Int64(mNativeMeta[warp_id * 4 + 0])
                q_hi_in = Int64(mNativeMeta[warp_id * 4 + 1])
                src_off_in = Int64(mNativeMeta[warp_id * 4 + 2])
                is_tail_in = Int32(mNativeMeta[warp_id * 4 + 3])

                m_row_in = m_start + r_in
                tok_in = tok_base + Int64(r_in)
                if m_row_in < peer_rows:
                    if tok_in >= q_lo_in and tok_in < q_hi_in:
                        src_addr = (
                            out_base + (src_off_in + tok_in) * Int64(256) + Int64(c32_in * 32)
                        )
                        v0 = _ld_global_v8_ef(src_addr)
                        _st_shared_v4(smem_in_lo, [v0[0], v0[1], v0[2], v0[3]])
                        _st_shared_v4(smem_in_hi, [v0[4], v0[5], v0[6], v0[7]])
                    else:
                        if tok_in >= s_valid_i64 and is_tail_in != Int32(0):
                            z = Uint32(0)
                            _st_shared_v4(smem_in_lo, [z, z, z, z])
                            _st_shared_v4(smem_in_hi, [z, z, z, z])

                cute.arch.barrier()

                # Store phase: (32 * h_count) threads = 4 rows x (8 * h_count) 32 B v8 chunks.
                r_out = tidx // self.cols_per_row
                col32 = tidx - r_out * self.cols_per_row
                h_out = col32 // 8
                c32_out = col32 - h_out * 8
                flip_out = c32_out // 4
                c16_out_lo = c32_out * 2 + flip_out
                c16_out_hi = c32_out * 2 + (1 - flip_out)
                smem_out_lo = (
                    smem_base + r_out * self.smem_row_bytes + h_out * 256 + c16_out_lo * 16
                )
                smem_out_hi = (
                    smem_base + r_out * self.smem_row_bytes + h_out * 256 + c16_out_hi * 16
                )

                m_row_out = m_start + r_out
                tok_out = tok_base + Int64(r_out)
                q_lo_out = Int64(mNativeMeta[h_out * 4 + 0])
                q_hi_out = Int64(mNativeMeta[h_out * 4 + 1])
                is_tail_out = Int32(mNativeMeta[h_out * 4 + 3])

                if m_row_out < peer_rows:
                    do_store = Int32(0)
                    if tok_out >= q_lo_out and tok_out < q_hi_out:
                        do_store = Int32(1)
                    if tok_out >= s_valid_i64 and is_tail_out != Int32(0):
                        do_store = Int32(1)
                    if do_store != Int32(0):
                        dst_peer_base = Int64(mPeerPtrs[peer])
                        dst_out = (
                            dst_peer_base
                            + Int64(m_row_out) * Int64(_CUTE_OUT_DST_ROW_BYTES)
                            + Int64(me_rank) * Int64(_CUTE_OUT_ROW_HEADS_BYTES)
                            + Int64(self.dst_h_byte_off)
                            + Int64(col32 * 32)
                        )
                        lo0 = _ld_shared_v4(smem_out_lo)
                        hi0 = _ld_shared_v4(smem_out_hi)
                        _st_global_v8_cs(dst_out, lo0 + hi0)

    _UlyssesP2POutDelegNativeCute._ulysses_p2p_out_deleg_native_kernel.set_name_prefix(
        _UlyssesP2POutDelegNativeCute.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    def _get_compiled_out_cute(
        device: torch.device,
        *,
        h_start: int = 0,
        h_count: int = _CUTE_OUT_H_LOC,
    ):
        del h_start  # dst_head_start is now a runtime Int32 -> strictly 1 compile key per h_count!
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        key = (dev_idx, int(h_count))
        fn = _OUT_CUTE_CACHE.get(key)
        if fn is None:
            with torch.cuda.device(device):
                op = _UlyssesP2POutCute(h_count=h_count)
                b_sym = cute.sym_int()
                s_sym = cute.sym_int()
                sb_sym = cute.sym_int(divisibility=16)
                sh_sym = cute.sym_int(divisibility=16)
                ss_sym = cute.sym_int(divisibility=16)
                m_out_f = make_fake_tensor(
                    cutlass.BFloat16,
                    (b_sym, int(h_count), s_sym, _CUTE_OUT_HEAD_DIM),
                    stride=(sb_sym, sh_sym, ss_sym, 1),
                    assumed_align=32,
                )
                peer_ptrs_f = make_fake_compact_tensor(
                    Int64, (_CUTE_OUT_WORLD,), stride_order=(0,), assumed_align=16
                )
                peer_rows_f = make_fake_compact_tensor(
                    Int32, (_CUTE_OUT_WORLD,), stride_order=(0,), assumed_align=16
                )
                peer_offsets_f = make_fake_compact_tensor(
                    Int32, (_CUTE_OUT_WORLD,), stride_order=(0,), assumed_align=16
                )
                stream = make_fake_stream(use_tvm_ffi_env_stream=True)
                fn = cute.compile(
                    op,
                    m_out_f,
                    peer_ptrs_f,
                    peer_rows_f,
                    peer_offsets_f,
                    Int32(0),
                    Int32(0),
                    Int32(-1),
                    Int32(0),
                    stream,
                    options="--enable-tvm-ffi",
                )
                _OUT_CUTE_CACHE[key] = fn
                logger.info(
                    f"H3UlyssesP2POutCute[dev={dev_idx}, h_count={h_count}]: "
                    f"compiled SM100 {h_count} KB SMEM-transpose "
                    f"(block_m={_CUTE_OUT_BLOCK_M}, v8, cs, runtime dst_head_start & only_peer)."
                )
        return fn

    def _get_compiled_out_deleg_native_cute(
        device: torch.device,
        *,
        h_start: int = 0,
        h_count: int = _CUTE_OUT_H_LOC,
    ):
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        key = (dev_idx, int(h_start), int(h_count))
        fn = _OUT_DELEG_NATIVE_CUTE_CACHE.get(key)
        if fn is None:
            with torch.cuda.device(device):
                op = _UlyssesP2POutDelegNativeCute(h_start=h_start, h_count=h_count)
                q_sym = cute.sym_int()
                m_out_f = make_fake_compact_tensor(
                    cutlass.BFloat16,
                    (q_sym, _CUTE_OUT_HEAD_DIM),
                    stride_order=(1, 0),
                    assumed_align=32,
                )
                peer_ptrs_f = make_fake_compact_tensor(
                    Int64, (_CUTE_OUT_WORLD,), stride_order=(0,), assumed_align=16
                )
                peer_rows_f = make_fake_compact_tensor(
                    Int32, (_CUTE_OUT_WORLD,), stride_order=(0,), assumed_align=16
                )
                peer_offsets_f = make_fake_compact_tensor(
                    Int32, (_CUTE_OUT_WORLD,), stride_order=(0,), assumed_align=16
                )
                native_meta_f = make_fake_compact_tensor(
                    Int32, (int(h_count) * 4,), stride_order=(0,), assumed_align=16
                )
                stream = make_fake_stream(use_tvm_ffi_env_stream=True)
                fn = cute.compile(
                    op,
                    m_out_f,
                    peer_ptrs_f,
                    peer_rows_f,
                    peer_offsets_f,
                    native_meta_f,
                    Int32(0),
                    Int32(0),
                    Int32(0),
                    stream,
                    options="--enable-tvm-ffi",
                )
                _OUT_DELEG_NATIVE_CUTE_CACHE[key] = fn
                logger.info(
                    f"H3UlyssesP2POutDelegNativeCute[dev={dev_idx}, h={h_start}..{h_start + h_count - 1}]: "
                    f"compiled SM100 {h_count} KB SMEM-transpose donor native out-scatter "
                    f"(v8, cs, peer-first, masked)."
                )
        return fn


def prewarm_out_scatter_cute_variant(
    device: torch.device,
    *,
    h_start: int,
    h_count: int,
    masked: bool = False,
) -> bool:
    """Pre-compile an SM100 CuTe-DSL Wave-1 output scatter variant during untimed warmup.

    Prevents Step-1 JIT recompilation stalls when a timed request shifts ``T_head`` (e.g.
    ``T_head=149`` -> ``148`` on ``V11``) and changes a rank's adaptive ``per_rank_ce_heads``.
    Purely device-local (zero collectives). Returns True if compiled/cached, False otherwise.
    """
    eff_start = int(h_start)
    eff_count = int(h_count)
    if (
        not _CUTE_DSL_AVAILABLE
        or device is None
        or device.type != "cuda"
        or not torch.cuda.is_available()
        or eff_count <= 0
        or eff_start < 0
        or eff_start + eff_count > _CUTE_OUT_H_LOC
    ):
        return False
    try:
        if tuple(torch.cuda.get_device_capability(device)) not in ((10, 0), (10, 3)):
            return False
        if masked:
            _get_compiled_out_deleg_native_cute(device, h_start=eff_start, h_count=eff_count)
        else:
            _get_compiled_out_cute(device, h_start=eff_start, h_count=eff_count)
        return True
    except (OSError, RuntimeError):
        return False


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


def _exchange_qkv_asym_nccl(
    tensor: torch.Tensor, group: dist.ProcessGroup, shard_rows: tuple[int, ...]
) -> torch.Tensor:
    """Variable-row NCCL all-to-all scattering heads [B, M_r, H, D] -> [B, S_total, H_loc, D]."""
    world_size = len(shard_rows)
    batch, local_rows, heads, dim = tensor.shape
    local_heads = heads // world_size
    s_total = sum(shard_rows)
    send = tensor.view(batch, local_rows, world_size, local_heads, dim).permute(2, 0, 1, 3, 4)
    send_flat = send.contiguous().reshape(-1)
    in_splits = [batch * local_rows * local_heads * dim] * world_size
    out_splits = [batch * m_q * local_heads * dim for m_q in shard_rows]
    recv_flat = tensor.new_empty((batch * s_total * local_heads * dim,))
    dist.all_to_all_single(
        recv_flat,
        send_flat,
        output_split_sizes=out_splits,
        input_split_sizes=in_splits,
        group=group,
    )
    chunks = [
        chunk.view(batch, m_q, local_heads, dim)
        for chunk, m_q in zip(recv_flat.split(out_splits), shard_rows, strict=True)
    ]
    return torch.cat(chunks, dim=1).contiguous()


def _exchange_out_asym_nccl(
    out: torch.Tensor, group: dist.ProcessGroup, shard_rows: tuple[int, ...], local_rows: int
) -> torch.Tensor:
    """Variable-row NCCL all-to-all scattering [B, S_total, H_loc, D] -> [B, M_r, H, D]."""
    world_size = len(shard_rows)
    batch, s_total, local_heads, dim = out.shape
    assert s_total == sum(shard_rows)
    send_parts = []
    cursor = 0
    for m_q in shard_rows:
        send_parts.append(out[:, cursor : cursor + m_q, :, :].contiguous().reshape(-1))
        cursor += m_q
    send_flat = torch.cat(send_parts, dim=0)
    in_splits = [batch * m_q * local_heads * dim for m_q in shard_rows]
    out_splits = [batch * local_rows * local_heads * dim] * world_size
    recv_flat = out.new_empty((world_size * batch * local_rows * local_heads * dim,))
    dist.all_to_all_single(
        recv_flat,
        send_flat,
        output_split_sizes=out_splits,
        input_split_sizes=in_splits,
        group=group,
    )
    return (
        recv_flat.view(world_size, batch, local_rows, local_heads, dim)
        .permute(1, 2, 0, 3, 4)
        .reshape(batch, local_rows, world_size * local_heads, dim)
        .contiguous()
    )


def _fallback_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    group_name: str,
    heads_first: bool,
    shard_rows: tuple[int, ...] | None = None,
) -> torch.Tensor:
    group = ensure_u8_runtime_state().groups[group_name]
    is_asym = shard_rows is not None and len(set(shard_rows)) > 1

    def _exchange(x: torch.Tensor) -> torch.Tensor:
        if is_asym:
            assert shard_rows is not None
            out = _exchange_qkv_asym_nccl(x, group, shard_rows)
        else:
            out = _exchange_shards_nccl(x, group, scatter_dim=2, gather_dim=1)
        return out.transpose(1, 2) if heads_first else out

    return torch.stack((_exchange(q), _exchange(k), _exchange(v)), dim=0)


def _fallback_out(
    out: torch.Tensor,
    group_name: str,
    heads_first: bool,
    local_rows: int,
    world_size: int,
    shard_rows: tuple[int, ...] | None = None,
) -> torch.Tensor:
    group = ensure_u8_runtime_state().groups[group_name]
    is_asym = shard_rows is not None and len(set(shard_rows)) > 1
    seq = sum(shard_rows) if shard_rows is not None else local_rows * world_size
    if heads_first:
        batch, local_heads, s_in, dim = out.shape
        if s_in < seq:
            out = F.pad(out, (0, 0, 0, seq - s_in))
        out = out.transpose(1, 2)
    else:
        batch, s_in, local_heads, dim = out.shape
        if s_in < seq:
            out = F.pad(out, (0, 0, 0, 0, 0, seq - s_in))
    out = out.reshape(batch, seq, local_heads, dim).contiguous()
    if is_asym:
        assert shard_rows is not None
        return _exchange_out_asym_nccl(out, group, shard_rows, local_rows)
    return _exchange_shards_nccl(out, group, scatter_dim=1, gather_dim=2)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_ulysses_p2p_qkv_u8",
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
    row_offset: int = -1,
    s_total: int = -1,
    shard_rows_spec: str = "",
) -> torch.Tensor:
    """Direct symm_mem P2P scatter for Ulysses QKV A2A (torch.compile-safe, zero graph breaks)."""
    batch, local_rows, heads, dim = q.shape
    local_heads = heads // world_size
    shard_rows = _parse_shard_rows_spec(shard_rows_spec, local_rows, world_size, group_name)
    seq = sum(shard_rows) if s_total < 0 else s_total
    if batch == 0 or seq == 0:
        shape = (
            (3, batch, local_heads, seq, dim) if heads_first else (3, batch, seq, local_heads, dim)
        )
        return q.new_empty(shape)

    n_elems = 3 * batch * local_heads * seq * dim
    n_bytes = n_elems * 2
    ws = _get_workspace(group_name, q.device, req_qkv_bytes=n_bytes)
    if (
        ws is None
        or not _TRITON_AVAILABLE
        or ws.world_size != world_size
        or n_bytes > ws.qkv_slot_bytes
        or dim != 128
    ):
        return _fallback_qkv(q, k, v, group_name, heads_first, shard_rows)

    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()

    eff_row_offset = sum(shard_rows[: ws.rank]) if row_offset < 0 else row_offset
    slot, peer_ptrs, elem_offset = ws.next_qkv_slot()
    if local_rows > 0:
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
            eff_row_offset,
            batch,
            local_rows,
            num_m_tiles,
            seq,
            WORLD=world_size,
            H_LOC=local_heads,
            D=dim,
            BLOCK_M=block_m,
            ITEMS=items,
            HEADS_FIRST=heads_first,
            num_warps=8,
        )
    _hot_timing_qkv_pre_barrier(q.device)
    ws.handle.barrier(channel=slot, timeout_ms=_DEFAULT_TIMEOUT_MS)
    _hot_timing_qkv_post_barrier(q.device)
    recv = ws.local_bf16[elem_offset : elem_offset + n_elems]
    if heads_first:
        return recv.view(3, batch, local_heads, seq, dim)
    return recv.view(3, batch, seq, local_heads, dim)


@h3_ulysses_p2p_qkv.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    group_name: str,
    heads_first: bool,
    world_size: int,
    row_offset: int = -1,
    s_total: int = -1,
    shard_rows_spec: str = "",
) -> torch.Tensor:
    del k, v, group_name, row_offset
    batch, local_rows, heads, dim = q.shape
    local_heads = heads // world_size
    if s_total >= 0:
        seq = s_total
    elif shard_rows_spec:
        seq = sum(_parse_shard_rows_spec(shard_rows_spec, local_rows, world_size))
    else:
        seq = local_rows * world_size
    if heads_first:
        return q.new_empty((3, batch, local_heads, seq, dim))
    return q.new_empty((3, batch, seq, local_heads, dim))


def _launch_out_scatter_kernel(
    out: torch.Tensor,
    ws: _UlyssesP2PWorkspace,
    peer_ptrs: torch.Tensor,
    peer_rows_dev: torch.Tensor,
    peer_offsets_dev: torch.Tensor,
    heads_first: bool,
    max_peer_rows: int,
    world_size: int,
    *,
    h_start: int = 0,
    heads_per_rank: int = 0,
    global_head_offset: int = -1,
    full_heads: int = -1,
    only_peer: int = -1,
) -> None:
    """Dispatch SM100 CuTe-DSL ``cute_pf_m4_v8_cs`` or peer-first Triton fallback.

    Supports both uniform ``H_loc=7`` and Round-4 Mode A whole-head redistribution
    (via ``global_head_offset`` / ``full_heads``) as well as single-peer local SM
    self-copy (``only_peer = ws.rank``).
    """
    if out.stride(-1) != 1:
        out = out.contiguous()

    if heads_first:
        batch, h_count, s_in, dim = out.shape
        out_bhsd = out
        stride_ob, stride_oh, stride_os = out.stride(0), out.stride(1), out.stride(2)
    else:
        batch, s_in, h_count, dim = out.shape
        out_bhsd = out.transpose(1, 2)
        stride_ob, stride_os, stride_oh = out.stride(0), out.stride(1), out.stride(2)

    eff_h_loc = heads_per_rank if heads_per_rank > 0 else h_count
    eff_full_heads = full_heads if full_heads > 0 else (eff_h_loc * world_size)
    eff_dst_head_start = (
        (global_head_offset + h_start)
        if global_head_offset >= 0
        else (ws.rank * eff_h_loc + h_start)
    )

    if (
        _CUTE_DSL_AVAILABLE
        and world_size == _CUTE_OUT_WORLD
        and eff_full_heads == _CUTE_OUT_H_FULL
        and 1 <= h_count <= 8
        and 0 <= eff_dst_head_start
        and eff_dst_head_start + h_count <= _CUTE_OUT_H_FULL
        and dim == _CUTE_OUT_HEAD_DIM
        and s_in > 0
        and max_peer_rows > 0
        and out_bhsd.is_cuda
        and out_bhsd.dtype == torch.bfloat16
        and out_bhsd.stride(3) == 1
        and (out_bhsd.stride(0) % 16 == 0)
        and (out_bhsd.stride(1) % 16 == 0)
        and (out_bhsd.stride(2) % 16 == 0)
        and (out_bhsd.data_ptr() % 32 == 0)
        and tuple(torch.cuda.get_device_capability(out_bhsd.device)) in ((10, 0), (10, 3))
    ):
        fn = _get_compiled_out_cute(out_bhsd.device, h_count=h_count)
        with torch.cuda.device(out_bhsd.device):
            fn(
                out_bhsd,
                peer_ptrs,
                peer_rows_dev,
                peer_offsets_dev,
                int(ws.rank),
                int(eff_dst_head_start),
                int(only_peer),
                int(max_peer_rows),
            )
        return

    block_m = 16
    num_m_tiles = (max_peer_rows + block_m - 1) // block_m
    grid = (1 if only_peer >= 0 else world_size, batch * num_m_tiles)
    _ulysses_p2p_out_scatter_kernel[grid](
        out,
        peer_ptrs,
        peer_rows_dev,
        peer_offsets_dev,
        stride_ob,
        stride_oh,
        stride_os,
        ws.rank,
        eff_dst_head_start,
        only_peer,
        num_m_tiles,
        s_in,
        WORLD=world_size,
        H_FULL=eff_full_heads,
        D=dim,
        BLOCK_M=block_m,
        H_COUNT=h_count,
        num_warps=8,
    )


def h3_ulysses_p2p_out_var_heads(
    out: torch.Tensor,
    ws: _UlyssesP2PWorkspace,
    shard_rows: tuple[int, ...],
    local_rows: int,
    *,
    global_head_offset: int,
    full_heads: int = _CUTE_OUT_H_FULL,
    heads_first: bool = False,
) -> torch.Tensor:
    """Direct symm_mem P2P out-scatter for Round-4 Mode A variable per-rank head counts."""
    batch = int(out.shape[0])
    dim = int(out.shape[3])
    max_peer_rows = max(shard_rows) if shard_rows else 0
    if batch == 0 or max_peer_rows == 0:
        return out.new_empty((batch, local_rows, full_heads, dim))
    slot, peer_ptrs, elem_offset = ws.next_out_slot()
    peer_rows_dev, peer_offsets_dev, cached_max = ws.get_peer_shard_meta(shard_rows)
    _launch_out_scatter_kernel(
        out,
        ws,
        peer_ptrs,
        peer_rows_dev,
        peer_offsets_dev,
        heads_first,
        cached_max,
        ws.world_size,
        global_head_offset=global_head_offset,
        full_heads=full_heads,
    )
    _hot_timing_out_pre_barrier(out.device)
    ws.handle.barrier(channel=2 + slot, timeout_ms=_DEFAULT_TIMEOUT_MS)
    _hot_timing_out_post_barrier(out.device)
    n_elems = batch * local_rows * full_heads * dim
    return ws.local_bf16[elem_offset : elem_offset + n_elems].view(
        batch, local_rows, full_heads, dim
    )


def _launch_out_scatter_deleg_native(
    out_rag_2d: torch.Tensor,
    ws: _UlyssesP2PWorkspace,
    peer_ptrs: torch.Tensor,
    peer_rows_dev: torch.Tensor,
    peer_offsets_dev: torch.Tensor,
    plan: H3FmhaDelegationPlan,
    max_peer_rows: int,
    *,
    h_start: int = 0,
    h_count: int = 0,
) -> None:
    """Scatter donor rank's Wave-1 native heads using SM100 CuTe-DSL (with Triton fallback)."""
    eff_h_start = int(h_start)
    eff_h_count = int(h_count) if h_count > 0 else (plan.heads_per_rank - eff_h_start)
    if eff_h_count <= 0:
        return
    if (
        _CUTE_DSL_AVAILABLE
        and plan.world_size == _CUTE_OUT_WORLD
        and plan.heads_per_rank == _CUTE_OUT_H_LOC
        and 1 <= eff_h_count <= _CUTE_OUT_H_LOC
        and 0 <= eff_h_start
        and eff_h_start + eff_h_count <= _CUTE_OUT_H_LOC
        and max_peer_rows > 0
        and out_rag_2d.is_cuda
        and out_rag_2d.dtype == torch.bfloat16
        and out_rag_2d.is_contiguous()
        and (out_rag_2d.data_ptr() % 32 == 0)
        and tuple(torch.cuda.get_device_capability(out_rag_2d.device)) in ((10, 0), (10, 3))
    ):
        fn = _get_compiled_out_deleg_native_cute(
            out_rag_2d.device, h_start=eff_h_start, h_count=eff_h_count
        )
        with torch.cuda.device(out_rag_2d.device):
            fn(
                out_rag_2d,
                peer_ptrs,
                peer_rows_dev,
                peer_offsets_dev,
                plan.native_meta_dev,
                int(ws.rank),
                int(max_peer_rows),
                int(plan.valid_seq_len),
            )
        return

    block_m = 16
    num_m_tiles = (max_peer_rows + block_m - 1) // block_m
    grid = (plan.world_size, num_m_tiles)
    _ulysses_p2p_out_deleg_native_triton_kernel[grid](
        out_rag_2d,
        peer_ptrs,
        peer_rows_dev,
        peer_offsets_dev,
        plan.native_meta_dev,
        ws.rank,
        plan.valid_seq_len,
        WORLD=plan.world_size,
        H_LOC=plan.heads_per_rank,
        D=plan.head_dim,
        BLOCK_M=block_m,
        H_START=eff_h_start,
        H_COUNT=eff_h_count,
        num_warps=8,
    )


@dataclass
class _DelegCeScatterContext:
    """In-flight Mode-1 Copy-Engine DMA state overlapping Wave-0 scatter with Wave-1 FMHA."""

    slot: int
    peer_ptrs: torch.Tensor
    elem_offset: int
    out_w0: torch.Tensor
    ce_done_event: object | None
    fallback_sm: bool


def launch_ce_w0_scatter(
    out_w0: torch.Tensor,
    ws: _UlyssesP2PWorkspace,
    plan: H3FmhaDelegationPlan,
    shard_rows: tuple[int, ...],
) -> _DelegCeScatterContext:
    """Launch async Copy-Engine 2D DMA for Wave-0 heads ``[0..k_r-1]`` overlapped with Wave-1 FMHA.

    Claims the next double-buffered output slot on ``ws`` once per step so the returned
    context can be passed straight into ``h3_ulysses_p2p_out_deleg(..., ce_ctx=ctx)`` for
    Wave-1 SM scatter + single ``Barrier 2``. If ``libcudart`` is unavailable or a DMA call
    fails, marks ``fallback_sm=True`` so ``h3_ulysses_p2p_out_deleg`` scatters ``out_w0`` on
    SMs inside the same slot with zero barrier desynchronization.
    """
    from .dit_attn_ce_scatter import _CUDART, _get_ce_state, plan_peer_row_slices, ring_peer_order

    k_r = plan.local_ce_heads
    assert k_r > 0
    slot, peer_ptrs, elem_offset = ws.next_out_slot()
    out_w0_c = out_w0 if out_w0.is_contiguous() else out_w0.contiguous()

    if not _CUDART.available:
        return _DelegCeScatterContext(
            slot=slot,
            peer_ptrs=peer_ptrs,
            elem_offset=elem_offset,
            out_w0=out_w0_c,
            ce_done_event=None,
            fallback_sm=True,
        )

    plans = plan_peer_row_slices(shard_rows, plan.valid_seq_len, plan.valid_seq_len)
    dpitch = plan.num_heads * plan.head_dim * 2
    spitch = k_r * plan.head_dim * 2
    width = k_r * plan.head_dim * 2
    dst_head_byte_off = (ws.rank * plan.heads_per_rank) * plan.head_dim * 2
    out_slot_byte_off = 2 * ws.qkv_slot_bytes + slot * ws.out_slot_bytes
    src_base = out_w0_c.data_ptr()

    compute_stream = torch.cuda.current_stream(out_w0_c.device)
    ce_state = _get_ce_state(out_w0_c.device)
    ce_stream = ce_state.ce_stream
    ce_stream_ptr = int(ce_stream.cuda_stream)

    ce_state.first_ready_event.record(compute_stream)
    ce_stream.wait_event(ce_state.first_ready_event)
    # Keep out_w0_c storage alive until ce_stream finishes reading all 8 peer DMA slices.
    out_w0_c.record_stream(ce_stream)

    try:
        for peer in ring_peer_order(ws.rank, plan.world_size):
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
            if p_plan.pad_rows > 0:
                pad_ptr = peer_slot_base + p_plan.pad_dst_row * dpitch + dst_head_byte_off
                _CUDART.memset2d_async(
                    pad_ptr,
                    dpitch,
                    0,
                    width,
                    p_plan.pad_rows,
                    ce_stream_ptr,
                )
        ce_state.ce_done_event.record(ce_stream)
        return _DelegCeScatterContext(
            slot=slot,
            peer_ptrs=peer_ptrs,
            elem_offset=elem_offset,
            out_w0=out_w0_c,
            ce_done_event=ce_state.ce_done_event,
            fallback_sm=False,
        )
    except (RuntimeError, OSError, ctypes.ArgumentError) as exc:
        logger.warning(
            f"H3FmhaDelegCE cudaMemcpy2DAsync failed ({exc}); "
            f"draining prior CE copies before SM scatter for Wave-0 heads 0..{k_r - 1}."
        )
        try:
            ce_state.ce_done_event.record(ce_stream)
            compute_stream.wait_event(ce_state.ce_done_event)
        except (RuntimeError, OSError) as drain_exc:
            raise RuntimeError(
                f"H3FmhaDelegCE failed ({exc}) and could not drain ce_stream ({drain_exc}); "
                "failing coherently instead of publishing slot with outstanding peer writes."
            ) from drain_exc
        return _DelegCeScatterContext(
            slot=slot,
            peer_ptrs=peer_ptrs,
            elem_offset=elem_offset,
            out_w0=out_w0_c,
            ce_done_event=ce_state.ce_done_event,
            fallback_sm=True,
        )


def h3_ulysses_p2p_out_deleg(
    out_rag: torch.Tensor,
    ws: _UlyssesP2PWorkspace,
    plan: H3FmhaDelegationPlan,
    shard_rows: tuple[int, ...],
    local_rows: int,
    *,
    ce_ctx: _DelegCeScatterContext | None = None,
) -> torch.Tensor:
    """Direct symm_mem P2P output scatter for Wave-7 delegated FMHA (Mode 0 & Mode 1) + Barrier 2.

    Every ``(global_head, tok)`` in ``[0, 56) x [0, sum(shard_rows))`` is owned and written
    by strictly one rank (with trailing zero-fill for ``tok >= plan.valid_seq_len``):
    - Wave-0 heads ``[0, plan.local_ce_heads)``: already in flight via ``launch_ce_w0_scatter``
      on ``ce_stream`` (or SM fallback if ``ce_ctx.fallback_sm``).
    - Wave-1 native heads ``[plan.local_ce_heads, 7)``: SM100 CuTe-DSL SMEM-transpose 256-bit
      ``st.global.cs.v8.u32`` scatter (unmasked when ``plan.native_all_full``, masked on donor).
    - Helper delegated slices: lightweight peer-first Triton scatter.
    - ``compute_stream.wait_event(ce_done_event)`` before single ``Barrier 2``.
    """
    out_rag_2d = (
        out_rag.view(plan.local_total_q, plan.head_dim)
        if out_rag.is_contiguous()
        else out_rag.contiguous().view(plan.local_total_q, plan.head_dim)
    )
    s_padded = sum(shard_rows)
    n_elems = 1 * local_rows * plan.num_heads * plan.head_dim

    if ce_ctx is not None:
        slot, peer_ptrs, elem_offset = ce_ctx.slot, ce_ctx.peer_ptrs, ce_ctx.elem_offset
    else:
        slot, peer_ptrs, elem_offset = ws.next_out_slot()
    peer_rows_dev, peer_offsets_dev, cached_max = ws.get_peer_shard_meta(shard_rows)

    h_start = plan.local_ce_heads
    h_count = plan.heads_per_rank - h_start

    # 0. Collective-safe SM fallback for Wave-0 heads if cudaMemcpy2DAsync failed or is absent.
    if ce_ctx is not None and ce_ctx.fallback_sm and h_start > 0:
        _launch_out_scatter_kernel(
            ce_ctx.out_w0,
            ws,
            peer_ptrs,
            peer_rows_dev,
            peer_offsets_dev,
            False,  # heads_first=False (NHD [1, S_valid, k_r, D])
            cached_max,
            plan.world_size,
            h_start=0,
            heads_per_rank=plan.heads_per_rank,
        )

    # 1. Bulk scatter for the remaining Wave-1 native heads [h_start .. 7):
    #    - Non-donor ranks: unmasked SM100 CuTe-DSL SMEM-transpose kernel on zero-copy view!
    #    - Donor ranks: masked SM100 CuTe-DSL SMEM-transpose kernel (skips donated rows).
    if h_count > 0:
        if plan.native_all_full:
            native_q0 = int(getattr(plan, "local_w1_native_q_base_tok", 0))
            out_native = out_rag_2d[native_q0 : native_q0 + h_count * plan.valid_seq_len].view(
                1, h_count, plan.valid_seq_len, plan.head_dim
            )
            _launch_out_scatter_kernel(
                out_native,
                ws,
                peer_ptrs,
                peer_rows_dev,
                peer_offsets_dev,
                True,  # heads_first=True
                cached_max,
                plan.world_size,
                h_start=h_start,
                heads_per_rank=plan.heads_per_rank,
            )
        else:
            _launch_out_scatter_deleg_native(
                out_rag_2d,
                ws,
                peer_ptrs,
                peer_rows_dev,
                peer_offsets_dev,
                plan,
                cached_max,
                h_start=h_start,
                h_count=h_count,
            )

    # 2. Helper ranks append ~2-4 us coalesced scatter for their delegated output slice(s).
    if plan.num_deleg_out > 0 and plan.deleg_out_meta_dev is not None:
        block_m = 16
        tail_pad = max(0, s_padded - plan.valid_seq_len)
        max_ov_rows = min(cached_max, plan.deleg_out_max_rows + tail_pad)
        if max_ov_rows > 0:
            num_m_tiles = (max_ov_rows + block_m - 1) // block_m
            grid = (plan.world_size, plan.num_deleg_out, num_m_tiles)
            _ulysses_p2p_out_deleg_slices_kernel[grid](
                out_rag_2d,
                peer_ptrs,
                peer_rows_dev,
                peer_offsets_dev,
                plan.deleg_out_meta_dev,
                ws.rank,
                s_padded,
                WORLD=plan.world_size,
                H_FULL=plan.num_heads,
                D=plan.head_dim,
                BLOCK_M=block_m,
                num_warps=4,
            )

    # 3. Ensure all in-flight Copy-Engine DMAs complete BEFORE Barrier 2 signals peers!
    if ce_ctx is not None and ce_ctx.ce_done_event is not None:
        torch.cuda.current_stream(out_rag.device).wait_event(ce_ctx.ce_done_event)

    # 4. Single Barrier 2 on the exact same double-buffered channel as baseline!
    _hot_timing_out_pre_barrier(out_rag.device)
    ws.handle.barrier(channel=2 + slot, timeout_ms=_DEFAULT_TIMEOUT_MS)
    _hot_timing_out_post_barrier(out_rag.device)
    recv = ws.local_bf16[elem_offset : elem_offset + n_elems]
    return recv.view(1, local_rows, plan.num_heads, plan.head_dim)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_ulysses_p2p_out_u8",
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
    shard_rows_spec: str = "",
) -> torch.Tensor:
    """Direct symm_mem P2P scatter for Ulysses output A2A with inline trailing zero-padding."""
    if heads_first:
        batch, local_heads, s_in, dim = out.shape
    else:
        batch, s_in, local_heads, dim = out.shape
    full_heads = local_heads * world_size
    shard_rows = _parse_shard_rows_spec(shard_rows_spec, local_rows, world_size, group_name)
    max_peer_rows = max(shard_rows) if shard_rows else 0
    if batch == 0 or max_peer_rows == 0:
        return out.new_empty((batch, local_rows, full_heads, dim))

    # All ranks validate against max_peer_rows so P2P vs NCCL fallback is strictly collective.
    max_n_bytes = batch * max_peer_rows * full_heads * dim * 2
    n_elems = batch * local_rows * full_heads * dim
    ws = _get_workspace(group_name, out.device, req_out_bytes=max_n_bytes)
    if (
        ws is None
        or not _TRITON_AVAILABLE
        or ws.world_size != world_size
        or max_n_bytes > ws.out_slot_bytes
        or dim != 128
    ):
        return _fallback_out(out, group_name, heads_first, local_rows, world_size, shard_rows)

    slot, peer_ptrs, elem_offset = ws.next_out_slot()
    peer_rows_dev, peer_offsets_dev, cached_max = ws.get_peer_shard_meta(shard_rows)
    _launch_out_scatter_kernel(
        out,
        ws,
        peer_ptrs,
        peer_rows_dev,
        peer_offsets_dev,
        heads_first,
        cached_max,
        world_size,
    )
    _hot_timing_out_pre_barrier(out.device)
    ws.handle.barrier(channel=2 + slot, timeout_ms=_DEFAULT_TIMEOUT_MS)
    _hot_timing_out_post_barrier(out.device)
    recv = ws.local_bf16[elem_offset : elem_offset + n_elems]
    return recv.view(batch, local_rows, full_heads, dim)


@h3_ulysses_p2p_out.register_fake
def _(
    out: torch.Tensor,
    group_name: str,
    heads_first: bool,
    local_rows: int,
    world_size: int,
    shard_rows_spec: str = "",
) -> torch.Tensor:
    del group_name, shard_rows_spec
    if heads_first:
        batch, local_heads, _, dim = out.shape
    else:
        batch, _, local_heads, dim = out.shape
    return out.new_empty((batch, local_rows, local_heads * world_size, dim))

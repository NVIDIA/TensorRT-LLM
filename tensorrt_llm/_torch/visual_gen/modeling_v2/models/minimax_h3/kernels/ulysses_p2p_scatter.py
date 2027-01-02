# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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
zero-padding into each peer's contiguous [B, M, H, D] buffer, followed by one barrier.
"""

from __future__ import annotations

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
_DEFAULT_QKV_SLOT_BYTES = 256 * 1024 * 1024  # 256 MiB/slot (covers S <= 49,932 at H_loc=7, D=128)
_DEFAULT_OUT_SLOT_BYTES = 96 * 1024 * 1024  # 96 MiB/slot (covers S <= 56,168 at H=56, D=128)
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
_GROUPS: dict[str, dist.ProcessGroup] = {}
_WORKSPACES: dict[str, object] = {}
_OUT_CUTE_CACHE: dict[int, object] = {}
_ulysses_p2p_out_cute_failed = False


def ulysses_p2p_out_cute_available() -> bool:
    """Return True when the SM100+ CuTe-DSL 7 KB SMEM-transpose v8 P2P out-scatter can run."""
    return (
        not _ulysses_p2p_out_cute_failed
        and _CUTE_DSL_AVAILABLE
        and torch.cuda.is_available()
        and get_sm_version() >= 100
    )


def _align_up(n: int, align: int = _ALIGN_BYTES) -> int:
    return ((n + align - 1) // align) * align


def register_ulysses_group(group_name: str, group: dist.ProcessGroup) -> None:
    """Register a Ulysses ProcessGroup by name (pure host dict; MetaInitMode-safe)."""
    _GROUPS[group_name] = group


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
        _WORKSPACES.clear()
        _GROUPS.clear()
    else:
        _WORKSPACES.pop(group_name, None)
        _GROUPS.pop(group_name, None)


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

    def next_qkv_slot(self) -> tuple[int, torch.Tensor, int]:
        slot = self.qkv_slot
        self.qkv_slot = slot ^ 1
        return slot, self.qkv_peer_ptrs[slot], self._qkv_slot_elem_offsets[slot]

    def next_out_slot(self) -> tuple[int, torch.Tensor, int]:
        slot = self.out_slot
        self.out_slot = slot ^ 1
        return slot, self.out_peer_ptrs[slot], self._out_slot_elem_offsets[slot]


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
        qkv_req = _align_up(max(_DEFAULT_QKV_SLOT_BYTES, req_qkv_bytes))
        out_req = _align_up(max(_DEFAULT_OUT_SLOT_BYTES, req_out_bytes))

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
        total_bytes = 2 * qkv_slot_bytes + 2 * out_slot_bytes

        buf = None
        detail = ""
        try:
            if hasattr(symm_mem, "enable_symm_mem_for_group"):
                symm_mem.enable_symm_mem_for_group(group_name)
            buf = symm_mem.empty(total_bytes, dtype=torch.uint8, device=device)
        except Exception as exc:  # noqa: BLE001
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

        # Collective marker verification proving peer pointers land in exact peer memory.
        marker = (rank + 1) * 1_000_003
        detail = ""
        try:
            for p in range(world_size):
                peer_bufs[p][rank * _MARKER_BYTES : (rank + 1) * _MARKER_BYTES].view(
                    torch.int64
                ).fill_(marker)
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
            if seen != expected:
                detail = f"marker mismatch: seen {seen}, expected {expected}"
            buf[: world_size * _MARKER_BYTES].zero_()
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
            f"out_slot={out_slot_bytes // (1024 * 1024)}MiB x2, offset={base_offset}, "
            f"channels={pad_nbytes // (4 * world_size)})."
        )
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
        me_i64,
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
                dst_h_base = dst_qb_off + h_i64 * S_TOTAL * D + me_i64 * M * D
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
            dst_m_base = dst_qb_off + me_i64 * M * (H_LOC * D)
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

    @triton.jit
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
        me_i64 = zero64 + me_rank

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
                me_i64,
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
                me_i64,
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
                me_i64,
                qkv_i64,
                zero64,
                B,
                H_LOC=H_LOC,
                D=D,
                BLOCK_M=BLOCK_M,
                ITEMS=ITEMS,
                HEADS_FIRST=HEADS_FIRST,
            )

    @triton.jit
    def _ulysses_p2p_out_scatter_kernel(
        out_ptr,
        peer_ptrs_ptr,
        stride_ob,
        stride_oh,
        stride_os,
        me_rank,
        M,
        num_m_tiles,
        S_IN,
        WORLD: tl.constexpr,
        H_LOC: tl.constexpr,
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
        me_i64 = zero64 + me_rank

        dst_base = tl.load(peer_ptrs_ptr + swizzled_peer).to(tl.pointer_type(tl.bfloat16))

        offs_m = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)
        m_mask = offs_m < M
        offs_m_i64 = offs_m.to(tl.int64)
        tok_i64 = peer_i64 * M + offs_m_i64
        in_mask = m_mask & (tok_i64 < S_IN)

        H_FULL = WORLD * H_LOC
        out_b_off = b_i64 * stride_ob
        dst_bm_off = (b_i64 * M + offs_m_i64) * (H_FULL * D) + (me_i64 * H_LOC) * D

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


if _CUTE_DSL_AVAILABLE:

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
        """SM100 CuTe-DSL 7 KB SMEM-transpose 1,792 B-burst peer-first P2P out-scatter."""

        @cute.jit
        def __call__(
            self,
            mOut: cute.Tensor,
            mPeerPtrs: cute.Tensor,
            me_rank: Int32,
            local_rows: Int32,
            stream: cuda.CUstream,
        ):
            batch = mOut.shape[0]
            s_in = mOut.shape[2]
            stride_ob_bytes = Int64(mOut.stride[0]) * Int64(2)
            stride_oh_bytes = Int64(mOut.stride[1]) * Int64(2)
            stride_os_bytes = Int64(mOut.stride[2]) * Int64(2)
            num_m_tiles = (local_rows + _CUTE_OUT_BLOCK_M - 1) // _CUTE_OUT_BLOCK_M
            tiles_per_peer = batch * num_m_tiles
            self._ulysses_p2p_out_cute_pf_kernel(
                mOut,
                mPeerPtrs,
                stride_ob_bytes,
                stride_oh_bytes,
                stride_os_bytes,
                me_rank,
                local_rows,
                num_m_tiles,
                s_in,
            ).launch(
                grid=[_CUTE_OUT_WORLD, tiles_per_peer, 1],
                block=[_CUTE_OUT_THREADS, 1, 1],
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
                layout=cute.make_layout(_CUTE_OUT_SMEM_U32S),
                byte_alignment=128,
            )
            smem_base = s_buf.iterator.toint()
            out_base = mOut.iterator.toint()
            peer = (me_rank + 1 + peer_idx) % _CUTE_OUT_WORLD

            b = tile_bm // num_m_tiles
            m_tile = tile_bm - b * num_m_tiles
            m_start = m_tile * _CUTE_OUT_BLOCK_M
            tok_base = Int64(peer) * Int64(local_rows) + Int64(m_start)
            s_in_i64 = Int64(s_in)

            # Load phase: 7 warps = 7 heads (warp_id = h_in), 32 lanes = 4 rows x 8 v8 chunks.
            # Swizzle c16 = 2*c32 + (half ^ (c32 >> 2)) yields 0-way bank conflicts for both
            # 128-bit SMEM writes (Load -> SMEM) and 128-bit SMEM reads (SMEM -> v8 Store).
            r_in = lane_id // 8
            c32_in = lane_id - r_in * 8
            flip_in = c32_in // 4
            c16_in_lo = c32_in * 2 + flip_in
            c16_in_hi = c32_in * 2 + (1 - flip_in)
            smem_in_lo = (
                smem_base + r_in * _CUTE_OUT_ROW_HEADS_BYTES + warp_id * 256 + c16_in_lo * 16
            )
            smem_in_hi = (
                smem_base + r_in * _CUTE_OUT_ROW_HEADS_BYTES + warp_id * 256 + c16_in_hi * 16
            )
            src_tile_h_base = (
                out_base
                + Int64(b) * stride_ob_bytes
                + Int64(warp_id) * stride_oh_bytes
                + Int64(c32_in * 32)
            )

            # Store phase: 224 threads = 4 rows x 56 contiguous 32 B v8 bursts (1,792 B/row).
            r_out = tidx // 56
            col32 = tidx - r_out * 56
            h_out = col32 // 8
            c32_out = col32 - h_out * 8
            flip_out = c32_out // 4
            c16_out_lo = c32_out * 2 + flip_out
            c16_out_hi = c32_out * 2 + (1 - flip_out)
            smem_out_lo = (
                smem_base + r_out * _CUTE_OUT_ROW_HEADS_BYTES + h_out * 256 + c16_out_lo * 16
            )
            smem_out_hi = (
                smem_base + r_out * _CUTE_OUT_ROW_HEADS_BYTES + h_out * 256 + c16_out_hi * 16
            )
            dst_peer_base = Int64(mPeerPtrs[peer])
            dst_out = (
                dst_peer_base
                + (Int64(b) * Int64(local_rows) + Int64(m_start + r_out))
                * Int64(_CUTE_OUT_DST_ROW_BYTES)
                + Int64(me_rank) * Int64(_CUTE_OUT_ROW_HEADS_BYTES)
                + Int64(col32 * 32)
            )

            # CTA-uniform interior fast path (>99.96% of CTAs) vs bounds-checked zero-pad boundary.
            if (
                m_start + _CUTE_OUT_BLOCK_M <= local_rows
                and tok_base + Int64(_CUTE_OUT_BLOCK_M) <= s_in_i64
            ):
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

    def _get_compiled_out_cute(device: torch.device):
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        fn = _OUT_CUTE_CACHE.get(dev_idx)
        if fn is None:
            with torch.cuda.device(device):
                op = _UlyssesP2POutCute()
                b_sym = cute.sym_int()
                s_sym = cute.sym_int()
                sb_sym = cute.sym_int(divisibility=16)
                sh_sym = cute.sym_int(divisibility=16)
                ss_sym = cute.sym_int(divisibility=16)
                m_out_f = make_fake_tensor(
                    cutlass.BFloat16,
                    (b_sym, _CUTE_OUT_H_LOC, s_sym, _CUTE_OUT_HEAD_DIM),
                    stride=(sb_sym, sh_sym, ss_sym, 1),
                    assumed_align=32,
                )
                peer_ptrs_f = make_fake_compact_tensor(
                    Int64, (_CUTE_OUT_WORLD,), stride_order=(0,), assumed_align=16
                )
                stream = make_fake_stream(use_tvm_ffi_env_stream=True)
                fn = cute.compile(
                    op,
                    m_out_f,
                    peer_ptrs_f,
                    Int32(0),
                    Int32(0),
                    stream,
                    options="--enable-tvm-ffi",
                )
                _OUT_CUTE_CACHE[dev_idx] = fn
                logger.info(
                    f"H3UlyssesP2POutCute[dev={dev_idx}]: compiled SM100 7 KB SMEM-transpose "
                    f"(block_m={_CUTE_OUT_BLOCK_M}, v8, cs, peer-first)."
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
) -> torch.Tensor:
    group = _GROUPS[group_name]

    def _exchange(x: torch.Tensor) -> torch.Tensor:
        out = _exchange_shards_nccl(x, group, scatter_dim=2, gather_dim=1)
        return out.transpose(1, 2) if heads_first else out

    return torch.stack((_exchange(q), _exchange(k), _exchange(v)), dim=0)


def _fallback_out(
    out: torch.Tensor,
    group_name: str,
    heads_first: bool,
    local_rows: int,
    world_size: int,
) -> torch.Tensor:
    group = _GROUPS[group_name]
    seq = local_rows * world_size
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
    return _exchange_shards_nccl(out, group, scatter_dim=1, gather_dim=2)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_ulysses_p2p_qkv",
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
) -> torch.Tensor:
    """Direct symm_mem P2P scatter for Ulysses QKV A2A (torch.compile-safe, zero graph breaks)."""
    batch, local_rows, heads, dim = q.shape
    local_heads = heads // world_size
    seq = local_rows * world_size
    if batch == 0 or local_rows == 0:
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
        return _fallback_qkv(q, k, v, group_name, heads_first)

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
        WORLD=world_size,
        H_LOC=local_heads,
        D=dim,
        BLOCK_M=block_m,
        ITEMS=items,
        HEADS_FIRST=heads_first,
        num_warps=8,
    )
    ws.handle.barrier(channel=slot, timeout_ms=_DEFAULT_TIMEOUT_MS)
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
) -> torch.Tensor:
    batch, local_rows, heads, dim = q.shape
    local_heads = heads // world_size
    seq = local_rows * world_size
    if heads_first:
        return q.new_empty((3, batch, local_heads, seq, dim))
    return q.new_empty((3, batch, seq, local_heads, dim))


def _launch_out_scatter_kernel(
    out: torch.Tensor,
    ws: _UlyssesP2PWorkspace,
    peer_ptrs: torch.Tensor,
    heads_first: bool,
    local_rows: int,
    world_size: int,
) -> None:
    """Dispatch SM100 CuTe-DSL ``cute_pf_m4_v8_cs`` or peer-first Triton fallback."""
    global _ulysses_p2p_out_cute_failed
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

    if (
        not _ulysses_p2p_out_cute_failed
        and _CUTE_DSL_AVAILABLE
        and world_size == _CUTE_OUT_WORLD
        and local_heads == _CUTE_OUT_H_LOC
        and dim == _CUTE_OUT_HEAD_DIM
        and s_in > 0
        and out_bhsd.is_cuda
        and out_bhsd.dtype == torch.bfloat16
        and out_bhsd.stride(3) == 1
        and (out_bhsd.stride(0) % 16 == 0)
        and (out_bhsd.stride(1) % 16 == 0)
        and (out_bhsd.stride(2) % 16 == 0)
        and (out_bhsd.data_ptr() % 32 == 0)
        and torch.cuda.get_device_capability(out_bhsd.device)[0] >= 10
    ):
        try:
            fn = _get_compiled_out_cute(out_bhsd.device)
            with torch.cuda.device(out_bhsd.device):
                fn(out_bhsd, peer_ptrs, int(ws.rank), int(local_rows))
            return
        except Exception as exc:  # noqa: BLE001
            _ulysses_p2p_out_cute_failed = True
            logger.warning(f"H3UlyssesP2POutCute failed; falling back to Triton peer-first: {exc}")

    block_m = 16
    num_m_tiles = (local_rows + block_m - 1) // block_m
    grid = (world_size, batch * num_m_tiles)
    _ulysses_p2p_out_scatter_kernel[grid](
        out,
        peer_ptrs,
        stride_ob,
        stride_oh,
        stride_os,
        ws.rank,
        local_rows,
        num_m_tiles,
        s_in,
        WORLD=world_size,
        H_LOC=local_heads,
        D=dim,
        BLOCK_M=block_m,
        num_warps=8,
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_ulysses_p2p_out",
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
) -> torch.Tensor:
    """Direct symm_mem P2P scatter for Ulysses output A2A with inline trailing zero-padding."""
    if heads_first:
        batch, local_heads, s_in, dim = out.shape
    else:
        batch, s_in, local_heads, dim = out.shape
    full_heads = local_heads * world_size
    if batch == 0 or local_rows == 0:
        return out.new_empty((batch, local_rows, full_heads, dim))

    n_elems = batch * local_rows * full_heads * dim
    n_bytes = n_elems * 2
    ws = _get_workspace(group_name, out.device, req_out_bytes=n_bytes)
    if (
        ws is None
        or not _TRITON_AVAILABLE
        or ws.world_size != world_size
        or n_bytes > ws.out_slot_bytes
        or dim != 128
    ):
        return _fallback_out(out, group_name, heads_first, local_rows, world_size)

    slot, peer_ptrs, elem_offset = ws.next_out_slot()
    _launch_out_scatter_kernel(out, ws, peer_ptrs, heads_first, local_rows, world_size)
    ws.handle.barrier(channel=2 + slot, timeout_ms=_DEFAULT_TIMEOUT_MS)
    recv = ws.local_bf16[elem_offset : elem_offset + n_elems]
    return recv.view(batch, local_rows, full_heads, dim)


@h3_ulysses_p2p_out.register_fake
def _(
    out: torch.Tensor,
    group_name: str,
    heads_first: bool,
    local_rows: int,
    world_size: int,
) -> torch.Tensor:
    if heads_first:
        batch, local_heads, _, dim = out.shape
    else:
        batch, _, local_heads, dim = out.shape
    return out.new_empty((batch, local_rows, local_heads * world_size, dim))

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._utils import mpi_disabled

from ..kernels.ulysses_p2p_out_overlap import (
    OVERLAP_HEAD_DIM,
    OVERLAP_MIN_LOCAL_ROWS,
    OVERLAP_WORLD_SIZE,
    resolve_out_overlap_config,
    resolve_out_overlap_tail_config,
)
from ..kernels.ulysses_p2p_out_overlap import (
    h3_ulysses_fmha_p2p_out_overlap as _ulysses_fmha_p2p_out_overlap_kernel,
)
from ..kernels.ulysses_p2p_out_overlap import (
    h3_ulysses_fmha_p2p_out_overlap_frac_slot as _ulysses_fmha_p2p_out_overlap_frac_slot_kernel,
)
from ..kernels.ulysses_p2p_out_overlap import (
    h3_ulysses_fmha_p2p_out_overlap_slot as _ulysses_fmha_p2p_out_overlap_slot_kernel,
)
from ..kernels.ulysses_p2p_out_overlap import (
    h3_ulysses_p2p_out_overlap_begin as _ulysses_p2p_out_overlap_begin_kernel,
)
from ..kernels.ulysses_p2p_out_overlap import (
    h3_ulysses_p2p_out_overlap_finish as _ulysses_p2p_out_overlap_finish_kernel,
)
from ..kernels.ulysses_p2p_scatter import (
    ULYSSES_P2P_HEAD_DIM,
    cleanup_ulysses_workspaces,
    clear_runtime_token_shard,
    clear_runtime_valid_seq_len,
    get_runtime_valid_seq_len,
    register_ulysses_group,
    set_runtime_token_shard,
    set_runtime_valid_seq_len,
    unpack_split_qkv,
)
from ..kernels.ulysses_p2p_scatter import h3_ulysses_p2p_out as _ulysses_p2p_out_kernel
from ..kernels.ulysses_p2p_scatter import h3_ulysses_p2p_qkv as _ulysses_p2p_qkv_kernel
from ..kernels.ulysses_p2p_scatter import h3_ulysses_p2p_qkv_split as _ulysses_p2p_qkv_split_kernel


@dataclass(frozen=True)
class H3UlyssesTokenShard:
    """Immutable per-rank uneven Ulysses token-shard descriptor (torch.compile-safe)."""

    group_name: str
    rank: int
    world_size: int
    s_total: int
    local_rows: int
    row_offset: int
    max_rows: int
    rank_rows: tuple[int, ...]
    rank_offsets: tuple[int, ...]
    rank_offsets_dev: torch.Tensor
    is_uneven: bool


_ACTIVE_TOKEN_SHARDS: dict[str, H3UlyssesTokenShard] = {}
_TOKEN_SHARD_CACHE: dict[tuple[str, int, int, int, tuple[int, ...]], H3UlyssesTokenShard] = {}
_INELIGIBLE_TOKEN_BALANCE_GROUPS: dict[str, str] = {}


def set_active_ulysses_token_shard(
    group_name: str,
    *,
    rank: int,
    world_size: int,
    rank_rows: tuple[int, ...] | list[int],
    device: torch.device,
) -> H3UlyssesTokenShard:
    """Install a cached uneven token-shard spec for ``group_name`` outside compiled graphs."""
    rows_tuple = tuple(int(r) for r in rank_rows)
    if len(rows_tuple) != world_size or not (0 <= rank < world_size):
        raise ValueError(
            f"Invalid uneven shard spec: rank={rank}, world_size={world_size}, rows={rows_tuple}."
        )
    if any(r <= 0 for r in rows_tuple):
        raise ValueError(f"All rank row counts must be positive, got {rows_tuple}.")

    dev_idx = device.index if device.index is not None else -1
    cache_key = (group_name, dev_idx, int(rank), int(world_size), rows_tuple)
    spec = _TOKEN_SHARD_CACHE.get(cache_key)
    if spec is None:
        offs: list[int] = [0]
        acc = 0
        for r in rows_tuple:
            acc += r
            offs.append(acc)
        offs_tuple = tuple(offs)
        offs_dev = torch.tensor(offs_tuple, dtype=torch.int32, device=device).contiguous()
        spec = H3UlyssesTokenShard(
            group_name=group_name,
            rank=int(rank),
            world_size=int(world_size),
            s_total=acc,
            local_rows=rows_tuple[rank],
            row_offset=offs_tuple[rank],
            max_rows=max(rows_tuple),
            rank_rows=rows_tuple,
            rank_offsets=offs_tuple,
            rank_offsets_dev=offs_dev,
            is_uneven=any(r != rows_tuple[0] for r in rows_tuple),
        )
        _TOKEN_SHARD_CACHE[cache_key] = spec
    _ACTIVE_TOKEN_SHARDS[group_name] = spec
    set_runtime_token_shard(group_name, spec)
    return spec


def restore_active_ulysses_token_shard(spec: H3UlyssesTokenShard) -> None:
    """Re-install an already-cached ``H3UlyssesTokenShard`` as active for its group."""
    _ACTIVE_TOKEN_SHARDS[spec.group_name] = spec
    set_runtime_token_shard(spec.group_name, spec)


def clear_active_ulysses_token_shard(group_name: str | None = None) -> None:
    """Clear active uneven token-shard state (all groups when ``group_name`` is None)."""
    if group_name is None:
        _ACTIVE_TOKEN_SHARDS.clear()
    else:
        _ACTIVE_TOKEN_SHARDS.pop(group_name, None)
    clear_runtime_token_shard(group_name)
    clear_runtime_valid_seq_len(group_name)


def set_active_ulysses_valid_seq_len(group_name: str | None, valid_seq_len: int | None) -> None:
    """Record request-active valid_seq_len outside compiled graphs (-1 = unpadded/full)."""
    set_runtime_valid_seq_len(group_name, valid_seq_len)


def clear_active_ulysses_valid_seq_len(group_name: str | None = None) -> None:
    """Clear request-active valid_seq_len (all groups when ``group_name`` is None)."""
    clear_runtime_valid_seq_len(group_name)


def get_active_ulysses_valid_seq_len(group_name: str | None) -> int:
    """Return active valid_seq_len (>= 0) or -1 if unpadded/unset."""
    return get_runtime_valid_seq_len(group_name)


def get_active_ulysses_token_shard(
    group_name: str | None,
    *,
    local_rows: int,
    batch: int,
    world_size: int,
) -> Optional[H3UlyssesTokenShard]:
    """Return the active uneven shard spec when it matches ``(group, batch=1, local_rows, ws)``."""
    if not group_name or batch != 1 or world_size <= 1:
        return None
    spec = _ACTIVE_TOKEN_SHARDS.get(group_name)
    if (
        spec is None
        or not spec.is_uneven
        or spec.world_size != world_size
        or spec.local_rows != local_rows
    ):
        return None
    return spec


def mark_ulysses_group_token_balance_ineligible(group_name: str | None, reason: str = "") -> None:
    """Opt a Ulysses group out of uneven token sharding (e.g., async Ulysses or fused-QKV inner)."""
    if group_name:
        _INELIGIBLE_TOKEN_BALANCE_GROUPS[group_name] = reason or "ineligible"


def is_ulysses_group_token_balance_eligible(group_name: str | None) -> bool:
    """Return False if any attention module registered on ``group_name`` opted out."""
    if not group_name:
        return False
    return group_name not in _INELIGIBLE_TOKEN_BALANCE_GROUPS


def register_ulysses_p2p_group(group_name: str, group: dist.ProcessGroup) -> None:
    """Register a Ulysses ProcessGroup for symmetric-memory P2P scatter."""
    register_ulysses_group(group_name, group)


def cleanup_ulysses_p2p_workspaces(group_name: str | None = None) -> None:
    """Release cached symmetric-memory P2P workspaces (all groups when ``group_name`` is None)."""
    cleanup_ulysses_workspaces(group_name)
    clear_active_ulysses_token_shard(group_name)
    if group_name is None:
        _TOKEN_SHARD_CACHE.clear()
    else:
        for key in [k for k in _TOKEN_SHARD_CACHE if k[0] == group_name]:
            _TOKEN_SHARD_CACHE.pop(key, None)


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


def exchange_uneven_qkv_nccl(
    x: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    rank_rows: tuple[int, ...],
    heads_first: bool,
) -> torch.Tensor:
    """Uneven-sequence NCCL fallback for Q/K/V head-to-sequence exchange."""
    if not mpi_disabled():
        raise NotImplementedError("H3 Ulysses all-to-all requires torch distributed mode.")
    size = dist.get_world_size(group)
    if size == 1:
        return x.transpose(1, 2) if heads_first else x
    batch, _, heads, dim = x.shape
    local_heads = heads // size
    send_list = [
        x[:, :, p * local_heads : (p + 1) * local_heads, :].contiguous() for p in range(size)
    ]
    recv_list = [x.new_empty((batch, int(rank_rows[p]), local_heads, dim)) for p in range(size)]
    dist.all_to_all(recv_list, send_list, group=group)
    out = torch.cat(recv_list, dim=1)
    return out.transpose(1, 2).contiguous() if heads_first else out.contiguous()


def exchange_uneven_out_nccl(
    out: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    rank_offsets: tuple[int, ...],
    local_rows: int,
    heads_first: bool,
    head_offset: int = -1,
    full_heads: int = 0,
) -> torch.Tensor:
    """Uneven-sequence / uneven-head NCCL fallback for attention output exchange."""
    if not mpi_disabled():
        raise NotImplementedError("H3 Ulysses all-to-all requires torch distributed mode.")
    size = dist.get_world_size(group)
    seq = rank_offsets[-1]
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
    if size == 1:
        return out
    eff_full_heads = full_heads if full_heads > 0 else local_heads * size
    uneven_heads = eff_full_heads != local_heads * size or head_offset >= 0
    if uneven_heads:
        rank = dist.get_rank(group)
        my_off = head_offset if head_offset >= 0 else rank * local_heads
        peer_meta: list[tuple[int, int]] = [(0, 0)] * size
        dist.all_gather_object(peer_meta, (int(local_heads), int(my_off)), group=group)
        head_counts = [c for c, _ in peer_meta]
        order = sorted(range(size), key=lambda p: peer_meta[p][1])
    else:
        head_counts = [int(local_heads)] * size
        order = list(range(size))
    send_list = [
        out[:, rank_offsets[p] : rank_offsets[p + 1], :, :].contiguous() for p in range(size)
    ]
    recv_list = [out.new_empty((batch, local_rows, head_counts[p], dim)) for p in range(size)]
    dist.all_to_all(recv_list, send_list, group=group)
    return torch.cat([recv_list[p] for p in order], dim=2).contiguous()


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
    """Convert [rank, batch, rows, heads, dim] receives to NHD or HND.

    Q/K/V share rank count, batch and head dimension. Set `aligned_receives`
    when the allocator guarantees 16-byte-aligned Q/K/V starting addresses.
    """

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


class H3UlyssesP2PQkv(OpWrapper):
    """Symmetric-memory P2P scatter for Ulysses QKV head-to-sequence exchange.

    Replaces QKV packing, NCCL all-to-all, and post-unscatter with a single
    coalesced Triton peer-scatter and device barrier. Falls back inside the
    custom op to NCCL all-to-all if symmetric memory is unavailable.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            why="Ulysses-8 BF16 QKV P2P scatter into HND layout",
            spec=dict(heads=56, dim=ULYSSES_P2P_HEAD_DIM, world_size=8, heads_first=True),
        ),
        Cell(
            why="Ulysses-8 BF16 QKV P2P scatter into NHD layout",
            spec=dict(heads=56, dim=ULYSSES_P2P_HEAD_DIM, world_size=8, heads_first=False),
        ),
    )

    def can_use(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        group_name: str | None,
        world_size: int,
    ) -> bool:
        """Check dynamic preconditions for direct P2P QKV scatter."""
        if (
            world_size <= 1
            or not group_name
            or not q.is_cuda
            or k.device != q.device
            or v.device != q.device
            or q.dtype != torch.bfloat16
            or k.dtype != torch.bfloat16
            or v.dtype != torch.bfloat16
            or q.ndim != 4
            or q.shape != k.shape
            or q.shape != v.shape
            or q.shape[2] % world_size != 0
            or q.shape[3] != ULYSSES_P2P_HEAD_DIM
        ):
            return False
        if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
            return False
        return True

    def __call__(
        self,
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
        return _ulysses_p2p_qkv_kernel(
            q,
            k,
            v,
            group_name,
            heads_first,
            world_size,
            local_heads,
            o1,
            o2,
            o3,
            s_total,
            row_offset,
        )

    def forward_split(
        self,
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Scatter into two contiguous NHD QKV chunks ``(qkv0, qkv1)`` for overlapped FMHA+P2P."""
        batch, local_rows, heads, dim = q.shape
        packed = _ulysses_p2p_qkv_split_kernel(
            q,
            k,
            v,
            group_name,
            world_size,
            tail_heads,
            local_heads,
            o1,
            o2,
            o3,
            s_total,
            row_offset,
        )
        eff_local_heads = local_heads if local_heads > 0 else heads // world_size
        eff_s_total = s_total if s_total > 0 else local_rows * world_size
        return unpack_split_qkv(
            packed,
            batch,
            eff_s_total,
            eff_local_heads - tail_heads,
            eff_local_heads,
            dim,
        )

    def reference(
        self,
        per_rank_qkv: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        rank: int,
        heads_first: bool,
    ) -> torch.Tensor:
        """Collective reference: gather ``rank``'s heads across all ranks and stack ``[Q, K, V]``."""
        world_size = len(per_rank_qkv)

        def gather(index: int) -> torch.Tensor:
            shards = [qkv[index].chunk(world_size, dim=2)[rank] for qkv in per_rank_qkv]
            out = torch.cat(shards, dim=1)
            return out.transpose(1, 2).contiguous() if heads_first else out.contiguous()

        return torch.stack((gather(0), gather(1), gather(2)), dim=0)

    def is_valid(
        self,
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
    ) -> None:
        assert world_size >= 2 and isinstance(group_name, str) and bool(group_name)
        assert isinstance(heads_first, bool)
        assert q.is_cuda and q.device == k.device == v.device
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16
        assert q.ndim == 4 and q.shape == k.shape == v.shape
        assert q.shape[2] % world_size == 0 and q.shape[3] == ULYSSES_P2P_HEAD_DIM
        if local_heads > 0 or o1 > 0 or o2 > 0 or o3 > 0:
            assert world_size == 4 and 0 < o1 < o2 < o3 < q.shape[2]
            assert local_heads in (o1, o2 - o1, o3 - o2, q.shape[2] - o3)
        eff_seq = s_total if s_total > 0 else q.shape[1] * world_size
        if row_offset >= 0:
            assert row_offset + q.shape[1] <= eff_seq


class H3UlyssesP2POut(OpWrapper):
    """Symmetric-memory P2P scatter for Ulysses attention output exchange.

    Reads directly from maskless (possibly trailing-unpadded) SDPA output and
    scatters each rank's head shard with inline trailing zero-padding into
    every peer's contiguous ``[B, local_rows, full_heads, D]`` receive buffer.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            why="Ulysses-8 BF16 output P2P scatter with inline trailing zero-pad (HND)",
            spec=dict(
                local_heads=7,
                dim=ULYSSES_P2P_HEAD_DIM,
                world_size=8,
                heads_first=True,
                trimmed=True,
            ),
        ),
        Cell(
            why="Ulysses-8 BF16 output P2P scatter (NHD)",
            spec=dict(
                local_heads=7,
                dim=ULYSSES_P2P_HEAD_DIM,
                world_size=8,
                heads_first=False,
                trimmed=False,
            ),
        ),
    )

    def can_use(
        self,
        out: torch.Tensor,
        *,
        group_name: str | None,
        world_size: int,
    ) -> bool:
        """Check dynamic preconditions for direct P2P attention output scatter."""
        if (
            world_size <= 1
            or not group_name
            or not out.is_cuda
            or out.dtype != torch.bfloat16
            or out.ndim != 4
            or out.shape[3] != ULYSSES_P2P_HEAD_DIM
        ):
            return False
        if torch.is_grad_enabled() and out.requires_grad:
            return False
        return True

    def __call__(
        self,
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
        return _ulysses_p2p_out_kernel(
            out,
            group_name,
            heads_first,
            local_rows,
            world_size,
            head_offset,
            full_heads,
            rank_offsets,
            max_rows,
        )

    def reference(
        self,
        per_rank_out: list[torch.Tensor],
        rank: int,
        heads_first: bool,
        local_rows: int,
        rank_offsets: Optional[tuple[int, ...] | list[int]] = None,
    ) -> torch.Tensor:
        """Collective reference: trailing-pad each rank's output, slice ``rank``'s rows, concat heads."""
        world_size = len(per_rank_out)
        if rank_offsets is None:
            seq = local_rows * world_size
            row_start = rank * local_rows
            row_end = row_start + local_rows
        else:
            seq = int(rank_offsets[-1])
            row_start = int(rank_offsets[rank])
            row_end = int(rank_offsets[rank + 1])
        shards = []
        for out in per_rank_out:
            if heads_first:
                s_in = out.shape[2]
                if s_in < seq:
                    out = F.pad(out, (0, 0, 0, seq - s_in))
                out = out.transpose(1, 2)
            else:
                s_in = out.shape[1]
                if s_in < seq:
                    out = F.pad(out, (0, 0, 0, 0, 0, seq - s_in))
            shards.append(out[:, row_start:row_end, :, :])
        return torch.cat(shards, dim=2).contiguous()

    def is_valid(
        self,
        out: torch.Tensor,
        group_name: str,
        heads_first: bool,
        local_rows: int,
        world_size: int,
        head_offset: int = -1,
        full_heads: int = 0,
        rank_offsets: Optional[torch.Tensor] = None,
        max_rows: int = 0,
    ) -> None:
        assert world_size >= 2 and local_rows >= 0
        assert isinstance(group_name, str) and bool(group_name)
        assert isinstance(heads_first, bool)
        assert out.is_cuda and out.dtype == torch.bfloat16 and out.ndim == 4
        assert out.shape[3] == ULYSSES_P2P_HEAD_DIM
        local_heads = out.shape[1] if heads_first else out.shape[2]
        eff_full_heads = full_heads if full_heads > 0 else local_heads * world_size
        if head_offset >= 0:
            assert head_offset + local_heads <= eff_full_heads
        s_in = out.shape[2] if heads_first else out.shape[1]
        if rank_offsets is None:
            assert s_in <= local_rows * world_size
        else:
            assert rank_offsets.ndim == 1 and rank_offsets.numel() == world_size + 1
            assert max_rows >= 0
            assert s_in <= int(rank_offsets[-1].item())


class H3UlyssesP2POutOverlap(OpWrapper):
    """2-chunk head-group FMHA + overlapped Copy-Engine DMA / SM100 PersistentV8 P2P out-scatter.

    Jointly supports asymmetric tail splits (``12+2``, ``13+1``, ``11+3``, ``10+4``, ``7+7``),
    heterogeneous Ulysses-4 per-layer head partitions (``head_offset``, ``full_heads``), and
    uneven per-rank sequence shards (``rank_offsets``, ``max_rows``, ``r0..r4``).
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            why="Ulysses-4 BF16 12+2 CE4 DMA + PersistentV8 tail overlap (NHD, trimmed)",
            spec=dict(
                world_size=OVERLAP_WORLD_SIZE,
                local_heads=14,
                tail_heads=2,
                dim=OVERLAP_HEAD_DIM,
                mode="ce4_tailv8",
            ),
        ),
        Cell(
            why="Ulysses-4 BF16 13+1 CE4 DMA + PersistentV8 tail overlap (NHD, trimmed)",
            spec=dict(
                world_size=OVERLAP_WORLD_SIZE,
                local_heads=14,
                tail_heads=1,
                dim=OVERLAP_HEAD_DIM,
                mode="ce4_tailv8",
            ),
        ),
        Cell(
            why="Ulysses-4 BF16 7+7 symmetric CE4 DMA overlap (NHD, trimmed)",
            spec=dict(
                world_size=OVERLAP_WORLD_SIZE,
                local_heads=14,
                tail_heads=7,
                dim=OVERLAP_HEAD_DIM,
                mode="ce4",
            ),
        ),
    )

    def resolve_config(
        self,
        *,
        world_size: int,
        local_heads: int,
        heads_first: bool,
        min_peer_heads: int | None = None,
    ) -> tuple[bool, int, str]:
        return resolve_out_overlap_config(
            world_size=world_size,
            local_heads=local_heads,
            heads_first=heads_first,
            min_peer_heads=min_peer_heads,
        )

    def resolve_tail_config(
        self,
        *,
        world_size: int,
        min_peer_heads: int,
        heads_first: bool,
    ) -> tuple[bool, int, str]:
        return resolve_out_overlap_tail_config(
            world_size=world_size,
            min_peer_heads=min_peer_heads,
            heads_first=heads_first,
        )

    def can_use(
        self,
        qkv0: torch.Tensor,
        qkv1: torch.Tensor,
        *,
        group_name: str | None,
        world_size: int,
        local_rows: int,
        min_rank_rows: int = 0,
    ) -> bool:
        eff_min_rows = min_rank_rows if min_rank_rows > 0 else local_rows
        if (
            world_size != OVERLAP_WORLD_SIZE
            or not group_name
            or eff_min_rows < OVERLAP_MIN_LOCAL_ROWS
            or not qkv0.is_cuda
            or not qkv1.is_cuda
            or qkv0.device != qkv1.device
            or qkv0.dtype != torch.bfloat16
            or qkv1.dtype != torch.bfloat16
            or qkv0.ndim != 5
            or qkv1.ndim != 5
            or qkv0.shape[:3] != qkv1.shape[:3]
            or qkv0.shape[0] != 3
            or qkv0.shape[4] != OVERLAP_HEAD_DIM
            or qkv1.shape[4] != OVERLAP_HEAD_DIM
            or qkv0.shape[3] <= 0
            or qkv1.shape[3] <= 0
        ):
            return False
        if torch.is_grad_enabled() and (qkv0.requires_grad or qkv1.requires_grad):
            return False
        return True

    def __call__(
        self,
        qkv0: torch.Tensor,
        qkv1: torch.Tensor,
        group_name: str,
        local_rows: int,
        world_size: int,
        valid_seq_len: int,
        scale: float,
        mode: str,
        head_offset: int = -1,
        full_heads: int = 0,
        rank_offsets: Optional[torch.Tensor] = None,
        max_rows: int = 0,
        r0: int = 0,
        r1: int = 0,
        r2: int = 0,
        r3: int = 0,
        r4: int = 0,
    ) -> torch.Tensor:
        return _ulysses_fmha_p2p_out_overlap_kernel(
            qkv0,
            qkv1,
            group_name,
            local_rows,
            world_size,
            valid_seq_len,
            scale,
            mode,
            head_offset,
            full_heads,
            rank_offsets,
            max_rows,
            r0,
            r1,
            r2,
            r3,
            r4,
        )

    def forward_fmha_cute(
        self,
        qkv0: torch.Tensor,
        qkv1: torch.Tensor,
        group_name: str,
        local_rows: int,
        world_size: int,
        valid_seq_len: int,
        scale: float,
        mode: str,
        head_offset: int = -1,
        full_heads: int = 0,
        rank_offsets: Optional[torch.Tensor] = None,
        max_rows: int = 0,
        r0: int = 0,
        r1: int = 0,
        r2: int = 0,
        r3: int = 0,
        r4: int = 0,
    ) -> torch.Tensor:
        return _ulysses_fmha_p2p_out_overlap_kernel(
            qkv0,
            qkv1,
            group_name,
            local_rows,
            world_size,
            valid_seq_len,
            scale,
            mode,
            head_offset,
            full_heads,
            rank_offsets,
            max_rows,
            r0,
            r1,
            r2,
            r3,
            r4,
        )

    def forward_fmha_cute_from_slot(
        self,
        qkv_token: torch.Tensor,
        hidden_states: torch.Tensor,
        group_name: str,
        world_size: int,
        scale: float,
        mode: str,
        head_offset: int = -1,
        full_heads: int = 0,
        valid_seq_len: int = -1,
        layer_idx: int = -1,
    ) -> torch.Tensor:
        return _ulysses_fmha_p2p_out_overlap_slot_kernel(
            qkv_token,
            hidden_states,
            group_name,
            world_size,
            scale,
            mode,
            head_offset,
            full_heads,
            valid_seq_len,
            layer_idx,
        )

    def forward_fmha_cute_frac_from_slot(
        self,
        qkv_token: torch.Tensor,
        hidden_states: torch.Tensor,
        group_name: str,
        world_size: int,
        scale: float,
        layer_idx: int = -1,
        full_heads: int = 0,
        valid_seq_len: int = -1,
    ) -> torch.Tensor:
        return _ulysses_fmha_p2p_out_overlap_frac_slot_kernel(
            qkv_token,
            hidden_states,
            group_name,
            world_size,
            scale,
            layer_idx,
            full_heads,
            valid_seq_len,
        )

    def begin_scatter(
        self,
        out0: torch.Tensor,
        group_name: str,
        local_rows: int,
        world_size: int,
        h_full: int,
        dst_head_offset: int,
        rank_offsets: Optional[torch.Tensor] = None,
        max_rows: int = 0,
        r0: int = 0,
        r1: int = 0,
        r2: int = 0,
        r3: int = 0,
        r4: int = 0,
    ) -> torch.Tensor:
        return _ulysses_p2p_out_overlap_begin_kernel(
            out0,
            group_name,
            local_rows,
            world_size,
            h_full,
            dst_head_offset,
            rank_offsets,
            max_rows,
            r0,
            r1,
            r2,
            r3,
            r4,
        )

    def finish_scatter(
        self,
        out1: torch.Tensor,
        token: torch.Tensor,
        group_name: str,
        local_rows: int,
        world_size: int,
        h_full: int,
        chunk1_rel_offset: int,
        mode: str,
    ) -> torch.Tensor:
        return _ulysses_p2p_out_overlap_finish_kernel(
            out1,
            token,
            group_name,
            local_rows,
            world_size,
            h_full,
            chunk1_rel_offset,
            mode,
        )

    def reference(
        self,
        per_rank_qkv_chunks: list[tuple[torch.Tensor, torch.Tensor]],
        rank: int,
        local_rows: int,
        valid_seq_len: int,
        scale: float,
        rank_offsets: Optional[tuple[int, ...] | list[int]] = None,
    ) -> torch.Tensor:
        """Collective SDPA + output A2A reference for 2-chunk split QKV inputs."""
        world_size = len(per_rank_qkv_chunks)
        if rank_offsets is None:
            seq = local_rows * world_size
            row_start = rank * local_rows
            row_end = row_start + local_rows
        else:
            seq = int(rank_offsets[-1])
            row_start = int(rank_offsets[rank])
            row_end = int(rank_offsets[rank + 1])
        shards = []
        for qkv0, qkv1 in per_rank_qkv_chunks:
            qkv = torch.cat((qkv0, qkv1), dim=3)
            s_run = qkv.shape[2] if valid_seq_len < 0 else min(valid_seq_len, qkv.shape[2])
            q = qkv[0, :, :s_run].transpose(1, 2)
            k = qkv[1, :, :s_run].transpose(1, 2)
            v = qkv[2, :, :s_run].transpose(1, 2)
            out = F.scaled_dot_product_attention(q, k, v, scale=scale).transpose(1, 2)
            if s_run < seq:
                out = F.pad(out, (0, 0, 0, 0, 0, seq - s_run))
            shards.append(out[:, row_start:row_end, :, :])
        return torch.cat(shards, dim=2).contiguous()

    def is_valid(
        self,
        qkv0: torch.Tensor,
        qkv1: torch.Tensor,
        group_name: str,
        local_rows: int,
        world_size: int,
        valid_seq_len: int,
        scale: float,
        mode: str,
        head_offset: int = -1,
        full_heads: int = 0,
        rank_offsets: Optional[torch.Tensor] = None,
        max_rows: int = 0,
        r0: int = 0,
        r1: int = 0,
        r2: int = 0,
        r3: int = 0,
        r4: int = 0,
    ) -> None:
        del r0, r1, r2, r3, r4
        assert world_size == OVERLAP_WORLD_SIZE and local_rows >= 0
        assert isinstance(group_name, str) and bool(group_name)
        assert isinstance(valid_seq_len, int) and isinstance(scale, float) and scale > 0.0
        assert mode in ("ce4_tailv8", "ce4")
        assert qkv0.is_cuda and qkv1.is_cuda and qkv0.device == qkv1.device
        assert qkv0.dtype == qkv1.dtype == torch.bfloat16
        assert qkv0.ndim == 5 and qkv1.ndim == 5
        assert qkv0.shape[:3] == qkv1.shape[:3] and qkv0.shape[0] == 3
        assert qkv0.shape[4] == qkv1.shape[4] == OVERLAP_HEAD_DIM
        assert qkv0.shape[3] > 0 and qkv1.shape[3] > 0
        local_heads = qkv0.shape[3] + qkv1.shape[3]
        eff_full_heads = full_heads if full_heads > 0 else local_heads * world_size
        if head_offset >= 0:
            assert head_offset + local_heads <= eff_full_heads
        if rank_offsets is not None:
            assert rank_offsets.ndim == 1 and rank_offsets.numel() == world_size + 1
            assert max_rows >= 0


ulysses_qkv_all_to_all = UlyssesQKVAllToAll()
ulysses_unscatter_qkv = UlyssesUnscatterQKV()
h3_ulysses_p2p_qkv = H3UlyssesP2PQkv()
h3_ulysses_p2p_out = H3UlyssesP2POut()
h3_ulysses_p2p_out_overlap = H3UlyssesP2POutOverlap()

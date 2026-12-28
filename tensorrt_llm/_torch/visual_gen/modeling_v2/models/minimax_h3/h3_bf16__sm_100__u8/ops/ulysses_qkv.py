# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence

import torch
import torch.distributed as dist
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._utils import mpi_disabled

from ..kernels.ulysses_p2p_scatter import (
    ULYSSES_P2P_HEAD_DIM,
    _exchange_out_asym_nccl,
    _exchange_qkv_asym_nccl,
    _parse_shard_rows_spec,
    cleanup_ulysses_workspaces,
    get_active_ulysses_shard_rows,
    register_ulysses_group,
    set_active_ulysses_shard_rows,
)
from ..kernels.ulysses_p2p_scatter import h3_ulysses_p2p_out as _ulysses_p2p_out_kernel
from ..kernels.ulysses_p2p_scatter import h3_ulysses_p2p_qkv as _ulysses_p2p_qkv_kernel


def register_ulysses_p2p_group(group_name: str, group: dist.ProcessGroup) -> None:
    """Register a Ulysses ProcessGroup for symmetric-memory P2P scatter."""
    register_ulysses_group(group_name, group)


def cleanup_ulysses_p2p_workspaces(group_name: str | None = None) -> None:
    """Release cached symmetric-memory P2P workspaces (all groups when ``group_name`` is None)."""
    cleanup_ulysses_workspaces(group_name)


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


def exchange_qkv_variable(
    tensor: torch.Tensor, group: dist.ProcessGroup, shard_rows: tuple[int, ...]
) -> torch.Tensor:
    """Variable-row NCCL all-to-all scattering heads [B, M_r, H, D] -> [B, S_total, H_loc, D]."""
    if not mpi_disabled():
        raise NotImplementedError("H3 Ulysses all-to-all requires torch distributed mode.")
    if dist.get_world_size(group) == 1:
        return tensor
    return _exchange_qkv_asym_nccl(tensor, group, shard_rows)


def exchange_out_variable(
    out: torch.Tensor, group: dist.ProcessGroup, shard_rows: tuple[int, ...], local_rows: int
) -> torch.Tensor:
    """Variable-row NCCL all-to-all scattering [B, S_total, H_loc, D] -> [B, M_r, H, D]."""
    if not mpi_disabled():
        raise NotImplementedError("H3 Ulysses all-to-all requires torch distributed mode.")
    if dist.get_world_size(group) == 1:
        return out
    return _exchange_out_asym_nccl(out, group, shard_rows, local_rows)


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
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        group: dist.ProcessGroup,
        hnd: bool,
        *,
        shard_rows: tuple[int, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        size = dist.get_world_size(group)
        batch, rows, heads, dim = q.shape
        is_asym = shard_rows is not None and len(set(shard_rows)) > 1
        if is_asym:
            assert shard_rows is not None

            def exchange_var(x: torch.Tensor) -> torch.Tensor:
                out = exchange_qkv_variable(x, group, shard_rows)
                return out.transpose(1, 2) if hnd else out

            return exchange_var(q), exchange_var(k), exchange_var(v)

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
        row_offset: int = -1,
        s_total: int = -1,
        shard_rows_spec: str = "",
    ) -> torch.Tensor:
        return _ulysses_p2p_qkv_kernel(
            q, k, v, group_name, heads_first, world_size, row_offset, s_total, shard_rows_spec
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
        row_offset: int = -1,
        s_total: int = -1,
        shard_rows_spec: str = "",
    ) -> None:
        assert world_size >= 2 and isinstance(group_name, str) and bool(group_name)
        assert isinstance(heads_first, bool)
        assert isinstance(row_offset, int) and isinstance(s_total, int)
        assert isinstance(shard_rows_spec, str)
        assert q.is_cuda and q.device == k.device == v.device
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16
        assert q.ndim == 4 and q.shape == k.shape == v.shape
        assert q.shape[2] % world_size == 0 and q.shape[3] == ULYSSES_P2P_HEAD_DIM


class H3UlyssesP2POut(OpWrapper):
    """Symmetric-memory P2P scatter for Ulysses attention output exchange.

    Reads directly from maskless (possibly trailing-unpadded) SDPA output and
    scatters each rank's head shard with inline trailing zero-padding into
    every peer's contiguous ``[B, M_peer, full_heads, D]`` receive buffer.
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
        shard_rows_spec: str = "",
    ) -> torch.Tensor:
        return _ulysses_p2p_out_kernel(
            out, group_name, heads_first, local_rows, world_size, shard_rows_spec
        )

    def reference(
        self,
        per_rank_out: list[torch.Tensor],
        rank: int,
        heads_first: bool,
        local_rows: int,
        shard_rows: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Collective reference: trailing-pad each rank's output, slice ``rank``'s rows, concat heads."""
        world_size = len(per_rank_out)
        if shard_rows is not None:
            seq = sum(shard_rows)
            row_start = sum(shard_rows[:rank])
            row_end = row_start + shard_rows[rank]
        else:
            seq = local_rows * world_size
            row_start = rank * local_rows
            row_end = row_start + local_rows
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
        shard_rows_spec: str = "",
    ) -> None:
        assert world_size >= 2 and local_rows >= 0
        assert isinstance(group_name, str) and bool(group_name)
        assert isinstance(heads_first, bool)
        assert isinstance(shard_rows_spec, str)
        assert out.is_cuda and out.dtype == torch.bfloat16 and out.ndim == 4
        assert out.shape[3] == ULYSSES_P2P_HEAD_DIM
        s_in = out.shape[2] if heads_first else out.shape[1]
        seq = sum(_parse_shard_rows_spec(shard_rows_spec, local_rows, world_size, group_name))
        assert s_in <= seq


ulysses_qkv_all_to_all = UlyssesQKVAllToAll()
ulysses_unscatter_qkv = UlyssesUnscatterQKV()
h3_ulysses_p2p_qkv = H3UlyssesP2PQkv()
h3_ulysses_p2p_out = H3UlyssesP2POut()


__all__ = [
    "H3UlyssesP2POut",
    "H3UlyssesP2PQkv",
    "UlyssesQKVAllToAll",
    "UlyssesUnscatterQKV",
    "cleanup_ulysses_p2p_workspaces",
    "exchange_shards",
    "get_active_ulysses_shard_rows",
    "h3_ulysses_p2p_out",
    "h3_ulysses_p2p_qkv",
    "register_ulysses_p2p_group",
    "set_active_ulysses_shard_rows",
    "ulysses_qkv_all_to_all",
    "ulysses_unscatter_qkv",
]

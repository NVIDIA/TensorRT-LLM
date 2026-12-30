# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reduce-scatter the attention-DP expert partials in one-shot or tiled Lamport stores, adding the
shared expert and, on request, the residual and the next layer's RMSNorm."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.moe.moe_finalize import moe_finalize

from ...kernels.comm import _moe_lamport_kernel as _k
from ._moe_workspace import MoeCommWorkspace

#: The most ranks the kernel's row counts address.
_MAX_WORLD = 16
#: Column tile width for fused sparse combine (8192 covers H=6144 in one pass, 8 warps, 0 spills).
_SPARSE_BLOCK_H = 8192
_SPARSE_WARPS = 8

_ML4_DEP4 = dict(world_size=4, hidden=6144, eps=1e-5, max_rows=2048)
_ML4_DEP8 = dict(world_size=8, nodes=2, hidden=6144, eps=1e-5, max_rows=1024)
_ML4_DEP16 = dict(world_size=16, nodes=4, hidden=6144, eps=1e-5, max_rows=512)
_MOE_LAYERS = 71


class LamportMoeCombine(OpWrapper):
    """This rank's rows of the sum over ranks of ``partial``, plus ``shared``; with ``residual``,
    also the residual add and the RMSNorm the next layer reads.

    ``partial`` is bf16 ``[sum(counts), hidden]``, this rank's expert window's output over every
    rank's rows in rank order; ``shared`` bf16 ``[counts[rank], hidden]``. The sum over ranks is
    fp32 in rank order, rounded once to bf16 (``routed``), and ``mlp = bf16(routed + shared)``.
    Without ``residual`` (and ``norm_weight``) returns ``mlp``. With them, ``residual`` becomes
    ``bf16(residual + mlp)`` in place and the return is ``rmsnorm(residual) * norm_weight``, fp32
    arithmetic rounded once.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep4 decode graph at 1 row/rank with fused residual and RMSNorm, 71 sites",
            spec=dict(_ML4_DEP4, counts=(1,) * 4, norm=True, graph=True, sites=_MOE_LAYERS),
        ),
        Cell(
            why="dep4 decode graph at 128 rows/rank with fused residual and RMSNorm, 71 sites",
            spec=dict(_ML4_DEP4, counts=(128,) * 4, norm=True, graph=True, sites=_MOE_LAYERS),
        ),
        Cell(
            why="dep4 eager ragged counts up to 1024 with fused residual and RMSNorm",
            spec=dict(_ML4_DEP4, counts=(1024, 1, 16, 257), norm=True),
        ),
        Cell(
            why="dep4 bf16 bit patterns including -0.0 and infinities",
            spec=dict(_ML4_DEP4, counts=(64,) * 4, norm=False, payload="bits"),
        ),
        Cell(
            why="dep8 two-node decode graph at 16 rows/rank with fused residual and RMSNorm",
            spec=dict(_ML4_DEP8, counts=(16,) * 8, norm=True, graph=True, sites=_MOE_LAYERS),
        ),
        Cell(
            why="dep8 two-node eager ragged counts up to 1024 with fused residual and RMSNorm",
            spec=dict(_ML4_DEP8, counts=(1024, 1, 16, 257, 1, 40, 300, 3), norm=True),
        ),
        Cell(
            why="dep16 four-node decode graph at 64 rows/rank with fused residual and RMSNorm",
            spec=dict(_ML4_DEP16, counts=(64,) * 16, norm=True, graph=True, sites=_MOE_LAYERS),
        ),
        Cell(
            why="dep16 four-node eager ragged counts up to 512 with fused residual and RMSNorm",
            spec=dict(
                _ML4_DEP16,
                counts=(512, 1, 16, 257, 1, 40, 300, 3, 128, 64, 32, 9, 511, 2, 17, 80),
                norm=True,
            ),
        ),
    )

    note = """
    Transport: ``_moe_lamport_kernel.combine_kernel`` over the ``MoeCommWorkspace`` shared with
    ``lamport_moe_dispatch``. Each rank stores every peer's rows of its partial into that peer's
    slot region over NVLink and reduces its own rows in strict ascending rank order in fp32
    (4-peer parallel poll waves), rounding once to bf16 before adding ``shared`` and optional
    residual + RMSNorm. Supports multi-round tiling when ``max(counts) > workspace.max_rows``.
    """

    def __call__(
        self,
        partial: torch.Tensor,
        shared: torch.Tensor,
        residual: Optional[torch.Tensor],
        norm_weight: Optional[torch.Tensor],
        eps: float,
        counts: Sequence[int],
        workspace: MoeCommWorkspace,
    ) -> torch.Tensor:
        hidden = partial.shape[1]
        norm = residual is not None
        out = torch.empty_like(shared)
        padded = [int(c) for c in counts] + [0] * (_MAX_WORLD - len(counts))
        tile_rows = workspace.max_rows
        widest = max(counts)
        multi_round = widest > tile_rows
        sync_ack = multi_round or min(counts) == 0
        region = workspace.region_words
        ack_off = workspace.ack_off
        buf_i16 = workspace.buffer.view(torch.int16)
        rem_peers = workspace.remote_peers(torch.int16)
        block = triton.next_power_of_2(hidden)
        for row_off in range(0, max(widest, 1), tile_rows):
            round_widest = max(0, min(tile_rows, widest - row_off))
            programs = min(max(workspace.world * round_widest, 1), workspace.programs)
            _k.combine_kernel[(programs,)](
                partial,
                shared,
                residual if norm else shared,
                residual if norm else out,
                norm_weight if norm else shared,
                out,
                buf_i16,
                *rem_peers,
                workspace.state,
                workspace.rank,
                *padded,
                region,
                eps,
                row_off,
                tile_rows,
                ack_off,
                H=hidden,
                WORLD=workspace.world,
                BLOCK=block,
                NORM=norm,
                SYNC_ACK=sync_ack,
                num_warps=8,
            )
        return out

    def reference(
        self,
        partials: Sequence[torch.Tensor],
        shared: torch.Tensor,
        residual: Optional[torch.Tensor],
        norm_weight: Optional[torch.Tensor],
        eps: float,
        counts: Sequence[int],
        workspace: MoeCommWorkspace,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """``(out, new_residual)``: ``new_residual`` None without ``residual``, which is not
        modified.

        ``partials`` is every rank's partial in rank order (the collective exception to mirroring
        ``__call__``). The sum is fp32 in rank order over this rank's rows, every -0.0 a peer
        sends taken as +0.0; the norm is fp64 and rounds once."""
        lo = sum(counts[: workspace.rank])
        hi = lo + counts[workspace.rank]
        acc = torch.zeros(shared.shape, dtype=torch.float32, device=shared.device)
        for p, part in enumerate(partials):
            block = part[lo:hi].float()
            if p != workspace.rank:
                block = torch.where(block == 0, torch.zeros_like(block), block)
            acc += block
        mlp = (acc.to(torch.bfloat16).float() + shared.float()).to(torch.bfloat16)
        if residual is None:
            return mlp, None
        new_residual = (residual.float() + mlp.float()).to(torch.bfloat16)
        x = new_residual.double()
        inv = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        return (x * inv * norm_weight.double()).to(torch.bfloat16), new_residual

    def is_valid(
        self,
        partial: torch.Tensor,
        shared: torch.Tensor,
        residual: Optional[torch.Tensor],
        norm_weight: Optional[torch.Tensor],
        eps: float,
        counts: Sequence[int],
        workspace: MoeCommWorkspace,
    ) -> None:
        del eps
        assert len(counts) == workspace.world <= _MAX_WORLD, (len(counts), workspace.world)
        assert partial.shape == (sum(counts), workspace.hidden), (
            f"partial {tuple(partial.shape)} must be every rank's rows, "
            f"({sum(counts)}, {workspace.hidden})"
        )
        assert shared.shape == (counts[workspace.rank], workspace.hidden), (
            "shared must be this rank's rows"
        )
        assert workspace.max_rows > 0 and min(counts) >= 0, (workspace.max_rows, counts)
        assert (residual is None) == (norm_weight is None), "residual and norm_weight go together"
        if residual is not None:
            assert residual.shape == shared.shape and residual.is_contiguous()
        for t in (partial, shared):
            assert t.dtype == torch.bfloat16 and t.is_contiguous()


class LamportMoeCombineSparse(OpWrapper):
    """Fused sparse MoE finalize + one-shot or tiled Lamport reduce-scatter using deterministic
    ``ids_own`` bitmasks and ``3 x 2048`` column tiling.

    Eliminates the intermediate ``partial[sum(counts), hidden]`` HBM buffer and standalone
    ``moe_finalize`` launch: senders skip every gathered row whose ``idx[r, 0..topk-1]`` are all
    ``< 0`` (58.62% at DEP8, 31.64% at DEP4), and receivers compute ``peer_mask`` from ``ids_own``
    to poll, accumulate (in strict ascending rank order), and ``.cs``-clear only the active remote
    peers. Multi-round tiling (``max(counts) > workspace.max_rows``) streams rounds of
    ``workspace.max_rows`` rows with ``SYNC_ACK=True`` over the 3-slot symmetric ring.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep4 sparse fused finalize+combine decode graph at 64 rows/rank with RMSNorm, 71 sites",
            spec=dict(
                _ML4_DEP4,
                counts=(64,) * 4,
                local_experts=32,
                norm=True,
                graph=True,
                sites=_MOE_LAYERS,
            ),
        ),
        Cell(
            why="dep4 sparse fused finalize+combine eager ragged counts up to 512 with RMSNorm",
            spec=dict(_ML4_DEP4, counts=(512, 1, 16, 129), local_experts=32, norm=True),
        ),
        Cell(
            why="dep4 sparse fused finalize+combine without norm",
            spec=dict(_ML4_DEP4, counts=(64,) * 4, local_experts=32, norm=False),
        ),
        Cell(
            why="dep4 tiled multi-round sparse finalize+combine at 16384 uniform rows/rank with RMSNorm",
            spec=dict(_ML4_DEP4, counts=(16384,) * 4, local_experts=32, norm=True),
        ),
        Cell(
            why="dep4 tiled multi-round sparse finalize+combine at ragged (16384, 36, 36, 36) with RMSNorm",
            spec=dict(_ML4_DEP4, counts=(16384, 36, 36, 36), local_experts=32, norm=True),
        ),
        Cell(
            why="dep4 tiled multi-round sparse finalize+combine at 5755 uniform rows/rank with RMSNorm",
            spec=dict(_ML4_DEP4, counts=(5755,) * 4, local_experts=32, norm=True),
        ),
        Cell(
            why="dep4 tiled multi-round sparse finalize+combine at tile-boundary (2049, 2048, 1024, 1) with RMSNorm",
            spec=dict(_ML4_DEP4, counts=(2049, 2048, 1024, 1), local_experts=32, norm=True),
        ),
        Cell(
            why="dep8 sparse fused finalize+combine decode graph at 64 rows/rank with RMSNorm, 71 sites",
            spec=dict(
                _ML4_DEP8,
                counts=(64,) * 8,
                local_experts=16,
                norm=True,
                graph=True,
                sites=_MOE_LAYERS,
            ),
        ),
        Cell(
            why="dep8 sparse fused finalize+combine eager ragged counts up to 512 with RMSNorm",
            spec=dict(
                _ML4_DEP8, counts=(512, 1, 16, 129, 1, 40, 200, 3), local_experts=16, norm=True
            ),
        ),
        Cell(
            why="dep8 two-node tiled multi-round sparse finalize+combine at 4096 uniform with RMSNorm",
            spec=dict(_ML4_DEP8, counts=(4096,) * 8, local_experts=16, norm=True),
        ),
        Cell(
            why="dep8 two-node tiled multi-round sparse finalize+combine at ragged 1P7D with RMSNorm",
            spec=dict(
                _ML4_DEP8, counts=(16384, 36, 36, 36, 36, 36, 36, 36), local_experts=16, norm=True
            ),
        ),
        Cell(
            why="dep8 two-node tiled multi-round sparse finalize+combine at tile-boundary with RMSNorm",
            spec=dict(
                _ML4_DEP8,
                counts=(1025, 1024, 512, 1, 2048, 36, 36, 36),
                local_experts=16,
                norm=True,
            ),
        ),
        Cell(
            why="dep16 sparse fused finalize+combine decode graph at 64 rows/rank with RMSNorm, 71 sites",
            spec=dict(
                _ML4_DEP16,
                counts=(64,) * 16,
                local_experts=8,
                norm=True,
                graph=True,
                sites=_MOE_LAYERS,
            ),
        ),
        Cell(
            why="dep16 sparse fused finalize+combine eager ragged counts up to 512 with RMSNorm",
            spec=dict(
                _ML4_DEP16,
                counts=(512, 1, 16, 129, 1, 40, 200, 3, 128, 64, 32, 9, 511, 2, 17, 80),
                local_experts=8,
                norm=True,
            ),
        ),
        Cell(
            why="dep16 four-node tiled multi-round sparse finalize+combine at tile-boundary with RMSNorm",
            spec=dict(
                _ML4_DEP16,
                counts=(513, 512, 256, 1, 1024, 36, 36, 36, 64, 64, 128, 128, 512, 16, 4, 8),
                local_experts=8,
                norm=True,
            ),
        ),
    )

    note = """
    Transport: ``_moe_lamport_kernel.sparse_combine_kernel`` over the ``MoeCommWorkspace`` shared
    with ``lamport_moe_dispatch``. Covers ``H = 6144`` in a single ``BLOCK_H = 8192`` pass (8
    warps, 0 spills, 16B-vectorized direct peer stores, matching ``combine_kernel``'s 8-warp
    RMSNorm reduction tree), polls up to 4 active remote peers in a single wave, and streams
    ``ceil(max(counts) / workspace.max_rows)`` rounds with in-band acks for large ragged steps.
    """

    def __call__(
        self,
        permuted: torch.Tensor,
        idx: torch.Tensor,
        weights: torch.Tensor,
        ids_own: torch.Tensor,
        shared: torch.Tensor,
        residual: Optional[torch.Tensor],
        norm_weight: Optional[torch.Tensor],
        eps: float,
        counts: Sequence[int],
        local_experts: int,
        workspace: MoeCommWorkspace,
        *,
        emit_fp8: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = shared.shape[1]
        n_own_total = shared.shape[0]
        topk = idx.shape[1]
        norm = residual is not None
        out = torch.empty_like(shared)
        padded = [int(c) for c in counts] + [0] * (_MAX_WORLD - len(counts))
        block_h = min(triton.next_power_of_2(hidden), _SPARSE_BLOCK_H)
        tiles = triton.cdiv(hidden, block_h)
        num_warps = _SPARSE_WARPS if block_h >= 8192 else (8 if block_h >= 4096 else 4)
        tile_rows = workspace.max_rows
        widest = max(counts)
        multi_round = widest > tile_rows
        sync_ack = workspace.world > 1 and workspace.region_words > workspace.ack_off
        if multi_round:
            assert workspace.region_words > workspace.ack_off, (
                "multi-round tiled sparse combine requires ack words in MoeCommWorkspace"
            )
        if emit_fp8:
            assert norm, "emit_fp8 requires residual and norm_weight"
            assert hidden % 128 == 0, f"emit_fp8 requires hidden % 128 == 0, got {hidden}"
            num_words = ((hidden // 128) + 3) // 4
            scale_ld = (n_own_total + 3) // 4 * 4
            fp8_codes = torch.empty(
                (n_own_total, hidden), dtype=torch.float8_e4m3fn, device=shared.device
            )
            fp8_scale_buf = torch.empty(
                (num_words, scale_ld), dtype=torch.int32, device=shared.device
            )
            fp8_ptr = fp8_codes
            fp8_scale_ptr = fp8_scale_buf
        else:
            scale_ld = 0
            fp8_codes = None
            fp8_scale_buf = None
            fp8_ptr = out
            fp8_scale_ptr = workspace.state
        region = workspace.region_words
        ack_off = workspace.ack_off
        buf_i16 = workspace.buffer.view(torch.int16)
        rem_peers = workspace.remote_peers(torch.int16)
        perm_st = permuted.stride(0)
        res_in = residual if norm else shared
        res_out = residual if norm else out
        norm_w = norm_weight if norm else shared
        for row_off in range(0, max(widest, 1), tile_rows):
            round_widest = max(0, min(tile_rows, widest - row_off))
            needed = max(max(workspace.world - 1, 1) * round_widest * tiles, 1)
            programs = min(needed, workspace.programs)
            _k.sparse_combine_kernel[(programs,)](
                permuted,
                perm_st,
                idx,
                weights,
                ids_own,
                shared,
                res_in,
                res_out,
                norm_w,
                out,
                buf_i16,
                *rem_peers,
                workspace.state,
                workspace.rank,
                *padded,
                region,
                eps,
                row_off,
                tile_rows,
                ack_off,
                fp8_ptr,
                fp8_scale_ptr,
                scale_ld,
                H=hidden,
                TOPK=topk,
                LOCAL_EXPERTS=local_experts,
                WORLD=workspace.world,
                BLOCK_H=block_h,
                TILES=tiles,
                NORM=norm,
                SYNC_ACK=sync_ack,
                EMIT_FP8=emit_fp8,
                num_warps=num_warps,
            )
        if emit_fp8:
            assert fp8_codes is not None and fp8_scale_buf is not None
            return out, fp8_codes, fp8_scale_buf[:, :n_own_total].t()
        return out

    def reference(
        self,
        permuted_list: Sequence[torch.Tensor],
        idx_list: Sequence[torch.Tensor],
        weights_list: Sequence[torch.Tensor],
        shared: torch.Tensor,
        residual: Optional[torch.Tensor],
        norm_weight: Optional[torch.Tensor],
        eps: float,
        counts: Sequence[int],
        workspace: MoeCommWorkspace,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Reference matching ``moe_finalize`` followed by ``lamport_moe_combine``."""
        total = sum(counts)
        hidden = shared.shape[1]
        partials = [
            moe_finalize.reference(
                perm,
                idx_r,
                wts_r,
                torch.empty((total, hidden), dtype=torch.bfloat16, device=shared.device),
            )
            for perm, idx_r, wts_r in zip(permuted_list, idx_list, weights_list)
        ]
        return lamport_moe_combine.reference(
            partials, shared, residual, norm_weight, eps, counts, workspace
        )

    def is_valid(
        self,
        permuted: torch.Tensor,
        idx: torch.Tensor,
        weights: torch.Tensor,
        ids_own: torch.Tensor,
        shared: torch.Tensor,
        residual: Optional[torch.Tensor],
        norm_weight: Optional[torch.Tensor],
        eps: float,
        counts: Sequence[int],
        local_experts: int,
        workspace: MoeCommWorkspace,
        *,
        emit_fp8: bool = False,
    ) -> None:
        del eps
        assert len(counts) == workspace.world <= _MAX_WORLD, (len(counts), workspace.world)
        assert workspace.max_rows > 0 and min(counts) >= 0, (workspace.max_rows, counts)
        total = sum(counts)
        n_own = counts[workspace.rank]
        assert permuted.dtype == torch.bfloat16 and permuted.stride(1) == 1
        assert permuted.shape[1] >= workspace.hidden
        assert idx.dtype == torch.int32 and idx.is_contiguous()
        assert idx.shape[0] == total and 1 <= idx.shape[1] <= 4
        assert (
            weights.dtype == torch.bfloat16
            and weights.shape == idx.shape
            and weights.is_contiguous()
        )
        assert ids_own.dtype == torch.int32 and ids_own.shape == (n_own, idx.shape[1])
        assert ids_own.is_contiguous()
        assert shared.dtype == torch.bfloat16 and shared.shape == (n_own, workspace.hidden)
        assert shared.is_contiguous()
        assert local_experts > 0
        assert (residual is None) == (norm_weight is None), "residual and norm_weight go together"
        if emit_fp8:
            assert residual is not None, "emit_fp8 requires residual and norm_weight"
            assert workspace.hidden % 128 == 0, (
                f"emit_fp8 requires hidden % 128 == 0, got {workspace.hidden}"
            )
        if residual is not None:
            assert residual.shape == shared.shape and residual.is_contiguous()
            assert norm_weight.shape == (workspace.hidden,) and norm_weight.is_contiguous()


lamport_moe_combine = LamportMoeCombine()
lamport_moe_combine_sparse = LamportMoeCombineSparse()

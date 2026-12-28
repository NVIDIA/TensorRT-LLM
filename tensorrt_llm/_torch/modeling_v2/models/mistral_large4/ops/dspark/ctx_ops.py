# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-level OpWrappers for Mistral Large 4 DSpark context scatter and tail bookkeeping.

All four ops wrap a single CUDA-graph-capturable Triton kernel from
``models/mistral_large4/kernels/_dspark_ctx_kernels.py`` with zero host-device sync:

* :data:`scatter_context_latents` — paged single-latent context scatter across drafter layers;
* :data:`compute_gen_ctx_positions` — pre-step context RoPE positions for side-stream projection;
* :data:`prepare_next_new_tokens` — ``[last_accepted | next_draft]`` assembly for overlap scheduling;
* :data:`fused_spec_offsets_op` — fused in-place overlap position and KV-length offset additions.
"""

from __future__ import annotations

import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import (
    _dspark_ctx_kernels as _kernels,
)

__all__ = [
    "ComputeGenCtxPositions",
    "FusedSpecOffsets",
    "PrepareNextNewTokens",
    "RebaseCtxBlockTables",
    "ScatterContextLatents",
    "compute_gen_ctx_positions",
    "fused_spec_offsets_op",
    "prepare_next_new_tokens",
    "rebase_ctx_block_tables",
    "scatter_context_latents",
]

_PREPARE_NEXT_BLOCK_B = 128
_SPEC_OFFSETS_BLOCK = 256


class ScatterContextLatents(OpWrapper):
    """Scatter single-latent context vectors ``[N, L, D]`` into paged drafter pools in one launch."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="DSpark prefill scatter crossing page boundaries (12 tokens, 3 layers, page 64)",
            spec=dict(num_tokens=12, num_layers=3, head_dim=576, page_size=64),
        ),
        Cell(
            why="DSpark large prefill chunk scatter (128 tokens, 3 layers, page 32)",
            spec=dict(num_tokens=128, num_layers=3, head_dim=576, page_size=32),
        ),
    )

    def __call__(
        self,
        latent: torch.Tensor,
        pools: list[torch.Tensor],
        pool_ptrs: torch.Tensor,
        rows: torch.Tensor,
        positions: torch.Tensor,
        table: torch.Tensor,
        page_size: int,
    ) -> None:
        num_tokens, num_layers, head_dim = latent.shape
        if num_tokens == 0:
            return
        pool0 = pools[0]
        assert latent.stride(-1) == 1 and pool0.stride(-1) == 1 and table.stride(-1) == 1
        assert all(p.stride() == pool0.stride() and p.dtype == latent.dtype for p in pools)
        _kernels.ctx_scatter_table_kernel[(num_tokens, num_layers)](
            latent,
            latent.stride(0),
            latent.stride(1),
            pool_ptrs,
            pool0.stride(0),
            pool0.stride(3),
            rows,
            positions,
            table,
            table.stride(0),
            table.shape[0],
            min(table.shape[1], table.stride(0)),
            pool0.shape[0],
            page_size,
            head_dim,
            BLOCK_D=triton.next_power_of_2(head_dim),
            num_warps=4,
        )

    def reference(
        self,
        latent: torch.Tensor,
        pools: list[torch.Tensor],
        pool_ptrs: torch.Tensor,
        rows: torch.Tensor,
        positions: torch.Tensor,
        table: torch.Tensor,
        page_size: int,
    ) -> list[torch.Tensor]:
        del pool_ptrs
        out_pools = [p.clone() for p in pools]
        num_tokens, num_layers, _ = latent.shape
        table_rows, table_cols = table.shape[0], min(table.shape[1], table.stride(0))
        num_pages = pools[0].shape[0]
        for t in range(num_tokens):
            r = int(rows[t])
            pos = int(positions[t])
            page_idx = pos // page_size
            if r < 0 or r >= table_rows or pos < 0 or page_idx >= table_cols:
                continue
            page = int(table[r, page_idx])
            if page < 0 or page >= num_pages:
                continue
            off = pos % page_size
            for layer in range(num_layers):
                out_pools[layer][page, 0, 0, off] = latent[t, layer]
        return out_pools

    def is_valid(
        self,
        latent: torch.Tensor,
        pools: list[torch.Tensor],
        pool_ptrs: torch.Tensor,
        rows: torch.Tensor,
        positions: torch.Tensor,
        table: torch.Tensor,
        page_size: int,
    ) -> None:
        if latent.dim() != 3 or latent.stride(-1) != 1:
            raise ValueError(
                f"scatter_context_latents: latent must be 3-D with unit last stride, "
                f"got shape {tuple(latent.shape)} strides {tuple(latent.stride())}"
            )
        num_tokens, num_layers, head_dim = latent.shape
        if len(pools) != num_layers or pool_ptrs.numel() != num_layers:
            raise ValueError(
                f"scatter_context_latents: expected {num_layers} pools and pointers, "
                f"got {len(pools)} and {pool_ptrs.numel()}"
            )
        if page_size <= 0:
            raise ValueError(
                f"scatter_context_latents: page_size must be positive, got {page_size}"
            )
        if rows.shape != (num_tokens,) or positions.shape != (num_tokens,):
            raise ValueError("scatter_context_latents: rows and positions must be [num_tokens]")
        if table.dim() != 2 or table.stride(-1) != 1:
            raise ValueError("scatter_context_latents: table must be 2-D with unit last stride")
        pool0 = pools[0]
        if pool0.dim() != 5 or pool0.shape[-1] != head_dim or pool0.stride(-1) != 1:
            raise ValueError("scatter_context_latents: pools must be 5-D [pages,1,1,page_size,D]")
        if any(p.stride() != pool0.stride() or p.dtype != latent.dtype for p in pools):
            raise ValueError("scatter_context_latents: all pools must match pool0 stride and dtype")


class ComputeGenCtxPositions(OpWrapper):
    """Compute ``(ctx_len[slots, None] + arange(width)).reshape(-1)`` in one Triton launch."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="DSpark B1/B3 generation context positions (width=4)",
            spec=dict(num_gens=3, num_slots=8, width=4),
        ),
        Cell(
            why="DSpark larger batch generation context positions (batch=32, width=4)",
            spec=dict(num_gens=32, num_slots=64, width=4),
        ),
    )

    def __call__(
        self,
        slots: torch.Tensor,
        ctx_len: torch.Tensor,
        width: int,
        max_ctx: int | None = None,
    ) -> torch.Tensor:
        num_gens = slots.shape[0]
        out = torch.empty((num_gens * width,), dtype=torch.int64, device=ctx_len.device)
        if num_gens == 0:
            return out
        max_pos = -1 if max_ctx is None else max(int(max_ctx) - 1, 0)
        _kernels.gen_ctx_positions_kernel[(1,)](
            slots,
            ctx_len,
            out,
            num_gens,
            max_pos,
            WIDTH=width,
            BLOCK_G=triton.next_power_of_2(num_gens),
            BLOCK_W=triton.next_power_of_2(max(width, 1)),
            num_warps=4,
        )
        return out

    def reference(
        self,
        slots: torch.Tensor,
        ctx_len: torch.Tensor,
        width: int,
        max_ctx: int | None = None,
    ) -> torch.Tensor:
        offsets = torch.arange(width, dtype=torch.int64, device=ctx_len.device)
        out = (ctx_len[slots.long()].to(torch.int64)[:, None] + offsets[None, :]).reshape(-1)
        if max_ctx is not None:
            out = out.clamp(0, max(int(max_ctx) - 1, 0))
        return out

    def is_valid(
        self,
        slots: torch.Tensor,
        ctx_len: torch.Tensor,
        width: int,
        max_ctx: int | None = None,
    ) -> None:
        if slots.dim() != 1 or ctx_len.dim() != 1:
            raise ValueError("compute_gen_ctx_positions: slots and ctx_len must be 1-D")
        if width <= 0:
            raise ValueError(f"compute_gen_ctx_positions: width must be positive, got {width}")
        if max_ctx is not None and max_ctx <= 0:
            raise ValueError(f"compute_gen_ctx_positions: max_ctx must be positive, got {max_ctx}")


class PrepareNextNewTokens(OpWrapper):
    """Compute ``concat([accepted[i, max(num_accepted[i] - 1, 0)], next_draft[i]], dim=1)``."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="DSpark B2 overlap token assembly (draft_len=3)",
            spec=dict(batch_size=2, draft_len=3),
        ),
        Cell(
            why="DSpark multi-block batch exceeding BLOCK_B=128 (batch=160, draft_len=3)",
            spec=dict(batch_size=160, draft_len=3),
        ),
    )

    def __call__(
        self,
        accepted_tokens: torch.Tensor,
        next_draft_tokens: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        draft_len = next_draft_tokens.shape[1]
        out = torch.empty(
            (batch_size, draft_len + 1), dtype=torch.int32, device=accepted_tokens.device
        )
        if batch_size == 0:
            return out
        assert accepted_tokens.stride(-1) == 1 and next_draft_tokens.stride(-1) == 1
        block_b = _PREPARE_NEXT_BLOCK_B
        grid = (triton.cdiv(batch_size, block_b),)
        _kernels.prepare_next_new_tokens_kernel[grid](
            accepted_tokens,
            accepted_tokens.stride(0),
            next_draft_tokens,
            next_draft_tokens.stride(0),
            num_accepted_tokens,
            out,
            batch_size,
            DRAFT_LEN=draft_len,
            BLOCK_B=block_b,
            BLOCK_K=triton.next_power_of_2(max(draft_len, 1)),
            num_warps=4,
        )
        return out

    def reference(
        self,
        accepted_tokens: torch.Tensor,
        next_draft_tokens: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        rows = torch.arange(batch_size, device=accepted_tokens.device)
        last_idx = (num_accepted_tokens[:batch_size].long() - 1).clamp_min(0)
        last_tok = accepted_tokens[rows, last_idx].to(torch.int32).unsqueeze(1)
        draft = next_draft_tokens[:batch_size].to(torch.int32)
        return torch.cat((last_tok, draft), dim=1)

    def is_valid(
        self,
        accepted_tokens: torch.Tensor,
        next_draft_tokens: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        batch_size: int,
    ) -> None:
        if batch_size < 0:
            raise ValueError(f"prepare_next_new_tokens: batch_size must be >= 0, got {batch_size}")
        if accepted_tokens.dim() != 2 or next_draft_tokens.dim() != 2:
            raise ValueError("prepare_next_new_tokens: accepted and next_draft must be 2-D")
        if accepted_tokens.stride(-1) != 1 or next_draft_tokens.stride(-1) != 1:
            raise ValueError("prepare_next_new_tokens: inputs must have unit last stride")
        if (
            accepted_tokens.shape[0] < batch_size
            or next_draft_tokens.shape[0] < batch_size
            or num_accepted_tokens.shape[0] < batch_size
        ):
            raise ValueError("prepare_next_new_tokens: input row count below batch_size")


class FusedSpecOffsets(OpWrapper):
    """In-place ``positions += position_offsets`` and ``kv_lens += kv_lens_offsets`` in one launch.

    Returns ``False`` without writing anything if shapes, devices, contiguity, or dtypes do not
    match the fused fast path, preserving the ``RuntimeHooks.spec_offsets_op`` fallback contract.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="DSpark B4 overlap step int32 position/kv_len offsets (16 pos, 4 seqs)",
            spec=dict(n_pos=16, n_kv=4, pos_dtype=torch.int32, kv_dtype=torch.int32),
        ),
        Cell(
            why="multi-block overlap step int64 positions + int32 kv_lens (300 pos, 75 seqs)",
            spec=dict(n_pos=300, n_kv=75, pos_dtype=torch.int64, kv_dtype=torch.int32),
        ),
    )

    def __call__(
        self,
        positions: torch.Tensor,
        position_offsets: torch.Tensor,
        kv_lens: torch.Tensor,
        kv_lens_offsets: torch.Tensor,
    ) -> bool:
        if not (
            positions.is_cuda
            and position_offsets.is_cuda
            and kv_lens.is_cuda
            and kv_lens_offsets.is_cuda
            and positions.ndim == 1
            and position_offsets.ndim == 1
            and kv_lens.ndim == 1
            and kv_lens_offsets.ndim == 1
            and positions.is_contiguous()
            and position_offsets.is_contiguous()
            and kv_lens.is_contiguous()
            and kv_lens_offsets.is_contiguous()
            and positions.dtype == position_offsets.dtype
            and kv_lens.dtype == kv_lens_offsets.dtype
            and positions.dtype in (torch.int32, torch.int64)
            and kv_lens.dtype in (torch.int32, torch.int64)
            and positions.numel() == position_offsets.numel()
            and kv_lens.numel() == kv_lens_offsets.numel()
        ):
            return False
        n_pos = positions.numel()
        n_kv = kv_lens.numel()
        n_max = max(n_pos, n_kv)
        if n_max == 0:
            return True
        _kernels.fused_spec_offsets_kernel[(triton.cdiv(n_max, _SPEC_OFFSETS_BLOCK),)](
            positions,
            position_offsets,
            kv_lens,
            kv_lens_offsets,
            n_pos,
            n_kv,
            BLOCK=_SPEC_OFFSETS_BLOCK,
            num_warps=4,
        )
        return True

    def reference(
        self,
        positions: torch.Tensor,
        position_offsets: torch.Tensor,
        kv_lens: torch.Tensor,
        kv_lens_offsets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return positions + position_offsets, kv_lens + kv_lens_offsets

    def is_valid(
        self,
        positions: torch.Tensor,
        position_offsets: torch.Tensor,
        kv_lens: torch.Tensor,
        kv_lens_offsets: torch.Tensor,
    ) -> None:
        for name, t in (
            ("positions", positions),
            ("position_offsets", position_offsets),
            ("kv_lens", kv_lens),
            ("kv_lens_offsets", kv_lens_offsets),
        ):
            if t.ndim != 1 or not t.is_contiguous() or t.dtype not in (torch.int32, torch.int64):
                raise ValueError(
                    f"fused_spec_offsets_op: {name} must be contiguous 1-D int32/int64"
                )
        if (
            positions.numel() != position_offsets.numel()
            or positions.dtype != position_offsets.dtype
        ):
            raise ValueError("fused_spec_offsets_op: positions and position_offsets mismatch")
        if kv_lens.numel() != kv_lens_offsets.numel() or kv_lens.dtype != kv_lens_offsets.dtype:
            raise ValueError("fused_spec_offsets_op: kv_lens and kv_lens_offsets mismatch")


_REBASE_BLOCK_W = 256


class RebaseCtxBlockTables(OpWrapper):
    """Single-launch in-place shift of ``src[row_offset:row_offset+G]`` by ``base_pages`` into ``dst``."""

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="DSpark B4 block table rebase (4 gens, 256 cols)",
            spec=dict(num_rows=8, row_offset=0, num_gens=4, width=256),
        ),
        Cell(
            why="DSpark mixed-step block table rebase (offset=2, 16 gens, 2048 cols)",
            spec=dict(num_rows=32, row_offset=2, num_gens=16, width=2048),
        ),
    )

    def __call__(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        row_offset: int,
        base_pages: torch.Tensor,
    ) -> torch.Tensor:
        num_gens = base_pages.shape[0]
        width = src.shape[1]
        if num_gens == 0 or width == 0:
            return dst
        grid = (num_gens, triton.cdiv(width, _REBASE_BLOCK_W))
        _kernels.rebase_ctx_block_tables_kernel[grid](
            src,
            src.stride(0),
            dst,
            dst.stride(0),
            base_pages,
            int(row_offset),
            int(width),
            BLOCK_W=_REBASE_BLOCK_W,
            num_warps=4,
        )
        return dst

    def reference(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        row_offset: int,
        base_pages: torch.Tensor,
    ) -> torch.Tensor:
        out = dst.clone()
        num_gens = base_pages.shape[0]
        width = src.shape[1]
        if num_gens == 0 or width == 0:
            return out
        rows = src[row_offset : row_offset + num_gens]
        index = torch.arange(width, device=src.device).unsqueeze(0) + base_pages.view(-1, 1).long()
        out[row_offset : row_offset + num_gens] = rows.gather(1, index.clamp(0, width - 1))
        return out

    def is_valid(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        row_offset: int,
        base_pages: torch.Tensor,
    ) -> None:
        if src.dim() != 2 or dst.dim() != 2 or src.stride(1) != 1 or dst.stride(1) != 1:
            raise ValueError("rebase_ctx_block_tables: src and dst must be 2-D unit last stride")
        if src.shape[1] != dst.shape[1]:
            raise ValueError("rebase_ctx_block_tables: src and dst width mismatch")
        if row_offset < 0 or row_offset + base_pages.shape[0] > min(src.shape[0], dst.shape[0]):
            raise ValueError("rebase_ctx_block_tables: row_offset + num_gens out of bounds")


scatter_context_latents = ScatterContextLatents()
compute_gen_ctx_positions = ComputeGenCtxPositions()
prepare_next_new_tokens = PrepareNextNewTokens()
fused_spec_offsets_op = FusedSpecOffsets()
rebase_ctx_block_tables = RebaseCtxBlockTables()

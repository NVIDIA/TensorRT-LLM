# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper entries for SM107 DEP fused sparse KV offload metadata kernels."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels._sparse_meta_fused import (
    fused_remap_verify_slots_group as _fused_remap_verify_slots_group_launch,
)
from ...kernels._sparse_meta_fused import (
    fused_select_sparse_history_units as _fused_select_sparse_history_units_launch,
)

__all__ = [
    "FusedRemapVerifySlotsGroup",
    "FusedSelectSparseHistoryUnits",
    "fused_remap_verify_slots_group",
    "fused_select_sparse_history_units",
]


class FusedRemapVerifySlotsGroup(OpWrapper):
    """Resolve ``[B, Q_len, K]`` verify selections into ``out_group_slots[:G, B * Q_len, K]``."""

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep decode singleton selection group (G=1, B=16, Q=4, K=2048)",
            spec=dict(group_size=1, batch=16, q_len=4, topk=2048, unit_tokens=1),
        ),
        Cell(
            why="dep decode two-layer shared-indexer group (G=2, B=32, Q=4, K=2048)",
            spec=dict(group_size=2, batch=32, q_len=4, topk=2048, unit_tokens=1),
        ),
        Cell(
            why="dep decode three-layer shared-indexer group (G=3, B=64, Q=4, K=2048)",
            spec=dict(group_size=3, batch=64, q_len=4, topk=2048, unit_tokens=1),
        ),
    )

    def __call__(
        self,
        fetched_slots: torch.Tensor,
        in_flight_slots: torch.Tensor,
        batch_rows: torch.Tensor,
        history_lengths: torch.Tensor,
        topk_indices: torch.Tensor,
        remap: torch.Tensor,
        out_group_slots: torch.Tensor,
        group_offsets: tuple[int, ...],
        *,
        unit_tokens: int,
    ) -> torch.Tensor:
        _fused_remap_verify_slots_group_launch(
            fetched_slots,
            in_flight_slots,
            batch_rows,
            history_lengths,
            topk_indices,
            remap,
            out_group_slots,
            group_offsets,
            unit_tokens=unit_tokens,
        )
        return out_group_slots

    def reference(
        self,
        fetched_slots: torch.Tensor,
        in_flight_slots: torch.Tensor,
        batch_rows: torch.Tensor,
        history_lengths: torch.Tensor,
        topk_indices: torch.Tensor,
        remap: torch.Tensor,
        out_group_slots: torch.Tensor,
        group_offsets: tuple[int, ...],
        *,
        unit_tokens: int,
    ) -> torch.Tensor:
        """Pure-PyTorch reference matching sequential owner remap and follower slot offsetting."""
        group_size = len(group_offsets)
        batch, q_len, topk = topk_indices.shape
        max_in_flight = in_flight_slots.shape[1]
        out = out_group_slots.clone()
        if batch == 0 or q_len == 0 or topk == 0:
            return out
        live = batch_rows >= 0
        safe_row = batch_rows.clamp(min=0).long()
        hist_units = (history_lengths[safe_row] // unit_tokens)[:, None, None]
        live_3d = live[:, None, None]
        valid = live_3d & (topk_indices >= 0) & (remap >= 0)
        is_inflight = valid & (topk_indices >= hist_units)
        inflight_off = topk_indices - hist_units
        inflight_ok = is_inflight & (inflight_off < max_in_flight)

        row_3d = safe_row[:, None, None].expand(batch, q_len, topk)
        safe_rem = remap.clamp(min=0, max=max(fetched_slots.shape[1] - 1, 0)).long()
        hist_slot = fetched_slots[row_3d, safe_rem]
        safe_inf = inflight_off.clamp(min=0, max=max(max_in_flight - 1, 0)).long()
        inf_slot = in_flight_slots[row_3d, safe_inf]

        neg_one = torch.tensor(-1, dtype=torch.int32, device=topk_indices.device)
        slot0 = torch.where(
            is_inflight,
            torch.where(inflight_ok, inf_slot, neg_one),
            torch.where(valid, hist_slot, neg_one),
        ).reshape(batch * q_len, topk)
        for g_idx in range(group_size):
            g_off = int(group_offsets[g_idx])
            out[g_idx] = torch.where(slot0 >= 0, slot0 + g_off, slot0)
        return out

    def is_valid(
        self,
        fetched_slots: torch.Tensor,
        in_flight_slots: torch.Tensor,
        batch_rows: torch.Tensor,
        history_lengths: torch.Tensor,
        topk_indices: torch.Tensor,
        remap: torch.Tensor,
        out_group_slots: torch.Tensor,
        group_offsets: tuple[int, ...],
        *,
        unit_tokens: int,
    ) -> None:
        if len(group_offsets) <= 0:
            raise ValueError("group_offsets must contain at least the group owner offset (0)")
        if int(group_offsets[0]) != 0:
            raise ValueError(f"group_offsets[0] must be 0, got {group_offsets[0]}")
        if unit_tokens <= 0:
            raise ValueError(f"unit_tokens must be positive, got {unit_tokens}")
        dev = out_group_slots.device
        for t, name, ndim in (
            (fetched_slots, "fetched_slots", 2),
            (in_flight_slots, "in_flight_slots", 2),
            (batch_rows, "batch_rows", 1),
            (history_lengths, "history_lengths", 1),
            (topk_indices, "topk_indices", 3),
            (remap, "remap", 3),
            (out_group_slots, "out_group_slots", 3),
        ):
            if t.dtype != torch.int32 or t.ndim != ndim or t.device != dev:
                raise ValueError(f"{name} must be a {ndim}D int32 tensor on {dev}")
        batch, q_len, topk = topk_indices.shape
        if remap.shape != (batch, q_len, topk):
            raise ValueError("remap shape must match topk_indices")
        if batch_rows.shape != (batch,):
            raise ValueError("batch_rows shape must match batch")
        if out_group_slots.shape[0] < len(group_offsets) or out_group_slots.shape[1:] != (
            batch * q_len,
            topk,
        ):
            raise ValueError("out_group_slots shape must accommodate group_offsets and [B*Q, K]")


class FusedSelectSparseHistoryUnits(OpWrapper):
    """Single-pass sparse history-unit selection and inactive-row ``-1`` clearing."""

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep decode full active batch (num_rows=64, num_queries=64, active=64, topk=8192)",
            spec=dict(num_rows=64, num_queries=64, active=64, topk=8192, unit_tokens=1),
        ),
        Cell(
            why="dep decode partial active batch (num_rows=64, num_queries=32, active=19, topk=8192)",
            spec=dict(num_rows=64, num_queries=32, active=19, topk=8192, unit_tokens=1),
        ),
        Cell(
            why="dep decode zero active queries clearing all rows to -1",
            spec=dict(num_rows=64, num_queries=16, active=0, topk=8192, unit_tokens=1),
        ),
    )

    def __call__(
        self,
        topk_indices: torch.Tensor,
        request_indices: torch.Tensor,
        batch_rows: torch.Tensor,
        active_request_count: torch.Tensor,
        unit_lengths: torch.Tensor,
        history_lengths: torch.Tensor,
        out: torch.Tensor,
        *,
        unit_tokens: int,
        masks: torch.Tensor | None = None,
        masks_out: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        _fused_select_sparse_history_units_launch(
            topk_indices,
            request_indices,
            batch_rows,
            active_request_count,
            unit_lengths,
            history_lengths,
            out,
            unit_tokens=unit_tokens,
            masks=masks,
            masks_out=masks_out,
        )
        if masks_out is not None:
            return out, masks_out
        return out

    def reference(
        self,
        topk_indices: torch.Tensor,
        request_indices: torch.Tensor,
        batch_rows: torch.Tensor,
        active_request_count: torch.Tensor,
        unit_lengths: torch.Tensor,
        history_lengths: torch.Tensor,
        out: torch.Tensor,
        *,
        unit_tokens: int,
        masks: torch.Tensor | None = None,
        masks_out: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Pure-PyTorch reference matching active-row masking and inactive-row ``-1`` clearing."""
        num_rows = out.shape[0]
        num_queries = topk_indices.shape[0]
        ref_out = torch.full_like(out, -1)
        ref_masks = torch.zeros_like(masks_out) if masks_out is not None else None
        active_count = int(active_request_count[0].item())
        num_lengths = unit_lengths.numel()
        for q in range(min(num_queries, active_count)):
            req = int(request_indices[q].item())
            if req < 0 or req >= active_count or req >= num_rows or req >= num_lengths:
                continue
            row = int(batch_rows[req].item())
            if row < 0 or row >= num_rows:
                continue
            length = int(unit_lengths[req].item())
            hist_units = int(history_lengths[row].item()) // unit_tokens
            units = topk_indices[q]
            valid = (units >= 0) & (units < length) & (units < hist_units)
            ref_out[row] = torch.where(valid, units, -1)
            if masks is not None and ref_masks is not None:
                ref_masks[row] = torch.where(valid, masks[q], 0)
        if ref_masks is not None:
            return ref_out, ref_masks
        return ref_out

    def is_valid(
        self,
        topk_indices: torch.Tensor,
        request_indices: torch.Tensor,
        batch_rows: torch.Tensor,
        active_request_count: torch.Tensor,
        unit_lengths: torch.Tensor,
        history_lengths: torch.Tensor,
        out: torch.Tensor,
        *,
        unit_tokens: int,
        masks: torch.Tensor | None = None,
        masks_out: torch.Tensor | None = None,
    ) -> None:
        dev = out.device
        for t, name, ndim in (
            (topk_indices, "topk_indices", 2),
            (request_indices, "request_indices", 1),
            (batch_rows, "batch_rows", 1),
            (active_request_count, "active_request_count", 1),
            (unit_lengths, "unit_lengths", 1),
            (history_lengths, "history_lengths", 1),
            (out, "out", 2),
        ):
            if t.dtype != torch.int32 or t.ndim != ndim or t.device != dev:
                raise ValueError(f"{name} must be a {ndim}D int32 tensor on {dev}")
        if (masks is None) != (masks_out is None):
            raise ValueError("masks and masks_out must be given together")
        if masks is not None and masks_out is not None:
            if masks.shape != topk_indices.shape or masks_out.shape != out.shape:
                raise ValueError("masks and masks_out must match topk_indices and out shapes")
        if unit_tokens <= 0:
            raise ValueError("unit_tokens must be positive")
        num_rows, width = out.shape
        num_queries, topk = topk_indices.shape
        if topk != width:
            raise ValueError("top-k width must match out width")
        if request_indices.shape != (num_queries,) or active_request_count.shape != (1,):
            raise ValueError("request_indices must be [Q] and active_request_count must be [1]")
        if history_lengths.shape != (num_rows,) or batch_rows.shape != (num_rows,):
            raise ValueError("history_lengths and batch_rows must cover num_rows")
        if not num_queries <= unit_lengths.numel() <= num_rows:
            raise ValueError("query and unit-length rows must fit num_rows")


fused_remap_verify_slots_group = FusedRemapVerifySlotsGroup()
fused_select_sparse_history_units = FusedSelectSparseHistoryUnits()

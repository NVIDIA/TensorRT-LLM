# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 routing on SM107: ``noaux_tc`` top-16 written into the caller's rows (no sort)."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.moe.kernels.adaptive_route_host import slots_of as _slots_of

from ....ops.moe._rubin_moe_common import NUM_EXPERTS, TOP_K, noaux_topk

if IS_CUTLASS_DSL_AVAILABLE:
    from ....kernels.moe.rubin_route_tail import run_k3_route_tail as _cluster
    from ....kernels.moe.rubin_route_tail import run_k3_route_wide as _wide

#: Rows one cluster routes; the multi-CTA grid takes up to ``MAX_M``.
CLUSTER_MAX_M = 256
MAX_M = 2048


def _cell(why: str, rows: int, out_rows: int, **spec) -> Cell:
    return Cell(why=why, spec=dict(rows=rows, out_rows=out_rows, **spec))


class RubinRouteTopkOut(OpWrapper):
    """``noaux_tc_op``'s top-16 of FP32 router logits, written into rows ``[0, M)`` of the caller's
    ``topk_ids`` (int32) and ``topk_weights`` (FP32), each ``[>= M, 16]`` and dense.

    The experts in ``noaux_tc_op``'s order and its weights, bit for bit (one expert group): the
    family's routing tail without its sort, one cluster up to 256 rows, the multi-CTA grid up to
    2048. With ``slot_map``, ``topk_ids`` receives adaptive EPLB slot ids and the live rows' picks
    and forward count are added to ``slot_map.stats`` and ``slot_map.forwards``; without it nothing
    else is written. One launch on the current stream; returns nothing.

    Up to 256 rows the kernel picks the candidates on ``tanh.approx`` scores first; that does not
    change the result.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        _cell("DEP16 generation b12 k7: 96 rows into bucket 128's rows", 96, 128),
        _cell("one row", 1, 32),
        _cell("the largest one-cluster launch: 256 rows", 256, 256),
        _cell("the first multi-CTA row count: 257 rows", 257, 384),
        _cell("generation with context rows: 1024 rows on the multi-CTA grid", 1024, 1024),
        _cell("a scale other than 1: the FP64 renormalization", 32, 64, scale=2.5),
        _cell("tied scores: ties go to the lower expert", 16, 32, mode="ties"),
        _cell(
            "DEP16 adaptive EPLB on the cluster kernel: 96 rows mapped to replica slots",
            96,
            128,
            slot_map=True,
        ),
        _cell(
            "DEP16 adaptive EPLB on the multi-CTA grid: 257 rows mapped to replica slots",
            257,
            384,
            slot_map=True,
        ),
    )

    note = """
    Logits are FP32 ``[M, 896]`` and the bias FP32 ``[896]``, dense and 16-byte aligned on one
    device, ``1 <= M <= 2048``; the launcher checks none of it (``is_valid`` does). Without
    ``slot_map`` the kernels keep no state between launches (the multi-CTA grid without its sort
    uses no workspace), and with ``slot_map`` each launch or graph replay updates
    ``slot_map.stats`` and ``slot_map.forwards`` under ``slot_map.stats_enabled``, so a captured
    CUDA graph replays them as is. Under PDL the logits are read after ``griddepcontrol.wait``.
    """

    def __call__(
        self,
        logits: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        routed_scaling_factor: float,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        slot_map: Optional[object] = None,
    ) -> None:
        """``slot_map`` (``adaptive_eplb.RouteSlotMap``): write slot ids through that adaptive
        EPLB route and count the live rows' picks into its statistics."""
        args = (logits, e_score_correction_bias, routed_scaling_factor, topk_ids, topk_weights)
        if logits.shape[0] <= CLUSTER_MAX_M:
            _cluster(*args, None, 0, NUM_EXPERTS, slot_map=slot_map)
        else:
            _wide(*args, slot_map=slot_map)

    def reference(
        self,
        logits: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        routed_scaling_factor: float,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        slot_map: Optional[object] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(ids int32 [M, 16], weights FP32 [M, 16])``: ``noaux_topk``, mapped to slot ids
        through ``slot_map`` when given (the dispatch router's slot pick). ``topk_ids``,
        ``topk_weights`` and ``slot_map``'s statistics operands are not read."""
        ids, weights = noaux_topk(logits, e_score_correction_bias, routed_scaling_factor)
        if slot_map is not None:
            ids = _slots_of(
                ids, int(slot_map.ep_rank), slot_map.tables, NUM_EXPERTS, int(slot_map.num_slots)
            )
        return ids, weights

    def is_valid(
        self,
        logits: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        routed_scaling_factor: float,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        slot_map: Optional[object] = None,
    ) -> None:
        """The launchers take raw pointers: a mistyped, strided, misaligned or short operand, or a
        row count they do not serve, is read or written silently wrong."""
        m = logits.shape[0] if logits.dim() == 2 else -1
        assert 1 <= m <= MAX_M and logits.shape[1] == NUM_EXPERTS, (
            f"logits must be [1 <= M <= {MAX_M}, {NUM_EXPERTS}], got {tuple(logits.shape)}"
        )
        assert logits.dtype == e_score_correction_bias.dtype == torch.float32, "FP32 operands"
        assert e_score_correction_bias.numel() == NUM_EXPERTS, "one bias per expert"
        assert topk_ids.dtype == torch.int32 and topk_weights.dtype == torch.float32
        for name, t in (("topk_ids", topk_ids), ("topk_weights", topk_weights)):
            assert t.dim() == 2 and t.shape[0] >= m and t.shape[1] == TOP_K, (
                f"{name} must hold [{m}, {TOP_K}], got {tuple(t.shape)}"
            )
        for name, t in (("logits", logits), ("e_score_correction_bias", e_score_correction_bias),
                        ("topk_ids", topk_ids), ("topk_weights", topk_weights)):  # fmt: skip
            assert t.is_contiguous() and t.data_ptr() % 16 == 0, (
                f"{name} must be dense and 16-byte aligned"
            )
            assert t.device == logits.device, f"{name} is on another device"
        if slot_map is not None:
            s = int(slot_map.num_slots)
            assert s >= NUM_EXPERTS, f"num_slots={s} must be at least {NUM_EXPERTS}"
            for name, t, dtype, length in (
                ("tables", slot_map.tables, torch.int32, 2 * NUM_EXPERTS + 2 * s),
                ("stats", slot_map.stats, torch.float32, NUM_EXPERTS),
                ("forwards", slot_map.forwards, torch.int64, 1),
                ("stats_enabled", slot_map.stats_enabled, torch.int32, 1),
                ("live_word", slot_map.live_word, torch.int32, 1),
            ):
                assert t.dtype == dtype and t.numel() == length and t.is_contiguous(), (
                    f"slot_map.{name} must be contiguous {dtype} [{length}]"
                )
                assert t.device == logits.device, f"slot_map.{name} is on another device"


rubin_route_topk_out = RubinRouteTopkOut()

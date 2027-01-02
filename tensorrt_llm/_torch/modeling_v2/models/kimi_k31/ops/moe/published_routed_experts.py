# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 routed experts that publish into the one-kernel MoE tail, for decode steps of up to 8 rows.

On a step of up to ``WAVE_MAX_NUM_TOKENS`` rows, the routed experts run as one CuTe DSL W4A8 launch
(``k31_w4a8_moe_fc12``: FC1 and FC2). Its epilogue does the top-16 weighted sum and multicasts this rank's
latent fragment into the one-kernel tail of a ``wave=True`` ``KimiK3LatentMoETail`` (``moe_tail_wave``). The
tail call of the step then takes the ``PublishedRoutedOutput`` that :data:`k31_published_routed_experts`
returns. The shared-expert partial of such a step goes to the tail first, through
:data:`k31_latent_moe_tail_push_shared`.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.moe.moe_tail_latent import WAVE_MAX_NUM_TOKENS
from ...kernels.moe.moe_tail_routed_output import PublishedRoutedOutput
from .w4a8_moe_cute import k31_w4a8_moe_cute

#: Rows per token tile of the publishing experts, and their pipeline stages.
PUBLISHED_TILE = 8
_PUBLISHED_STAGES = 16
TOP_K = 16
LATENT = 3584

#: The (row count, prerouted) pairs whose publishing launch ran once outside capture (so that a capture can
#: record it), and the buffers of the publishing experts per device and shape.
_PUBLISHED: dict = {"ready": set(), "buffers": {}}


def published_serves(tail: object, m: int, prerouted: bool = False) -> bool:
    """Whether an ``m``-row step runs :data:`k31_published_routed_experts` into ``tail``, with the MoE front's
    tables (``prerouted``) or its own.

    Under CUDA-graph capture, only calls that already launched outside capture qualify.
    """
    publish_dest = getattr(tail, "publish_dest", None)
    if publish_dest is None or not 1 <= m <= WAVE_MAX_NUM_TOKENS or publish_dest(m) is None:
        return False
    if torch.cuda.is_current_stream_capturing():
        return (m, bool(prerouted)) in _PUBLISHED["ready"]
    return True


def _published_buffers(device: torch.device, inter: int, tiles: int) -> dict:
    """The buffers of the publishing experts on ``device`` for ``tiles`` token tiles."""
    key = (device.index, inter, tiles)
    buffers = _PUBLISHED["buffers"].get(key)
    if buffers is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "k31_published_routed_experts: allocate the buffers outside CUDA-graph capture"
            )
        from ...kernels.moe import k31_w4a8_moe_gemm

        rows = tiles * PUBLISHED_TILE
        y = torch.empty(rows, LATENT, dtype=torch.bfloat16, device=device)
        # The epilogue polls the FC2 rows of y: an unwritten word holds the sentinel.
        y.view(torch.int32).fill_(-0x80000000)
        buffers = dict(
            h=torch.empty(rows, inter, dtype=torch.float8_e4m3fn, device=device),
            h_sf=torch.empty(rows, inter // 32, dtype=torch.uint8, device=device),
            y=y,
            workspace=torch.zeros(
                k31_w4a8_moe_gemm.workspace_bytes(tiles, inter, LATENT, PUBLISHED_TILE),
                dtype=torch.uint8,
                device=device,
            ),
        )
        _PUBLISHED["buffers"][key] = buffers
    return buffers


class K31PublishedRoutedExperts(OpWrapper):
    """One rank's routed experts of an ``M <= 8`` row decode step, published into the one-kernel MoE tail.

    The inputs are those of :data:`k31_w4a8_moe_cute`: the MXFP8 input ``[M, 3584]`` and its scales, the top-16
    ``topk_ids`` int32 and ``topk_weights`` BF16 ``[M, 16]``, and the rank's MXFP4 experts in the runner layout.
    ``tail`` is a ``wave=True`` ``KimiK3LatentMoETail`` whose ``publish_dest(M)`` is not None. ``prerouted``
    (optional) is the runner-sort layout of the local experts in tiles of 8 rows, as the MoE front writes it
    (``moe_front_runner_sort``). Without it, the op launches ``k31_w4a8_route.route_tables``.

    One launch does FC1, SiTU, the MXFP8 requant and FC2. Its epilogue forms this rank's top-16 weighted sum
    and multicasts the latent fragment into ``tail``. Returns the ``PublishedRoutedOutput`` that the step's tail
    call takes. The observable result is the fragment: :meth:`reference` gives it as this rank's routed
    partial ``[M, 3584]``, which the tail reduces over the ranks.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = tuple(
        Cell(
            why=f"helix8 decode (MoE TP8 x EP1, 896 x 384 experts): {rows} rows{why}",
            spec=dict(world=8, rows=rows, local=896, inter=384, prerouted=prerouted),
        )
        for rows, prerouted, why in (
            (1, False, ", own routing tables"),
            (6, True, " (one request at draft length 5), the front's tables"),
            (6, False, " (one request at draft length 5), own routing tables"),
            (8, True, ", the front's tables"),
        )
    )
    note = """
    TP 8 on SM103 only: the one-kernel tail it publishes into is built for 8 ranks. The fragment is the
    bits of `k31_w4a8_moe_cute` with `finalize=True` on the same inputs (the same FC1, requant, FC2 and FP32
    slot-order sum, one BF16 rounding). Every rank of the group must call it, then the tail, for the same
    steps. Its buffers are allocated on the first call of a shape, outside CUDA-graph capture; a capture
    records only the row counts that `published_serves` admits.
    """

    def __call__(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        local_expert_offset: int,
        local_num_experts: int,
        tail,
        prerouted: Optional[Sequence[torch.Tensor]] = None,
        gate_cap: float = 4.0,
        linear_cap: float = 25.0,
    ) -> PublishedRoutedOutput:
        from ...kernels.moe import k31_w4a8_moe_fc12, k31_w4a8_route

        m = topk_weights.shape[0]
        dest = tail.publish_dest(m)
        if dest is None:
            raise ValueError(f"k31_published_routed_experts: the tail does not take {m} rows")
        if prerouted is not None:
            e2p, p2t, _total, t2e, t2l, num_tiles = prerouted
        else:
            max_rows = max(k31_w4a8_route.MAX_ROWS, WAVE_MAX_NUM_TOKENS)
            e2p, p2t, t2e, t2l, num_tiles = k31_w4a8_route.route_tables(
                topk_ids, local_expert_offset, local_num_experts, max_rows
            )
        inter = gemm1_weights.shape[1] // 2
        buffers = _published_buffers(hidden_states.device, inter, t2e.shape[0])
        e2p = e2p.view(m, TOP_K)
        k31_w4a8_moe_fc12.run_w4a8_moe_fc12(
            gemm1_weights, gemm1_weights_scale, gemm2_weights, gemm2_weights_scale,
            hidden_states, hidden_states_scale.view(m, -1), buffers["h"], buffers["h_sf"], buffers["y"],
            t2e, t2l, p2t, num_tiles, buffers["workspace"],
            publish=dict(dest, e2p=e2p, weights=topk_weights, rows=m),
            n_tile=PUBLISHED_TILE, max_tiles=t2e.shape[0], gate_cap=gate_cap, linear_cap=linear_cap,
            max_stages=_PUBLISHED_STAGES,
        )  # fmt: skip
        if not torch.cuda.is_current_stream_capturing():
            _PUBLISHED["ready"].add((m, prerouted is not None))
        return PublishedRoutedOutput(buffers["y"], topk_weights, e2p)

    def reference(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        local_expert_offset: int,
        local_num_experts: int,
        tail=None,
        prerouted: Optional[Sequence[torch.Tensor]] = None,
        gate_cap: float = 4.0,
        linear_cap: float = 25.0,
    ) -> torch.Tensor:
        """The latent fragment this rank publishes: its routed partial ``[M, 3584]`` BF16, as
        :meth:`K31W4A8MoeCute.reference` with ``finalize=True`` computes it (``tail`` and ``prerouted`` are
        ignored: the tile order only changes where a pick's row lives)."""
        return k31_w4a8_moe_cute.reference(
            hidden_states,
            hidden_states_scale,
            topk_ids,
            topk_weights,
            gemm1_weights,
            gemm1_weights_scale,
            gemm2_weights,
            gemm2_weights_scale,
            local_expert_offset,
            local_num_experts,
            PUBLISHED_TILE,
            torch.empty(0, dtype=torch.uint8, device=hidden_states.device),
            finalize=True,
            gate_cap=gate_cap,
            linear_cap=linear_cap,
        )

    def is_valid(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        local_expert_offset: int,
        local_num_experts: int,
        tail,
        prerouted: Optional[Sequence[torch.Tensor]] = None,
        gate_cap: float = 4.0,
        linear_cap: float = 25.0,
    ) -> None:
        m = topk_weights.shape[0]
        assert 1 <= m <= WAVE_MAX_NUM_TOKENS, f"rows must be in [1, {WAVE_MAX_NUM_TOKENS}]"
        assert tail.publish_dest(m) is not None, (
            "the tail must be built with wave=True for these rows"
        )
        assert hidden_states.dtype == torch.float8_e4m3fn and tuple(hidden_states.shape) == (
            m,
            LATENT,
        ), "MXFP8 input [M, 3584]"
        assert topk_ids.dtype == torch.int32 and tuple(topk_ids.shape) == (m, TOP_K), (
            "int32 ids [M, 16]"
        )
        assert topk_weights.dtype == torch.bfloat16 and topk_weights.is_contiguous(), (
            "contiguous BF16 weights [M, 16]"
        )
        assert gemm1_weights.shape[0] == local_num_experts, "the rank's local experts"
        assert 2 * gemm1_weights.shape[2] == LATENT, "experts of input width 3584"
        if prerouted is not None:
            assert prerouted[0].numel() == m * TOP_K, "prerouted e2p holds one entry per pick"
            assert prerouted[3].shape[0] >= m * TOP_K, "prerouted tables hold a tile per pick"


k31_published_routed_experts = K31PublishedRoutedExperts()


__all__ = [
    "K31PublishedRoutedExperts",
    "PUBLISHED_TILE",
    "k31_published_routed_experts",
    "published_serves",
]

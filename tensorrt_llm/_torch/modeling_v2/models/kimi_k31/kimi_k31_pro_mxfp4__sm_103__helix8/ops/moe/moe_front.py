# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 sharded MoE front (router + latent_down + top-16 + MXFP8, optional shared gate_up + SiTU)
through the family's ``moe_front`` kernel.

This file started as a copy of the ``tep`` target's ``ops/moe/moe_front.py`` and is kept separate from it: here the
``reference`` is plain PyTorch (the router GEMM, the top-16 and the MXFP8 quantization, checked against the native
op) where the ``tep`` reference runs the native router-GEMM and quantization ops, and the runner sort is an op of its
own (``MoeFrontRunnerSort``, with its own ``CELLS`` and a reference) where the ``tep`` copy has a plain function.
The kernel call itself is the same.
"""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

if IS_CUTLASS_DSL_AVAILABLE:
    from ....kernels.moe import moe_front as _front
else:  # pragma: no cover - the op is SM10x + CuTe DSL only
    _front = None

#: Model hidden size and experts the kernel is built for (Kimi K3.1).
HIDDEN = 7168
NUM_EXPERTS = 896
#: Rows of one front call (the head), and rows up to which it also computes the shared columns.
MAX_ROWS = 32
SHARED_MAX_ROWS = 16
#: Kimi K3.1 shared experts: 2 x 3072 intermediate columns (gate and up each), SiTU soft-caps.
SHARED_INTERMEDIATE = 6144


def _cell(world: int, rows: int, why: str, shared: bool = False) -> Cell:
    return Cell(
        why=why,
        spec=dict(
            world=world,
            rows=rows,
            shared_cols=SHARED_INTERMEDIATE // world if shared else 0,
            scale=2.5,
        ),
    )


#: Experts one token routes to, and the MXFP8 group width / largest finite E4M3 value of the quantization.
TOP_K = 16
_MX_GROUP = 32
_E4M3_MAX = 448.0


def _route_top16(
    logits: torch.Tensor, bias: torch.Tensor, routed_scaling_factor: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """The routing of ``kimi_k3_noaux_tc_mxfp8_quant`` in plain PyTorch: ``(ids int32 [M, 16], weights bf16
    [M, 16])`` from the FP32 router ``logits`` [M, 896]. The experts are the 16 largest ``sigmoid(logit) + bias``
    (no expert groups); a weight is the expert's sigmoid score over the sum of the 16 scores, scaled by
    ``routed_scaling_factor``."""
    scores = torch.sigmoid(logits)
    ids = torch.topk(scores + bias, TOP_K, dim=-1).indices
    picked = scores.gather(1, ids)
    weights = picked * routed_scaling_factor / (picked.sum(dim=-1, keepdim=True) + 1e-20)
    return ids.to(torch.int32), weights.to(torch.bfloat16)


def _quantize_mxfp8(latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """MXFP8 of the BF16 ``latent`` [M, 3584] in plain PyTorch, as the quantization of
    ``kimi_k3_noaux_tc_mxfp8_quant`` does it: groups of 32 along the row, each with an E8M0 scale (a power of two,
    rounded up from the group's largest magnitude / 448) and the elements divided by it, to E4M3.
    Returns ``(x_fp8 e4m3 [M, 3584], x_sf uint8 [M, 112])``."""
    rows, cols = latent.shape
    groups = latent.float().reshape(rows, cols // _MX_GROUP, _MX_GROUP)
    wanted = groups.abs().amax(dim=-1) / _E4M3_MAX
    # ceil(log2(wanted)) without a log: wanted = mantissa * 2^exponent with mantissa in [0.5, 1).
    mantissa, exponent = torch.frexp(wanted)
    ceil_log2 = torch.where(mantissa == 0.5, exponent - 1, exponent)
    # An all-zero group has scale byte 0, as the kernel writes it (frexp(0) gives exponent 0).
    biased = torch.where(wanted == 0, torch.zeros_like(ceil_log2), (ceil_log2 + 127).clamp(0, 254))
    scale = torch.exp2((biased - 127).float())
    quantized = (groups / scale.unsqueeze(-1)).clamp(-_E4M3_MAX, _E4M3_MAX)
    return quantized.to(torch.float8_e4m3fn).reshape(rows, cols), biased.to(torch.uint8)


class MoeFront(OpWrapper):
    """The MoE input's routing and routed-expert input, computed tensor-parallel on one kernel.

    Every rank of the attention-TP group holds the same ``x [M, 7168]`` BF16. Rank ``r`` of ``W``
    multiplies it by its 1/W slice of the BF16 latent_down weight (3584 / W rows) and of the BF16
    router weight (896 / W rows) -- ``front_weight`` packs both, plus optionally this rank's shared
    gate_up rows, into ``front_weight`` -- multicasts the slices into ``workspace`` (an MNNVL
    multicast buffer of the TP group) and, per token, takes the top-16 of the gathered FP32 logits
    and MXFP8-quantizes the gathered (BF16-rounded) latent.

    Returns ``(topk_ids int32 [M, 16], topk_weights bf16 [M, 16], x_fp8 e4m3 [M, 3584],
    x_sf uint8 [M, 112], shared_act bf16 [M, shared_cols] or None)``: the tuple the TRTLLM-Gen MXFP4 x
    MXFP8 runner takes as a precomputed routing (``kimi_k3_noaux_tc_mxfp8_quant``'s outputs, linear
    scale layout; the ``routed`` tuple the routed experts take), and with ``shared_cols`` the shared
    expert's ``SiTU(gate) * SiTU_lin(up)`` of this rank's TP shard of the shared gate_up. Identical bytes on every rank.

    Not bitwise against the replicated path: the logits and the latent are FP32 sums over K in
    another order (split over ranks and eight K slices), so an MXFP8 byte can be one step apart
    where the BF16 latent rounds the other way, and a top-16 can flip on a near-tie of the biased
    scores. Given the same logits and latent the selection and the weights are the TRTLLM-Gen runner's
    in-kernel routing (what the target runs at attention TP), bit for bit -- not the fused C++ op's,
    whose FP64-rounded weights differ from the runner's in about 1 of 10^5 -- and the quantization is
    ``kimi_k3_noaux_tc_mxfp8_quant``'s.
    """

    ARCHS = frozenset({Arch.SM_103})

    # One GB300 tray is four GPUs, so the driven cells are W = 4; the deployed widths (16, 32) use
    # the same kernel with smaller head slices.
    CELLS: tuple[Cell, ...] = (
        _cell(4, 1, "one decode row"),
        _cell(4, 6, "TEP16 low-latency verify shape: one request x 6 rows"),
        _cell(4, 8, "TEP32 B1 verify (8 rows): the 8-slot launch"),
        _cell(4, 14, "TEP16 mid verify (~2.3 requests x 6 rows): a 16-slot launch"),
        _cell(4, 24, "TEP16 B4 verify (24 rows): two token halves in one launch"),
        _cell(4, 32, "the front's row limit (two halves of 16 slots)"),
        _cell(4, 8, "TEP32 B1 with the shared expert's gate_up + SiTU", shared=True),
        _cell(4, 16, "the shared columns' row limit", shared=True),
    )

    note = """
    Collective: every rank of the TP group calls it with the same x, in the same order, with the
    workspace of that group (``front_workspace``, created once per mapping outside CUDA-graph
    capture: it allocates the MNNVL multicast buffer and synchronizes the ranks). Each call
    alternates between the workspace's two buffers. The kernel compiles once per (row count
    bucket, shared columns, soft-caps) and must have run once per configuration before a CUDA graph
    captures it (``is_compiled``). Launched with PDL unless TRTLLM_ENABLE_PDL=0; its GEMV CTAs
    trigger the dependent grid (the routed experts' FC1) early.

    Rows: 1..32 (one launch per 32 rows, 8 or 16 MMA token slots, up to two token halves), shared
    columns up to 16 rows, TP worlds 4 / 8 / 16 / 32 (``supported``). The helix8 ModelCore runs it at TP 8,
    with 768 shared columns at steps of up to 8 rows. The TEP ModelCore also runs it at TP 16 / 32.
    Shared columns must be a multiple of 64 (6144 / W: 1536 at W = 4, 768 at 8, 384 at 16, 192 at 32).
    """

    def __call__(
        self,
        x: torch.Tensor,
        front_weight: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        routed_scaling_factor: float,
        workspace: dict,
        shared_cols: int,
        gate_cap: float,
        linear_cap: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        ids, weights, x_fp8, x_sf, shared, _ = _front.run_moe_front(
            x,
            front_weight,
            e_score_correction_bias,
            float(routed_scaling_factor),
            workspace,
            shared_cols=shared_cols,
            gate_cap=float(gate_cap),
            linear_cap=float(linear_cap),
        )
        return ids, weights, x_fp8, x_sf, shared

    def reference(
        self,
        x: torch.Tensor,
        latent_down_weight: torch.Tensor,
        router_weight: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        routed_scaling_factor: float,
        shared_gate_up_shard: Optional[torch.Tensor],
        gate_cap: float,
        linear_cap: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """A plain-PyTorch computation of the same, on every rank.

        The documented collective exception to mirroring ``__call__``: it takes the unsharded
        weights instead of this rank's packed slice and no workspace. The FP32 router logits and the latent_down
        projection (rounded to BF16) are FP32 matmuls of the BF16 operands, the routing is :func:`_route_top16` and
        the quantization :func:`_quantize_mxfp8`; with ``shared_gate_up_shard`` (this rank's ``[2 I, 7168]`` gate
        rows then up rows) the SiTU of its product, FP32 math rounded to BF16. The kernel sums over K in another
        order (split over ranks and eight K slices), so compare it within the tolerances in the class docstring.
        """
        with true_fp32_matmul():
            xf = x.float()
            logits = xf @ router_weight.float().t()
            latent = (xf @ latent_down_weight.float().t()).to(torch.bfloat16)
        ids, weights = _route_top16(logits, e_score_correction_bias, float(routed_scaling_factor))
        x_fp8, x_sf = _quantize_mxfp8(latent)
        shared = None
        if shared_gate_up_shard is not None:
            with true_fp32_matmul():
                gu = (xf @ shared_gate_up_shard.float().t()).to(torch.bfloat16).float()
            inter = gu.shape[1] // 2
            gate, up = gu[:, :inter], gu[:, inter:]
            g = gate_cap * torch.tanh(gate / gate_cap) * torch.sigmoid(gate)
            u = linear_cap * torch.tanh(up / linear_cap)
            shared = (g * u).to(torch.bfloat16)
        return ids, weights, x_fp8, x_sf, shared

    def is_valid(
        self,
        x: torch.Tensor,
        front_weight: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        routed_scaling_factor: float,
        workspace: dict,
        shared_cols: int,
        gate_cap: float,
        linear_cap: float,
    ) -> None:
        world = workspace["world"]
        assert x.dim() == 2 and x.shape[1] == HIDDEN and x.dtype == torch.bfloat16, (
            f"x must be BF16 [M, {HIDDEN}]"
        )
        assert 1 <= x.shape[0] <= MAX_ROWS, f"1 <= M <= {MAX_ROWS}"
        assert shared_cols == 0 or x.shape[0] <= SHARED_MAX_ROWS, (
            f"the shared columns serve at most {SHARED_MAX_ROWS} rows"
        )
        assert e_score_correction_bias.dtype == torch.float32 and (
            e_score_correction_bias.numel() == NUM_EXPERTS
        ), f"the bias must be FP32 [{NUM_EXPERTS}]"
        head = _front.head_tiles(world) * _front.CTA_M
        assert front_weight.dtype == torch.bfloat16 and front_weight.shape[1] == HIDDEN, (
            "front_weight must be the BF16 weight front_weight() packs"
        )
        assert front_weight.shape[0] >= head + 2 * shared_cols, (
            "front_weight lacks the shared gate_up rows this call reads"
        )
        assert supported(world, shared_cols, x.device), (
            f"world {world} with {shared_cols} shared columns does not fit the kernel's geometry"
        )


def supported(world: int, shared_cols: int, device: torch.device) -> bool:
    """Whether the kernel serves this TP world and shared-column count on ``device``."""
    if _front is None:
        return False
    return _front.weight_supported(world, shared_cols, HIDDEN, device)


def front_workspace(mapping) -> dict:
    """The TP group's head workspace (MNNVL multicast), created on first use per mapping.

    Collective: every rank of ``mapping``'s TP group calls it at the same point, outside CUDA-graph
    capture."""
    return _front.head_workspace(mapping)


def front_weight(
    latent_down_weight: torch.Tensor,
    router_weight: torch.Tensor,
    rank: int,
    world: int,
    shared_gate_up_shard: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """This rank's packed front weight from the unsharded BF16 latent_down ``[3584, 7168]`` and router
    ``[896, 7168]`` weights (and this rank's shared gate_up shard ``[2 I, 7168]``: gate rows, then up
    rows). Build it once after weight loading (~5 MB per layer at W = 16 without the shared rows)."""
    head = _front.head_weight(latent_down_weight, router_weight.to(torch.bfloat16), rank, world)
    return _front.front_weight(head, shared_gate_up_shard)


def is_compiled(
    num_tokens: int,
    world: int,
    shared_cols: int,
    device: torch.device,
    gate_cap: float,
    linear_cap: float,
    runner_sort: bool = False,
) -> bool:
    """Whether every launch of a ``num_tokens``-row call (with ``runner_sort``: of
    :func:`moe_front_runner_sort`) is compiled (a CUDA graph may capture it)."""
    return _front.is_compiled(
        num_tokens,
        HIDDEN,
        world,
        shared_cols,
        device,
        gate_cap=gate_cap,
        linear_cap=linear_cap,
        do_sort=runner_sort,
    )


def runner_sort_fits(num_tokens: int, local_num_experts: int, tile: int) -> bool:
    """Whether :func:`moe_front_runner_sort` serves ``num_tokens`` rows over ``local_num_experts`` local experts
    with token tiles of ``tile`` rows."""
    return _front is not None and _front.runner_sort_fits(num_tokens, local_num_experts, tile)


def sort_reference(
    ids: torch.Tensor, local_expert_offset: int, local_num_experts: int, tile: int
) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor, torch.Tensor, int]:
    """The TRTLLM-Gen runner's routing of one rank's local experts, in plain PyTorch, from the top-16 ``ids``
    ``[M, 16]`` (int32) a front call returned: ``(expanded_idx_to_permuted_idx [M * 16], permuted_idx_to_token_idx
    [num_tiles * tile], total_num_padded_tokens, tile_idx_to_expert_idx [num_tiles], tile_idx_to_mn_limit
    [num_tiles], num_tiles)``.

    A routed row (``token * 16 + k``, the expanded index) whose expert lies in ``[local_expert_offset,
    local_expert_offset + local_num_experts)`` goes to its local expert's slot: the expert's rows are in expanded
    order, each expert's block is padded to whole tiles of ``tile`` rows and the blocks follow in local expert order
    (an expert with no rows has no tile). The permuted index of a row is its block's start plus its position in the
    block; rows of other ranks' experts get -1 (the table is ``-1`` where a permuted slot holds no row)."""
    rows = ids.shape[0]
    local = ids.reshape(-1).long() - local_expert_offset
    expanded = torch.nonzero((local >= 0) & (local < local_num_experts)).flatten()
    expert = local[expanded]
    counts = torch.bincount(expert, minlength=local_num_experts)[:local_num_experts]
    tiles = (counts + tile - 1) // tile
    start = (torch.cumsum(tiles, 0) - tiles) * tile
    num_tiles = int(tiles.sum())
    order = torch.argsort(expert * (rows * TOP_K) + expanded)
    expanded_sorted, expert_sorted = expanded[order], expert[order]
    position = torch.arange(expanded_sorted.numel(), device=ids.device)
    permuted = start[expert_sorted] + position - (torch.cumsum(counts, 0) - counts)[expert_sorted]
    to_permuted = torch.full((rows * TOP_K,), -1, dtype=torch.int32, device=ids.device)
    to_permuted[expanded_sorted] = permuted.int()
    to_token = torch.full((num_tiles * tile,), -1, dtype=torch.int32, device=ids.device)
    to_token[permuted] = (expanded_sorted // TOP_K).int()
    tile_expert = torch.repeat_interleave(torch.arange(local_num_experts, device=ids.device), tiles)
    tile_limit = torch.minimum(
        (torch.arange(num_tiles, device=ids.device) + 1) * tile,
        start[tile_expert] + counts[tile_expert],
    )
    return (
        to_permuted,
        to_token,
        num_tiles * tile,
        tile_expert.int(),
        tile_limit.int(),
        num_tiles,
    )


def _sort_cell(
    rows: int,
    why: str,
    tile: int,
    offset: int,
    local: int,
    shared: bool = False,
    hot: Optional[int] = None,
) -> Cell:
    """A runner-sort cell. ``hot`` names an expert the test's routing bias makes every token pick, so that expert
    gets one row per token: with more rows than ``tile`` it takes a second and a third tile, which the random
    routing of a few rows never produces."""
    cell = _cell(4, rows, why, shared=shared)
    spec = dict(cell.spec, tile=tile, offset=offset, local=local)
    if hot is not None:
        spec["hot"] = hot
    return Cell(why=why, spec=spec)


class MoeFrontRunnerSort(OpWrapper):
    """:class:`MoeFront` that also writes the TRTLLM-Gen MXFP4 runner's routing of this rank's local experts.

    ``__call__`` returns ``(ids, weights, x_fp8, x_sf, shared, prerouted)``: ``moe_front``'s five outputs, bit for
    bit, and ``prerouted`` = ``[expanded_idx_to_permuted_idx, permuted_idx_to_token_idx, total_num_padded_tokens,
    tile_idx_to_expert_idx, tile_idx_to_mn_limit, num_non_exiting_tiles]`` for token tiles of ``tile`` rows over
    the ``local_num_experts`` experts from ``local_expert_offset`` (the layout ``k31_w4a8_moe_cute`` takes as
    ``prerouted``: the decoder's fold path at 6..32 rows consumes it directly, so a wrong slot sends a routed row
    to the wrong local expert).

    ``reference`` is :meth:`MoeFront.reference`'s five outputs and ``None`` for ``prerouted``: the tables follow the
    order of the experts in each row of the kernel's ``ids`` (a top-16 whose order may differ from the reference's),
    so they are gated by :func:`sort_reference` on the ``ids`` of the call itself, at every cell's offset.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        _sort_cell(1, "one decode row, all experts local, tile 8", tile=8, offset=0, local=896),
        _sort_cell(
            6, "one request x 6 rows, all experts local, tile 8", tile=8, offset=0, local=896
        ),
        _sort_cell(
            24, "TEP16 B4 verify (24 rows), MoE TP8 x EP1: tile 16", tile=16, offset=0, local=896
        ),
        _sort_cell(
            6,
            "MoE TP4 x EP2: the second rank's 448 local experts (nonzero offset)",
            tile=8,
            offset=448,
            local=448,
        ),
        _sort_cell(
            24,
            "MoE TP2 x EP4: the third rank's 224 local experts (nonzero offset)",
            tile=16,
            offset=448,
            local=224,
        ),
        _sort_cell(
            32,
            "the front's row limit, the last rank of EP8: 112 experts from 784",
            tile=16,
            offset=784,
            local=112,
        ),
        _sort_cell(
            24,
            "tile 8, one local expert takes every row: three tiles, nonzero offset",
            tile=8,
            offset=784,
            local=112,
            hot=790,
        ),
        _sort_cell(
            24,
            "tile 8 over 9..32 rows, MoE TP8 x EP1: all 896 experts local",
            tile=8,
            offset=0,
            local=896,
        ),
        _sort_cell(
            32,
            "tile 8 at the row limit, MoE TP4 x EP2: the second rank's 448 experts (nonzero offset)",
            tile=8,
            offset=448,
            local=448,
        ),
        _sort_cell(
            16,
            "tile 8 over 16 rows, MoE TP2 x EP4: the fourth rank's 224 experts (nonzero offset)",
            tile=8,
            offset=672,
            local=224,
        ),
    )

    note = """
    The first five outputs are gated as ``MoeFront``'s; the tables by ``sort_reference`` on the call's own ids.
    ``tile`` is a token tile of the experts' GEMMs (``runner_sort_fits`` says whether the kernel serves a
    ``(rows, local_num_experts, tile)``); the experts sort themselves above its limits.
    """

    def __call__(
        self,
        x: torch.Tensor,
        front_weight: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        routed_scaling_factor: float,
        workspace: dict,
        shared_cols: int,
        gate_cap: float,
        linear_cap: float,
        tile: int,
        local_expert_offset: int,
        local_num_experts: int,
    ) -> tuple:
        return _front.run_moe_front(
            x,
            front_weight,
            e_score_correction_bias,
            float(routed_scaling_factor),
            workspace,
            shared_cols=shared_cols,
            gate_cap=float(gate_cap),
            linear_cap=float(linear_cap),
            sort=(int(tile), int(local_expert_offset), int(local_num_experts), NUM_EXPERTS),
        )

    def reference(
        self,
        x: torch.Tensor,
        latent_down_weight: torch.Tensor,
        router_weight: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        routed_scaling_factor: float,
        shared_gate_up_shard: Optional[torch.Tensor],
        gate_cap: float,
        linear_cap: float,
        tile: int,
        local_expert_offset: int,
        local_num_experts: int,
    ) -> tuple:
        """:meth:`MoeFront.reference`'s outputs and ``None`` for ``prerouted`` (see the class docstring); like it,
        it takes the unsharded weights instead of this rank's packed slice and no workspace."""
        return (
            *moe_front.reference(
                x,
                latent_down_weight,
                router_weight,
                e_score_correction_bias,
                routed_scaling_factor,
                shared_gate_up_shard,
                gate_cap,
                linear_cap,
            ),
            None,
        )

    def is_valid(
        self,
        x: torch.Tensor,
        front_weight: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        routed_scaling_factor: float,
        workspace: dict,
        shared_cols: int,
        gate_cap: float,
        linear_cap: float,
        tile: int,
        local_expert_offset: int,
        local_num_experts: int,
    ) -> None:
        moe_front.is_valid(
            x,
            front_weight,
            e_score_correction_bias,
            routed_scaling_factor,
            workspace,
            shared_cols,
            gate_cap,
            linear_cap,
        )
        assert (
            0 <= local_expert_offset and local_expert_offset + local_num_experts <= NUM_EXPERTS
        ), "the local experts must lie within the 896 routed experts"
        assert runner_sort_fits(x.shape[0], local_num_experts, tile), (
            f"the runner sort does not serve {x.shape[0]} rows over {local_num_experts} local experts "
            f"with tiles of {tile} rows"
        )


#: ``moe_front`` that also writes the runner's routing of this rank's local experts (:class:`MoeFrontRunnerSort`).
moe_front_runner_sort = MoeFrontRunnerSort()

moe_front = MoeFront()

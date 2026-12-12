# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 sharded MoE front (router + latent_down + top-16 + NVFP4 group-16, optional shared
gate_up + SiTU, optional runner sort) for SM103 NVFP4 TEP.

Kept separate from ``kimi_k31_pro_mxfp4__sm_103__tep/ops/moe/moe_front.py`` because it targets the
NVFP4 group-16 activation quantization and runner-sort contract (different weight/activation format).
"""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ....ops.moe.moe_prologue import separated_routing

if IS_CUTLASS_DSL_AVAILABLE:
    from ....kernels.moe import moe_front as _front
else:  # pragma: no cover - SM10x + CuTe DSL only
    _front = None

#: Model hidden size and experts the kernel is built for (Kimi K3.1).
HIDDEN = 7168
NUM_EXPERTS = 896
#: Rows of one front call (the head), and rows up to which it also computes the shared columns.
MAX_ROWS = 32
SHARED_MAX_ROWS = 16
#: Kimi K3.1 shared experts: 2 x 3072 intermediate columns (gate and up each), SiTU soft-caps.
SHARED_INTERMEDIATE = 6144


def _cell(world: int, rows: int, why: str, shared: bool = False, nvfp4_scale: float = 1.0) -> Cell:
    return Cell(
        why=why,
        spec=dict(
            world=world,
            rows=rows,
            shared_cols=SHARED_INTERMEDIATE // world if shared else 0,
            scale=1.0,
            nvfp4_scale=nvfp4_scale,
        ),
    )


class MoeFrontNvfp4(OpWrapper):
    """Sharded MoE front producing top-16 routing and NVFP4 (group-16) routed latent in one kernel.

    Every rank of the attention-TP group holds the same ``x [M, 7168]`` BF16, multiplies by its
    ``1 / W`` slice of the BF16 latent_down (``3584 / W`` rows) and router (``896 / W`` rows)
    weights, multicasts the slices through ``workspace``, selects top-16 with the TRTLLM-Gen
    runner's in-kernel routing arithmetic, and quantizes the gathered latent to NVFP4 packed E2M1
    ``[M, 1792]`` uint8 + linear E4M3FN scales ``[M, 224]`` uint8 (matching ``fp4_quantize``).
    With ``shared_cols > 0`` (at ``M <= 16``), it also produces ``SiTU(gate) * SiTU_lin(up)`` for
    this rank's shared-expert shard.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        _cell(4, 1, "one decode row (NVFP4 unit scale)"),
        _cell(4, 6, "TEP16 low-latency verify shape: 6 rows"),
        _cell(4, 8, "C1 verify (8 rows): 8-slot launch"),
        _cell(4, 14, "16-slot launch"),
        _cell(4, 24, "two token halves in one launch"),
        _cell(4, 32, "front row limit (two halves of 16 slots)"),
        _cell(4, 8, "non-unit global scale", nvfp4_scale=64.0),
        _cell(4, 8, "with shared gate_up + SiTU", shared=True),
        _cell(4, 16, "shared columns row limit", shared=True),
    )

    note = """
    Collective on the attention-TP group: every rank calls it in the same order with the group's
    MNNVL multicast workspace (``front_workspace``). Serves 1..32 rows (shared columns up to 16
    rows) for TP worlds 4, 8, 16, and 32. Must run once per configuration outside CUDA-graph
    capture (``is_compiled``) before capture.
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
        nvfp4_scale: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        ids, weights, x_q, x_sf, shared, _ = _front.run_moe_front(
            x,
            front_weight,
            e_score_correction_bias,
            float(routed_scaling_factor),
            workspace,
            shared_cols=shared_cols,
            gate_cap=float(gate_cap),
            linear_cap=float(linear_cap),
            nvfp4_scale=nvfp4_scale,
        )
        return ids, weights, x_q, x_sf, shared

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
        nvfp4_scale: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        trt = torch.ops.trtllm
        logits = trt.dsv3_router_gemm_op(x, router_weight.t(), None, torch.float32)
        latent = trt.dsv3_fused_a_gemm_op(x, latent_down_weight.t(), None, None)
        if nvfp4_scale is None:
            ids, weights, x_q, x_sf = trt.kimi_k3_noaux_tc_mxfp8_quant(
                logits, e_score_correction_bias, latent, float(routed_scaling_factor)
            )
        else:
            ids, weights = separated_routing(
                logits, e_score_correction_bias, routed_scaling_factor, False
            )
            x_q, x_sf = trt.fp4_quantize(latent, nvfp4_scale, 16, False, False)
            weights = weights.to(torch.bfloat16)
        shared = None
        if shared_gate_up_shard is not None:
            with true_fp32_matmul():
                gu = (x.float() @ shared_gate_up_shard.float().t()).to(torch.bfloat16).float()
            inter = gu.shape[1] // 2
            gate, up = gu[:, :inter], gu[:, inter:]
            g = gate_cap * torch.tanh(gate / gate_cap) * torch.sigmoid(gate)
            u = linear_cap * torch.tanh(up / linear_cap)
            shared = (g * u).to(torch.bfloat16)
        return ids, weights, x_q, x_sf.view(torch.uint8).reshape(x.shape[0], -1), shared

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
        nvfp4_scale: Optional[torch.Tensor] = None,
    ) -> None:
        if nvfp4_scale is not None:
            assert (
                nvfp4_scale.dtype == torch.float32
                and nvfp4_scale.numel() == 1
                and nvfp4_scale.device == x.device
            )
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
    """The TP group's head workspace (MNNVL multicast), created once per mapping outside capture."""
    return _front.head_workspace(mapping)


def front_weight(
    latent_down_weight: torch.Tensor,
    router_weight: torch.Tensor,
    rank: int,
    world: int,
    shared_gate_up_shard: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pack this rank's BF16 latent_down, router, and optional shared gate_up shard."""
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
    nvfp4: bool = True,
) -> bool:
    """Whether every launch for ``num_tokens`` rows is compiled and safe for CUDA-graph capture."""
    if _front is None:
        return False
    return _front.is_compiled(
        num_tokens,
        HIDDEN,
        world,
        shared_cols,
        device,
        gate_cap=gate_cap,
        linear_cap=linear_cap,
        do_sort=runner_sort,
        nvfp4=nvfp4,
    )


def runner_sort_fits(num_tokens: int, local_num_experts: int, tile: int) -> bool:
    """Whether :func:`moe_front_runner_sort` covers ``(num_tokens, local_num_experts, tile)``."""
    return _front is not None and _front.runner_sort_fits(num_tokens, local_num_experts, tile)


def head_fits_one_launch(num_tokens: int, workspace: dict, device: torch.device) -> bool:
    """Whether the head-only front can process all tokens in one resident grid."""
    if _front is None or device.type != "cuda":
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    rows_per_launch = _front._chunk_rows(workspace["world"], 0, HIDDEN, _front.DEFAULT_RING, index)
    return 1 <= num_tokens <= rows_per_launch


def moe_front_runner_sort(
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
    nvfp4_scale: Optional[torch.Tensor] = None,
    flat_prerouted: bool = True,
) -> tuple:
    """Run ``moe_front`` and fuse the runner sort for ``[local_expert_offset, +local_num_experts)``.

    With ``flat_prerouted=True`` (default for the NVFP4 runner), returns a single flat int32
    tensor in ``prerouted_table_sizes`` order as the sixth element.
    """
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
        nvfp4_scale=nvfp4_scale,
        flat_prerouted=flat_prerouted,
    )


moe_front = MoeFrontNvfp4()

__all__ = [
    "HIDDEN",
    "MAX_ROWS",
    "NUM_EXPERTS",
    "SHARED_INTERMEDIATE",
    "SHARED_MAX_ROWS",
    "MoeFrontNvfp4",
    "front_weight",
    "front_workspace",
    "head_fits_one_launch",
    "is_compiled",
    "moe_front",
    "moe_front_runner_sort",
    "runner_sort_fits",
    "supported",
]

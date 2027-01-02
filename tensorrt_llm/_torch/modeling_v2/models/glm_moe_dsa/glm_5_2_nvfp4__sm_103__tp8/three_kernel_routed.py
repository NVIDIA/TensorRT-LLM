# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Opt-in three-kernel hop-routing head and routed MoE adapter for GLM-5.2 sm_103 TP8.

Enabled by ``TRTLLM_GLM52_THREE_KERNEL=1`` (off by default). On decode steps of at most 8 rows
whose post-attention partials were published into the Lamport transport and whose post-MoE hop
accepts an FP32 routed accumulator:

1. ``hop_route_head`` runs ``GlmMoeHopRoute`` directly on the post-attention hop's transport,
   producing ``residual_out``, ``norm_out`` (for the auxiliary-stream shared expert), tagged
   routing words (``route_ids`` / ``route_idw``), and NVFP4 activations (``x_codes`` / ``x_sf``).
2. ``routed_output_into_hop`` runs the family-shared K2 routed kernel on 128 CTAs with
   ``red_out=1`` (direct stores on solo FC2 tiles, ``red.global.add.f32`` on shared tiles),
   pre-wait shared-expert weight L2 prefetch (``xpf=2``), and late PDL release (``trig_late=1``),
   while the shared expert on the auxiliary stream uses an SM carveout of 128 SMs so it stays on
   the SMs left free by K2.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from ..kernels import three_kernel_routed as _tkr

# Fixed K2 launch parameters tuned for sm_103 TP8 (152 SMs, 8 rows max).
K2_CTAS = 128
K2_TRIG = 1
K2_RED_OUT = 1
K2_XPF = 2
_HID = 6144
_EXPERTS = 256

_HANDOVER: dict[torch.device, dict] = {}


@dataclass(frozen=True)
class ThreeKernelHandover:
    """Per-call handover metadata carried from ``hop_route_head`` to ``GlmMoE.forward``."""

    rows: int
    tag: int
    carveout: int


def _handover(device: torch.device) -> dict:
    ho = _HANDOVER.get(device)
    if ho is None:
        from .kernels.three_kernel_hop_route import hop_route as _hr

        ho = _HANDOVER[device] = _hr.make_handover(device, _tkr.ROWS)
    return ho


def _layer(moe) -> dict:
    """Layer-constant operands: rotating tag (1..63) and FP32 routing bias cached once."""
    layer = getattr(moe, "_three_layer", None)
    if layer is None:
        layer_idx = getattr(moe.experts, "layer_idx", None)
        if layer_idx is None:
            layer_idx = getattr(getattr(moe.experts, "backend", None), "layer_idx", None)
        assert layer_idx is not None, "the MoE module's experts carry no layer index"
        bias = moe.gate.e_score_correction_bias.float().contiguous()
        layer = moe._three_layer = dict(
            tag=1 + layer_idx % 63,
            bias=bias,
        )
    return layer


def _engaged(moe, rows: int) -> Optional[dict]:
    # ``weights.load`` attaches ``_three_kernel`` only when ``TRTLLM_GLM52_THREE_KERNEL=1`` at load
    # time, so per-step dispatch checks only load-fixed state and shape bounds.
    state = _tkr.routed_state(moe.experts)
    if state is None or rows < 1 or rows > _tkr.ROWS:
        return None
    hop = getattr(moe, "_routed_into_hop", None)
    if (
        hop is None
        or moe.shared_experts is None
        or not getattr(hop, "_routed_enabled", False)
        or getattr(hop, "routed_mode", None) != "fp32"
        or not hop.can_run(rows)
    ):
        return None
    return state


def hop_route_head(
    moe, into_hop, residual: torch.Tensor, norm, router_weight: torch.Tensor
) -> Optional[Tuple[torch.Tensor, torch.Tensor, ThreeKernelHandover]]:
    """Run ``GlmMoeHopRoute`` on ``into_hop``'s Lamport transport, returning
    ``(norm_out, residual_out, handover)``, or ``None`` to keep the target's default hop."""
    rows = residual.shape[0]
    state = _engaged(moe, rows)
    if (
        state is None
        or router_weight is None
        or router_weight.dtype != torch.bfloat16
        or router_weight.shape != (_EXPERTS, _HID)
        or residual.dtype != torch.bfloat16
        or residual.shape != (rows, _HID)
    ):
        return None
    from .kernels.three_kernel_hop_route import hop_route as _hr

    _tkr.log_once(f"sm103_head{rows}", f"sm_103 hop-routing head + K2, {rows} rows")
    ho = _handover(residual.device)
    layer = _layer(moe)
    norm_out = torch.empty_like(residual)
    residual_out = torch.empty_like(residual)
    _hr.hop_route(
        into_hop.hop.uc_buffer,
        into_hop.flags,
        residual.contiguous(),
        norm.weight,
        float(norm.variance_epsilon),
        router_weight.contiguous(),
        layer["bias"],
        residual_out,
        norm_out,
        ho["route_ids"],
        ho["route_idw"],
        ho["x_codes"],
        ho["x_sf"],
        ho["x_ready"],
        tag=layer["tag"],
        global_scale=state["global_scale"],
    )
    return (
        norm_out,
        residual_out,
        ThreeKernelHandover(rows=rows, tag=layer["tag"], carveout=K2_CTAS),
    )


def routed_output_into_hop(
    moe,
    hidden_states: torch.Tensor,
    hop,
    handover: Optional[ThreeKernelHandover],
) -> Optional[List[torch.Tensor]]:
    """Run K2 routed experts into ``hop``'s FP32 accumulator on the words ``hop_route_head`` left,
    returning ``[acc]``, or ``None`` to fall back to the target's routed kernel."""
    rows = hidden_states.shape[0]
    if handover is None or handover.rows != rows:
        return None
    state = _engaged(moe, rows)
    if state is None:
        return None
    from ..kernels.three_kernel_routed import op as _routed
    from .kernels.three_kernel_hop_route import hop_route as _hr

    ho = _handover(hidden_states.device)
    acc = hop.routed_acc_buffer(rows)
    n = rows * 8
    shared = moe.shared_experts
    gate_up = shared.gate_up_proj.weight
    down = shared.down_proj.weight
    writers = _hr.hop_route_writers(rows)
    _routed.routed_experts(
        ho["x_codes"][:rows],
        ho["x_sf"][:rows],
        ho["route_idw"][:n].view(rows, 8),
        None,
        state["routed"],
        acc,
        ids_ready=(ho["route_ids"], handover.tag),
        x_ready=(ho["x_ready"], handover.tag, writers),
        ids_packed=True,
        w_late=True,
        extra={
            **_tkr.routed_extra(rows),
            "xpf": K2_XPF,
            "red_out": K2_RED_OUT,
            "trig_late": K2_TRIG,
        },
        grid_ctas=K2_CTAS,
        xpf=(gate_up, gate_up.numel() * gate_up.element_size()),
        xpf2=(down, down.numel() * down.element_size()),
    )
    return [acc]

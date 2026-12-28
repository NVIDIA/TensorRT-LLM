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
"""Opt-in three-kernel MoE block for the sm_107 low-latency target at TP8.

When ``TRTLLM_GLM52_THREE_KERNEL=1``, decode steps with at most eight rows run each NVFP4 MoE
layer as three CuTe DSL kernels handing over through tagged words:

* head (``kernels/three_kernel/head``): router GEMM, top-8 routing weights, NVFP4 copy of ``x``,
  and the shared expert's gate_up + SwiGLU;
* K2 (``models/glm_moe_dsa/kernels/three_kernel_routed``): this rank's routed-expert partial,
  multicast into slot ``rank`` of every rank's exchange rows;
* tail (``kernels/three_kernel/tail``): cross-rank sum of routed and shared partials, shared
  expert down projection, residual add, and next-layer RMSNorm.

The module avoids importing CuTe DSL at import time so deployments with the switch off and
CPU-only tests do not load ``cutlass.cute``.
"""

from typing import Optional

import torch

from ..kernels.three_kernel_routed import (
    ENV,
    ROWS,
    attach_routed_weights,
    enabled,
    log_once,
    routed_extra,
    routed_state,
)

RANKS = 8
EMPTY_WORD = -(2**31)  # 0x80000000: exchange word sentinel
FIRST_MOE_LAYER = 3
TAIL_COLS = 192  # 6144 / 192 = 32 tail CTAs (leaves room beside next-layer attention and K2)


class ThreeKernelMoe:
    """Rank-local hand-over buffers and MNNVL exchange rows shared across MoE layers."""

    def __init__(self, mapping, device: torch.device):
        from ..kernels.three_kernel_routed import op as routed_op
        from .kernels.three_kernel import head as head_mod
        from .kernels.three_kernel import tail as tail_mod
        from .kernels.three_kernel.tail import op as tail_op
        from .ops.comm._mnnvl_workspace import LamportExchangeWorkspace

        assert mapping.tp_size == RANKS, "the tail kernel sums the slots of eight ranks"
        self._head = head_mod
        self._routed = routed_op
        self._tail = tail_mod
        self.rank = mapping.tp_rank
        self.device = device
        self.hidden = tail_op.HIDDEN
        self.ho = head_mod.make_handover(device, ROWS)
        nbytes = tail_mod.exchange_bytes(1, self.hidden)
        per_buffer = -(-nbytes // (3 * 16)) * 16
        self._ws = LamportExchangeWorkspace(mapping, per_buffer)
        words = 3 * per_buffer // 4
        local = self._ws._handle.get_uc_buffer(self.rank, (words,), torch.int32, 0)
        mc = self._ws._handle.get_mc_buffer((words,), torch.int32, 0)
        shape = tail_mod.exchange_shape(1, self.hidden)
        self.xch_local = local.view(torch.bfloat16)[: nbytes // 2].view(shape)
        self.xch_mcast = mc.view(torch.bfloat16)[: nbytes // 2].view(shape)
        # Stream-ordered before this rank's first post-attention hop.
        local.fill_(EMPTY_WORD)
        self._layers = {}
        rows = list(range(1, ROWS + 1))
        head_mod.prepare(device, rows)
        tail_mod.prepare(device, rows, cols=TAIL_COLS, mc_out=True)
        # For >4 rows on high-SM devices, leave room beside K2 for all tail CTAs
        # (e.g. sm_107 with 212 SMs: 180 K2 CTAs + 32 tail CTAs == 212 SMs).
        self._k2_grid_hi = 0
        avail = (
            torch.cuda.get_device_properties(device).multi_processor_count
            - tail_mod.grid(self.hidden, cols=TAIL_COLS)
        ) & ~1
        if 128 <= avail < routed_op.default_grid(device):
            self._k2_grid_hi = avail

    def layer_state(self, layer) -> Optional[dict]:
        """Return cached per-layer operands, or None if the layer has no K2 weights."""
        state = self._layers.get(layer.layer_idx)
        if state is None:
            mlp = layer.mlp
            routed = routed_state(mlp.experts)
            if routed is None:
                return None
            from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.kernel_inputs import (
                extract_routing_params,
            )

            backend = getattr(mlp.experts, "backend", mlp.experts)
            shared = mlp.shared_experts
            state = dict(
                router=mlp.gate.weight.to(torch.bfloat16).contiguous(),
                bias=mlp.gate.e_score_correction_bias.float().contiguous(),
                gate_up=shared.gate_up_proj.weight,
                down=shared.down_proj.weight,
                routed=routed["routed"],
                global_scale=routed["global_scale"],
                scale=float(extract_routing_params(backend.routing_method).routed_scaling_factor),
                tag=1 + (layer.layer_idx - FIRST_MOE_LAYER) % 63,
            )
            self._layers[layer.layer_idx] = state
        return state

    def __call__(self, state: dict, x: torch.Tensor, residual: torch.Tensor, norm):
        """Run the three-kernel MoE block and return ``(normed, residual)``."""
        rows = x.shape[0]
        log_once(f"rows{rows}", f"decode MoE on the three-kernel block, {rows} rows")
        ho = self.ho
        tag = state["tag"]
        self._head.moe_head(
            x.contiguous(),
            state["router"],
            state["bias"],
            state["gate_up"],
            ho["route_ids"],
            ho["route_idw"],
            ho["x_codes"],
            ho["x_sf"],
            ho["x_ready"],
            ho["h"],
            ho["h_ready"],
            tag=tag,
            global_scale=state["global_scale"],
            routed_scaling_factor=state["scale"],
        )
        n = rows * 8
        k2_grid = self._k2_grid_hi if rows > 4 else 0
        self._routed.routed_experts(
            ho["x_codes"][:rows],
            ho["x_sf"][:rows],
            ho["route_idw"][:n].view(rows, 8),
            None,
            state["routed"],
            self.xch_mcast[0].view(-1)[self.rank * self.hidden :],
            out_row_stride=16 * self.hidden,
            ids_ready=(ho["route_ids"], tag),
            x_ready=(ho["x_ready"], tag, self._head.x_writers(rows)),
            ids_packed=True,
            w_late=True,
            extra=routed_extra(rows),
            grid_ctas=k2_grid,
        )
        return self._tail.moe_tail(
            ho["h"],
            ho["h_ready"],
            state["down"],
            self.xch_local,
            self.xch_mcast,
            0,
            residual.contiguous(),
            norm.weight,
            norm.variance_epsilon,
            self.rank,
            tag,
            h_words=self._head.h_writers(rows),
            cols=TAIL_COLS,
            mc_out=True,
        )


__all__ = [
    "ENV",
    "RANKS",
    "ROWS",
    "TAIL_COLS",
    "ThreeKernelMoe",
    "attach_routed_weights",
    "enabled",
]

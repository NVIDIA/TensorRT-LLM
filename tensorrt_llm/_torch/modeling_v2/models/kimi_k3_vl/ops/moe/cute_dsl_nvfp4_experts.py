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

"""Kimi K3 grouped GEMM and the SiTU checks and reference it shares with fused FC12."""

from __future__ import annotations

from collections.abc import Iterable

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import quantize_nvfp4
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.cutedsl import (
    CUTEDSL_GROUPED_GEMM_NVFP4_ID,
    assert_cutedsl_nvfp4_weights_match_layout,
    build_cutedsl_nvfp4_weight_layout,
)
from tensorrt_llm._torch.moe.core.cutedsl.routing import MoeSortOutputs
from tensorrt_llm._torch.moe.core.cutedsl.weights import NvFp4WeightView
from tensorrt_llm._torch.utils import ActivationType


def validate_situ_expert_inputs(
    x: torch.Tensor,
    x_sf: torch.Tensor,
    weights: NvFp4WeightView,
    fc2_input_scale: torch.Tensor,
    sort_outputs: MoeSortOutputs,
    token_final_scales: torch.Tensor,
    output: torch.Tensor,
    *,
    num_experts: int,
    tile_size: int,
    use_rubin: bool,
    impl_id: str,
) -> None:
    """Check the NVFP4 operands and sorted routes that both SiTU kernels consume."""
    tokens, hidden = output.shape
    experts = weights.expert_size_per_partition
    assert 0 <= weights.slot_start < weights.slot_start + experts <= num_experts
    # FC1 reads two gated halves; FC2 and the bound producer layout must agree on this width.
    padded_inter_part = weights.w3_w1_weight.shape[1] // 2
    expected = build_cutedsl_nvfp4_weight_layout(
        hidden, padded_inter_part, sm=107 if use_rubin else 103, impl_id=impl_id
    )
    assert_cutedsl_nvfp4_weights_match_layout(weights, expected)
    assert weights.w3_w1_weight.device == output.device
    assert x.shape == (tokens, hidden // 2) and x.dtype in (torch.uint8, torch.float4_e2m1fn_x2)
    assert x_sf.shape == (tokens, hidden // 16) and x_sf.dtype in (
        torch.uint8,
        torch.float8_e4m3fn,
    )
    assert x.is_contiguous() and x_sf.is_contiguous()
    assert x.data_ptr() % 32 == 0 and x_sf.data_ptr() % 16 == 0
    assert fc2_input_scale.dtype == torch.float32 and fc2_input_scale.numel() == 1
    assert output.dtype == torch.bfloat16 and output.is_contiguous() and output.data_ptr() % 16 == 0
    assert token_final_scales.dtype == torch.float32 and token_final_scales.is_contiguous()
    assert (
        token_final_scales.shape == sort_outputs.expanded_idx_to_permuted_idx.shape
        and token_final_scales.shape[0] == tokens
    )
    assert token_final_scales.ndim == 2 and 0 < token_final_scales.shape[1] <= num_experts
    assert tile_size in ((128, 256, 512) if use_rubin else (128, 256))
    if use_rubin:
        assert x_sf.shape[1] % 16 == 0, "Rubin gathers scale rows in 16-byte groups"
    # Both moe_sort and the fused Kimi router allocate at most one partial
    # tile per local expert. The inverse permutation is padded to whole tiles.
    expanded = token_final_scales.numel()
    filled = min(expanded, experts)
    tiles = filled + (expanded - filled) // tile_size
    assert sort_outputs.tile_idx_to_expert_idx.shape == (tiles,)
    assert sort_outputs.tile_idx_to_mn_limit.shape == (tiles,)
    assert sort_outputs.permuted_idx_to_expanded_idx.shape == (tiles * tile_size,)
    assert sort_outputs.total_num_padded_tokens.shape == (1,)
    assert sort_outputs.num_non_exiting_tiles.shape == (1,)
    assert all(table.dtype == torch.int32 and table.is_contiguous() for table in sort_outputs)
    assert all(
        t.device == output.device
        for t in (x, x_sf, fc2_input_scale, token_final_scales, *sort_outputs)
    )


@true_fp32_matmul()
def situ_experts_reference(
    x: torch.Tensor,
    ids: torch.Tensor,
    scales: torch.Tensor,
    gate_up_down: Iterable[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    fc2_input_scale: float,
    situ_beta: float,
    situ_linear_beta: float,
    slot_start: int,
) -> torch.Tensor:
    """Use unpacked FP32 checkpoint weights to check the loader's row order and scale swizzle."""
    out = torch.zeros_like(x, dtype=torch.float32)
    for e, (gate, up, down) in enumerate(gate_up_down, start=slot_start):
        row, slot = (ids == e).nonzero(as_tuple=True)
        if row.numel() == 0:
            continue
        xe = x[row].float()
        g, u = xe @ gate.float().T, xe @ up.float().T
        act = (situ_beta * torch.tanh(g / situ_beta)) * torch.sigmoid(g)
        act *= situ_linear_beta * torch.tanh(u / situ_linear_beta)
        y = (quantize_nvfp4(act, fc2_input_scale) / fc2_input_scale) @ down.float().T
        out.index_add_(0, row, y * scales[row, slot, None])
    return out.to(torch.bfloat16)


class CuteDslGroupedGemmNvfp4Experts(OpWrapper):
    """Gather, FC1 + SiTU + requant, and FC2 with routing-weighted finalize."""

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(why="single-token dispatch", spec=dict(tokens=1)),
        Cell(why="several rows accumulated by the same expert", spec=dict(tokens=24)),
        Cell(why="more than one 128-row routing tile", spec=dict(tokens=200)),
    )

    def is_valid(
        self,
        x: torch.Tensor,
        x_sf: torch.Tensor,
        weights: NvFp4WeightView,
        fc2_input_scale: torch.Tensor,
        sort_outputs: MoeSortOutputs,
        token_final_scales: torch.Tensor,
        output: torch.Tensor,
        *,
        num_experts: int,
        tile_size: int,
        use_rubin: bool = True,
        **launch_options: object,
    ) -> None:
        validate_situ_expert_inputs(
            x,
            x_sf,
            weights,
            fc2_input_scale,
            sort_outputs,
            token_final_scales,
            output,
            num_experts=num_experts,
            tile_size=tile_size,
            use_rubin=use_rubin,
            impl_id=CUTEDSL_GROUPED_GEMM_NVFP4_ID,
        )

    def reference(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        scales: torch.Tensor,
        gate_up_down: Iterable[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        fc2_input_scale: float,
        situ_beta: float,
        situ_linear_beta: float,
        slot_start: int = 0,
    ) -> torch.Tensor:
        return situ_experts_reference(
            x, ids, scales, gate_up_down, fc2_input_scale, situ_beta, situ_linear_beta, slot_start
        )

    def __call__(
        self,
        x: torch.Tensor,
        x_sf: torch.Tensor,
        weights: NvFp4WeightView,
        fc2_input_scale: torch.Tensor,
        sort_outputs: MoeSortOutputs,
        token_final_scales: torch.Tensor,
        output: torch.Tensor,
        *,
        num_experts: int,
        tile_size: int,
        ep_size: int,
        situ_beta: float,
        situ_linear_beta: float,
        use_rubin: bool,
        memset_stream: torch.cuda.Stream,
        main_event: torch.cuda.Event,
        memset_event: torch.cuda.Event,
    ) -> torch.Tensor:
        from tensorrt_llm._torch.moe.core.cutedsl.experts.grouped_gemm.nvfp4 import (
            grouped_gemm_nvfp4_experts,
        )

        return grouped_gemm_nvfp4_experts(
            x,
            x_sf,
            weights,
            fc2_input_scale,
            sort_outputs,
            token_final_scales,
            output,
            num_experts=num_experts,
            top_k=token_final_scales.shape[1],
            tile_size=tile_size,
            ep_size=ep_size,
            activation_type=ActivationType.SiTu,
            use_rubin=use_rubin,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            memset_stream=memset_stream,
            main_event=main_event,
            memset_event=memset_event,
        )


cute_dsl_grouped_gemm_nvfp4_experts = CuteDslGroupedGemmNvfp4Experts()

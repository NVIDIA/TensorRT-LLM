# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 routed experts with tensor-parallel channels or expert-parallel placement."""

from __future__ import annotations

import torch
from torch import nn

from tensorrt_llm._torch.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
    MAX_CERTIFIED_TOKENS,
    fp4_block_scale_moe_runner,
)
from tensorrt_llm._torch.modeling_v2.catalog.moe.noaux_tc_op import noaux_tc_op
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm.mapping import Mapping

_EXPERTS = 256
_HIDDEN = 6144
_INTERMEDIATE = 2048
_TOP_K = 8
_ROUTING_SCALE = 2.5


def _shuffled_rows(rows: int, device: torch.device, gated: bool) -> torch.Tensor:
    """Gather rows in TRTLLM-Gen epilogue order, interleaving up and gate for FC1."""
    order = torch.arange(rows, device=device).reshape(-1, 8, 4).transpose(1, 2).reshape(-1)
    if gated:
        order = order // 2 + order.remainder(2) * (rows // 2)
    return order


def _copy_weight(dst: torch.Tensor, source, key: str, cut) -> None:
    value = source[key][cut]
    if dst.dtype == torch.uint8 and value.element_size() == 1:
        value = value.view(torch.uint8)
    if value.shape != dst.shape or value.dtype != dst.dtype:
        raise ValueError(
            f"{key}: expected {dst.shape} {dst.dtype}, got {value.shape} {value.dtype}"
        )
    dst.copy_(value, non_blocking=True)


def _scalar(source, key: str) -> torch.Tensor:
    entry = source[key]
    value = entry if isinstance(entry, torch.Tensor) else entry[()]
    return value.reshape(()).float()


class Glm53Experts(nn.Module):
    def __init__(self, mapping: Mapping, layer_idx: int) -> None:
        super().__init__()
        self.rank = mapping.moe_tp_rank
        self.tp_size = mapping.moe_tp_size
        self.ep_rank = mapping.moe_ep_rank
        self.ep_size = mapping.moe_ep_size
        if not 3 <= layer_idx <= 78 or (self.tp_size, self.ep_size) not in (
            (8, 1),
            (16, 1),
            (1, 16),
        ):
            raise ValueError("GLM-5.3 routed experts require TP8, TP16, or EP16")
        self.local_experts = _EXPERTS // self.ep_size
        self.expert_offset = self.local_experts * self.ep_rank
        self.intermediate = _INTERMEDIATE // self.tp_size
        self.nvfp4 = layer_idx < 78

        def weight(shape, dtype):
            return nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)

        i, h, e = self.intermediate, _HIDDEN, self.local_experts
        if self.nvfp4:
            self.w3_w1_weight = weight((e, 2 * i, h // 2), torch.uint8)
            self.w2_weight = weight((e, h, i // 2), torch.uint8)
            self.w3_w1_weight_scale = weight((e, 2 * i, h // 16), torch.float8_e4m3fn)
            self.w2_weight_scale = weight((e, h, i // 16), torch.float8_e4m3fn)
            self.fc31_input_scale = weight((), torch.float32)
            self.fc2_input_scale = weight((), torch.float32)
            self.fc31_alpha = weight((e,), torch.float32)
            self.fc2_alpha = weight((e,), torch.float32)
            self.fc31_scale_c = weight((e,), torch.float32)
        else:
            self.w3_w1_weight = weight((e, 2 * i, h), torch.bfloat16)
            self.w2_weight = weight((e, h, i), torch.bfloat16)

    @torch.no_grad()
    def load_weights(self, weights, prefix: str) -> None:
        """Read each rank's shard before transferring it to its parameter's device."""
        start = self.rank * self.intermediate
        stop = start + self.intermediate
        rows = slice(start, stop)
        divisor = 2 if self.nvfp4 else 1
        down_cols = (slice(None), slice(start // divisor, stop // divisor))
        scale_cols = (slice(None), slice(start // 16, stop // 16))
        for e in range(self.local_experts):
            key = f"{prefix}.{self.expert_offset + e}"
            fc1 = self.w3_w1_weight[e]
            for offset, proj in enumerate(("up_proj", "gate_proj")):
                half = slice(offset * self.intermediate, (offset + 1) * self.intermediate)
                _copy_weight(fc1[half], weights, f"{key}.{proj}.weight", rows)
                if self.nvfp4:
                    _copy_weight(
                        self.w3_w1_weight_scale[e, half].view(torch.uint8),
                        weights,
                        f"{key}.{proj}.weight_scale",
                        rows,
                    )
            _copy_weight(self.w2_weight[e], weights, f"{key}.down_proj.weight", down_cols)
            if self.nvfp4:
                _copy_weight(
                    self.w2_weight_scale[e].view(torch.uint8),
                    weights,
                    f"{key}.down_proj.weight_scale",
                    scale_cols,
                )
        if self.nvfp4:
            # All ranks quantize the gathered rows with the same activation
            # scales, even when only the local expert window resides here.
            scales = torch.stack(
                [
                    torch.stack(
                        [
                            _scalar(weights, f"{prefix}.{eid}.{proj}.{name}")
                            for proj in ("gate_proj", "up_proj", "down_proj")
                            for name in ("input_scale", "weight_scale_2")
                        ]
                    )
                    for eid in range(_EXPERTS)
                ]
            ).to(self.w2_weight.device)
            self._prepare_nvfp4(scales)

    def _prepare_nvfp4(self, scales: torch.Tensor) -> None:
        gate_input, _, up_input, _, down_input, _ = scales.unbind(1)
        _, gate_weight, _, up_weight, _, down_weight = scales.narrow(
            0, self.expert_offset, self.local_experts
        ).unbind(1)
        if not torch.isfinite(scales).all() or not (scales > 0).all():
            raise ValueError("Invalid GLM-5.3 NVFP4 checkpoint calibration")
        if not torch.allclose(gate_input, up_input):
            raise ValueError("GLM-5.3 experts must share their gate and up activation scale")
        self.fc31_input_scale.copy_(gate_input.max().reciprocal())
        self.fc2_input_scale.copy_(down_input.max().reciprocal())
        # Match TRTLLM-Gen rounding at both reciprocals. The checkpoint stores dequantization scales.
        self.fc31_alpha.copy_((self.fc31_input_scale * gate_weight.reciprocal()).reciprocal())
        self.fc2_alpha.copy_((self.fc2_input_scale * down_weight.reciprocal()).reciprocal())
        up_alpha = (self.fc31_input_scale * up_weight.reciprocal()).reciprocal()
        self.fc31_scale_c.copy_(self.fc2_input_scale * up_alpha)

        for operand, block_scales, gated in (
            (self.w3_w1_weight, self.w3_w1_weight_scale, True),
            (self.w2_weight, self.w2_weight_scale, False),
        ):
            order = _shuffled_rows(operand.shape[1], operand.device, gated)
            # Limit repartition scratch to sixteen experts' rows during startup.
            for values, sf in zip(operand.split(16), block_scales.view(torch.uint8).split(16)):
                values.copy_(values.index_select(1, order))
                packed = torch.ops.trtllm.block_scale_interleave(sf.index_select(1, order))
                sf.copy_(packed.view_as(sf))

    def forward(self, hidden_states, router_logits, correction_bias):
        parts = []
        for x, logits in zip(
            hidden_states.split(MAX_CERTIFIED_TOKENS), router_logits.split(MAX_CERTIFIED_TOKENS)
        ):
            weights, ids = noaux_tc_op(logits, correction_bias, 1, 1, _TOP_K, _ROUTING_SCALE)
            if self.nvfp4:
                xq, xsf = fp4_quantize(x, self.fc31_input_scale, 16, False, False)
                output = fp4_block_scale_moe_runner(
                    routing_logits=None,
                    routing_bias=None,
                    hidden_states=xq,
                    hidden_states_scale=xsf.view(torch.float8_e4m3fn),
                    gemm1_weights=self.w3_w1_weight,
                    gemm1_weights_scale=self.w3_w1_weight_scale,
                    gemm1_bias=None,
                    gemm1_alpha=None,
                    gemm1_beta=None,
                    gemm1_clamp_limit=None,
                    gemm2_weights=self.w2_weight,
                    gemm2_weights_scale=self.w2_weight_scale,
                    gemm2_bias=None,
                    output1_scale_scalar=self.fc31_scale_c,
                    output1_scale_gate_scalar=self.fc31_alpha,
                    output2_scale_scalar=self.fc2_alpha,
                    num_experts=_EXPERTS,
                    top_k=_TOP_K,
                    n_group=None,
                    topk_group=None,
                    intermediate_size=self.intermediate,
                    local_expert_offset=self.expert_offset,
                    local_num_experts=self.local_experts,
                    routed_scaling_factor=None,
                    routing_method_type=1,
                    do_finalize=True,
                    topk_weights=weights.to(torch.bfloat16),
                    topk_ids=ids,
                )[0]
            else:
                output = torch.ops.trtllm.fused_moe(
                    x,
                    ids,
                    weights.float(),
                    self.w3_w1_weight,
                    None,
                    self.w2_weight,
                    None,
                    x.dtype,
                    [],
                    tp_size=self.tp_size,
                    tp_rank=self.rank,
                    ep_size=self.ep_size,
                    ep_rank=self.ep_rank,
                    activation_type=5,
                )[0]
            parts.append(output)
        return parts[0] if len(parts) == 1 else torch.cat(parts)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from tensorrt_llm._utils import get_sm_version

from ....catalog.activation.swiglu import swiglu
from ....catalog.activation.swiglu_block_fp8 import swiglu_block_fp8
from ..ops.ffn_swiglu import h3_gate_up_swiglu
from ..ops.quantized_gemm import h3_nvfp4_gate_up_swiglu_nvfp4, tunable_fp4_quantize
from .linear import Linear, projection_shard_bounds


class GatedMLP(nn.Module):
    def __init__(
        self,
        *,
        hidden_size,
        intermediate_size,
        bias,
        dtype,
        config,
        reduce_output=True,
        layer_idx=None,
        fuse_bf16_gate_up_swiglu=False,
    ):
        super().__init__()
        mapping = config.mapping
        quant = config.get_quant_config()
        lo, hi = projection_shard_bounds(
            intermediate_size,
            mapping.tp_size,
            mapping.tp_rank,
            quant.quant_algo if quant is not None else None,
            config.skip_create_weights_in_init,
        )
        size = hi - lo
        kwargs = dict(
            bias=bias,
            dtype=dtype,
            mapping=mapping,
            quant_config=quant,
            force_dynamic_quantization=config.force_dynamic_quantization,
            skip_create_weights_in_init=config.skip_create_weights_in_init,
            allreduce_strategy=config.allreduce_strategy,
        )
        self.gate_up_proj = Linear(
            hidden_size,
            2 * intermediate_size,
            **kwargs,
            tensor_parallel_mode="column",
            reduce_output=False,
            fused_weight_shard_indices_mapping={"gate": (0, size), "up": (size, size)},
            override_tp_sharding={"gate": (lo, hi), "up": (lo, hi)},
        )
        self.down_proj = Linear(
            intermediate_size,
            hidden_size,
            **kwargs,
            tensor_parallel_mode="row",
            reduce_output=reduce_output,
            override_tp_sharding=(lo, hi),
        )
        self.fuse_bf16_gate_up_swiglu = bool(
            fuse_bf16_gate_up_swiglu and h3_gate_up_swiglu.available()
        )
        self._fuse_gate_up_swiglu_static = (
            self.fuse_bf16_gate_up_swiglu
            and h3_gate_up_swiglu.supports_projection(self.gate_up_proj)
        )

    def refresh_quantization_fusions(self) -> None:
        self.fuse_bf16_gate_up_swiglu = bool(
            not self.gate_up_proj.has_any_quant
            and not self.down_proj.has_fp8_block_scales
            and not self.down_proj.has_fp8_qdq
            and h3_gate_up_swiglu.available()
        )
        self._fuse_gate_up_swiglu_static = (
            self.fuse_bf16_gate_up_swiglu
            and h3_gate_up_swiglu.supports_projection(self.gate_up_proj)
        )

    def _can_fuse_gate_up_swiglu_bf16(self, x):
        return h3_gate_up_swiglu.can_use(
            enabled=self._fuse_gate_up_swiglu_static and self.fuse_bf16_gate_up_swiglu,
            weight=self.gate_up_proj.weight,
            x=x,
        )

    def _can_fuse_nvfp4_gate_up_swiglu(self, x) -> bool:
        gu = self.gate_up_proj
        dn = self.down_proj
        if not (
            gu.has_nvfp4
            and dn.has_nvfp4
            and not gu.force_dynamic_quantization
            and not dn.force_dynamic_quantization
            and gu.input_scale is not None
            and gu.alpha is not None
            and dn.input_scale is not None
            and gu.tp_size == 1
            and dn.tp_size == 1
            and gu.bias is None
            and dn.bias is None
        ):
            return False
        if isinstance(x, tuple):
            if len(x) != 2:
                return False
            qx, sfx = x
            if qx.ndim < 2:
                return False
            qx2 = qx.reshape(-1, qx.shape[-1])
            return h3_nvfp4_gate_up_swiglu_nvfp4.can_use(
                qx2, sfx, gu.weight, gu.weight_scale, gu.alpha, dn.input_scale
            )
        return (
            x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
            and x.ndim >= 2
            and x.shape[-1] == gu.in_features
            and not (torch.is_grad_enabled() and x.requires_grad)
            and h3_nvfp4_gate_up_swiglu_nvfp4.can_use_projection(
                gu.weight, gu.weight_scale, gu.alpha, dn.input_scale, x.device
            )
        )

    def forward(self, x):
        if self._can_fuse_nvfp4_gate_up_swiglu(x):
            if isinstance(x, tuple):
                qx, sfx = x
                orig_batch = qx.shape[:-1]
                qx2 = qx.reshape(-1, qx.shape[-1])
            else:
                orig_batch = x.shape[:-1]
                x2 = x.reshape(-1, x.shape[-1]).contiguous()
                qx2, sfx = tunable_fp4_quantize(x2, self.gate_up_proj.input_scale, 16)
            q_mid, sf_mid = h3_nvfp4_gate_up_swiglu_nvfp4(
                qx2,
                sfx,
                self.gate_up_proj.weight,
                self.gate_up_proj.weight_scale,
                self.gate_up_proj.alpha,
                self.down_proj.input_scale,
            )
            out = self.down_proj((q_mid, sf_mid))
            return out.reshape(*orig_batch, out.shape[-1])
        if not isinstance(x, tuple) and self._can_fuse_gate_up_swiglu_bf16(x):
            h = h3_gate_up_swiglu(x.reshape(-1, x.shape[-1]), self.gate_up_proj.weight)
            return self.down_proj(h.reshape(*x.shape[:-1], h.shape[-1]))
        h = self.gate_up_proj(x)
        if (
            self.down_proj.has_fp8_block_scales
            and self.down_proj.packed_sm100
            and get_sm_version() != 107
        ):
            packed = swiglu_block_fp8(h.reshape(-1, h.shape[-1]))
            out = self.down_proj(packed)
            return out.reshape(*h.shape[:-1], out.shape[-1])
        scale = self.down_proj.input_scale if self.down_proj.has_fp8_qdq else None
        return self.down_proj(swiglu(h, scale))

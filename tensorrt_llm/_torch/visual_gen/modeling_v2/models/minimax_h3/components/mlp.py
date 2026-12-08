# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from tensorrt_llm._utils import get_sm_version

from ....catalog.activation.swiglu import swiglu
from ....catalog.activation.swiglu_block_fp8 import swiglu_block_fp8
from ..kernels.sp_fp8_ffn_cutedsl import K_DIM as _SP_FP8_FFN_K
from ..kernels.sp_fp8_ffn_cutedsl import N_DIM as _SP_FP8_FFN_N2
from ..kernels.sp_fp8_ffn_cutedsl import sp_fp8_ffn_cutedsl, sp_fp8_ffn_cutedsl_available
from ..ops.ffn_swiglu import h3_gate_up_swiglu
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
        self._sp_fp8_ffn_cutedsl_supported = sp_fp8_ffn_cutedsl_available()

    def refresh_bf16_gate_up_swiglu(self) -> None:
        """Re-evaluate BF16 fused gate_up + SwiGLU eligibility after quantization exclusions."""
        enable = not self.gate_up_proj.has_any_quant and self.gate_up_proj.dtype == torch.bfloat16
        self.fuse_bf16_gate_up_swiglu = bool(enable and h3_gate_up_swiglu.available())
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

    def _can_fuse_gate_up_swiglu_fp8(self, x):
        return (
            self._sp_fp8_ffn_cutedsl_supported
            and self.gate_up_proj.has_fp8_qdq
            and self.down_proj.has_fp8_qdq
            and not self.gate_up_proj.force_dynamic_quantization
            and not self.down_proj.force_dynamic_quantization
            and self.gate_up_proj.bias is None
            and self.gate_up_proj.input_scale is not None
            and self.gate_up_proj.weight_scale is not None
            and self.down_proj.input_scale is not None
            and self.gate_up_proj.weight.shape == (_SP_FP8_FFN_N2, _SP_FP8_FFN_K)
            and self.gate_up_proj.weight.dtype == torch.float8_e4m3fn
            and x.is_cuda
            and x.ndim >= 2
            and x.shape[-1] == _SP_FP8_FFN_K
            and x.dtype in (torch.float8_e4m3fn, torch.bfloat16)
            and self.gate_up_proj.weight.device == x.device
            and not torch.is_grad_enabled()
        )

    def forward(self, x):
        if self._can_fuse_gate_up_swiglu_fp8(x):
            orig_shape = x.shape
            x_2d = x.reshape(-1, orig_shape[-1])
            mid_fp8 = sp_fp8_ffn_cutedsl(
                x_2d,
                self.gate_up_proj.weight,
                self.gate_up_proj.input_scale.reshape(1),
                self.gate_up_proj.weight_scale.reshape(1),
                self.down_proj.input_scale.reshape(1),
            )
            return self.down_proj(mid_fp8.reshape(*orig_shape[:-1], mid_fp8.shape[-1]))
        if self._can_fuse_gate_up_swiglu_bf16(x):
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

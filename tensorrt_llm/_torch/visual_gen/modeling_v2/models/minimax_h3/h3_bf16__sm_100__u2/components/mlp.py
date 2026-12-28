# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from tensorrt_llm._utils import get_sm_version

from .....catalog.activation.swiglu import swiglu
from .....catalog.activation.swiglu_block_fp8 import swiglu_block_fp8
from ...components.linear import Linear, projection_shard_bounds
from ...ops.ffn_swiglu import h3_gate_up_swiglu
from ..kernels.ffn_down_c21_cute import (
    ffn_down_c21_cute,
    ffn_down_c21_cute_available,
    ffn_down_c21_shape_ok,
)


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
        use_sm100_ffn_down_c21=False,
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
        self.use_sm100_ffn_down_c21 = bool(use_sm100_ffn_down_c21)
        self._use_ffn_down_c21_static = bool(
            self.use_sm100_ffn_down_c21
            and ffn_down_c21_cute_available()
            and self.down_proj.tp_size == 1
            and self.down_proj.all_reduce is None
            and not self.down_proj.has_bias
            and ffn_down_c21_shape_ok(
                (self.down_proj.out_features, self.down_proj.in_features),
                self.down_proj.in_features,
            )
        )

    def _can_fuse_gate_up_swiglu_bf16(self, x):
        return h3_gate_up_swiglu.can_use(
            enabled=self._fuse_gate_up_swiglu_static and self.fuse_bf16_gate_up_swiglu,
            weight=self.gate_up_proj.weight,
            x=x,
        )

    def _can_use_ffn_down_c21_bf16(self, h):
        return (
            self._use_ffn_down_c21_static
            and not self.down_proj.has_any_quant
            and h.is_cuda
            and h.dtype == torch.bfloat16
            and h.ndim >= 2
            and not torch.is_grad_enabled()
            and not (not torch.compiler.is_compiling() and torch.cuda.is_current_stream_capturing())
            and self.down_proj.bias is None
            and self.down_proj.weight.dtype == torch.bfloat16
            and self.down_proj.weight.device == h.device
            and ffn_down_c21_shape_ok(self.down_proj.weight.shape, h.shape[-1])
        )

    def _run_down_proj(self, h, out_prefix_shape):
        if self._can_use_ffn_down_c21_bf16(h):
            h_2d = h if h.ndim == 2 else h.reshape(-1, h.shape[-1])
            y = ffn_down_c21_cute(h_2d, self.down_proj.weight)
            return y if len(out_prefix_shape) == 1 else y.reshape(*out_prefix_shape, y.shape[-1])
        if h.shape[:-1] != out_prefix_shape:
            h = h.reshape(*out_prefix_shape, h.shape[-1])
        return self.down_proj(h)

    def forward(self, x):
        if self._can_fuse_gate_up_swiglu_bf16(x):
            h = h3_gate_up_swiglu(x.reshape(-1, x.shape[-1]), self.gate_up_proj.weight)
            return self._run_down_proj(h, x.shape[:-1])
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
        act = swiglu(h, scale)
        return self._run_down_proj(act, h.shape[:-1])

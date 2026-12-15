# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from tensorrt_llm._utils import get_sm_version

from ....catalog.activation.swiglu import swiglu
from ....catalog.activation.swiglu_block_fp8 import swiglu_block_fp8
from ..kernels.ffn_swiglu_cute import ffn_swiglu_cute_shape_ok
from ..kernels.ffn_swiglu_cute_u8 import ffn_swiglu_cute_u8, ffn_swiglu_cute_u8_banded
from ..ops.ffn_swiglu import h3_gate_up_swiglu
from ..ops.u8_projection_bundle import u8_projection_rows_ok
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
        u8_projection_variants: frozenset[bool] = frozenset(),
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
        self._sm_supports_swiglu_block_fp8 = get_sm_version() != 107
        # The U8 variants the model load resolved (u8_projection_variants), kept when this
        # projection has the kernel's shape; rows of any other variant take the stock path.
        self._u8_variants = (
            frozenset(u8_projection_variants)
            if self._fuse_gate_up_swiglu_static
            and ffn_swiglu_cute_shape_ok(
                (self.gate_up_proj.out_features, self.gate_up_proj.in_features),
                self.gate_up_proj.in_features,
            )
            else frozenset()
        )
        self.u8_projection_bundle = bool(self._u8_variants)

    def _can_fuse_gate_up_swiglu_bf16(self, x):
        return h3_gate_up_swiglu.can_use(
            enabled=self._fuse_gate_up_swiglu_static and self.fuse_bf16_gate_up_swiglu,
            weight=self.gate_up_proj.weight,
            x=x,
        )

    def _gate_up_swiglu(self, x2d: torch.Tensor) -> torch.Tensor:
        rows = x2d.shape[0]
        if (
            self.u8_projection_bundle
            and u8_projection_rows_ok(rows)
            and ffn_swiglu_cute_u8_banded(rows) in self._u8_variants
        ):
            return ffn_swiglu_cute_u8(x2d, self.gate_up_proj.weight)
        return h3_gate_up_swiglu(x2d, self.gate_up_proj.weight)

    def forward(self, x):
        if self._can_fuse_gate_up_swiglu_bf16(x):
            h = self._gate_up_swiglu(x.reshape(-1, x.shape[-1]))
            return self.down_proj(h.reshape(*x.shape[:-1], h.shape[-1]))
        h = self.gate_up_proj(x)
        if (
            self._sm_supports_swiglu_block_fp8
            and self.down_proj.has_fp8_block_scales
            and self.down_proj.packed_sm100
        ):
            packed = swiglu_block_fp8(h.reshape(-1, h.shape[-1]))
            out = self.down_proj(packed)
            return out.reshape(*h.shape[:-1], out.shape[-1])
        scale = self.down_proj.input_scale if self.down_proj.has_fp8_qdq else None
        return self.down_proj(swiglu(h, scale))

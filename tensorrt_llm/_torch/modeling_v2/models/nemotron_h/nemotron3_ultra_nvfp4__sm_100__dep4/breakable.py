# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed-row ADP4 prefill graphs with live attention and recurrent-state boundaries.

Projections, normalization and MoE transport operate on the same token bucket on
every rank. Attention and Mamba consume current unpadded metadata in eager
boundaries, including on generation-only and idle ranks. They fully write their
fixed outputs, so a smaller following batch cannot inherit old bucket rows.
"""

import torch
from torch import nn

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.modeling_v2._features import PrefillCudaGraph
from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
from tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter import reducescatter
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.catalog.graph.eager_on_graph import eager_on_graph
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (  # noqa: E501
    flashinfer_fused_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.gemm.cublas_scaled_mm import (  # noqa: E501
    cublas_scaled_mm,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.norm.rms_norm_gated_grouped import (  # noqa: E501
    rms_norm_gated_grouped,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.quantization.relu2_static_fp8 import (  # noqa: E501
    relu2_static_fp8,
    supports_relu2_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.quantization.static_quantize_e4m3_per_tensor import (  # noqa: E501
    static_quantize_e4m3_per_tensor,
)
from tensorrt_llm._torch.utils import get_moe_graph_padding
from tensorrt_llm.logger import logger

from ..breakable import BreakableBoundaries
from ..ops.ssm.verify_mamba import rounding_seeds
from .layers import _Attention, _compact_routed_experts, _layer_views, _Mamba, _routed_experts


def _breakable_adp_prefill(feature: PrefillCudaGraph) -> bool:
    return feature.backend.value == "breakable" and feature.attention_dp


@PrefillCudaGraph.supported(when=_breakable_adp_prefill)
class BreakablePrefillTarget(BreakableBoundaries):
    """Bucket-shaped arithmetic with metadata refreshed before every body replay."""

    def __init__(self, core) -> None:
        super().__init__(core, _layer_views(core))

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor | None = None,
        position_ids: torch.IntTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        lora_params: dict | None = None,
        **kwargs,
    ) -> torch.Tensor:
        core, d = self.core, self.core.dims
        h = (
            nn.functional.embedding(input_ids, core.w["embed"])
            if inputs_embeds is None
            else inputs_embeds
        )
        num_tokens = h.shape[0]
        if self._current_step().layout.active_tokens > num_tokens:
            raise ValueError("Ultra breakable bucket is smaller than the active token rows")
        if any(int(count) != num_tokens for count in attn_metadata.all_rank_num_tokens):
            raise ValueError("Ultra breakable prefill requires one common padded ADP token bucket")
        logger.info_once(
            "Ultra Modeling V2 ADP4 breakable prefill body executed",
            key="ultra_breakable_prefill_body_executed",
        )
        # Capture the live device mask even for a full bucket. The active
        # count and the rank that supplies padding can change on each replay.
        padding = get_moe_graph_padding()
        if not core.compact_moe:
            # BF16 exchange routes gathered rows. Keep collective order identical
            # even when a rank has graph trimming disabled.
            if padding is None:
                padding = torch.zeros(num_tokens, dtype=torch.bool, device=h.device)
            padding = allgather(padding, None, core.dp_group, core.dp_process_group)
        norm_fp8 = 0 < num_tokens <= core.max_norm_fp8_rows
        shared_fp8 = supports_relu2_fp8(num_tokens, core.max_shared_fp8_rows)
        seeds = rounding_seeds(core._bound, len(self._layers), 2, h.device)
        attention_out = torch.empty([num_tokens, d.q_width_r], dtype=h.dtype, device=h.device)
        x = flashinfer_rmsnorm(h, self._norm0, self._eps)
        residual = h
        for index, (layer, norm_next) in enumerate(self._layers):
            if isinstance(layer, _Mamba):
                xq = static_quantize_e4m3_per_tensor(x, layer.in_is)
                projected = cublas_scaled_mm(
                    xq, layer.in_w, layer.in_is, layer.in_ws, out_dtype=torch.bfloat16
                )
                y = torch.empty(
                    [num_tokens, d.heads_r, d.head_dim_ssm], dtype=h.dtype, device=h.device
                )
                seed = None if seeds is None else seeds[index]
                eager_on_graph(projected, y, seed, index, inner=self._mamba_core)
                normalized = rms_norm_gated_grouped(
                    y.reshape(num_tokens, d.d_inner_r),
                    projected[:, : d.d_inner_r],
                    layer.gnorm,
                    self._eps,
                    d.norm_group,
                    fp8_scale=layer.out_is if norm_fp8 else None,
                )
                quantized = (
                    normalized
                    if norm_fp8
                    else static_quantize_e4m3_per_tensor(normalized, layer.out_is)
                )
                out = cublas_scaled_mm(
                    quantized, layer.out_w, layer.out_is, layer.out_ws, out_dtype=torch.bfloat16
                )
            elif isinstance(layer, _Attention):
                qkv = cublas_mm(x, layer.qkv)
                eager_on_graph(qkv, attention_out, index, d.kv_heads, inner=self._attention_core)
                out = cublas_mm(attention_out, layer.o)
            else:
                side, main = core.side_stream, torch.cuda.current_stream()
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    sq = static_quantize_e4m3_per_tensor(x, layer.sh_up_is)
                    up = cublas_scaled_mm(
                        sq, layer.sh_up, layer.sh_up_is, layer.sh_up_ws, out_dtype=torch.bfloat16
                    )
                    aq = (
                        relu2_static_fp8(up, layer.sh_down_is)
                        if shared_fp8
                        else (
                            static_quantize_e4m3_per_tensor(
                                torch.square(torch.relu(up)), layer.sh_down_is
                            )
                        )
                    )
                    shared = cublas_scaled_mm(
                        aq,
                        layer.sh_down,
                        layer.sh_down_is,
                        layer.sh_down_ws,
                        out_dtype=torch.bfloat16,
                    )
                if core.compact_moe:
                    partial = _compact_routed_experts(
                        layer,
                        x,
                        d,
                        core.model_config.mapping,
                        token_cap=core.moe_token_cap,
                        padding=padding,
                    )
                else:
                    gathered = allgather(x.contiguous(), None, core.dp_group, core.dp_process_group)
                    partial = _routed_experts(
                        layer,
                        gathered,
                        d,
                        core.moe_backend,
                        token_cap=core.moe_token_cap,
                        padding=padding,
                    )
                latent = reducescatter(partial, None, core.dp_group, core.dp_process_group)
                out = cublas_mm(latent[:num_tokens], layer.fc2_lat)
                main.wait_stream(side)
                x, residual = core.moe_output_norm(
                    out, shared, residual, norm_next, self._eps, "breakable"
                )
                continue
            x, residual = flashinfer_fused_add_rmsnorm(out, residual, norm_next, self._eps)
        return x

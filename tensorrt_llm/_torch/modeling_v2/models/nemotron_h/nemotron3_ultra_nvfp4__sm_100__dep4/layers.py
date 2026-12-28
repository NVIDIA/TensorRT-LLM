# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP4 layer views and routed experts shared by the three step targets."""

from typing import NamedTuple

import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.distributed import allgather as allgather_payloads
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.catalog.moe.noaux_tc_op import noaux_tc_op
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.moe.cute_dsl_nvfp4_moe_relu2 import (  # noqa: E501
    cute_dsl_nvfp4_moe_relu2,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.moe.fp4_block_scale_moe_relu2 import (  # noqa: E501
    ACT_TYPE_RELU2,
    fp4_block_scale_moe_relu2,
)

from . import weights as _weights

# Pre-routed: ids and weights come from the router below, so the runner's own routing
# never runs. The autotuner's warm-up still builds a dummy routing of this family
# (DeepSeekV3), which is why n_group / topk_group / routed_scaling_factor are numbers.
_ROUTING_DEEPSEEK_V3 = 2
# An empty slot in the recurrent-state pools (padding rows of a captured batch).
_PAD_SLOT_ID = -1


class _Mamba(NamedTuple):
    """One Mamba2 block's weights, as the views the ops read."""

    in_w: torch.Tensor
    in_is: torch.Tensor
    in_ws: torch.Tensor
    conv_w: torch.Tensor
    conv_b: torch.Tensor
    A: torch.Tensor
    A_hd: torch.Tensor
    D: torch.Tensor
    D_hd: torch.Tensor
    D_cake: torch.Tensor | None
    dt_bias: torch.Tensor
    dt_bias_hd: torch.Tensor
    gnorm: torch.Tensor
    out_w: torch.Tensor
    out_is: torch.Tensor
    out_ws: torch.Tensor


class _Attention(NamedTuple):
    qkv: torch.Tensor
    o: torch.Tensor


class _Moe(NamedTuple):
    gate: torch.Tensor
    gate_bias: torch.Tensor
    fc1_lat: torch.Tensor
    fc2_lat: torch.Tensor
    sh_up: torch.Tensor
    sh_up_is: torch.Tensor
    sh_up_ws: torch.Tensor
    sh_down: torch.Tensor
    sh_down_is: torch.Tensor
    sh_down_ws: torch.Tensor
    fc1_w: torch.Tensor
    fc1_s: torch.Tensor
    fc2_w: torch.Tensor
    fc2_s: torch.Tensor
    x_global_scale: torch.Tensor
    out1_scale: torch.Tensor
    out1_gate_scale: torch.Tensor
    out2_scale: torch.Tensor


def _dp_padding(
    md: AttentionMetadata, num_tokens: int, rank: int, compact: bool, device: torch.device
) -> tuple[int, torch.Tensor | None]:
    """Build the eager padding mask once, in the row order seen by the router."""
    counts = [int(count) for count in md.all_rank_num_tokens]
    if len(counts) != 4 or not 0 <= rank < 4 or counts[rank] != num_tokens or min(counts) < 0:
        raise ValueError(f"ADP rank {rank} has {num_tokens} tokens, but metadata reports {counts}")
    rows = max(counts)
    pad = rows - num_tokens
    # Compact exchange sends local expert ids. BF16 exchange routes the entire
    # rank-major gather, including padding contributed by the other ranks.
    if compact:
        counts = [num_tokens]
    if min(counts) == rows:
        return pad, None
    padding = torch.zeros(len(counts), rows, dtype=torch.bool, device=device)
    for i, count in enumerate(counts):
        if count < rows:
            padding[i, count:].fill_(True)
    return pad, padding.flatten()


def _cute_dsl_experts(
    layer: _Moe,
    quantized: torch.Tensor,
    scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    dims,
    out: torch.Tensor,
) -> None:
    """This rank's local expert window over pre-routed NVFP4 latent rows."""
    cute_dsl_nvfp4_moe_relu2(
        out=out,
        hidden_states=quantized,
        hidden_states_scale=scales,
        topk_ids=topk_ids.to(torch.int32),
        topk_weights=topk_weights.to(torch.float32),
        fc1_w=layer.fc1_w,
        fc1_s=layer.fc1_s,
        fc1_alpha=layer.out1_gate_scale,
        fc2_w=layer.fc2_w,
        fc2_s=layer.fc2_s,
        fc2_alpha=layer.out2_scale,
        fc2_global_scale=layer.out1_scale[:1],
        num_experts=dims.num_experts,
        top_k=dims.top_k,
        local_expert_offset=dims.expert_offset,
        local_num_experts=dims.local_experts,
    )


def _compact_routed_experts(
    layer: _Moe,
    x: torch.Tensor,
    dims,
    mapping,
    *,
    token_cap: int = 8192,
    padding: torch.Tensor | None = None,
) -> torch.Tensor:
    """Route and quantize local padded rows before gathering the compact payloads."""
    logits = cublas_mm(x, layer.gate, out_dtype=torch.float32)
    topk_weights, topk_ids = noaux_tc_op(
        logits, layer.gate_bias, 1, 1, dims.top_k, dims.routed_scale
    )
    # Keep transport shapes fixed. No EP window owns expert -1.
    if padding is not None:
        topk_ids.masked_fill_(padding[:, None], -1)
    latent = cublas_mm(x, layer.fc1_lat)
    quantized, scales = fp4_quantize(
        latent,
        layer.x_global_scale,
        _weights.SF_BLOCK,
        sf_use_ue8m0=False,
        is_sf_swizzled_layout=False,
    )
    payloads = [
        quantized.view(torch.uint8),
        scales.view(torch.uint8).view(x.shape[0], -1),
        topk_ids.to(torch.int32),
        topk_weights.to(torch.float32),
    ]
    quantized, scales, topk_ids, topk_weights = allgather_payloads(
        payloads, mapping, dim=0, sizes=None
    )
    # FC2 scatter-add needs a clean destination, including on replay. Each
    # chunk owns a disjoint slice of the reduce-scatter input.
    partial = x.new_zeros((quantized.shape[0], layer.fc2_w.shape[1]), dtype=torch.bfloat16)
    for start in range(0, quantized.shape[0], token_cap):
        rows = slice(start, start + token_cap)
        _cute_dsl_experts(
            layer,
            quantized[rows],
            scales[rows],
            topk_ids[rows],
            topk_weights[rows],
            dims,
            partial[rows],
        )
    return partial


def _gen_experts(
    layer: _Moe,
    quantized: torch.Tensor,
    scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    dims,
) -> torch.Tensor:
    """Run the rank-local experts with TRTLLM-Gen shuffled weights."""
    return fp4_block_scale_moe_relu2(
        routing_logits=None,
        routing_bias=None,
        hidden_states=quantized,
        hidden_states_scale=scales.view(torch.float8_e4m3fn),
        gemm1_weights=layer.fc1_w,
        gemm1_weights_scale=layer.fc1_s,
        gemm1_bias=None,
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=None,
        gemm2_weights=layer.fc2_w,
        gemm2_weights_scale=layer.fc2_s,
        gemm2_bias=None,
        output1_scale_scalar=layer.out1_scale,
        output1_scale_gate_scalar=layer.out1_gate_scale,
        output2_scale_scalar=layer.out2_scale,
        num_experts=dims.num_experts,
        top_k=dims.top_k,
        n_group=1,
        topk_group=1,
        intermediate_size=dims.moe_inter,
        local_expert_offset=dims.expert_offset,
        local_num_experts=dims.local_experts,
        routed_scaling_factor=dims.routed_scale,
        routing_method_type=_ROUTING_DEEPSEEK_V3,
        do_finalize=True,
        act_type=ACT_TYPE_RELU2,
        topk_weights=topk_weights.to(torch.bfloat16),
        topk_ids=topk_ids.to(torch.int32),
    )[0]


def _routed_experts(
    layer: _Moe,
    x: torch.Tensor,
    dims,
    backend: str,
    *,
    token_cap: int = 8192,
    padding: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the local EP window over gathered rows in bounded workspace chunks."""
    partial = (
        x.new_zeros((x.shape[0], layer.fc2_w.shape[1]), dtype=torch.bfloat16)
        if backend == "CUTEDSL"
        else None
    )
    pieces = []
    for start in range(0, x.shape[0], token_cap):
        rows = slice(start, start + token_cap)
        chunk = x[rows]
        logits = cublas_mm(chunk, layer.gate, out_dtype=torch.float32)
        topk_weights, topk_ids = noaux_tc_op(
            logits, layer.gate_bias, 1, 1, dims.top_k, dims.routed_scale
        )
        if padding is not None:
            topk_ids.masked_fill_(padding[rows, None], -1)
        latent = cublas_mm(chunk, layer.fc1_lat)
        quantized, scales = fp4_quantize(
            latent,
            layer.x_global_scale,
            _weights.SF_BLOCK,
            sf_use_ue8m0=False,
            is_sf_swizzled_layout=False,
        )
        if partial is not None:
            _cute_dsl_experts(layer, quantized, scales, topk_ids, topk_weights, dims, partial[rows])
        else:
            pieces.append(_gen_experts(layer, quantized, scales, topk_ids, topk_weights, dims))
    if partial is not None:
        return partial
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)


def _layer_views(core) -> list:
    """Per block, the views its forward reads, and the *next* block's input norm (the
    final norm after the last block) as the second element."""
    w = core.w
    d = core.dims
    hd = d.head_dim_ssm
    st = d.ssm_state
    views = []
    for i, kind in enumerate(d.kinds):
        if kind == "mamba":
            A = w[f"l{i}_A"]
            D = w[f"l{i}_D"]
            dtb = w[f"l{i}_dt_bias"]
            L = _Mamba(
                in_w=w[f"l{i}_in_proj_w"].t(),
                in_is=w[f"l{i}_in_proj_is"],
                in_ws=w[f"l{i}_in_proj_ws"],
                conv_w=w[f"l{i}_conv_w"],
                conv_b=w[f"l{i}_conv_b"],
                A=A,
                # The decode step reads per-(head, dim, state) A and per-(head, dim) D and
                # dt_bias; broadcast views, no copies.
                A_hd=A[:, None, None].expand(d.heads_r, hd, st),
                D=D,
                D_hd=D[:, None].expand(d.heads_r, hd),
                D_cake=core.cake_d.get(i),
                dt_bias=dtb,
                dt_bias_hd=dtb[:, None].expand(d.heads_r, hd),
                gnorm=w[f"l{i}_gnorm"],
                out_w=w[f"l{i}_out_proj_w"].t(),
                out_is=w[f"l{i}_out_proj_is"],
                out_ws=w[f"l{i}_out_proj_ws"],
            )
        elif kind == "attention":
            L = _Attention(qkv=w[f"l{i}_qkv_w"].t(), o=w[f"l{i}_o_w"].t())
        else:
            if kind != "moe":
                raise ValueError(f"Unsupported Ultra block type {kind!r} at layer {i}")
            fc1_is = w[f"l{i}_ex_fc1_is"]
            fc2_is = w[f"l{i}_ex_fc2_is"]
            fc1_ws2 = w[f"l{i}_ex_fc1_ws2"]
            fc2_ws2 = w[f"l{i}_ex_fc2_ws2"]
            L = _Moe(
                gate=w[f"l{i}_gate_w"].t(),
                gate_bias=w[f"l{i}_gate_b"],
                fc1_lat=w[f"l{i}_fc1_lat_w"].t(),
                fc2_lat=w[f"l{i}_fc2_lat_w"].t(),
                sh_up=w[f"l{i}_sh_up_w"].t(),
                sh_up_is=w[f"l{i}_sh_up_is"],
                sh_up_ws=w[f"l{i}_sh_up_ws"],
                sh_down=w[f"l{i}_sh_down_w"].t(),
                sh_down_is=w[f"l{i}_sh_down_is"],
                sh_down_ws=w[f"l{i}_sh_down_ws"],
                fc1_w=w[f"l{i}_ex_fc1_w"],
                fc1_s=w[f"l{i}_ex_fc1_s"].view(torch.float8_e4m3fn),
                fc2_w=w[f"l{i}_ex_fc2_w"],
                fc2_s=w[f"l{i}_ex_fc2_s"].view(torch.float8_e4m3fn),
                # FC1's activation global scale is one value per layer (asserted at load).
                x_global_scale=(1.0 / fc1_is[:1]).contiguous(),
                # The relu2 FC1 epilogue is C = out1 * relu(out1_gate * acc)^2: out1_gate
                # dequantizes FC1 (input scale x the expert's weight global scale) before
                # the activation, out1 is FC2's input quantization only. The SwiGlu
                # convention (out1 = out1_gate / FC2 input scale) zeroes this layer.
                out1_scale=(1.0 / fc2_is).contiguous(),
                out1_gate_scale=(fc1_is * fc1_ws2).contiguous(),
                out2_scale=(fc2_is * fc2_ws2).contiguous(),
            )
        nxt = w[f"l{i + 1}_norm"] if i + 1 < d.num_layers else w["final_norm"]
        views.append((L, nxt))
    return views

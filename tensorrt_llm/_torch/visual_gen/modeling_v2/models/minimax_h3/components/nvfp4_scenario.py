# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Execution of the admitted static-NVFP4 Rubin recipe."""

import torch
import torch.distributed as dist

from tensorrt_llm._torch.utils import Fp4QuantizedTensor

from ....catalog.activation.swiglu import swiglu
from ..ops.adaln import gate_res_norm_mod, norm_mod
from ..ops.cudnn_fp8_attention import H3CudnnFp8Runner, cudnn_fp8_attention
from ..ops.fp8_qkv import Fp8QkvWorkspace, fp8_qkv
from ..ops.nvfp4_producers import (
    gate_res_norm_mod_fp4,
    norm_mod_fp4,
    out_all_to_all_fp4,
    out_quant_fp4,
    static_nvfp4_input,
    swiglu_fp4,
)
from ..ops.ulysses_packed_fp8 import ulysses_packed_fp8_all_to_all
from ..ops.ulysses_qkv import exchange_shards
from .attention_adapters.base import H3PaddingDelivery
from .cudnn_prefix import configure_refiner_prefix


def _attentions(transformer):
    # Only main blocks use static Q/K scales; the refiner retains dynamic backend quantization.
    for block in transformer.transformer_blocks:
        yield block.attn


def configure_nvfp4_transformer(transformer):
    for module in transformer.modules():
        if getattr(module, "has_nvfp4", False):
            module.strategy.nvfp4_backends = "cublaslt"
    transformer._padding_delivery = H3PaddingDelivery.MASK
    transformer._requires_trailing_padding = True
    configure_refiner_prefix(transformer)
    for attn in _attentions(transformer):
        attn._h3_scenario = "nvfp4_sm107_u1_u4"
        attn._nvfp4_workspace = None
        attn._nvfp4_runner = None
        group = getattr(attn.attn, "group", None)
        attn._nvfp4_group = group
        attn._nvfp4_size = 1 if group is None else dist.get_world_size(group)
        attn._nvfp4_rank = 0 if group is None else dist.get_rank(group)


def initialize_nvfp4_transformer(transformer):
    """Allocate rank-owned scale transport after weights reach their execution device."""
    cleanup_nvfp4_transformer(transformer)
    for attn in _attentions(transformer):
        attn._nvfp4_workspace = Fp8QkvWorkspace(
            attn.head_dim, attn.norm_q.weight.device, attn._nvfp4_group
        )
        attn._nvfp4_runner = H3CudnnFp8Runner(
            num_heads=attn.local_num_attention_heads // attn._nvfp4_size,
            head_dim=attn.head_dim,
        )


def cleanup_nvfp4_transformer(transformer):
    for attn in _attentions(transformer):
        workspace = getattr(attn, "_nvfp4_workspace", None)
        if workspace is not None:
            workspace.cleanup()
        attn._nvfp4_workspace = None
        attn._nvfp4_runner = None


@torch.compiler.disable
def forward_nvfp4_attention(attn, hidden_states, rotary_emb, key_padding_mask, valid_seq_len):
    workspace = attn._nvfp4_workspace
    if workspace is None:
        raise RuntimeError("NVFP4 scenario must be initialized after loading weights")
    qkv = attn.qkv_proj(hidden_states)
    batch, rows = qkv.shape[:2]
    size, group = attn._nvfp4_size, attn._nvfp4_group
    if size > 1 and batch != 1:
        raise ValueError("Packed FP8 Ulysses requires batch size one")
    if rotary_emb is None:
        # Token refinement has Q/K normalization but no rotary embedding.
        cos = torch.ones((rows, attn.head_dim), dtype=torch.float32, device=qkv.device)
        sin = torch.zeros_like(cos)
    else:
        cos, sin = rotary_emb
    lengths = None
    local_valid = None
    if key_padding_mask is not None:
        if valid_seq_len is None:
            raise ValueError("NVFP4 attention needs a host valid-prefix length")
        lengths = (valid_seq_len,) * batch
        local_rows = max(0, min(rows, valid_seq_len - attn._nvfp4_rank * rows))
        local_valid = torch.full((batch,), local_rows, dtype=torch.int32, device=qkv.device)
    projected = fp8_qkv(
        qkv,
        attn.norm_q.weight,
        attn.norm_k.weight,
        cos,
        sin,
        None,
        attn.norm_q.variance_epsilon,
        attn.local_num_attention_heads,
        attn.head_dim,
        layer_idx=attn.layer_idx,
        valid_len=local_valid,
        ulysses=size if size > 1 else 0,
        scale_mode="qkstatic",
        group_name=workspace.group_name,
        workspace=workspace,
    )
    if size > 1:
        send, descales = projected
        q, k, v = ulysses_packed_fp8_all_to_all(send, group)
    else:
        q, k, v, descales = projected
        shape = (batch, rows, attn.local_num_attention_heads, attn.head_dim)
        q, k, v = (x.reshape(shape) for x in (q, k, v))
    out = cudnn_fp8_attention(
        attn._nvfp4_runner,
        q,
        k,
        v,
        descales,
        valid_lengths=lengths,
        discard_padded_queries=True,
    )
    projection = attn.to_out[0]
    if size > 1 and static_nvfp4_input(projection):
        codes, scales = out_all_to_all_fp4(out, projection.input_scale, group)
        return projection(Fp4QuantizedTensor(codes, scales))
    if size > 1:
        out = exchange_shards(out, group, scatter_dim=1, gather_dim=2)
    out = out.flatten(2)
    if static_nvfp4_input(projection):
        codes, scales = out_quant_fp4(out, projection.input_scale)
        return projection(Fp4QuantizedTensor(codes, scales))
    return projection(out)


def forward_nvfp4_block(
    block,
    hidden_states,
    temb,
    adaln_indices,
    rotary_emb,
    key_padding_mask,
    timestep,
    valid_seq_len,
    *,
    precomputed_mod=None,
):
    mod = precomputed_mod if precomputed_mod is not None else block.adaln_proj.table(temb)
    hidden = hidden_states.shape[-1]
    qkv = block.attn.qkv_proj
    if static_nvfp4_input(qkv):
        codes, scales = norm_mod_fp4(
            hidden_states,
            block.norm1.weight,
            mod,
            adaln_indices,
            qkv.input_scale,
            block.norm1.variance_epsilon,
            1,
            0,
        )
        attn_input = Fp4QuantizedTensor(codes, scales)
    else:
        attn_input = norm_mod(
            hidden_states,
            block.norm1.weight,
            mod,
            adaln_indices,
            block.norm1.variance_epsilon,
            1,
            0,
        )
    attn_output = block.attn(attn_input, rotary_emb, key_padding_mask, timestep, valid_seq_len)
    gate_up, down = block.ff.gate_up_proj, block.ff.down_proj
    if static_nvfp4_input(gate_up):
        hidden_states, codes, scales = gate_res_norm_mod_fp4(
            hidden_states,
            attn_output,
            block.norm2.weight,
            mod,
            adaln_indices,
            gate_up.input_scale,
            block.norm2.variance_epsilon,
            2,
            4,
            3,
        )
        ff_input = Fp4QuantizedTensor(codes.reshape(-1, codes.shape[-1]), scales)
    else:
        hidden_states, ff_input = gate_res_norm_mod(
            hidden_states,
            attn_output,
            block.norm2.weight,
            mod,
            adaln_indices,
            block.norm2.variance_epsilon,
            2,
            4,
            3,
        )
        ff_input = ff_input.reshape(-1, hidden)
    projected = gate_up(ff_input)
    if static_nvfp4_input(down):
        codes, scales = swiglu_fp4(projected, down.input_scale)
        activation = Fp4QuantizedTensor(codes, scales)
    else:
        activation = swiglu(projected, down.input_scale if down.has_fp8_qdq else None)
    ff_output = down(activation).reshape_as(hidden_states)
    gate_mlp = mod[:, 5 * hidden : 6 * hidden]
    return hidden_states + gate_mlp.index_select(0, adaln_indices) * ff_output

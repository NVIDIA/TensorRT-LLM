# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight routing: deepseek-v4.1-flash-nvfp4 / sm_103 / tep8_moe_tp4_ep2.

Every rank is handed the whole checkpoint dict; this file says which checkpoint tensor fills which
parameter and what is done to it on the way in.

* attention: this rank's E4M3 heads and groups with per-row K32 codes;
* norms, HC parameters, router, embedding: copied; the head (`loaders.load_head`) sliced per TP rank;
* engram: the table rows as stored (FP8 or MXFP4 with their scales), this rank's row range only, in pinned host
  memory (see `_Engram.load`); the projection dequantized to bf16;
* shared expert: the full shard and this rank's decode piece, with the checkpoint's scales;
* routed experts: this rank's NVFP4 experts (its expert window and its quarter of the intermediate width) in the
  TRTLLM fp4 runner's layout with the layer's activation scales (`loaders.load_experts`).

The checkpoint also carries a vision tower and the `mtp.*` DSpark stages; neither is read here (the
draft stages are loaded by the engine's draft-model loader).
"""

import torch

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.engram.engram_table.table import (
    table_share_key,
)
from tensorrt_llm.logger import logger

from ..loaders import load_attention, load_experts, release_consumed

_TILE_K = 32  # the MoE runner's intermediate alignment (stock's NVFP4 TRTLLM-Gen `weight_alignment`): 576 stays 576


def padded_inter(inter: int, tp: int) -> int:
    """This rank's intermediate width, rounded up to the runner's tile (the pad is zero weights and
    zero scales, so it contributes exactly nothing). `tp` divides `inter` (`limits.tep8_refused`)."""
    return -(-(inter // tp) // _TILE_K) * _TILE_K


def load(core, weights: dict) -> None:
    """Fill the trunk from the checkpoint dict (every rank is handed the whole of it)."""
    dev = torch.device("cuda")
    core.embed_tokens.weight.data.copy_(weights["embed.weight"])
    core.norm.data.copy_(weights["norm.weight"])
    for i, layer in enumerate(core.layers):
        p = f"layers.{i}."
        for name in ("attn_norm", "ffn_norm"):
            getattr(layer, name).data.copy_(weights[p + name + ".weight"])
        for n in ("attn", "ffn"):
            for part in ("fn", "base", "scale"):
                getattr(layer, f"hc_{n}_{part}").data.copy_(weights[p + f"hc_{n}_{part}"])
        layer.moe.gate_weight.data.copy_(weights[p + "ffn.gate.weight"])
        layer.moe.gate_bias.data.copy_(weights[p + "ffn.gate.bias"])
        if layer.moe.gate_bias_vl is not None:
            layer.moe.gate_bias_vl.data.copy_(weights[p + "ffn.gate.bias_vl"])
        load_shared_expert(
            layer.shared, weights, p + "ffn.shared_experts.", dev, core.attn_mapping.tp_rank
        )
        load_experts(layer.moe, weights, p + "ffn.experts.", dev)
        load_attention(layer.attn, weights, p + "attn.", dev)
        if layer.engram is not None:
            layer.engram.load(weights, p + "engram.", dev, table_share_key(core.checkpoint_dir, i))
        release_consumed(weights, f"layers.{i}")
        if i % 8 == 0:
            logger.info(f"modeling_v2 deepseek_v41 tep8: loaded layer {i}")


def load_shared_expert(se, weights: dict, prefix: str, device, rank: int) -> None:
    """Load this rank's shared expert shard and its smaller piece for BF16 decode (`K32SharedExpert`)."""
    se.load(weights, prefix, device, rank)

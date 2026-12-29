# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight routing: deepseek-v4.1-flash-nvfp4 / sm_103 / default (attention TP).

Every rank is handed the whole checkpoint dict; this file says which checkpoint tensor fills which
parameter and what is done to it on the way in.

* attention (`loaders.load_attention`): the E4M3 projections as stored, their 32x32 UE8M0 block scales expanded to
  per-row 1x32 scales (exactly); the grouped `wo_a` requantized to 128x128 power-of-two blocks (`load_o_a`); this
  rank's heads and groups under tensor parallelism; norms, attention sinks, compressor and indexer weights copied;
* norms, HC parameters, router, embedding: copied; the head (`loaders.load_head`) sliced per TP rank;
* engram: the table rows as stored (FP8 or MXFP4 with their scales), this rank's row range only, in pinned host
  memory (see `_Engram.load`); the projection dequantized to bf16;
* shared expert: as stock, block-32 FP8 dequantized and requantized to 128x128 power-of-two tiles, the tiles'
  UE8M0 exponents expanded to one per row per 32 (exactly), the rows of the intermediate width stock's decode path
  gives this rank (gate and up rows fused);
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

from ...loaders import SF_BLOCK, load_attention, load_experts, release_consumed
from ...shared_expert import load_tp_shared_expert as load_shared_expert

_TILE_K = 32  # the MoE runner's intermediate alignment (stock's NVFP4 TRTLLM-Gen `weight_alignment`): 576 stays 576


def padded_inter(inter: int, tp: int) -> int:
    """This rank's intermediate width, rounded up to the runner's tile (the pad is zero weights and
    zero scales, so it contributes exactly nothing)."""
    per = inter // tp
    assert per * tp == inter, (inter, tp)
    padded = -(-per // _TILE_K) * _TILE_K
    if (2 * padded) % 128 or (padded // SF_BLOCK) % 4:
        padded = -(-per // 128) * 128
    return padded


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
        # shared expert: stock's 128x128-requantized FP8 with per-row 1x32 scales, this rank's rows of the intermediate
        # width (w1 then w3 rows into `w13`; w2 by columns)
        load_shared_expert(
            layer.shared, weights, p + "ffn.shared_experts.", dev, layer.tp, core.mapping.tp_rank
        )
        load_experts(layer.moe, weights, p + "ffn.experts.", dev)
        load_attention(layer.attn, weights, p + "attn.", dev)
        if layer.engram is not None:
            layer.engram.load(weights, p + "engram.", dev, table_share_key(core.checkpoint_dir, i))
        release_consumed(weights, f"layers.{i}")
        if i % 8 == 0:
            logger.info(f"modeling_v2 deepseek_v41 default(tp): loaded layer {i}")

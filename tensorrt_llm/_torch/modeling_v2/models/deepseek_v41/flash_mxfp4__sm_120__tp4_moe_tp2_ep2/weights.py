# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight routing: deepseek-v4.1-flash (the native release) / sm_120 / tp4, MoE tp2 x ep2.

Every rank is handed the whole checkpoint dict; this file says which checkpoint tensor fills which
parameter and what is done to it on the way in.

* attention (`load_attention`): the E4M3 projections as stored, the grouped `wo_a` included, their 32x32 UE8M0 block
  scales expanded to per-row 1x32 scales (exactly); this rank's heads and groups under tensor parallelism; norms,
  attention sinks, compressor and indexer weights copied;
* norms, HC parameters, router, embedding: copied; the head (`loaders.load_head`) sliced per TP rank;
* engram: the table rows as stored (FP8 or MXFP4 with their scales), this rank's row range only, in pinned host
  memory (see `_Engram.load`); the projection dequantized to bf16;
* shared expert (`moe_weights.load_shared_expert`): this rank's quarter of the intermediate width, block-32 FP8
  dequantized exactly and requantized to one power-of-two scale per row per 128 columns (the SM120 FP8 block-scale
  GEMM's granularity), gate and up rows fused;
* routed experts (`moe_weights.load_routed_experts`): this rank's MXFP4 experts (its expert window and its half of
  the intermediate width) as stored, in the CUTLASS W4A8 MXFP4 x MXFP8 MoE's layout (w3 then w1 rows, 128x4-swizzled
  UE8M0 scales).

The checkpoint also carries a vision tower and the `mtp.*` DSpark stages; neither is read here (the
draft stages are loaded by the engine's draft-model loader).
"""

import torch

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.engram.engram_table.table import (
    table_share_key,
)
from tensorrt_llm.logger import logger

from ..loaders import load_mxfp8, release_consumed
from .moe_weights import load_routed_experts, load_shared_expert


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
        load_shared_expert(
            layer.shared, weights, p + "ffn.shared_experts.", dev, layer.tp, core.mapping.tp_rank
        )
        load_routed_experts(layer.moe, weights, p + "ffn.experts.", dev)
        load_attention(layer.attn, weights, p + "attn.", dev)
        if layer.engram is not None:
            layer.engram.load(weights, p + "engram.", dev, table_share_key(core.checkpoint_dir, i))
        release_consumed(weights, f"layers.{i}")
        if i % 8 == 0:
            logger.info(f"modeling_v2 deepseek_v41 sm120: loaded layer {i}")


def load_attention(a, weights: dict, p: str, device) -> None:
    """Fill one layer's `_Attention` from `layers.N.attn.*`; under TP this rank takes its heads and groups.

    As the family's `loaders.load_attention`, except the grouped `wo_a`: it stays the checkpoint's E4M3 bytes with
    per-row 1x32 UE8M0 scales (`load_mxfp8`, exact), since the SM120 O-A is an MXFP8 GEMM per group, not the 128x128
    block kernels the family's requantization (`load_o_a`) feeds.
    """
    t = a.tp_rank
    h0, h1 = t * a.hl, (t + 1) * a.hl
    g0, g1 = t * a.gl, (t + 1) * a.gl
    cp = lambda dst, src: dst.data.copy_(src)  # noqa: E731
    cp(a.attn_sink, weights[p + "attn_sink"].to(device).float()[h0:h1])
    cp(a.q_norm, weights[p + "q_norm.weight"].to(device))
    cp(a.kv_norm, weights[p + "kv_norm.weight"].to(device))
    load_mxfp8(a, "wq_a", weights, p + "wq_a.weight", device)
    load_mxfp8(a, "wq_b", weights, p + "wq_b.weight", device, rows=(h0 * a.hd, h1 * a.hd))
    load_mxfp8(a, "wkv", weights, p + "wkv.weight", device)
    load_mxfp8(a, "wo_a", weights, p + "wo_a.weight", device, rows=(g0 * a.o_rank, g1 * a.o_rank))
    load_mxfp8(a, "wo_b", weights, p + "wo_b.weight", device, cols=(g0 * a.o_rank, g1 * a.o_rank))
    if a.is_owner:
        cp(a.c_norm, weights[p + "compressor.norm.weight"].to(device))
        cp(a.c_wkv, weights[p + "compressor.wkv.weight"].to(device).to(a.c_wkv.dtype))
        if a.ratio == 2:
            cp(a.c_wgate, weights[p + "compressor.wgate.weight"].to(device).float())
        cp(a.i_wk, weights[p + "indexer.wk.weight"].to(device))
        cp(a.i_knorm, weights[p + "indexer.k_norm.weight"].to(device))
    if a.is_index_source:
        load_mxfp8(a, "i_wq_b", weights, p + "indexer.wq_b.weight", device)
        cp(a.i_wproj, weights[p + "indexer.weights_proj.weight"].to(device))

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight routing of the dep16 target: which checkpoint tensor fills which parameter (the vision tower and the
`mtp.*` DSpark stages are not read here)."""

import torch

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.engram.engram_table.table import (
    table_share_key,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.megamoe_pack_experts import (
    megamoe_expert_scalars,
    megamoe_pack_experts,
)
from tensorrt_llm.logger import logger

from ..loaders import SF_BLOCK, load_attention, release_consumed
from ..shared_expert import load_shared_expert_fp8


def load(core, weights: dict) -> None:
    """Fill the trunk from the checkpoint dict (every rank is handed the whole of it)."""
    dev = torch.device("cuda")
    core.embed_tokens.weight.data.copy_(weights["embed.weight"])
    core.norm.data.copy_(weights["norm.weight"])
    release_consumed(
        weights, "embed"
    )  # the vocabulary's rows are not held through the layer loads (`head` stays: `load_head`)
    release_consumed(weights, "norm")
    for i, layer in enumerate(core.layers):
        p = f"layers.{i}."
        for name in ("attn_norm", "ffn_norm"):
            getattr(layer, name).data.copy_(weights[p + name + ".weight"])
        for n in ("attn", "ffn"):
            for part in ("fn", "base", "scale"):
                getattr(layer, f"hc_{n}_{part}").data.copy_(weights[p + f"hc_{n}_{part}"])
        layer.moe.gate_weight.data.copy_(weights[p + "ffn.gate.weight"])
        layer.moe.gate_bias.data.copy_(weights[p + "ffn.gate.bias"])
        load_shared_expert_fp8(layer.shared, weights, p + "ffn.", dev)
        load_megamoe_experts(layer.moe, weights, p + "ffn.experts.", dev)
        load_attention(layer.attn, weights, p + "attn.", dev)
        if layer.engram is not None:
            layer.engram.load(weights, p + "engram.", dev, table_share_key(core.checkpoint_dir, i))
        release_consumed(weights, f"layers.{i}")
        if i % 8 == 0:
            logger.info(f"modeling_v2 deepseek_v41 dep16: loaded layer {i}")


# ---- MegaMoE (`moe_config.backend: MEGAMOE_CUTEDSL`): the routed experts in the kernel's layout ----


def load_megamoe_experts(moe, weights: dict, prefix: str, device) -> None:
    """Fill one layer's `_MegaMoe` with this rank's slots' experts (`megamoe_pack_experts`), one FC1 activation scale
    for the layer: the largest `w1` / `w3` `input_scale` of any expert (the activation is quantized once)."""
    mc = moe.mc
    slots = mc.local_slots
    mine = moe.assignments[mc.ep_rank * slots : (mc.ep_rank + 1) * slots]
    hidden, inter = mc.hidden, mc.inter

    def scalar(e: int, w: str, name: str) -> torch.Tensor:
        return weights[f"{prefix}{e}.{w}.{name}"].reshape(()).float().to(device)

    isc1 = torch.stack(
        [
            torch.maximum(scalar(e, "w1", "input_scale"), scalar(e, "w3", "input_scale"))
            for e in range(mc.num_experts)
        ]
    )

    def per_slot(w: str, name: str) -> torch.Tensor:
        return torch.stack([scalar(e, w, name) for e in mine])

    scalars = megamoe_expert_scalars(
        isc1.max(),
        per_slot("w2", "input_scale"),
        per_slot("w1", "weight_scale_2"),
        per_slot("w3", "weight_scale_2"),
        per_slot("w2", "weight_scale_2"),
    )
    u8 = torch.uint8
    w1 = torch.empty(slots, inter, hidden // 2, dtype=u8, device=device)
    w3 = torch.empty_like(w1)
    w2 = torch.empty(slots, hidden, inter // 2, dtype=u8, device=device)
    w1_sf = torch.empty(slots, inter, hidden // SF_BLOCK, dtype=u8, device=device)
    w3_sf = torch.empty_like(w1_sf)
    w2_sf = torch.empty(slots, hidden, inter // SF_BLOCK, dtype=u8, device=device)
    for s, e in enumerate(mine):
        q = f"{prefix}{e}."
        for dst, key in (
            (w1, "w1.weight"), (w3, "w3.weight"), (w2, "w2.weight"),
            (w1_sf, "w1.weight_scale"), (w3_sf, "w3.weight_scale"), (w2_sf, "w2.weight_scale"),
        ):  # fmt: skip
            dst[s].copy_(weights[q + key].view(u8))
    fc1, fc1_sf, fc2, fc2_sf = megamoe_pack_experts(
        w1, w1_sf, w3, w3_sf, w2, w2_sf,
        w3_scale_fold=scalars["w3_scale_fold"], w1_scale_fold=scalars["w1_scale_fold"],
    )  # fmt: skip
    moe.set_experts(fc1, fc1_sf, fc2, fc2_sf, scalars, device)

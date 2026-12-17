# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Inkling 2 checkpoint's tensors for a geometry, and a small geometry.

`checkpoint_layout` restates the released checkpoint's text-decoder tensors (names, shapes,
dtypes) for any geometry, as its safetensors headers declare them for the release's, and
`vision_layout` its vision tower's. `SMALL_TEXT` and `small_quant_config` are a six-layer geometry
that keeps every kind of layer the release has, and `SMALL_VISION` a two-layer tower that keeps
the release's tiles; `random_checkpoint` and `random_vision_checkpoint` fill a layout with values
of the magnitudes a trained checkpoint has, so that a forward on it stays finite.
"""

from __future__ import annotations

import math

import torch

from tensorrt_llm._torch.modeling_v2.models.inkling2.config import (
    ExpertFormat,
    InklingDims,
    InklingVisionDims,
)

BF16, F32, U8, F8 = torch.bfloat16, torch.float32, torch.uint8, torch.float8_e4m3fn

#: Five sliding layers (a 64-token window) and a global one, NVFP4 experts in layers 0-3 and MXFP8
#: in 4-5; tau grows from position 32 on, so prompts of a few hundred tokens exercise it.
SMALL_TEXT = dict(
    num_hidden_layers=6,
    local_layer_ids=[0, 1, 2, 3, 4],
    hidden_size=256,
    vocab_size=1000,
    unpadded_vocab_size=990,
    num_attention_heads=8,
    num_key_value_heads=4,
    head_dim=128,
    swa_num_attention_heads=8,
    swa_num_key_value_heads=4,
    swa_head_dim=128,
    d_rel=16,
    rel_extent=64,
    sliding_window_size=64,
    sconv_kernel_size=4,
    n_layers_per_attn_res_block=6,
    n_routed_experts=8,
    num_experts_per_tok=2,
    intermediate_size=128,
    route_scale=8.0,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    final_logit_softcapping=30.0,
    qk_l2_clip_threshold=22.627416997969522,
    rel_l2_clip_threshold=8.0,
    log_scaling_alpha=0.1,
    log_scaling_n_floor=32,
    rms_norm_eps=1e-6,
)


#: Two encoder layers of width 64 (4 heads of 16) over the release's 20-pixel patches, merged 2x2
#: into 40-pixel tiles, an 8 x 8 position grid, projected to `SMALL_TEXT`'s hidden width.
SMALL_VISION = dict(
    hidden_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    mlp_ratio=2.0,
    native_patch_size=20,
    adapter_merge_size=2,
    posemb_grid_size=8,
    projection_hidden_dim=128,
    projector_bias=False,
    layer_norm_eps=1e-5,
)


def small_quant_config() -> dict:
    """The small geometry's `hf_quant_config.json` payload: which layers' experts are which."""
    groups = [
        {
            "compute_dtype": fmt,
            "tensors": [f"model.llm.layers.{i}.mlp.experts.w13_weight" for i in layers],
        }
        for fmt, layers in (("nvfp4", range(4)), ("mxfp8", (4, 5)))
    ]
    return {"quant_method": "inkling2", "model": {"parameter_groups": groups}}


def checkpoint_layout(d: InklingDims) -> dict:
    """name -> (shape, dtype) of the checkpoint's text-decoder tensors for geometry `d`.

    For the release's geometry these are the released checkpoint's shapes.
    """
    h, e, i = d.hidden_size, d.num_experts, d.expert_intermediate_size
    q, kv, r = d.num_heads * d.head_dim, d.num_kv_heads * d.head_dim, d.num_heads * d.d_rel
    k = d.conv_kernel_size
    out = {
        "model.llm.embed.weight": ((d.vocab_size, h), BF16),
        "model.llm.embed_norm.weight": ((h,), BF16),
        "model.llm.norm.weight": ((h,), BF16),
        "model.llm.unembed.weight": ((d.vocab_size, h), BF16),
        "model.llm.attn_res.output_query": ((h,), F32),
    }
    for layer in range(d.num_layers):
        p, a = f"model.llm.layers.{layer}", f"model.llm.layers.{layer}.attn"
        out[f"model.llm.attn_res.mlp_queries.{layer}"] = ((h,), F32)
        if layer > 0:
            out[f"model.llm.attn_res.attn_queries.{layer - 1}"] = (
                (3, h) if d.is_global(layer) else (h,),
                F32,
            )
        out.update({
            f"{a}.wq_du.weight": ((q, h), BF16),
            f"{a}.wk_dv.weight": ((kv, h), BF16),
            f"{a}.wv_dv.weight": ((kv, h), BF16),
            f"{a}.wr_du.weight": ((r, h), BF16),
            f"{a}.wo_ud.weight": ((h, q), BF16),
            f"{a}.gate_attn.weight": ((q, h), BF16),
            f"{a}.attn_sink_proj.weight": ((d.num_heads, h), BF16),
            f"{a}.q_l2_clip.scale": ((d.num_heads, d.head_dim), BF16),
            f"{a}.rel_l2_clip.scale": ((d.num_heads, d.d_rel), BF16),
            f"{a}.rel_logits_proj.proj": ((d.d_rel, d.rel_extent_of(layer)), BF16),
            f"{p}.attn_sconv.weight": ((h, 1, k), BF16),
            f"{p}.mlp_sconv.weight": ((h, 1, k), BF16),
            f"{p}.mlp_norm.weight": ((h,), BF16),
            f"{p}.mlp.gate.weight": ((e, h), BF16),
            f"{p}.mlp.gate.bias": ((e,), F32),
        })  # fmt: skip
        if d.is_global(layer):
            for s in ("k", "v"):
                out[f"{a}.{s}_sconv.static_w"] = ((k, kv), BF16)
                out[f"{a}.{s}_sconv.weight_proj"] = ((d.num_kv_heads * k, h), BF16)
            for n in ("q", "k", "v"):
                out[f"{p}.{n}_input_norm.weight"] = ((h,), BF16)
        else:
            out[f"{a}.k_sconv.weight"] = ((kv, 1, k), BF16)
            out[f"{a}.v_sconv.weight"] = ((kv, 1, k), BF16)
            out[f"{p}.attn_norm.weight"] = ((h,), BF16)
        x = f"{p}.mlp.experts"
        if d.expert_formats[layer] is ExpertFormat.NVFP4:
            out.update({
                f"{x}.w13_weight": ((e, 2 * i, h // 2), U8),
                f"{x}.w13_weight_scale": ((e, 2 * i, h // 16), F8),
                f"{x}.w13_weight_amax": ((e,), F32),
                f"{x}.w13_weight_outer_scale_denominator": ((1,), F32),
                f"{x}.w2_weight": ((e, h, i // 2), U8),
                f"{x}.w2_weight_scale": ((e, h, i // 16), F8),
                f"{x}.w2_weight_amax": ((e,), F32),
                f"{x}.w2_weight_outer_scale_denominator": ((1,), F32),
            })  # fmt: skip
        else:
            out.update({
                f"{x}.w13_weight": ((e, 2 * i, h), F8),
                f"{x}.w13_weight_scale": ((e, 2 * i, h // 32), U8),
                f"{x}.w2_weight": ((e, h, i), F8),
                f"{x}.w2_weight_scale": ((e, h, i // 32), U8),
            })  # fmt: skip
    return out


#: RMS of an E2M1 value drawn uniformly over its 16 codes.
_E2M1_RMS = math.sqrt(sum(v * v for v in (0, 0.5, 1, 1.5, 2, 3, 4, 6)) / 8)
#: The release's NVFP4 outer scale denominator (6 * 448).
_NVFP4_DENOMINATOR = 2688.0


def random_checkpoint(d: InklingDims, seed: int = 0) -> dict:
    """Checkpoint tensors for geometry `d` (`checkpoint_layout`), CPU, with trained magnitudes.

    Norm gains and clip scales are 1, router biases 0; a projection's entries have RMS
    1/sqrt(fan-in), the embedding RMS 1, the convolution taps and relative-logit profiles small
    ones. NVFP4 experts are random E2M1 codes with unit block scales and the per-expert amax that
    gives 1/sqrt(fan-in); MXFP8 experts are normal E4M3 values times a power of two near
    1/sqrt(fan-in).
    """
    g = torch.Generator().manual_seed(seed)

    def normal(shape, std):
        return torch.randn(shape, generator=g) * std

    out = {}
    for name, (shape, dtype) in checkpoint_layout(d).items():
        last = name.rsplit(".", 1)[-1]
        fan_in = shape[-1]
        if name.endswith("norm.weight") or last == "scale" and "clip" in name:
            value = torch.ones(shape)
        elif name.endswith("gate.bias"):
            value = torch.zeros(shape)
        elif "attn_res" in name:
            value = normal(shape, 1.0)
        elif name.endswith("embed.weight"):
            value = normal(shape, 1.0)
        elif "sconv" in name or "rel_logits_proj" in name:
            value = normal(shape, 0.2 if last != "weight_proj" else 0.2 / math.sqrt(fan_in))
        elif ".experts." in name:
            fan_in = shape[-1] * (2 if dtype is U8 else 1)
            if name.endswith("_weight") and dtype is U8:  # NVFP4 codes, two per byte
                out[name] = torch.randint(0, 256, shape, generator=g, dtype=torch.uint8)
                continue
            if name.endswith("_weight_scale") and dtype is F8:  # NVFP4 block scales
                value = torch.ones(shape)
            elif name.endswith("_weight_amax"):  # W = e2m1 * scale * amax / denominator
                rows = "w13" if "w13" in name else "w2"
                k = d.hidden_size if rows == "w13" else d.expert_intermediate_size
                value = torch.full(shape, _NVFP4_DENOMINATOR / (_E2M1_RMS * math.sqrt(k)))
            elif name.endswith("_outer_scale_denominator"):
                value = torch.full(shape, _NVFP4_DENOMINATOR)
            elif name.endswith("_weight"):  # MXFP8 values
                value = normal(shape, 1.0)
            else:  # MXFP8 UE8M0 block exponents: 2^(s - 127) ~ 1/sqrt(fan-in)
                s = 127 + round(math.log2(1.0 / math.sqrt(shape[-1] * 32)))
                out[name] = torch.full(shape, s, dtype=torch.uint8)
                continue
        else:
            value = normal(shape, 1.0 / math.sqrt(fan_in))
        out[name] = value.to(dtype)
    return out


def vision_layout(v: InklingVisionDims) -> dict:
    """The vision tower's checkpoint tensors (`model.visual.*`) for geometry `v`, all BF16:
    name -> (shape, dtype)."""
    h, i = v.hidden_size, v.intermediate_size
    b, e = "model.visual.backbone", "model.visual.backbone.embeddings"
    out = {
        f"{e}.class_embedding": (h,),
        f"{e}.cls_position_embedding": (h,),
        f"{e}.patch_embedding.weight": (h, v.patch_width),
        f"{e}.position_embedding": (v.posemb_grid_size**2, h),
        f"{b}.ln_pre.weight": (h,),
        f"{b}.ln_pre.bias": (h,),
        "model.visual.proj_in.weight": (v.projection_hidden_size, v.merged_width),
        "model.visual.proj_out.weight": (v.text_hidden_size, v.projection_hidden_size),
    }
    for layer in range(v.num_layers):
        p = f"{b}.layers.{layer}"
        for norm in ("ln_1", "ln_2"):
            out[f"{p}.{norm}.weight"] = (h,)
            out[f"{p}.{norm}.bias"] = (h,)
        out[f"{p}.ls_1.gamma"] = (h,)
        out[f"{p}.ls_2.gamma"] = (h,)
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            out[f"{p}.self_attn.{proj}.weight"] = (h, h)
            out[f"{p}.self_attn.{proj}.bias"] = (h,)
        out[f"{p}.mlp.c_fc.weight"] = (i, h)
        out[f"{p}.mlp.c_fc.bias"] = (i,)
        out[f"{p}.mlp.c_proj.weight"] = (h, i)
        out[f"{p}.mlp.c_proj.bias"] = (h,)
    return {name: (shape, BF16) for name, shape in out.items()}


def random_vision_checkpoint(v: InklingVisionDims, seed: int = 0) -> dict:
    """Vision tensors for geometry `v` (`vision_layout`), CPU, BF16, with trained magnitudes:
    norm gains near 1, layer scales near 0.1, projections of RMS 1/sqrt(fan-in), small biases and
    embeddings. Drawn from their own generator, so adding them leaves `random_checkpoint`'s
    values as they were."""
    g = torch.Generator().manual_seed(seed + 1_000_003)

    def normal(shape, std, mean=0.0):
        return torch.randn(shape, generator=g) * std + mean

    out = {}
    for name, (shape, dtype) in vision_layout(v).items():
        if name.endswith(("ln_1.weight", "ln_2.weight", "ln_pre.weight")):
            value = normal(shape, 0.1, 1.0)
        elif name.endswith("gamma"):
            value = normal(shape, 0.02, 0.1)
        elif name.endswith(".position_embedding"):
            value = normal(shape, 0.2)
        elif name.endswith(("bias", "_embedding")):
            value = normal(shape, 0.02)
        else:
            value = normal(shape, 1.0 / math.sqrt(shape[-1]))
        out[name] = value.to(dtype)
    return out

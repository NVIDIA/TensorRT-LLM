# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight loader: FLUX.3-klein ``variants/nvfp4`` / sm_107 / tp1.

`load(model, weights)` fills every parameter `transformer.Flux3KleinTransformer` declares from
the checkpoint's ``variants/nvfp4/model.safetensors`` (BFL tensor names; routing checked the
variant's config.json and hf_quant_config.json) and checks coverage both ways: every
parameter written, every checkpoint tensor consumed. Each tensor is moved to the model's device
before its transform.

Every transform produces the bytes the built-in (V1) loader leaves in its Linears for the same
tensor:

* **NVFP4 projections** (``NVFP4LinearMethod``): the E2M1 weight as stored; the per-16 E4M3
  block scales 128x4-swizzled (``block_scale_interleave``); ``input_scale`` = FP32(1 /
  checkpoint input_scale), the activation quantize multiplier; ``alpha`` = FP32(checkpoint
  input_scale) * FP32(weight_scale_2). QKV is ``[q ; k ; v]``: weights stacked, each
  projection's swizzled scales back to back, one input scale and alpha per projection (V1's
  Prims-TS packing). gate_up is the package's ``mlp_in`` (``[gate | up]`` rows, as V1's fused
  gate/up projection loads it).
* **BF16 projections**: QKV is ``cat([wq, wk, wv])``, gate_up the package's ``mlp_in``.
* **The output norm's projection** (``final_layer.image.adaLN_modulation.1``): its halves
  swapped from BFL's shift-first rows to V1's scale-first ones (``swap_norm_out_halves``).
* QK-norm scales, embedders, modulations and the output projection: BF16, as stored.

Klein Base (``flux-3-image-klein-base``, ``transformer.Flux3KleinBaseTransformer``) has the same
tensors without the flow map's ``ref_time_in``; its model has no target-time embedder, so
nothing reads or expects them.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

# V1 import (listed in the FLUX.3 V1 dependency test): the BFL -> V1 output-norm row order.
from tensorrt_llm._torch.visual_gen.models.flux3.transformer_flux3 import swap_norm_out_halves

from .transformer import (
    _EARLY_MODULATIONS,
    _EMBEDDERS,
    _SINGLE_MODULATIONS,
    IMAGE,
    IMAGE_COND,
    TEXT,
    Flux3KleinTransformer,
    _Block,
    _Linear,
    _NVFP4Linear,
)

_QKV = ("q_proj", "k_proj", "v_proj")
#: BFL's name of each per-modality module.
_BFL_EMBEDDERS = {IMAGE: "emb_in.image", IMAGE_COND: "emb_in.image_cond", TEXT: "txt_in"}
_BFL_MODES = {IMAGE: "image", IMAGE_COND: "image_cond", TEXT: "txt"}
_BFL_BLOCK_STACKS = (
    ("image_mode_blocks", "content_mode_blocks.image"),
    ("image_cond_mode_blocks", "content_mode_blocks.image_cond"),
    ("txt_mode_blocks", "txt_mode_blocks"),
    ("single_transformer_blocks", "single_blocks"),
)


class _Reader:
    """The package tensors, moved to the model's device on read; records what was read and
    which parameters were written."""

    def __init__(self, weights: dict[str, Tensor], device: torch.device):
        self.weights = weights
        self.device = device
        self.consumed: set[str] = set()
        self.written: set[int] = set()

    def __call__(self, key: str) -> Tensor:
        if key not in self.weights:
            raise ValueError(f"FLUX.3-klein variants/nvfp4 has no tensor {key}")
        self.consumed.add(key)
        return self.weights[key].to(self.device)

    def copy(self, dst: Tensor, src: Tensor, what: str) -> None:
        """Write one parameter (shape and dtype must match exactly)."""
        if dst.shape != src.shape or dst.dtype != src.dtype:
            raise ValueError(
                f"{what}: parameter {tuple(dst.shape)} {dst.dtype}, "
                f"source {tuple(src.shape)} {src.dtype}"
            )
        with torch.no_grad():
            dst.copy_(src)
        self.written.add(id(dst))

    def finish(self, model: nn.Module) -> None:
        unused = sorted(set(self.weights) - self.consumed)
        if unused:
            raise ValueError(f"package tensors no parameter reads: {unused[:8]} ({len(unused)})")
        missing = [name for name, p in model.named_parameters() if id(p) not in self.written]
        if missing:
            raise ValueError(f"parameters no package tensor wrote: {missing[:8]} ({len(missing)})")


def _nvfp4(read: _Reader, prefix: str) -> dict[str, Tensor]:
    """One package NVFP4 projection as ``NVFP4LinearMethod`` loads it (``load_weight_scales``
    and ``_finalize_nvfp4_scales``)."""
    weight_scale = read(prefix + ".weight_scale").contiguous().view(torch.uint8)
    input_scale = read(prefix + ".input_scale").reshape([])
    weight_scale_2 = read(prefix + ".weight_scale_2").reshape([])
    return {
        "weight": read(prefix + ".weight").view(torch.uint8),
        "weight_scale": torch.ops.trtllm.block_scale_interleave(weight_scale).reshape(-1),
        # The checkpoint stores amax / (448 * 6); the quantize multiplier is its inverse.
        "input_scale": (1.0 / input_scale).to(torch.float32).reshape(1),
        "alpha": (input_scale.float() * weight_scale_2.float()).reshape(1),
        "weight_scale_2": weight_scale_2.float().reshape(1),
    }


def _load_nvfp4_linear(module: _NVFP4Linear, read: _Reader, prefix: str) -> None:
    projection = _nvfp4(read, prefix)
    for name in ("weight", "weight_scale", "input_scale", "alpha"):
        read.copy(getattr(module, name), projection[name], f"{prefix}.{name}")


def _load_nvfp4_block(block: _Block, read: _Reader, prefix: str) -> None:
    q, k, v = (_nvfp4(read, f"{prefix}.{name}") for name in _QKV)
    for name in ("weight", "weight_scale", "input_scale", "alpha", "weight_scale_2"):
        read.copy(
            getattr(block, f"qkv_{name}"),
            torch.cat([q[name], k[name], v[name]]),
            f"{prefix} qkv {name}",
        )
    _load_nvfp4_linear(block.out, read, prefix + ".attn_out")
    _load_nvfp4_linear(block.gate_up, read, prefix + ".mlp_in")
    _load_nvfp4_linear(block.down, read, prefix + ".mlp_out")
    _load_norms(block, read, prefix)


def _load_bf16_block(block: _Block, read: _Reader, prefix: str) -> None:
    qkv = torch.cat([read(f"{prefix}.{name}.weight") for name in _QKV])
    for name, src in (
        ("qkv_weight", qkv),
        ("out_weight", read(prefix + ".attn_out.weight")),
        ("gate_up_weight", read(prefix + ".mlp_in.weight")),
        ("down_weight", read(prefix + ".mlp_out.weight")),
    ):
        read.copy(getattr(block, name), src.to(torch.bfloat16), f"{prefix} {name}")
    _load_norms(block, read, prefix)


def _load_norms(block: _Block, read: _Reader, prefix: str) -> None:
    for name, key in (("norm_q", "query_norm"), ("norm_k", "key_norm")):
        read.copy(
            getattr(block, name),
            read(f"{prefix}.norm.{key}.scale").to(torch.bfloat16),
            f"{prefix} {name}",
        )


def load(model: Flux3KleinTransformer, weights: dict[str, Tensor]) -> None:
    """Fill ``model`` from the package tensors ``weights``; ValueError on any mismatch."""
    device = model.proj_out.weight.device
    read = _Reader(weights, device)

    def linear(module: _Linear, key: str) -> None:
        read.copy(module.weight, read(key).to(torch.bfloat16), key)

    for name, attr in _EMBEDDERS.items():
        linear(getattr(model, attr), f"{_BFL_EMBEDDERS[name]}.weight")
    for embedder, bfl in (
        ("timestep_embedder", "time_in"),
        ("target_timestep_embedder", "ref_time_in"),
    ):
        module = getattr(model, embedder)
        if module is None:
            # Klein Base mode: no flow-map target time, so no ref_time_in in the package.
            continue
        linear(module.linear_1, f"{bfl}.in_layer.weight")
        linear(module.linear_2, f"{bfl}.out_layer.weight")
    for attrs, stage in ((_EARLY_MODULATIONS, "early"), (_SINGLE_MODULATIONS, "single")):
        for name, attr in attrs.items():
            linear(
                getattr(model, attr).linear,
                f"{stage}_stream_modulations.{_BFL_MODES[name]}.lin.weight",
            )
    key = "final_layer.image.adaLN_modulation.1.weight"
    read.copy(
        model.norm_out.linear.weight,
        swap_norm_out_halves(read(key)).to(torch.bfloat16),
        key,
    )
    linear(model.proj_out, "final_layer.image.linear.weight")

    for stack, bfl in _BFL_BLOCK_STACKS:
        for i, block in enumerate(getattr(model, stack)):
            if block.nvfp4:
                _load_nvfp4_block(block, read, f"{bfl}.{i}")
            else:
                _load_bf16_block(block, read, f"{bfl}.{i}")
    read.finish(model)
    # Frees the transforms' temporaries.
    torch.cuda.empty_cache()

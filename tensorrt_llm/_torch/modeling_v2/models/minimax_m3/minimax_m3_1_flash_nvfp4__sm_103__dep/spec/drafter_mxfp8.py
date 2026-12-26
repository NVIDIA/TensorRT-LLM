# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark drafter's decoder-layer projections as MXFP8 x MXFP8 Linears on the checkpoint's MXFP8 weights.

The drafter checkpoint ships qkv / o / gate_up / down as MXFP8 (E4M3 codes, one UE8M0 scale per 32 columns) and the
stock drafter dequantizes them to BF16 at load, so every draft pass streams twice the weight bytes. Under attention DP
each of those projections becomes an `MXFP8LinearMethod` Linear (dynamic MXFP8 activation, fp32 accumulation) on
the MXFP8 form of its loaded BF16 weight, and the BF16 weight is released: drafts only, the target verifies every
token. The MXFP8 form is recovered from the BF16 weight (`ops.mxfp8_recover.mxfp8_from_bf16`: per 32-column block
the smallest power-of-two scale that fits its amax, checked to dequantize back to the same BF16 bits), so the GEMM
reads the checkpoint's values. The context K/V projection (the fused GEMM of `precompute_context_kv`) stays BF16:
its fused weight is built from the BF16 weights before the conversion.
"""

from __future__ import annotations

from typing import Iterator, Tuple

import torch

from tensorrt_llm._torch.modules.linear import Linear, MXFP8LinearMethod, UnquantizedLinearMethod
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

from ...ops.mxfp8_recover import mxfp8_from_bf16

#: (sub-module, fused projection) of every drafter layer converted.
PROJECTIONS = (
    ("self_attn", "qkv_proj"),
    ("self_attn", "o_proj"),
    ("mlp", "gate_up_proj"),
    ("mlp", "down_proj"),
)
BLOCK = 32


def projections(draft_model) -> Iterator[Tuple[str, Linear]]:
    for i, layer in enumerate(draft_model.model.layers):
        for sub, attr in PROJECTIONS:
            yield f"layers.{i}.{sub}.{attr}", getattr(getattr(layer, sub), attr)


def install(draft_model) -> int:
    """Convert every drafter projection (module docstring); returns how many. Raises when a projection is not an
    unsharded bias-free BF16 Linear whose weight is an exact MXFP8 dequantization."""
    converted = []
    for name, linear in projections(draft_model):
        if (
            linear.tp_size != 1
            or linear.bias is not None
            or linear.dtype != torch.bfloat16
            or type(getattr(linear, "quant_method", None)) is not UnquantizedLinearMethod
        ):
            raise RuntimeError(
                f"the MiniMax-M3.1 sm_103 DEP drafter projection {name} is not an unsharded bias-free BF16 Linear"
            )
        recovered = mxfp8_from_bf16(linear.weight.data)
        if recovered is None:
            raise RuntimeError(
                f"the MiniMax-M3.1 sm_103 DEP drafter projection {name} is not an MXFP8 dequantization"
            )
        converted.append((linear, recovered))
    # The context K/V projection keeps the BF16 fused weight: build it from the BF16 weights now.
    draft_model._build_fused_kv_buffers()
    for linear, (codes, scales) in converted:
        device = linear.weight.device
        method = MXFP8LinearMethod()
        linear.quant_config = QuantConfig(quant_algo=QuantAlgo.MXFP8, group_size=BLOCK)
        with torch.device(device):
            method.create_weights(
                linear, linear.in_features, linear.out_features, False, linear.dtype
            )
        linear.weight.data.copy_(codes)
        method._store_scale(linear, scales)
        method.process_weights_after_loading(linear)
        linear.quant_method = method
    torch.cuda.empty_cache()
    return len(converted)

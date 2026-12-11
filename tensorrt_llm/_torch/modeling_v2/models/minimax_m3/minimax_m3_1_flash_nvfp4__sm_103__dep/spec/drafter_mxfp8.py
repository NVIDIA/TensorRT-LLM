# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark drafter's qkv / o / gate_up / down projections as MXFP8 x MXFP8 Linears under attention DP.

The drafter checkpoint ships these projections as MXFP8 (E4M3 codes, one UE8M0 scale per 32 columns) and the stock
drafter dequantizes them to BF16 at load, so every draft pass streams twice the weight bytes. Here each projection runs
as an MXFP8 Linear (`MXFP8LinearMethod`: dynamic MXFP8 activation, fp32 accumulation) on the checkpoint's MXFP8
weight. The weight's MXFP8 form is recovered from the loaded BF16 weight (`ops.mxfp8_recover`), which is exact and
checked to dequantize back to the same BF16 bits; nothing is converted unless every projection passes that check.

The context K/V projection (the drafter's fused BF16 K/V weight) is built from the BF16 weights before the conversion
and stays BF16. The drafts change (the activation is quantized); the target verifies every token.
"""

from __future__ import annotations

from typing import Iterator, List, Optional, Tuple

import torch

from tensorrt_llm.logger import logger
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

from ...ops.mxfp8_recover import BLOCK, mxfp8_from_bf16

_TAG = "[M3.1 sm103 DEP] DRAFTER_MXFP8"

# (sub-module, projection) of every drafter decoder layer this converts.
PROJECTIONS = (
    ("self_attn", "qkv_proj"),
    ("self_attn", "o_proj"),
    ("mlp", "gate_up_proj"),
    ("mlp", "down_proj"),
)


def projections(draft_model) -> Iterator[Tuple[str, torch.nn.Module]]:
    """(name, Linear) of every drafter projection this converts."""
    layers = getattr(getattr(draft_model, "model", None), "layers", None) or []
    for i, layer in enumerate(layers):
        for sub, attr in PROJECTIONS:
            yield f"layers.{i}.{sub}.{attr}", getattr(getattr(layer, sub, None), attr, None)


def decline_reason(draft_model, enable_attention_dp: bool) -> Optional[str]:
    """Why the drafter's projections stay BF16, or None when every one of them may convert."""
    from tensorrt_llm._torch.modules.linear import MXFP8LinearMethod, UnquantizedLinearMethod

    if draft_model is None:
        return "no drafter"
    if not enable_attention_dp:
        return "needs attention DP"
    if not MXFP8LinearMethod().use_cutlass:
        return "no MXFP8 x MXFP8 GEMM op on this build"
    found = False
    for name, linear in projections(draft_model):
        found = True
        if linear is None:
            return f"{name} is missing"
        if (
            getattr(linear, "tp_size", 1) != 1
            or getattr(linear, "bias", None) is not None
            or getattr(linear, "dtype", None) != torch.bfloat16
            or type(getattr(linear, "quant_method", None)) is not UnquantizedLinearMethod
        ):
            return f"{name} is not an unsharded bias-free BF16 Linear"
        if linear.weight.shape[1] % BLOCK:
            return f"{name} in_features {linear.weight.shape[1]} is not a multiple of {BLOCK}"
    return None if found else "the drafter has no decoder layers"


def _recover(
    draft_model,
) -> Tuple[Optional[List[Tuple[torch.nn.Module, torch.Tensor, torch.Tensor]]], str]:
    """The MXFP8 form of every projection, or (None, why) when one of them is not an exact MXFP8 dequantization."""
    forms = []
    for name, linear in projections(draft_model):
        rec = mxfp8_from_bf16(linear.weight.data)
        if rec is None:
            return None, f"{name} is not an exact MXFP8 dequantization"
        forms.append((linear, rec[0], rec[1]))
    return forms, ""


def _convert(linear, codes: torch.Tensor, scales: torch.Tensor) -> int:
    """Swap `linear` to `MXFP8LinearMethod` on the given E4M3 codes and row-major UE8M0 scales; its bytes."""
    from tensorrt_llm._torch.modules.linear import MXFP8LinearMethod

    device = linear.weight.device
    method = MXFP8LinearMethod()
    linear.quant_config = QuantConfig(quant_algo=QuantAlgo.MXFP8, group_size=BLOCK)
    with torch.device(device):
        method.create_weights(linear, linear.in_features, linear.out_features, False, linear.dtype)
    linear.weight.data.copy_(codes.to(device))
    # The swizzled 128x4 scale layout the MXFP8 GEMMs read (as MXFP8LinearMethod lays out a loaded scale).
    swizzled = torch.ops.trtllm.block_scale_interleave(scales.to(device).contiguous()).flatten()
    if swizzled.numel() != linear.weight_scale.numel():
        raise RuntimeError(
            f"{_TAG}: swizzled scale size {swizzled.numel()} does not match the buffer {linear.weight_scale.numel()}"
        )
    linear.weight_scale.data.copy_(swizzled)
    linear.quant_method = method
    return linear.weight.numel() + linear.weight_scale.numel()


def install(draft_model, enable_attention_dp: bool, rank: int) -> Tuple[int, str]:
    """Convert every drafter projection, or none; returns (projections converted, engagement)."""
    why = decline_reason(draft_model, enable_attention_dp)
    if why is None:
        forms, why = _recover(draft_model)
    else:
        forms = None
    if forms is None:
        logger.warning(f"{_TAG} not taken on rank {rank}: {why}; the drafter stays BF16")
        return 0, f"not taken ({why})"
    # The context K/V projection keeps the BF16 fused weight: build it now, from the BF16 weights.
    build = getattr(draft_model, "_build_fused_kv_buffers", None)
    if callable(build):
        build()
    bf16_bytes = sum(linear.weight.numel() * linear.weight.element_size() for linear, _, _ in forms)
    mx_bytes = 0
    for linear, codes, scales in forms:
        mx_bytes += _convert(linear, codes, scales)
    torch.cuda.empty_cache()
    layers = len(draft_model.model.layers)
    state = (
        f"{len(forms)} projections (qkv / o / gate_up / down of {layers} layers) MXFP8 x MXFP8 "
        f"({bf16_bytes / 2**30:.2f} -> {mx_bytes / 2**30:.2f} GiB); context K/V projection BF16"
    )
    logger.info(f"{_TAG} engaged on rank {rank}: {state}")
    return len(forms), state

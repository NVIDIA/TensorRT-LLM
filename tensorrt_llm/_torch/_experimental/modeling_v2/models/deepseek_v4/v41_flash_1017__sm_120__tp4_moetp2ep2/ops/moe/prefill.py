# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Entry points of the czie routed-MoE prefill path (prefill_mx) for this target's W4A8 MXFP4 x MXFP8 CUTLASS MoE.

Gate-and-fallback: every entry returns None when it does not apply, and the caller then runs the existing
CUTLASS ``fused_moe`` path unchanged. See INTEGRATION_PREFILL.md for the hook.

* ``prepare_routed_moe_prefill(experts)`` (load time, outside capture): the weight / scale views
  (``weights.MoeFp4Weights``, no device memory: the kernels read TRT-LLM's swizzled scales in place) and the native
  TMA descriptors. Returns the views or None.
* ``warmup_routed_moe_prefill(experts)`` (before serving, outside capture): runs every bucket once so the Triton
  specializations are compiled before a request needs them.
* ``routed_moe_prefill(experts, x, router_logits, input_ids)``: routes with the layer's own routing method and
  returns this rank's routed output (BF16 [T, D], to be all-reduced like CUTLASS's), or None.
* ``routed_moe_prefill_routed(experts, x, token_selected_experts, token_final_scales)``: the same with the routing
  already done (for a hook inside the CUTLASS leaf's ``run_moe``).

The gate (``prefill_layer_reason`` once per layer, ``takes_prefill`` per call): SM12x device; the layer is the W4A8
MXFP4 x MXFP8 CUTLASS leaf with SwiGLU (no alpha / beta / post-SiLU clamp, uniform clamp), no expert bias, no
LoRA, no load balancer (slots == experts), BF16, unpadded hidden; the call is BF16 [T, hidden] contiguous with
T * top_k > 2048 (czie: T >= 342 at top-6; decode-sized calls belong to the decode paths); outside CUDA-graph
capture unless the layer was prepared.
"""

from __future__ import annotations

from typing import Optional

import torch

from . import prefill_mx as _mx
from . import weights as _wts

_READY_ATTR = "_czie_prefill_ready"
_REASON_ATTR = "_czie_prefill_reason"

# Token counts the warmup runs: two per bucket ('small' T < 1280, 'mid' < 3072, 'large' < 6144, 'xlarge' at
# top-6 / 384 experts), one with T * top_k a multiple of 16 and one not, so the common Triton int
# specializations of every kernel are compiled.
WARM_TOKENS = (343, 352, 1281, 1296, 3073, 3088, 6145, 6160)


def _backend(experts):
    return getattr(experts, "backend", experts)


def _swiglu_limit(backend) -> Optional[float]:
    """The layer's uniform SwiGLU clamp (0.0: none), or None when it is per-expert non-uniform."""
    clamp = getattr(backend, "act_clamp", None)
    if clamp is None:
        return 0.0
    if isinstance(clamp, torch.Tensor):
        vals = clamp.float().flatten()
        if vals.numel() == 0:
            return 0.0
        first = float(vals[0])
        if not bool(torch.all(vals == first)):
            return None
        clamp = first
    clamp = float(clamp)
    return 0.0 if clamp == float("inf") else clamp


def prefill_layer_reason(experts) -> str:
    """Why this layer cannot take the czie prefill path, or '' when it can (cached on the backend)."""
    backend = _backend(experts)
    cached = getattr(backend, _REASON_ATTR, None)
    if cached is not None:
        return cached
    reason = _layer_reason(experts, backend)
    setattr(backend, _REASON_ATTR, reason)
    return reason


def _layer_reason(experts, backend) -> str:
    from tensorrt_llm._torch.moe.fused_moe.quantization import W4A8MXFP4MXFP8CutlassFusedMoEMethod
    from tensorrt_llm._torch.utils import ActivationType

    if not torch.cuda.is_available():
        return "no CUDA"
    w = getattr(backend, "w3_w1_weight", None)
    if w is None or not w.is_cuda or torch.cuda.get_device_capability(w.device)[0] != 12:
        return "not an SM12x CUDA layer"
    if not isinstance(getattr(backend, "quant_method", None), W4A8MXFP4MXFP8CutlassFusedMoEMethod):
        return "not the W4A8 MXFP4 x MXFP8 CUTLASS layout"
    if getattr(backend, "activation_type", None) != ActivationType.Swiglu:
        return "activation is not SwiGLU"
    if getattr(backend, "act_alpha", None) is not None or getattr(backend, "act_beta", None) is not None:
        return "SwiGLU alpha/beta are not supported"
    if getattr(backend, "act_clamp_after_silu", False):
        return "post-SiLU clamp is not supported"
    if _swiglu_limit(backend) is None:
        return "per-expert SwiGLU clamp is not uniform"
    if getattr(backend, "w3_w1_bias", None) is not None or getattr(backend, "w2_bias", None) is not None:
        return "expert bias is not supported"
    if getattr(backend, "_moe_lora_enabled", False):
        return "routed-expert LoRA is not supported"
    if getattr(experts, "layer_load_balancer", None) is not None or getattr(backend, "layer_load_balancer", None):
        return "the load balancer remaps expert slots"
    if getattr(backend, "num_slots", backend.num_experts) != backend.num_experts:
        return "expert slots differ from experts"
    if getattr(backend, "dtype", None) not in (None, torch.bfloat16):
        return "dtype is not bfloat16"
    if getattr(backend, "unpadded_hidden_size", None) not in (None, backend.hidden_size):
        return "hidden size is padded"
    if backend.hidden_size % 128 or backend.intermediate_size_per_partition % 128:
        return "hidden/intermediate size not a multiple of 128"
    return ""


def prepare_routed_moe_prefill(experts) -> Optional[_wts.MoeFp4Weights]:
    """Load-time preparation (after the layer's weights and scales are loaded and swizzled, before KV-cache sizing
    and CUDA-graph capture): the weight / scale views and the native TMA descriptors. None when the layer is not
    eligible."""
    if prefill_layer_reason(experts):
        return None
    backend = _backend(experts)
    w = _wts.moe_fp4_weights(backend)
    if w is None:
        return None
    from . import prefill_native as _nat

    if _nat.device_supported(w.w1):
        _nat.prepare_maps(w.w1, w.w3, w.w2)
    setattr(backend, _READY_ATTR, w.src_key)
    return w


def _ready(backend, w: _wts.MoeFp4Weights) -> bool:
    return getattr(backend, _READY_ATTR, None) == w.src_key


def takes_prefill(experts, x: torch.Tensor) -> bool:
    """Host-side per-call gate (no device work)."""
    if not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_contiguous():
        return False
    if torch.compiler.is_compiling():  # host-side shape decisions and raw Triton launches: eager / graphs only
        return False
    backend = _backend(experts)
    if x.shape[1] != getattr(backend, "hidden_size", -1):
        return False
    top_k = experts.routing_method.experts_per_token
    if x.shape[0] * top_k <= _mx.DECODE_MAX_PAIRS:
        return False
    if prefill_layer_reason(experts):
        return False
    if torch.cuda.is_current_stream_capturing():
        w = _wts.moe_fp4_weights(backend, create=False)
        return w is not None and _ready(backend, w)
    return True


def routed_moe_prefill_routed(experts, x: torch.Tensor, token_selected_experts: torch.Tensor,
                              token_final_scales: torch.Tensor) -> Optional[torch.Tensor]:
    """This rank's routed output (BF16 [T, hidden]) of x with the given routing (global expert ids int32
    [T, top_k], FP32 weights [T, top_k], routed scaling included), or None (caller falls back)."""
    if not takes_prefill(experts, x):
        return None
    backend = _backend(experts)
    w = _wts.moe_fp4_weights(backend)
    if w is None:
        return None
    if not _ready(backend, w) and not torch.cuda.is_current_stream_capturing():
        prepare_routed_moe_prefill(experts)
    limit = _swiglu_limit(backend)
    full_inter = int(getattr(backend, "intermediate_size", w.inter * getattr(backend, "tp_size", 1)))
    return _mx.moe_prefill_mx(
        x, token_final_scales, token_selected_experts, w.e0, w.w1, w.s1, w.w3, w.s3, w.w2, w.s2, float(limit),
        n_routed=int(backend.num_experts), partial_fp32=w.inter < full_inter, y_dtype=torch.bfloat16)


def routed_moe_prefill(experts, x: torch.Tensor, router_logits: torch.Tensor,
                       input_ids: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
    """Gate first (host only), then route with the layer's routing method, then run; None when not taken (nothing
    has been routed or launched then)."""
    if not takes_prefill(experts, x):
        return None
    indices, weights = experts.routing_method.apply(router_logits, input_ids)
    return routed_moe_prefill_routed(experts, x, indices, weights)


def warmup_routed_moe_prefill(experts, token_counts=WARM_TOKENS) -> int:
    """Run the path once per token count with synthetic activations and routing (outside capture), compiling
    every bucket's Triton kernels and building the TMA descriptors. Returns the number of calls run."""
    if prefill_layer_reason(experts) or torch.cuda.is_current_stream_capturing():
        return 0
    if prepare_routed_moe_prefill(experts) is None:
        return 0
    backend = _backend(experts)
    top_k = experts.routing_method.experts_per_token
    dev = backend.w3_w1_weight.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(0)
    runs = 0
    for t in token_counts:
        if t * top_k <= _mx.DECODE_MAX_PAIRS:
            continue
        x = (torch.randn(t, backend.hidden_size, device=dev, generator=gen) * 0.5).to(torch.bfloat16)
        idx = torch.rand(t, backend.num_experts, device=dev, generator=gen).argsort(dim=1)[:, :top_k]
        wts = torch.rand(t, top_k, device=dev, generator=gen)
        out = routed_moe_prefill_routed(experts, x, idx.to(torch.int32), wts)
        runs += out is not None
        del x, idx, wts, out
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()  # hand the warmup's temporaries back before the KV-cache is sized
    return runs

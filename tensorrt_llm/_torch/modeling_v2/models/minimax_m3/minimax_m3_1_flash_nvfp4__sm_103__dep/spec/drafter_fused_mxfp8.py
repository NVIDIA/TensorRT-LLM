# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark drafter's MXFP8 projections take their input already quantized by its producer (`DrafterFusedMxfp8`):

* `norm`: the add + RMSNorm before qkv_proj (input_layernorm) and before the MLP's gate_up_proj
  (post_attention_layernorm) runs as the decoder layers' add + RMSNorm + MXFP8 kernel
  (`m31_d16p_norm.fused_add_rmsnorm_mxfp8`). It leaves x and the residual as FlashInfer's fused add + RMSNorm does
  and writes, in the same launch, the E4M3 rows and swizzled UE8M0 scales the projection's own quantize would write;
  those are offered to the projection (`handoff`), whose GEMM then reads them.
* `mlp`: the MLP's SwiGLU runs as the shared expert's SwiGLU + MXFP8 kernel
  (`m31_swiglu_mxfp8.swiglu_mxfp8`), which writes the BF16 output of `torch.ops.trtllm.silu_and_mul` and its MXFP8
  form; the MXFP8 form is offered to down_proj.

`install` hands them to the in-tree `DFlashWorker` hooks (`enable_fused_norm_mxfp8` and `enable_drafter_mlp`).
`sites` fixes, once the drafter projections are MXFP8, which norms and MLPs the hooks take: those whose stock
forward runs FlashInfer's fused add + RMSNorm or GatedMLP's unfused SwiGLU into an MXFP8 projection. Per call a hook
decides on shapes, dtypes and layouts only, and returns None, having written nothing, for operands it does not take;
the stock lines then run.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE
from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
from tensorrt_llm._torch.modules.linear import Linear, MXFP8LinearMethod
from tensorrt_llm._torch.modules.rms_norm import RMSNorm
from tensorrt_llm._torch.utils import is_torch_compiling

from .. import handoff
from ..deployment import HIDDEN_SIZE
from ..layers.kernels import m31_d16p_norm as _d16p
from ..layers.kernels import m31_swiglu_mxfp8 as _swiglu
from ..layers.kernels import solopt_mxfp8_pins as _pins
from ..layers.kernels.constants import ENABLE_PDL

#: The rows up to which a drafter forward takes the fused add + RMSNorm (the decoder layers' decode range).
NORM_MAX_ROWS = 256
#: The byte alignment of x and the residual the fused add + RMSNorm is compiled for.
NORM_ALIGN = 128


def _plain_norm(norm) -> bool:
    """An RMSNorm whose forward with a residual runs FlashInfer's fused add + RMSNorm with plain weight scaling."""
    return (
        IS_FLASHINFER_AVAILABLE
        and isinstance(norm, RMSNorm)
        and type(norm).forward is RMSNorm.forward
        and not norm.use_gemma
        and not norm.use_cuda_tile
        and not (norm.is_nvfp4 and norm.nvfp4_scale is not None)
        and not norm.fp8_per_token_out
        and norm.fp8_scale is None
        and not norm.return_hp_output
        and norm.weight.dtype == torch.bfloat16
        and tuple(norm.weight.shape) == (HIDDEN_SIZE,)
        and norm.weight.is_contiguous()
    )


def _mxfp8_consumer(linear: Optional[Linear], in_features: int) -> bool:
    """An MXFP8 CUTLASS projection of `in_features` inputs, given the hand-off method."""
    method = getattr(linear, "quant_method", None)
    return (
        isinstance(method, MXFP8LinearMethod)
        and method.use_cutlass
        and linear.in_features == in_features
        and handoff.install(linear)
    )


def _unfused_swiglu_mlp(mlp) -> bool:
    """A GatedMLP whose forward runs gate_up_proj, `silu_and_mul` (BF16 out) and an MXFP8 down_proj, with an
    intermediate width the SwiGLU kernel tiles."""
    if not (
        isinstance(mlp, GatedMLP)
        and type(mlp).forward is GatedMLP.forward
        and not mlp.split_gate_up
        and mlp.activation is F.silu
    ):
        return False
    down = mlp.down_proj
    width = down.in_features
    return (
        not down.has_fp8_qdq
        and not down.has_w4a8_nvfp4_fp8
        and not mlp._can_fuse_gate_up_swiglu()
        and not mlp._can_fuse_swiglu_fp8_quant()
        and not mlp._can_fuse_swiglu_nvfp4_quant()
        and getattr(mlp.gate_up_proj, "out_features", None) == 2 * width
        and (2 * width) % 512 == 0
        and _mxfp8_consumer(down, width)
    )


class DrafterFusedMxfp8:
    """The two hooks (module docstring) over the norms and MLPs `sites` found."""

    def __init__(self, consumers: Dict[RMSNorm, Linear], mlps) -> None:
        self._consumers = consumers
        self._mlps = frozenset(mlps)

    def norm(
        self, norm: RMSNorm, consumer: Optional[Linear], x: torch.Tensor, residual: torch.Tensor
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """`norm(x, residual)` in place, the MXFP8 form of the new x offered to `consumer`; returns (x, residual),
        or None for a norm / consumer pair or operands it does not take."""
        if not (
            consumer is not None
            and self._consumers.get(norm) is consumer
            and not is_torch_compiling()
            and x.dim() == 2
            and x.dtype == torch.bfloat16
            and residual.dtype == torch.bfloat16
            and residual.shape == x.shape
            and 0 < x.shape[0] <= NORM_MAX_ROWS
            and x.is_contiguous()
            and residual.is_contiguous()
            and x.data_ptr() % NORM_ALIGN == 0
            and residual.data_ptr() % NORM_ALIGN == 0
        ):
            return None
        act_e4m3, act_sf = _d16p.fused_add_rmsnorm_mxfp8(
            x,
            residual,
            norm.weight,
            norm.variance_epsilon,
            enable_pdl=ENABLE_PDL,
            consumer=consumer,
        )
        handoff.offer(consumer, x, act_e4m3, act_sf)
        return x, residual

    def mlp(
        self, layer_mlp: GatedMLP, x: torch.Tensor, final_all_reduce_params
    ) -> Optional[torch.Tensor]:
        """`layer_mlp(x, final_all_reduce_params=...)` with the SwiGLU's MXFP8 form offered to down_proj, or None for
        an MLP or input it does not take."""
        if not (
            layer_mlp in self._mlps
            and not is_torch_compiling()
            and x.dim() == 2
            and x.dtype == torch.bfloat16
            and 0 < x.shape[0] <= _swiglu.MAX_ROWS
        ):
            return None
        down = layer_mlp.down_proj
        h1 = layer_mlp.gate_up_proj(x)
        limit = layer_mlp.swiglu_limit
        # Released early only for a down_proj that runs the waiting weight-first GEMM on the offered input.
        early = ENABLE_PDL and _pins.offered_input_early_producer(down, int(h1.shape[0]))
        h2, act_e4m3, act_sf = _swiglu.swiglu_mxfp8(
            h1,
            alpha=1.0 if layer_mlp.swiglu_alpha is None else float(layer_mlp.swiglu_alpha),
            beta=0.0 if layer_mlp.swiglu_beta is None else float(layer_mlp.swiglu_beta),
            # silu_and_mul clamps only for a positive limit.
            limit=float(limit) if limit is not None and limit > 0.0 else None,
            enable_pdl=ENABLE_PDL,
            early_launch=early,
        )
        if early:
            _pins.note_early_producer(act_e4m3)
        handoff.offer(down, h2, act_e4m3, act_sf)
        return down(h2, all_reduce_params=final_all_reduce_params, layer_idx=layer_mlp.layer_idx)


def sites(draft_model) -> DrafterFusedMxfp8:
    """The hooks over the norms and MLPs of `draft_model` they take (after `drafter_mxfp8.install`); each consumer
    projection gets the hand-off."""
    consumers = {}
    mlps = []
    for layer in draft_model.model.layers:
        qkv = layer.self_attn.qkv_proj
        if _plain_norm(layer.input_layernorm) and _mxfp8_consumer(qkv, HIDDEN_SIZE):
            consumers[layer.input_layernorm] = qkv
        gate_up = getattr(layer.mlp, "gate_up_proj", None)
        if _plain_norm(layer.post_attention_layernorm) and _mxfp8_consumer(gate_up, HIDDEN_SIZE):
            consumers[layer.post_attention_layernorm] = gate_up
        if _unfused_swiglu_mlp(layer.mlp):
            mlps.append(layer.mlp)
    return DrafterFusedMxfp8(consumers, mlps)


def install(worker, draft_model) -> int:
    """Install both hooks on `worker` for `draft_model` (after `drafter_mxfp8.install`); returns how many norm and
    MLP sites they take."""
    hooks = sites(draft_model)
    taken = 0
    if hooks._consumers and worker.enable_fused_norm_mxfp8(draft_model, hooks.norm):
        taken += len(hooks._consumers)
    if hooks._mlps and worker.enable_drafter_mlp(draft_model, hooks.mlp):
        taken += len(hooks._mlps)
    return taken

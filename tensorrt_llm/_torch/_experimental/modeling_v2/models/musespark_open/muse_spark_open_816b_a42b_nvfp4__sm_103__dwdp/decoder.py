# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DWDP target's decoder layer: the built-in layer's context forward for one TP1 instance, with
the residual joins as target-owned ops.

A DWDP context instance is TP1: no sequence-parallel arm, no TP reduction. ``DwdpDecoderLayer``
re-classes the built-in ``MuseSparkOpenDecoderLayer`` (``dwdp_joins``) and writes out that
layer's forward for such a call -- the same calls on the same tensors, in the same order and
NVTX ranges -- with the two residual joins above 128 rows owned by ``ops/fusions/residual_join``
instead of the built-in model's ``MUSESPARK_OPEN_CTX_FUSIONS`` branches:

* the attention-side join also writes the router's FP32 input, which the layer hands to its MoE
  (``router_input_f32``), so the router GEMM needs no cast;
* the FFN-side join stores DFlash's BF16 capture of the updated residual when the step captures
  this layer (``capture_slice``), replacing the stock capture's cast and copy.

At or below 128 rows, and on any call with ``sp_num_tokens`` (never on a DWDP instance), the
built-in calls run. Numerics: bitwise the built-in layer with the switch on (the ops' kernels are
the built-in ones).
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import torch

from tensorrt_llm._torch.models import modeling_musespark_open as _builtin
from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenDecoderLayer
from tensorrt_llm.logger import logger

from .dispatch import TAG
from .ops.fusions.residual_join import (
    MIN_ROWS,
    fused_operands,
    join_router_input_rows,
    residual_join_rows,
)


def capture_slice(
    spec_metadata: Any, layer_idx: int, hidden_states: torch.Tensor
) -> Optional[torch.Tensor]:
    """The ``[rows, hidden]`` BF16 column slice DFlash captures ``layer_idx`` into, or None (then the stock
    capture): the built-in ``_capture_slice``."""
    if spec_metadata is None or hidden_states.ndim != 2 or hidden_states.shape[0] < MIN_ROWS:
        return None
    from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata

    if (
        type(spec_metadata).maybe_capture_hidden_states
        is not DFlashSpecMetadata.maybe_capture_hidden_states
    ):
        return None
    buf = getattr(spec_metadata, "captured_hidden_states", None)
    index = getattr(spec_metadata, "_layer_to_idx", {}).get(layer_idx)
    rows, hidden = hidden_states.shape
    if (
        buf is None
        or index is None
        or buf.dtype != torch.bfloat16
        or buf.ndim != 2
        or not buf.is_contiguous()
        or buf.device != hidden_states.device
        or rows > buf.shape[0]
        or (index + 1) * hidden > buf.shape[1]
    ):
        return None
    return buf[:rows, index * hidden : (index + 1) * hidden]


class DwdpDecoderLayer(MuseSparkOpenDecoderLayer):
    """The built-in decoder layer whose TP1 context forward runs the target's residual joins.

    Never constructed: ``install_dwdp_joins`` re-classes the built-in layers, so the module tree,
    parameters and names stay the built-in model's. Adds no state.
    """

    def forward(
        self,
        position_ids: torch.IntTensor,
        hidden_states: torch.Tensor,
        attn_metadata,
        precomputed_attn_input: Optional[torch.Tensor] = None,
        next_layer_norm=None,
        sp_num_tokens: Optional[int] = None,
        **kwargs,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        if sp_num_tokens is not None:
            return super().forward(
                position_ids,
                hidden_states,
                attn_metadata,
                precomputed_attn_input=precomputed_attn_input,
                next_layer_norm=next_layer_norm,
                sp_num_tokens=sp_num_tokens,
                **kwargs,
            )
        with self.nvtx("pre_qkv_proj_norm"):
            if precomputed_attn_input is not None:
                attn_input = precomputed_attn_input
            elif self.add_attn._preqkv_norm_fp32:
                attn_input = _builtin._rmsnorm_fp32_in(hidden_states, self.pre_qkv_proj_norm)
            else:
                attn_input = self.pre_qkv_proj_norm(hidden_states.to(self.dtype))
        with self.nvtx("attn"):
            self.self_attn._sp_tail_split = False
            try:
                attn_out = self.self_attn(
                    position_ids=position_ids,
                    hidden_states=attn_input,
                    attn_metadata=attn_metadata,
                    overlap_sp_output_projection=False,
                    pad_sp_output_projection=False,
                    **kwargs,
                )
            finally:
                self.self_attn._sp_tail_split = False
        with self.nvtx("norm_add_attn"):
            router_input_f32 = None
            if isinstance(attn_out, _builtin.SplitProjection):
                hidden_states, ffn_input = self._sp_tail_pipeline(self, hidden_states, attn_out)
            else:
                eps = self.post_attn_norm.variance_epsilon
                if fused_operands(self.add_attn, hidden_states, attn_out, self.pre_ffn_norm, None):
                    hidden_states, ffn_input, router_input_f32 = join_router_input_rows(
                        self.add_attn, hidden_states, attn_out, eps, self.pre_ffn_norm
                    )
                else:
                    hidden_states, ffn_input = self.add_attn._add_after_rmsnorm_and_norm(
                        hidden_states, attn_out, eps, self.pre_ffn_norm
                    )
        with self.nvtx("moe"):
            if router_input_f32 is not None:
                ffn_out = self.feed_forward(
                    ffn_input, attn_metadata, router_input_f32=router_input_f32
                )
            else:
                ffn_out = self.feed_forward(ffn_input, attn_metadata)
        captured = False
        with self.nvtx("norm_add_ffn"):
            next_attn_input = None
            eps = self.post_ffn_norm.variance_epsilon
            if next_layer_norm is not None:
                gain = self.post_ffn_norm.gain()
                capture_out = capture_slice(
                    kwargs.get("spec_metadata"), self.layer_idx, hidden_states
                )
                if fused_operands(self.add_ffn, hidden_states, ffn_out, next_layer_norm, gain):
                    if capture_out is not None:
                        hidden_states, next_attn_input, captured = residual_join_rows(
                            self.add_ffn,
                            hidden_states,
                            ffn_out,
                            eps,
                            next_layer_norm,
                            gain,
                            capture_out=capture_out,
                        )
                    else:
                        hidden_states, next_attn_input = residual_join_rows(
                            self.add_ffn, hidden_states, ffn_out, eps, next_layer_norm, gain
                        )
                elif capture_out is not None:
                    hidden_states, next_attn_input, captured = (
                        self.add_ffn._add_after_rmsnorm_and_norm(
                            hidden_states,
                            ffn_out,
                            eps,
                            next_layer_norm,
                            gain,
                            capture_out=capture_out,
                        )
                    )
                else:
                    hidden_states, next_attn_input = self.add_ffn._add_after_rmsnorm_and_norm(
                        hidden_states, ffn_out, eps, next_layer_norm, gain
                    )
            else:
                hidden_states = self.add_ffn.add_after_rmsnorm(
                    hidden_states, ffn_out, eps, self.post_ffn_norm.gain()
                )
        # DFlash captures the FP32 residual, independently of prenorm carry.
        spec_metadata = kwargs.get("spec_metadata")
        if spec_metadata is not None and not captured:
            spec_metadata.maybe_capture_hidden_states(self.layer_idx, hidden_states, None)
        if next_attn_input is not None:
            return hidden_states, next_attn_input
        return hidden_states


def install_dwdp_joins(model, plan, compute_capability=None) -> int:
    """``dwdp_joins``: every decoder layer of the built-in text model runs ``DwdpDecoderLayer``'s forward.

    Returns the layer count.

    Raises:
        TypeError: if a layer is not exactly the built-in ``MuseSparkOpenDecoderLayer``.
    """
    layers = list(model.layers)
    for layer in layers:
        if type(layer) is not MuseSparkOpenDecoderLayer:
            raise TypeError(
                f"{TAG} dwdp_joins adopts the built-in MuseSparkOpenDecoderLayer, got "
                f"{type(layer).__name__}"
            )
    for layer in layers:
        layer.__class__ = DwdpDecoderLayer
    logger.info(
        f"{TAG} dwdp dwdp_joins installed on {len(layers)} layers: the residual joins above {MIN_ROWS - 1} rows run "
        f"ops/fusions/residual_join (attention side + router FP32 input, FFN side + DFlash capture)"
    )
    return len(layers)

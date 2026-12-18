# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A stage's layer loop with overlapped boundaries (``overlap.py``): the decoder layer split
into its attention half and its feed-forward half, with the built-in layer's calls.

``attn_half`` + ``ffn_half`` are ``MuseSparkOpenDecoderLayer.forward`` without sequence
parallelism (refused under pipeline parallelism), cut after the attention-side join: the same
modules, the same kernels, the same NVTX ranges, in the same order. At the cut the state is the
FP32 residual and the BF16 pre-FFN norm output -- the shapes and dtypes of the regular stage
boundary (the FP32 residual and the BF16 pre-QKV norm output of the next layer) -- so an
overlapped boundary ships the same message and the stage outputs keep their bits.

``run_layers`` is the stage loop of ``MuseSparkOpenModel._forward_pipeline_stage`` and
``CaptureCarry.forward_stage``: without an overlapped boundary it makes exactly their calls.
With one, a stage whose previous stage hands it the feed-forward half of that stage's last
layer first runs that half on the received state, and a stage that hands its last layer's
feed-forward half on stops after that layer's attention half.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import torch

from tensorrt_llm._torch.models import modeling_musespark_open as _builtin


def attn_half(
    layer: Any,
    position_ids: Optional[torch.Tensor],
    hidden_states: torch.Tensor,
    attn_metadata: Any,
    precomputed_attn_input: Optional[torch.Tensor] = None,
    **kwargs,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The layer's pre-QKV norm (or the received norm output), attention and attention-side
    join: ``(FP32 residual, BF16 pre-FFN norm output)``."""
    with layer.nvtx("pre_qkv_proj_norm"):
        if precomputed_attn_input is not None:
            attn_input = precomputed_attn_input
        elif layer.add_attn._preqkv_norm_fp32:
            attn_input = _builtin._rmsnorm_fp32_in(hidden_states, layer.pre_qkv_proj_norm)
        else:
            attn_input = layer.pre_qkv_proj_norm(hidden_states.to(layer.dtype))
    with layer.nvtx("attn"):
        layer.self_attn._sp_tail_split = False
        attn_out = layer.self_attn(
            position_ids=position_ids,
            hidden_states=attn_input,
            attn_metadata=attn_metadata,
            overlap_sp_output_projection=False,
            pad_sp_output_projection=False,
            **kwargs,
        )
    with layer.nvtx("norm_add_attn"):
        hidden_states, ffn_input = layer.add_attn._add_after_rmsnorm_and_norm(
            hidden_states, attn_out, layer.post_attn_norm.variance_epsilon, layer.pre_ffn_norm
        )
    return hidden_states, ffn_input


def ffn_half(
    layer: Any,
    hidden_states: torch.Tensor,
    ffn_input: torch.Tensor,
    attn_metadata: Any,
    next_layer_norm: Optional[Any] = None,
    **kwargs,
):
    """The layer's MoE and FFN-side join (with the next layer's pre-QKV norm when given) and
    the DFlash capture: the FP32 residual, and the BF16 next-layer norm output when
    ``next_layer_norm`` is given."""
    with layer.nvtx("moe"):
        ffn_out = layer.feed_forward(ffn_input, attn_metadata)
    captured = False
    with layer.nvtx("norm_add_ffn"):
        next_attn_input = None
        capture_out = None
        if (
            _builtin._CTX_FUSIONS
            and next_layer_norm is not None
            and type(layer.add_ffn) is _builtin.MuseSparkOpenGatedResidual
        ):
            capture_out = _builtin._capture_slice(
                kwargs.get("spec_metadata"), layer.layer_idx, hidden_states
            )
        if next_layer_norm is not None and capture_out is not None:
            hidden_states, next_attn_input, captured = layer.add_ffn._add_after_rmsnorm_and_norm(
                hidden_states,
                ffn_out,
                layer.post_ffn_norm.variance_epsilon,
                next_layer_norm,
                layer.post_ffn_norm.gain(),
                capture_out=capture_out,
            )
        elif next_layer_norm is not None:
            hidden_states, next_attn_input = layer.add_ffn._add_after_rmsnorm_and_norm(
                hidden_states,
                ffn_out,
                layer.post_ffn_norm.variance_epsilon,
                next_layer_norm,
                layer.post_ffn_norm.gain(),
            )
        else:
            hidden_states = layer.add_ffn.add_after_rmsnorm(
                hidden_states,
                ffn_out,
                layer.post_ffn_norm.variance_epsilon,
                layer.post_ffn_norm.gain(),
            )
    spec_metadata = kwargs.get("spec_metadata")
    if spec_metadata is not None and not captured:
        spec_metadata.maybe_capture_hidden_states(layer.layer_idx, hidden_states, None)
    if next_attn_input is not None:
        return hidden_states, next_attn_input
    return hidden_states


def _drop_router_handoff(layer: Any) -> None:
    """A join of ``context_router_input`` hands its FP32 router rows to the layer's MoE; on
    a stage that hands the MoE on, nothing reads them, so release them at once."""
    moe = getattr(layer, "feed_forward", None)
    if moe is not None and getattr(moe, "stage_router_input", None) is not None:
        moe.stage_router_input = None


def run_layers(
    core: Any,
    first: int,
    end: int,
    hidden_states: torch.Tensor,
    precomputed_attn_input: Optional[torch.Tensor],
    position_ids: Optional[torch.Tensor],
    attn_metadata: Any,
    **kwargs,
):
    """The stage's layers ``[first, end)`` of the built-in stage text model ``core``.

    Returns ``(hidden_states, second)``: after a last layer of the model ``second`` is None;
    otherwise it is the BF16 tensor of the boundary -- the next layer's pre-QKV norm output,
    or, when this stage hands its last layer's feed-forward half on, that layer's pre-FFN
    norm output.
    """
    layers = core.layers
    extra = getattr(core, "_pp_extra_ffn", ())
    dropped = getattr(core, "_pp_dropped_ffn", ())
    received_cut = bool(extra) and first - 1 in extra and _incoming_cut(core)
    if received_cut:
        # The received state is (residual after layer first-1's attention join, its pre-FFN
        # norm output): run that layer's feed-forward half into this stage's first layer.
        hidden_states, precomputed_attn_input = ffn_half(
            layers[first - 1],
            hidden_states,
            precomputed_attn_input,
            attn_metadata,
            next_layer_norm=layers[first].pre_qkv_proj_norm,
            **kwargs,
        )
    second = precomputed_attn_input
    for index in range(first, end):
        layer = layers[index]
        if index == end - 1 and index in dropped:
            hidden_states, second = attn_half(
                layer,
                position_ids,
                hidden_states,
                attn_metadata,
                precomputed_attn_input=precomputed_attn_input,
                **kwargs,
            )
            _drop_router_handoff(layer)
            return hidden_states, second
        next_norm = layers[index + 1].pre_qkv_proj_norm if index + 1 < len(layers) else None
        result = layer(
            position_ids=position_ids,
            hidden_states=hidden_states,
            attn_metadata=attn_metadata,
            precomputed_attn_input=precomputed_attn_input,
            next_layer_norm=next_norm,
            **kwargs,
        )
        if next_norm is None:
            hidden_states, precomputed_attn_input = result, None
        else:
            hidden_states, precomputed_attn_input = result
        second = precomputed_attn_input
    return hidden_states, second


def _incoming_cut(core: Any) -> bool:
    """Whether the previous stage handed this micro-batch's boundary layer at the cut.

    The static plan (``handoff``) always does. A per-micro-batch cut (``dynamic``) is decided
    by the scheduling rank and relayed with the scheduled batch, so every stage of the micro-batch
    reads the same decision without a device sync; that relay is not wired, and ``overlap``
    refuses a dynamic plan at construction.
    """
    return True

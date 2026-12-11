# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decoder layer's norms on the sm_103 DEP target: each add + RMSNorm also writes the quantized input of what
reads it.

Under attention DP no layer has a tensor-parallel all-reduce, so every norm is the plain add + RMSNorm. At a decode
step (at most ``limits.DECODE_MAX_ROWS`` rows per rank) the target runs it as one kernel that also writes:

* at a layer boundary into a layer: the next qkv_proj's MXFP8 input (``kernels.add_rmsnorm_mxfp8``), handed over with
  ``handoff.offer``;
* after a MoE layer: the same, with the layer's shared and routed outputs added in that kernel too
  (``kernels.add3_rmsnorm_mxfp8``): the MoE returns its shared output and leaves the routed one for the boundary norm,
  which adds them exactly as the stock ``shared.add_(routed)`` does;
* before a dense layer's MLP: the gate_up_proj's MXFP8 input;
* before a MoE layer: the MegaMoE routed experts' NVFP4 input, written into the launch bucket's staging
  (``megamoe.DepMegaMoe.staging_rows``), and the router's BF16x3 operand cat([x] * 3), taken by ``DepGate``
  (``kernels.add_rmsnorm_nvfp4``).

Every output byte is the stock norm's, quantize's, add's and ``torch.cat``'s; a call a kernel does not serve (more
rows, other shapes or dtypes, torch.compile, the last layer's final norm) runs the stock code. The shared expert keeps
its own quantize: it runs on the aux stream beside the routed path, off the critical path. A layer whose hidden states
the drafter captures keeps the stock add, so the capture sees the summed output.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.models.modeling_minimaxm3 import (
    MiniMaxM3DecoderLayer,
    MiniMaxM3Gate,
    MiniMaxM3MoE,
)
from tensorrt_llm._torch.modules.multi_stream_utils import maybe_execute_in_parallel
from tensorrt_llm._torch.modules.rms_norm import RMSNorm
from tensorrt_llm._torch.utils import EventType, is_torch_compiling
from tensorrt_llm.logger import logger

from . import handoff, megamoe
from .kernels import add3_rmsnorm_mxfp8 as _add3
from .kernels import add_rmsnorm_mxfp8 as _mx
from .kernels import add_rmsnorm_nvfp4 as _nv
from .limits import DECODE_MAX_ROWS, DepLimits

# The router's operand is this many BF16 copies of the norm (its split weight's terms).
ROUTER_TERMS = _nv.TERMS

_NEXT_QKV = "_dep_next_qkv"
_FFN_GATE_UP = "_dep_ffn_gate_up"
_LOGGED: set = set()


def _log_once(key: str, message: str) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(f"[M3.1 sm103 DEP] {message}")


def _plain_norm(norm) -> bool:
    return (
        isinstance(norm, RMSNorm)
        and not norm.use_gemma
        and not getattr(norm, "use_cuda_tile", False)
        and getattr(norm, "nvfp4_scale", None) is None
        and norm.weight.dtype == torch.bfloat16
    )


def _decode_rows(x: torch.Tensor, residual: Optional[torch.Tensor]) -> bool:
    return (
        residual is not None
        and not is_torch_compiling()
        and x.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and x.dim() == 2
        and residual.shape == x.shape
        and 0 < x.shape[0] <= DECODE_MAX_ROWS
        and x.is_contiguous()
        and residual.is_contiguous()
    )


def mxfp8_norm_ok(norm, consumer, x: torch.Tensor, residual: Optional[torch.Tensor]) -> bool:
    """Whether the add + RMSNorm of ``x`` and ``residual`` by ``norm`` runs the MXFP8 kernel for ``consumer``."""
    return (
        _mx.available()
        and consumer is not None
        and handoff.is_handoff(consumer)
        and consumer.quant_method.use_cutlass
        and _plain_norm(norm)
        and _decode_rows(x, residual)
        and x.shape[1] == consumer.in_features
    )


def mxfp8_norm(
    norm, consumer, x: torch.Tensor, residual: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    act_e4m3, act_sf = _mx.add_rmsnorm_mxfp8(
        x, residual, norm.weight, norm.variance_epsilon, enable_pdl=get_env_enable_pdl()
    )
    handoff.offer(consumer, x, act_e4m3, act_sf)
    return x, residual


def _next_qkv(layer):
    held = layer.__dict__.get(_NEXT_QKV)
    return held[0] if held else None


def _ffn_gate_up(layer):
    held = layer.__dict__.get(_FFN_GATE_UP)
    return held[0] if held else None


class DepGate(MiniMaxM3Gate):
    """``MiniMaxM3Gate`` that takes the router operand the pre-MoE norm wrote for its input."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        offered = self.__dict__.pop("_dep_router_cat", None)
        if (
            offered is not None
            and offered[0] is hidden_states
            and self.split_weight is not None
            and offered[1].shape[-1] == self.split_weight.shape[1]
        ):
            return torch.ops.trtllm.cublas_mm(
                offered[1], self.split_weight.t(), bias=None, out_dtype=torch.float32
            )
        return super().forward(hidden_states)


def _router_gate(layer, x: torch.Tensor) -> Optional[DepGate]:
    """The layer's gate when it runs the BF16x3 split-weight GEMM on cat([x] * 3), else None."""
    gate = getattr(getattr(layer, "block_sparse_moe", None), "gate", None)
    if not isinstance(gate, DepGate) or gate.split_weight is None:
        return None
    if (
        gate.split_weight.shape[1] != ROUTER_TERMS * gate.hidden_size
        or x.shape[1] != gate.hidden_size
    ):
        return None
    return gate


class DepMoE(MiniMaxM3MoE):
    """``MiniMaxM3MoE`` that, when its layer asks (``_dep_defer_add``), returns the shared output and leaves the routed
    one in ``_dep_deferred_routed`` for the boundary norm to add."""

    _dep_defer_add = False
    _dep_deferred_routed = None

    def forward(self, hidden_states, attn_metadata, final_all_reduce_params=None, lora_params=None):
        if not self._dep_defer_add or self.shared_experts is None or self.allreduce is not None:
            return super().forward(
                hidden_states,
                attn_metadata,
                final_all_reduce_params=final_all_reduce_params,
                lora_params=lora_params,
            )
        all_rank_num_tokens = attn_metadata.all_rank_num_tokens

        def _compute_routed_output():
            router_logits = self.gate(hidden_states)
            return self.experts(
                hidden_states,
                router_logits,
                all_rank_num_tokens=all_rank_num_tokens,
                use_dp_padding=False,
                lora_params=lora_params,
            )

        def _compute_shared_output():
            return self.shared_experts(hidden_states, lora_params=lora_params)

        routed_output, shared_output = maybe_execute_in_parallel(
            _compute_routed_output,
            _compute_shared_output,
            self.event_dict[EventType.Main],
            self.event_dict[EventType.MoeShared],
            self.aux_stream,
            disable_on_compile=True,
        )
        if (
            routed_output.shape == shared_output.shape
            and routed_output.dtype == shared_output.dtype
        ):
            self._dep_deferred_routed = routed_output
            return shared_output
        return shared_output.add_(routed_output)


class DepDecoderLayer(MiniMaxM3DecoderLayer):
    """``MiniMaxM3DecoderLayer`` whose norms write their readers' quantized inputs (module docstring)."""

    def _apply_next_layer_layernorm(self, hidden_states, residual):
        norm = self.next_layer_layernorm
        consumer = _next_qkv(self)
        if (
            norm is not None
            and not self.post_feed_forward_fusion
            and mxfp8_norm_ok(norm, consumer, hidden_states, residual)
        ):
            _log_once("boundary", "boundary add + RMSNorm writes the next qkv_proj's MXFP8 input")
            return mxfp8_norm(norm, consumer, hidden_states, residual)
        return super()._apply_next_layer_layernorm(hidden_states, residual)

    def _apply_pre_feed_forward_norm(self, hidden_states, residual):
        consumer = _ffn_gate_up(self)
        if not self.pre_feed_forward_fusion and mxfp8_norm_ok(
            self.post_attention_layernorm, consumer, hidden_states, residual
        ):
            _log_once("ffn", "pre-MLP add + RMSNorm writes the dense gate_up_proj's MXFP8 input")
            return mxfp8_norm(self.post_attention_layernorm, consumer, hidden_states, residual)
        return super()._apply_pre_feed_forward_norm(hidden_states, residual)

    def _pre_moe_norm(self, hidden_states, attn_metadata, residual):
        """The pre-MoE add + RMSNorm with the MegaMoE NVFP4 rows and the router operand, or None for the stock norm."""
        backend = megamoe.backend_of(self)
        if backend is not None:
            backend.clear_offer()
        norm = self.post_attention_layernorm
        scale = getattr(backend, "fc31_input_scale", None)
        if (
            backend is None
            or self.pre_feed_forward_fusion
            or not _nv.available()
            or not _plain_norm(norm)
            or not _decode_rows(hidden_states, residual)
            or not isinstance(scale, torch.Tensor)
            or scale.dtype != torch.float32
            or scale.numel() != 1
            or scale.device != hidden_states.device
            or hidden_states.shape[1] != backend.hidden_size
            or not _nv.supports(hidden_states.shape[1])
        ):
            return None
        rows, hidden = int(hidden_states.shape[0]), int(hidden_states.shape[1])
        moe_max = int(getattr(self.block_sparse_moe.experts, "moe_max_num_tokens", 0) or 0)
        views = backend.staging_rows(
            rows,
            attn_metadata.all_rank_num_tokens,
            moe_max,
            hidden_states.device,
            hidden_states.dtype,
        )
        if views is None or not _nv.output_views_ok(views[0], views[1], views[0].shape[0], hidden):
            return None
        gate = _router_gate(self, hidden_states)
        act_fp4, act_sf, rep = _nv.add_rmsnorm_nvfp4(
            hidden_states,
            residual,
            norm.weight,
            norm.variance_epsilon,
            scale,
            rep3=gate is not None,
            out_q=views[0],
            out_s=views[1],
            enable_pdl=get_env_enable_pdl(),
        )
        if gate is not None:
            gate._dep_router_cat = (hidden_states, rep)
        backend.offer(hidden_states, act_fp4, act_sf)
        _log_once(
            f"pre-moe {gate is not None}",
            "pre-MoE add + RMSNorm writes the MegaMoE NVFP4 staging rows"
            + (" and the router operand" if gate is not None else ""),
        )
        return hidden_states, residual

    def _addnorm_ok(self, hidden_states, residual, spec_metadata) -> bool:
        moe = self.block_sparse_moe
        return (
            isinstance(moe, DepMoE)
            and _add3.available()
            and self.next_layer_layernorm is not None
            and not self.post_feed_forward_fusion
            and moe.shared_experts is not None
            and moe.allreduce is None
            and not (spec_metadata is not None and spec_metadata.is_layer_capture(self.layer_idx))
            and mxfp8_norm_ok(self.next_layer_layernorm, _next_qkv(self), hidden_states, residual)
        )

    def _addnorm(self, hidden_states, routed, residual):
        norm, consumer = self.next_layer_layernorm, _next_qkv(self)
        if _add3.applicable(hidden_states, routed, residual) and mxfp8_norm_ok(
            norm, consumer, hidden_states, residual
        ):
            act_e4m3, act_sf = _add3.add3_rmsnorm_mxfp8(
                hidden_states,
                routed,
                residual,
                norm.weight,
                norm.variance_epsilon,
                enable_pdl=get_env_enable_pdl(),
            )
            handoff.offer(consumer, hidden_states, act_e4m3, act_sf)
            _log_once(
                "add3",
                "MoE shared + routed add runs inside the boundary add + RMSNorm + MXFP8 kernel",
            )
            return hidden_states, residual
        _log_once(
            "add3 fallback",
            f"MoE shared + routed add: stock add and boundary norm for a call the kernel does not serve "
            f"(shared {tuple(hidden_states.shape)}, routed {tuple(routed.shape)})",
        )
        hidden_states.add_(routed)
        return self._apply_next_layer_layernorm(hidden_states, residual)

    def forward_MoE(
        self, hidden_states, attn_metadata, residual, spec_metadata=None, lora_params=None
    ):
        fused = self._pre_moe_norm(hidden_states, attn_metadata, residual)
        if fused is None:
            hidden_states, residual = self._apply_pre_feed_forward_norm(hidden_states, residual)
        else:
            hidden_states, residual = fused
        moe = self.block_sparse_moe
        defer = self._addnorm_ok(hidden_states, residual, spec_metadata)
        if defer:
            moe._dep_defer_add = True
        try:
            hidden_states = moe(
                hidden_states,
                attn_metadata,
                final_all_reduce_params=self._feed_forward_all_reduce_params(),
                lora_params=lora_params,
            )
        finally:
            if defer:
                moe._dep_defer_add = False
        routed = getattr(moe, "_dep_deferred_routed", None)
        if routed is not None:
            moe._dep_deferred_routed = None
            return self._addnorm(hidden_states, routed, residual)
        if spec_metadata is not None and spec_metadata.is_layer_capture(self.layer_idx):
            spec_metadata.maybe_capture_hidden_states(self.layer_idx, hidden_states, residual)
        return self._apply_next_layer_layernorm(hidden_states, residual)


def _swap(module, stock: type, replacement: type) -> bool:
    if type(module) is stock:
        module.__class__ = replacement
    return type(module) is replacement


def install(layers: Iterable[torch.nn.Module], limits: DepLimits) -> Dict[str, int]:
    """Install the norm fusions on ``layers`` (the decoder layers, in order); returns engagement counts per item:
    ``linears`` (MXFP8 linears on the hand-off method), ``boundary`` (boundaries whose norm feeds the next qkv_proj),
    ``ffn`` (dense layers whose pre-MLP norm feeds gate_up_proj), ``add3`` (MoE layers whose add moves into the
    boundary norm), ``pre_moe`` (MoE layers whose pre-MoE norm stages the MegaMoE input) and ``router`` (gates taking
    the router operand). Call after the weights load and ``megamoe.install``."""
    del limits  # The kernels' row bounds are limits module constants.
    layers: List[torch.nn.Module] = list(layers)
    counts = dict(linears=0, boundary=0, ffn=0, add3=0, pre_moe=0, router=0)
    counts["linears"] = handoff.install(
        [getattr(layer, "self_attn", None) for layer in layers]
        + [getattr(layer, "mlp", None) for layer in layers]
        + [
            getattr(getattr(layer, "block_sparse_moe", None), "shared_experts", None)
            for layer in layers
        ]
    )
    if not (_mx.available() and _add3.available() and _nv.available()):
        reason = _mx.import_error() or "a norm kernel is unavailable"
        _log_once("kernels", f"norm fusions not installed: {reason!r}")
        return counts
    for idx, layer in enumerate(layers):
        if not _swap(layer, MiniMaxM3DecoderLayer, DepDecoderLayer):
            continue
        nxt = layers[idx + 1] if idx + 1 < len(layers) else None
        qkv = getattr(getattr(nxt, "self_attn", None), "qkv_proj", None)
        if (
            nxt is not None
            and layer.next_layer_layernorm is getattr(nxt, "input_layernorm", None)
            and handoff.is_handoff(qkv)
        ):
            layer.__dict__[_NEXT_QKV] = (qkv,)
            counts["boundary"] += 1
        moe = getattr(layer, "block_sparse_moe", None)
        if moe is None:
            gate_up = getattr(getattr(layer, "mlp", None), "gate_up_proj", None)
            if handoff.is_handoff(gate_up):
                layer.__dict__[_FFN_GATE_UP] = (gate_up,)
                counts["ffn"] += 1
            continue
        if _swap(moe, MiniMaxM3MoE, DepMoE) and layer.__dict__.get(_NEXT_QKV):
            counts["add3"] += 1
        if megamoe.is_installed(layer):
            counts["pre_moe"] += 1
            if _swap(moe.gate, MiniMaxM3Gate, DepGate):
                counts["router"] += 1
    return counts


def reserve(device: torch.device, hidden_size: int, limits: DepLimits) -> int:
    """Compile the norm kernels for ``device`` now, outside any CUDA graph capture; their outputs are allocated per
    call, so no buffer is reserved and this returns 0."""
    del limits
    if device.type != "cuda" or not (_mx.available() and _add3.available() and _nv.available()):
        return 0
    pdl = get_env_enable_pdl()
    with torch.cuda.device(device):
        _mx.compile_for(device, torch.bfloat16, hidden_size, pdl)
        _add3.compile_for(device, torch.bfloat16, hidden_size, pdl)
        _nv.compile_for(device, torch.bfloat16, hidden_size, pdl)
    return 0


def engagement(counts: Dict[str, int]) -> str:
    """One log line of ``install``'s counts."""
    return (
        f"MXFP8 hand-off linears {counts.get('linears', 0)}, boundary norm -> qkv_proj {counts.get('boundary', 0)}, "
        f"dense pre-MLP norm -> gate_up_proj {counts.get('ffn', 0)}, shared + routed add in the boundary norm "
        f"{counts.get('add3', 0)}, pre-MoE norm -> MegaMoE staging {counts.get('pre_moe', 0)}, router operand "
        f"{counts.get('router', 0)}"
    )

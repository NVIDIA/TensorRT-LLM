# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1-Flash context (prefill) worker on 4 GB300 GPUs (sm_103).

Attention DP over all ranks, routed experts split EP4 on the MegaMoE CuTe DSL backend, NVFP4 KV and index-K caches.
Each rank runs attention, the norms, the dense MLPs and the shared expert at full width on its own requests; only the
MegaMoE launch exchanges tokens. Steps that fit a piecewise prefill CUDA graph run the compiled model with the built-in
layer bodies. Eager steps choose fused kernels by this rank's row count:

* layer boundary: the residual add + RMSNorm writes the next qkv_proj's MXFP8 input (rows 1..16384). For rows
  257..16384 it also does the MoE's deferred shared + routed add and the MegaMoE top-k reduce.
* pre-MoE: the residual add + RMSNorm writes the routed experts' NVFP4 input into the MegaMoE staging rows, plus the
  router's replicated input (rows 1..256) or the shared expert's MXFP8 gate_up input (rows 257..16384).
* MoE: the shared expert runs on the MoeShared stream beside the routed experts (rows >= 2048); its SwiGLU writes the
  down projection's MXFP8 input.
* attention: the sparse prefill combine writes o_proj's MXFP8 input and skips its BF16 output.
* router: rows 8625..16384 compute the logits without the replicated input.

Routed experts are placed over the ranks at weight load (`expert_placement`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2._features import PrefillCudaGraph
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.models.checkpoints.base_weight_mapper import BaseWeightMapper
from tensorrt_llm._torch.models.modeling_minimaxm3 import (
    MiniMaxM3Attention,
    MiniMaxM3DecoderLayer,
    MiniMaxM3Gate,
    MiniMaxM3MoE,
    MiniMaxM3VLForConditionalGeneration,
    get_moe_layer_ids,
    get_text_config,
)
from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
from tensorrt_llm._torch.modules.multi_stream_utils import (
    do_multi_stream,
    maybe_execute_in_parallel,
    with_multi_stream,
)
from tensorrt_llm._torch.pyexecutor.runtime_hooks import CtxSrptAging, RuntimeHooks
from tensorrt_llm._torch.utils import EventType, is_torch_compiling
from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend
from tensorrt_llm.logger import logger

from ...._native import load_target_ops
from . import expert_placement as _placement
from . import megamoe as _megamoe
from . import msa_ctx as _msa_ctx
from . import mxfp8_linear as _mxfp8
from .kernels import add3_norm_mxfp8 as _add3_norm
from .kernels import lm_head as _lm_head
from .kernels import moe_tail as _moe_tail
from .kernels import norm_mxfp8 as _norm_mxfp8
from .kernels import norm_nvfp4 as _norm_nvfp4
from .kernels import norm_nvfp4_mxfp8 as _norm_nvfp4_mxfp8
from .kernels import router_split as _router_split
from .kernels import swiglu_mxfp8 as _swiglu_mxfp8

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from tensorrt_llm._torch.model_config import ModelConfig

# Raises NoTarget on a build without this target's native ops.
load_target_ops(__package__)

_SM = (10, 3)
_WORLD = 4
# Eager row bounds of the decode-sized and the prefill fused norms; _PREFILL_ROWS is the context max_num_tokens.
_SMALL_ROWS = 256
_PREFILL_ROWS = 16384
_SHARED_STREAM_MIN_ROWS = 2048


def _eager() -> bool:
    """True outside Dynamo tracing, the compiled model and CUDA graph capture. Dynamo is checked first, so nothing
    after it is traced.
    """
    return not (
        torch.compiler.is_compiling()
        or is_torch_compiling()
        or torch.cuda.is_current_stream_capturing()
    )


# ---------------------------------------------------------------------------------------------------------------------
# The sparse prefill's MXFP8 output for o_proj. The combine writes the MXFP8 pair of its output through `_c1_sink` and
# skips its BF16 store when `_c1_attach` armed the call. `_c1_offer` hands the pair to o_proj when o_proj reads the
# buffer the combine wrote.

_C1_STATE: Dict[str, Any] = {"pair": None, "rows": None}


def _c1_sink(
    out: torch.Tensor, xq: torch.Tensor, xsf: torch.Tensor, bf16_written: bool = True
) -> None:
    """Keep the combine's `(xq, xsf) = mxfp8_quantize(out)` for o_proj, keyed by `out`'s address and shape."""
    _C1_STATE["pair"] = (out.data_ptr(), tuple(out.shape), xq, xsf, bf16_written)


def _c1_skip_bf16(out: torch.Tensor) -> bool:
    """Whether the combine may skip storing `out`: the call is armed and `out` has all its rows. Disarms."""
    rows = _C1_STATE["rows"]
    _C1_STATE["rows"] = None
    return rows is not None and out.dim() >= 1 and int(out.shape[0]) == rows


_c1_sink.m31_c1 = True
_c1_sink.m31_c1_skip_bf16 = _c1_skip_bf16


def _c1_attach(attn: "_Dep4ctxAttention", rows: int, lora_params: Optional[dict]) -> None:
    """Arm this layer call for `rows` rows, unless LoRA reads o_proj's BF16 input."""
    _C1_STATE["pair"] = None
    _C1_STATE["rows"] = int(rows) if lora_params is None else None


def _c1_detach() -> None:
    """Drop the arm and the pair of a call that did not reach `_c1_offer`."""
    _C1_STATE["pair"] = None
    _C1_STATE["rows"] = None


def _c1_offer(o_proj, o: torch.Tensor) -> bool:
    """Hand o_proj the combine's MXFP8 copy of `o`; True when the combine skipped `o` (o_proj must take it)."""
    _C1_STATE["rows"] = None
    pending = _C1_STATE["pair"]
    if pending is None:
        return False
    _C1_STATE["pair"] = None
    ptr, shape, xq, xsf, bf16_written = pending
    if not (o.data_ptr() == ptr and tuple(o.shape) == shape and o.is_contiguous()):
        if not bf16_written:
            raise RuntimeError(
                "the sparse prefill combine skipped the BF16 attention output, but its MXFP8 copy does not match "
                f"o_proj's input (shape {tuple(o.shape)} vs {shape})"
            )
        return False
    # A skipped BF16 output leaves o_proj nothing else to read.
    _mxfp8.offer_quantized_input(o_proj, o, xq, xsf, required=not bf16_written)
    return not bf16_written


# ---------------------------------------------------------------------------------------------------------------------
# Layer classes, put on the built-in layers by `_install_layers`.


class _Dep4ctxGate(MiniMaxM3Gate):
    """The router; eager steps read the pre-MoE norm's replicated input when it was offered."""

    def offer_replicated_input(self, hidden_states: torch.Tensor, rep: torch.Tensor) -> None:
        """`rep` is `cat([hidden_states] * terms, -1)`, written by the pre-MoE norm."""
        self._dep4ctx_rep = (hidden_states, rep)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not _eager():
            return super().forward(hidden_states)
        offered = self.__dict__.pop("_dep4ctx_rep", None)
        if _router_split.router_split_applies(hidden_states, self.split_weight, self.hidden_size):
            return _router_split.router_split_logits(
                hidden_states, self.split_weight, self.hidden_size
            )
        terms = self.split_weight.shape[1] // self.hidden_size
        if offered is not None and offered[0] is hidden_states:
            rep = offered[1]
        else:
            rep = torch.cat([hidden_states] * terms, dim=-1)
        return torch.ops.trtllm.cublas_mm(
            rep, self.split_weight.t(), bias=None, out_dtype=torch.float32
        )


def _execute_in_parallel_ordered_free(
    fn0, fn1_into, out_shape, out_dtype, event0, event1, aux_stream
):
    """`maybe_execute_in_parallel` with fn1's output `out` owned by the calling stream.

    `out` is allocated before `event0.record()`, so it cannot reuse a block with calling-stream work still queued, and
    it is freed to the calling stream's pool without `record_stream`. fn1's temporaries stay on `aux_stream`. The
    calling stream waits for `aux_stream` even when fn1 raises, so `out` and fn1's operands outlive its queued work.
    """
    out = torch.empty(out_shape, dtype=out_dtype, device="cuda")
    event0.record()
    result0 = fn0()
    try:
        with torch.cuda.stream(aux_stream):
            event0.wait()
            result1 = fn1_into(out)
    finally:
        event1.record(aux_stream)
        event1.wait()
    return result0, result1


class _Dep4ctxMoE(MiniMaxM3MoE):
    """The MoE block. With `defer_add` it returns `(shared, routed)` and leaves the add, and the MegaMoE top-k reduce
    when the backend accepts that, to the boundary norm.
    """

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_metadata,
        final_all_reduce_params=None,
        lora_params: Optional[dict] = None,
        defer_add: bool = False,
    ):
        if not _eager():
            return super().forward(
                hidden_states,
                attn_metadata,
                final_all_reduce_params=final_all_reduce_params,
                lora_params=lora_params,
            )
        all_rank_num_tokens = attn_metadata.all_rank_num_tokens
        rows = int(hidden_states.shape[0])
        backend = self.experts.backend
        defer_reduce = defer_add and backend.m31_request_deferred_topk_reduce(rows)

        def compute_routed():
            router_logits = self.gate(hidden_states)
            return self.experts(
                hidden_states,
                router_logits,
                all_rank_num_tokens=all_rank_num_tokens,
                use_dp_padding=False,
                lora_params=lora_params,
            )

        def compute_shared():
            return self._shared_expert(hidden_states, lora_params)

        deferred = None
        try:
            if rows >= _SHARED_STREAM_MIN_ROWS and not do_multi_stream():
                down = self.shared_experts.down_proj
                with with_multi_stream(True):
                    routed_output, shared_output = _execute_in_parallel_ordered_free(
                        compute_routed,
                        lambda out: self._shared_into(compute_shared, out),
                        (rows, int(down.out_features)),
                        down.dtype,
                        self.event_dict[EventType.Main],
                        self.event_dict[EventType.MoeShared],
                        self.aux_stream,
                    )
            else:
                routed_output, shared_output = maybe_execute_in_parallel(
                    compute_routed,
                    compute_shared,
                    self.event_dict[EventType.Main],
                    self.event_dict[EventType.MoeShared],
                    self.aux_stream,
                    disable_on_compile=True,
                )
        finally:
            # Clear the request even if the launch raised, so a later launch does not skip its reduce.
            if defer_reduce:
                deferred = backend.m31_take_deferred_topk_reduce()
        if deferred is not None:
            # The launch skipped its top-k reduce and did not write routed_output.
            routed_output = deferred
        if defer_add:
            return shared_output, routed_output
        return shared_output.add_(routed_output)

    def _shared_into(self, compute_shared, out: torch.Tensor) -> torch.Tensor:
        """Run the shared expert into `out`: down_proj writes it in place when it takes it, else it is copied in."""
        down = self.shared_experts.down_proj
        _mxfp8.offer_output(down, out)
        try:
            result = compute_shared()
        finally:
            _mxfp8.withdraw_output(down)
        if not (
            result.data_ptr() == out.data_ptr()
            and result.shape == out.shape
            and result.stride() == out.stride()
        ):
            out.copy_(result.reshape(out.shape))
        return out

    def _shared_expert(
        self, hidden_states: torch.Tensor, lora_params: Optional[dict]
    ) -> torch.Tensor:
        """The eager shared expert; without LoRA its SwiGLU also writes down_proj's MXFP8 input."""
        mlp = self.shared_experts
        if lora_params:
            return mlp(hidden_states, lora_params=lora_params)
        h1 = mlp.gate_up_proj(hidden_states)
        if _swiglu_mxfp8.applicable(h1):
            h2, act_e4m3, act_sf = _swiglu_mxfp8.swiglu_mxfp8(
                h1,
                alpha=float(mlp.swiglu_alpha),
                beta=float(mlp.swiglu_beta),
                limit=mlp.swiglu_limit,
                enable_pdl=self._enable_pdl,
            )
            _mxfp8.offer_quantized_input(mlp.down_proj, h2, act_e4m3, act_sf)
        else:
            h2 = mlp._apply_activation(h1)
        return mlp.down_proj(h2, all_reduce_params=None, layer_idx=mlp.layer_idx)


class _Dep4ctxDecoderLayer(MiniMaxM3DecoderLayer):
    """A decoder layer whose eager norms hand their consumers the quantized operands (see the module docstring)."""

    def _dep4ctx_init(self, next_qkv_proj, enable_pdl: bool) -> None:
        # The next layer's qkv_proj (None for the last layer), kept out of the registered child modules.
        object.__setattr__(self, "_next_qkv_proj", next_qkv_proj)
        self._enable_pdl = enable_pdl

    def _boundary_quantizes(self, hidden_states: torch.Tensor, residual: torch.Tensor) -> bool:
        """Whether this layer's boundary norm writes the next qkv_proj's MXFP8 input on this (eager) call."""
        return (
            self._next_qkv_proj is not None
            and self.next_layer_layernorm is not None
            and residual is not None
            and hidden_states.is_contiguous()
            and residual.is_contiguous()
            and 0 < int(hidden_states.shape[0]) <= _PREFILL_ROWS
        )

    def _apply_next_layer_layernorm(
        self, hidden_states: torch.Tensor, residual: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        norm = self.next_layer_layernorm
        if norm is None:
            return hidden_states, residual
        if not (_eager() and self._boundary_quantizes(hidden_states, residual)):
            return norm(hidden_states, residual)
        act_e4m3, act_sf = _norm_mxfp8.fused_add_rmsnorm_mxfp8(
            hidden_states,
            residual,
            norm.weight,
            norm.variance_epsilon,
            enable_pdl=self._enable_pdl,
        )
        _mxfp8.offer_quantized_input(self._next_qkv_proj, hidden_states, act_e4m3, act_sf)
        return hidden_states, residual

    def _apply_pre_feed_forward_norm(
        self, hidden_states: torch.Tensor, residual: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The norm before the dense MLP (and the compiled MoE); eager dense steps of up to _SMALL_ROWS rows also
        write gate_up's MXFP8 input.
        """
        norm = self.post_attention_layernorm
        if self.mlp is None or not _eager():
            return norm(hidden_states, residual)
        # Drop an input the previous layer offered that this attention did not project.
        _mxfp8.withdraw_quantized_input(self.self_attn.qkv_proj)
        if not 0 < int(hidden_states.shape[0]) <= _SMALL_ROWS or not (
            hidden_states.is_contiguous() and residual.is_contiguous()
        ):
            return norm(hidden_states, residual)
        consumer = self.mlp.gate_up_proj
        act_e4m3, act_sf = _norm_mxfp8.fused_add_rmsnorm_mxfp8(
            hidden_states,
            residual,
            norm.weight,
            norm.variance_epsilon,
            enable_pdl=self._enable_pdl,
        )
        _mxfp8.offer_quantized_input(consumer, hidden_states, act_e4m3, act_sf)
        return hidden_states, residual

    def _pre_moe_norm(
        self, hidden_states: torch.Tensor, attn_metadata, residual: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The eager pre-MoE add + RMSNorm with the quantized outputs listed in the module docstring."""
        rows = int(hidden_states.shape[0])
        norm = self.post_attention_layernorm
        if not 0 < rows <= _PREFILL_ROWS or not (
            hidden_states.is_contiguous() and residual.is_contiguous()
        ):
            return norm(hidden_states, residual)
        moe = self.block_sparse_moe
        backend = moe.experts.backend
        out_q = out_s = None
        views = backend.solopt_direct_activation_dest(
            rows=rows,
            all_rank_num_tokens=attn_metadata.all_rank_num_tokens,
            moe_max_num_tokens=int(moe.experts.moe_max_num_tokens),
            device=hidden_states.device,
            output_dtype=hidden_states.dtype,
        )
        if views is not None and _norm_nvfp4.output_views_ok(
            views[0], views[1], int(views[0].shape[0]), int(hidden_states.shape[1])
        ):
            out_q, out_s = views
        if rows <= _SMALL_ROWS:
            act_fp4, act_sf, rep = _norm_nvfp4.fused_add_rmsnorm_nvfp4(
                hidden_states,
                residual,
                norm.weight,
                norm.variance_epsilon,
                backend.fc31_input_scale,
                out_q=out_q,
                out_s=out_s,
                enable_pdl=self._enable_pdl,
            )
            moe.gate.offer_replicated_input(hidden_states, rep)
        else:
            act_fp4, act_sf, act_e4m3, act_e8m0 = _norm_nvfp4_mxfp8.fused_add_rmsnorm_nvfp4_mxfp8(
                hidden_states,
                residual,
                norm.weight,
                norm.variance_epsilon,
                backend.fc31_input_scale,
                out_q=out_q,
                out_s=out_s,
                enable_pdl=self._enable_pdl,
            )
            _mxfp8.offer_quantized_input(
                moe.shared_experts.gate_up_proj, hidden_states, act_e4m3, act_e8m0
            )
            # Read on the shared expert's stream; held until forward_MoE has joined it.
            self._shared_mxfp8_hold = (act_e4m3, act_e8m0)
        backend.solopt_offer_nvfp4_input(hidden_states, act_fp4, act_sf)
        return hidden_states, residual

    def forward_MoE(
        self,
        hidden_states: torch.Tensor,
        attn_metadata,
        residual: torch.Tensor,
        spec_metadata=None,
        lora_params: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not _eager():
            return super().forward_MoE(
                hidden_states, attn_metadata, residual, spec_metadata, lora_params
            )
        # Drop a stale offer, as in _apply_pre_feed_forward_norm.
        _mxfp8.withdraw_quantized_input(self.self_attn.qkv_proj)
        hidden_states, residual = self._pre_moe_norm(hidden_states, attn_metadata, residual)
        defer_add = bool(
            _SMALL_ROWS < int(hidden_states.shape[0]) <= _PREFILL_ROWS
            and self._boundary_quantizes(hidden_states, residual)
        )
        try:
            out = self.block_sparse_moe(
                hidden_states,
                attn_metadata,
                final_all_reduce_params=self._feed_forward_all_reduce_params(),
                lora_params=lora_params,
                defer_add=defer_add,
            )
        finally:
            self.__dict__.pop("_shared_mxfp8_hold", None)
        if not defer_add:
            return self._apply_next_layer_layernorm(out, residual)
        shared, routed = out
        return self._add_and_boundary_norm(shared, routed, residual)

    def _add_and_boundary_norm(self, shared: torch.Tensor, routed, residual: torch.Tensor):
        """Shared + routed add and boundary add + RMSNorm in one kernel that writes the next qkv_proj's MXFP8 input.
        A `DeferredTopkReduce` `routed` is reduced in the same kernel.
        """
        norm, consumer = self.next_layer_layernorm, self._next_qkv_proj
        enable_pdl = self._enable_pdl
        if isinstance(routed, _moe_tail.DeferredTopkReduce):
            if not _moe_tail.rows_form_ok(routed.plane, routed.scores, shared, residual):
                routed.add_into(shared, enable_pdl)
                return self._apply_next_layer_layernorm(shared, residual)
            act_e4m3, act_sf = _moe_tail.topk_reduce_add_rmsnorm_mxfp8_rows(
                routed.plane,
                routed.scores,
                shared,
                residual,
                norm.weight,
                float(norm.variance_epsilon),
                enable_pdl=enable_pdl,
            )
        else:
            if not _add3_norm.addnorm_applicable(shared, routed, residual):
                shared.add_(routed)
                return self._apply_next_layer_layernorm(shared, residual)
            act_e4m3, act_sf = _add3_norm.fused_add3_rmsnorm_mxfp8(
                shared,
                routed,
                residual,
                norm.weight,
                norm.variance_epsilon,
                enable_pdl=enable_pdl,
            )
        _mxfp8.offer_quantized_input(consumer, shared, act_e4m3, act_sf)
        return shared, residual


class _Dep4ctxAttention(MiniMaxM3Attention):
    """Sparse attention with this ModelCore's fused QKV + NVFP4 index-K producer and, on eager steps, the MXFP8
    o_proj input from the sparse prefill.
    """

    def _sparse_forward(
        self,
        position_ids: torch.IntTensor,
        hidden_states: torch.Tensor,
        attn_metadata,
        all_reduce_params=None,
        **kwargs,
    ) -> torch.Tensor:
        if attn_metadata is None:
            raise RuntimeError(
                f"MiniMax-M3.1 sparse forward (layer {self.layer_idx}) requires attn_metadata"
            )
        if is_torch_compiling():
            # Projection, norms, RoPE and cache writes in one opaque op over the cache views staged before compiling.
            kv_cache, index_k_cache, kv_scale_cache = attn_metadata.msa_layer_cache_tensors[
                self.layer_idx
            ]
            q, idx_q = torch.ops.trtllm.minimax_m3_fused_sparse_qkv_producer(
                hidden_states,
                position_ids,
                kv_cache,
                index_k_cache,
                kv_scale_cache,
                attn_metadata.msa_out_cache_loc,
                self.layer_idx_str,
            )
            o = self._forward_attention_core(q, None, None, idx_q, None, attn_metadata)
            return self.o_proj(o, all_reduce_params=all_reduce_params)
        packed = self.qkv_proj(hidden_states)
        produced = self._fused_fp8_qkv_indexer_norm_rope_kv_insert(
            packed, position_ids, attn_metadata
        )
        if produced is None:
            raise RuntimeError(
                f"MiniMax-M3.1 sparse forward (layer {self.layer_idx}): the fused QKV + index producer declined"
            )
        q, idx_q = produced
        _c1_attach(self, q.shape[0], kwargs.get("lora_params"))
        try:
            o = self._forward_attention_core(q, None, None, idx_q, None, attn_metadata)
        except BaseException:
            _c1_detach()
            raise
        c1_skipped = _c1_offer(self.o_proj, o)
        out = self.o_proj(o, all_reduce_params=all_reduce_params)
        if c1_skipped and _mxfp8.has_offered_input(self.o_proj):
            _mxfp8.withdraw_quantized_input(self.o_proj)
            raise RuntimeError(
                "o_proj did not take the sparse prefill's MXFP8 input, and the BF16 attention output it read "
                "instead was not written"
            )
        return out

    def _fused_fp8_qkv_indexer_norm_rope_kv_insert(
        self, packed, position_ids, attn_metadata, *, cache_tensors=None
    ):
        return _msa_ctx.qkv_indexer_norm_rope_kv_insert(
            self, packed, position_ids, attn_metadata, cache_tensors=cache_tensors
        )


class _Dep4ctxLogitsProcessor(LogitsProcessor):
    """Last-token logits; eager steps use this ModelCore's LM head kernel (bitwise `lm_head(x).float()`) when it
    takes the rows."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_head,
        attn_metadata,
        return_context_logits: bool = False,
        *,
        keep_lm_head_dtype: bool = False,
    ) -> torch.Tensor:
        if not (
            return_context_logits
            or keep_lm_head_dtype
            or attn_metadata is None
            or is_torch_compiling()
        ):
            last_tokens = torch.cumsum(attn_metadata.seq_lens_cuda, dim=0, dtype=torch.long) - 1
            logits = _lm_head.logits(hidden_states[last_tokens], lm_head)
            if logits is not None:
                return logits
        return super().forward(
            hidden_states,
            lm_head,
            attn_metadata,
            return_context_logits,
            keep_lm_head_dtype=keep_lm_head_dtype,
        )


def _install_layers(model: torch.nn.Module, enable_pdl: bool) -> None:
    """Put this ModelCore's layer classes on the built-in layers (same state, this ModelCore's methods); their fused
    kernels launch with programmatic dependent launch when `enable_pdl` is set."""
    layers = list(model.layers)
    for idx, layer in enumerate(layers):
        layer.__class__ = _Dep4ctxDecoderLayer
        next_qkv = layers[idx + 1].self_attn.qkv_proj if idx + 1 < len(layers) else None
        layer._dep4ctx_init(next_qkv, enable_pdl)
        layer.self_attn.__class__ = _Dep4ctxAttention
        moe = layer.block_sparse_moe
        if moe is not None:
            moe.__class__ = _Dep4ctxMoE
            moe._enable_pdl = enable_pdl
            moe.gate.__class__ = _Dep4ctxGate


def _check_layers(model: torch.nn.Module) -> None:
    """Raise unless the loaded layers are what the eager paths above assume."""
    problems = []
    for layer in model.layers:
        idx = layer.layer_idx
        norms = [layer.input_layernorm, layer.post_attention_layernorm]
        for norm in norms + [model.norm]:
            if norm.use_gemma or norm.weight.dtype != torch.bfloat16:
                problems.append(f"layer {idx}: a Gemma or non-BF16 RMSNorm")
        attn = layer.self_attn
        consumers = [attn.qkv_proj, attn.o_proj]
        if int(attn.o_proj.in_features) != int(attn.num_heads) * int(attn.head_dim):
            problems.append(f"layer {idx}: o_proj in_features is not the attention width")
        moe = layer.block_sparse_moe
        if moe is None:
            consumers.append(layer.mlp.gate_up_proj)
        else:
            mlp = moe.shared_experts
            consumers += [mlp.gate_up_proj, mlp.down_proj]
            if (
                mlp.split_gate_up
                or mlp._can_fuse_gate_up_swiglu()
                or mlp._can_fuse_swiglu_fp8_quant()
            ):
                problems.append(
                    f"layer {idx}: the shared expert does not run the unfused gate_up -> SwiGLU -> down_proj"
                )
            gate, backend = moe.gate, moe.experts.backend
            if gate.split_weight is None or gate.split_weight.shape[1] != (
                _norm_nvfp4.TERMS * gate.hidden_size
            ):
                problems.append(
                    f"layer {idx}: the router weight is not split into {_norm_nvfp4.TERMS} terms"
                )
            scale = getattr(backend, "fc31_input_scale", None)
            if not (
                isinstance(scale, torch.Tensor)
                and scale.dtype == torch.float32
                and scale.numel() == 1
            ):
                problems.append(f"layer {idx}: the MegaMoE backend has no scalar FP32 input scale")
        for linear in consumers:
            if not _mxfp8.takes_offered_input(linear):
                problems.append(
                    f"layer {idx}: {linear.__class__.__name__} is not on the MXFP8 linear method"
                )
    if problems:
        raise ValueError(
            "the MiniMax-M3.1 sm_103 DEP4 context ModelCore does not run this checkpoint: "
            + "; ".join(sorted(set(problems)))
        )


def deployment_mismatch(mapping: Any, moe_backend: Any) -> Optional[str]:
    """Why `mapping` / `moe_backend` is not the DEP4 context worker's deployment, or None."""
    if not (
        mapping.enable_attention_dp
        and mapping.world_size == _WORLD
        and mapping.tp_size == _WORLD
        and mapping.moe_ep_size == _WORLD
        and mapping.moe_tp_size == 1
        and mapping.pp_size == 1
        and mapping.cp_size == 1
    ):
        return (
            f"world {mapping.world_size} tp {mapping.tp_size} moe_ep {mapping.moe_ep_size} "
            f"moe_tp {mapping.moe_tp_size} "
            f"pp {mapping.pp_size} cp {mapping.cp_size} attention_dp {mapping.enable_attention_dp} is not attention "
            "DP over 4 ranks with EP4 experts"
        )
    if str(moe_backend).upper() != "MEGAMOE_CUTEDSL":
        return f"MoE backend {moe_backend}, not MEGAMOE_CUTEDSL"
    return None


def _piecewise_or_disabled_prefill_cuda_graph(feature: PrefillCudaGraph) -> bool:
    """Piecewise or no prefill graph. A breakable graph's eager attention break would write an MXFP8 o_proj input the
    captured o_proj does not read."""
    return feature.backend != PrefillCudaGraphBackend.BREAKABLE


@PrefillCudaGraph.supported(when=_piecewise_or_disabled_prefill_cuda_graph)
class ModelingV2MiniMaxM31FlashNvfp4Sm103Dep4ctx(MiniMaxM3VLForConditionalGeneration):
    """MiniMax-M3.1-Flash DEP4 context worker on sm_103 (see the module docstring).

    Construction refuses other devices and deployments; routing checks the rest (NVFP4 KV and index-K caches, the fused
    QKV + index projection, no speculative decoding, the disaggregated context role).
    """

    # Besides the MSA classes: in-flight KV sends count as live work and are reaped before the transfer timeout check;
    # the KV cache estimation probes are built without a host tier; the GPU tier is mapped in pieces of up to 512 MiB;
    # shortest-uncached-first ordering ages a waiting context request after 128 scheduling passes without progress (or
    # 512 since its arrival), and aging starts one prefill at a time, the started aged ones first.
    runtime_hooks = RuntimeHooks(
        **_msa_ctx.runtime_hooks_fields(),
        kv_send_reap=True,
        kv_estimation_without_host_tier=True,
        kv_gpu_phys_piece_max_mib=512,
        ctx_srpt_aging=CtxSrptAging(max_wait_passes=128, from_progress=True),
    )

    def __init__(self, model_config: "ModelConfig[PretrainedConfig]"):
        capability = torch.cuda.get_device_capability()
        if capability != _SM:
            raise ValueError(
                f"the MiniMax-M3.1 sm_103 DEP4 context ModelCore runs on sm_{_SM[0]}{_SM[1]}, the device is "
                f"sm_{capability[0]}{capability[1]}"
            )
        mismatch = deployment_mismatch(model_config.mapping, model_config.moe_backend)
        if mismatch is not None:
            raise NoTarget(
                f"the MiniMax-M3.1 sm_103 DEP4 context ModelCore does not serve this deployment: {mismatch}"
            )
        _, moe_layer_ids = get_moe_layer_ids(get_text_config(model_config.pretrained_config))
        _placement.check_moe_layers(moe_layer_ids)
        # Before any MoE layer sizes its workspaces.
        _megamoe.prepare()
        super().__init__(model_config)
        _install_layers(self.model, get_env_enable_pdl())
        self.logits_processor.__class__ = _Dep4ctxLogitsProcessor
        _msa_ctx.install_at_construction(self.model.layers)
        _megamoe.install_at_construction(self)
        self._dep4ctx_installed = False

    def load_weights(
        self,
        weights: Dict,
        weight_mapper: Optional[BaseWeightMapper] = None,
        params_map: Optional[Dict[str, str]] = None,
        allow_partial_loading: bool = False,
    ) -> None:
        """Load the checkpoint with the routed experts permuted to their slots."""
        super().load_weights(
            _placement.permute_expert_weights(weights),
            weight_mapper=weight_mapper,
            params_map=params_map,
            allow_partial_loading=allow_partial_loading,
        )

    def cache_derived_state(self) -> None:
        """After the built-in derived state, install the MXFP8 linear method, MegaMoE and MSA context state once."""
        super().cache_derived_state()
        if self._dep4ctx_installed:
            return
        self._dep4ctx_installed = True
        linears = _mxfp8.install(self)
        moe = _megamoe.install(self)
        msa = _msa_ctx.install(self.model.layers)
        for layer in self.model.layers:
            layer.self_attn.attn.msa_sparse_out_mxfp8_sink = _c1_sink
        _check_layers(self.model)
        rank = self.model_config.mapping.rank
        logger.info(
            f"[M3.1 sm103 DEP4 ctx] rank {rank}: MXFP8 linear method on {linears} projections; MegaMoE {moe}; "
            f"MSA context {msa}"
        )


__all__ = ["ModelingV2MiniMaxM31FlashNvfp4Sm103Dep4ctx", "deployment_mismatch"]

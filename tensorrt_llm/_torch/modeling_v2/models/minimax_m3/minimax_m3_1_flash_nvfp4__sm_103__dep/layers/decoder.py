# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decode step of each decoder layer: its norms, router, shared expert and MoE tail, fused with the kernels in
`kernels/`.

Under attention DP no layer boundary carries an all-reduce, so every boundary is a plain add + RMSNorm, and the MegaMoE
backend returns its routed rows already combined across ranks. On a decode step (at most `DECODE_MAX_ROWS` rows) a
MoE layer runs:

1. Pre-MoE norm (`DepDecoderLayer._norm_nvfp4_moe`): the post-attention add + RMSNorm also writes the routed
   experts' NVFP4 activation (straight into the MegaMoE launch bucket's staging when the backend offers it) and, where
   the router reads `cat([x] * 3)`, that replicated operand; the activation is offered to the backend
   (`solopt_offer_nvfp4_input`). Where the staged router chain takes the step, the norm releases the chain's launch
   right after its own grid-dependency wait.
2. Router (`DepMoE._router_logits`): the one-launch router chain (`router_stage.router_chain_stage`) computes the
   FP32 logits and writes the step's routes into the launch bucket's staging; otherwise the gate's cuBLAS GEMM on the
   replicated operand.
3. Routed experts beside the shared expert. The shared expert's gate_up weight is interleaved in 32-row gate / up
   groups at load; on a decode graph its pinned GEMM's epilogue applies the SwiGLU and writes the down projection's
   MXFP8 input, otherwise its SwiGLU kernel writes that input (`DepMoE._shared_expert`).
4. MoE tail (`DepDecoderLayer._topk_reduce_norm`): the MegaMoE launch leaves its top-k reduce to the next boundary
   norm, which runs the reduce, the shared + routed add, the residual add + RMSNorm and the next qkv_proj's MXFP8
   input as one kernel. On the speculative decoder's capture layers that kernel also stores the new residual rows into
   the capture buffer.

Every fused kernel writes the bytes of the unfused sequence it fuses. A call whose shapes a kernel does not serve runs
the stock sequence. Dense layers take the boundary-norm hand-offs only.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch

from tensorrt_llm._torch.attention.backends import AttentionMetadata
from tensorrt_llm._torch.models.modeling_minimaxm3 import (
    MiniMaxM3DecoderLayer,
    MiniMaxM3Gate,
    MiniMaxM3MoE,
)
from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
from tensorrt_llm._torch.modules.linear import (
    Linear,
    MXFP8LinearMethod,
    flashinfer_mxfp8_autotune_active,
)
from tensorrt_llm._torch.modules.multi_stream_utils import maybe_execute_in_parallel
from tensorrt_llm._torch.modules.rms_norm import RMSNorm
from tensorrt_llm._torch.speculative import SpecMetadata
from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata
from tensorrt_llm._torch.speculative.dspark import DSparkSpecMetadata
from tensorrt_llm._torch.utils import EventType, is_torch_compiling

from .. import handoff
from . import router_stage
from .kernels import m31_d16p_norm as _d16p
from .kernels import m31_gen_fuse as _gen_fuse
from .kernels import m31_moe_tail as _tail
from .kernels import m31_swiglu_mxfp8 as _swiglu
from .kernels import solopt_mxfp8_pins as _pins
from .kernels import solopt_norm_nvfp4 as _norm_nvfp4
from .kernels.constants import ENABLE_PDL

#: The rows up to which a step takes the decode kernels (larger steps run the stock norms).
DECODE_MAX_ROWS = 256


def _plain_norm(norm: Any) -> bool:
    """A layer-boundary RMSNorm the fused add + RMSNorm kernels reproduce: plain weight scaling of BF16 rows."""
    return (
        isinstance(norm, RMSNorm)
        and not norm.use_gemma
        and not getattr(norm, "use_cuda_tile", False)
        and getattr(norm, "nvfp4_scale", None) is None
        and norm.weight.dtype == torch.bfloat16
    )


def _mxfp8_consumer(linear: Optional[Linear], hidden_size: int) -> bool:
    method = getattr(linear, "quant_method", None)
    return (
        linear is not None
        and isinstance(method, MXFP8LinearMethod)
        and method.use_cutlass
        and linear.in_features == hidden_size
    )


def _decode_rows(hidden_states: torch.Tensor, residual: torch.Tensor) -> bool:
    """The per-call conditions of the fused boundary norms: a decode step of contiguous BF16 rows."""
    return (
        not is_torch_compiling()
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.dim() == 2
        and 0 < hidden_states.shape[0] <= DECODE_MAX_ROWS
        and hidden_states.is_contiguous()
        and residual.is_contiguous()
    )


def _capture_hook_sums_pair(spec_metadata: SpecMetadata) -> bool:
    """Whether the speculative decoder's capture hook stores `hidden_states + residual` for a pair and the tensor
    itself for `residual=None` (the DFlash and DSpark hooks)."""
    return type(spec_metadata).maybe_capture_hidden_states in (
        DFlashSpecMetadata.maybe_capture_hidden_states,
        DSparkSpecMetadata.maybe_capture_hidden_states,
    )


def _capture_rows_destination(
    spec_metadata: SpecMetadata, layer_id: int, rows: int, hidden_size: int
) -> Optional[Tuple[torch.Tensor, int]]:
    """The `[rows, H]` slice of the capture buffer the DFlash / DSpark hook copies `layer_id`'s BF16 tensor into,
    and the layer's capture index; None where the hook makes no such copy."""
    buf = getattr(spec_metadata, "captured_hidden_states", None)
    layer_to_idx = getattr(spec_metadata, "_layer_to_idx", None)
    if (
        buf is None
        or layer_to_idx is None
        or getattr(spec_metadata, "hidden_size", None) != hidden_size
    ):
        return None
    i = layer_to_idx.get(layer_id)
    if (
        i is None
        or buf.dtype != torch.bfloat16
        or buf.dim() != 2
        or not buf.is_contiguous()
        or buf.shape[0] < rows
        or buf.shape[1] < (i + 1) * hidden_size
    ):
        return None
    return buf[:rows, i * hidden_size : (i + 1) * hidden_size], i


def _drain_deferred_topk_reduce(backend) -> None:
    """For a MoE forward that raised after `backend` agreed to defer its top-k reduce. When the routed launch already
    left its plane, its reduce runs into a scratch output: that reduce waits for every peer's epoch arrival, which this
    rank must see before it writes its next launch's inputs. The request is dropped either way. Under stream capture the
    launch never ran, so the request is only dropped."""
    if torch.cuda.is_current_stream_capturing():
        backend.m31_clear_deferred_topk_reduce()
        return
    deferred = backend.m31_take_deferred_topk_reduce()
    if deferred is not None:
        rows, hidden = deferred.shape
        scratch = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=deferred.plane.device)
        deferred.add_into(scratch, ENABLE_PDL)


class DepGate(MiniMaxM3Gate):
    """`MiniMaxM3Gate` that takes its replicated BF16 operand from the pre-MoE norm when that norm wrote it for this
    input. The GEMM and its operand bytes are the same, so are the logits."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.split_weight is not None and hidden_states.dtype == torch.bfloat16:
            terms = self.split_weight.shape[1] // self.hidden_size
            rep = None
            offered = self.__dict__.pop("_dep_router_cat", None)
            if (
                offered is not None
                and offered[0] is hidden_states
                and offered[1].shape[-1] == terms * self.hidden_size
            ):
                rep = offered[1]
            if rep is None:
                rep = torch.cat([hidden_states] * terms, dim=-1)
            return torch.ops.trtllm.cublas_mm(
                rep, self.split_weight.t(), bias=None, out_dtype=torch.float32
            )
        return super().forward(hidden_states)


class DepMoE(MiniMaxM3MoE):
    """`MiniMaxM3MoE` with the staged router chain, the shared expert's MXFP8 hand-offs and the MoE tail left to the
    next boundary norm (module docstring)."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        final_all_reduce_params=None,
        lora_params: Optional[dict] = None,
    ) -> torch.Tensor:
        all_rank_num_tokens = attn_metadata.all_rank_num_tokens
        self._dep_deferred_routed = None
        defer_backend = self._request_deferred_topk_reduce(hidden_states)

        def _compute_routed_output():
            return self.experts(
                hidden_states,
                self._router_logits(hidden_states, all_rank_num_tokens),
                all_rank_num_tokens=all_rank_num_tokens,
                use_dp_padding=False,
                lora_params=lora_params,
            )

        if self.shared_experts is None:
            return _compute_routed_output()
        try:
            routed_output, shared_output = maybe_execute_in_parallel(
                _compute_routed_output,
                lambda: self._shared_expert(hidden_states, lora_params),
                self.event_dict[EventType.Main],
                self.event_dict[EventType.MoeShared],
                self.aux_stream,
                disable_on_compile=True,
            )
        except BaseException:
            if defer_backend is not None:
                _drain_deferred_topk_reduce(defer_backend)
            raise
        deferred = (
            defer_backend.m31_take_deferred_topk_reduce() if defer_backend is not None else None
        )
        if deferred is not None:
            # The launch skipped its top-k reduce: routed_output's rows were not written.
            routed_output = deferred
        if (
            self._dep_defer_add
            and routed_output.shape == shared_output.shape
            and routed_output.dtype == shared_output.dtype
        ):
            # The decoder layer's next boundary norm adds routed_output (the same BF16 add).
            self._dep_deferred_routed = routed_output
            return shared_output
        if deferred is not None:
            return deferred.add_into(shared_output, ENABLE_PDL)
        return shared_output.add_(routed_output)

    def _router_logits(self, hidden_states: torch.Tensor, all_rank_num_tokens) -> torch.Tensor:
        if self._dep_router_stage is not None:
            logits = router_stage.router_chain_stage(
                self.experts, self._dep_router_stage, hidden_states, self.gate, all_rank_num_tokens
            )
            if logits is not None:
                # The router's replicated operand the pre-MoE norm may have written goes unused.
                self.gate.__dict__.pop("_dep_router_cat", None)
                return logits
        return self.gate(hidden_states)

    def _request_deferred_topk_reduce(self, hidden_states: torch.Tensor):
        """The MegaMoE backend that agreed to leave this forward's top-k reduce to the boundary norm, or None. Only at
        decode row counts where the shared + routed add is already deferred to that norm."""
        if not self._dep_defer_add or self.shared_experts is None or is_torch_compiling():
            return None
        rows = int(hidden_states.shape[0])
        if rows > DECODE_MAX_ROWS:
            return None
        backend = self.experts.backend
        if not backend.m31_request_deferred_topk_reduce(rows):
            return None
        return backend

    # -- shared expert -----------------------------------------------------------------------------------------------

    def _shared_expert(
        self, hidden_states: torch.Tensor, lora_params: Optional[dict]
    ) -> torch.Tensor:
        mlp = self.shared_experts
        if self._dep_gate_up_interleaved:
            return self._shared_expert_interleaved(hidden_states, lora_params)
        if lora_params or not self._shared_swiglu_ok(hidden_states):
            return mlp(hidden_states, lora_params=lora_params)
        h1 = mlp.gate_up_proj(hidden_states)
        h2 = self._shared_swiglu(h1)
        return mlp.down_proj(h2, all_reduce_params=None, layer_idx=mlp.layer_idx)

    def _shared_swiglu_ok(self, hidden_states: torch.Tensor) -> bool:
        return (
            self._dep_shared_swiglu
            and isinstance(hidden_states, torch.Tensor)
            and hidden_states.dim() == 2
            and hidden_states.dtype == torch.bfloat16
            and not is_torch_compiling()
        )

    def _shared_expert_interleaved(
        self, hidden_states: torch.Tensor, lora_params: Optional[dict]
    ) -> torch.Tensor:
        """The shared expert on the interleaved gate_up weight: the gate_up GEMM with the SwiGLU + MXFP8 epilogue where
        the decode-graph GEMM runs the pinned 128 x 64 weight-first tile, else gate_up followed by the SwiGLU kernel
        reading the interleaved columns, or GatedMLP's activation on the de-interleaved output."""
        if lora_params:
            raise RuntimeError(
                "the MiniMax-M3.1 sm_103 DEP ModelCore interleaves the shared gate_up weight and runs no LoRA"
            )
        mlp = self.shared_experts
        down = mlp.down_proj
        fused = self._gate_up_swiglu_epilogue(hidden_states)
        if fused is not None:
            q, sf = fused
            # down_proj reads only the offered MXFP8 input; h2 is never written.
            h2 = torch.empty(
                (*hidden_states.shape[:-1], q.shape[-1]),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            handoff.offer(down, h2, q, sf, required=True)
            return down(h2, all_reduce_params=None, layer_idx=mlp.layer_idx)
        h1 = mlp.gate_up_proj(hidden_states)
        if self._shared_swiglu_ok(hidden_states):
            h2 = self._shared_swiglu(h1, gate_up_interleaved=True)
        else:
            h2 = mlp._apply_activation(_swiglu.deinterleave_gate_up(h1))
        return down(h2, all_reduce_params=None, layer_idx=mlp.layer_idx)

    def _gate_up_swiglu_epilogue(self, hidden_states: torch.Tensor):
        """(q, sf), the MXFP8 form of the shared expert's SwiGLU from the gate_up GEMM's epilogue, or None.

        Runs only where gate_up would take its decode-graph AutoTuner dispatch on the pinned 128 x 64 weight-first tile,
        and under stream capture only once that compiled kernel has run outside one. Without an upstream offer the input
        is quantized here; if the epilogue then does not run, that MXFP8 input is offered to gate_up instead."""
        mlp = self.shared_experts
        gate_up = mlp.gate_up_proj
        offered = gate_up.__dict__.get("_mxfp8_offered_input")
        if not (
            (offered is None or offered[0] is hidden_states)
            and isinstance(hidden_states, torch.Tensor)
            and hidden_states.dim() == 2
            and hidden_states.dtype == torch.bfloat16
            and gate_up.dtype == torch.bfloat16
            and _pins.decode_dispatch(gate_up.quant_method)
            and _pins.pins_allowed(gate_up.mxfp8_allowed_backends)
            and not flashinfer_mxfp8_autotune_active()
            and self._shared_swiglu_ok(hidden_states)
        ):
            return None
        rows, k = int(hidden_states.shape[0]), int(hidden_states.shape[1])
        if offered is not None:
            _, act_e4m3, act_sf = offered
            act_e4m3 = act_e4m3.reshape(-1, act_e4m3.shape[-1])
        elif _pins.swiglu_epilogue_entry(rows, int(gate_up.weight.shape[0]), k) is None:
            return None
        else:
            act_e4m3, act_sf = _pins.mxfp8_quantize_for_gemm(
                hidden_states.contiguous(), gate_up.weight
            )
        out = _pins.run_swiglu_mxfp8(
            act_e4m3,
            act_sf,
            gate_up.weight,
            gate_up.weight_scale,
            (float(mlp.swiglu_alpha), float(mlp.swiglu_beta), float(mlp.swiglu_limit)),
            launched_only=torch.cuda.is_current_stream_capturing(),
        )
        if out is None:
            if offered is None:
                handoff.offer(gate_up, hidden_states, act_e4m3, act_sf)
            return None
        handoff.withdraw(gate_up)
        return out

    def _shared_swiglu(self, h1: torch.Tensor, gate_up_interleaved: bool = False) -> torch.Tensor:
        """GatedMLP._apply_activation(h1); where the kernel applies, the result's MXFP8 form is offered to down_proj.
        `gate_up_interleaved`: h1's columns are in the interleaved gate / up order."""
        mlp = self.shared_experts
        if not _swiglu.applicable(h1):
            if gate_up_interleaved:
                h1 = _swiglu.deinterleave_gate_up(h1)
            return mlp._apply_activation(h1)
        down = mlp.down_proj
        rows = int(h1.shape[0])
        # Released early only for a down_proj that runs the waiting weight-first GEMM on the offered input.
        early = _pins.offered_input_early_producer(down, rows)
        h2, act_e4m3, act_sf = _swiglu.swiglu_mxfp8(
            h1,
            alpha=float(mlp.swiglu_alpha),
            beta=float(mlp.swiglu_beta),
            limit=mlp.swiglu_limit,
            enable_pdl=ENABLE_PDL,
            early_launch=early,
            gate_up_interleaved=gate_up_interleaved,
        )
        if early:
            _pins.note_early_producer(act_e4m3)
        handoff.offer(down, h2, act_e4m3, act_sf)
        return h2


class DepDecoderLayer(MiniMaxM3DecoderLayer):
    """`MiniMaxM3DecoderLayer` whose boundary norms hand the next projection its MXFP8 input and whose MoE layers run
    the fused pre-MoE norm and MoE tail (module docstring)."""

    def forward(
        self,
        position_ids: torch.IntTensor,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        residual: Optional[torch.Tensor],
        spec_metadata: Optional[SpecMetadata] = None,
        lora_params: Optional[dict] = None,
        **kwargs,
    ) -> torch.Tensor:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            position_ids=position_ids,
            hidden_states=hidden_states,
            attn_metadata=attn_metadata,
            all_reduce_params=None,
            lora_params=lora_params,
            **kwargs,
        )
        # The previous layer may have offered a quantized input that this attention did not project.
        handoff.withdraw(self.self_attn.qkv_proj)
        if self.block_sparse_moe is not None:
            return self.forward_MoE(
                hidden_states,
                attn_metadata,
                residual,
                spec_metadata=spec_metadata,
                lora_params=lora_params,
            )
        return self.forward_mlp(
            hidden_states, residual, spec_metadata=spec_metadata, lora_params=lora_params
        )

    # -- norms -------------------------------------------------------------------------------------------------------

    def _apply_pre_feed_forward_norm(
        self, hidden_states: torch.Tensor, residual: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The post-attention add + RMSNorm; on a dense layer the same launch writes gate_up's MXFP8 input. (A MoE
        layer's decode step takes `_norm_nvfp4_moe`.)"""
        norm = self.post_attention_layernorm
        consumer = self._dep_ffn_consumer
        if consumer is not None and _decode_rows(hidden_states, residual):
            return self._norm_mxfp8(norm, consumer, hidden_states, residual)
        return norm(hidden_states, residual)

    def _router_cat_gate(self, hidden_states: torch.Tensor) -> Optional[MiniMaxM3Gate]:
        """The gate that will run cuBLAS on `cat([x] * 3)` for this x, or None where the staged router chain reads x
        itself."""
        moe = self.block_sparse_moe
        if moe._dep_router_stage is not None and router_stage.stage_ready(
            int(hidden_states.shape[0])
        ):
            return None
        return moe.gate

    def _router_chain_early_release(self, hidden_states: torch.Tensor) -> bool:
        """Whether the pre-MoE norm's next launch is the staged router chain at these rows, so the norm may release it
        right after its own grid-dependency wait."""
        return (
            self.block_sparse_moe._dep_router_stage is not None
            and router_stage.stage_early_release(int(hidden_states.shape[0]))
        )

    def _norm_mxfp8(
        self, norm: RMSNorm, consumer: Linear, hidden_states: torch.Tensor, residual: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        act_e4m3, act_sf = _d16p.fused_add_rmsnorm_mxfp8(
            hidden_states,
            residual,
            norm.weight,
            norm.variance_epsilon,
            enable_pdl=ENABLE_PDL,
            consumer=consumer,
        )
        handoff.offer(consumer, hidden_states, act_e4m3, act_sf)
        return hidden_states, residual

    def _apply_next_layer_layernorm(
        self, hidden_states: torch.Tensor, residual: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The next layer's input_layernorm at the layer boundary; on a decode step it also writes the next qkv_proj's
        MXFP8 input."""
        if self.next_layer_layernorm is None:
            return hidden_states, residual
        if self._dep_qkv_consumer is not None and _decode_rows(hidden_states, residual):
            return self._norm_mxfp8(
                self.next_layer_layernorm, self._dep_qkv_consumer, hidden_states, residual
            )
        return self.next_layer_layernorm(hidden_states, residual)

    def _norm_nvfp4_moe(
        self, hidden_states: torch.Tensor, attn_metadata: AttentionMetadata, residual: torch.Tensor
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """The pre-MoE add + RMSNorm that also writes the MegaMoE NVFP4 activation, offered to the backend, and, where
        the router reads it, `cat([x] * 3)`. None where the call is not a decode step the kernel serves."""
        moe = self.block_sparse_moe
        backend = moe.experts.backend
        if not (
            self._dep_nvfp4_norm
            and _decode_rows(hidden_states, residual)
            and residual.dtype == torch.bfloat16
            and _norm_nvfp4.supports(hidden_states.shape[1])
        ):
            return None
        norm = self.post_attention_layernorm
        rows, hidden = int(hidden_states.shape[0]), int(hidden_states.shape[1])
        gate = self._router_cat_gate(hidden_states) if self._dep_router_cat else None
        out_q = out_s = None
        views = backend.solopt_direct_activation_dest(
            rows=rows,
            all_rank_num_tokens=attn_metadata.all_rank_num_tokens,
            moe_max_num_tokens=int(moe.experts.moe_max_num_tokens),
            device=hidden_states.device,
            output_dtype=hidden_states.dtype,
        )
        if views is not None and _norm_nvfp4.output_views_ok(
            views[0], views[1], int(views[0].shape[0]), hidden
        ):
            out_q, out_s = views
        act_fp4, act_sf, rep = _d16p.fused_add_rmsnorm_nvfp4(
            hidden_states,
            residual,
            norm.weight,
            norm.variance_epsilon,
            backend.fc31_input_scale,
            rep3=gate is not None,
            out_q=out_q,
            out_s=out_s,
            enable_pdl=ENABLE_PDL,
            early_launch=gate is None and self._router_chain_early_release(hidden_states),
        )
        if gate is not None:
            gate._dep_router_cat = (hidden_states, rep)
        backend.solopt_offer_nvfp4_input(hidden_states, act_fp4, act_sf)
        return hidden_states, residual

    # -- MoE ---------------------------------------------------------------------------------------------------------

    def forward_MoE(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        residual: torch.Tensor,
        spec_metadata: Optional[SpecMetadata] = None,
        lora_params: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        fused = self._norm_nvfp4_moe(hidden_states, attn_metadata, residual)
        if fused is None:
            hidden_states, residual = self._apply_pre_feed_forward_norm(hidden_states, residual)
        moe = self.block_sparse_moe
        capture_layer = spec_metadata is not None and spec_metadata.is_layer_capture(self.layer_idx)
        moe._dep_defer_add = self._addnorm_ok(hidden_states, residual, spec_metadata, capture_layer)
        try:
            hidden_states = moe(hidden_states, attn_metadata, lora_params=lora_params)
        finally:
            moe._dep_defer_add = False
        routed = moe._dep_deferred_routed
        moe._dep_deferred_routed = None
        if routed is not None:
            capture = None
            if capture_layer:
                capture = _capture_rows_destination(
                    spec_metadata,
                    self.layer_idx,
                    int(hidden_states.shape[0]),
                    int(hidden_states.shape[1]),
                )
            hidden_states, residual, captured = self._addnorm_apply(
                hidden_states, routed, residual, capture[0] if capture is not None else None
            )
            if captured:
                # The tail kernel stored the residual rows the capture hook would copy.
                if isinstance(spec_metadata, DSparkSpecMetadata):
                    spec_metadata._after_capture(capture[1], int(hidden_states.shape[0]))
            elif capture_layer:
                # The boundary norm wrote residual = bf16(moe + residual): what the hook stores for the pair.
                spec_metadata.maybe_capture_hidden_states(self.layer_idx, residual)
            return hidden_states, residual
        if capture_layer:
            spec_metadata.maybe_capture_hidden_states(self.layer_idx, hidden_states, residual)
        return self._apply_next_layer_layernorm(hidden_states, residual)

    def _addnorm_ok(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        spec_metadata: Optional[SpecMetadata],
        capture_layer: bool,
    ) -> bool:
        """Before the MoE call: whether the stock path after it would be the shared + routed add followed by the fused
        boundary add + RMSNorm + MXFP8 of the next qkv_proj, so the add can move into that norm. Configuration and
        shapes only."""
        if (
            not self._dep_addnorm
            or self.next_layer_layernorm is None
            or residual is None
            or (capture_layer and not _capture_hook_sums_pair(spec_metadata))
        ):
            return False
        return _decode_rows(hidden_states, residual)

    def _addnorm_apply(
        self,
        hidden_states: torch.Tensor,
        routed: Any,
        residual: torch.Tensor,
        capture_rows: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, bool]:
        """`hidden_states` (the shared expert output) + `routed`, then the boundary norm: in one kernel when the
        preconditions still hold, else the stock add and norm. Returns (hidden_states, residual, whether the kernel
        stored the capture rows)."""
        if isinstance(routed, _tail.DeferredTopkReduce):
            return self._topk_reduce_norm(hidden_states, routed, residual, capture_rows)
        norm, consumer = self.next_layer_layernorm, self._dep_qkv_consumer
        if _gen_fuse.addnorm_applicable(hidden_states, routed, residual):
            act_e4m3, act_sf = _d16p.fused_add3_rmsnorm_mxfp8(
                hidden_states,
                routed,
                residual,
                norm.weight,
                norm.variance_epsilon,
                enable_pdl=ENABLE_PDL,
                consumer=consumer,
            )
            handoff.offer(consumer, hidden_states, act_e4m3, act_sf)
            return hidden_states, residual, False
        hidden_states.add_(routed)
        hidden_states, residual = self._apply_next_layer_layernorm(hidden_states, residual)
        return hidden_states, residual, False

    def _topk_reduce_norm(
        self,
        hidden_states: torch.Tensor,
        routed: "_tail.DeferredTopkReduce",
        residual: torch.Tensor,
        capture_rows: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, bool]:
        """The MoE tail in one kernel where it applies, else the reduce-and-add kernel followed by the stock boundary
        norm. `capture_rows`: a [rows, H] destination the one-kernel form also stores the new residual rows into."""
        norm, consumer = self.next_layer_layernorm, self._dep_qkv_consumer
        rows, hidden = int(hidden_states.shape[0]), int(hidden_states.shape[1])
        weight = norm.weight
        if (
            _tail.plane_ok(routed.plane, routed.scores, rows, hidden)
            and _tail.rows_ok(hidden_states, residual)
            and tuple(weight.shape) == (hidden,)
            and weight.is_contiguous()
            and weight.data_ptr() % 16 == 0
            and self._dep_tail_norm_form
        ):
            # The same early release the fused add + RMSNorm + MXFP8 would take for this consumer.
            early = _d16p.early_launch_for(consumer, hidden_states)
            if capture_rows is not None and not _tail.capture_ok(capture_rows, rows, hidden):
                capture_rows = None
            act_e4m3, act_sf = _tail.topk_reduce_add_rmsnorm_mxfp8(
                routed.plane,
                routed.scores,
                hidden_states,
                residual,
                weight,
                float(norm.variance_epsilon),
                enable_pdl=ENABLE_PDL,
                early_launch=early,
                arrival=routed.arrival,
                capture=capture_rows,
            )
            if early:
                _pins.note_early_producer(act_e4m3)
            handoff.offer(consumer, hidden_states, act_e4m3, act_sf)
            return hidden_states, residual, capture_rows is not None
        routed.add_into(hidden_states, ENABLE_PDL)
        hidden_states, residual = self._apply_next_layer_layernorm(hidden_states, residual)
        return hidden_states, residual, False


def _shared_swiglu_static(mlp: Optional[GatedMLP]) -> bool:
    """Whether the shared expert runs GatedMLP's unfused gate_up -> SwiGLU -> down_proj branch into an MXFP8 CUTLASS
    down projection (the branch the SwiGLU + MXFP8 hand-off fuses)."""
    down = getattr(mlp, "down_proj", None)
    return bool(
        mlp is not None
        and type(mlp).forward is GatedMLP.forward
        and not mlp.split_gate_up
        and mlp.activation is torch.nn.functional.silu
        and mlp.swiglu_alpha is not None
        and mlp.swiglu_beta is not None
        and mlp.swiglu_limit is not None
        and isinstance(getattr(down, "quant_method", None), MXFP8LinearMethod)
        and down.quant_method.use_cutlass
        and not down.has_fp8_qdq
        and not down.has_w4a8_nvfp4_fp8
        and not mlp._can_fuse_gate_up_swiglu()
        and not mlp._can_fuse_swiglu_fp8_quant()
    )


def install(layers) -> Dict[str, int]:
    """Give every decoder layer, MoE block and gate its decode-step class; returns the counts. Runs after the base
    model is built; the weights need not be real yet."""
    counts = {"layers": 0, "moe": 0}
    for layer in layers:
        if type(layer) is MiniMaxM3DecoderLayer:
            layer.__class__ = DepDecoderLayer
        if not isinstance(layer, DepDecoderLayer):
            continue
        counts["layers"] += 1
        layer._dep_qkv_consumer = None
        layer._dep_ffn_consumer = None
        layer._dep_router_cat = False
        layer._dep_nvfp4_norm = False
        layer._dep_addnorm = False
        layer._dep_tail_norm_form = False
        moe = layer.block_sparse_moe
        if moe is None:
            continue
        if type(moe) is MiniMaxM3MoE:
            moe.__class__ = DepMoE
        if type(moe.gate) is MiniMaxM3Gate:
            moe.gate.__class__ = DepGate
        moe._dep_defer_add = False
        moe._dep_deferred_routed = None
        moe._dep_router_stage = None
        moe._dep_shared_swiglu = False
        moe._dep_gate_up_interleaved = False
        counts["moe"] += 1
    return counts


def finalize(model, hidden_size: int) -> Dict[str, int]:
    """Once the weights are real and `next_layer_layernorm` is wired: fix each layer's MXFP8 hand-off consumers and
    the MoE layers' pre-MoE norm, router, MoE tail and shared-expert sites. Returns the counts."""
    layers = model.model.layers
    counts = {
        "qkv_handoff": 0,
        "ffn_handoff": 0,
        "nvfp4_norm": 0,
        "router_cat": 0,
        "router_chain": 0,
        "moe_tail": 0,
        "shared_swiglu": 0,
        "gate_up_interleaved": 0,
    }
    device = next(model.parameters()).device
    for idx, layer in enumerate(layers):
        if not isinstance(layer, DepDecoderLayer):
            continue
        next_qkv = layers[idx + 1].self_attn.qkv_proj if idx + 1 < len(layers) else None
        if (
            _mxfp8_consumer(next_qkv, hidden_size)
            and _plain_norm(layer.next_layer_layernorm)
            and handoff.install(next_qkv)
        ):
            # Consumers are plain references, not submodules: no extra state_dict keys or module paths.
            object.__setattr__(layer, "_dep_qkv_consumer", next_qkv)
            counts["qkv_handoff"] += 1
        moe = layer.block_sparse_moe
        if moe is None:
            gate_up = getattr(layer.mlp, "gate_up_proj", None)
            if (
                _mxfp8_consumer(gate_up, hidden_size)
                and _plain_norm(layer.post_attention_layernorm)
                and handoff.install(gate_up)
            ):
                object.__setattr__(layer, "_dep_ffn_consumer", gate_up)
                counts["ffn_handoff"] += 1
            continue
        backend = moe.experts.backend
        norm = layer.post_attention_layernorm
        scale = getattr(backend, "fc31_input_scale", None)
        layer._dep_nvfp4_norm = bool(
            _plain_norm(norm)
            and isinstance(scale, torch.Tensor)
            and scale.dtype == torch.float32
            and scale.numel() == 1
            and scale.device == device
            and getattr(backend, "hidden_size", -1) == hidden_size
            and hasattr(backend, "solopt_offer_nvfp4_input")
            and hasattr(backend, "solopt_direct_activation_dest")
            and _norm_nvfp4.supports(hidden_size)
        )
        if not layer._dep_nvfp4_norm:
            raise RuntimeError(
                f"layer {idx}: the pre-MoE norm cannot write the MegaMoE NVFP4 input ({type(backend).__name__}, "
                f"norm {type(norm).__name__}); the MiniMax-M3.1 sm_103 DEP ModelCore needs its MegaMoE backend"
            )
        counts["nvfp4_norm"] += 1
        gate = moe.gate
        layer._dep_router_cat = bool(
            _plain_norm(norm)
            and gate.split_weight is not None
            and gate.split_weight.shape[1] == _norm_nvfp4.TERMS * gate.hidden_size
        )
        counts["router_cat"] += int(layer._dep_router_cat)
        moe._dep_router_stage = router_stage.stage_plan(moe.experts)
        counts["router_chain"] += int(moe._dep_router_stage is not None)
        layer._dep_addnorm = bool(
            layer._dep_qkv_consumer is not None
            and moe.shared_experts is not None
            and moe.allreduce is None
        )
        layer._dep_tail_norm_form = bool(
            layer._dep_addnorm
            and layer.next_layer_layernorm.weight.dtype == torch.bfloat16
            and _tail.norm_form_matches(device, hidden_size)
        )
        counts["moe_tail"] += int(layer._dep_tail_norm_form)
        mlp = moe.shared_experts
        moe._dep_shared_swiglu = _shared_swiglu_static(mlp)
        if moe._dep_shared_swiglu:
            handoff.install(mlp.down_proj)
            handoff.install(mlp.gate_up_proj)
            counts["shared_swiglu"] += 1
        counts["gate_up_interleaved"] += int(moe._dep_gate_up_interleaved)
    return counts


def transform_weights(layers) -> int:
    """Interleave the shared expert's gate_up weight rows and scales in 32-row gate / up groups on every MoE layer
    whose shared expert runs the SwiGLU + MXFP8 hand-off, once per loaded weight. Returns how many layers carry the
    interleaved weight."""
    count = 0
    for layer in layers:
        moe = getattr(layer, "block_sparse_moe", None)
        if not isinstance(moe, DepMoE):
            continue
        if not moe._dep_gate_up_interleaved and _shared_swiglu_static(moe.shared_experts):
            moe._dep_gate_up_interleaved = _swiglu.interleave_gate_up_weight(
                moe.shared_experts.gate_up_proj
            )
        count += int(moe._dep_gate_up_interleaved)
    return count

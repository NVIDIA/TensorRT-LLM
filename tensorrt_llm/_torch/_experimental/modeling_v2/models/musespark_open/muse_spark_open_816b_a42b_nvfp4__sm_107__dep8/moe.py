# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MoE block of the NVFP4 layers as one explicit call sequence (``flat_moe``).

``Dep8MoE`` is the built-in ``MuseSparkOpenMoE`` with its ``forward`` written out: instead of
``self.experts(...)`` -- ``ConfigurableMoE`` -> ``ExternalCommMoEScheduler`` -> the TRTLLM-Gen
NVFP4 leaf, with the model's finalize registered as the scheduler's unfinalized combine --
the layer calls, in order:

    router -> top-8 -> pool -> norm (+ NVFP4 quant) -> dispatch -> expert runner
           -> finalize -> combine -> trim -> unpool

on the built-in module's own parameters and its own communication object (``experts.comm``,
the one-sided NVLink workspace). Each step is the call the scheduler would make on this
layer's single-chunk path, with the same arguments, so with no other MoE fast path installed
the chain is bitwise the built-in layer. Each MoE fast path then replaces one step, through
one plain attribute its installer (``layers``) sets, a construction fact; a step whose
attribute is unset is the built-in step:

* ``router_bf16x3`` (``_d8_router_ops``) the router at 3..32 rows and above 128 rows;
* ``fast_route`` (``_d8_fast_route``) the top-8 at 1..128 rows, with the BF16 routing scales;
* ``preexpert_quant`` (``_d8_quant``) the pre-expert norm fused with the NVFP4 quantization, on
  every step without a zero-token rank (the fused kernel's quantized rows cannot take the
  scheduler's zero-row padding, so such a step keeps the BF16 norm and the leaf's quant);
* ``router_pool_overlap`` (``_d8_overlap``) where the steps run at 1..128 local rows: pool and
  quant on the current stream, captured first (so the pool GEMM is the previous kernel's
  in-stream successor), router and top-8 on the side stream, joined before the dispatch;
* ``expert_tactics`` (``_d8_tactics``) the expert runner's tactic, named per tuning bucket of the
  dispatched rows (an agreed fact: ``ep_size x max(all_rank_num_tokens)``);
* ``cute_experts`` (``_d8_cute``) the expert runner of a round of 640..8192 tokens per rank (an
  agreed fact: ``ep_size x`` the round's maximum) on the Rubin CuTe DSL grouped GEMMs, the
  instruction K of the named tactic's cubins for the round's bucket; every other round keeps the
  TRTLLM-Gen runner;
* ``finalize_in_workspace`` (``_d8_finalize``) the finalize, stored once as BF16 straight into
  the one-sided combine's workspace region, the combine then reading it in place
  (``payload_in_workspace`` set for that combine only). The same path serves the BF16-expert
  layers, which keep the built-in call, through the scheduler's finalize hook
  (``WorkspaceFinalize``).

* ``a2a_stack`` (a round protocol of the communication object, not an attribute here): when the
  protocol that took the round's dispatch runs the experts and the finalize itself
  (``experts_and_finalize``), the chain hands it the received rows instead of running the expert
  runner and the finalize; the combine is that protocol's, as for every protocol.

What the scheduler's path does that the chain reproduces, and from which facts:

* the zero-token fix (``ExternalCommMoEScheduler.forward``): when some rank has no tokens and
  another has some, every rank pads its rows -- and its router logits -- with zero rows to
  ``max(all_rank_num_tokens)`` before routing and quantizing, and the combine's output is
  trimmed back to the rank's own rows;
* the routing-scale cast to the leaf's ``routing_scales_dtype`` (BF16), the route capture,
  the expert statistics and the layer-wise calibrator hooks, the optional dummy all-reduce;
* the post-quant dispatch with the four payloads (NVFP4 rows, their block scales, ids,
  scales) and the dispatched row count ``ep_size x max(all_rank_num_tokens)``;
* the model's finalize on the dispatched rows, cast to the activation dtype, before the
  combine, with the combine's ``payload_in_workspace`` flag False unless the payload was
  written into the workspace (restored before ``forward`` returns: replay skips host code);
* the trim to the rank's rows and the row-count check of the built-in ``forward``.

Decline, on agreed facts only: the layer runs the built-in ``forward`` when the
step needs more than one MoE chunk (``experts.calculate_num_chunks`` over every rank's token
count), when every rank has 0 tokens, without attention metadata, or with the sequence-parallel
argument. Every rank sees the same facts, so every rank declines together; the built-in path
issues the same dispatch / combine pair on the same communication object.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import torch

from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenMoE
from tensorrt_llm._torch.utils import Fp4QuantizedTensor
from tensorrt_llm.logger import logger

from . import finalize_fallback as _ff
from .dispatch import TAG


class Dep8MoE(MuseSparkOpenMoE):
    """The built-in NVFP4 MoE layer, its forward run as the explicit chain of this module."""

    #: router_bf16x3: ``(small, large)`` -- the 3..32-row op and the above-128-row op.
    _d8_router_ops: Optional[Tuple[Any, Any]] = None
    #: router_bf16x3: the large op's band starts above this many rows (set at install from the GPU:
    #: ``ROUTER_LARGE_ABOVE``, 32 on sm103 -- ``router_bf16x3_large.MIN_ROWS_EXCLUSIVE_BY_SM``).
    _d8_router_large_above: int = 128
    #: fast_route: the 1..128-row top-8 op.
    _d8_fast_route: Any = None
    #: preexpert_quant: the fused pre-expert RMSNorm + NVFP4 quant op.
    _d8_quant: Any = None
    #: preexpert_quant: the gain the op reads, ``bf16(1 + pre_expert_norm.weight)``, derived on
    #: the first eager call (after the weights load, before any graph capture).
    _d8_quant_gain: Optional[torch.Tensor] = None
    #: router_pool_overlap: the side stream router and top-8 run on.
    _d8_overlap: Optional[torch.cuda.Stream] = None
    #: router_pool_overlap: the largest local row count it overlaps (the gen lever
    #: ``router_pool_overlap_512`` raises it to ``OVERLAP_LARGE_MAX_ROWS`` on every layer).
    _d8_overlap_max_rows: int = 128
    #: gen lever router_tail: ``ops.moe.router_tail`` (the router GEMM + split-K sum + top-8 + BF16 scales in two
    #: launches, bitwise the served router_fused_sum + route_fused / fast_route chain).
    _d8_router_tail: Any = None
    #: ctx lever router_tail_ctx: ``ctx_levers.RouterTailCtxRoute`` (the GEMM's partials + ``ops.moe.router_tail_ctx``,
    #: bitwise the served reduce x scale + Torch-order routing + BF16 cast where the served split is 4), else None.
    _d8_router_tail_ctx: Any = None
    #: gen lever router_staged: ``router_route`` runs the staged router GEMM in its band (the same partials).
    _d8_router_staged: bool = False
    #: expert_tactics: ``kernels.expert_tactics.table.ExpertTactics`` (set at load).
    _d8_tactics: Any = None
    #: cute_experts: ``kernels.cute_experts.CuteExpertCall`` (sm107, set at load); the ctx lever ctx_cute_experts:
    #: ``kernels.ctx_cute_experts.CtxCuteCall`` (sm103, set at construction). Either answers ``forms(rows)`` (None: the
    #: TRTLLM-Gen call) and returns the unfinalized triple.
    _d8_cute: Any = None
    #: finalize_in_workspace: the BF16 finalize op.
    _d8_finalize: Any = None
    #: ctx lever finalize_skip: ``ctx_levers.FinalizeSkip`` -- for an in-workspace round, whether the C14 finalize skips
    #: the rows without a local slot (``skip_unrouted``): only a stock-dispatched round.
    _d8_finalize_skip: Any = None
    #: Programmatic dependent launch for the target's own kernels (a composition precondition).
    _d8_pdl: bool = False
    #: online_eplb (opt-in, ``online_eplb``): the layer's ``LayerEplb`` -- right after the top-8 the routed ids are
    #: rewritten into the slots that hold those experts now, and counted. None: the ids are the checkpoint's.
    _d8_eplb: Any = None

    @classmethod
    def adopt(cls, moe: MuseSparkOpenMoE) -> "Dep8MoE":
        """Re-class one built-in NVFP4 MoE layer (idempotent).

        Raises:
            TypeError: if ``moe`` is neither the built-in ``MuseSparkOpenMoE`` nor this class.
        """
        if type(moe) not in (MuseSparkOpenMoE, cls):
            raise TypeError(
                f"{TAG} dep8 flat_moe adopts the built-in MuseSparkOpenMoE, got {type(moe).__name__}"
            )
        moe.__class__ = cls
        return moe

    # ------------------------------------------------------------------ forward

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: Any,
        *,
        sp_num_tokens: Optional[int] = None,
    ) -> torch.Tensor:
        all_rank_num_tokens = getattr(attn_metadata, "all_rank_num_tokens", None)
        reason = self._d8_decline_reason(all_rank_num_tokens, sp_num_tokens)
        if reason is not None:
            logger.info_once(
                f"{TAG} dep8 flat_moe declines a step to the built-in MoE forward: {reason}",
                key=("dep8_flat_moe_decline", reason.split(" (")[0]),
            )
            if self._d8_eplb is not None:
                with self._d8_eplb.builtin_routing(self.experts.routing_method):
                    return super().forward(
                        hidden_states, attn_metadata, sp_num_tokens=sp_num_tokens
                    )
            return super().forward(hidden_states, attn_metadata, sp_num_tokens=sp_num_tokens)
        return self._d8_chain(hidden_states, list(all_rank_num_tokens))

    def _d8_decline_reason(self, all_rank_num_tokens, sp_num_tokens) -> Optional[str]:
        """Why this step runs the built-in forward, or None. Agreed facts only."""
        if sp_num_tokens is not None:
            return "the prefill sequence-parallel argument"
        if not all_rank_num_tokens:
            return "no all_rank_num_tokens in the attention metadata"
        experts = self.experts
        if len(all_rank_num_tokens) != experts.comm.ep_size:
            return f"{len(all_rank_num_tokens)} rank token counts for EP {experts.comm.ep_size}"
        if max(all_rank_num_tokens) == 0:
            return "every rank has 0 tokens"
        chunks = experts.calculate_num_chunks(list(all_rank_num_tokens))
        if chunks > 1:
            return (
                f"{chunks} MoE chunks ({experts.comm.ep_size} x {max(all_rank_num_tokens)} rows over "
                f"moe_max_num_tokens {experts.moe_max_num_tokens})"
            )
        return None

    def _d8_chain(
        self, hidden_states: torch.Tensor, all_rank_num_tokens: List[int]
    ) -> torch.Tensor:
        experts = self.experts
        backend = experts.backend
        comm = experts.comm
        rank = experts.mapping.tp_rank
        num_tokens = hidden_states.shape[0]
        if num_tokens != all_rank_num_tokens[rank]:
            raise RuntimeError(
                f"{TAG} dep8 flat_moe: rank {rank} holds {num_tokens} rows, all_rank_num_tokens "
                f"says {all_rank_num_tokens[rank]}"
            )
        max_tokens = max(all_rank_num_tokens)
        # ExternalCommMoEScheduler's zero-token fix: every rank pads to the maximum.
        padded = any(t == 0 for t in all_rank_num_tokens)
        dispatched_counts = (
            [max_tokens] * len(all_rank_num_tokens) if padded else all_rank_num_tokens
        )

        # Placement only: the same calls on the same rows, so the same bits either way.
        if (
            self._d8_overlap is not None
            and not padded
            and 0 < num_tokens <= self._d8_overlap_max_rows
        ):
            x, router_ids, router_scales = self._d8_prepare_overlapped(hidden_states)
        else:
            with self.nvtx("router"):
                if padded:
                    logits = _pad_rows(self._d8_router(hidden_states), max_tokens)
                    router_ids, router_scales = self._d8_routing(logits)
                else:
                    _, router_ids, router_scales = self._d8_route(hidden_states)
                if self._d8_eplb is not None:
                    router_ids = self._d8_eplb.ids(router_ids)
            with self.nvtx("pool"):
                x = self._d8_expert_input(self._d8_pool(hidden_states), fused=not padded)
                if padded:
                    x = _pad_rows(x, max_tokens)

        with self.nvtx("experts"):
            ids, scales = self._d8_routing_hooks(router_ids, router_scales)
            if experts.enable_dummy_allreduce:
                experts.dummy_allreduce()
            # Post-quant dispatch: quantize (a pass-through for the fused quant's output), then
            # send the NVFP4 rows, their block scales, the ids and the scales.
            x_fp4, x_sf = backend.quantize_input(x)
            # A protocol that runs the experts itself (a2a_stack) takes only the chain's rounds: the chain declines a
            # step on agreed facts, so every rank's dispatch of this layer and step is the chain's or the built-in's.
            comm._d8_flat_chain_round = True
            try:
                x_fp4, x_sf, ids, scales = comm.dispatch(
                    hidden_states=x_fp4,
                    hidden_states_sf=x_sf,
                    token_selected_slots=ids,
                    token_final_scales=scales,
                    all_rank_num_tokens=dispatched_counts,
                    use_dp_padding=padded,
                    **_dispatch_kwargs(experts),
                )
            finally:
                comm._d8_flat_chain_round = False
            fused = _round_experts(comm)
            if fused is not None:
                # a2a_stack: the round's protocol runs the experts on the routing metadata its dispatch wrote and
                # pushes the finalized rows to their sources; its combine reduces them (the payload is a placeholder).
                payload, in_workspace = fused(comm, self, x_fp4, x_sf, ids, scales), True
            else:
                triple = self._d8_experts(x_fp4, x_sf, ids, scales)
                payload, in_workspace = self._d8_finalize_rows(
                    triple, ids, scales, hidden_states.dtype
                )
            if experts.enable_dummy_allreduce:
                experts.dummy_allreduce()
            saved = comm.payload_in_workspace
            comm.payload_in_workspace = in_workspace
            try:
                combined = comm.combine(payload, all_rank_max_num_tokens=max_tokens)
            finally:
                comm.payload_in_workspace = saved
            combined = combined[: all_rank_num_tokens[rank]]
        experts.routing_method.clear_routing_memo()
        if combined.shape[0] != num_tokens:
            raise RuntimeError(
                f"The MoE communication combine returned {combined.shape[0]} rows for {num_tokens} "
                "local tokens."
            )
        combined = combined.to(hidden_states.dtype)
        with self.nvtx("unpool"):
            return self._replicated_projection(
                self.unpooler, combined, self._unpool_gather_workspace
            )

    # ------------------------------------------------------------------ steps

    def _d8_prepare_overlapped(self, hidden_states: torch.Tensor):
        """``router_pool_overlap``: pool + quant on the current stream, captured first (a graph
        continues the parent stream with the first child node, so the pool GEMM stays the
        previous kernel's in-stream PDL successor); router + top-8 on the side stream; the
        current stream waits for both before the dispatch."""
        main = torch.cuda.current_stream()
        side = self._d8_overlap
        side.wait_stream(main)
        with self.nvtx("pool"):
            x = self._d8_expert_input(self._d8_pool(hidden_states), fused=True)
        with torch.cuda.stream(side), self.nvtx("router"):
            logits, ids, scales = self._d8_route(hidden_states)
            if self._d8_eplb is not None:
                ids = self._d8_eplb.ids(ids)
        main.wait_stream(side)
        if not torch.cuda.is_current_stream_capturing():
            hidden_states.record_stream(side)
            for tensor in (logits, ids, scales):
                tensor.record_stream(main)
        return x, ids, scales

    def _d8_route(
        self, hidden_states: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(logits, ids, scales)`` of an unpadded step: the router, the top-8 and the scale cast.
        ``router_tail`` (gen lever): in its band (``router_tail_rows``) one ``router_route`` call -- the same GEMM,
        then the tail kernel that reproduces the served split-K sum tree, routing body and BF16 cast; elsewhere the
        served ``_d8_router`` + ``_d8_routing``."""
        ctx_tail = self._d8_router_tail_ctx
        if ctx_tail is not None:
            routed = ctx_tail.route(self, hidden_states)
            if routed is not None:
                return routed
        tail = self._d8_router_tail
        if tail is not None and self.router_tail_rows(hidden_states):
            routing = self.experts.routing_method
            ids, scales, logits = tail.router_route(
                hidden_states,
                self.router.weight,
                self.metap_multiplier,
                routing.e_score_correction_bias,
                routing.renorm_eps,
                self._d8_pdl,
                staged=self._d8_router_staged,
            )
            return logits, ids, scales
        logits = self._d8_router(hidden_states)
        ids, scales = self._d8_routing(logits)
        return logits, ids, scales

    def router_tail_rows(self, hidden_states: torch.Tensor) -> bool:
        """Whether ``router_tail`` takes this call: the served chain there is the TEP ``router_gemm`` (the large
        op wrapped by ``router_fused_sum``, ``_d8_router_large_above`` < rows <= 512) followed by ``fast_route`` at
        <= 128 rows or the Torch-order fused routing above (``route_fused``); both checked at install."""
        rows = hidden_states.shape[0]
        return (
            self._d8_router_large_above < rows <= self._d8_router_tail.MAX_ROWS
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
            and (rows > FAST_ROUTE_MAX_ROWS or self._d8_fast_route is not None)
        )

    def _d8_router(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """FP32 router logits times the metap multiplier. ``router_bf16x3``: the BF16x3 split-K
        router at 3..32 rows and the CuTe BF16x3 router above 128 rows (above 32 on sm103:
        ``_d8_router_large_above``), decided from the rows
        of the call (the bucket's under a prefill graph); every other row count, and a call
        the ops do not take, the built-in ``router_logits``."""
        if getattr(self, "_router_warmup", False) and ops_warm_pending(self, hidden_states):
            self._d8_warm_router_once(hidden_states.device)
        ops = self._d8_router_ops
        rows = hidden_states.shape[0]
        if (
            ops is not None
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
            and (
                ROUTER_SMALL_ROWS[0] <= rows <= ROUTER_SMALL_ROWS[1]
                or rows > self._d8_router_large_above
            )
        ):
            small, large = ops
            if rows <= ROUTER_SMALL_ROWS[1]:
                return small(hidden_states, self.router.weight, self.metap_multiplier, self._d8_pdl)
            return large(hidden_states, self.router.weight, self.metap_multiplier)
        return self.router_logits(hidden_states)

    def _d8_warm_router_once(self, device: torch.device) -> None:
        """TLLM_MUSESPARK_ROUTER_WARMUP=1: the first eager ``_d8_router`` call of this process on this device (the
        executor's start-up warm-up) calls it once for every row count 1.._router_warmup_rows on a scratch input, so
        every specialization of the paths it picks (``router_bf16x3`` at 3..32 rows, ``router_bf16x3_large`` -- the
        CuTe BF16x3 GEMM's tile buckets and its split-K reduce's block sizes -- above the band, the built-in router
        elsewhere) is compiled or loaded before serving (otherwise some are first used long into serving). Never
        inside a CUDA graph capture or torch.compile, never twice per device; outputs are discarded."""
        from tensorrt_llm._torch.models.modeling_musespark_open import warm_router_rows

        _D8_ROUTER_WARMED.add(device.index)
        self._d8_router_warming = True
        try:
            seconds = warm_router_rows(self._d8_router, device, self._router_warmup_rows)
        finally:
            self._d8_router_warming = False
        logger.info(
            f"{TAG} dep8 router warm-up: every row count 1..{self._router_warmup_rows} through the flat "
            f"chain's router in {seconds:.2f} s on cuda:{device.index}"
        )

    def _d8_routing(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Top-8 ids (int32) and their renormalized weights in the leaf's routing-scale dtype:
        the built-in routing method, then the scheduler's cast. ``fast_route``: at 1..128 rows
        (the call's rows; the bucket's under a prefill graph) one kernel writes both, the
        weights already BF16, bitwise the built-in pair."""
        routing = self.experts.routing_method
        rows = logits.shape[0]
        if (
            self._d8_fast_route is not None
            and 0 < rows <= FAST_ROUTE_MAX_ROWS
            and logits.is_contiguous()
        ):
            return self._d8_fast_route(
                logits, routing.e_score_correction_bias, routing.renorm_eps, self._d8_pdl
            )
        ids, scales = routing.apply(logits)
        return ids.to(torch.int32), _to_scales_dtype(self.experts, scales)

    def _d8_pool(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self._replicated_projection(self.pooler, hidden_states, self._pool_gather_workspace)

    def _d8_expert_input(self, pooled: torch.Tensor, fused: bool):
        """The pre-expert norm: the built-in's unfused ``pre_expert_norm`` under a MoE
        communication (its ``prepare_expert_input``); the leaf quantizes it before dispatch.
        ``preexpert_quant`` (``fused``: no zero-token rank this step, an agreed fact): the norm
        and the NVFP4 quant in one kernel, handed to the dispatch as the quantized rows.

        A rank with no rows this step (the zero-token fix pads it after this call) gets its no
        rows back without a kernel launch: the built-in launches flashinfer's CuTe-DSL norm with an
        empty grid there, which fails (``CUDA_LAUNCH_INVALID_CONFIG``) -- in serving no rank reaches
        the MoE empty while another has rows, because attention DP pads empty ranks with a dummy
        request."""
        if pooled.shape[0] == 0:
            return pooled
        if self._d8_quant is None or not fused:
            return self.pre_expert_norm(pooled)
        backend = self.experts.backend
        gain = self._d8_quant_gain
        if gain is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"{TAG} dep8 preexpert_quant: layer {self.layer_idx}'s first call is inside a "
                    "CUDA-graph capture; its gain is derived on an eager call first"
                )
            if backend.w3_w1_weight.shape[-1] * 2 != pooled.shape[-1]:
                raise RuntimeError(
                    f"{TAG} dep8 preexpert_quant: the experts take {backend.w3_w1_weight.shape[-1] * 2} "
                    f"columns, the pooled rows have {pooled.shape[-1]}"
                )
            gain = self._d8_quant_gain = (self.pre_expert_norm.weight.float() + 1).to(pooled.dtype)
        codes, scales = self._d8_quant(
            pooled,
            gain,
            self.pre_expert_norm.variance_epsilon,
            backend.fc31_input_scale.reshape(1),
            self._d8_pdl,
        )
        return Fp4QuantizedTensor(
            codes.view(torch.uint8), scales.view(torch.uint8), is_sf_swizzled=False
        )

    def _d8_routing_hooks(self, ids: torch.Tensor, scales: torch.Tensor):
        """The scheduler's hooks between routing and dispatch, in its order: route capture,
        expert statistics, the layer-wise calibrator (each inert unless configured)."""
        from tensorrt_llm._torch.moe.expert_statistic import ExpertStatistic
        from tensorrt_llm._torch.route_capture import get_active_route_capture
        from tensorrt_llm.tools.layer_wise_benchmarks import get_calibrator

        route_capture = get_active_route_capture()
        if route_capture is not None:
            route_capture.capture(self.layer_idx, ids, 0)
        num_slots = self.experts.num_slots
        ExpertStatistic.set_layer(self.layer_idx)
        ExpertStatistic.maybe_add_info(num_slots, ids)
        ids = get_calibrator().maybe_collect_or_replay_slots(num_slots, ids)
        return ids, scales

    def _d8_experts(self, x_fp4, x_sf, ids, scales) -> List[torch.Tensor]:
        """The leaf's expert call, unfinalized: ``(gemm2_output, expert_weights,
        expanded_idx_to_permuted_idx)`` over this rank's slot window. ``cute_experts``: a round in
        its band (decided from the dispatched rows, agreed; the bucket under a prefill graph) runs
        the CuTe DSL call instead, which returns no expert weights (the finalize does not read them)."""
        from tensorrt_llm._torch._experimental.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
            fp4_block_scale_moe_runner,
        )

        cute = self._d8_cute
        if cute is not None:
            forms = cute.forms(x_fp4.shape[0])
            if forms is not None:
                return cute(x_fp4, x_sf, ids, scales, forms)

        from .kernels.flat_moe import expert_arguments

        arguments = expert_arguments(self.experts.backend)
        tactic = None
        if self._d8_tactics is not None:
            # expert_tactics: the tactic of the call's bucket (the table holds every bucket the
            # rule can return: checked at load).
            tactic = self._d8_tactics.tactic(x_fp4.shape[0])
        return run_experts(
            fp4_block_scale_moe_runner,
            arguments,
            x_fp4,
            x_sf,
            ids,
            scales,
            tactic=tactic,
        )

    def _d8_finalize_rows(self, triple, ids, scales, output_dtype) -> Tuple[torch.Tensor, bool]:
        """The model's finalize on the dispatched rows, cast to the activation dtype (the
        scheduler's ``_finalize_before_combine``); the payload is staged, not in the workspace.

        ``finalize_in_workspace``: the BF16 finalize writes the rows once, rounded, into this
        rank's combine region of the one-sided workspace when the round allows it -- a 16-bit
        payload, the dispatched rows exactly ``ep_size x`` this round's
        ``runtime_max_tokens_per_rank``, no low-precision or CFT combine (agreed facts) -- and
        into a fresh BF16 buffer otherwise. The kernel follows the built-in finalize's choice of
        band from the dispatched rows (agreed) and the module's own switches."""
        gemm2_output, _expert_weights, index = triple
        rows = scales.shape[0]
        op = self._d8_finalize
        if op is None or output_dtype not in (torch.bfloat16, torch.float16):
            combined = self.finalize(gemm2_output, index, scales, rows, ids)
            return combined.to(output_dtype), False
        from .ops.moe.finalize_bf16 import kernel_for

        comm = self.experts.comm
        runtime_max = workspace_round(comm, rows)
        out, in_workspace = None, False
        if runtime_max:
            out = comm.get_combine_payload_tensor_in_workspace(
                runtime_max, self.expert_hidden_size, output_dtype
            ).view(rows, self.expert_hidden_size)
            in_workspace = True
        elif output_dtype != torch.bfloat16:
            out = torch.empty(
                (rows, self.expert_hidden_size), dtype=output_dtype, device=gemm2_output.device
            )
        kernel, num_warps = kernel_for(
            rows, self._large_finalize_sparse, self._large_finalize_4warps
        )
        skip = (
            self._d8_finalize_skip is not None
            and in_workspace
            and self._d8_finalize_skip(comm, index, gemm2_output.shape[0], self.layer_idx)
        )
        payload = op(
            gemm2_output,
            index,
            scales,
            self.post_expert_norm_weight,
            self.post_expert_norm_eps,
            out,
            kernel,
            num_warps,
            self._d8_pdl,
            **({"skip_unrouted": True} if skip else {}),
        )
        if in_workspace and payload.data_ptr() != out.data_ptr():
            raise RuntimeError(
                f"{TAG} dep8 finalize_in_workspace: the finalize did not write the combine region"
            )
        return payload, in_workspace


def _round_experts(comm: Any):
    """The experts + finalize of the protocol that took this round's dispatch, when that protocol runs them itself
    (``kernels.a2a_stack.StackProtocol.experts_and_finalize``), else None (the chain's own steps)."""
    state = getattr(comm, "_dispatch_state", None)
    protocol = (
        state.get("d8_protocol")
        if isinstance(state, dict) and state.get("phase") == "dispatched"
        else None
    )
    return getattr(protocol, "experts_and_finalize", None)


def workspace_round(comm: Any, rows: int) -> int:
    """``finalize_in_workspace``'s decision for a round of ``rows`` dispatched rows: the round's
    ``runtime_max_tokens_per_rank`` when the finalize may write the combine's payload in place in
    the one-sided workspace, else 0. Agreed facts only: the rows are exactly ``ep_size x`` the
    round's maximum as the dispatch recorded it, and the combine is neither low-precision nor CFT
    (``use_cft_for_combine``: the image's CFT combine takes rounds of at most 128 tokens per rank
    when the driver supports counted writes; it reads its own staging, not the workspace)."""
    return workspace_round_why(comm, rows)[0]


def workspace_round_why(comm: Any, rows: int) -> Tuple[int, str]:
    """``workspace_round`` and, when it is 0, the first of its conditions that failed (the fallback's reason)."""
    runtime_max = rows // comm.ep_size
    if runtime_max <= 0:
        return 0, "fewer rows than ep_size"
    if rows != comm.ep_size * runtime_max:
        return 0, "rows not a multiple of ep_size"
    if runtime_max != comm._dispatch_state.get("runtime_max_tokens_per_rank"):
        return 0, "rows not ep_size x the dispatch's round maximum"
    if comm.use_low_precision_combine:
        return 0, "low-precision combine"
    if comm.use_cft_for_combine(runtime_max):
        return 0, "CFT combine"
    return runtime_max, ""


class WorkspaceFinalize:
    """``finalize_in_workspace`` on a BF16-expert layer (layers 0 and 61), which keeps the built-in
    MoE call: the layer's ``experts.unfinalized_combine_fn``, the finalize ``ExternalCommMoEScheduler``
    runs on the dispatched rows before its combine (``_finalize_before_combine``).

    When the round allows it (``workspace_round``) and the call is the one the op takes (a dense
    ``[rows, 8]`` index and weights, gemm2 rows of unit stride), it stores the finalize as BF16 once
    into this rank's combine region (``finalize_bf16``, the built-in's kernel choice for the rows and
    the module's switches) and sets the communication's ``payload_in_workspace`` for the combine that
    follows in the same forward: the scheduler's ``.to(bf16)`` is then the identity and the combine
    reads the payload in place (its staging copy and the cast kernel disappear). Bitwise the built-in
    finalize (FP32 sum) + the scheduler's cast + the staging copy, as on the flat chain. Every other
    call is the module's own finalize, unchanged -- counted, the first one warned about, with its
    reason (``finalize_fallback.FALLBACK``: its kernels are the built-in's, compiled only when one runs).
    The scheduler decides the flag afresh on every forward before the finalize runs
    (``_build_comm_plan``), so a True set here reaches only this forward's combine; replay runs what
    the capture decided.
    """

    def __init__(self, moe: MuseSparkOpenMoE, op: Any, pdl: bool) -> None:
        self.moe = moe
        self.op = op
        self.pdl = bool(pdl)
        #: Calls served in place / by the module's finalize (host counters for the tests).
        self.in_workspace = 0
        self.builtin = 0
        #: TLLM_MUSESPARK_FINALIZE_WARMUP (default off): the built-in finalize's kernels launched at this process's
        #: first eager call on a device, once per specialization a fallback can ask for (finalize_fallback).
        self.warm = _ff.warmup_enabled()

    def __call__(
        self,
        gemm2_output: torch.Tensor,
        expanded_idx_to_permuted_idx: torch.Tensor,
        routing_weights: torch.Tensor,
        num_tokens: int,
        token_selected_slots: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from .ops.moe.finalize_bf16 import HIDDEN, TOP_K, kernel_for

        moe = self.moe
        comm = moe.experts.comm
        if self.warm and _ff.warm_pending(
            gemm2_output, torch.cuda.is_current_stream_capturing(), torch.compiler.is_compiling()
        ):
            _ff.warm_builtin_finalize(
                moe,
                gemm2_output,
                expanded_idx_to_permuted_idx,
                routing_weights,
                log=logger,
                tag=TAG,
            )
        rows = int(num_tokens)
        runtime_max, why = (
            workspace_round_why(comm, rows)
            if (
                tuple(routing_weights.shape) == (rows, TOP_K)
                and routing_weights.is_contiguous()
                and expanded_idx_to_permuted_idx.numel() == rows * TOP_K
                and expanded_idx_to_permuted_idx.is_contiguous()
                and gemm2_output.is_cuda
                and gemm2_output.stride(-1) == 1
                and gemm2_output.shape[-1] >= HIDDEN
            )
            else (0, "operands the op does not take")
        )
        if not runtime_max:
            self.builtin += 1
            _ff.FALLBACK.note(
                why,
                rows,
                moe.layer_idx,
                torch.cuda.is_current_stream_capturing(),
                log=logger,
                tag=TAG,
            )
            return moe.finalize(
                gemm2_output,
                expanded_idx_to_permuted_idx,
                routing_weights,
                num_tokens,
                token_selected_slots,
            )
        out = comm.get_combine_payload_tensor_in_workspace(
            runtime_max, HIDDEN, torch.bfloat16
        ).view(rows, HIDDEN)
        kernel, num_warps = kernel_for(rows, moe._large_finalize_sparse, moe._large_finalize_4warps)
        payload = self.op(
            gemm2_output,
            expanded_idx_to_permuted_idx,
            routing_weights,
            moe.post_expert_norm_weight,
            moe.post_expert_norm_eps,
            out,
            kernel,
            num_warps,
            self.pdl,
        )
        if payload.data_ptr() != out.data_ptr():
            raise RuntimeError(
                f"{TAG} dep8 finalize_in_workspace: the finalize did not write the combine region"
            )
        comm.payload_in_workspace = True
        self.in_workspace += 1
        return payload


#: ``router_pool_overlap``'s band (the built-in prepare overlap's ``_PREPARE_OVERLAP_MAX_TOKENS``):
#: router and pool on two streams at 1..128 local rows.
OVERLAP_MAX_ROWS = 128
#: The band under the gen lever ``router_pool_overlap_512`` (the built-in's
#: ``_LARGE_PREPARE_OVERLAP_MAX_TOKENS``, the ``MUSESPARK_OPEN_LARGE_PREPARE_OVERLAP``): 1..512 local rows,
#: so DFlash verify steps of 17..64 requests overlap the router and top-8 with the pool too.
OVERLAP_LARGE_MAX_ROWS = 512

#: ``fast_route``'s band (the built-in fused routing kernel's): 1..128 rows.
FAST_ROUTE_MAX_ROWS = 128

#: ``router_bf16x3``'s two bands: the 3..32-row op and the op above 128 rows.
ROUTER_SMALL_ROWS = (3, 32)
#: Devices whose ``_d8_router`` paths this process warmed (``Dep8MoE._d8_warm_router_once``).
_D8_ROUTER_WARMED: set = set()


def ops_warm_pending(moe, hidden_states: torch.Tensor) -> bool:
    """Whether ``moe._d8_router`` should warm its paths now: on CUDA, not warming already, not under a CUDA graph
    capture or torch.compile, and not done on this device."""
    return (
        hidden_states.is_cuda
        and not getattr(moe, "_d8_router_warming", False)
        and hidden_states.device.index not in _D8_ROUTER_WARMED
        and not torch.compiler.is_compiling()
        and not torch.cuda.is_current_stream_capturing()
    )


ROUTER_LARGE_ABOVE = 128


def run_experts(op, arguments, x_fp4, x_sf, ids, scales, *, tactic) -> List[torch.Tensor]:
    """``op`` (the catalog ``fp4_block_scale_moe_runner``) over the dispatched rows, unfinalized,
    with the leaf's arguments; ``tactic`` None asks the autotuner, as the leaf does."""
    a = arguments
    return op(
        None,
        None,
        x_fp4,
        x_sf.flatten().view(torch.float8_e4m3fn),
        a["gemm1_weights"],
        a["gemm1_weights_scale"],
        a["gemm1_bias"],
        a["gemm1_alpha"],
        a["gemm1_beta"],
        a["gemm1_clamp_limit"],
        a["gemm2_weights"],
        a["gemm2_weights_scale"],
        a["gemm2_bias"],
        a["output1_scale_scalar"],
        a["output1_scale_gate_scalar"],
        a["output2_scale_scalar"],
        a["num_experts"],
        ids.shape[-1],
        None,
        None,
        a["intermediate_size"],
        a["local_expert_offset"],
        a["local_num_experts"],
        None,
        a["routing_method_type"],
        False,
        a["act_type"],
        topk_weights=scales,
        topk_ids=ids,
        output=None,
        tune_max_num_tokens=a["tune_max_num_tokens"],
        use_dp=a["use_dp"],
        **({} if tactic is None else {"tactic": tactic}),
    )


def _pad_rows(tensor, rows: int):
    """``tensor`` with zero rows appended up to ``rows`` (the scheduler's ``torch.cat`` with
    ``new_zeros``)."""
    if isinstance(tensor, Fp4QuantizedTensor):
        raise RuntimeError(f"{TAG} dep8 flat_moe pads before quantizing")
    if tensor.shape[0] >= rows:
        return tensor
    return torch.cat([tensor, tensor.new_zeros((rows - tensor.shape[0], tensor.shape[1]))], dim=0)


def _dispatch_kwargs(experts) -> dict:
    """The scheduler's extra dispatch arguments: the sanitize request of a backend that asks for
    sanitized expert ids, a W4AFP8 pre-quant scale (absorbed by the one-sided communication)."""
    kwargs = {}
    if experts.backend.input_requirement.requires_sanitized_expert_ids:
        kwargs["enable_sanitize_expert_ids"] = True
    quant_scales = getattr(experts, "quant_scales", None)
    if quant_scales is not None and hasattr(quant_scales, "pre_quant_scale_1"):
        kwargs["pre_quant_scale"] = quant_scales.pre_quant_scale_1
    return kwargs


def _to_scales_dtype(experts, scales: torch.Tensor) -> torch.Tensor:
    """The scheduler's routing-scale cast to the backend's ``routing_scales_dtype``."""
    dtype = experts.backend.input_requirement.routing_scales_dtype
    return scales if dtype is None else scales.to(dtype)

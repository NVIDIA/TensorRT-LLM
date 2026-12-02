# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1 generation worker on sm_107 with attention DP over every rank and the experts split over all of them
(DEP4 / DEP8 / DEP16), on the MegaMoE CuteDSL fused-communication MoE.

Layout: ``ModelingV2MiniMaxM31FlashNvfp4Sm107Dep`` (the routed class) wraps ``MiniMaxM31DepModel`` (the built-in text
decoder's modules hold the weights); after the weights load, ``cache_derived_state`` installs the hand-offs, builds the
per-layer ``LayerPlan``s and the two Targets, and each step goes to ``PrefillTarget`` (context rows present) or
``DecodeTarget`` (generation rows only). The Targets run each layer in execution order through the module functions
``_attention``, ``_moe`` (with ``_shared_expert``), ``_dense`` and ``_boundary``: the built-in modules that hold the
weights (attention, routed experts, the shared expert's and the dense MLP's projections) and this ModelCore's ops
(``ops/``: the boundary and post-attention add + RMSNorms with their hand-offs, the router GEMM, the shared expert's
SwiGLU), each of which picks its kernel by rows."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, List, Optional, Tuple

import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget, disable_v2_by_default
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark import (
    dflash_merge as _dflash_merge,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark import dspark_glue_install as _dsg
from tensorrt_llm._torch.models.modeling_minimaxm3 import (
    MiniMaxM3Model,
    MiniMaxM3MoE,
    MiniMaxM3VLForConditionalGeneration,
    get_moe_layer_ids,
    get_text_config,
)
from tensorrt_llm._torch.modules import logits_processor as _logits_processor
from tensorrt_llm._torch.modules.multi_stream_utils import maybe_execute_in_parallel
from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as _megamoe_op
from tensorrt_llm._torch.moe.fused_moe.interface import MoESchedulerKind
from tensorrt_llm._torch.pyexecutor.sampler.ops import flashinfer as _sampler_flashinfer
from tensorrt_llm._torch.speculative import dspark as _spec_dspark
from tensorrt_llm._torch.speculative import interface as _spec_interface
from tensorrt_llm._torch.utils import EventType
from tensorrt_llm.logger import logger

from .. import runtime_hooks_compat
from ..msa import engine as _msa_engine
from ..ops import native_swiglu as _swiglu
from ..ops import step_hooks as _step_hooks
from ..ops.add_rmsnorm import m31_fused_add_rmsnorm
from ..ops.moe.megamoe_local import local_impl as _megamoe_local
from ..runtime_hooks_compat import MsaRuntimePolicy, RuntimeHooks
from . import drafter_mxfp8 as _mxd
from . import gumbel_draft as _gumbel
from . import idx_pdl as _ipdl
from . import idxk_producer as _ik
from . import lc2_decode as _lc2
from . import logits_widen as _widen
from . import markov_glue as _glue
from . import merge_mxfp8 as _mx
from . import norm_mxfp8 as _nm
from . import pad_fill as _pad_fill
from . import pad_mask as _pad
from . import proj_pin as _pp
from . import rej_mc_fi as _rej
from . import router_operand as _ro
from . import sfp_mc_fi as _sfp
from . import shared_mxfp8 as _sm
from . import softmax_mc as _softmax
from . import topp_det as _topp
from .engagement import ARM_IDENTITIES, identity_lines, moe_engagement
from .ops.activation.m31_dep_swiglu_mxfp8 import m31_dep_swiglu_mxfp8
from .ops.gemm.m31_dep_router_split_gemm import m31_dep_router_split_gemm
from .ops.norm.m31_dep_norm_mxfp8 import m31_dep_norm_mxfp8
from .ops.norm.m31_dep_norm_router_operand import m31_dep_norm_router_operand
from .pdl import ENABLE_PDL

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from tensorrt_llm._torch.model_config import ModelConfig

# The GPU architecture this target is written for (SM107).
_SM = (10, 7)

# The kernel the SM107 MegaMoE op builds per launch bucket (cute_dsl_megamoe_custom_op._construct_megamoe_kernel); a
# rejected gen-phase specialization builds the generic kernel and is logged at debug level only.
_KERNEL = (
    f"RubinInferenceGenphaseMegaMoE up to {_megamoe_op._SM107_GENPHASE_MAX_TOKENS_PER_RANK} tokens per rank "
    f"(generic-kernel buckets {sorted(_megamoe_op._SM107_GENERIC_KERNEL_BUCKETS)}), RubinInferenceMegaMoE otherwise"
)


def dep_runtime_hooks() -> Optional[RuntimeHooks]:
    """The target's step-loop hooks: the sm_107 TP targets' hooks wherever this target's path takes them, in four
    groups, plus the late-compile detector (it only logs), the cross-rank tactic merge, the tactic persistence, the
    int32 prompt tokens and the disaggregated draft window. They are built for this engine (``runtime_hooks_compat``):
    a requested hook the engine does not have is dropped and logged.

    * Tactic merge: every attention-DP rank tunes its GEMMs on its own, and rank-local profiling noise otherwise leaves
      the ranks serving different tactics for one shape (CUTLASS on some ranks, FlashInfer on others); the slowest rank
      then sets every MoE collective. The merge keeps the fastest tuned tactic per shape on every rank. The sm_107 MXFP8
      GEMM backends write the same bits, so the merge changes timing only.
    * Tactic persistence: a tuning run (``TLLM_AUTOTUNER_CACHE_PATH`` set) also saves the FlashInfer MXFP8 tactics of
      the warmup and decode-graph passes into that cache, so a restart reuses them for every pass.
    * Step loop, in two halves:

      - Ordering and timing: the overlap loop runs on the execution stream, the sampler copies its store to the host
        on a side stream, the iteration log takes one timing event per boundary, and a finished KV receive commits
        its prompt blocks for reuse after the step's forward is launched instead of before it (the request itself
        never reads the reuse tree). Only the streams, the timing events and when the commit's host work runs change.
      - Input path: a decode step's small input copies go out as one pack, scattered in parallel by the decode graph's
        prologue from a window uploaded on a side stream; uploads whose values the device already holds are skipped
        and a changed packed table stages only its changed span; the MSA KV lengths are derived once per speculative
        step; the spec sampler's Philox seeds / offsets ride the pack, and the accepted-draft counts are not uploaded
        (nothing on this target's path reads ``spec_metadata.num_accepted_draft_tokens``); the drafter's batch map and
        block table are copied only on change (a few changed page indices patched from the host). The same values
        reach the device; these items change which copies carry them. The spec sampler's slot ids are uploaded on
        every step.
    * Native step launches (inside the step loop, where the build carries the ops): the sm_107 TP targets' four
      step-glue launches, from the family module ``ops.step_hooks`` (CUDA C++ ops, no Triton), each writing what the
      line it replaces writes: the decode graph's step-input prologue in one launch (with the step epoch), the
      speculative step correction in one launch, the MSA KV-length correction in one launch instead of ~23 and the
      engine's previous-batch input gathers in one launch (STEP_GATHER_FUSED). The step-input pack never launches a
      Triton kernel (``pack_cpp_scatter``): without the one-launch prologue the pack is issued before the replay by the
      native serial scatter.
    * MSA metadata (inside the step loop's input path): block-table copies with unchanged inputs skipped, pool views
      built once, block-id tables copied from the page-index views, and the sub-page expansion done inside the forward.
      The tables a forward reads are the same.
    * Kernels: FlashInfer's CuTe DSL MXFP8 GEMM above 32 rows at its pinned tactics (bitwise the default tactic's
      output) and the sampler tail without its no-op bookkeeping launches (bitwise).
    * Fixes: the MSA cache's E4M3 writes saturate as the CUDA FP8 writers do (bitwise for every finite in-range value),
      the MSA KV pools are zeroed at allocation and priced at their real footprint, and the standalone drafter's pool
      takes its sizing / resize fixes and its per-step reserve with a guard page.
    * Prompt tokens: every request's prompt reaches
      LlmRequest as the executor request's int32 array instead of a list. The shared context-only scope is extended to
      every request type, since this generation worker's requests are generation-only. The tokens are the same.
    * Draft window: the drafter's prompt window travels with the target's KV, so this worker's drafter starts from the
      prompt instead of an empty window. That changes the drafts and so the acceptance length, not the target's
      distribution. A request whose context worker ships no window starts from an empty one.

    Never armed: the short-sequence identity selection and the greedy-only Philox skip."""
    native = _step_hooks.ops_available()
    state = "on" if native else "off"
    logger.info(
        f"[M3.1 DEP] native step launches: prologue {state}, spec offsets {state}, "
        f"MSA kv update {state}, STEP_GATHER_FUSED {state}; step-input pack without Triton on"
    )
    hooks = dict(
        sparse_attention=_msa_engine.sparse_attention_classes(),
        late_compile_detect=True,
        merge_tuned_tactics_across_ranks=True,
        pack_step_inputs=True,
        pack_parallel_scatter=True,
        pack_in_graph=True,
        pack_early_copy=True,
        pack_step_epoch=native,
        pack_prologue_op=_step_hooks.step_prologue if native else None,
        pack_cpp_scatter=True,
        skip_unchanged_h2d=True,
        h2d_changed_span=True,
        kv_lens_update_once=True,
        spec_offsets_op=_step_hooks.spec_offsets if native else None,
        spec_step_fold=_step_hooks.M3DSparkStepFold() if native else None,
        loop_on_execution_stream=True,
        pack_spec_rng_uploads=True,
        spec_small_h2d=True,
        skip_accepted_draft_upload=True,
        spec_batch_map_changed_only=True,
        sampler_d2h_side_stream=True,
        skip_unchanged_draft_block_offsets=True,
        patch_unchanged_draft_block_offsets=True,
        iteration_timing_one_event=True,
        mxfp8_pinned_tactics=True,
        spec_tail_bookkeep=True,
        fp8_saturating_casts=True,
        msa_kv_cache_fixes=True,
        draft_pool_fixes=True,
        draft_kv_reserve_guard=True,
        disagg_draft_kv=True,
        defer_gen_reuse_commit=True,
        context_token_array=True,
        token_array_all_requests=True,
        ctx_batch_wait_skip=True,
        gpu_timestamps=True,
        persist_flashinfer_mxfp8_tactics=True,
    )
    msa_policy = dict(
        skip_unchanged_block_offsets=True,
        reuse_pool_views=True,
        block_ids_from_views=True,
        forward_staging=True,
        kv_update=_step_hooks.msa_kv_update if native else None,
    )
    return runtime_hooks_compat.build(hooks, msa=msa_policy, target=__name__)


def armed_hooks(hooks: Optional[RuntimeHooks]) -> List[str]:
    """The names of the hooks ``hooks`` sets away from their defaults (``msa.<field>`` for the MSA policy)."""
    if hooks is None:
        return []
    names = [
        f.name for f in fields(hooks) if f.name != "msa" and getattr(hooks, f.name) != f.default
    ]
    default_msa = MsaRuntimePolicy()
    names += [
        f"msa.{f.name}"
        for f in fields(hooks.msa)
        if getattr(hooks.msa, f.name) != getattr(default_msa, f.name)
    ]
    return names


# The engine's override registries each item installs through, by item; a registry the runtime does not have is None,
# and its item installs nothing (the stock op runs).
_OVERRIDE_SETTERS = {
    "SOFTMAX_MC": (getattr(_sampler_flashinfer, "set_softmax_override", None),),
    "TOPP_DET": (getattr(_sampler_flashinfer, "set_top_p_renorm_override", None),),
    "DEP_PAD_FILL": (getattr(_spec_interface, "set_padding_rows_fill_override", None),),
    "DEP_REJ_MC_FI": (
        getattr(_spec_interface, "set_chain_speculative_sampling_override", None),
        getattr(_spec_interface, "set_chain_speculative_sampling_slot_override", None),
    ),
    "DEP_SFP_MC_FI": (getattr(_sampler_flashinfer, "set_sampling_from_probs_override", None),),
    "DEP_MARKOV_GLUE": (getattr(_spec_dspark, "set_ancestral_glue_override", None),),
    "DEP_GUMBEL_DRAFT": (getattr(_spec_dspark, "set_ancestral_block_override", None),),
    "DEP_LOGITS_WIDEN": (getattr(_logits_processor, "set_logits_widen_override", None),),
}


def _setters(item: str):
    """The registry setters of ``item``, or None when the runtime lacks any of them."""
    setters = _OVERRIDE_SETTERS[item]
    return None if any(setter is None for setter in setters) else setters


def _install_sampler_overrides() -> None:
    """Install ``softmax_mc.softmax_mc`` and ``topp_det.top_p_renorm_det`` as the sampler's softmax and top-p renorm
    overrides, each when its op is built, ``pad_fill.pad_rows_fill`` as its padding-row fill, ``rej_mc_fi``'s two forms
    as the rejection sampler's chain overrides when its ops are built, ``sfp_mc_fi.sampling_from_probs_mc_fi`` as the
    sampler's sampling-from-probs override when its op is built, ``markov_glue.MarkovGlue`` as the DSpark ancestral
    loop's glue, ``gumbel_draft.draw_block`` as the DSpark ancestral block's sampler when its Triton module imports (the
    loop, with the overrides above, is then its fallback), and ``logits_widen.widen`` as the logits processor's
    widening, and log the eight engagements once per rank. An item whose override registry this runtime does not have
    installs nothing and logs that instead."""
    setters = {item: _setters(item) for item in _OVERRIDE_SETTERS}
    if setters["SOFTMAX_MC"] and _softmax.mc_op() is not None:
        setters["SOFTMAX_MC"][0](_softmax.softmax_mc)
    if setters["TOPP_DET"] and _topp.topp_det_op() is not None:
        setters["TOPP_DET"][0](_topp.top_p_renorm_det)
    if setters["DEP_PAD_FILL"]:
        setters["DEP_PAD_FILL"][0](_pad_fill.pad_rows_fill)
    if (
        setters["DEP_REJ_MC_FI"]
        and _rej.mc_fi_op() is not None
        and _rej.mc_fi_slots_op() is not None
    ):
        setters["DEP_REJ_MC_FI"][0](_rej.chain_spec_mc_fi)
        setters["DEP_REJ_MC_FI"][1](_rej.chain_spec_mc_fi_slots)
    if setters["DEP_SFP_MC_FI"] and _sfp.sfp_mc_fi_op() is not None:
        setters["DEP_SFP_MC_FI"][0](_sfp.sampling_from_probs_mc_fi)
    if setters["DEP_MARKOV_GLUE"]:
        setters["DEP_MARKOV_GLUE"][0](_glue.MarkovGlue())
    if setters["DEP_GUMBEL_DRAFT"] and _gumbel.block_sampler() is not None:
        setters["DEP_GUMBEL_DRAFT"][0](_gumbel.draw_block)
    if setters["DEP_LOGITS_WIDEN"]:
        setters["DEP_LOGITS_WIDEN"][0](_widen.widen)
    for item, module in (
        ("SOFTMAX_MC", _softmax),
        ("TOPP_DET", _topp),
        ("DEP_PAD_FILL", _pad_fill),
        ("DEP_REJ_MC_FI", _rej),
        ("DEP_SFP_MC_FI", _sfp),
        ("DEP_MARKOV_GLUE", _glue),
        ("DEP_GUMBEL_DRAFT", _gumbel),
        ("DEP_LOGITS_WIDEN", _widen),
    ):
        if setters[item] is None:
            logger.info(
                f"[M3.1 DEP] {item}: not taken: its override registry is not available on this runtime; "
                "the stock op runs"
            )
        else:
            module.log_engagement()


class _NoPadMask:
    """The step's pad-row hand-over where no MoE layer takes a pad mask (``pad_mask.install`` found none): nothing to
    build or clear."""

    def begin(self, attn_metadata, spec_metadata, num_tokens: int) -> None:
        pass

    def end(self) -> None:
        pass


_NO_PAD_MASK = _NoPadMask()


@dataclass(frozen=True)
class HandoffBuffers:
    """The hand-off buffers reserved at load on this rank's device; a step's hand-off is their leading rows (up to
    ``merge_mxfp8.MAX_ROWS``). ``qkv_*``: the boundary norm's MXFP8 rows for the next qkv_proj (``norm_mxfp8``);
    ``replicas``: the post-attention norm's router operand (``router_operand``); ``gate_up_*`` / ``down_*``: the shared
    expert's MXFP8 activations (``shared_mxfp8``)."""

    qkv_q8: torch.Tensor
    qkv_sf: torch.Tensor
    replicas: torch.Tensor
    gate_up_q8: torch.Tensor
    gate_up_sf: torch.Tensor
    down_q8: torch.Tensor
    down_sf: torch.Tensor


@dataclass(frozen=True)
class LayerPlan:
    """One decoder layer as the Targets run it, fixed at load: the built-in layer's modules that hold the weights (the
    ops read the norms' weights off them at the call) and its kind.

    ``post_norm``: the post-attention add + RMSNorm. ``next_norm``: the boundary add + RMSNorm out of this layer: the
    next layer's input norm, whose MXFP8 qkv_proj (``next_qkv``; its weight and scales are what the L2 prefetch reads)
    takes the norm's MXFP8 rows, or, after the last layer (``last``), the final norm. A MoE layer has
    ``moe`` (gate, routed experts, shared expert), a dense layer ``mlp``; exactly one is set."""

    index: int
    last: bool
    attn: torch.nn.Module
    post_norm: torch.nn.Module
    next_norm: torch.nn.Module
    next_qkv: Optional[torch.nn.Module]
    moe: Optional[MiniMaxM3MoE]
    mlp: Optional[torch.nn.Module]


def _captures(spec_metadata, layer: int) -> bool:
    """Whether the drafter captures ``layer``'s output this step (DSpark / Eagle3 capture layers)."""
    return spec_metadata is not None and spec_metadata.is_layer_capture(layer)


def _attention(plan: LayerPlan, hidden_states, position_ids, attn_metadata, lora_params, kwargs):
    """The layer's attention: qkv_proj (on the boundary norm's MXFP8 rows where offered), the MSA attention and
    o_proj, all in the built-in attention module. Under attention DP the o_proj output is this rank's rows; no
    all-reduce."""
    return plan.attn(
        position_ids=position_ids,
        hidden_states=hidden_states,
        attn_metadata=attn_metadata,
        all_reduce_params=None,
        lora_params=lora_params,
        **kwargs,
    )


def _shared_expert(plan: LayerPlan, buffers: HandoffBuffers, hidden_states, lora_params):
    """The MoE layer's shared expert: gate_up_proj (on the post-attention norm's MXFP8 rows where offered), the
    SwiGLU-OAI writing the down_proj's MXFP8 rows, down_proj. A LoRA step runs the built-in GatedMLP forward."""
    mlp = plan.moe.shared_experts
    if lora_params:
        return mlp(hidden_states, lora_params=lora_params)
    h1 = mlp.gate_up_proj(hidden_states)
    h2, down_rows = m31_dep_swiglu_mxfp8(
        h1,
        mlp.swiglu_alpha,
        mlp.swiglu_beta,
        mlp.swiglu_limit,
        buffers.down_q8,
        buffers.down_sf,
        ENABLE_PDL,
    )
    _sm.DOWN_SLOT.offer(h2, down_rows)
    return mlp.down_proj(h2, all_reduce_params=None, layer_idx=mlp.layer_idx)


def _moe(
    plan: LayerPlan, buffers: HandoffBuffers, hidden_states, residual, attn_metadata, lora_params
):
    """The post-attention add + RMSNorm and the MoE block under attention DP on the fused-communication MegaMoE: the
    norm writes the router's replicated operand and the shared gate_up_proj's MXFP8 rows; the router GEMM and the
    routed launch (its own cross-rank dispatch and combine: the output is this rank's rows, globally combined) run
    beside the shared expert on the aux stream; then shared + routed in place (the built-in ``MiniMaxM3MoE.forward``'s
    attention-DP branch). Returns (hidden_states, residual)."""
    moe = plan.moe
    hidden_states, residual, operand, gate_up_rows = m31_dep_norm_router_operand(
        hidden_states,
        residual,
        plan.post_norm.weight,
        plan.post_norm.variance_epsilon,
        buffers.replicas,
        buffers.gate_up_q8,
        buffers.gate_up_sf,
        ENABLE_PDL,
    )
    _sm.GATE_UP_SLOT.offer(hidden_states, gate_up_rows)

    def routed():
        router_logits = m31_dep_router_split_gemm(hidden_states, operand, moe.gate.split_weight)
        return moe.experts(
            hidden_states,
            router_logits,
            all_rank_num_tokens=attn_metadata.all_rank_num_tokens,
            use_dp_padding=False,
            lora_params=lora_params,
        )

    def shared():
        return _shared_expert(plan, buffers, hidden_states, lora_params)

    routed_output, shared_output = maybe_execute_in_parallel(
        routed,
        shared,
        moe.event_dict[EventType.Main],
        moe.event_dict[EventType.MoeShared],
        moe.aux_stream,
        disable_on_compile=True,
    )
    return shared_output.add_(routed_output), residual


def _dense(plan: LayerPlan, hidden_states, residual, lora_params):
    """The post-attention add + RMSNorm and the dense layer's SwiGLU-OAI MLP (NATIVE_SWIGLU's row-grid activation
    where installed). Returns (hidden_states, residual)."""
    hidden_states, residual = m31_fused_add_rmsnorm(
        hidden_states, residual, plan.post_norm.weight, plan.post_norm.variance_epsilon
    )
    hidden_states = plan.mlp(hidden_states, final_all_reduce_params=None, lora_params=lora_params)
    return hidden_states, residual


def _boundary(plan: LayerPlan, buffers: HandoffBuffers, hidden_states, residual):
    """The add + RMSNorm out of a layer: into the next layer, also writing its qkv_proj's MXFP8 rows (offered in
    ``norm_mxfp8.SLOT``); after the last layer, the final norm. Returns (hidden_states, residual)."""
    norm = plan.next_norm
    if plan.last:
        return m31_fused_add_rmsnorm(hidden_states, residual, norm.weight, norm.variance_epsilon)
    qkv = plan.next_qkv
    hidden_states, residual, qkv_rows = m31_dep_norm_mxfp8(
        hidden_states,
        residual,
        norm.weight,
        norm.variance_epsilon,
        buffers.qkv_q8,
        buffers.qkv_sf,
        qkv.weight,
        qkv.weight_scale,
        ENABLE_PDL,
    )
    _nm.SLOT.offer(hidden_states, qkv_rows)
    return hidden_states, residual


class PrefillTarget:
    """A step with context rows (prefill, or context and generation rows together): embedding, the first layer's input
    norm, then per layer attention, the post-attention norm with the MoE block (``_moe``) or the dense MLP
    (``_dense``), the drafter's capture on a capture layer, and the boundary norm (``_boundary``). Holds no weights:
    the plans name the built-in modules that do.

    The layer order is the decode Target's; the ops choose their kernels by rows (the hand-off kernels serve up to 448
    rows, a step above takes FlashInfer's norm and the stock quantize; the MegaMoE launch picks its bucket kernel)."""

    def __init__(
        self,
        embed: torch.nn.Module,
        first_norm: torch.nn.Module,
        layers: Tuple[LayerPlan, ...],
        buffers: HandoffBuffers,
    ):
        self._embed = embed
        self._first_norm = first_norm
        self._layers = layers
        self._buffers = buffers

    def forward(
        self, attn_metadata, input_ids, position_ids, inputs_embeds, spec_metadata, **kwargs
    ):
        lora_params = kwargs.pop("lora_params", None)
        hidden_states = self._embed(input_ids) if inputs_embeds is None else inputs_embeds
        residual = hidden_states
        hidden_states = self._first_norm(hidden_states)
        for plan in self._layers:
            hidden_states = _attention(
                plan, hidden_states, position_ids, attn_metadata, lora_params, kwargs
            )
            if plan.moe is not None:
                hidden_states, residual = _moe(
                    plan, self._buffers, hidden_states, residual, attn_metadata, lora_params
                )
            else:
                hidden_states, residual = _dense(plan, hidden_states, residual, lora_params)
            if _captures(spec_metadata, plan.index):
                spec_metadata.maybe_capture_hidden_states(plan.index, hidden_states, residual)
            hidden_states, residual = _boundary(plan, self._buffers, hidden_states, residual)
        return hidden_states


class DecodeTarget:
    """A step with generation rows only (decode, or a DSpark verify of 1 + draft-length rows per request; the step a
    decode CUDA graph captures): the prefill Target's layer order. Holds no weights."""

    def __init__(
        self,
        embed: torch.nn.Module,
        first_norm: torch.nn.Module,
        layers: Tuple[LayerPlan, ...],
        buffers: HandoffBuffers,
    ):
        self._embed = embed
        self._first_norm = first_norm
        self._layers = layers
        self._buffers = buffers

    def forward(
        self, attn_metadata, input_ids, position_ids, inputs_embeds, spec_metadata, **kwargs
    ):
        lora_params = kwargs.pop("lora_params", None)
        hidden_states = self._embed(input_ids) if inputs_embeds is None else inputs_embeds
        residual = hidden_states
        hidden_states = self._first_norm(hidden_states)
        for plan in self._layers:
            hidden_states = _attention(
                plan, hidden_states, position_ids, attn_metadata, lora_params, kwargs
            )
            if plan.moe is not None:
                hidden_states, residual = _moe(
                    plan, self._buffers, hidden_states, residual, attn_metadata, lora_params
                )
            else:
                hidden_states, residual = _dense(plan, hidden_states, residual, lora_params)
            if _captures(spec_metadata, plan.index):
                spec_metadata.maybe_capture_hidden_states(plan.index, hidden_states, residual)
            hidden_states, residual = _boundary(plan, self._buffers, hidden_states, residual)
        return hidden_states


def layer_plans(model: MiniMaxM3Model) -> Tuple[LayerPlan, ...]:
    """The decoder layers as the Targets run them, checked once at load (each failure names its reason): attention DP
    leaves no layer all-reduce to fuse; every norm the Targets run as an op is FlashInfer's plain fused add + RMSNorm
    (the form the ops' kernels copy bit for bit); every MoE block is a MiniMax-M3 block with a shared expert on the
    fused-communication backend, whose routed output is already combined across ranks."""
    layers = list(model.layers)
    plans = []
    for i, layer in enumerate(layers):
        if (
            layer.allreduce is not None
            or layer.pre_feed_forward_fusion
            or layer.post_feed_forward_fusion
        ):
            raise RuntimeError(
                f"[M3.1 DEP] layer {layer.layer_idx} fuses a TP all-reduce; the DEP Targets serve attention DP only"
            )
        last = i == len(layers) - 1
        next_norm = model.norm if last else layers[i + 1].input_layernorm
        if layer.next_layer_layernorm is not next_norm:
            raise RuntimeError(
                f"[M3.1 DEP] layer {layer.layer_idx}'s boundary norm is not wired (setup_aliases did not run)"
            )
        for norm in (layer.post_attention_layernorm, next_norm):
            reason = _nm.flashinfer_norm_decline_reason(norm)
            if reason is not None:
                raise RuntimeError(f"[M3.1 DEP] layer {layer.layer_idx}: {reason}")
        moe = layer.block_sparse_moe
        if moe is not None and (
            type(moe) is not MiniMaxM3MoE
            or moe.shared_experts is None
            or moe.allreduce is not None
            or not moe.routed_output_is_global
        ):
            raise RuntimeError(
                f"[M3.1 DEP] layer {layer.layer_idx}: the DEP Targets run a MiniMax-M3 MoE block with a shared "
                "expert on a fused-communication backend under attention DP"
            )
        qkv = None if last else layers[i + 1].self_attn.qkv_proj
        plans.append(
            LayerPlan(
                index=layer.layer_idx,
                last=last,
                attn=layer.self_attn,
                post_norm=layer.post_attention_layernorm,
                next_norm=next_norm,
                next_qkv=qkv,
                moe=moe,
                mlp=layer.mlp if moe is None else None,
            )
        )
    return tuple(plans)


class MiniMaxM31DepModel(MiniMaxM3Model):
    """This ModelCore's text decoder: the built-in decoder's modules (embedding, layers, final norm) hold the weights;
    ``bind_targets`` (at load) gives it the two Targets, and each step goes to one of them.

    The routed class turns its built-in ``MiniMaxM3Model`` into this class once the Targets are built
    (``cache_derived_state``); the instance, its modules and weights are unchanged."""

    def bind_targets(self, prefill: PrefillTarget, decode: DecodeTarget) -> None:
        self._prefill_target = prefill
        self._decode_target = decode

    def forward(
        self,
        attn_metadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        spec_metadata=None,
        **kwargs,
    ) -> torch.Tensor:
        """Hand the step to the prefill Target when it has context rows, else to the decode Target."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        target = self._prefill_target if attn_metadata.num_contexts else self._decode_target
        return target.forward(
            attn_metadata, input_ids, position_ids, inputs_embeds, spec_metadata, **kwargs
        )


@disable_v2_by_default
class ModelingV2MiniMaxM31FlashNvfp4Sm107Dep(MiniMaxM3VLForConditionalGeneration):
    """MiniMax-M3.1 DEP generation worker, sm_107: the built-in model's modules and weights, checked and identified,
    run by this ModelCore's Targets (``PrefillTarget`` / ``DecodeTarget`` through ``MiniMaxM31DepModel``), with its own
    kernels.

    The layers, weights, samplers and speculative path are the built-in class's, with these replacements: the
    sparse layers' generation decode attention runs LC2 (``lc2_decode``: within the stock Triton decode's
    float64-reference band, not bitwise), on the calls LC2 takes the block-owner decode OWN-T (DEP_OWNT, likewise not
    bitwise), and either hands its o_proj
    the output's MXFP8 form (``merge_mxfp8``, bitwise the o_proj's own quantize), the spec sampler's softmax and
    top-p renorm run SOFTMAX_MC (``softmax_mc``) and TOPP_DET (``topp_det``), both bitwise FlashInfer's, its
    CUDA-graph padding rows are filled in place with only
    those rows written (DEP_PAD_FILL, ``pad_fill``, bitwise the stock fills), its rejection step runs REJ_MC_FI on the
    slot-indexed draft rows (``rej_mc_fi``, bitwise FlashInfer's chain sampling), its draft draws run SFP_MC_FI
    (``sfp_mc_fi``, bitwise FlashInfer's sampling from probabilities), the DSpark ancestral draft loop's
    per-position gather, widening add and proposal store run in one launch each (DEP_MARKOV_GLUE, ``markov_glue``,
    bitwise the stock lines), the logits processor widens the vocabulary slice of the lm_head output in one
    vectorized launch (DEP_LOGITS_WIDEN, ``logits_widen``, bitwise ``.float()``), each layer boundary's add + RMSNorm
    hands the next qkv_proj its MXFP8
    form (DEP_NORM_MXFP8, ``norm_mxfp8``, bitwise the stock norm and quantize), each MoE layer's post-attention
    add + RMSNorm writes its gate's replicated operand (DEP_ROUTER_OPERAND, ``router_operand``, bitwise the stock norm
    and ``torch.cat``) and its shared expert's gate_up_proj MXFP8 operand, the shared expert's SwiGLU writes its
    down_proj's (DEP_SHARED_MXFP8, ``shared_mxfp8``, bitwise the stock norm, SwiGLU and quantizes), and
    qkv_proj / o_proj run the CuTe DSL MXFP8 GEMM at its pinned tuned tactic (DEP_PROJ_PIN,
    ``proj_pin``, bitwise the default tactic). Routing declines a deployment other than DEP on MEGAMOE_CUTEDSL
    (``deployment.py``); construction refuses any of the config's MoE layers (``get_moe_layer_ids``) whose
    implementation identity is not the arm's exact one (``engagement.ARM_IDENTITIES``; the resolver's fallback is
    CutlassFusedMoE), then logs each rank's MoE identity.

    On this engine the MoE backend is the stock MegaMoE (the family's local backend needs a resolution hook the engine
    does not have), the MSA decode library has no ``sparse_decode_hook`` and the sampler has none of the override
    registries, so LC2 / OWN-T / the o_proj hand-off, PAD_MASK and the eight sampler items decline at load and log why
    (each is a load-time install; no step checks them).

    The Targets run every layer boundary, MoE post-attention norm, router GEMM and shared-expert SwiGLU as this
    ModelCore's ops (``ops/norm``, ``ops/gemm``, ``ops/activation``), whose hand-offs the consumers' linear methods
    take; ``cache_derived_state`` checks once that every layer qualifies and fails the load with the reason if not.

    Built only for a deployment that sets ``modeling_v2`` itself (``@disable_v2_by_default``).
    """

    runtime_hooks = dep_runtime_hooks()

    def __init__(self, model_config: "ModelConfig[PretrainedConfig]"):
        mapping = model_config.mapping
        super().__init__(model_config)
        # The family's MSA backend in place of main's when the engine builds its step metadata (msa.engine).
        for layer in self.model.layers:
            _msa_engine.use_family_backend(layer.self_attn)
        if getattr(self.model, "disagg_remote_tail_replay", False):
            raise NoTarget(
                "the MiniMax-M3.1 DEP target does not serve the attention-DP remote tail replay"
            )
        _, moe_layer_ids = get_moe_layer_ids(get_text_config(model_config.pretrained_config))
        identities = moe_engagement(
            self.model.layers,
            moe_layer_ids,
            MoESchedulerKind.FUSED_COMM,
            # The MegaMoE local implementation where the runtime's MoE resolution can select it, else the stock one.
            ARM_IDENTITIES[_megamoe_local.is_registered()],
        )
        for line in identity_lines(mapping.rank, mapping.world_size, identities, _KERNEL):
            logger.info(line)
        self._rank = mapping.rank
        self._hidden_size = get_text_config(model_config.pretrained_config).hidden_size
        self._lc2_layers = 0
        self._merge_layers = 0
        self._proj_pins = 0
        self._idxk_producer_nvfp4 = False
        self._idx_pdl = False
        self._native_swiglu = 0
        self._mxdraft = (0, 0)
        self._dspark_glue = {}
        self._pad_mask = _pad.PadMask(mapping.rank)
        self._pad_layers = 0
        # The step's pad-row hand-over: the PadMask once a MoE layer takes it (cache_derived_state), else nothing.
        self._step_pad = _NO_PAD_MASK
        _install_sampler_overrides()
        self._dflash_merge = _dflash_merge.install()

    def cache_derived_state(self) -> None:
        """The built-in model's derived state, then, once the weights are real and before the executor sizes its KV
        pool: LC2's decode hooks with their o_proj hand-off; the hand-off consumers (every qkv_proj after a layer
        boundary, every shared expert's gate_up_proj and down_proj), checked to qualify with the gates; the projection
        pins, the drafter's items and the pad mask; the workspaces and hand-off buffers on this rank's device; then
        the Targets (``layer_plans``, ``PrefillTarget`` / ``DecodeTarget``, bound to ``MiniMaxM31DepModel``). This
        runs here, not in ``__init__``: with deferred weight creation a layer's MSA decode library exists only once
        ``create_weights`` has built its FMHA manager, and a gate's split BF16 weight only once its weights load."""
        super().cache_derived_state()
        layers = self.model.layers
        self._lc2_layers = _lc2.install(layers)
        self._merge_layers = _mx.install(layers, _lc2.serves) if self._lc2_layers else 0
        # The Targets run every layer boundary, MoE post-attention norm and shared expert through their hand-off ops,
        # so each must qualify; these are facts of the loaded weights, so a miss fails the load with its reason.
        for item, reason in (
            ("DEP_NORM_MXFP8", _nm.install(layers)),
            ("DEP_ROUTER_OPERAND", _ro.check(layers)),
            ("DEP_SHARED_MXFP8", _sm.install(layers)),
        ):
            if reason is not None:
                raise RuntimeError(f"[M3.1 DEP] {item}: {reason}")
        self._proj_pins = _pp.install(layers, self.model_config)
        self._idxk_producer_nvfp4 = _ik.install()
        self._idx_pdl = _ipdl.install()
        # NATIVE_SWIGLU: the dense layers' MLPs and the drafter's MLPs (the MoE layers' shared experts run the
        # DEP_SHARED_MXFP8 op).
        draft = getattr(self, "draft_model", None)
        self._native_swiglu = _swiglu.install(
            [getattr(layer, "mlp", None) for layer in layers]
            + (list(draft.modules()) if draft is not None else [])
        )
        # DEP_DRAFTER_MXFP8: the drafter's qkv / o / gate_up / down projections as MXFP8 GEMMs on the checkpoint's own
        # MXFP8 weights (vLLM's DEP drafter layout; not bitwise the BF16 GEMMs, gated on natural AL). After
        # NATIVE_SWIGLU, so the rows it does not take keep that activation.
        self._mxdraft = _mxd.install(draft)
        # DEP_DSPARK_GLUE: the TP targets' DSpark drafter-glue set on the in-tree DSpark worker
        # (ops/dspark/dspark_glue_install; CUDA C++ ops, bitwise, the stock lines for any layout an op does not
        # take). The lean drafter glue is on at every draft length here: DEP has no drafter all-reduce (what keeps the
        # TP targets' lean glue to short drafts), and in bound mode with shift_label and block_size == K its sites are
        # bitwise (dflash.py keeps the stock lines for any other layout).
        worker = getattr(self, "spec_worker", None)
        self._dspark_glue = _dsg.install_dspark_glue(
            worker,
            draft,
            draft_len=int(getattr(getattr(worker, "spec_config", None), "max_draft_len", 0) or 0),
            device=torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else None,
            s10_any_draft_len=True,
        )
        self._pad_layers, left_out = _pad.install(layers, self._pad_mask)
        skip = _pad.arm_lc2(self._pad_mask, self._pad_layers, self._lc2_layers)
        self._step_pad = self._pad_mask if self._pad_layers else _NO_PAD_MASK
        self._log_engagement(left_out, skip)
        device = next(self.parameters()).device
        if device.type != "cuda":
            return
        with torch.cuda.device(device):
            if self._lc2_layers:
                _lc2.reserve_workspace(device)
                _lc2.reserve_own_t_workspace(device)
            if self._merge_layers:
                _mx.reserve(device)
            _nm.reserve(device, self._hidden_size)
            _ro.reserve(device, self._hidden_size)
            _sm.reserve(device)
            _softmax.prebuild(device)
            _topp.prebuild(device)
            _rej.prebuild(device)
            _sfp.prebuild(device)
        # The Targets: the layers' modules and the hand-off buffers, fixed from here on; each step goes to one of them.
        plans = layer_plans(self.model)
        shared = next(p.moe.shared_experts for p in plans if p.moe is not None)
        buffers = HandoffBuffers(
            *_nm.full_buffers(device, self._hidden_size),
            _ro.full_buffer(device, self._hidden_size),
            *_sm.full_buffers(device, shared.gate_up_proj.in_features),
            *_sm.full_buffers(device, shared.down_proj.in_features),
        )
        first_norm = layers[0].input_layernorm
        prefill = PrefillTarget(self.model.embed_tokens, first_norm, plans, buffers)
        decode = DecodeTarget(self.model.embed_tokens, first_norm, plans, buffers)
        self.model.__class__ = MiniMaxM31DepModel
        self.model.bind_targets(prefill, decode)
        logger.info(
            f"[M3.1 DEP] rank {self._rank}: PrefillTarget / DecodeTarget over {len(plans)} layers "
            f"({sum(p.moe is not None for p in plans)} MoE, {sum(p.moe is None for p in plans)} dense)"
        )

    def _log_engagement(self, pad_left_out: Optional[str], lc2_skip: int) -> None:
        """Each rank's engagement lines: which load-time items took, and why the others did not."""
        layers = self.model.layers
        moe_layers = sum(getattr(layer, "block_sparse_moe", None) is not None for layer in layers)
        armed = armed_hooks(self.runtime_hooks)
        hooks = f"{len(armed)} armed" if self.runtime_hooks is not None else "built-in"
        handoff = f"on {self._merge_layers} layers" if self._merge_layers else "not taken"
        lc2 = (
            f"on {self._lc2_layers} layers (OWN-T {_lc2.own_t_status()}; split PDL on; "
            f"MXFP8 o_proj hand-off {handoff})"
            if self._lc2_layers
            else "not taken"
        )
        proj_pin = f"on {self._proj_pins} projections" if self._proj_pins else "not installed"
        logger.info(
            f"[M3.1 DEP] rank {self._rank}: hooks {hooks}; DEP_LC2 decode {lc2}; "
            f"DEP_NORM_MXFP8 qkv_proj hand-off on {len(layers) - 1} layer boundaries; "
            f"DEP_ROUTER_OPERAND gate operand from the post-attention norm on {moe_layers} MoE layers; "
            f"DEP_SHARED_MXFP8 shared expert MXFP8 hand-offs gate_up_proj and down_proj on {moe_layers} MoE layers; "
            f"DEP_PROJ_PIN qkv_proj / o_proj pinned CuTe DSL tactics {proj_pin}; "
            f"DEP_IDXK_PRODUCER_NVFP4 horizontal producer NVFP4 index-K pages "
            f"{_ik.status(self._idxk_producer_nvfp4)}; "
            f"DEP_IDX_PDL producer early trigger + reader pre-wait prefetch {_ipdl.status(self._idx_pdl)}; "
            "REJ_MC not installed"
        )
        logger.info(f"[M3.1 DEP] rank {self._rank}: armed hooks {' '.join(armed) or 'none'}")
        logger.info(
            f"[M3.1 DEP] rank {self._rank}: NATIVE_SWIGLU dense + drafter MLPs "
            f"{_swiglu.engagement(self._native_swiglu)}"
        )
        glue = _dsg.engagement(self._dspark_glue)
        logger.info(f"[M3.1 DEP] rank {self._rank}: DEP_DSPARK_GLUE drafter glue {glue}")
        logger.info(
            f"[M3.1 DEP] rank {self._rank}: NATIVE_DFLASH_MERGE drafter non-causal block merge "
            f"{'on' if getattr(self, '_dflash_merge', False) else 'not installed'}"
        )
        logger.info(
            f"[M3.1 DEP] rank {self._rank}: DEP_DRAFTER_MXFP8 drafter projections {_mxd.engagement(self._mxdraft)}"
        )
        pad = f"on {self._pad_layers} MoE layers" if self._pad_layers else "not taken"
        pad += f" ({pad_left_out})" if pad_left_out else ""
        if self._pad_layers:
            pad += (
                f", LC2 skip on {lc2_skip} layers" if lc2_skip else ", LC2 skip off (no LC2 layer)"
            )
        logger.info(f"[M3.1 DEP] rank {self._rank}: PAD_MASK {pad}")

    def forward(
        self,
        attn_metadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        return_context_logits: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        """The built-in forward (multimodal merge, the text decoder's Target, logits or the speculative worker), with
        the step's pad-row masks built first where a MoE layer takes them (``pad_mask``, fixed at load: else a no-op):
        the MoE row mask and, when armed, the LC2 decode's KV lengths with the padding requests' set to 0."""
        tokens = input_ids if input_ids is not None else inputs_embeds
        self._step_pad.begin(attn_metadata, kwargs.get("spec_metadata"), tokens.shape[0])
        try:
            return super().forward(
                attn_metadata,
                input_ids,
                position_ids,
                inputs_embeds,
                return_context_logits,
                **kwargs,
            )
        finally:
            self._step_pad.end()

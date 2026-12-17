# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1 generation worker on sm_107 with attention DP over every rank and the experts split over all of them
(DEP4 / DEP8 / DEP16 / DEP32), on the MegaMoE CuteDSL fused-communication MoE."""

from __future__ import annotations

import os
from dataclasses import fields
from typing import TYPE_CHECKING, List, Optional

import torch

from tensorrt_llm._torch.modeling_v2._features import PrefillCudaGraph
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget, disable_v2_by_default
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark import (
    dflash_merge as _dflash_merge,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark import dspark_glue_install as _dsg
from tensorrt_llm._torch.models.modeling_minimaxm3 import (
    MiniMaxM3VLForConditionalGeneration,
    get_moe_layer_ids,
    get_text_config,
)
from tensorrt_llm._torch.modules import logits_processor as _logits_processor
from tensorrt_llm._torch.moe.fused_moe.interface import MoESchedulerKind
from tensorrt_llm._torch.pyexecutor.runtime_hooks import MsaRuntimePolicy, RuntimeHooks
from tensorrt_llm._torch.pyexecutor.sampler.ops import flashinfer as _sampler_flashinfer
from tensorrt_llm._torch.speculative import dspark as _spec_dspark
from tensorrt_llm._torch.speculative import interface as _spec_interface
from tensorrt_llm._utils import mpi_world_size
from tensorrt_llm.logger import logger

from ..kernels.megamoe.fork import cute_dsl_megamoe_custom_op as _megamoe_op
from ..kernels.megamoe.fork import megamoe_replica_plan as _replicas
from ..m31_engine_features import M31_ENGINE_FEATURES, M31ExecutorEvents, arm_at_load
from ..msa import engine as _msa_engine
from ..ops import add_rmsnorm as _native_norm
from ..ops import native_swiglu as _swiglu
from ..ops import step_hooks as _step_hooks
from . import corun_band as _cb
from . import dense_mxfp8 as _dm
from . import dense_pin as _dp
from . import draft_attn_fa4 as _dfa4
from . import draft_bookkeep as _dbk
from . import draft_ctx_early as _dce
from . import draft_logits as _dlogits
from . import draft_merge_mxfp8 as _dmm
from . import draft_norm_fold as _dnf
from . import draft_norm_mxfp8 as _dnm
from . import drafter_mxfp8 as _mxd
from . import embed_mask as _em
from . import fused_verify as _fv
from . import gemm_provider as _gp
from . import gumbel_draft as _gumbel
from . import idx_pdl as _ipdl
from . import idxk_nvfp4 as _ikn
from . import idxk_producer as _ik
from . import idxq_fold as _iqf
from . import lc2_decode as _lc2
from . import logits_bf16 as _lbf
from . import logits_widen as _widen
from . import low_m_pin as _lmp
from . import main_stream as _ms
from . import markov_glue as _glue
from . import merge_mxfp8 as _mx
from . import msa_ws_early as _mwe
from . import norm_mxfp8 as _nm
from . import oskn as _oskn
from . import pad_fill as _pad_fill
from . import pad_mask as _pad
from . import proj_pin as _pp
from . import rej_mc_fi as _rej
from . import router_fold as _rf
from . import router_operand as _ro
from . import se_side as _ss
from . import sfp_mc_fi as _sfp
from . import shared_mxfp8 as _sm
from . import softmax_mc as _softmax
from . import tail as _tail
from . import topp_det as _topp
from . import verify_rows as _vrows
from . import vp_head as _vph
from .engagement import arm_identity, deployment_mismatch, identity_lines, moe_engagement
from .m31_switches import m31_disabled

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from tensorrt_llm._torch.model_config import ModelConfig

# The GPU architecture this target is written for (SM107).
_SM = (10, 7)

# DEP_REPLICAS: redundant expert slots for 32-way expert parallelism (6 slots a rank), one assignment per MoE layer,
# built offline from decode expert-routing histograms (v4: the bucket-32 shares refit on the
# high-concurrency decode row mix). Every plan only picks which copy of a logical expert a row reaches, so the routed
# output is the same. The MegaMoE layers built at construction take it where their EP size and expert count match.
REPLICA_PLAN_PATH = _replicas.registered_plan_path(
    os.path.join(os.path.dirname(_replicas.__file__), "replicas", "megamoe_replicas_v4.json"),
    os.path.join(os.path.dirname(_replicas.__file__), "replicas", "megamoe_replicas_v4.json"),
    prefer=True,
    warn=logger.warning,
)

# The kernel the SM107 MegaMoE op builds per launch bucket (cute_dsl_megamoe_custom_op._construct_megamoe_kernel); a
# rejected gen-phase specialization builds the generic kernel and is logged at debug level only.
_KERNEL = (
    f"RubinInferenceGenphaseMegaMoE up to {_megamoe_op._SM107_GENPHASE_MAX_TOKENS_PER_RANK} tokens per rank "
    f"(generic-kernel buckets {sorted(_megamoe_op._SM107_GENERIC_KERNEL_BUCKETS)}), RubinInferenceMegaMoE otherwise"
)


def dep_runtime_hooks() -> RuntimeHooks:
    """The target's step-loop hooks: the sm_107 TP targets' hooks wherever this target's path takes them, each under
    the TP targets' kill switch, in four groups, plus the late-compile detector (it only logs), the cross-rank
    tactic merge and the tactic bundle.

    * Tactic merge (``TRTLLM_M31_DISABLE_DEP_TACTIC_PIN=1`` keeps the per-rank choice): every attention-DP rank tunes
      its GEMMs on its own, and rank-local profiling noise otherwise leaves the ranks serving different tactics for
      one shape (CUTLASS on some ranks, FlashInfer on others); the slowest rank then sets every MoE collective. The
      merge keeps the fastest tuned tactic per shape on every rank. The sm_107 MXFP8 GEMM backends write the same
      bits, so the merge changes timing only.
    * Tactic bundle (``TRTLLM_M31_DISABLE_DEP_TACTIC_BUNDLE=1`` tunes every shape): at load
      (``ModelingV2MiniMaxM31FlashNvfp4Sm107Dep.cache_derived_state``), each rank loads its bundled pins of topology
      ``dep<N>``, N being the generation worker's world size (``m31_pins``: ``m31_tuning/sm107/dep<N>/``), so the
      shapes the bundle covers are served its tactics instead of being tuned again. Without a bundle file nothing is
      loaded. A tuning run (``TLLM_AUTOTUNER_CACHE_PATH`` set, which loads no bundle) also saves the FlashInfer MXFP8
      tactics of the warmup and decode-graph passes into that cache after warmup (``M31ExecutorEvents``), so a bundle
      converted from it covers every pass.
    * Step loop (``DEP_STEP_HOOKS``), in two halves:

      - Ordering and timing: the overlap loop runs on the execution stream, the sampler copies its store to the host
        on a side stream, and the iteration log takes one timing event per boundary. Only the streams and the timing
        events change.
      - Input path (``DEP_STEP_INPUTS``): a decode step's small input copies go out as one pack, scattered in parallel
        by the decode graph's prologue from a window uploaded on a side stream; uploads whose values the device already
        holds are skipped and a changed packed table stages only its changed span; the MSA KV lengths are derived once
        per speculative step; the spec sampler's Philox seeds / offsets and slot ids ride the pack; the drafter's block
        table is copied only on change (a few changed page indices patched from the host). The same values are meant
        to reach the device, but these items change which copies carry them.

      Item switches as on the TP targets: HOSTTAIL (its four items), HOST_D2H_SIDE, SMALL_H2D, PHILOX_PACK,
      KV_LENS_ONCE, PACK_PSCATTER, PACK_IN_GRAPH, PACK_EARLY_COPY, H2D_CHANGED_SPAN, BLOCKOFF_GUARD, BLOCKOFF_PATCH.
    * Native step launches (``DEP_STEP_NATIVE``, inside the step loop; ``TRTLLM_M31_DISABLE_DEP_STEP_NATIVE=1`` restores
      the engine's own lines, as the group switch does): the sm_107 TP targets' four step-glue launches, from the
      family module ``ops.step_hooks`` (CUDA C++ ops, no Triton), each writing what the line it replaces writes:
      the decode graph's step-input prologue in one launch (``DEP_STEP_PROLOGUE``; with PACK_EARLY_COPY, and the step
      epoch), the speculative step correction in one launch (``DEP_SPEC_OFFSETS``), the MSA KV-length correction in one
      launch instead of ~23 (``DEP_MSA_KV_UPDATE``) and the engine's previous-batch input gathers in one launch
      (``STEP_GATHER_FUSED``). With the input path the step-input pack never launches a Triton kernel
      (``step_hooks.cpp_step_pack``, no switch): without the one-launch prologue the pack is issued before the replay by
      the native serial scatter.
    * MSA metadata (``DEP_MSA_POLICY``, inside the step loop's input path): block-table copies with unchanged inputs
      skipped and pool views built once. The tables a forward reads are the same.
    * Kernels (``DEP_KERNEL_HOOKS``): FlashInfer's CuTe DSL MXFP8 GEMM above 32 rows at its pinned tactics (bitwise
      the default tactic's output) and the sampler tail without its no-op bookkeeping launches (TAIL_BOOKKEEP, bitwise).
    * Fixes (``DEP_FIX_HOOKS``): the standalone drafter's pool takes its per-step reserve with a guard page. The
      pool's sizing / resize fixes are always on: without them a windowed drafter's mirror can run out of pages
      mid-serving.

    Never armed: the short-sequence identity selection and the greedy-only Philox skip.
    ``TRTLLM_M31_DISABLE_<GROUP>=1`` turns a group off; ``TRTLLM_M31_DISABLE_DEP_HOOKS=1`` keeps the built-in model's
    hooks except the draft pool's sizing / resize fixes."""
    if m31_disabled("DEP_HOOKS"):
        return RuntimeHooks(draft_pool_fixes=True)
    step = not m31_disabled("DEP_STEP_HOOKS")
    inputs = step and not m31_disabled("DEP_STEP_INPUTS")
    host_tail = step and not m31_disabled("HOSTTAIL")
    spec_inputs = inputs and host_tail
    parallel_scatter = inputs and not m31_disabled("PACK_PSCATTER")
    in_graph = parallel_scatter and not m31_disabled("PACK_IN_GRAPH")
    draft_offsets = inputs and not m31_disabled("BLOCKOFF_GUARD")
    msa = inputs and not m31_disabled("DEP_MSA_POLICY")
    native = step and not m31_disabled("DEP_STEP_NATIVE") and _step_hooks.ops_available()
    early_copy = in_graph and not m31_disabled("PACK_EARLY_COPY")
    prologue = native and early_copy and not m31_disabled("DEP_STEP_PROLOGUE")
    offsets = native and not m31_disabled("DEP_SPEC_OFFSETS")
    kv_update = native and not m31_disabled("DEP_MSA_KV_UPDATE")
    fold = native and not m31_disabled("STEP_GATHER_FUSED")
    state = {True: "on", False: "off"}
    logger.info(
        f"[M3.1 DEP] native step launches: prologue {state[prologue]}, spec offsets {state[offsets]}, "
        f"MSA kv update {state[kv_update]}, STEP_GATHER_FUSED {state[fold]}; step-input pack without Triton "
        f"{state[inputs] if inputs else 'off (no pack)'}"
    )
    kernels = not m31_disabled("DEP_KERNEL_HOOKS")
    fixes = not m31_disabled("DEP_FIX_HOOKS")
    bundle = not m31_disabled("DEP_TACTIC_BUNDLE")
    attention_backend_cls, kv_cache_manager_cls = _msa_engine.backend_classes()
    return RuntimeHooks(
        sparse_attention=_msa_engine.sparse_attention_classes(),
        attention_backend_cls=attention_backend_cls,
        kv_cache_manager_cls=kv_cache_manager_cls,
        late_compile_detect=True,
        merge_tuned_tactics_across_ranks=not m31_disabled("DEP_TACTIC_PIN"),
        pack_step_inputs=inputs,
        pack_parallel_scatter=parallel_scatter,
        pack_in_graph=in_graph,
        pack_early_copy=early_copy,
        # The graph-shape exchange also agrees on the generation-only graph to replay, so a speculative step skips
        # the all-gather of the per-rank input counts that graph fixes.
        skip_adp_count_gather=step,
        pack_step_epoch=prologue,
        pack_prologue_op=_step_hooks.step_prologue if prologue else None,
        step_input_pack_factory=_step_hooks.cpp_step_pack(
            parallel_scatter=parallel_scatter,
            in_graph=in_graph,
            early_copy=early_copy,
            step_epoch=prologue,
            prologue_op=_step_hooks.step_prologue if prologue else None,
        )
        if inputs
        else None,
        skip_unchanged_h2d=inputs,
        h2d_changed_span=inputs and not m31_disabled("H2D_CHANGED_SPAN"),
        kv_lens_update_once=spec_inputs and not m31_disabled("KV_LENS_ONCE"),
        spec_offsets_op=_step_hooks.spec_offsets if offsets else None,
        spec_step_fold=_step_hooks.M3DSparkStepFold() if fold else None,
        loop_on_execution_stream=step,
        pack_spec_rng_uploads=spec_inputs and not m31_disabled("PHILOX_PACK"),
        spec_small_h2d=spec_inputs and not m31_disabled("SMALL_H2D"),
        sampler_d2h_side_stream=host_tail and not m31_disabled("HOST_D2H_SIDE"),
        skip_unchanged_draft_block_offsets=draft_offsets,
        patch_unchanged_draft_block_offsets=draft_offsets and not m31_disabled("BLOCKOFF_PATCH"),
        iteration_timing_one_event=step,
        mxfp8_pinned_tactics=kernels,
        spec_tail_bookkeep=kernels and not m31_disabled("TAIL_BOOKKEEP"),
        draft_pool_fixes=True,
        draft_kv_reserve_guard=fixes,
        context_onehot_index_fill=True,
        kv_fabric_write=True,
        bounce_scatter_on_order_stream=True,
        # Generation worker: each admitted request's decode headroom reserved (no tier below GPU), and the
        # executor thread on two dedicated cores.
        disagg_gen_completion_reservation=True,
        executor_thread_pin_cores=2,
        # With KV-balanced admission, the most expensive rank holds requests out of a step when that shortens the
        # step enough; the deferral's step cost model is fitted on this model's generation steps.
        adp_decode_defer=True,
        ctx_batch_wait_skip=True,
        postlaunch_admission=True,
        gpu_timestamps=True,
        **M31_ENGINE_FEATURES,
        executor_events=M31ExecutorEvents() if bundle else None,
        msa=MsaRuntimePolicy(
            skip_unchanged_block_offsets=msa,
            reuse_pool_views=msa,
            kv_update=_step_hooks.msa_kv_update if kv_update else None,
        ),
    )


def armed_hooks(hooks: RuntimeHooks) -> List[str]:
    """The names of the hooks ``hooks`` sets away from their defaults (``msa.<field>`` for the MSA policy)."""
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


def _install_sampler_overrides() -> None:
    """Install ``softmax_mc.softmax_mc`` and ``topp_det.top_p_renorm_det`` as the sampler's softmax and top-p renorm
    overrides, each when its op is built, ``pad_fill.pad_rows_fill`` as its padding-row fill, ``rej_mc_fi``'s two forms
    as the rejection sampler's chain overrides when its ops are built, ``sfp_mc_fi.sampling_from_probs_mc_fi`` as the
    sampler's sampling-from-probs override when its op is built, ``markov_glue.MarkovGlue`` as the DSpark ancestral
    loop's glue, ``gumbel_draft.draw_block`` as the DSpark ancestral block's sampler when its Triton module imports (the
    loop, with the overrides above, is then its fallback) and ``logits_widen.widen`` as the logits processor's
    widening, and log the engagements once per rank. The hooks of the model's own spec worker are
    ``_install_spec_worker_overrides``'s."""
    if _softmax.mc_op() is not None:
        _sampler_flashinfer.set_softmax_override(_softmax.softmax_mc)
    if _topp.topp_det_op() is not None:
        _sampler_flashinfer.set_top_p_renorm_override(_topp.top_p_renorm_det)
    _spec_interface.set_padding_rows_fill_override(_pad_fill.pad_rows_fill)
    # Padding rows of the decode graphs get a one-hot logits row and uniform probs, so the sampler's filters converge
    # on them at once (their outputs are discarded), and the fused verify takes steps that carry padding rows.
    _spec_interface.set_cheap_padding_rows(True)
    logger.info(
        "[M3.1 DEP] DEP_CHEAP_PAD_ROWS: engaged (one-hot padding logits, uniform padding probs)"
    )
    if _rej.mc_fi_op() is not None and _rej.mc_fi_slots_op() is not None:
        _spec_interface.set_chain_speculative_sampling_override(_rej.chain_spec_mc_fi)
        _spec_interface.set_chain_speculative_sampling_slot_override(_rej.chain_spec_mc_fi_slots)
    if _sfp.sfp_mc_fi_op() is not None:
        _sampler_flashinfer.set_sampling_from_probs_override(_sfp.sampling_from_probs_mc_fi)
    _spec_dspark.set_ancestral_glue_override(_glue.MarkovGlue())
    if _gumbel.block_sampler() is not None:
        _spec_dspark.set_ancestral_block_override(_gumbel.draw_block)
    _logits_processor.set_logits_widen_override(_widen.widen)
    for module in (_softmax, _topp, _pad_fill, _rej, _sfp, _glue, _gumbel, _widen, _fv):
        module.log_engagement()
    _vrows.log_engagement()


def _install_spec_worker_overrides(worker: Optional[_spec_interface.SpecWorkerBase]) -> None:
    """Install, on the model's own spec ``worker``, ``gumbel_draft``'s early position-0 hooks when the block sampler is
    built, ``draft_logits.draft_head`` as the DSpark draft head (BF16 draft logits to the block sampler) and
    ``fused_verify.fused_verify`` as the rejection accept's fused verify when its op is built. They live and die with
    the worker, so a model loaded later in the process keeps the stock paths."""
    if worker is None:
        return
    _gumbel.install_pos0_early(worker)
    if isinstance(worker, _spec_dspark.DSparkWorker):
        _spec_dspark.install_draft_head_override(worker, _dlogits.draft_head)
    if _fv.fused_verify_op() is not None:
        _spec_interface.install_fused_verify_override(worker, _fv.fused_verify)


@disable_v2_by_default
@PrefillCudaGraph.supported()
class ModelingV2MiniMaxM31FlashNvfp4Sm107Dep(MiniMaxM3VLForConditionalGeneration):
    """MiniMax-M3.1 DEP generation worker, sm_107: the built-in model, checked and identified, with its own kernels.

    The layers, weights, forward, samplers and speculative path are the built-in class's, with these replacements: the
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
    vectorized launch (DEP_LOGITS_WIDEN, ``logits_widen``, bitwise ``.float()``), on the MegaMoE local backend the MoE
    layers' top-k reduce runs in the shared-expert add and, where that norm is FlashInfer's, the boundary add + RMSNorm
    (DEP_TAIL, ``tail``, bitwise the stock tail), each layer boundary's add + RMSNorm hands the next qkv_proj its MXFP8
    form (DEP_NORM_MXFP8, ``norm_mxfp8``, bitwise the stock norm and quantize), each MoE layer's post-attention
    add + RMSNorm writes its gate's replicated operand (DEP_ROUTER_OPERAND, ``router_operand``, bitwise the stock norm
    and ``torch.cat``) and its shared expert's gate_up_proj MXFP8 operand, the shared expert's SwiGLU writes its
    down_proj's (DEP_SHARED_MXFP8, ``shared_mxfp8``, bitwise the stock norm, SwiGLU and quantizes), at 8-way expert
    parallelism the MegaMoE launches of the buckets above 32 up to 64 rows per rank keep the shared expert beside them
    on the aux stream (DEP_CORUN_BAND, ``corun_band``, the same outputs), the buckets above 64 up to 128 run it there
    on a 28-SM green-context side stream beside the 184-CTA routed launch where every rank can split its device
    (DEP_SE_SIDE, ``se_side``, the same outputs; at 8-, 16- and 32-way expert parallelism, every bucket up to 128
    rows with its low and mid bands), and
    qkv_proj / o_proj run the CuTe DSL MXFP8 GEMM at its pinned tuned tactic (DEP_PROJ_PIN,
    ``proj_pin``, bitwise the default tactic). With TRTLLM_M31_DISABLE_DEP_LC2=1 the outputs are bitwise the stock DEP
    deployment's when both run the same autotuner tactics. Construction refuses a deployment other than DEP on
    MEGAMOE_CUTEDSL, and any of
    the config's MoE layers (``get_moe_layer_ids``) whose implementation identity is not the arm's exact one
    (``engagement.ARM_IDENTITIES``; the resolver's fallback is CutlassFusedMoE), then logs each rank's MoE identity.

    Built only for a deployment that sets ``modeling_v2`` itself (``@disable_v2_by_default``).
    """

    # A disaggregated worker keeps a separate draft KV cache unless TRTLLM_DISAGG_SHARED_DRAFT_KV is set.
    shares_draft_kv_by_default = False

    runtime_hooks = dep_runtime_hooks()

    def __init__(self, model_config: "ModelConfig[PretrainedConfig]"):
        assert torch.cuda.get_device_capability() == _SM, (
            f"this target is built for sm_{_SM[0]}{_SM[1]}, the device is sm_"
            f"{''.join(map(str, torch.cuda.get_device_capability()))}"
        )
        mapping = model_config.mapping
        mismatch = deployment_mismatch(mapping, model_config.moe_backend)
        if mismatch is not None:
            raise NoTarget(
                f"the MiniMax-M3.1 DEP target does not serve this deployment: {mismatch}"
            )
        # DEP_REPLICAS: the MegaMoE layers built below take this target's redundant expert slot plan.
        _replicas.register_default_plan(REPLICA_PLAN_PATH)
        # The served sparse config (NVFP4 index-K with the fused QKV/index projection) on main's model (idxk_nvfp4).
        with _ikn.admit_served_sparse_config():
            super().__init__(model_config)
        # The family's MSA backend in place of main's when the engine builds its step metadata (msa.engine).
        for layer in self.model.layers:
            _msa_engine.use_family_backend(layer.self_attn)
        # The NVFP4 index-K producers on main's attention layers (an FP8 index-K layer keeps main's).
        self._idxk_nvfp4_layers = _ikn.install(self.model.layers)
        if getattr(self.model, "disagg_remote_tail_replay", False):
            raise NoTarget(
                "the MiniMax-M3.1 DEP target does not serve the attention-DP remote tail replay"
            )
        _, moe_layer_ids = get_moe_layer_ids(get_text_config(model_config.pretrained_config))
        identities = moe_engagement(
            self.model.layers,
            moe_layer_ids,
            MoESchedulerKind.FUSED_COMM,
            arm_identity(),
        )
        for line in identity_lines(mapping.rank, mapping.world_size, identities, _KERNEL):
            logger.info(line)
        self._rank = mapping.rank
        self._moe_ep_size = mapping.moe_ep_size
        self._hidden_size = get_text_config(model_config.pretrained_config).hidden_size
        self._lc2_layers = 0
        self._merge_layers = 0
        self._norm_sites = 0
        self._router_sites = 0
        self._router_folds = 0
        self._boundary_pad_sites = 0
        self._splitk_reduce = "not installed"
        self._shared_gate_up = 0
        self._shared_down = 0
        self._corun_band_layers = 0
        self._shared_plan_layers = 0
        self._se_side = (0, None, None)
        self._se_side_fenceless = 0
        self._proj_pins = 0
        self._dense_pins = 0
        self._low_m = {}
        self._dense_mxfp8 = 0
        self._msa_ws_early = _mwe.EarlyWorkspace()
        self._msa_ws_early_on = False
        self._idxk_producer_nvfp4 = False
        self._idx_pdl = False
        self._idxq_fold = False
        self._native_swiglu = 0
        self._mxdraft = (0, 0)
        self._draft_norm_sites = 0
        self._draft_merge_sites = 0
        self._draft_norm_fold = 0
        self._draft_fa4 = False
        self._logits_bf16 = False
        self._draft_bookkeep = {}
        self._dce = None
        self._embed_mask = False
        self._pre_glue = "not installed"
        self._plain_norms = 0
        self._dspark_glue = {}
        self._pad_mask = _pad.PadMask(mapping.rank)
        self._pad_layers = 0
        self._oskn_sites = 0
        _install_sampler_overrides()
        _install_spec_worker_overrides(self.spec_worker)
        self._dflash_merge = _dflash_merge.install(getattr(self, "draft_model", None))

    def cache_derived_state(self) -> None:
        """The built-in model's derived state, then, once the weights are real and before the executor sizes its KV
        pool, LC2's decode hooks with their o_proj hand-off, the tail, the boundary norms' qkv_proj hand-off, the
        post-attention norms' gate operand, and the workspaces of LC2's split, OWN-T, the three hand-offs, both sampler
        overrides, the rejection override and the draw override on this rank's device. The hooks go on here, not in
        ``__init__``: with deferred weight creation a layer's MSA decode library exists only once ``create_weights`` has
        built its FMHA manager, and a gate's split BF16 weight only once its weights load."""
        super().cache_derived_state()
        # NATIVE_ADD_RMSNORM's plain-norm wrappers come off first so the hand-off installs below see the stock forwards
        # (they decline a norm whose forward another install replaced); they go back on after them.
        _native_norm.uninstall_plain(self.model.modules())
        # The LC2 hook's split floor follows the experts' parallel size.
        _lc2.set_ep_size(self._moe_ep_size)
        self._lc2_layers = _lc2.install(self.model.layers)
        self._merge_layers = _mx.install(self.model.layers, _lc2.serves) if self._lc2_layers else 0
        tail_a, tail_b = _tail.install(self.model.layers, self.model_config)
        # The shared expert's placement by the MegaMoE backend's answers, on every MoE block the tail did not take too.
        self._shared_plan_layers = _tail.install_shared_plan(self.model.layers)
        self._norm_sites = _nm.install(self.model.layers)
        self._router_sites = _ro.install(self.model.layers)
        # DEP_ROUTER_SPLITK_REDUCE: the stock router GEMM's split counts, before any graph capture.
        self._splitk_reduce = (
            _ro.calibrate_splitk(self.model.layers) if self._router_sites else "no operand gate"
        )
        self._shared_gate_up, self._shared_down = _sm.install(self.model.layers, _ro.is_site)
        # DEP_DENSE_MXFP8: the dense layers' post-attention norm and SwiGLU hand their MXFP8 rows to the MLP GEMMs.
        self._dense_mxfp8 = _dm.install(self.model.layers)
        # DEP_SE_SIDE: a collective across ranks; where it engages the co-run band widens to its own.
        self._se_side = _ss.install(self.model.layers, _tail.serves)
        self._corun_band_layers = (
            _cb.install(self.model.layers, _ss.corun_band(), _ss.EP_SIZES)
            if self._se_side[0]
            else _cb.install(self.model.layers, _cb.DEFAULT_BAND, _cb.EP_SIZES)
        )
        # DEP_ROUTER_FOLD: on DEP_ROUTER_OPERAND's sites whose o_proj takes the decode's hand-off, where DEP_SE_SIDE put
        # the shared expert beside the routed launch (the router is then on the chain); the folded weights are built
        # here, before the KV pool is sized.
        self._router_folds = _rf.install(self.model.layers, bool(self._se_side[0]))
        # DEP_OSKN: the o_proj hand-off GEMMs of the layers whose router does not fold beside o_proj get their zeroed
        # output slots.
        self._oskn_sites = _oskn.install(
            self.model.layers,
            _mx.DepMergeMxfp8LinearMethod,
            folds=lambda layer: _rf.site_of(layer) is not None,
        )
        # The fenceless exchange beside the side stream: after the band, before any capture (agreed across ranks).
        self._se_side_fenceless = _ss.arm_fenceless(self.model.layers) if self._se_side[0] else 0
        self._proj_pins = _pp.install(self.model.layers, self.model_config)
        # DEP_DENSE_PIN: the dense layers' MLP GEMMs at pinned non-split-K CuTe DSL tactics (bitwise).
        self._dense_pins = _dp.install(self.model.layers, self.model_config)
        self._idxk_producer_nvfp4 = _ik.install()
        self._idx_pdl = _ipdl.install()
        self._idxq_fold = _iqf.install(self._idxk_producer_nvfp4)
        # DEP_OWNT_UJOIN: the fold's producer is joined inside the decode call (lc2_decode.defer_join).
        _iqf.set_join_hook(
            (_lc2.defer_join, _lc2.take_join) if self._idxq_fold and self._lc2_layers else None
        )
        # DEP_EMBED_MASK: the unsharded token embedding's out-of-range masking in four launches (bitwise); PRE_GLUE1
        # serves it, and the MSA reader's history workspace, in one launch each.
        self._embed_mask = _em.install(getattr(self.model, "embed_tokens", None))
        self._pre_glue = _em.install_pre_glue()
        # NATIVE_SWIGLU: the dense layers' MLPs and the drafter's MLPs (the MoE layers' shared experts are
        # DEP_SHARED_MXFP8's).
        draft = getattr(self, "draft_model", None)
        # The drafter's Gemma norms as plain norms ((1 + weight) folded at load), before any drafter install reads them.
        self._draft_gemma_folded = _dnm.fold_gemma_norms(draft)
        self._native_swiglu = _swiglu.install(
            [getattr(layer, "mlp", None) for layer in self.model.layers]
            + (list(draft.modules()) if draft is not None else [])
        )
        # DEP_DRAFTER_MXFP8: the drafter's qkv / o / gate_up / down projections as MXFP8 GEMMs on the checkpoint's own
        # MXFP8 weights (vLLM's DEP drafter layout; not bitwise the BF16 GEMMs, gated on natural AL). After
        # NATIVE_SWIGLU, so the rows it does not take keep that activation. TRTLLM_M31_DISABLE_DEP_DRAFTER_MXFP8=1 keeps
        # them BF16.
        self._mxdraft = _mxd.install(draft)
        # DRAFT_NORM_MXFP8 / DRAFT_MERGE_MXFP8: the drafter norms and DFlash merges hand their MXFP8 rows to the routed
        # qkv_proj / gate_up_proj / o_proj (bitwise). DRAFT_NORM_FOLD folds the drafter add + RMSNorm into the GEMMs
        # around it (not bitwise; see its switch). After the projections are routed.
        self._draft_norm_sites = _dnm.install(draft)
        self._draft_merge_sites = _dmm.install(draft)
        self._draft_norm_fold = _dnf.install(draft)
        # DEP_LOW_M: every MXFP8 linear of the target and every routed drafter weight takes a frozen handle to
        # FlashInfer's SM100 low-M runner up to 32 rows (the fork point's engine route). Last: after every install that
        # gives a projection its method or routes a drafter weight.
        self._low_m = _lmp.install(self.model, draft)
        # DEP_DRAFT_FA4: the drafter's windowed block attention as one FlashAttention-4 launch through the runtime's
        # block-attention hook.
        self._draft_fa4 = _dfa4.install(draft) if draft is not None else False
        # LOGITS_BF16: BF16 verify logits to SOFTMAX_MC (bitwise the FP32 widening) through the logits keep predicate.
        self._logits_bf16 = _lbf.install(self)
        # DEP_VOCAB_PARALLEL_HEAD: a collective of every rank, after LOGITS_BF16 gave the drafter its own processor and
        # before the KV pool is sized (the symmetric buffers); then DEP_VP_FC, the drafter context fc column-parallel
        # over the node group (also a collective).
        vp_head = _vph.install(self)
        if vp_head:
            self._install_head_override(draft, _vph.lm_head_override)
        _vph.install_fc(draft)
        # NATIVE_ADD_RMSNORM: the target model's remaining FlashInfer fused add + RMSNorm calls (the norms no
        # hand-off install took; tail.py's own check, so DEP_TAIL's form (b) still finds FlashInfer's kernel form).
        self._plain_norms = _native_norm.install_plain(
            self.model.modules(), _tail.flashinfer_norm_decline_reason
        )
        # DEP_DSPARK_GLUE: the TP targets' DSpark drafter-glue set on the in-tree DSpark worker
        # (ops/dspark/dspark_glue_install; CUDA C++ ops, bitwise, the stock lines for any layout an op does not
        # take). The lean drafter glue is on at every draft length here: DEP has no drafter all-reduce (what keeps the
        # TP targets' lean glue to short drafts), and in bound mode with shift_label and block_size == K its sites are
        # bitwise (dflash.py keeps the stock lines for any other layout).
        # TRTLLM_M31_DISABLE_DRAFTER_LEAN_GLUE=1 turns the lean glue off; TRTLLM_M31_DISABLE_DEP_DSPARK_GLUE=1 installs
        # nothing.
        worker = getattr(self, "spec_worker", None)
        self._dspark_glue = (
            {}
            if m31_disabled("DEP_DSPARK_GLUE")
            else _dsg.install_dspark_glue(
                worker,
                draft,
                draft_len=int(
                    getattr(getattr(worker, "spec_config", None), "max_draft_len", 0) or 0
                ),
                device=torch.device("cuda", torch.cuda.current_device())
                if torch.cuda.is_available()
                else None,
                s10_any_draft_len=True,
                disabled=m31_disabled,
            )
        )
        # DEP_DRAFT_BOOKKEEP: the worker's drafter-start integer bookkeeping as the family one-launch ops (bitwise),
        # after the glue install.
        self._draft_bookkeep = _dbk.install(
            worker,
            self._rank,
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else None,
            draft_model=draft,
        )
        # DEP_DRAFT_CTX_EARLY: the drafter's context projection forks onto a side stream at the target's verify head
        # (bitwise), the head override running the vocabulary-parallel head after the fork.
        early = _dce.install(worker, draft, self._rank)
        self._dce = getattr(worker, "_dep_draft_ctx_early", None) if worker is not None else None
        if self._dce is not None:
            self._install_head_override(
                draft,
                self._dce.head_override(
                    self.logits_processor, _vph.lm_head_override if vp_head else None
                ),
            )
        logger.info(
            f"[M3.1 DEP] rank {self._rank}: DEP_DRAFT_CTX_EARLY context projection beside sampling {early}"
        )
        armed = armed_hooks(self.runtime_hooks)
        hooks = f"{len(armed)} armed"
        handoff = f"on {self._merge_layers} layers" if self._merge_layers else "not taken"
        lc2 = (
            f"on {self._lc2_layers} layers (OWN-T {_lc2.own_t_status()} from {_lc2.OWNT_MIN_REQUESTS} requests, "
            f"FlashInfer-derived MSA {_lc2.msa_fi_status()}; "
            f"{_lc2.split_status()}, PDL on; "
            f"MXFP8 o_proj hand-off {handoff})"
            if self._lc2_layers
            else "not taken"
        )
        tail = (
            f"form (b) reduce + shared add + add-RMSNorm on {tail_b} layers, "
            f"form (a) reduce + shared add on {tail_a} layers"
            if tail_a or tail_b
            else "not installed"
        ) + f"; shared-expert placement by the MegaMoE backend on {self._shared_plan_layers} layers"
        norm_handoff = (
            f"on {self._norm_sites} layer boundaries" if self._norm_sites else "not installed"
        )
        router_operand = (
            f"on {self._router_sites} MoE layers" if self._router_sites else "not installed"
        )
        shared = (
            f"gate_up_proj on {self._shared_gate_up} MoE layers, down_proj on {self._shared_down} MoE layers"
            if self._shared_gate_up or self._shared_down
            else "not installed"
        )
        band = _ss.corun_band() if self._se_side[0] else _cb.DEFAULT_BAND
        corun_band = (
            f"{band[0]}:{band[1]} on {self._corun_band_layers} MoE layers"
            if self._corun_band_layers
            else (
                f"not installed (EP {' / '.join(map(str, _ss.EP_SIZES))} with DEP_SE_SIDE, EP "
                f"{' / '.join(map(str, _cb.EP_SIZES))} without; an explicit or disabled band stays as set)"
            )
        )
        proj_pin = f"on {self._proj_pins} projections" if self._proj_pins else "not installed"
        logger.info(
            f"[M3.1 DEP] rank {self._rank}: hooks {hooks}; DEP_LC2 decode {lc2}; DEP_TAIL {tail}; "
            f"DEP_NORM_MXFP8 qkv_proj hand-off {norm_handoff}; "
            f"DEP_ROUTER_OPERAND gate operand from the post-attention norm {router_operand}; "
            f"DEP_SHARED_MXFP8 shared expert MXFP8 hand-offs {shared}; "
            f"DEP_CORUN_BAND shared-expert co-run band {corun_band}; "
            f"DEP_PROJ_PIN qkv_proj / o_proj pinned CuTe DSL tactics {proj_pin}; "
            f"DEP_IDXK_PRODUCER_NVFP4 horizontal producer NVFP4 index-K pages "
            f"{_ik.status(self._idxk_producer_nvfp4)}; "
            f"DEP_IDX_PDL producer early trigger + reader pre-wait prefetch {_ipdl.status(self._idx_pdl)}; "
            f"DEP_IDXQ_FOLD index-q fold into the decode reader {_iqf.status(self._idxq_fold)}; "
            f"DEP_OWNT_UJOIN producer join inside the decode call {_lc2.ujoin_status()}; "
            f"DEP_IDXK_NVFP4 {_ikn.status(self._idxk_nvfp4_layers, self.model_config.sparse_attention_config)}; "
            "REJ_MC not installed; shared sm_107 opt-ins not armed"
        )
        logger.info(f"[M3.1 DEP] rank {self._rank}: armed hooks {' '.join(armed) or 'none'}")
        logger.info(
            f"[M3.1 DEP] rank {self._rank}: DEP_SE_SIDE shared expert on a green side stream "
            f"{_ss.engagement(*self._se_side, self._se_side_fenceless)}"
        )
        logger.info(f"[M3.1 DEP] rank {self._rank}: DEP_GEMM_PROVIDER {_gp.engagement()}")
        logger.info(
            f"[M3.1 DEP] rank {self._rank}: DEP_DENSE_PIN {_dp.engagement(self._dense_pins)}"
        )
        logger.info(
            f"[M3.1 DEP] rank {self._rank}: DEP_DENSE_MXFP8 {_dm.engagement(self._dense_mxfp8)}"
        )
        logger.info(
            f"[M3.1 DEP] rank {self._rank}: DEP_ROUTER_FOLD {_rf.engagement(self._router_folds)}; "
            f"{_rf.order_engagement(self._router_folds)}"
        )
        logger.info(f"[M3.1 DEP] rank {self._rank}: DEP_OSKN {_oskn.engagement()}")
        logger.info(f"[M3.1 DEP] rank {self._rank}: DEP_ROUTER_SPLITK_REDUCE {self._splitk_reduce}")
        logger.info(
            f"[M3.1 DEP] rank {self._rank}: NATIVE_SWIGLU dense + drafter MLPs "
            f"{_swiglu.engagement(self._native_swiglu)}"
        )
        glue = (
            "off (TRTLLM_M31_DISABLE_DEP_DSPARK_GLUE=1)"
            if m31_disabled("DEP_DSPARK_GLUE")
            else _dsg.engagement(self._dspark_glue)
        )
        logger.info(f"[M3.1 DEP] rank {self._rank}: DEP_DSPARK_GLUE drafter glue {glue}")
        logger.info(
            f"[M3.1 DEP] rank {self._rank}: NATIVE_DFLASH_MERGE drafter non-causal block merge "
            f"{'on' if self._dflash_merge else 'not installed'}"
        )
        logger.info(
            f"[M3.1 DEP] rank {self._rank}: DEP_DRAFTER_MXFP8 drafter projections {_mxd.engagement(self._mxdraft)}"
        )
        for item, state in (
            ("DRAFT_NORM_MXFP8", _dnm.engagement(self._draft_norm_sites)),
            ("DRAFT_MERGE_MXFP8", _dmm.engagement(self._draft_merge_sites)),
            ("DRAFT_NORM_FOLD", _dnf.engagement(self._draft_norm_fold)),
            ("DEP_DRAFT_FA4", _dfa4.engagement(self._draft_fa4)),
            ("DEP_DRAFT_BOOKKEEP", _dbk.engagement(self._draft_bookkeep)),
            ("DEP_EMBED_MASK", f"{_em.engagement(self._embed_mask)}; PRE_GLUE1 {self._pre_glue}"),
            ("LOGITS_BF16", _lbf.engagement() if self._logits_bf16 else "not installed"),
            ("DEP_LOGITS_BF16_DRAFT", _dlogits.engagement()),
            ("DEP_VOCAB_PARALLEL_HEAD", _vph.engagement()),
        ):
            logger.info(f"[M3.1 DEP] rank {self._rank}: {item} {state}")
        plain = (
            f"CUDA plain add + RMSNorm on {self._plain_norms} norms"
            if self._plain_norms
            else (
                "off (TRTLLM_M31_DISABLE_NATIVE_ADD_RMSNORM=1) or the op is not built"
                if _native_norm.add_rmsnorm_op() is None
                else "no FlashInfer norm left"
            )
        )
        logger.info(
            f"[M3.1 DEP] rank {self._rank}: NATIVE_ADD_RMSNORM plain boundary / layer norms {plain}"
        )
        self._pad_layers, left_out = _pad.install(self.model.layers, self._pad_mask)
        # The fold norm routes with the pad mask the hooked MoE launches take.
        self._boundary_pad_sites = _rf.set_pad_source(self.model.layers, self._pad_mask)
        logger.info(
            f"[M3.1 DEP] rank {self._rank}: DEP_ROUTER_FOLD boundary "
            f"{_rf.boundary_engagement(self._router_folds, self._boundary_pad_sites)}"
        )
        logger.info(
            f"[M3.1 DEP] rank {self._rank}: DEP_ROUTER_EMIT "
            f"{_rf.emit_engagement(self._router_folds, _rf.emit_ep_size(self.model.layers))}"
        )
        skip = _pad.arm_lc2(self._pad_mask, self._pad_layers, self._lc2_layers)
        if not _pad.PAD_MASK:
            pad = "off (TRTLLM_M31_DISABLE_MEGAMOE_PAD_MASK=1)"
        else:
            pad = f"on {self._pad_layers} MoE layers" if self._pad_layers else "not taken"
            pad += f" ({left_out})" if left_out else ""
            if self._pad_layers:
                pad += (
                    f", LC2 skip on {skip} layers"
                    if skip
                    else (
                        ", LC2 skip off (TRTLLM_M31_DISABLE_DEP_LC2_PAD_SKIP=1)"
                        if not _pad.LC2_PAD_SKIP
                        else ", LC2 skip off (no LC2 layer)"
                    )
                )
        logger.info(f"[M3.1 DEP] rank {self._rank}: PAD_MASK {pad}")
        # The load-time features of dep_runtime_hooks' groups, under the same switches.
        if not m31_disabled("DEP_HOOKS"):
            bundle = not m31_disabled("DEP_TACTIC_BUNDLE")
            arm_at_load(self, f"dep{mpi_world_size()}" if bundle else None)
        device = next(self.parameters()).device
        if device.type != "cuda":
            return
        with torch.cuda.device(device):
            # DEP_MSA_WS_EARLY: its side stream, outside any capture.
            self._msa_ws_early_on = self._msa_ws_early.install(device)
            logger.info(
                f"[M3.1 DEP] rank {self._rank}: DEP_MSA_WS_EARLY "
                f"{_mwe.engagement(self._msa_ws_early_on)}; DEP_MAINST {_ms.engagement()}"
            )
            if self._lc2_layers:
                _lc2.reserve_workspace(device)
                _lc2.reserve_own_t_workspace(device)
            if self._merge_layers:
                _mx.reserve(device)
            if self._norm_sites:
                _nm.reserve(device, self._hidden_size)
            if self._router_sites:
                _ro.reserve(device, self._hidden_size)
            if self._router_folds:
                _rf.reserve(device, _rf.sites(self.model.layers))
            if self._oskn_sites:
                _oskn.reserve(device)
            if self._shared_gate_up or self._shared_down:
                _sm.reserve(device)
            if self._dense_mxfp8:
                _dm.reserve(device)
            _softmax.prebuild(device)
            _topp.prebuild(device)
            _rej.prebuild(device)
            _sfp.prebuild(device)
            _fv.prebuild(device)

    def _install_head_override(self, draft, fn) -> None:
        """Install ``fn`` as the head override of this model's logits processor and of the drafter's own processor,
        so the override lives and dies with this model."""
        _logits_processor.install_lm_head_override(self.logits_processor, fn)
        own = draft.logits_processor if draft is not None else None
        if own is not None and own is not self.logits_processor:
            _logits_processor.install_lm_head_override(own, fn)

    def _verify_hidden_states(self, hidden_states, attn_metadata, spec_metadata):
        """The verify rows for the logits processor, without the identity gather copy where it is the identity
        (DEP_VERIFY_NOGATHER, ``verify_rows``)."""
        return _vrows.verify_rows(hidden_states, attn_metadata, spec_metadata)

    def forward(
        self,
        attn_metadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        return_context_logits: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        """The built-in forward, with the step's pad-row masks built first when a MoE layer takes them (``pad_mask``):
        the MoE row mask and, when armed, the LC2 decode's KV lengths with the padding requests' set to 0; the decode
        reader's scheduler (and, where the first decode call takes PDL, the pad masks) forked onto a side stream
        (``msa_ws_early``); the o_proj split-K slots zeroed (``oskn``); and the drafter's context projection armed for
        the
        target head (DEP_DRAFT_CTX_EARLY, ``draft_ctx_early``)."""
        tokens = input_ids if input_ids is not None else inputs_embeds
        rows = None if tokens is None else int(tokens.shape[0])
        spec_metadata = kwargs.get("spec_metadata")
        pad_early = None
        if (
            self._pad_layers
            and self._msa_ws_early_on
            and rows is not None
            and _pad.early_pays(int(getattr(attn_metadata, "num_seqs", 0) or 0), rows)
        ):

            def pad_early(main):
                self._pad_mask.begin_early(
                    attn_metadata, spec_metadata, rows, self._msa_ws_early, main
                )

        forked = (
            self._msa_ws_early.begin(attn_metadata, pad_early, rows)
            if self._msa_ws_early_on
            else False
        )
        if self._pad_layers and not (forked and pad_early is not None):
            self._pad_mask.begin(attn_metadata, spec_metadata, rows)
        if self._oskn_sites and rows is not None:
            _oskn.begin(rows, tokens.device)
        dce = self._dce
        if dce is not None:
            dce.arm(spec_metadata)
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
            self._pad_mask.end()
            _oskn.end()
            self._msa_ws_early.end()
            if dce is not None:
                dce.disarm()

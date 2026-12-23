# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: muse-spark-open-816b-a42b-nvfp4 / sm_107 / dep, a generation server with attention DP.

Muse Spark Open, NVFP4 export: 62 decoder layers, hidden 8192, 128 query and 16 key-value
heads of width 64; every fourth layer counted from the last is a full-attention NoPE layer
and every other layer a 2048-token sliding-window RoPE layer; the MoE routes each token to 8
of 256 experts at half the residual width. ``dep`` is attention data-parallel over 4, 8 or
16 GPUs (every rank runs all heads on its own requests) with the experts expert-parallel over
the same ranks: each rank holds one window of expert slots per MoE layer, cut from the
static expert placement (``placement.py``), and a decode MoE call sends each row to the rank
holding its slot and takes the finalized partial sums back.

Routed here only when ``MUSESPARK_OPEN_DEP_TARGET=1`` (``routing.py``). What it serves: the
decode steps of a decoding server (``MUSESPARK_OPEN_LEVER__ROLE=gen`` or ``agg``); the
composition (``TARGET_PATHS``) is the decode MoE sequence and its refinements (among them
the CuTe DSL decode expert op, ``cute_experts.py``, installed after the weights load), and the
full-attention decode FMHA levers (``attention.py``), each on only by its knob
(``dispatch.KNOB_ONLY``). A context server routed here has no composition: it runs
the built-in forward under ``auto`` and raises under ``require``.

The shell is the built-in ``MuseSparkOpenOmniForConditionalGeneration`` built under attention
DP (whole attention, embedding, LM head, drafter and sampler per rank as built; the experts'
slot window; the one-sided all-to-all as every MoE layer's communication strategy).
Construction checks the expert placement (``weights.check_placement``, agreed over the
ranks), decides the plan (``dispatch.compose``) and adopts the text model as
``MuseSparkOpenDepModelingV2``, whose forward hands a step with context rows to
``PrefillTarget`` and any other step to ``DecodeTarget``. Both run the built-in text-model
forward; with ``dep_decode_moe`` every layer's MoE runs the target sequence on the calls it
takes (``moe.DepMoeCall.takes``, on facts every rank of the call shares), whichever target
runs the step.

The weights are the built-in loader's (``weights.py``): the rank's slot window of every MoE
layer, read by expert id under a load balancer.

Once the drafter has loaded (``load_draft_weights``), and again from the post-load hook for
the load paths that never load the drafter, the shell installs the world-1 T path parts its
knob selects (``t_path.install``: the drafter's head and sampled walk, the target's split
sampler). With ``MUSESPARK_OPEN_DEP_T_PATH`` unset that call returns at once and touches
nothing; it is independent of the lever plan.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import torch

from tensorrt_llm._torch._experimental.modeling_v2._router_index import (
    resolved_facts,
    resolved_mode,
)
from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenModel
from tensorrt_llm._torch.models.modeling_musespark_open_omni import (
    MuseSparkOpenOmniForConditionalGeneration,
)
from tensorrt_llm.logger import logger

from . import dense_pin as _dense_pin
from . import dispatch as _dispatch
from . import logits as _logits
from . import moe as _moe
from . import placement as _placement
from . import t_path as _t_path
from . import weights as _weights

#: The fast paths a rank installs when the shell is constructed.
CONSTRUCT_PATHS = frozenset(
    {
        "dep_decode_moe",
        "dep_expert_quant",
        "dep_finalize_into_combine",
        "dep_router_overlap",
        "dep_decode_fmha",
        "dep_full_attention_mr",
        "dep_preattn_prep",
        "dep_logits_bf16",
        "dep_dense_gemm_pin",
        "dep_finalize_skip_pad",
        "dep_router_feed",
        "dep_prep_append",
        "dep_prep_append_swa",
    }
    | _dispatch.MK_PATHS
)

#: The fast paths a rank installs after the weights load (``post_load_weights``).
LOAD_PATHS = frozenset({"dep_cute_experts", "dep_cute_pdl", "dep_cute_handoff"})
#: Every fast path a rank installs: at construction (``CONSTRUCT_PATHS``) or after the weights
#: load (``LOAD_PATHS``). ``adopt`` refuses a planned path outside this set.
INSTALLED_PATHS = CONSTRUCT_PATHS | LOAD_PATHS


class MuseSparkOpenDepModelingV2(MuseSparkOpenModel):
    """The text model: the built-in ``MuseSparkOpenModel`` under attention DP, whose forward
    picks a target per step.

    Never constructed directly: ``adopt`` re-classes the built-in text model the shell has
    already built, so the module tree, the parameters and their names stay the built-in
    model's. The class adds methods and plain attributes only.
    """

    _prefill: "PrefillTarget"
    _decode: "DecodeTarget"
    _plan: "_dispatch.Plan"
    _moe_config: Optional["_moe.DepMoeConfig"]
    _placement: Optional["_placement.ExpertPlacement"]
    #: The prep the decode steps hand every layer call (``dep_preattn_prep``).
    _preattn_prep: Any = None

    @classmethod
    def adopt(
        cls,
        model: MuseSparkOpenModel,
        plan: "_dispatch.Plan" = _dispatch.NO_PATHS,
        placement: Optional["_placement.ExpertPlacement"] = None,
        compute_capability: Optional[Tuple[int, int]] = None,
    ) -> "MuseSparkOpenDepModelingV2":
        """Re-class the built-in text model as this core and build its two targets.

        ``compute_capability`` is the architecture the plan was composed for; the attention
        levers (``attention.py``) read it.

        Raises:
            TypeError: if ``model`` is not exactly the built-in ``MuseSparkOpenModel``.
            ValueError: if a fast path of the plan cannot run on it.
        """
        if type(model) is not MuseSparkOpenModel:
            raise TypeError(
                f"{cls.__name__} adopts the built-in MuseSparkOpenModel, got {type(model).__name__}"
            )
        unknown = sorted(plan.paths - INSTALLED_PATHS)
        if unknown:
            raise ValueError(f"{_dispatch.TAG} no installer for the planned fast paths {unknown}")
        mapping = model.model_config.mapping
        check_own_graph(model)
        moe_config = None
        if plan.enabled("dep_decode_moe"):
            from .kernels import decode_moe as _decode_moe

            moe_config = _decode_moe.install(model, mapping, plan)
        preattn_prep = None
        if plan.enabled("dep_preattn_prep"):
            preattn_prep = _install_preattn_prep(model, mapping, plan)
        if plan.enabled("dep_decode_fmha"):
            _install_attention(model, mapping, plan, compute_capability)
        if plan.enabled("dep_prep_append"):
            _install_prep_append(model, mapping, plan, compute_capability)
        if plan.enabled("dep_dense_gemm_pin"):
            _install_dense_pin(model, mapping, plan)
        if plan.paths & _dispatch.MK_PATHS:
            _install_mk(model, mapping, plan, compute_capability, moe_config)
        model.__class__ = cls
        model._plan = plan
        model._moe_config = moe_config
        model._placement = placement
        model._preattn_prep = preattn_prep
        model._prefill = PrefillTarget(model)
        model._decode = DecodeTarget(model)
        return model

    def _select_target(self, attn_metadata) -> "PrefillTarget | DecodeTarget":
        """Which target runs this step: one host-side integer read and nothing else."""
        return self._decode if attn_metadata.num_contexts == 0 else self._prefill

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        return self._select_target(attn_metadata).forward(
            attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )


def check_own_graph(model) -> None:
    """Refuse ``TLLM_ADP_OWN_GRAPH`` (``pyexecutor/adp_own_graph.py``) on a model that has a
    MoE layer whose transport is not the one-sided all-to-all.

    Own-size decode graphs run every step on an all-to-all layout: the other ranks' entries
    of ``all_rank_num_tokens`` hold the layout's count, not their real counts. The one-sided
    all-to-all reads only their maximum (its receive layout) and carries the real per-sender
    counts on the device; a transport that sizes a gather from the entries would read rows
    that were never sent. Every rank holds the same layers, so every rank raises alike.

    Raises:
        ValueError: naming the layers whose MoE transport is another one.
    """
    from tensorrt_llm._torch.pyexecutor import adp_own_graph as _adp_own_graph

    if not _adp_own_graph.enabled():
        return
    wrong = []
    for layer in model.layers:
        experts = getattr(getattr(layer, "feed_forward", None), "experts", None)
        if experts is not None and not _moe.is_one_sided(getattr(experts, "comm", None)):
            wrong.append(layer.layer_idx)
    if wrong:
        raise ValueError(
            f"{_dispatch.TAG} {_adp_own_graph.KNOB} needs the one-sided all-to-all on every MoE "
            f"layer; layers {wrong} carry another transport"
        )


#: What ``dep_full_attention_mr``'s installer may raise on one rank only, agreed over the
#: attention-DP ranks: its checks (``ValueError``) and its kernel builds (a compile or device
#: error, ``RuntimeError``), which run before any layer changes.
_MR_INSTALL_REFUSALS = (ValueError, RuntimeError)


def _install_preattn_prep(model, mapping, plan: "_dispatch.Plan"):
    """``dep_preattn_prep``, agreed over the attention-DP ranks; returns the op."""
    from . import attention as _attention

    op = _dispatch.agreed_install(mapping, lambda: _attention.install_preattn_prep(model))
    plan.installed("dep_preattn_prep", True)
    if plan.rank0:
        logger.info(
            f"{_dispatch.TAG} dep_preattn_prep: the decode steps' pre-attention prep of "
            f"{len(model.layers)} layers runs as preattn_prep's vectorized rows kernel, one launch "
            "per layer (bitwise the built-in prep); steps with context rows keep the built-in prep"
        )
    return op


def _install_logits_bf16(llm, mapping, plan: "_dispatch.Plan") -> None:
    """``dep_logits_bf16``, agreed over the attention-DP ranks."""
    from tensorrt_llm._torch.modules.logit_soft_cap import soft_capped_logits

    split = "split_sampler" in _t_path.selected_parts()
    _dispatch.agreed_install(mapping, lambda: _logits.install(llm, split, soft_capped_logits))
    plan.installed("dep_logits_bf16", True)
    if plan.rank0:
        logger.info(
            f"{_dispatch.TAG} dep_logits_bf16: the target LM head's BF16 logits go straight into "
            "the soft-cap kernel (no separate FP32 copy; the same FP32 values)"
        )


def _install_attention(model, mapping, plan: "_dispatch.Plan", compute_capability) -> None:
    """The attention levers of the plan, in install order (``attention.py``), each agreed over
    the attention-DP ranks; a refusal raises on every rank alike."""
    from . import attention as _attention

    selected = _dispatch.agreed_install(
        mapping, lambda: _attention.install_decode_fmha(model, compute_capability)
    )
    plan.installed("dep_decode_fmha", True)
    if plan.rank0:
        logger.info(
            f"{_dispatch.TAG} dep_decode_fmha: flashinfer trtllm-gen FMHA selected for the decode "
            f"steps of {selected} full-attention layers (of {len(model.layers)}); the "
            "sliding-window layers, prefill and mixed steps keep the built-in selection"
        )
    if not plan.enabled("dep_full_attention_mr"):
        return
    grouped = _dispatch.agreed_install(
        mapping, lambda: _attention.install_full_attention_mr(model), _MR_INSTALL_REFUSALS
    )
    plan.installed("dep_full_attention_mr", True)
    if plan.rank0:
        logger.info(
            f"{_dispatch.TAG} dep_full_attention_mr: on decode steps of 2 to "
            f"{_attention.MAX_GROUPED_REQUESTS} sequences the decode FMHA of {grouped} "
            f"full-attention layers runs multi_request_split_kv over {_attention.GROUPS} head "
            f"groups of {_attention.GROUP_KV_HEADS} KV heads (builds "
            f"{_attention.KERNEL_REQUEST_BUILDS} pseudo-requests, E4M3 Q + device scales)"
        )


def _install_prep_append(model, mapping, plan: "_dispatch.Plan", compute_capability=None) -> None:
    """``dep_prep_append`` (``prep_fold.py``), and ``dep_prep_append_swa``'s library step before
    it, each agreed over the attention-DP ranks; run after the attention levers, so the fold's
    mixin goes in front of their classes."""
    from . import prep_fold as _prep_fold

    sliding = plan.enabled("dep_prep_append_swa")
    if sliding:
        selected = _dispatch.agreed_install(
            mapping, lambda: _prep_fold.select_sliding_fmha(model, compute_capability)
        )
        if plan.rank0:
            logger.info(
                f"{_dispatch.TAG} dep_prep_append_swa: flashinfer trtllm-gen FMHA selected for the "
                f"decode steps of {selected} sliding-window layers (trtllm-gen sliding-window "
                "kernels as on the built-in selection, the same output bits)"
            )
    folded = _dispatch.agreed_install(mapping, lambda: _prep_fold.install(model, sliding=sliding))
    plan.installed("dep_prep_append", True)
    if sliding:
        plan.installed("dep_prep_append_swa", True)
    if plan.rank0:
        kind = "" if sliding else "full-attention "
        logger.info(
            f"{_dispatch.TAG} dep_prep_append: on decode steps of {_prep_fold.MIN_SEQS} or more "
            f"sequences the decode prep of {folded} {kind}layers also writes the FP8 K/V "
            "append, the E4M3 query and the FMHA scales (multi_request_prep_append, packed kernel "
            f"from {_prep_fold.PACKED_MIN_ROWS} rows); their generation preprocess launches are "
            "skipped (bitwise the built-in preprocess)"
        )


#: What a megakernel region's installer may raise on one rank only, agreed over the
#: attention-DP ranks: its checks (``ValueError``) and its kernel builds (``RuntimeError``).
_MK_INSTALL_REFUSALS = (ValueError, RuntimeError)


def _install_mk(model, mapping, plan: "_dispatch.Plan", compute_capability, moe_config) -> None:
    """The megakernel region levers of the plan at construction (``mk/registry.py``), each
    agreed over the attention-DP ranks; a region not built in this tree refuses on every rank."""
    from .mk import registry as _mk_registry

    for name in _mk_registry.install_order(plan.paths):
        _dispatch.agreed_install(
            mapping,
            lambda name=name: _mk_registry.install(
                name, model, plan, compute_capability, moe_config
            ),
            _MK_INSTALL_REFUSALS,
        )
        plan.installed(name, True)


def _install_mk_post_load(shell, plan: "_dispatch.Plan") -> None:
    """The megakernel region levers' post-load parts (the drafter, the heads), once."""
    if not plan.paths & _dispatch.MK_PATHS:
        return
    from .mk import registry as _mk_registry

    mapping = shell.llm.model.model_config.mapping
    for name in _mk_registry.install_order(plan.paths):
        _dispatch.agreed_install(
            mapping,
            lambda name=name: _mk_registry.post_load(name, shell, plan),
            _MK_INSTALL_REFUSALS,
        )


#: What ``dep_dense_gemm_pin``'s check may raise on one rank only, agreed over the attention-DP
#: ranks: its refusals (``ValueError``) and a device or library error of its bitwise proof
#: (``RuntimeError``), both before any module is armed.
_PIN_INSTALL_REFUSALS = (ValueError, RuntimeError)


def _install_dense_pin(model, mapping, plan: "_dispatch.Plan") -> None:
    """``dep_dense_gemm_pin`` at construction: re-class the dense projections, unarmed (no device
    work: the construction may run under the loader's meta initialization). The shell's
    ``post_load_weights`` arms them once the weights have loaded (``_arm_dense_pin``).
    A layer without a pinnable projection raises on every rank alike."""
    _dispatch.agreed_install(mapping, lambda: _dense_pin.site_modules(model), (ValueError,))
    counts = _dense_pin.install(model)
    if plan.rank0:
        logger.info(
            f"{_dispatch.TAG} dep_dense_gemm_pin: re-classed {sum(counts.values())} projections "
            f"over {len(model.layers)} layers, armed after the weights load"
        )


def _arm_dense_pin(model, plan: "_dispatch.Plan") -> None:
    """``dep_dense_gemm_pin`` after the weights load: build the pins and prove them bitwise on
    every rank, agreed over the attention-DP ranks, then arm the installed projections; a
    refusal raises on every rank alike (the knob set the lever on)."""
    mapping = model.model_config.mapping
    pins = _dispatch.agreed_install(mapping, lambda: _dense_pin.check(model), _PIN_INSTALL_REFUSALS)
    counts = _dense_pin.arm(model, pins)
    plan.installed("dep_dense_gemm_pin", True)
    if plan.rank0:
        logger.info(
            f"{_dispatch.TAG} dep_dense_gemm_pin: {_dense_pin.describe()} on pinned cuBLASLt "
            f"{pins.version} algorithms (bitwise F.linear, proven on the device); armed "
            f"{sum(counts.values())} projections; other calls keep F.linear"
        )


def _install_cute_experts(model, plan: "_dispatch.Plan", compute_capability) -> None:
    """``dep_cute_experts`` after the weights load and before any graph capture: an op per
    NVFP4 layer (``cute_experts.py``), compiled and agreed over the attention-DP ranks; a
    refusal raises on every rank alike (the knob set the lever on)."""
    from .kernels import decode_moe as _decode_moe

    config = model._moe_config
    if config is None:
        raise ValueError(
            f"{_dispatch.TAG} dep_cute_experts builds on dep_decode_moe, not installed"
        )
    _decode_moe.install_cute_experts(
        model, model.model_config.mapping, plan, config, compute_capability
    )


class PrefillTarget:
    """A step with context rows: the built-in forward, with no context path.

    A generation server's steps with context rows are the engine's own (warm-up, a mixed
    step of an aggregated server). Its MoE calls still take the target sequence whenever the
    gathered counts select it, as its peers' ``DecodeTarget`` calls do (the ranks of one MoE
    call share its all-to-all).
    """

    def __init__(self, core: MuseSparkOpenDepModelingV2) -> None:
        self.core = core

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        return MuseSparkOpenModel.forward(
            self.core,
            attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )


class DecodeTarget:
    """A step without context rows: the built-in forward, whose MoE calls run the target
    sequence under ``dep_decode_moe`` (``moe.DepDecodeMoE``), and whose layer calls carry the
    ``attention.DecodePrep`` under ``dep_preattn_prep`` (the adopted attention runs its prep as
    that one launch)."""

    def __init__(self, core: MuseSparkOpenDepModelingV2) -> None:
        self.core = core
        self.preattn_prep = core._preattn_prep

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if self.preattn_prep is not None:
            kwargs = dict(kwargs, preattn_prep=self.preattn_prep)
        return MuseSparkOpenModel.forward(
            self.core,
            attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )


#: The decode paths a DEP rank serves at sm107, each on only by its knob.
_SM107_DEP_PATHS = frozenset(
    {
        "dep_decode_moe",
        "dep_expert_quant",
        "dep_finalize_into_combine",
        "dep_router_overlap",
        "dep_decode_fmha",
        "dep_full_attention_mr",
        "dep_preattn_prep",
        "dep_logits_bf16",
        "dep_dense_gemm_pin",
        "dep_finalize_skip_pad",
        "dep_router_feed",
        "dep_prep_append",
        "dep_prep_append_swa",
        "dep_cute_experts",
        "dep_cute_pdl",
        "dep_cute_handoff",
    }
    | _dispatch.MK_PATHS
)

#: The compositions, per (SM, tensor-parallel size) (``dispatch.CompositionKey``), each with
#: the topology it is written for, on a decoding server (``dispatch.composition``); every
#: other deployment runs the built-in forward only.
TARGET_PATHS = {
    (107, 4): _dispatch.TargetPaths(served=_SM107_DEP_PATHS, topology=_dispatch.ONE_NODE_DEP4),
    (107, 8): _dispatch.TargetPaths(served=_SM107_DEP_PATHS, topology=_dispatch.TWO_NODE_DEP8),
    (107, 16): _dispatch.TargetPaths(served=_SM107_DEP_PATHS, topology=_dispatch.FOUR_NODE_DEP16),
}


def device_compute_capability() -> Optional[Tuple[int, int]]:
    """This rank's compute capability, the fact ``route`` routes on; None without a CUDA device."""
    if not torch.cuda.is_available():
        return None
    return tuple(torch.cuda.get_device_capability())


class ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep(MuseSparkOpenOmniForConditionalGeneration):
    """Muse-Spark-Open-816B-A42B-NVFP4 on sm_107 at dep: one rank of a generation server."""

    #: The fast paths this rank is built with (``dispatch.compose``).
    _plan: "_dispatch.Plan" = _dispatch.NO_PATHS
    #: The architecture the plan was composed for.
    _capability: Optional[Tuple[int, int]] = None

    def __init__(self, model_config: ModelConfig, *args, **kwargs):
        """Build the built-in model, check the expert placement, decide the plan, and adopt
        the text model.

        The composition decision is agreed over the TP group first (one collective every rank
        enters), so a rank whose environment or device differs cannot leave the others
        waiting in a later collective.

        Raises:
            ValueError: under ``require`` without a composition; under any mode with a lever
                error or an expert placement the ranks do not hold alike
                (``weights.check_placement``).
        """
        mode = resolved_mode(type(self))
        capability = device_compute_capability()
        snapshot = _dispatch.lever_environment()
        decision = _dispatch.agreed_composition(model_config, TARGET_PATHS, capability, snapshot)
        _dispatch.require_served(
            model_config, mode, TARGET_PATHS, capability, snapshot, decision=decision
        )
        super().__init__(model_config, *args, **kwargs)
        # The built-in constructor returns early when it is re-entered; adopt once.
        if isinstance(self.llm.model, MuseSparkOpenDepModelingV2):
            return
        mapping = self.llm.model.model_config.mapping
        placement, balanced = _weights.check_placement(self.llm.model, mapping)
        plan = _dispatch.compose(
            self.llm.model,
            model_config,
            mode,
            TARGET_PATHS,
            capability,
            facts=resolved_facts(type(self)),
            snapshot=snapshot,
            decision=decision,
        )
        self._plan = plan
        self._capability = capability
        if int(getattr(mapping, "tp_rank", 0) or 0) == 0:
            source = "a static load balancer" if balanced else "the contiguous blocks"
            logger.info(
                f"{_dispatch.TAG} expert placement from {source}: {placement.num_slots} slots "
                f"over {placement.ep_size} ranks ({placement.slots_per_rank} per rank, "
                f"{placement.copies} copies per layer), {len(placement.layers)} layers, sha256 "
                f"{placement.digest()}"
            )
        MuseSparkOpenDepModelingV2.adopt(self.llm.model, plan, placement, capability)
        if plan.enabled("dep_logits_bf16"):
            _install_logits_bf16(self.llm, mapping, plan)

    def load_weights(self, weights, weight_mapper=None):
        """The FlashInfer artifact prewarm (``cubin_prewarm.prewarm``, collective over the
        attention-DP ranks; with the trtllm-gen FMHA package, which the decode FMHA paths
        load), then the built-in load (the rank's slot window of every MoE layer)."""
        from .. import cubin_prewarm as _cubin_prewarm

        _cubin_prewarm.prewarm(self.model_config.mapping, attention_fmha=True)
        return _weights.load(self, weights, weight_mapper)

    def load_draft_weights(self, *args, **kwargs):
        """The built-in drafter load, then the T path parts its knob selects.

        The drafter's DFlash 2 modules and selector, and the target LM head it borrows, are
        in place only once its checkpoint is loaded, so this is the first point the T path
        can install. Collective over the attention-DP ranks when the knob is set.

        Raises:
            ValueError: as ``t_path.install`` (every rank alike).
        """
        result = super().load_draft_weights(*args, **kwargs)
        _t_path.install(self)
        _install_mk_post_load(self, self._plan)
        return result

    def post_load_weights(self) -> None:
        """Install the selected T path parts if no ``load_draft_weights`` call has, arm the dense
        pins of ``dep_dense_gemm_pin`` once, install ``dep_cute_experts`` once, then report the
        installed lever table once.

        The loader's post-load walk visits this root module on every load path, after the
        drafter is wired, so a selected part is installed here or refused (``ValueError``)
        instead of silently missing; after ``load_draft_weights`` installed it this changes
        nothing (``t_path.install`` is idempotent).
        """
        _t_path.install(self)
        plan = self._plan
        _install_mk_post_load(self, plan)
        if plan.enabled("dep_dense_gemm_pin") and not self.__dict__.get("_dense_pin_armed"):
            _arm_dense_pin(self.llm.model, plan)
            self._dense_pin_armed = True
        if plan.enabled("dep_cute_experts") and not self.__dict__.get("_cute_experts_installed"):
            _install_cute_experts(self.llm.model, plan, self._capability)
            self._cute_experts_installed = True
        if not plan.composed or self.__dict__.get("_table_logged"):
            return
        self._table_logged = True
        if plan.rank0:
            logger.info(f"{_dispatch.TAG} lever table json (installed): {plan.report()}")

    def cache_derived_state(self) -> None:
        """``post_load_weights`` for the loader paths that call only this hook."""
        self.post_load_weights()

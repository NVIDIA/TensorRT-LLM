# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Contracts for declaring, selecting, and executing MoE implementations."""

import hashlib
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple

import torch

from ..core.cutedsl.routing import MoESortTables

if TYPE_CHECKING:
    from tensorrt_llm._torch.utils import ActivationType
    from tensorrt_llm.models.modeling_utils import QuantAlgo

    from .impl_base import MoEImplBase
    from .moe_load_balancer import SingleLayerMoeLoadBalancer
    from .routing import BaseMoeRoutingMethod, RoutingMethodType

# ---------------------------------------------------------------------------
# Declaration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MoEStaticCapability:
    """Static abilities used during selection. Defaults are conservative."""

    # Legacy gate: ``moe.backend.__class__ == CutlassFusedMoE`` in MoEScheduler.
    supports_moe_lora: bool = False
    supports_graph_padding_trim: bool = False
    # Legacy gate: CuteDslFusedMoE isinstance check in ConfigurableMoE DWDP.
    supports_dwdp: bool = False
    # Legacy gate: ``assert moe_cls in supported_load_balancer_backends`` in
    # ``create_moe_backend``. Not the same question as the instance-level
    # ``_supports_load_balancer()``, which TrtllmGenFusedMoEBase overrides to mean
    # "separated routing is used".
    supports_eplb: bool = False
    # Whether the backend consumes a per-forward helper-slot plan whose live
    # weights may be published concurrently with shared-expert computation.
    supports_per_layer_dynamic_eplb: bool = False
    # Whether the backend provides the methods adaptive EPLB moves and prices
    # its slot weights with (adaptive_eplb.transport.AdaptiveEplbBackend).
    supports_adaptive_eplb: bool = False
    # Legacy gate: the ``assert moe_cls in [...]`` bias allow-list in
    # ``create_moe_backend``. Per-expert FC bias from the checkpoint, added
    # before the activation functor runs -- not an activation constant.
    supports_expert_bias: bool = False
    # Legacy gate: the three ``assert not apply_router_weight_on_input`` checks
    # keyed on ``moe_cls`` in ``create_moe_backend``. The fold itself belongs to
    # MoEScheduler (``x = x * token_final_scales``), so what a backend declares
    # here is whether it handles what the fold leaves behind: ``None`` scales,
    # or all-ones under a DeepEP / NCCL comm strategy. Backends that reject the
    # flag in their own constructor keep doing so; that check guards direct
    # construction, which never reaches the factory.
    supports_apply_router_weight_on_input: bool = False
    # Whether the backend can consume DeepEP's expert-major receive counts
    # directly, without materializing token-major adapter metadata.
    supports_deep_ep_direct_metadata: bool = False


#: ``ModelConfig.extra_attrs`` key of a model's MoEDecodeOptions.
MOE_DECODE_OPTIONS = "moe_decode_options"


@dataclass(frozen=True)
class MoEDecodeOptions:
    """MoE decode kernels a model declares at construction (``extra_attrs[MOE_DECODE_OPTIONS]``); the defaults are the
    stock paths every other model keeps."""

    # trtllm-gen FP4 op: decode-step tuning buckets and decode kernels (trtllm_gen.decode_moe.select).
    tuning: bool = False
    # Rows from which the decode engine releases its dependents right after its own wait (0: never).
    early_release_rows: int = 0
    # CuTe DSL NVFP4 calls of up to this many rows load the FC2 weights evict-first (0: none).
    fc2_weights_evict_first_rows: int = 0
    # TRTLLM-Gen BF16: logits-routed un-finalized SwiGLU runs of up to 32 rows take the BF16 decode MoE engine.
    bf16_decode_engine: bool = False
    # TRTLLM-Gen FP4 ops without ``tuning``: un-finalized attention-TP calls of up to this many rows run FC2 on the
    # CuTe DSL kernel where it reproduces the tactic's cubin (trtllm_gen.decode_moe.cute_fc2_opt_in; 0: none).
    cute_fc2_rows: int = 0
    # TRTLLM-Gen NVFP4 on the DS-V4 route kernel's tables: launches of the shapes dsv4_route_one.applies takes route
    # in one cluster.
    one_cluster_route: bool = False
    # TRTLLM-Gen NVFP4 on SM103: un-finalized attention-TP calls of up to this many rows run native SM103 low-M
    # tcgen05 FC1 and packed-sSFB FC2 kernels where eligible (0: stock CuTe / cubin paths).
    sm103_lowm_moe_rows: int = 0
    # SM103 Split-K route+quant: table-less DS-V4 route+quant calls take the native SM103 kernel.
    sm103_lowm_route_quant: bool = False
    # SM103 swap-AB FP8 shared-expert FC1+SwiGLU for 1..8 rows at hidden size 5120.
    sm103_fast_shared_fc1: bool = False
    # Tune SM103 shared-expert FP8 FC2 grid size and FC1 dependency release for 1..8 rows.
    # Distributed callers must enable RuntimeHooks.merge_tuned_tactics_across_ranks.
    sm103_fast_shared_fc2: bool = False

    @classmethod
    def of(cls, extra_attrs: Dict) -> "MoEDecodeOptions":
        """The options declared in a model config's ``extra_attrs``, else the defaults."""
        return extra_attrs.get(MOE_DECODE_OPTIONS, cls())


@dataclass(frozen=True)
class MoEInputRequirement:
    """Caller-side inputs the scheduler must prepare; not a selection filter."""

    # Legacy: the ``token_final_scales`` bfloat16 / float32 casts in
    # MoEScheduler.
    routing_scales_dtype: Optional[torch.dtype] = None
    # Legacy: the DeepGemmFusedMoE isinstance branches in MoEScheduler.
    requires_run_moe_workspace: bool = False
    # Legacy: the DeepEP-comm plus TRTLLMGenFusedMoE special case in
    # MoEScheduler.
    requires_sanitized_expert_ids: bool = False
    # Overrides the NVLink one-sided combine payload dtype; None means the
    # buffer follows the model output dtype.
    onesided_workspace_dtype: Optional[torch.dtype] = None
    # ``run_moe`` works in buffers the backend keeps across calls: the tensor it
    # returns may be a view of one, overwritten by the next call, and two calls
    # in flight on different streams would share the same scratch. A multi-chunk
    # forward therefore runs every chunk on one stream and copies each chunk's
    # output before the next chunk runs. ``FusedCommMoEScheduler`` copies no
    # chunk output, so it refuses a backend that declares this.
    run_moe_reuses_buffers: bool = False
    # ``run_moe`` launches a persistent grid that needs all its CTAs resident
    # at once and waits on its own progress counters. Two calls in flight on
    # different streams can each hold part of the GPU and wait forever, so a
    # multi-chunk forward runs every chunk on one stream.
    run_moe_requires_coresident_grid: bool = False

    # No sentinel for invalid_token_expert_id: every Communication uses -1.

    # There is deliberately no ``requires_router_logits`` field either, though
    # the design sketched one to replace the scheduler's router-logits filter.
    # A class-level bool cannot express that condition: it also depends on the
    # routing method instance and on an environment override, neither of which
    # is known per class. ``TrtllmGenFusedMoEBase._routes_outside_the_kernel``
    # answers it instead, next to the kernel whose contract it describes.


# ---------------------------------------------------------------------------
# Selection inputs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MoEProblem:
    """Reusable tuning-key inputs for a MoE layer.

    Eligibility gates abstain when an optional field is unknown.
    """

    quant: Optional[str]  # QuantAlgo value, or None for unquantized
    dtype_act: torch.dtype  # activation dtype BEFORE quantization
    hidden_size: Optional[int] = None
    intermediate_size: Optional[int] = None
    num_experts: Optional[int] = None
    top_k: Optional[int] = None
    #: Tri-state because some call sites cannot distinguish gpt-oss SwiGLU.
    swiglu_gptoss_style: Optional[bool] = None
    #: Expert FC bias, distinct from ``swiglu_gptoss_style``. MiniMax sets
    #: SwigluBias + alpha/beta/limit with ``bias=False``; gpt-oss sets both.
    bias: Optional[bool] = None
    #: ``ActivationType`` member name; omitted values canonicalize to SwiGLU.
    activation: str = "Swiglu"
    #: Which of the ``alpha`` / ``beta`` / ``clamp`` ABI registers the caller's
    #: activation fills; the kind alone does not say, since clamped and
    #: unclamped SwiGLU share one ``ActivationType``. Empty if the call site
    #: supplied no activation carrier.
    activation_constants: frozenset[str] = frozenset()
    #: ``RoutingMethodType`` member name; None means the call site did not say.
    routing: Optional[str] = None
    #: True when a clamped SwiGLU must clamp its activated gate rather than
    #: preserving the historical raw-gate clamp order.
    clamp_after_silu: bool = False

    @property
    def routing_method_type(self) -> Optional["RoutingMethodType"]:
        """``routing`` as the enum member, or ``None`` when unknown."""
        from .routing import RoutingMethodType

        if self.routing is None:
            return None
        return RoutingMethodType[self.routing]

    @property
    def activation_type(self) -> "ActivationType":
        """Return ``activation`` as an enum member."""
        from tensorrt_llm._torch.utils import ActivationType

        return ActivationType[self.activation]

    @property
    def quant_algo(self) -> Optional["QuantAlgo"]:
        """Return ``quant`` as an enum member."""
        if self.quant is None:
            return None
        from tensorrt_llm.models.modeling_utils import QuantAlgo

        return QuantAlgo(self.quant)

    @property
    def identity_quant(self) -> str:
        """``quant`` as an identity's ``quant`` segment spells it.

        Folds the calibration aliases, because the leaf lookups do: a gate
        comparing a problem against an identity has to agree with the lookup
        that maps the problem there, or the leaf turns down a format it is the
        registered implementation of.

        Tolerant of a ``quant`` that is not a ``QuantAlgo`` value: such a
        string cannot be an alias, so it normalizes as it stands. A gate owes
        its caller a verdict, not an exception.
        """
        try:
            algo = self.quant_algo
        except ValueError:
            return normalize_quant(self.quant)
        return normalize_quant(canonical_quant(algo))

    @property
    def is_fully_specified(self) -> bool:
        """Whether this problem can key a persisted tuning result."""
        return None not in (self.hidden_size, self.intermediate_size, self.num_experts, self.top_k)


def canonical_quant(quant_algo: Optional["QuantAlgo"]) -> Optional[str]:
    """Canonicalize a quantization algorithm for the tuning key."""
    if quant_algo is None:
        return None
    from tensorrt_llm.models.modeling_utils import QuantAlgo

    aliases = {
        # Calibration recipes; the weights and the kernel are plain NVFP4.
        QuantAlgo.NVFP4_AWQ: QuantAlgo.NVFP4,
        QuantAlgo.NVFP4_ARC: QuantAlgo.NVFP4,
        # MIXED_PRECISION is a model-level marker, not a layer format.
        QuantAlgo.MIXED_PRECISION: None,
        QuantAlgo.NO_QUANT: None,
    }
    resolved = aliases.get(quant_algo, quant_algo)
    return None if resolved is None else str(resolved.value)


def normalize_quant(quant: Optional[str]) -> str:
    """A :func:`canonical_quant` result as an identity spells it.

    ``canonical_quant`` yields the upper-case ``QuantAlgo`` value and ``None``
    for unquantized; identities are lower case and spell that ``"none"``. One
    definition, because eligibility, the construction check, and the two
    diagnostics naming a layer's format all have to agree on the spelling.
    """
    return "none" if quant is None else quant.lower()


def canonical_activation(activation_type: Optional["ActivationType"]) -> str:
    """Canonicalize an activation for the tuning key."""
    from tensorrt_llm._torch.utils import ActivationType

    if activation_type is None:
        return ActivationType.Swiglu.name
    return ActivationType(activation_type).name


def canonical_routing(
    routing: Optional["BaseMoeRoutingMethod | RoutingMethodType"],
) -> Optional[str]:
    """Canonicalize a routing method or method type for the tuning key."""
    from .routing import RoutingMethodType

    if routing is None:
        return None
    if not isinstance(routing, RoutingMethodType):
        # The algorithm, not the encoding its kernel is handed: two methods
        # that share a kernel value are still two problems here.
        routing = routing.resolution_routing_method_type
    return RoutingMethodType(routing).name


@dataclass(frozen=True)
class MoEEnvironment:
    """Everything probed from the machine, collected ONCE and then frozen.

    This structure exists to make the probes explicit inputs. Once selection
    moves onto it, ``can_implement`` must not call ``get_sm_version()``, must
    not import optional deps to test for their presence, and must not read
    ``os.environ`` -- it reads ``d.env`` instead.
    """

    sm: int  # e.g. 100, 103
    available_deps: Tuple[str, ...] = ()
    env_flags: Tuple[Tuple[str, str], ...] = ()  # sorted (name, value) pairs
    oss_cutlass_moe: bool = True

    def has_dep(self, name: str) -> bool:
        return name in self.available_deps

    def env_flag(self, name: str) -> Optional[str]:
        """Value of a collected environment flag, or ``None`` if not collected.

        The pairs are a tuple so the structure stays hashable and the
        fingerprint stable. Lets ``can_implement`` name one flag rather than
        reach for ``os.environ``.
        """
        for flag, value in self.env_flags:
            if flag == name:
                return value
        return None

    def fingerprint(self) -> str:
        """Return a stable fingerprint for the selection environment."""
        payload = repr((self.sm, sorted(self.available_deps), self.env_flags, self.oss_cutlass_moe))
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class MoEDeployment:
    """Topology and slot layout used for eligibility."""

    ep_size: int
    tp_size: int
    use_dp: bool
    num_slots: int
    env: MoEEnvironment
    # Whole parallel-group width from mapping.tp_size.
    parallel_size: int
    # mapping.moe_cluster_size; values above one enable the smart router.
    cluster_size: int = 1
    # True only when an EPLB load balancer is registered.
    eplb_enabled: bool = False
    # Unified EPLB mode: disabled, standard, or per_layer_dynamic.
    eplb_mode: str = "disabled"
    # True only for routed-expert LoRA targets.
    moe_lora_enabled: bool = False
    # False when ``moe_disable_finalize_fusion`` is set or any LoRA is
    # configured: both need an unfused FC2 so a seam is left for the LoRA GEMM.
    fused_finalize_enabled: bool = True
    # ``model_config.locality_domain_policy.enabled``. Whether the machine can
    # actually serve it is ``env.has_dep(MoEDep.LOCALITY_DOMAIN)``.
    locality_domain_requested: bool = False
    force_dynamic_quantization: bool = False
    # Standard EPLB that migrates expert weights while serving (``layer_updates_per_iter`` above 0).
    eplb_online: bool = False
    # The layer's MegaMoE combine wire format (``resolve_megamoe_combine_format``).
    megamoe_combine_format: str = "bf16"
    # The MegaMoE die-localized weight layout (``megamoe_ugpu_layout``).
    megamoe_ugpu_layout: str = "none"

    @property
    def smart_router(self) -> bool:
        """Mirrors ``MoE.smart_router`` (``interface.py``), its only definition."""
        return self.cluster_size > 1


# ---------------------------------------------------------------------------
# Selection results
# ---------------------------------------------------------------------------


class MoERejectReason(str, Enum):
    """Closed enum. Tests assert on these, never on log substrings.

    Closed because the reasons are an API: a test that wants "this request was
    turned down for the right cause" must be able to name the cause, and a
    free-form string cannot be named without pinning the wording too.
    """

    QUANT_UNSUPPORTED = "quant_unsupported"
    DTYPE_UNSUPPORTED = "dtype_unsupported"
    SM_UNSUPPORTED = "sm_unsupported"
    DEP_MISSING = "dep_missing"
    SHAPE_UNALIGNED = "shape_unaligned"
    SLOTS_NOT_DIVISIBLE_BY_EP = "slots_not_divisible_by_ep"
    TOPOLOGY_UNSUPPORTED = "topology_unsupported"
    LORA_UNSUPPORTED = "lora_unsupported"
    # Activation shape the impl cannot serve (today: swiglu_gptoss_style, i.e.
    # bias plus custom swiglu alpha/beta/limit).
    ACTIVATION_UNSUPPORTED = "activation_unsupported"
    # The routing method produces scores in a form the impl's kernel cannot
    # consume. Distinct from TOPOLOGY_UNSUPPORTED: nothing about the parallel
    # layout is wrong, the impl just fuses one routing shape and no other.
    ROUTING_UNSUPPORTED = "routing_unsupported"
    # EPLB is registered for this layer and the impl cannot lay out slots for
    # it. Distinct from TOPOLOGY_UNSUPPORTED: the parallel sizes are fine.
    EPLB_UNSUPPORTED = "eplb_unsupported"
    # The deployment forces per-call activation scales
    # (``force_dynamic_quantization``) and the impl quantizes against scales
    # fixed at load time. Distinct from QUANT_UNSUPPORTED: the impl serves the
    # format, so the report must name this rejection as the degradation cause.
    DYNAMIC_QUANT_UNSUPPORTED = "dynamic_quant_unsupported"
    # The impl only has a fused-finalize FC2 epilogue, and the caller disabled
    # finalize fusion (explicitly, or implicitly by configuring LoRA).
    FINALIZE_FUSION_REQUIRED = "finalize_fusion_required"
    # Not a capability verdict: the impl could run, but the resolver refuses to
    # route production traffic there. Kept separate so that "we chose not to"
    # never reads as "it cannot".
    PATH_NOT_ENABLED = "path_not_enabled"
    # The named backend no longer exists (today: WIDEEP).
    BACKEND_DEPRECATED = "backend_deprecated"
    # A wrapper or aggregate that is never itself an execution unit.
    NOT_AN_IMPL = "not_an_impl"


# Rejections that usually mean the candidate implements another format or has
# no kernel for this SM. A best-effort signal: the CUTLASS build gate also
# answers QUANT_UNSUPPORTED, and not every candidate checks format and SM first.
_NOT_A_CONTENDER = frozenset({MoERejectReason.QUANT_UNSUPPORTED, MoERejectReason.SM_UNSUPPORTED})


@dataclass(frozen=True)
class MoEEligibility:
    """Return value of ``can_implement(problem, deployment)``.

    It carries the verdict and, on rejection, a closed-enum reason. It holds no
    execution parameters and no identity -- those live in :class:`MoERunContext`
    and, after the leaf-class migration, ``MoEImplDescriptor``.
    """

    eligible: bool
    reject_reason: Optional[MoERejectReason] = None
    detail: str = ""  # human-facing only

    def __post_init__(self) -> None:
        # Kills the "silent False with no reason" anti-pattern at type level.
        if self.eligible and self.reject_reason is not None:
            raise ValueError("eligible=True must not carry a reject_reason")
        if not self.eligible and self.reject_reason is None:
            raise ValueError("a rejection must name a MoERejectReason")

    def __bool__(self) -> bool:
        return self.eligible

    @classmethod
    def ok(cls) -> "MoEEligibility":
        return cls(eligible=True)

    @classmethod
    def no(cls, reason: MoERejectReason, detail: str) -> "MoEEligibility":
        """Reject with a machine-readable cause and a human-readable detail.

        ``detail`` is required rather than optional: a reason code narrows the
        cause to a category, and the operator still needs the specific value
        that failed the gate.
        """
        return cls(eligible=False, reject_reason=reason, detail=detail)


def identity_quant_of(cls: type) -> str:
    """The single format ``cls`` publishes, spelled as the identities spell it."""
    return cls.descriptor.identity.quant


def check_quant_matches_identity(cls: type, p: "MoEProblem") -> Optional[MoEEligibility]:
    """Reject any format other than the one in this leaf's own identity."""
    expected = identity_quant_of(cls)
    actual = p.identity_quant
    if actual != expected:
        return MoEEligibility.no(
            MoERejectReason.QUANT_UNSUPPORTED,
            f"{cls.__name__} implements quant={expected}, got {actual}",
        )
    return None


def activation_rejection_detail(cls: type, p: "MoEProblem") -> Optional[str]:
    """Why ``cls.activation_support`` cannot carry ``p``'s activation, or ``None``."""
    support = getattr(cls, "activation_support", None)
    if support is None:
        return None
    return support.rejection_detail(
        cls.__name__,
        p.activation_type,
        clamp_after_silu=p.clamp_after_silu,
        constants=p.activation_constants,
    )


def check_activation_support(cls: type, p: "MoEProblem") -> Optional[MoEEligibility]:
    """Reject an activation ``cls.activation_support`` does not cover.

    Resolution runs the same check; this one answers a direct ``can_implement`` call.
    """
    detail = activation_rejection_detail(cls, p)
    if detail is None:
        return None
    return MoEEligibility.no(MoERejectReason.ACTIVATION_UNSUPPORTED, detail)


def require_layer_quant_format(impl: "MoEImplBase", expected: str) -> None:
    """Raise unless ``impl``'s final ``quant_config`` is the format ``expected``.

    A leaf is one format, picked from the layer's quantization when
    ``create_moe`` runs. The model's ``__post_init__`` passes
    (``apply_layerwise_quant_config``, ``apply_quant_config_exclude_modules``)
    can change that format before weights are allocated, and have returned by
    the time this fires, so the message carries the diagnosis.
    """
    quant_config = impl.quant_config
    actual = normalize_quant(
        canonical_quant(None if quant_config is None else quant_config.quant_algo)
    )
    if actual != expected:
        raise ValueError(
            f"{type(impl).__name__} implements quant={expected}, but layer "
            f"{impl.layer_idx}'s quant_config resolves to {actual}. The "
            f"implementation was picked when the layer was built; layerwise "
            f"quantization or a module exclusion changed its format afterwards. "
            f"Pass the layer's final quantization to create_moe as "
            f"override_quant_config."
        )


def check_intermediate_shard_alignment(
    cls: type, p: MoEProblem, d: MoEDeployment, *, weight_alignment: int
) -> MoEEligibility | None:
    """Check the width each MoE TP rank receives. Unknown widths defer the check."""
    if p.intermediate_size is None:
        return None
    tp_size = max(d.tp_size, 1)
    shard, remainder = divmod(p.intermediate_size, tp_size)
    if remainder:
        return MoEEligibility.no(
            MoERejectReason.SHAPE_UNALIGNED,
            f"{cls.__name__} requires intermediate_size ({p.intermediate_size}) "
            f"divisible by moe_tp_size ({tp_size})",
        )
    if shard <= 0 or shard % weight_alignment:
        return MoEEligibility.no(
            MoERejectReason.SHAPE_UNALIGNED,
            f"{cls.__name__} requires intermediate_size_per_partition ({shard}) "
            f"to be a positive multiple of {weight_alignment} "
            f"(intermediate_size={p.intermediate_size}, moe_tp_size={tp_size})",
        )
    return None


def nvfp4_fc1_row_alignment_rejection(
    p: "MoEProblem", d: "MoEDeployment"
) -> Optional[MoEEligibility]:
    """Reject nonpositive or uneven gated FC1 widths and shards that need row padding.

    NVFP4 block scales swizzle in 128x4 tiles. Rounding up the combined FC1
    buffer splits gate/up at the wrong row. Unknown widths defer the check.

    ``W4A16_NVFP4`` is answered too: its weights go through the same CUTLASS
    NVFP4 loader, and the op then splits the dequantized buffer the same way.

    ``NVFP4_PLUS`` needs 256 rows: with one scale per 32 values, the FC2 input
    (``intermediate_size_per_partition`` wide) has whole 4-column scale tiles
    only when that width is a multiple of 128.
    """
    from tensorrt_llm._torch.utils import is_gated_activation

    if (
        p.identity_quant not in ("nvfp4", "nvfp4_plus", "w4a16_nvfp4")
        or p.intermediate_size is None
    ):
        return None
    # Non-gated FC1 is one block with no gate/up split, so the rows the loader
    # adds stay a zero tail that the kernel never reads as an operand.
    if not is_gated_activation(p.activation_type):
        return None
    tp_size = max(d.tp_size, 1)
    # The loader slices each half with ceil division but sizes every slot with floor division.
    if p.intermediate_size <= 0 or p.intermediate_size % tp_size:
        return MoEEligibility.no(
            MoERejectReason.SHAPE_UNALIGNED,
            f"{p.quant} gated FC1 requires a positive intermediate_size "
            f"({p.intermediate_size}) divisible by moe_tp_size ({tp_size})",
        )
    row_alignment = 256 if p.identity_quant == "nvfp4_plus" else 128
    fc1_rows_full = p.intermediate_size * 2
    fc1_rows = fc1_rows_full // tp_size
    if fc1_rows % row_alignment == 0:
        return None
    if fc1_rows_full % row_alignment == 0:
        hint = (
            f"moe_tp_size must divide {fc1_rows_full // row_alignment}; raise "
            f"moe_expert_parallel_size to shrink moe_tp_size, which "
            f"non-ULYSSES CP multiplies by cp_size"
        )
    else:
        hint = "no moe_tp_size satisfies this for this intermediate_size"
    return MoEEligibility.no(
        MoERejectReason.SHAPE_UNALIGNED,
        f"{p.quant} MoE requires gated FC1 rows "
        f"(2 * intermediate_size_per_partition) to be a multiple of {row_alignment}, but "
        f"moe_tp_size={tp_size} gives {fc1_rows}. {hint}.",
    )


@dataclass(frozen=True)
class MoERejection:
    """One candidate that did not win, and why."""

    legacy_backend: str
    reason: MoERejectReason
    detail: str = ""

    def to_dict(self) -> Dict[str, str]:
        return {
            "legacy_backend": self.legacy_backend,
            "reason": self.reason.value,
            "detail": self.detail,
        }

    def describe(self) -> str:
        """``name: reason (detail)``, as the logs print one rejection."""
        text = f"{self.legacy_backend}: {self.reason.value}"
        return f"{text} ({self.detail})" if self.detail else text


@dataclass(frozen=True)
class MoEResolutionReport:
    """Selected implementation, eligible alternatives, and rejection reasons."""

    problem: MoEProblem
    deployment: MoEDeployment
    winner: Optional[str]  # legacy backend class name; None => hard failure
    # Selection mode: pinned, heuristic fallback, or failed.
    selected_by: str
    rejected: Tuple[MoERejection, ...] = ()
    # Eligible candidates in priority order; eligible[0] is the winner.
    eligible: Tuple[str, ...] = ()
    requested: Optional[str] = None  # backend literal, as written
    env_fingerprint: str = ""
    # ``MoERejection.legacy_backend`` names of what the request named: its
    # backend family, or the pin's matches. Fallback candidates are excluded.
    requested_impls: frozenset[str] = frozenset()
    # Why the layer runs as plain EP outside the registered load balancer, when
    # it does: no implementation that serves it supports the balancer's mode.
    # ``deployment`` is then the deployment without the balancer.
    load_balancer_off: Optional[str] = None

    @property
    def alternatives(self) -> Tuple[str, ...]:
        """Eligible impls that lost to the winner on priority alone.

        Not rejections: nothing is wrong with these, they simply ranked lower.
        Keeping the two lists apart is the point -- "could not run" and "ran
        second" call for opposite responses from whoever reads the report.
        """
        return self.eligible[1:]

    @property
    def degraded(self) -> bool:
        """Whether the caller got something other than what it asked for."""
        return self.selected_by == "heuristic"

    @property
    def requested_rejections(self) -> tuple[MoERejection, ...]:
        """The rejections of the implementations the request named, in priority
        order; the fallback candidates' are not among them."""
        return tuple(r for r in self.rejected if r.legacy_backend in self.requested_impls)

    @property
    def degraded_from(self) -> Optional[MoERejection]:
        """The most telling of :attr:`requested_rejections`, if anything degraded.

        Reason codes only approximate which implementation was a contender, so
        the degradation warning also names the other requested rejections.
        """
        if not self.degraded or not self.rejected:
            return None
        # The first one declined for a reason other than format/SM, else one
        # declined on SM, else the first; with no requested rejection, the last
        # rejection of all.
        requested = self.requested_rejections
        for rejection in requested:
            if rejection.reason not in _NOT_A_CONTENDER:
                return rejection
        for rejection in requested:
            if rejection.reason is not MoERejectReason.QUANT_UNSUPPORTED:
                return rejection
        return requested[0] if requested else self.rejected[-1]

    def to_dict(self) -> Dict[str, object]:
        """Serializable form. Field names are part of the artifact format."""
        return {
            "winner": self.winner,
            "requested": self.requested,
            "load_balancer_off": self.load_balancer_off,
            "selected_by": self.selected_by,
            "env_fingerprint": self.env_fingerprint,
            "eligible": list(self.eligible),
            "rejected": [rejection.to_dict() for rejection in self.rejected],
            "problem": {
                "quant": self.problem.quant,
                "dtype_act": str(self.problem.dtype_act),
                "hidden_size": self.problem.hidden_size,
                "intermediate_size": self.problem.intermediate_size,
                "num_experts": self.problem.num_experts,
                "top_k": self.problem.top_k,
                "swiglu_gptoss_style": self.problem.swiglu_gptoss_style,
                "bias": self.problem.bias,
                "activation": self.problem.activation,
                "activation_constants": sorted(self.problem.activation_constants),
                "clamp_after_silu": self.problem.clamp_after_silu,
                "routing": self.problem.routing,
            },
            "deployment": {
                "ep_size": self.deployment.ep_size,
                "tp_size": self.deployment.tp_size,
                "parallel_size": self.deployment.parallel_size,
                "cluster_size": self.deployment.cluster_size,
                "use_dp": self.deployment.use_dp,
                "num_slots": self.deployment.num_slots,
                "eplb_enabled": self.deployment.eplb_enabled,
                "eplb_mode": self.deployment.eplb_mode,
                "moe_lora_enabled": self.deployment.moe_lora_enabled,
                "force_dynamic_quantization": self.deployment.force_dynamic_quantization,
                "oss_cutlass_moe": self.deployment.env.oss_cutlass_moe,
                "sm": self.deployment.env.sm,
                "env_flags": dict(self.deployment.env.env_flags),
            },
        }

    def describe(self) -> str:
        """One line for the log. Reads as a sentence, not as a dict dump."""
        winner = "none" if self.winner is None else self.winner
        head = f"MoE resolution: {winner} (via {self.selected_by}"
        if self.requested is not None:
            head += f", requested {self.requested}"
        head += f", env {self.env_fingerprint})"
        if self.alternatives:
            # Named in the same line as the winner, because this is the list an
            # operator retries one by one when the default is not fast enough.
            head += f"; also eligible: {', '.join(self.alternatives)}"
        if self.load_balancer_off is not None:
            head += f"; plain EP outside the load balancer: {self.load_balancer_off}"
        if not self.rejected:
            return head
        turned_down = ", ".join(
            f"{rejection.legacy_backend}={rejection.reason.value}" for rejection in self.rejected
        )
        return f"{head}; turned down: {turned_down}"

    def describe_rejections(self) -> str:
        """Every rejection with its detail, not just the reason code.

        For the no-winner case, where the reasons are the outcome rather than
        context for a choice and the operator needs them to know which
        constraint to relax. :meth:`describe` stays the summary.
        """
        if not self.rejected:
            # Nothing was turned down because nothing was asked: the candidate
            # list is the bug, and that is a different diagnosis from silence.
            return "(no candidate was considered)"
        return "; ".join(rejection.describe() for rejection in self.rejected)


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MoECommPlan:
    """What the comm layer decided for THIS forward. Facts, not capabilities.

    Single producer, so the value ``run_moe`` sees and the value the following
    ``comm.combine()`` acts on cannot drift apart. That producer is currently
    ``ExternalCommMoEScheduler._build_comm_plan`` rather than the comm strategy
    itself; moving it onto the strategy needs ``combine()`` to read
    ``payload_in_workspace`` off the plan instead of off the strategy, which
    changes the dispatch and combine signatures and stays with TRTLLM-14972.
    """

    input_sf_swizzled: bool  # what quantize_input actually produced
    enable_alltoall: bool
    moe_output: Optional[torch.Tensor]  # workspace-backed buffer, or None
    # No impl reads this one yet: ``combine()`` still takes the value off the
    # strategy attribute, which the producer assigns from this same field so the
    # two cannot disagree. It is here because the plan is where the decision is
    # made; TRTLLM-14972 makes ``combine()`` read it from here and drops the
    # attribute.
    payload_in_workspace: bool
    # DeepEP Low-Latency expert-major layout metadata. These stay unset for
    # every other communication strategy.
    recv_expert_count: Optional[torch.Tensor] = None
    deep_ep_expert_capacity: Optional[int] = None
    use_deep_ep_direct_metadata: bool = False
    # True when dispatch avoids worst-case all-to-all row padding (eager DeepEP
    # requests compact receives with num_worst_tokens=0).
    compact_dispatch_output: bool = False


@dataclass(frozen=True)
class MoERoutingTables:
    """Routing tables in the kernel's layout, one entry per tile of ``tiles``; a tactic with
    another tile routes itself. ``max_ctas`` > 0 bounds the CTAs any of them assigns."""

    tables: torch.Tensor
    tiles: Tuple[int, ...]
    max_ctas: int = 0


@dataclass(frozen=True)
class MoEFusedRouteQuant:
    """``routing_method.apply`` and ``quantize_input`` results from one launch, plus the
    backend kernel's optional routing tables."""

    token_selected_experts: torch.Tensor
    token_final_scales: torch.Tensor
    x: torch.Tensor
    x_sf: torch.Tensor
    routing_tables: Optional[MoERoutingTables] = None
    # The launch also added its picks to the warmup expert placement's counters.
    routes_counted: bool = False
    # The backend's dispatch router maps the staged expert ids to an adaptive balancer's slots and
    # counts its statistics (``try_fused_route_quant``'s ``adaptive_route``).
    routes_mapped: bool = False


@dataclass(frozen=True)
class PreroutedRouting:
    """Routing the caller computed for one ``run_moe`` of an impl that declares
    ``supports_prerouted_routing``: the routing tables of the kernels' tile
    (flat int32, layout of ``trtllm_gen.decode_front.prerouted_table_views``),
    the [tile, config] tactic they are built for, and the [num_tokens, top_k]
    expert ids (int32) and BF16 weights. The impl runs that tactic and skips
    its routing kernel."""

    tables: torch.Tensor
    tactic: List[int]
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor


@dataclass(frozen=True)
class EngineRouting(PreroutedRouting):
    """Routing still to be done, by the decode MoE engine (``trtllm_gen.decode_moe``
    ``ENGINE``, under ``engine_routes``): ``candidates`` ([num_tokens,
    num_experts / 128, top_k] int32, the router GEMM's per-tile top-k keys).
    ``tables``, ``topk_ids`` and ``topk_weights`` are buffers the engine writes
    before it reads them: only the ENGINE path consumes this hand-off (the FP4
    op raises for any other kernel), and nothing may read those buffers before
    the op returns."""

    candidates: Optional[torch.Tensor] = None

    def __post_init__(self) -> None:
        if self.candidates is None:
            raise ValueError("EngineRouting needs the router GEMM's candidates")


@dataclass(frozen=True)
class MoEReplicaPlan:
    """Per-forward physical replica layout produced by the EPLB layer.

    The backend consumes these facts but does not own the planner, copy stream,
    weight arena, or generation lifecycle.  The private wait callback preserves
    the late dependency: independent input preparation remains overlapped until
    the fused kernel is about to read the physical routes.
    """

    resident_experts_per_rank: int
    compute_slots_per_rank: int
    ready_flags: torch.Tensor
    ready_generation: int
    reserved_sms: int
    _wait_for_routes: Callable[[], None] = field(repr=False, compare=False)
    ready_generation_tensor: Optional[torch.Tensor] = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        resident = int(self.resident_experts_per_rank)
        compute = int(self.compute_slots_per_rank)
        generation = int(self.ready_generation)
        if resident <= 0 or compute <= resident:
            raise ValueError(
                "A replica plan requires compute slots M greater than resident "
                f"experts H; got H={resident}, M={compute}."
            )
        if not 1 <= generation < (1 << 63):
            raise ValueError(
                f"A replica plan READY generation must be in [1, 2**63); got {generation}."
            )
        if int(self.reserved_sms) <= 0:
            raise ValueError("A replica plan must reserve at least one auxiliary SM")

    @property
    def helper_slots_per_rank(self) -> int:
        return int(self.compute_slots_per_rank) - int(self.resident_experts_per_rank)

    def wait_for_routes(self) -> None:
        """Order the first route consumer after the plan producer on device."""
        self._wait_for_routes()


@dataclass(frozen=True)
class MoERunContext:
    """Everything ``run_moe`` needs that the CALLER genuinely produces.

    ``workspace``, ``tuner_num_tokens`` and ``tuner_top_k`` are excluded on
    purpose: they are the impl's own resources, produced inside the impl rather
    than handed to it.
    """

    # produced by routing. Expert IDs [num_tokens, top_k], or expert slots of
    # the same shape when EPLB is enabled. None when the impl routes internally
    # from ``router_logits`` instead.
    token_selected_experts: Optional[torch.Tensor]
    token_final_scales: Optional[torch.Tensor]  # routing weights [num_tokens, top_k]
    # produced by quantize_input
    x: torch.Tensor  # activations [num_tokens, hidden_size]
    x_sf: Optional[torch.Tensor]  # scale factors, when the input is quantized
    # set when x/x_sf were produced on an auxiliary stream (async input
    # quantization); the impl must wait on it before the first kernel that
    # reads x/x_sf. None when quantization ran on the main stream.
    x_ready_event: Optional[torch.cuda.Event] = None
    # produced by the outer forward
    output_dtype: Optional[torch.dtype] = None
    do_finalize: bool = True
    lora_params: Optional[dict] = None
    router_logits: Optional[torch.Tensor] = None
    # scheduling info the impl may need for tuner-visible shapes
    all_rank_num_tokens: Optional[List[int]] = None
    # produced by the comm strategy, one object per forward
    comm_plan: Optional[MoECommPlan] = None
    # produced by a fused route+quant launch for the routing above
    routing_tables: Optional[MoERoutingTables] = None
    # produced by a decode front end: the routing it computed
    # (PreroutedRouting), or, as an EngineRouting, left to the decode MoE
    # engine, which writes it before it reads it; single chunk, no
    # communication
    prerouted: Optional[PreroutedRouting] = None
    # produced by a caller whose all-reduce polls the un-finalized FC2 rows
    # (trtllm_gen.decode_moe.LamportFc2Buffer); one un-finalized chunk of a
    # backend that declares ``takes_lamport_fc2_out``
    lamport_fc2_out: Optional[torch.Tensor] = None
    # produced by per-layer dynamic EPLB; None for standard EPLB and OFF.
    replica_plan: Optional[MoEReplicaPlan] = None
    # produced by a fused-communication scheduler: the stream wait the impl must
    # issue on its launch stream after its own input preparation and before
    # its first kernel that waits for peer ranks (the load balancer's statistic
    # allreduce on its auxiliary stream). Passed only to an impl that declares
    # ``takes_before_launch``; None when there is nothing to wait for.
    before_launch: Optional[Callable[[], None]] = None
    # produced by a load balancer whose route the impl launches with its own input staging
    # (``supports_fused_prepare``): token_selected_experts are then expert IDs, and
    # ``route(quantize=None)`` returns the slots, quantizing in the same launch when given
    # ``(x, global_scale, x_fp4, x_sf)``.
    route: Optional[Callable[..., torch.Tensor]] = None
    # produced by routing when the impl's ``try_route_with_sort`` routed this
    # forward: the ``moe_sort`` tables of ``token_selected_experts``.
    sort_tables: Optional[MoESortTables] = None


def require_comm_plan(impl: object, ctx: MoERunContext) -> MoECommPlan:
    """Return the required external-communication plan for this forward."""
    assert ctx.comm_plan is not None, (
        f"{type(impl).__name__}.run_moe needs ctx.comm_plan, and the scheduler "
        "that drives it always supplies one. A missing plan means run_moe was "
        "called without going through ExternalCommMoEScheduler."
    )
    return ctx.comm_plan


@dataclass(frozen=True, kw_only=True)
class MoEEplbBinding:
    """EPLB expert layout required before weight creation.

    Keyword-only on purpose: the leading fields are all ``int``, so positional
    construction would let a field inserted in the middle silently shift every
    later argument, surfacing only as wrong expert-weight shapes.
    """

    layer_idx: int
    # The checkpoint expert count, not a slot-layout value, but needed here for
    # the same reason: ``register_all_parameter_slot_and_to_fix_weight_fns``
    # iterates over it to set up host-tensor sharing before weights exist.
    num_experts: int
    num_slots: int
    slot_start: int
    slot_end: int
    expert_size_per_partition: int
    initial_local_expert_ids: Tuple[int, ...]
    initial_global_assignments: Tuple[int, ...]
    layer_load_balancer: Optional["SingleLayerMoeLoadBalancer"] = None

    @property
    def eplb_enabled(self) -> bool:
        return self.layer_load_balancer is not None

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Architecture name -> ``route``, and the resolver that consults it.

The checkpoint's own ``architectures[0]`` (``GptOssForCausalLM``,
``DeepseekV3ForCausalLM``) selects a family's ``route``, never a target: one
architecture has many deployments and a target serves exactly one of them.
``modeling_v2_resolve`` returns the target *class*, the model loader records it
on ``ModelConfig.modeling_v2_target``, and ``AutoModelForCausalLM._resolve_class``
builds that class instead of the registry's.

Two levels, on purpose:

* Each family's ``routing.py`` declares the ``architectures[0]`` values its
  ``route`` serves with ``@routes(...)``, and ``models/__init__.py`` imports
  every family's ``routing.py``, which is what registers them. The names are
  things that already exist in every checkpoint's config.json, so adding a
  new checkpoint, GPU arch or parallel topology never touches either -- only
  a new architecture family does.
* That ``route`` owns the rest of the decision as one
  forward-reading tree over the facts that fix which code runs. It receives
  the ``ModelConfig``, the LLM arguments and the GPU's compute capability, and
  reads from the first two the checkpoint's config, the parallel mapping, the
  speculative-decoding config, the KV-cache algorithm the engine will run with
  (:func:`engine_kv_cache_quant_algo`) and any other engine choice its targets
  depend on. It returns the target class, or raises :class:`NoTarget` with the
  reason in words. Reading that one file tells you where any configuration
  lands.

Sizing and batching knobs -- ``max_batch_size``, ``max_num_tokens``, and decode
CUDA graph sizing (``cuda_graph_config``) -- are deliberately not routing inputs:
they do not change which code runs, so a target claims a configuration
regardless of them (``require`` promises that the target ran, not that a
particular knob setting was measured). Engine features that change what the
engine computes or whether a step target runs properly (such as
``PrefillCudaGraph``, ``MoeLoadBalancer``, and ``KvCacheBlockReuse``) are
declared on each step target via ``_features`` decorators and ``step_targets``,
and checked by ``modeling_v2_resolve`` once ``route`` returns.

Routing modules are imported on the first resolve, all of them, and hold no
modeling code: a target's modeling code is imported only on the ``route``
branch that returns it, so resolving a GptOss config never imports a DeepSeek
target.
"""

from __future__ import annotations

import enum
import os
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Optional, Set, Tuple

from tensorrt_llm.logger import logger

from ._features import AdvancedFeature, BasicFeature

_CHECK_FEATURES: ContextVar[bool] = ContextVar("_modeling_v2_check_features", default=True)


@contextmanager
def without_feature_checks() -> Iterator[None]:
    """Defer ``_features`` checks when pre-resolving a V2-only target solely for its defaults."""
    token = _CHECK_FEATURES.set(False)
    try:
        yield
    finally:
        _CHECK_FEATURES.reset(token)


if TYPE_CHECKING:
    from typing import Protocol

    import torch

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
    from tensorrt_llm.mapping import Mapping

    class RecurrentStateDtypePolicy(Protocol):
        def __call__(
            self,
            pretrained_config: Any,
            requested_dtype: torch.dtype | None,
            stochastic_rounding: bool,
        ) -> torch.dtype | None: ...


# architectures[0] -> the ``route`` that decides where it lands, filled by ``@routes``.
_ROUTES: Dict[str, Callable[..., type]] = {}
_V2_ONLY_ARCHITECTURES: Set[str] = set()
_ROUTED_CONVERSATION_SNAPSHOTS: Set[str] = set()


def routes(
    *architectures: str, has_builtin: bool = True, defer_conversation_snapshots: bool = False
):
    """Declare that the decorated ``route`` decides where these ``architectures[0]`` values land."""

    def register(route):
        for arch in architectures:
            assert arch not in _ROUTES, (
                f"{arch} routed by both {_ROUTES[arch].__module__} and {route.__module__}"
            )
            _ROUTES[arch] = route
            if not has_builtin:
                _V2_ONLY_ARCHITECTURES.add(arch)
            if defer_conversation_snapshots:
                _ROUTED_CONVERSATION_SNAPSHOTS.add(arch)
        return route

    return register


# architectures[0] -> input processor selector.
_INPUT_PROCESSORS: Dict[str, Callable[..., Optional[type]]] = {}


def input_processor_for(*architectures: str):
    """Declare the input processor of these ``architectures[0]`` values, which no zoo class registers.

    The decorated ``fn(config) -> Optional[type]`` returns the input processor class for the
    checkpoint's config, or None for the default tokenizer path. The driver process builds the
    input processor without building the model.
    """

    def register(fn):
        for arch in architectures:
            _INPUT_PROCESSORS[arch] = fn
        return fn

    return register


def modeling_v2_input_processor(config) -> Optional[type]:
    """The input processor class the family of ``config.architectures[0]`` declares, or None."""
    architectures = getattr(config, "architectures", None) or []
    if not architectures:
        return None
    registered_routes()  # imports every family's routing module
    fn = _INPUT_PROCESSORS.get(architectures[0])
    return fn(config) if fn is not None else None


def registered_routes() -> Dict[str, Callable[..., type]]:
    """architectures[0] -> ``route``, for every family ``models/__init__.py`` imports."""
    from . import models  # noqa: F401

    return _ROUTES


# architectures[0] -> the function that declares its recurrent state, filled by
# ``@recurrent_state_specs``.
_RECURRENT_STATE_SPECS: Dict[str, Callable[..., object]] = {}


def recurrent_state_specs(*architectures: str):
    """Declare that the decorated function declares the recurrent state for these ``architectures[0]`` values.

    A family whose checkpoint has no built-in model declares one in its
    ``routing.py``. It takes the checkpoint config and ``quant_config``, like
    ``get_recurrent_state_spec`` of a built-in model class, and returns the
    ``RecurrentStateSpec``.
    """

    def register(fn):
        for arch in architectures:
            assert arch not in _RECURRENT_STATE_SPECS, f"{arch} already declares recurrent state"
            _RECURRENT_STATE_SPECS[arch] = fn
        return fn

    return register


def _get_recurrent_state_spec_provider(pretrained_config):
    architectures = getattr(pretrained_config, "architectures", None)
    if not architectures:
        return None
    from . import models  # noqa: F401

    return _RECURRENT_STATE_SPECS.get(architectures[0])


def modeling_v2_recurrent_state_spec(pretrained_config, *, quant_config=None):
    """The recurrent state a family declares for a checkpoint without a built-in model.

    Returns ``None`` when no family declares one for ``architectures[0]``.
    """
    declare = _get_recurrent_state_spec_provider(pretrained_config)
    if declare is None:
        return None
    return declare(pretrained_config, quant_config=quant_config)


# @recurrent_state_dtypes maps model_type to policy. Architecture aliases
# serve custom configs that omit model_type.
_RECURRENT_STATE_DTYPES: dict[str, RecurrentStateDtypePolicy] = {}
_RECURRENT_STATE_DTYPES_BY_ARCH: dict[str, RecurrentStateDtypePolicy] = {}


def recurrent_state_dtypes(
    *model_types: str,
    architectures: tuple[str, ...] = (),
) -> Callable[[RecurrentStateDtypePolicy], RecurrentStateDtypePolicy]:
    """Register a checkpoint family's policy for models without their own dtype override."""

    def register(policy: RecurrentStateDtypePolicy) -> RecurrentStateDtypePolicy:
        for model_type in model_types:
            assert model_type not in _RECURRENT_STATE_DTYPES, f"Duplicate policy for {model_type}"
            _RECURRENT_STATE_DTYPES[model_type] = policy
        for arch in architectures:
            assert arch not in _RECURRENT_STATE_DTYPES_BY_ARCH, f"Duplicate policy for {arch}"
            _RECURRENT_STATE_DTYPES_BY_ARCH[arch] = policy
        return policy

    return register


def get_recurrent_state_dtype_policy(pretrained_config: Any) -> RecurrentStateDtypePolicy | None:
    """Find a family's policy before selecting a deployment target."""
    model_type = getattr(pretrained_config, "model_type", None)
    if model_type:
        registered_routes()
        return _RECURRENT_STATE_DTYPES.get(model_type)
    architectures = getattr(pretrained_config, "architectures", None)
    if not architectures:
        return None
    registered_routes()
    return _RECURRENT_STATE_DTYPES_BY_ARCH.get(architectures[0])


_RECURRENT_KV_CACHE_MANAGERS: Dict[str, Callable[..., type]] = {}


def recurrent_kv_cache_managers(
    *architectures: str,
) -> Callable[[Callable[[Any], type]], Callable[[Any], type]]:
    """Declare a V2 recurrent cache manager without selecting a device-specific target.

    A family without a built-in model provides ``fn(config) -> type`` beside
    its recurrent-state declaration in ``routing.py``.
    """

    def register(fn: Callable[[Any], type]) -> Callable[[Any], type]:
        for arch in architectures:
            assert arch not in _RECURRENT_KV_CACHE_MANAGERS, (
                f"{arch} already declares a recurrent KV cache manager"
            )
            _RECURRENT_KV_CACHE_MANAGERS[arch] = fn
        return fn

    return register


def modeling_v2_recurrent_kv_cache_manager_cls(pretrained_config: Any) -> Optional[type]:
    """Return the family-declared manager, or ``None`` if no family declares one."""
    architectures = getattr(pretrained_config, "architectures", None) or []
    if not architectures:
        return None
    registered_routes()
    declare = _RECURRENT_KV_CACHE_MANAGERS.get(architectures[0])
    return declare(pretrained_config) if declare is not None else None


#: Turns the step contract check on. Off by default, so a served engine runs
#: the forward and nothing else: the checks describe facts fixed at engine
#: construction, and a check that can only ever hold is a check whose failure
#: mode is its own bug taking down a working deployment.
#:
#: Beam additionally enables checkpoint digests, per-layer metadata rechecks and per-step
#: routing agreement (device-to-host copies, hashing and collectives). Keep it off for
#: performance measurements; all Beam ranks must use the same setting.
#:
#: An environment variable while modeling_v2 is experimental. It must reach all ranks,
#: so a test passes it through
#: ``env_overrides``. When this stops being experimental it belongs in the
#: LLM args, where a caller can set it per engine rather than per process.
MODELING_V2_VALIDATE_ENV = "TRTLLM_MODELING_V2_VALIDATE"


def step_contract_enabled() -> bool:
    """Whether contract diagnostics are enabled (Beam also checks every step).

    Read once per model instance at construction rather than per forward: the
    answer cannot change within a process, and the forward is the hot path.
    """
    return os.environ.get(MODELING_V2_VALIDATE_ENV, "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


class ModelingV2Mode(str, enum.Enum):
    """What to do when a deployment reaches the modeling_v2 resolver."""

    OFF = "off"
    AUTO = "auto"
    REQUIRE = "require"

    @classmethod
    def of(cls, llm_args: "TorchLlmArgs") -> "ModelingV2Mode":
        return cls(llm_args.modeling_v2)


class NoTarget(ValueError):
    """Raised by a family's ``route`` when no target fits, or by a target at construction when the runtime
    the engine arguments set is not the one it is written for.

    The message says, in words, which fact ruled the targets out. Under
    ``auto`` a routing refusal falls back to the built-in implementation when the
    architecture has one. A v2-only architecture reports the refusal to the user.
    Under ``require`` a refusal is always an error.
    """


# Targets a deployment builds only when it sets ``modeling_v2`` itself, filled by ``@disable_v2_by_default``.
_V2_DISABLED_BY_DEFAULT: Set[type] = set()


def disable_v2_by_default(target: type) -> type:
    """Keep the built-in implementation for the deployments ``target`` claims unless ``modeling_v2`` is set.

    Under the default ``modeling_v2`` the resolver declines the decorated
    target and the engine builds the built-in implementation. A deployment that
    sets ``modeling_v2`` to ``auto`` or ``require`` itself gets the target as
    the ``route`` decides.
    """
    _V2_DISABLED_BY_DEFAULT.add(target)
    return target


def _modeling_v2_set_explicitly(llm_args: "TorchLlmArgs") -> bool:
    return "modeling_v2" in llm_args.model_fields_set


def needs_routed_snapshot_validation(config: ModelConfig, llm_args: TorchLlmArgs) -> bool:
    """Keep a requested interval until the worker chooses a target or falls back."""
    kv = llm_args.kv_cache_config
    if (
        kv.use_kv_cache_manager_v2 is not True
        or not kv.enable_block_reuse
        or kv.block_reuse_config.policy != "per_conversation"
        or not kv.mamba_state_config.periodic_snapshot_interval
        or llm_args.modeling_v2 == "off"
        or not _modeling_v2_set_explicitly(llm_args)
    ):
        return False
    registered_routes()
    architectures = getattr(config.pretrained_config, "architectures", None)
    return bool(architectures and architectures[0] in _ROUTED_CONVERSATION_SNAPSHOTS)


# The mode each target class was last resolved under (the loader builds the class right after resolving it).
_RESOLVED_MODES: Dict[type, ModelingV2Mode] = {}


def resolved_mode(target: type) -> ModelingV2Mode:
    """The mode ``modeling_v2_resolve`` returned ``target`` under; ``auto`` for a class built without it.

    A target reads it at construction: under ``require`` its in-target dispatch
    raises where it would otherwise fall back to a built-in path inside the
    shapes it claims.
    """
    return _RESOLVED_MODES.get(target, ModelingV2Mode.AUTO)


def tp_reaches_across_nodes(mapping) -> bool:
    """Whether an attention-TP allreduce over ``mapping`` can reach every rank
    through the workspaces the default targets build.

    Inside one node the IPC workspace (``comm/allreduce``) serves it. Across
    nodes the targets take the MNNVL workspace (``comm/mnnvl_allreduce``), which
    needs one NVLink domain over those nodes, as on GB200 and GB300 trays. This
    is the check the built-in ``AllReduce`` makes before it takes MNNVL. Where it
    fails, the built-in model falls back to NCCL, which the targets do not
    implement, so a routing module refuses and ``auto`` keeps the built-in model.
    Attention DP reduces nothing in its norm slots, and its allgather and
    reduce-scatter run over NCCL.
    """
    if mapping.enable_attention_dp or mapping.tp_size == 1 or not mapping.is_multi_node():
        return True
    import torch

    from tensorrt_llm._torch.distributed.ops import MNNVLAllReduce

    # bf16 is the activation dtype of both default targets.
    return MNNVLAllReduce.is_mnnvl(mapping, torch.bfloat16)


def _device_compute_capability() -> Tuple[int, int]:
    import torch

    assert torch.cuda.is_available(), (
        "modeling_v2 routes on the compute capability of the device it will run on; "
        "no CUDA device is visible"
    )
    return torch.cuda.get_device_capability()


def engine_kv_cache_quant_algo(config: "ModelConfig", llm_args: "TorchLlmArgs"):
    """The KV-cache algorithm the engine will run with, which routing runs too early to read.

    The loader resolves the target before `validate_and_set_kv_cache_quant`
    applies `kv_cache_config.dtype` to the config, so this applies the same
    rule here: ``auto`` keeps the checkpoint's algorithm, ``fp8`` and
    ``nvfp4`` replace it. Any other dtype comes back as the string given, so a
    route refuses it by name: ``fp8_ds_mla`` is FP8 to the loader but also
    selects a packed sparse-MLA cache layout, and an unknown dtype is one the
    loader raises on later.
    """
    from tensorrt_llm.quantization.mode import QuantAlgo

    dtype = llm_args.kv_cache_config.dtype
    if dtype == "auto":
        algo = config.quant_config.kv_cache_quant_algo
        return None if algo is None else QuantAlgo(algo)
    return {"fp8": QuantAlgo.FP8, "nvfp4": QuantAlgo.NVFP4}.get(dtype, dtype)


#: The wildcard a target lists in ``moe_impls_honored`` / ``draft_moe_impls_honored`` to honor any
#: tactic: ``create_moe`` builds the experts and only that module runs them, so whatever a tactic
#: resolves to is what runs.
ANY_MOE_IMPL = "*"


def _refuse_unhonored_moe_tactics(config: "ModelConfig", target: type, architecture: str) -> None:
    """Raise ``NoTarget`` unless ``target`` honors each MoE tactic the config sets.

    Routes read no tactic, so a target declares the implementation ids it honors:
    ``moe_impls_honored`` for ``moe_config.tactic`` and ``draft_moe_impls_honored`` for
    ``speculative_config.moe_tactic``; :data:`ANY_MOE_IMPL` honors any, undeclared honors none.
    A target whose own kernels read the expert buffers lists only the id whose layout they
    read. A tactic is honored when every implementation it can resolve to (narrowed to the
    formats the target's experts run as on ``architecture``) is listed; otherwise the target
    does not claim the deployment: ``modeling_v2='auto'`` builds the built-in model and
    ``'require'`` fails.
    """
    from tensorrt_llm._torch.model_config import ModelConfig

    # A router that validates each expert format can declare it on the target.
    # Do not mix the embedded draft's formats into the trunk's tactic query.
    moe_tactic = config.moe_tactic
    if moe_tactic is not None:
        trunk_quant = getattr(target, "moe_expert_quant", None)
        _refuse_unhonored_moe_tactic(
            "moe_config.tactic",
            moe_tactic,
            {trunk_quant}
            if trunk_quant is not None
            else ModelConfig._declared_moe_quants(
                config.quant_config, config.quant_config_dict, architecture=architecture
            ),
            target,
            getattr(target, "moe_impls_honored", frozenset()),
            "its experts",
        )
    draft_moe_tactic = getattr(getattr(config, "spec_config", None), "moe_tactic", None)
    if draft_moe_tactic is not None:
        draft_quant = getattr(target, "draft_moe_expert_quant", None)
        _refuse_unhonored_moe_tactic(
            "speculative_config.moe_tactic",
            draft_moe_tactic,
            {draft_quant} if draft_quant is not None else None,
            target,
            getattr(target, "draft_moe_impls_honored", frozenset()),
            "its draft's experts",
        )


def _refuse_unhonored_moe_tactic(
    field: str,
    tactic: str,
    quants: set[str] | None,
    target: type,
    honored: frozenset[str],
    experts: str,
) -> None:
    """Raise ``NoTarget`` unless every implementation ``tactic`` can resolve to is in ``honored``.

    Args:
        field: The option ``tactic`` was set by, as the refusal names it.
        tactic: The MoE tactic.
        quants: The experts' formats, spelled as MoE identities spell them; the tactic's
            matches of these formats count, or all of them when none is. ``None`` counts all.
        target: The target class, as the refusal names it.
        honored: The implementation ids ``target`` honors for ``tactic``.
        experts: The experts ``tactic`` selects, as the refusal names them.
    """
    if ANY_MOE_IMPL in honored:
        return
    if not honored:
        raise NoTarget(
            f"{field}={tactic!r} pins a MoE implementation, and {target.__name__} "
            f"honors no MoE tactic for {experts}"
        )
    from tensorrt_llm._torch.moe.fused_moe.moe_resolution import moe_impl_request

    request = moe_impl_request(tactic=tactic)
    impls = request.impls
    if quants is not None:
        impls = request.narrowed_to(quants).impls or impls
    impl_ids = [
        impl_cls.descriptor.impl_id
        if getattr(impl_cls, "descriptor", None) is not None
        else impl_cls.__name__
        for impl_cls in impls
    ]
    if impl_ids and set(impl_ids) <= honored:
        return
    raise NoTarget(
        f"{field}={tactic!r} pins a MoE implementation, and {target.__name__} runs "
        f"{experts} only as {', '.join(sorted(honored))}; the tactic can resolve to "
        f"{', '.join(impl_ids)}"
    )


def require_checkpoint_router(llm_args: TorchLlmArgs) -> None:
    """Decline a router override for a target that only runs the checkpoint router."""
    name = "ENABLE_PERFECT_ROUTER"
    overrides = getattr(llm_args, "env_overrides", None) or {}
    value = str(overrides[name]) if name in overrides else os.environ.get(name)
    if value in ("1", "expert_ids"):
        raise NoTarget(f"The target requires the checkpoint router, got {name}={value!r}")


def moe_eplb_mode(config: "ModelConfig") -> Optional[str]:
    """The EPLB mode the engine runs this deployment with, for a route to gate layouts on.

    ``static``, ``online``, ``per_layer_dynamic`` or ``adaptive`` (see ``moe_load_balancer_mode``),
    or None when the engine creates no MoE load balancer. Which modes a target
    implements is not a route's check: the target declares them with
    ``@MoeLoadBalancer.supported`` (``_features``).
    """
    from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import moe_load_balancer_mode

    return moe_load_balancer_mode(config, config.mapping)


def _check_encoder_features(config: "ModelConfig", target: type) -> None:
    """Match the requested multimodal features to the routed encoder declarations."""
    from ..models.modeling_multimodal_mixin import MultimodalModelMixin
    from .multimodal import MultimodalModelForCausalLM

    is_composite = issubclass(target, MultimodalModelForCausalLM)
    if (
        not is_composite and not issubclass(target, MultimodalModelMixin)
    ) or config.mm_encoder_only:
        return
    mm_config = config.multimodal_config
    if mm_config is None:
        return
    if (
        mm_config.encoder_data_parallel_size is not None
        and not target.supports_mm_encoder_data_parallel
    ):
        raise NoTarget(f"{target.__name__} does not support encoder_data_parallel_size")
    if config.disable_mm_encoder:
        return
    if mm_config.encoder_cuda_graph:
        supported_modalities = (
            {
                getattr(spec.cls, "encoder_cuda_graph_modality", None)
                for name, spec in target.mm_encoder_specs.items()
                if getattr(config.pretrained_config, f"{name}_config", config.pretrained_config)
                is not None
            }
            if is_composite
            else {getattr(target, "encoder_cuda_graph_modality", None)}
        )
        unsupported = mm_config.encoder_cuda_graph.keys() - supported_modalities
        if unsupported:
            raise NoTarget(
                f"{target.__name__} does not support encoder_cuda_graph for {sorted(unsupported)}"
            )
    if mm_config.encoder_attention_backend:
        from ..model_config import _validate_encoder_attention_backend_support

        try:
            _validate_encoder_attention_backend_support(target, mm_config)
        except ValueError as error:
            raise NoTarget(str(error)) from error
    if mm_config.vision_gpu_normalize and not target.supports_vision_gpu_normalize:
        raise NoTarget(f"{target.__name__} does not support multimodal_config.vision_gpu_normalize")
    if mm_config.encoder_side_stream_max_ahead > 0:
        missing_device_paths = (
            any(
                getattr(spec.cls, "multimodal_data_device_paths", None) is None
                for spec in target.mm_encoder_specs.values()
            )
            if is_composite
            else getattr(target, "multimodal_data_device_paths", None) is None
        )
        if missing_device_paths:
            raise NoTarget(
                "multimodal_config.encoder_side_stream_max_ahead="
                f"{mm_config.encoder_side_stream_max_ahead}; {target.__name__} has an encoder without "
                "multimodal_data_device_paths for side-stream prefetch"
            )


def modeling_v2_resolve(config: "ModelConfig", llm_args: "TorchLlmArgs") -> Optional[type]:
    """Decide which modeling_v2 target, if any, this deployment builds.

    Returns the target class, or None when ``llm_args.modeling_v2`` is ``off``.
    In ``auto``, a missing route or a route refusal falls back to the built-in
    implementation. This includes an :class:`AdvancedFeature` (such as an EPLB
    mode or prefill CUDA graph setting) that an innermost step target of the
    returned class does not serve with ``warning_if_not_support=False``. For an
    architecture without a built-in fallback, ``auto`` raises ``NoTarget``. In
    ``require``, these refusals raise ``ValueError``. A ``@disable_v2_by_default``
    target also falls back when ``modeling_v2`` was left at its default, before
    any check of the target.
    It raises ``ValueError`` in every mode when the deployment turns on a basic
    feature that an innermost step target declares it does not serve, and warns
    when an unserved advanced feature has ``warning_if_not_support=True``.
    """
    mode = ModelingV2Mode.of(llm_args)
    if mode is ModelingV2Mode.OFF:
        return None

    pretrained_config = config.pretrained_config
    if not getattr(pretrained_config, "architectures", None):
        return None
    arch = pretrained_config.architectures[0]
    check_features = _CHECK_FEATURES.get()
    warnings: List[str] = []

    try:
        route = registered_routes().get(arch)
        if route is None:
            known = ", ".join(sorted(registered_routes())) or "(none)"
            raise NoTarget(f"no route for this architecture; routed architectures: {known}")
        target = route(config, llm_args, _device_compute_capability())
        if target in _V2_DISABLED_BY_DEFAULT and not _modeling_v2_set_explicitly(llm_args):
            logger.info(
                f"modeling_v2: {target.__name__} fits {arch!r} but is built only when modeling_v2 "
                "is set; using the built-in implementation"
            )
            return None
        if target is not None:
            _refuse_unhonored_moe_tactics(config, target, arch)
            _check_encoder_features(config, target)
            if check_features:
                unserved = BasicFeature.gaps(target, config, llm_args)
                if unserved:
                    raise ValueError(
                        f"modeling_v2: {arch!r} routes to {target.__name__}, but {'; '.join(unserved)}"
                    )
                refusals, warnings = AdvancedFeature.partition_gaps(target, config, llm_args)
                if refusals:
                    raise NoTarget("; ".join(refusals))
    except NoTarget as why:
        if mode is ModelingV2Mode.REQUIRE:
            raise ValueError(f"modeling_v2='require', but no target fits {arch!r}: {why}") from None
        if arch in _V2_ONLY_ARCHITECTURES:
            raise NoTarget(
                f"{arch!r} has no built-in fallback, and no modeling_v2 target matches this deployment: {why}"
            ) from None
        from ..models.modeling_auto import AutoModelForCausalLM

        if AutoModelForCausalLM._resolve_class(config) is None:
            logger.warning(
                f"modeling_v2: no target fits {arch!r} ({why}); "
                "no built-in implementation is available as a fallback"
            )
        else:
            logger.info(
                f"modeling_v2: no target fits {arch!r} ({why}); using the built-in implementation"
            )
        return None
    if target is not None:
        _RESOLVED_MODES[target] = mode
        for why in warnings:
            logger.warning(f"modeling_v2: {why}; building it anyway")
    return target


def _qualified(target: Optional[type]) -> Optional[str]:
    return None if target is None else f"{target.__module__}.{target.__qualname__}"


def modeling_v2_resolve_on_all_ranks(
    config: "ModelConfig", llm_args: "TorchLlmArgs"
) -> Optional[type]:
    """:func:`modeling_v2_resolve`, agreed by every rank of the engine.

    Each rank routes on its own facts -- its device, and whether this
    installation built the target's native code -- so one rank can land on the
    built-in model while its peers build the target, and the first collective
    then hangs instead of failing. Every rank therefore reports its outcome, and
    all of them raise unless the outcomes agree. A rank's error is reported
    after the exchange, not before, so its peers are never left waiting in it.

    ``off`` returns before any exchange: nothing in this package runs then.
    """
    if ModelingV2Mode.of(llm_args) is ModelingV2Mode.OFF:
        return None

    target = error = None
    decision = None
    try:
        target = modeling_v2_resolve(config, llm_args)
        decision = _qualified(target)
        # Model-specific collective choices must agree before any rank can
        # enter a conditional weight exchange. A local failure is reported in
        # the same unconditional gather as a route failure.
        policy = getattr(target, "collective_policy", None)
        if policy is not None:
            decision = f"{decision} {policy(config)!r}"
    except Exception as caught:  # noqa: BLE001 -- re-raised below, after every rank has reported
        error = caught
    mapping = config.mapping
    _agree_on_target(mapping, decision, error)
    if target is not None and mapping.rank == 0:
        logger.warning(
            f"modeling_v2: building {_qualified(target)} on all {mapping.world_size} rank(s)"
        )
    return target


def report_config_error(mapping: Mapping, llm_args: TorchLlmArgs, error: Exception) -> None:
    """Join the pending resolution even if reading this rank's config failed first."""
    if ModelingV2Mode.of(llm_args) is not ModelingV2Mode.OFF:
        _agree_on_target(mapping, None, error)


def _agree_on_target(mapping: Mapping, decision: str | None, error: Exception | None) -> None:
    outcome = (decision, None if error is None else f"{type(error).__name__}: {error}")

    outcomes = [outcome]
    if mapping.world_size > 1:
        from tensorrt_llm._torch.distributed.communicator import Distributed

        outcomes = Distributed.get(mapping).allgather(outcome)

    if error is not None:
        raise error
    failed = {rank: why for rank, (_, why) in enumerate(outcomes) if why is not None}
    if failed:
        detail = "; ".join(f"rank {rank}: {why}" for rank, why in sorted(failed.items()))
        raise RuntimeError(f"modeling_v2: other ranks failed to resolve a target ({detail})")
    if len({built for built, _ in outcomes}) > 1:
        detail = "; ".join(
            f"rank {rank}: {built or 'built-in'}" for rank, (built, _) in enumerate(outcomes)
        )
        raise RuntimeError(
            f"modeling_v2: ranks disagree on the implementation to build ({detail}); "
            "every rank has to run the same code"
        )

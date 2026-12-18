# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Engine features and the step targets that serve them.

A deployment's model core dispatches each step to one of its step targets
(``_select_target``): steps containing context tokens go to ``PrefillTarget``,
and generation-only steps go to ``DecodeTarget``. A deployment class whose steps
are split across separate step targets lists them in ``step_targets``; otherwise,
the deployment class acts as its own single step target.

All feature annotations belong on the innermost target classes (each class in
``step_targets``, or the deployment class itself when ``step_targets`` is not
set). Decorating a deployment class that defines ``step_targets`` raises
``TypeError``.

Features fall into two kinds, determining how ``modeling_v2_resolve`` acts when
any innermost step target does not serve an enabled feature:

- :class:`BasicFeature`: assumed supported by every step target unless it opts
  out with ``@Feature.unsupported(when=...)``. An unserved basic feature raises
  ``ValueError`` in every mode.
- :class:`AdvancedFeature`: deny-by-default; a step target serves it only when
  decorated with ``@Feature.supported(when=..., warning_if_not_support=...)``.
  When a step target does not serve it and ``warning_if_not_support`` resolves
  to ``False`` (the default), the target is declined with ``NoTarget`` (``auto``
  falls back to a built-in implementation if one exists, or fails when none
  does; ``require`` raises ``ValueError``). When ``warning_if_not_support`` is
  ``True`` (either on the feature class or on the decorator), the target is
  built anyway with a one-time warning.

Choosing between step targets based on an active feature is the model core's
responsibility inside ``_select_target`` via ``Feature.from_args``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, ClassVar, Dict, List, Optional, Set, Tuple, Type

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend, TorchLlmArgs

# Every class decorated by ``@Feature.unsupported`` or ``@Feature.supported``.
_DECORATED_TARGETS: Set[type] = set()


def _reject_outer_declaration(target: type) -> None:
    if getattr(target, "step_targets", None):
        raise TypeError(
            f"{target.__name__} defines step_targets; place feature decorators on its "
            "innermost step targets instead of the deployment class itself"
        )


def step_targets(deployment: type) -> Tuple[type, ...]:
    """The innermost step targets that run the steps of ``deployment``."""
    targets = getattr(deployment, "step_targets", None)
    if targets:
        if deployment in _DECORATED_TARGETS:
            _reject_outer_declaration(deployment)
        return tuple(targets)
    return (deployment,)


class Feature:
    """An engine feature; subclass :class:`BasicFeature` or :class:`AdvancedFeature`."""

    # step target class -> declaration entry; one dict per feature class.
    _declared: ClassVar[Dict[type, object]]
    # The features of each kind, filled as each is defined.
    _features: ClassVar[List[Type["Feature"]]]

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._declared = {}
        if Feature in cls.__bases__:
            cls._features = []
        else:
            cls._features.append(cls)

    @classmethod
    def from_args(
        cls, model_config: "ModelConfig", llm_args: "TorchLlmArgs"
    ) -> Optional["Feature"]:
        """The feature as this deployment sets it, or None when the deployment leaves it off."""
        raise NotImplementedError

    @classmethod
    def from_deployment(
        cls, deployment: type, model_config: "ModelConfig", llm_args: "TorchLlmArgs"
    ) -> Optional["Feature"]:
        """The feature as evaluated for ``deployment``, defaulting to :meth:`from_args`."""
        return cls.from_args(model_config, llm_args)

    @classmethod
    def _find_declaration(cls, target: type):
        for base in target.__mro__:
            if base in cls._declared:
                return True, cls._declared[base]
        return False, None

    @classmethod
    def _serves(cls, target: type, feature: "Feature") -> bool:
        raise NotImplementedError

    @classmethod
    def _gap_message(cls, deployment: type, target: type, feature: "Feature") -> str:
        name = deployment.__name__
        if target is not deployment:
            name = f"{name}'s {target.__name__}"
        return f"{name} does not support {feature}"

    @classmethod
    def gap(
        cls, deployment: type, model_config: "ModelConfig", llm_args: "TorchLlmArgs"
    ) -> Optional[str]:
        """Which step target of ``deployment`` does not serve this feature as set, or None."""
        targets = step_targets(deployment)
        feature = cls.from_deployment(deployment, model_config, llm_args)
        if feature is None:
            return None
        for target in targets:
            if not cls._serves(target, feature):
                return cls._gap_message(deployment, target, feature)
        return None

    @classmethod
    def gaps(
        cls, deployment: type, model_config: "ModelConfig", llm_args: "TorchLlmArgs"
    ) -> List[str]:
        """:meth:`gap` of every feature of this kind that ``deployment`` does not serve."""
        step_targets(deployment)
        return [
            why
            for feature in cls._features
            if (why := feature.gap(deployment, model_config, llm_args))
        ]


class BasicFeature(Feature):
    """A feature every step target serves unless it declares that it does not."""

    _declared: ClassVar[Dict[type, Optional[Callable[["Feature"], bool]]]]

    @classmethod
    def unsupported(cls, when: Optional[Callable[["Feature"], bool]] = None):
        """Declare that the decorated step target does not serve this feature, where ``when`` holds if given."""

        def declare(target: type) -> type:
            _reject_outer_declaration(target)
            _DECORATED_TARGETS.add(target)
            cls._declared[target] = when
            return target

        return declare

    @classmethod
    def _serves(cls, target: type, feature: Feature) -> bool:
        found, when = cls._find_declaration(target)
        if not found:
            return True
        return not (when is None or when(feature))


class AdvancedFeature(Feature):
    """A feature a step target serves only once it declares ``@Feature.supported(...)``."""

    #: Whether an unserved gap emits a warning instead of refusing with ``NoTarget``.
    warning_if_not_support: ClassVar[bool] = False
    _declared: ClassVar[Dict[type, Tuple[Optional[Callable[["Feature"], bool]], Optional[bool]]]]

    @classmethod
    def supported(
        cls,
        when: Optional[Callable[["Feature"], bool]] = None,
        *,
        warning_if_not_support: Optional[bool] = None,
    ):
        """Declare that the decorated step target serves this feature, where ``when`` holds if given.

        When ``warning_if_not_support`` is given, it overrides the feature class's
        ``warning_if_not_support`` for this step target if ``when`` does not hold.
        """

        def declare(target: type) -> type:
            _reject_outer_declaration(target)
            _DECORATED_TARGETS.add(target)
            cls._declared[target] = (when, warning_if_not_support)
            return target

        return declare

    @classmethod
    def _assess(cls, target: type, feature: Feature) -> Optional[bool]:
        """Return ``None`` if served, else ``warn_only`` (``True`` to warn, ``False`` to refuse)."""
        found, entry = cls._find_declaration(target)
        if not found:
            return cls.warning_if_not_support
        when, target_warn = entry
        if when is None or when(feature):
            return None
        return cls.warning_if_not_support if target_warn is None else target_warn

    @classmethod
    def _serves(cls, target: type, feature: Feature) -> bool:
        return cls._assess(target, feature) is None

    @classmethod
    def partition_gaps(
        cls, deployment: type, model_config: "ModelConfig", llm_args: "TorchLlmArgs"
    ) -> Tuple[List[str], List[str]]:
        """Return ``(refusals, warnings)`` for enabled advanced features that ``deployment`` does not serve."""
        targets = step_targets(deployment)
        refusals: List[str] = []
        warnings: List[str] = []
        for feature_cls in cls._features:
            feature = feature_cls.from_deployment(deployment, model_config, llm_args)
            if feature is None:
                continue
            refusal: Optional[str] = None
            warning: Optional[str] = None
            for target in targets:
                warn_only = feature_cls._assess(target, feature)
                if warn_only is None:
                    continue
                why = feature_cls._gap_message(deployment, target, feature)
                if warn_only:
                    if warning is None:
                        warning = why
                elif refusal is None:
                    refusal = why
            if refusal is not None:
                refusals.append(refusal)
            elif warning is not None:
                warnings.append(warning)
        return refusals, warnings


@dataclass(frozen=True)
class DecodeCudaGraph(BasicFeature):
    """The decode CUDA graph (``cuda_graph_config`` set)."""

    @classmethod
    def from_args(cls, model_config, llm_args) -> Optional["DecodeCudaGraph"]:
        return None if llm_args.cuda_graph_config is None else cls()

    def __str__(self) -> str:
        return "the decode CUDA graph (cuda_graph_config)"


@dataclass(frozen=True)
class ChunkedPrefill(BasicFeature):
    """Chunked prefill (``enable_chunked_prefill``)."""

    @classmethod
    def from_args(cls, model_config, llm_args) -> Optional["ChunkedPrefill"]:
        return cls() if llm_args.enable_chunked_prefill else None

    def __str__(self) -> str:
        return "enable_chunked_prefill"


@dataclass(frozen=True)
class OverlapScheduler(BasicFeature):
    """The overlap scheduler (``disable_overlap_scheduler`` unset)."""

    @classmethod
    def from_args(cls, model_config, llm_args) -> Optional["OverlapScheduler"]:
        return None if llm_args.disable_overlap_scheduler else cls()

    def __str__(self) -> str:
        return "the overlap scheduler (disable_overlap_scheduler=False)"


@dataclass(frozen=True)
class KvCacheBlockReuse(BasicFeature):
    """KV cache block reuse (``kv_cache_config.enable_block_reuse``)."""

    @classmethod
    def from_args(cls, model_config, llm_args) -> Optional["KvCacheBlockReuse"]:
        return cls() if llm_args.kv_cache_config.enable_block_reuse else None

    def __str__(self) -> str:
        return "kv_cache_config.enable_block_reuse"


@dataclass(frozen=True)
class MoeLoadBalancer(AdvancedFeature):
    """Expert load balancing (EPLB) in the mode the engine runs it (``moe_eplb_mode``).

    The loader creates the load balancer around whichever class it builds
    (``maybe_create_moe_load_balancer``). A target takes part only by registering its MoE
    layers with it, so one that does not would run an EPLB deployment on fixed expert
    windows: no replicas under static EPLB and no layer to update under online EPLB.
    """

    #: ``static``, ``online``, ``per_layer_dynamic`` or ``adaptive``.
    mode: str
    moe_ep_size: int

    @classmethod
    def from_args(cls, model_config, llm_args) -> Optional["MoeLoadBalancer"]:
        from ._router_index import moe_eplb_mode

        mode = moe_eplb_mode(model_config)
        return None if mode is None else cls(mode, model_config.mapping.moe_ep_size)

    def __str__(self) -> str:
        return f"{self.mode} EPLB (moe_config.load_balancer at moe_ep_size={self.moe_ep_size})"


# The catalog op consumes routes that the model produces. Other MoE paths can
# still use the built-in scheduler's capture and router hooks.
def _uses_catalog_megamoe(deployment: type) -> bool:
    return getattr(deployment, "uses_catalog_megamoe", False)


@dataclass(frozen=True)
class ReturnRoutedExperts(AdvancedFeature):
    """Router Replay needs the logical expert IDs before the model packs the routes."""

    @classmethod
    def from_args(cls, model_config, llm_args) -> Optional["ReturnRoutedExperts"]:
        return cls() if llm_args.enable_return_routed_experts else None

    @classmethod
    def from_deployment(
        cls, deployment: type, model_config, llm_args
    ) -> Optional["ReturnRoutedExperts"]:
        return cls.from_args(model_config, llm_args) if _uses_catalog_megamoe(deployment) else None

    def __str__(self) -> str:
        return "enable_return_routed_experts (Router Replay)"


@dataclass(frozen=True)
class PerfectRouter(AdvancedFeature):
    """Replace router logits or expert IDs on the workers."""

    mode: str

    @classmethod
    def from_args(cls, model_config, llm_args) -> Optional["PerfectRouter"]:
        name = "ENABLE_PERFECT_ROUTER"
        overrides = llm_args.env_overrides or {}
        value = str(overrides[name]) if name in overrides else os.environ.get(name)
        return cls(value) if value in ("1", "expert_ids") else None

    @classmethod
    def from_deployment(cls, deployment: type, model_config, llm_args) -> Optional["PerfectRouter"]:
        return cls.from_args(model_config, llm_args) if _uses_catalog_megamoe(deployment) else None

    def __str__(self) -> str:
        return f"ENABLE_PERFECT_ROUTER={self.mode!r}"


@dataclass(frozen=True)
class SleepWithMegaMoe(AdvancedFeature):
    """Sleep and wakeup must preserve the symmetric workspace across ranks."""

    @classmethod
    def from_args(cls, model_config, llm_args) -> Optional["SleepWithMegaMoe"]:
        return cls() if llm_args.sleep_config is not None else None

    @classmethod
    def from_deployment(
        cls, deployment: type, model_config, llm_args
    ) -> Optional["SleepWithMegaMoe"]:
        if not _uses_catalog_megamoe(deployment):
            return None
        feature = cls.from_args(model_config, llm_args)
        uses_workspace = getattr(deployment, "uses_megamoe_workspace", None)
        if feature is not None and uses_workspace is not None and not uses_workspace(model_config):
            return None
        return feature

    def __str__(self) -> str:
        from tensorrt_llm._torch.moe.core.mega_moe.workspace import SymmWorkspace

        return f"sleep_config: {SymmWorkspace.CHECKPOINT_BLOCKED_REASON}"


@dataclass(frozen=True)
class PrefillCudaGraph(AdvancedFeature):
    """A prefill CUDA graph (``prefill_cuda_graph_backend`` other than ``disabled``).

    The engine captures and replays it for steps with context rows only, but ``piecewise``
    builds it from a torch.compile of the model, which also runs the steps without context
    rows unless ``torch_compile_config.compile_only_piecewise_graphs`` or
    ``use_fx_for_pcg_fallback=False`` limits it to the graphed prefill steps.
    """

    backend: "PrefillCudaGraphBackend"
    attention_dp: bool
    #: Whether the torch.compile that ``piecewise`` needs also runs the decode steps.
    compiles_decode: bool

    @classmethod
    def from_args(cls, model_config, llm_args) -> Optional["PrefillCudaGraph"]:
        backend = llm_args.prefill_cuda_graph_backend
        if backend == "disabled":
            return None
        compile_config = llm_args.torch_compile_config
        compiles_decode = backend == "piecewise" and not (
            compile_config is not None and compile_config.compile_only_piecewise_graphs
        )
        return cls(backend, model_config.mapping.enable_attention_dp, compiles_decode)

    @classmethod
    def from_deployment(
        cls, deployment: type, model_config, llm_args
    ) -> Optional["PrefillCudaGraph"]:
        feature = cls.from_args(model_config, llm_args)
        if feature is None or getattr(deployment, "use_fx_for_pcg_fallback", True):
            return feature
        return cls(feature.backend, feature.attention_dp, False)

    def __str__(self) -> str:
        words = f"prefill_cuda_graph_backend='{self.backend.value}'"
        return f"{words} with attention DP" if self.attention_dp else words

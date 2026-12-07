# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Engine features and the step targets that serve them.

A deployment's model core dispatches each step to one of its step targets
(``_select_target``): steps containing context tokens go to ``PrefillTarget``,
and generation-only steps go to ``DecodeTarget``. A deployment class whose step
targets declare feature support lists them in ``step_targets``; otherwise, the
deployment class acts as its own single step target.

Each feature is represented by a class whose :meth:`Feature.from_args` method
extracts the relevant engine settings into an instance (or returns ``None``
when the feature is disabled). A step target declares support—or lack of it—via
the feature's class decorator, optionally taking a ``when(feature)`` predicate
to restrict the declaration to specific settings. A step target serves a feature
whenever it executes correctly with that feature enabled, including when the
feature does not affect its steps (for example, ``DecodeTarget`` serves a
breakable prefill CUDA graph, which only captures steps with context rows).

Features fall into three kinds, determining how ``modeling_v2_resolve`` acts
when any step target does not serve an enabled feature:

- :class:`BasicFeature`: assumed supported by every step target unless it
  opts out with ``@Feature.unsupported(when=...)``. An unserved basic feature
  raises ``ValueError`` in every mode.
- :class:`AdvancedFunctionalFeature`: deny-by-default; a step target serves
  it only when decorated with ``@Feature.supported(when=...)``. Otherwise, the
  target is declined with ``NoTarget`` (``auto`` falls back to a built-in
  implementation if one exists, or fails when none does; ``require`` raises
  ``ValueError``).
- :class:`AdvancedPerfFeature`: also requires ``@Feature.supported(when=...)``
  to claim support, but an undeclared target is still built with a one-time
  warning instead of being declined.

Choosing between step targets based on an active feature is the model core's
responsibility inside ``_select_target`` via ``Feature.from_args``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, ClassVar, Dict, List, Optional, Tuple, Type

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend, TorchLlmArgs


def step_targets(deployment: type) -> Tuple[type, ...]:
    """The step targets that run the steps of ``deployment``."""
    return getattr(deployment, "step_targets", None) or (deployment,)


class Feature:
    """An engine feature; subclass one of its three kinds, not this class."""

    # step target class -> its ``when``, or None for every setting; one dict per feature class.
    _declared: ClassVar[Dict[type, Optional[Callable[["Feature"], bool]]]]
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
    def _declare(cls, when: Optional[Callable[["Feature"], bool]]):
        def declare(target: type) -> type:
            cls._declared[target] = when
            return target

        return declare

    @classmethod
    def _declares(cls, target: type, feature: "Feature") -> bool:
        if target not in cls._declared:
            return False
        when = cls._declared[target]
        return when is None or when(feature)

    @classmethod
    def _serves(cls, target: type, feature: "Feature") -> bool:
        raise NotImplementedError

    @classmethod
    def gap(
        cls, deployment: type, model_config: "ModelConfig", llm_args: "TorchLlmArgs"
    ) -> Optional[str]:
        """Which step target of ``deployment`` does not serve this feature as set, or None."""
        feature = cls.from_args(model_config, llm_args)
        if feature is None:
            return None
        for target in step_targets(deployment):
            if cls._serves(target, feature):
                continue
            name = deployment.__name__
            if target is not deployment:
                name = f"{name}'s {target.__name__}"
            return f"{name} does not support {feature}"
        return None

    @classmethod
    def gaps(
        cls, deployment: type, model_config: "ModelConfig", llm_args: "TorchLlmArgs"
    ) -> List[str]:
        """:meth:`gap` of every feature of this kind that ``deployment`` does not serve."""
        return [
            why
            for feature in cls._features
            if (why := feature.gap(deployment, model_config, llm_args))
        ]


class BasicFeature(Feature):
    """A feature every step target serves unless it declares that it does not."""

    @classmethod
    def unsupported(cls, when: Optional[Callable[["Feature"], bool]] = None):
        """Declare that the decorated step target does not serve this feature, where ``when`` holds if given."""
        return cls._declare(when)

    @classmethod
    def _serves(cls, target: type, feature: Feature) -> bool:
        return not cls._declares(target, feature)


class AdvancedFunctionalFeature(Feature):
    """A feature that changes what the engine computes; only the step targets that declare it serve it."""

    @classmethod
    def supported(cls, when: Optional[Callable[["Feature"], bool]] = None):
        """Declare that the decorated step target serves this feature, where ``when`` holds if given."""
        return cls._declare(when)

    @classmethod
    def _serves(cls, target: type, feature: Feature) -> bool:
        return cls._declares(target, feature)


class AdvancedPerfFeature(Feature):
    """A feature that only changes how fast the engine runs; only the step targets that declare it serve it."""

    @classmethod
    def supported(cls, when: Optional[Callable[["Feature"], bool]] = None):
        """Declare that the decorated step target serves this feature, where ``when`` holds if given."""
        return cls._declare(when)

    @classmethod
    def _serves(cls, target: type, feature: Feature) -> bool:
        return cls._declares(target, feature)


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
class MoeLoadBalancer(AdvancedFunctionalFeature):
    """Expert load balancing (EPLB) in the mode the engine runs it (``moe_eplb_mode``).

    The loader creates the load balancer around whichever class it builds
    (``maybe_create_moe_load_balancer``). A target takes part only by registering its MoE
    layers with it, so one that does not would run an EPLB deployment on fixed expert
    windows: no replicas under static EPLB and no layer to update under online EPLB.
    """

    #: ``static``, ``online`` or ``per_layer_dynamic``.
    mode: str
    moe_ep_size: int

    @classmethod
    def from_args(cls, model_config, llm_args) -> Optional["MoeLoadBalancer"]:
        from ._router_index import moe_eplb_mode

        mode = moe_eplb_mode(model_config)
        return None if mode is None else cls(mode, model_config.mapping.moe_ep_size)

    def __str__(self) -> str:
        return f"{self.mode} EPLB (moe_config.load_balancer at moe_ep_size={self.moe_ep_size})"


@dataclass(frozen=True)
class PrefillCudaGraph(AdvancedPerfFeature):
    """A prefill CUDA graph (``prefill_cuda_graph_backend`` other than ``disabled``).

    The engine captures and replays it for steps with context rows only, but ``piecewise``
    builds it from a torch.compile of the model, which also runs the steps without context
    rows unless ``torch_compile_config.compile_only_piecewise_graphs`` limits it to the
    graphed ones.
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

    def __str__(self) -> str:
        words = f"prefill_cuda_graph_backend='{self.backend.value}'"
        return f"{words} with attention DP" if self.attention_dp else words

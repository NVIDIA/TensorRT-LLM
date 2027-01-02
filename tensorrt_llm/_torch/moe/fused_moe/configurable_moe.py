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
"""
ConfigurableMoE: Composition-based Configurable MoE Module

This module provides a universal MoE execution flow using composition pattern:
- MoE Backend: Pluggable computation backend (Cutlass, TRTLLMGen, etc.)
- Communication Strategy: Pluggable communication (AllGather, AllToAll, etc.)
- EPLB: Optional load balancing (can be toggled on/off)

Design Principles:
1. Use composition instead of inheritance for flexibility
2. Backend declares its capabilities (separated vs fused routing)
3. ConfigurableMoE adapts flow based on backend capabilities
4. Unified EPLB integration for backends that support it
"""

import copy
import functools
from contextlib import contextmanager
from typing import Any, Callable, Dict, List, Optional, Type, Union

import torch

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.fused_moe.impl_base import MoEImplBase
from tensorrt_llm._torch.moe.fused_moe.impl_contract import (
    MoEDeployment,
    MoEEligibility,
    MoEProblem,
    MoERejectReason,
    PreroutedRouting,
)
from tensorrt_llm._torch.moe.fused_moe.interface import (
    MoE,
    MoESchedulerKind,
    MoEWeightLoadingMode,
    _reject,
)
from tensorrt_llm._torch.moe.fused_moe.routing import BaseMoeRoutingMethod
from tensorrt_llm._torch.pyexecutor.dwdp import get_global_dwdp_manager
from tensorrt_llm._torch.utils import (
    AuxStreamType,
    EventType,
    Fp4QuantizedTensor,
    is_torch_compiling,
)
from tensorrt_llm.logger import logger
from tensorrt_llm.models.modeling_utils import QuantConfig

from .activation import install_activation_params
from .communication import AllGatherReduceScatter, Communication, CommunicationFactory
from .communication.nccl_ep import NcclEP
from .impl_environment import collect_moe_environment
from .moe_scheduler import MoEScheduler, create_moe_scheduler

# Attributes that ConfigurableMoE owns (computed in MoE.__init__ from real
# layer_idx + load balancer) and must be mirrored onto the backend after
# the backend was constructed with layer_idx=None / init_load_balancer=False.
# Adding a new EPLB-derived attribute? Append it here so the sync stays
# in one place and __init__ does not silently drift.
_BACKEND_SYNC_ATTRS = (
    "layer_idx",
    "layer_idx_str",
    "num_slots",
    "layer_load_balancer",
    "repeat_count",
    "repeat_idx",
    "initial_local_expert_ids",
    "initial_global_assignments",
    "slot_start",
    "slot_end",
    "expert_size_per_partition",
    # A dynamic-EP layer's static partition, else None (``_maybe_dynamic_expert_parallel_layout``).
    "dynamic_ep",
)

# 4: a dynamic-EP rank holds twice its static routed weights, at most a quarter of the bank.
_DYNAMIC_EP_MIN_MOE_TP = 4


def _dwdp_ineligibility(moe: "ConfigurableMoE") -> Optional[str]:
    """Why DWDP cannot manage ``moe``'s layer, or None when it can.

    DWDP is supported only by CuteDSL backends, and only with NVFP4
    quantization. A locality-domain backend is left out: DWDP rebinds the
    backend parameters, which would strand the localized weight shards. Not
    managing such a layer is the correct outcome, not an error.
    """
    backend = moe.backend
    if not backend.capabilities.supports_dwdp:
        return f"{type(backend).__name__} does not support DWDP"
    if backend.uses_locality_domain:
        return "its backend uses locality domains, whose weight shards DWDP cannot rebind"
    quant_config = getattr(backend, "quant_config", None)
    if quant_config is None:
        quant_config = getattr(moe.model_config, "quant_config", None)
    quant_mode = getattr(quant_config, "layer_quant_mode", None)
    if quant_mode is None or not hasattr(quant_mode, "has_nvfp4") or not quant_mode.has_nvfp4():
        return "it is not NVFP4-quantized"
    return None


def _runs_under_dwdp(moe: "ConfigurableMoE") -> bool:
    """Whether ``moe`` runs under a DWDP mapping, whose ``moe_tp_size`` and ``moe_ep_size`` are 1.

    A layer DWDP manages fetches the experts it does not store, and any other layer stores them
    all, so every rank computes only its own tokens and no layer exchanges any.
    """
    return moe.enable_dwdp or getattr(moe.model_config.mapping, "dwdp_enabled", False)


class ConfigurableMoE(MoE):
    # ConfigurableMoE is a thin wrapper that dispatches to a concrete backend
    # (CuteDslFusedMoE / CutlassFusedMoE / ...). ``MoE.__init__`` ->
    # ``_init_load_balancer`` runs before the backend exists, so the wrapper
    # cannot answer for it there and passes its own gate. The real check runs in
    # ``_reject_non_divisible_ep_backend()`` once the backend class is known.
    # Do not treat this ``True`` as "the wrapper supports it": nothing else
    # checks, because the backend is built with ``init_load_balancer=False``.
    _supports_non_divisible_ep: bool = True
    supports_routing_aux: bool = True
    """
    Configurable MoE layer using composition pattern with automatic configuration

    This class orchestrates the MoE execution flow by composing:
    - moe_backend: Existing FusedMoE implementation used as a pluggable backend.
                   Currently supported backends (see
                   ``moe_resolution.IMPL_PRIORITY``):
                   CutlassFusedMoE, TRTLLMGenFusedMoE, DeepGemmFusedMoE,
                   CuteDslFusedMoE, DenseGEMMFusedMoE, MegaMoEDeepGemm.
                   Note: Current FusedMoE implementations are used as backends (transitional).
                         Future will have dedicated MoEBackend interface.
    - Communication: Handles distributed communication (auto-selected)
    - EPLB (optional): Handles expert parallel load balancing (auto-detected)

    Args:
        routing_method: Routing method for token-to-expert assignment
        num_experts: Total number of experts
        hidden_size: Hidden dimension size
        intermediate_size: Intermediate dimension size
        dtype: Data type for weight
        reduce_results: Whether to reduce results
        model_config: Model configuration
        aux_stream_dict: Auxiliary CUDA streams for overlap
        weight_loading_mode: Weight loading mode
        layer_idx: Layer index
        accepts_global_routed_output: Under attention TP with
            ``reduce_results=False``, take a ``FUSED_COMM`` backend's globally
            combined output on every rank instead of a rank partial. Only for
            callers that skip the routed all-reduce for such backends.
        **kwargs: Additional arguments
            - tune_max_num_tokens: Max tokens for profiling (passed to backend)
            - Other backend-specific arguments

    Key Attributes:
        - backend: MoE computation backend (auto-created attribute)
        - comm: Communication strategy (auto-created attribute, can be None)
        - layer_load_balancer: EPLB instance (auto-detected, optional)

    Auto-Detection:
        - EPLB: Enabled if get_moe_load_balancer() is not None
        - Backend: Resolved from ``model_config.moe_backend`` by
                   ``moe_resolution.resolve_moe_impl``, which degrades to the
                   CUTLASS leaf for the layer's format when the requested
                   backend cannot serve the layer and records the reason in
                   the returned report.
                   ``create_moe`` passes the resolved class in as ``moe_cls``;
                   constructing this wrapper directly resolves on demand.
        - Communication: Auto-selected based on hardware (NVLINK > DeepEP > AllGather);
                         skipped entirely for FUSED_COMM backends (e.g. MegaMoEDeepGemm).
    """

    @classmethod
    def can_implement(cls, p: MoEProblem, d: MoEDeployment) -> MoEEligibility:
        """Always ineligible: ConfigurableMoE delegates, it does not compute.

        Answering ``False`` rather than raising is what lets a registry walk
        include this class harmlessly. Resolve the layer instead
        (``moe_resolution.resolve_moe_impl``) and query the leaf it picks.
        """
        del p, d  # a wrapper's answer cannot depend on the question
        return _reject(
            MoERejectReason.NOT_AN_IMPL,
            "ConfigurableMoE is a wrapper class. "
            "Resolve the layer (moe_resolution.resolve_moe_impl) and query the leaf it picks.",
        )

    def __init__(
        self,
        *,
        routing_method: BaseMoeRoutingMethod,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        dtype: Optional[torch.dtype] = None,
        reduce_results: bool = False,
        model_config: ModelConfig = ModelConfig(),
        aux_stream_dict: Optional[Dict[AuxStreamType, torch.cuda.Stream]] = None,
        weight_loading_mode: Optional[MoEWeightLoadingMode] = None,
        apply_router_weight_on_input: bool = False,
        layer_idx: Optional[int] = None,
        override_quant_config: Optional["QuantConfig"] = None,
        moe_cls: Optional[Type] = None,
        communication_method: Optional[str] = None,
        unfinalized_combine_fn: Optional[Callable[..., torch.Tensor]] = None,
        accepts_global_routed_output: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            routing_method=routing_method,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            dtype=dtype,
            reduce_results=reduce_results,
            model_config=model_config,
            weight_loading_mode=weight_loading_mode,
            layer_idx=layer_idx,  # ConfigurableMoE needs correct layer_idx for EPLB initialization
            **kwargs,
        )
        self.comm = None
        self._override_quant_config = override_quant_config
        if override_quant_config is not None:
            self.quant_config = override_quant_config

        # Store model_config and aux_stream_dict for later use (e.g., backend setter)
        self.model_config = model_config
        self.aux_stream_dict = aux_stream_dict
        self.communication_method = communication_method
        self.accepts_global_routed_output = accepts_global_routed_output

        # If True, the router weight will be multiplied on the input rather than at the end of FC2
        self.apply_router_weight_on_input = apply_router_weight_on_input

        # ========== Create MoE Backend (selected by model_config.moe_backend) ==========
        backend_model_config = self._create_and_sync_backend(
            model_config=model_config,
            routing_method=routing_method,
            override_quant_config=override_quant_config,
            moe_cls=moe_cls,
            **kwargs,
        )

        # ========== Create Communication Strategy ==========
        # No layer of a DWDP mapping gets one, whether DWDP manages it or not
        # (``_runs_under_dwdp``): every rank computes only its own tokens.
        self.comm = self._create_comm_strategy_auto()

        # ========== Model-owned finalize for do_finalize=False ==========
        # A model that needs a per-(token, expert) transform applied to each
        # expert output before the top-k sum registers its finalize here, and
        # ``ExternalCommMoEScheduler`` runs it on every ``do_finalize=False``
        # forward -- on the dispatched rows, before any communication combine
        # -- so the forward's return type depends only on this static config,
        # never on which comm strategy was auto-selected. Signature:
        #
        #     fn(*, gemm2_output, expanded_idx_to_permuted_idx,
        #        token_selected_slots, routing_weights, num_tokens)
        #       -> [num_tokens, hidden_size]
        #
        # It must be computed from one ``(token, expert)`` row at a time, so
        # that combining the per-rank finalized partials equals finalizing
        # after the combine. ``validate_backend`` rejects every combination
        # this contract cannot hold under (backend without the unfinalized
        # triple, a combine that is not an unweighted row sum, router weights
        # folded into the activations).
        self.unfinalized_combine_fn = unfinalized_combine_fn

        # ========== Chunking Configuration ==========
        # moe_max_num_tokens is set in ModelConfig.__post_init__ if not specified
        # The default value is max_num_tokens * dp_size. Read it from the config
        # the backend was built with: a backend may cap it there (DeepGEMM sizes
        # its workspace from it).
        self.moe_max_num_tokens = backend_model_config.moe_max_num_tokens
        default_moe_max_num_tokens = model_config.max_num_tokens * model_config.mapping.dp_size

        # Auxiliary stream for chunking overlap
        if self.moe_max_num_tokens < default_moe_max_num_tokens:
            self.aux_stream = (
                aux_stream_dict[AuxStreamType.MoeChunkingOverlap]
                if aux_stream_dict is not None
                else torch.cuda.Stream()
            )
            self.event_dict = {
                key: torch.cuda.Event() for key in [EventType.Main, EventType.MoeChunkingOverlap]
            }
        else:
            self.aux_stream = None
            self.event_dict = None

        # Validate configuration
        validated = False
        try:
            self.validate_config()
            self.validate_backend(self.backend)
            validated = True
        finally:
            if not validated and self.comm is not None:
                self.comm.destroy()

        # Mark as _weights_removed to skip ConfigurableMoE's post_load_weights in model_loader
        # The backend's post_load_weights will be called directly by model_loader
        # This avoids duplicate post_load_weights calls (once for ConfigurableMoE, once for backend)
        # TODO: in the future, all the weights related work should be done only in backend.
        self._weights_removed = True

        # ========== Create forward scheduler (ExternalComm / FusedComm) ==========
        # Constructed last so the scheduler may safely read any wrapper state
        # (comm, aux_stream, event_dict, moe_max_num_tokens, dwdp_*) at init
        # time without ordering surprises. Selection is based on
        # ``backend.scheduler_kind`` set on the backend class.
        self.scheduler: MoEScheduler = create_moe_scheduler(self)

    @staticmethod
    @contextmanager
    def _temporarily_skip_weight_creation(model_config: ModelConfig):
        """Force ``model_config.skip_create_weights_in_init = True`` for the duration.

        The backend is constructed with ``layer_idx=None`` and an unset load
        balancer, so weight allocation must be deferred until ConfigurableMoE
        has synced the real EPLB-derived attributes onto the backend (see
        ``_BACKEND_SYNC_ATTRS``). The flag is also flipped through the
        ``_frozen`` Pydantic guard, hence the bracketing dance. Using a
        contextmanager guarantees the original state is restored even if
        backend construction raises.
        """
        previous = model_config.skip_create_weights_in_init
        model_config._frozen = False
        model_config.skip_create_weights_in_init = True
        model_config._frozen = True
        try:
            yield
        finally:
            model_config._frozen = False
            model_config.skip_create_weights_in_init = previous
            model_config._frozen = True

    def _create_and_sync_backend(
        self,
        *,
        model_config: ModelConfig,
        routing_method: BaseMoeRoutingMethod,
        override_quant_config: Optional["QuantConfig"],
        moe_cls: Optional[Type] = None,
        **kwargs: Any,
    ) -> ModelConfig:
        """Build the MoE backend, mirror EPLB attrs, then create weights.

        Returns the ``ModelConfig`` the backend was built with.

        Why this dance:
        - ``init_load_balancer=False``: the backend would otherwise
          re-register itself with the load balancer; ConfigurableMoE owns it.
        - ``layer_idx=None``: the wrapper passes the real ``layer_idx`` to
          ``MoE.__init__`` to drive load-balancer setup. The backend
          receives ``None`` so its own EPLB hooks no-op until we sync the
          real values via ``_BACKEND_SYNC_ATTRS`` below.
        - ``skip_create_weights_in_init=True`` (via contextmanager): weights
          depend on ``layer_load_balancer`` / ``initial_local_expert_ids``
          / etc., which only become known after the sync. Defer weight
          creation to the explicit ``backend.create_weights()`` call below.

        Before the sync it also decides DWDP (``_decide_dwdp``), which sets
        ``dwdp_manager`` and ``enable_dwdp`` and, for a layer DWDP manages,
        this rank's expert layout.
        """
        from tensorrt_llm._torch.moe.fused_moe.create_moe import (
            create_moe_backend,
            infer_swiglu_gptoss_style,
            resolve_moe_cls,
        )

        # create_moe already resolved; direct constructors resolve here.
        if moe_cls is None:
            moe_cls = resolve_moe_cls(
                model_config,
                override_quant_config=override_quant_config,
                dtype=self.dtype,
                num_experts=self.num_experts,
                hidden_size=self.hidden_size,
                intermediate_size=self.intermediate_size,
                swiglu_gptoss_style=infer_swiglu_gptoss_style(
                    bias=kwargs.get("bias", False),
                    activation_type=self.activation_type,
                ),
                bias=kwargs.get("bias", False),
                activation=self.activation,
                routing=self.routing_method,
                layer_idx=self.layer_idx,
            )

        backend_model_config = model_config
        if override_quant_config is not None:
            # A shallow copy shares the per-weight quant_config_dict instead of
            # cloning it for every layer.
            backend_model_config = copy.copy(model_config)
            backend_model_config.quant_config = override_quant_config

        with self._temporarily_skip_weight_creation(backend_model_config):
            backend = create_moe_backend(
                moe_cls=moe_cls,
                routing_method=routing_method,
                num_experts=self.num_experts,
                hidden_size=self.hidden_size,
                intermediate_size=self.intermediate_size,
                dtype=self.dtype,
                reduce_results=self.reduce_results,
                model_config=backend_model_config,
                aux_stream_dict=self.aux_stream_dict,
                weight_loading_mode=self.weight_loading_mode,
                bias=kwargs.get("bias", False),
                apply_router_weight_on_input=self.apply_router_weight_on_input,
                layer_idx=None,
                init_load_balancer=False,
                activation=self.activation,
            )

        # Backend acceptance is validated at the end of ``__init__`` instead
        # of here so the validation hook can inspect ``self.comm`` and
        # ``self.moe_max_num_tokens`` (assigned only after this method
        # returns). Backends like ``MegaMoECuteDsl`` rely on that to
        # enforce ``moe.comm is None`` without ``getattr`` guards.
        self.backend = backend
        self._reject_non_divisible_ep_backend()

        # DWDP eligibility needs the backend; a layer DWDP manages stores only
        # this rank's experts, so it is sized here, before the sync below
        # mirrors the layout onto the backend and before its weights exist.
        self._decide_dwdp()
        self._maybe_dynamic_expert_parallel_layout(model_config)

        # Mirror wrapper-owned EPLB / layer-id state onto the backend so any
        # backend code path that reads e.g. ``self.layer_load_balancer`` or
        # ``self.num_slots`` sees the real values resolved by MoE.__init__.
        if self.backend is not None:
            for attr in _BACKEND_SYNC_ATTRS:
                setattr(self.backend, attr, getattr(self, attr))
            # ``expert_size_per_partition`` may have just changed (EPLB slots),
            # and it sizes every per-expert activation constant.
            install_activation_params(self.backend)

        # Sync done -- now the backend has enough info to allocate weight
        # tensors with the right shard / slot count.
        # Layerwise quantization is applied after the model is constructed, so
        # allocation waits for the final wrapper quant_config. Module exclusions
        # reset _weights_created on matching modules during __post_init__, so
        # unrelated exclusions keep eager allocation.
        has_post_init_quant_config = model_config.quant_config_dict is not None
        if not backend_model_config.skip_create_weights_in_init and not has_post_init_quant_config:
            self.create_weights()
        return backend_model_config

    def _dynamic_expert_parallelism_applies(self, model_config: ModelConfig) -> bool:
        """Whether each call splits its experts over the two EP ranks (attention TP, SM100/SM103):
        an opted-in model (``moe_dynamic_ep``), batch-1 steps within ``dynamic_ep_max_rows``."""
        if not model_config.extra_attrs.get("moe_dynamic_ep", False):
            return False
        spec = model_config.spec_config
        return (
            self.backend is not None
            and model_config.max_batch_size == 1
            and (spec.tokens_per_gen_step if spec is not None else 1)
            <= getattr(type(self.backend), "dynamic_ep_max_rows", 0)
            and not self.use_dp
            and self.ep_size == 2
            and self.tp_size >= _DYNAMIC_EP_MIN_MOE_TP
            and self.layer_load_balancer is None
            and self.num_slots == self.num_experts
            and self.num_experts % self.ep_size == 0
            and get_global_dwdp_manager() is None
            and getattr(self.routing_method, "sqrt_softplus_bias_selection", False)
            and collect_moe_environment().sm in (100, 103)
        )

    def _maybe_dynamic_expert_parallel_layout(self, model_config: ModelConfig) -> None:
        """Dynamic expert parallelism: every EP rank holds its TP shard of all experts, and
        ``dynamic_ep`` is the static partition ``(slot_start, count, ep_rank, ep_size)``."""
        self.dynamic_ep = None
        if not self._dynamic_expert_parallelism_applies(model_config):
            return
        self.dynamic_ep = (
            self.slot_start,
            self.expert_size_per_partition,
            self.ep_rank,
            self.ep_size,
        )
        self.expert_size_per_partition = self.num_experts
        self.slot_start, self.slot_end = 0, self.num_experts
        self.initial_local_expert_ids = list(self.initial_global_assignments)

    def _reject_non_divisible_ep_backend(self) -> None:
        """Enforce the non-divisible-EP contract on the resolved backend.

        This is the wrapper half of the check documented in ``MoE.__init__``.
        ``_init_load_balancer`` cannot do it: the wrapper runs it before the
        backend exists, and the backend never runs it at all because it is
        constructed with ``init_load_balancer=False``. So this is the only place
        that can consult the class actually executing the ceil/floor partition.

        Skipped when EPLB is active -- there every rank holds ``num_slots //
        ep_size`` slots and ``_init_load_balancer`` already required that to
        divide evenly, so local slot counts are uniform whatever
        ``num_experts % ep_size`` is.
        """
        if self.backend is None or self.layer_load_balancer is not None:
            return
        if self.num_experts % self.ep_size == 0:
            return
        if type(self.backend)._supports_non_divisible_ep:
            return
        raise ValueError(
            f"{type(self.backend).__name__} does not support non-divisible EP: "
            f"num_experts ({self.num_experts}) must be divisible by ep_size "
            f"({self.ep_size}). Enable EPLB with num_slots divisible by "
            f"ep_size, pick a backend that opts in, or override "
            f"`_supports_non_divisible_ep = True` on that backend after "
            f"verifying its kernel/comm path handles ceil/floor partitioning."
        )

    def _supports_load_balancer(self) -> bool:
        """Check if this MoE implementation supports load balancer.

        ``MoE.__init__`` can query this before ``ConfigurableMoE`` has
        created ``self.backend``. In that initialization window, fall back to
        the wrapper-level DP/parallelism condition; ``validate_backend`` runs
        after backend construction and enforces the backend-specific answer.
        """
        # During initialization, backend might not be created yet.
        # Backend-specific support is checked later by validate_backend.
        if not hasattr(self, "backend") or self.backend is None:
            return self.use_dp and self.parallel_size > 1
        return self.backend._supports_load_balancer()

    @property
    def returns_global_routed_output(self) -> bool:
        """True only for a ``FUSED_COMM`` backend whose caller opted in with
        ``accepts_global_routed_output``; ``FusedCommMoEScheduler`` otherwise
        hands back a rank partial under attention TP."""
        return (
            self.accepts_global_routed_output
            and self.backend.scheduler_kind == MoESchedulerKind.FUSED_COMM
        )

    @property
    def routed_ids_unchanged(self) -> bool:
        """Whether the routing a forward computes reaches the backend unchanged:
        no communication strategy routes on another rank, EPLB does not remap
        expert ids to slots, and no router weight is folded into the input.
        Fixed by the configuration."""
        return (
            self.comm is None
            and not self._using_load_balancer()
            and not self.apply_router_weight_on_input
        )

    @functools.cached_property
    def sort_routing_applies(self) -> bool:
        """Whether routing may come from a kernel that also writes the backend's
        ``moe_sort`` tables (``backend.try_route_with_sort``): the routed ids
        reach this rank unchanged (:attr:`routed_ids_unchanged`) and the backend
        runs on such tables.

        Fixed by the configuration; read after the weights exist (the backend's
        answer depends on its final quantization).
        """
        return self.routed_ids_unchanged and self.backend.consumes_sort_tables()

    def routes_with_sort_tables(self, num_tokens: int) -> bool:
        """Whether a forward of ``num_tokens`` tokens (contiguous FP32 router
        logits on the current device, no ``routing_aux``) is routed by the
        sorting kernel, so the backend runs no ``moe_sort`` of its own.

        An upper bound: the routing kernel always writes 128-row tables, and
        the backend uses them only when its tuned tile for this batch is that
        size (``TrtllmCutedslFusedFc12Nvfp4Impl``, ``TrtllmCutedslGroupedGemmNvfp4Impl``);
        at another tuned tile it runs its own ``moe_sort`` (same output)."""
        backend = self.backend
        return self.sort_routing_applies and self.routing_method.serves_with_sort(
            num_tokens,
            self.num_experts,
            backend.slot_start,
            backend.expert_size_per_partition,
            torch.device("cuda"),
        )

    def nvfp4_input_scale(self, num_tokens: int) -> Optional[torch.Tensor]:
        """Global scale of an NVFP4 input that a forward of ``num_tokens``
        tokens takes as is (``Fp4QuantizedTensor`` with linear scale factors,
        e.g. from :meth:`quantize_nvfp4_input` or a producer's epilogue), or
        ``None`` when it needs an unquantized input: the backend must accept
        one (``prequantized_nvfp4_input_scale``), with the routed ids reaching
        it unchanged (:attr:`routed_ids_unchanged`), and in one
        chunk."""
        if not self.routed_ids_unchanged or num_tokens > self.moe_max_num_tokens:
            return None
        return self.backend.prequantized_nvfp4_input_scale()

    def quantize_nvfp4_input(self, x: torch.Tensor) -> Fp4QuantizedTensor:
        """``x`` quantized as the backend quantizes its input, for a forward
        whose :meth:`nvfp4_input_scale` is not ``None``."""
        x_fp4, x_sf = self.backend.quantize_input(x, post_quant_comm=False)
        return Fp4QuantizedTensor(x_fp4, x_sf, is_sf_swizzled=False)

    @property
    def num_fused_shared_expert(self) -> int:
        """Expose the backend's fused-shared-expert count so model code (e.g.
        DeepseekV3 post_load_weights / shared-expert TP sizing) sees it through
        this wrapper. Returns 0 when the backend does not support fusion."""
        return getattr(self.backend, "num_fused_shared_expert", 0)

    def fuse_shared_expert(self, shared_experts):
        """Delegate shared-expert fusion to the backend (e.g. TRTLLMGenFusedMoE)."""
        return self.backend.fuse_shared_expert(shared_experts)

    def validate_config(self):
        """
        Validate configuration parameters

        Validates:
        - apply_router_weight_on_input: Only supports top-1 routing
        """
        if self.apply_router_weight_on_input:
            assert self.routing_method.top_k == 1, (
                "apply_router_weight_on_input only supports top-1 routing"
            )

    def _decide_dwdp(self) -> None:
        """Decide whether DWDP manages this layer, and size a layer it manages.

        Without a registered ``DwdpManager`` nothing changes.  With one, an
        eligible layer (``_dwdp_ineligibility`` is None) stores only this rank's range
        of the expert partition (``MoE._init_dwdp_expert_layout``) and is
        registered with the manager (``add_layer``).  An ineligible layer
        keeps all ``num_experts`` experts on every rank (a DWDP mapping has
        ``moe_tp_size = moe_ep_size = 1``) and, like a managed one, exchanges
        no tokens (``_create_comm_strategy_auto``). It is recorded with the
        manager (``add_unmanaged_layer``), whose setup counts such layers per
        reason; the first of each backend and reason logs a warning at once,
        before the layer's experts load.

        Raises:
            ValueError: The DwdpConfig gives no valid partition of the layer's
                experts (``MoE._init_dwdp_expert_layout``).
        """
        self.dwdp_manager = get_global_dwdp_manager()
        self.enable_dwdp = False
        if self.dwdp_manager is None:
            return
        reason = _dwdp_ineligibility(self)
        if reason is not None:
            backend = type(self.backend).__name__
            logger.warning_once(
                f"[DWDP] MoE layers on {backend} keep all their experts on every rank: DWDP "
                f"does not manage them, since {reason} (first: layer {self.layer_idx}, "
                f"{self.num_experts} experts).",
                key=("dwdp_unmanaged_moe_layer", backend, reason),
            )
            self.dwdp_manager.add_unmanaged_layer(self.layer_idx, f"{backend}: {reason}")
            return
        self._init_dwdp_expert_layout()
        self.enable_dwdp = True
        self.dwdp_manager.add_layer(layer_idx=self.layer_idx)

    def _should_enable_dwdp(self) -> bool:
        """Whether DWDP can manage this layer (see ``_dwdp_ineligibility``)."""
        return _dwdp_ineligibility(self) is None

    def _get_quant_config_dict(self, model_config: ModelConfig) -> Optional[Dict]:
        """
        Extract quantization configuration from model_config

        """
        # Prefer the resolved per-module override (e.g. W4A8_AWQ for experts)
        # over the global config which may be MIXED_PRECISION.
        quant_config = getattr(self, "_override_quant_config", None) or model_config.quant_config
        if quant_config is None:
            return None

        quant_mode = quant_config.layer_quant_mode
        return {
            "has_fp8_qdq": quant_mode.has_fp8_qdq()
            if hasattr(quant_mode, "has_fp8_qdq")
            else False,
            "has_nvfp4": quant_mode.has_nvfp4() if hasattr(quant_mode, "has_nvfp4") else False,
            "has_w4afp8": quant_mode.is_int4_weight_only_per_group()
            if hasattr(quant_mode, "is_int4_weight_only_per_group")
            else False,
            "has_fp8_block_scales": quant_mode.has_fp8_block_scales()
            if hasattr(quant_mode, "has_fp8_block_scales")
            else False,
        }

    @staticmethod
    def _dp_padded_num_rows(all_rank_num_tokens: List[int]) -> int:
        """Padded total rows after DP dispatch: num_dp_ranks * max_tokens_per_rank."""
        return len(all_rank_num_tokens) * max(all_rank_num_tokens)

    def calculate_num_chunks(self, all_rank_num_tokens: List[int]) -> int:
        """
        Calculate how many chunks are needed based on total tokens after dispatch.

        When using DP communication, the dispatch (AllGather/AllToAll) collects
        tokens from all DP ranks, so total tokens = num_dp_ranks * max_tokens_per_rank.
        """
        if self.use_dp and self.comm is not None:
            num_rows = self._dp_padded_num_rows(all_rank_num_tokens)
        elif _runs_under_dwdp(self):
            # Under DWDP a rank only ever processes its own tokens, never more:
            # a layer DWDP manages prefetches expert weights instead of
            # dispatching tokens, and any other layer stores every expert.
            num_rows = max(all_rank_num_tokens)
        else:
            # non-DP: no cross-rank dispatch. The scheduler fills all_rank_num_tokens
            # from [x.shape[0]] before calling here, so it must be a single-element list.
            assert len(all_rank_num_tokens) == 1, (
                f"non-DP path expects a single-element list, got {len(all_rank_num_tokens)}"
            )
            num_rows = all_rank_num_tokens[0]
        return (num_rows + self.moe_max_num_tokens - 1) // self.moe_max_num_tokens

    def split_chunk(self, split_token_num: int, split_num_chunks: int) -> List[int]:
        """
        Split token count into multiple chunks as evenly as possible

        """
        val_div = split_token_num // split_num_chunks
        val_mod = split_token_num % split_num_chunks
        split_chunk_size_list = [val_div + 1] * val_mod + [val_div] * (split_num_chunks - val_mod)
        return split_chunk_size_list

    def determine_communication_method(
        self, all_rank_num_tokens: List[int], num_chunks: int
    ) -> None:
        """
        Determine and setup communication method with automatic fallback

        This method:
        1. Returns early if comm is None or already AllGather (nothing to validate)
        2. Validates if current AllToAll strategy can be used for given workload
        3. Falls back to AllGather if current strategy cannot be used (logs info message)

        After calling this method, use enable_alltoall to check which method is active.

        Args:
            all_rank_num_tokens: Token counts per rank
            num_chunks: Number of chunks

        Side effects:
            - May switch self.comm to AllGather if current strategy cannot be used

        Note: This method does NOT create strategy if None.
              It only validates and potentially falls back existing AllToAll strategies.

        """

        # Early return if nothing to validate:
        # - None: Atten is TP or single rank, no communication needed
        # - AllGather: Already using fallback strategy, no validation needed
        if self.comm is None or isinstance(self.comm, AllGatherReduceScatter):
            return

        # Check if current strategy can be used
        feasible_workload = self.comm.is_workload_feasible(all_rank_num_tokens, num_chunks)

        if not feasible_workload:
            all_rank_max_num_tokens = max(all_rank_num_tokens)
            logger.info(
                f"Communication strategy {self.comm.__class__.__name__} "
                f"cannot be used (num_chunks={num_chunks}, max_num_tokens={all_rank_max_num_tokens}). "
                f"Falling back to AllGatherReduceScatter."
            )

            self.comm.destroy()
            self.comm = AllGatherReduceScatter(mapping=self.mapping)

    def destroy(self):
        """Release communication resources.

        Must be called on ALL ranks before the module is discarded.
        DeepEP Buffer.__del__ calls intranode::barrier (a collective op);
        without an explicit, synchronous release, non-deterministic GC
        timing across ranks causes some to enter the barrier while others
        proceed, resulting in an indefinite hang.

        Prefer using ConfigurableMoE as a context manager (``with``) so
        that destroy() is called automatically on scope exit.
        """
        if self.comm is not None:
            self.comm.destroy()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.destroy()

    def _create_comm_strategy_auto(self) -> Optional[Communication]:
        """
        Auto-create the best communication strategy based on hardware and configuration

        Uses factory to select optimal strategy. Backends whose fused kernel
        owns cross-rank exchange (``scheduler_kind=FUSED_COMM``) skip
        host-side comm entirely; layering Communication.dispatch / combine
        on top of the fused exchange would double-count traffic and break
        the in-kernel NVLink barrier semantics.

        DWDP: returns None for every layer of a DWDP mapping, whose
        ``moe_tp_size`` and ``moe_ep_size`` are 1. A layer DWDP manages sees
        the full expert table through the composite VA (fixup_moe_backends sets
        ep_size=1 / slot_start=0, and param.data is swapped per layer), and a
        layer it does not manage stores every expert, so each rank computes
        its own tokens either way. Under attention DP, AllGatherReduceScatter
        would sum dp_size identical results for such a layer.
        """
        if self.backend.scheduler_kind == MoESchedulerKind.FUSED_COMM:
            return None
        if _runs_under_dwdp(self):
            return None
        # Communication must use the same quantization contract as this layer's
        # backend, including unquantized MTP overrides in quantized models.
        comm_model_config = copy.copy(self.model_config)
        comm_model_config.quant_config = self.backend.quant_config
        return CommunicationFactory.create_strategy(
            model_config=comm_model_config,
            num_experts=self.num_experts,
            num_slots=self.num_slots,
            top_k=self.routing_method.experts_per_token,
            expert_size_per_partition=self.expert_size_per_partition,
            payload_in_workspace=False,  # ConfigurableMoE does not use workspace output for now
            # Currently the TRTLLMGEN reduce sum internally.
            # Keep updated with more supported backends.
            alltoall_result_do_sum=True,
            hidden_size=self.hidden_size,
            communication_method=self.communication_method,
            allow_alltoall=self.backend.supports_alltoall,
            layer_quant_config=getattr(self, "_override_quant_config", None),
        )

    def routes_from_logit_partials(self, routing_aux: Optional[torch.Tensor] = None) -> bool:
        """Whether this forward reads the router logits only in the backend's fused route+quant
        launch, which also takes them as ``RouterLogitPartials`` and sums them in order."""
        return (
            self.scheduler.routes_from_logit_partials(routing_aux)
            and not self._enable_perfect_router
            and not is_torch_compiling()
        )

    def forward_impl(
        self,
        x: Union[torch.Tensor, Fp4QuantizedTensor],
        router_logits: torch.Tensor,
        *,
        do_finalize: bool = True,
        output_dtype: Optional[torch.dtype] = None,
        all_rank_num_tokens: Optional[List[int]] = None,
        use_dp_padding: Optional[bool] = None,
        lora_params: Optional[Dict] = None,
        input_ready_event: Optional[torch.cuda.Event] = None,
        prerouted: Optional[PreroutedRouting] = None,
        lamport_fc2_out: Optional[torch.Tensor] = None,
        dispatch_start_event: Optional[torch.cuda.Event] = None,
        **kwargs,
    ) -> torch.Tensor:
        """Forward entry point.

        Acts as a thin wrapper that:

        1. Validates / fills ``output_dtype``.
        2. Delegates the per-pass execution to ``self.scheduler`` (chosen
           once at init time from ``backend.scheduler_kind``).
        3. Records DWDP compute/prefetch (per layer, not per chunk).
        4. Advances the EPLB ``repeat_idx``.

        DP-padding handling and chunking live in the scheduler.

        ``input_ready_event``: ``x`` is written on another stream; the join is
        deferred to the first kernel that reads ``x``, so routing overlaps it.

        ``prerouted``: the tokens' routing, computed by the caller for a backend
        that declares ``supports_prerouted_routing`` (one chunk, no
        communication).

        ``lamport_fc2_out``: the un-finalized FC2 rows' buffer for a caller
        whose MoE-output all-reduce polls them (``MoERunContext``).

        ``dispatch_start_event``: recorded on the current stream right before
        a single-chunk forward issues the external ``Communication.dispatch``,
        so a caller can hold independent side-stream work until the dispatch
        window. Chunked and fused-comm forwards record it at entry instead; a
        single-chunk forward without communication records it after routing.
        """
        input_ids = kwargs.get("input_ids")
        routing_aux = kwargs.get("routing_aux")
        if routing_aux is not None and (
            routing_aux.ndim == 0 or routing_aux.shape[0] != router_logits.shape[0]
        ):
            raise ValueError("routing_aux must have one row per router-logit row")

        if isinstance(x, Fp4QuantizedTensor):
            assert output_dtype is not None
        else:
            output_dtype = x.dtype

        # DWDP: wait for prefetch to complete and swap backend weight param.data
        # to the composite (full-experts) tensor. Per-layer, not per-chunk —
        # owned at the wrapper so the scheduler does not run it twice (e.g.
        # external-comm may enter via single- or multi-chunk paths).
        if self.enable_dwdp:
            self.dwdp_manager.wait_and_bind(self.backend, self.layer_idx)

        outputs = self.scheduler.forward(
            x,
            router_logits,
            do_finalize=do_finalize,
            output_dtype=output_dtype,
            all_rank_num_tokens=all_rank_num_tokens,
            use_dp_padding=use_dp_padding,
            input_ids=input_ids,
            lora_params=lora_params,
            routing_aux=routing_aux,
            input_ready_event=input_ready_event,
            moe_hooks=kwargs.get("moe_hooks"),
            unrouted_rows=kwargs.get("unrouted_rows"),
            prerouted=prerouted,
            lamport_fc2_out=lamport_fc2_out,
            dispatch_start_event=dispatch_start_event,
        )

        # DWDP: record compute and trigger next prefetch (per-layer, not per-chunk).
        # Owned at the wrapper because schedulers must not run it twice (external-comm
        # might enter via single- or multi-chunk paths).
        if self.enable_dwdp:
            self.dwdp_manager.finish_layer(self.layer_idx)

        # EPLB repeat counter: advance once per forward, regardless of chunk count.
        # Schedulers are forbidden from rotating ``repeat_idx`` themselves.
        self.repeat_idx = (self.repeat_idx + 1) % self.repeat_count

        return outputs

    # ========== Backend Validation ==========

    def validate_backend(self, backend: MoE | MoEImplBase | None) -> None:
        """Validate MoE backend compatibility with this ConfigurableMoE.

        Generic checks (always run):
          1. ``backend`` is not None.
          2. If EPLB is enabled, the backend must support routing
             separation (``backend._supports_load_balancer()``).
          3. If ``unfinalized_combine_fn`` is registered, the combination
             must be able to honor it: the backend returns the unfinalized
             triple, the combine (if any) is an unweighted row sum, and the
             routing weights are not folded into the activations.

        Backend-specific checks are delegated to
        ``backend.validate_configurable_moe(self)``; backends with extra
        constraints (e.g. fused-comm backends rejecting dynamic
        EPLB) override that hook.

        Call site contract: invoked from ``__init__`` *after* every
        wrapper-owned attribute is assigned (EPLB / num_slots /
        ep_size via ``MoE.__init__`` -> ``_init_load_balancer``,
        ``self.comm`` from ``_create_comm_strategy_auto``, and
        ``self.moe_max_num_tokens`` from the backend's ``model_config``). Backend
        hooks can therefore inspect them directly without ``getattr``
        guards or sentinel defaults.
        """
        if backend is None:
            raise ValueError("Backend cannot be None")

        if self._using_load_balancer() and not backend._supports_load_balancer():
            raise ValueError(
                f"EPLB is enabled but backend {backend.__class__.__name__} "
                f"does not support load balancer. "
                f"Either disable EPLB or use a backend that supports load balancer."
            )

        if self.unfinalized_combine_fn is not None:
            # Runs after ``self.comm`` is assigned, so the three refusals
            # below cover the exact configuration the forwards will run with.
            if not callable(self.unfinalized_combine_fn):
                raise ValueError(
                    f"unfinalized_combine_fn must be callable, got "
                    f"{type(self.unfinalized_combine_fn).__name__}."
                )
            if not backend.supports_unfinalized_output():
                raise ValueError(
                    f"unfinalized_combine_fn is registered but backend "
                    f"{backend.__class__.__name__} cannot return the unfinalized "
                    "(gemm2_output, expert_weights, expanded_idx_to_permuted_idx) "
                    "triple for do_finalize=False; there is nothing for the "
                    "finalize to run on."
                )
            if self.comm is not None and not self.comm.supports_finalize_before_combine():
                raise ValueError(
                    f"unfinalized_combine_fn is registered but "
                    f"{type(self.comm).__name__}.combine is not an unweighted row "
                    "sum over a dense per-token tensor, so partials finalized "
                    "before the combine would not reduce to the finalized result."
                )
            if self.apply_router_weight_on_input:
                raise ValueError(
                    "unfinalized_combine_fn needs the routing weights, but "
                    "apply_router_weight_on_input folds them into the activations "
                    "and leaves only placeholders. The two are not combinable."
                )

        backend.validate_configurable_moe(self)

    def create_weights(self):
        """
        Create weights - delegated to backend

        """
        assert hasattr(self.backend, "create_weights"), (
            f"Backend {self.backend.__class__.__name__} must implement create_weights()"
        )
        # An explicit override is authoritative. Otherwise use the wrapper's
        # final value, after model __post_init__ has applied layerwise and
        # exclusion-based quantization settings.
        quant_config = (
            self._override_quant_config
            if self._override_quant_config is not None
            else self.quant_config
        )
        if isinstance(self.comm, NcclEP):
            self.comm.set_quant_config(quant_config)
        self.backend.quant_config = quant_config
        # The quant config just changed and a backend may resolve its activation
        # ABI from it: TRTLLMGenFusedMoE narrows the clamp to a uniform scalar on
        # the FP8 block-scale path, whose kernel takes one ``double`` by value.
        # The install in __init__ ran against the pre-layerwise config, so a layer
        # that layerwise quantization moved onto that path would otherwise keep a
        # tensor clamp the kernel ignores. Guarded because a re-install
        # re-materializes from ``activation``, undoing the in-place division
        # NVFP4TRTLLMGenFusedMoEBaseMethod applies to beta and clamp.
        if not self.backend._weights_created:
            install_activation_params(self.backend)
        return self.backend.create_weights()

    def load_weights(self, weights: List[Dict], allow_partial_loading: bool = False):
        """
        Load weights - delegated to backend

        """
        assert hasattr(self.backend, "load_weights"), (
            f"Backend {self.backend.__class__.__name__} must implement load_weights()"
        )
        result = self.backend.load_weights(weights, allow_partial_loading)
        if weights:
            self._weights_transformed = False
        return result

    def transform_weights(self) -> None:
        """
        Transform weights - delegated to backend

        """
        if getattr(self, "_weights_transformed", False):
            return
        assert hasattr(self.backend, "transform_weights"), (
            f"Backend {self.backend.__class__.__name__} must implement transform_weights()"
        )
        self.backend.transform_weights()
        self._weights_transformed = True

    def cache_derived_state(self) -> None:
        """
        Cache derived state - delegated to backend

        """
        assert hasattr(self.backend, "cache_derived_state"), (
            f"Backend {self.backend.__class__.__name__} must implement cache_derived_state()"
        )
        self.backend.cache_derived_state()

    def process_weights_after_loading(self):
        """
        Process weights after loading - delegated to backend

        """
        assert hasattr(self.backend, "process_weights_after_loading"), (
            f"Backend {self.backend.__class__.__name__} must implement process_weights_after_loading()"
        )
        return self.backend.process_weights_after_loading()

    def pre_reload_weights(self):
        """
        Pre reload weights - delegated to backend
        """
        assert hasattr(self.backend, "pre_reload_weights"), (
            f"Backend {self.backend.__class__.__name__} must implement pre_reload_weights()"
        )
        return self.backend.pre_reload_weights()

    # ========== Communication and Quantization Properties ==========

    @property
    def enable_alltoall(self):
        """
        Check if alltoall is enabled

        This delegates to the communication strategy to determine if alltoall is available.

        """
        if self.comm is None:
            return False
        # Simplified check - AllGather strategy means no alltoall
        return not isinstance(self.comm, AllGatherReduceScatter)

    @property
    def has_comm_strategy(self) -> bool:
        """Whether ``self.comm`` holds a strategy; decided at construction."""
        return self.comm is not None

    @property
    def _weights_created(self):
        """Check if weights have been created (required for quantization properties)"""
        assert hasattr(self.backend, "_weights_created"), (
            f"Backend {self.backend.__class__.__name__} must have _weights_created attribute"
        )
        return self.backend._weights_created

    @_weights_created.setter
    def _weights_created(self, value: bool) -> None:
        """Update backend weight state during post-init quantization changes."""
        assert hasattr(self.backend, "_weights_created"), (
            f"Backend {self.backend.__class__.__name__} must have _weights_created attribute"
        )
        self.backend._weights_created = value

    # ========== Explicit Backend Attribute Proxies ==========
    # These properties delegate to backend for commonly accessed attributes
    # TODO: Unify the property access to backend in ConfigurableMoE.
    # At the same time, we need to keep the existing test cases working.

    @property
    def quant_method(self):
        """Delegate quant_method to backend"""
        return getattr(self.backend, "quant_method", None)

    @property
    def w3_w1_weight(self):
        """Delegate w3_w1_weight to backend"""
        return getattr(self.backend, "w3_w1_weight", None)

    @property
    def w2_weight(self):
        """Delegate w2_weight to backend"""
        return getattr(self.backend, "w2_weight", None)

    @property
    def has_nvfp4(self):
        """Delegate has_nvfp4 to backend"""
        return getattr(self.backend, "has_nvfp4", False)

    def supports_unfinalized_output(self) -> bool:
        """Whether ``forward(do_finalize=False)`` returns the unfinalized triple to the caller."""
        return (
            self.unfinalized_combine_fn is None
            and self.comm is None
            and not self.reduce_results
            and self.backend.supports_unfinalized_output()
        )

    def can_return_unfinalized_output(self, num_tokens: int) -> bool:
        """Whether a forward of ``num_tokens`` tokens returns raw expert rows in one chunk."""
        return self.supports_unfinalized_output() and num_tokens <= self.moe_max_num_tokens

    @property
    def _moe_lora_enabled(self) -> bool:
        """Delegate to the backend, which holds the routed-expert LoRA state.

        Read by ``MoE.forward`` to refuse MoE LoRA on the torch.compile graph
        path; a backend that does not fuse MoE LoRA reads as False.
        """
        return getattr(self.backend, "_moe_lora_enabled", False)

    def forward_fake(
        self,
        x: Union[torch.Tensor, Fp4QuantizedTensor],
        router_logits: torch.Tensor,
        *,
        do_finalize: bool = True,
        output_dtype: Optional[torch.dtype] = None,
        all_rank_num_tokens: Optional[List[int]] = None,
        use_dp_padding: Optional[bool] = None,
        **kwargs,
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        """
        Fake forward for shape inference during torch.compile

        Delegates to backend's forward_fake if available, otherwise calls parent's forward_fake

        Args:
            x: Input tensor
            router_logits: Router logits for expert selection
            do_finalize: Whether to finalize MoE output
            output_dtype: Output data type
            all_rank_num_tokens: Token counts per rank
            use_dp_padding: Whether to use data parallel padding
            **kwargs: Additional arguments

        Returns:
            Empty tensor(s) with correct shape for torch.compile
        """
        if hasattr(self.backend, "forward_fake"):
            # Backend has forward_fake, delegate to it
            return self.backend.forward_fake(
                x,
                router_logits,
                do_finalize=do_finalize,
                output_dtype=output_dtype,
                all_rank_num_tokens=all_rank_num_tokens,
                use_dp_padding=use_dp_padding,
                **kwargs,
            )
        else:
            # Backend doesn't have forward_fake, use parent's implementation
            return super().forward_fake(
                x,
                router_logits,
                do_finalize=do_finalize,
                output_dtype=output_dtype,
                all_rank_num_tokens=all_rank_num_tokens,
                use_dp_padding=use_dp_padding,
                **kwargs,
            )

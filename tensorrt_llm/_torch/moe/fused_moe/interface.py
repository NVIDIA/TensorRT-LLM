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

import contextlib
import os
import weakref
from abc import abstractmethod
from enum import Enum
from typing import (TYPE_CHECKING, Callable, Dict, Iterator, List, Optional,
                    Tuple, Union, final)

import torch
from torch import nn

from ...distributed.ops import reducescatter
from ...pyexecutor.breakable_cuda_graph.context import \
    is_parent_moe_graph_enabled
from .activation import DEFAULT_MOE_ACTIVATION, MoEActivation
from .impl_blocks import (MoEEplbWeightLayoutMixin, MoEExecutionContractMixin,
                          MoEWeightOwnerMixin)
from .impl_contract import (MoEDeployment, MoEEligibility, MoEProblem,
                            MoERejectReason, MoERunContext)

if TYPE_CHECKING:
    from .adaptive_eplb.balancer import AdaptiveMoeLayerLoadBalancer
    from .moe_load_balancer import SingleLayerMoeLoadBalancer
    from .per_layer_dynamic_eplb.layer import \
        PerLayerDynamicMoeLayerLoadBalancer

# Route on the host (fused noaux_tc + post-topk pipeline) instead of inside
# the trtllm-gen cubin. The in-cubin top-k tier for large expert counts
# (896 experts / top-16) register-spills and costs ~33 us/layer at decode
# batch 5..64 vs ~10 us for the post-topk pipeline; the separated path is
# the same math the attention-DP deployments already run.
#
# Lives here rather than next to either reader because both need it: the
# scheduler decides whether to precompute top-k at all, and
# TrtllmGenFusedMoEBase decides whether its kernel may route again.
FORCE_SEPARATED_ROUTING = os.environ.get(
    "TLLM_TRTLLMGEN_FORCE_SEPARATED_ROUTING", "0") == "1"


def _reject(reason: MoERejectReason, detail: str) -> MoEEligibility:
    """Create a silent ``can_implement`` rejection."""
    return MoEEligibility.no(reason, detail)


from ...model_config import ModelConfig
from ...utils import (ActivationType, AuxStreamType, Fp4QuantizedTensor,
                      get_model_extra_attrs, is_gated_activation,
                      is_torch_compiling)
from .routing import (BaseMoeRoutingMethod, RoutingMethodType,
                      get_cached_perfect_router_expert_ids,
                      get_cached_perfect_router_logits,
                      precompute_common_perfect_router_logits)


def _compute_ep_partition(num_experts: int, ep_size: int,
                          ep_rank: int) -> tuple:
    """Compute per-rank expert count and slot boundaries.

    Uses ceil/floor distribution: ranks 0..remainder-1 hold (base+1) experts
    and remaining ranks hold base. Covers all experts even when
    num_experts % ep_size != 0.

    Returns:
        (expert_size, slot_start, slot_end)
    """
    # Reject num_experts < ep_size: would yield zero-expert ranks, which no
    # MoE backend / comm strategy supports end-to-end. The downstream alltoall
    # op has a backstop check (numExperts >= epSize) but the AllGatherReduceScatter
    # fallback path bypasses it, so guard upfront here.
    if num_experts < ep_size:
        raise ValueError(
            f"num_experts ({num_experts}) must be >= ep_size ({ep_size}); "
            f"configurations producing ranks with zero local experts are not supported."
        )
    base = num_experts // ep_size
    remainder = num_experts % ep_size
    expert_size = base + (1 if ep_rank < remainder else 0)
    slot_start = ep_rank * base + min(ep_rank, remainder)
    return expert_size, slot_start, slot_start + expert_size


class MoEWeightLoadingMode(Enum):
    # Gate and up projection are not fused
    VANILLA = 0
    # Gate and up projection are fused
    FUSED_GATE_UP_PROJ = 1
    # Custom W4A8 weights from examples/quantization/quantize_mixed_precision_moe.py
    W4A8_CUSTOM = 2


class MoESchedulerKind(Enum):
    """Selects which forward-execution scheduler ConfigurableMoE picks for a backend.

    Backends declare this via the ``scheduler_kind`` class attribute on
    ``MoEImplBase`` (execution units) or ``MoE`` (self-contained layers).
    ``ConfigurableMoE`` reads it once at init time to construct the
    matching scheduler and to gate communication-strategy creation.

    The axis is whether the cross-rank EP exchange is fused into the MoE
    kernel or is a separate host-orchestrated step:

    - ``EXTERNAL_COMM``: comm lives outside the MoE kernel boundary; the
      scheduler issues ``Communication.dispatch`` / ``Communication.combine``
      from the host with per-chunk EPLB hooks and optional multi-stream
      chunk overlap (Cutlass, DeepGemm, CuteDSL, DenseGEMM, TRTLLMGen).
    - ``FUSED_COMM``: comm is fused into the backend's fused kernel via
      NVLink SymmBuffer (DeepGEMM ``fp8_fp4_mega_moe``). No host comm;
      lockstep chunk launches; EPLB statistic update with
      ``ignore_allreduce=False``.
    """

    EXTERNAL_COMM = "external_comm"
    FUSED_COMM = "fused_comm"


def extract_extra_attrs(layer_idx: str):
    extra_attrs = get_model_extra_attrs()
    assert extra_attrs is not None, "Model extra attrs are not set"

    moe_layers = extra_attrs.get("moe_layers", None)
    assert moe_layers is not None, "No MoE layers registered"
    moe_layer_ref = moe_layers.get(layer_idx)
    assert moe_layer_ref is not None, f"Cannot find MoE layer for layer_idx={layer_idx}"
    moe_layer = moe_layer_ref() if callable(moe_layer_ref) else None
    assert moe_layer is not None, f"MoE layer for layer_idx={layer_idx!r} is no longer alive"

    return moe_layer


@torch.library.custom_op("trtllm::moe_custom_op", mutates_args=())
def moe_custom_op(
    layer_idx: str,
    x: torch.Tensor,
    x_sf: Optional[torch.Tensor],
    is_swizzled: bool,
    router_logits: torch.Tensor,
    do_finalize: bool,
    output_dtype: Optional[torch.dtype],
    all_rank_num_tokens: Optional[List[int]],
    use_dp_padding: Optional[bool],
    routing_aux: Optional[torch.Tensor] = None,
) -> List[torch.Tensor]:
    moe_layer = extract_extra_attrs(layer_idx)

    hidden_states = x if x_sf is None else Fp4QuantizedTensor(
        x, x_sf, is_swizzled)

    res = moe_layer.forward_impl(
        hidden_states,
        router_logits,
        do_finalize=do_finalize,
        output_dtype=output_dtype,
        all_rank_num_tokens=all_rank_num_tokens,
        use_dp_padding=use_dp_padding,
        **({
            "routing_aux": routing_aux
        } if routing_aux is not None else {}),
    )

    if do_finalize:
        return [res]
    else:
        return res


@moe_custom_op.register_fake
def _(
    layer_idx,
    x,
    x_sf,
    is_swizzled,
    router_logits,
    do_finalize,
    output_dtype,
    all_rank_num_tokens,
    use_dp_padding,
    routing_aux=None,
):
    moe_layer = extract_extra_attrs(layer_idx)
    hidden_states = x if x_sf is None else Fp4QuantizedTensor(
        x, x_sf, is_swizzled)
    res = moe_layer.forward_fake(
        hidden_states,
        router_logits,
        do_finalize=do_finalize,
        output_dtype=output_dtype,
        all_rank_num_tokens=all_rank_num_tokens,
        use_dp_padding=use_dp_padding,
    )

    if do_finalize:
        return [res]
    else:
        return res


class MoE(MoEExecutionContractMixin, MoEWeightOwnerMixin,
          MoEEplbWeightLayoutMixin, nn.Module):
    """
    Fused Mixture of Experts (MoE) Layer interface.

    A complete layer that also happens to own expert weights, so it takes the
    scheduler-facing contract, weight-owner, and weight-side EPLB layout blocks
    from ``impl_blocks``. What is stated *here* is the complete-layer half --
    ``forward`` / ``forward_impl``, routing, reduce/allreduce, layer
    registration, and the EPLB forward-time orchestration the wrapper drives --
    plus this layer's own abstract contract, which ``MoEImplBase`` deliberately
    states differently.

    Args:
        num_experts (int): Number of experts in the MoE layer.
        top_k (int): Number of top experts to select for each input token.
        hidden_size (int): Size of the hidden state.
        intermediate_size (int): Size of the intermediate state.
        dtype (Optional[torch.dtype]): Data type for the weights.
        reduce_results (bool): Whether to reduce the results across devices.
        model_config (ModelConfig): Configuration object for the model.
        aux_stream_dict (Optional[Dict[AuxStreamType, torch.cuda.Stream]]): Auxiliary CUDA streams for overlapping.
    """

    # The other scheduler-facing defaults come from
    # ``MoEExecutionContractMixin``, so this class and ``MoEImplBase`` cannot
    # drift apart. This one cannot move there: its default needs
    # ``MoESchedulerKind``, defined in this module, and ``impl_blocks`` is
    # imported *by* this module.
    scheduler_kind: MoESchedulerKind = MoESchedulerKind.EXTERNAL_COMM
    supports_routing_aux: bool = False
    # Set by callers that compose a ``FUSED_COMM`` backend's globally combined
    # routed output themselves; read through ``returns_global_routed_output``.
    accepts_global_routed_output: bool = False
    # Set only inside ``load_balancer_overlap``; consumed by the next route.
    _load_balancer_overlap_fn: Optional[Callable[[], None]] = None

    @property
    def returns_global_routed_output(self) -> bool:
        """Whether ``forward`` returns the routed output already combined
        across the attention-TP group on every rank.

        Callers with ``reduce_results=False`` skip their routed all-reduce
        exactly when this is True; otherwise the output is a rank partial for
        that all-reduce. Layers that own their communication return False.
        """
        return False

    @classmethod
    @abstractmethod
    def can_implement(cls, p: MoEProblem, d: MoEDeployment) -> MoEEligibility:
        """Purely evaluate ``p`` and ``d`` without probing runtime state.

        Abstain rather than reject when a required problem field is unknown.
        """
        raise NotImplementedError(
            f"{cls.__name__} must implement can_implement method")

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
        aux_stream_dict: Optional[Dict[AuxStreamType,
                                       torch.cuda.Stream]] = None,
        weight_loading_mode: MoEWeightLoadingMode = MoEWeightLoadingMode.
        VANILLA,
        bias: bool = False,
        activation: MoEActivation = DEFAULT_MOE_ACTIVATION,
        layer_idx: Optional[int] = None,
        init_load_balancer: bool = True,
    ) -> None:
        from ...distributed import AllReduce

        super().__init__()
        self.routing_method = routing_method
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.weight_loading_mode = weight_loading_mode
        self.bias = bias
        self.dtype = dtype
        self.reduce_results = reduce_results
        self.layer_idx = layer_idx
        self.layer_idx_str = str(layer_idx) if layer_idx is not None else None
        # Intent only: a layer that owns kernels turns this into the ``act_*``
        # slots via ``install_activation_params`` against its own declaration.
        # ``ConfigurableMoE`` forwards it to the backend instead.
        self.activation = activation
        # ``ActivationType``, not a bare int: as an ``IntEnum`` it still reads as an
        # int for op schemas and tuning keys, and rejection messages get ``.name``.
        self.activation_type = ActivationType(activation.kind)
        # Note:
        # - for gated activations, there should be with gate and up projections, so the intermediate size should be expanded by 2.
        # - for non-gated activations, there is only one up projection (no gate projection), so the intermediate size should not be expanded.
        self.is_gated_activation = is_gated_activation(activation.kind)
        self.intermediate_size_expand_ratio = 2 if self.is_gated_activation else 1

        self._register_layer(model_config)

        # could be modified later
        self.quant_config = model_config.quant_config
        self.force_dynamic_quantization = getattr(model_config,
                                                  'force_dynamic_quantization',
                                                  False)

        self.cluster_rank = model_config.mapping.moe_cluster_rank
        self.cluster_size = model_config.mapping.moe_cluster_size
        self.smart_router = True if self.cluster_size > 1 else False

        self.rank = model_config.mapping.rank

        self.tp_rank = model_config.mapping.moe_tp_rank
        self.tp_size = model_config.mapping.moe_tp_size

        self.ep_size = model_config.mapping.moe_ep_size
        self.ep_rank = model_config.mapping.moe_ep_rank

        # Non-divisible EP divisibility is gated inside _init_load_balancer()
        # because the correct quantity to check depends on whether EPLB is
        # active (num_slots vs num_experts), and num_slots is only known
        # after the load balancer config is consulted.
        #
        # When init_load_balancer=False (the wrapper path, e.g. ConfigurableMoE
        # creating an inner backend), the wrapper is responsible for the
        # divisibility contract and we skip the check entirely — see
        # ConfigurableMoE._reject_non_divisible_ep_backend(), which runs it
        # against this backend's class once the backend exists. The wrapper's
        # own _init_load_balancer cannot: it runs before that.

        self.moe_backend = model_config.moe_backend
        self.use_dp = model_config.mapping.enable_attention_dp

        # All ranks participate in allreduce regardless of EP/TP combination
        self.mapping = model_config.mapping
        self.parallel_rank = self.mapping.tp_rank
        self.parallel_size = self.mapping.tp_size
        self.intermediate_size_per_partition = intermediate_size // self.tp_size

        self.all_reduce = None
        self.dummy_all_reduce = None
        # Debug function for eliminating imbalance during performance analysis.
        self.enable_dummy_allreduce = os.environ.get(
            "TRTLLM_ENABLE_DUMMY_ALLREDUCE", "0") == "1"
        if not self.use_dp and self.mapping.tp_size > 1:
            self.all_reduce = AllReduce(
                mapping=self.mapping,
                strategy=model_config.allreduce_strategy,
                dtype=self.dtype)
        if self.enable_dummy_allreduce:
            # Always NCCL: the model's strategy (e.g. TWOSHOT at TP 2/4)
            # rejects the 4-element dummy tensor.
            from tensorrt_llm.functional import AllReduceStrategy
            self.dummy_all_reduce = AllReduce(mapping=self.mapping,
                                              strategy=AllReduceStrategy.NCCL,
                                              dtype=self.dtype)
            if self.all_reduce is None:
                self.all_reduce = self.dummy_all_reduce

        # Initialize load balancer related attributes
        if init_load_balancer:
            self._init_load_balancer(model_config, aux_stream_dict)
        else:
            # When init_load_balancer=False, initialize minimal attributes
            # These will be synced from the parent wrapper (e.g., ConfigurableMoE) later
            self.aux_stream_dict = aux_stream_dict
            self.layer_load_balancer = None
            self.repeat_idx = 0
            self.repeat_count = 1
            _size, _start, _end = _compute_ep_partition(self.num_experts,
                                                        self.ep_size,
                                                        self.ep_rank)
            self.expert_size_per_partition = _size
            self.num_slots = self.num_experts
            self.slot_start = _start
            self.slot_end = _end
            self.initial_local_expert_ids = list(
                range(self.slot_start, self.slot_end))
            self.initial_global_assignments = list(range(self.num_experts))
            self.allreduce = None
            self._warmup_placement = None
            self._warmup_placement_index = None

        # The DWDP layout is not set here: ConfigurableMoE sizes a layer DWDP
        # manages once its backend exists (_decide_dwdp), and every other layer
        # keeps the layout above.
        self._init_perfect_router(model_config)

    def _init_dwdp_expert_layout(self) -> None:
        """Override the expert layout of a layer DWDP manages.

        ``ConfigurableMoE._decide_dwdp`` calls it for an eligible layer, after
        the backend exists and before the backend sync and ``create_weights``:
        ``mapping.moe_ep_size`` is 1 under DWDP, so the default layout would
        allocate every expert on every rank.  An invalid DwdpConfig raises
        here, on every rank alike, before any weight exists.
        ``fixup_moe_backends()`` at ``setup_dwdp()`` time later promotes the
        layout to the full composite-VA view (``ep_size = 1``,
        ``slot_start = 0``, ``slot_end = num_experts``).

        Sizes this layer from this rank's range ``[start, end)`` of the
        ``ExpertPartition`` the active ``DwdpManager`` computes for
        ``num_experts`` (``DwdpManager.expert_partition``): it allocates
        ``end - start`` rows, and the weight loaders put experts
        ``start .. end - 1`` into them.  Ranks may store different counts:
        the balanced partition (``num_experts_per_worker ==
        num_prefetch_experts == 0``) stores the floor or the ceil of
        ``num_experts / dwdp_size`` experts per rank, the larger counts on
        the lower ranks, and a capped strided partition cuts the last range
        short at ``num_experts``.  No rank allocates a row for an expert it
        does not store.  ``setup_dwdp`` checks every rank's rows against the
        same partition across the DWDP group.  This is a no-op when DWDP is
        not enabled (``get_global_dwdp_manager()`` returns ``None``).

        In a strided partition with ``num_prefetch_experts <
        num_experts_per_worker`` adjacent ranges overlap (redundancy), and
        ``lookup_owner`` picks the lowest-rank owner so reads of shared
        experts are deterministic.

        DWDP and MoE EPLB are mutually exclusive — DWDP swaps
        ``param.data`` to a composite-VA tensor at runtime, which the
        EPLB rebalancer would clobber.

        Raises:
            ValueError: The DwdpConfig gives no valid partition of
                ``num_experts`` experts over the DWDP group.
        """
        from tensorrt_llm._torch.pyexecutor.dwdp import get_global_dwdp_manager

        dwdp_manager = get_global_dwdp_manager()
        if dwdp_manager is None:
            return
        assert self.layer_load_balancer is None, (
            "DWDP and EPLB (MoE load balancer) cannot be used together. "
            "Disable one of dwdp_config or moe_load_balancer.")

        partition = dwdp_manager.expert_partition(self.num_experts)
        start, end = partition.range_of(dwdp_manager.dwdp_rank)
        self.num_slots = self.num_experts
        self.expert_size_per_partition = end - start
        # Only a load balancer reads it, and DWDP excludes one (above).
        self.initial_global_assignments = list(range(self.num_experts))
        # Storage range: row ``i`` holds expert ``start + i``.  The loaders
        # enumerate ``initial_local_expert_ids`` to pick the experts to load.
        self.slot_start = start
        self.slot_end = end
        self.initial_local_expert_ids = list(range(start, end))

    def _get_perfect_router_dtype(self) -> torch.dtype:
        if self.routing_method.routing_method_type in (
                RoutingMethodType.DeepSeekV3, RoutingMethodType.MiniMax2):
            return torch.float32
        return self.dtype if self.dtype is not None else torch.float32

    def _init_perfect_router(self, model_config: ModelConfig):
        # ENABLE_PERFECT_ROUTER=1 replaces the router logits before routing;
        # ENABLE_PERFECT_ROUTER=expert_ids replaces the routed expert ids after
        # routing. Both are for performance analysis only.
        perfect_router = os.environ.get("ENABLE_PERFECT_ROUTER", "0")
        self._enable_perfect_router = perfect_router == "1"
        self._enable_perfect_router_expert_ids = perfect_router == "expert_ids"
        # No MoE call routes more local tokens than this. It sizes the
        # expert-id table, which is built on the first call, not here: the
        # module may still be on the meta device.
        self._perfect_router_max_num_tokens = model_config.max_num_tokens
        if not self._enable_perfect_router:
            return

        precompute_common_perfect_router_logits(
            num_experts=self.num_experts,
            experts_per_token=self.routing_method.experts_per_token,
            moe_ep_size=self.ep_size,
            dtype=self._get_perfect_router_dtype(),
            routing_method=self.routing_method,
            ep_rank=self.ep_rank)

    def _maybe_get_perfect_router_logits(
            self,
            router_logits: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if router_logits is None or not self._enable_perfect_router:
            return router_logits

        num_tokens, num_experts = router_logits.shape
        return get_cached_perfect_router_logits(
            num_tokens=num_tokens,
            num_experts=num_experts,
            experts_per_token=self.routing_method.experts_per_token,
            moe_ep_size=self.ep_size,
            ep_rank=self.ep_rank,
            device=router_logits.device,
            dtype=router_logits.dtype,
            routing_method=self.routing_method)

    def _maybe_get_perfect_router_expert_ids(
            self, token_selected_experts: torch.Tensor) -> torch.Tensor:
        """Return balanced expert ids under ENABLE_PERFECT_ROUTER=expert_ids.

        The router still runs, so its cost is kept; only its expert ids are
        replaced, by a view of a cached table (see
        ``get_cached_perfect_router_expert_ids``). The routing scales are left
        as computed. Model outputs are wrong by design.
        """
        if not self._enable_perfect_router_expert_ids:
            return token_selected_experts

        num_tokens, experts_per_token = token_selected_experts.shape
        return get_cached_perfect_router_expert_ids(
            num_tokens=num_tokens,
            num_experts=self.num_experts,
            experts_per_token=experts_per_token,
            moe_ep_size=self.ep_size,
            ep_rank=self.ep_rank,
            max_num_tokens=self._perfect_router_max_num_tokens,
            device=token_selected_experts.device)

    def _init_load_balancer(
        self,
        model_config: ModelConfig,
        aux_stream_dict: Optional[Dict[AuxStreamType,
                                       torch.cuda.Stream]] = None,
    ):
        """Initialize load balancer related attributes."""
        from .moe_load_balancer import get_moe_load_balancer

        # Store aux_stream_dict for load balancer
        self.aux_stream_dict = aux_stream_dict

        # Initialize load balancer attributes
        self.layer_load_balancer = None
        self.repeat_idx = 0
        self.repeat_count = 1
        self._warmup_placement = None
        self._warmup_placement_index = None

        # Get global load balancer instance
        moe_load_balancer = get_moe_load_balancer()
        moe_load_balancer_config = model_config.moe_load_balancer

        # Standard EPLB checkpoints carry one expert id per physical slot.
        # Per-layer dynamic EPLB keeps checkpoint/source storage on the resident
        # axis H=E/EP; only the live kernel planes are widened to M=P/EP.
        per_layer_dynamic_eplb = (getattr(moe_load_balancer_config, "mode",
                                          None) == "per_layer_dynamic")
        if moe_load_balancer_config and not per_layer_dynamic_eplb:
            init_expert_size_per_partition = moe_load_balancer_config.num_local_slots
            self.initial_global_assignments = [
                (ep_rank * self.num_experts // self.ep_size + local_slot_id) %
                self.num_experts for ep_rank in range(self.ep_size)
                for local_slot_id in range(init_expert_size_per_partition)
            ]
        else:
            # Sequential resident mapping covers every logical expert exactly once.
            self.initial_global_assignments = list(range(self.num_experts))

        # Setup load balancer if available
        if moe_load_balancer:
            assert self._supports_load_balancer()
            assert self.use_dp and self.parallel_size > 1, "Load Balancer should be only used with ADP and EP > 1"
            assert moe_load_balancer_config is not None
            # EPLB provides uniform slot partition: every rank holds exactly
            # num_slots // ep_size slots, regardless of (num_experts % ep_size).
            # All backend kernels see uniform local-slot counts, so the
            # non-divisible-EP opt-in is irrelevant here. We only need
            # num_slots to divide ep_size for the slot partition to be uniform.
            if moe_load_balancer_config.num_slots % self.ep_size != 0:
                raise ValueError(
                    f"{type(self).__name__}: with EPLB enabled, num_slots "
                    f"({moe_load_balancer_config.num_slots}) must be divisible "
                    f"by ep_size ({self.ep_size}) so each rank holds the same "
                    f"number of slots.")
            top_k = self.routing_method.experts_per_token
            if per_layer_dynamic_eplb:
                validate_capacity = getattr(moe_load_balancer_config,
                                            "validate_expert_capacity", None)
                if callable(validate_capacity):
                    validate_capacity(self.num_experts)
                if self.num_experts % self.ep_size != 0:
                    raise ValueError(
                        f"{type(self).__name__}: per-layer dynamic EPLB requires "
                        f"num_experts ({self.num_experts}) divisible by ep_size "
                        f"({self.ep_size}) so resident H is rank-identical.")
                self.expert_size_per_partition = self.num_experts // self.ep_size
            else:
                self.expert_size_per_partition = moe_load_balancer_config.num_local_slots

            # Add this layer to the load balancer. slot_count_per_rank is the
            # compute capacity M for per-layer dynamic mode and the ordinary local
            # slot count for standard mode.
            aux_stream = getattr(self, '_get_load_balancer_aux_stream',
                                 lambda: None)()
            slot_count_per_rank = (moe_load_balancer_config.num_local_slots
                                   if per_layer_dynamic_eplb else
                                   self.expert_size_per_partition)
            self.layer_load_balancer = moe_load_balancer.add_layer(
                self.num_experts,
                top_k,
                slot_count_per_rank,
                aux_stream=aux_stream)

            self.repeat_count = self.layer_load_balancer.get_repeat_count()

            # Handle initial global assignments
            get_initial_assignments = getattr(
                moe_load_balancer_config,
                "get_layer_initial_global_assignments",
                None,
            )
            loaded_initial_global_assignments = (get_initial_assignments(
                self.layer_idx) if callable(get_initial_assignments) else None)
            self.num_slots = moe_load_balancer_config.num_slots

            if loaded_initial_global_assignments is not None:
                assert isinstance(loaded_initial_global_assignments, list)
                assert len(loaded_initial_global_assignments) == self.num_slots
                assert self.num_slots >= self.num_experts
                assert set(loaded_initial_global_assignments) == set(
                    range(self.num_experts))
                self.initial_global_assignments = loaded_initial_global_assignments

            self.layer_load_balancer.set_initial_weight_assignments(
                self.initial_global_assignments)

            warmup_placement = getattr(moe_load_balancer, "warmup_placement",
                                       None)
            if warmup_placement is not None:
                self._warmup_placement = warmup_placement
                self._warmup_placement_index = warmup_placement.register_layer(
                    self,
                    self.layer_load_balancer,
                    self.num_experts,
                    top_k,
                    self.expert_size_per_partition,
                    self.initial_global_assignments,
                    row_space=model_config.moe_row_space,
                    rows_per_request=model_config.moe_row_space_rows_per_request
                )

            from tensorrt_llm.logger import logger
            logger.info(
                f"MoE load balancer enabled. num_experts = {self.num_experts}, "
                f"num_slots = {self.num_slots}, ep_size = {self.ep_size}")
            logger.info(
                f"initial_global_assignments (layer {self.layer_idx}) = {self.initial_global_assignments}"
            )

            # Source/checkpoint boundaries are resident H in per-layer dynamic
            # mode. The layer manager separately owns compute slots M.
            self.slot_start = self.ep_rank * self.expert_size_per_partition
            self.slot_end = self.slot_start + self.expert_size_per_partition
            self.initial_local_expert_ids = self.initial_global_assignments[
                self.slot_start:self.slot_end]
            assert len(
                self.initial_local_expert_ids) == self.expert_size_per_partition
        else:
            # No EPLB: each rank gets a ceil/floor slice of num_experts.
            # Only backends that have validated their dispatch/combine paths
            # for the ceil/floor partition may opt in; others fail fast with
            # an actionable error pointing at EPLB as the simpler escape.
            if (self.num_experts % self.ep_size != 0
                    and not type(self)._supports_non_divisible_ep):
                raise ValueError(
                    f"{type(self).__name__} does not support non-divisible EP: "
                    f"num_experts ({self.num_experts}) must be divisible by "
                    f"ep_size ({self.ep_size}). Enable EPLB with num_slots "
                    f"divisible by ep_size, or override "
                    f"`_supports_non_divisible_ep = True` on the subclass "
                    f"after verifying the kernel/comm path handles ceil/floor "
                    f"partitioning.")
            # Fallback: ceil/floor distribution across ranks.
            # Ranks 0..remainder-1 each hold (base+1) experts; remaining ranks hold base.
            _size, _start, _end = _compute_ep_partition(self.num_experts,
                                                        self.ep_size,
                                                        self.ep_rank)
            self.expert_size_per_partition = _size
            self.num_slots = self.num_experts
            self.slot_start = _start
            self.slot_end = _end
            self.initial_local_expert_ids = self.initial_global_assignments[
                self.slot_start:self.slot_end]
            assert len(
                self.initial_local_expert_ids) == self.expert_size_per_partition

        # Setup AllReduce for dynamic routing if needed
        if self._using_dynamic_load_balancer():
            from tensorrt_llm.functional import AllReduceStrategy

            from ...distributed import AllReduce
            self.allreduce = AllReduce(mapping=model_config.mapping,
                                       strategy=AllReduceStrategy.NCCL)
        else:
            self.allreduce = None

    def _get_load_balancer_aux_stream(self) -> Optional[torch.cuda.Stream]:
        """Get auxiliary stream for load balancer from aux_stream_dict.

        Returns the MoeBalancer stream from aux_stream_dict if available.
        """
        if self.aux_stream_dict is not None:
            return self.aux_stream_dict.get(AuxStreamType.MoeBalancer)
        return None

    def _load_balancer_start_wait_gpu_stage(self, is_first_call: bool):
        """Start waiting for GPU stage in load balancer."""
        if self._using_dynamic_load_balancer() and is_first_call:
            balancer: "SingleLayerMoeLoadBalancer" = self.layer_load_balancer
            balancer.start_wait_gpu_stage()

    def _load_balancer_done_wait_gpu_stage(self, is_first_call: bool):
        """Mark GPU wait stage as done in load balancer."""
        if self._using_dynamic_load_balancer() and is_first_call:
            balancer: "SingleLayerMoeLoadBalancer" = self.layer_load_balancer
            balancer.done_wait_gpu_stage()

    def _load_balancer_update_statistic(self,
                                        token_selected_experts: torch.Tensor,
                                        is_first_call: bool,
                                        is_last_call: bool,
                                        ignore_allreduce: bool = False):
        """
        Update load balancer statistics.

        Args:
            token_selected_experts: The selected experts of all tokens, has shape of [tokenCount * topK]
            is_first_call: Whether this is the first call for the same weights
            is_last_call: Whether this is the last call for the same weights
            ignore_allreduce: Whether to ignore allreduce, if True, only update local statistics, need call _load_balancer_get_local_statistic_tensor to get the local statistic tensor and then do external allgather and then call _load_balancer_update_statistic_with_gathered_statistic to update the global statistics. NVLINKTwoSided supports this.
        """
        if self._load_balancer_records_statistics():
            balancer: "SingleLayerMoeLoadBalancer | AdaptiveMoeLayerLoadBalancer" = self.layer_load_balancer
            if ignore_allreduce:
                balancer.update_local_statistic(token_selected_experts,
                                                is_first_stage=is_first_call,
                                                is_last_stage=is_last_call)
            else:
                balancer.update_statistic_with_local_ids(
                    token_selected_experts,
                    is_first_stage=is_first_call,
                    is_last_stage=is_last_call,
                    allreduce=self.allreduce)

    def _load_balancer_wait_for_statistic_allreduce(self) -> None:
        """Order the current stream after the statistic allreduce.

        Issued right before a fused-communication MoE kernel launch: by the
        backend's ``run_moe`` through ``MoERunContext.before_launch`` when it
        declares ``takes_before_launch``, otherwise by the scheduler before
        ``run_moe``. See
        SingleLayerMoeLoadBalancer.wait_for_statistic_allreduce.
        """
        if self._using_dynamic_load_balancer():
            balancer: "SingleLayerMoeLoadBalancer" = self.layer_load_balancer
            balancer.wait_for_statistic_allreduce()

    @contextlib.contextmanager
    def load_balancer_overlap(self,
                              overlap_fn: Callable[[], None]) -> Iterator[None]:
        """Run ``overlap_fn`` inside the next load-balancer route call.

        A per-layer dynamic EPLB layer calls it after the copy stream has been
        submitted and before the routes are returned, so independent
        main-stream work such as shared experts overlaps planning and the
        helper-weight copy. Only the first route call consumes it, and it is
        cleared on every exit; if no route call consumes it, the caller still
        owns that work. Every EP rank must install the same function.

        The scope brackets the layer's complete routed call, so it is also
        that layer's parent MoE graph scope while the breakable prefill
        runner warms up or captures one.
        """
        if not callable(overlap_fn):
            raise TypeError("overlap_fn must be callable")
        self._load_balancer_overlap_fn = overlap_fn
        try:
            balancer = self.layer_load_balancer
            if is_parent_moe_graph_enabled() and getattr(
                    balancer, "produces_replica_plan", False):
                planner: "PerLayerDynamicMoeLayerLoadBalancer" = balancer
                with planner.use_parent_moe_graph():
                    yield
            else:
                yield
        finally:
            self._load_balancer_overlap_fn = None

    def _warmup_placement_route_counters(self, row_offset: Optional[int]):
        """This layer's warmup placement counters for a routing launch that counts its own picks
        (``row_offset``: the chunk's first row in the forward; None for rows already counted), or
        None when the placement does not learn the layer."""
        if self._warmup_placement_index is None or row_offset is None:
            return None
        return self._warmup_placement.route_counters(
            self._warmup_placement_index, row_offset)

    def _load_balancer_count_warmup(self, token_selected_experts: torch.Tensor,
                                    router_logits: Optional[torch.Tensor],
                                    row_offset: Optional[int]) -> None:
        """Count this chunk's picks for the warmup placement in a separate launch (while it
        learns; inside a captured graph the launch exits on the device flag once frozen)."""
        if self._warmup_placement_index is None or row_offset is None:
            return
        counters = self._warmup_placement.counters(self._warmup_placement_index,
                                                   row_offset)
        if counters is None:
            return
        from .moe_warmup_placement import count_routing
        count_routing(token_selected_experts, counters, router_logits)

    def _load_balancer_route(self,
                             token_selected_experts: torch.Tensor,
                             use_dp: bool,
                             token_final_scales: Optional[torch.Tensor] = None,
                             quantize: Optional[tuple] = None) -> torch.Tensor:
        """Route tokens and enqueue a per-layer dynamic replica plan when enabled.

        ``token_final_scales`` lets a balancer that stages routes for the
        backend write the gate weights beside the slots; a balancer that does
        not take them is called without them. ``quantize`` (a backend's
        ``(x, global_scale, x_fp4, x_sf)``) is quantized in the route's launch
        by such a balancer.
        """
        if not self.layer_load_balancer:
            return token_selected_experts

        kwargs = {}
        if token_final_scales is not None and self.layer_load_balancer.stages_routes:
            kwargs["token_final_scales"] = token_final_scales
        if quantize is not None:
            kwargs["quantize"] = quantize
        overlap_fn = self._load_balancer_overlap_fn
        if overlap_fn is not None:
            self._load_balancer_overlap_fn = None
            kwargs["overlap_fn"] = overlap_fn
        return self.layer_load_balancer.route(token_selected_experts, use_dp,
                                              **kwargs)

    def _load_balancer_records_statistics(self) -> bool:
        """Whether the layer's load balancer records the routed experts."""
        return bool(self.layer_load_balancer
                    and self.layer_load_balancer.records_statistics())

    def _load_balancer_uses_replica_plan(self) -> bool:
        """Whether routing is produced by the per-layer dynamic device planner."""
        return bool(self.layer_load_balancer
                    and self.layer_load_balancer.produces_replica_plan)

    def _load_balancer_start_set_cpu_stage(self, is_last_call: bool):
        """Start CPU stage in load balancer."""
        # A per-layer dynamic EPLB layer plans every chunk and releases that
        # chunk's replica plan here, after the chunk's MoE kernel.
        if self._load_balancer_uses_replica_plan() or (
                self._using_dynamic_load_balancer() and is_last_call):
            balancer: "SingleLayerMoeLoadBalancer | PerLayerDynamicMoeLayerLoadBalancer" = self.layer_load_balancer
            balancer.start_set_cpu_stage()

    def _load_balancer_done_set_cpu_stage(self, is_last_call: bool):
        """Mark CPU stage as done in load balancer."""
        if self._using_dynamic_load_balancer() and is_last_call:
            balancer: "SingleLayerMoeLoadBalancer" = self.layer_load_balancer
            balancer.done_set_cpu_stage()

    def _load_balancer_get_local_statistic_tensor(self):
        """Get local statistic tensor from load balancer."""
        if self._using_dynamic_load_balancer():
            balancer: "SingleLayerMoeLoadBalancer" = self.layer_load_balancer
            return balancer.get_local_statistic_tensor()
        return None

    def _load_balancer_update_statistic_with_gathered_statistic(
            self, gathered_statistic):
        """Update load balancer with gathered statistics."""
        if self._using_dynamic_load_balancer():
            balancer: "SingleLayerMoeLoadBalancer" = self.layer_load_balancer
            balancer.update_statistic_with_gathered_statistic(
                gathered_statistic)

    def _register_layer(self, model_config: ModelConfig):
        self.register_to_config = False
        if model_config is not None and self.layer_idx_str is not None:
            if "moe_layers" not in model_config.extra_attrs:
                model_config.extra_attrs["moe_layers"] = {}
            suffix = 0
            # ``layer_idx`` is local to a model stack, while one-model
            # speculative decoding shares this registry across target and
            # draft modules. Preserve every module under a stable unique key.
            while self.layer_idx_str in model_config.extra_attrs["moe_layers"]:
                self.layer_idx_str = str(self.layer_idx) + f"_{suffix}"
                suffix += 1
            model_config.extra_attrs["moe_layers"][
                self.layer_idx_str] = weakref.ref(self)
            self.register_to_config = True

    # ``create_weights`` / ``load_weights`` are implemented in
    # ``MoEWeightOwnerMixin``, shared with ``MoEImplBase``.

    @abstractmethod
    def quantize_input(
        self,
        x: Union[torch.Tensor, Fp4QuantizedTensor],
        **kwargs,
    ) -> Union[Tuple[torch.Tensor, Optional[torch.Tensor]], Dict]:
        """
        Quantize input tensor - unified interface for all MoE backends

        NOTE: This is a temporary interface. In the future, this method should be moved
        to the MoEBackend interface as part of the backend abstraction layer.

        This method handles quantization of input tensors before MoE computation.
        All MoE backend implementations must override this method to implement their
        specific quantization logic.

        Args:
            x: Input tensor [num_tokens, hidden_size] or Fp4QuantizedTensor
            **kwargs: Backend-specific arguments (e.g., token_selected_experts, workspace, etc.)

        Returns:
            Tuple[torch.Tensor, Optional[torch.Tensor]] or Dict:
                (quantized_x, scaling_factors)
                where scaling_factors should be reshaped to 2D if applicable

        Examples:
            Simple backends (Cutlass, WideEP, TRTLLMGen):
                return x_quantized, x_sf  # x_sf is 2D or None
        """
        raise NotImplementedError

    @abstractmethod
    def run_moe(
        self,
        ctx: MoERunContext,
        *,
        workspace: Optional[dict] = None,
    ) -> torch.Tensor:
        """
        Unified MoE computation interface.

        Every value the caller genuinely produces travels in ``ctx``; every
        fact the comm layer decided for this forward travels in
        ``ctx.comm_plan``. Backends read only the fields they need, so adding a
        backend never requires touching the scheduler.

        Args:
            ctx: Inputs for this forward. ``token_selected_experts`` holds
                expert slots rather than expert IDs when EPLB is enabled.
            workspace: Scratch the backend itself allocated, via
                ``get_workspaces``; the scheduler owns only its lifetime,
                because one allocation is reused across chunks and alternated
                between streams and so outlives a single call. Only backends
                declaring ``requires_run_moe_workspace`` receive one.
                ``MoEImplBase.run_moe`` deliberately omits this parameter: it
                describes the state after that lifetime moves inside the impl,
                which happens as each impl moves onto that base
                (TRTLLM-14958, TRTLLM-14960..14969). Keyword-only here so that
                removing it is a mechanical change to named call sites rather
                than a silent re-binding of a positional argument.

        Returns:
            torch.Tensor: MoE computation result [num_tokens, hidden_size]
        """
        raise NotImplementedError

    @abstractmethod
    def forward_impl(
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
        raise NotImplementedError

    # ``forward_fake`` is implemented in ``MoEExecutionContractMixin``.

    def can_return_unfinalized_output(self, num_tokens: int) -> bool:
        """Whether a forward of ``num_tokens`` tokens returns unfinalized expert rows."""
        del num_tokens
        return self.supports_unfinalized_output()

    # Sub class is not allowed to override forward.
    # This is universal interface for all MoE backends
    @final
    def forward(
        self,
        x: Union[torch.Tensor, Fp4QuantizedTensor],
        router_logits: torch.Tensor,
        do_finalize: bool = True,
        output_dtype: Optional[torch.dtype] = None,
        all_rank_num_tokens: Optional[List[int]] = None,
        use_dp_padding: Optional[bool] = None,
        **kwargs,
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        if kwargs.get(
                "routing_aux") is not None and not self.supports_routing_aux:
            raise NotImplementedError(
                f"{type(self).__name__} does not support per-token routing auxiliary data"
            )
        if not do_finalize and (is_torch_compiling()
                                or torch.compiler.is_compiling()):
            # The graph op hides input quantization and the runner from the tracer.
            backend = getattr(self, "backend", self)
            backend.validate_compiled_unfinalized_output()
        router_logits = self._maybe_get_perfect_router_logits(router_logits)
        if self.register_to_config and is_torch_compiling():
            # Routed-expert MoE LoRA is fused into torch.ops.trtllm.fused_moe
            # via lora_params, but the trtllm::moe_custom_op graph path used here
            # cannot carry lora_params. Dropping it silently would apply no LoRA,
            # so reject instead. _moe_lora_enabled is only set by backends that
            # fuse MoE LoRA, so other backends are unaffected.
            if getattr(self, "_moe_lora_enabled", False):
                raise RuntimeError(
                    "Routed-expert MoE LoRA is not supported together with "
                    "`register_to_config` + `torch.compile` (the "
                    "`trtllm::moe_custom_op` graph path cannot carry LoRA "
                    "adapter pointers). Disable `register_to_config`/"
                    "torch.compile for this model, or remove the MoE modules "
                    "from `lora_config.lora_target_modules`.")
            if kwargs.get("prerouted") is not None:
                raise NotImplementedError(
                    "the `trtllm::moe_custom_op` graph path cannot carry prerouted routing"
                )
            if kwargs.get("lamport_fc2_out") is not None:
                raise NotImplementedError(
                    "the `trtllm::moe_custom_op` graph path cannot carry a Lamport FC2 output"
                )
            hidden_states = x.fp4_tensor if isinstance(
                x, Fp4QuantizedTensor) else x
            x_sf = x.scaling_factor if isinstance(x,
                                                  Fp4QuantizedTensor) else None
            is_swizzled = x.is_sf_swizzled if isinstance(
                x, Fp4QuantizedTensor) else False

            res = moe_custom_op(
                self.layer_idx_str,
                hidden_states,
                x_sf,
                is_swizzled,
                router_logits,
                do_finalize,
                output_dtype,
                all_rank_num_tokens,
                use_dp_padding,
                routing_aux=kwargs.get("routing_aux"),
            )
            if do_finalize:
                return res[0]
            else:
                return res
        else:
            return self.forward_impl(
                x,
                router_logits,
                do_finalize=do_finalize,
                output_dtype=output_dtype,
                all_rank_num_tokens=all_rank_num_tokens,
                use_dp_padding=use_dp_padding,
                **kwargs,
            )

    @property
    def enable_alltoall(self):
        """ enable_alltoall (bool): whether to enable alltoall instead of allgather/reducescatter

        Layer-level, not part of the execution-unit contract: the answer follows
        from the communication strategy the layer owns, and ``ConfigurableMoE``
        overrides it from ``self.comm``.
        """
        return False

    @property
    def has_comm_strategy(self) -> bool:
        """ has_comm_strategy (bool): whether the layer holds a communication strategy """
        return False

    def can_use_deep_ep_direct_metadata(
            self, supports_post_quant_dispatch: bool) -> bool:
        """Return whether this backend instance can consume DeepEP counts directly.

        ``can_implement`` and ``capabilities`` remain pure construction-time
        declarations. This query is instance-level because the complete fast
        path also depends on the selected quantization method, finalize fusion,
        and rollback controls.
        """
        del supports_post_quant_dispatch
        return False

    def reducescatter_or_allreduce(
        self,
        inputs,
        all_rank_num_tokens: Optional[List[int]] = None,
        use_dp_padding: Optional[bool] = None,
    ):
        """
        Common helper for TP and EP in subclasses of the MoE module.
        """
        outputs = inputs
        if self.parallel_size > 1 and not self.enable_alltoall:
            if self.use_dp:
                outputs = reducescatter(
                    inputs,
                    self.mapping,
                    dim=0,
                    sizes=None if use_dp_padding else all_rank_num_tokens)
            elif self.reduce_results:
                outputs = self.all_reduce(inputs)
        return outputs

    def dummy_allreduce(self):
        assert self.enable_dummy_allreduce and self.dummy_all_reduce is not None, "Dummy allreduce is not enabled"
        """
        Debug function for eliminating imbalance during performance analysis.
        Creates a small dummy tensor and performs allreduce to synchronize processes
        and eliminate timing imbalances for more accurate profiling measurements.
        """
        dummy_tensor = torch.zeros(4, dtype=torch.float32, device="cuda")
        dummy_tensor = self.dummy_all_reduce(dummy_tensor)
        return dummy_tensor

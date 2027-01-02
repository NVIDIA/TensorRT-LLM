# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
import warnings
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, Callable, Dict, Optional, Type

import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._utils import is_sm_100f
from tensorrt_llm.llmapi.utils import enable_llm_debug

from ...cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if TYPE_CHECKING:
    from .impl_contract import MoESortTables
    from .moe_warmup_placement import RouteCounters

# Global cache for perfect router logits shared across MoE modules
_PERFECT_ROUTER_LOGITS_CACHE = {}
# Global cache for perfect router expert-id tables shared across MoE modules,
# keyed by expert geometry, sender rank, token bound and device
_PERFECT_ROUTER_EXPERT_IDS_CACHE = {}


def _get_perfect_router_cache_signature(routing_method):
    """Return the planner-specific fields that affect cached perfect-router logits."""
    planner = _get_perfect_router_planner(routing_method)
    return planner.get_cache_signature(routing_method)


def _get_perfect_router_cache_key(num_tokens, num_experts, experts_per_token,
                                  moe_ep_size, ep_rank, dtype, routing_method):
    """Build a stable cache key for synthetic perfect-router logits."""
    return (num_tokens, num_experts, experts_per_token, moe_ep_size, ep_rank,
            dtype, *_get_perfect_router_cache_signature(routing_method))


@dataclass(frozen=True)
class PerfectRouterRequest:
    """Bundle the inputs needed to synthesize perfect-router logits.

    Attributes:
        num_tokens: Number of local tokens on the current EP rank.
        num_experts: Total number of experts across all EP ranks.
        experts_per_token: Number of experts selected for each token.
        moe_ep_size: Number of EP ranks participating in the all-to-all.
        ep_rank: Sender EP rank. Used to rotate the ideal receiver timeline.
        device: Device where the synthesized logits should live.
        dtype: Output dtype for the synthesized logits tensor.
    """
    num_tokens: int
    num_experts: int
    experts_per_token: int
    moe_ep_size: int
    ep_rank: int
    device: torch.device
    dtype: torch.dtype


@dataclass(frozen=True)
class _TokenGroupBeamState:
    """One beam-search candidate for DeepSeekV3 group planning."""

    assignments: tuple[int, ...]
    active_groups: tuple[int, ...]
    group_counts: dict[int, int]
    mismatch_total: int
    preference_total: int


def get_perfect_router_cache_stats():
    """Get statistics about the perfect router cache."""
    global _PERFECT_ROUTER_LOGITS_CACHE

    if not _PERFECT_ROUTER_LOGITS_CACHE:
        return {
            "cache_size": 0,
            "memory_usage_mb": 0.0,
            "cached_batch_sizes": []
        }

    total_memory = 0
    cached_batch_sizes = []

    for cache_key, logits in _PERFECT_ROUTER_LOGITS_CACHE.items():
        total_memory += logits.numel() * logits.element_size()
        cached_batch_sizes.append(cache_key[0])

    return {
        "cache_size": len(_PERFECT_ROUTER_LOGITS_CACHE),
        "memory_usage_mb": total_memory / (1024 * 1024),
        "cached_batch_sizes": sorted(list(set(cached_batch_sizes)))
    }


def precompute_common_perfect_router_logits(num_experts: int,
                                            experts_per_token: int,
                                            moe_ep_size: int,
                                            dtype: torch.dtype,
                                            routing_method,
                                            ep_rank: int = 0):
    """
    Pre-compute logits for common batch sizes to avoid first-time computation overhead.

    The cache is keyed by routing signature, dtype, EP size, and sender rank, so
    this helper only fills in entries that are missing for the current setup.

    Args:
        num_experts: Total number of experts across all EP ranks.
        experts_per_token: Number of experts selected for each token.
        moe_ep_size: Number of EP ranks participating in routing.
        dtype: Dtype used for the synthesized logits.
        routing_method: Routing method whose perfect-router planner will be used.
        ep_rank: Sender EP rank used to rotate the routing assignment stream
            across ranks.
    """
    # Common batch sizes for different scenarios
    common_batch_sizes = [
        1,
        2,
        4,
        8,
        16,
        32,
        64,
        128,
        256,
        384,
        512,
        640,
        768,
        1024,
        1536,
        2048,
        3072,
        4096,
        5120,
        6144,
        7168,
        8192  # Common sizes
    ]

    missing_batch_sizes = [
        num_tokens
        for num_tokens in common_batch_sizes if _get_perfect_router_cache_key(
            num_tokens, num_experts, experts_per_token, moe_ep_size, ep_rank,
            dtype, routing_method) not in _PERFECT_ROUTER_LOGITS_CACHE
    ]
    if not missing_batch_sizes:
        return

    print(
        f"Precomputing perfect router logits for {len(missing_batch_sizes)} common batch sizes (ep_rank={ep_rank})..."
    )

    # Precompute logits for common batch sizes using global cache
    for num_tokens in missing_batch_sizes:
        try:
            # Use the global cache function which will handle CPU computation and caching
            get_cached_perfect_router_logits(
                num_tokens=num_tokens,
                num_experts=num_experts,
                experts_per_token=experts_per_token,
                moe_ep_size=moe_ep_size,
                ep_rank=ep_rank,
                device=torch.device('cpu'),  # Precompute on CPU
                dtype=dtype,
                routing_method=routing_method)

        except Exception as e:
            # Skip this batch size if computation fails
            print(
                f"Warning: Failed to precompute logits for batch size {num_tokens}: {e}"
            )
            continue

    # Print cache statistics
    final_stats = get_perfect_router_cache_stats()
    print(
        f"Perfect router cache initialized: {final_stats['cache_size']} entries, "
        f"{final_stats['memory_usage_mb']:.2f} MB memory usage")


def get_cached_perfect_router_logits(num_tokens: int, num_experts: int,
                                     experts_per_token: int, moe_ep_size: int,
                                     ep_rank: int, device: torch.device,
                                     dtype: torch.dtype,
                                     routing_method) -> torch.Tensor:
    """
    Return cached perfect-router logits, computing and caching them on demand.

    The same cache is shared across MoE modules. A request is uniquely identified
    by the token count, expert geometry, dtype, sender rank, and the planner
    signature derived from the routing method.

    Args:
        num_tokens: Number of local tokens on the current rank.
        num_experts: Total number of experts across all EP ranks.
        experts_per_token: Number of experts selected for each token.
        moe_ep_size: Number of EP ranks.
        ep_rank: Sender EP rank used to rotate the routing assignment stream.
        device: Device where the caller wants to consume the logits.
        dtype: Dtype for the synthesized logits.
        routing_method: Routing method whose planner defines the synthetic logits.
    """
    global _PERFECT_ROUTER_LOGITS_CACHE

    # Planners may mutate the routing method in place (for example by replacing
    # the learned bias callable with a zero-bias version). Keep that mutation
    # active even on cache hits.
    _get_perfect_router_planner(routing_method).prepare_routing_method_in_place(
        routing_method, device)

    cache_key = _get_perfect_router_cache_key(num_tokens, num_experts,
                                              experts_per_token, moe_ep_size,
                                              ep_rank, dtype, routing_method)

    if cache_key in _PERFECT_ROUTER_LOGITS_CACHE:
        # Return cached logits moved to the correct device
        cached_logits = _PERFECT_ROUTER_LOGITS_CACHE[cache_key]
        if cached_logits.device != device:
            cached_logits = cached_logits.to(device)
            # Update cache with device-specific version for future use
            _PERFECT_ROUTER_LOGITS_CACHE[cache_key] = cached_logits
        return cached_logits
    else:
        # Compute and cache new logits
        logits = create_load_balanced_logits(
            num_tokens=num_tokens,
            num_experts=num_experts,
            experts_per_token=experts_per_token,
            moe_ep_size=moe_ep_size,
            ep_rank=ep_rank,
            device=device,
            dtype=dtype,
            routing_method=routing_method)

        _PERFECT_ROUTER_LOGITS_CACHE[cache_key] = logits
        return logits


def get_cached_perfect_router_expert_ids(num_tokens: int, num_experts: int,
                                         experts_per_token: int,
                                         moe_ep_size: int, ep_rank: int,
                                         max_num_tokens: int,
                                         device: torch.device) -> torch.Tensor:
    """
    Return perfectly balanced expert ids for ``num_tokens`` local tokens.

    This is the ``ENABLE_PERFECT_ROUTER=expert_ids`` counterpart of
    ``get_cached_perfect_router_logits``: instead of synthesizing logits for
    the routing method to consume, it replaces the routed expert ids after
    routing. It therefore also covers routers whose ids do not come from the
    logits (DeepSeek-V4 hash layers) and needs no per-token-count planning.

    The ids follow ``FlatTopKPerfectRouterPlanner._get_balanced_expert_indices``:
    slot ``t * experts_per_token + j``, rotated by ``ep_rank``, goes to EP rank
    ``slot % moe_ep_size`` and to expert ``(slot // moe_ep_size) %
    (num_experts // moe_ep_size)`` on it. A slot's expert depends only on its
    own index, so the ids for ``n`` tokens are the leading ``n`` rows of a
    longer table. One table of ``max_num_tokens`` rows per geometry, bound and
    device is built on the first call and never replaced, so CUDA graphs
    captured later keep reading valid memory. Every call returns a view of its
    leading rows, with no kernel launch.

    Args:
        num_tokens: Number of local tokens on the current EP rank.
        num_experts: Total number of experts across all EP ranks.
        experts_per_token: Number of experts selected for each token.
        moe_ep_size: Number of EP ranks.
        ep_rank: Sender EP rank used to rotate the assignment stream.
        max_num_tokens: Upper bound on ``num_tokens`` in every call; it sizes
            the table.
        device: Device of the routed expert ids.

    Returns:
        torch.Tensor: Contiguous int32 expert ids of shape
        ``[num_tokens, experts_per_token]``.

    Raises:
        ValueError: If ``num_tokens`` exceeds ``max_num_tokens``.
        RuntimeError: If the table would be built while a CUDA graph is being
            captured.
    """
    if num_tokens > max_num_tokens:
        raise ValueError(
            f"ENABLE_PERFECT_ROUTER=expert_ids got {num_tokens} tokens in one "
            f"MoE call, more than max_num_tokens ({max_num_tokens}), which "
            "sizes its expert-id table")
    cache_key = (num_experts, experts_per_token, moe_ep_size, ep_rank,
                 max_num_tokens, device)
    table = _PERFECT_ROUTER_EXPERT_IDS_CACHE.get(cache_key)
    if table is None:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "ENABLE_PERFECT_ROUTER=expert_ids builds its expert-id table on "
                "the first MoE call, which must run before CUDA graph capture")
        table = FlatTopKPerfectRouterPlanner._get_balanced_expert_indices(
            max_num_tokens, num_experts, experts_per_token, moe_ep_size,
            ep_rank, device).to(torch.int32)
        if table.is_cuda:
            # Other streams, such as the MoE chunking aux stream, read the
            # table without waiting for the stream that built it.
            torch.cuda.current_stream(table.device).synchronize()
        _PERFECT_ROUTER_EXPERT_IDS_CACHE[cache_key] = table
    return table[:num_tokens]


# The type of method in top-K routing, for use in torch custom op
# Please keep this in sync with the counterpart defined in cpp/tensorrt_llm/kernels/moe/trtllmGen/runner.h
class RoutingMethodType(IntEnum):
    # Default: Softmax -> TopK
    Default = 0,
    # Renormalize: TopK -> Softmax
    Renormalize = 1,
    # DeepSeekV3: Sigmoid -> RoutingBiasAdd -> Top2 in group -> Top4 groups -> Top8 experts from the Top4 groups
    DeepSeekV3 = 2,
    # Llama4: Top1 -> Sigmoid
    Llama4 = 3,
    # Qwen3: Softmax -> TopK -> Renormalize
    RenormalizeNaive = 4,
    # MiniMaxM2: Sigmoid -> RoutingBiasAdd -> TopK -> Renormalize(without bias)
    MiniMax2 = 5,
    # SigmoidRenorm: Sigmoid -> TopK -> Renormalize
    SigmoidRenorm = 6,
    # DeepSeek-V4
    DeepSeekV4 = 7,
    # Unspecified
    Unspecified = 8,


class BaseMoeRoutingMethod(nn.Module):

    def apply(
        self,
        _router_logits,
        _input_ids,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Applies the routing method to the router logits.
        Router logits are usually the output of the router Linear layer, but can be any type for more complex routing methods.
        Returns (token_selected_experts: torch.Tensor<int32>, token_final_scales: torch.Tensor<float32>):
            token_selected_experts: shape (num_tokens, experts_per_token).
                It is a list of selected expert indices for each token
            token_final_scales: shape (num_tokens, experts_per_token). May be None
                It contains a final scaling/weighting factor applied to the output of each selected expert before summing the results
        """
        raise NotImplementedError("Subclasses must implement this method")

    def apply_with_aux(
        self,
        router_logits: torch.Tensor,
        input_ids: Optional[torch.Tensor],
        routing_aux: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Route with token-aligned auxiliary data supplied by the model.

        ``routing_aux`` shares the logits' token dimension; the routing method
        defines its dtype and remaining dimensions. Unsupported methods raise.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support auxiliary routing data")

    def apply_with_sort(
        self,
        router_logits: torch.Tensor,
        local_expert_offset: int,
        local_num_experts: int,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor, "MoESortTables"]]:
        """Route with a kernel that also writes ``moe_sort``'s tables.

        Returns ``apply``'s ``(token_selected_experts, token_final_scales)``
        and the ``moe_sort`` outputs of experts ``[local_expert_offset,
        local_expert_offset + local_num_experts)``, or ``None`` when no such
        kernel serves this routing and these logits.
        """
        return None

    def serves_with_sort(
        self,
        num_tokens: int,
        num_experts: int,
        local_expert_offset: int,
        local_num_experts: int,
        device: torch.device,
    ) -> bool:
        """Whether :meth:`apply_with_sort` routes ``num_tokens`` tokens of
        ``num_experts`` contiguous FP32 router logits on ``device`` for experts
        ``[local_expert_offset, local_expert_offset + local_num_experts)``.

        Describes eager forwards only: :meth:`apply_with_sort` declines under
        ``torch.compiler.is_compiling()``, so a compiled graph re-routes
        through :meth:`apply` and never sees the sorting kernel."""
        return False

    def get_experts_per_token(self) -> int:
        return self.top_k

    @property
    def experts_per_token(self) -> int:
        return self.get_experts_per_token()

    @property
    def sqrt_softplus_bias_selection(self) -> bool:
        """Whether experts are the top-k of ``sqrt(softplus(logits)) + bias``
        (ties to the lowest), weighted by their renormalized unbiased scores, so
        a backend may fuse ``apply`` with its input quantization."""
        return False

    @property
    def requires_separated_routing(self) -> bool:
        """Whether routing must be computed externally (in Python) rather than
        fused inside the C++ MoE kernel.

        Override to ``True`` when the routing algorithm (e.g. sqrtsoftplus
        scoring) is not natively supported by any C++ kernel backend.
        """
        return False

    @property
    def routing_method_type(self) -> RoutingMethodType:
        return RoutingMethodType.Unspecified

    @property
    def resolution_routing_method_type(self) -> RoutingMethodType:
        """Which routing algorithm this is, for resolution and eligibility.

        Distinct from ``routing_method_type``, which is the encoding the C++
        kernels are handed: a method whose algorithm no kernel implements has
        to borrow a recognized value there, and a gate reading that value
        cannot tell the borrower from the method it borrowed from. Override
        only when the two answers differ.
        """
        return self.routing_method_type


class DefaultMoeRoutingMethod(BaseMoeRoutingMethod):

    def __init__(self,
                 top_k: int,
                 output_dtype: torch.dtype = torch.float32,
                 force_enable_pytorch_op: bool = False):
        super().__init__()
        self.top_k = top_k
        self.force_enable_pytorch_op = force_enable_pytorch_op
        self.output_dtype = output_dtype

    def apply_pytorch(
        self,
        router_logits: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        topk_values, topk_indices = torch.topk(torch.nn.functional.softmax(
            router_logits.to(self.output_dtype), dim=-1),
                                               k=self.top_k,
                                               dim=-1)
        return topk_indices.to(torch.int32), topk_values

    def apply(
        self,
        router_logits: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_experts = router_logits.shape[-1]
        if self.force_enable_pytorch_op or num_experts > 512 or self.top_k > 16:
            return self.apply_pytorch(router_logits)
        else:
            return torch.ops.trtllm.default_moe_routing_op(
                router_logits, self.top_k, self.output_dtype)

    @property
    def routing_method_type(self):
        return RoutingMethodType.Default


class Deepseekv3RoutingImpl:

    def __init__(
            self,
            top_k: int,
            n_group: int,
            topk_group: int,
            routed_scaling_factor: float,
            is_fused: bool = True,  # fuse_routing_kernel
    ):
        super().__init__()
        self.top_k = top_k
        self.topk_group = topk_group
        self.n_group = n_group
        self.routed_scaling_factor = routed_scaling_factor
        self.is_fused = is_fused

    @staticmethod
    @torch.compile(options={"max-autotune": True})
    def get_scores(logits, e_score_correction_bias):
        scores = F.sigmoid(logits)
        scores_with_bias = scores + e_score_correction_bias
        if enable_llm_debug():
            has_nan = torch.isnan(scores_with_bias).any()
            if has_nan:
                warnings.warn(
                    "Detected NAN in the tensor scores_with_bias. Please check if it matches the expectation."
                )

        return scores, scores_with_bias

    def noaux_tc(self, logits, e_score_correction_bias):
        n_group = self.n_group

        _, num_experts = logits.shape
        if self.n_group > 1:
            experts_per_group = num_experts // n_group
            if (self.top_k > 8 or num_experts > 256 or experts_per_group > 32
                    or experts_per_group * self.topk_group > 256):
                if self.is_fused:
                    warnings.warn(
                        "The configuration is not supported by the fused routing kernel. We have to use the original pytorch implementation."
                    )
                self.is_fused = False
        elif num_experts > 1024 or self.top_k > 32:
            if self.is_fused:
                warnings.warn(
                    "The configuration is not supported by the fused routing kernel. We have to use the original pytorch implementation."
                )
            self.is_fused = False

        if not self.is_fused:
            # Short path for n_group == 1 and topk_group == 1.
            if self.n_group == 1 and self.topk_group == 1:
                scores, scores_with_bias = self.get_scores(
                    logits, e_score_correction_bias)
                _, topk_indices = torch.topk(scores_with_bias,
                                             k=self.top_k,
                                             dim=1)
                topk_values = torch.gather(scores, dim=1,
                                           index=topk_indices).type_as(scores)

                # Normalize and scale.
                topk_values_sum = torch.sum(topk_values, dim=-1,
                                            keepdim=True) + 1e-20
                topk_values = topk_values / topk_values_sum * self.routed_scaling_factor
                return topk_values, topk_indices

            # General case with pytorch implementation.
            scores, scores_with_bias = self.get_scores(logits,
                                                       e_score_correction_bias)
            scores_shape = list(scores_with_bias.shape)
            group_scores = torch.sum(torch.topk(
                scores_with_bias.view(scores_shape[:-1] +
                                      [n_group, scores_shape[-1] // n_group]),
                k=2,
                dim=-1,
                largest=True,
                sorted=True)[0],
                                     dim=-1)
            _, group_idx = torch.topk(group_scores,
                                      k=self.topk_group,
                                      dim=-1,
                                      largest=True,
                                      sorted=True)
            group_mask = torch.zeros_like(group_scores)
            group_mask.scatter_(-1, group_idx, 1)
            score_mask = group_mask.unsqueeze(-1).expand(
                scores_shape[:-1] +
                [n_group, scores_shape[-1] // n_group]).reshape(scores_shape)
            scores_with_bias = torch.where(
                score_mask.bool(), scores_with_bias,
                torch.tensor(float('-inf'),
                             dtype=scores_with_bias.dtype,
                             device=scores_with_bias.device))
            _, topk_idx = torch.topk(scores_with_bias,
                                     k=self.top_k,
                                     dim=-1,
                                     largest=True,
                                     sorted=True)
            new_mask = torch.zeros_like(scores)
            new_mask.scatter_(-1, topk_idx, 1)
            scores = scores * new_mask
            score_sum = torch.sum(scores, dim=-1, keepdim=True) + 1e-20
            scores = scores / score_sum * self.routed_scaling_factor
            topk_values, topk_indices = torch.topk(scores,
                                                   k=self.top_k,
                                                   dim=-1,
                                                   largest=True)
            return topk_values, topk_indices
        else:
            topk_values, topk_indices = torch.ops.trtllm.noaux_tc_op(
                logits, e_score_correction_bias, n_group, self.topk_group,
                self.top_k, self.routed_scaling_factor)
            return topk_values, topk_indices

    def apply(
        self, logits: torch.Tensor, e_score_correction_bias: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        topk_values, topk_indices = self.noaux_tc(logits,
                                                  e_score_correction_bias)
        return topk_indices.to(torch.int32), topk_values.to(torch.float32)


class DeepSeekV3MoeRoutingMethod(BaseMoeRoutingMethod):

    # See comments in DeepseekV3Gate on why routing is done by DeepseekV3Gate.
    def __init__(
            self,
            top_k: int,
            n_group: int,
            topk_group: int,
            routed_scaling_factor: float,
            callable_e_score_correction_bias: Callable[[], torch.Tensor],
            is_fused: bool = True,  # fuse_routing_kernel
    ):
        super().__init__()
        self.routing_impl = Deepseekv3RoutingImpl(
            top_k=top_k,
            n_group=n_group,
            topk_group=topk_group,
            routed_scaling_factor=routed_scaling_factor,
            is_fused=is_fused,
        )
        # Pass a callable to fetch the tensor from DeepseekV3Gate at runtime, ensuring it is on the correct device
        assert callable(callable_e_score_correction_bias)
        self.callable_e_score_correction_bias = callable_e_score_correction_bias
        # Ungrouped fused top-16 routing has a kernel that also sorts
        # (``apply_with_sort``).
        self._sort_kernel_applies = False
        if IS_CUTLASS_DSL_AVAILABLE and is_fused and n_group == 1 and topk_group == 1:
            from ..kernels.blackwell import kimi_k3_routing
            self._sort_kernel_applies = top_k == kimi_k3_routing.TOP_K

    def apply(
        self,
        logits: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.routing_impl.apply(logits, self.e_score_correction_bias)

    def apply_with_sort(
        self,
        router_logits: torch.Tensor,
        local_expert_offset: int,
        local_num_experts: int,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor, "MoESortTables"]]:
        """Ungrouped fused top-16 routing of decode batches: the
        ``noaux_tc_route_sort`` kernel (``kimi_k3_routing.py``), bitwise
        ``noaux_tc_op`` + ``moe_sort``."""
        if not self._sort_kernel_applies or torch.compiler.is_compiling():
            return None
        from ..kernels.blackwell import kimi_k3_routing
        from .impl_contract import MoESortTables

        # Decline out-of-scope shapes before the op (the op validates tensors
        # and raises rather than declining); dtype/alignment still fall to the op.
        if not kimi_k3_routing.serves(
                router_logits.shape[0],
                router_logits.shape[1],
                local_expert_offset,
                local_num_experts,
                router_logits.device,
        ):
            return None
        bias = self.e_score_correction_bias
        topk_ids, topk_weights, *sort_outputs = torch.ops.trtllm.noaux_tc_route_sort(
            router_logits, bias, float(self.routing_impl.routed_scaling_factor),
            local_expert_offset, local_num_experts)
        return topk_ids, topk_weights, MoESortTables(kimi_k3_routing.TILE_SIZE,
                                                     tuple(sort_outputs))

    def serves_with_sort(
        self,
        num_tokens: int,
        num_experts: int,
        local_expert_offset: int,
        local_num_experts: int,
        device: torch.device,
    ) -> bool:
        if not self._sort_kernel_applies:
            return False
        from ..kernels.blackwell import kimi_k3_routing
        return kimi_k3_routing.serves(num_tokens, num_experts,
                                      local_expert_offset, local_num_experts,
                                      device)

    @property
    def e_score_correction_bias(self) -> torch.Tensor:
        return self.callable_e_score_correction_bias()

    @property
    def top_k(self):
        return self.routing_impl.top_k

    @property
    def n_group(self) -> int:
        return self.routing_impl.n_group

    @property
    def topk_group(self) -> int:
        return self.routing_impl.topk_group

    @property
    def routing_method_type(self):
        return RoutingMethodType.DeepSeekV3


class DeepSeekV4MoeRoutingMethod(BaseMoeRoutingMethod):

    def __init__(
        self,
        top_k: int,
        n_group: int,
        topk_group: int,
        routed_scaling_factor: float,
        callable_e_score_correction_bias: Callable[[], torch.Tensor],
        callable_tid2eid: Callable[[], torch.Tensor],
        is_hashed: bool = True,
        callable_e_score_correction_bias_vl: Optional[Callable[
            [], torch.Tensor]] = None,
    ):
        super().__init__()
        self._top_k = top_k
        self.n_group = n_group
        self.topk_group = topk_group
        self.routed_scaling_factor = routed_scaling_factor
        self.is_hashed = is_hashed

        # Pass a callable to fetch the tensor from DeepseekV4Gate at runtime, ensuring it is on the correct device
        assert callable(callable_e_score_correction_bias)
        assert callable(callable_tid2eid)
        self.callable_e_score_correction_bias = callable_e_score_correction_bias
        self.callable_tid2eid = callable_tid2eid
        self.callable_e_score_correction_bias_vl = callable_e_score_correction_bias_vl

    def apply_with_aux(
        self,
        router_logits: torch.Tensor,
        input_ids: Optional[torch.Tensor],
        routing_aux: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Route with a bool ``[num_tokens]`` image-span mask.

        The per-token text or vision bias selects experts, while their weights
        are gathered from the unbiased FP32 sqrt-softplus scores.
        """
        if routing_aux.dtype != torch.bool or routing_aux.shape != (
                router_logits.shape[0], ):
            raise ValueError(
                "DeepSeek image routing mask must be bool [num_tokens]")
        if routing_aux.device != router_logits.device:
            raise ValueError(
                "DeepSeek image routing mask must share the logits device")
        if self.is_hashed or self.callable_e_score_correction_bias_vl is None:
            raise ValueError(
                "DeepSeek image routing requires a vision-bias gate")

        logits = router_logits.to(torch.float32)
        if logits.is_cuda and self._top_k == 6 and logits.shape[-1] in (256,
                                                                        384):
            return self._apply_native(logits, input_ids, routing_aux)
        return self._apply_pytorch(logits, input_ids, routing_aux)

    def _apply_pytorch(
        self,
        logits: torch.Tensor,
        input_ids: Optional[torch.Tensor],
        image_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """FP32 reference for CPU and unsupported native-gate shapes."""
        scores = F.softplus(logits.to(torch.float32)).sqrt()
        if self.is_hashed:
            assert input_ids is not None
            indices = self.callable_tid2eid()[input_ids.long()]
        else:
            bias = self.callable_e_score_correction_bias().to(torch.float32)
            if image_mask is not None:
                vision_bias = self.callable_e_score_correction_bias_vl().to(
                    torch.float32)
                bias = torch.where(image_mask.unsqueeze(-1), vision_bias, bias)
            indices = torch.topk(scores + bias, k=self._top_k, dim=-1).indices
        weights = scores.gather(1, indices.long())
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights = weights * self.routed_scaling_factor
        return indices.to(torch.int32), weights

    def apply(
        self,
        logits: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # gate_forward supports target geometries (256/384 experts, top-6),
        # not V4.1's smaller draft bank, which routes through a CuTe DSL kernel
        # on SM100-family GPUs and through the PyTorch reference elsewhere.
        if self._top_k == 3 and logits.shape[-1] == 128:
            from ...cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

            if logits.is_cuda and IS_CUTLASS_DSL_AVAILABLE and is_sm_100f():
                return self._apply_draft(logits, input_ids)
            return self._apply_pytorch(logits, input_ids)
        # gate_forward kernel requires float32 input scores
        return self._apply_native(logits.to(torch.float32), input_ids)

    def _apply_draft(
        self,
        logits: torch.Tensor,
        input_ids: Optional[torch.Tensor],
        counters: Optional["RouteCounters"] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One launch for the draft bank; same math as ``_apply_pytorch``."""
        from ...attention.kernels.blackwell.dspark.draft_routing import \
            dspark_draft_routing

        if self.is_hashed:
            assert input_ids is not None
            return dspark_draft_routing(logits.contiguous(), None,
                                        input_ids.contiguous(),
                                        self.callable_tid2eid().contiguous(),
                                        self._top_k, self.routed_scaling_factor,
                                        counters)
        bias = self.callable_e_score_correction_bias().to(
            torch.float32).contiguous()
        return dspark_draft_routing(logits.contiguous(), bias, None, None,
                                    self._top_k, self.routed_scaling_factor,
                                    counters)

    def apply_counted(
        self, logits: torch.Tensor, counters: "RouteCounters"
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """``apply`` of a bias-selected draft bank, its launch also counting the picks into the warmup
        placement's ``counters`` as ``count_routing`` does; None where ``apply`` runs another kernel."""
        if (self.is_hashed or self._top_k != 3 or logits.shape[-1] != 128
                or not logits.is_cuda or not IS_CUTLASS_DSL_AVAILABLE
                or not is_sm_100f()):
            return None
        return self._apply_draft(logits, None, counters)

    def _apply_native(
        self,
        logits: torch.Tensor,
        input_ids: Optional[torch.Tensor],
        image_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = logits.contiguous()
        m = logits.shape[0]
        out_weights = torch.empty(m,
                                  self._top_k,
                                  dtype=torch.float32,
                                  device=logits.device)
        out_indices = torch.empty(m,
                                  self._top_k,
                                  dtype=torch.int32,
                                  device=logits.device)
        if self.is_hashed:
            assert input_ids is not None
            # Hash mode does not consume bias (the kernel passes nullptr), but
            # the op signature requires a Tensor. Hashed gates expose a
            # None-returning bias callable, so substitute an empty tensor to
            # avoid a dispatch-time failure on `Tensor bias`.
            bias = self.callable_e_score_correction_bias()
            if bias is None:
                bias = torch.empty(0, dtype=torch.float32, device=logits.device)
            torch.ops.trtllm.gate_forward(logits, bias, input_ids,
                                          self.callable_tid2eid(), out_weights,
                                          out_indices, self._top_k,
                                          self.routed_scaling_factor, True)
        else:
            input_ids_tensor = torch.empty(0,
                                           dtype=torch.int32,
                                           device=logits.device,
                                           requires_grad=False)
            tid2eid_tensor = torch.empty(0,
                                         dtype=torch.int32,
                                         device=logits.device,
                                         requires_grad=False)
            vision_bias = None
            if image_mask is not None:
                image_mask = image_mask.contiguous()
                vision_bias = self.callable_e_score_correction_bias_vl().to(
                    torch.float32).contiguous()
            torch.ops.trtllm.gate_forward(
                logits,
                self.callable_e_score_correction_bias().to(
                    torch.float32).contiguous(), input_ids_tensor,
                tid2eid_tensor, out_weights, out_indices, self._top_k,
                self.routed_scaling_factor, False, image_mask, vision_bias)
        return out_indices, out_weights

    @property
    def e_score_correction_bias(self) -> torch.Tensor:
        return self.callable_e_score_correction_bias()

    @property
    def sqrt_softplus_bias_selection(self) -> bool:
        # Hashed gates take their experts from a token table.
        return not self.is_hashed

    @property
    def top_k(self):
        return self._top_k

    @property
    def requires_separated_routing(self) -> bool:
        # C++ MoE kernels don't support DeepSeek-V4's sqrtsoftplus scoring natively.
        return True

    @property
    def routing_method_type(self):
        # Return DeepSeekV3 because C++ MoE kernels don't recognize DeepSeek-V4 routing type
        return RoutingMethodType.DeepSeekV3

    @property
    def resolution_routing_method_type(self):
        # Resolution is not the kernel and has a value for this algorithm, so
        # it gets the real one: sqrtsoftplus scoring is not V3's, and a gate
        # that fuses V3 routing must not claim to fuse this.
        return RoutingMethodType.DeepSeekV4


class MiniMaxM2MoeRoutingMethod(BaseMoeRoutingMethod):

    def __init__(
        self,
        top_k: int,
        num_experts: int,
        callable_e_score_correction_bias: Callable[[], torch.Tensor],
        output_dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.top_k = top_k
        self.num_experts = num_experts
        assert callable(callable_e_score_correction_bias)
        self.callable_e_score_correction_bias = callable_e_score_correction_bias
        self.output_dtype = output_dtype

    @staticmethod
    @torch.compile(options={"max-autotune": True})
    def get_scores(logits, e_score_correction_bias):
        scores = F.sigmoid(logits)
        scores_with_bias = scores + e_score_correction_bias
        if enable_llm_debug():
            has_nan = torch.isnan(scores_with_bias).any()
            if has_nan:
                warnings.warn(
                    "Detected NAN in the tensor scores_with_bias. Please check if it matches the expectation."
                )

        return scores, scores_with_bias

    def apply(
        self,
        router_logits: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores, scores_with_bias = self.get_scores(router_logits,
                                                   self.e_score_correction_bias)
        _, topk_idx = torch.topk(scores_with_bias,
                                 k=self.top_k,
                                 dim=-1,
                                 sorted=False)
        top_k_weights = scores.gather(1, topk_idx)
        top_k_weights /= (top_k_weights.sum(dim=-1, keepdim=True) + 1e-20)
        return topk_idx.to(torch.int32), top_k_weights.to(self.output_dtype)

    @property
    def e_score_correction_bias(self) -> torch.Tensor:
        return self.callable_e_score_correction_bias()

    @property
    def routing_method_type(self):
        return RoutingMethodType.MiniMax2


class SqrtSoftplusMoeRoutingMethod(MiniMaxM2MoeRoutingMethod):
    """MiniMaxM2 routing with sqrt-softplus scoring instead of sigmoid, for
    checkpoints trained with sqrt-softplus (DeepSeek-V4 style). The scoring
    nonlinearity changes and routing is forced to the separated Python path
    (the fused MiniMax2 kernel computes sigmoid); ``apply`` and
    ``routing_method_type`` are inherited.
    """

    @property
    def requires_separated_routing(self) -> bool:
        # sqrt-softplus scoring isn't in the fused MiniMax2 kernel; force the
        # separated Python path so get_scores() runs instead of kernel sigmoid.
        return True

    @staticmethod
    @torch.compile(options={"max-autotune": True})
    def get_scores(
        logits: torch.Tensor, e_score_correction_bias: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores = torch.sqrt(F.softplus(logits.float()))
        scores_with_bias = scores + e_score_correction_bias
        return scores, scores_with_bias


class MiniMaxM3MoeRoutingMethod(MiniMaxM2MoeRoutingMethod):
    """MiniMax-M3 routing: sigmoid -> add bias -> top-k -> renorm -> scale.

    Extends ``MiniMaxM2MoeRoutingMethod`` by multiplying the renormalized
    top-k weights by ``routed_scaling_factor`` so the per-token routed
    expert contribution is amplified before being summed into the
    final hidden state. SGLang implements the same factor as ``TopK(
    routed_scaling_factor=..., apply_routed_scaling_factor_on_output=True)``.
    """

    def __init__(
        self,
        top_k: int,
        num_experts: int,
        callable_e_score_correction_bias: Callable[[], torch.Tensor],
        routed_scaling_factor: float = 1.0,
        output_dtype: torch.dtype = torch.float32,
    ):
        super().__init__(
            top_k=top_k,
            num_experts=num_experts,
            callable_e_score_correction_bias=callable_e_score_correction_bias,
            output_dtype=output_dtype,
        )
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.routing_impl = Deepseekv3RoutingImpl(
            top_k=top_k,
            n_group=1,
            topk_group=1,
            routed_scaling_factor=self.routed_scaling_factor,
        )

    def apply(
        self,
        router_logits: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # M3 produces contiguous FP32 logits and bias. Keep the eager path for
        # alternate dtype, device, shape, or layout contracts because the native
        # op consumes raw contiguous CUDA buffers and emits FP32 weights.
        if (router_logits.is_cuda and router_logits.dtype == torch.float32
                and router_logits.ndim == 2 and router_logits.is_contiguous()
                and self.output_dtype == torch.float32):
            routing_bias = self.e_score_correction_bias
            if (routing_bias.is_cuda
                    and routing_bias.device == router_logits.device
                    and routing_bias.dtype == torch.float32
                    and routing_bias.ndim == 1
                    and routing_bias.numel() == router_logits.shape[1]
                    and routing_bias.is_contiguous()):
                return self.routing_impl.apply(router_logits, routing_bias)

        # ``moe_scheduler.MoEScheduler`` calls ``routing_method.apply(router_logits,
        # input_ids)`` positionally; mirror the parent's signature so the
        # MiniMax-M3 routing accepts (but ignores) the optional ``input_ids``
        # argument — M3's sigmoid+bias+top-k+renorm flow doesn't consume it.
        topk_idx, top_k_weights = super().apply(router_logits, input_ids)
        if self.routed_scaling_factor != 1.0:
            top_k_weights = top_k_weights * self.routed_scaling_factor
        return topk_idx, top_k_weights

    @property
    def routing_method_type(self):
        return RoutingMethodType.MiniMax2


class SigmoidRenormMoeRoutingMethod(BaseMoeRoutingMethod):

    def __init__(
        self,
        top_k: int,
        num_experts: int,
        renormalize: bool = True,
        output_dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.top_k = top_k
        self.num_experts = num_experts
        self.renormalize = renormalize
        self.output_dtype = output_dtype

    def apply(
        self,
        router_logits: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores = torch.sigmoid(router_logits)
        topk_weights, topk_idx = torch.topk(scores,
                                            k=self.top_k,
                                            dim=-1,
                                            sorted=False)
        if self.renormalize:
            topk_weights = topk_weights / (
                topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        return topk_idx.to(torch.int32), topk_weights.to(self.output_dtype)

    @property
    def requires_separated_routing(self) -> bool:
        # The C++ SigmoidRenorm routing always renormalizes the top-k weights.
        return not self.renormalize

    @property
    def routing_method_type(self):
        return RoutingMethodType.SigmoidRenorm


class RenormalizeMoeRoutingMethod(BaseMoeRoutingMethod):

    def __init__(
        self,
        top_k: int,
        output_dtype: torch.dtype = torch.float32,
        force_enable_pytorch_op: bool = False,
    ):
        super().__init__()
        self.top_k = top_k
        self.force_enable_pytorch_op = force_enable_pytorch_op
        self.output_dtype = output_dtype

    def apply_pytorch(
        self,
        router_logits: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        topk_values, topk_indices = torch.topk(router_logits,
                                               k=self.top_k,
                                               dim=-1)
        return topk_indices.to(torch.int32), torch.nn.functional.softmax(
            topk_values.to(self.output_dtype), dim=-1)

    def apply(
        self,
        router_logits: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_experts = router_logits.shape[-1]
        if self.force_enable_pytorch_op or num_experts > 512 or self.top_k > 16:
            return self.apply_pytorch(router_logits)
        else:
            return torch.ops.trtllm.renorm_moe_routing_op(
                router_logits, self.top_k, self.output_dtype)

    @property
    def routing_method_type(self):
        return RoutingMethodType.Renormalize


class Llama4RenormalizeMoeRoutingMethod(BaseMoeRoutingMethod):

    def __init__(self, top_k: int, output_dtype: torch.dtype = torch.float32):
        super().__init__()
        self.top_k = top_k
        self.output_dtype = output_dtype

    def apply(
        self,
        router_logits: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        topk_values, topk_indices = torch.topk(router_logits,
                                               k=self.top_k,
                                               dim=-1)
        return topk_indices.to(torch.int32), torch.sigmoid(
            topk_values.float()).to(self.output_dtype)

    @property
    def routing_method_type(self):
        return RoutingMethodType.Llama4


# TODO: re-enable this once the custom op is working.
# class Llama4RenormalizeMoeRoutingMethod(BaseMoeRoutingMethod):

#     def __init__(self, top_k: int, num_experts_total: int, ep_size: int,
#                  ep_rank: int):
#         super().__init__()
#         self.top_k = top_k
#         self.num_experts_total = num_experts_total
#         self.num_experts_per_node = self.num_experts_total // ep_size
#         self.start_expert = self.num_experts_per_node * ep_rank
#         self.end_expert = self.start_expert + self.num_experts_per_node

#     def apply(self,
#               router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
#         unpermuted_scales, indices = torch.ops.trtllm.fused_topk_softmax(
#             router_logits, self.top_k, self.num_experts_total,
#             self.start_expert, self.end_expert)
#         return indices, unpermuted_scales


# TODO Test this for Phi models
class SparseMixerMoeRoutingMethod(BaseMoeRoutingMethod):

    def __init__(self, top_k: int, eps: float):
        super().__init__()
        self.top_k = top_k
        self.eps = eps

    def apply(
        self,
        router_logits: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        router_logits = router_logits.float()
        topk_values = torch.empty(router_logits.shape[0],
                                  self.top_k,
                                  device=router_logits.device,
                                  dtype=torch.float32)
        topk_indices = torch.empty(router_logits.shape[0],
                                   self.top_k,
                                   device=router_logits.device,
                                   dtype=torch.int32)
        for i in range(self.top_k):
            if i > 0:
                max_elem = torch.argmax(router_logits, dim=-1)
                # Mask out the previously selected indices to negative infinity
                router_logits.scatter_(-1, max_elem.unsqueeze(-1),
                                       -float('inf'))
            # Get the max value of the remaining indices
            max_values, max_indices = torch.max(router_logits,
                                                dim=-1,
                                                keepdim=True)
            assert torch.all(max_values != -float('inf'))

            topk_indices[:, i] = max_indices.squeeze(-1)

            # Mask out any values that fail the condition '(max - value) / std::max(abs(value), max) > 2 * epsilon'
            mask = (
                (max_values - router_logits) /
                torch.max(torch.abs(router_logits), max_values)) > 2 * self.eps
            masked_logits = torch.where(mask, -float('inf'), router_logits)
            softmax_masked_logits = torch.nn.functional.softmax(masked_logits,
                                                                dim=-1)
            selected_values = torch.gather(softmax_masked_logits, -1,
                                           max_indices)
            topk_values[:, i] = selected_values.squeeze(-1)

        return topk_indices.to(torch.int32), topk_values


class StaticMoeRoutingMethod(BaseMoeRoutingMethod):

    def __init__(self,
                 routing_tensor: torch.Tensor,
                 routing_scales: Optional[torch.Tensor] = None):
        super().__init__()
        assert routing_tensor.dtype == torch.int32
        if routing_scales is not None:
            assert routing_tensor.shape[0] == routing_scales.shape[0]
            assert routing_tensor.shape[1] == routing_scales.shape[1]
            assert routing_scales.dtype == torch.float32
        self.routing_tensor = routing_tensor
        self.routing_scales = routing_scales

    def apply(
        self,
        router_logits: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.routing_tensor, self.routing_scales

    def get_experts_per_token(self):
        return self.routing_tensor.shape[1]


class LoadBalancedMoeRoutingMethod(BaseMoeRoutingMethod):

    def __init__(self, top_k: int):
        super().__init__()
        self.top_k = top_k

    def apply(
        self,
        router_logits: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        balanced_values = torch.ones(router_logits.shape[0],
                                     self.top_k,
                                     device=router_logits.device,
                                     dtype=torch.float32)
        balanced_indices = torch.empty(router_logits.shape[0],
                                       self.top_k,
                                       device=router_logits.device,
                                       dtype=torch.int32)

        # Fill the balanced_indices with each expert in round-robin fashion
        final_size = router_logits.shape[0] * self.top_k
        repeat_count = math.ceil(final_size / router_logits.shape[1])
        indices = torch.arange(router_logits.shape[1],
                               device=router_logits.device,
                               dtype=torch.int32)
        indices = indices.repeat(repeat_count)
        indices = indices[:final_size]
        balanced_indices = indices.view(router_logits.shape[0],
                                        self.top_k).contiguous()

        return balanced_indices, balanced_values


class RenormalizeNaiveMoeRoutingMethod(RenormalizeMoeRoutingMethod):

    def __init__(self, top_k: int, output_dtype: torch.dtype = torch.float32):
        super().__init__(top_k, output_dtype)
        self.top_k = top_k
        self.output_dtype = output_dtype

    def apply(
        self,
        router_logits: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        #x = topk(softmax()); x /= x.sum() is mathematically equivalent to softmax(topk)
        topk_indices, topk_values = self.apply_pytorch(router_logits)
        return topk_indices.to(torch.int32), topk_values.to(self.output_dtype)

    @property
    def routing_method_type(self) -> RoutingMethodType:
        return RoutingMethodType.RenormalizeNaive


ROUTING_METHOD_TYPE_TO_CLASS: Dict[RoutingMethodType,
                                   Type[BaseMoeRoutingMethod]] = {
                                       RoutingMethodType.Default:
                                       DefaultMoeRoutingMethod,
                                       RoutingMethodType.Renormalize:
                                       RenormalizeMoeRoutingMethod,
                                       RoutingMethodType.DeepSeekV3:
                                       DeepSeekV3MoeRoutingMethod,
                                       RoutingMethodType.Llama4:
                                       Llama4RenormalizeMoeRoutingMethod,
                                       RoutingMethodType.RenormalizeNaive:
                                       RenormalizeNaiveMoeRoutingMethod,
                                       RoutingMethodType.Unspecified:
                                       BaseMoeRoutingMethod,
                                       RoutingMethodType.MiniMax2:
                                       MiniMaxM2MoeRoutingMethod,
                                       RoutingMethodType.SigmoidRenorm:
                                       SigmoidRenormMoeRoutingMethod,
                                       RoutingMethodType.DeepSeekV4:
                                       DeepSeekV4MoeRoutingMethod,
                                   }


class BasePerfectRouterPlanner:
    """Planner interface for synthesizing logits used by the perfect-router path.

    Runtime routing already lives behind ``BaseMoeRoutingMethod.apply()``. This
    companion abstraction does the inverse job: given a routing method, synthesize
    a logits tensor that will make that routing method produce a target
    load-balanced assignment.
    """

    def get_cache_signature(
            self,
            routing_method: BaseMoeRoutingMethod) -> tuple[RoutingMethodType]:
        """Return routing-method fields that influence cached synthetic logits."""
        return (routing_method.routing_method_type, )

    def prepare_routing_method_in_place(self,
                                        routing_method: BaseMoeRoutingMethod,
                                        device: torch.device) -> None:
        """Mutate ``routing_method`` in place before synthesizing perfect-router logits."""
        del routing_method, device

    def create_logits(self, routing_method: BaseMoeRoutingMethod,
                      request: PerfectRouterRequest) -> torch.Tensor:
        """Build a synthetic logits tensor for the given routing method."""
        raise NotImplementedError("Subclasses must implement this method")

    @staticmethod
    def _force_zero_routing_bias_in_place(
        routing_method: BaseMoeRoutingMethod,
        device: torch.device,
    ) -> None:
        """Replace the routing bias callable on ``routing_method`` in place.

        Bias-aware routers add a learned correction bias after the base score
        transform. Perfect-router logits already encode the desired ranking, so
        the learned bias must be masked out before those logits are consumed.
        This helper mutates the routing-method instance so subsequent routing
        calls observe the zero-bias callable.

        Routing methods that don't carry a learned bias (e.g.
        ``DeepSeekV4MoeRoutingMethod`` with ``is_hashed=True`` returns ``None``
        from its bias callable) have nothing to mask, so this becomes a no-op.
        """
        bias = routing_method.e_score_correction_bias
        if bias is None:
            return
        zero_bias = torch.zeros_like(bias, device=device)
        routing_method.callable_e_score_correction_bias = lambda zero_bias=zero_bias: zero_bias

    @staticmethod
    def _scatter_target_logits(
        target_experts: torch.Tensor,
        target_values: torch.Tensor,
        num_experts: int,
        device: torch.device,
        dtype: torch.dtype,
        background_value: float,
    ) -> torch.Tensor:
        """Scatter per-token target values into a dense logits tensor."""
        num_tokens, experts_per_token = target_experts.shape
        logits = torch.full((num_tokens, num_experts),
                            background_value,
                            device=device,
                            dtype=dtype)
        token_indices = torch.arange(num_tokens,
                                     device=device).unsqueeze(1).expand(
                                         -1, experts_per_token)
        logits[token_indices, target_experts] = target_values.to(dtype=dtype)
        return logits


class FlatTopKPerfectRouterPlanner(BasePerfectRouterPlanner):
    """Planner for routing methods whose balanced targets form a flat expert stream.

    This covers routers where the ideal assignment can be described as a simple
    per-rank rotation over expert ids without any grouped-routing constraint.
    """

    def __init__(self,
                 *,
                 zero_routing_bias: bool = False,
                 high_value: float = 10.0,
                 low_value: float = -10.0) -> None:
        self._zero_routing_bias = zero_routing_bias
        self._high_value = high_value
        self._low_value = low_value

    def prepare_routing_method_in_place(self,
                                        routing_method: BaseMoeRoutingMethod,
                                        device: torch.device) -> None:
        """Mutate ``routing_method`` in place for flat perfect-router synthesis."""
        if self._zero_routing_bias:
            self._force_zero_routing_bias_in_place(routing_method, device)

    def create_logits(self, routing_method: BaseMoeRoutingMethod,
                      request: PerfectRouterRequest) -> torch.Tensor:
        """Create flat top-k logits that preserve the desired EP rotation."""
        del routing_method
        target_experts = self._get_balanced_expert_indices(
            request.num_tokens, request.num_experts, request.experts_per_token,
            request.moe_ep_size, request.ep_rank, request.device)
        return self._create_topk_based_logits(target_experts,
                                              request.num_experts,
                                              request.device, request.dtype,
                                              self._high_value, self._low_value)

    @staticmethod
    def _get_balanced_expert_indices(
        num_tokens: int,
        num_experts: int,
        experts_per_token: int,
        moe_ep_size: int,
        ep_rank: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Generate GPU-aware load balanced expert indices with rank-aware scheduling.

        Dispatch kernel background
        --------------------------
        In an EP (expert parallel) MoE, the dispatch kernel performs an all-to-all:
        every sender rank ships each token to the GPU that owns the chosen expert.
        The peak bandwidth of that all-to-all is bound by the *hottest* receiver.
        If naive top-k picks expert 0 first for every token, all sender ranks
        target GPU 0 in the same communication step -- a classic hotspot that
        serializes the transfer over a single NVLink/NIC pair.

        Balancing strategy
        ------------------
        Produce an assignment stream that cycles across GPUs first, experts second:

            step 0: GPU 0, step 1: GPU 1, step 2: GPU 2, step 3: GPU 3,
            step 4: GPU 0 (next expert on it), step 5: GPU 1 ...

        and then *rotate* this stream by ``ep_rank`` so every sender hits a
        different receiver at the same step. With R = num_gpus sender ranks, the
        receivers selected at step t form the permutation
        ``{(t + r) mod R : r in 0..R-1}`` -- a Latin square that saturates all R
        links in parallel.

        Variables
        ---------
        - ``slot``         : linear assignment index, 0..final_size-1
                             (final_size = num_tokens * k).
        - ``rotated_slot`` : ``slot + ep_rank``; the slot viewed after the
                             per-rank rotation. Drives the target GPU and expert.
        - ``gpu_idx``      : ``rotated_slot % num_gpus`` -- the receiver GPU.
        - ``expert_off``   : ``(rotated_slot // num_gpus) % experts_per_gpu``
                             -- which expert within that GPU.
        - ``expert``       : ``gpu_representatives[gpu_idx] + expert_off`` --
                             the global expert id written into the top-k output.

        Example: num_gpus=4, num_experts=8, experts_per_token=2, tokens=4
                 experts_per_gpu = 2, gpu_representatives = [0, 2, 4, 6]

        ep_rank=0 (no rotation)              ep_rank=1 (rotated by +1)
        slot rotated gpu expert_off expert   slot rotated gpu expert_off expert
          0     0    0      0        0        0     1    1      0        2
          1     1    1      0        2        1     2    2      0        4
          2     2    2      0        4        2     3    3      0        6
          3     3    3      0        6        3     4    0      1        1
          4     4    0      1        1        4     5    1      1        3
          5     5    1      1        3        5     6    2      1        5
          6     6    2      1        5        6     7    3      1        7
          7     7    3      1        7        7     8    0      0        0

        Receiver timeline (GPU each rank targets at every communication step):

            step :      0    1    2    3    4    5    6    7
            rank 0 ->  GPU0 GPU1 GPU2 GPU3 GPU0 GPU1 GPU2 GPU3
            rank 1 ->  GPU1 GPU2 GPU3 GPU0 GPU1 GPU2 GPU3 GPU0
            rank 2 ->  GPU2 GPU3 GPU0 GPU1 GPU2 GPU3 GPU0 GPU1
            rank 3 ->  GPU3 GPU0 GPU1 GPU2 GPU3 GPU0 GPU1 GPU2

        The flattened stream is the intended receiver schedule. Flat routers use
        equal high values for all selected experts, so the final top-k output
        keeps this receiver set but may permute the intra-token slot order.

        Args:
            num_tokens: Number of tokens to route
            num_experts: Total number of experts
            experts_per_token: Number of experts each token is routed to (top-k)
            moe_ep_size: Number of GPUs for MoE expert parallelism
            ep_rank: Sender EP rank used to rotate the assignment stream
                     (0 to moe_ep_size-1)
            device: Device to create tensors on

        Returns:
            torch.Tensor: Expert indices of shape [num_tokens, experts_per_token]

        Raises:
            ValueError: If moe_ep_size <= 0, num_experts not divisible by moe_ep_size,
                        or ep_rank out of range
        """
        if moe_ep_size <= 0:
            raise ValueError(
                f"moe_ep_size must be positive (cannot be zero or negative), got {moe_ep_size}"
            )
        if num_experts % moe_ep_size != 0:
            raise ValueError(
                f"num_experts ({num_experts}) must be divisible by moe_ep_size ({moe_ep_size})"
            )
        if not 0 <= ep_rank < moe_ep_size:
            raise ValueError(
                f"ep_rank ({ep_rank}) must be in [0, {moe_ep_size})")

        k = experts_per_token
        experts_per_gpu = num_experts // moe_ep_size
        num_gpus = moe_ep_size
        final_size = num_tokens * k

        # First expert id on each GPU: [0, experts_per_gpu, 2*experts_per_gpu, ...]
        gpu_representatives = torch.arange(0,
                                           num_experts,
                                           experts_per_gpu,
                                           device=device)

        # Raw assignment slots, one per (token, k) pair.
        slot = torch.arange(final_size, device=device)

        # Rotate the stream by ep_rank so every sender rank targets a distinct
        # receiver GPU at the same communication step (Latin-square pattern).
        rotated_slot = slot + ep_rank

        gpu_idx = rotated_slot % num_gpus  # receiver GPU
        expert_off = (rotated_slot //
                      num_gpus) % experts_per_gpu  # expert within GPU
        indices = gpu_representatives[gpu_idx] + expert_off  # global expert id

        return indices.view(num_tokens, k)

    @staticmethod
    def _create_topk_based_logits(
        target_experts: torch.Tensor,
        num_experts: int,
        device: torch.device,
        dtype: torch.dtype,
        high_value: float = 10.0,
        low_value: float = 0.0,
    ) -> torch.Tensor:
        """Create binary logits with high values for target experts and low values for others.

        With a sufficient gap between ``high_value`` and ``low_value``, this
        pattern preserves the desired expert set for flat routers.
        """
        num_tokens = target_experts.shape[0]
        experts_per_token = target_experts.shape[1]

        logits = torch.full((num_tokens, num_experts),
                            low_value,
                            device=device,
                            dtype=dtype)
        token_indices = torch.arange(num_tokens,
                                     device=device).unsqueeze(1).expand(
                                         -1, experts_per_token)
        logits[token_indices, target_experts] = high_value
        return logits


class DeepSeekV3PerfectRouterPlanner(BasePerfectRouterPlanner):
    """Planner for DeepSeekV3 grouped routing.

    DeepSeekV3 cannot consume the flat expert stream directly because the router
    first selects groups and only then selects experts within those groups. The
    planner therefore projects the ideal GPU timeline onto a valid per-token
    group plan before writing ranked logits for the selected experts.
    """

    def get_cache_signature(
        self, routing_method: BaseMoeRoutingMethod
    ) -> tuple[RoutingMethodType, Optional[int], Optional[int]]:
        """Include the effective group configuration in the cache signature."""
        return (routing_method.routing_method_type, routing_method.n_group,
                routing_method.topk_group)

    def prepare_routing_method_in_place(self,
                                        routing_method: BaseMoeRoutingMethod,
                                        device: torch.device) -> None:
        """Mutate ``routing_method`` in place for grouped perfect-router synthesis."""
        self._force_zero_routing_bias_in_place(routing_method, device)

    def create_logits(self, routing_method: BaseMoeRoutingMethod,
                      request: PerfectRouterRequest) -> torch.Tensor:
        """Create ranked logits that survive DeepSeekV3 group selection.

        ``routing_method.n_group`` and ``routing_method.topk_group`` are read
        directly: each routing-method class (V3 nested on ``routing_impl``,
        V4 stored directly) exposes them as attributes/properties, so the
        planner does not need to introspect the storage layout.
        """
        target_experts, target_values = self._project_targets(
            num_tokens=request.num_tokens,
            num_experts=request.num_experts,
            experts_per_token=request.experts_per_token,
            moe_ep_size=request.moe_ep_size,
            ep_rank=request.ep_rank,
            device=request.device,
            n_group=routing_method.n_group,
            topk_group=routing_method.topk_group)
        return self._create_ranked_topk_logits(target_experts, target_values,
                                               request.num_experts,
                                               request.device, request.dtype,
                                               -10.0)

    def _project_targets(
        self,
        num_tokens: int,
        num_experts: int,
        experts_per_token: int,
        moe_ep_size: int,
        ep_rank: int,
        device: torch.device,
        n_group: int,
        topk_group: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project the ideal GPU receiver timeline onto a valid DeepSeekV3 plan.

        The planner runs in three stages:
          1. Build the group-to-GPU topology implied by expert placement.
          2. Choose a valid group for each per-token slot while respecting
             ``topk_group``.
          3. Pick a concrete expert inside each chosen group and assign a ranked
             score so the grouped router keeps the intended ordering.

        Example:
            With ``num_experts=8``, ``moe_ep_size=2``, ``n_group=4``,
            ``topk_group=2``, ``experts_per_token=4``, and ``ep_rank=1``, the
            first token's ideal GPU timeline is ``[1, 0, 1, 0]``. A valid
            projection for that token is ``target_experts=[7, 0, 6, 1]`` with
            ranked ``target_values=[4.0, 3.0, 2.0, 1.0]``.

        Raises:
            ValueError: If the DeepSeekV3 group constraints cannot supply enough
                unique experts for each token.
        """
        group_gpu_experts, groups_by_gpu = self._build_group_topology(
            num_experts, moe_ep_size, n_group)
        experts_per_group = num_experts // n_group
        max_unique_experts = min(topk_group, n_group) * experts_per_group
        if experts_per_token > max_unique_experts:
            raise ValueError(
                "DeepSeekV3 perfect-router planning could not assign unique "
                "experts: experts_per_token "
                f"({experts_per_token}) exceeds the {max_unique_experts} "
                "unique experts available from "
                f"topk_group={topk_group} group(s) with "
                f"experts_per_group={experts_per_group}")
        desired_gpu_timeline = (
            (torch.arange(num_tokens * experts_per_token, dtype=torch.int64) +
             ep_rank) % moe_ep_size).view(num_tokens,
                                          experts_per_token).tolist()
        target_values = torch.linspace(4.0,
                                       1.0,
                                       steps=experts_per_token,
                                       device=device,
                                       dtype=torch.float32)
        target_experts = []

        for token_idx, desired_gpus in enumerate(desired_gpu_timeline):
            slot_groups = self._plan_token_groups(desired_gpus,
                                                  group_gpu_experts,
                                                  groups_by_gpu, topk_group,
                                                  token_idx, ep_rank)
            used_experts = set()
            token_targets = []

            for slot_idx, (desired_gpu, group_idx) in enumerate(
                    zip(desired_gpus, slot_groups)):
                # Prefer experts from the desired receiver GPU. If the selected
                # group does not cover that GPU, fall back to any expert in the
                # group, but still require token-local uniqueness.
                candidates = list(group_gpu_experts[group_idx][desired_gpu])
                if not candidates:
                    candidates = [
                        expert_idx
                        for gpu_experts in group_gpu_experts[group_idx]
                        for expert_idx in gpu_experts
                    ]
                ordered_candidates = self._rotate_list(
                    candidates, token_idx + ep_rank + slot_idx)
                expert_idx = next((expert for expert in ordered_candidates
                                   if expert not in used_experts), None)
                if expert_idx is None:
                    # The preferred candidates may already be consumed by this
                    # token. Retry across the full group before concluding that
                    # this configuration cannot satisfy the token uniquely.
                    all_group_experts = [
                        expert for gpu_experts in group_gpu_experts[group_idx]
                        for expert in gpu_experts
                    ]
                    ordered_group_experts = self._rotate_list(
                        all_group_experts, token_idx + ep_rank + slot_idx)
                    expert_idx = next((expert
                                       for expert in ordered_group_experts
                                       if expert not in used_experts), None)
                    if expert_idx is None:
                        raise ValueError(
                            "DeepSeekV3 perfect-router planning could not "
                            "assign unique experts for "
                            f"token {token_idx}, slot {slot_idx}, "
                            f"group {group_idx}, desired_gpu {desired_gpu}. "
                            f"used_experts={sorted(used_experts)}; "
                            f"group_experts={ordered_group_experts}")
                used_experts.add(expert_idx)
                token_targets.append(expert_idx)

            target_experts.append(token_targets)

        return (torch.tensor(target_experts, device=device, dtype=torch.int64),
                target_values.unsqueeze(0).expand(num_tokens, -1))

    @staticmethod
    def _build_group_topology(num_experts: int, moe_ep_size: int, n_group: int):
        """Build the DeepSeekV3 mapping from groups to the experts they expose.

        Returns:
            A tuple ``(group_gpu_experts, groups_by_gpu)`` where:
                - ``group_gpu_experts[group_idx][gpu_idx]`` is the list of
                  experts from ``group_idx`` that physically live on
                  ``gpu_idx``.
                - ``groups_by_gpu[gpu_idx]`` lists the groups that can satisfy
                  a slot whose ideal receiver is ``gpu_idx``.

        Example:
            With ``num_experts=8``, ``moe_ep_size=2``, and ``n_group=4``, the
            groups are ``[0, 1]``, ``[2, 3]``, ``[4, 5]``, and ``[6, 7]``.
            The returned topology is:
            ``group_gpu_experts = [[[0, 1], []], [[2, 3], []], [[], [4, 5]], [[], [6, 7]]]``
            and ``groups_by_gpu = [[0, 1], [2, 3]]``.

        Raises:
            ValueError: If ``moe_ep_size`` is non-positive or the expert layout
                cannot be partitioned evenly across groups and GPUs.
        """
        if moe_ep_size <= 0:
            raise ValueError(
                f"moe_ep_size must be positive (cannot be zero or negative), got {moe_ep_size}"
            )
        if num_experts % n_group != 0:
            raise ValueError(
                f"num_experts ({num_experts}) must be divisible by n_group ({n_group})"
            )
        if num_experts % moe_ep_size != 0:
            raise ValueError(
                f"num_experts ({num_experts}) must be divisible by moe_ep_size ({moe_ep_size})"
            )

        experts_per_group = num_experts // n_group
        experts_per_gpu = num_experts // moe_ep_size
        groups_by_gpu = [[] for _ in range(moe_ep_size)]
        group_gpu_experts = []

        for group_idx in range(n_group):
            group_start = group_idx * experts_per_group
            gpu_experts = [[] for _ in range(moe_ep_size)]
            for expert_idx in range(group_start,
                                    group_start + experts_per_group):
                gpu_idx = expert_idx // experts_per_gpu
                gpu_experts[gpu_idx].append(expert_idx)
            for gpu_idx, experts in enumerate(gpu_experts):
                if experts:
                    groups_by_gpu[gpu_idx].append(group_idx)
            group_gpu_experts.append(gpu_experts)

        return group_gpu_experts, groups_by_gpu

    @staticmethod
    def _beam_state_sort_key(
            state: _TokenGroupBeamState) -> tuple[int, int, int, int]:
        """Rank beam states by mismatch count, group reuse, preference, and breadth."""
        return (
            state.mismatch_total,
            max(state.group_counts.values(), default=0),
            state.preference_total,
            -len(state.active_groups),
        )

    def _plan_token_groups(
        self,
        desired_gpus,
        group_gpu_experts,
        groups_by_gpu,
        topk_group: int,
        token_idx: int,
        ep_rank: int,
    ):
        """Project the ideal GPU timeline onto a valid DeepSeekV3 group plan.

        The beam search prefers plans that:
          1. Match the ideal receiver GPU as often as possible.
          2. Spread assignments across the active groups instead of overusing
             one.
          3. Follow the per-slot group preference order induced by the rotated
             receiver timeline.

        Example:
            Suppose ``desired_gpus=[1, 0, 1, 0]`` and ``topk_group=2`` while the
            topology only allows groups ``[2, 3]`` on GPU1 and ``[0, 1]`` on
            GPU0. The planner may choose ``slot_groups=(3, 0, 3, 0)``, which
            uses only two groups while staying aligned with the desired GPU
            sequence as much as possible.
        """
        active_group_limit = min(topk_group, len(desired_gpus),
                                 len(group_gpu_experts))
        beam = [
            _TokenGroupBeamState(assignments=tuple(),
                                 active_groups=tuple(),
                                 group_counts={},
                                 mismatch_total=0,
                                 preference_total=0)
        ]
        beam_width = 32

        for slot_idx, desired_gpu in enumerate(desired_gpus):
            next_beam = []
            for state in beam:
                preferred_groups = self._rotate_list(
                    groups_by_gpu[desired_gpu], token_idx + ep_rank + slot_idx)
                if len(state.active_groups) < active_group_limit:
                    candidates = preferred_groups + [
                        group_idx for group_idx in state.active_groups
                        if group_idx not in preferred_groups
                    ]
                else:
                    candidates = [
                        group_idx for group_idx in preferred_groups
                        if group_idx in state.active_groups
                    ]
                    if not candidates:
                        candidates = list(state.active_groups)

                for group_idx in candidates:
                    new_active_groups = (state.active_groups if group_idx
                                         in state.active_groups else
                                         state.active_groups + (group_idx, ))
                    if len(new_active_groups) > active_group_limit:
                        continue

                    new_group_counts = dict(state.group_counts)
                    new_group_counts[group_idx] = new_group_counts.get(
                        group_idx, 0) + 1
                    new_mismatch_total = state.mismatch_total + int(
                        not group_gpu_experts[group_idx][desired_gpu])
                    preference_rank = preferred_groups.index(
                        group_idx) if group_idx in preferred_groups else len(
                            preferred_groups)
                    next_beam.append(
                        _TokenGroupBeamState(
                            assignments=state.assignments + (group_idx, ),
                            active_groups=new_active_groups,
                            group_counts=new_group_counts,
                            mismatch_total=new_mismatch_total,
                            preference_total=state.preference_total +
                            preference_rank,
                        ))

            if not next_beam:
                raise RuntimeError(
                    "DeepSeekV3 projection planner failed to find a valid group assignment"
                )

            next_beam.sort(key=self._beam_state_sort_key)
            beam = next_beam[:beam_width]

        return min(beam, key=self._beam_state_sort_key).assignments

    @staticmethod
    def _rotate_list(values, offset: int):
        """Rotate a Python list by ``offset`` positions.

        Example:
            ``_rotate_list([4, 5, 6, 7], 1)`` returns ``[5, 6, 7, 4]``.
        """
        if not values:
            return []
        offset = offset % len(values)
        return values[offset:] + values[:offset]

    @staticmethod
    def _create_ranked_topk_logits(
        target_experts: torch.Tensor,
        target_values: torch.Tensor,
        num_experts: int,
        device: torch.device,
        dtype: torch.dtype,
        low_value: float = -10.0,
    ) -> torch.Tensor:
        """Create logits with per-slot scores for deterministic top-k ordering.

        ``DeepSeekV3`` needs a stronger signal than binary high/low logits
        because the grouped router first selects groups and then runs top-k
        inside the surviving groups. ``target_values`` therefore encodes an
        explicit ranking among the desired experts for each token.

        Example:
            If ``target_experts=[[7, 0, 6, 1]]`` and
            ``target_values=[[4.0, 3.0, 2.0, 1.0]]`` with ``num_experts=8``,
            this helper emits one logits row whose non-background entries are:
            ``expert 7 -> 4.0``, ``expert 0 -> 3.0``, ``expert 6 -> 2.0``, and
            ``expert 1 -> 1.0``. All other experts receive ``low_value``.
        """
        return BasePerfectRouterPlanner._scatter_target_logits(
            target_experts, target_values, num_experts, device, dtype,
            low_value)


PERFECT_ROUTER_PLANNERS: Dict[RoutingMethodType, BasePerfectRouterPlanner] = {
    RoutingMethodType.Default: FlatTopKPerfectRouterPlanner(),
    RoutingMethodType.Renormalize: FlatTopKPerfectRouterPlanner(),
    RoutingMethodType.RenormalizeNaive: FlatTopKPerfectRouterPlanner(),
    RoutingMethodType.Llama4: FlatTopKPerfectRouterPlanner(),
    RoutingMethodType.MiniMax2:
    FlatTopKPerfectRouterPlanner(zero_routing_bias=True),
    RoutingMethodType.DeepSeekV3: DeepSeekV3PerfectRouterPlanner(),
}


def _get_perfect_router_planner(
        routing_method: BaseMoeRoutingMethod) -> BasePerfectRouterPlanner:
    """Resolve the planner responsible for synthesizing logits for a router."""
    planner = PERFECT_ROUTER_PLANNERS.get(routing_method.routing_method_type)
    if planner is None:
        supported_types = ", ".join(
            routing_type.name
            for routing_type in PERFECT_ROUTER_PLANNERS.keys())
        raise ValueError(
            f"Unsupported routing method type: {routing_method.routing_method_type}. "
            f"Supported types: {supported_types}")
    return planner


def _build_perfect_router_logits(
    routing_method: BaseMoeRoutingMethod,
    request: PerfectRouterRequest,
) -> torch.Tensor:
    """Delegate perfect-router logit synthesis to the routing-specific planner."""
    planner = _get_perfect_router_planner(routing_method)
    planner.prepare_routing_method_in_place(routing_method, request.device)
    return planner.create_logits(routing_method, request)


def create_load_balanced_logits(
    num_tokens: int,
    num_experts: int,
    experts_per_token: int,
    moe_ep_size: int,
    ep_rank: int,
    device: torch.device,
    dtype: torch.dtype,
    routing_method: BaseMoeRoutingMethod,
) -> torch.Tensor:
    """
    Create logits that produce GPU-aware load balanced expert assignment.

    The heavy lifting is delegated to a routing-specific perfect-router planner.
    Each planner knows how to synthesize logits that survive that router's
    scoring pipeline while preserving the desired EP-aware expert assignment.

    For flat routers this is a simple high/low top-k construction. For grouped
    routers such as ``DeepSeekV3`` the planner must first project the ideal GPU
    receiver timeline onto a valid per-token group plan.

    The synthesized logits are balanced in two complementary ways:
      1. GPU balance: over the full local batch, the selected experts are spread
         as evenly as possible across the EP GPUs.
      2. Timeline balance: the receiver stream is rotated by ``ep_rank`` so
         sender rank ``r`` targets receiver GPU ``(t + r) % moe_ep_size`` at
         communication step ``t``. Different sender ranks therefore hit
         different GPUs at the same step instead of creating a hotspot on one
         receiver.

    Supported routing methods:
    - DefaultMoeRoutingMethod (softmax -> topk)
    - RenormalizeMoeRoutingMethod (topk -> softmax)
    - RenormalizeNaiveMoeRoutingMethod (softmax -> topk -> renorm)
    - Llama4RenormalizeMoeRoutingMethod (topk -> sigmoid)
    - MiniMaxM2MoeRoutingMethod (sigmoid -> topk -> renorm, forces bias=0)
    - DeepSeekV3MoeRoutingMethod (sigmoid -> group routing, forces bias=0)

    Args:
        num_tokens: Number of tokens to route
        num_experts: Total number of experts
        experts_per_token: Number of experts each token is routed to (top-k)
        moe_ep_size: Number of GPUs for MoE expert parallelism
        ep_rank: Sender EP rank used to rotate the assignment stream
                 (0 to moe_ep_size-1)
        device: Device to create tensors on. Passing ``torch.device('cuda:N')``
            returns a GPU-resident tensor directly on that CUDA device.
        dtype: Data type for the logits tensor
        routing_method: The routing method instance to generate logits for.
            Grouped routers such as ``DeepSeekV3`` must already carry their
            group configuration on the routing method itself.

    Returns:
        torch.Tensor: Logits of shape ``[num_tokens, num_experts]`` allocated on
        ``device``.

        Typical output forms:
          - Flat routers may emit rows such as
            ``[-10, -10, 10, -10, 10, -10, -10, -10]`` where the large entries
            mark the intended top-k experts for that token.
          - Grouped routers such as ``DeepSeekV3`` may emit ranked rows such as
            ``[3, -10, 4, -10, -10, -10, -10, -10]`` where the relative
            magnitudes preserve expert ordering after group selection.

    Raises:
        ValueError: If the routing method type is not supported

    Note:
        Bias-aware planners may replace the routing bias callable on
        ``routing_method`` in place with a zero tensor so the synthesized
        ranking is not
        perturbed by learned correction terms.

    Example:
        >>> routing = RenormalizeMoeRoutingMethod(top_k=2)
        >>> logits = create_load_balanced_logits(
        ...     num_tokens=4, num_experts=8, experts_per_token=2,
        ...     moe_ep_size=4, ep_rank=1, device=torch.device('cuda:0'),
        ...     dtype=torch.float32, routing_method=routing
        ... )
        >>> logits.device
        device(type='cuda', index=0)
        >>> logits.shape
        torch.Size([4, 8])
        >>> logits[0].tolist()
        [-10.0, -10.0, 10.0, -10.0, 10.0, -10.0, -10.0, -10.0]
        >>> indices, scales = routing.apply(logits)
        >>> indices.shape
        torch.Size([4, 2])

        In this example the first token prefers experts 2 and 4, which live on
        different GPUs. Across the full batch the chosen experts cycle through
        all 4 GPUs, and the ``ep_rank=1`` rotation shifts the same-step receiver
        order so rank 1 starts from GPU 1 instead of GPU 0.
    """
    request = PerfectRouterRequest(num_tokens=num_tokens,
                                   num_experts=num_experts,
                                   experts_per_token=experts_per_token,
                                   moe_ep_size=moe_ep_size,
                                   ep_rank=ep_rank,
                                   device=device,
                                   dtype=dtype)
    return _build_perfect_router_logits(routing_method, request)

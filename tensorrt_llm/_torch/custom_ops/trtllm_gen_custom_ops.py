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

import os
from abc import abstractmethod
from copy import copy
from dataclasses import dataclass, replace
from functools import cache, lru_cache
from typing import TYPE_CHECKING, Callable, List, Optional, Tuple, Union

import torch

from tensorrt_llm._torch.utils import (ActType_TrtllmGen, Fp4QuantizedTensor,
                                       fp4_utils,
                                       get_last_power_of_2_num_tokens_buckets,
                                       last_positive_power_of_2,
                                       next_positive_power_of_2)

from ..autotuner import (AutoTuner, ConstraintSpec, DistributedTuningStrategy,
                         DynamicTensorSpec, OptimizationProfile, TunableRunner,
                         TuningConfig)
from .fast_custom_op import fast_custom_op

if TYPE_CHECKING:
    from typing import Protocol

    from tensorrt_llm._torch.moe.fused_moe.routing import BaseMoeRoutingMethod

    class _MoETacticRunner(Protocol):
        """The native NVFP4 and BF16 runners use the same tactic query."""

        def get_valid_configs(
            self,
            top_k: int,
            hidden_size: int,
            intermediate_size: int,
            num_local_experts: int,
            num_tokens: int,
            /,
        ) -> List[List[int]]:
            ...

    class _Bf16NativeRunner(_MoETacticRunner, Protocol):

        def run_moe(
            self,
            routing_logits: Optional[torch.Tensor],
            routing_bias: Optional[torch.Tensor],
            hidden_states: torch.Tensor,
            gemm1_weights: torch.Tensor,
            gemm2_weights: torch.Tensor,
            num_experts: int,
            top_k: int,
            n_group: Optional[int],
            topk_group: Optional[int],
            intermediate_size: int,
            local_expert_offset: int,
            local_num_experts: int,
            routed_scaling_factor: Optional[float],
            routing_method_type: int,
            do_finalize: bool,
            tactic: List[int],
            topk_weights: Optional[torch.Tensor],
            topk_ids: Optional[torch.Tensor],
            output: Optional[torch.Tensor],
            /,
        ) -> List[torch.Tensor]:
            ...


_MOE_AUTOTUNE_DUMMY_DISTRIBUTION_ENV = (
    "TRTLLM_GEN_MOE_AUTOTUNE_DUMMY_DISTRIBUTION")
# Distribution names control the *shape* of the autotune dummy topk
# (auto, random, or balanced). Whether the dummy targets the local expert
# shard or all experts is decided by the caller via the `use_dp` argument:
#
#   use_dp=True — mimics load-balanced DEP (Attention DP + MoE EP).
#   The system globally holds `ep_size * runtime_max_tokens_per_rank`
#   tokens which A2A perfectly distributes across the ep_size ranks,
#   so each rank's autotune dummy carries `runtime_max_tokens_per_rank`
#   rows whose top_k slots all live in the local expert shard
#   `[local_expert_offset, local_expert_offset + local_num_experts)`.
#   m_local per local expert = `num_tokens * top_k / local_num_experts`.
#
#   use_dp=False — pure EP (no Attention DP). The system never holds
#   `ep_size * runtime_max_tokens_per_rank` tokens; each rank sees its
#   own `runtime_max_tokens_per_rank` rows whose top_k slots span global
#   experts, so only ~1/ep_size of slots hit local experts. m_local per
#   local expert = `num_tokens * top_k / num_experts`.
#
#   auto (default) — selects round-robin or seeded random routing by load.
#   For ungrouped routing, auto uses balanced round-robin in [16, 512]
#   tokens/expert on both precomputed top-k and routing_logits paths.
#   Outside [16, 512], ungrouped auto uses seeded random routing.
#   For grouped routing, auto uses balanced round-robin at >= 16 tokens/expert
#   on precomputed top-k and seeded random routing on routing_logits.
#   Explicit balanced shapes precomputed top-k only; routing_logits stays random.
#
# The same `use_dp` flag also drives `_map_moe_num_tokens_to_bucket` in each
# runner's `get_dynamic_tensor_specs`. The autotuner sees `x` = the kernel
# m-dim of the input buffer (= the inflated A2A recv pool when use_dp=True,
# = per-rank tokens when use_dp=False) and must map it to one of the
# m_values profile buckets. The mapping:
#
#   1. If use_dp=True, deflate by ep_size to assume the avg-case
#      perfectly-distributed per-rank load `runtime_max_tokens_per_rank`.
#   2. If the result still exceeds MAX_PROFILE_BUCKET (8192) and the
#      caller appended a `tune_max_num_tokens` bucket past it, route
#      there — the caller added that bucket precisely so the kernel
#      gets timed at runtime scale instead of being clamped to 8192.
#   3. For FP4 block-scale with decode_tuning: keep counts below 8, round
#      counts up to 128 down to a multiple of 8.
#   4. Otherwise map into the half-octave ladder above 128 (powers of 2 plus
#      1.5 * 2^k midpoints: 192, 384, 768, 1536, 3072, 6144).
#      Floor counts <= 128 and pure-EP counts (use_dp=False, ep_size > 1).
#      Above 128, pick the nearest ladder bucket by geometric midpoint when no
#      `split_rows` cutoff lies inside [a, c).
#      Apply ascending `split_rows` cutoffs (`b <= r < deflated -> r + 1`) so
#      rows past a native cutoff tune separately.
_AUTO = "auto"
_ROUTING_KEY_VERSION = "v2"
_BALANCED = "balanced"
_RANDOM = "random"
_AUTO_BALANCED_MIN_TOKENS_PER_EXPERT = 16
# Shared heuristic: 2x the largest supported tile width (256 on FP4/MxE4m3;
# FP8/BF16 cap at 128, other runners at 64).
_AUTO_BALANCED_MAX_TOKENS_PER_EXPERT = 512


@cache
def _dummy_distribution() -> str:
    """The dummy distribution, read once: every runner keys on it."""
    return os.environ.get(_MOE_AUTOTUNE_DUMMY_DISTRIBUTION_ENV, _AUTO).lower()


def _get_moe_num_tokens_buckets(
        max_profile_bucket: int = 8192) -> Tuple[int, ...]:
    """Return power-of-2 buckets up to max_profile_bucket plus 1.5 * 2^k
    half-octave midpoints above 128."""
    pow2 = list(get_last_power_of_2_num_tokens_buckets(max_profile_bucket))
    midpoints = [
        b + b // 2 for b in pow2
        if b >= 128 and (b + b // 2) <= max_profile_bucket
    ]
    return tuple(sorted(set(pow2) | set(midpoints)))


def _map_moe_num_tokens_to_bucket(
        x: int,
        ep_size: int,
        use_dp: bool,
        tune_max_num_tokens: int,
        max_profile_bucket: int = 8192,
        decode_tuning: bool = False,
        split_rows: Tuple[int, ...] = (),
) -> int:
    """Map runtime input rows ``x`` to one of the runner's profile buckets."""
    deflated = x // ep_size if use_dp else x
    if (deflated > max_profile_bucket
            and tune_max_num_tokens > max_profile_bucket):
        return tune_max_num_tokens
    if decode_tuning and deflated < 8:
        b = max(1, deflated)
    elif decode_tuning and deflated <= 128:
        b = deflated // 8 * 8
    else:
        lo = min(max(1, last_positive_power_of_2(deflated)), max_profile_bucket)
        if deflated <= 128 or lo >= max_profile_bucket:
            b = lo
        else:
            mid = lo + lo // 2
            hi = lo * 2
            if mid <= max_profile_bucket:
                a, c = (lo, mid) if deflated < mid else (mid, hi)
            else:
                a, c = (lo, hi)
            if (c <= max_profile_bucket and (use_dp or ep_size <= 1)
                    and deflated * deflated >= a * c
                    and not any(a <= r < c for r in split_rows)):
                b = c
            else:
                b = a
    for r in split_rows:
        if 0 < r < max_profile_bucket and b <= r < deflated:
            b = r + 1
    return b


def _routing_key(num_experts: int, use_dp: bool, routing_method_type: int,
                 n_group: Optional[int], topk_group: Optional[int]) -> Tuple:
    """Autotuner cache-key fields for the routing a tactic is timed on (see the comment above).

    The expert shard is not one: every shard is timed on the same routing pattern, so EP ranks keep equal keys."""
    # Plain ints: the key is compared as a string, and a runner built in Python can get a RoutingMethodType
    # where the op's own calls get its int value.
    groups = tuple(None if group is None else int(group)
                   for group in (n_group, topk_group))
    # Bump _ROUTING_KEY_VERSION whenever the bucket ladder or a dummy generator
    # changes so caches saved under an earlier policy miss and retune.
    dist_key = f"{_dummy_distribution()}_{_ROUTING_KEY_VERSION}"
    return (int(num_experts), bool(use_dp), int(routing_method_type), *groups,
            dist_key)


class _TrtllmGenMoERunner(TunableRunner):
    """A TRTLLM-Gen MoE runner, keyed by its kernel and by the routing its tactics are timed on."""

    routing_key: Tuple

    @abstractmethod
    def _kernel_key(self) -> Tuple:
        """The members that decide which kernels and tactics are valid."""

    def unique_id(self) -> Tuple:
        return self._kernel_key() + self.routing_key


def _select_explicit_fallback_tactic(
        valid_tactics: List[List[int]]) -> List[int]:
    if not valid_tactics:
        raise RuntimeError(
            "The FP8 block-scale MoE runner has no valid fallback tactic for "
            "the current input shape.")

    # Prefer the widest valid token tile so the fallback uses the largest
    # routing workspace among the runner's candidates. Pick the lowest config
    # index within that tile to keep cache-miss behavior deterministic.
    return max(valid_tactics, key=lambda tactic: (tactic[0], -tactic[1]))


def prepare_dummy_topk_and_hook(
    topk_weights: Optional[torch.Tensor],
    topk_ids: Optional[torch.Tensor],
    hidden_states: torch.Tensor,
    routing_logits: Optional[torch.Tensor],
    routing_method_type: int,
    base_tuning_config: TuningConfig,
    top_k: int,
    num_experts: int,
    local_num_experts: int,
    n_group: Optional[int],
    topk_group: Optional[int],
    routed_scaling_factor: Optional[float],
    hidden_states_index: int = 2,
    local_expert_offset: int = 0,
    use_dp: bool = False,
) -> Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor, TuningConfig]:
    """
    Prepare dummy topk tensors and input pre-hook for AutoTuner profiling.

    This function handles attention DP scenarios where topk_weights/topk_ids are pre-computed.
    It creates dummy tensors to prevent the routing kernel from being called during profiling,
    and provides a hook to dynamically adjust tensor shapes when AutoTuner tries different
    token counts.

    NOTE: whether or not MoE accepts routing_logits or topk_id/topk_weights, ALWAYS start with dummy
    routing_logits then calculate the dummy topk_id/topk_weights according to model routing_method.
    This has found to more closely mirror the actual expert distribution and thus result in better
    e2e performance.

    Args:
        topk_weights: Pre-computed topk weights (None for normal routing scenario)
        topk_ids: Pre-computed topk ids (None for normal routing scenario)
        hidden_states: Hidden states tensor (used for shape and device)
        routing_logits: Routing logits (None if not provided)
        base_tuning_config: Base tuning config to add hook to
        top_k: Number of top experts to select
        num_experts: Total number of experts
        local_num_experts: Number of experts owned by this rank; defines the
            local-shard expert count and `auto`-mode load threshold when
            `use_dp=True` (unused for pure-EP `use_dp=False` dummy routing,
            which spans all `num_experts`).
        hidden_states_index: Index of hidden_states in input_tensors list (default: 2)
        local_expert_offset: First global expert id owned by this rank;
            used to translate local-shard indices back to global ids
            when `use_dp=True` (default 0).
        use_dp: When True, the dummy mimics the load-balanced DEP
            (Attention DP + MoE EP) regime — every top_k slot targets the
            local expert shard. When False (default), the dummy spans
            all global experts (pure-EP regime). See the module-level
            distribution comment for the full framing and the
            corresponding profile-bucket math driven by `round_rule`.

    Returns:
        Tuple of (routing_logits_for_tuner, topk_weights_for_tuner, topk_ids_for_tuner, tuning_config_with_hook)
    """

    # NOTE: This prevents auto-tuning related code from being executed in actual runs
    tuner = AutoTuner.get()
    if not tuner.is_tuning_mode:
        return routing_logits, topk_weights, topk_ids, base_tuning_config

    need_dummy_topk = (topk_weights is not None or topk_ids is not None)
    autotune_distribution = _dummy_distribution()
    supported_distributions = {_AUTO, _BALANCED, _RANDOM}
    if autotune_distribution not in supported_distributions:
        raise ValueError(
            f"Unsupported {_MOE_AUTOTUNE_DUMMY_DISTRIBUTION_ENV}={autotune_distribution!r}; "
            f"expected one of {sorted(supported_distributions)}")
    # Caller-supplied flag: under Attention DP + MoE EP each rank's autotune
    # dummy carries `runtime_max_tokens_per_rank` rows whose top_k slots
    # all target the local expert shard (the perfectly-distributed
    # post-A2A state). Under pure EP (use_dp=False) the dummy spans all
    # experts and only ~1/ep_size of slots hit local.
    is_local = use_dp
    is_grouped_routing = (n_group is not None and n_group > 1
                          and topk_group is not None
                          and 1 <= topk_group < n_group)

    def pad_with_remote_dummy_experts(topk_ids_local: torch.Tensor,
                                      device: torch.device) -> torch.Tensor:
        """Fill remaining slots with deterministic out-of-shard ids, mirroring
        production rows when local_num_experts < top_k: a row's top_k picks
        are distinct global experts, at most local_num_experts of them local.
        """
        num_tokens, k_local = topk_ids_local.shape
        remote = (local_expert_offset + local_num_experts + torch.arange(
            top_k - k_local, device=device, dtype=torch.int32)) % num_experts
        return torch.cat(
            [topk_ids_local,
             remote.unsqueeze(0).expand(num_tokens, -1)], dim=1)

    def _make_round_robin_topk_ids(num_tokens: int, n_target: int, k_fill: int,
                                   device: torch.device) -> torch.Tensor:
        stride = max(1, n_target // k_fill)
        base = torch.arange(k_fill, device=device, dtype=torch.int32) * stride
        token_idx = torch.arange(num_tokens, device=device,
                                 dtype=torch.int32).unsqueeze(1)
        return (base + token_idx) % n_target

    def _auto_uses_balanced(num_tokens: int, n_target: int,
                            k_fill: int) -> bool:
        if n_target <= 0:
            return False
        slots = num_tokens * k_fill
        if slots < _AUTO_BALANCED_MIN_TOKENS_PER_EXPERT * n_target:
            return False
        # Keep grouped precomputed routing balanced above 512; ungrouped
        # prefill above 512 returns to seeded random routing.
        if (not is_grouped_routing
                and slots > _AUTO_BALANCED_MAX_TOKENS_PER_EXPERT * n_target):
            return False
        return True

    def make_balanced_dummy_topk(
            num_tokens: int,
            device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Deterministic round-robin topk_ids of shape [num_tokens, top_k].

        `is_local` selects between two MoE deployment regimes:

          * `is_local=True` — DEP (Data + Expert Parallel + Attention
            DP). Mimics the load-balanced post-A2A layout: the global
            pool of `ep_size * runtime_max_tokens_per_rank` tokens is
            perfectly distributed across the ep_size ranks, so each
            rank sees `runtime_max_tokens_per_rank` rows whose top_k
            slots all live in the local expert shard
            `[local_expert_offset, local_expert_offset + local_num_experts)`.
            m_local per local expert = `num_tokens * top_k / local_num_experts`.
            Pure EP without Attention DP never has that many tokens in
            the system, so this regime is specific to DEP.

          * `is_local=False` — pure EP. Round-robin over all
            `num_experts`; only ~1/ep_size of slots hit local experts.
            m_local per local expert = `num_tokens * top_k / num_experts`.

        Formula (both regimes):
            n_target = local_num_experts if is_local else num_experts
            topk_ids[t, k] = (t + k * stride) % n_target  (+ local_expert_offset if is_local)

        Stride is picked so each row's filled entries stay distinct; when
        n_target < top_k (local regime only) the row is padded with
        out-of-shard ids (see pad_with_remote_dummy_experts).
        """
        n_target = local_num_experts if is_local else num_experts
        assert is_local or n_target >= top_k, (
            f"make_balanced_dummy_topk requires num_experts>={top_k} in "
            f"the global regime; got num_experts={num_experts}")
        k_fill = min(top_k, n_target)
        topk_ids = _make_round_robin_topk_ids(num_tokens, n_target, k_fill,
                                              device)
        if is_local:
            topk_ids = topk_ids + local_expert_offset
            if k_fill < top_k:
                topk_ids = pad_with_remote_dummy_experts(topk_ids, device)
        topk_weights = torch.ones(num_tokens,
                                  top_k,
                                  dtype=torch.bfloat16,
                                  device=device)
        return topk_weights, topk_ids

    def make_selected_dummy_topk(
            num_tokens: int,
            device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if autotune_distribution == _BALANCED:
            return make_balanced_dummy_topk(num_tokens, device)
        if autotune_distribution == _AUTO:
            n_target = local_num_experts if is_local else num_experts
            k_fill = min(top_k, n_target)
            if _auto_uses_balanced(num_tokens, n_target, k_fill):
                return make_balanced_dummy_topk(num_tokens, device)
        # Random regime (explicit `random`, `auto` at m_local < 16, or
        # ungrouped `auto` at m_local > 512):
        # `is_local` decides whether the dummy topk targets only local experts
        # (DEP) or spans all experts (pure EP). The local path bypasses
        # `routing_method.apply` and does a plain `torch.topk` on per-rank
        # logits, since the model's routing method emits global indices and
        # would have to be re-projected.
        return make_routing_dummy_topk(num_tokens, device)

    def make_routing_method(device: torch.device) -> "BaseMoeRoutingMethod":

        # Lazy import to avoid circular import: fused_moe imports from this module.
        from tensorrt_llm._torch.moe.fused_moe.routing import (
            ROUTING_METHOD_TYPE_TO_CLASS, RoutingMethodType)

        # Get routing method
        routing_cls_kwargs = {}
        if routing_method_type == RoutingMethodType.DeepSeekV3:
            # Zero correction bias: sigmoid(logits) is in (0, 1), so a unit-normal
            # bias dominates scores and collapses dummy routing onto ~top_k experts.
            has_explicit_groups = (n_group is not None and n_group > 1
                                   and topk_group is not None
                                   and topk_group > 0)
            eff_n_group = n_group if has_explicit_groups else 1
            eff_topk_group = topk_group if has_explicit_groups else 1
            eff_scaling = (1.0 if routed_scaling_factor is None else
                           routed_scaling_factor)
            routing_cls_kwargs.update({
                'n_group':
                eff_n_group,
                'topk_group':
                eff_topk_group,
                'routed_scaling_factor':
                eff_scaling,
                'is_fused':
                False,  # fuse_routing_kernel
                'callable_e_score_correction_bias':
                lambda: torch.zeros(
                    num_experts, dtype=torch.bfloat16, device=device)
            })
        if routing_method_type == RoutingMethodType.MiniMax2:
            routing_cls_kwargs.update({
                'callable_e_score_correction_bias':
                lambda: torch.zeros(
                    num_experts, dtype=torch.bfloat16, device=device),
                'num_experts':
                num_experts,
            })
        if routing_method_type == RoutingMethodType.SigmoidRenorm:
            routing_cls_kwargs.update({
                'num_experts': num_experts,
            })
        return ROUTING_METHOD_TYPE_TO_CLASS[routing_method_type](
            top_k=top_k, **routing_cls_kwargs)

    def make_random_dummy_routing_logits(
            num_tokens: int,
            device: torch.device,
            dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        gen = torch.Generator(device=device)
        gen.manual_seed(num_tokens)
        return torch.randn(num_tokens,
                           num_experts,
                           dtype=dtype,
                           device=device,
                           generator=gen)

    def make_dummy_routing_logits(
            num_tokens: int,
            device: torch.device,
            dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        if (autotune_distribution == _AUTO and not is_grouped_routing
                and num_experts >= top_k
                and _auto_uses_balanced(num_tokens, num_experts, top_k)):
            target_ids = _make_round_robin_topk_ids(num_tokens, num_experts,
                                                    top_k, device)
            gen = torch.Generator(device=device)
            gen.manual_seed(num_tokens)
            # Place every selected logit in [4, 6] above every base logit in
            # [-6, -4]; this leaves a ~0.96 sigmoid margin over
            # e_score_correction_bias without overflowing fp16/bf16.
            logits = (torch.rand(num_tokens,
                                 num_experts,
                                 dtype=dtype,
                                 device=device,
                                 generator=gen) * 2.0 - 6.0)
            selected = torch.linspace(6.0,
                                      4.0,
                                      top_k,
                                      dtype=dtype,
                                      device=device).unsqueeze(0).expand(
                                          num_tokens, -1)
            logits.scatter_(1, target_ids.long(), selected)
            return logits
        return make_random_dummy_routing_logits(num_tokens, device, dtype)

    def make_routing_dummy_topk(
        num_tokens: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Random topk dummy, seeded per bucket size so tuning is independent of
        the caller's RNG state and call order.

        `is_local` selects between two MoE deployment regimes (see the
        module-level distribution comment):

          * `is_local=True` (DEP) — generate logits over
            `local_num_experts`, take a plain `torch.topk`, then offset
            indices into the local expert shard. We deliberately bypass
            `routing_method.apply` here: the model's routing operates
            on the global `num_experts` and emits global indices, while
            the post-A2A dummy must fall entirely inside the local
            shard. CAVEAT: routing methods that group experts at global
            scale (e.g. DeepSeekV3 with `n_group` / `topk_group`,
            Llama4) won't have their group structure reflected, and
            grouped methods can be ill-defined when `local_num_experts`
            is smaller than the group cardinality. For a tuning dummy
            the distributional difference is acceptable; runtime still
            uses the real routing method.

          * `is_local=False` (pure EP) — generate logits over
            `num_experts` and run them through the model's routing method
            so the per-expert distribution matches what real inference
            would observe.
        """
        if is_local:
            gen = torch.Generator(device=device)
            gen.manual_seed(num_tokens)
            k_fill = min(top_k, local_num_experts)
            logits = torch.randn(num_tokens,
                                 local_num_experts,
                                 dtype=torch.bfloat16,
                                 device=device,
                                 generator=gen)
            # Plain topk over local logits — bypasses the model's
            # routing_method on purpose (see docstring caveat re:
            # grouped routings like DeepSeekV3 / Llama4). If the shard has
            # fewer than top_k experts, take all and pad (see helper).
            topk_ids = torch.topk(logits.float(), k_fill, dim=-1).indices.to(
                torch.int32) + local_expert_offset
            if k_fill < top_k:
                topk_ids = pad_with_remote_dummy_experts(topk_ids, device)
            topk_weights = torch.ones(num_tokens,
                                      top_k,
                                      dtype=torch.bfloat16,
                                      device=device)
            return topk_weights, topk_ids
        routing_method = make_routing_method(device)
        logits = make_random_dummy_routing_logits(num_tokens, device)
        topk_ids, topk_weights = routing_method.apply(logits)
        return topk_weights.to(torch.bfloat16), topk_ids

    routing_logits_dtype = (routing_logits.dtype
                            if routing_logits is not None else torch.bfloat16)

    # Create dummy topk tensors for precomputed top-k scenario
    if need_dummy_topk:
        # Attention DP / separated routing: topk is pre-computed, no routing needed
        topk_weights_for_tuner, topk_ids_for_tuner = make_selected_dummy_topk(
            hidden_states.shape[0], hidden_states.device)
        # Don't pass routing_logits to avoid C++ warning about all three being provided
        routing_logits_for_tuner = None
    else:
        # Normal routing: always synthesize seeded dummy logits (preserving
        # caller dtype) so warmup constant/skewed logits never collapse
        # profiling on matching-row buckets.
        routing_logits_for_tuner = make_dummy_routing_logits(
            hidden_states.shape[0], hidden_states.device, routing_logits_dtype)
        topk_weights_for_tuner = topk_weights
        topk_ids_for_tuner = topk_ids
        assert topk_weights_for_tuner is None
        assert topk_ids_for_tuner is None

    # Define hook to supply deterministic per-bucket dummy tensors during profiling
    def recreate_dummy_topk_if_needed(
            inputs: List[torch.Tensor]) -> List[torch.Tensor]:
        """Supply per-bucket dummy routing for every profiled bucket.

        AutoTuner._prepare_input_tensors fills int top-k by repeating the tuned
        call's rows and overwrites float tensors (bf16 weights, routing logits)
        with unseeded random values via ConstraintSpec, so the hook restores
        the initial tensor(s) on a matching row count and generates seeded
        dummy tensor(s) for resized buckets.
        """
        current_num_tokens = inputs[hidden_states_index].shape[0]

        # Only recreate if we originally created dummies
        if need_dummy_topk:
            if inputs[-1] is not None:
                if current_num_tokens == hidden_states.shape[0]:
                    inputs[-2], inputs[-1] = (topk_weights_for_tuner,
                                              topk_ids_for_tuner)
                else:
                    inputs[-2], inputs[-1] = make_selected_dummy_topk(
                        current_num_tokens, inputs[hidden_states_index].device)
            # Note: routing_logits is None in attention DP, no need to adjust
            assert inputs[0] is None
        # Recreate routing logits for every profiled bucket (ConstraintSpec
        # already resized inputs[0] to current_num_tokens with unseeded values).
        else:
            if current_num_tokens == hidden_states.shape[0]:
                inputs[0] = routing_logits_for_tuner
            else:
                inputs[0] = make_dummy_routing_logits(
                    current_num_tokens, inputs[hidden_states_index].device,
                    routing_logits_dtype)

        return inputs

    # Add inputs_pre_hook to handle shape changes during profiling
    tuning_config_with_hook = replace(
        base_tuning_config, inputs_pre_hook=recreate_dummy_topk_if_needed)

    return routing_logits_for_tuner, topk_weights_for_tuner, topk_ids_for_tuner, tuning_config_with_hook


def calculate_tile_tokens_dim(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    imbalance_factor: float = 1.0,
    max_tile_tokens_dim: int = 128,
) -> int:
    # We use the num_tokens after round mapping to generate tile tokens dim.
    # This is to keep the tuning tokens aligned with the tokens used for inference.
    num_tokens = min(next_positive_power_of_2(num_tokens), 4096)

    # Guess tokens per expert assuming perfect expert distribution first.
    num_tokens_per_expert = num_tokens * top_k // num_experts
    num_tokens_per_expert = int(num_tokens_per_expert * imbalance_factor)

    # And pad the number to the next power of 2.
    tile_tokens_dim = next_positive_power_of_2(num_tokens_per_expert)
    # For 128-256 tokens per expert, use 192 tokens per CTA tile.
    if num_tokens_per_expert > 128 and num_tokens_per_expert < 256:
        tile_tokens_dim = 192
    # Cap to 8-max_tile_tokens_dim tokens per CTA tile as it's the range supported by the kernel.
    tile_tokens_dim = min(max(tile_tokens_dim, 8), max_tile_tokens_dim)

    return tile_tokens_dim


@dataclass(frozen=True)
class FP4BlockScaleMoEInputs:

    routing_logits: Optional[torch.Tensor]
    routing_bias: Optional[torch.Tensor]
    hidden_states: torch.Tensor
    hidden_states_scale: torch.Tensor
    gemm1_weights: torch.Tensor
    gemm1_weights_scale: torch.Tensor
    gemm1_bias: torch.Tensor
    gemm1_alpha: torch.Tensor
    gemm1_beta: torch.Tensor
    gemm1_clamp_limit: torch.Tensor
    gemm2_weights: torch.Tensor
    gemm2_weights_scale: torch.Tensor
    gemm2_bias: torch.Tensor
    output1_scale_scalar: torch.Tensor
    output1_scale_gate_scalar: torch.Tensor
    output2_scale_scalar: torch.Tensor
    topk_weights: Optional[torch.Tensor] = None
    topk_ids: Optional[torch.Tensor] = None


class FP4BlockScaleMoERunner(_TrtllmGenMoERunner):

    runner_dict = dict()
    tuning_config = None
    decode_tuning = False
    decode_early_release_rows = 0
    decode_spare_sms = 0
    cute_fc2_rows = 0
    sm103_lowm_moe_rows = 0
    sm103_decode_pair = False

    def __init__(self,
                 num_experts: int,
                 top_k: int,
                 n_group: Optional[int],
                 topk_group: Optional[int],
                 intermediate_size: int,
                 local_expert_offset: int,
                 local_num_experts: int,
                 routed_scaling_factor: Optional[float],
                 routing_method_type: int,
                 do_finalize: bool,
                 act_type: int,
                 tune_max_num_tokens: int = 8192,
                 use_dp: bool = False,
                 decode_tuning: bool = False,
                 decode_early_release_rows: int = 0,
                 decode_spare_sms: int = 0,
                 cute_fc2_rows: int = 0,
                 sm103_lowm_moe_rows: int = 0,
                 sm103_decode_pair: bool = False):

        self.num_experts = num_experts
        self.top_k = top_k
        self.n_group = n_group
        self.topk_group = topk_group
        self.intermediate_size = intermediate_size
        self.local_expert_offset = local_expert_offset
        self.local_num_experts = local_num_experts
        self.routed_scaling_factor = routed_scaling_factor
        self.routing_method_type = routing_method_type
        self.do_finalize = do_finalize
        self.act_type = act_type
        # Declared by the model (decode_moe.select): decode-step tuning and kernels; the engine releases its
        # dependents after its own wait from decode_early_release_rows rows (0: never) and leaves decode_spare_sms
        # SMs of its persistent grid free (the backend's reserve_sms_for_concurrent_kernels for this call).
        self.decode_tuning = decode_tuning
        self.decode_early_release_rows = decode_early_release_rows
        self.decode_spare_sms = decode_spare_sms
        # Declared by the model (MoEDecodeOptions.cute_fc2_rows): un-finalized calls of up to that many rows run
        # their FC2 on the CuTe DSL kernel without the other decode kernels (decode_moe.cute_fc2_opt_in).
        self.cute_fc2_rows = cute_fc2_rows
        # Declared by the model (MoEDecodeOptions.sm103_lowm_moe_rows): on SM103, un-finalized calls of up to
        # that many rows run native SM103 low-M tcgen05 FC1 and packed-sSFB FC2 kernels where eligible.
        self.sm103_lowm_moe_rows = sm103_lowm_moe_rows
        # Declared by the model: on SM103, six-row calls of a dynamic EP2 or EP4 split that take the CuTe FC2 run
        # the paired CuTe FC1 and FC2 instead (sm103_decode_pair.try_sm103_decode_pair).
        self.sm103_decode_pair = sm103_decode_pair
        self.use_dp = use_dp

        self._sm103_native_active = False
        split_rows: Tuple[int, ...] = ()
        if (sm103_lowm_moe_rows > 0 and not use_dp and not do_finalize
                and act_type == int(ActType_TrtllmGen.SwiGlu)
                and intermediate_size > 0 and intermediate_size % 64 == 0):
            from ..moe.fused_moe.trtllm_gen import decode_moe
            if decode_moe.sm103_lowm_moe_supported():
                self._sm103_native_active = True
                # Split buckets at every row count after which the runner switches kernels:
                # the native FC1 limit and native rows; without decode tuning also cute_fc2_rows
                # for weights where native FC2 declines and falls back to cubins above cute_fc2_rows.
                points = {
                    min(sm103_lowm_moe_rows,
                        decode_moe.SM103_LOWM_FC1_MAX_TOKENS),
                    sm103_lowm_moe_rows,
                }
                if not decode_tuning and cute_fc2_rows > 0:
                    points.add(cute_fc2_rows)
                split_rows = tuple(sorted(points))
        self.tuning_config = FP4BlockScaleMoERunner.get_tuning_config(
            self.num_experts // self.local_num_experts,
            tune_max_num_tokens=tune_max_num_tokens,
            use_dp=use_dp,
            decode_tuning=decode_tuning,
            split_rows=split_rows)
        self.routing_key = _routing_key(num_experts, use_dp,
                                        routing_method_type, n_group,
                                        topk_group)

    def _kernel_key(self) -> Tuple:
        key = (self.top_k, self.intermediate_size, self.local_num_experts,
               self.act_type)
        if self._sm103_native_active:
            key = key + ("sm103_lowm", self.sm103_lowm_moe_rows)
        # Without decode tuning the key is the base tuple. With it, finalized and un-finalized calls run
        # different kernels (decode_moe.select), so they are tuned apart.
        return key + (True, self.do_finalize) if self.decode_tuning else key

    def get_runner(self):
        instance_key = (self.act_type, )
        if instance_key not in FP4BlockScaleMoERunner.runner_dict:
            FP4BlockScaleMoERunner.runner_dict[
                instance_key] = torch.classes.trtllm.FP4BlockScaleMoERunner(
                    self.act_type)
        return FP4BlockScaleMoERunner.runner_dict[instance_key]

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: List[int] = [-1, -1],
        output: Optional[torch.Tensor] = None,
        prerouted: Optional[Tuple[List[torch.Tensor], torch.Tensor,
                                  torch.Tensor]] = None,
        engine_state: Optional[torch.Tensor] = None,
        lamport_out: Optional[torch.Tensor] = None,
        candidates: Optional[torch.Tensor] = None,
        routing_tables: Optional[torch.Tensor] = None,
        routing_tiles: Tuple[int, ...] = (),
        dynamic_inputs: Optional[List[torch.Tensor]] = None,
        routing_max_ctas: int = 0,
    ) -> torch.Tensor:
        """``prerouted``: (routing tables for ``tactic``'s tile, top-k ids, BF16
        top-k weights); the tables number this rank's experts from 0 (-1:
        another rank), so the kernels run an all-local problem and skip the
        routing kernel. ``engine_state`` / ``lamport_out``: see
        ``decode_moe.select`` and ``decode_moe.LamportFc2Buffer``; an
        un-finalized call that takes ``ENGINE`` or ``CUTE_FC2`` leaves its FC2
        rows in ``lamport_out`` (and returns that view), a ``CUBIN`` call
        returns its own rows and leaves ``lamport_out`` untouched.
        ``candidates``: ``PreroutedRouting.candidates``; the call must take
        ``ENGINE``, which fills ``prerouted`` from them. ``routing_tables``
        ([tiles, 5, width], one per tile of ``routing_tiles``) replace the
        routing kernel for tactics of those tiles; other tiles route in the
        runner (the decode kernels do not take them). ``dynamic_inputs``:
        ``inputs`` with every expert's weights; ``routing_tables`` then assign
        this call's share of all of them (with another tile's tactic replaced
        by one of a table tile, as every rank must run the assignment); without
        tables the call runs ``inputs``, the static slot range.
        ``routing_max_ctas`` > 0 bounds the CTAs the tables assign: the GEMMs
        launch that many."""
        assert isinstance(tactic, list)

        local_num_experts = self.local_num_experts
        if dynamic_inputs is not None and routing_tables is not None:
            inputs = dynamic_inputs
            local_num_experts = dynamic_inputs[4].shape[0]
            if tactic[0] not in routing_tiles:
                tactic = self._table_tactic(inputs, local_num_experts,
                                            routing_tiles)
        args = FP4BlockScaleMoEInputs(*inputs)
        kernel_runner = self.get_runner()
        # The positional arguments of the runner's run_moe / run_moe_prerouted
        # (fp4BlockScaleMoe.cpp; decode_moe.GEMM2_BIAS_ARG and its siblings
        # name the ones its FC1-only entries drop), then those of the entry's
        # routing tables.
        run_args: Tuple[object, ...]
        table_args: Tuple[object, ...] = ()
        if prerouted is not None:
            tables, topk_ids, topk_weights = prerouted
            run_args = (
                None, None, args.hidden_states, args.hidden_states_scale,
                args.gemm1_weights, args.gemm1_weights_scale, args.gemm1_bias,
                args.gemm1_alpha, args.gemm1_beta, args.gemm1_clamp_limit,
                args.gemm2_weights, args.gemm2_weights_scale, args.gemm2_bias,
                args.output1_scale_scalar, args.output1_scale_gate_scalar,
                args.output2_scale_scalar, self.local_num_experts, self.top_k,
                self.n_group, self.topk_group, self.intermediate_size, 0,
                self.local_num_experts, self.routed_scaling_factor,
                self.routing_method_type, self.do_finalize, tactic,
                topk_weights, topk_ids, output, *tables, tactic[0])
            entry = "run_moe_prerouted"
        else:
            num_experts, local_expert_offset = self.num_experts, self.local_expert_offset
            if routing_tables is not None and local_num_experts != self.num_experts:
                if tactic[0] in routing_tiles:
                    # Tables number this rank's experts from 0: to the runner they are all its experts.
                    num_experts, local_expert_offset = local_num_experts, 0
                else:
                    # Routing in the runner needs the global numbering.
                    routing_tables = None
            elif routing_tables is not None:
                local_expert_offset = 0
            run_args = (args.routing_logits, args.routing_bias,
                        args.hidden_states, args.hidden_states_scale,
                        args.gemm1_weights, args.gemm1_weights_scale,
                        args.gemm1_bias, args.gemm1_alpha, args.gemm1_beta,
                        args.gemm1_clamp_limit, args.gemm2_weights,
                        args.gemm2_weights_scale, args.gemm2_bias,
                        args.output1_scale_scalar,
                        args.output1_scale_gate_scalar,
                        args.output2_scale_scalar, num_experts, self.top_k,
                        self.n_group, self.topk_group, self.intermediate_size,
                        local_expert_offset, local_num_experts,
                        self.routed_scaling_factor, self.routing_method_type,
                        self.do_finalize, tactic, args.topk_weights,
                        args.topk_ids, output)
            entry = "run_moe"
            if routing_tables is not None:
                if self.decode_tuning or candidates is not None:
                    raise ValueError(
                        "routing tables do not combine with the decode kernels")
                entry = "run_moe_routing_tables"
                table_args = (routing_tables, list(routing_tiles))
                if routing_max_ctas > 0:
                    entry = "run_moe_bounded"
                    table_args = (*table_args, routing_max_ctas)
        run = getattr(kernel_runner, entry)
        if self.decode_tuning or candidates is not None:
            return self._forward_decode(args, kernel_runner, run, run_args,
                                        tactic, output, prerouted, engine_state,
                                        lamport_out, candidates)
        if self.cute_fc2_rows > 0 or self.sm103_lowm_moe_rows > 0:
            from ..moe.fused_moe.trtllm_gen import decode_moe
            sm103_rows = (self.sm103_lowm_moe_rows
                          if self.sm103_lowm_moe_rows > 0
                          and decode_moe.sm103_lowm_moe_supported(
                              args.gemm2_weights.device) else 0)
            # Raise the bound above cute_fc2_rows only where the native FC2 serves these weights.
            native_rows = (sm103_rows if sm103_rows > 0
                           and decode_moe.sm103_lowm_fc2_serves(args) else 0)
            tile_k = decode_moe.cute_fc2_opt_in(
                kernel_runner,
                self.act_type,
                tactic,
                args,
                top_k=self.top_k,
                intermediate_size=self.intermediate_size,
                rows=max(self.cute_fc2_rows, native_rows),
                use_dp=self.use_dp,
                do_finalize=self.do_finalize,
                output=output)
            if tile_k is not None:
                if (self.sm103_decode_pair and dynamic_inputs is not None
                        and routing_tables is not None and lamport_out is None
                        and prerouted is None
                        and not AutoTuner.get().is_tuning_mode):
                    from ..moe.fused_moe.trtllm_gen.sm103_decode_pair import \
                        try_sm103_decode_pair
                    pair = try_sm103_decode_pair(args, self.act_type,
                                                 routing_tables, routing_tiles,
                                                 routing_max_ctas, tile_k)
                    if pair is not None:
                        return pair
                use_sm103 = (sm103_rows > 0
                             and args.hidden_states.shape[0] <= sm103_rows)
                fc1_outputs = decode_moe.run_fc1_for_cute_fc2(
                    args,
                    self.act_type,
                    top_k=self.top_k,
                    local_expert_offset=self.local_expert_offset,
                    local_num_experts=local_num_experts,
                    routing_tables=routing_tables,
                    routing_tiles=routing_tiles,
                    routing_max_ctas=routing_max_ctas,
                    prerouted=prerouted,
                    use_dp=self.use_dp,
                    do_finalize=self.do_finalize,
                    output=output,
                    lamport_out=lamport_out,
                    fallback_fc1=lambda: getattr(kernel_runner, entry + "_fc1")
                    (*decode_moe.fc1_only_args(run_args), *table_args),
                    use_sm103=use_sm103,
                )
                return decode_moe.run_cute_fc2(fc1_outputs,
                                               args,
                                               lamport_out,
                                               cubin_tile_k=tile_k,
                                               record=True,
                                               use_sm103=use_sm103)
        # Every other call: the runner's own kernels; a Lamport buffer only
        # goes to ENGINE / CUTE_FC2.
        return run(*run_args, *table_args)

    def _table_tactic(self, inputs: List[torch.Tensor], local_num_experts: int,
                      routing_tiles: Tuple[int, ...]) -> List[int]:
        """The first valid tactic of a tile in ``routing_tiles``."""
        args = FP4BlockScaleMoEInputs(*inputs)
        for tactic in self.get_runner().get_valid_configs(
                self.top_k, args.hidden_states.shape[1] * 2,
                self.intermediate_size, local_num_experts,
                args.hidden_states.shape[0]):
            if tactic[0] in routing_tiles:
                return list(tactic)
        raise RuntimeError(
            f"no MoE tactic of the routing tiles {routing_tiles}")

    def _forward_decode(
        self,
        args: FP4BlockScaleMoEInputs,
        kernel_runner: torch.ScriptObject,
        run: Callable[..., List[torch.Tensor]],
        run_args: Tuple[object, ...],
        tactic: List[int],
        output: Optional[torch.Tensor],
        prerouted: Optional[Tuple[List[torch.Tensor], torch.Tensor,
                                  torch.Tensor]],
        engine_state: Optional[torch.Tensor],
        lamport_out: Optional[torch.Tensor],
        candidates: Optional[torch.Tensor],
    ) -> List[torch.Tensor]:
        """``forward`` of a call that may take the decode kernels
        (``decode_moe.select``); ``run`` / ``run_args``: the runner entry point
        and its arguments for the CUBIN call."""
        from ..moe.fused_moe.trtllm_gen import decode_moe
        kernel = decode_moe.DecodeKernel.CUBIN
        if self.decode_tuning:
            kernel = decode_moe.select(kernel_runner,
                                       self.act_type,
                                       tactic,
                                       args,
                                       top_k=self.top_k,
                                       do_finalize=self.do_finalize,
                                       output=output,
                                       intermediate_size=self.intermediate_size,
                                       prerouted=prerouted is not None,
                                       engine_state=engine_state)
        if candidates is not None and kernel != decode_moe.DecodeKernel.ENGINE:
            raise ValueError(
                "pre-routed candidates need the decode MoE engine, which this "
                f"call does not take ({kernel})")
        if kernel == decode_moe.DecodeKernel.ENGINE:
            tables, topk_ids, topk_weights = prerouted
            m = args.hidden_states.shape[0]
            return decode_moe.run_engine(
                args,
                tables,
                tactic[0],
                self.top_k,
                self.local_num_experts,
                engine_state,
                lamport_out,
                release_after_wait=0 < self.decode_early_release_rows <= m,
                spare_sms=self.decode_spare_sms,
                candidates=candidates,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                local_start=self.local_expert_offset)
        if kernel == decode_moe.DecodeKernel.CUTE_FC2:
            cubin_tile_k = decode_moe.fc2_cubin_tile_k(kernel_runner,
                                                       self.act_type, tactic)
            use_sm103 = (self.sm103_lowm_moe_rows > 0
                         and args.hidden_states.shape[0]
                         <= self.sm103_lowm_moe_rows)
            fc1_entry = getattr(
                kernel_runner, "run_moe_prerouted_fc1"
                if prerouted is not None else "run_moe_fc1")
            fc1_outputs = decode_moe.run_fc1_for_cute_fc2(
                args,
                self.act_type,
                top_k=self.top_k,
                local_expert_offset=self.local_expert_offset,
                local_num_experts=self.local_num_experts,
                routing_tables=None,
                routing_tiles=(),
                routing_max_ctas=0,
                prerouted=prerouted,
                use_dp=self.use_dp,
                do_finalize=self.do_finalize,
                output=output,
                lamport_out=lamport_out,
                fallback_fc1=lambda: fc1_entry(*decode_moe.fc1_only_args(
                    run_args)),
                use_sm103=use_sm103,
            )
            return decode_moe.run_cute_fc2(fc1_outputs,
                                           args,
                                           lamport_out,
                                           cubin_tile_k,
                                           use_sm103=use_sm103)
        return run(*run_args)

    def get_valid_tactics(self, inputs: List[torch.Tensor],
                          profile: OptimizationProfile,
                          **kwargs) -> List[List[int]]:

        args = FP4BlockScaleMoEInputs(*inputs)

        num_tokens = args.hidden_states.shape[0]

        # The hidden size is actually 2 * hidden_size because we pack 2x e2m1
        # into 1 byte.
        hidden_size = args.hidden_states.shape[1] * 2

        kernel_runner = self.get_runner()

        tactics = kernel_runner.get_valid_configs(
            self.top_k,
            hidden_size,
            self.intermediate_size,
            self.local_num_experts,
            num_tokens,
        )

        return tactics

    def tactic_name(self, tactic: List[int]) -> Optional[str]:
        """The gemm1 / gemm2 kernel names of a ``[tileN, config]`` tactic; "fallback" for the default."""
        tile_n, config = (int(v) for v in tactic)
        if tile_n == -1 or config == -1:
            return "fallback"
        return self.get_runner().get_config_name(tile_n, config)

    @classmethod
    def get_dynamic_tensor_specs(
        cls,
        ep_size: int,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False,
        decode_tuning: bool = False,
        split_rows: Tuple[int, ...] = ()
    ) -> Tuple[DynamicTensorSpec, ...]:
        HIDDEN_STATES_IDX = 2
        TUNED_DIM = 0
        MAX_PROFILE_BUCKET = 8192

        m_values = _get_moe_num_tokens_buckets(MAX_PROFILE_BUCKET)
        if decode_tuning:
            # Decode steps run multiples of (1 + draft length) tokens: an exact
            # bucket below 8 and one per multiple of 8 up to 128.
            m_values = tuple(
                sorted(
                    set(m_values) | set(range(1, 8)) | set(range(8, 129, 8))))
        extra_splits = {r + 1 for r in split_rows if 0 < r < MAX_PROFILE_BUCKET}
        if extra_splits:
            m_values = tuple(sorted(set(m_values) | extra_splits))
        if tune_max_num_tokens > MAX_PROFILE_BUCKET:
            m_values = tuple(m_values) + (tune_max_num_tokens, )

        def round_rule(x: int) -> int:
            return _map_moe_num_tokens_to_bucket(
                x,
                ep_size=ep_size,
                use_dp=use_dp,
                tune_max_num_tokens=tune_max_num_tokens,
                max_profile_bucket=MAX_PROFILE_BUCKET,
                decode_tuning=decode_tuning,
                split_rows=split_rows,
            )

        specs = (DynamicTensorSpec(HIDDEN_STATES_IDX,
                                   TUNED_DIM,
                                   m_values,
                                   map_to_tuning_buckets=round_rule), )

        return specs

    @classmethod
    def get_constraint_specs(cls) -> Tuple[ConstraintSpec, ...]:

        def _constrain_to_num_tokens(shapes: Tuple[torch.Size]) -> int:
            HIDDEN_STATES_IDX = 2
            NUM_TOKENS_DIM = 0

            num_tokens = shapes[HIDDEN_STATES_IDX][NUM_TOKENS_DIM]

            return num_tokens

        def _constrain_fp4_linear_layout(shapes: Tuple[torch.Size]) -> int:
            HIDDEN_STATES_IDX = 2
            NUM_TOKENS_DIM = 0
            HIDDEN_SIZE_DIM = 1

            num_tokens = shapes[HIDDEN_STATES_IDX][NUM_TOKENS_DIM]

            # The hidden size is actually 2 * hidden_size because we pack 2x e2m1
            hidden_size = shapes[HIDDEN_STATES_IDX][HIDDEN_SIZE_DIM] * 2

            sf_linear_size = num_tokens * (hidden_size // 16)

            return sf_linear_size

        HIDDEN_STATES_SCALE_IDX = 3
        CONSTRAINED_HS_SCALE_DIM = 0

        constraint_hidden_states_scale = ConstraintSpec(
            HIDDEN_STATES_SCALE_IDX, CONSTRAINED_HS_SCALE_DIM,
            _constrain_fp4_linear_layout)

        ROUTER_LOGITS_IDX = 0
        CONSTRAINED_RL_DIM = 0
        TOPK_WEIGHTS_IDX = 16
        TOPK_IDS_IDX = 17

        constraint_routing_logits = ConstraintSpec(ROUTER_LOGITS_IDX,
                                                   CONSTRAINED_RL_DIM,
                                                   _constrain_to_num_tokens)
        constraint_topk_weights = ConstraintSpec(TOPK_WEIGHTS_IDX,
                                                 CONSTRAINED_RL_DIM,
                                                 _constrain_to_num_tokens)
        constraint_topk_ids = ConstraintSpec(TOPK_IDS_IDX, CONSTRAINED_RL_DIM,
                                             _constrain_to_num_tokens)

        constraint_specs_tuple = (
            constraint_hidden_states_scale,
            constraint_routing_logits,
            constraint_topk_weights,
            constraint_topk_ids,
        )

        return constraint_specs_tuple

    @classmethod
    @lru_cache(maxsize=None)
    def get_tuning_config(
        cls,
        ep_size: int,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False,
        decode_tuning: bool = False,
        split_rows: Tuple[int, ...] = ()
    ) -> TuningConfig:
        """``decode_tuning`` (declared by the model): exact buckets for the decode
        steps' token counts, and every rank runs rank 0's tactic, as ranks that
        time a decode shape differently would run different tactics and the
        slowest rank sets every layer's pace. ``split_rows``: ascending row cutoffs
        where the runner switches kernels; each cutoff ``r`` adds bucket ``r + 1``
        so rows just above ``r`` are tuned separately from bucket ``<= r``."""

        dynamic_tensor_specs = cls.get_dynamic_tensor_specs(
            ep_size, tune_max_num_tokens, use_dp, decode_tuning, split_rows)
        constraint_specs = cls.get_constraint_specs()

        tuning_config = TuningConfig(
            dynamic_tensor_specs=dynamic_tensor_specs,
            constraint_specs=constraint_specs,
            tune_max_num_tokens=max(8192, tune_max_num_tokens),
            distributed_tuning_strategy=DistributedTuningStrategy.BROADCAST
            if decode_tuning else DistributedTuningStrategy.INDEPENDENT)

        return tuning_config

    def lookup_tactic(
            self, inputs: List[Optional[torch.Tensor]]) -> Optional[List[int]]:
        """The [tile, config] the op runs for ``inputs`` (its tensor arguments
        in ``FP4BlockScaleMoEInputs`` order; activations may be meta tensors):
        the tuned choice, or None (not tuned yet). A caller that routes the
        tokens itself builds its tables for this tile and passes the tactic as
        ``prerouted_tactic``."""
        shapes = tuple(
            t.size() if isinstance(t, torch.Tensor) else torch.Size((0, ))
            for t in inputs)
        hit, _, tactic, _ = AutoTuner.get().profiling_cache.search_cache(
            "trtllm::fp4_block_scale_moe_runner", [self], shapes,
            self.tuning_config)
        if not hit or tactic == -1:
            return None
        return [int(tactic[0]), int(tactic[1])]


def _run_fp4_block_scale_moe(routing_logits: Optional[torch.Tensor],
                             routing_bias: Optional[torch.Tensor],
                             hidden_states: torch.Tensor,
                             hidden_states_scale: torch.Tensor,
                             gemm1_weights: torch.Tensor,
                             gemm1_weights_scale: torch.Tensor,
                             gemm1_bias: torch.Tensor,
                             gemm1_alpha: torch.Tensor,
                             gemm1_beta: torch.Tensor,
                             gemm1_clamp_limit: torch.Tensor,
                             gemm2_weights: torch.Tensor,
                             gemm2_weights_scale: torch.Tensor,
                             gemm2_bias: torch.Tensor,
                             output1_scale_scalar: torch.Tensor,
                             output1_scale_gate_scalar: torch.Tensor,
                             output2_scale_scalar: torch.Tensor,
                             num_experts: int,
                             top_k: int,
                             n_group: Optional[int],
                             topk_group: Optional[int],
                             intermediate_size: int,
                             local_expert_offset: int,
                             local_num_experts: int,
                             routed_scaling_factor: Optional[float],
                             routing_method_type: int,
                             do_finalize: bool,
                             act_type: int = ActType_TrtllmGen.SwiGlu.value,
                             topk_weights: Optional[torch.Tensor] = None,
                             topk_ids: Optional[torch.Tensor] = None,
                             output: Optional[torch.Tensor] = None,
                             tune_max_num_tokens: int = 8192,
                             use_dp: bool = False,
                             prerouted_tables: Optional[torch.Tensor] = None,
                             prerouted_ids: Optional[torch.Tensor] = None,
                             prerouted_weights: Optional[torch.Tensor] = None,
                             prerouted_tactic: Optional[List[int]] = None,
                             prerouted_candidates: Optional[
                                 torch.Tensor] = None,
                             decode_tuning: bool = False,
                             decode_engine_state: Optional[torch.Tensor] = None,
                             lamport_fc2_out: Optional[torch.Tensor] = None,
                             decode_early_release_rows: int = 0,
                             decode_spare_sms: int = 0,
                             routing_tables: Optional[torch.Tensor] = None,
                             routing_tiles: Optional[List[int]] = None,
                             routing_max_ctas: int = 0,
                             cute_fc2_rows: int = 0,
                             sm103_lowm_moe_rows: int = 0,
                             sm103_decode_pair: bool = False,
                             dynamic_experts: int = 0) -> List[torch.Tensor]:
    """``decode_tuning``: see ``FP4BlockScaleMoERunner.get_tuning_config``.

    ``decode_engine_state``: the calling backend's decode MoE engine state
    (``moe_persistent_engine.new_state``), which pre-routed calls need to take
    the engine; ``decode_early_release_rows`` /
    ``decode_spare_sms``: see ``FP4BlockScaleMoERunner``. ``lamport_fc2_out``: a ``decode_moe.LamportFc2Buffer`` tensor; with
    ``do_finalize=False`` a call that takes ``ENGINE`` or ``CUTE_FC2`` writes
    its FC2 rows there and returns an empty tensor in their place (an output
    may not alias an input); a ``CUBIN`` call returns its own rows.

    ``prerouted_tables`` (flat int32 routing tables), ``prerouted_ids`` /
    ``prerouted_weights`` (top-k ids, BF16 top-k weights), built for
    ``prerouted_tactic``'s tile (``lookup_tactic``): the op
    runs that tactic and skips its routing kernel; with ``do_finalize=False``
    it then returns the FC2 rows only (the top-k weights and the expanded ->
    permuted index are the caller's tensors). ``prerouted_candidates``
    (``PreroutedRouting.candidates``): the decode MoE engine writes those
    tables, ids and weights itself.

    ``routing_tables`` replace the routing kernel for tactics of the tiles in
    ``routing_tiles``. Unfinalized, a run on them returns an empty ``[0, tile]``
    permutation: the permutation is row 0 of that tile's table.
    ``routing_max_ctas`` > 0 bounds the CTAs the ``routing_tables`` assign.

    ``cute_fc2_rows``: ``MoEDecodeOptions.cute_fc2_rows`` (see
    ``decode_moe.cute_fc2_opt_in``). ``sm103_decode_pair``: see
    ``FP4BlockScaleMoERunner``. ``dynamic_experts`` > 0 (dynamic expert
    parallelism): the per-expert inputs hold that many experts and the
    ``routing_tables`` assign this call's share of them; the tuner and runs
    without the tables see the static slot range ``[local_expert_offset,
    local_expert_offset + local_num_experts)``."""

    full_experts = None
    if dynamic_experts:
        full_experts = (gemm1_weights, gemm1_weights_scale, gemm1_bias,
                        gemm1_alpha, gemm1_beta, gemm1_clamp_limit,
                        gemm2_weights, gemm2_weights_scale, gemm2_bias,
                        output1_scale_scalar, output1_scale_gate_scalar,
                        output2_scale_scalar)
        (gemm1_weights, gemm1_weights_scale, gemm1_bias, gemm1_alpha,
         gemm1_beta, gemm1_clamp_limit, gemm2_weights, gemm2_weights_scale,
         gemm2_bias, output1_scale_scalar, output1_scale_gate_scalar,
         output2_scale_scalar) = (None if t is None else t.narrow(
             0, local_expert_offset, local_num_experts) for t in full_experts)

    tuner = AutoTuner.get()
    kernel_runner = FP4BlockScaleMoERunner(
        num_experts,
        top_k,
        n_group,
        topk_group,
        intermediate_size,
        local_expert_offset,
        local_num_experts,
        routed_scaling_factor,
        routing_method_type,
        do_finalize,
        act_type,
        tune_max_num_tokens=tune_max_num_tokens,
        use_dp=use_dp,
        decode_tuning=decode_tuning,
        decode_early_release_rows=decode_early_release_rows,
        decode_spare_sms=decode_spare_sms,
        cute_fc2_rows=cute_fc2_rows,
        sm103_lowm_moe_rows=sm103_lowm_moe_rows,
        sm103_decode_pair=sm103_decode_pair,
    )

    # Prepare dummy topk tensors and hook for AutoTuner profiling
    routing_logits_for_tuner, topk_weights_for_tuner, topk_ids_for_tuner, tuning_config_with_hook = \
        prepare_dummy_topk_and_hook(
            routing_method_type=routing_method_type,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            hidden_states=hidden_states,
            routing_logits=routing_logits,
            base_tuning_config=kernel_runner.tuning_config,
            top_k=top_k,
            num_experts=num_experts,
            local_num_experts=local_num_experts,
            n_group=n_group,
            topk_group=topk_group,
            routed_scaling_factor=routed_scaling_factor,
            hidden_states_index=2,
            local_expert_offset=local_expert_offset,
            use_dp=use_dp,
        )

    # Build input_tensors_for_tuner
    input_tensors_for_tuner = [
        routing_logits_for_tuner,
        routing_bias,
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm1_bias,
        gemm1_alpha,
        gemm1_beta,
        gemm1_clamp_limit,
        gemm2_weights,
        gemm2_weights_scale,
        gemm2_bias,
        output1_scale_scalar,
        output1_scale_gate_scalar,
        output2_scale_scalar,
        topk_weights_for_tuner,  # Dummy if need_dummy_topk, else actual value
        topk_ids_for_tuner,  # Dummy if need_dummy_topk, else actual value
    ]

    # A copy: the tuner below must still see the dummy routing tensors.
    input_tensors = list(input_tensors_for_tuner)
    input_tensors[
        0] = routing_logits  # replace dummy routing logits with actual routing logits
    input_tensors[-2] = topk_weights  # replace dummy topk_weights with actual
    input_tensors[-1] = topk_ids  # replace dummy topk_ids with actual
    if prerouted_tables is not None:
        from ..moe.fused_moe.trtllm_gen.decode_front import \
            prerouted_table_views
        result = kernel_runner(input_tensors,
                               tactic=list(prerouted_tactic),
                               output=output,
                               prerouted=(prerouted_table_views(
                                   prerouted_tables, hidden_states.shape[0],
                                   top_k, local_num_experts,
                                   prerouted_tactic[0]), prerouted_ids,
                                          prerouted_weights),
                               engine_state=decode_engine_state,
                               lamport_out=lamport_fc2_out,
                               candidates=prerouted_candidates)
        if not do_finalize:
            result = result[:1]
    else:
        kernel_runner, best_tactic = tuner.choose_one(
            "trtllm::fp4_block_scale_moe_runner",
            [kernel_runner],
            tuning_config_with_hook,
            input_tensors_for_tuner,
        )
        table_kwargs = {}
        if routing_tables is not None:
            table_kwargs = dict(routing_tables=routing_tables,
                                routing_tiles=tuple(routing_tiles or ()),
                                routing_max_ctas=routing_max_ctas)
        if full_experts is not None:
            table_kwargs["dynamic_inputs"] = (input_tensors[:4] +
                                              list(full_experts) +
                                              input_tensors[16:])
        result = kernel_runner(
            input_tensors,
            tactic=[-1, -1] if best_tactic == -1 else best_tactic,
            output=output,
            lamport_out=lamport_fc2_out,
            **table_kwargs)
    # Rows written into the Lamport buffer come back as the empty placeholder
    # (an output may not alias an input; moe_op_backend hands the buffer on).
    if lamport_fc2_out is not None and not do_finalize:
        from ..moe.fused_moe.trtllm_gen.decode_moe import rows_in_lamport
        if rows_in_lamport(result[0], lamport_fc2_out):
            return [result[0].new_empty(0), *result[1:]]
    # When output is provided and do_finalize=True, the result is written in-place to output.
    # The schema declares no output that aliases an input, so return an empty
    # placeholder rather than output itself.
    # Callers should use output directly when they provide it.
    if output is not None and do_finalize:
        return [torch.empty(0, device=output.device, dtype=output.dtype)]
    return result


@fast_custom_op("trtllm::fp4_block_scale_moe_runner",
                mutates_args=(),
                device_types=None)
def fp4_block_scale_moe_runner(routing_logits: Optional[torch.Tensor],
                               routing_bias: Optional[torch.Tensor],
                               hidden_states: torch.Tensor,
                               hidden_states_scale: torch.Tensor,
                               gemm1_weights: torch.Tensor,
                               gemm1_weights_scale: torch.Tensor,
                               gemm1_bias: torch.Tensor,
                               gemm1_alpha: torch.Tensor,
                               gemm1_beta: torch.Tensor,
                               gemm1_clamp_limit: torch.Tensor,
                               gemm2_weights: torch.Tensor,
                               gemm2_weights_scale: torch.Tensor,
                               gemm2_bias: torch.Tensor,
                               output1_scale_scalar: torch.Tensor,
                               output1_scale_gate_scalar: torch.Tensor,
                               output2_scale_scalar: torch.Tensor,
                               num_experts: int,
                               top_k: int,
                               n_group: Optional[int],
                               topk_group: Optional[int],
                               intermediate_size: int,
                               local_expert_offset: int,
                               local_num_experts: int,
                               routed_scaling_factor: Optional[float],
                               routing_method_type: int,
                               do_finalize: bool,
                               act_type: int = ActType_TrtllmGen.SwiGlu.value,
                               topk_weights: Optional[torch.Tensor] = None,
                               topk_ids: Optional[torch.Tensor] = None,
                               output: Optional[torch.Tensor] = None,
                               tune_max_num_tokens: int = 8192,
                               use_dp: bool = False,
                               prerouted_tables: Optional[torch.Tensor] = None,
                               prerouted_ids: Optional[torch.Tensor] = None,
                               prerouted_weights: Optional[torch.Tensor] = None,
                               prerouted_tactic: Optional[List[int]] = None,
                               decode_tuning: bool = False,
                               routing_tables: Optional[torch.Tensor] = None,
                               routing_tiles: Optional[List[int]] = None,
                               *,
                               routing_max_ctas: int = 0,
                               cute_fc2_rows: int = 0,
                               sm103_lowm_moe_rows: int = 0,
                               sm103_decode_pair: bool = False,
                               dynamic_experts: int = 0) -> List[torch.Tensor]:
    """The TRTLLM-Gen NVFP4 MoE runner (see ``_run_fp4_block_scale_moe``); functional: it writes no argument
    except ``output``, as on every model's path. The decode kernels that write state run in
    ``fp4_block_scale_moe_decode_runner``."""
    return _run_fp4_block_scale_moe(routing_logits,
                                    routing_bias,
                                    hidden_states,
                                    hidden_states_scale,
                                    gemm1_weights,
                                    gemm1_weights_scale,
                                    gemm1_bias,
                                    gemm1_alpha,
                                    gemm1_beta,
                                    gemm1_clamp_limit,
                                    gemm2_weights,
                                    gemm2_weights_scale,
                                    gemm2_bias,
                                    output1_scale_scalar,
                                    output1_scale_gate_scalar,
                                    output2_scale_scalar,
                                    num_experts,
                                    top_k,
                                    n_group,
                                    topk_group,
                                    intermediate_size,
                                    local_expert_offset,
                                    local_num_experts,
                                    routed_scaling_factor,
                                    routing_method_type,
                                    do_finalize,
                                    act_type=act_type,
                                    topk_weights=topk_weights,
                                    topk_ids=topk_ids,
                                    output=output,
                                    tune_max_num_tokens=tune_max_num_tokens,
                                    use_dp=use_dp,
                                    prerouted_tables=prerouted_tables,
                                    prerouted_ids=prerouted_ids,
                                    prerouted_weights=prerouted_weights,
                                    prerouted_tactic=prerouted_tactic,
                                    decode_tuning=decode_tuning,
                                    routing_tables=routing_tables,
                                    routing_tiles=routing_tiles,
                                    routing_max_ctas=routing_max_ctas,
                                    cute_fc2_rows=cute_fc2_rows,
                                    sm103_lowm_moe_rows=sm103_lowm_moe_rows,
                                    sm103_decode_pair=sm103_decode_pair,
                                    dynamic_experts=dynamic_experts)


@torch.library.custom_op("trtllm::fp4_block_scale_moe_decode_runner",
                         mutates_args=("decode_engine_state", "lamport_fc2_out",
                                       "prerouted_tables", "prerouted_ids",
                                       "prerouted_weights"))
def fp4_block_scale_moe_decode_runner(
        routing_logits: Optional[torch.Tensor],
        routing_bias: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm1_bias: torch.Tensor,
        gemm1_alpha: torch.Tensor,
        gemm1_beta: torch.Tensor,
        gemm1_clamp_limit: torch.Tensor,
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        gemm2_bias: torch.Tensor,
        output1_scale_scalar: torch.Tensor,
        output1_scale_gate_scalar: torch.Tensor,
        output2_scale_scalar: torch.Tensor,
        num_experts: int,
        top_k: int,
        n_group: Optional[int],
        topk_group: Optional[int],
        intermediate_size: int,
        local_expert_offset: int,
        local_num_experts: int,
        routed_scaling_factor: Optional[float],
        routing_method_type: int,
        do_finalize: bool,
        act_type: int = ActType_TrtllmGen.SwiGlu.value,
        topk_weights: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        output: Optional[torch.Tensor] = None,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False,
        prerouted_tables: Optional[torch.Tensor] = None,
        prerouted_ids: Optional[torch.Tensor] = None,
        prerouted_weights: Optional[torch.Tensor] = None,
        prerouted_tactic: Optional[List[int]] = None,
        prerouted_candidates: Optional[torch.Tensor] = None,
        decode_tuning: bool = False,
        decode_engine_state: Optional[torch.Tensor] = None,
        lamport_fc2_out: Optional[torch.Tensor] = None,
        decode_early_release_rows: int = 0,
        decode_spare_sms: int = 0,
        *,
        sm103_lowm_moe_rows: int = 0) -> List[torch.Tensor]:
    """``fp4_block_scale_moe_runner`` with the decode kernels a model declares (``decode_tuning``): the decode MoE
    engine writes its call state, the Lamport FC2 rows and, when it routes the call, the pre-routed tables, ids and
    weights. Under torch.compile it runs inside the opaque ``trtllm::moe_custom_op``."""
    return _run_fp4_block_scale_moe(
        routing_logits,
        routing_bias,
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm1_bias,
        gemm1_alpha,
        gemm1_beta,
        gemm1_clamp_limit,
        gemm2_weights,
        gemm2_weights_scale,
        gemm2_bias,
        output1_scale_scalar,
        output1_scale_gate_scalar,
        output2_scale_scalar,
        num_experts,
        top_k,
        n_group,
        topk_group,
        intermediate_size,
        local_expert_offset,
        local_num_experts,
        routed_scaling_factor,
        routing_method_type,
        do_finalize,
        act_type=act_type,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=output,
        tune_max_num_tokens=tune_max_num_tokens,
        use_dp=use_dp,
        prerouted_tables=prerouted_tables,
        prerouted_ids=prerouted_ids,
        prerouted_weights=prerouted_weights,
        prerouted_tactic=prerouted_tactic,
        prerouted_candidates=prerouted_candidates,
        decode_tuning=decode_tuning,
        decode_engine_state=decode_engine_state,
        lamport_fc2_out=lamport_fc2_out,
        decode_early_release_rows=decode_early_release_rows,
        decode_spare_sms=decode_spare_sms,
        sm103_lowm_moe_rows=sm103_lowm_moe_rows)


def fp4_block_scale_fake_output_without_finalize(
    hidden_states: Union[torch.Tensor, Fp4QuantizedTensor],
    num_experts: int,
    top_k: int,
    routing_bias: Optional[torch.Tensor],
):
    if isinstance(hidden_states,
                  Fp4QuantizedTensor) or hidden_states.dtype == torch.uint8:
        # The runtime tactic and routing path determine the FC2 rows and return layout.
        raise NotImplementedError("Unfinalized packed NVFP4 MoE is eager-only")
    num_tokens = hidden_states.shape[0]
    hidden_size = hidden_states.shape[1]

    # Use the max possible tile tokens dimension
    tile_tokens_dim = 128

    expanded_row_count = num_tokens * top_k
    max_padding_required = (tile_tokens_dim - 1) * num_experts
    max_num_padded_tokens = fp4_utils.pad_up(
        expanded_row_count + max_padding_required, tile_tokens_dim)
    wt_dtype = routing_bias.dtype if routing_bias is not None else torch.bfloat16
    return [
        hidden_states.new_empty((max_num_padded_tokens, hidden_size),
                                dtype=torch.bfloat16),
        hidden_states.new_empty((num_tokens, top_k), dtype=wt_dtype),
        hidden_states.new_empty((num_tokens, top_k), dtype=torch.int32)
    ]


def _fp4_block_scale_moe_fake(
        routing_logits,
        routing_bias,
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm1_bias,
        gemm1_alpha,
        gemm1_beta,
        gemm1_clamp_limit,
        gemm2_weights,
        gemm2_weights_scale,
        gemm2_bias,
        output1_scale_scalar,
        output1_scale_gate_scalar,
        output2_scale_scalar,
        num_experts,
        top_k,
        n_group,
        topk_group,
        intermediate_size,
        local_expert_offset,
        local_num_experts,
        routed_scaling_factor,
        routing_method_type,
        do_finalize,
        act_type: int = ActType_TrtllmGen.SwiGlu.value,
        topk_weights: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        output: Optional[torch.Tensor] = None,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False,
        prerouted_tables: Optional[torch.Tensor] = None,
        prerouted_ids: Optional[torch.Tensor] = None,
        prerouted_weights: Optional[torch.Tensor] = None,
        prerouted_tactic: Optional[List[int]] = None,
        prerouted_candidates: Optional[torch.Tensor] = None,
        decode_tuning: bool = False,
        decode_engine_state: Optional[torch.Tensor] = None,
        lamport_fc2_out: Optional[torch.Tensor] = None,
        decode_early_release_rows: int = 0,
        decode_spare_sms: int = 0,
        routing_tables: Optional[torch.Tensor] = None,
        routing_tiles: Optional[List[int]] = None,
        *,
        routing_max_ctas: int = 0,
        cute_fc2_rows: int = 0,
        sm103_lowm_moe_rows: int = 0,
        sm103_decode_pair: bool = False,
        dynamic_experts: int = 0) -> List[torch.Tensor]:
    """The fake of both ops, registered for each with the decode op's parameters (their defaults are the plain op's);
    the decode op's state arguments do not shape the outputs."""
    if lamport_fc2_out is not None:
        # Whether the rows come back in the buffer depends on the kernel the
        # host picks per call; the model hands the buffer in eager calls only.
        raise NotImplementedError("the Lamport FC2 output is eager-only")
    if output is not None and do_finalize:
        return [hidden_states.new_empty(0, dtype=output.dtype)]
    if do_finalize:
        num_tokens = hidden_states.shape[0]
        hidden_size = hidden_states.shape[1] * 2
        return [
            hidden_states.new_empty((num_tokens, hidden_size),
                                    dtype=torch.bfloat16)
        ]

    outputs = fp4_block_scale_fake_output_without_finalize(
        hidden_states,
        num_experts,
        top_k,
        routing_bias,
    )
    if prerouted_tables is not None:
        return outputs[:1]
    if routing_tables is not None and routing_tiles:
        # The tactic picked at run time decides: [num_tokens, top_k], or an
        # empty [0, tile] when its tile ran on a routing table.
        ctx = torch.library.get_ctx()
        outputs[2] = outputs[2].new_empty(
            (ctx.new_dynamic_size(), ctx.new_dynamic_size()))
    return outputs


fp4_block_scale_moe_runner.register_fake(_fp4_block_scale_moe_fake)
fp4_block_scale_moe_decode_runner.register_fake(_fp4_block_scale_moe_fake)


@dataclass(frozen=True)
class FP8BlockScaleMoEInputs:

    routing_logits: Optional[torch.Tensor]
    routing_bias: torch.Tensor
    hidden_states: torch.Tensor
    hidden_states_scale: torch.Tensor
    gemm1_weights: torch.Tensor
    gemm1_weights_scale: torch.Tensor
    gemm2_weights: torch.Tensor
    gemm2_weights_scale: torch.Tensor
    topk_weights: Optional[torch.Tensor] = None
    topk_ids: Optional[torch.Tensor] = None


class FP8BlockScaleMoERunner(_TrtllmGenMoERunner):

    runner_dict = dict()
    fallback_tactic_dict = dict()
    tuning_config = None

    def __init__(
        self,
        num_experts: int,
        top_k: int,
        num_fused_shared_experts: Optional[int],
        n_group: Optional[int],
        topk_group: Optional[int],
        intermediate_size: int,
        local_expert_offset: int,
        local_num_experts: int,
        routed_scaling_factor: Optional[float],
        routing_method_type: int,
        act_type: int,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False,
        gemm1_clamp_limit_value: Optional[float] = None,
    ):

        self.num_experts = num_experts
        self.top_k = top_k
        self.num_fused_shared_experts = num_fused_shared_experts
        self.n_group = n_group
        self.topk_group = topk_group
        self.intermediate_size = intermediate_size
        self.local_expert_offset = local_expert_offset
        self.local_num_experts = local_num_experts
        self.routed_scaling_factor = routed_scaling_factor
        self.routing_method_type = routing_method_type
        self.act_type = 0
        # Uniform-across-experts swiglu_limit. Passed by value to the C++
        # binding (not part of the autotuner's tensor input list, since it
        # doesn't influence tactic validity).
        self.gemm1_clamp_limit_value = gemm1_clamp_limit_value
        self.tuning_config = FP8BlockScaleMoERunner.get_tuning_config(
            self.num_experts // self.local_num_experts,
            tune_max_num_tokens=tune_max_num_tokens,
            use_dp=use_dp)
        self.routing_key = _routing_key(num_experts, use_dp,
                                        routing_method_type, n_group,
                                        topk_group)

    def _kernel_key(self) -> Tuple:
        return (self.top_k, self.num_fused_shared_experts,
                self.intermediate_size, self.local_num_experts, self.act_type)

    def get_runner(self):
        instance_key = ()
        if instance_key not in FP8BlockScaleMoERunner.runner_dict:
            FP8BlockScaleMoERunner.runner_dict[
                instance_key] = torch.classes.trtllm.FP8BlockScaleMoERunner()
        return FP8BlockScaleMoERunner.runner_dict[instance_key]

    def get_fallback_tactic(self, hidden_size: int,
                            num_tokens: int) -> List[int]:
        """Deterministic tactic for the AutoTuner cache-miss path.

        Enumerating the valid tactics walks every (tileN, config) pair through
        ``isValidConfig``, and this runs on *every* forward call that misses
        the profiling cache. The result depends only on the key below, so
        memoize it the same way ``runner_dict`` memoizes the runner.
        """
        key = (self.top_k, self.num_fused_shared_experts, hidden_size,
               self.intermediate_size, self.local_num_experts, num_tokens)
        tactic = FP8BlockScaleMoERunner.fallback_tactic_dict.get(key)
        if tactic is None:
            tactic = tuple(
                _select_explicit_fallback_tactic(
                    self.get_runner().get_valid_configs(*key)))
            FP8BlockScaleMoERunner.fallback_tactic_dict[key] = tactic
        return list(tactic)

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: List[int] = [-1, -1],
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        args = FP8BlockScaleMoEInputs(*inputs)

        kernel_runner = self.get_runner()

        return kernel_runner.run_moe(
            args.routing_logits, args.routing_bias, args.hidden_states,
            args.hidden_states_scale, args.gemm1_weights,
            args.gemm1_weights_scale, args.gemm2_weights,
            args.gemm2_weights_scale, self.num_experts, self.top_k,
            self.num_fused_shared_experts, self.n_group, self.topk_group,
            self.intermediate_size, self.local_expert_offset,
            self.local_num_experts, self.routed_scaling_factor,
            self.routing_method_type, tactic, args.topk_weights, args.topk_ids,
            self.gemm1_clamp_limit_value, output)

    def get_valid_tactics(self, inputs: List[torch.Tensor],
                          profile: OptimizationProfile,
                          **kwargs) -> List[List[int]]:

        args = FP8BlockScaleMoEInputs(*inputs)

        num_tokens = args.hidden_states.shape[0]
        hidden_size = args.hidden_states.shape[1]

        kernel_runner = self.get_runner()

        tactics = kernel_runner.get_valid_configs(
            self.top_k,
            self.num_fused_shared_experts,
            hidden_size,
            self.intermediate_size,
            self.local_num_experts,
            num_tokens,
        )

        return tactics

    @classmethod
    def get_dynamic_tensor_specs(
            cls,
            ep_size: int,
            tune_max_num_tokens: int = 8192,
            use_dp: bool = False) -> Tuple[DynamicTensorSpec, ...]:
        HIDDEN_STATES_IDX = 2
        TUNED_DIM = 0
        MAX_PROFILE_BUCKET = 8192

        m_values = _get_moe_num_tokens_buckets(MAX_PROFILE_BUCKET)
        if tune_max_num_tokens > MAX_PROFILE_BUCKET:
            m_values = tuple(m_values) + (tune_max_num_tokens, )

        def round_rule(x: int) -> int:
            return _map_moe_num_tokens_to_bucket(
                x,
                ep_size=ep_size,
                use_dp=use_dp,
                tune_max_num_tokens=tune_max_num_tokens,
                max_profile_bucket=MAX_PROFILE_BUCKET,
            )

        specs = (DynamicTensorSpec(HIDDEN_STATES_IDX,
                                   TUNED_DIM,
                                   m_values,
                                   map_to_tuning_buckets=round_rule), )

        return specs

    @classmethod
    def get_constraint_specs(cls) -> Tuple[ConstraintSpec, ...]:

        def _constrain_to_num_tokens(shapes: Tuple[torch.Size]) -> int:
            num_tokens = shapes[2][0]

            return num_tokens

        HS_SCALE_IDX = 3
        CONSTRAINED_HS_SCALE_DIM = 1

        constraint_hidden_states_scale = ConstraintSpec(
            HS_SCALE_IDX, CONSTRAINED_HS_SCALE_DIM, _constrain_to_num_tokens)

        ROUTER_LOGITS_IDX = 0
        CONSTRAINED_RL_DIM = 0
        TOPK_WEIGHTS_IDX = 8
        TOPK_IDS_IDX = 9

        constraint_routing_logits = ConstraintSpec(ROUTER_LOGITS_IDX,
                                                   CONSTRAINED_RL_DIM,
                                                   _constrain_to_num_tokens)
        constraint_topk_weights = ConstraintSpec(TOPK_WEIGHTS_IDX,
                                                 CONSTRAINED_RL_DIM,
                                                 _constrain_to_num_tokens)
        constraint_topk_ids = ConstraintSpec(TOPK_IDS_IDX, CONSTRAINED_RL_DIM,
                                             _constrain_to_num_tokens)

        constraint_specs_tuple = (
            constraint_hidden_states_scale,
            constraint_routing_logits,
            constraint_topk_weights,
            constraint_topk_ids,
        )

        return constraint_specs_tuple

    @classmethod
    @lru_cache(maxsize=None)
    def get_tuning_config(cls,
                          ep_size: int,
                          tune_max_num_tokens: int = 8192,
                          use_dp: bool = False) -> TuningConfig:

        dynamic_tensor_specs = cls.get_dynamic_tensor_specs(
            ep_size, tune_max_num_tokens, use_dp)
        constraint_specs = cls.get_constraint_specs()

        tuning_config = TuningConfig(dynamic_tensor_specs=dynamic_tensor_specs,
                                     constraint_specs=constraint_specs,
                                     tune_max_num_tokens=max(
                                         8192, tune_max_num_tokens))

        return tuning_config


@fast_custom_op("trtllm::fp8_block_scale_moe_runner",
                mutates_args=("output", ),
                device_types=None)
def fp8_block_scale_moe_runner(routing_logits: Optional[torch.Tensor],
                               routing_bias: torch.Tensor,
                               hidden_states: torch.Tensor,
                               hidden_states_scale: torch.Tensor,
                               gemm1_weights: torch.Tensor,
                               gemm1_weights_scale: torch.Tensor,
                               gemm2_weights: torch.Tensor,
                               gemm2_weights_scale: torch.Tensor,
                               num_experts: int,
                               top_k: int,
                               num_fused_shared_experts: Optional[int],
                               n_group: Optional[int],
                               topk_group: Optional[int],
                               intermediate_size: int,
                               local_expert_offset: int,
                               local_num_experts: int,
                               routed_scaling_factor: Optional[float],
                               routing_method_type: int,
                               topk_weights: Optional[torch.Tensor] = None,
                               topk_ids: Optional[torch.Tensor] = None,
                               act_type: int = 0,
                               gemm1_clamp_limit: Optional[float] = None,
                               output: Optional[torch.Tensor] = None,
                               tune_max_num_tokens: int = 8192,
                               use_dp: bool = False) -> torch.Tensor:

    tuner = AutoTuner.get()
    kernel_runner = FP8BlockScaleMoERunner(
        num_experts,
        top_k,
        num_fused_shared_experts,
        n_group,
        topk_group,
        intermediate_size,
        local_expert_offset,
        local_num_experts,
        routed_scaling_factor,
        routing_method_type,
        act_type,
        tune_max_num_tokens=tune_max_num_tokens,
        use_dp=use_dp,
        gemm1_clamp_limit_value=gemm1_clamp_limit,
    )

    # Prepare dummy topk tensors and hook for AutoTuner profiling
    routing_logits_for_tuner, topk_weights_for_tuner, topk_ids_for_tuner, tuning_config_with_hook = \
        prepare_dummy_topk_and_hook(
            routing_method_type=routing_method_type,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            hidden_states=hidden_states,
            routing_logits=routing_logits,
            base_tuning_config=kernel_runner.tuning_config,
            top_k=top_k,
            num_experts=num_experts,
            local_num_experts=local_num_experts,
            n_group=n_group,
            topk_group=topk_group,
            routed_scaling_factor=routed_scaling_factor,
            hidden_states_index=2,
            local_expert_offset=local_expert_offset,
            use_dp=use_dp,
        )

    input_tensors_for_tuner = [
        routing_logits_for_tuner,
        routing_bias,
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        topk_weights_for_tuner,
        topk_ids_for_tuner,
    ]

    kernel_runner, best_tactic = tuner.choose_one(
        "trtllm::fp8_block_scale_moe_runner",
        [kernel_runner],
        tuning_config_with_hook,
        input_tensors_for_tuner,
    )

    if best_tactic == -1:
        best_tactic = kernel_runner.get_fallback_tactic(hidden_states.shape[1],
                                                        hidden_states.shape[0])

    input_tensors = input_tensors_for_tuner
    input_tensors[
        0] = routing_logits  # replace dummy routing logits with actual routing logits
    input_tensors[-2] = topk_weights  # replace dummy topk_weights with actual
    input_tensors[-1] = topk_ids  # replace dummy topk_ids with actual
    result = kernel_runner(input_tensors, tactic=best_tactic, output=output)
    # When output is provided, the result is written in-place to output.
    # The schema declares no output that aliases an input, so return an empty
    # placeholder rather than output itself.
    # Callers should use output directly when they provide it.
    if output is not None:
        return torch.empty(0, device=result.device, dtype=result.dtype)
    return result


@fp8_block_scale_moe_runner.register_fake
def _(routing_logits: torch.Tensor,
      routing_bias: torch.Tensor,
      hidden_states: torch.Tensor,
      hidden_states_scale: torch.Tensor,
      gemm1_weights: torch.Tensor,
      gemm1_weights_scale: torch.Tensor,
      gemm2_weights: torch.Tensor,
      gemm2_weights_scale: torch.Tensor,
      num_experts: int,
      top_k: int,
      num_fused_shared_experts: Optional[int],
      n_group: Optional[int],
      topk_group: Optional[int],
      intermediate_size: int,
      local_expert_offset: int,
      local_num_experts: int,
      routed_scaling_factor: Optional[float],
      routing_method_type: int,
      topk_weights: Optional[torch.Tensor] = None,
      topk_ids: Optional[torch.Tensor] = None,
      act_type: int = 0,
      gemm1_clamp_limit: Optional[float] = None,
      output: Optional[torch.Tensor] = None,
      tune_max_num_tokens: int = 8192,
      use_dp: bool = False) -> torch.Tensor:
    if output is not None:
        return hidden_states.new_empty(0, dtype=output.dtype)
    # FP8 hidden states are not packed, so the row width is the hidden size.
    num_tokens, hidden_size = hidden_states.shape
    return hidden_states.new_empty((num_tokens, hidden_size),
                                   dtype=torch.bfloat16)


@dataclass(frozen=True)
class MxE4m3MxE2m1BlockScaleMoEInputs:
    routing_logits: Optional[torch.Tensor]
    routing_bias: Optional[torch.Tensor]
    hidden_states: torch.Tensor
    hidden_states_scale: torch.Tensor
    gemm1_weights: torch.Tensor
    gemm1_weights_scale: torch.Tensor
    gemm1_bias: Optional[torch.Tensor]
    gemm1_alpha: Optional[torch.Tensor]
    gemm1_beta: Optional[torch.Tensor]
    gemm1_clamp_limit: Optional[torch.Tensor]
    gemm2_weights: torch.Tensor
    gemm2_weights_scale: torch.Tensor
    gemm2_bias: Optional[torch.Tensor]
    topk_weights: Optional[torch.Tensor] = None
    topk_ids: Optional[torch.Tensor] = None


class MxE4m3MxE2m1BlockScaleMoERunner(_TrtllmGenMoERunner):

    # TRTLLM-Gen config IDs are nonnegative. Keep the tile in the usual
    # position so the selected tactic also identifies the reusable table.
    DRAFT_TACTIC = [8, -2]
    # Include the full DSpark k=5 graph buckets alongside power-of-two rows.
    DRAFT_ROWS = (8, 10, 16, 20, 32, 40)

    runner_dict = dict()
    tuning_config = None

    def __init__(self,
                 num_experts: int,
                 top_k: int,
                 n_group: Optional[int],
                 topk_group: Optional[int],
                 intermediate_size: int,
                 valid_hidden_size: int,
                 valid_intermediate_size: int,
                 local_expert_offset: int,
                 local_num_experts: int,
                 routed_scaling_factor: Optional[float],
                 routing_method_type: int,
                 act_type: int,
                 tune_max_num_tokens: int = 8192,
                 use_dp: bool = False,
                 do_finalize: bool = True,
                 cute_fc2_rows: int = 0,
                 sm103_draft_moe: bool = False):

        self.num_experts = num_experts
        self.top_k = top_k
        self.n_group = n_group
        self.topk_group = topk_group
        self.intermediate_size = intermediate_size
        self.valid_hidden_size = valid_hidden_size
        self.valid_intermediate_size = valid_intermediate_size
        self.local_expert_offset = local_expert_offset
        self.local_num_experts = local_num_experts
        self.routed_scaling_factor = routed_scaling_factor
        self.routing_method_type = routing_method_type
        self.act_type = act_type
        self.do_finalize = do_finalize
        self.use_dp = use_dp
        # MoEDecodeOptions.cute_fc2_rows of the calling model (decode_moe.cute_fc2_opt_in).
        self.cute_fc2_rows = cute_fc2_rows
        self.sm103_draft_moe = sm103_draft_moe

        self.tuning_config = MxE4m3MxE2m1BlockScaleMoERunner.get_tuning_config(
            self.num_experts // self.local_num_experts,
            tune_max_num_tokens=tune_max_num_tokens,
            use_dp=use_dp)
        self.routing_key = _routing_key(num_experts, use_dp,
                                        routing_method_type, n_group,
                                        topk_group)

    def _kernel_key(self) -> Tuple:
        return (
            self.top_k,
            self.intermediate_size,
            self.valid_hidden_size,
            self.valid_intermediate_size,
            self.local_num_experts,
            self.act_type,
        )

    def _draft_geometry(self) -> bool:
        return (self.sm103_draft_moe and not self.use_dp
                and self.num_experts == self.local_num_experts == 128
                and self.local_expert_offset == 0 and self.top_k == 3
                and self.intermediate_size == 640
                and self.valid_intermediate_size == 576
                and self.valid_hidden_size in (None, 5120)
                and self.act_type == ActType_TrtllmGen.SwiGlu)

    def tactic_space_key(self) -> Optional[Tuple]:
        if not self.do_finalize and self._draft_geometry():
            return ("sm103_draft_moe", self.cute_fc2_rows)
        return None

    @classmethod
    def _draft_bucket(cls, rows: int) -> int:
        return max((m for m in cls.DRAFT_ROWS if m <= rows),
                   default=cls.DRAFT_ROWS[0])

    @classmethod
    def _draft_layout(cls, rows: int, tables: Optional[torch.Tensor],
                      tiles: Tuple[int, ...]) -> bool:
        if tables is not None:
            return rows == 8 and 8 in tiles
        return cls.DRAFT_ROWS[0] <= rows <= cls.DRAFT_ROWS[-1]

    def _supports_draft(self, args: MxE4m3MxE2m1BlockScaleMoEInputs) -> bool:
        x = args.hidden_states
        return (self._draft_geometry() and x.is_cuda and x.ndim == 2
                and x.shape[1] == 5120 and x.dtype == torch.float8_e4m3fn
                and args.gemm1_bias is None and args.gemm2_bias is None
                and args.gemm1_alpha is None and args.gemm1_beta is None
                and args.topk_ids is not None and args.topk_weights is not None
                and args.topk_ids.dtype == torch.int32
                and args.topk_weights.dtype == torch.bfloat16
                and torch.cuda.get_device_capability(x.device) == (10, 3)
                and getattr(torch.ops.trtllm, "dsv4_draft_moe_sm103",
                            None) is not None)

    def get_runner(self):
        instance_key = (self.act_type, True)
        if instance_key not in MxE4m3MxE2m1BlockScaleMoERunner.runner_dict:
            MxE4m3MxE2m1BlockScaleMoERunner.runner_dict[
                instance_key] = torch.classes.trtllm.MxE4m3MxE2m1BlockScaleMoERunner(
                    self.act_type, True)
        return MxE4m3MxE2m1BlockScaleMoERunner.runner_dict[instance_key]

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: List[int] = [-1, -1],
        output: Optional[torch.Tensor] = None,
        routing_tables: Optional[torch.Tensor] = None,
        routing_tiles: Tuple[int, ...] = (),
        is_profiling: bool = False,
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        """``run_moe``'s output, or ``run_moe_ext``'s list when un-finalized or
        given ``routing_tables`` ([tiles, 5, width] int32 of local experts)."""
        assert isinstance(tactic, list)
        # The table layout presents the local experts as the entire problem.
        # The native runner requires num_experts > top_k.
        if self.local_num_experts <= self.top_k:
            routing_tables = None

        args = MxE4m3MxE2m1BlockScaleMoEInputs(*inputs)

        selected = tactic == self.DRAFT_TACTIC
        if ((selected or tactic == [-1, -1]) and not self.do_finalize
                and output is None and self._supports_draft(args)
                and self._draft_layout(args.hidden_states.shape[0],
                                       routing_tables, routing_tiles)):
            table = (None if routing_tables is None else
                     routing_tables[routing_tiles.index(8)])
            try:
                return list(
                    torch.ops.trtllm.dsv4_draft_moe_sm103(
                        args.hidden_states, args.hidden_states_scale,
                        args.gemm1_weights, args.gemm1_weights_scale,
                        args.gemm2_weights, args.gemm2_weights_scale,
                        args.gemm1_clamp_limit, args.topk_ids,
                        args.topk_weights, self.local_expert_offset,
                        self.local_num_experts, table))
            except NotImplementedError:
                # A regular forward can reuse a cached tactic inside autotune().
                # Only candidate profiling must reject the fallback timing.
                if selected and is_profiling:
                    raise
        if selected:
            # Never pass the private config ID to the TRTLLM-Gen runner.
            tactic = [-1, -1]
        if self._draft_geometry():
            # A cached TRTLLM-Gen tactic also requires TMA-aligned weights.
            # contiguous() preserves the offset of an already contiguous view.
            if args.gemm1_weights.data_ptr() % 32:
                args = replace(args, gemm1_weights=args.gemm1_weights.clone())
            if args.gemm2_weights.data_ptr() % 32:
                args = replace(args, gemm2_weights=args.gemm2_weights.clone())
        kernel_runner = self.get_runner()

        def layout(num_experts, local_expert_offset, routing=True):
            # Without routing (tables given) the logits and bias feed nothing.
            return (args.routing_logits if routing else None,
                    args.routing_bias if routing else None, args.hidden_states,
                    args.hidden_states_scale, args.gemm1_weights,
                    args.gemm1_weights_scale, args.gemm1_bias, args.gemm1_alpha,
                    args.gemm1_beta, args.gemm1_clamp_limit, args.gemm2_weights,
                    args.gemm2_weights_scale, args.gemm2_bias, None, None, None,
                    num_experts, self.top_k, self.n_group, self.topk_group,
                    self.intermediate_size, self.valid_hidden_size,
                    self.valid_intermediate_size, local_expert_offset,
                    self.local_num_experts, self.routed_scaling_factor,
                    self.routing_method_type, tactic, args.topk_weights,
                    args.topk_ids, output)

        if self.do_finalize and routing_tables is None:
            return kernel_runner.run_moe(
                *layout(self.num_experts, self.local_expert_offset))
        from ..moe.fused_moe.trtllm_gen import decode_moe
        valid_intermediate_size = self.valid_intermediate_size or self.intermediate_size
        tile_k = decode_moe.cute_fc2_opt_in(
            kernel_runner,
            self.act_type,
            tactic,
            args,
            top_k=self.top_k,
            intermediate_size=self.intermediate_size,
            rows=self.cute_fc2_rows,
            use_dp=self.use_dp,
            do_finalize=self.do_finalize,
            output=output,
            mx=True,
            valid_hidden_size=self.valid_hidden_size,
            valid_intermediate_size=valid_intermediate_size)

        def run_ext(*call_args):
            if tile_k is None:
                return kernel_runner.run_moe_ext(*call_args, False)
            return decode_moe.run_cute_fc2(
                kernel_runner.run_moe_ext(*call_args, True),
                args,
                None,
                cubin_tile_k=tile_k,
                mx=True,
                valid_intermediate_size=valid_intermediate_size,
                record=True)

        tile = tactic[0]
        if routing_tables is not None and tile in routing_tiles:
            table = routing_tables[routing_tiles.index(tile)]
            views = (table[0], table[1], table[2], table[3],
                     table[4].narrow(0, 0, 1), table[4].narrow(0, 1, 1))
            # Tables number this rank's experts from 0: an all-local problem.
            result = run_ext(*layout(self.local_num_experts, 0, routing=False),
                             self.do_finalize, *views, tile)
            if self.do_finalize:
                return result
            # The permutation is row 0 of the caller's table; an empty [0, tile]
            # placeholder names the tile.
            return [result[0], result[1], result[2].new_empty((0, tile))]
        result = run_ext(*layout(self.num_experts,
                                 self.local_expert_offset), self.do_finalize,
                         None, None, None, None, None, None, 0)
        if self.do_finalize:
            return result
        return [result[0], result[1], result[2].view(-1, self.top_k)]

    def get_valid_tactics(self, inputs: List[torch.Tensor],
                          profile: OptimizationProfile,
                          **kwargs) -> List[List[int]]:

        args = MxE4m3MxE2m1BlockScaleMoEInputs(*inputs)

        num_tokens = args.hidden_states.shape[0]
        hidden_size = args.hidden_states.shape[1]

        kernel_runner = self.get_runner()

        tactics = kernel_runner.get_valid_configs(
            self.top_k,
            hidden_size,
            self.intermediate_size,
            self.local_num_experts,
            num_tokens,
            self.valid_hidden_size or hidden_size,
            self.valid_intermediate_size or self.intermediate_size,
        )

        if (not self.do_finalize and self._supports_draft(args)
                and self._draft_layout(num_tokens, None, ())
                and args.gemm1_weights.data_ptr() % 32 == 0
                and args.gemm2_weights.data_ptr() % 32 == 0):
            tactics.append(self.DRAFT_TACTIC)
        return tactics

    @classmethod
    def get_dynamic_tensor_specs(
            cls,
            ep_size: int,
            tune_max_num_tokens: int = 8192,
            use_dp: bool = False) -> Tuple[DynamicTensorSpec, ...]:
        HIDDEN_STATES_IDX = 2
        TUNED_DIM = 0
        MAX_PROFILE_BUCKET = 8192

        m_values = _get_moe_num_tokens_buckets(MAX_PROFILE_BUCKET)
        if tune_max_num_tokens > MAX_PROFILE_BUCKET:
            m_values = tuple(m_values) + (tune_max_num_tokens, )

        def round_rule(x: int) -> int:
            return _map_moe_num_tokens_to_bucket(
                x,
                ep_size=ep_size,
                use_dp=use_dp,
                tune_max_num_tokens=tune_max_num_tokens,
                max_profile_bucket=MAX_PROFILE_BUCKET,
            )

        specs = (DynamicTensorSpec(HIDDEN_STATES_IDX,
                                   TUNED_DIM,
                                   m_values,
                                   map_to_tuning_buckets=round_rule), )

        return specs

    @classmethod
    def get_constraint_specs(cls) -> Tuple[ConstraintSpec, ...]:

        def _constrain_hidden_states_scale(shapes: Tuple[torch.Size]) -> int:
            # hidden_states dim 0 and dim 1
            num_tokens = shapes[2][0]
            hidden_size = shapes[2][1]

            SF_BLOCK_SIZE = 32

            # Linear fp4 sf layout is just rows * columns
            size = num_tokens * (hidden_size // SF_BLOCK_SIZE)

            return size

        def _constrain_routing_logits(shapes: Tuple[torch.Size]) -> int:
            # hidden_states dim 0 and dim 1
            num_tokens = shapes[2][0]

            return num_tokens

        HIDDEN_STATE_SCALE_IDX = 3
        CONSTRAINED_HS_DIM = 0

        constraint_hidden_states_scale = ConstraintSpec(
            HIDDEN_STATE_SCALE_IDX, CONSTRAINED_HS_DIM,
            _constrain_hidden_states_scale)

        ROUTER_LOGITS_IDX = 0
        CONSTRAINED_RL_DIM = 0
        TOPK_WEIGHTS_IDX = 13
        TOPK_IDS_IDX = 14

        constraint_routing_logits = ConstraintSpec(ROUTER_LOGITS_IDX,
                                                   CONSTRAINED_RL_DIM,
                                                   _constrain_routing_logits)
        constraint_topk_weights = ConstraintSpec(TOPK_WEIGHTS_IDX,
                                                 CONSTRAINED_RL_DIM,
                                                 _constrain_routing_logits)
        constraint_topk_ids = ConstraintSpec(TOPK_IDS_IDX, CONSTRAINED_RL_DIM,
                                             _constrain_routing_logits)

        constraint_specs_tuple = (constraint_hidden_states_scale,
                                  constraint_routing_logits,
                                  constraint_topk_weights, constraint_topk_ids)

        return constraint_specs_tuple

    @classmethod
    @lru_cache(maxsize=None)
    def get_tuning_config(cls,
                          ep_size: int,
                          tune_max_num_tokens: int = 8192,
                          use_dp: bool = False) -> TuningConfig:

        dynamic_tensor_specs = cls.get_dynamic_tensor_specs(
            ep_size, tune_max_num_tokens, use_dp)
        constraint_specs = cls.get_constraint_specs()

        tuning_config = TuningConfig(dynamic_tensor_specs=dynamic_tensor_specs,
                                     constraint_specs=constraint_specs,
                                     tune_max_num_tokens=max(
                                         8192, tune_max_num_tokens))

        return tuning_config


@fast_custom_op("trtllm::mxe4m3_mxe2m1_block_scale_moe_runner",
                mutates_args=("output", ),
                device_types=None)
def mxe4m3_mxe2m1_block_scale_moe_runner(
        routing_logits: Optional[torch.Tensor],
        routing_bias: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm1_bias: Optional[torch.Tensor],
        gemm1_alpha: Optional[torch.Tensor],
        gemm1_beta: Optional[torch.Tensor],
        gemm1_clamp_limit: Optional[torch.Tensor],
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        gemm2_bias: Optional[torch.Tensor],
        num_experts: int,
        top_k: int,
        n_group: Optional[int],
        topk_group: Optional[int],
        intermediate_size: int,
        valid_hidden_size: Optional[int],
        valid_intermediate_size: Optional[int],
        local_expert_offset: int,
        local_num_experts: int,
        routed_scaling_factor: Optional[float],
        routing_method_type: int,
        act_type: int,
        topk_weights: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        output: Optional[torch.Tensor] = None,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False) -> torch.Tensor:

    tuner = AutoTuner.get()
    kernel_runner = MxE4m3MxE2m1BlockScaleMoERunner(
        num_experts,
        top_k,
        n_group,
        topk_group,
        intermediate_size,
        valid_hidden_size,
        valid_intermediate_size,
        local_expert_offset,
        local_num_experts,
        routed_scaling_factor,
        routing_method_type,
        act_type,
        tune_max_num_tokens=tune_max_num_tokens,
        use_dp=use_dp,
    )

    # Prepare dummy topk tensors and hook for AutoTuner profiling
    routing_logits_for_tuner, topk_weights_for_tuner, topk_ids_for_tuner, tuning_config_with_hook = \
        prepare_dummy_topk_and_hook(
            routing_method_type=routing_method_type,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            hidden_states=hidden_states,
            routing_logits=routing_logits,
            base_tuning_config=kernel_runner.tuning_config,
            top_k=top_k,
            num_experts=num_experts,
            local_num_experts=local_num_experts,
            n_group=n_group,
            topk_group=topk_group,
            routed_scaling_factor=routed_scaling_factor,
            hidden_states_index=2,
            local_expert_offset=local_expert_offset,
            use_dp=use_dp,
        )

    input_tensors_for_tuner = [
        routing_logits_for_tuner,
        routing_bias,
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm1_bias,
        gemm1_alpha,
        gemm1_beta,
        gemm1_clamp_limit,
        gemm2_weights,
        gemm2_weights_scale,
        gemm2_bias,
        topk_weights_for_tuner,
        topk_ids_for_tuner,
    ]

    kernel_runner, best_tactic = tuner.choose_one(
        "trtllm::mxe4m3_mxe2m1_block_scale_moe_runner",
        [kernel_runner],
        tuning_config_with_hook,
        input_tensors_for_tuner,
    )

    input_tensors = input_tensors_for_tuner
    input_tensors[
        0] = routing_logits  # replace dummy routing logits with actual routing logits
    input_tensors[-2] = topk_weights  # replace dummy topk_weights with actual
    input_tensors[-1] = topk_ids  # replace dummy topk_ids with actual
    result = kernel_runner(
        input_tensors,
        tactic=[-1, -1] if best_tactic == -1 else best_tactic,
        output=output)
    # When output is provided, the result is written in-place to output.
    # The schema declares no output that aliases an input, so return an empty
    # placeholder rather than output itself.
    # Callers should use output directly when they provide it.
    if output is not None:
        return torch.empty(0, device=result.device, dtype=result.dtype)
    return result


@torch.library.custom_op("trtllm::mxe4m3_mxe2m1_block_scale_moe_runner_ext",
                         mutates_args=("output", "topk_weights"))
def mxe4m3_mxe2m1_block_scale_moe_runner_ext(
        routing_logits: Optional[torch.Tensor],
        routing_bias: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm1_bias: Optional[torch.Tensor],
        gemm1_alpha: Optional[torch.Tensor],
        gemm1_beta: Optional[torch.Tensor],
        gemm1_clamp_limit: Optional[torch.Tensor],
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        gemm2_bias: Optional[torch.Tensor],
        num_experts: int,
        top_k: int,
        n_group: Optional[int],
        topk_group: Optional[int],
        intermediate_size: int,
        valid_hidden_size: Optional[int],
        valid_intermediate_size: Optional[int],
        local_expert_offset: int,
        local_num_experts: int,
        routed_scaling_factor: Optional[float],
        routing_method_type: int,
        act_type: int,
        do_finalize: bool,
        topk_weights: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        output: Optional[torch.Tensor] = None,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False,
        routing_tables: Optional[torch.Tensor] = None,
        routing_tiles: Optional[List[int]] = None,
        cute_fc2_rows: int = 0,
        sm103_draft_moe: bool = False) -> List[torch.Tensor]:
    """The finalizing op with ``do_finalize``, ``routing_tables`` and ``cute_fc2_rows``
    (``MoEDecodeOptions.cute_fc2_rows``), [output], or
    un-finalized [gemm2 output, weights, permutation]. When ``topk_weights``
    supplies the weights buffer, its result slot is an empty [0, top_k] tensor.
    """
    tuner = AutoTuner.get()
    kernel_runner = MxE4m3MxE2m1BlockScaleMoERunner(
        num_experts,
        top_k,
        n_group,
        topk_group,
        intermediate_size,
        valid_hidden_size,
        valid_intermediate_size,
        local_expert_offset,
        local_num_experts,
        routed_scaling_factor,
        routing_method_type,
        act_type,
        tune_max_num_tokens=tune_max_num_tokens,
        use_dp=use_dp,
        do_finalize=do_finalize,
        cute_fc2_rows=cute_fc2_rows,
        sm103_draft_moe=sm103_draft_moe,
    )
    routing_logits_for_tuner, topk_weights_for_tuner, topk_ids_for_tuner, tuning_config_with_hook = \
        prepare_dummy_topk_and_hook(
            routing_method_type=routing_method_type,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            hidden_states=hidden_states,
            routing_logits=routing_logits,
            base_tuning_config=kernel_runner.tuning_config,
            top_k=top_k,
            num_experts=num_experts,
            local_num_experts=local_num_experts,
            n_group=n_group,
            topk_group=topk_group,
            routed_scaling_factor=routed_scaling_factor,
            hidden_states_index=2,
            local_expert_offset=local_expert_offset,
            use_dp=use_dp,
        )
    input_tensors = [
        routing_logits_for_tuner,
        routing_bias,
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm1_bias,
        gemm1_alpha,
        gemm1_beta,
        gemm1_clamp_limit,
        gemm2_weights,
        gemm2_weights_scale,
        gemm2_bias,
        topk_weights_for_tuner,
        topk_ids_for_tuner,
    ]
    op_name = "trtllm::mxe4m3_mxe2m1_block_scale_moe_runner"
    tiles = tuple(routing_tiles or ())
    profile_kwargs: dict[str, bool] = {}
    if kernel_runner._draft_geometry() and (not do_finalize
                                            or tuner.is_tuning_mode):
        eligible = kernel_runner._supports_draft(
            MxE4m3MxE2m1BlockScaleMoEInputs(*input_tensors))
        if not do_finalize:
            eligible = eligible and output is None and kernel_runner._draft_layout(
                hidden_states.shape[0], routing_tables, tiles)
            # Each invocation owns its runner. Ineligible calls use the
            # standard buckets and share the standard tactic cache.
            kernel_runner.sm103_draft_moe = eligible
        if eligible:
            draft_spec = DynamicTensorSpec(2, 0, kernel_runner.DRAFT_ROWS,
                                           kernel_runner._draft_bucket)
            draft_config = replace(
                tuning_config_with_hook,
                dynamic_tensor_specs=(draft_spec, ),
                tune_max_num_tokens=kernel_runner.DRAFT_ROWS[-1])
            if do_finalize:
                # Generation warmup finalizes the MoE. Also time the separate
                # unfinalized candidates that graph capture will look up.
                draft = copy(kernel_runner)
                draft.do_finalize = False
                tuner.choose_one(op_name, [draft],
                                 draft_config,
                                 input_tensors,
                                 is_profiling=True)
            else:
                tuning_config_with_hook = draft_config
                profile_kwargs["is_profiling"] = True
    kernel_runner, best_tactic = tuner.choose_one(op_name, [kernel_runner],
                                                  tuning_config_with_hook,
                                                  input_tensors,
                                                  **profile_kwargs)
    input_tensors[0] = routing_logits
    input_tensors[-2] = topk_weights
    input_tensors[-1] = topk_ids
    result = kernel_runner(
        input_tensors,
        tactic=[-1, -1] if best_tactic == -1 else best_tactic,
        output=output,
        routing_tables=routing_tables,
        routing_tiles=tiles)
    if not isinstance(result, (list, tuple)):
        result = [result]
    if output is not None and do_finalize:
        # Written in place: an empty tensor avoids aliasing an input.
        return [torch.empty(0, device=output.device, dtype=output.dtype)]
    if not do_finalize and topk_weights is not None:
        # This buffer is supplied by the caller. Avoid a copy after the FC2 launch.
        return [result[0], topk_weights.new_empty((0, top_k)), result[2]]
    return list(result)


@mxe4m3_mxe2m1_block_scale_moe_runner_ext.register_fake
def _(routing_logits,
      routing_bias,
      hidden_states,
      hidden_states_scale,
      gemm1_weights,
      gemm1_weights_scale,
      gemm1_bias,
      gemm1_alpha,
      gemm1_beta,
      gemm1_clamp_limit,
      gemm2_weights,
      gemm2_weights_scale,
      gemm2_bias,
      num_experts,
      top_k,
      n_group,
      topk_group,
      intermediate_size,
      valid_hidden_size,
      valid_intermediate_size,
      local_expert_offset,
      local_num_experts,
      routed_scaling_factor,
      routing_method_type,
      act_type,
      do_finalize,
      topk_weights=None,
      topk_ids=None,
      output=None,
      tune_max_num_tokens=8192,
      use_dp=False,
      routing_tables=None,
      routing_tiles=None,
      cute_fc2_rows=0,
      sm103_draft_moe=False) -> List[torch.Tensor]:
    num_tokens = hidden_states.shape[0]
    hidden_size = hidden_states.shape[1]
    if do_finalize:
        if output is not None:
            return [hidden_states.new_empty((0, ), dtype=torch.bfloat16)]
        return [
            hidden_states.new_empty(
                (num_tokens, valid_hidden_size or hidden_size),
                dtype=torch.bfloat16)
        ]
    # The selected tactic determines the GEMM2 allocation's padded row count.
    ctx = torch.library.get_ctx()
    outputs = [
        hidden_states.new_empty((ctx.new_dynamic_size(), hidden_size),
                                dtype=torch.bfloat16),
        hidden_states.new_empty((num_tokens, top_k), dtype=torch.bfloat16)
        if topk_weights is None else topk_weights.new_empty((0, top_k)),
        hidden_states.new_empty((num_tokens, top_k), dtype=torch.int32),
    ]
    if routing_tables is not None and routing_tiles and local_num_experts > top_k:
        # As the FP4 op's: [num_tokens, top_k], or an empty [0, tile] when the
        # tactic's tile ran on a routing table.
        outputs[2] = outputs[2].new_empty(
            (ctx.new_dynamic_size(), ctx.new_dynamic_size()))
    return outputs


@dataclass(frozen=True)
class E4m3MxE2m1BlockScaleMoEInputs:
    routing_logits: Optional[torch.Tensor]
    routing_bias: Optional[torch.Tensor]
    hidden_states: torch.Tensor
    gemm1_weights: torch.Tensor
    gemm1_weights_scale: torch.Tensor
    gemm1_bias: Optional[torch.Tensor]
    gemm1_alpha: Optional[torch.Tensor]
    gemm1_beta: Optional[torch.Tensor]
    gemm1_clamp_limit: Optional[torch.Tensor]
    gemm2_weights: torch.Tensor
    gemm2_weights_scale: torch.Tensor
    gemm2_bias: Optional[torch.Tensor]
    output1_scale_scalar: torch.Tensor
    output1_scale_gate_scalar: torch.Tensor
    output2_scale_scalar: torch.Tensor
    topk_weights: Optional[torch.Tensor] = None
    topk_ids: Optional[torch.Tensor] = None


class E4m3MxE2m1BlockScaleMoERunner(_TrtllmGenMoERunner):

    runner_dict = dict()
    tuning_config = None

    def __init__(self,
                 num_experts: int,
                 top_k: int,
                 n_group: Optional[int],
                 topk_group: Optional[int],
                 intermediate_size: int,
                 valid_hidden_size: int,
                 valid_intermediate_size: int,
                 local_expert_offset: int,
                 local_num_experts: int,
                 routed_scaling_factor: Optional[float],
                 routing_method_type: int,
                 act_type: int,
                 tune_max_num_tokens: int = 8192,
                 use_dp: bool = False):

        self.num_experts = num_experts
        self.top_k = top_k
        self.n_group = n_group
        self.topk_group = topk_group
        self.intermediate_size = intermediate_size
        self.valid_hidden_size = valid_hidden_size
        self.valid_intermediate_size = valid_intermediate_size
        self.local_expert_offset = local_expert_offset
        self.local_num_experts = local_num_experts
        self.routed_scaling_factor = routed_scaling_factor
        self.routing_method_type = routing_method_type
        self.act_type = act_type

        self.tuning_config = E4m3MxE2m1BlockScaleMoERunner.get_tuning_config(
            self.num_experts // self.local_num_experts,
            tune_max_num_tokens=tune_max_num_tokens,
            use_dp=use_dp)
        self.routing_key = _routing_key(num_experts, use_dp,
                                        routing_method_type, n_group,
                                        topk_group)

    def _kernel_key(self) -> Tuple:
        return (
            self.top_k,
            self.intermediate_size,
            self.valid_hidden_size,
            self.valid_intermediate_size,
            self.local_num_experts,
            self.act_type,
        )

    def get_runner(self):
        instance_key = (self.act_type, False)
        if instance_key not in E4m3MxE2m1BlockScaleMoERunner.runner_dict:
            E4m3MxE2m1BlockScaleMoERunner.runner_dict[
                instance_key] = torch.classes.trtllm.MxE4m3MxE2m1BlockScaleMoERunner(
                    self.act_type, False)
        return E4m3MxE2m1BlockScaleMoERunner.runner_dict[instance_key]

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: List[int] = [-1, -1],
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert isinstance(tactic, list)

        args = E4m3MxE2m1BlockScaleMoEInputs(*inputs)

        kernel_runner = self.get_runner()
        return kernel_runner.run_moe(
            args.routing_logits, args.routing_bias, args.hidden_states, None,
            args.gemm1_weights, args.gemm1_weights_scale, args.gemm1_bias,
            args.gemm1_alpha, args.gemm1_beta, args.gemm1_clamp_limit,
            args.gemm2_weights, args.gemm2_weights_scale, args.gemm2_bias,
            args.output1_scale_scalar, args.output1_scale_gate_scalar,
            args.output2_scale_scalar, self.num_experts, self.top_k,
            self.n_group, self.topk_group, self.intermediate_size,
            self.valid_hidden_size, self.valid_intermediate_size,
            self.local_expert_offset, self.local_num_experts,
            self.routed_scaling_factor, self.routing_method_type, tactic,
            args.topk_weights, args.topk_ids, output)

    def get_valid_tactics(self, inputs: List[torch.Tensor],
                          profile: OptimizationProfile,
                          **kwargs) -> List[List[int]]:

        args = E4m3MxE2m1BlockScaleMoEInputs(*inputs)

        num_tokens = args.hidden_states.shape[0]
        hidden_size = args.hidden_states.shape[1]

        kernel_runner = self.get_runner()

        tactics = kernel_runner.get_valid_configs(
            self.top_k,
            hidden_size,
            self.intermediate_size,
            self.local_num_experts,
            num_tokens,
            self.valid_hidden_size or hidden_size,
            self.valid_intermediate_size or self.intermediate_size,
        )

        return tactics

    @classmethod
    def get_dynamic_tensor_specs(
            cls,
            ep_size: int,
            tune_max_num_tokens: int = 8192,
            use_dp: bool = False) -> Tuple[DynamicTensorSpec, ...]:
        HIDDEN_STATES_IDX = 2
        TUNED_DIM = 0
        MAX_PROFILE_BUCKET = 8192

        m_values = _get_moe_num_tokens_buckets(MAX_PROFILE_BUCKET)
        if tune_max_num_tokens > MAX_PROFILE_BUCKET:
            m_values = tuple(m_values) + (tune_max_num_tokens, )

        def round_rule(x: int) -> int:
            return _map_moe_num_tokens_to_bucket(
                x,
                ep_size=ep_size,
                use_dp=use_dp,
                tune_max_num_tokens=tune_max_num_tokens,
                max_profile_bucket=MAX_PROFILE_BUCKET,
            )

        specs = (DynamicTensorSpec(HIDDEN_STATES_IDX,
                                   TUNED_DIM,
                                   m_values,
                                   map_to_tuning_buckets=round_rule), )

        return specs

    @classmethod
    def get_constraint_specs(cls) -> Tuple[ConstraintSpec, ...]:

        def _constrain_routing_logits(shapes: Tuple[torch.Size]) -> int:
            # hidden_states dim 0 and dim 1
            num_tokens = shapes[2][0]

            return num_tokens

        ROUTER_LOGITS_IDX = 0
        CONSTRAINED_RL_DIM = 0
        TOPK_WEIGHTS_IDX = 15
        TOPK_IDS_IDX = 16

        constraint_routing_logits = ConstraintSpec(ROUTER_LOGITS_IDX,
                                                   CONSTRAINED_RL_DIM,
                                                   _constrain_routing_logits)
        constraint_topk_weights = ConstraintSpec(TOPK_WEIGHTS_IDX,
                                                 CONSTRAINED_RL_DIM,
                                                 _constrain_routing_logits)
        constraint_topk_ids = ConstraintSpec(TOPK_IDS_IDX, CONSTRAINED_RL_DIM,
                                             _constrain_routing_logits)

        constraint_specs_tuple = (constraint_routing_logits,
                                  constraint_topk_weights, constraint_topk_ids)

        return constraint_specs_tuple

    @classmethod
    @lru_cache(maxsize=None)
    def get_tuning_config(cls,
                          ep_size: int,
                          tune_max_num_tokens: int = 8192,
                          use_dp: bool = False) -> TuningConfig:

        dynamic_tensor_specs = cls.get_dynamic_tensor_specs(
            ep_size, tune_max_num_tokens, use_dp)
        constraint_specs = cls.get_constraint_specs()

        tuning_config = TuningConfig(dynamic_tensor_specs=dynamic_tensor_specs,
                                     constraint_specs=constraint_specs,
                                     tune_max_num_tokens=max(
                                         8192, tune_max_num_tokens))

        return tuning_config


@torch.library.custom_op("trtllm::e4m3_mxe2m1_block_scale_moe_runner",
                         mutates_args=())
def e4m3_mxe2m1_block_scale_moe_runner(
        routing_logits: Optional[torch.Tensor],
        routing_bias: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm1_bias: Optional[torch.Tensor],
        gemm1_alpha: Optional[torch.Tensor],
        gemm1_beta: Optional[torch.Tensor],
        gemm1_clamp_limit: Optional[torch.Tensor],
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        gemm2_bias: Optional[torch.Tensor],
        output1_scale_scalar: torch.Tensor,
        output1_scale_gate_scalar: torch.Tensor,
        output2_scale_scalar: torch.Tensor,
        num_experts: int,
        top_k: int,
        n_group: Optional[int],
        topk_group: Optional[int],
        intermediate_size: int,
        valid_hidden_size: Optional[int],
        valid_intermediate_size: Optional[int],
        local_expert_offset: int,
        local_num_experts: int,
        routed_scaling_factor: Optional[float],
        routing_method_type: int,
        act_type: int,
        topk_weights: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        output: Optional[torch.Tensor] = None,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False) -> torch.Tensor:

    tuner = AutoTuner.get()
    kernel_runner = E4m3MxE2m1BlockScaleMoERunner(
        num_experts,
        top_k,
        n_group,
        topk_group,
        intermediate_size,
        valid_hidden_size,
        valid_intermediate_size,
        local_expert_offset,
        local_num_experts,
        routed_scaling_factor,
        routing_method_type,
        act_type,
        tune_max_num_tokens=tune_max_num_tokens,
        use_dp=use_dp,
    )

    # Prepare dummy topk tensors and hook for AutoTuner profiling
    routing_logits_for_tuner, topk_weights_for_tuner, topk_ids_for_tuner, tuning_config_with_hook = \
        prepare_dummy_topk_and_hook(
            routing_method_type=routing_method_type,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            hidden_states=hidden_states,
            routing_logits=routing_logits,
            base_tuning_config=kernel_runner.tuning_config,
            top_k=top_k,
            num_experts=num_experts,
            local_num_experts=local_num_experts,
            n_group=n_group,
            topk_group=topk_group,
            routed_scaling_factor=routed_scaling_factor,
            hidden_states_index=2,
            local_expert_offset=local_expert_offset,
            use_dp=use_dp,
        )

    input_tensors_for_tuner = [
        routing_logits_for_tuner,
        routing_bias,
        hidden_states,
        gemm1_weights,
        gemm1_weights_scale,
        gemm1_bias,
        gemm1_alpha,
        gemm1_beta,
        gemm1_clamp_limit,
        gemm2_weights,
        gemm2_weights_scale,
        gemm2_bias,
        output1_scale_scalar,
        output1_scale_gate_scalar,
        output2_scale_scalar,
        topk_weights_for_tuner,
        topk_ids_for_tuner,
    ]

    kernel_runner, best_tactic = tuner.choose_one(
        "trtllm::e4m3_mxe2m1_block_scale_moe_runner",
        [kernel_runner],
        tuning_config_with_hook,
        input_tensors_for_tuner,
    )

    # Replace dummy tensors with actual ones for final execution
    input_tensors = input_tensors_for_tuner
    input_tensors[
        0] = routing_logits  # replace dummy routing logits with actual routing logits
    input_tensors[-2] = topk_weights  # replace dummy topk_weights with actual
    input_tensors[-1] = topk_ids  # replace dummy topk_ids with actual
    result = kernel_runner(
        input_tensors,
        tactic=[-1, -1] if best_tactic == -1 else best_tactic,
        output=output)
    # When output is provided, the result is written in-place to output.
    # Return empty tensor to avoid aliasing constraint violation in PyTorch 2.9.1+
    # (custom op output cannot be the same tensor as input).
    # Callers should use output directly when they provide it.
    if output is not None:
        return torch.empty(0, device=result.device, dtype=result.dtype)
    return result


@dataclass(frozen=True)
class Bf16MxE2m1BlockScaleMoEInputs:
    routing_logits: Optional[torch.Tensor]
    routing_bias: Optional[torch.Tensor]
    hidden_states: torch.Tensor
    gemm1_weights: torch.Tensor
    gemm1_weights_scale: torch.Tensor
    gemm1_bias: Optional[torch.Tensor]
    gemm1_alpha: Optional[torch.Tensor]
    gemm1_beta: Optional[torch.Tensor]
    gemm1_clamp_limit: Optional[torch.Tensor]
    gemm2_weights: torch.Tensor
    gemm2_weights_scale: torch.Tensor
    gemm2_bias: Optional[torch.Tensor]
    topk_weights: Optional[torch.Tensor] = None
    topk_ids: Optional[torch.Tensor] = None


class Bf16MxE2m1BlockScaleMoERunner(_TrtllmGenMoERunner):

    runner_dict = dict()
    tuning_config = None

    def __init__(self,
                 num_experts: int,
                 top_k: int,
                 n_group: Optional[int],
                 topk_group: Optional[int],
                 intermediate_size: int,
                 valid_hidden_size: int,
                 valid_intermediate_size: int,
                 local_expert_offset: int,
                 local_num_experts: int,
                 routed_scaling_factor: Optional[float],
                 routing_method_type: int,
                 act_type: int,
                 tune_max_num_tokens: int = 8192,
                 use_dp: bool = False):

        self.num_experts = num_experts
        self.top_k = top_k
        self.n_group = n_group
        self.topk_group = topk_group
        self.intermediate_size = intermediate_size
        self.valid_hidden_size = valid_hidden_size
        self.valid_intermediate_size = valid_intermediate_size
        self.local_expert_offset = local_expert_offset
        self.local_num_experts = local_num_experts
        self.routed_scaling_factor = routed_scaling_factor
        self.routing_method_type = routing_method_type
        self.act_type = act_type

        self.tuning_config = Bf16MxE2m1BlockScaleMoERunner.get_tuning_config(
            self.num_experts // self.local_num_experts,
            tune_max_num_tokens=tune_max_num_tokens,
            use_dp=use_dp)
        self.routing_key = _routing_key(num_experts, use_dp,
                                        routing_method_type, n_group,
                                        topk_group)

    def _kernel_key(self) -> Tuple:
        return (
            self.top_k,
            self.intermediate_size,
            self.valid_hidden_size,
            self.valid_intermediate_size,
            self.local_num_experts,
            self.act_type,
        )

    def get_runner(self):
        instance_key = (self.act_type, )
        if instance_key not in Bf16MxE2m1BlockScaleMoERunner.runner_dict:
            Bf16MxE2m1BlockScaleMoERunner.runner_dict[
                instance_key] = torch.classes.trtllm.Bf16MxE2m1BlockScaleMoERunner(
                    self.act_type)
        return Bf16MxE2m1BlockScaleMoERunner.runner_dict[instance_key]

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: List[int] = [-1, -1],
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert isinstance(tactic, list)

        args = Bf16MxE2m1BlockScaleMoEInputs(*inputs)

        kernel_runner = self.get_runner()

        return kernel_runner.run_moe(
            args.routing_logits, args.routing_bias, args.hidden_states,
            args.gemm1_weights, args.gemm1_weights_scale, args.gemm1_bias,
            args.gemm1_alpha, args.gemm1_beta, args.gemm1_clamp_limit,
            args.gemm2_weights, args.gemm2_weights_scale, args.gemm2_bias,
            self.num_experts, self.top_k, self.n_group, self.topk_group,
            self.intermediate_size, self.valid_hidden_size,
            self.valid_intermediate_size, self.local_expert_offset,
            self.local_num_experts, self.routed_scaling_factor,
            self.routing_method_type, tactic, args.topk_weights, args.topk_ids,
            output)

    def get_valid_tactics(self, inputs: List[torch.Tensor],
                          profile: OptimizationProfile,
                          **kwargs) -> List[List[int]]:

        args = Bf16MxE2m1BlockScaleMoEInputs(*inputs)

        num_tokens = args.hidden_states.shape[0]
        hidden_size = args.hidden_states.shape[1]

        kernel_runner = self.get_runner()

        tactics = kernel_runner.get_valid_configs(
            self.top_k,
            hidden_size,
            self.intermediate_size,
            self.local_num_experts,
            num_tokens,
            self.valid_hidden_size or hidden_size,
            self.valid_intermediate_size or self.intermediate_size,
        )

        return tactics

    @classmethod
    def get_dynamic_tensor_specs(
            cls,
            ep_size: int,
            tune_max_num_tokens: int = 8192,
            use_dp: bool = False) -> Tuple[DynamicTensorSpec, ...]:
        HIDDEN_STATES_IDX = 2
        TUNED_DIM = 0
        MAX_PROFILE_BUCKET = 8192

        m_values = _get_moe_num_tokens_buckets(MAX_PROFILE_BUCKET)
        if tune_max_num_tokens > MAX_PROFILE_BUCKET:
            m_values = tuple(m_values) + (tune_max_num_tokens, )

        def round_rule(x: int) -> int:
            return _map_moe_num_tokens_to_bucket(
                x,
                ep_size=ep_size,
                use_dp=use_dp,
                tune_max_num_tokens=tune_max_num_tokens,
                max_profile_bucket=MAX_PROFILE_BUCKET,
            )

        specs = (DynamicTensorSpec(HIDDEN_STATES_IDX,
                                   TUNED_DIM,
                                   m_values,
                                   map_to_tuning_buckets=round_rule), )

        return specs

    @classmethod
    def get_constraint_specs(cls) -> Tuple[ConstraintSpec, ...]:

        def _constrain_routing_logits(shapes: Tuple[torch.Size]) -> int:
            # hidden_states dim 0 and dim 1
            num_tokens = shapes[2][0]

            return num_tokens

        ROUTER_LOGITS_IDX = 0
        CONSTRAINED_DIM = 0
        TOPK_WEIGHTS_IDX = 12
        TOPK_IDS_IDX = 13

        constraint_routing_logits = ConstraintSpec(ROUTER_LOGITS_IDX,
                                                   CONSTRAINED_DIM,
                                                   _constrain_routing_logits)
        constraint_topk_weights = ConstraintSpec(TOPK_WEIGHTS_IDX,
                                                 CONSTRAINED_DIM,
                                                 _constrain_routing_logits)
        constraint_topk_ids = ConstraintSpec(TOPK_IDS_IDX, CONSTRAINED_DIM,
                                             _constrain_routing_logits)

        constraint_specs_tuple = (constraint_routing_logits,
                                  constraint_topk_weights, constraint_topk_ids)

        return constraint_specs_tuple

    @classmethod
    @lru_cache(maxsize=None)
    def get_tuning_config(cls,
                          ep_size: int,
                          tune_max_num_tokens: int = 8192,
                          use_dp: bool = False) -> TuningConfig:

        dynamic_tensor_specs = cls.get_dynamic_tensor_specs(
            ep_size, tune_max_num_tokens, use_dp)
        constraint_specs = cls.get_constraint_specs()

        tuning_config = TuningConfig(dynamic_tensor_specs=dynamic_tensor_specs,
                                     constraint_specs=constraint_specs,
                                     tune_max_num_tokens=max(
                                         8192, tune_max_num_tokens))

        return tuning_config


@torch.library.custom_op("trtllm::bf16_mxe2m1_block_scale_moe_runner",
                         mutates_args=())
def bf16_mxe2m1_block_scale_moe_runner(
        routing_logits: Optional[torch.Tensor],
        routing_bias: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm1_bias: Optional[torch.Tensor],
        gemm1_alpha: Optional[torch.Tensor],
        gemm1_beta: Optional[torch.Tensor],
        gemm1_clamp_limit: Optional[torch.Tensor],
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        gemm2_bias: Optional[torch.Tensor],
        num_experts: int,
        top_k: int,
        n_group: Optional[int],
        topk_group: Optional[int],
        intermediate_size: int,
        valid_hidden_size: Optional[int],
        valid_intermediate_size: Optional[int],
        local_expert_offset: int,
        local_num_experts: int,
        routed_scaling_factor: Optional[float],
        routing_method_type: int,
        act_type: int,
        topk_weights: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        output: Optional[torch.Tensor] = None,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False) -> torch.Tensor:

    tuner = AutoTuner.get()
    kernel_runner = Bf16MxE2m1BlockScaleMoERunner(
        num_experts,
        top_k,
        n_group,
        topk_group,
        intermediate_size,
        valid_hidden_size,
        valid_intermediate_size,
        local_expert_offset,
        local_num_experts,
        routed_scaling_factor,
        routing_method_type,
        act_type,
        tune_max_num_tokens=tune_max_num_tokens,
        use_dp=use_dp,
    )

    # Prepare dummy topk tensors and hook for AutoTuner profiling
    routing_logits_for_tuner, topk_weights_for_tuner, topk_ids_for_tuner, tuning_config_with_hook = \
        prepare_dummy_topk_and_hook(
            routing_method_type=routing_method_type,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            hidden_states=hidden_states,
            routing_logits=routing_logits,
            base_tuning_config=kernel_runner.tuning_config,
            top_k=top_k,
            num_experts=num_experts,
            local_num_experts=local_num_experts,
            n_group=n_group,
            topk_group=topk_group,
            routed_scaling_factor=routed_scaling_factor,
            hidden_states_index=2,
            local_expert_offset=local_expert_offset,
            use_dp=use_dp,
        )

    input_tensors_for_tuner = [
        routing_logits_for_tuner,
        routing_bias,
        hidden_states,
        gemm1_weights,
        gemm1_weights_scale,
        gemm1_bias,
        gemm1_alpha,
        gemm1_beta,
        gemm1_clamp_limit,
        gemm2_weights,
        gemm2_weights_scale,
        gemm2_bias,
        topk_weights_for_tuner,
        topk_ids_for_tuner,
    ]

    # Choose best tactic using autotuner
    kernel_runner, best_tactic = tuner.choose_one(
        "trtllm::bf16_mxe2m1_block_scale_moe_runner",
        [kernel_runner],
        tuning_config_with_hook,
        input_tensors_for_tuner,
    )

    # Replace dummy tensors with actual ones for final execution
    input_tensors = input_tensors_for_tuner
    input_tensors[
        0] = routing_logits  # replace dummy routing logits with actual routing logits
    input_tensors[-2] = topk_weights  # replace dummy topk_weights with actual
    input_tensors[-1] = topk_ids  # replace dummy topk_ids with actual
    result = kernel_runner(
        input_tensors,
        tactic=[-1, -1] if best_tactic == -1 else best_tactic,
        output=output)
    # When output is provided, the result is written in-place to output.
    # Return empty tensor to avoid aliasing constraint violation in PyTorch 2.9.1+
    # (custom op output cannot be the same tensor as input).
    # Callers should use output directly when they provide it.
    if output is not None:
        return torch.empty(0, device=result.device, dtype=result.dtype)
    return result


@dataclass(frozen=True)
class Bf16MoEInputs:
    routing_logits: Optional[torch.Tensor]
    routing_bias: Optional[torch.Tensor]
    hidden_states: torch.Tensor
    gemm1_weights: torch.Tensor
    gemm2_weights: torch.Tensor
    topk_weights: Optional[torch.Tensor] = None
    topk_ids: Optional[torch.Tensor] = None


class Bf16MoERunner(_TrtllmGenMoERunner):
    """Unquantized BF16 x BF16 TRTLLM-Gen MoE.

    The weights are in the shuffled BlockMajorK layout
    ``BF16TRTLLMGenFusedMoEMethod`` produces: ``[experts, K / 64, M, 64]``.
    """

    runner_dict = dict()

    def __init__(self,
                 num_experts: int,
                 top_k: int,
                 n_group: Optional[int],
                 topk_group: Optional[int],
                 intermediate_size: int,
                 local_expert_offset: int,
                 local_num_experts: int,
                 routed_scaling_factor: Optional[float],
                 routing_method_type: int,
                 do_finalize: bool,
                 act_type: int,
                 tune_max_num_tokens: int = 8192,
                 use_dp: bool = False) -> None:
        self.num_experts = num_experts
        self.top_k = top_k
        self.n_group = n_group
        self.topk_group = topk_group
        self.intermediate_size = intermediate_size
        self.local_expert_offset = local_expert_offset
        self.local_num_experts = local_num_experts
        self.routed_scaling_factor = routed_scaling_factor
        self.routing_method_type = routing_method_type
        self.do_finalize = do_finalize
        self.act_type = act_type

        self.tuning_config = Bf16MoERunner.get_tuning_config(
            self.num_experts // self.local_num_experts,
            tune_max_num_tokens=tune_max_num_tokens,
            use_dp=use_dp)
        self.routing_key = _routing_key(num_experts, use_dp,
                                        routing_method_type, n_group,
                                        topk_group)

    def _kernel_key(self) -> Tuple:
        return (self.top_k, self.intermediate_size, self.local_num_experts,
                self.act_type)

    def get_runner(self) -> "_Bf16NativeRunner":
        instance_key = (self.act_type, )
        if instance_key not in Bf16MoERunner.runner_dict:
            Bf16MoERunner.runner_dict[
                instance_key] = torch.classes.trtllm.Bf16MoERunner(
                    self.act_type)
        return Bf16MoERunner.runner_dict[instance_key]

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: List[int] = [-1, -1],
        output: Optional[torch.Tensor] = None,
    ) -> List[torch.Tensor]:
        assert isinstance(tactic, list)
        args = Bf16MoEInputs(*inputs)
        return self.get_runner().run_moe(
            args.routing_logits, args.routing_bias, args.hidden_states,
            args.gemm1_weights, args.gemm2_weights, self.num_experts,
            self.top_k, self.n_group, self.topk_group, self.intermediate_size,
            self.local_expert_offset, self.local_num_experts,
            self.routed_scaling_factor, self.routing_method_type,
            self.do_finalize, tactic, args.topk_weights, args.topk_ids, output)

    def get_valid_tactics(self, inputs: List[torch.Tensor],
                          profile: OptimizationProfile,
                          **kwargs) -> List[List[int]]:
        args = Bf16MoEInputs(*inputs)
        num_tokens, hidden_size = args.hidden_states.shape
        return self.get_runner().get_valid_configs(self.top_k, hidden_size,
                                                   self.intermediate_size,
                                                   self.local_num_experts,
                                                   num_tokens)

    @classmethod
    def get_dynamic_tensor_specs(
            cls,
            ep_size: int,
            tune_max_num_tokens: int = 8192,
            use_dp: bool = False) -> Tuple[DynamicTensorSpec, ...]:
        HIDDEN_STATES_IDX = 2
        TUNED_DIM = 0
        MAX_PROFILE_BUCKET = 8192

        m_values = _get_moe_num_tokens_buckets(MAX_PROFILE_BUCKET)
        if tune_max_num_tokens > MAX_PROFILE_BUCKET:
            m_values = tuple(m_values) + (tune_max_num_tokens, )

        def round_rule(x: int) -> int:
            return _map_moe_num_tokens_to_bucket(
                x,
                ep_size=ep_size,
                use_dp=use_dp,
                tune_max_num_tokens=tune_max_num_tokens,
                max_profile_bucket=MAX_PROFILE_BUCKET,
            )

        return (DynamicTensorSpec(HIDDEN_STATES_IDX,
                                  TUNED_DIM,
                                  m_values,
                                  map_to_tuning_buckets=round_rule), )

    @classmethod
    def get_constraint_specs(cls) -> Tuple[ConstraintSpec, ...]:

        def _constrain_to_num_tokens(shapes: Tuple[torch.Size]) -> int:
            return shapes[2][0]

        ROUTER_LOGITS_IDX = 0
        TOPK_WEIGHTS_IDX = 5
        TOPK_IDS_IDX = 6
        CONSTRAINED_DIM = 0
        return tuple(
            ConstraintSpec(idx, CONSTRAINED_DIM, _constrain_to_num_tokens)
            for idx in (ROUTER_LOGITS_IDX, TOPK_WEIGHTS_IDX, TOPK_IDS_IDX))

    @classmethod
    @lru_cache(maxsize=None)
    def get_tuning_config(cls,
                          ep_size: int,
                          tune_max_num_tokens: int = 8192,
                          use_dp: bool = False) -> TuningConfig:
        return TuningConfig(dynamic_tensor_specs=cls.get_dynamic_tensor_specs(
            ep_size, tune_max_num_tokens, use_dp),
                            constraint_specs=cls.get_constraint_specs(),
                            tune_max_num_tokens=max(8192, tune_max_num_tokens))


@torch.library.custom_op("trtllm::bf16_moe_runner", mutates_args=())
def bf16_moe_runner(routing_logits: Optional[torch.Tensor],
                    routing_bias: Optional[torch.Tensor],
                    hidden_states: torch.Tensor,
                    gemm1_weights: torch.Tensor,
                    gemm2_weights: torch.Tensor,
                    num_experts: int,
                    top_k: int,
                    n_group: Optional[int],
                    topk_group: Optional[int],
                    intermediate_size: int,
                    local_expert_offset: int,
                    local_num_experts: int,
                    routed_scaling_factor: Optional[float],
                    routing_method_type: int,
                    do_finalize: bool,
                    act_type: int = ActType_TrtllmGen.SwiGlu.value,
                    topk_weights: Optional[torch.Tensor] = None,
                    topk_ids: Optional[torch.Tensor] = None,
                    output: Optional[torch.Tensor] = None,
                    tune_max_num_tokens: int = 8192,
                    use_dp: bool = False) -> List[torch.Tensor]:
    """``[output]`` with ``do_finalize``, else the unfinalized
    ``[gemm2_output, expert_weights, expanded_idx_to_permuted_idx]``."""
    tuner = AutoTuner.get()
    kernel_runner = Bf16MoERunner(
        num_experts,
        top_k,
        n_group,
        topk_group,
        intermediate_size,
        local_expert_offset,
        local_num_experts,
        routed_scaling_factor,
        routing_method_type,
        do_finalize,
        act_type,
        tune_max_num_tokens=tune_max_num_tokens,
        use_dp=use_dp,
    )

    # Prepare dummy topk tensors and hook for AutoTuner profiling
    routing_logits_for_tuner, topk_weights_for_tuner, topk_ids_for_tuner, tuning_config_with_hook = \
        prepare_dummy_topk_and_hook(
            routing_method_type=routing_method_type,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            hidden_states=hidden_states,
            routing_logits=routing_logits,
            base_tuning_config=kernel_runner.tuning_config,
            top_k=top_k,
            num_experts=num_experts,
            local_num_experts=local_num_experts,
            n_group=n_group,
            topk_group=topk_group,
            routed_scaling_factor=routed_scaling_factor,
            hidden_states_index=2,
            local_expert_offset=local_expert_offset,
            use_dp=use_dp,
        )

    input_tensors_for_tuner = [
        routing_logits_for_tuner,
        routing_bias,
        hidden_states,
        gemm1_weights,
        gemm2_weights,
        topk_weights_for_tuner,
        topk_ids_for_tuner,
    ]

    kernel_runner, best_tactic = tuner.choose_one(
        "trtllm::bf16_moe_runner",
        [kernel_runner],
        tuning_config_with_hook,
        input_tensors_for_tuner,
    )

    # The tuner profiled with the dummy routing tensors; swap the real ones
    # into a copy, since AutoTuner.capture() keeps a reference to its list.
    input_tensors = list(input_tensors_for_tuner)
    input_tensors[0] = routing_logits
    input_tensors[-2] = topk_weights
    input_tensors[-1] = topk_ids
    result = kernel_runner(
        input_tensors,
        tactic=[-1, -1] if best_tactic == -1 else best_tactic,
        output=output)
    # When output is provided and do_finalize=True, the result is written in-place to output.
    # Return empty tensor to avoid aliasing constraint violation in PyTorch 2.9.1+
    # (custom op output cannot be the same tensor as input).
    # Callers should use output directly when they provide it.
    if output is not None and do_finalize:
        return [torch.empty(0, device=output.device, dtype=output.dtype)]
    return result


@bf16_moe_runner.register_fake
def _(routing_logits: Optional[torch.Tensor],
      routing_bias: Optional[torch.Tensor],
      hidden_states: torch.Tensor,
      gemm1_weights: torch.Tensor,
      gemm2_weights: torch.Tensor,
      num_experts: int,
      top_k: int,
      n_group: Optional[int],
      topk_group: Optional[int],
      intermediate_size: int,
      local_expert_offset: int,
      local_num_experts: int,
      routed_scaling_factor: Optional[float],
      routing_method_type: int,
      do_finalize: bool,
      act_type: int = ActType_TrtllmGen.SwiGlu.value,
      topk_weights: Optional[torch.Tensor] = None,
      topk_ids: Optional[torch.Tensor] = None,
      output: Optional[torch.Tensor] = None,
      tune_max_num_tokens: int = 8192,
      use_dp: bool = False) -> List[torch.Tensor]:
    if do_finalize:
        # With ``output`` the op writes into it and returns an empty placeholder.
        if output is not None:
            return [hidden_states.new_empty((0, ), dtype=torch.bfloat16)]
        return [
            hidden_states.new_empty(hidden_states.shape, dtype=torch.bfloat16)
        ]
    # gemm2_output's row count depends on the tile the tactic picks, so this is
    # the bound for the largest tile. The op returns its top-k weights in bf16
    # whatever the routing bias dtype.
    return fp4_block_scale_fake_output_without_finalize(hidden_states,
                                                        num_experts,
                                                        top_k,
                                                        routing_bias=None)


@dataclass(frozen=True)
class FP8FP4BlockScaleMoEInputs:

    routing_logits: Optional[torch.Tensor]
    routing_bias: Optional[torch.Tensor]
    hidden_states: torch.Tensor
    gemm1_weights: torch.Tensor
    gemm1_weights_scale: torch.Tensor
    gemm2_weights: torch.Tensor
    gemm2_weights_scale: torch.Tensor
    output1_scale_scalar: torch.Tensor
    output1_scale_gate_scalar: torch.Tensor
    output2_scale_scalar: torch.Tensor
    topk_weights: Optional[torch.Tensor] = None
    topk_ids: Optional[torch.Tensor] = None


class FP8FP4BlockScaleMoERunner(_TrtllmGenMoERunner):

    runner_dict = dict()
    tuning_config = None

    def __init__(self,
                 num_experts: int,
                 top_k: int,
                 n_group: Optional[int],
                 topk_group: Optional[int],
                 intermediate_size: int,
                 local_expert_offset: int,
                 local_num_experts: int,
                 routed_scaling_factor: Optional[float],
                 routing_method_type: int,
                 do_finalize: bool,
                 act_type: int,
                 tune_max_num_tokens: int = 8192,
                 use_dp: bool = False):

        self.num_experts = num_experts
        self.top_k = top_k
        self.n_group = n_group
        self.topk_group = topk_group
        self.intermediate_size = intermediate_size
        self.local_expert_offset = local_expert_offset
        self.local_num_experts = local_num_experts
        self.routed_scaling_factor = routed_scaling_factor
        self.routing_method_type = routing_method_type
        self.do_finalize = do_finalize
        self.act_type = act_type

        self.tuning_config = FP8FP4BlockScaleMoERunner.get_tuning_config(
            self.num_experts // self.local_num_experts,
            tune_max_num_tokens=tune_max_num_tokens,
            use_dp=use_dp)
        self.routing_key = _routing_key(num_experts, use_dp,
                                        routing_method_type, n_group,
                                        topk_group)

    def _kernel_key(self) -> Tuple:
        return (
            self.top_k,
            self.intermediate_size,
            self.local_num_experts,
            self.act_type,
        )

    def get_runner(self):
        instance_key = (self.act_type, )
        if instance_key not in FP8FP4BlockScaleMoERunner.runner_dict:
            FP8FP4BlockScaleMoERunner.runner_dict[
                instance_key] = torch.classes.trtllm.FP8FP4BlockScaleMoERunner(
                    self.act_type)
        return FP8FP4BlockScaleMoERunner.runner_dict[instance_key]

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: List[int] = [-1, -1],
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert isinstance(tactic, list)

        args = FP8FP4BlockScaleMoEInputs(*inputs)
        kernel_runner = self.get_runner()

        return kernel_runner.run_moe(
            args.routing_logits, args.routing_bias, args.hidden_states,
            args.gemm1_weights, args.gemm1_weights_scale, args.gemm2_weights,
            args.gemm2_weights_scale, args.output1_scale_scalar,
            args.output1_scale_gate_scalar, args.output2_scale_scalar,
            self.num_experts, self.top_k, self.n_group, self.topk_group,
            self.intermediate_size, self.local_expert_offset,
            self.local_num_experts, self.routed_scaling_factor,
            self.routing_method_type, self.do_finalize, tactic,
            args.topk_weights, args.topk_ids, output)

    def get_valid_tactics(self, inputs: List[torch.Tensor],
                          profile: OptimizationProfile,
                          **kwargs) -> List[List[int]]:

        args = FP8FP4BlockScaleMoEInputs(*inputs)

        num_tokens = args.hidden_states.shape[0]

        hidden_size = args.hidden_states.shape[1]

        kernel_runner = self.get_runner()

        tactics = kernel_runner.get_valid_configs(
            self.top_k,
            hidden_size,
            self.intermediate_size,
            self.local_num_experts,
            num_tokens,
        )

        return tactics

    @classmethod
    def get_dynamic_tensor_specs(
            cls,
            ep_size: int,
            tune_max_num_tokens: int = 8192,
            use_dp: bool = False) -> Tuple[DynamicTensorSpec, ...]:
        HIDDEN_STATES_IDX = 2
        TUNED_DIM = 0
        MAX_PROFILE_BUCKET = 8192

        m_values = _get_moe_num_tokens_buckets(MAX_PROFILE_BUCKET)
        if tune_max_num_tokens > MAX_PROFILE_BUCKET:
            m_values = tuple(m_values) + (tune_max_num_tokens, )

        def round_rule(x: int) -> int:
            return _map_moe_num_tokens_to_bucket(
                x,
                ep_size=ep_size,
                use_dp=use_dp,
                tune_max_num_tokens=tune_max_num_tokens,
                max_profile_bucket=MAX_PROFILE_BUCKET,
            )

        specs = (DynamicTensorSpec(HIDDEN_STATES_IDX,
                                   TUNED_DIM,
                                   m_values,
                                   map_to_tuning_buckets=round_rule), )

        return specs

    @classmethod
    def get_constraint_specs(cls) -> Tuple[ConstraintSpec, ...]:

        def _constrain_to_num_tokens(shapes: Tuple[torch.Size]) -> int:
            HIDDEN_STATES_IDX = 2
            NUM_TOKENS_DIM = 0

            num_tokens = shapes[HIDDEN_STATES_IDX][NUM_TOKENS_DIM]

            return num_tokens

        ROUTER_LOGITS_IDX = 0
        CONSTRAINED_RL_DIM = 0
        TOPK_WEIGHTS_IDX = 10
        TOPK_IDS_IDX = 11

        constraint_routing_logits = ConstraintSpec(ROUTER_LOGITS_IDX,
                                                   CONSTRAINED_RL_DIM,
                                                   _constrain_to_num_tokens)
        constraint_topk_weights = ConstraintSpec(TOPK_WEIGHTS_IDX,
                                                 CONSTRAINED_RL_DIM,
                                                 _constrain_to_num_tokens)
        constraint_topk_ids = ConstraintSpec(TOPK_IDS_IDX, CONSTRAINED_RL_DIM,
                                             _constrain_to_num_tokens)

        constraint_specs_tuple = (constraint_routing_logits,
                                  constraint_topk_weights, constraint_topk_ids)

        return constraint_specs_tuple

    @classmethod
    @lru_cache(maxsize=None)
    def get_tuning_config(cls,
                          ep_size: int,
                          tune_max_num_tokens: int = 8192,
                          use_dp: bool = False) -> TuningConfig:

        dynamic_tensor_specs = cls.get_dynamic_tensor_specs(
            ep_size, tune_max_num_tokens, use_dp)
        constraint_specs = cls.get_constraint_specs()

        tuning_config = TuningConfig(dynamic_tensor_specs=dynamic_tensor_specs,
                                     constraint_specs=constraint_specs,
                                     tune_max_num_tokens=max(
                                         8192, tune_max_num_tokens))

        return tuning_config


@torch.library.custom_op("trtllm::fp8_fp4_block_scale_moe_runner",
                         mutates_args=())
def fp8_fp4_block_scale_moe_runner(routing_logits: Optional[torch.Tensor],
                                   routing_bias: Optional[torch.Tensor],
                                   hidden_states: torch.Tensor,
                                   gemm1_weights: torch.Tensor,
                                   gemm1_weights_scale: torch.Tensor,
                                   gemm2_weights: torch.Tensor,
                                   gemm2_weights_scale: torch.Tensor,
                                   output1_scale_scalar: torch.Tensor,
                                   output1_scale_gate_scalar: torch.Tensor,
                                   output2_scale_scalar: torch.Tensor,
                                   num_experts: int,
                                   top_k: int,
                                   n_group: Optional[int],
                                   topk_group: Optional[int],
                                   intermediate_size: int,
                                   local_expert_offset: int,
                                   local_num_experts: int,
                                   routed_scaling_factor: Optional[float],
                                   routing_method_type: int,
                                   do_finalize: bool,
                                   act_type: int,
                                   topk_weights: Optional[torch.Tensor] = None,
                                   topk_ids: Optional[torch.Tensor] = None,
                                   output: Optional[torch.Tensor] = None,
                                   tune_max_num_tokens: int = 8192,
                                   use_dp: bool = False) -> List[torch.Tensor]:

    tuner = AutoTuner.get()
    kernel_runner = FP8FP4BlockScaleMoERunner(
        num_experts,
        top_k,
        n_group,
        topk_group,
        intermediate_size,
        local_expert_offset,
        local_num_experts,
        routed_scaling_factor,
        routing_method_type,
        do_finalize,
        act_type,
        tune_max_num_tokens=tune_max_num_tokens,
        use_dp=use_dp,
    )

    # Prepare dummy topk tensors and hook for AutoTuner profiling
    routing_logits_for_tuner, topk_weights_for_tuner, topk_ids_for_tuner, tuning_config_with_hook = \
        prepare_dummy_topk_and_hook(
            routing_method_type=routing_method_type,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            hidden_states=hidden_states,
            routing_logits=routing_logits,
            base_tuning_config=kernel_runner.tuning_config,
            top_k=top_k,
            num_experts=num_experts,
            local_num_experts=local_num_experts,
            n_group=n_group,
            topk_group=topk_group,
            routed_scaling_factor=routed_scaling_factor,
            hidden_states_index=2,
            local_expert_offset=local_expert_offset,
            use_dp=use_dp,
        )

    input_tensors_for_tuner = [
        routing_logits_for_tuner,
        routing_bias,
        hidden_states,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        output1_scale_scalar,
        output1_scale_gate_scalar,
        output2_scale_scalar,
        topk_weights_for_tuner,
        topk_ids_for_tuner,
    ]

    kernel_runner, best_tactic = tuner.choose_one(
        "trtllm::fp8_fp4_block_scale_moe_runner",
        [kernel_runner],
        tuning_config_with_hook,
        input_tensors_for_tuner,
    )

    # Replace dummy tensors with actual ones for final execution
    input_tensors = input_tensors_for_tuner
    input_tensors[
        0] = routing_logits  # replace dummy routing logits with actual routing logits
    input_tensors[-2] = topk_weights  # replace dummy topk_weights with actual
    input_tensors[-1] = topk_ids  # replace dummy topk_ids with actual
    result = kernel_runner(
        input_tensors,
        tactic=[-1, -1] if best_tactic == -1 else best_tactic,
        output=output)
    # When output is provided and do_finalize=True, the result is written in-place to output.
    # Return empty tensor to avoid aliasing constraint violation in PyTorch 2.9.1+
    # (custom op output cannot be the same tensor as input).
    # Callers should use output directly when they provide it.
    if output is not None and do_finalize:
        return [torch.empty(0, device=output.device, dtype=output.dtype)]
    return result


@fp8_fp4_block_scale_moe_runner.register_fake
def _(routing_logits,
      routing_bias,
      hidden_states,
      gemm1_weights,
      gemm1_weights_scale,
      gemm2_weights,
      gemm2_weights_scale,
      output1_scale_scalar,
      output1_scale_gate_scalar,
      output2_scale_scalar,
      num_experts,
      top_k,
      n_group,
      topk_group,
      intermediate_size,
      local_expert_offset,
      local_num_experts,
      routed_scaling_factor,
      routing_method_type,
      do_finalize,
      act_type,
      topk_weights: Optional[torch.Tensor] = None,
      topk_ids: Optional[torch.Tensor] = None,
      output: Optional[torch.Tensor] = None,
      tune_max_num_tokens: int = 8192,
      use_dp: bool = False) -> List[torch.Tensor]:

    num_tokens = hidden_states.shape[0]
    hidden_size = hidden_states.shape[1]

    if do_finalize:
        return [
            hidden_states.new_empty((num_tokens, hidden_size),
                                    dtype=torch.bfloat16)
        ]

    tile_tokens_dim = calculate_tile_tokens_dim(num_tokens,
                                                num_experts,
                                                top_k,
                                                max_tile_tokens_dim=64)
    expanded_row_count = num_tokens * top_k
    max_padding_required = (tile_tokens_dim - 1) * num_experts
    max_num_padded_tokens = fp4_utils.pad_up(
        expanded_row_count + max_padding_required, tile_tokens_dim)
    wt_dtype = routing_bias.dtype if routing_bias is not None else torch.bfloat16
    return [
        hidden_states.new_empty((max_num_padded_tokens, hidden_size),
                                dtype=torch.bfloat16),
        hidden_states.new_empty((num_tokens, top_k), dtype=wt_dtype),
        hidden_states.new_empty((num_tokens, top_k), dtype=torch.int32)
    ]

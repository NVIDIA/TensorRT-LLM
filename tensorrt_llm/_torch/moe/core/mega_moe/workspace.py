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
"""Rank-identical MegaMoE launches and their symmetric memory."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from .cutedsl import (
    MegaMoeBuffers,
    MegaMoECuteDslWeightView,
    MegaMoeKernel,
    MegaMoeLaunchBucket,
    MegaMoeProblem,
    bind_cutedsl_megamoe_nvfp4,
    run_cutedsl_megamoe_nvfp4,
)

if TYPE_CHECKING:
    from tensorrt_llm.mapping import Mapping

BUCKET_RUNGS_RUBIN = (32, 64, 128, 192, 256, 384, 512, 1024, 4096)
BUCKET_RUNGS_BLACKWELL = (256, 1024, 4096)
# Wire formats supported by the kernel's CombineFormat.parse.
SUPPORTED_COMBINE_FORMATS = frozenset({"bf16", "32e4m3xe8m0", "16e2m1xbf16"})


@dataclass(frozen=True, slots=True)
class FusedCommChunk:
    offset: int
    local_tokens: int
    max_rank_tokens: int | None


def plan_fused_comm(
    rows: int,
    all_rank_num_tokens: Sequence[int] | None,
    *,
    ep_size: int,
    ep_rank: int,
    max_tokens: int,
) -> tuple[FusedCommChunk, ...]:
    """Split only real rows. Even a rank with no rows participates in every collective.

    A single count is local metadata. Without a cross-rank maximum all ranks must
    use the full bucket, never a bucket selected from the local count.
    """
    if max_tokens <= 0 or not 0 <= ep_rank < ep_size:
        raise ValueError(f"Invalid token cap {max_tokens} or EP rank {ep_rank}/{ep_size}")
    counts = tuple(int(n) for n in all_rank_num_tokens) if all_rank_num_tokens else (rows,)
    distributed = len(counts) > 1
    if distributed and len(counts) != ep_size:
        raise ValueError(f"Expected one token count per EP rank ({ep_size}), got {len(counts)}")
    local = counts[ep_rank if distributed else 0]
    if min(counts) < 0 or local > rows:
        raise ValueError(f"Invalid token counts {counts} for rank {ep_rank} with {rows} rows")
    largest = max(counts)
    chunks = max(1, (largest + max_tokens - 1) // max_tokens)
    if chunks == 1:
        return (FusedCommChunk(0, local, largest if distributed else None),)
    # The split places remainders first, so each chunk's size is monotone
    # in its rank's total. Splitting the largest rank gives all chunk maxima.
    q, r = divmod(local, chunks)
    max_q, max_r = divmod(largest, chunks)
    return tuple(
        FusedCommChunk(i * q + min(i, r), q + (i < r), max_q + (i < max_r) if distributed else None)
        for i in range(chunks)
    )


def token_buckets(max_num_tokens: int, sm: int, *, flash_decode: bool = False) -> list[int]:
    """Every rank builds the ladder in this order before the first launch."""
    full = int(max_num_tokens) if max_num_tokens > 0 else 4096
    rungs = BUCKET_RUNGS_RUBIN if sm == 107 else BUCKET_RUNGS_BLACKWELL
    if sm == 103 and flash_decode and full <= 4096:
        rungs = (64, 96, 128, 192, 256, 512, 1024)
    return [b for b in rungs if b < full] + [full]


def select_capacity(buckets: Sequence[int], max_rank_tokens: int | None) -> int:
    if max_rank_tokens is None or max_rank_tokens <= 0:
        return buckets[-1]
    for capacity in buckets:
        if max_rank_tokens <= capacity:
            return capacity
    raise RuntimeError(
        f"MegaMoE-CuteDSL: chunk max_tokens_per_rank={max_rank_tokens} exceeds "
        f"the top adaptive bucket {buckets[-1]} (per-rank cap = "
        "min(moe_max_num_tokens, max_num_tokens)). Raise moe_max_num_tokens or "
        "reduce the per-rank chunk."
    )


def _ep_group(mapping: Mapping) -> dist.ProcessGroup:
    from tensorrt_llm._torch.distributed.initialization import ensure_cutedsl_torch_distributed

    ensure_cutedsl_torch_distributed(mapping.moe_ep_size)
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("MegaMoE needs torch.distributed for the symmetric rendezvous")
    # The barrier-reset fence uses WORLD even when the mapping has its own group.
    if dist.get_world_size() != mapping.moe_ep_size:
        raise ValueError(f"MegaMoE needs WORLD={dist.get_world_size()} == EP={mapping.moe_ep_size}")
    try:
        group = mapping.moe_ep_group_pg
    except (NotImplementedError, AttributeError):
        group = dist.group.WORLD
    if group is None:
        group = dist.group.WORLD
    if group is None or dist.get_world_size(group) != mapping.moe_ep_size:
        raise ValueError("MegaMoE needs a process group spanning the EP ranks")
    if dist.get_rank(group) != mapping.moe_ep_rank:
        raise ValueError("MegaMoE process group rank must match moe_ep_rank")
    return group


class SymmWorkspace:
    """Layer-local views of the process group's shared providers, one per bucket.

    Resolve each kernel before rendezvous. Its descriptor sizes the allocation
    and is also used by warmup and forward. The process caches the providers.
    ``close`` drops only this layer's references, so other layers can still use them.
    """

    CHECKPOINT_BLOCKED_REASON = (
        "the MegaMoE symmetric workspace has no checkpoint protocol for "
        "the paired local barrier counters and peer signals"
    )

    def __init__(
        self,
        mapping: Mapping,
        *,
        problem: MegaMoeProblem,
        max_num_tokens: int,
        sm: int,
        bind_kernel: Callable[
            [MegaMoeProblem, int, bool], MegaMoeKernel
        ] = bind_cutedsl_megamoe_nvfp4,
    ) -> None:
        from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

        if not op.IS_MEGAMOE_OP_AVAILABLE:
            raise RuntimeError(
                f"MegaMoE CuTe DSL is unavailable: {op.MEGAMOE_OP_UNAVAILABLE_REASON}"
            )
        if sm not in (100, 103, 107):
            raise ValueError(f"Unsupported SM{sm} for CuTe DSL MegaMoE")
        if problem.combine_format not in SUPPORTED_COMBINE_FORMATS:
            raise ValueError(f"Unsupported MEGAMOE_COMBINE_FORMAT={problem.combine_format!r}")
        if (
            problem.world_size != mapping.moe_ep_size
            or problem.local_rank != mapping.moe_ep_rank
            or not 0 <= problem.local_rank < problem.world_size
            or problem.world_size <= 1
            or mapping.moe_tp_size != 1
            or mapping.moe_cluster_size != 1
        ):
            raise ValueError("MegaMoE symmetric memory requires EP-only experts across ranks")
        if not 0 < problem.top_k <= 16 or problem.local_experts <= 0:
            raise ValueError("MegaMoE requires local experts and top_k in [1, 16]")
        if (
            max_num_tokens <= 0
            or problem.hidden <= 0
            or problem.hidden % 32
            or problem.intermediate <= 0
            or problem.intermediate % 16
        ):
            raise ValueError(f"Invalid MegaMoE NVFP4 geometry {problem}, cap={max_num_tokens}")
        self.capacities = tuple(token_buckets(max_num_tokens, sm))
        self._index_dtype = torch.int32 if sm == 107 else torch.int64
        self._kernels = {
            capacity: bind_kernel(
                problem,
                capacity,
                sm == 107
                and problem.combine_format == "bf16"
                and op._sm107_use_in_kernel_fc2_reduce(capacity, problem.apply_topk_in_fc1),
            )
            for capacity in self.capacities
        }
        group = _ep_group(mapping)
        self._providers = op.get_megamoe_symm_providers(
            {
                cap: kernel.properties.shared_workspace_bytes
                for cap, kernel in self._kernels.items()
            },
            process_group=group,
            world_size=problem.world_size,
            rank=problem.local_rank,
            hidden_size=problem.hidden,
            num_topk=problem.top_k,
            output_dtype=torch.bfloat16,
            combine_format=problem.combine_format,
        )
        self._buckets: dict[tuple[int, bool], MegaMoeLaunchBucket] = {}
        self._weight_cache: dict = {}
        self._prime_key = (problem, self.capacities, bind_kernel)

    def checkpoint_blocked_reason(self) -> str | None:
        """The local barrier counters must stay in phase with the peer signals across wakeup."""
        return self.CHECKPOINT_BLOCKED_REASON if self._providers else None

    def select_bucket(self, max_rank_tokens: int | None) -> MegaMoeLaunchBucket:
        capacity = select_capacity(self.capacities, max_rank_tokens)
        key = (capacity, torch.is_inference_mode_enabled())
        bucket = self._buckets.get(key)
        if bucket is None:
            if not self._providers:
                raise RuntimeError("MegaMoE symmetric workspace is closed")
            provider = self._providers[capacity]
            regions = provider.get_regions()
            bufs = MegaMoeBuffers(
                activation=regions.activation,
                activation_sf=regions.activation_sf,
                topk_weights=regions.topk_weights,
                combine_output=regions.combine_output,
                shared_workspace=regions.shared_workspace,
                peer_offsets=regions.peer_offsets,
                topk_idx_local=torch.empty_like(regions.topk_weights, dtype=self._index_dtype),
            )
            bucket = MegaMoeLaunchBucket(
                self._kernels[capacity], bufs, self._weight_cache, provider.cute_views
            )
            self._buckets[key] = bucket
        return bucket

    def prime(self, live: MegaMoeLaunchBucket, weights: MegaMoECuteDslWeightView) -> None:
        """During tuning, launch every other rung once, with no valid routes."""
        primed = self._providers[self.capacities[-1]].primed_ladders
        if self._prime_key in primed:
            return
        for capacity in self.capacities:
            if capacity == live.kernel.capacity:
                continue
            bucket = self.select_bucket(capacity)
            bufs = bucket.bufs
            run_cutedsl_megamoe_nvfp4(
                bucket=bucket,
                x=bufs.activation[:0],
                x_sf=bufs.activation_sf[:0],
                topk_idx=bufs.topk_idx_local[:0],
                topk_weights=bufs.topk_weights[:0],
                weight_view=weights,
                num_tokens=0,
                apply_topk_in_fc1=bucket.kernel.problem.apply_topk_in_fc1,
            )
        primed.add(self._prime_key)

    def close(self) -> None:
        self._buckets.clear()
        self._weight_cache.clear()
        self._providers.clear()

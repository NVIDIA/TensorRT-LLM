# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The host-side decisions of this target's MegaMoE kernel changes, kept free of the CuTe DSL so they run on CPU.

* One-handshake routing exchange (`megamoe_comm.DepMetadataPushRouter`): taken only by a router whose layout the
  exchange's fixed per-source inbox slots and its one helper table can hold (`exchange_v2_decline`); any other
  router keeps the inherited two-handshake protocol.
* fc1 L2 prefetch (`megamoe_kernel.DepBlackwellMegaMoeKernel`): the byte spans the TMA-A warps prefetch
  (`l2_prefetch_plan`) and the kernel-name suffix that keys the compiled kernel on them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

# The exchange gives each destination one warp per source and one lane per local expert.
EXCHANGE_V2_MAX_EXPERTS_PER_RANK = 32
EXCHANGE_V2_MAX_WORLD_SIZE = 16

L2_PREFETCH_MODES = ("prefix", "perexpert")
# Prefetched bytes are rounded down to whole 4 KiB pages; chunks to 16 bytes (the bulk prefetch's granule).
_L2_PREFETCH_BYTE_GRANULE = 4096
_L2_PREFETCH_CHUNK_GRANULE = 16


def exchange_v2_decline(
    *,
    world_size: int,
    ranks_per_node: int,
    expert_count: int,
    expert_count_padded: int,
    router_data_cta_count: int,
    router_warps_per_cta: int,
    apply_topk_at_fc1: bool,
    fc1_activation_per_token_scale: bool,
    adaptive_route_experts: int,
) -> Optional[str]:
    """Why a router of this layout keeps the two-handshake protocol, or None when it runs the one-handshake exchange.

    The sender is one data CTA that holds every route in registers; each destination's helper table holds, per
    source, the expert counts, the ring offsets, the in-slot offsets and the slot total (3 * experts + 1 columns of
    the padded expert row); the receiver runs one warp per source; and the inbox records carry the route only (no
    FC1 top-k score, no per-token activation scale, no adaptive route)."""
    experts_per_rank = expert_count // world_size
    if ranks_per_node != world_size:
        return "the ranks span more than one NVLink domain"
    if router_data_cta_count != 1:
        return f"{router_data_cta_count} router data CTAs"
    if apply_topk_at_fc1:
        return "the top-k scores are applied at fc1"
    if fc1_activation_per_token_scale:
        return "the fc1 activation carries per-token scales"
    if adaptive_route_experts:
        return "the adaptive route maps the expert ids"
    if experts_per_rank > EXCHANGE_V2_MAX_EXPERTS_PER_RANK:
        return f"{experts_per_rank} experts per rank (at most {EXCHANGE_V2_MAX_EXPERTS_PER_RANK})"
    if expert_count_padded < 3 * experts_per_rank + 1:
        return f"the helper table's {expert_count_padded} columns hold no {3 * experts_per_rank + 1}-column row"
    if world_size > min(EXCHANGE_V2_MAX_WORLD_SIZE, router_warps_per_cta):
        return f"world size {world_size} (at most {min(EXCHANGE_V2_MAX_WORLD_SIZE, router_warps_per_cta)})"
    return None


@dataclass(frozen=True)
class L2PrefetchPlan:
    """The fc1 bytes the TMA-A warps prefetch: `groups` spans of `weight_chunks` weight chunks then
    `sf_chunks` scale-factor chunks, the spans `weight_stride` / `sf_stride` bytes apart."""

    chunk: int
    groups: int
    weight_chunks: int
    sf_chunks: int
    weight_stride: int
    sf_stride: int

    @property
    def items(self) -> int:
        return self.groups * (self.weight_chunks + self.sf_chunks)


def l2_prefetch_bytes(mib: int) -> int:
    """The prefetch budget of `mib` MiB, in whole pages."""
    return int(mib) * (1 << 20) // _L2_PREFETCH_BYTE_GRANULE * _L2_PREFETCH_BYTE_GRANULE


def l2_prefetch_chunk(chunk_bytes: int) -> int:
    return int(chunk_bytes) // _L2_PREFETCH_CHUNK_GRANULE * _L2_PREFETCH_CHUNK_GRANULE


def l2_prefetch_plan(
    *,
    local_experts: int,
    intermediate_gateup: int,
    hidden: int,
    budget_bytes: int,
    mode: str,
    chunk: int,
) -> L2PrefetchPlan:
    """The spans of `budget_bytes` of the local NVFP4 fc1 weights (two values per byte) and the proportional part
    of their swizzled scale factors (128-row tiles, 4-column groups of 16-element blocks), cut into whole `chunk`s.

    `prefix`: the first bytes of the whole weight and scale tensors. `perexpert`: the same budget split evenly,
    the first bytes of each local expert's weight and scales."""
    if mode not in L2_PREFETCH_MODES:
        raise ValueError(f"L2 prefetch mode must be one of {L2_PREFETCH_MODES}, got {mode!r}")
    if chunk <= 0 or chunk % _L2_PREFETCH_CHUNK_GRANULE:
        raise ValueError(f"L2 prefetch chunk must be a positive multiple of 16 bytes, got {chunk}")
    weight_per_expert = intermediate_gateup * hidden // 2
    sf_per_expert = (intermediate_gateup + 127) // 128 * 128 * (((hidden + 15) // 16 + 3) // 4 * 4)
    total_weight = local_experts * weight_per_expert
    budget = min(int(budget_bytes), total_weight)
    if mode == "perexpert":
        weight_span = budget // local_experts // chunk * chunk
        sf_span = sf_per_expert * weight_span // weight_per_expert // chunk * chunk
        return L2PrefetchPlan(
            chunk=chunk,
            groups=local_experts,
            weight_chunks=weight_span // chunk,
            sf_chunks=sf_span // chunk,
            weight_stride=weight_per_expert,
            sf_stride=sf_per_expert,
        )
    weight_span = budget // chunk * chunk
    sf_span = local_experts * sf_per_expert * weight_span // total_weight // chunk * chunk
    return L2PrefetchPlan(
        chunk=chunk,
        groups=1,
        weight_chunks=weight_span // chunk,
        sf_chunks=sf_span // chunk,
        weight_stride=0,
        sf_stride=0,
    )


def kernel_name_suffix(budget_bytes: int, mode: str, chunk: int, exchange_v2: bool) -> str:
    """The compiled-kernel name suffix of these choices (the base name keys every other construction knob)."""
    return f"_l2pf{int(budget_bytes)}_{mode}_c{int(chunk)}" + ("_xchgv2" if exchange_v2 else "")

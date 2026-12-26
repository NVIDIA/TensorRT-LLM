# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The host-side decisions of this ModelCore's MegaMoE kernel and backend, kept free of torch and the CuTe DSL so they
run on CPU.

* Routing exchange (`exchange_v2_decline`): the one-handshake exchange of `comm.DepMetadataPushRouter` is taken by
  a router whose layout the exchange's fixed per-source inbox slots and its one helper table can hold; any other
  router keeps the inherited two-handshake protocol. `receiver_source_rounds`: the receiver CTA gives each source a
  warp, and above `ROUTER_WARPS_PER_CTA` sources each warp serves its sources in turn.
* fc1 L2 prefetch (`l2_prefetch_plan`): the byte spans the TMA-A warps prefetch while the scheduler waits for the
  routing exchange.
* Launch-bucket ladder (`megamoe_rungs`): decode rungs every 16 rows up to 160 below the per-rank cap.
* Reserved SMs (`reserved_sms`, `reserved_clusters`): the decode buckets give up SMs of the persistent grid for the
  shared expert's GEMMs that run beside them on another stream.
* FC2 k-slices (`fc2_kslices`): FC1 tiles count themselves per FC2 k-tile, so an FC2 tile loads each k-tile once
  the FC1 tiles that write its columns are done instead of waiting for the whole token block.
* Kernel-name suffix (`kernel_name_suffix`): keys the compiled kernel on every choice above.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

#: The router's CTA width in warps (`_MetadataPushRouter.router_warps_per_cta`).
ROUTER_WARPS_PER_CTA = 16
#: The exchange gives each destination one lane per local expert in the sender's count store.
EXCHANGE_V2_MAX_EXPERTS_PER_RANK = 32
#: The widest EP world the one-handshake exchange serves, per deployment world size. The receiver's per-source table
#: pass keeps one lane per source, so 32 is the hard limit.
EXCHANGE_V2_MAX_WORLD: Dict[int, int] = {16: 16, 32: 32}
#: Bit 63 of an inbox word: set by the sender on every count and route it stores (never set in a count or a packed
#: `TokenSrcMetadata`, whose source rank is below 2^15), cleared by the receiver once it consumed the word.
EXCHANGE_LL_VALID = -(1 << 63)

#: fc1 weight L2 prefetch: the first 48 MiB of this rank's fc1 weights and the matching part of their scale factors,
#: issued as one prefix in 64 KiB bulk prefetches.
L2_PREFETCH_MIB = 48
L2_PREFETCH_MODE = "prefix"
L2_PREFETCH_CHUNK = 65536
L2_PREFETCH_MODES = ("prefix", "perexpert")
_L2_PREFETCH_BYTE_GRANULE = 4096
_L2_PREFETCH_CHUNK_GRANULE = 16

#: The MegaMoE bucket ladder on sm_100 / sm_103 (`TrtllmCutedslMegaMoeNvfp4Impl._resolve_maxt_buckets`).
STOCK_MEGAMOE_RUNGS: Tuple[int, ...] = (256, 1024, 4096)
#: Decode rungs: every 16 rows up to 160.
DECODE_RUNGS: Tuple[int, ...] = tuple(range(16, 161, 16))

#: SMs the persistent MegaMoE grid leaves free, as (row ceiling, SMs) tiers: a bucket of at most 32 rows per rank gives
#: up 24 SMs; larger buckets keep the full grid. Never more than half the grid.
RESERVE_SMS_TIERS: Tuple[Tuple[int, int], ...] = ((32, 24),)

#: End-of-kernel order of the epoch tail: every thread arrives on the cluster barrier, the counting warp counts its
#: CTA (and in the last CTA sends the arrivals) between that arrive and the wait, and the token-in transfer warps
#: arrive relaxed.
EPOCH_TAIL_SPLIT_BARRIER = 2

#: An FC2 tile polls its k-slice counters one warp lane per slice.
FC2_KSLICE_MAX = 32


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
    source, the expert counts, the ring offsets, the in-slot offsets and the slot total (3 * experts + 1 columns of the
    padded expert row); the receiver runs a warp per source (in turns above `router_warps_per_cta` sources); and the
    inbox records carry the route only (no FC1 top-k score, no per-token activation scale, no adaptive route)."""
    if world_size not in EXCHANGE_V2_MAX_WORLD:
        return f"world size {world_size} (the exchange serves {sorted(EXCHANGE_V2_MAX_WORLD)})"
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
    limit = max(router_warps_per_cta, EXCHANGE_V2_MAX_WORLD[world_size])
    if world_size > limit:
        return f"world size {world_size} (at most {limit})"
    return None


def receiver_source_rounds(
    world_size: int, router_warps_per_cta: int = ROUTER_WARPS_PER_CTA
) -> int:
    """The turns in which each receiver warp serves its sources: one source per warp per turn."""
    return -(-int(world_size) // int(router_warps_per_cta))


def receiver_round_source(
    warp_idx: int, source_round: int, router_warps_per_cta: int = ROUTER_WARPS_PER_CTA
) -> int:
    """The source rank a receiver warp serves in `source_round`: the warp itself, then one CTA width further per
    turn (the host model of `DepMetadataPushRouter._v2_round_source`)."""
    return int(warp_idx) + int(source_round) * int(router_warps_per_cta)


@dataclass(frozen=True)
class L2PrefetchPlan:
    """The fc1 bytes the TMA-A warps prefetch: `groups` spans of `weight_chunks` weight chunks then `sf_chunks`
    scale-factor chunks, the spans `weight_stride` / `sf_stride` bytes apart."""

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
    """The spans of `budget_bytes` of the local NVFP4 fc1 weights (two values per byte) and the proportional part of
    their swizzled scale factors (128-row tiles, 4-column groups of 16-element blocks), cut into whole `chunk`s.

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


def megamoe_rungs(per_rank_cap: int) -> Tuple[int, ...]:
    """The MegaMoE bucket ladder for a per-rank cap of `per_rank_cap` rows: the decode rungs and the stock rungs
    below the cap, and the cap. The ladder depends only on rank-identical limits, so every EP rank builds the same
    one (the kernel's cross-rank protocol needs that)."""
    full = int(per_rank_cap)
    if full <= 0:
        full = STOCK_MEGAMOE_RUNGS[-1]
    rungs = {r for r in (*DECODE_RUNGS, *STOCK_MEGAMOE_RUNGS) if r < full}
    rungs.add(full)
    return tuple(sorted(rungs))


def reserved_sms(
    max_tokens_per_rank: Optional[int], tiers: Tuple[Tuple[int, int], ...] = RESERVE_SMS_TIERS
) -> int:
    """The SMs a bucket of `max_tokens_per_rank` rows leaves free: the first tier whose row ceiling is at or above
    the bucket decides (a ceiling of 0 takes every count); 0 past every ceiling."""
    for max_rows, sms in tiers:
        if max_rows == 0 or (max_tokens_per_rank is not None and max_tokens_per_rank <= max_rows):
            return sms
    return 0


def reserved_clusters(
    cluster_size: int, max_clusters: int, max_tokens_per_rank: Optional[int]
) -> int:
    """Clusters of a `max_clusters` persistent grid given up at the bucket `max_tokens_per_rank`: its reserve
    rounded up to whole clusters, at most half the grid."""
    reserve = reserved_sms(max_tokens_per_rank)
    if reserve <= 0:
        return 0
    return min(-(-reserve // int(cluster_size)), int(max_clusters) // 2)


@dataclass(frozen=True)
class Fc2KSlices:
    """FC1-done counters per token block: one per FC2 k-tile (`count`), each complete once `tiles_per_slice` FC1
    tiles (the last one `tiles_last_slice`) have signalled."""

    count: int
    tiles_per_slice: int
    tiles_last_slice: int


def fc2_kslices(
    *,
    mma_tiler_mnk: Tuple[int, int, int],
    use_2cta_instrs: bool,
    cluster_m: int,
    intermediate_gateup: int,
    fc1_tile_columns: int,
) -> Fc2KSlices:
    """The FC2 k-slices of a tactic.

    An FC1 tile writes `fc1_tile_columns` intermediate columns starting at `tile_m_idx * fc1_tile_columns`, and FC2
    k-tile `s` reads columns `[s * K, (s + 1) * K)` with `K = mma_tiler_mnk[2]`. The slices need every FC1 tile
    inside one k-tile, every FC1 tile in bound (so each signals) and one warp lane per slice; the slices then count
    exactly the FC1 tiles of a token block (a CTA tile of `mma_tiler_mnk[0]` rows per CTA covers the gate and up
    halves of one FC1 tile). Raises `ValueError` for a tactic that does not meet them."""
    cta_tile_m = mma_tiler_mnk[0] // (2 if use_2cta_instrs else 1)
    k_tile = mma_tiler_mnk[2]
    intermediate = intermediate_gateup // 2
    if cta_tile_m // 2 != fc1_tile_columns:
        raise ValueError(
            f"FC1 tiles of {cta_tile_m // 2} columns, the epilogue writes {fc1_tile_columns}"
        )
    if k_tile % fc1_tile_columns:
        raise ValueError(
            f"FC2 k-tile {k_tile} is not a whole number of {fc1_tile_columns}-column FC1 tiles"
        )
    if intermediate % (fc1_tile_columns * cluster_m):
        raise ValueError(
            f"intermediate {intermediate} leaves out-of-bound FC1 tiles of a {cluster_m}-CTA cluster"
        )
    count = -(-intermediate // k_tile)
    if count > FC2_KSLICE_MAX:
        raise ValueError(f"{count} FC2 k-tiles, at most {FC2_KSLICE_MAX}")
    return Fc2KSlices(
        count=count,
        tiles_per_slice=k_tile // fc1_tile_columns,
        tiles_last_slice=(intermediate - (count - 1) * k_tile) // fc1_tile_columns,
    )


def kernel_name_suffix(
    *,
    exchange_v2: bool,
    epoch_tail: bool,
    fc2_kslice_count: int,
    l2_prefetch_bytes_: int,
    l2_prefetch_mode: str,
    l2_prefetch_chunk_: int,
    reserved_clusters_: int,
) -> str:
    """The compiled-kernel name suffix of these choices (the stock name keys every other construction knob)."""
    suffix = "_xchgv2ll1pub_rpdl" if exchange_v2 else ""
    if epoch_tail:
        suffix += f"_eptail_split{EPOCH_TAIL_SPLIT_BARRIER}_pre"
    if fc2_kslice_count:
        suffix += f"_fc2kslice{int(fc2_kslice_count)}"
    if l2_prefetch_bytes_ > 0:
        suffix += f"_l2pf{int(l2_prefetch_bytes_)}_{l2_prefetch_mode}_c{int(l2_prefetch_chunk_)}"
    if reserved_clusters_:
        suffix += f"_rsv{int(reserved_clusters_)}"
    return suffix


def expert_placement(
    world_size: int, layer_idx: int, num_experts: int
) -> Optional[Tuple[int, ...]]:
    """The slot -> expert order of MoE layer `layer_idx` at `world_size` expert-parallel ranks, or None (slot `e`
    holds expert `e`).

    The 16-rank deployment places each layer's experts by `placement_ep16.SLOT_EXPERT_ORDER`. The table names 16
    ranks, so the 32-rank deployment keeps the contiguous placement."""
    if world_size != 16:
        return None
    from . import placement_ep16

    if num_experts != placement_ep16.NUM_EXPERTS:
        raise ValueError(
            f"the 16-rank expert placement places {placement_ep16.NUM_EXPERTS} experts, the layer has {num_experts}"
        )
    order = placement_ep16.SLOT_EXPERT_ORDER.get(int(layer_idx))
    if order is None:
        return None
    if sorted(order) != list(range(num_experts)):
        raise ValueError(
            f"the expert placement of layer {layer_idx} is not a permutation of {num_experts} experts"
        )
    return tuple(order)


def slot_of_expert(order: Tuple[int, ...]) -> Tuple[int, ...]:
    """The inverse of a slot -> expert order: the slot that holds each expert."""
    slots = [0] * len(order)
    for slot, expert in enumerate(order):
        slots[expert] = slot
    return tuple(slots)

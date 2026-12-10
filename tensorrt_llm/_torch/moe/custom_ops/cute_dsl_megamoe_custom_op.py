# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CuteDSL MegaMoE NVFP4 custom op + TunableRunner.

Wraps the architecture-specific MegaMoE kernel (see
``tensorrt_llm/_torch/moe/kernels/cutedsl_megamoe/``) into the
standard TRT-LLM CuteDSL op pattern used by
``cute_dsl_custom_ops.py``:

* :class:`Sm100MegaMoENvfp4Runner` is the historically named
  architecture-dispatching :class:`TunableRunner` that
  owns the kernel compile cache, the candidate-tactic enumeration, and
  the per-launch ``cute.compile`` + invocation. Tactic representation
  is a tuple of JSON-friendly primitives so ``eval(repr(tactic))``
  round-trips (required by the autotuner cache).
* ``trtllm::cute_dsl_megamoe_nvfp4_blackwell`` is the historically named
  architecture-dispatching torch
  custom op that the ``MegaMoECuteDsl`` backend calls from
  ``run_moe``. ``tactic_autotune=True`` (opt-in, enabled via the
  ``MEGAMOE_TACTIC_AUTOTUNE=1`` env var read by the backend) runs
  ``AutoTuner.choose_one`` per call over the key's default and its region
  shortlist (BF16 combine); the default bypasses the AutoTuner and uses the
  heuristic-v2 tactic of the runner key (``_heuristic_megamoe_tactic``).

The backend never instantiates :class:`Sm100MegaMoENvfp4Runner`
directly; this mirrors how ``CuteDslFusedMoE`` only consumes
``torch.ops.trtllm.cute_dsl_nvfp4_*`` and never reaches into
``cute_dsl_custom_ops.py`` for its inner runners. Keeping the boundary
here lets us evolve the tactic enumeration / compile cache without
touching the MoE backend.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import functools
import math
import weakref
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

if TYPE_CHECKING:
    from contextvars import ContextVar, Token

import torch

from tensorrt_llm._torch.autotuner import (
    AutoTuner,
    ConstraintSpec,
    DistributedTuningStrategy,
    DynamicTensorSpec,
    OptimizationProfile,
    TunableRunner,
    TuningConfig,
)
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.utils import get_model_extra_attrs
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger
from tensorrt_llm.math_utils import ceil_div, pad_up

# Default tactics validated once when the runtime becomes available.
_PREVALIDATED_TACTICS: List[Tuple] = []

_NVFP4_BLOCK_SIZE = 16
_SF_PADDING_BLOCK = 128
_SUPPORTED_MMA_TILE_M = (128, 256)
_SUPPORTED_MMA_TILE_N = (64, 128, 256)


__all__ = [
    "IS_MEGAMOE_OP_AVAILABLE",
    "MEGAMOE_OP_UNAVAILABLE_REASON",
    "default_megamoe_tactic",
    "enumerate_megamoe_candidate_tactics",
    "megamoe_activation_sf_bytes_per_row",
    "megamoe_ladder",
    "megamoe_ladder_buckets",
    "megamoe_partial_fill_tokens",
    "validate_megamoe_tactic",
    "synthesize_profiling_topk",
    "synthesize_profiling_workload_topk",
]

# Set to ``True`` if every symbol the op registration needs imports
# cleanly. ``False`` keeps the op unregistered so callers fall back via
# the factory instead of crashing the whole ``custom_ops`` package
# import. ``IS_CUTLASS_DSL_AVAILABLE`` only probes ``cutlass.cute``;
# half-installed or older cutlass-dsl wheels can still expose
# ``cutlass.cute`` but miss ``cutlass.torch`` / ``cutlass._mlir`` /
# ``cute_nvgpu`` / the symm-memory adapter symbols this op needs.
IS_MEGAMOE_OP_AVAILABLE: bool = False
MEGAMOE_OP_UNAVAILABLE_REASON: Optional[str] = None

# (local_ws_ptr, shared_ws_ptr, world_size, protocol) keys whose in-kernel barrier
# (counter, signal) was fenced-reset. Module-global because the runner is
# rebuilt every op call; the fence must fire ONCE per key (see forward()).
_MEGAMOE_FENCED_KEYS: set = set()

# fkey -> (weakref(local UntypedStorage), weakref(shared UntypedStorage))
# recorded when the fence ran. Fence keys are RAW pointers, so a new
# allocation on a recycled VA (ABA) is only detectable via these storage refs
# (identity-stable, unlike the provider's throwaway per-call views).
_MEGAMOE_FENCED_KEY_WS_REFS: dict = {}


def _megamoe_prune_fenced_keys(dead_keys) -> None:
    """Drop ``dead_keys`` from ``_MEGAMOE_FENCED_KEYS`` and their recorded
    workspace storage weakrefs (single helper so the two cannot drift)."""
    _MEGAMOE_FENCED_KEYS.difference_update(dead_keys)
    for _key in dead_keys:
        _MEGAMOE_FENCED_KEY_WS_REFS.pop(_key, None)


def _megamoe_fence_key(
    kernel: Any, local_workspace: torch.Tensor, shared_workspace: torch.Tensor, world_size: int
) -> Tuple[int, int, int, str]:
    """The key a (local, shared) workspace pairing of ``kernel`` is fenced under: raw pointers, so
    "already fenced" also requires the storages to be alive (``_megamoe_fence_key_live``)."""
    return (
        int(local_workspace.data_ptr()),
        int(shared_workspace.data_ptr()),
        int(world_size),
        _megamoe_barrier_reset_slices(kernel)[4],
    )


def _megamoe_fence_key_live(fkey: Tuple[int, int, int, str]) -> bool:
    """True iff ``fkey`` was fenced AND both recorded workspace storages are
    still alive.

    A dead weakref means this pointer is a NEW allocation on a recycled VA:
    skipping its fence would pair a virgin barrier side with the other side's
    persisted phase (dispatch barrier spins forever). A new workspace
    re-fences on EVERY rank (dead-ref prune or plain set miss), so the
    collective fence cannot desync. Host-only; capture-safe.
    """
    if fkey not in _MEGAMOE_FENCED_KEYS:
        return False
    refs = _MEGAMOE_FENCED_KEY_WS_REFS.get(fkey)
    if refs is not None and refs[0]() is not None and refs[1]() is not None:
        return True
    _megamoe_prune_fenced_keys({fkey})
    return False


# Shared-workspace pointers whose pairings were replayed under CUDA-graph
# capture. A LATER eager fence must never zero such a shared side: captured
# pairings cannot re-fence -> phase-decoupled barrier -> silent all-rank hang.
_MEGAMOE_CAPTURED_SHARED_PTRS: set = set()

# True once ANY MegaMoE launch was captured into a CUDA graph. Before that
# the whole local-workspace cache is safely evictable; afterwards only
# tuning-latched entries may go. See ``release_megamoe_profiling_scratch``.
_MEGAMOE_GRAPH_CAPTURE_SEEN: bool = False


# ---------------------------------------------------------------------------
# Tactic representation (v7: 13-tuple perf knobs)
# ---------------------------------------------------------------------------
#
# A tactic is a tuple of JSON-friendly primitives (lists / ints / bools /
# strings / nested tuples) so it round-trips through ``json.dumps`` *and*
# ``eval(repr(tactic))`` (required by ``TunableRunner`` cache serialization).
# Order matches the kernel constructor kwargs.
#
#   (mma_tiler_mnk,       # list[int] of length 3 (M decides use_2cta)
#    cluster_shape_mnk,   # preferred list[int] of length 3
#    fallback_cluster,    # optional fallback list[int] of length 3
#    schedule_policy,     # ("grouped" | "phase_interleave", optional hint) or, for the
#                         # SM107 generation-phase kernel only, ("decode", optional FC1 lead >= 0)
#    work_id_mode,        # "grid_stride" | "atomic_counter"
#    token_back_mode,     # "epi_warps" | "standalone_warps" | "reuse_dispatch_warps"
#                         # | "hybrid_warps" (combine_dedup only)
#    use_bulk_fc2_store,  # bool (epi -> peer UBLK; non-epi -> local TMA)
#    fc2_tma_stages,      # optional staged-bulk depth
#    flag_batch,          # int >= 1 (standalone_warps without dedup requires == 1)
#    epi_flag_batch,      # (int, int) fc1/fc2 done-counter publish batch
#    token_back_ready_granularity,  # "expert" | "token_tile"
#    combine_dedup,       # bool: one reduced FC2 row per destination rank
#                         # (generic kernels only; never an SM107 gen-phase bucket)
#    epilogue_warpgroups) # 1 | 2: epilogue warpgroups sharing each accumulator tile
#                         # (2: SM107 generic kernel, epi_warps bulk FC2, no dedup)
#
# Derived / out-of-tuple:
#   use_2cta_instrs      = (mma_tiler_mnk[0] == 256), derived in _build_kernel.
#   in_kernel_fc2_reduce -- functional config in runner unique_id, NOT a perf knob.
#
# Tuple wrapping makes the tactic hashable, which AutoTuner needs for the
# tactics cache.

_TACTIC_LEN = 13
_TACTIC_LEN_V6 = 12
_TACTIC_LEN_V5 = 11
_TACTIC_LEN_V4 = 10
_LEGACY_TACTIC_LEN = 8
# SM versions whose load-balanced (helper-bearing) tactic candidates also come with atomic-counter
# work ids; measured on SM103, and SM100 runs the same kernel. SM107 needs no twins: its
# load-balanced candidates already include atomic-counter bases at every token bucket
# (_expand_megamoe_ready_tactics).
_ATOMIC_COUNTER_TWIN_SM_VERSIONS = (100, 103)
_DEFAULT_TOKEN_BACK_READY_GRANULARITY = "expert"  # nosec B105 -- scheduler mode name, not a credential
_TOKEN_BACK_READY_GRANULARITIES = ("expert", "token_tile")

# Kernel-side ceiling: ``flag_batch`` is hard-checked ``[1, 32]`` and
# ``epi_flag_batch`` entries are SILENTLY clamped to ``[1, 32]``; reject > 32
# here so a hand-supplied tactic fails fast instead of silently running at 32.
_FLAG_BATCH_MAX = 32


_AUTOTUNE_PL_SEED = 0xA107


def _autotune_pl_alpha(helper_expert_count: int = 0) -> float:
    """Use the balanced-rank power-law workload only for load-balanced tuning.

    The exponent sets how uneven a rank's slots are: after balancing, a rank still holds a
    few large slots (a hot expert's share), and 1.5 puts about 40% of a rank's rows in its
    heaviest slot, as skewed layers do; 0.8 puts about 15% there.
    """
    return 1.5 if helper_expert_count > 0 else 0.0


def synthesize_profiling_topk(
    *,
    num_tokens: int,
    num_topk: int,
    num_experts_per_rank: int,
    world_size: int,
    alpha: float,
    device: torch.device,
    source_rank: int = 0,
) -> torch.Tensor:
    """Build physical routes with equal rank totals and ascending local load.

    Every source rank has T tokens and T*K routes. Rotating the destination
    round-robin by source_rank*T*K makes the aggregate receive count exactly
    T*K on every destination, including small buckets where EP does not
    divide T*K. A single source's destination totals differ by at most one.

    Within each destination, sample with weights (E, ..., 1)**(-alpha).
    Sampling is without replacement only within a token and destination;
    equal local expert IDs on different ranks are distinct physical experts.
    Relabel by each destination's realized counts so its expert load is
    non-decreasing, including after summing all source ranks. Integer counts
    fluctuate around the power-law weights; rank totals are exact.

    alpha=0 retains the OFF uniform round-robin byte for byte. This helper
    runs only during profiling setup, outside candidate timing.
    """
    tokens, topk = int(num_tokens), int(num_topk)
    experts, ranks = int(num_experts_per_rank), int(world_size)
    if tokens < 0 or experts <= 0 or ranks <= 0 or not 0 < topk <= experts * ranks:
        raise ValueError("Invalid MegaMoE profiling route dimensions")
    if not 0 <= source_rank < ranks or not math.isfinite(alpha) or alpha < 0:
        raise ValueError("Invalid MegaMoE profiling source rank or exponent")
    flat = torch.arange(tokens * topk, dtype=torch.long, device=device)
    if alpha == 0:
        return (flat % (experts * ranks)).view(tokens, topk)
    destination = ((flat + source_rank * tokens * topk) % ranks).view(tokens, topk)
    local_draws = (topk + ranks - 1) // ranks
    log_weights = -alpha * torch.arange(experts, 0, -1, dtype=torch.float32, device=device).log()
    generator = torch.Generator(device=device)
    generator.manual_seed(_AUTOTUNE_PL_SEED)
    noise = torch.rand((tokens, ranks, experts), generator=generator, device=device).clamp_(
        min=torch.finfo(torch.float32).tiny
    )
    gumbel = -torch.log(-torch.log(noise))
    candidates = torch.topk(log_weights + gumbel, local_draws, dim=-1).indices
    local = candidates[
        torch.arange(tokens, device=device).unsqueeze(1),
        destination,
        torch.arange(topk, device=device) // ranks,
    ]
    counts = torch.bincount(
        (destination * experts + local).reshape(-1), minlength=ranks * experts
    ).view(ranks, experts)
    order = torch.argsort(counts, dim=1, stable=True)
    relabel = torch.empty_like(order)
    relabel.scatter_(1, order, torch.arange(experts, device=device).expand(ranks, experts))
    return destination * experts + relabel[destination, local]


# Capacity buckets of a MegaMoE launch ladder below its top, which is the per-rank token cap
# (``megamoe_ladder``). SM107 caps of at least 32768 (the cap it was measured with) also get a 16384
# prefill rung, so that launches of 4097-16384 tokens per rank run a kernel sized for them instead of
# the cap's. ``plan_megamoe_ladder`` drops a rung whose launches would grow the shared tmp buffer.
_MEGAMOE_SM107_LADDER_BUCKETS = (32, 64, 128, 192, 256, 384, 512, 1024, 4096, 16384)
_MEGAMOE_LADDER_BUCKETS = (256, 1024, 4096)
_MEGAMOE_SM107_PREFILL_RUNG = 16384
_MEGAMOE_SM107_PREFILL_RUNG_MIN_CAP = 32768


def megamoe_ladder_buckets(sm_version: int) -> Tuple[int, ...]:
    """The fixed capacity buckets of the launch ladder; every bucket below the top is one of them."""
    return _MEGAMOE_SM107_LADDER_BUCKETS if sm_version == 107 else _MEGAMOE_LADDER_BUCKETS


def megamoe_ladder(sm_version: int, max_tokens_per_rank: int) -> List[int]:
    """The launch ladder of a per-rank token cap (4096 if not positive): the architecture's fixed
    buckets below the cap, then the cap; the SM107 16384 prefill rung only below caps of at least
    32768. A pure function of rank-identical inputs, so every EP rank has the same ladder."""
    cap = int(max_tokens_per_rank)
    if cap <= 0:
        cap = 4096
    rungs = [
        bucket
        for bucket in megamoe_ladder_buckets(sm_version)
        if bucket < cap
        and (bucket != _MEGAMOE_SM107_PREFILL_RUNG or cap >= _MEGAMOE_SM107_PREFILL_RUNG_MIN_CAP)
    ]
    return rungs + [cap]


def megamoe_partial_fill_tokens(sm_version: int, capacity: int) -> int:
    """Per-rank tokens of the partial-fill profiling workload: the middle of the live window
    (previous bucket, ``capacity``] of launches at this capacity."""
    lowest = max(megamoe_ladder(sm_version, capacity)[:-1], default=0) + 1
    return max(lowest, (lowest + int(capacity)) // 2)


# The workloads each candidate tactic of a helper-free runner is timed on: every rank full, every
# rank at the partial fill, and every rank full with this share of each rank's routes sent to
# destination rank 0 on top of an even split.
MEGAMOE_PROFILING_WORKLOADS = ("bal_full", "bal_partial", "recv_hotspot")
_MEGAMOE_RECEIVER_HOTSPOT_SHARE = 0.75


def _largest_remainder_split(total: int, weights: Sequence[float]) -> List[int]:
    """Split ``total`` units over ``weights`` by largest remainder, ties to the lower index."""
    n = len(weights)
    if n == 0:
        return []
    total = int(total)
    if total <= 0:
        return [0] * n
    weight_sum = sum(weights)
    if weight_sum <= 0.0:
        out = [total // n] * n
        for i in range(total - (total // n) * n):
            out[i] += 1
        return out
    raw = [total * (w / weight_sum) for w in weights]
    floors = [int(x) for x in raw]
    remainders = sorted(
        ((raw[i] - floors[i], -i) for i in range(n)), key=lambda p: p[0], reverse=True
    )
    for k in range(total - sum(floors)):
        floors[-remainders[k % n][1]] += 1
    return floors


def synthesize_profiling_workload_topk(
    *,
    num_tokens: int,
    rows: int,
    num_topk: int,
    num_experts_per_rank: int,
    world_size: int,
    source_rank: int,
    hotspot_share: float,
    device: torch.device,
) -> torch.Tensor:
    """Routes of one source rank under a planned all-to-all: ``rows`` x top-k physical expert
    ids, -1 past ``num_tokens``.

    Every rank sends ``num_tokens`` x top-k routes. A rank's routes go to the destination ranks
    evenly (``hotspot_share`` 0) or in proportion to ``(1 - h) / EP`` each plus ``h`` more to
    rank 0, and every destination spreads what it receives evenly over its experts. Counts are
    split by largest remainder (ties to the lower index), and each source takes its share of a
    destination's experts after the lower source ranks, so all sources' routes add up to the
    plan exactly. The plan depends only on the arguments other than ``source_rank``, so it is
    the same on every rank. Routes are laid out column-major (slot j of token t is route
    j * num_tokens + t), which keeps a token's experts distinct unless one source sends an
    expert more than ``num_tokens`` routes; such an infeasible plan gives a repeated slot the
    next expert of its destination rank the token does not use.
    """
    tokens, topk = int(num_tokens), int(num_topk)
    experts, ranks = int(num_experts_per_rank), int(world_size)
    if (
        not 0 <= tokens <= int(rows)
        or experts <= 0
        or ranks <= 0
        or not 0 < topk <= experts * ranks
    ):
        raise ValueError("Invalid MegaMoE profiling route dimensions")
    if not 0 <= source_rank < ranks or not 0.0 <= hotspot_share <= 1.0:
        raise ValueError("Invalid MegaMoE profiling source rank or hotspot share")
    routes = torch.full((int(rows), topk), -1, dtype=torch.long)
    if tokens == 0:
        return routes.to(device)
    if hotspot_share == 0.0:
        weights = [1.0] * ranks
    else:
        weights = [(1.0 - hotspot_share) / ranks] * ranks
        weights[0] += hotspot_share
    # Every source sends the same row, so a destination receives EP times its cell.
    row = _largest_remainder_split(tokens * topk, weights)
    shares: Dict[Tuple[int, Tuple[int, ...]], List[int]] = {}
    counts = []
    for cell in row:
        histogram = tuple(_largest_remainder_split(cell * ranks, [1.0] * experts))
        share = shares.get((cell, histogram))
        if share is None:
            remaining = [float(v) for v in histogram]
            for _ in range(source_rank):
                taken = _largest_remainder_split(cell, remaining)
                remaining = [r - t for r, t in zip(remaining, taken)]
            share = shares[(cell, histogram)] = _largest_remainder_split(cell, remaining)
        counts.extend(share)
    flat = torch.repeat_interleave(torch.arange(ranks * experts), torch.tensor(counts))
    live = flat.view(topk, tokens).t().contiguous()
    ordered = live.sort(dim=1).values
    if bool((ordered[:, 1:] == ordered[:, :-1]).any()):
        for t in range(tokens):
            used = set()
            for j in range(topk):
                expert = int(live[t, j])
                if expert in used:
                    first = expert - expert % experts
                    same_rank = [first + (expert - first + i) % experts for i in range(1, experts)]
                    any_rank = [(expert + i) % (ranks * experts) for i in range(1, ranks * experts)]
                    expert = next(e for e in same_rank + any_rank if e not in used)
                    live[t, j] = expert
                used.add(expert)
    routes[:tokens] = live
    return routes.to(device)


def _token_back_ready_granularity_choices(*, load_balance: bool = False) -> tuple[str, ...]:
    """Compare both readiness modes only for load-balanced tuning."""
    return _TOKEN_BACK_READY_GRANULARITIES if load_balance else ("expert",)


MEGAMOE_TUNING_OP_PREFIX = "trtllm::cute_dsl_megamoe_nvfp4_blackwell"
MEGAMOE_ALLOW_UNTUNED_PARENT_GRAPH_ATTR = "megamoe_allow_untuned_parent_graph"


@functools.cache
def _megamoe_tuning_op_name(helper_expert_count: int) -> str:
    """Separate timing caches without changing the registered op or kernel ABI.

    Every launch that may tune asks for it, so each name is built once.
    """
    base = MEGAMOE_TUNING_OP_PREFIX
    load_balance = helper_expert_count > 0
    alpha = _autotune_pl_alpha(helper_expert_count)
    granularities = _token_back_ready_granularity_choices(load_balance=load_balance)
    # profile_v4: tactics scored on each profiling workload timed with its own inputs, the ranks lined
    # up before each timed loop. Entries under another tag are never replayed.
    if not load_balance and alpha == 0 and granularities == ("expert",):
        # Helper-free runners score tactics on several workloads, relative to the default.
        return f"{base}:profile_v4:workloads={','.join(MEGAMOE_PROFILING_WORKLOADS)}"
    return (
        f"{base}:profile_v4:load_balance={int(load_balance)}:alpha={alpha!r}"
        f":ready={','.join(granularities)}"
    )


@functools.lru_cache(maxsize=32)
def _parse_precomputed_tactic(tactic: str) -> Tuple:
    return ast.literal_eval(tactic)


def _unpack_tactic(tactic: Tuple) -> Tuple:
    """Return the canonical 13 fields, accepting the v6 12-, v5 11-, v4 10- and v3 8-tuples.

    Legacy tactics map ``static`` to grid-stride work IDs and preserve their
    grouped scheduling hint. Their single-stage bulk store is represented
    explicitly so old autotuner cache entries keep identical code generation.
    Pre-v5 tactics take ``token_back_ready_granularity="expert"`` -- the only
    value this op compiled before the field entered the tuple, so a cache
    written by an older build keeps its exact meaning. Pre-v6 tactics take
    ``combine_dedup=False`` and pre-v7 tactics ``epilogue_warpgroups=1`` for
    the same reason.
    Validation remains centralized in :func:`validate_megamoe_tactic`.
    """
    token_back_ready_granularity = _DEFAULT_TOKEN_BACK_READY_GRANULARITY
    combine_dedup = False
    epilogue_warpgroups = 1
    if len(tactic) == _LEGACY_TACTIC_LEN:
        (
            mma_tiler,
            cluster_shape,
            group_hint,
            load_balance_mode,
            token_back_mode,
            use_bulk_fc2_store,
            flag_batch,
            epi_flag_batch,
        ) = tactic
        fallback_cluster_shape = None
        schedule_policy = ("grouped", group_hint)
        if load_balance_mode == "atomic_counter":
            work_id_mode = "atomic_counter"
        elif load_balance_mode == "static":
            work_id_mode = "grid_stride"
        else:
            raise ValueError(
                "Legacy load_balance_mode must be 'static' or "
                f"'atomic_counter', got {load_balance_mode!r}."
            )
        fc2_tma_stages = 1 if use_bulk_fc2_store else None
    elif len(tactic) == _TACTIC_LEN_V4:
        (
            mma_tiler,
            cluster_shape,
            fallback_cluster_shape,
            schedule_policy,
            work_id_mode,
            token_back_mode,
            use_bulk_fc2_store,
            fc2_tma_stages,
            flag_batch,
            epi_flag_batch,
        ) = tactic
    else:
        (
            mma_tiler,
            cluster_shape,
            fallback_cluster_shape,
            schedule_policy,
            work_id_mode,
            token_back_mode,
            use_bulk_fc2_store,
            fc2_tma_stages,
            flag_batch,
            epi_flag_batch,
            token_back_ready_granularity,
        ) = tactic[:_TACTIC_LEN_V5]
        if len(tactic) >= _TACTIC_LEN_V6:
            combine_dedup = tactic[_TACTIC_LEN_V5]
        if len(tactic) == _TACTIC_LEN:
            epilogue_warpgroups = tactic[_TACTIC_LEN_V6]

    return (
        mma_tiler,
        cluster_shape,
        fallback_cluster_shape,
        schedule_policy,
        work_id_mode,
        token_back_mode,
        use_bulk_fc2_store,
        fc2_tma_stages,
        flag_batch,
        epi_flag_batch,
        token_back_ready_granularity,
        combine_dedup,
        epilogue_warpgroups,
    )


def _comparable_megamoe_tactic(tactic: Tuple) -> Tuple:
    """The canonical fields of ``tactic`` with lists as tuples, so that tactics
    written either way (tables, enumeration, a loaded cache) compare equal."""
    return tuple(
        tuple(field) if isinstance(field, list) else field for field in _unpack_tactic(tactic)
    )


# Reuse default tactic objects so validation can be memoized by identity.
# These shared constants must not be mutated. Value-only memoization could
# conflate bool with int and bypass tactic type checks.
_DEFAULT_TACTIC_DECODE: Tuple = (
    [256, 128, 256],
    [2, 1, 1],
    512,
    "static",
    "epi_warps",
    True,
    1,
    (1, 1),
)
_DEFAULT_TACTIC_MID: Tuple = (
    [256, 256, 256],
    [2, 1, 1],
    512,
    "static",
    "epi_warps",
    True,
    4,
    (1, 1),
)
_DEFAULT_TACTIC_PREFILL_STATIC: Tuple = (
    [256, 256, 256],
    [2, 1, 1],
    512,
    "static",
    "reuse_dispatch_warps",
    False,
    8,
    (2, 4),
)
_DEFAULT_TACTIC_PREFILL_ATOMIC: Tuple = (
    [256, 256, 256],
    [2, 1, 1],
    512,
    "atomic_counter",
    "reuse_dispatch_warps",
    False,
    8,
    (2, 4),
)


def default_megamoe_tactic(num_tokens: int) -> Tuple:
    """Deterministic token-bucket fallback for keys without a heuristic-v2
    tactic; never profiled by the autotuner."""
    if num_tokens <= 1024:
        # Deterministic fallback for the smallest token bucket.
        return (
            [256, 128, 256],
            [2, 1, 1],
            None,
            ("grouped", 512),
            "grid_stride",
            "epi_warps",
            True,
            1,
            1,
            (1, 1),
            _DEFAULT_TOKEN_BACK_READY_GRANULARITY,
            False,
            1,
        )
    if num_tokens <= 8192:
        return (
            [256, 256, 256],
            [2, 1, 1],
            None,
            ("grouped", 512),
            "grid_stride",
            "epi_warps",
            True,
            1,
            4,
            (1, 1),
            _DEFAULT_TOKEN_BACK_READY_GRANULARITY,
            False,
            1,
        )
    # Use the atomic work distributor for the upper token bucket.
    return (
        [256, 256, 256],
        [2, 1, 1],
        None,
        ("grouped", 512),
        "atomic_counter" if num_tokens >= 16384 else "grid_stride",
        "reuse_dispatch_warps",
        False,
        None,
        8,
        (2, 4),
        _DEFAULT_TOKEN_BACK_READY_GRANULARITY,
        False,
        1,
    )


# Default tactics for the BF16 combine, keyed on rank-invariant features of the runner key (heuristic
# v2). Each region's entry is the tactic with the best worst-case regret, against the best tactic,
# over the region's measured runner keys on SM107, SM100 and SM103. Rows per rank is
# max_tokens_per_rank x top-k, so a key's tactic never depends on live tokens or routing, and every EP
# rank selects the same one.
# SM107 prefill (generic kernel). Top-k applied before the FC1 quantization: combine dedup with the
# standalone token-back warps.
_SM107_PREFILL_COMBINE_DEDUP_TACTIC: Tuple = (
    [256, 256, 256],
    [4, 1, 1],
    [2, 1, 1],
    ("phase_interleave", None),
    "atomic_counter",
    "standalone_warps",
    True,
    1,
    1,
    (1, 1),
    _DEFAULT_TOKEN_BACK_READY_GRANULARITY,
    True,
    1,
)
# Dedup holds world_size combine rows per token instead of top-k, so the shared workspace grows with the
# world size. Up to this world size every top-k-at-FC1 prefill key may take it; past it only the
# allowlisted shapes of _SM107_COMBINE_DEDUP_WIDE_EP_SHAPES do.
_MEGAMOE_COMBINE_DEDUP_MAX_WORLD_SIZE = 8
_SM107_PREFILL_TACTIC: Tuple = (
    [256, 256, 256],
    [4, 1, 1],
    [2, 1, 1],
    ("phase_interleave", 3),
    "atomic_counter",
    "epi_warps",
    True,
    2,
    1,
    (1, 1),
    _DEFAULT_TOKEN_BACK_READY_GRANULARITY,
    False,
    1,
)
# Above this many rows per rank the epilogue drains with two warpgroups.
_SM107_PREFILL_TWO_WARPGROUP_MIN_ROWS_PER_RANK = 49152
_SM107_PREFILL_TWO_WARPGROUP_TACTIC: Tuple = (
    [256, 256, 256],
    [4, 1, 1],
    [2, 1, 1],
    ("phase_interleave", 4),
    "atomic_counter",
    "epi_warps",
    True,
    2,
    1,
    (1, 4),
    _DEFAULT_TOKEN_BACK_READY_GRANULARITY,
    False,
    2,
)
# SM100 and SM103: one tactic at every bucket.
_BLACKWELL_TACTIC: Tuple = (
    [256, 256, 256],
    [4, 1, 1],
    [2, 1, 1],
    ("phase_interleave", None),
    "atomic_counter",
    "epi_warps",
    True,
    1,
    1,
    (1, 1),
    _DEFAULT_TOKEN_BACK_READY_GRANULARITY,
    False,
    1,
)
# The grouped schedule SM103 DeepSeek-V4.1-Flash keeps at small rungs (``_SM103_SHAPE_TACTICS``).
_SM103_GROUPED_SMALL_RUNG_TACTIC: Tuple = (
    [256, 128, 256],
    [4, 1, 1],
    [2, 1, 1],
    ("grouped", 512),
    "atomic_counter",
    "epi_warps",
    True,
    2,
    1,
    (1, 4),
)
# Autotune shortlists per region, offered with the key's default: at most one more compile per member
# and within 2% of the best measured tactic on every measured key of the region.
_SM107_PREFILL_SHORTLIST: Tuple[Tuple, ...] = (
    (
        [256, 256, 256],
        [4, 1, 1],
        None,
        ("phase_interleave", None),
        "atomic_counter",
        "epi_warps",
        True,
        1,
        1,
        (1, 4),
        _DEFAULT_TOKEN_BACK_READY_GRANULARITY,
        False,
        1,
    ),
    (
        [256, 256, 256],
        [2, 1, 1],
        None,
        ("grouped", 512),
        "grid_stride",
        "standalone_warps",
        False,
        None,
        1,
        (2, 4),
        _DEFAULT_TOKEN_BACK_READY_GRANULARITY,
        False,
        1,
    ),
)
# Up to this many rows per rank the gen-phase shortlist offers decode tactics only
# (_SM107_GENPHASE_DECODE_SHORTLIST): no phase or grouped tactic wins a measured key there.
_SM107_GENPHASE_DECODE_ONLY_MAX_ROWS_PER_RANK = 6144
_SM107_GENPHASE_SHORTLIST: Tuple[Tuple, ...] = (
    (
        [256, 128, 256],
        [4, 1, 1],
        None,
        ("decode", 14),
        "atomic_counter",
        "epi_warps",
        True,
        1,
        1,
        (2, 4),
        _DEFAULT_TOKEN_BACK_READY_GRANULARITY,
        False,
        1,
    ),
    (
        [256, 256, 256],
        [4, 1, 1],
        [2, 1, 1],
        ("phase_interleave", 4),
        "atomic_counter",
        "epi_warps",
        True,
        1,
        1,
        (2, 4),
        _DEFAULT_TOKEN_BACK_READY_GRANULARITY,
        False,
        1,
    ),
)
# The last two members dedup the combine: _megamoe_shortlist_for_key offers them only to the keys of
# _blackwell_combine_dedup_allowed. get_valid_tactics drops a member the op refuses for the key: a
# dedup member under the fused shared expert, and a phase hint of 3 where the shape needs at least 4
# (e.g. 896 experts, top-16).
_BLACKWELL_SHORTLIST: Tuple[Tuple, ...] = (
    (
        [256, 256, 256],
        [4, 1, 1],
        [2, 1, 1],
        ("phase_interleave", 3),
        "atomic_counter",
        "epi_warps",
        True,
        1,
        1,
        (2, 4),
        _DEFAULT_TOKEN_BACK_READY_GRANULARITY,
        False,
        1,
    ),
    (
        [256, 128, 256],
        [4, 1, 1],
        [2, 1, 1],
        ("phase_interleave", 4),
        "atomic_counter",
        "epi_warps",
        True,
        2,
        1,
        (1, 4),
        _DEFAULT_TOKEN_BACK_READY_GRANULARITY,
        False,
        1,
    ),
    (
        [256, 256, 128],
        [4, 1, 1],
        [2, 1, 1],
        ("phase_interleave", 3),
        "atomic_counter",
        "epi_warps",
        True,
        1,
        1,
        (1, 1),
        _DEFAULT_TOKEN_BACK_READY_GRANULARITY,
        False,
        1,
    ),
    (
        [256, 256, 256],
        [4, 1, 1],
        [2, 1, 1],
        ("phase_interleave", 3),
        "atomic_counter",
        "standalone_warps",
        True,
        1,
        2,
        (1, 1),
        _DEFAULT_TOKEN_BACK_READY_GRANULARITY,
        True,
        1,
    ),
    (
        [256, 256, 256],
        [4, 1, 1],
        [2, 1, 1],
        ("phase_interleave", 3),
        "atomic_counter",
        "standalone_warps",
        True,
        1,
        1,
        (2, 4),
        _DEFAULT_TOKEN_BACK_READY_GRANULARITY,
        True,
        1,
    ),
)

# The evict-first L2 hint on the expert-weight TMA loads pays while each weight tile is streamed
# about once: through a mean of 96 received rows per expert (DEP32 at 192 tokens per rank), within
# one 128-row token tile; with more rows, hot experts re-read their weights across token tiles.
_WEIGHT_EVICT_FIRST_MAX_ROWS_PER_EXPERT = 96
# With skewed routing, hot experts span several token tiles before the per-expert mean reaches it.
_WEIGHT_EVICT_FIRST_MAX_ROWS_PER_RANK = 3072  # 3K received rows


def _megamoe_weight_evict_first(
    sm_version: int, max_tokens_per_rank: int, num_topk: int, num_experts_per_rank: int
) -> bool:
    """Whether the expert-weight TMA loads of this bucket take the evict-first L2 hint."""
    received_rows = max_tokens_per_rank * num_topk
    return (
        sm_version == 103
        and received_rows <= _WEIGHT_EVICT_FIRST_MAX_ROWS_PER_EXPERT * num_experts_per_rank
        and received_rows <= _WEIGHT_EVICT_FIRST_MAX_ROWS_PER_RANK
    )


# ---------------------------------------------------------------------------
# Curated tuning space with staged-store and mixed-CGA candidates, filtered through
# ``validate_megamoe_tactic``. MUST be identical on every EP rank: the COLLECTIVE
# tuning sweep runs the candidate list in lockstep across ranks, so there is
# deliberately NO runtime knob selecting a different space.
# ---------------------------------------------------------------------------

# Baseline token_back_mode -> store choice. Local-TMA variants are added as a
# small curated set below instead of doubling the full baseline cross-product.
_TOKEN_BACK_STORE_BINDING: dict = {
    "epi_warps": True,
    "reuse_dispatch_warps": False,
    "standalone_warps": False,
}

# (mma_tiler_mnk, cluster_shape_mnk) geometries. use_2cta is derived (M==256).
# N64, M128/1-CTA and cluster_m4 never won a bucket upstream.
_GEOMETRIES: Tuple[Tuple[Tuple[int, int, int], Tuple[int, int, int]], ...] = (
    ((256, 256, 256), (2, 1, 1)),
    ((256, 128, 256), (2, 1, 1)),
)

# token_back modes scanned (standalone_warps dropped: never a sole winner).
_TOKEN_BACK_MODES: Tuple[str, ...] = ("epi_warps", "reuse_dispatch_warps")

# Load-balance modes supported by the integrated fused FC12 path (see
# ImplDesc.__post_init__ in fc1_fc2_fuse_sched.py).
# ``clc`` is intentionally excluded -- it routes through a separate
# scheduler class not wired through the fused FC12 kernel here.
_WORK_ID_MODE_CANDIDATES: Tuple[str, ...] = (
    "grid_stride",
    "atomic_counter",
)

# Conservative non-bulk tactic used by form-B and quantized sizing probes.
# Quantized local TMA remains available through explicit/autotuned tactics.
_MEGAMOE_NONBULK_STANDALONE_TACTIC: Tuple = (
    [256, 256, 256],
    [2, 1, 1],
    None,
    ("grouped", 512),
    "grid_stride",
    "standalone_warps",
    False,
    None,
    1,
    (2, 4),
)

# Quantized combine (NVFP4 / MXFP8 token-back): the non-bulk standalone tactic with every FC2 tile
# publishing its completion at once. The token-back warps push an expert's rows only once its FC2
# done counter is complete, so publishing in batches of 4 tiles per CTA held each push back.
_MEGAMOE_QUANTIZED_COMBINE_TACTIC: Tuple = (
    [256, 256, 256],
    [2, 1, 1],
    None,
    ("grouped", 512),
    "grid_stride",
    "standalone_warps",
    False,
    None,
    1,
    (2, 1),
)

# NVFP4-combine calls of at least this many tokens per rank, whose FC2 epilogue paces the FC2 tiles,
# store the FC2 output in bulk through two staging buffers (2048: smaller calls gain nothing).
_MEGAMOE_NVFP4_COMBINE_BULK_MIN_TOKENS = 2048
_MEGAMOE_NVFP4_COMBINE_BULK_TACTIC: Tuple = (
    [256, 256, 256],
    [2, 1, 1],
    None,
    ("grouped", 512),
    "grid_stride",
    "standalone_warps",
    True,
    2,
    1,
    (2, 1),
)

# Generation-phase kernel tactics per max_tokens_per_rank bucket. The kernel runs the decode
# scheduler only: ("decode", L) claims FC1 tiles up to L token blocks ahead of FC2 (None: every FC1
# tile of a stream before its FC2 tiles; 65535 keeps that order on one shared counter). The keys are
# the SM107 gen-phase ladder; the entries are the heuristic-v2 gen rule (see _SM107_PREFILL_TACTIC):
# the N128 tile with an FC1 lead of 22 blocks up to 512 tokens per rank, the N256 tile with a lead of
# 14 and two FC2 stages at 1024. A row of _SM107_GENPHASE_SHAPE_TACTICS replaces them for its key.
_SM107_GENPHASE_SMALL_TACTIC: Tuple = (
    [256, 128, 256],
    [4, 1, 1],
    None,
    ("decode", 22),
    "atomic_counter",
    "epi_warps",
    True,
    1,
    1,
    (1, 1),
)
_SM107_GENPHASE_TACTICS: dict[int, Tuple] = {
    **{bucket: _SM107_GENPHASE_SMALL_TACTIC for bucket in (32, 64, 128, 192, 256, 384, 512)},
    1024: (
        [256, 256, 256],
        [4, 1, 1],
        None,
        ("decode", 14),
        "atomic_counter",
        "epi_warps",
        True,
        2,
        1,
        (1, 1),
    ),
}
_SM107_GENPHASE_MAX_TOKENS_PER_RANK = 1024
_SM107_GENERIC_KERNEL_BUCKETS: frozenset[int] = frozenset()
_SM107_IN_KERNEL_FC2_REDUCE_BUCKETS: frozenset[int] = frozenset({32})


def _sm107_tactic_bucket(max_tokens_per_rank: int) -> Optional[int]:
    if (
        min(_SM107_GENPHASE_TACTICS) <= max_tokens_per_rank
        and max_tokens_per_rank <= _SM107_GENPHASE_MAX_TOKENS_PER_RANK
    ):
        for bucket in _SM107_GENPHASE_TACTICS:
            if max_tokens_per_rank <= bucket:
                return bucket
    return None


# Generation-phase rows of single shapes, keyed by the full runner key with max_tokens_per_rank
# normalized to its bucket; they replace the bucket entry above for that key only. Each row is the
# tactic selected for its key and bucket on VR200: GLM 5.2 (top-8, hidden 6144, intermediate 2048,
# top-k weights at FC1) at EP4 and EP16, DeepSeek-V4.1-Flash at EP16, and Kimi K3.1 at EP16 and
# EP32.
def _sm107_glm52_problem_key(
    world_size: int, num_experts_per_rank: int, bucket: Optional[int]
) -> Tuple:
    return (
        107,
        world_size,
        8,
        num_experts_per_rank,
        6144,
        2048,
        4096,
        bucket,
        str(torch.bfloat16),
        True,
        None,
        None,
        None,
        False,
        "bf16",
        None,
        None,
        0,
    )


def _sm107_dsv41_flash_problem_key(
    world_size: int, bucket: int, swiglu: Optional[Tuple[float, float]]
) -> Tuple:
    return (
        (107, world_size, 6, 384 // world_size, 5120, 2304, 4608, bucket, str(torch.bfloat16))
        + (True, 10.0, None, None, False, "bf16")
        + (swiglu if swiglu is not None else (None, None))
        + (0,)
    )


def _sm107_kimi_k3_problem_key(world_size: int, bucket: int) -> Tuple:
    return (
        107,
        world_size,
        16,
        896 // world_size,
        3584,
        3072,
        6144,
        bucket,
        str(torch.bfloat16),
    ) + (
        False,
        None,
        4.0,
        25.0,
        False,
        "bf16",
        None,
        None,
        0,
    )


def _sm107_decode_tactic(
    tile_n: int, lead: int, fc2_tma_stages: int, epi_flag_batch: Tuple[int, int]
) -> Tuple:
    return (
        [256, tile_n, 256],
        [4, 1, 1],
        None,
        ("decode", lead),
        "atomic_counter",
        "epi_warps",
        True,
        fc2_tma_stages,
        1,
        epi_flag_batch,
    )


_SM107_N128_LEAD27 = _sm107_decode_tactic(128, 27, 1, (1, 1))
_SM107_N128_LEAD14 = _sm107_decode_tactic(128, 14, 1, (2, 4))
_SM107_N256_LEAD14 = _sm107_decode_tactic(256, 14, 2, (1, 1))
_SM107_GENPHASE_SHAPE_TACTICS: dict[Tuple, Tuple] = {
    **{_sm107_glm52_problem_key(4, 64, bucket): _SM107_N128_LEAD27 for bucket in (384, 512)},
    **{_sm107_glm52_problem_key(16, 16, bucket): _SM107_N128_LEAD14 for bucket in (384, 512)},
    **{
        _sm107_dsv41_flash_problem_key(16, bucket, swiglu): tactic
        for bucket, tactic in (
            (192, _SM107_N128_LEAD14),
            (256, _SM107_N128_LEAD14),
            (384, _SM107_N256_LEAD14),
            (512, _SM107_N128_LEAD14),
        )
        for swiglu in (None, (1.0, 0.0))
    },
    _sm107_kimi_k3_problem_key(16, 256): _SM107_N128_LEAD27,
    _sm107_kimi_k3_problem_key(16, 384): _SM107_N256_LEAD14,
    _sm107_kimi_k3_problem_key(16, 512): _SM107_N256_LEAD14,
    **{
        _sm107_kimi_k3_problem_key(32, bucket): _SM107_N256_LEAD14
        for bucket in (192, 256, 384, 512)
    },
}
# The gen-phase shortlist up to _SM107_GENPHASE_DECODE_ONLY_MAX_ROWS_PER_RANK rows per rank: its decode
# member and the N256 lead-14 tile (the 1024 bucket's tactic), which wins on receive-hotspot routing,
# where the N128 default loses.
_SM107_GENPHASE_DECODE_SHORTLIST: Tuple[Tuple, ...] = tuple(
    t for t in _SM107_GENPHASE_SHORTLIST if t[3][0] == "decode"
) + (_SM107_N256_LEAD14,)


def _megamoe_shape_key(problem_key: Tuple) -> Tuple:
    """``problem_key`` with max_tokens_per_rank set to None, the key of the shape tables."""
    return problem_key[:7] + (None,) + problem_key[8:]


def _tokens_per_rank_in(spans: Tuple[Tuple[int, int], ...], tokens_per_rank: int) -> bool:
    """Whether ``tokens_per_rank`` lies in one of the inclusive ``(low, high)`` spans."""
    return any(low <= tokens_per_rank <= high for low, high in spans)


# Prefill exceptions of single shapes: shape key (the runner key with max_tokens_per_rank set to None)
# -> (tactic, the inclusive tokens-per-rank spans it was measured at). Outside its spans the shape takes
# the rule.
_SM107_PREFILL_SHAPE_TACTICS: dict[Tuple, Tuple[Tuple, Tuple[Tuple[int, int], ...]]] = {
    # GLM 5.2 at EP16 (16 experts per rank, top-k weights at FC1): the grouped schedule with
    # standalone token-back warps, from 4096 tokens per rank.
    _sm107_glm52_problem_key(16, 16, None): (
        (
            [256, 256, 256],
            [2, 1, 1],
            None,
            ("grouped", 512),
            "grid_stride",
            "standalone_warps",
            False,
            None,
            1,
            (2, 4),
            _DEFAULT_TOKEN_BACK_READY_GRANULARITY,
            False,
            1,
        ),
        ((4096, 32768),),
    ),
}
# Shapes past _MEGAMOE_COMBINE_DEDUP_MAX_WORLD_SIZE allowed combine dedup -> the inclusive
# tokens-per-rank spans where it measured faster than the rule: DSv4.1-Flash at EP16 (with and without
# explicit SwiGLU alpha / beta) from 4096 to 16384. Not at 32768 (slower on balanced full batches) and
# not DSv4-Pro at EP16 (slower on every workload but the receiver hotspot).
_SM107_COMBINE_DEDUP_WIDE_EP_SHAPES: dict[Tuple, Tuple[Tuple[int, int], ...]] = {
    _megamoe_shape_key(_sm107_dsv41_flash_problem_key(16, 0, swiglu)): ((4096, 16384),)
    for swiglu in (None, (1.0, 0.0))
}


# SM103 DeepSeek-V4.1-Flash at EP 2, 4, 8 and 16, with one copy per expert or one extra slot
# per rank (the warmup placement's hot expert): the grouped schedule while the mean routed rows
# per local expert (max_tokens_per_rank x top-k / experts per rank) stay at most 32. Same key
# layout as above.
_SM103_SHAPE_TACTICS: dict[Tuple, Tuple[Tuple, Tuple[Tuple[int, int], ...]]] = {
    (
        103,
        world_size,
        6,
        experts,
        5120,
        2304,
        4608,
        None,
        str(torch.bfloat16),
        True,
        10.0,
        None,
        None,
        False,
        "bf16",
        None,
        None,
        0,
    ): (_SM103_GROUPED_SMALL_RUNG_TACTIC, ((1, 32 * experts // 6),))
    for world_size in (2, 4, 8, 16)
    for experts in (384 // world_size, 384 // world_size + 1)
}

# SM100 DeepSeek-V4.1-Flash at EP4 (96 experts per rank, with and without explicit SwiGLU alpha / beta)
# at a 32768 cap (SM100 has no fixed rung above 4096, so that capacity is the cap): combine dedup with
# the standalone token-back warps, which measured faster than the rule on GB200 (one 4-GPU node, two
# rounds): 0.5% on balanced full batches, 9.9% on power-law expert loads. A runner whose kernel refuses
# dedup (the fused FP8 shared expert) runs it without dedup and with the epilogue warps
# (_megamoe_without_combine_dedup). The other measured SM100 DSv4 EP4 entries were not faster.
_SM100_DSV41_FLASH_EP4_COMBINE_DEDUP_TACTIC: Tuple = (
    [256, 256, 256],
    [4, 1, 1],
    [2, 1, 1],
    ("phase_interleave", 3),
    "atomic_counter",
    "standalone_warps",
    True,
    1,
    4,
    (1, 2),
    _DEFAULT_TOKEN_BACK_READY_GRANULARITY,
    True,
    1,
)
_SM100_SHAPE_TACTICS: dict[Tuple, Tuple[Tuple, Tuple[Tuple[int, int], ...]]] = {
    # The SM107 DSv4.1-Flash key with SM100 in place of SM107.
    _megamoe_shape_key((100,) + _sm107_dsv41_flash_problem_key(4, 0, swiglu)[1:]): (
        _SM100_DSV41_FLASH_EP4_COMBINE_DEDUP_TACTIC,
        ((32768, 32768),),
    )
    for swiglu in (None, (1.0, 0.0))
}


def _megamoe_shape_row_tactic(problem_key: Tuple) -> Optional[Tuple]:
    """Exception row of ``problem_key``'s shape at its tokens per rank (SM107 prefill, SM103 or
    SM100), or None."""
    tables = {
        107: _SM107_PREFILL_SHAPE_TACTICS,
        103: _SM103_SHAPE_TACTICS,
        100: _SM100_SHAPE_TACTICS,
    }
    row = tables.get(problem_key[0], {}).get(_megamoe_shape_key(problem_key))
    if row is None or not _tokens_per_rank_in(row[1], problem_key[7]):
        return None
    return row[0]


def _sm107_combine_dedup_allowed(problem_key: Tuple) -> bool:
    """Whether an SM107 prefill key may run combine dedup: its default, its shortlist and the workspace
    sizing all follow this one predicate. Top-k weights at FC1, BF16 combine, no in-kernel FC2 reduce,
    no helper experts, up to EP8 or an allowlisted wider shape inside its spans, and no shape row."""
    if (
        problem_key[0] != 107
        or not problem_key[9]
        or problem_key[13]
        or problem_key[14] != "bf16"
        or problem_key[17] != 0
        or _sm107_tactic_bucket(problem_key[7]) is not None
        or _megamoe_shape_row_tactic(problem_key) is not None
    ):
        return False
    if problem_key[1] <= _MEGAMOE_COMBINE_DEDUP_MAX_WORLD_SIZE:
        return True
    spans = _SM107_COMBINE_DEDUP_WIDE_EP_SHAPES.get(_megamoe_shape_key(problem_key))
    return spans is not None and _tokens_per_rank_in(spans, problem_key[7])


def _blackwell_combine_dedup_allowed(problem_key: Tuple) -> bool:
    """Whether the SM100 / SM103 shortlist offers its combine-dedup members to ``problem_key``. The
    default dedups there only at an _SM100_SHAPE_TACTICS row, whose shapes meet this rule; the
    members need top-k weights at FC1, the BF16 combine and no in-kernel FC2 reduce, and keep the
    SM107 rule's limits: no helper experts and at most _MEGAMOE_COMBINE_DEDUP_MAX_WORLD_SIZE ranks,
    since dedup holds world_size combine rows per token and a tuned key sizes its shared workspace
    for every member."""
    return (
        problem_key[0] in (100, 103)
        and problem_key[9]
        and not problem_key[13]
        and problem_key[14] == "bf16"
        and problem_key[17] == 0
        and problem_key[1] <= _MEGAMOE_COMBINE_DEDUP_MAX_WORLD_SIZE
    )


def _sm107_genphase_shape_tactic(problem_key: Tuple) -> Optional[Tuple]:
    """Generation-phase row of ``problem_key``'s shape at its bucket, or None."""
    bucket = _sm107_tactic_bucket(problem_key[7]) if problem_key[0] == 107 else None
    if bucket is None:
        return None
    return _SM107_GENPHASE_SHAPE_TACTICS.get(problem_key[:7] + (bucket,) + problem_key[8:])


def _sm107_use_in_kernel_fc2_reduce(
    max_tokens_per_rank: int, apply_topk_in_fc1: bool = True
) -> bool:
    bucket = _sm107_tactic_bucket(max_tokens_per_rank)
    return (
        apply_topk_in_fc1 and bucket is not None and bucket in _SM107_IN_KERNEL_FC2_REDUCE_BUCKETS
    )


def _megamoe_problem_key(
    *,
    sm_version: int,
    world_size: int,
    num_topk: int,
    num_experts_per_rank: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    expand_intermediate_size_per_partition: int,
    max_tokens_per_rank: int,
    output_dtype: torch.dtype,
    apply_topk_in_fc1: bool,
    gate_up_clamp: Optional[float],
    situ_beta: Optional[float],
    situ_linear_beta: Optional[float],
    in_kernel_fc2_reduce: bool,
    combine_format: str,
    swiglu_alpha: Optional[float] = None,
    swiglu_beta: Optional[float] = None,
    helper_expert_count: int = 0,
    ready_generation_from_device: bool = False,
) -> Tuple:
    return (
        int(sm_version),
        int(world_size),
        int(num_topk),
        int(num_experts_per_rank),
        int(hidden_size),
        int(intermediate_size_per_partition),
        int(expand_intermediate_size_per_partition),
        int(max_tokens_per_rank),
        str(output_dtype),
        bool(apply_topk_in_fc1),
        None if gate_up_clamp is None else float(gate_up_clamp),
        None if situ_beta is None else float(situ_beta),
        None if situ_linear_beta is None else float(situ_linear_beta),
        bool(in_kernel_fc2_reduce),
        str(combine_format),
        None if swiglu_alpha is None else float(swiglu_alpha),
        None if swiglu_beta is None else float(swiglu_beta),
        # The helper count changes generated code and must be part of its cache key.
        int(helper_expert_count),
    ) + ((True,) if ready_generation_from_device else ())


def _heuristic_megamoe_tactic(problem_key: Tuple) -> Optional[Tuple]:
    """Heuristic-v2 default tactic of a BF16-combine runner key outside the SM107 gen-phase ladder.

    Selects on the runner key alone: SM, world size, top-k, top-k before the FC1 quantization, helper
    experts and rows per rank (max_tokens_per_rank x top-k). None for SMs without a rule.
    """
    # Precedence: a shape row inside its spans, then the region rule.
    tactic = _megamoe_shape_row_tactic(problem_key)
    if tactic is not None:
        return tactic
    sm_version, num_topk = problem_key[0], problem_key[2]
    if sm_version in (100, 103):
        return _BLACKWELL_TACTIC
    if sm_version != 107:
        return None
    if _sm107_combine_dedup_allowed(problem_key):
        return _SM107_PREFILL_COMBINE_DEDUP_TACTIC
    if problem_key[7] * num_topk > _SM107_PREFILL_TWO_WARPGROUP_MIN_ROWS_PER_RANK:
        return _SM107_PREFILL_TWO_WARPGROUP_TACTIC
    return _SM107_PREFILL_TACTIC


def _megamoe_shortlist_for_key(problem_key: Tuple) -> Tuple[Tuple, ...]:
    """Heuristic-v2 autotune shortlist of a BF16-combine runner key, excluding its default."""
    sm_version = problem_key[0]
    if sm_version in (100, 103):
        if _blackwell_combine_dedup_allowed(problem_key):
            return _BLACKWELL_SHORTLIST
        return tuple(t for t in _BLACKWELL_SHORTLIST if not _unpack_tactic(t)[11])
    if sm_version != 107:
        return ()
    if _sm107_tactic_bucket(problem_key[7]) is not None:
        if problem_key[7] * problem_key[2] <= _SM107_GENPHASE_DECODE_ONLY_MAX_ROWS_PER_RANK:
            return _SM107_GENPHASE_DECODE_SHORTLIST
        return _SM107_GENPHASE_SHORTLIST
    if problem_key[1] > _MEGAMOE_COMBINE_DEDUP_MAX_WORLD_SIZE and _sm107_combine_dedup_allowed(
        problem_key
    ):
        # Past EP8 offer dedup to the tuner only where the default may take it, so an autotuned key
        # never sizes the larger dedup workspace that its default does not.
        return _SM107_PREFILL_SHORTLIST + (_SM107_PREFILL_COMBINE_DEDUP_TACTIC,)
    return _SM107_PREFILL_SHORTLIST


def _default_megamoe_tactic_for_problem(
    *,
    sm_version: int,
    max_tokens_per_rank: int,
    num_tokens: int,
    apply_topk_in_fc1: bool,
    in_kernel_fc2_reduce: bool,
    combine_format: str,
    keyed_tactic: Optional[Tuple] = None,
    genphase_shape_tactic: Optional[Tuple] = None,
) -> Tuple:
    if combine_format != "bf16":
        if sm_version == 107:
            return _unpack_tactic(_MEGAMOE_NONBULK_STANDALONE_TACTIC)
        if (
            combine_format.startswith("16e2m1")
            and num_tokens >= _MEGAMOE_NVFP4_COMBINE_BULK_MIN_TOKENS
        ):
            return _unpack_tactic(_MEGAMOE_NVFP4_COMBINE_BULK_TACTIC)
        return _unpack_tactic(_MEGAMOE_QUANTIZED_COMBINE_TACTIC)
    bucket = _sm107_tactic_bucket(max_tokens_per_rank) if sm_version == 107 else None
    if bucket is not None:
        expected_in_kernel_fc2_reduce = _sm107_use_in_kernel_fc2_reduce(
            max_tokens_per_rank, apply_topk_in_fc1
        )
        if in_kernel_fc2_reduce != expected_in_kernel_fc2_reduce:
            return _unpack_tactic(_MEGAMOE_NONBULK_STANDALONE_TACTIC)
        if genphase_shape_tactic is not None:
            return _unpack_tactic(genphase_shape_tactic)
        return _unpack_tactic(_SM107_GENPHASE_TACTICS[bucket])
    if in_kernel_fc2_reduce:
        return _unpack_tactic(_MEGAMOE_NONBULK_STANDALONE_TACTIC)
    if keyed_tactic is not None:
        return _unpack_tactic(keyed_tactic)
    return default_megamoe_tactic(num_tokens)


def _default_megamoe_tactic_for_key(problem_key: Tuple, *, num_tokens: int) -> Tuple:
    """Default tactic for ``problem_key``."""
    return _default_megamoe_tactic_for_problem(
        sm_version=problem_key[0],
        max_tokens_per_rank=problem_key[7],
        num_tokens=num_tokens,
        apply_topk_in_fc1=problem_key[9],
        in_kernel_fc2_reduce=problem_key[13],
        combine_format=problem_key[14],
        keyed_tactic=_heuristic_megamoe_tactic(problem_key),
        genphase_shape_tactic=_sm107_genphase_shape_tactic(problem_key),
    )


def _megamoe_without_combine_dedup(tactic: Tuple) -> Tuple:
    """``tactic`` without combine dedup, keeping its tile and schedule: in its own token-back mode
    where that mode runs without dedup, else with the epilogue warps (hybrid_warps, and
    standalone_warps batching token-in flags, exist only with dedup). A runner whose kernel refuses
    dedup (the fused FP8 shared expert) runs this form of a dedup default."""
    tactic = _unpack_tactic(tactic)
    mode = tactic[5]
    if mode == "hybrid_warps" or (mode == "standalone_warps" and tactic[8] != 1):
        mode = "epi_warps"
    return (*tactic[:5], mode, *tactic[6:11], False, tactic[12])


def _megamoe_default_combine_dedup(problem_key: Tuple) -> bool:
    """Whether the default tactic of ``problem_key`` dedups the combine: the SM107 prefill rule, or
    a shape row whose tactic dedups (_SM100_SHAPE_TACTICS)."""
    if _sm107_combine_dedup_allowed(problem_key):
        return True
    row = _megamoe_shape_row_tactic(problem_key)
    return row is not None and _unpack_tactic(row)[11]


def _megamoe_default_tactic_candidates(tactic: Tuple) -> Tuple[Tuple, ...]:
    """Return the heuristic tactic followed by shape-safe fallbacks."""
    tactic = _unpack_tactic(tactic)
    candidates = [tactic]
    schedule_policy = tactic[3]
    # Only the SM107 generation-phase kernel runs the decode scheduler, so a decode tactic it
    # refuses retries the same tile on the generic kernel with phase_interleave.
    if schedule_policy[0] == "decode" or (
        schedule_policy[0] == "phase_interleave" and schedule_policy[1] is not None
    ):
        auto_hint_tactic = list(tactic)
        auto_hint_tactic[3] = ("phase_interleave", None)
        candidates.append(tuple(auto_hint_tactic))
    if tactic[12] != 1:
        # Keep the shape's bulk FC2 path before the non-bulk fallback.
        candidates.append((*tactic[:12], 1))
    if tactic[11]:
        # A dedup default the kernel refuses keeps its tile and schedule without dedup.
        candidates.append(_megamoe_without_combine_dedup(tactic))
    nonbulk_tactic = _unpack_tactic(_MEGAMOE_NONBULK_STANDALONE_TACTIC)
    if nonbulk_tactic not in candidates:
        candidates.append(nonbulk_tactic)
    return tuple(candidates)


# What a kernel build raises for a tactic it refuses for the key; default resolution and the offered
# tactic list both skip exactly these.
_MEGAMOE_REFUSED_TACTIC_ERRORS = (ValueError, NotImplementedError)


def _resolve_megamoe_kernel_tactic(
    tactic: Tuple, *, allow_fallback: bool, build: Any
) -> Tuple[Any, Tuple]:
    """Build ``tactic``, retrying safe defaults only for heuristic selection."""
    candidates = _megamoe_default_tactic_candidates(tactic) if allow_fallback else (tactic,)
    first_error = None
    for candidate in candidates:
        try:
            kernel = build(candidate)
        except _MEGAMOE_REFUSED_TACTIC_ERRORS as exc:
            if first_error is None:
                first_error = exc
            logger.debug(f"[MegaMoE] rejected tactic {candidate!r}: {type(exc).__name__}: {exc}")
            continue
        if first_error is not None:
            # A refused default runs slower; the query and every layer resolve it again.
            msg = (
                f"[MegaMoE] default tactic {candidates[0]!r} was refused "
                f"({type(first_error).__name__}: {first_error}); running {candidate!r} instead."
            )
            logger.warning_once(msg, key=msg)
        return kernel, candidate
    if first_error is None:
        raise RuntimeError("MegaMoE default tactic resolution had no candidates")
    raise first_error


# (runner key, uGPU weight layout, tuning, fused shared expert) -> the query's offered tactics;
# deterministic per key.
_MEGAMOE_OFFERED_TACTICS_CACHE: dict = {}


def _megamoe_tuned_members(problem_key: Tuple) -> Tuple[Tuple, ...]:
    """The tuning candidates of a BF16-combine runner key besides its default, before the op builds
    them: the region shortlist, or under the in-kernel FC2 reduce the curated non-bulk enumeration.
    A load-balanced SM107 key also offers each with token_tile READY granularity, and the curated
    token_tile bases. A load-balanced SM100 / SM103 key also offers what load balancing adds to the
    curated candidates: the hand-written extras with atomic-counter work ids and token_tile READY
    tactics, each with its expert-READY twin. The quantized combines tune the curated enumeration
    instead (``get_valid_tactics``), whose shared workspace does not depend on the tactic."""
    sm_version, load_balance = problem_key[0], problem_key[17] > 0
    if problem_key[14] != "bf16":
        return ()
    if problem_key[13]:
        # The curated enumeration already offers both READY granularities to a load-balanced key.
        curated = enumerate_megamoe_candidate_tactics(
            problem_key[7], sm_version=sm_version, load_balance=load_balance
        )
        return tuple(_unpack_tactic(t) for t in curated if not _unpack_tactic(t)[6])
    members = [_unpack_tactic(t) for t in _megamoe_shortlist_for_key(problem_key)]
    if load_balance and sm_version == 107:
        bases = members + _expand_megamoe_ready_tactics([], sm_version, load_balance=True)
        for base in bases:
            fields = _unpack_tactic(base)
            tactic = (*fields[:_TACTIC_LEN_V4], "token_tile", *fields[_TACTIC_LEN_V4 + 1 :])
            try:
                validate_megamoe_tactic(tactic, sm_version=sm_version)
            except ValueError:
                continue
            if tactic not in members:
                members.append(tactic)
    elif load_balance and sm_version in _ATOMIC_COUNTER_TWIN_SM_VERSIONS:
        # The autotuner picks the work ids and the READY mode per shape.
        plain = {
            repr(_unpack_tactic(t))
            for t in enumerate_megamoe_candidate_tactics(problem_key[7], sm_version=sm_version)
        }
        for candidate in enumerate_megamoe_candidate_tactics(
            problem_key[7], sm_version=sm_version, load_balance=True
        ):
            fields = _unpack_tactic(candidate)
            if repr(fields) in plain:
                continue
            added = [fields]
            if fields[_TACTIC_LEN_V4] == "token_tile":
                added.insert(0, (*fields[:_TACTIC_LEN_V4], "expert", *fields[_TACTIC_LEN_V4 + 1 :]))
            for tactic in added:
                if tactic not in members:
                    members.append(tactic)
    return tuple(members)


def _megamoe_offered_tactics(
    problem_key: Tuple, *, build: Any, allow_fallback: bool = True, shortlist: bool = True
) -> Tuple[Tuple, ...]:
    """The tactics a runner key offers, in order: its default as resolved (a refused default falls
    back like the launch does), then each tuning candidate (``_megamoe_tuned_members``) this op
    builds for the key. ``get_valid_tactics`` tunes exactly this list for the BF16 combine, and
    ``query_megamoe_kernel_properties`` sizes the shared workspace over it (over its default only,
    ``shortlist=False``, when the runner does not tune)."""
    default = _default_megamoe_tactic_for_key(problem_key, num_tokens=problem_key[7])
    _, resolved = _resolve_megamoe_kernel_tactic(
        default, allow_fallback=allow_fallback, build=build
    )
    offered = [_unpack_tactic(resolved)]
    if shortlist:
        members = list(_megamoe_tuned_members(problem_key))
        if problem_key[17] > 0 and problem_key[0] in _ATOMIC_COUNTER_TWIN_SM_VERSIONS:
            # A load-balanced SM100 / SM103 launch also tries its default with atomic-counter work
            # ids.
            try:
                members.insert(0, _atomic_counter_twin(offered[0], problem_key[0]))
            except ValueError:
                pass
        for tactic in members:
            if tactic in offered:
                continue
            try:
                build(tactic)
            except _MEGAMOE_REFUSED_TACTIC_ERRORS as exc:
                logger.debug(f"[MegaMoE] dropping tuning candidate {tactic!r}: {exc}")
                continue
            offered.append(tactic)
    choices = _token_back_ready_granularity_choices(load_balance=problem_key[17] > 0)
    return tuple(t for t in offered if t[10] in choices)


def _megamoe_launch_variant_keys(problem_key: Tuple, *, tuning: bool = False) -> Tuple[Tuple, ...]:
    """Runner keys one workspace serves: the helper-free key and, where helper experts may change
    the tactics, the key of a load-balanced launch. Without tuning that is where the default dedups
    the combine, which needs a helper-free launch; a tuned load-balanced launch tunes its own list
    (token_tile READY candidates, atomic-counter work ids on SM100 / SM103, the rule's default where a
    shape row is helper-free only), so a tuned key always serves both."""
    if problem_key[17] == 0 and (tuning or _megamoe_default_combine_dedup(problem_key)):
        return (problem_key, problem_key[:17] + (1,))
    return (problem_key,)


# group_hint saturates ~512; omission (-> ~74) is worst.
_GROUP_HINTS: Tuple[int, ...] = (512, 1024)

_FLAG_BATCHES: Tuple[int, ...] = (1, 4, 8)

# epi_flag_batch is fixed per token bucket, NOT a free scan axis; see
# ``_epi_flag_batch_for_tokens``.
_EPI_FLAG_BATCH_SMALL: Tuple[int, int] = (1, 1)
_EPI_FLAG_BATCH_LARGE: Tuple[int, int] = (2, 4)
_EPI_FLAG_BATCH_TOKEN_THRESHOLD = 8192


def _epi_flag_batch_for_tokens(num_tokens: int) -> Tuple[int, int]:
    """Token-bucket epi_flag_batch: ``<=8192 -> (1,1)``, ``>8192 -> (2,4)``."""
    if num_tokens > _EPI_FLAG_BATCH_TOKEN_THRESHOLD:
        return _EPI_FLAG_BATCH_LARGE
    return _EPI_FLAG_BATCH_SMALL


# Kernel-construction knobs locked until the backend owns the corresponding
# runtime buffer / scheduler contracts.
_LOCKED_KERNEL_KWARGS = {
    "force_static_sched": True,
    "clc_bundle_size": None,
    "num_sched_stages": None,
}


def _is_pow2_in_range(val: int, lo: int, hi: int) -> bool:
    return lo <= val <= hi and (val & (val - 1)) == 0


@functools.lru_cache(maxsize=None)
def _max_active_clusters(cluster_size: int, sm_version: Optional[int] = None) -> int:
    """Query occupancy, keyed by cluster size and active architecture."""
    del sm_version  # Cache-key discriminator; HardwareInfo queries the active device.
    import cutlass.utils as cutlass_utils

    return int(cutlass_utils.HardwareInfo().get_max_active_clusters(cluster_size))


def _launch_cluster_configuration(
    preferred_cluster_shape,
    fallback_cluster_shape=None,
    sm_version: Optional[int] = None,
) -> Tuple[int, Optional[int], Optional[int], int]:
    """Resolve canonical launch slots and physical mixed-CGA occupancy.

    The fallback occupancy probe describes a full fallback-only launch. A
    mixed launch first keeps every preferred cluster, then fills only the
    remaining CTA capacity with complete fixed groups of fallback clusters.
    One fixed group covers the same CTA count as one preferred cluster and is
    therefore one canonical scheduler slot.
    """
    preferred_size = int(preferred_cluster_shape[0]) * int(preferred_cluster_shape[1])
    if fallback_cluster_shape is None or tuple(fallback_cluster_shape[:2]) == tuple(
        preferred_cluster_shape[:2]
    ):
        launch_cluster_count = _max_active_clusters(preferred_size, sm_version)
        return (
            launch_cluster_count,
            None,
            None,
            launch_cluster_count * preferred_size,
        )

    fallback_size = int(fallback_cluster_shape[0]) * int(fallback_cluster_shape[1])
    preferred_cluster_count = _max_active_clusters(preferred_size, sm_version)
    fallback_only_count = _max_active_clusters(fallback_size, sm_version)
    preferred_cta_capacity = preferred_cluster_count * preferred_size
    fallback_cta_capacity = fallback_only_count * fallback_size
    if fallback_cta_capacity < preferred_cta_capacity:
        raise ValueError(
            "Fallback cluster CTA capacity must not be smaller than the "
            "preferred cluster CTA capacity."
        )

    split_factor = preferred_size // fallback_size
    remaining_fallback_clusters = (fallback_cta_capacity - preferred_cta_capacity) // fallback_size
    fallback_cluster_count = remaining_fallback_clusters // split_factor * split_factor
    launch_cluster_count = preferred_cluster_count + fallback_cluster_count // split_factor
    physical_cta_count = (
        preferred_cluster_count * preferred_size + fallback_cluster_count * fallback_size
    )
    return (
        launch_cluster_count,
        preferred_cluster_count,
        fallback_cluster_count,
        physical_cta_count,
    )


def _megamoe_ugpu_is_genphase(max_tokens_per_rank: int) -> bool:
    """Localized launches use the same kernel family as the baseline bucket rule."""
    bucket = _sm107_tactic_bucket(max_tokens_per_rank)
    return bucket is not None and bucket not in _SM107_GENERIC_KERNEL_BUCKETS


# FC1 lead of the localized decode schedule: FC2 tiles of a stream may start once this many of
# its FC1 tiles are claimed. 32 measured fastest or within 1% of it on DeepSeek-V4-Pro and Kimi K3
# at EP4, 32-1024 tokens per rank; no lead (all FC1 first) was 2-8% slower.
_MEGAMOE_UGPU_DECODE_LEAD = 32


def _megamoe_ugpu_die_smid_mask() -> Optional[Tuple[int, ...]]:
    """TensorRT-LLM local patch until the pinned CuTe DSL provides cute.arch.locality_domain_id:
    this device's SM-to-die mask for the die-aware kernel, or None when the DSL reads the die itself."""
    import cutlass.cute as cute

    if hasattr(cute.arch, "locality_domain_id"):
        return None
    from ..fused_moe.mega_moe.ugpu_weights import die_smid_mask

    return die_smid_mask(torch.cuda.current_device())


def _megamoe_ugpu_tactic() -> tuple:
    """Genphase buckets of localized weights use a geometry both consumers support, without
    the tuning cache; generic (prefill) buckets keep the default tactic."""
    return (
        [256, 128, 256],
        [4, 1, 1],
        None,
        ("decode", _MEGAMOE_UGPU_DECODE_LEAD),
        "atomic_counter",
        "epi_warps",
        True,
        1,
        1,
        (1, 1),
    )


def _megamoe_sm107_shared_impl() -> Tuple[Tuple[str, Any], ...]:
    """SM107 shared tile knobs as sorted (key, value) pairs.

    Grid-stride shared ids are the setting of most of upstream's tuned fused entries; a
    mixed-cluster atomic launch takes atomic ones instead (``_sm107_mixed_cluster_atomic``).
    PROTOTYPE: MEGAMOE_SHARED_{WORK_ID_MODE,L2_POSITION,FC1_SWIZZLE} override them for A/B runs.
    """
    import os

    impl = {"shared_work_id_mode": os.environ.get("MEGAMOE_SHARED_WORK_ID_MODE", "grid_stride")}
    if os.environ.get("MEGAMOE_SHARED_L2_POSITION"):
        impl["shared_l2_position"] = os.environ["MEGAMOE_SHARED_L2_POSITION"]
    if os.environ.get("MEGAMOE_SHARED_FC1_SWIZZLE"):
        impl["shared_fc1_swizzle"] = int(os.environ["MEGAMOE_SHARED_FC1_SWIZZLE"])
    return tuple(sorted(impl.items()))


def _sm107_mixed_cluster_atomic(common: dict) -> bool:
    """Whether a launch runs preferred and fallback clusters with atomic work ids.

    Its scheduler hands out the fused shared expert's tiles from its own counters and refuses
    grid-stride shared ids, so a fused kernel asking for them would drop the tactic for a fallback
    one (the generic kernel's default tactics are such launches).
    """
    return (
        common["work_id_mode"] == "atomic_counter"
        and common.get("fallback_cluster_shape_mn") is not None
        and bool(common.get("fallback_cluster_count"))
    )


def _megamoe_shared_problem_fields(sm_version: int, common: dict, combine_format: str = "bf16") -> dict:
    """ProblemDesc keys of the fused FP8 shared expert (empty without one).

    SM100/SM103 take TensorRT-LLM's in-kernel join. SM107 takes the upstream MXFP8 shared expert,
    whose SwiGLU reuses the routed clamp and whose output lands in a separate BF16 tensor, which the
    standalone top-k reduce adds when ``reduce_shared_output`` is set.
    """
    if common.get("shared_intermediate_size") is None:
        return {}
    intermediate = int(common["shared_intermediate_size"])
    if sm_version != 107:
        return {
            "shared_intermediate_size": intermediate,
            "shared_gate_up_clamp": common["shared_gate_up_clamp"],
        }
    if common["shared_gate_up_clamp"] != common["gate_up_clamp"]:
        raise ValueError(
            "The SM107 fused shared expert applies the routed gate_up_clamp; got shared "
            f"{common['shared_gate_up_clamp']} vs routed {common['gate_up_clamp']}."
        )
    if common["swiglu_alpha"] is not None or common["situ_beta"] is not None:
        raise ValueError("The SM107 fused shared expert needs a plain routed SwiGLU.")
    hidden = int(common["static_expert_shape"][2])
    return {
        "shared_expert": True,
        "shared_quant_kind": "mxfp8_e4m3",
        "shared_hidden_size": hidden,
        "shared_intermediate_gateup_size": 2 * intermediate,
        "shared_output_size": hidden,
        "reduce_shared_output": bool(common.get("reduce_shared_output", False)),
        "round_routed_before_shared": combine_format == "bf16" and bool(common.get("reduce_shared_output", False)),
    }


def _construct_megamoe_kernel(
    *, sm_version: int, common: dict, combine_format: str, ugpu_weight_layout: str = "none"
) -> Any:
    """Construct the kernel that runs ``common["schedule_policy"]`` on the active architecture."""
    from cutlass.cute.nvgpu import OperandMajorMode

    from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.api import ImplDesc, ProblemDesc
    from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.quant_def import CombineFormat, QuantKind
    from tensorrt_llm._torch.moe.kernels.megamoe_kernels import (
        BlackwellInferenceMegaMoE,
        RubinInferenceGenphaseMegaMoE,
        RubinInferenceMegaMoE,
    )

    local_experts, intermediate_gateup_size, hidden_size = common["static_expert_shape"]
    problem_desc = ProblemDesc(
        {
            "expert_count": int(local_experts) * int(common["world_size"]),
            "intermediate_gateup_size": int(intermediate_gateup_size),
            "hidden_size": int(hidden_size),
            "quant_kind": "nvfp4",
            "a_major_mode": OperandMajorMode.K,
            "b_major_mode": OperandMajorMode.K,
            "combine_format": CombineFormat.parse(combine_format),
            "gate_up_clamp": common["gate_up_clamp"],
            "swiglu_alpha": common["swiglu_alpha"],
            "swiglu_beta": common["swiglu_beta"],
            "situ_beta": common["situ_beta"],
            "situ_linear_beta": common["situ_linear_beta"],
            "world_size": int(common["world_size"]),
            "topk": int(common["num_topk"]),
            "topk_index_dtype": cutlass.Int32 if sm_version == 107 else cutlass.Int64,
            "max_tokens_per_rank": int(common["max_tokens_per_rank"]),
            "apply_topk_at_fc1": bool(common["apply_topk_in_fc1"]),
            **_megamoe_shared_problem_fields(sm_version, common, combine_format),
        }
    )
    mma_tiler = tuple(common["mma_tiler_mnk"])
    impl_values = {
        "mma_tiler_mnk": mma_tiler,
        "cluster_shape_mn": tuple(common["cluster_shape_mnk"][:2]),
        "use_2cta_instrs": bool(common["use_2cta_instrs"]),
        "schedule_policy": tuple(common["schedule_policy"]),
        "token_padding_block": int(common["token_padding_block"]),
        "sf_padding_block": int(common["sf_padding_block"]),
        "work_id_mode": str(common["work_id_mode"]),
        "fc2_use_bulk": not bool(common["non_ubulk_fc2_store"]),
        "epi_flag_batches": tuple(common["epi_flag_batch"]),
        # Kernel construction and READY arguments must use the same helper count.
        "helper_expert_count": int(common.get("helper_expert_count", 0)),
        "launch_cluster_count": int(common["launch_cluster_count"]),
        "fallback_cluster_shape_mn": common["fallback_cluster_shape_mn"],
        "preferred_cluster_count": common["preferred_cluster_count"],
        "fallback_cluster_count": common["fallback_cluster_count"],
        "token_in_flag_batch": int(common["flag_batch"]),
        "token_back_mode": str(common["token_back_mode"]),
        "token_back_ready_granularity": str(common.get("token_back_ready_granularity", "expert")),
        "reduce_topk_in_kernel": bool(common["in_kernel_fc2_reduce"]),
    }
    if common.get("ready_generation_from_device", False):
        impl_values["ready_generation_from_device"] = True
    if common.get("shared_intermediate_size") is not None and sm_version != 107:
        # The fused shared expert covers the live rows of the forward's live-row word only (the op's
        # shared_live_row_word; every row when the caller passes none), as the staged routes do.
        impl_values["shared_live_rows"] = True
    if sm_version == 107 and common.get("shared_intermediate_size") is not None:
        # The upstream MXFP8 shared expert, its tiles bounded by the launch's rows (the
        # shared_num_tokens operand) rather than the bucket's: a launch that fills part of its
        # bucket skips the rest. Its outputs past the live tokens are never read.
        impl_values["shared_runtime_rows"] = True
        if ugpu_weight_layout != "none":
            raise ValueError("The SM107 fused shared expert does not support localized weights.")
        shared_knobs = {
            key: common[key]
            for key in ("shared_work_id_mode", "shared_l2_position", "shared_fc1_swizzle")
            if common.get(key) is not None
        }
        if shared_knobs.get("shared_work_id_mode") == "grid_stride" and _sm107_mixed_cluster_atomic(
            common
        ):
            # Atomic shared ids (the scheduler's default) keep the tactic.
            del shared_knobs["shared_work_id_mode"]
        impl_values.update(shared_knobs)
        # Only the gen kernel declares it; ImplDesc drops it elsewhere. Standard (not die-local)
        # shared weights need it off.
        impl_values["shared_die_aware"] = "off"
    if sm_version == 107:
        impl_values.update(
            mma_instruction_mnk=(
                mma_tiler[0],
                mma_tiler[1],
                QuantKind.nvfp4.instruction_k("2x"),
            ),
            mma_k_mode="2x",
        )
    if common["fc2_tma_stages"] is not None:
        impl_values["fc2_tma_stages"] = int(common["fc2_tma_stages"])
    if sm_version != 107:
        impl_values["weight_evict_first"] = bool(common["weight_evict_first"])
    bucket = _sm107_tactic_bucket(int(common["max_tokens_per_rank"])) if sm_version == 107 else None
    genphase = bucket is not None and bucket not in _SM107_GENERIC_KERNEL_BUCKETS
    if common.get("combine_dedup", False):
        # The generic kernels declare the option; ImplDesc drops undeclared keys, so the SM107
        # generation-phase kernel, which lacks it, would build without it.
        if sm_version not in (100, 103, 107) or genphase:
            raise ValueError("combine_dedup applies to the generic MegaMoE kernels only.")
        impl_values["combine_dedup"] = True
    if common.get("epilogue_warpgroups", 1) == 2:
        # Only the SM107 generic kernel declares it: the gen-phase and Blackwell kernels would drop
        # the option.
        if (
            sm_version != 107
            or genphase
            or (
                ugpu_weight_layout != "none"
                and _megamoe_ugpu_is_genphase(common["max_tokens_per_rank"])
            )
        ):
            raise ValueError(
                "epilogue_warpgroups=2 applies to the SM107 generic MegaMoE kernel only."
            )
        impl_values["epilogue_warpgroups"] = 2
    ugpu_kernel_cls = None
    if ugpu_weight_layout != "none":
        if _megamoe_ugpu_is_genphase(common["max_tokens_per_rank"]):
            impl_values["die_aware"] = "on" if ugpu_weight_layout == "n_split" else "expert_half"
            die_smid_mask = _megamoe_ugpu_die_smid_mask()
            if die_smid_mask is not None:
                impl_values["die_smid_mask"] = die_smid_mask
            ugpu_kernel_cls = RubinInferenceGenphaseMegaMoE
        else:
            # expert_half preserves standard indexing; n_split changes only
            # the packed W/SF banks. Logical expert and feature sizes stay full.
            impl_values["weight_layout"] = (
                "n_split" if ugpu_weight_layout == "n_split" else "standard"
            )
            ugpu_kernel_cls = RubinInferenceMegaMoE
    impl_desc = ImplDesc(impl_values)

    def construct(kernel_cls):
        # ProblemDesc.validate ignores undeclared keys, so a kernel without the SwiGLU
        # constants would silently run plain SwiGLU.
        if (
            common["swiglu_alpha"] is not None
            and "swiglu_alpha" not in kernel_cls.problem_desc_require()
        ):
            raise NotImplementedError(f"{kernel_cls.__name__} does not support swiglu_alpha.")
        return kernel_cls(problem_desc, impl_desc)

    def construct_genphase():
        kernel = construct(RubinInferenceGenphaseMegaMoE)
        # The gen kernel addresses activation rows by its padded strides, while the backend
        # stages compact rows (megamoe_activation_sf_bytes_per_row); with dynamic layouts a
        # mismatch is only caught by a trap at launch, so reject it here (e.g. hidden 2880).
        token_comm = kernel.token_comm
        sf_row_bytes = megamoe_activation_sf_bytes_per_row(int(hidden_size))
        if (
            token_comm.plain_activation_row_elements != int(hidden_size)
            or token_comm.plain_activation_sf_row_elements != sf_row_bytes
        ):
            raise ValueError(
                f"hidden_size {hidden_size}: the generation-phase kernel needs activation rows of "
                f"{token_comm.plain_activation_row_elements} elements and SF rows of "
                f"{token_comm.plain_activation_sf_row_elements} bytes, but the backend stages "
                f"{hidden_size} and {sf_row_bytes}."
            )
        return kernel

    if ugpu_kernel_cls is not None:
        # Never retry with a consumer that may interpret the same bank differently.
        if ugpu_kernel_cls is RubinInferenceGenphaseMegaMoE:
            return construct_genphase()
        return construct(ugpu_kernel_cls)
    schedule_policy = tuple(common["schedule_policy"])
    if genphase and schedule_policy[0] == "decode":
        # The generic kernel has no decode scheduler, so a refusal here is the tactic's: the
        # resolver catches it (_MEGAMOE_REFUSED_TACTIC_ERRORS) and moves to its next candidate.
        try:
            return construct_genphase()
        except (ValueError, TypeError, NotImplementedError) as exc:
            raise ValueError(
                f"The generation-phase kernel refused {schedule_policy!r}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
    kernel_cls = RubinInferenceMegaMoE if sm_version == 107 else BlackwellInferenceMegaMoE
    return construct(kernel_cls)


def _shared_live_row_word_tensor(
    word: Optional[torch.Tensor], device: torch.device
) -> torch.Tensor:
    """The live-row word the fused shared expert reads: the caller's, else a word that keeps every row."""
    if word is None:
        from tensorrt_llm._torch.moe import live_rows

        return live_rows.all_rows_word(device)
    if word.dtype != torch.int32 or word.numel() != 1 or word.device != device:
        raise ValueError(
            f"shared_live_row_word must be one int32 on {device}, got {word.numel()} {word.dtype} on {word.device}."
        )
    return word


def _megamoe_tmp_buffer_span(kernel: Any) -> Tuple[int, int]:
    """Return (offset, bytes) of the kernel's tmp buffer behind its local workspace state."""
    if not hasattr(kernel, "get_tmp_buffer_bytes"):
        return 0, 0
    local_bytes, _ = kernel.get_workspace_sizes()
    return pad_up(int(local_bytes), 128), int(kernel.get_tmp_buffer_bytes())


def _megamoe_barrier_reset_slices(kernel) -> Tuple[int, int, int, int, str]:
    local_bytes, shared_bytes = kernel.require_zero_workspace_leading_bytes
    return 0, int(local_bytes), 0, int(shared_bytes), f"export-{type(kernel).__name__}"


def _require_megamoe_shared_workspace(
    kernel, shared_workspace: torch.Tensor, num_experts_per_rank: int
) -> None:
    """Refuse a caller's shared workspace smaller than ``kernel`` addresses.

    Its layout grows with the expert count and the token bucket, so a workspace sized for
    another problem lets the kernel write and read past the end of the allocation.
    """
    _, needed = kernel.get_workspace_sizes()
    have = shared_workspace.numel() * shared_workspace.element_size()
    if have < int(needed):
        raise ValueError(
            f"MegaMoE-CuteDSL: the shared workspace has {have} bytes, but the kernel for "
            f"{num_experts_per_rank} experts per rank needs {int(needed)}; size it with "
            f"query_megamoe_kernel_properties for this runner's problem."
        )


@dataclasses.dataclass(frozen=True)
class MegaMoeKernelProperties:
    """What a bucket's default kernel tells the backend before its first launch
    (``query_megamoe_kernel_properties``). Read the fields by name: a new field then breaks no
    caller."""

    shared_workspace_bytes: int
    # The kernel reads the caller's inputs in place (an exact-size generation-phase bucket).
    supports_direct_inputs: bool
    # The kernel's top-k reduce masks routes with an invalid expert, so routes staged as -1
    # drop their rows.
    masks_invalid_routes: bool
    # The largest caller-owned tmp buffer (``get_tmp_buffer_bytes``) of the kernels the bucket's
    # launches may run, which they take from the device's shared tmp buffer; 0 without one.
    tmp_buffer_bytes: int = 0


def megamoe_activation_sf_bytes_per_row(hidden_size: int) -> int:
    """Return the per-row byte width the MegaMoE kernel expects for the
    activation SF tensor.

    The kernel reads ``ceil(hidden / (4 * sf_vec_size=64)) * 4`` FP8
    bytes per token (see ``sf_uint32_per_token`` in megamoe_kernel.py
    -- one uint32 packs 4 FP8 scales, each covering 16 NVFP4 elements,
    so each uint32 covers 64 elements). For hidden sizes that are
    multiples of 32 but not 64 (e.g. 1568, 1632, 2080) the naive
    ``hidden // 16`` byte-row width is short by 2 bytes; the kernel's
    TMA load would then either read uninitialized bytes or trip the
    last-row stride check. Always use this helper when allocating /
    sizing activation SF tensors at the backend boundary.
    """
    if hidden_size <= 0 or hidden_size % 32 != 0:
        raise ValueError(f"hidden_size must be a positive multiple of 32, got {hidden_size}")
    # ceil(hidden / 16) rounded up to multiples of 4 FP8 columns
    # (= `pad_up(ceil_div(hidden_size, scaling_vector_size=16), 4)`), matching
    # the kernel's TMA load width and the ``can_implement`` hidden_size
    # alignment rule.
    return pad_up(ceil_div(hidden_size, 16), 4)


def validate_megamoe_tactic(tactic: Tuple, sm_version: int = 100) -> None:
    """Validate a tactic tuple against the kernel-side constraints
    (see the tactic-representation comment block above). Raises
    ``ValueError`` with a clear message on failure; the caller
    (``get_valid_tactics`` / ``forward``) catches and filters.
    """
    if (not isinstance(tactic, tuple)) or len(tactic) not in {
        _TACTIC_LEN,
        _TACTIC_LEN_V6,
        _TACTIC_LEN_V5,
        _TACTIC_LEN_V4,
        _LEGACY_TACTIC_LEN,
    }:
        raise ValueError(
            f"MegaMoE tactic must be a {_TACTIC_LEN}-tuple (or legacy {_TACTIC_LEN_V6}- / "
            f"{_TACTIC_LEN_V5}- / {_TACTIC_LEN_V4}- / {_LEGACY_TACTIC_LEN}-tuple), got "
            f"{type(tactic).__name__} len={len(tactic) if isinstance(tactic, tuple) else 'NA'}={tactic!r}"
        )
    is_legacy_tactic = len(tactic) == _LEGACY_TACTIC_LEN
    (
        mma_tiler,
        cluster_shape,
        fallback_cluster_shape,
        schedule_policy,
        work_id_mode,
        token_back_mode,
        use_bulk_fc2_store,
        fc2_tma_stages,
        flag_batch,
        epi_flag_batch,
        token_back_ready_granularity,
        combine_dedup,
        epilogue_warpgroups,
    ) = _unpack_tactic(tactic)

    if (not isinstance(mma_tiler, (list, tuple))) or len(mma_tiler) != 3:
        raise ValueError(f"mma_tiler_mnk must be a 3-tuple/list, got {mma_tiler!r}")
    if mma_tiler[0] not in _SUPPORTED_MMA_TILE_M:
        raise ValueError(
            f"mma_tiler_mnk[0]={mma_tiler[0]} not in SupportedMmaTileM={_SUPPORTED_MMA_TILE_M}"
        )
    if mma_tiler[1] not in _SUPPORTED_MMA_TILE_N:
        raise ValueError(
            f"mma_tiler_mnk[1]={mma_tiler[1]} not in SupportedMmaTileN={_SUPPORTED_MMA_TILE_N}"
        )
    if mma_tiler[2] % (_NVFP4_BLOCK_SIZE * 4) != 0:
        raise ValueError(
            f"mma_tiler_mnk[2]={mma_tiler[2]} must be a multiple of "
            f"{_NVFP4_BLOCK_SIZE * 4} (= sf_vec_size * 4); see kernel_fc12 "
            f"_validate_mma_*."
        )
    if sm_version == 107:
        if mma_tiler[2] not in (256, 512):
            raise ValueError(
                f"SM107 NVFP4 mma_tiler_mnk[2] must be 256 or 512, got {mma_tiler[2]}."
            )
    elif sm_version not in (100, 103):
        raise ValueError(
            f"MegaMoE tactic validation supports SM100, SM103, or SM107; got SM{sm_version}."
        )

    use_2cta = mma_tiler[0] == 256

    def validate_cluster_shape(shape, field_name: str) -> None:
        if (not isinstance(shape, (list, tuple))) or len(shape) != 3:
            raise ValueError(f"{field_name} must be a 3-tuple/list, got {shape!r}")
        if any((not isinstance(value, int)) or isinstance(value, bool) for value in shape):
            raise ValueError(f"{field_name} entries must be Python ints.")
        if shape[2] != 1:
            raise ValueError(f"{field_name}[2] (L axis) must be 1, got {shape[2]}")
        if shape[1] != 1:
            raise ValueError(
                f"{field_name}[1] (N axis) must be 1 for the integrated "
                f"fused FC12 path; got {shape[1]}."
            )
        for axis, value in zip(("M", "N"), (shape[0], shape[1])):
            if not _is_pow2_in_range(value, 1, 16):
                raise ValueError(
                    f"{field_name} {axis}-axis must be a power of two in [1, 16], got {value}."
                )
        if shape[0] * shape[1] > 16:
            raise ValueError(
                f"{field_name}[M]*{field_name}[N] must be <= 16, got {shape[0] * shape[1]}."
            )

    validate_cluster_shape(cluster_shape, "cluster_shape_mnk")

    if cluster_shape[0] % (2 if use_2cta else 1) != 0:
        raise ValueError(
            f"cluster_shape_mnk[0] ({cluster_shape[0]}) must be divisible by "
            f"{(2 if use_2cta else 1)} when use_2cta_instrs={use_2cta} "
            f"(derived from mma_tiler_mnk[0]={mma_tiler[0]})."
        )

    if fallback_cluster_shape is not None:
        validate_cluster_shape(
            fallback_cluster_shape,
            "fallback_cluster_shape_mnk",
        )
        if tuple(fallback_cluster_shape) == tuple(cluster_shape):
            raise ValueError(
                "fallback_cluster_shape_mnk must differ from the preferred "
                "cluster shape; use None for a uniform launch."
            )
        if any(
            preferred % fallback != 0
            for preferred, fallback in zip(cluster_shape[:2], fallback_cluster_shape[:2])
        ):
            raise ValueError(
                "Every preferred cluster dimension must be divisible by its fallback dimension."
            )
        if fallback_cluster_shape[0] % (2 if use_2cta else 1) != 0:
            raise ValueError(
                f"fallback_cluster_shape_mnk[0] "
                f"({fallback_cluster_shape[0]}) must be divisible by "
                f"{(2 if use_2cta else 1)} when use_2cta_instrs={use_2cta}."
            )

    if (not isinstance(schedule_policy, (tuple, list))) or len(schedule_policy) != 2:
        raise ValueError(f"schedule_policy must be a (mode, hint) pair, got {schedule_policy!r}.")
    schedule_mode, schedule_hint = schedule_policy
    if schedule_mode not in {"grouped", "phase_interleave", "decode"}:
        raise ValueError(
            "schedule_policy mode must be 'grouped', 'phase_interleave' or 'decode', "
            f"got {schedule_mode!r}."
        )
    if schedule_mode == "decode":
        # The generation-phase kernel's decode scheduler; the hint is its optional FC1 lead
        # (0 <= lead < 65536, the scheduler's own bound).
        if schedule_hint is not None and (
            (not isinstance(schedule_hint, int))
            or isinstance(schedule_hint, bool)
            or not 0 <= schedule_hint < 65536
        ):
            raise ValueError(
                f"decode schedule_policy lead must be None or an int in [0, 65536), got {schedule_hint!r}."
            )
    elif schedule_hint is not None and (
        (not isinstance(schedule_hint, int))
        or isinstance(schedule_hint, bool)
        or schedule_hint <= 0
    ):
        raise ValueError(
            f"schedule_policy hint must be a positive int or None, got {schedule_hint!r}."
        )
    if is_legacy_tactic and (
        not isinstance(schedule_hint, int) or isinstance(schedule_hint, bool) or schedule_hint < 512
    ):
        raise ValueError(f"group_hint must be an int >= 512, got {schedule_hint!r}.")

    if work_id_mode not in {"grid_stride", "atomic_counter"}:
        raise ValueError(
            f"work_id_mode must be 'grid_stride' or 'atomic_counter', got {work_id_mode!r}."
        )
    if schedule_mode in {"phase_interleave", "decode"} and work_id_mode != "atomic_counter":
        raise ValueError(f"{schedule_mode} requires work_id_mode='atomic_counter'.")

    if token_back_mode not in {
        "epi_warps",
        "standalone_warps",
        "reuse_dispatch_warps",
        "hybrid_warps",
    }:
        raise ValueError(
            f"token_back_mode must be one of 'epi_warps' / 'standalone_warps' / "
            f"'reuse_dispatch_warps' / 'hybrid_warps', got {token_back_mode!r}."
        )

    if not isinstance(use_bulk_fc2_store, bool):
        raise ValueError(f"use_bulk_fc2_store must be bool, got {use_bulk_fc2_store!r}.")
    if not use_bulk_fc2_store and fc2_tma_stages is not None:
        raise ValueError("fc2_tma_stages requires use_bulk_fc2_store=True.")
    if fc2_tma_stages is not None and (
        (not isinstance(fc2_tma_stages, int))
        or isinstance(fc2_tma_stages, bool)
        or not (1 <= fc2_tma_stages <= mma_tiler[1] // 64)
    ):
        raise ValueError(
            f"fc2_tma_stages must be in [1, {mma_tiler[1] // 64}] or None, got {fc2_tma_stages!r}."
        )
    if mma_tiler[1] == 128 and token_back_mode != "epi_warps":  # nosec B105
        raise ValueError(
            f"mma_tiler_mnk[1]=128 (N128) is only recommended with "
            f"token_back_mode='epi_warps'; got {token_back_mode!r}."
        )

    if (
        (not isinstance(flag_batch, int))
        or isinstance(flag_batch, bool)
        or not (1 <= flag_batch <= _FLAG_BATCH_MAX)
    ):
        raise ValueError(
            f"flag_batch must be an int in [1, {_FLAG_BATCH_MAX}] (kernel "
            f"TokenInPullTokenBackPush hard limit), got {flag_batch!r}."
        )
    # The combine-dedup token comm batches the token-in flags in every token-back mode.
    if (
        token_back_mode == "standalone_warps"  # nosec B105 -- mode name, not a credential
        and flag_batch != 1
        and combine_dedup is not True
    ):
        raise ValueError(
            f"token_back_mode='standalone_warps' requires flag_batch == 1 without combine_dedup, "
            f"got {flag_batch}."
        )

    if (not isinstance(epi_flag_batch, (tuple, list))) or len(epi_flag_batch) != 2:
        raise ValueError(f"epi_flag_batch must be a 2-tuple (fc1, fc2), got {epi_flag_batch!r}.")
    max_epi_flag_batch = 4 if sm_version == 107 else _FLAG_BATCH_MAX
    for v in epi_flag_batch:
        if (not isinstance(v, int)) or isinstance(v, bool) or not (1 <= v <= max_epi_flag_batch):
            raise ValueError(
                f"epi_flag_batch entries must be ints in [1, {max_epi_flag_batch}] "
                f"(epilogue clamp range), got {epi_flag_batch!r}."
            )

    if token_back_ready_granularity not in _TOKEN_BACK_READY_GRANULARITIES:
        raise ValueError(
            f"token_back_ready_granularity must be one of "
            f"{_TOKEN_BACK_READY_GRANULARITIES}, got {token_back_ready_granularity!r}."
        )
    if token_back_ready_granularity == "token_tile":  # nosec B105 -- scheduler mode name, not a credential
        # Mirrors the kernel's own guard (kernel_src/*/inference/mega/
        # block_scaled_swap_ab_mega_moe_kernel.py, _validate_geometry). Checking
        # it HERE is the point of putting the granularity in the tuple: the
        # kernel raises at build time, which is a crash, while enumeration wraps
        # every candidate in this function and simply drops what fails. The
        # kernel-side copy stays as the backstop for hand-supplied tactics.
        #
        # Two of the kernel's nine conditions are not tactic-local and are not
        # re-checked here:
        #   quant_kind == nvfp4     -- this op's ProblemDesc hardcodes nvfp4.
        #   not reduce_topk_in_kernel -- implied transitively: token_tile
        #     requires use_bulk_fc2_store, and get_valid_tactics already drops
        #     every bulk candidate when in_kernel_fc2_reduce is set.
        unmet = []
        if work_id_mode != "atomic_counter":
            unmet.append(f"work_id_mode={work_id_mode!r} (need 'atomic_counter')")
        if token_back_mode not in ("standalone_warps", "reuse_dispatch_warps"):
            # hybrid_warps (dedup only) is excluded through combine_dedup's 'expert' granularity.
            unmet.append(
                f"token_back_mode={token_back_mode!r} "
                f"(need 'standalone_warps' or 'reuse_dispatch_warps')"
            )
        if mma_tiler[0] != 256:
            unmet.append(f"mma_tiler_mnk[0]={mma_tiler[0]} (need 256, i.e. use_2cta_instrs)")
        if not use_bulk_fc2_store:
            unmet.append("use_bulk_fc2_store=False (need True, FC2 TMA stores)")
        if unmet:
            raise ValueError(
                "token_back_ready_granularity='token_tile' is unmet by: " + "; ".join(unmet)
            )

    if not isinstance(combine_dedup, bool):
        raise ValueError(f"combine_dedup must be bool, got {combine_dedup!r}.")
    if token_back_mode == "hybrid_warps" and not combine_dedup:  # nosec B105 -- mode, not a credential
        raise ValueError("token_back_mode='hybrid_warps' exists only with combine_dedup=True.")
    if combine_dedup:
        # Tactic-local half of the kernel's combine_dedup guard; the problem-level
        # half (top-k at FC1, BF16 combine, world size <= 32, no fused shared expert)
        # raises at construction.
        unmet = []
        if sm_version not in (100, 103, 107):
            unmet.append(f"SM{sm_version} (need an SM100, SM103 or SM107 generic kernel)")
        if token_back_mode == "epi_warps":  # nosec B105 -- token-back mode name, not a credential
            unmet.append(
                "token_back_mode='epi_warps' (need 'standalone_warps', 'reuse_dispatch_warps' "
                "or 'hybrid_warps')"
            )
        if not use_bulk_fc2_store:
            unmet.append("use_bulk_fc2_store=False (need True, FC2 staged in SMEM)")
        if token_back_ready_granularity != "expert":  # nosec B105 -- scheduler mode name, not a credential
            unmet.append(
                f"token_back_ready_granularity={token_back_ready_granularity!r} (need 'expert')"
            )
        if unmet:
            raise ValueError("combine_dedup=True is unmet by: " + "; ".join(unmet))

    # type() rather than isinstance(): bool is an int subclass and must not pass as 1.
    if type(epilogue_warpgroups) is not int or epilogue_warpgroups not in (1, 2):
        raise ValueError(f"epilogue_warpgroups must be 1 or 2, got {epilogue_warpgroups!r}.")
    if epilogue_warpgroups == 2:
        # Tactic-local half of the kernel's guard; the gen-phase buckets, whose kernel
        # has one epilogue warpgroup, are refused at construction.
        unmet = []
        if sm_version != 107:
            unmet.append(f"SM{sm_version} (need the SM107 generic kernel)")
        if token_back_mode != "epi_warps":  # nosec B105 -- token-back mode name, not a credential
            unmet.append(f"token_back_mode={token_back_mode!r} (need 'epi_warps')")
        if not use_bulk_fc2_store:
            unmet.append("use_bulk_fc2_store=False (need True, the BF16 FC2 bulk push)")
        if combine_dedup:
            unmet.append("combine_dedup=True (need False)")
        if unmet:
            raise ValueError("epilogue_warpgroups=2 is unmet by: " + "; ".join(unmet))


def _load_balanced_work_ids(
    sm_version: int, load_balance: bool, work_id_mode: str
) -> Tuple[str, ...]:
    """The work-id modes of a hand-written candidate whose own mode is ``work_id_mode``: on
    _ATOMIC_COUNTER_TWIN_SM_VERSIONS a load-balanced (helper-bearing) launch also gets
    atomic-counter work ids, and the autotuner chooses per shape.

    Per-layer dynamic EPLB launches MegaMoE on the full grid while the HALO-Q + TMA copy kernel can
    still hold its auxiliary SMs, so with grid-stride work ids the CTAs that start late keep a
    static share of the tiles.
    """
    if load_balance and sm_version in _ATOMIC_COUNTER_TWIN_SM_VERSIONS:
        return tuple(dict.fromkeys((work_id_mode, "atomic_counter")))
    return (work_id_mode,)


def _atomic_counter_twin(tactic: Tuple, sm_version: int) -> Tuple:
    """``tactic`` with atomic-counter work ids, validated (the fifth canonical field is the
    work-id mode)."""
    fields = tuple(_unpack_tactic(tactic))
    twin = fields[:4] + ("atomic_counter",) + fields[5:]
    validate_megamoe_tactic(twin, sm_version=sm_version)
    return twin


def _expand_megamoe_ready_tactics(
    candidates: list[Tuple], sm_version: int, *, load_balance: bool
) -> list[Tuple]:
    """Return canonical tactics for every legal token-back READY mode."""
    choices = _token_back_ready_granularity_choices(load_balance=load_balance)
    if sm_version == 107 and choices != ("expert",):
        # At every token bucket include a legal local-TMA/atomic-counter
        # base; the curated SM107 candidates otherwise exclude token_tile.
        for cluster, fallback, policy, mode, flag, epi in (
            ([2, 1, 1], None, ("grouped", 512), "reuse_dispatch_warps", 4, (1, 1)),
            ([2, 1, 1], None, ("grouped", 512), "reuse_dispatch_warps", 4, (2, 4)),
            ([2, 1, 1], None, ("grouped", 512), "standalone_warps", 1, (2, 4)),
            ([4, 1, 1], [2, 1, 1], ("phase_interleave", None), "reuse_dispatch_warps", 4, (2, 4)),
            # Fastest on real replica-plan loads under the FP4 combine, with token_tile.
            ([4, 1, 1], [2, 1, 1], ("phase_interleave", None), "standalone_warps", 1, (4, 1)),
        ):
            candidates.append(
                (
                    [256, 256, 256],
                    cluster,
                    fallback,
                    policy,
                    "atomic_counter",
                    mode,
                    True,
                    2,
                    flag,
                    epi,
                )
            )
    expanded = []
    for base in candidates:
        for granularity in choices:
            tactic = (*_unpack_tactic(base)[:_TACTIC_LEN_V4], granularity, False, 1)
            try:
                validate_megamoe_tactic(tactic, sm_version=sm_version)
            except ValueError:
                continue
            if tactic not in expanded:
                expanded.append(tactic)
    return expanded


def enumerate_megamoe_candidate_tactics(
    num_tokens: int,
    sm_version: int = 100,
    *,
    load_balance: bool = False,
) -> List[Tuple]:
    """Return the curated candidate tactic list for the current token bucket.

    Cartesian product over the curated dimension ranges, filtered through
    ``validate_megamoe_tactic``. ``epi_flag_batch`` is fixed per token
    bucket (see ``_epi_flag_batch_for_tokens``).
    """
    epi_flag_batch = _epi_flag_batch_for_tokens(num_tokens)

    if sm_version == 107:
        # The solver admits both 2- and 4-instruction 2x-K stages
        # across M={128,256}, N={64,128,256}, excluding NVFP4 N256/K512.
        # Keep one canonical candidate per geometry: autotune is opt-in, and
        # crossing these ten geometries with every Blackwell host knob would
        # add compile-only duplicates without exposing new Rubin kernel code.
        rubin_tilers = tuple(
            (mma_m, mma_n, mma_k)
            for mma_m in (128, 256)
            for mma_n in (64, 128, 256)
            for mma_k in (256, 512)
            if (mma_n, mma_k) != (256, 512)
        )
        candidates = []
        for mma_tiler in rubin_tilers:
            tactic = (
                list(mma_tiler),
                [2, 1, 1],
                None,
                ("grouped", 512),
                "grid_stride",
                "epi_warps",
                True,
                1,
                4,
                tuple(epi_flag_batch),
            )
            validate_megamoe_tactic(tactic, sm_version=sm_version)
            candidates.append(tactic)

        # Keep one non-bulk candidate for form-B and FP4 combine. Those modes
        # reject peer UBLK, but do not need a second geometry cross-product.
        nonbulk = (
            [256, 256, 256],
            [2, 1, 1],
            None,
            ("grouped", 512),
            "grid_stride",
            "standalone_warps",
            False,
            None,
            1,
            tuple(epi_flag_batch),
        )
        validate_megamoe_tactic(nonbulk, sm_version=sm_version)
        candidates.append(nonbulk)

        # Shared staged-local-TMA and mixed-CGA/phase-interleave paths
        # stay reachable without multiplying the geometry scan.
        if num_tokens >= 2048:
            # With standalone token-back warps (one dispatch flag per batch) the local store
            # is the fastest helper-free tactic under the FP4 combine.
            for token_back_mode, flag_batch in (
                ("reuse_dispatch_warps", 4),
                ("standalone_warps", 1),
            ):
                local_tma = (
                    [256, 256, 256],
                    [2, 1, 1],
                    None,
                    ("grouped", 512),
                    "grid_stride",
                    token_back_mode,
                    True,
                    2,
                    flag_batch,
                    tuple(epi_flag_batch),
                )
                validate_megamoe_tactic(local_tma, sm_version=sm_version)
                candidates.append(local_tma)
        if num_tokens >= 8192:
            mixed = (
                [256, 256, 256],
                [4, 1, 1],
                [2, 1, 1],
                ("phase_interleave", None),
                "atomic_counter",
                "epi_warps",
                True,
                4,
                4,
                tuple(epi_flag_batch),
            )
            validate_megamoe_tactic(mixed, sm_version=sm_version)
            candidates.append(mixed)
        return _expand_megamoe_ready_tactics(candidates, sm_version, load_balance=load_balance)
    if sm_version not in (100, 103):
        raise ValueError(
            f"MegaMoE tactic enumeration supports SM100, SM103, or SM107; got SM{sm_version}."
        )

    candidates: List[Tuple] = []
    for mma_tiler, cluster_shape in _GEOMETRIES:
        for token_back_mode in _TOKEN_BACK_MODES:
            use_bulk = _TOKEN_BACK_STORE_BINDING[token_back_mode]
            for work_id_mode in _WORK_ID_MODE_CANDIDATES:
                for group_hint in _GROUP_HINTS:
                    for flag_batch in _FLAG_BATCHES:
                        tactic = (
                            list(mma_tiler),
                            list(cluster_shape),
                            None,
                            ("grouped", int(group_hint)),
                            work_id_mode,
                            token_back_mode,
                            use_bulk,
                            1 if use_bulk else None,
                            int(flag_batch),
                            tuple(epi_flag_batch),
                        )
                        try:
                            validate_megamoe_tactic(tactic, sm_version=sm_version)
                        except ValueError as e:
                            logger.debug(f"[MegaMoE] dropping candidate tactic {tactic!r}: {e}")
                            continue
                        candidates.append(tactic)

    # Add a bounded set of valid staged and mixed-scheduling candidates rather
    # than crossing every independent tactic axis.
    if num_tokens >= 2048:
        for fc2_tma_stages in (2, 4):
            for work_id_mode in _load_balanced_work_ids(sm_version, load_balance, "grid_stride"):
                tactic = (
                    [256, 256, 256],
                    [2, 1, 1],
                    None,
                    ("grouped", 512),
                    work_id_mode,
                    "epi_warps",
                    True,
                    fc2_tma_stages,
                    4,
                    tuple(epi_flag_batch),
                )
                validate_megamoe_tactic(tactic, sm_version=sm_version)
                candidates.append(tactic)
        # Include the resource-balanced local TMA configuration.
        local_work_id = "atomic_counter" if num_tokens >= 16384 else "grid_stride"
        for work_id_mode in _load_balanced_work_ids(sm_version, load_balance, local_work_id):
            tactic = (
                [256, 256, 256],
                [2, 1, 1],
                None,
                ("grouped", 512),
                work_id_mode,
                "reuse_dispatch_warps",
                True,
                2,
                4,
                tuple(epi_flag_batch),
            )
            validate_megamoe_tactic(tactic, sm_version=sm_version)
            if tactic not in candidates:
                candidates.append(tactic)
    if num_tokens >= 8192:
        tactic = (
            [256, 256, 256],
            [4, 1, 1],
            [2, 1, 1],
            ("phase_interleave", None),
            "atomic_counter",
            "epi_warps",
            True,
            4,
            4,
            tuple(epi_flag_batch),
        )
        validate_megamoe_tactic(tactic, sm_version=sm_version)
        candidates.append(tactic)
    return _expand_megamoe_ready_tactics(candidates, sm_version, load_balance=load_balance)


if IS_CUTLASS_DSL_AVAILABLE:
    # Stricter than ``IS_CUTLASS_DSL_AVAILABLE``: the op needs
    # ``cutlass.torch.from_dlpack``, ``cutlass._mlir`` adapters for the
    # ``SymBufferHost`` struct, ``cute_nvgpu.tcgen05`` for the MMA
    # atoms, and the ported MegaMoE NVFP4 kernel package. A half-
    # installed or older cutlass-dsl wheel exposes ``cutlass.cute`` but
    # is missing one of the above; we catch every such failure so the
    # rest of the ``custom_ops`` package still imports and only this
    # op is unregistered.
    try:
        import cutlass
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as torch_symm_mem
        from cutlass.cute.nvgpu import cpasync, tcgen05  # noqa: F401

        try:
            from cuda.bindings import driver as cuda
        except ImportError:
            from cuda import cuda

        from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.communication.nvlink_domain.symmetric_buffer import (
            SymmetricBufferHost,  # noqa: F401
        )
        from tensorrt_llm._torch.moe.kernels.megamoe_kernels import (  # noqa: F401
            BlackwellInferenceMegaMoE,
            RubinInferenceGenphaseMegaMoE,
            RubinInferenceLocalMegaMoE,
            RubinInferenceMegaMoE,
        )

        IS_MEGAMOE_OP_AVAILABLE = True
    except Exception as _megamoe_import_err:  # pragma: no cover - env-specific
        MEGAMOE_OP_UNAVAILABLE_REASON = (
            f"MegaMoE CuteDSL op registration probe failed with "
            f"{type(_megamoe_import_err).__name__}: {_megamoe_import_err}"
        )
        logger.info(
            "MegaMoE CuteDSL op skipped: %s. Backend ``MegaMoECuteDsl`` "
            "stays uninstalled; ``torch.ops.trtllm."
            "cute_dsl_megamoe_nvfp4_blackwell`` is not registered. The "
            "factory falls back to CutlassFusedMoE.",
            _megamoe_import_err,
        )
        IS_MEGAMOE_OP_AVAILABLE = False


if IS_MEGAMOE_OP_AVAILABLE:
    # Validate default tactics before enabling identity-based validation bypass.
    # If validation fails, retain normal per-call checks rather than failing import.
    for _prevalidate_t in (
        _DEFAULT_TACTIC_DECODE,
        _DEFAULT_TACTIC_MID,
        _DEFAULT_TACTIC_PREFILL_STATIC,
        _DEFAULT_TACTIC_PREFILL_ATOMIC,
        _MEGAMOE_NONBULK_STANDALONE_TACTIC,
    ):
        try:
            validate_megamoe_tactic(_prevalidate_t)
        except Exception as _prevalidate_err:  # pragma: no cover - partial installation
            logger.debug(
                "[MegaMoE] tactic prevalidation skipped (%s); falling back to "
                "per-launch validation.",
                _prevalidate_err,
            )
            _PREVALIDATED_TACTICS.clear()
            break
        _PREVALIDATED_TACTICS.append(_prevalidate_t)

    # ----- Local workspace cache --------------------------------------------
    #
    # ``local_workspace`` is per-rank CUDA-only and sized by
    # ``kernel.get_workspace_sizes()``. It is shape-stable across forward
    # calls (size only depends on kernel construction kwargs), so we cache
    # it per static shape so multiple MoE layers / chunks amortize the
    # allocation. ``shared_workspace`` lives in the symmetric heap for
    # multi-rank and is supplied by the caller (the MegaMoECuteDsl backend's
    # MegaMoeSymmMemProvider carves it out of the rendezvous'd buffer).
    _MEGAMOE_LOCAL_WORKSPACE_CACHE: dict = {}
    # Cache keys allocated during the autotune sweep. Each candidate has a
    # DISTINCT key (workspace SIZE varies with the tactic) and its own workspace
    # (a tmp tail too when it outgrows the shared tmp buffer); persisting all
    # would OOM, so each candidate's workspace is freed when the next one
    # allocates (only the winner is reused).
    _MEGAMOE_TUNING_WORKSPACE_KEYS: set = set()
    # One buffer per device for the generic kernels' per-launch data, their
    # caller-owned tmp buffer (``get_tmp_buffer_bytes``). No launch reads what
    # an earlier one left there, and a rank runs its MegaMoE launches one at a
    # time (a co-resident persistent grid; chunks and layers in stream order),
    # so every bucket, tactic and layer shares it instead of each local
    # workspace carrying its own. The first launch that needs it allocates the
    # largest size a backend noted for the device; it grows to any larger
    # request, but never once a CUDA graph may hold its address; a launch that
    # needs more after that keeps a tmp tail of its own. A tuning candidate uses
    # it when it fits and never grows it (the candidate's workspace is freed
    # with it).
    _MEGAMOE_TMP_ARENA: dict = {}
    # Per device, the largest tmp buffer a backend's launches take. Backends note it when they are
    # built, which the model loader does inside MetaInitMode, where an allocation would be a meta
    # tensor (address 0) that nothing materializes later.
    _MEGAMOE_TMP_ARENA_BYTES: dict = {}

    def _megamoe_device_key(device: Union[str, torch.device]) -> str:
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        return str(device)

    def note_megamoe_tmp_arena_bytes(nbytes: int, device: Union[str, torch.device]) -> None:
        """Make the first allocation of ``device``'s shared tmp buffer at least ``nbytes``."""
        key = _megamoe_device_key(device)
        _MEGAMOE_TMP_ARENA_BYTES[key] = max(_MEGAMOE_TMP_ARENA_BYTES.get(key, 0), int(nbytes))

    class MegaMoeLadderPlan(NamedTuple):
        """The buckets a ladder keeps (ascending, the cap last), what each one's symmetric
        provider takes, which ones read direct inputs or drop padding rows, and the buckets left
        out (``plan_megamoe_ladder``)."""

        buckets: List[int]
        shared_workspace_bytes: Dict[int, int]
        direct_input_buckets: List[int]
        # Buckets whose kernel masks invalid routes, so routes staged as -1 drop their rows.
        padding_drop_buckets: List[int]
        tmp_bytes: int
        dropped: List[int]

    def plan_megamoe_ladder(
        ladder: Sequence[int],
        query: Callable[[int], MegaMoeKernelProperties],
        device: Union[str, torch.device],
    ) -> MegaMoeLadderPlan:
        """Plan the buckets of ``ladder`` (``megamoe_ladder``) from each one's kernel properties
        (``query(bucket)``, as ``query_megamoe_kernel_properties`` returns them for the kernels its
        launches may run). A bucket below the cap whose launches take more tmp buffer than the
        cap's leaves the ladder, so a rung never grows the shared tmp buffer, and the largest kept
        bucket's tmp size is noted for ``device`` (``note_megamoe_tmp_arena_bytes``; "cuda" is the current
        device): the first launch that needs the shared tmp buffer allocates it at that size, so the
        KV-cache estimation run counts it.
        The inputs are rank-identical, so every EP rank keeps the same buckets in the same order."""
        properties = {int(bucket): query(int(bucket)) for bucket in ladder}
        cap_tmp_bytes = properties[int(ladder[-1])].tmp_buffer_bytes
        buckets = [
            bucket
            for bucket, bucket_properties in properties.items()
            if bucket_properties.tmp_buffer_bytes <= cap_tmp_bytes
        ]
        tmp_bytes = int(max(properties[bucket].tmp_buffer_bytes for bucket in buckets))
        if tmp_bytes:
            note_megamoe_tmp_arena_bytes(tmp_bytes, device)
        return MegaMoeLadderPlan(
            buckets=buckets,
            shared_workspace_bytes={
                bucket: int(properties[bucket].shared_workspace_bytes) for bucket in buckets
            },
            direct_input_buckets=[
                bucket for bucket in buckets if properties[bucket].supports_direct_inputs
            ],
            padding_drop_buckets=[
                bucket for bucket in buckets if properties[bucket].masks_invalid_routes
            ],
            tmp_bytes=tmp_bytes,
            dropped=[bucket for bucket in properties if bucket not in buckets],
        )

    def _cached_megamoe_tmp_arena(key: str) -> Optional[torch.Tensor]:
        """The shared tmp buffer cached under device ``key``. One on another device, such as a
        meta tensor made under MetaInitMode (address 0), does not count."""
        arena = _MEGAMOE_TMP_ARENA.get(key)
        return arena if arena is not None and str(arena.device) == key else None

    def reserve_megamoe_tmp_arena(
        nbytes: int, device: Union[str, torch.device]
    ) -> Optional[torch.Tensor]:
        """The shared tmp buffer of ``device``, grown to at least ``nbytes`` (allocated at least at
        the size noted for the device); None when it is smaller and can no longer grow (a CUDA-graph
        capture has seen a MegaMoE launch)."""
        key = _megamoe_device_key(device)
        arena = _cached_megamoe_tmp_arena(key)
        if arena is not None and arena.numel() >= nbytes:
            return arena
        if _MEGAMOE_GRAPH_CAPTURE_SEEN or torch.cuda.is_current_stream_capturing():
            return None
        if arena is not None and arena.is_cuda:
            # Earlier launches, on any stream, may still use the smaller buffer: wait for them
            # before dropping it.
            torch.cuda.synchronize(arena.device)
        nbytes = max(int(nbytes), _MEGAMOE_TMP_ARENA_BYTES.get(key, 0))
        arena = torch.empty(nbytes, dtype=torch.uint8, device=device)
        if arena.is_cuda and arena.data_ptr() % 128 != 0:
            raise RuntimeError("MegaMoE-CuteDSL: the shared tmp buffer must be 128-byte aligned.")
        _MEGAMOE_TMP_ARENA[key] = arena
        return arena

    def _megamoe_tmp_view(local_workspace: torch.Tensor, kernel: Any) -> Optional[torch.Tensor]:
        """The tmp buffer of a launch of ``kernel``: the tail of its local workspace if it has one,
        else the shared buffer; None for a kernel without one."""
        tmp_offset, tmp_bytes = _megamoe_tmp_buffer_span(kernel)
        if not tmp_bytes:
            return None
        if local_workspace.numel() >= tmp_offset + tmp_bytes:
            return local_workspace[tmp_offset:]
        arena = reserve_megamoe_tmp_arena(tmp_bytes, local_workspace.device)
        if arena is None:
            raise RuntimeError(
                "MegaMoE-CuteDSL: the shared tmp buffer shrank below a local workspace's need."
            )
        return arena

    # Cache runners by constructor inputs, except while the AutoTuner profiles
    # an autotune opt-in. Reset profiling scratch on reuse and overwrite READY
    # inputs for every call.
    _MEGAMOE_RUNNER_CACHE: dict = {}

    @functools.lru_cache(maxsize=1)
    def _cute_launch_helpers():
        """Import the cutlass-dsl launch surface once per process and build the
        tensor/pointer converters (hoisted out of forward(); lazy so the
        module imports without cutlass-dsl / a GPU)."""
        import cutlass
        import cutlass.cute as cute
        import cutlass.torch as cutlass_torch
        from cutlass.cute.typing import AddressSpace

        from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.communication.nvlink_domain.symmetric_buffer import (
            SymmetricBufferHost as SymBufferHost,
        )

        def to_cute(t, assumed_align=16):
            ct = cutlass_torch.from_dlpack(t, assumed_align=assumed_align)
            return ct.mark_layout_dynamic(leading_dim=cutlass_torch.get_leading_dim(t))

        def to_cute_ptr(t, assumed_align=16):
            return cute.runtime.make_ptr(
                cutlass.Uint8, t.data_ptr(), AddressSpace.gmem, assumed_align=assumed_align
            )

        return to_cute, to_cute_ptr, SymBufferHost, cute

    def _cute_view_key(t: torch.Tensor, assumed_align: int) -> Tuple:
        """Everything a cute view of ``t`` encodes."""
        return (t.data_ptr(), tuple(t.shape), t.stride(), t.dtype, t.device.index, assumed_align)

    def _to_cute_cached(cache: dict, t: torch.Tensor, assumed_align: int = 16):
        """Return the cute view of ``t`` from ``cache``, converting it on a miss.

        The key holds everything the view encodes, so a hit equals a fresh
        conversion even if the address was reused. Only for tensors whose
        layout is fixed (module weights, launch buffers): one entry per tensor.
        """
        key = _cute_view_key(t, assumed_align)
        cute_tensor = cache.get(key)
        if cute_tensor is None:
            cute_tensor = cache[key] = _cute_launch_helpers()[0](t, assumed_align)
        return cute_tensor

    def _to_cute_slot(cache: dict, slot: str, t: torch.Tensor, assumed_align: int = 16):
        """Like ``_to_cute_cached`` but keep only the latest view under ``slot``.

        For a buffer whose live row count changes between iterations but not
        between the layers of one iteration.
        """
        key = _cute_view_key(t, assumed_align)
        entry = cache.get(slot)
        if entry is None or entry[0] != key:
            entry = cache[slot] = (key, _cute_launch_helpers()[0](t, assumed_align))
        return entry[1]

    # cute pointers by (address, alignment): a pointer encodes nothing else, so
    # a hit equals a fresh ``make_ptr``. Bounded because tuning visits many
    # workspaces; a pointer holds no tensor reference.
    _MEGAMOE_CUTE_PTR_CACHE: dict = {}
    _MEGAMOE_CUTE_PTR_CACHE_MAX_ENTRIES = 256

    def _to_cute_ptr_cached(t: torch.Tensor, assumed_align: int = 16):
        key = (t.data_ptr(), assumed_align)
        ptr = _MEGAMOE_CUTE_PTR_CACHE.get(key)
        if ptr is None:
            if len(_MEGAMOE_CUTE_PTR_CACHE) >= _MEGAMOE_CUTE_PTR_CACHE_MAX_ENTRIES:
                _MEGAMOE_CUTE_PTR_CACHE.clear()
            ptr = _MEGAMOE_CUTE_PTR_CACHE[key] = _cute_launch_helpers()[1](t, assumed_align)
        return ptr

    # cuda-python stream wrappers by raw handle.
    _MEGAMOE_CU_STREAMS: dict = {}

    def _current_cu_stream():
        handle = torch._C._cuda_getCurrentRawStream(torch._C._cuda_getDevice())
        stream = _MEGAMOE_CU_STREAMS.get(handle)
        if stream is None:
            stream = _MEGAMOE_CU_STREAMS[handle] = cuda.CUstream(handle)
        return stream

    def _evict_latched_tuning_workspaces() -> None:
        """Pop every tuning-latched local workspace and prune its fence keys.

        Fence keys hold the raw local ptr; if the allocator hands the freed
        block to the next candidate, a stale key would ABA-skip the
        barrier-reset fence and hang the dispatch barrier mid-sweep.
        """
        for stale_key in _MEGAMOE_TUNING_WORKSPACE_KEYS:
            stale_ws = _MEGAMOE_LOCAL_WORKSPACE_CACHE.pop(stale_key, None)
            if stale_ws is not None:
                _stale_ptr = int(stale_ws.data_ptr())
                _megamoe_prune_fenced_keys({k for k in _MEGAMOE_FENCED_KEYS if k[0] == _stale_ptr})
        _MEGAMOE_TUNING_WORKSPACE_KEYS.clear()

    def _get_or_alloc_local_workspace(
        kernel, cache_key: Tuple, device: torch.device, latch_in_tuning_mode: bool = True
    ) -> torch.Tensor:
        cached = _MEGAMOE_LOCAL_WORKSPACE_CACHE.get(cache_key)
        if cached is not None:
            return cached
        # Cache MISS = new (tactic, shape): release any workspace latched for
        # a previously-profiled candidate (never relaunched; profiling is
        # eager, so no captured graph holds the buffer). Within one
        # candidate's multi-launch profiling the key HITs, so nothing is
        # freed mid-candidate; outside tuning the latch set is empty.
        if _MEGAMOE_TUNING_WORKSPACE_KEYS:
            _evict_latched_tuning_workspaces()
        local_bytes, _ = kernel.get_workspace_sizes()
        # The kernel's caller-owned tmp buffer (per-launch data, never zeroed)
        # comes from the shared tmp buffer (``reserve_megamoe_tmp_arena``). One
        # the shared buffer cannot hold (a tuning candidate, which must not grow
        # it, or a launch after a capture) is the 128-byte-aligned tail of this
        # allocation instead, so it shares the local workspace's lifetime, cache
        # eviction and captured address.
        tmp_offset, tmp_bytes = _megamoe_tmp_buffer_span(kernel)
        latched = latch_in_tuning_mode and AutoTuner.get().is_tuning_mode
        if not tmp_bytes:
            own_tmp = False
        elif latched:
            arena = _cached_megamoe_tmp_arena(_megamoe_device_key(device))
            own_tmp = arena is None or arena.numel() < tmp_bytes
        else:
            own_tmp = reserve_megamoe_tmp_arena(tmp_bytes, device) is None
        # Only the atomic counters need zeroing (a stray negative byte hangs
        # spin_wait at 100% SM); the multi-GiB bulk is overwritten every launch
        # (full ``torch.zeros`` = huge wasted memset). Zero the leading counter
        # prefix plus the persisted ``nvlink_barrier_counter``, deliberately
        # OUTSIDE that prefix so the device tail-reset never touches it.
        local_workspace = torch.empty(
            tmp_offset + tmp_bytes if own_tmp else local_bytes, dtype=torch.uint8, device=device
        )
        if local_workspace.data_ptr() % 128 != 0:
            raise RuntimeError("MegaMoE-CuteDSL: the local workspace must be 128-byte aligned.")
        _lead = int(kernel.require_zero_workspace_leading_bytes[0])
        local_workspace[:_lead].zero_()
        _bc_off, _bc_n, _, _, _ = _megamoe_barrier_reset_slices(kernel)
        if _bc_off != 0 or _bc_n > _lead:
            local_workspace[_bc_off : _bc_off + _bc_n].zero_()
        _MEGAMOE_LOCAL_WORKSPACE_CACHE[cache_key] = local_workspace
        # ``latch_in_tuning_mode=False`` (tactic_autotune opted OUT): launches
        # inside a global autotune() are real fallback-tactic runs, not sweep
        # candidates, so their workspaces must persist.
        if latched:
            _MEGAMOE_TUNING_WORKSPACE_KEYS.add(cache_key)
        return local_workspace

    # ----- Symmetric-memory provider (NVSHMEM-equivalent) -------------------
    #
    # PyTorch's ``torch.distributed._symmetric_memory`` is an NVSHMEM-equivalent
    # symmetric-heap provider built on cuMem APIs. It exposes per-rank buffer
    # pointers (``handle.buffer_ptrs``) which we use to populate the
    # ``SymBufferHost(offsets, rank_idx, num_max_ranks)`` payload
    # the MegaMoE kernel expects.
    #
    # We allocate ONE large symmetric buffer per (group, layout_key) and
    # carve out fixed-size regions for activation / activation_sf /
    # topk_weights / combine_output / shared_workspace. All ranks have
    # identical region offsets inside the buffer, so peer_offsets =
    # [handle.buffer_ptrs[r] - local_base for r in range(world_size)]
    # correctly maps any region's local pointer to its peer counterpart.
    #
    # Cache lives at module scope so multiple MoE layers with the same
    # (group, layout) share the same allocation (mirrors
    # ``_MEGA_MOE_SYMM_BUFFER_CACHE`` in ``mega_moe_deepgemm.py``).
    _MEGAMOE_SYMM_PROVIDER_CACHE: dict = {}

    @dataclasses.dataclass
    class MegaMoeSymmRegions:
        """User-domain symmetric tensors carved out of a single rendezvous'd
        buffer. All views share the same underlying allocation, so they
        share ``peer_offsets``.

        ``base_buf`` is kept alive for the lifetime of the provider; views
        only stay valid while the provider is in the cache.
        """

        base_buf: torch.Tensor
        activation: torch.Tensor  # (max_T, hidden // 2) uint8 (NVFP4 packed)
        # Row stride MUST equal kernel's ``sf_uint32_per_token * 4 ==
        # ceil(hidden / 64) * 4 == megamoe_activation_sf_bytes_per_row(hidden)``;
        # ``hidden // 16`` is short by 2 bytes for hidden % 64 != 0
        # (1568, 1632, 2080, ...) and triggers a host copy_ shape
        # mismatch in the backend's ``_stage_inputs``. See dispatch
        # kernel sf_addr formula in dispatch_kernel.py.
        activation_sf: torch.Tensor  # (max_T, sf_bytes_per_row) uint8 (FP8 SF)
        topk_weights: torch.Tensor  # (max_T, num_topk) float32
        # (max_T, 1, hidden): both reduction forms collapse the top-k axis in-op.
        combine_output: torch.Tensor
        shared_workspace: torch.Tensor  # (shared_ws_bytes,) uint8
        peer_offsets: Tuple[int, ...]  # symmetric peer-pointer deltas
        rank: int
        world_size: int

    class MegaMoeSymmMemProvider:
        """Allocate + carve symmetric-memory regions for MegaMoE multi-rank
        execution.

        The provider is bound to a ProcessGroup (the EP sub-world the
        kernel exchanges over) and a layout key (hidden, num_topk,
        max_tokens_per_rank, output_dtype, shared_workspace_bytes). It
        survives across MoE layers with identical layouts so the
        expensive ``torch_symm_mem.rendezvous`` collective only runs
        once per build.

        ``MegaMoECuteDsl.create_weights`` constructs the provider via
        :func:`get_megamoe_symm_provider` at build time, so every EP
        rank crosses the (collective) ``torch_symm_mem.rendezvous``
        in lockstep before any forward call. ``run_moe`` only consumes
        the cached :class:`MegaMoeSymmRegions`; doing the rendezvous
        at forward time would risk deadlocking under PP / layer-skip
        and is forbidden by the design contract.
        """

        # Alignment in bytes between region boundaries. 128 B keeps each
        # region aligned to the TMA load requirement; matches the
        # alignment used for blocked_scale / FP8 SF inside the kernel.
        _REGION_ALIGN = 128

        def __init__(
            self,
            *,
            process_group,
            world_size: int,
            rank: int,
            hidden_size: int,
            max_tokens_per_rank: int,
            num_topk: int,
            output_dtype: torch.dtype,
            shared_workspace_bytes: int,
        ) -> None:
            if not (dist.is_available() and dist.is_initialized()):
                raise RuntimeError("MegaMoeSymmMemProvider requires torch.distributed initialized.")
            if process_group is None:
                raise ValueError(
                    "MegaMoeSymmMemProvider requires a non-None process_group "
                    "(MegaMoECuteDsl resolves this from mapping.moe_ep_group_pg)."
                )
            if not hasattr(process_group, "group_name"):
                raise RuntimeError(
                    "MegaMoeSymmMemProvider requires a torch.distributed "
                    "ProcessGroup with a stable group_name. Use Ray / DeviceMesh "
                    "or pass a group created with dist.new_group(...)."
                )

            self.process_group = process_group
            self.group_name = str(process_group.group_name)
            self.world_size = int(world_size)
            self.rank = int(rank)
            self.hidden_size = int(hidden_size)
            self.max_tokens_per_rank = int(max_tokens_per_rank)
            self.num_topk = int(num_topk)
            self.output_dtype = output_dtype
            # Kernel output is unified (T, hidden), so the symmetric combine
            # region is (max_T, 1, hidden). combine_k MUST match the kernel
            # ``combine_output`` shape or the region is silently corrupted.
            self.combine_k = 1

            # Region byte sizes (worst case across launches; staging
            # writes only the live ``T`` rows). NVFP4 packs 2 elems / byte
            # along K so activation rows are hidden // 2 bytes. The SF
            # row width matches the kernel's TMA load expectation
            # ``round_up(ceil(hidden / 16), 4)`` -- naive ``hidden // 16``
            # under-allocates by 2 bytes when ``hidden % 64 != 0`` (e.g.
            # 1568, 1632, 2080).
            act_bytes_per_row = hidden_size // 2
            sf_bytes_per_row = megamoe_activation_sf_bytes_per_row(hidden_size)
            topkw_bytes_per_row = num_topk * 4  # float32
            combine_bytes_per_row = self.combine_k * hidden_size * output_dtype.itemsize

            act_region = pad_up(max_tokens_per_rank * act_bytes_per_row, self._REGION_ALIGN)
            sf_region = pad_up(max_tokens_per_rank * sf_bytes_per_row, self._REGION_ALIGN)
            topkw_region = pad_up(max_tokens_per_rank * topkw_bytes_per_row, self._REGION_ALIGN)
            combine_region = pad_up(max_tokens_per_rank * combine_bytes_per_row, self._REGION_ALIGN)
            shared_region = pad_up(shared_workspace_bytes, self._REGION_ALIGN)

            self._region_offsets: dict = {}
            self._region_sizes: dict = {}
            cursor = 0
            for name, region in (
                ("activation", act_region),
                ("activation_sf", sf_region),
                ("topk_weights", topkw_region),
                ("combine_output", combine_region),
                ("shared_workspace", shared_region),
            ):
                self._region_offsets[name] = cursor
                self._region_sizes[name] = region
                cursor += region
            total_bytes = cursor

            # Enable symm mem on the group exactly once (idempotent).
            torch_symm_mem.enable_symm_mem_for_group(self.group_name)

            device = torch.device(f"cuda:{torch.cuda.current_device()}")
            self._buf = torch_symm_mem.empty(total_bytes, device=device, dtype=torch.uint8)
            # Zero the symmetric buffer once at construction so peers
            # read deterministic 0 in the TMA OOB-fill region (the
            # padded per-row tail). Without this, peers see whatever
            # cuMem mapped, producing silently non-deterministic runs.
            self._buf.zero_()
            # Collective: every rank in the group must call rendezvous
            # in lockstep. Safe at construction because the backend
            # resolves the EP PG before the first run_moe.
            self._handle = torch_symm_mem.rendezvous(self._buf, self.group_name)
            _register_megamoe_symm_buffer(self._buf)
            local_base = int(self._buf.data_ptr())
            self.peer_offsets: List[int] = []
            for r in range(self.world_size):
                peer_ptr = int(self._handle.buffer_ptrs[r])
                self.peer_offsets.append(peer_ptr - local_base)

            # Built on first use per inference-mode state: a view made under
            # inference mode cannot be updated in place outside it.
            self._regions: dict = {}
            # Cute views of these regions, shared by every layer launching on
            # this provider (set as the op's buffer cache by the backend).
            self.cute_views: dict = {}

            logger.debug(
                "[MegaMoeSymmMemProvider] group=%s rank=%d/%d total_bytes=%d "
                "(activation=%d sf=%d topk_weights=%d combine=%d shared=%d)",
                self.group_name,
                self.rank,
                self.world_size,
                total_bytes,
                act_region,
                sf_region,
                topkw_region,
                combine_region,
                shared_region,
            )

        def _region_view(
            self, name: str, shape: Tuple[int, ...], dtype: torch.dtype
        ) -> torch.Tensor:
            offset = self._region_offsets[name]
            numel = 1
            for d in shape:
                numel *= d
            byte_len = numel * dtype.itemsize
            byte_view = self._buf[offset : offset + byte_len]
            return byte_view.view(dtype).view(shape)

        def get_regions(self) -> MegaMoeSymmRegions:
            inference_mode = torch.is_inference_mode_enabled()
            regions = self._regions.get(inference_mode)
            if regions is None:
                regions = self._regions[inference_mode] = self._build_regions()
            return regions

        def _build_regions(self) -> MegaMoeSymmRegions:
            hidden = self.hidden_size
            max_t = self.max_tokens_per_rank
            top_k = self.num_topk
            combine_k = self.combine_k
            # ``sf_bytes_per_row`` MUST match the byte width used at
            # allocation time (``__init__`` above) and at the backend's
            # ``quantize_input`` output: kernel reads
            # ``ceil(hidden / 64) * 4`` FP8 bytes per token via the
            # ``sf_addr`` formula in dispatch_kernel.py. ``hidden // 16``
            # under-allocates by 2 bytes when hidden % 64 != 0.
            sf_bytes_per_row = megamoe_activation_sf_bytes_per_row(hidden)
            return MegaMoeSymmRegions(
                base_buf=self._buf,
                activation=self._region_view("activation", (max_t, hidden // 2), torch.uint8),
                activation_sf=self._region_view(
                    "activation_sf", (max_t, sf_bytes_per_row), torch.uint8
                ),
                topk_weights=self._region_view("topk_weights", (max_t, top_k), torch.float32),
                combine_output=self._region_view(
                    "combine_output", (max_t, combine_k, hidden), self.output_dtype
                ),
                shared_workspace=self._region_view(
                    "shared_workspace", (self._region_sizes["shared_workspace"],), torch.uint8
                ),
                # A tuple: the regions object is shared across launches.
                peer_offsets=tuple(self.peer_offsets),
                rank=self.rank,
                world_size=self.world_size,
            )

    def _register_megamoe_symm_buffer(buf: torch.Tensor) -> None:
        from tensorrt_llm._torch.memory.monitor import providers

        device_idx = (
            buf.device.index
            if buf.device.index is not None
            else (torch.cuda.current_device() if buf.device.type == "cuda" else 0)
        )
        providers.register_component(providers.SymmMemProvider, buf, device_idx)

    def reregister_megamoe_symm_caches() -> None:
        """Re-register live process-cached MegaMoE symmetric buffers on the active executor."""
        for cache in (_MEGAMOE_SYMM_PROVIDER_CACHE, _MEGAMOE_PROFILING_SCRATCH_CACHE):
            for entry in list(cache.values()):
                buf = getattr(entry, "_buf", None)
                if isinstance(buf, torch.Tensor):
                    _register_megamoe_symm_buffer(buf)

    def get_megamoe_symm_provider(
        *,
        process_group,
        world_size: int,
        rank: int,
        hidden_size: int,
        max_tokens_per_rank: int,
        num_topk: int,
        output_dtype: torch.dtype,
        combine_format: str,
        shared_workspace_bytes: int,
        ugpu_weight_layout: str = "none",
    ) -> MegaMoeSymmMemProvider:
        """Return a cached provider for (group, layout). The cache is
        keyed on the group ``group_name`` plus every layout knob that
        affects allocation size so two MoE layers with the same shape
        share the same symmetric buffer.

        First call from each rank performs the (collective)
        ``torch_symm_mem.rendezvous``; subsequent calls return the
        cached provider with no further collectives.
        """
        if not hasattr(process_group, "group_name"):
            raise RuntimeError(
                "process_group must expose .group_name (ProcessGroup created "
                "via Ray DeviceMesh or dist.new_group). Use ConfigurableMoE "
                "with mapping.moe_ep_group_pg."
            )
        cache_key = (
            str(process_group.group_name),
            int(hidden_size),
            int(max_tokens_per_rank),
            int(num_topk),
            str(output_dtype),
            str(combine_format),
            int(shared_workspace_bytes),
        )
        if ugpu_weight_layout != "none":
            cache_key += (ugpu_weight_layout,)
        cached = _MEGAMOE_SYMM_PROVIDER_CACHE.get(cache_key)
        if cached is not None:
            _register_megamoe_symm_buffer(cached._buf)
            return cached
        provider = MegaMoeSymmMemProvider(
            process_group=process_group,
            world_size=world_size,
            rank=rank,
            hidden_size=hidden_size,
            max_tokens_per_rank=max_tokens_per_rank,
            num_topk=num_topk,
            output_dtype=output_dtype,
            shared_workspace_bytes=shared_workspace_bytes,
        )
        _MEGAMOE_SYMM_PROVIDER_CACHE[cache_key] = provider
        return provider

    # ---- AutoTuner profiling scratch (symmetric, transient) ---------------
    # The kernel's SINGLE ``peer_rank_ptr_mapper`` requires ALL cross-rank
    # tensors to live in one symmetric allocation at consistent offsets; the
    # AutoTuner's regenerated NON-symmetric inputs would peer-map outside any
    # symmetric region (multi-rank IMA). So profiling runs on a SEPARATE
    # symmetric scratch (never the real staging buffer), shared across
    # same-layout layers and freed by ``release_megamoe_profiling_scratch()``.
    _MEGAMOE_PROFILING_SCRATCH_CACHE: dict = {}
    _ACTIVE_MEGAMOE_PROFILING_SCRATCH = None
    # Deferred variant: zero-arg callable returning MegaMoeSymmRegions, set
    # when the scratch is not allocated. The profiling pre-hook calls it only
    # when REAL profiling launches, so a tuning-mode cache HIT never pays the
    # multi-GiB allocation.
    _ACTIVE_MEGAMOE_PROFILING_SCRATCH_FACTORY = None
    # The EP process group of the current launch, set by the backend around an
    # opt-in launch: its tuning collectives run over the group the kernel spans.
    _active_megamoe_tuning_group = None
    # Set by the backend around an opt-in launch given direct (non-symmetric)
    # inputs: a zero-arg callable that stages them into the launch buffers and
    # returns (activation, activation_sf, topk_idx, topk_weights).
    _active_megamoe_direct_input_restage = None

    def get_megamoe_profiling_scratch(
        *,
        process_group,
        world_size: int,
        rank: int,
        hidden_size: int,
        max_tokens_per_rank: int,
        num_topk: int,
        output_dtype: torch.dtype,
        combine_format: str,
        shared_workspace_bytes: int,
    ):
        """Return a cached, transient symmetric scratch provider used ONLY for
        AutoTuner profiling; ``None`` for single-rank."""
        if int(world_size) <= 1:
            return None
        if not hasattr(process_group, "group_name"):
            raise RuntimeError(
                "get_megamoe_profiling_scratch requires a ProcessGroup with "
                ".group_name (mapping.moe_ep_group_pg)."
            )
        cache_key = (
            str(process_group.group_name),
            int(hidden_size),
            int(max_tokens_per_rank),
            int(num_topk),
            str(output_dtype),
            str(combine_format),
            int(shared_workspace_bytes),
        )
        cached = _MEGAMOE_PROFILING_SCRATCH_CACHE.get(cache_key)
        if cached is not None:
            _register_megamoe_symm_buffer(cached._buf)
            return cached
        provider = MegaMoeSymmMemProvider(
            process_group=process_group,
            world_size=world_size,
            rank=rank,
            hidden_size=hidden_size,
            max_tokens_per_rank=max_tokens_per_rank,
            num_topk=num_topk,
            output_dtype=output_dtype,
            shared_workspace_bytes=shared_workspace_bytes,
        )
        _MEGAMOE_PROFILING_SCRATCH_CACHE[cache_key] = provider
        return provider

    # Cute views of the calling module's weights, set by the backend around
    # the op call like the profiling scratch. A cute view keeps its tensor
    # alive, so the module owns the dict and the views never outlive it.
    _ACTIVE_MEGAMOE_CUTE_WEIGHT_CACHE: Optional[dict] = None

    def set_active_megamoe_cute_weight_cache(cache: Optional[dict]) -> None:
        """Set (``None`` clears) the calling module's cute weight-view cache."""
        global _ACTIVE_MEGAMOE_CUTE_WEIGHT_CACHE
        _ACTIVE_MEGAMOE_CUTE_WEIGHT_CACHE = cache

    # Cute views of the symmetric launch buffers, set by the backend only
    # when activation, activation_sf, topk_weights and the combine output are
    # its provider's regions and topk_idx is its own staging buffer. The
    # provider owns the dict; topk_idx views go to the module's weight cache.
    _ACTIVE_MEGAMOE_CUTE_BUFFER_CACHE: Optional[dict] = None

    def set_active_megamoe_cute_buffer_cache(cache: Optional[dict]) -> None:
        """Set (``None`` clears) the active provider's cute launch-buffer cache."""
        global _ACTIVE_MEGAMOE_CUTE_BUFFER_CACHE
        _ACTIVE_MEGAMOE_CUTE_BUFFER_CACHE = cache

    @dataclasses.dataclass(frozen=True)
    class MegaMoEUnreducedBF16:
        """Borrowed BF16 combine-plane view exposed when MegaMoE skips standalone top-k reduce."""

        combine_plane: torch.Tensor
        topk_idx: torch.Tensor
        num_experts: int
        topk_score: Optional[torch.Tensor]
        shared_output: Optional[torch.Tensor]
        is_live: Callable[[], bool]
        shared_live_row_word: Optional[torch.Tensor] = None
        shared_live_rows: Optional[int] = None

    # Monotonic launch sequence and active-borrowed workspace map so borrowed combine-plane views
    # fail loud if a newer MegaMoE launch overwrites either workspace, with zero dict traffic on
    # regular launches when no borrowed plane is live.
    _MEGAMOE_LAUNCH_SEQ: int = 0
    _MEGAMOE_LAUNCH_EPOCH: dict[int, int] = {}
    # Initialized lazily so CPU-only AST-sliced unit tests can exec host definitions without
    # injecting ``contextvars`` / ``contextlib`` into their stub module globals.
    _ACTIVE_MEGAMOE_UNREDUCED_SLOT: Optional[
        ContextVar[Optional[List[Optional[MegaMoEUnreducedBF16]]]]
    ] = None

    def _get_unreduced_slot_var() -> ContextVar[Optional[List[Optional[MegaMoEUnreducedBF16]]]]:
        global _ACTIVE_MEGAMOE_UNREDUCED_SLOT
        if _ACTIVE_MEGAMOE_UNREDUCED_SLOT is None:
            from contextvars import ContextVar

            _ACTIVE_MEGAMOE_UNREDUCED_SLOT = ContextVar(
                "_ACTIVE_MEGAMOE_UNREDUCED_SLOT", default=None
            )
        return _ACTIVE_MEGAMOE_UNREDUCED_SLOT

    class capture_megamoe_unreduced_bf16:
        """Context manager requesting that the enclosed single-chunk BF16 MegaMoE launch skip
        standalone top-k reduce and populate the yielded one-element list with a
        :class:`MegaMoEUnreducedBF16` view."""

        def __init__(self) -> None:
            self._token: Optional[Token[Optional[List[Optional[MegaMoEUnreducedBF16]]]]] = None

        def __enter__(self) -> List[Optional[MegaMoEUnreducedBF16]]:
            slot: List[Optional[MegaMoEUnreducedBF16]] = [None]
            self._token = _get_unreduced_slot_var().set(slot)
            return slot

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            if self._token is not None:
                _get_unreduced_slot_var().reset(self._token)
                self._token = None

    def set_active_megamoe_profiling_scratch(regions) -> None:
        """Set (``None`` clears) the :class:`MegaMoeSymmRegions` used for
        AutoTuner profiling on the current call (set by the backend around
        the op invocation; consumed inside ``choose_one``)."""
        global _ACTIVE_MEGAMOE_PROFILING_SCRATCH
        _ACTIVE_MEGAMOE_PROFILING_SCRATCH = regions

    def set_active_megamoe_profiling_scratch_factory(factory) -> None:
        """Set (``None`` clears) a zero-arg factory returning the profiling
        scratch regions; used instead of the eager setter when the scratch is
        not allocated. See ``_ACTIVE_MEGAMOE_PROFILING_SCRATCH_FACTORY``."""
        global _ACTIVE_MEGAMOE_PROFILING_SCRATCH_FACTORY
        _ACTIVE_MEGAMOE_PROFILING_SCRATCH_FACTORY = factory

    def set_active_megamoe_direct_input_restage(
        restage: Optional[Callable[[], Tuple[torch.Tensor, ...]]],
    ) -> None:
        """Set (``None`` clears) the staging callback of an opt-in launch with direct inputs."""
        global _active_megamoe_direct_input_restage
        _active_megamoe_direct_input_restage = restage

    def set_active_megamoe_tuning_group(group: Optional[torch.distributed.ProcessGroup]) -> None:
        """Set (``None`` clears) the EP process group of the current launch."""
        global _active_megamoe_tuning_group
        _active_megamoe_tuning_group = group

    def _megamoe_tuning_group(world_size: int) -> torch.distributed.ProcessGroup:
        """The EP process group a multi-rank opt-in launch tunes across.

        The kernel is one collective over the EP ranks, so its tuning
        collectives must span exactly those ranks, not the autotuner's TP group.
        """
        import torch.distributed as dist

        group = _active_megamoe_tuning_group
        group_size = None if group is None else dist.get_world_size(group)
        if group_size != int(world_size):
            raise RuntimeError(
                "MegaMoE-CuteDSL autotune must tune across the EP process group of "
                f"the launch (EP={world_size}); the active tuning group has "
                f"{group_size} ranks (set it with set_active_megamoe_tuning_group)."
            )
        return group

    def release_megamoe_profiling_scratch() -> None:
        """Free all profiling-scratch symmetric buffers (call after warmup);
        profiling re-allocates lazily if it runs again."""
        global _ACTIVE_MEGAMOE_PROFILING_SCRATCH
        global _ACTIVE_MEGAMOE_PROFILING_SCRATCH_FACTORY
        _ACTIVE_MEGAMOE_PROFILING_SCRATCH = None
        _ACTIVE_MEGAMOE_PROFILING_SCRATCH_FACTORY = None
        # Prune fence keys pairing with the dying scratch shared buffers: a
        # future allocation on the recycled VA must re-fence (ABA).
        _dead_shared = {
            int(_p.get_regions().shared_workspace.data_ptr())
            for _p in _MEGAMOE_PROFILING_SCRATCH_CACHE.values()
        }
        if _dead_shared:
            _megamoe_prune_fenced_keys({k for k in _MEGAMOE_FENCED_KEYS if k[1] in _dead_shared})
        _MEGAMOE_PROFILING_SCRATCH_CACHE.clear()
        # EVICT stale local workspaces -- do not merely clear the latch: the
        # latch may hold the LAST LOSER, and a losing default's multi-GiB
        # workspace would shrink the KV-cache budget for the process lifetime.
        # Before the FIRST capture nothing holds raw pointers, so the whole
        # cache is evictable; after a capture only latched entries go.
        if not _MEGAMOE_GRAPH_CAPTURE_SEEN:
            for _key, _ws in list(_MEGAMOE_LOCAL_WORKSPACE_CACHE.items()):
                _ptr = int(_ws.data_ptr())
                _megamoe_prune_fenced_keys({k for k in _MEGAMOE_FENCED_KEYS if k[0] == _ptr})
                del _MEGAMOE_LOCAL_WORKSPACE_CACHE[_key]
            _MEGAMOE_TUNING_WORKSPACE_KEYS.clear()
        else:
            _evict_latched_tuning_workspaces()

    def query_megamoe_kernel_properties(
        *,
        world_size: int,
        num_topk: int,
        num_experts_per_rank: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        expand_intermediate_size_per_partition: int,
        max_tokens_per_rank: int,
        tactic: Optional[Tuple] = None,
        apply_topk_in_fc1: bool = True,
        swiglu_alpha: Optional[float] = None,
        swiglu_beta: Optional[float] = None,
        gate_up_clamp: Optional[float] = None,
        situ_beta: Optional[float] = None,
        situ_linear_beta: Optional[float] = None,
        in_kernel_fc2_reduce: bool = False,
        combine_format: str = "bf16",
        ugpu_weight_layout: str = "none",
        tactic_autotune: bool = False,
        shared_intermediate_size: Optional[int] = None,
        shared_gate_up_clamp: Optional[float] = None,
        reduce_shared_output: bool = False,
    ) -> MegaMoeKernelProperties:
        """Probe the default kernel: its shared workspace bytes, whether it reads its inputs in
        place (direct inputs), and whether its top-k reduce masks routes with an invalid expert
        (``masks_invalid_combine_slots``), so that routes staged as -1 drop their rows.

        With ``tactic_autotune`` the shared workspace also fits every tuning candidate of the key that
        this op accepts (``_megamoe_offered_tactics``). ``tmp_buffer_bytes`` is the largest tmp
        buffer those kernels take (``reserve_megamoe_tmp_arena``). ``shared_intermediate_size`` (with
        ``shared_gate_up_clamp`` and, on SM107, ``reduce_shared_output``) probes the kernels with the
        fused FP8 shared expert, as the op builds them.
        """

        sm_version = get_sm_version()
        if ugpu_weight_layout != "none" and _megamoe_ugpu_is_genphase(max_tokens_per_rank):
            if tactic is not None and _unpack_tactic(tactic) != _unpack_tactic(
                _megamoe_ugpu_tactic()
            ):
                raise ValueError("Localized MegaMoE weights require the fixed uGPU tactic")
            tactic = _megamoe_ugpu_tactic()
        # The fused shared expert's kernel inputs, as the runner passes them (empty without one).
        shared_common = {}
        if shared_intermediate_size is not None:
            shared_common = dict(
                shared_intermediate_size=int(shared_intermediate_size),
                shared_gate_up_clamp=(
                    None if shared_gate_up_clamp is None else float(shared_gate_up_clamp)
                ),
                reduce_shared_output=bool(reduce_shared_output),
                **(dict(_megamoe_sm107_shared_impl()) if sm_version == 107 else {}),
            )
        use_default_tactic = tactic is None
        problem_key = None
        if use_default_tactic:
            problem_key = _megamoe_problem_key(
                sm_version=sm_version,
                world_size=world_size,
                num_topk=num_topk,
                num_experts_per_rank=num_experts_per_rank,
                hidden_size=hidden_size,
                intermediate_size_per_partition=intermediate_size_per_partition,
                expand_intermediate_size_per_partition=expand_intermediate_size_per_partition,
                max_tokens_per_rank=max_tokens_per_rank,
                output_dtype=torch.bfloat16,
                apply_topk_in_fc1=apply_topk_in_fc1,
                swiglu_alpha=swiglu_alpha,
                swiglu_beta=swiglu_beta,
                gate_up_clamp=gate_up_clamp,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                in_kernel_fc2_reduce=in_kernel_fc2_reduce,
                combine_format=combine_format,
            )
            tactic = _default_megamoe_tactic_for_key(
                problem_key,
                num_tokens=max_tokens_per_rank,
            )

        def build(candidate: Tuple):
            validate_megamoe_tactic(candidate, sm_version=sm_version)
            (
                mma_tiler,
                cluster_shape,
                fallback_cluster_shape,
                schedule_policy,
                work_id_mode,
                token_back_mode,
                use_bulk_fc2_store,
                fc2_tma_stages,
                flag_batch,
                epi_flag_batch,
                token_back_ready_granularity,
                combine_dedup,
                epilogue_warpgroups,
            ) = _unpack_tactic(candidate)
            mma_tiler = tuple(mma_tiler)
            (
                launch_cluster_count,
                preferred_cluster_count,
                fallback_cluster_count,
                _,
            ) = _launch_cluster_configuration(
                cluster_shape,
                fallback_cluster_shape,
                sm_version,
            )
            schedule_hint = schedule_policy[1]
            common = dict(
                mma_tiler_mnk=mma_tiler,
                cluster_shape_mnk=tuple(cluster_shape),
                use_2cta_instrs=bool(mma_tiler[0] == 256),
                group_hint=(
                    512
                    if schedule_hint is None or schedule_policy[0] == "decode"
                    else int(schedule_hint)
                ),
                token_padding_block=64,
                sf_padding_block=_SF_PADDING_BLOCK,
                load_balance_mode=(
                    "atomic_counter" if work_id_mode == "atomic_counter" else "static"
                ),
                fallback_cluster_shape_mn=(
                    None if fallback_cluster_shape is None else tuple(fallback_cluster_shape[:2])
                ),
                schedule_policy=tuple(schedule_policy),
                work_id_mode=str(work_id_mode),
                launch_cluster_count=launch_cluster_count,
                preferred_cluster_count=preferred_cluster_count,
                fallback_cluster_count=fallback_cluster_count,
                fc2_tma_stages=fc2_tma_stages,
                static_expert_shape=(
                    num_experts_per_rank,
                    expand_intermediate_size_per_partition,
                    hidden_size,
                ),
                world_size=int(world_size),
                num_topk=int(num_topk),
                max_tokens_per_rank=int(max_tokens_per_rank),
                hidden=int(hidden_size),
                fc2_output_dtype=cutlass.BFloat16,
                in_kernel_fc2_reduce=bool(in_kernel_fc2_reduce),
                token_back_mode=str(token_back_mode),
                token_back_ready_granularity=str(token_back_ready_granularity),
                combine_dedup=bool(combine_dedup),
                epilogue_warpgroups=int(epilogue_warpgroups),
                non_ubulk_fc2_store=(not bool(use_bulk_fc2_store)),
                flag_batch=int(flag_batch),
                epi_flag_batch=tuple(epi_flag_batch),
                apply_topk_in_fc1=bool(apply_topk_in_fc1),
                swiglu_alpha=(None if swiglu_alpha is None else float(swiglu_alpha)),
                swiglu_beta=(None if swiglu_beta is None else float(swiglu_beta)),
                gate_up_clamp=(None if gate_up_clamp is None else float(gate_up_clamp)),
                situ_beta=(None if situ_beta is None else float(situ_beta)),
                situ_linear_beta=(None if situ_linear_beta is None else float(situ_linear_beta)),
                weight_evict_first=_megamoe_weight_evict_first(
                    sm_version, max_tokens_per_rank, num_topk, num_experts_per_rank
                ),
                **shared_common,
                **_LOCKED_KERNEL_KWARGS,
            )
            return _construct_megamoe_kernel(
                sm_version=sm_version,
                common=common,
                combine_format=combine_format,
                ugpu_weight_layout=ugpu_weight_layout,
            )

        # One construction per tactic and query, a refusal included.
        built = {}

        def build_once(candidate: Tuple):
            name = repr(_unpack_tactic(candidate))
            if name not in built:
                try:
                    built[name] = build(candidate)
                except _MEGAMOE_REFUSED_TACTIC_ERRORS as exc:
                    built[name] = exc
            if isinstance(built[name], Exception):
                raise built[name]
            return built[name]

        offered_lists = []
        if problem_key is None:
            probe, _ = _resolve_megamoe_kernel_tactic(
                tactic, allow_fallback=False, build=build_once
            )
        else:
            # The workspace serves every tactic a launch of this key may run: the offered list's
            # default, or the whole list when tuning, of each launch variant (helper experts are
            # only known per launch). The key's own list, the first, starts with its default as
            # resolved, so a refused default is resolved once and the probe is what launches.
            for key in _megamoe_launch_variant_keys(problem_key, tuning=bool(tactic_autotune)):
                # A fused shared expert may refuse tactics the plain kernel takes.
                cache_key = (
                    key,
                    ugpu_weight_layout,
                    bool(tactic_autotune),
                    tuple(sorted(shared_common.items())),
                )
                offered = _MEGAMOE_OFFERED_TACTICS_CACHE.get(cache_key)
                if offered is None:
                    offered = _MEGAMOE_OFFERED_TACTICS_CACHE[cache_key] = _megamoe_offered_tactics(
                        key,
                        build=build_once,
                        allow_fallback=ugpu_weight_layout == "none",
                        shortlist=bool(tactic_autotune),
                    )
                offered_lists.append(offered)
            # This query builds no fused FP8 shared expert (SM100 / SM103), under which the kernel
            # refuses combine dedup and a dedup default runs without it, so the workspace also fits
            # that form.
            default = offered_lists[0][0]
            if default[11] and sm_version in (100, 103):
                offered_lists.append((_megamoe_without_combine_dedup(default),))
            probe = build_once(default)
        # The probe MUST build the SAME kernel that runs (same combine_format):
        # otherwise the provider carves an undersized shared region and the
        # combine staging writes OOB (single-rank IMA; EP>1 looks like a hang).
        _, shared_bytes = probe.get_workspace_sizes()
        tmp_bytes = _megamoe_tmp_buffer_span(probe)[1]
        for offered in offered_lists:
            for candidate in offered:
                kernel = build_once(candidate)
                shared_bytes = max(shared_bytes, kernel.get_workspace_sizes()[1])
                tmp_bytes = max(tmp_bytes, _megamoe_tmp_buffer_span(kernel)[1])
        return MegaMoeKernelProperties(
            shared_workspace_bytes=int(shared_bytes),
            supports_direct_inputs=isinstance(probe, RubinInferenceGenphaseMegaMoE),
            masks_invalid_routes=bool(getattr(probe, "masks_invalid_combine_slots", False)),
            tmp_buffer_bytes=int(tmp_bytes),
        )

    def _megamoe_autotune_num_tokens(shapes: List[torch.Size]) -> int:
        """Shape-derivation rule: the activation token count (input[0] dim0)
        drives every other tensor's leading axis.

        Module-scope on purpose: ConstraintSpec hashes include the callable
        and the AutoTuner lru_caches on it; a per-call closure would defeat
        memoization and leak cache entries."""
        return shapes[0][0]

    class _MegaMoeWorkloadInputs(list):
        """A profiling workload's inputs and its per-rank live tokens, which also set a fused shared
        expert's rows: a launch otherwise takes them from its ``shared_num_tokens`` argument."""

        def __init__(self, inputs: List[torch.Tensor], live_tokens: int) -> None:
            super().__init__(inputs)
            self.live_tokens = live_tokens

    class _MegaMoeLaunch(NamedTuple):
        """A launch prepared by ``Sm100MegaMoENvfp4Runner._prepare_launch``, not yet fenced or run."""

        kernel: Any
        local_workspace: torch.Tensor
        shared_workspace: torch.Tensor
        runtime_kwargs: dict
        compiled: Any
        combine_output: torch.Tensor
        capturing: bool
        unreduced_slot: Optional[List[Optional[MegaMoEUnreducedBF16]]]
        tmp_buffer: Optional[torch.Tensor]

    class Sm100MegaMoENvfp4Runner(TunableRunner):
        """TunableRunner for the MegaMoE CuteDSL NVFP4 kernels.

        The class name is retained for internal cache and test compatibility;
        construction dispatches to the active SM100/SM103/SM107 kernel.

        Owns a process-global ``kernel_cache`` keyed on the full
        ``(static_shape + tactic)`` tuple so multiple MoE layers with
        identical shapes amortize the (expensive) ``cute.compile``.
        ``_kernel_descriptor_cache`` keeps the resolved host-side kernel
        descriptor per (static shape + tactic + fallback policy) so
        ``forward`` does not rebuild the token-comm / scheduler / epilogue /
        workspace plan on every call.
        ``get_valid_tactics`` offers the key's default and, for the BF16
        combine, its region shortlist (the curated enumeration for the other
        combines), each validated against the kernel-side constraints.
        """

        # Keep metadata with its successful compiled kernel; failed traces are not cached.
        kernel_cache: dict = {}
        # Module-scope resolved (kernel descriptor, tactic) cache, same sharing.
        _kernel_descriptor_cache: dict = {}

        def __init__(
            self,
            *,
            world_size: int,
            local_rank: int,
            num_topk: int,
            num_experts_per_rank: int,
            hidden_size: int,
            intermediate_size_per_partition: int,
            expand_intermediate_size_per_partition: int,
            max_tokens_per_rank: int,
            output_dtype: torch.dtype,
            apply_topk_in_fc1: bool = True,
            swiglu_alpha: Optional[float] = None,
            swiglu_beta: Optional[float] = None,
            gate_up_clamp: Optional[float] = None,
            situ_beta: Optional[float] = None,
            situ_linear_beta: Optional[float] = None,
            in_kernel_fc2_reduce: bool = False,
            combine_format: str = "bf16",
            tactic_autotune: bool = False,
            shared_intermediate_size: Optional[int] = None,
            shared_gate_up_clamp: Optional[float] = None,
            helper_expert_count: int = 0,
            ugpu_weight_layout: str = "none",
            ready_generation_from_device: bool = False,
            reduce_shared_output: bool = False,
            shared_impl: Optional[tuple] = None,
        ) -> None:
            super().__init__()
            if (sm_version := get_sm_version()) not in (100, 103, 107):
                raise ValueError(
                    f"MegaMoE NVFP4 requires SM100, SM103, or SM107; got SM{sm_version}."
                )
            if num_experts_per_rank <= 0:
                raise ValueError(
                    f"num_experts_per_rank must be positive, got {num_experts_per_rank}"
                )
            if max_tokens_per_rank <= 0:
                raise ValueError(f"max_tokens_per_rank must be positive, got {max_tokens_per_rank}")
            if output_dtype != torch.bfloat16:
                raise ValueError(f"MegaMoE NVFP4 only supports bfloat16 output; got {output_dtype}")
            self.ugpu_weight_layout = ugpu_weight_layout
            self.sm_version = int(sm_version)
            self.world_size = int(world_size)
            self.local_rank = int(local_rank)
            self.num_topk = int(num_topk)
            self.num_experts_per_rank = int(num_experts_per_rank)
            self.hidden_size = int(hidden_size)
            self.intermediate_size_per_partition = int(intermediate_size_per_partition)
            self.expand_intermediate_size_per_partition = int(
                expand_intermediate_size_per_partition
            )
            self.max_tokens_per_rank = int(max_tokens_per_rank)
            self.output_dtype = output_dtype
            # Codegen-time modes: they change the generated kernel, so they are
            # part of ``unique_id`` (compile + workspace cache key), never
            # per-call runtime kwargs.
            self.apply_topk_in_fc1 = bool(apply_topk_in_fc1)
            self.swiglu_alpha = None if swiglu_alpha is None else float(swiglu_alpha)
            self.swiglu_beta = None if swiglu_beta is None else float(swiglu_beta)
            self.gate_up_clamp = None if gate_up_clamp is None else float(gate_up_clamp)
            # SiTU constants are baked into the generated kernel exactly like
            # gate_up_clamp, so they are part of unique_id() below.
            self.situ_beta = None if situ_beta is None else float(situ_beta)
            self.situ_linear_beta = None if situ_linear_beta is None else float(situ_linear_beta)
            # Symmetric profiling scratch, set by the op around ``choose_one``
            # so the pre-hook routes cross-rank inputs through symmetric
            # memory; None outside tuning and for single-rank.
            self._profiling_scratch = None
            # Deferred scratch factory; the pre-hook materializes it on the
            # first REAL profiling launch (tuning-mode cache HITs never allocate).
            self._profiling_scratch_factory = None
            # (workload, rows, device) -> (live tokens, routes) of the profiling workloads.
            self._profiling_routes: Dict[Tuple, Tuple[int, torch.Tensor]] = {}
            self.in_kernel_fc2_reduce = bool(in_kernel_fc2_reduce)
            # combine wire format: bf16 / 32e4m3xe8m0 (fp8) / 16e2m1xbf16 (fp4);
            # quantized changes the shared_workspace size, so part of unique_id.
            self.combine_format = str(combine_format)
            # Tactic-autotune opt-in (default OFF). Does NOT change the
            # generated kernel, so deliberately EXCLUDED from unique_id /
            # _tactic_cache_key: opted-in and opted-out runs share caches.
            self.tactic_autotune = bool(tactic_autotune)
            self.weight_evict_first = _megamoe_weight_evict_first(
                self.sm_version, self.max_tokens_per_rank, self.num_topk, self.num_experts_per_rank
            )
            # The fused FP8 shared expert changes the generated kernel and its local workspace.
            self.shared_intermediate_size = (
                None if shared_intermediate_size is None else int(shared_intermediate_size)
            )
            self.shared_gate_up_clamp = (
                None if shared_gate_up_clamp is None else float(shared_gate_up_clamp)
            )
            if reduce_shared_output and (
                self.shared_intermediate_size is None
                or self.sm_version != 107
                or self.in_kernel_fc2_reduce
            ):
                raise ValueError(
                    "reduce_shared_output needs an SM107 fused shared expert and the "
                    "standalone top-k reduce."
                )
            self.reduce_shared_output = bool(reduce_shared_output)
            # SM107 shared tile knobs: codegen-time, so part of unique_id.
            self.shared_impl = (
                (shared_impl if shared_impl is not None else _megamoe_sm107_shared_impl())
                if self.shared_intermediate_size is not None and self.sm_version == 107
                else ()
            )
            # ``S``. CODEGEN-CHANGING: a helper-bearing build carries the READY
            # gate and a static ``H`` boundary in the sched warp, so it MUST NOT
            # share a compile-cache entry with the ungated baseline.  Hence it
            # is in unique_id() (which _tactic_cache_key wraps).
            self.helper_expert_count = int(helper_expert_count)
            self.ready_generation_from_device = bool(ready_generation_from_device)
            if self.ready_generation_from_device and self.helper_expert_count <= 0:
                raise ValueError("Device READY generation requires helper slots")
            # Per-launch READY runtime bundle (device pointer + generation).
            # Set by the op right after construction; never a codegen input.
            self._helper_ready_flags = None
            self._helper_ready_generation = 0
            self._helper_ready_generation_tensor = None
            # Per-launch live-row word of the fused shared expert (int32[1] on the device), set by the op like the
            # READY bundle; never a codegen input.
            self._shared_live_row_word = None

        def unique_id(self):
            # local_rank is intentionally excluded: every EP rank must run the
            # SAME tactic and COLLECTIVE tuning compares timings by cache key
            # across ranks, so the key MUST be rank-identical. world_size stays so
            # single-rank and multi-rank never share entries. The key depends
            # only on constructor inputs, so each runner builds it once.
            key = self.__dict__.get("_unique_id")
            if key is None:
                key = self._unique_id = self._build_unique_id()
            return key

        def _build_unique_id(self):
            key = self._tactic_lookup_key()
            if self.shared_intermediate_size is not None:
                key = (
                    *key,
                    ("shared_fp8", self.shared_intermediate_size, self.shared_gate_up_clamp),
                )
                if self.sm_version == 107:
                    key = (*key, ("shared_sm107", self.reduce_shared_output, self.shared_impl))
            if self.ugpu_weight_layout != "none":
                key = (*key, self.ugpu_weight_layout)
            return key

        def _tactic_lookup_key(self):
            """The problem key of the default tactic tables, which the fused shared expert shares."""
            key = self.__dict__.get("_tactic_key")
            if key is None:
                key = self._tactic_key = self._build_tactic_key()
            return key

        def _build_tactic_key(self, *, include_helpers: bool = True):
            """Build the problem key; ``include_helpers=False`` keys the shape without helper slots."""
            return _megamoe_problem_key(
                sm_version=self.sm_version,
                world_size=self.world_size,
                num_topk=self.num_topk,
                num_experts_per_rank=(
                    self.num_experts_per_rank
                    if include_helpers
                    else self.num_experts_per_rank - self.helper_expert_count
                ),
                hidden_size=self.hidden_size,
                intermediate_size_per_partition=self.intermediate_size_per_partition,
                expand_intermediate_size_per_partition=(
                    self.expand_intermediate_size_per_partition
                ),
                max_tokens_per_rank=self.max_tokens_per_rank,
                output_dtype=self.output_dtype,
                apply_topk_in_fc1=self.apply_topk_in_fc1,
                swiglu_alpha=self.swiglu_alpha,
                swiglu_beta=self.swiglu_beta,
                gate_up_clamp=self.gate_up_clamp,
                situ_beta=self.situ_beta,
                situ_linear_beta=self.situ_linear_beta,
                in_kernel_fc2_reduce=self.in_kernel_fc2_reduce,
                combine_format=self.combine_format,
                helper_expert_count=self.helper_expert_count if include_helpers else 0,
                ready_generation_from_device=include_helpers and self.ready_generation_from_device,
            )

        def get_valid_tactics(
            self,
            inputs: List[torch.Tensor],
            profile: OptimizationProfile,
            **kwargs,
        ) -> List[Tuple]:
            del profile, kwargs
            num_tokens = int(inputs[0].shape[0])
            problem_key = self._tactic_lookup_key()
            if self.combine_format == "bf16":
                # The key's offered list (resolved default, then the tuning candidates this op
                # builds for the key), resolved once per runner configuration;
                # query_megamoe_kernel_properties(tactic_autotune=True) sizes the provider over it.
                cache_key = ("offered", self.unique_id(), problem_key)
                offered = self.__class__._kernel_descriptor_cache.get(cache_key)
                if offered is None:
                    offered = _megamoe_offered_tactics(
                        problem_key,
                        build=self._build_kernel_once,
                        allow_fallback=self.ugpu_weight_layout == "none",
                    )
                    self.__class__._kernel_descriptor_cache[cache_key] = offered
                return list(offered)
            default_tactic = _default_megamoe_tactic_for_key(problem_key, num_tokens=num_tokens)
            # The quantized combines tune the curated enumeration: their shared workspace does not
            # depend on the tactic, so the provider sized for the default fits every candidate.
            candidates = enumerate_megamoe_candidate_tactics(
                num_tokens,
                sm_version=self.sm_version,
                load_balance=self.helper_expert_count > 0,
            )
            # FP4 only rejects peer UBLK; local TMA supports its packed payload. Fields 5/6 are
            # token-back mode and use_bulk_fc2_store respectively.
            if self.combine_format.startswith("16e2m1"):
                candidates = [
                    t
                    for t in candidates
                    if not (_unpack_tactic(t)[6] and _unpack_tactic(t)[5] == "epi_warps")
                ]
            defaults = [default_tactic]
            if self.helper_expert_count > 0 and self.sm_version in _ATOMIC_COUNTER_TWIN_SM_VERSIONS:
                defaults.append(_atomic_counter_twin(default_tactic, self.sm_version))
            candidates.extend(tactic for tactic in defaults if tactic not in candidates)
            choices = _token_back_ready_granularity_choices(
                load_balance=self.helper_expert_count > 0
            )
            return [t for t in candidates if _unpack_tactic(t)[10] in choices]

        def _autotuner_inputs_pre_hook(self, inputs: List[torch.Tensor]) -> List[torch.Tensor]:
            """Sanitize ONLY the autotuner-regenerated fake inputs.

            AutoTuner rebuilds inputs 0-3 and 11; the static inputs (4-10) are
            the caller's REAL weights/scales, passed by reference -- filling
            those would clobber them. ON topk_idx uses rank-balanced power-law
            physical routes; OFF keeps round-robin. SF / weights use 1.0, NOT 0
            (SF==0 degenerates the GEMMs and skews tactic timing).
            """
            # Runs ONLY on a real profiling MISS (a tuning-mode cache HIT
            # early-returns in choose_one), so materializing the DEFERRED
            # scratch here keeps cache-hitting forwards allocation-free. The
            # factory's collective rendezvous is safe: COLLECTIVE lockstep tuning
            # gets every EP rank to this pre-hook before any coupled launch.
            if self._profiling_scratch is None and self._profiling_scratch_factory is not None:
                self._profiling_scratch = self._profiling_scratch_factory()
            if self._profiling_scratch is None and self.world_size > 1:
                # Multi-rank profiling without symmetric scratch would peer-map
                # non-symmetric tensors: cross-rank IMA. Fail loud.
                raise RuntimeError(
                    "MegaMoE-CuteDSL autotune profiling requires the "
                    "symmetric profiling scratch on multi-rank, but none is "
                    "active (and no scratch factory produced one)."
                )
            inputs = list(inputs)
            total_experts = self.num_experts_per_rank * self.world_size
            if total_experts <= 0:
                return inputs

            # topk_idx is consumed LOCALLY (not peer-mapped), so the
            # regenerated tensor stays; just make the fake ids in-range.
            topk_idx = inputs[2]
            if isinstance(topk_idx, torch.Tensor) and topk_idx.dim() == 2:
                T, K = topk_idx.shape
                alpha = _autotune_pl_alpha(self.helper_expert_count)
                valid = synthesize_profiling_topk(
                    num_tokens=T,
                    num_topk=K,
                    num_experts_per_rank=self.num_experts_per_rank,
                    world_size=self.world_size,
                    source_rank=self.local_rank,
                    alpha=alpha,
                    device=topk_idx.device,
                )
                topk_idx.copy_(valid.to(topk_idx.dtype))
                if self.local_rank == 0 and alpha > 0:
                    logger.debug("[MegaMoE] helper-bearing autotune workload prepared")

            scratch = self._profiling_scratch
            if scratch is not None:
                # Multi-rank: route the CROSS-RANK inputs through the symmetric
                # scratch (sliced to the regenerated token count) so the peer
                # mapper resolves inside a symmetric region; staging untouched.
                m = int(inputs[0].shape[0])
                act = scratch.activation[:m]
                act.copy_(inputs[0].view(torch.uint8))
                inputs[0] = act.view(inputs[0].dtype)

                sf = scratch.activation_sf[:m]
                sf.fill_(0x38)  # raw byte == FP8 1.0
                inputs[1] = sf if inputs[1].dtype == torch.uint8 else sf.view(inputs[1].dtype)

                w = scratch.topk_weights[:m]
                w.fill_(1.0)
                inputs[3] = w

                comb = scratch.combine_output[:m]
                comb.zero_()  # form-B accumulates onto live rows; form-A overwrites
                inputs[11] = comb
                return inputs

            # Single-rank / scratch-disabled: sanitize in place. fill_(1.0) on
            # the FP8 view writes byte 0x38; on a uint8 view write the raw
            # byte. Do NOT fill_(0x38) on the FP8 view -- that is 56.0.
            activation_sf = inputs[1]
            if isinstance(activation_sf, torch.Tensor):
                if activation_sf.dtype == torch.float8_e4m3fn:
                    activation_sf.fill_(1.0)  # FP8 1.0 (exact, byte 0x38)
                else:
                    activation_sf.view(torch.uint8).fill_(0x38)  # raw byte = FP8 1.0
            topk_weights = inputs[3]
            if isinstance(topk_weights, torch.Tensor):
                topk_weights.fill_(1.0)

            return inputs

        def get_tuning_config(self) -> TuningConfig:
            """Tuning config: only the activation token-axis is dynamic.

            Constraints chain activation_sf / topk_idx / topk_weights /
            combine_output to the activation token count, so the
            autotuner does not double-enumerate tile sizes for
            independent token axes.

            Built once per runner and NEVER shared across runners:
            ``inputs_pre_hook`` is bound to THIS runner's ``_profiling_scratch``;
            a hook bound to another runner would mix non-symmetric profiling
            tensors with the live runner's peer offsets (IMA + hang).
            """
            config = self.__dict__.get("_tuning_config")
            if config is not None:
                return config
            config = self._tuning_config = TuningConfig(
                # One profile per capacity bucket: every launch of this runner
                # stages ``max_tokens_per_rank`` activation rows, so that is the
                # only shape a lookup maps to.
                dynamic_tensor_specs=(DynamicTensorSpec(0, 0, (self.max_tokens_per_rank,)),),
                constraint_specs=(
                    ConstraintSpec(1, 0, _megamoe_autotune_num_tokens),  # activation_sf
                    ConstraintSpec(2, 0, _megamoe_autotune_num_tokens),  # topk_idx
                    ConstraintSpec(3, 0, _megamoe_autotune_num_tokens),  # topk_weights
                    # combine_output moved from idx 8 -> 11 after inserting
                    # fc1_alpha(8) / fc2_alpha(9) / fc1_norm_const(10).
                    ConstraintSpec(11, 0, _megamoe_autotune_num_tokens),  # combine_output
                ),
                inputs_pre_hook=self._autotuner_inputs_pre_hook,
                # MUST stay False for multi-rank: cold-L2 rotation clone()s the
                # profiling inputs into NON-symmetric buffers, so the kernel's
                # peer mapping (clone ptr + scratch peer_offsets) resolves
                # outside any symmetric region -> cross-rank IMA while tuning.
                use_cold_l2_cache=False,
                tune_max_num_tokens=self.max_tokens_per_rank,
                # CUDA Graph capture cannot reproduce MegaMoE's runtime
                # peer-pointer table / dispatch-counter view and would
                # spin inside the captured barrier when the autotuner's
                # L2-cache buffers rotate. Plain repeat-loop profiling
                # is correct and only marginally slower.
                use_cuda_graph=False,
                # Ranks couple inside the fused kernel, so every EP rank must
                # profile the SAME tactic in lockstep with identical launch
                # counts, and a launch takes as long as its slowest rank:
                # COLLECTIVE keeps, on every rank, the tactic whose slowest
                # rank is fastest. Its process group (the EP group) is set per
                # tuning call, see ``_megamoe_tuning_group``.
                distributed_tuning_strategy=DistributedTuningStrategy.COLLECTIVE,
                profiling_workloads=self._profiling_workloads(),
                # One untimed launch after each barrier lines the EP ranks up before the timed
                # loop, so decode-sized kernels are not timed with the ranks' barrier skew.
                collective_warmup_launches=1,
                # A launch's host side (tactic resolution, workspace, argument marshalling) takes
                # longer than a decode-sized kernel: queue the whole timed loop before it runs.
                cover_host_launches=True,
            )
            return config

        def _profiling_workloads(self) -> Tuple[Any, ...]:
            """The workloads candidate tactics are timed on: ``MEGAMOE_PROFILING_WORKLOADS``
            for a helper-free runner; a helper-bearing one keeps its load-balanced routes."""
            if self.helper_expert_count > 0:
                return ()
            return tuple(
                functools.partial(self._profiling_workload_inputs, workload)
                for workload in MEGAMOE_PROFILING_WORKLOADS
            )

        def _profiling_workload_inputs(
            self, workload: str, inputs: List[torch.Tensor]
        ) -> List[torch.Tensor]:
            """``inputs`` (after ``_autotuner_inputs_pre_hook``) with the routes, top-k weights
            and output rows of ``workload``; the padded tail routes to no expert, as in serving. The
            workload's live tokens also set a fused shared expert's rows (``_MegaMoeWorkloadInputs``):
            a primed bucket's profiling launch otherwise has none."""
            if workload not in MEGAMOE_PROFILING_WORKLOADS:
                raise ValueError(f"Unknown MegaMoE profiling workload {workload!r}")
            inputs = list(inputs)
            rows = int(inputs[0].shape[0])
            topk_idx = inputs[2]
            key = (workload, rows, str(topk_idx.device))
            cached = self._profiling_routes.get(key)
            if cached is None:
                tokens = rows
                if workload == "bal_partial":
                    tokens = min(
                        rows, megamoe_partial_fill_tokens(self.sm_version, self.max_tokens_per_rank)
                    )
                routes = synthesize_profiling_workload_topk(
                    num_tokens=tokens,
                    rows=rows,
                    num_topk=int(topk_idx.shape[1]),
                    num_experts_per_rank=self.num_experts_per_rank,
                    world_size=self.world_size,
                    source_rank=self.local_rank,
                    hotspot_share=(
                        _MEGAMOE_RECEIVER_HOTSPOT_SHARE if workload == "recv_hotspot" else 0.0
                    ),
                    device=topk_idx.device,
                ).to(topk_idx.dtype)
                cached = self._profiling_routes[key] = (tokens, routes)
            tokens, routes = cached
            topk_idx.copy_(routes)
            inputs[3][:tokens].fill_(1.0)
            inputs[3][tokens:].zero_()
            if tokens < rows:
                # As the backend trims a launch's output to its live rows.
                out_rows = (
                    tokens
                    if self.shared_intermediate_size is None
                    else pad_up(tokens, math.gcd(rows, 128))
                )
                inputs[11] = inputs[11][:out_rows]
            return _MegaMoeWorkloadInputs(inputs, tokens)

        def fallback_tactic(
            self, inputs: List[torch.Tensor], profile: OptimizationProfile, **kwargs
        ) -> Any:
            """The candidate ``tactic=-1`` runs: this runner's default tactic as the launch resolves
            it (a default the op refuses runs its first accepted fallback), or -1."""
            if self.ugpu_weight_layout != "none" and _megamoe_ugpu_is_genphase(
                self.max_tokens_per_rank
            ):
                default = _megamoe_ugpu_tactic()
            else:
                try:
                    _, default = self._resolve_kernel_descriptor(
                        self._default_tactic(int(inputs[0].shape[0])),
                        allow_fallback=self.ugpu_weight_layout == "none",
                    )
                except (ValueError, NotImplementedError):
                    # Nothing builds: tactic=-1 fails like every candidate.
                    return -1
            default = _comparable_megamoe_tactic(default)
            return next(
                (
                    tactic
                    for tactic in self.get_valid_tactics(inputs, profile, **kwargs)
                    if _comparable_megamoe_tactic(tactic) == default
                ),
                -1,
            )

        def prepare_tactic(self, inputs: List[torch.Tensor], tactic: Any, **kwargs) -> None:
            """Build everything a launch of ``tactic`` on ``inputs`` needs (``_prepare_launch``)
            without fencing or running it: a refusal, an allocation or a compile that fails raises
            here, before any rank enters the tactic's collective launch."""
            self._prepare_launch(
                inputs,
                tactic,
                kwargs.get("peer_offsets"),
                kwargs.get("shared_workspace"),
                getattr(inputs, "live_tokens", kwargs.get("shared_num_tokens", 0)),
            )

        def reads_inputs_locally(self, tactic: Any) -> bool:
            """Whether the kernel ``tactic`` runs reads its activation and routing inputs only
            locally (the generation-phase kernel), so they may be non-symmetric tensors."""
            use_default_tactic = tactic == -1 or tactic is None
            if use_default_tactic:
                tactic = self._default_tactic(self.max_tokens_per_rank)
            elif isinstance(tactic, list):
                tactic = tuple(tactic)
            kernel, _ = self._resolve_kernel_descriptor(
                tactic, allow_fallback=use_default_tactic and self.ugpu_weight_layout == "none"
            )
            return isinstance(kernel, RubinInferenceGenphaseMegaMoE)

        def _build_kernel_once(self, tactic: Tuple):
            validate_megamoe_tactic(tactic, sm_version=self.sm_version)
            cached = self.__class__.kernel_cache.get(self._tactic_cache_key(tactic))
            if cached is not None:
                return cached[1]
            (
                mma_tiler,
                cluster_shape,
                fallback_cluster_shape,
                schedule_policy,
                work_id_mode,
                token_back_mode,
                use_bulk_fc2_store,
                fc2_tma_stages,
                flag_batch,
                epi_flag_batch,
                token_back_ready_granularity,
                combine_dedup,
                epilogue_warpgroups,
            ) = _unpack_tactic(tactic)
            (
                launch_cluster_count,
                preferred_cluster_count,
                fallback_cluster_count,
                _,
            ) = _launch_cluster_configuration(
                cluster_shape,
                fallback_cluster_shape,
                self.sm_version,
            )
            schedule_hint = schedule_policy[1]
            common = dict(
                mma_tiler_mnk=tuple(mma_tiler),
                cluster_shape_mnk=tuple(cluster_shape),
                use_2cta_instrs=bool(mma_tiler[0] == 256),
                group_hint=(
                    512
                    if schedule_hint is None or schedule_policy[0] == "decode"
                    else int(schedule_hint)
                ),
                token_padding_block=64,
                sf_padding_block=_SF_PADDING_BLOCK,
                load_balance_mode=(
                    "atomic_counter" if work_id_mode == "atomic_counter" else "static"
                ),
                fallback_cluster_shape_mn=(
                    None if fallback_cluster_shape is None else tuple(fallback_cluster_shape[:2])
                ),
                schedule_policy=tuple(schedule_policy),
                work_id_mode=str(work_id_mode),
                launch_cluster_count=launch_cluster_count,
                preferred_cluster_count=preferred_cluster_count,
                fallback_cluster_count=fallback_cluster_count,
                fc2_tma_stages=fc2_tma_stages,
                static_expert_shape=(
                    self.num_experts_per_rank,
                    self.expand_intermediate_size_per_partition,
                    self.hidden_size,
                ),
                world_size=self.world_size,
                num_topk=self.num_topk,
                max_tokens_per_rank=self.max_tokens_per_rank,
                hidden=self.hidden_size,
                fc2_output_dtype=cutlass.BFloat16,
                in_kernel_fc2_reduce=self.in_kernel_fc2_reduce,
                token_back_mode=str(token_back_mode),
                token_back_ready_granularity=str(token_back_ready_granularity),
                combine_dedup=bool(combine_dedup),
                epilogue_warpgroups=int(epilogue_warpgroups),
                non_ubulk_fc2_store=(not bool(use_bulk_fc2_store)),
                flag_batch=int(flag_batch),
                epi_flag_batch=tuple(epi_flag_batch),
                apply_topk_in_fc1=self.apply_topk_in_fc1,
                swiglu_alpha=self.swiglu_alpha,
                swiglu_beta=self.swiglu_beta,
                gate_up_clamp=self.gate_up_clamp,
                situ_beta=self.situ_beta,
                situ_linear_beta=self.situ_linear_beta,
                weight_evict_first=self.weight_evict_first,
                shared_intermediate_size=self.shared_intermediate_size,
                shared_gate_up_clamp=self.shared_gate_up_clamp,
                **(
                    {"reduce_shared_output": self.reduce_shared_output, **dict(self.shared_impl)}
                    if self.shared_intermediate_size is not None
                    else {}
                ),
                helper_expert_count=self.helper_expert_count,
                **_LOCKED_KERNEL_KWARGS,
            )
            if self.ready_generation_from_device:
                if self.sm_version not in (100, 103):
                    raise RuntimeError("Device READY generation is supported on SM100/103 only")
                common["ready_generation_from_device"] = True
            return _construct_megamoe_kernel(
                sm_version=self.sm_version,
                common=common,
                combine_format=self.combine_format,
                ugpu_weight_layout=self.ugpu_weight_layout,
            )

        def _tactic_cache_key(self, tactic: Tuple) -> Tuple:
            """Hashable cache key over ``unique_id()`` + the full tactic.

            Both the compile cache and the local-workspace cache MUST key on
            the full tactic: the local workspace SIZE varies with it (non-epi
            token_back / atomic_counter add large regions), so an under-keyed
            cache would reuse a wrong-sized buffer -> OOB / 100% SM hang.
            """
            (
                mma_tiler,
                cluster_shape,
                fallback_cluster_shape,
                schedule_policy,
                work_id_mode,
                token_back_mode,
                use_bulk_fc2_store,
                fc2_tma_stages,
                flag_batch,
                epi_flag_batch,
                token_back_ready_granularity,
                combine_dedup,
                epilogue_warpgroups,
            ) = _unpack_tactic(tactic)
            launch_config = _launch_cluster_configuration(
                cluster_shape,
                fallback_cluster_shape,
                self.sm_version,
            )
            return (
                self.unique_id(),
                tuple(mma_tiler),
                tuple(cluster_shape),
                (None if fallback_cluster_shape is None else tuple(fallback_cluster_shape)),
                tuple(schedule_policy),
                str(work_id_mode),
                str(token_back_mode),
                bool(use_bulk_fc2_store),
                fc2_tma_stages,
                int(flag_batch),
                tuple(epi_flag_batch),
                str(token_back_ready_granularity),
                bool(combine_dedup),
                int(epilogue_warpgroups),
                launch_config,
                self.weight_evict_first,
                # The SM-to-die mask is per device, so it stays out of the rank-identical
                # unique_id() but must split these process-wide caches.
                _megamoe_ugpu_die_smid_mask() if self.ugpu_weight_layout != "none" else None,
            )

        def _default_tactic(self, num_tokens: int) -> Tuple:
            """Default tactic of this runner; a subclass with its own kernels overrides it."""
            return _default_megamoe_tactic_for_key(self._tactic_lookup_key(), num_tokens=num_tokens)

        def _resolve_kernel_descriptor(
            self, tactic: Tuple, *, allow_fallback: bool
        ) -> Tuple[Any, Tuple]:
            # Cache static geometry, not this per-launch runner or its tensors.
            # Keep the requested tactic and fallback policy in the key so a
            # rejected heuristic is resolved only once without accepting an
            # invalid explicitly selected tactic.
            key = (self._tactic_cache_key(tactic), allow_fallback)
            cached = self.__class__._kernel_descriptor_cache.get(key)
            if cached is None:
                cached = _resolve_megamoe_kernel_tactic(
                    tactic, allow_fallback=allow_fallback, build=self._build_kernel_once
                )
                self.__class__._kernel_descriptor_cache[key] = cached
            return cached

        def forward(
            self,
            inputs: List[torch.Tensor],
            *,
            tactic: Any = -1,
            peer_offsets: Optional[List[int]] = None,
            shared_workspace: Optional[torch.Tensor] = None,
            shared_num_tokens: int = 0,
            **kwargs,
        ) -> None:
            del kwargs
            launch = self._prepare_launch(
                inputs,
                tactic,
                peer_offsets,
                shared_workspace,
                getattr(inputs, "live_tokens", shared_num_tokens),
            )
            _fkey = self._fence_workspace_pairing(launch)
            launch.compiled(**launch.runtime_kwargs)
            # A different workspace pair may still reuse the tmp arena of a borrowed shared output.
            if _MEGAMOE_LAUNCH_EPOCH and launch.tmp_buffer is not None:
                _MEGAMOE_LAUNCH_EPOCH.pop(launch.tmp_buffer.data_ptr(), None)
            if launch.unreduced_slot is not None:
                launch_kernel = launch.kernel
                local_workspace = launch.local_workspace
                shared_workspace = launch.shared_workspace
                topk_idx, topk_weights = inputs[2], inputs[3]
                global _MEGAMOE_LAUNCH_SEQ
                _MEGAMOE_LAUNCH_SEQ += 1
                epoch = _MEGAMOE_LAUNCH_SEQ
                local_ws_ptr, shared_ws_ptr = _fkey[0], _fkey[1]
                _MEGAMOE_LAUNCH_EPOCH[shared_ws_ptr] = epoch
                _MEGAMOE_LAUNCH_EPOCH[local_ws_ptr] = epoch
                region = launch_kernel.topk_reduce_input_region()
                rows = int(launch.combine_output.shape[0])
                off = int(region["byte_offset"])
                nbytes = int(region["nbytes"])
                plane = torch.as_strided(
                    shared_workspace.view(torch.uint8)[off : off + nbytes].view(torch.bfloat16),
                    (rows, int(self.num_topk), int(self.hidden_size)),
                    tuple(int(s) for s in region["stride"]),
                )
                shared_out = None
                shared_tmp_ptr = None
                shared_live_word = None
                shared_live_rows = None
                if getattr(launch_kernel, "fuse_shared", False):
                    ws = launch_kernel._device_workspace
                    sh_reg = launch_kernel.shared_output_region
                    sh_base = local_workspace.view(torch.uint8)
                    if ws.region(sh_reg).buffer_space == "tmp":
                        if launch.tmp_buffer is None:
                            raise RuntimeError("The deferred shared output requires a tmp workspace.")
                        sh_base = launch.tmp_buffer
                        shared_tmp_ptr = sh_base.data_ptr()
                        _MEGAMOE_LAUNCH_EPOCH[shared_tmp_ptr] = epoch
                    sh_off = int(ws.offset(sh_reg))
                    sh_nbytes = int(ws.nbytes(sh_reg))
                    sh_stride = tuple(int(s) for s in ws.stride(sh_reg))
                    shared_out = torch.as_strided(
                        sh_base[sh_off : sh_off + sh_nbytes].view(torch.bfloat16),
                        (rows, int(self.hidden_size)),
                        sh_stride,
                    )
                    if getattr(launch_kernel, "shared_live_rows", False) and (
                        self._shared_live_row_word is not None or int(shared_num_tokens) < rows
                    ):
                        shared_live_word = _shared_live_row_word_tensor(
                            self._shared_live_row_word, local_workspace.device
                        )
                        shared_live_rows = int(shared_num_tokens)
                num_experts = int(
                    getattr(launch_kernel, "adaptive_route_experts", None)
                    or launch_kernel.expert_count
                )
                scores_view = (
                    topk_weights[:rows, : int(self.num_topk)]
                    if region["apply_routing_weights"]
                    else None
                )
                launch.unreduced_slot[0] = MegaMoEUnreducedBF16(
                    combine_plane=plane,
                    topk_idx=topk_idx[:rows, : int(self.num_topk)],
                    num_experts=num_experts,
                    topk_score=scores_view,
                    shared_output=shared_out,
                    is_live=(
                        lambda _sp=shared_ws_ptr, _lp=local_ws_ptr, _tp=shared_tmp_ptr, _ep=epoch: (
                            _MEGAMOE_LAUNCH_EPOCH.get(_sp) == _ep
                            and _MEGAMOE_LAUNCH_EPOCH.get(_lp) == _ep
                            and (_tp is None or _MEGAMOE_LAUNCH_EPOCH.get(_tp) == _ep)
                        )
                    ),
                    shared_live_row_word=shared_live_word,
                    shared_live_rows=shared_live_rows,
                )
            elif _MEGAMOE_LAUNCH_EPOCH:
                _MEGAMOE_LAUNCH_EPOCH.pop(_fkey[0], None)
                _MEGAMOE_LAUNCH_EPOCH.pop(_fkey[1], None)
            return launch.combine_output

        def _prepare_launch(
            self,
            inputs: List[torch.Tensor],
            tactic: Any,
            peer_offsets: Optional[List[int]],
            shared_workspace: Optional[torch.Tensor],
            shared_num_tokens: int,
        ) -> _MegaMoeLaunch:
            """Everything a launch of ``tactic`` on ``inputs`` needs, without fencing or running it:
            the kernel, its workspaces and arguments, and its compiled entry. A rank-local failure (a
            refused tactic, an allocation, a compile) raises here, which ``prepare_tactic`` lets
            COLLECTIVE tuning agree on before any rank enters the launch."""
            use_default_tactic = tactic == -1 or tactic is None
            if self.ugpu_weight_layout != "none" and _megamoe_ugpu_is_genphase(
                self.max_tokens_per_rank
            ):
                tactic_t = _megamoe_ugpu_tactic()
                if not use_default_tactic and _unpack_tactic(tactic) != _unpack_tactic(tactic_t):
                    raise ValueError("Localized MegaMoE weights require the fixed uGPU tactic")
            elif use_default_tactic:
                tactic_t = self._default_tactic(int(inputs[0].shape[0]))
            elif isinstance(tactic, list):
                tactic_t = tuple(tactic)
            else:
                tactic_t = tactic
            (
                activation,
                activation_sf,
                topk_idx,
                topk_weights,
                fc1_weight,
                fc1_weight_sf,
                fc2_weight,
                fc2_weight_sf,
                fc1_alpha,
                fc2_alpha,
                fc1_norm_const,
                combine_output,
            ) = inputs[:12]
            if self._profiling_scratch is not None:
                # Profiling launch: with the DEFERRED factory, choose_one's
                # kwargs were bound to the STAGING buffers before the pre-hook
                # materialized the scratch -- rebind both cross-rank args here.
                # No-op for an eager scratch; never fires on the real run.
                peer_offsets = list(self._profiling_scratch.peer_offsets)
                shared_workspace = self._profiling_scratch.shared_workspace
            assert peer_offsets is not None, (
                "Sm100MegaMoENvfp4Runner.forward requires peer_offsets kwarg "
                "(length = world_size); single-rank degenerate mode passes "
                "(0,) * world_size."
            )
            assert len(peer_offsets) == self.world_size, (
                f"peer_offsets length {len(peer_offsets)} != world_size {self.world_size}"
            )

            kernel, tactic_t = self._resolve_kernel_descriptor(
                tactic_t,
                allow_fallback=use_default_tactic and self.ugpu_weight_layout == "none",
            )
            if shared_workspace is not None:
                _require_megamoe_shared_workspace(
                    kernel, shared_workspace, self.num_experts_per_rank
                )

            # form-B accumulates the top-k reduction into ``combine_output``,
            # so its live rows MUST start at 0; the CALLER zeros [:num_tokens]
            # (the op has no live token count -- activation is padded to max_T
            # -- and a full zero wastes decode time). form-A overwrites.

            # Cached per FULL tactic: local workspace SIZE is tactic-dependent
            # (see _tactic_cache_key). The key is computed HERE, not at the
            # launch site further down: the local-workspace cache needs it
            # first, and `tactic_t` is final from `_resolve_megamoe_kernel_tactic`
            # above.
            cache_key = self._tactic_cache_key(tactic_t)
            local_workspace = _get_or_alloc_local_workspace(
                kernel,
                cache_key=cache_key,
                device=activation.device,
                latch_in_tuning_mode=self.tactic_autotune,
            )
            # ``shared_workspace`` is peer-mapped (symmetric heap) for
            # multi-rank or local CUDA for the single-rank degenerate
            # path. The MegaMoECuteDsl backend supplies it; for the rare
            # call-site that omits it (legacy / tests) we fall back to a
            # local CUDA tensor sized by the kernel.
            if shared_workspace is None:
                if self.world_size > 1:
                    raise RuntimeError(
                        f"Sm100MegaMoENvfp4Runner: multi-rank "
                        f"(world_size={self.world_size}) requires the caller "
                        f"to supply a symmetric-memory shared_workspace via "
                        f"MegaMoeSymmMemProvider; got None."
                    )
                _, shared_bytes = kernel.get_workspace_sizes()
                shared_workspace = torch.empty(
                    shared_bytes, dtype=torch.uint8, device=activation.device
                )
            _capturing = torch.cuda.is_current_stream_capturing()
            if _capturing and not _megamoe_fence_key_live(
                _megamoe_fence_key(kernel, local_workspace, shared_workspace, self.world_size)
            ):
                # Eager pre-passes fence every pairing a captured forward
                # uses; reaching capture unfenced means two runners share a
                # workspace side. Fail loud (replay would hang silently).
                raise RuntimeError(
                    "MegaMoE-CuteDSL: CUDA-graph capture reached an "
                    "unfenced (local, shared) workspace pairing; the "
                    "barrier-reset fence cannot run during capture."
                )

            # cute.compile (JIT) launch. The
            # uint8 workspaces MUST be cute.Pointer, NOT cute.Tensor: the
            # 32-bit memref shape field overflows once shared_workspace passes
            # 2 GiB (the kernel addresses by raw base + Int64 byte offset).
            _to_cute, _, SymBufferHost, cute = _cute_launch_helpers()
            # Weights reuse the calling module's cute views and the symmetric
            # launch buffers the active provider's; tuning launches convert afresh.
            tuning = AutoTuner.get().is_tuning_mode
            weight_cache = None if tuning else _ACTIVE_MEGAMOE_CUTE_WEIGHT_CACHE
            buffer_cache = None if tuning else _ACTIVE_MEGAMOE_CUTE_BUFFER_CACHE
            if weight_cache is None:
                _to_cute_w = _to_cute
            else:
                _to_cute_w = functools.partial(_to_cute_cached, weight_cache)

            # combine_output (max_T, 1, hidden) reshapes freely to 2D. Weights
            # present K stride-1 via a transpose VIEW (DLPack carries the
            # strides); do NOT ``.contiguous()``.
            output_activation = combine_output.reshape(combine_output.shape[0], self.hidden_size)
            # The top-k reduce stores 256-bit rows: the kernel requires the
            # output declared 32 B aligned (from_dlpack checks the pointer).
            output_align = 32
            if buffer_cache is None:
                cute_activation = _to_cute(activation)
                cute_activation_sf = _to_cute(activation_sf)
                cute_topk_weights = _to_cute(topk_weights)
                cute_output = _to_cute(output_activation, output_align)
                cute_topk_idx = _to_cute(topk_idx)
            else:
                cute_activation = _to_cute_cached(buffer_cache, activation)
                cute_activation_sf = _to_cute_cached(buffer_cache, activation_sf)
                cute_topk_weights = _to_cute_cached(buffer_cache, topk_weights)
                # Its live rows change per iteration, not between the layers of one.
                cute_output = _to_cute_slot(
                    buffer_cache, "output_activation", output_activation, output_align
                )
                # topk_idx is the calling module's own staging buffer.
                cute_topk_idx = _to_cute_w(topk_idx)
            runtime_kwargs = dict(
                activation=cute_activation,
                activation_sf=cute_activation_sf,
                fc1_weight=_to_cute_w(fc1_weight.transpose(1, 2)),
                fc1_weight_sf=_to_cute_w(fc1_weight_sf),
                fc2_weight=_to_cute_w(fc2_weight.transpose(1, 2)),
                fc2_weight_sf=_to_cute_w(fc2_weight_sf),
                fc1_alpha=_to_cute_w(fc1_alpha, assumed_align=4),
                fc2_alpha=_to_cute_w(fc2_alpha, assumed_align=4),
                fc1_norm_const=_to_cute_w(fc1_norm_const, assumed_align=4),
                output_activation=cute_output,
                local_workspace=_to_cute_ptr_cached(local_workspace),
                shared_workspace=_to_cute_ptr_cached(shared_workspace),
                stream=_current_cu_stream(),
            )
            if self.shared_intermediate_size is not None:
                (
                    shared_fc1_weight,
                    shared_fc1_weight_sf,
                    shared_fc2_weight,
                    shared_fc2_weight_sf,
                    shared_activation,
                    shared_activation_sf,
                ) = inputs[12:18]
                if self.sm_version == 107:
                    # Upstream MXFP8 operands: K-major (1, K, N) weight views, UE8M0 scale
                    # factors, a local BF16 output of the bucket's rows, and the launch's rows.
                    e8m0 = torch.float8_e8m0fnu
                    runtime_kwargs.update(
                        shared_fc1_weight=_to_cute_w(
                            shared_fc1_weight.unsqueeze(0).transpose(1, 2)
                        ),
                        shared_fc1_weight_sf=_to_cute_w(
                            shared_fc1_weight_sf.view(e8m0).view(1, -1)
                        ),
                        shared_fc2_weight=_to_cute_w(
                            shared_fc2_weight.unsqueeze(0).transpose(1, 2)
                        ),
                        shared_fc2_weight_sf=_to_cute_w(
                            shared_fc2_weight_sf.view(e8m0).view(1, -1)
                        ),
                        shared_activation=_to_cute_w(shared_activation),
                        shared_activation_sf=_to_cute_w(shared_activation_sf.view(e8m0)),
                        shared_output=_to_cute_w(inputs[18], 32),
                        # A runtime scalar, never a compile-time constant.
                        shared_num_tokens=cutlass.Int32(int(shared_num_tokens)),
                    )
                else:
                    runtime_kwargs.update(
                        shared_fc1_weight=_to_cute_w(shared_fc1_weight),
                        shared_fc1_weight_sf=_to_cute_w(shared_fc1_weight_sf),
                        shared_fc2_weight=_to_cute_w(shared_fc2_weight),
                        shared_fc2_weight_sf=_to_cute_w(shared_fc2_weight_sf),
                        shared_activation=_to_cute_w(shared_activation),
                        shared_activation_sf=_to_cute_w(shared_activation_sf),
                        # A runtime scalar, never a compile-time constant.
                        shared_num_tokens=cutlass.Int32(int(shared_num_tokens)),
                        # A fixed device address: a captured graph reads the word each replay
                        # writes.
                        shared_live_word=cutlass.Int64(
                            _shared_live_row_word_tensor(
                                self._shared_live_row_word, local_workspace.device
                            ).data_ptr()
                        ),
                    )
            # The gen-phase entry has no tmp_buffer operand; the others require it.
            tmp_buffer = None
            if hasattr(kernel, "get_tmp_buffer_bytes"):
                tmp_buffer = _megamoe_tmp_view(local_workspace, kernel)
                runtime_kwargs["tmp_buffer"] = (
                    None if tmp_buffer is None else _to_cute_ptr_cached(tmp_buffer)
                )
            runtime_kwargs.update(
                topk_indices=cute_topk_idx,
                topk_scores=cute_topk_weights,
                peer_rank_ptr_mapper_host=SymBufferHost(
                    base_address=int(activation.untyped_storage().data_ptr()),
                    offsets=tuple(int(off) for off in peer_offsets),
                    rank=int(self.local_rank),
                    max_ranks=int(self.world_size),
                ),
            )
            # READY ABI tail: attached only when S > 0, i.e. rebalance is on.
            # Contract: with S > 0 both values must be supplied. Fail loudly
            # here rather than hand the kernel an unarmed gate.
            if self.helper_expert_count > 0:
                if self._helper_ready_flags is None:
                    raise RuntimeError(
                        "MegaMoE-CuteDSL: helper_expert_count > 0 requires "
                        "hot_expert_weight_ready_flags (uint64[EP] terminal "
                        "flags); got None."
                    )
                if not self.ready_generation_from_device and not (
                    1 <= int(self._helper_ready_generation) < (1 << 63)
                ):
                    raise RuntimeError(
                        "MegaMoE-CuteDSL: hot_expert_weight_ready_generation "
                        f"must be in [1, 2**63); got "
                        f"{self._helper_ready_generation}."
                    )
                if self._helper_ready_flags.numel() < self.world_size:
                    raise RuntimeError(
                        "MegaMoE-CuteDSL: hot_expert_weight_ready_flags must "
                        f"hold at least world_size={self.world_size} uint64 "
                        f"cells; got numel={self._helper_ready_flags.numel()}."
                    )
                runtime_kwargs["hot_expert_weight_ready_flags"] = _to_cute_ptr_cached(
                    self._helper_ready_flags
                )
                if self.ready_generation_from_device:
                    if self._helper_ready_generation_tensor is None:
                        raise RuntimeError("Device READY generation tensor is missing")
                    runtime_kwargs["hot_expert_weight_ready_generation"] = _to_cute_ptr_cached(
                        self._helper_ready_generation_tensor, assumed_align=8
                    )
                else:
                    runtime_kwargs["hot_expert_weight_ready_generation"] = cutlass.Uint64(
                        int(self._helper_ready_generation)
                    )
            unreduced_slot = (
                _ACTIVE_MEGAMOE_UNREDUCED_SLOT.get()
                if _ACTIVE_MEGAMOE_UNREDUCED_SLOT is not None
                else None
            )
            skip_reduce = (
                unreduced_slot is not None
                and unreduced_slot[0] is None
                and not tuning
                and not self.reduce_shared_output
                and hasattr(kernel, "topk_reduce_input_region")
                and getattr(getattr(kernel, "combine_format", None), "name", None) == "bf16"
                and not getattr(kernel, "reduce_topk_in_kernel", False)
                and not getattr(kernel, "internode", False)
                and not getattr(kernel, "topk_reduce_persistent", False)
                and not getattr(kernel, "combine_dedup", False)
                and int(combine_output.shape[0]) > 0
            )
            if (
                skip_reduce
                and _capturing
                and self.ready_generation_from_device
                and self.tactic_autotune
                and (cache_key, "skip_topk_reduce") not in self.__class__.kernel_cache
            ):
                # Tuning warms the finalized variant; if the deferred variant was not primed before
                # parent-graph capture, fall back to the prepared finalized kernel instead of failing.
                skip_reduce = False
            launch_cache_key = (cache_key, "skip_topk_reduce") if skip_reduce else cache_key
            # The cache key distinguishes helper topology, generation ABI, and skip_topk_reduce.
            cached = self.__class__.kernel_cache.get(launch_cache_key)
            if cached is None:
                if _capturing and self.ready_generation_from_device and self.tactic_autotune:
                    raise RuntimeError("Parent MegaMoE graph reached an uncompiled tuned kernel")
                if skip_reduce:
                    launch_kernel = copy.copy(kernel)
                    launch_kernel.skip_topk_reduce = True
                    # Consumer (mhc_post_collapse_norm / MoeCombinePlane.finalize) masks invalid
                    # slots directly via topk_idx, so ClearInvalidRoutes is unnecessary.
                    launch_kernel.skip_topk_reduce_clear_invalid = False
                else:
                    launch_kernel = kernel
                compiled = cute.compile(launch_kernel, **runtime_kwargs)
                self.__class__.kernel_cache[launch_cache_key] = (compiled, launch_kernel)
            else:
                compiled, launch_kernel = cached
            # Eager launches must not overlap the dispatch router: in eager warmup that
            # overlap can trap the persistent kernel's 2-CTA TMEM teardown. Graphs and
            # per-layer dynamic EPLB (helper experts) keep PDL.
            if (
                not _capturing
                and self.helper_expert_count == 0
                and getattr(launch_kernel, "use_pdl", False)
            ):
                compiled = self._eager_compiled(launch_cache_key, launch_kernel, runtime_kwargs)
            return _MegaMoeLaunch(
                kernel=launch_kernel,
                local_workspace=local_workspace,
                shared_workspace=shared_workspace,
                runtime_kwargs=runtime_kwargs,
                compiled=compiled,
                combine_output=combine_output,
                capturing=_capturing,
                unreduced_slot=unreduced_slot if skip_reduce else None,
                tmp_buffer=tmp_buffer,
            )

        def _fence_workspace_pairing(self, launch: _MegaMoeLaunch) -> Tuple[int, int, int, str]:
            """Reset the barrier phase of a (local, shared) workspace pairing no launch has fenced
            yet, under a cross-rank fence; record a pairing that a CUDA-graph capture uses."""
            kernel = launch.kernel
            local_workspace, shared_workspace = launch.local_workspace, launch.shared_workspace
            # Workspaces embed atomic counters / signals that must start at 0.
            #
            # Single-rank (degenerate, no peer access): a full per-launch zero
            # of both workspaces is safe and cheap.
            #
            # Multi-rank EP: ``shared_workspace`` is peer-mapped and is already
            # zeroed once under lockstep at provider rendezvous
            # (``MegaMoeSymmMemProvider``: ``_buf.zero_()`` before
            # ``symm_mem.rendezvous``). Re-zeroing it here per launch RACES a
            # peer rank's in-kernel dispatch barrier write into this rank's
            # ``nvlink_barrier_signal``: a fast peer ``red_add(+1)``s our slot,
            # then our late ``zero_()`` wipes it, so the barrier never reaches
            # ``world_size`` and the whole grid deadlocks. Peer-written count
            # regions are reset device-side, the signal self-primes
            # (phase-flip) -- no per-launch host zero needed.
            #
            # Phase coherence: the sense-reversing dispatch barrier pairs a
            # PERSISTED local nvlink_barrier_counter with a PERSISTED shared
            # nvlink_barrier_signal; on a TACTIC CHANGE (autotune boundary,
            # profiling->real) the pair can be phase-DECOUPLED -> the next
            # barrier spins forever. So reset both to phase 0 under a
            # cross-rank fence ONCE per tactic. The fence (host sync +
            # collective barrier) is ILLEGAL under capture (eager warmup
            # fences first) and valid only for pure DEP (guard below).
            _capturing = launch.capturing
            _bc_off, _bc_n, _sig_off, _sig_n, _ = _megamoe_barrier_reset_slices(kernel)
            # Fence ONCE per (local_ws, shared_ws, world, protocol) key, tracked
            # module-globally. Keys are raw pointers, so "already fenced" also
            # requires the STORAGES to be alive (ABA; _megamoe_fence_key_live).
            _fkey = _megamoe_fence_key(kernel, local_workspace, shared_workspace, self.world_size)
            _fkey_live = _megamoe_fence_key_live(_fkey)
            if _capturing:
                # _prepare_launch refused a pairing no eager launch fenced.
                # A later EAGER fence must never zero this captured shared side.
                _MEGAMOE_CAPTURED_SHARED_PTRS.add(_fkey[1])
                global _MEGAMOE_GRAPH_CAPTURE_SEEN
                _MEGAMOE_GRAPH_CAPTURE_SEEN = True
            if (not _fkey_live) and not _capturing:
                import torch.distributed as _dist

                _have_dist = _dist.is_available() and _dist.is_initialized()
                # The fence barriers the default (WORLD) group -- correct ONLY
                # for pure DEP. Under TP x EP / PP the WORLD barrier spans ranks
                # that never reach this fence -> deadlock; fail loud instead.
                # (Threading the EP subgroup is the general fix.)
                if _have_dist and _dist.get_world_size() != int(self.world_size):
                    # Not an assert: the guard must survive ``python -O``.
                    raise RuntimeError(
                        "MegaMoE-CuteDSL barrier-reset fence uses the WORLD process "
                        "group, valid only for pure DEP (world == EP). Detected WORLD="
                        f"{_dist.get_world_size()} != EP={self.world_size} (TP x EP / "
                        "PP) -- fence must run on the EP subgroup."
                    )
                # Never re-zero a shared side baked into a captured graph
                # (captured pairings cannot re-fence -> silent hang).
                if _fkey[1] in _MEGAMOE_CAPTURED_SHARED_PTRS:
                    raise RuntimeError(
                        "MegaMoE-CuteDSL: eager barrier-reset fence would "
                        "zero a shared workspace already used by a captured "
                        "CUDA graph; the captured pairings cannot re-fence."
                    )
                torch.cuda.current_stream().synchronize()
                if _have_dist:
                    _dist.barrier()
                # Reset BOTH sides to phase 0. The local counter can be
                # ALREADY-ADVANCED here (at the profiling->real transition the
                # winning tactic's cached local ran under the scratch's shared
                # ptr; the real launch's new fkey re-fences it). Zero only the
                # tiny counter slice; the multi-GiB bulk stays uninitialized.
                local_workspace[_bc_off : _bc_off + _bc_n].zero_()
                shared_workspace[_sig_off : _sig_off + _sig_n].zero_()
                # The zeros are stream-async and dist.barrier() is NOT
                # device-ordered after them: a released peer's in-kernel signal
                # WRITE could be CLOBBERED by our still-pending zero (barrier
                # spins forever). Sync so the zeros LAND before peers launch.
                torch.cuda.current_stream().synchronize()
                if _have_dist:
                    _dist.barrier()
                # Both sides were just re-zeroed, so every OTHER fenced pairing
                # sharing either side is now phase-stale (the autotune
                # real->scratch->real ABA); drop them so they re-fence.
                # Invariant: fkey in set => neither side touched under any
                # other pairing since its fence.
                _megamoe_prune_fenced_keys(
                    {k for k in _MEGAMOE_FENCED_KEYS if k[0] == _fkey[0] or k[1] == _fkey[1]}
                )
                _MEGAMOE_FENCED_KEYS.add(_fkey)
                # Record the fenced ALLOCATIONS for recycled-VA (ABA) detection.
                _MEGAMOE_FENCED_KEY_WS_REFS[_fkey] = (
                    weakref.ref(local_workspace.untyped_storage()),
                    weakref.ref(shared_workspace.untyped_storage()),
                )
            # else: SAME tactic -- the kernel's device-side tail self-reset suffices.
            return _fkey

        def _eager_compiled(self, cache_key: Tuple, kernel: Any, runtime_kwargs: dict) -> Any:
            """The kernel compiled without PDL, for launches outside graph capture."""
            eager_key = (cache_key, "eager")
            cached = self.__class__.kernel_cache.get(eager_key)
            if cached is None:
                cute = _cute_launch_helpers()[3]
                eager_kernel = copy.copy(kernel)
                eager_kernel.use_pdl = False
                cached = (cute.compile(eager_kernel, **runtime_kwargs), eager_kernel)
                self.__class__.kernel_cache[eager_key] = cached
            return cached[0]

    def _megamoe_get_runner(
        world_size,
        local_rank,
        num_topk,
        num_experts_per_rank,
        hidden_size,
        intermediate_size_per_partition,
        expand_intermediate_size_per_partition,
        max_tokens_per_rank,
        output_dtype,
        apply_topk_in_fc1,
        swiglu_alpha,
        swiglu_beta,
        gate_up_clamp,
        situ_beta,
        situ_linear_beta,
        in_kernel_fc2_reduce,
        combine_format,
        tactic_autotune,
        helper_expert_count,
        shared_intermediate_size=None,
        shared_gate_up_clamp=None,
        ugpu_weight_layout="none",
        ready_generation_from_device=False,
        reduce_shared_output=False,
    ):
        """Reuse a runner by its complete constructor key.

        Reset profiling scratch on reuse; each op call supplies fresh READY inputs.
        """
        shared_impl = (
            _megamoe_sm107_shared_impl()
            if shared_intermediate_size is not None and get_sm_version() == 107
            else ()
        )
        args = (
            world_size,
            local_rank,
            num_topk,
            num_experts_per_rank,
            hidden_size,
            intermediate_size_per_partition,
            expand_intermediate_size_per_partition,
            max_tokens_per_rank,
            output_dtype,
            apply_topk_in_fc1,
            swiglu_alpha,
            swiglu_beta,
            gate_up_clamp,
            situ_beta,
            situ_linear_beta,
            in_kernel_fc2_reduce,
            combine_format,
            tactic_autotune,
            helper_expert_count,
            shared_intermediate_size,
            shared_gate_up_clamp,
            ugpu_weight_layout,
            reduce_shared_output,
            shared_impl,
        ) + ((True,) if ready_generation_from_device else ())

        def _make():
            return Sm100MegaMoENvfp4Runner(
                world_size=world_size,
                local_rank=local_rank,
                num_topk=num_topk,
                num_experts_per_rank=num_experts_per_rank,
                hidden_size=hidden_size,
                intermediate_size_per_partition=intermediate_size_per_partition,
                expand_intermediate_size_per_partition=expand_intermediate_size_per_partition,
                max_tokens_per_rank=max_tokens_per_rank,
                output_dtype=output_dtype,
                apply_topk_in_fc1=apply_topk_in_fc1,
                swiglu_alpha=swiglu_alpha,
                swiglu_beta=swiglu_beta,
                gate_up_clamp=gate_up_clamp,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                in_kernel_fc2_reduce=in_kernel_fc2_reduce,
                combine_format=combine_format,
                tactic_autotune=tactic_autotune,
                helper_expert_count=helper_expert_count,
                shared_intermediate_size=shared_intermediate_size,
                shared_gate_up_clamp=shared_gate_up_clamp,
                ugpu_weight_layout=ugpu_weight_layout,
                ready_generation_from_device=ready_generation_from_device,
                reduce_shared_output=reduce_shared_output,
                shared_impl=shared_impl,
            )

        # A runner that may profile owns profiling scratch, so tuning-mode calls
        # with the autotune opt-in get a fresh one. Outside tuning mode
        # choose_one only looks up the tuned tactic, and the runner is reused.
        if tactic_autotune and AutoTuner.get().is_tuning_mode:
            return _make()
        runner = _MEGAMOE_RUNNER_CACHE.get(args)
        if runner is None:
            runner = _make()
            _MEGAMOE_RUNNER_CACHE[args] = runner
        else:
            # Reset profiling scratch on reuse; the caller supplies fresh READY fields.
            runner._profiling_scratch = None
            runner._profiling_scratch_factory = None
        return runner

    # ----- torch op ---------------------------------------------------------

    def run_cute_dsl_megamoe_nvfp4_blackwell(
        activation: torch.Tensor,
        activation_sf: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        fc1_weight: torch.Tensor,
        fc1_weight_sf: torch.Tensor,
        fc2_weight: torch.Tensor,
        fc2_weight_sf: torch.Tensor,
        fc1_alpha: torch.Tensor,
        fc2_alpha: torch.Tensor,
        fc1_norm_const: torch.Tensor,
        combine_output: torch.Tensor,
        shared_workspace: torch.Tensor,
        world_size: int,
        local_rank: int,
        num_topk: int,
        num_experts_per_rank: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        expand_intermediate_size_per_partition: int,
        max_tokens_per_rank: int,
        peer_offsets: List[int],
        apply_topk_in_fc1: bool = True,
        swiglu_alpha: Optional[float] = None,
        swiglu_beta: Optional[float] = None,
        gate_up_clamp: Optional[float] = None,
        act_alpha: Optional[float] = None,
        act_beta: Optional[float] = None,
        in_kernel_fc2_reduce: bool = False,
        combine_format: str = "bf16",
        tactic_autotune: bool = False,
        num_tokens: int = -1,
        shared_fc1_weight: Optional[torch.Tensor] = None,
        shared_fc1_weight_sf: Optional[torch.Tensor] = None,
        shared_fc2_weight: Optional[torch.Tensor] = None,
        shared_fc2_weight_sf: Optional[torch.Tensor] = None,
        shared_activation: Optional[torch.Tensor] = None,
        shared_activation_sf: Optional[torch.Tensor] = None,
        shared_num_tokens: int = 0,
        shared_intermediate_size: Optional[int] = None,
        shared_gate_up_clamp: Optional[float] = None,
        # READY ABI tail. ``helper_expert_count`` (S) is codegen-time;
        # ``hot_expert_weight_ready_flags`` is the local uint64[EP] terminal
        # view published by the weight transport, ``..._generation`` the
        # expected generation g in [1, 2**63). All three default to the
        # S == 0 kernel without helper slots.
        helper_expert_count: int = 0,
        hot_expert_weight_ready_flags: Optional[torch.Tensor] = None,
        hot_expert_weight_ready_generation: int = 0,
        ugpu_weight_layout: str = "none",
        hot_expert_weight_ready_generation_tensor: Optional[torch.Tensor] = None,
        # The forward's live-row word (int32[1], moe/live_rows.py) bounding the fused shared expert's rows; None keeps
        # every row of shared_num_tokens.
        shared_live_row_word: Optional[torch.Tensor] = None,
        precomputed_tactic: Optional[str] = None,
        # SM107 only: the fused shared expert's BF16 (rows, hidden) output, and whether the standalone
        # top-k reduce adds it into combine_output.
        shared_output: Optional[torch.Tensor] = None,
        reduce_shared_output: bool = False,
    ) -> None:
        """Run the fused MegaMoE CuteDSL NVFP4 kernel.

        Inputs are pre-staged by the caller (the ``MegaMoECuteDsl``
        backend in ``mega_moe_cute_dsl.py``). ``tactic_autotune=True``
        (``MEGAMOE_TACTIC_AUTOTUNE=1`` opt-in) picks the tactic via
        AutoTuner per call; the default selects an architecture- and
        problem-specific tactic without profiling. Pass ``precomputed_tactic``
        as ``repr(tactic)`` to use the same explicit tactic supplied when sizing
        the workspace. An explicit tactic and autotuning are mutually exclusive.

        ``shared_workspace`` MUST be a symmetric-heap tensor for
        ``world_size > 1`` (use :class:`MegaMoeSymmMemProvider`); a
        local CUDA tensor is acceptable for the single-rank degenerate
        path. ``combine_output`` is mutated in place; the op does not
        return it because torch custom_op forbids the return value from
        aliasing any mutated input.

        ``in_kernel_fc2_reduce`` selects the reduction form: ``False``
        (form-A) runs the deterministic standalone TopkReduce; ``True``
        (form-B) folds top-k into the kernel and is NON-deterministic (float
        accumulation order). Both write ``combine_output`` with shape
        ``(T, 1, hidden)``. Perf knobs come from the tactic, not op
        arguments.

        ``act_alpha`` / ``act_beta`` select the activation: both None
        runs SwiGLU, both set runs SiTU with the gate-side and linear-side
        soft-caps, respectively. They are codegen-time constants.

        ``shared_intermediate_size`` fuses an FP8 shared expert: MXFP8 weights and the MXFP8
        activation (``shared_num_tokens`` live rows) run as extra tiles, and its output joins the
        top-k reduction into ``combine_output``. On SM107 the kernel computes the
        ``shared_num_tokens`` rows into ``shared_output`` (``max_tokens_per_rank`` x hidden, BF16)
        instead; with ``reduce_shared_output`` the standalone top-k reduce also adds it into
        ``combine_output``.

        ``ugpu_weight_layout`` describes the localized weight allocation
        (``none`` keeps the legacy dispatch and ABI). Genphase capacities (up
        to 1024 tokens per rank) use the die-aware kernel, which reads each
        SM's die in the kernel, with one fixed tactic; other capacities use the
        generic kernel on the same allocation with the default tactic.
        Localized runs have no fallback tactic.
        """
        if precomputed_tactic is not None and tactic_autotune:
            raise ValueError(
                "MegaMoE precomputed_tactic and tactic_autotune are mutually exclusive"
            )

        sm_version = get_sm_version()
        if sm_version not in (100, 103, 107):
            raise RuntimeError(
                f"MegaMoE NVFP4 requires SM100, SM103, or SM107; got SM{sm_version}."
            )

        # Live-token trim: TopkReduce sizes its grid from THIS tensor's dim0,
        # so slicing to the live count skips dead reduce rows. Negative or
        # oversized num_tokens keeps the full bucket; so does
        # num_tokens == 0 (a zero-token rank still launches so peers can cross
        # the NVLink barrier -- a 0-row slice would build a zero grid).
        if num_tokens > 0:
            combine_output = combine_output[: min(num_tokens, combine_output.shape[0])]

        ready_generation_from_device = hot_expert_weight_ready_generation_tensor is not None
        if ready_generation_from_device:
            generation_tensor = hot_expert_weight_ready_generation_tensor
            if (
                helper_expert_count <= 0
                or not generation_tensor.is_cuda
                or generation_tensor.dtype != torch.int64
                or generation_tensor.shape != (1,)
                or not generation_tensor.is_contiguous()
                or generation_tensor.device != activation.device
                or generation_tensor.data_ptr() % 8
            ):
                raise ValueError(
                    "Device READY generation requires helper slots and an aligned "
                    "contiguous CUDA int64[1] tensor on the activation device"
                )

        runner = _megamoe_get_runner(
            world_size,
            local_rank,
            num_topk,
            num_experts_per_rank,
            hidden_size,
            intermediate_size_per_partition,
            expand_intermediate_size_per_partition,
            max_tokens_per_rank,
            combine_output.dtype,
            apply_topk_in_fc1,
            swiglu_alpha,
            swiglu_beta,
            gate_up_clamp,
            act_alpha,
            act_beta,
            in_kernel_fc2_reduce,
            combine_format,
            tactic_autotune,
            helper_expert_count,
            shared_intermediate_size=shared_intermediate_size,
            shared_gate_up_clamp=shared_gate_up_clamp,
            ugpu_weight_layout=ugpu_weight_layout,
            ready_generation_from_device=ready_generation_from_device,
            reduce_shared_output=bool(reduce_shared_output),
        )
        # READY inputs belong to this launch. Never regenerate them or retain stale
        # values across calls, even when the runner itself is cached.
        runner._helper_ready_flags = hot_expert_weight_ready_flags
        runner._helper_ready_generation = int(hot_expert_weight_ready_generation)
        runner._helper_ready_generation_tensor = hot_expert_weight_ready_generation_tensor
        runner._shared_live_row_word = shared_live_row_word
        inputs = [
            activation,
            activation_sf,
            topk_idx,
            topk_weights,
            fc1_weight,
            fc1_weight_sf,
            fc2_weight,
            fc2_weight_sf,
            fc1_alpha,
            fc2_alpha,
            fc1_norm_const,
            combine_output,
        ]
        if shared_intermediate_size is not None:
            shared_inputs = (
                shared_fc1_weight,
                shared_fc1_weight_sf,
                shared_fc2_weight,
                shared_fc2_weight_sf,
                shared_activation,
                shared_activation_sf,
            )
            if any(tensor is None for tensor in shared_inputs):
                raise ValueError("The fused shared expert needs all six shared tensors.")
            inputs.extend(shared_inputs)
            if sm_version == 107:
                if shared_output is None:
                    raise ValueError("The SM107 fused shared expert needs shared_output.")
                inputs.append(shared_output)
        if not tactic_autotune:
            # Opt-OUT (default): skip the AutoTuner.
            # ``choose_one`` is NOT a safe no-op -- in tuning mode a cache miss
            # materializes the multi-GiB scratch and sweeps every candidate in lockstep.
            # Use the precomputed tactic or deterministic default
            # with no tuning collectives, even inside a global autotune().
            try:
                runner(
                    inputs,
                    tactic=-1
                    if precomputed_tactic is None
                    else _parse_precomputed_tactic(precomputed_tactic),
                    peer_offsets=peer_offsets,
                    shared_workspace=shared_workspace,
                    shared_num_tokens=shared_num_tokens,
                )
            finally:
                # Release the cached runner reference to this generation's terminal tensor.
                # The next call supplies fresh READY inputs.
                runner._helper_ready_flags = None
                runner._helper_ready_generation_tensor = None
                runner._shared_live_row_word = None
            return
        tuner = AutoTuner.get()
        # Opt-IN: in tuning mode the COLLECTIVE lockstep sweep runs (made safe by
        # the tactic-change fence in forward); outside it choose_one is a pure
        # cache lookup (tuned tactic, or -1 -> deterministic default selection).
        # Profiling must use SYMMETRIC cross-rank buffers (the transient
        # scratch); only single-rank may fall back to the staging buffer.
        prof_scratch = _ACTIVE_MEGAMOE_PROFILING_SCRATCH if world_size > 1 else None
        prof_factory = _ACTIVE_MEGAMOE_PROFILING_SCRATCH_FACTORY if world_size > 1 else None
        if (
            prof_scratch is None
            and prof_factory is None
            and world_size > 1
            and tuner.is_tuning_mode
        ):
            # Not a fallback: profiling would peer-map non-symmetric tensors
            # (cross-rank IMA). The backend hands either a live scratch or a
            # DEFERRED factory; reaching here means both were bypassed.
            raise RuntimeError(
                "MegaMoE-CuteDSL autotune profiling requires the "
                "symmetric profiling scratch (or a scratch factory) on "
                "multi-rank, but neither is active."
            )
        if prof_scratch is not None:
            runner._profiling_scratch = prof_scratch
            prof_peer_offsets = list(prof_scratch.peer_offsets)
            prof_shared_workspace = prof_scratch.shared_workspace
        else:
            # DEFERRED path: the pre-hook materializes the scratch only if
            # real profiling launches; ``forward`` then rebinds these staging
            # values from it, and on a cache hit choose_one never launches --
            # so they are never consumed for profiling.
            runner._profiling_scratch = None
            runner._profiling_scratch_factory = prof_factory
            prof_peer_offsets = peer_offsets
            prof_shared_workspace = shared_workspace
        tuning_config = runner.get_tuning_config()
        if world_size > 1:
            # Tuning runs over the EP group; serving replays only the entries
            # every EP rank agreed on while tuning (or the default on all).
            group = _megamoe_tuning_group(world_size)
            ep_config = runner.__dict__.get("_ep_tuning_config")
            if ep_config is None or ep_config.process_group is not group:
                ep_config = runner._ep_tuning_config = dataclasses.replace(
                    tuning_config, process_group=group
                )
            tuning_config = ep_config
        # A profiling launch gives the fused shared expert its workload's live tokens; the forward's
        # live-row word bounds only the real run below.
        runner._shared_live_row_word = None
        try:
            if (
                ready_generation_from_device
                and tuner.is_tuning_mode
                and torch.cuda.is_current_stream_capturing()
            ):
                raise RuntimeError("Parent MegaMoE graph must select its tactic before capture")
            _, best_tactic = tuner.choose_one(
                _megamoe_tuning_op_name(runner.helper_expert_count),
                [runner],
                tuning_config,
                inputs,
                peer_offsets=prof_peer_offsets,
                shared_workspace=prof_shared_workspace,
                shared_num_tokens=shared_num_tokens,
            )
        finally:
            runner._profiling_scratch = None
            runner._profiling_scratch_factory = None
        runner._shared_live_row_word = shared_live_row_word
        restage = _active_megamoe_direct_input_restage
        if restage is not None and not runner.reads_inputs_locally(best_tactic):
            # The backend took the caller's inputs directly, which only a kernel reading
            # them locally may consume; this tactic's kernel reads peers' inputs.
            inputs[:4] = restage()
        # Real run always uses the caller's staging buffer + peer_offsets.
        try:
            if ready_generation_from_device and best_tactic == -1:
                attrs = get_model_extra_attrs()
                allow_default = attrs is not None and attrs.get(
                    MEGAMOE_ALLOW_UNTUNED_PARENT_GRAPH_ATTR, False
                )
                if tuner.is_tuning_mode or not allow_default:
                    raise RuntimeError("Missing warmup tactic for the parent MegaMoE graph")
            runner(
                inputs,
                tactic=best_tactic,
                peer_offsets=peer_offsets,
                shared_workspace=shared_workspace,
                shared_num_tokens=shared_num_tokens,
            )
        finally:
            runner._helper_ready_flags = None
            runner._helper_ready_generation_tensor = None
            runner._shared_live_row_word = None

    # Eager callers may call ``run_cute_dsl_megamoe_nvfp4_blackwell`` directly
    # and skip the custom-op dispatch; traced code must use the registered op.
    cute_dsl_megamoe_nvfp4_blackwell = torch.library.custom_op(
        "trtllm::cute_dsl_megamoe_nvfp4_blackwell",
        mutates_args=("combine_output", "shared_workspace", "shared_output"),
        device_types="cuda",
    )(run_cute_dsl_megamoe_nvfp4_blackwell)

    @torch.library.register_fake("trtllm::cute_dsl_megamoe_nvfp4_blackwell")
    def _(
        activation: torch.Tensor,
        activation_sf: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        fc1_weight: torch.Tensor,
        fc1_weight_sf: torch.Tensor,
        fc2_weight: torch.Tensor,
        fc2_weight_sf: torch.Tensor,
        fc1_alpha: torch.Tensor,
        fc2_alpha: torch.Tensor,
        fc1_norm_const: torch.Tensor,
        combine_output: torch.Tensor,
        shared_workspace: torch.Tensor,
        world_size: int,
        local_rank: int,
        num_topk: int,
        num_experts_per_rank: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        expand_intermediate_size_per_partition: int,
        max_tokens_per_rank: int,
        peer_offsets: List[int],
        apply_topk_in_fc1: bool = True,
        swiglu_alpha: Optional[float] = None,
        swiglu_beta: Optional[float] = None,
        gate_up_clamp: Optional[float] = None,
        act_alpha: Optional[float] = None,
        act_beta: Optional[float] = None,
        in_kernel_fc2_reduce: bool = False,
        combine_format: str = "bf16",
        tactic_autotune: bool = False,
        num_tokens: int = -1,
        shared_fc1_weight: Optional[torch.Tensor] = None,
        shared_fc1_weight_sf: Optional[torch.Tensor] = None,
        shared_fc2_weight: Optional[torch.Tensor] = None,
        shared_fc2_weight_sf: Optional[torch.Tensor] = None,
        shared_activation: Optional[torch.Tensor] = None,
        shared_activation_sf: Optional[torch.Tensor] = None,
        shared_num_tokens: int = 0,
        shared_intermediate_size: Optional[int] = None,
        shared_gate_up_clamp: Optional[float] = None,
        # READY ABI tail. ``helper_expert_count`` (S) is codegen-time;
        # ``hot_expert_weight_ready_flags`` is the local uint64[EP] terminal
        # view published by the weight transport, ``..._generation`` the
        # expected generation g in [1, 2**63). All three default to the
        # S == 0 kernel without helper slots.
        helper_expert_count: int = 0,
        hot_expert_weight_ready_flags: Optional[torch.Tensor] = None,
        hot_expert_weight_ready_generation: int = 0,
        ugpu_weight_layout: str = "none",
        hot_expert_weight_ready_generation_tensor: Optional[torch.Tensor] = None,
        shared_live_row_word: Optional[torch.Tensor] = None,
        precomputed_tactic: Optional[str] = None,
        shared_output: Optional[torch.Tensor] = None,
        reduce_shared_output: bool = False,
    ) -> None:
        return None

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
  ``run_moe``. ``tactic_autotune=True`` (bench-only, enabled via the
  ``MEGAMOE_TACTIC_AUTOTUNE=1`` env var read by the backend) runs
  a full tactic sweep. Distributed warmup compares schedules and BF16
  returns for eligible SM103 buckets. Other launches use the default
  tables or the deterministic token-bucket heuristic.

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
import threading
import weakref
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Protocol, Tuple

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
    _CollectiveReplayError,
)
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.utils import (
    get_last_power_of_2_num_tokens_buckets,
    get_model_extra_attrs,
    last_positive_power_of_2,
)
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
    "validate_megamoe_tactic",
    "synthesize_profiling_topk",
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
# The DSL scalars of an adaptive route's launch arguments by (type, value): building one costs
# microseconds of host time per launch, and a layer launches with the same device addresses and few
# row counts, so each scalar is made once.
_ADAPTIVE_ROUTE_SCALARS: dict = {}


def _adaptive_route_scalar(kind, value: int):
    key = (kind, int(value))
    scalar = _ADAPTIVE_ROUTE_SCALARS.get(key)
    if scalar is None:
        if len(_ADAPTIVE_ROUTE_SCALARS) >= 4096:
            _ADAPTIVE_ROUTE_SCALARS.clear()
        scalar = _ADAPTIVE_ROUTE_SCALARS[key] = kind(int(value))
    return scalar


# The buffers of an adaptive route, in the op's argument order (adaptive_route_buffers of the
# dispatch routers' adaptive_route.py).
_ADAPTIVE_ROUTE_BUFFERS = ("tables", "stats", "forwards", "stats_enabled", "live_word")

# Called by a MegaMoE kernel launch after every host step of the launch (runner build, kernel
# compile on a cache miss) and right before it enqueues the kernel; unset: nothing. Adaptive EPLB's
# calibration sets it around each launch it times (megamoe_before_enqueue), to vote there that this
# rank reached its kernel, so a rank-local failure before it is voted while no rank is in the kernel.
# Per thread (by threading.get_ident()): only the launches of the thread that set it call it.
_MEGAMOE_BEFORE_ENQUEUE: Dict[int, Callable[[], None]] = {}


class megamoe_before_enqueue:
    """Within it, this thread's MegaMoE kernel launches call ``hook()`` right before each enqueue."""

    def __init__(self, hook: Callable[[], None]) -> None:
        self.hook, self.previous = hook, None

    def __enter__(self) -> None:
        thread = threading.get_ident()
        self.previous = _MEGAMOE_BEFORE_ENQUEUE.get(thread)
        _MEGAMOE_BEFORE_ENQUEUE[thread] = self.hook

    def __exit__(self, *exc_info) -> None:
        thread = threading.get_ident()
        if self.previous is None:
            _MEGAMOE_BEFORE_ENQUEUE.pop(thread, None)
        else:
            _MEGAMOE_BEFORE_ENQUEUE[thread] = self.previous


def megamoe_reached_enqueue() -> None:
    """The kernel launch's last host step before the enqueue: the hook of ``megamoe_before_enqueue``."""
    if not _MEGAMOE_BEFORE_ENQUEUE:  # no calibration is timing launches
        return
    hook = _MEGAMOE_BEFORE_ENQUEUE.get(threading.get_ident())
    if hook is not None:
        hook()


def _adaptive_route_addresses(
    tensors: Tuple[Optional[torch.Tensor], ...], experts: int, slots: int, device: torch.device
) -> Tuple[int, ...]:
    """The device addresses of an adaptive route's buffers (:data:`_ADAPTIVE_ROUTE_BUFFERS`), which
    the router reads by address: each must be a contiguous tensor on ``device`` of its dtype and
    length, ``2 * experts + 2 * slots`` table entries (``slots``: the kernel's slots, helper slots
    included), ``experts`` statistics and one word for each of the rest."""
    dtypes = (torch.int32, torch.float32, torch.int64, torch.int32, torch.int32)
    lengths = (2 * experts + 2 * slots, experts, 1, 1, 1)
    addresses = []
    for name, tensor, dtype, length in zip(_ADAPTIVE_ROUTE_BUFFERS, tensors, dtypes, lengths):
        if tensor is None:
            raise ValueError("an adaptive-route launch needs every adaptive_route_* tensor")
        if (
            tensor.dtype != dtype
            or tensor.device != device
            or not tensor.is_contiguous()
            or tensor.numel() != length
        ):
            raise ValueError(
                f"MegaMoE-CuteDSL: adaptive_route_{name} must be a contiguous {dtype} of {length} "
                f"entries on {device}, got {tensor.numel()} {tensor.dtype} on {tensor.device}"
            )
        addresses.append(int(tensor.data_ptr()))
    return tuple(addresses)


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
# tuning-latched entries may go. Reset by ``release_megamoe_caches`` when no
# open executor remains.
_MEGAMOE_GRAPH_CAPTURE_SEEN: bool = False


# ---------------------------------------------------------------------------
# Tactic representation (v5: 11-tuple perf knobs)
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
#    use_bulk_fc2_store,  # bool (epi -> peer UBLK; non-epi -> local TMA)
#    fc2_tma_stages,      # optional staged-bulk depth
#    flag_batch,          # int >= 1 (standalone_warps requires == 1)
#    epi_flag_batch,      # (int, int) fc1/fc2 done-counter publish batch
#    token_back_ready_granularity,  # "expert" | "token_tile"
#    combine_dedup)       # bool: one combine task per token and destination rank
#
# Derived / out-of-tuple:
#   use_2cta_instrs      = (mma_tiler_mnk[0] == 256), derived in _build_kernel.
#   in_kernel_fc2_reduce -- functional config in runner unique_id, NOT a perf knob.
#
# Tuple wrapping makes the tactic hashable, which AutoTuner needs for the
# tactics cache.

_TACTIC_LEN = 12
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
    random_picks: bool = False,
) -> torch.Tensor:
    """Draw independent picks for schedule comparisons. Other profiles use equal rank totals.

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
    if random_picks:
        # Adjacent IDs bias the comparison toward dedup.
        generator = torch.Generator(device=device).manual_seed(_AUTOTUNE_PL_SEED + source_rank)
        scores = torch.rand((tokens, experts * ranks), generator=generator, device=device)
        return scores.topk(topk, dim=1).indices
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
    if not load_balance and alpha == 0 and granularities == ("expert",):
        return base
    return (
        f"{base}:profile_v3:load_balance={int(load_balance)}:alpha={alpha!r}"
        f":ready={','.join(granularities)}"
    )


@functools.lru_cache(maxsize=32)
def _parse_precomputed_tactic(tactic: str) -> Tuple:
    return ast.literal_eval(tactic)


def _unpack_tactic(tactic: Tuple) -> Tuple:
    """Return the canonical 12 fields, accepting the v5 11-, v4 10- and v3 8-tuples.

    Legacy tactics map ``static`` to grid-stride work IDs and preserve their
    grouped scheduling hint. Their single-stage bulk store is represented
    explicitly so old autotuner cache entries keep identical code generation.
    Pre-v5 tactics take ``token_back_ready_granularity="expert"`` -- the only
    value this op compiled before the field entered the tuple, so a cache
    written by an older build keeps its exact meaning. Pre-v6 tactics take
    ``combine_dedup=False`` for the same reason.
    Validation remains centralized in :func:`validate_megamoe_tactic`.
    """
    token_back_ready_granularity = _DEFAULT_TOKEN_BACK_READY_GRANULARITY
    combine_dedup = False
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
        if len(tactic) == _TACTIC_LEN:
            combine_dedup = tactic[_TACTIC_LEN_V5]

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
    )


def megamoe_token_tile_rows(tactic: Tuple) -> int:
    """Token rows of one work tile of a MegaMoE tactic: the MMA tile's N times the cluster's N.

    The NVFP4 MegaMoE kernels are swap-AB (the weights are the MMA's A operand, the tokens its B): the schedulers'
    token tile is ``mma_tiler[1] * cluster_shape[1]`` (``fc12_scheduler.py`` and ``genphase_decode_scheduler.py``,
    ``mapping_cluster_tile_m``), and a slot of ``n`` rows takes ``ceil(n / rows)`` token blocks. ``mma_tiler[0]`` is
    the weight-row tile. Fields 0 and 1 are the same in every tactic tuple version (:func:`_unpack_tactic`).
    """
    return int(tactic[0][1]) * int(tactic[1][1])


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
    """Deterministic token-bucket fallback when no shape-tuned default
    exists; never profiled by the autotuner."""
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
    )


# Static defaults for the explicitly keyed SM107 configurations. Routing is not
# rank-identical, so each bucket uses one deterministic tactic. The complete
# runner key prevents applying an entry to a different shape or codegen mode.
def _sm107_dsv4_pro_problem_key(
    world_size: int, num_experts_per_rank: int, max_tokens_per_rank: int
) -> Tuple:
    return (
        107,
        world_size,
        6,
        num_experts_per_rank,
        7168,
        3072,
        6144,
        max_tokens_per_rank,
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
    )


_SM107_DSV4_PRO_DEFAULT_TACTICS: dict[Tuple, Tuple] = {
    _sm107_dsv4_pro_problem_key(world_size, num_experts_per_rank, max_tokens_per_rank): (
        list(mma_tiler),
        [4, 1, 1],
        [2, 1, 1],
        ("phase_interleave", phase_hint),
        "atomic_counter",
        "epi_warps",
        True,
        2,
        flag_batch,
        (1, 4),
    )
    for (world_size, num_experts_per_rank), bucket_tactics in {
        (4, 96): {
            256: ((256, 128, 256), 4, 1),
            1024: ((256, 128, 256), 3, 1),
            2048: ((256, 256, 256), 3, 1),
            4096: ((256, 256, 256), 4, 1),
            8192: ((256, 256, 256), 3, 1),
            16384: ((256, 256, 256), 3, 1),
            32768: ((256, 256, 256), 3, 1),
        },
        (8, 48): {
            256: ((256, 128, 256), 4, 1),
            1024: ((256, 128, 256), 3, 1),
            4096: ((256, 256, 256), 3, 1),
            16384: ((256, 128, 256), 4, 1),
        },
    }.items()
    for max_tokens_per_rank, (
        mma_tiler,
        phase_hint,
        flag_batch,
    ) in bucket_tactics.items()
}

# DSv4-Pro (world_size, num_experts_per_rank) -> inclusive max_tokens_per_rank range whose
# default turns combine_dedup on. Only buckets measured faster are listed: dedup trims the
# combine traffic by the duplicate-destination rate, which falls as the world size grows.
# EP16 stays off: its best bucket gained ~4.5% but the dedup combine region holds 16 rows
# per token instead of top-k's 6, about 1.2 GB more shared workspace per rank.
_SM107_DSV4_PRO_COMBINE_DEDUP_TOKENS: dict[Tuple[int, int], Tuple[int, int]] = {
    (4, 96): (8192, 32768),
    (8, 48): (4096, 16384),
}


def _sm107_default_combine_dedup(problem_key: Tuple) -> bool:
    tokens = _SM107_DSV4_PRO_COMBINE_DEDUP_TOKENS.get((problem_key[1], problem_key[3]))
    return (
        tokens is not None
        and tokens[0] <= problem_key[7] <= tokens[1]
        and _sm107_tactic_bucket(problem_key[7]) is None
        and problem_key
        == _sm107_dsv4_pro_problem_key(problem_key[1], problem_key[3], problem_key[7])
    )


def _sm103_flash(key: Optional[Tuple]) -> bool:
    """Match measured Flash configurations without extra expert slots."""
    return (
        key is not None
        and key[0] == 103
        and key[1] in (4, 16, 32)
        and key[1] * key[3] == 384
        and key[:7] + key[8:] in _SM103_DSV41_FLASH_DEFAULT_TACTICS
    )


def _sm103_schedules(key: Optional[Tuple], shared: bool = False) -> Optional[Tuple]:
    """Compare the same bucket geometry. Only the separate 384-slot layout supports dedup."""
    if key is None or key[0] != 103:
        return None
    mid32 = (key[1], key[3], key[7]) == (32, 13, 256)
    if not mid32 and (shared or not _sm103_flash(key) or not 512 <= key[7] <= 1536):
        return None
    plain = _shape_tuned_megamoe_tactic(key)
    if plain is None:
        return None
    plain = _unpack_tactic(plain)
    if mid32:
        return plain, (*plain[:3], (*plain[3], "sm103"), *plain[4:])
    return plain, _with_combine_dedup(plain)


def _with_combine_dedup(tactic: Tuple) -> Tuple:
    """Return ``tactic`` with combine dedup and the token-back settings it needs.

    Dispatch warps return the BF16 slots on SM103 or reduced rows on SM107.
    Both paths need the N256 tile and a bulk FC2 store.
    """
    tactic = list(_unpack_tactic(tactic))
    tactic[0] = [tactic[0][0], 256, tactic[0][2]]
    tactic[5] = "reuse_dispatch_warps"
    tactic[6] = True
    if tactic[7] is None:
        tactic[7] = 1
    tactic[8] = 1
    tactic[11] = True
    return tuple(tactic)


# Static defaults for the SM107 DeepSeek-V4.1-Flash DEP4/8/16 shapes.
# Full runner keys keep selection rank-identical and limit it to the listed
# launch capacities and activation modes, independently of routing or live rows.
# A None phase hint selects the minimum safe FC1 prologue.
_SM107_DSV41_FLASH_DEFAULT_TACTICS: dict[Tuple, Tuple] = {
    (
        107,
        world_size,
        6,
        384 // world_size,
        5120,
        2304,
        4608,
        max_tokens_per_rank,
        str(torch.bfloat16),
        True,
        gate_up_clamp,
        None,
        None,
        False,
        "bf16",
        swiglu_alpha,
        swiglu_beta,
        0,
    ): (
        list(mma_tiler),
        [cluster_m, 1, 1],
        [fallback_cluster_m, 1, 1] if fallback_cluster_m is not None else None,
        schedule_policy,
        "atomic_counter" if schedule_policy[0] == "phase_interleave" else "grid_stride",
        "epi_warps",
        True,
        1,
        flag_batch,
        epi_flag_batch,
    )
    for world_size, bucket_tactics in {
        4: {
            2048: ((256, 256, 256), 4, None, ("phase_interleave", None), 1, (1, 4)),
            4096: ((256, 256, 256), 4, None, ("phase_interleave", 3), 1, (1, 4)),
            8192: ((256, 256, 256), 4, 2, ("phase_interleave", 3), 1, (1, 4)),
            16384: ((256, 256, 256), 4, None, ("phase_interleave", 3), 1, (1, 1)),
            32768: ((256, 256, 256), 4, None, ("phase_interleave", 3), 1, (1, 1)),
        },
        8: {
            2048: ((256, 256, 256), 4, None, ("phase_interleave", 3), 1, (1, 4)),
            4096: ((256, 256, 256), 4, None, ("phase_interleave", 3), 1, (1, 2)),
            8192: ((256, 256, 256), 4, 2, ("phase_interleave", 3), 1, (1, 4)),
            16384: ((256, 256, 256), 4, None, ("phase_interleave", 3), 1, (1, 4)),
            32768: ((256, 128, 512), 4, None, ("phase_interleave", None), 4, (1, 4)),
        },
        16: {
            2048: ((256, 128, 512), 4, None, ("phase_interleave", 3), 1, (1, 1)),
            4096: ((256, 128, 512), 4, None, ("phase_interleave", 4), 1, (1, 4)),
            8192: ((256, 256, 256), 4, 2, ("phase_interleave", 3), 1, (1, 2)),
            16384: ((256, 128, 512), 4, None, ("phase_interleave", 3), 4, (1, 1)),
            32768: ((256, 256, 256), 2, None, ("grouped", 512), 1, (1, 1)),
        },
    }.items()
    for max_tokens_per_rank, (
        mma_tiler,
        cluster_m,
        fallback_cluster_m,
        schedule_policy,
        flag_batch,
        epi_flag_batch,
    ) in bucket_tactics.items()
    for gate_up_clamp, swiglu_alpha, swiglu_beta in (
        (None, None, None),
        (10.0, None, None),
        (10.0, 1.0, 0.0),
    )
}


# Static defaults for the SM103 DeepSeek-V4.1-Flash shapes at DEP2/4/8/16/32, also with up to three
# extra slots per rank (warmup placement with hot-expert copies): above
# _SM103_DSV41_FLASH_GROUPED_MAX_ROWS_PER_EXPERT, the phase-interleaved cluster-4 schedule with one FC2
# TMA stage; the key omits max_tokens_per_rank (index 7 of the runner key) and covers every bucket.
_SM103_DSV41_FLASH_DEFAULT_TACTICS: dict[Tuple, Tuple] = {
    (
        103,
        world_size,
        6,
        384 // world_size + extra_slots,
        5120,
        2304,
        4608,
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
    ): (
        [256, 128, 256],
        [4, 1, 1],
        [2, 1, 1],
        ("phase_interleave", 3),
        "atomic_counter",
        "epi_warps",
        True,
        1,
        1,
        (1, 4),
    )
    for world_size in (2, 4, 8, 16, 32)
    for extra_slots in (0, 1, 2, 3)
}
# Mean routed rows per local expert at the rung (max_tokens_per_rank x top-k / experts per rank) up to
# which the grouped schedule of _SM103_DSV41_FLASH_SMALL_RUNG_TACTICS beats phase interleave.
_SM103_DSV41_FLASH_GROUPED_MAX_ROWS_PER_EXPERT = 32

_SM103_DSV41_FLASH_SMALL_RUNG_TACTICS: dict[Tuple, Tuple] = {
    key: (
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
    for key in _SM103_DSV41_FLASH_DEFAULT_TACTICS
}

# The evict-first L2 hint on the expert-weight TMA loads pays while each weight tile is streamed
# about once: through a mean of 96 received rows per expert (DEP32 at 192 tokens per rank), within
# one 128-row token tile; with more rows, hot experts re-read their weights across token tiles. On SM107 the
# generation-phase kernel takes it (routed and fused shared-expert weights); its generic kernel has no hint.
_WEIGHT_EVICT_FIRST_MAX_ROWS_PER_EXPERT = 96
# With skewed routing, hot experts span several token tiles before the per-expert mean reaches it.
_WEIGHT_EVICT_FIRST_MAX_ROWS_PER_RANK = 3072  # 3K received rows


def _megamoe_weight_evict_first(
    sm_version: int, max_tokens_per_rank: int, num_topk: int, num_experts_per_rank: int
) -> bool:
    """Whether the expert-weight TMA loads of this rung take the evict-first L2 hint."""
    received_rows = max_tokens_per_rank * num_topk
    return (
        sm_version in (103, 107)
        and received_rows <= _WEIGHT_EVICT_FIRST_MAX_ROWS_PER_EXPERT * num_experts_per_rank
        and received_rows <= _WEIGHT_EVICT_FIRST_MAX_ROWS_PER_RANK
    )


# ---------------------------------------------------------------------------
# Curated tuning space with staged-store and mixed-CGA candidates, filtered through
# ``validate_megamoe_tactic``. MUST be identical on every EP rank: the MERGE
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

# Decode rungs above 1,024 and below the bulk tactic's 2,048 tokens per rank of the keys below: token-back on the
# dispatch warps, per-tile completion flags.
_SM103_NVFP4_DECODE_RUNGS_ABOVE = 1024
_SM103_NVFP4_DECODE_TACTIC: Tuple = (
    [256, 256, 256],
    [2, 1, 1],
    None,
    ("grouped", 1024),
    "atomic_counter",
    "reuse_dispatch_warps",
    False,
    None,
    1,
    (1, 1),
)
# Runner keys without max_tokens_per_rank (index 7): SM103, EP8, 48 slots per rank, H 5120, I 2304, top-6,
# 16e2m1xbf16 combine.
_SM103_NVFP4_DECODE_KEYS = frozenset(
    {
        (
            103,
            8,
            6,
            48,
            5120,
            2304,
            4608,
            str(torch.bfloat16),
            True,
            10.0,
            None,
            None,
            False,
            "16e2m1xbf16",
            None,
            None,
            0,
        )
    }
)


def _sm103_nvfp4_decode_tactic(problem_key: Tuple, num_tokens: int) -> Optional[Tuple]:
    """The SM103 NVFP4-combine decode tactic of ``problem_key`` at the launch rung ``num_tokens``, or None."""
    if (
        _SM103_NVFP4_DECODE_RUNGS_ABOVE < num_tokens < _MEGAMOE_NVFP4_COMBINE_BULK_MIN_TOKENS
        and problem_key[:7] + problem_key[8:] in _SM103_NVFP4_DECODE_KEYS
    ):
        return _unpack_tactic(_SM103_NVFP4_DECODE_TACTIC)
    return None


# Generation-phase kernel tactics per max_tokens_per_rank bucket. The kernel runs the decode
# scheduler only: ("decode", L) claims FC1 tiles up to L token blocks ahead of FC2 (None: every FC1
# tile of a stream before its FC2 tiles; 65535 keeps that order on one shared counter). Each entry
# is the decode tactic with the best worst case over DSv4-Pro and Kimi K3 at EP4 on VR200, under
# balanced and power-law routing.
_SM107_GENPHASE_TACTICS: dict[int, Tuple] = {
    32: (
        [256, 128, 256],
        [4, 1, 1],
        None,
        ("decode", None),
        "atomic_counter",
        "epi_warps",
        True,
        1,
        1,
        (2, 4),
    ),
    64: (
        [256, 128, 256],
        [4, 1, 1],
        None,
        ("decode", 22),
        "atomic_counter",
        "epi_warps",
        True,
        1,
        1,
        (2, 2),
    ),
    128: (
        [256, 128, 256],
        [4, 1, 1],
        None,
        ("decode", 27),
        "atomic_counter",
        "epi_warps",
        True,
        1,
        1,
        (1, 1),
    ),
    192: (
        [256, 128, 256],
        [4, 1, 1],
        None,
        ("decode", 65535),
        "atomic_counter",
        "epi_warps",
        True,
        1,
        1,
        (4, 4),
    ),
    256: (
        [256, 128, 256],
        [4, 1, 1],
        None,
        ("decode", 65535),
        "atomic_counter",
        "epi_warps",
        True,
        1,
        1,
        (4, 4),
    ),
    384: (
        [256, 128, 256],
        [4, 1, 1],
        None,
        ("decode", 91),
        "atomic_counter",
        "epi_warps",
        True,
        1,
        1,
        (2, 4),
    ),
    512: (
        [256, 128, 256],
        [4, 1, 1],
        None,
        ("decode", 91),
        "atomic_counter",
        "epi_warps",
        True,
        1,
        1,
        (2, 4),
    ),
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
# Shapes (hidden, intermediate per expert, top-k) that keep the generation-phase kernel past
# _SM107_GENPHASE_MAX_TOKENS_PER_RANK on the 1024 row's tile: DeepSeek-V4.1-Flash's saturated decode (1025-4096 rows).
_SM107_GENPHASE_SHAPE_MAX_TOKENS_PER_RANK: dict[Tuple[int, int, int], int] = {(5120, 2304, 6): 4096}
_SM107_GENPHASE_TACTICS[2048] = _SM107_GENPHASE_TACTICS[1024]
_SM107_GENPHASE_TACTICS[4096] = _SM107_GENPHASE_TACTICS[1024]
# Above this many tokens per rank the gen-phase comm sends the scale factors as one flagged plane, not LL words.
_SM107_GENPHASE_SF_LL_MAX_TOKENS_PER_RANK = 1024
# LL-word SF pusher CTAs of DeepSeek-V4.1-Flash's 256- and 1024-row buckets (default 8); only which CTAs push changes.
_SM107_DSV41_FLASH_LL_SF_PUSHERS: dict[int, int] = {256: 24, 1024: 24}
# DeepSeek-V4.1-Flash buckets whose polled top-k reduce releases dependents at entry (they wait before reading it).
_SM107_DSV41_FLASH_REDUCE_ENTRY_TRIGGER_BUCKETS: frozenset[int] = frozenset({1024})
# DeepSeek-V4.1-Flash buckets whose token-comm sort CTAs compute their own segment bases (no prefix-table wait).
_SM107_DSV41_FLASH_SORT_LOCAL_BASES_MAX_TOKENS_PER_RANK = 512
# DeepSeek-V4.1-Flash buckets whose last token-comm data pusher flags the peers (no publisher waiting on the pushers).
_SM107_DSV41_FLASH_LAST_PUSHER_PUBLISHES_MAX_TOKENS_PER_RANK = 512
_SM107_GENERIC_KERNEL_BUCKETS: frozenset[int] = frozenset()
_SM107_IN_KERNEL_FC2_REDUCE_BUCKETS: frozenset[int] = frozenset({32})


# Plain TMA bulk scale-factor transport (sf_plain_transport=True) avoids the 2x LL wire bloat and
# word-by-word LL polling once the received plain SF plane reaches 4 MiB (16 MiB double-buffered LL
# inbox). Smaller launches keep tagged LL words, whose fence latency is lower, and so do EP sizes
# other than 32, none of which has been measured at or above 4 MiB (plain's per-call flag fan-in
# grows as 8 * world_size). Capping row width at 512 B (hidden <= 8192) bounds plain refine staging
# SMEM at 132 KiB (~148 KiB refine lifetime, safely within
# GenphaseTokenComm.default_smem_limit_bytes = 227 KiB).
# Off by default: MEGAMOE_GENPHASE_SF_PLAIN_TRANSPORT=1 opts in; set it uniformly on every rank
# before the process starts. Not safe for general serving yet: the plain refine and SF pushers 1-7
# read the tail epoch without ordering against the main kernel's tail, which can advance it first
# (most likely on a launch where a rank receives no rows, including warmup's zero-token bucket
# priming), and a late read can hang every EP rank in unbounded spin_wait.
# TODO(https://nvbugs/7191647): re-sync the upstream GenphaseTokenComm epoch-ordering fix before
# considering default enablement (this opt-in PR leaves NVBug 7191647 open to track that fix).
_SM107_GENPHASE_SF_PLAIN_ENV_VAR = "MEGAMOE_GENPHASE_SF_PLAIN_TRANSPORT"
_SM107_GENPHASE_SF_PLAIN_WORLD_SIZES: frozenset[int] = frozenset({32})
_SM107_GENPHASE_SF_PLAIN_MIN_BYTES = 4 << 20
_SM107_GENPHASE_SF_PLAIN_MAX_ROW_BYTES = 512


def _sm107_genphase_sf_plain_transport(
    world_size: int, max_tokens_per_rank: int, hidden_size: int
) -> bool:
    import os

    if os.environ.get(_SM107_GENPHASE_SF_PLAIN_ENV_VAR, "0") != "1":
        return False
    if int(world_size) not in _SM107_GENPHASE_SF_PLAIN_WORLD_SIZES:
        return False
    sf_row_bytes = megamoe_activation_sf_bytes_per_row(int(hidden_size))
    if sf_row_bytes > _SM107_GENPHASE_SF_PLAIN_MAX_ROW_BYTES:
        return False
    return (
        int(world_size) * int(max_tokens_per_rank) * sf_row_bytes
        >= _SM107_GENPHASE_SF_PLAIN_MIN_BYTES
    )


def _sm107_tactic_bucket(
    max_tokens_per_rank: int, shape: Optional[Tuple[int, int, int]] = None
) -> Optional[int]:
    """The generation-phase tactic bucket of a launch of ``max_tokens_per_rank`` rows, or None (the generic kernel);
    ``shape`` extends the range where ``_SM107_GENPHASE_SHAPE_MAX_TOKENS_PER_RANK`` has a row for it."""
    limit = _SM107_GENPHASE_MAX_TOKENS_PER_RANK
    if shape is not None:
        limit = _SM107_GENPHASE_SHAPE_MAX_TOKENS_PER_RANK.get(tuple(int(v) for v in shape), limit)
    if min(_SM107_GENPHASE_TACTICS) <= max_tokens_per_rank <= limit:
        for bucket in sorted(_SM107_GENPHASE_TACTICS):
            if max_tokens_per_rank <= bucket <= limit:
                return bucket
    return None


# DeepSeek-V4.1-Flash keeps the TMA-A claim gate at the 1024-row bucket (decode launches of 513-1024 rows) on that
# bucket's 4-deep large-M work ring; larger buckets and die-aware builds keep the kernel's schedule.
_SM107_DSV41_FLASH_GATED_LARGE_M_BUCKETS: frozenset[int] = frozenset({1024})
_SM107_DSV41_FLASH_SHAPE: Tuple[int, int, int] = (5120, 2304, 6)


def _sm107_genphase_claim_gate(
    shape: Tuple[int, int, int], bucket: Optional[int], ugpu_weight_layout: str = "none"
) -> Optional[bool]:
    """The generation-phase kernel's ``claim_gate_on_tma_a`` for this shape and tactic bucket: True where the gate is
    kept on a large-M bucket, None (the kernel's own rule) elsewhere."""
    if (
        tuple(int(v) for v in shape) == _SM107_DSV41_FLASH_SHAPE
        and bucket in _SM107_DSV41_FLASH_GATED_LARGE_M_BUCKETS
        and ugpu_weight_layout == "none"
    ):
        return True
    return None


def _sm107_key_shape(problem_key: Tuple) -> Tuple[int, int, int]:
    """(hidden, intermediate per expert, top-k) of a MegaMoE problem key."""
    return (int(problem_key[4]), int(problem_key[5]), int(problem_key[2]))


# Generation-phase rows of single shapes, keyed by the full runner key with max_tokens_per_rank
# normalized to its bucket; they replace the bucket entry above for that key only. Each row is the
# tactic selected for its key and bucket on VR200: GLM 5.2 (top-8, hidden 6144, intermediate 2048,
# top-k weights at FC1) at EP4 and EP16, DeepSeek-V4.1-Flash at EP16, and Kimi K3.1 at EP16 and
# EP32.
def _sm107_glm52_problem_key(world_size: int, num_experts_per_rank: int, bucket: int) -> Tuple:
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
    world_size: int,
    bucket: int,
    swiglu: Optional[Tuple[float, float]],
    num_experts_per_rank: Optional[int] = None,
) -> Tuple:
    """``num_experts_per_rank``: slots per rank (384 // world_size without replica slots)."""
    slots = 384 // world_size if num_experts_per_rank is None else int(num_experts_per_rank)
    return (
        (107, world_size, 6, slots, 5120, 2304, 4608, bucket, str(torch.bfloat16))
        + (True, 10.0, None, None, False, "bf16")
        + (swiglu if swiglu is not None else (None, None))
        + (0,)
    )


def _sm107_kimi_k3_problem_key(
    world_size: int, bucket: int, num_experts_per_rank: Optional[int] = None
) -> Tuple:
    """Kimi K3 / K3.1's runner key at EP ``world_size``; ``num_experts_per_rank`` (default: the home experts) is the
    slot count of a layer with adaptive EPLB replica slots."""
    return (
        107,
        world_size,
        16,
        896 // world_size if num_experts_per_rank is None else int(num_experts_per_rank),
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
# DeepSeek-V4.1-Flash at EP16 with 400 slots (25 per rank) misses the 24-slot rows below: the 512 bucket takes N128
# lead 14 instead of the table's lead 91; the 1024 bucket keeps the table's N256 row.
_SM107_DSV41_FLASH_25_SLOT_TACTICS: dict[Tuple, Tuple] = {
    _sm107_dsv41_flash_problem_key(16, 512, swiglu, num_experts_per_rank=25): _SM107_N128_LEAD14
    for swiglu in (None, (1.0, 0.0))
}
# DeepSeek-V4.1-Flash at EP16, 1024 / 2048 buckets, 24 or 25 slots per rank: the table's tile with decode lead 10
# instead of 14, so FC2 and its combine push start earlier, beside the weight stream.
_SM107_DSV41_FLASH_EP16_LARGE_M_TACTICS: dict[Tuple, Tuple] = {
    _sm107_dsv41_flash_problem_key(
        16, bucket, swiglu, num_experts_per_rank=slots
    ): _sm107_decode_tactic(256, 10, 2, (1, 1))
    for bucket in (1024, 2048)
    for slots in (24, 25)
    for swiglu in (None, (1.0, 0.0))
}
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
    **_SM107_DSV41_FLASH_25_SLOT_TACTICS,
    **_SM107_DSV41_FLASH_EP16_LARGE_M_TACTICS,
    _sm107_kimi_k3_problem_key(16, 256): _SM107_N128_LEAD27,
    _sm107_kimi_k3_problem_key(16, 384): _SM107_N256_LEAD14,
    _sm107_kimi_k3_problem_key(16, 512): _SM107_N256_LEAD14,
    **{
        _sm107_kimi_k3_problem_key(32, bucket): _SM107_N256_LEAD14
        for bucket in (192, 256, 384, 512)
    },
}


# Launch rows: keyed by the launch's own max_tokens_per_rank and looked up before the bucket rows (an EP16 launch of
# 320 rows per rank keeps the 256 bucket's N128 lead 14 rather than the 384 bucket's N256 row).
_SM107_GENPHASE_LAUNCH_TACTICS: dict[Tuple, Tuple] = {
    _sm107_dsv41_flash_problem_key(16, 320, swiglu): _SM107_N128_LEAD14
    for swiglu in (None, (1.0, 0.0))
}


def _sm107_genphase_shape_tactic(problem_key: Tuple) -> Optional[Tuple]:
    """Generation-phase row of ``problem_key``'s shape: its launch row (``_SM107_GENPHASE_LAUNCH_TACTICS``), else
    its row at its bucket, or None."""
    bucket = (
        _sm107_tactic_bucket(problem_key[7], _sm107_key_shape(problem_key))
        if problem_key[0] == 107
        else None
    )
    if bucket is None:
        return None
    launch_row = _SM107_GENPHASE_LAUNCH_TACTICS.get(problem_key)
    if launch_row is not None:
        return launch_row
    normalized = problem_key[:7] + (bucket,) + problem_key[8:]
    hit = _SM107_GENPHASE_SHAPE_TACTICS.get(normalized)
    world = normalized[1]
    if (
        hit is None
        and world > 0
        and 896 % world == 0
        and normalized[3] > 896 // world
        and normalized == _sm107_kimi_k3_problem_key(world, bucket, normalized[3])
    ):
        # A Kimi K3 / K3.1 layer with adaptive EPLB replica slots (e.g. 60 slots at EP16 over 56 home experts)
        # takes its home geometry's tuned tactic, so the arms with and without a balancer run one tactic.
        hit = _SM107_GENPHASE_SHAPE_TACTICS.get(_sm107_kimi_k3_problem_key(world, bucket))
    return hit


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


def _shape_tuned_megamoe_tactic(problem_key: Tuple) -> Optional[Tuple]:
    """Static default tactic of a measured runner key, or None."""
    tactic = _SM107_DSV4_PRO_DEFAULT_TACTICS.get(problem_key)
    if tactic is None:
        tactic = _SM107_DSV41_FLASH_DEFAULT_TACTICS.get(problem_key)
    if tactic is None:
        rows_per_expert = problem_key[7] * problem_key[2] / problem_key[3]
        table = (
            _SM103_DSV41_FLASH_SMALL_RUNG_TACTICS
            if rows_per_expert <= _SM103_DSV41_FLASH_GROUPED_MAX_ROWS_PER_EXPERT
            else _SM103_DSV41_FLASH_DEFAULT_TACTICS
        )
        tactic = table.get(problem_key[:7] + problem_key[8:])
    return tactic


def _default_megamoe_tactic_for_problem(
    *,
    sm_version: int,
    max_tokens_per_rank: int,
    num_tokens: int,
    apply_topk_in_fc1: bool,
    in_kernel_fc2_reduce: bool,
    combine_format: str,
    shape_tuned_tactic: Optional[Tuple] = None,
    genphase_shape_tactic: Optional[Tuple] = None,
    shape: Optional[Tuple[int, int, int]] = None,
) -> Tuple:
    """Resolve a launch default, or the format-specific autotune seed without shape overrides."""
    if combine_format != "bf16":
        if sm_version == 107:
            return _unpack_tactic(_MEGAMOE_NONBULK_STANDALONE_TACTIC)
        if (
            combine_format.startswith("16e2m1")
            and num_tokens >= _MEGAMOE_NVFP4_COMBINE_BULK_MIN_TOKENS
        ):
            return _unpack_tactic(_MEGAMOE_NVFP4_COMBINE_BULK_TACTIC)
        return _unpack_tactic(_MEGAMOE_QUANTIZED_COMBINE_TACTIC)
    bucket = _sm107_tactic_bucket(max_tokens_per_rank, shape) if sm_version == 107 else None
    if bucket is not None:
        expected_in_kernel_fc2_reduce = _sm107_use_in_kernel_fc2_reduce(
            max_tokens_per_rank, apply_topk_in_fc1
        )
        # Its in-kernel-reduce buckets also run with the standalone reduce; an unexpected in-kernel reduce falls back.
        if in_kernel_fc2_reduce and not expected_in_kernel_fc2_reduce:
            return _unpack_tactic(_MEGAMOE_NONBULK_STANDALONE_TACTIC)
        if genphase_shape_tactic is not None:
            return _unpack_tactic(genphase_shape_tactic)
        return _unpack_tactic(_SM107_GENPHASE_TACTICS[bucket])
    if in_kernel_fc2_reduce:
        return _unpack_tactic(_MEGAMOE_NONBULK_STANDALONE_TACTIC)
    if shape_tuned_tactic is not None:
        return _unpack_tactic(shape_tuned_tactic)
    return default_megamoe_tactic(num_tokens)


# Bulk FC2 stores from epilogue warps avoid materializing the worst-case
# per-route FC2 output in local memory for a large prefill bucket.
_SM107_LARGE_PREFILL_TACTIC: Tuple = (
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
)


def _default_megamoe_tactic_for_key(
    problem_key: Tuple, *, num_tokens: int, combine_dedup: bool = True
) -> Tuple:
    """Default tactic for ``problem_key``; ``combine_dedup=False`` returns it without the dedup rule."""
    decode_tactic = _sm103_nvfp4_decode_tactic(problem_key, num_tokens)
    if decode_tactic is not None:
        return decode_tactic
    sm, world_size, top_k = problem_key[:3]
    capacity = problem_key[7]
    shape_tactic = _shape_tuned_megamoe_tactic(problem_key)
    dedup = _sm107_default_combine_dedup(problem_key)
    # Preserve measured shapes and both layouts throughout each dedup range.
    # For other large buckets prefer bounded FC2 workspace over grouped dispatch.
    # Use the shared capacity even for short TP decode launches without a bucket hint.
    if (
        shape_tactic is None
        and not dedup
        and sm == 107
        and 8192 < capacity <= 32768
        and world_size in (4, 8, 16)
        and top_k in (4, 6, 8)
    ):
        shape_tactic = _SM107_LARGE_PREFILL_TACTIC
    tactic = _default_megamoe_tactic_for_problem(
        sm_version=sm,
        max_tokens_per_rank=capacity,
        num_tokens=num_tokens,
        apply_topk_in_fc1=problem_key[9],
        in_kernel_fc2_reduce=problem_key[13],
        combine_format=problem_key[14],
        shape_tuned_tactic=shape_tactic,
        genphase_shape_tactic=_sm107_genphase_shape_tactic(problem_key),
        shape=_sm107_key_shape(problem_key),
    )
    if combine_dedup and dedup:
        return _with_combine_dedup(tactic)
    return tactic


_MEGAMOE_LAUNCHED_TACTICS: Dict[Tuple, Tuple] = {}
"""The tactic the last launch (not a profiling one) of each problem ran, by
:func:`megamoe_launch_key`: the default tables' or the autotuner's choice, as the launch resolved it.
Kept only while :func:`record_megamoe_launched_tactics` is on."""
_MEGAMOE_RECORDING_LAUNCHES = False


def record_megamoe_launched_tactics(on: bool) -> None:
    """Start (with a fresh :data:`_MEGAMOE_LAUNCHED_TACTICS`) or stop keeping each launch's tactic.

    An adaptive EPLB balancer keeps them from its start-up until its calibration has read the tactics
    of the warmup's decode launches; every other launch, as every launch of a model without one, keeps
    nothing and pays nothing for it."""
    global _MEGAMOE_RECORDING_LAUNCHES
    if on:
        _MEGAMOE_LAUNCHED_TACTICS.clear()
    _MEGAMOE_RECORDING_LAUNCHES = bool(on)


def megamoe_launch_key(
    world_size: int,
    num_topk: int,
    num_experts_per_rank: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    max_tokens_per_rank: int,
    combine_format: str,
) -> Tuple:
    """The key of :data:`_MEGAMOE_LAUNCHED_TACTICS`: a layer geometry and its launch bucket."""
    return (
        int(world_size),
        int(num_topk),
        int(num_experts_per_rank),
        int(hidden_size),
        int(intermediate_size_per_partition),
        int(max_tokens_per_rank),
        str(combine_format),
    )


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
    nonbulk_tactic = _unpack_tactic(_MEGAMOE_NONBULK_STANDALONE_TACTIC)
    if nonbulk_tactic not in candidates:
        candidates.append(nonbulk_tactic)
    return tuple(candidates)


def _resolve_megamoe_kernel_tactic(
    tactic: Tuple, *, allow_fallback: bool, build: Any
) -> Tuple[Any, Tuple]:
    """Build ``tactic``, retrying safe defaults only for heuristic selection."""
    candidates = _megamoe_default_tactic_candidates(tactic) if allow_fallback else (tactic,)
    first_error = None
    for candidate in candidates:
        try:
            kernel = build(candidate)
        except ValueError as exc:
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


@functools.lru_cache(maxsize=None)
def _megamoe_ugpu_is_genphase(max_tokens_per_rank: int, shape: Tuple[int, int, int]) -> bool:
    """Localized launches use the same kernel family as the baseline bucket rule; ``shape`` is (hidden, intermediate
    per expert, top-k), as for ``_sm107_tactic_bucket``."""
    bucket = _sm107_tactic_bucket(max_tokens_per_rank, shape)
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


_NVLINK_BARRIER_MODE_ENV = "TRTLLM_MEGAMOE_NVLINK_BARRIER_MODE"
_NVLINK_BARRIER_MAX_LOCKFREE_WORLD_SIZE = 32


def _megamoe_nvlink_barrier_mode(sm_version: int, world_size: int) -> str:
    """Resolve the Blackwell MegaMoE NVLink tail barrier protocol.

    Default on SM100/SM103 with ``world_size <= 32`` is ``"lockfree_double_buffered"``
    (lock-free 32-byte-strided NVLink barrier + one-way CTA-0 gather + double-buffered
    local tail counters + 64 ns grid-sync sleep + relaxed ``spin_wait`` polling).
    Setting ``TRTLLM_MEGAMOE_NVLINK_BARRIER_MODE=standard`` restores the original
    sense-reversing ``red.add.relaxed.sys`` barrier, 0 ns grid-sync polling, and
    acquire-loop ``spin_wait``. Always returns ``"standard"`` on SM107 (ignoring the
    environment variable) or when ``world_size > 32``.

    Note: router memory ordering / 32-byte inbox stride (``world_size <= 32``), FC2
    read-only bulk waits, ``TopkReduce`` fast paths, DEP32 tactic defaults, and
    cross-rank protocol consensus remain active in all modes; PDL is controlled
    separately by ``TRTLLM_ENABLE_PDL``.
    """
    import os

    if sm_version == 107:
        return "standard"
    raw = os.environ.get(_NVLINK_BARRIER_MODE_ENV, "auto").strip().lower()
    if raw in ("", "auto", "lockfree_double_buffered", "v6"):
        requested = "lockfree_double_buffered"
    elif raw in ("lockfree", "v5"):
        requested = "lockfree"
    elif raw in ("standard", "0", "off", "false"):
        requested = "standard"
    else:
        raise ValueError(
            f"Invalid {_NVLINK_BARRIER_MODE_ENV}={raw!r}; expected one of "
            "'auto', 'lockfree_double_buffered', 'v6', 'lockfree', 'v5', "
            "'standard', '0', 'off', or 'false'."
        )
    if world_size > _NVLINK_BARRIER_MAX_LOCKFREE_WORLD_SIZE:
        return "standard"
    return requested


class _DescribesImpl(Protocol):
    """A kernel or router class of the megamoe kernel API, which declares its ``impl_desc_require``."""

    @classmethod
    def impl_desc_require(cls) -> Dict[str, type]: ...


def megamoe_kernel_routes_adaptive(kernel) -> bool:
    """Whether ``kernel`` (a kernel class, or a built kernel) maps and counts an adaptive balancer's
    routes in its dispatch router: the class declares ``adaptive_route_experts``, and a built
    kernel's token comm builds a router that declares it too (a bucket's router depends on the
    problem, e.g. the one-round router of small buckets at EP16 and wider)."""
    kernel_cls: type[_DescribesImpl] = kernel if isinstance(kernel, type) else type(kernel)
    if "adaptive_route_experts" not in kernel_cls.impl_desc_require():
        return False
    router = getattr(getattr(kernel, "token_comm", None), "_router", None)
    return router is None or "adaptive_route_experts" in type(router).impl_desc_require()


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
            **(
                {
                    "shared_intermediate_size": int(common["shared_intermediate_size"]),
                    "shared_gate_up_clamp": common["shared_gate_up_clamp"],
                }
                if common.get("shared_intermediate_size") is not None
                else {}
            ),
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
    if common.get("shared_intermediate_size") is not None:
        # The fused shared expert covers the live rows of the forward's live-row word only (the op's
        # shared_live_row_word; every row when the caller passes none), as the staged routes do.
        impl_values["shared_live_rows"] = True
    if common.get("adaptive_route_experts"):
        # Only an adaptive-route build carries the key: every other build keeps its descriptor.
        impl_values["adaptive_route_experts"] = int(common["adaptive_route_experts"])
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
        impl_values["nvlink_barrier_mode"] = _megamoe_nvlink_barrier_mode(
            sm_version, int(common["world_size"])
        )
        impl_values["sm_arch"] = f"sm_{sm_version}"
        policy = impl_values["schedule_policy"]
        impl_values["sm103_flash"] = (
            policy[-1] == "sm103"
            or common.get("sm103_flash", False)
            and common["max_tokens_per_rank"] <= 256
        )
        impl_values["schedule_policy"] = policy[:2]
    shape = (int(hidden_size), int(intermediate_gateup_size) // 2, int(common["num_topk"]))
    bucket = (
        _sm107_tactic_bucket(int(common["max_tokens_per_rank"]), shape)
        if sm_version == 107
        else None
    )
    genphase = bucket is not None and bucket not in _SM107_GENERIC_KERNEL_BUCKETS
    if common.get("combine_dedup", False):
        if sm_version not in (103, 107) or genphase:
            raise ValueError("combine_dedup requires the SM103 or SM107 generic MegaMoE kernel.")
        if sm_version == 103:
            if common.get("shared_intermediate_size") is not None or common.get(
                "adaptive_route_experts"
            ):
                raise ValueError(
                    "SM103 combine_dedup cannot fuse shared experts or adaptive routing."
                )
            if common.get("helper_expert_count") or common["in_kernel_fc2_reduce"]:
                raise ValueError(
                    "SM103 combine_dedup requires a separate reduction and no helpers."
                )
        impl_values["combine_dedup"] = True
    ugpu_kernel_cls = None
    if ugpu_weight_layout != "none":
        if _megamoe_ugpu_is_genphase(int(common["max_tokens_per_rank"]), shape):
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

    def construct(kernel_cls: type, desc: ImplDesc = impl_desc) -> Any:
        # ProblemDesc.validate ignores undeclared keys, so a kernel without the SwiGLU
        # constants would silently run plain SwiGLU.
        if (
            common["swiglu_alpha"] is not None
            and "swiglu_alpha" not in kernel_cls.problem_desc_require()
        ):
            raise NotImplementedError(f"{kernel_cls.__name__} does not support swiglu_alpha.")
        # ImplDesc.validate ignores undeclared keys too: a kernel without the option would pass
        # the key on to a router that maps expert ids while the kernel passes it no route table.
        if common.get("adaptive_route_experts") and not megamoe_kernel_routes_adaptive(kernel_cls):
            raise NotImplementedError(
                f"{kernel_cls.__name__} (SM{sm_version}) has no adaptive route in its dispatch "
                "router; an adaptive EPLB layer routes through the adaptive EPLB route op there."
            )
        return kernel_cls(problem_desc, desc)

    def construct_genphase():
        genphase_values = dict(impl_values)
        if int(
            common["max_tokens_per_rank"]
        ) > _SM107_GENPHASE_SF_LL_MAX_TOKENS_PER_RANK or _sm107_genphase_sf_plain_transport(
            common["world_size"], common["max_tokens_per_rank"], hidden_size
        ):
            genphase_values["sf_plain_transport"] = True
        if common.get("weight_evict_first"):
            genphase_values["weight_evict_first"] = True
        if common.get("weight_scale_codes"):
            genphase_values["weight_scale_codes"] = True
        if common.get("fc2_wire_nvfp4"):
            genphase_values["fc2_wire_nvfp4"] = True
        if common.get("epilogue_warpgroups"):
            genphase_values["epilogue_warpgroups"] = int(common["epilogue_warpgroups"])
        if (
            not genphase_values.get("sf_plain_transport", False)
            and tuple(shape) == _SM107_DSV41_FLASH_SHAPE
            and bucket in _SM107_DSV41_FLASH_LL_SF_PUSHERS
        ):
            genphase_values["sf_pusher_ctas"] = _SM107_DSV41_FLASH_LL_SF_PUSHERS[bucket]
        if (
            tuple(shape) == _SM107_DSV41_FLASH_SHAPE
            and bucket in _SM107_DSV41_FLASH_REDUCE_ENTRY_TRIGGER_BUCKETS
            and not common.get("fc2_wire_nvfp4")
        ):
            genphase_values["reduce_entry_trigger"] = True
        if (
            tuple(shape) == _SM107_DSV41_FLASH_SHAPE
            and bucket is not None
            and bucket <= _SM107_DSV41_FLASH_SORT_LOCAL_BASES_MAX_TOKENS_PER_RANK
        ):
            genphase_values["sort_local_bases"] = True
        if (
            tuple(shape) == _SM107_DSV41_FLASH_SHAPE
            and bucket is not None
            and bucket <= _SM107_DSV41_FLASH_LAST_PUSHER_PUBLISHES_MAX_TOKENS_PER_RANK
            and not common["in_kernel_fc2_reduce"]
        ):
            genphase_values["last_pusher_publishes"] = True
        claim_gate = _sm107_genphase_claim_gate(shape, bucket, ugpu_weight_layout)
        if claim_gate is not None:
            genphase_values["claim_gate_on_tma_a"] = claim_gate
        kernel = construct(RubinInferenceGenphaseMegaMoE, ImplDesc(genphase_values))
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
    genphase_only = (
        common.get("weight_scale_codes")
        or common.get("fc2_wire_nvfp4")
        or common.get("epilogue_warpgroups")
    )
    genphase_only_message = (
        "weight scale codes, the NVFP4 combine wire and two epilogue warpgroups need the SM107 "
        "generation-phase MegaMoE kernel"
    )
    if genphase and schedule_policy[0] == "decode":
        # The generic kernel has no decode scheduler, so a refusal here is the tactic's: the
        # resolver catches ValueError only and moves to its next candidate.
        try:
            return construct_genphase()
        except (ValueError, TypeError, NotImplementedError) as exc:
            if genphase_only:
                raise NotImplementedError(genphase_only_message) from exc
            raise ValueError(
                f"The generation-phase kernel refused {schedule_policy!r}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
    if genphase_only:
        raise NotImplementedError(genphase_only_message)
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


def megamoe_weight_scale_codes_supported(
    max_tokens_per_rank: int, shape: Optional[Tuple[int, int, int]] = None
) -> bool:
    """Whether a launch of this bucket builds the SM107 generation-phase kernel, the one that takes weight
    scale codes; ``shape`` (hidden, intermediate per expert, top-k) as for ``_sm107_tactic_bucket``."""
    bucket = _sm107_tactic_bucket(int(max_tokens_per_rank), shape)
    return (
        get_sm_version() == 107
        and bucket is not None
        and bucket not in _SM107_GENERIC_KERNEL_BUCKETS
    )


def _megamoe_barrier_reset_slices(kernel) -> Tuple[int, int, int, int, str]:
    local_bytes, shared_bytes = kernel.require_zero_workspace_leading_bytes
    barrier_mode = getattr(kernel, "nvlink_barrier_mode", "standard")
    return (
        0,
        int(local_bytes),
        0,
        int(shared_bytes),
        f"export-{type(kernel).__name__}-{barrier_mode}",
    )


def _megamoe_protocol_tag_code(tag: str) -> int:
    """Map a protocol/layout tag to a deterministic positive 62-bit integer."""
    import hashlib

    digest = hashlib.blake2b(tag.encode("utf-8"), digest_size=8).digest()
    return (int.from_bytes(digest, "little") & ((1 << 62) - 1)) or 1


def _verify_megamoe_barrier_protocol_consensus(
    dist_mod: Any,
    world_size: int,
    barrier_protocol: str,
    *,
    device: Optional[torch.device] = None,
    group: Optional[Any] = None,
) -> torch.Tensor | None:
    """Fail fast if ranks in an EP group resolved incompatible barrier protocols.

    Return the int64 ``[code, -code]`` MAX probe so the allocator can signal
    failure on the same process group without allocating after an OOM.
    """
    if world_size <= 1:
        return None
    code = _megamoe_protocol_tag_code(barrier_protocol)
    backend = ""
    if hasattr(dist_mod, "get_backend"):
        try:
            backend = str(
                dist_mod.get_backend(group) if group is not None else dist_mod.get_backend()
            ).lower()
        except TypeError:
            backend = str(dist_mod.get_backend()).lower()
    use_cuda = device is not None and (
        "nccl" in backend or (backend != "" and backend not in ("gloo", "mpi"))
    )
    tensor_device = device if use_cuda else torch.device("cpu")
    probe = torch.tensor([code, -code], dtype=torch.int64, device=tensor_device)
    if group is not None:
        dist_mod.all_reduce(probe, op=dist_mod.ReduceOp.MAX, group=group)
    else:
        dist_mod.all_reduce(probe, op=dist_mod.ReduceOp.MAX)
    max_code, neg_min_code = probe.tolist()
    if max_code != -neg_min_code:
        raise RuntimeError(
            "MegaMoE-CuteDSL: ranks resolved mismatched NVLink barrier protocols or "
            f"workspace layouts (local={barrier_protocol!r}). Set "
            f"{_NVLINK_BARRIER_MODE_ENV} identically across all ranks in the EP group."
        )
    return probe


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
    # The kernel's dispatch router can map and count an adaptive balancer's routes
    # (``megamoe_kernel_routes_adaptive``); without it the balancer's route op stages the slots.
    routes_adaptive: bool = False
    # The actual sizing kernel, including any build fallback, for pre-launch calibration.
    resolved_tactic: Optional[Tuple] = None
    sm103_flash: bool = False
    supports_sm103_combine_tuning: bool = False


# Cache release callbacks of backends with their own workspaces; ``release_megamoe_caches`` runs them.
_MEGAMOE_RELEASE_HOOKS: List[Callable[[], None]] = []


def register_megamoe_release_hook(hook: Callable[[], None]) -> None:
    """Run ``hook`` from ``release_megamoe_caches``."""
    _MEGAMOE_RELEASE_HOOKS.append(hook)


def megamoe_activation_sf_bytes_per_row(hidden_size: int, quant_kind: str = "nvfp4") -> int:
    """Return the per-row byte width the MegaMoE kernel expects for the
    activation SF tensor.

    ``quant_kind="mxfp4_mxfp8"`` (MXFP4 weights x MXFP8 activations): one
    UE8M0 byte per 32 elements, rows padded to 16 bytes
    (``pad_up(hidden // 32, 16)``, 160 for hidden 5120). The rest of this
    docstring describes the NVFP4 default.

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
    if quant_kind == "mxfp4_mxfp8":
        return pad_up(hidden_size // 32, 16)
    if quant_kind != "nvfp4":
        raise ValueError(f"MegaMoE activation SF rows: unsupported quant_kind {quant_kind!r}")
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
        _TACTIC_LEN_V5,
        _TACTIC_LEN_V4,
        _LEGACY_TACTIC_LEN,
    }:
        raise ValueError(
            f"MegaMoE tactic must be a {_TACTIC_LEN}-tuple (or legacy {_TACTIC_LEN_V5}- / "
            f"{_TACTIC_LEN_V4}- / {_LEGACY_TACTIC_LEN}-tuple), got "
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

    if sm_version == 103 and not combine_dedup and isinstance(schedule_policy, (tuple, list)):
        if len(schedule_policy) == 3 and schedule_policy[2] == "sm103":
            schedule_policy = schedule_policy[:2]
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

    if token_back_mode not in {"epi_warps", "standalone_warps", "reuse_dispatch_warps"}:
        raise ValueError(
            f"token_back_mode must be one of 'epi_warps' / 'standalone_warps' / "
            f"'reuse_dispatch_warps', got {token_back_mode!r}."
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
    if token_back_mode == "standalone_warps" and flag_batch != 1:  # nosec B105
        raise ValueError(
            f"token_back_mode='standalone_warps' requires flag_batch == 1, got {flag_batch}."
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
    if combine_dedup:
        # Tactic-local half of the kernel's combine_dedup guard; the problem-level
        # half (top-k at FC1, BF16 combine, world size <= 32) raises at construction.
        unmet = []
        if sm_version not in (103, 107):
            unmet.append(f"SM{sm_version} (need the SM103 or SM107 generic kernel)")
        if token_back_mode == "epi_warps":  # nosec B105 -- token-back mode name, not a credential
            unmet.append(
                "token_back_mode='epi_warps' (need 'standalone_warps' or 'reuse_dispatch_warps')"
            )
        if not use_bulk_fc2_store:
            unmet.append("use_bulk_fc2_store=False (need True, FC2 staged in SMEM)")
        if token_back_ready_granularity != "expert":  # nosec B105 -- scheduler mode name, not a credential
            unmet.append(
                f"token_back_ready_granularity={token_back_ready_granularity!r} (need 'expert')"
            )
        if unmet:
            raise ValueError("combine_dedup=True is unmet by: " + "; ".join(unmet))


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
            tactic = (*_unpack_tactic(base)[:_TACTIC_LEN_V4], granularity, False)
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


def get_megamoe_symm_providers(
    workspace_bytes: dict[int, int], **layout: Any
) -> dict[int, MegaMoeSymmMemProvider]:
    """Acquire the ordered capacity-to-workspace-size map as one batch.

    A later bucket can fail the allocation vote. Publish new providers only after
    every rendezvous succeeds, leaving earlier layers' cache entries untouched.
    """
    pending: dict[tuple, MegaMoeSymmMemProvider] = {}
    try:
        providers = {
            capacity: get_megamoe_symm_provider(
                max_tokens_per_rank=capacity,
                shared_workspace_bytes=size,
                _pending=pending,
                **layout,
            )
            for capacity, size in workspace_bytes.items()
        }
        if pending:
            _MEGAMOE_SYMM_PROVIDER_CACHE.update(pending)
        return providers
    finally:
        # The exception traceback can outlive a failed model construction.
        pending.clear()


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
    # DISTINCT key (workspace SIZE varies with the tactic) and a multi-GiB
    # workspace; persisting all would OOM, so each candidate's workspace is
    # freed when the next one allocates (only the winner is reused).
    _MEGAMOE_TUNING_WORKSPACE_KEYS: set = set()

    # Cache runners by constructor inputs, except while the AutoTuner profiles
    # an autotune opt-in. Reset profiling scratch on reuse and overwrite READY
    # inputs for every call.
    _MEGAMOE_RUNNER_CACHE: dict = {}
    # shared workspace -> (combine plane, shared rows or None) of its last ``topk_reduce=False`` launch
    _MEGAMOE_UNREDUCED_VIEWS: dict = {}

    def _workspace_region_view(
        buffer: torch.Tensor, kernel: Any, region: str, dtype: torch.dtype
    ) -> torch.Tensor:
        workspace = kernel._device_workspace
        rows = workspace.region(region).shape
        flat = buffer.view(torch.uint8).reshape(-1)
        return (
            flat.narrow(0, workspace.offset(region), workspace.nbytes(region))
            .view(dtype)
            .view(*rows)
        )

    def megamoe_unreduced_views(
        shared_workspace: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Combine rows [max_T, top_k, H] (the gen-phase kernel's plane: inverted BF16 bits, zero = not arrived) and
        shared expert rows (or None) of the last ``topk_reduce=False`` launch on ``shared_workspace``."""
        return _MEGAMOE_UNREDUCED_VIEWS[int(shared_workspace.data_ptr())]

    _MEGAMOE_POLLED_REDUCES: dict = {}

    def run_megamoe_polled_reduce(
        cells: torch.Tensor, topk_ids: torch.Tensor, num_experts: int, output: torch.Tensor
    ) -> None:
        """The polled top-k reduce an SM107 generation-phase launch without its ``TopkReduce`` left
        undone: reads and clears the combine plane ``cells`` [M, top_k, H] into ``output`` [M, H]."""
        from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.topk_reduce import TopkReduce
        from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.quant_def import CombineFormat

        rows, top_k, hidden = cells.shape
        if rows == 0:
            return
        to_cute, _, _, cute = _cute_launch_helpers()
        args = (to_cute(cells), None, to_cute(output), None, _current_cu_stream())
        ids = to_cute(topk_ids)
        key = (hidden, top_k, int(num_experts), cells.device.index)
        compiled = _MEGAMOE_POLLED_REDUCES.get(key)
        if compiled is None:
            reduce = TopkReduce(
                hidden,
                top_k,
                CombineFormat.parse("bf16"),
                ll_encoded=True,
                num_experts=int(num_experts),
            )
            compiled = _MEGAMOE_POLLED_REDUCES[key] = cute.compile(reduce, *args, topk_indices=ids)
        compiled(*args, topk_indices=ids)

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
            # Kernels that share a local workspace (an adaptive-route variant and its staged one)
            # must share its layout: checked once per kernel, so a hit costs a launch nothing more.
            # The kernel that allocated it is recorded at the allocation below.
            checked = getattr(cached, "_megamoe_layout_kernels", None)
            if checked is None or not any(k is kernel for k in checked):
                # The allocation below: the local workspace, then the kernel's tmp buffer if any.
                tmp_offset, tmp_bytes = _megamoe_tmp_buffer_span(kernel)
                needed = (
                    tmp_offset + tmp_bytes if tmp_bytes else int(kernel.get_workspace_sizes()[0])
                )
                if cached.numel() != needed:
                    raise RuntimeError(
                        f"MegaMoE-CuteDSL: the cached local workspace has {cached.numel()} bytes but "
                        f"the kernel needs {needed}; kernels that share a local workspace must share "
                        "its layout."
                    )
                cached._megamoe_layout_kernels = (*(checked or ()), kernel)
            # A real launch can reuse the last candidate and capture its address.
            if not latch_in_tuning_mode:
                _MEGAMOE_TUNING_WORKSPACE_KEYS.discard(cache_key)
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
        # is the 128-byte-aligned tail of the same allocation, so it shares the
        # local workspace's lifetime, cache eviction and captured address.
        tmp_offset, tmp_bytes = _megamoe_tmp_buffer_span(kernel)
        # Only the atomic counters need zeroing (a stray negative byte hangs
        # spin_wait at 100% SM); the multi-GiB bulk is overwritten every launch
        # (full ``torch.zeros`` = huge wasted memset). Zero the leading counter
        # prefix plus the persisted ``nvlink_barrier_counter``, deliberately
        # OUTSIDE that prefix so the device tail-reset never touches it.
        local_workspace = torch.empty(
            tmp_offset + tmp_bytes if tmp_bytes else local_bytes, dtype=torch.uint8, device=device
        )
        if local_workspace.data_ptr() % 128 != 0:
            raise RuntimeError("MegaMoE-CuteDSL: the local workspace must be 128-byte aligned.")
        _lead = int(kernel.require_zero_workspace_leading_bytes[0])
        local_workspace[:_lead].zero_()
        _bc_off, _bc_n, _, _, _ = _megamoe_barrier_reset_slices(kernel)
        if _bc_off != 0 or _bc_n > _lead:
            local_workspace[_bc_off : _bc_off + _bc_n].zero_()
        _MEGAMOE_LOCAL_WORKSPACE_CACHE[cache_key] = local_workspace
        local_workspace._megamoe_layout_kernels = (kernel,)
        # ``latch_in_tuning_mode=False`` (tactic_autotune opted OUT): launches
        # inside a global autotune() are real fallback-tactic runs, not sweep
        # candidates, so their workspaces must persist.
        if latch_in_tuning_mode and AutoTuner.get().is_tuning_mode:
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
        activation: torch.Tensor  # (max_T, activation_bytes_per_row) uint8: NVFP4 packed, or MXFP8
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

    class _ReturnProfileError(RuntimeError):
        """All ranks stopped before a peer operation."""

    def _agree_return_profile(stage: str) -> None:
        code = 0 if stage == "failed" else _megamoe_protocol_tag_code(stage)
        votes = AutoTuner.get().profile_votes(code)
        if not code or any(v != code for v in votes):
            failed = [r for r, v in enumerate(votes) if not v]
            raise _ReturnProfileError(f"MegaMoE profile mismatch at {stage}, failed ranks {failed}")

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
            coordinate_profile: bool = False,
            quant_kind: str = "nvfp4",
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
            self.primed_ladders: set = set()
            self.group_name = str(process_group.group_name)
            self.world_size = int(world_size)
            self.rank = int(rank)
            self.hidden_size = int(hidden_size)
            self.max_tokens_per_rank = int(max_tokens_per_rank)
            self.num_topk = int(num_topk)
            self.output_dtype = output_dtype
            # Activation format: NVFP4 (two elements per byte) or MXFP8 E4M3 (one per byte, for ``mxfp4_mxfp8``).
            self.quant_kind = str(quant_kind)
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
            act_bytes_per_row = self.activation_bytes_per_row
            sf_bytes_per_row = megamoe_activation_sf_bytes_per_row(hidden_size, self.quant_kind)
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
            protocol = f"symm-{total_bytes}-{_megamoe_nvlink_barrier_mode(get_sm_version(), self.world_size)}"
            status = None
            if not coordinate_profile:
                status = _verify_megamoe_barrier_protocol_consensus(
                    dist, self.world_size, protocol, device=device, group=self.process_group
                )
            # Every peer must finish allocating before any enters the collective rendezvous.
            allocation_error = None
            buffer = None
            try:
                buffer = torch_symm_mem.empty(total_bytes, device=device, dtype=torch.uint8)
                buffer.zero_()  # Peers can read the padded per-row tail via TMA.
            except RuntimeError as error:
                allocation_error = error
            if status is not None:
                status.fill_(int(allocation_error is not None))
                dist.all_reduce(status, op=dist.ReduceOp.MAX, group=self.process_group)
                if status[0].item() and allocation_error is None:
                    del buffer
                    raise RuntimeError(
                        f"A peer failed to allocate the {total_bytes}-byte MegaMoE workspace"
                    )
            if allocation_error is not None:
                del buffer
                raise allocation_error
            assert buffer is not None
            self._buf = buffer
            if coordinate_profile:
                # Confirm allocation and layout before any peer starts the rendezvous.
                torch.cuda.current_stream().synchronize()
                _agree_return_profile(protocol)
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

        @property
        def activation_bytes_per_row(self) -> int:
            """NVFP4 packs two elements per byte; MXFP8 (``mxfp4_mxfp8``) keeps one."""
            if self.quant_kind == "mxfp4_mxfp8":
                return self.hidden_size
            return self.hidden_size // 2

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
            sf_bytes_per_row = megamoe_activation_sf_bytes_per_row(hidden, self.quant_kind)
            return MegaMoeSymmRegions(
                base_buf=self._buf,
                activation=self._region_view(
                    "activation", (max_t, self.activation_bytes_per_row), torch.uint8
                ),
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

        def release(self) -> int:
            """Drop references to the symmetric buffer, rendezvous handle, and views.

            Safe to call repeatedly. Returns the buffer size in bytes that was
            held prior to release (0 if already released).
            """
            buf = getattr(self, "_buf", None)
            nbytes = int(buf.nbytes) if isinstance(buf, torch.Tensor) else 0
            self._regions.clear()
            self.cute_views.clear()
            self._handle = None
            self._buf = None
            self.process_group = None
            return nbytes

    def _evict_stale_symm_provider(
        cache: dict[tuple, MegaMoeSymmMemProvider],
        cache_key: tuple,
        cached: MegaMoeSymmMemProvider,
    ) -> None:
        """Drop and release a cached provider bound to a dead EP process group."""
        del cache[cache_key]
        dead_shared = set()
        for regions in cached._regions.values():
            sw = regions.shared_workspace
            if isinstance(sw, torch.Tensor):
                dead_shared.add(int(sw.data_ptr()))
        if dead_shared:
            _megamoe_prune_fenced_keys({k for k in _MEGAMOE_FENCED_KEYS if k[1] in dead_shared})
            _MEGAMOE_CAPTURED_SHARED_PTRS.difference_update(dead_shared)
            # An unreduced view shares its workspace's storage and would keep the released allocation alive.
            for ptr in dead_shared:
                _MEGAMOE_UNREDUCED_VIEWS.pop(ptr, None)
        cached.release()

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
        num_experts_per_rank: Optional[int] = None,
        adaptive_route: bool = False,
        quant_kind: str = "nvfp4",
        _pending: dict[tuple, MegaMoeSymmMemProvider] | None = None,
    ) -> MegaMoeSymmMemProvider:
        """Return a cached provider for (group, layout). The cache is
        keyed on the group ``group_name`` plus every layout knob that
        affects allocation size so two MoE layers with the same shape
        share the same symmetric buffer. ``adaptive_route`` (a layer whose
        dispatch router applies an adaptive balancer's route) is part of the
        key too: such layers never share a buffer with layers without it, and
        so is an activation format other than NVFP4 (``quant_kind``).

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
            bool(adaptive_route),
        )
        if ugpu_weight_layout != "none":
            cache_key += (ugpu_weight_layout,)
        if num_experts_per_rank is not None:
            cache_key += (int(num_experts_per_rank),)
        if quant_kind != "nvfp4":
            cache_key += (str(quant_kind),)
        cached = _MEGAMOE_SYMM_PROVIDER_CACHE.get(cache_key)
        if cached is not None:
            if cached.process_group is process_group:
                _register_megamoe_symm_buffer(cached._buf)
                return cached
            # Stale entry from a previous EP group whose name was reused.
            # Evict and release it before allocating a fresh provider.
            _evict_stale_symm_provider(_MEGAMOE_SYMM_PROVIDER_CACHE, cache_key, cached)
        provider = MegaMoeSymmMemProvider(
            process_group=process_group,
            world_size=world_size,
            rank=rank,
            hidden_size=hidden_size,
            max_tokens_per_rank=max_tokens_per_rank,
            num_topk=num_topk,
            output_dtype=output_dtype,
            shared_workspace_bytes=shared_workspace_bytes,
            quant_kind=quant_kind,
        )
        destination = _MEGAMOE_SYMM_PROVIDER_CACHE if _pending is None else _pending
        destination[cache_key] = provider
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
        coordinate_profile: bool = False,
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
            if cached.process_group is process_group:
                _register_megamoe_symm_buffer(cached._buf)
                return cached
            _evict_stale_symm_provider(_MEGAMOE_PROFILING_SCRATCH_CACHE, cache_key, cached)
        provider = MegaMoeSymmMemProvider(
            process_group=process_group,
            world_size=world_size,
            rank=rank,
            hidden_size=hidden_size,
            max_tokens_per_rank=max_tokens_per_rank,
            num_topk=num_topk,
            output_dtype=output_dtype,
            shared_workspace_bytes=shared_workspace_bytes,
            coordinate_profile=coordinate_profile,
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

    # The provider owns the activation planes and combine output. External
    # routes can change address each step, so keep only their latest views.
    _ACTIVE_MEGAMOE_CUTE_BUFFER_CACHE: tuple[dict, bool] | None = None

    def set_active_megamoe_cute_buffer_cache(
        cache: Optional[dict], *, external_routes: bool = False
    ) -> None:
        """Set (``None`` clears) the active provider's cute launch-buffer cache."""
        global _ACTIVE_MEGAMOE_CUTE_BUFFER_CACHE
        _ACTIVE_MEGAMOE_CUTE_BUFFER_CACHE = (cache, external_routes) if cache is not None else None

    # The runner class the op builds on this thread, set by a backend around its op
    # calls and workspace probes; unset (None) selects ``Sm100MegaMoENvfp4Runner``.
    def _new_thread_local():
        # Imported here so the host definitions of this module run without its module-level imports.
        import threading

        return threading.local()

    _ACTIVE_MEGAMOE_RUNNER = _new_thread_local()

    def _active_megamoe_runner_class() -> Optional[type]:
        return getattr(_ACTIVE_MEGAMOE_RUNNER, "runner_class", None)

    # MV2-EXCEPTION(op): the family MegaMoE impl selects its runner (M3.1 default tactics, gather-index fill, launch
    # record) for the shared cute_dsl_megamoe op through the op module's thread-local runner context
    # (set_active_megamoe_runner_class), the same channel the op uses for its buffer caches; a family-registered fork of
    # the op would copy module-private workspace code.
    def set_active_megamoe_runner_class(runner_class: Optional[type]) -> Optional[type]:
        """Set (``None`` clears) this thread's ``Sm100MegaMoENvfp4Runner`` subclass for the op and
        ``query_megamoe_kernel_properties``, e.g. one overriding ``_default_tactic``.

        Returns the previous value, which the caller restores when its scope ends.
        """
        previous = _active_megamoe_runner_class()
        _ACTIVE_MEGAMOE_RUNNER.runner_class = runner_class
        return previous

    @dataclasses.dataclass(frozen=True)
    class MegaMoEUnreducedBF16:
        """Borrowed expert rows. Only the Engram consumer accepts packed rows with BF16 maxima."""

        combine_plane: torch.Tensor
        topk_idx: torch.Tensor
        num_experts: int
        topk_score: Optional[torch.Tensor]
        shared_output: Optional[torch.Tensor]
        is_live: Callable[[], bool]
        shared_live_row_word: Optional[torch.Tensor] = None
        shared_live_rows: Optional[int] = None
        fp4_scales: Optional[torch.Tensor] = None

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
            int(regions.shared_workspace.data_ptr())
            for _p in _MEGAMOE_PROFILING_SCRATCH_CACHE.values()
            for regions in _p._regions.values()
            if isinstance(regions.shared_workspace, torch.Tensor)
        }
        if _dead_shared:
            _megamoe_prune_fenced_keys({k for k in _MEGAMOE_FENCED_KEYS if k[1] in _dead_shared})
            _MEGAMOE_CAPTURED_SHARED_PTRS.difference_update(_dead_shared)
        for _provider in list(_MEGAMOE_PROFILING_SCRATCH_CACHE.values()):
            _provider.release()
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

    def release_megamoe_caches() -> None:
        """Drop module-cached CuteDSL MegaMoE symmetric providers and local workspaces.

        Call this function at MPI worker teardown once no open executor remains.
        Call it after CUDA graph reset and before ``destroy_process_group()``.
        It drops cache references to symmetric providers and local workspaces,
        and resets fence keys, captured pointers, launch epochs, and the capture
        latch. Layer-held references finalize on the subsequent ``gc.collect()``.
        RPC and Ray workers do not call this function today.
        """
        global _ACTIVE_MEGAMOE_PROFILING_SCRATCH
        global _ACTIVE_MEGAMOE_PROFILING_SCRATCH_FACTORY
        global _ACTIVE_MEGAMOE_CUTE_WEIGHT_CACHE
        global _ACTIVE_MEGAMOE_CUTE_BUFFER_CACHE
        global _MEGAMOE_GRAPH_CAPTURE_SEEN

        _ACTIVE_MEGAMOE_PROFILING_SCRATCH = None
        _ACTIVE_MEGAMOE_PROFILING_SCRATCH_FACTORY = None
        _ACTIVE_MEGAMOE_CUTE_WEIGHT_CACHE = None
        _ACTIVE_MEGAMOE_CUTE_BUFFER_CACHE = None

        released_providers = 0
        total_symm_bytes = 0
        for cache in (_MEGAMOE_SYMM_PROVIDER_CACHE, _MEGAMOE_PROFILING_SCRATCH_CACHE):
            entries = list(cache.values())
            cache.clear()
            for provider in entries:
                total_symm_bytes += int(provider.release())
                released_providers += 1

        released_local = len(_MEGAMOE_LOCAL_WORKSPACE_CACHE)
        _MEGAMOE_LOCAL_WORKSPACE_CACHE.clear()
        _MEGAMOE_TUNING_WORKSPACE_KEYS.clear()
        _MEGAMOE_CUTE_PTR_CACHE.clear()
        _MEGAMOE_CU_STREAMS.clear()
        _MEGAMOE_UNREDUCED_VIEWS.clear()
        for runner in _MEGAMOE_RUNNER_CACHE.values():
            runner._profiling_scratch = None
            runner._profiling_scratch_factory = None
            runner._helper_ready_flags = None
            runner._helper_ready_generation_tensor = None
            runner._shared_live_row_word = None
            runner._adaptive_route = None
        _MEGAMOE_FENCED_KEYS.clear()
        _MEGAMOE_FENCED_KEY_WS_REFS.clear()
        _MEGAMOE_CAPTURED_SHARED_PTRS.clear()
        _MEGAMOE_LAUNCH_EPOCH.clear()
        _MEGAMOE_GRAPH_CAPTURE_SEEN = False
        for hook in _MEGAMOE_RELEASE_HOOKS:
            hook()

        if released_providers or released_local:
            logger.info(
                "[MegaMoE-CuteDSL] dropped cache references to %d symmetric provider(s) "
                "(%.2f GiB) and %d local workspace(s) on executor teardown",
                released_providers,
                total_symm_bytes / (1 << 30),
                released_local,
            )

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
        helper_expert_count: int = 0,
        fc2_wire_nvfp4: bool = False,
    ) -> MegaMoeKernelProperties:
        """Probe the default kernel: its shared workspace bytes, whether it reads its inputs in
        place (direct inputs), whether its top-k reduce masks routes with an invalid expert
        (``masks_invalid_combine_slots``), so that routes staged as -1 drop their rows, and whether
        its dispatch router can map an adaptive balancer's routes."""

        sm_version = get_sm_version()
        if ugpu_weight_layout != "none" and _megamoe_ugpu_is_genphase(
            int(max_tokens_per_rank),
            (int(hidden_size), int(intermediate_size_per_partition), int(num_topk)),
        ):
            if tactic is not None and _unpack_tactic(tactic) != _unpack_tactic(
                _megamoe_ugpu_tactic()
            ):
                raise ValueError("Localized MegaMoE weights require the fixed uGPU tactic")
            tactic = _megamoe_ugpu_tactic()
        use_default_tactic = tactic is None
        problem_key = None
        if use_default_tactic:
            problem_kwargs = dict(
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
                helper_expert_count=helper_expert_count,
            )
            problem_key = _megamoe_problem_key(sm_version=sm_version, **problem_kwargs)
            runner_class = _active_megamoe_runner_class()
            if runner_class is None:
                tactic = _default_megamoe_tactic_for_key(
                    problem_key,
                    num_tokens=max_tokens_per_rank,
                )
            else:
                tactic = runner_class(local_rank=0, **problem_kwargs)._default_tactic(
                    max_tokens_per_rank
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
                helper_expert_count=helper_expert_count,
                sm103_flash=_sm103_flash(problem_key),
                hidden=int(hidden_size),
                fc2_output_dtype=cutlass.BFloat16,
                in_kernel_fc2_reduce=bool(in_kernel_fc2_reduce),
                token_back_mode=str(token_back_mode),
                token_back_ready_granularity=str(token_back_ready_granularity),
                combine_dedup=bool(combine_dedup),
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
                **_LOCKED_KERNEL_KWARGS,
            )
            if fc2_wire_nvfp4:
                common["fc2_wire_nvfp4"] = True
            return _construct_megamoe_kernel(
                sm_version=sm_version,
                common=common,
                combine_format=combine_format,
                ugpu_weight_layout=ugpu_weight_layout,
            )

        probe, resolved = _resolve_megamoe_kernel_tactic(
            tactic,
            allow_fallback=use_default_tactic and ugpu_weight_layout == "none",
            build=build,
        )
        # The probe MUST build the SAME kernel that runs (same combine_format):
        # otherwise the provider carves an undersized shared region and the
        # combine staging writes OOB (single-rank IMA; EP>1 looks like a hang).
        _, shared_bytes = probe.get_workspace_sizes()
        # Size the rank-symmetric provider for every candidate before capture.
        schedules = _sm103_schedules(problem_key)
        if schedules:
            try:
                for candidate in schedules:
                    shared_bytes = max(shared_bytes, build(candidate).get_workspace_sizes()[1])
            except ValueError as exc:
                logger.warning_once(f"Skipping SM103 tuning: {exc}", key="sm103_probe")
                schedules = None
        if problem_key is not None and _unpack_tactic(resolved)[11]:
            # The SM107 default uses one slot per rank. Alternatives can need one slot per pick.
            plain, _ = _resolve_megamoe_kernel_tactic(
                _default_megamoe_tactic_for_key(
                    problem_key, num_tokens=max_tokens_per_rank, combine_dedup=False
                ),
                allow_fallback=True,
                build=build,
            )
            shared_bytes = max(shared_bytes, plain.get_workspace_sizes()[1])
        return MegaMoeKernelProperties(
            shared_workspace_bytes=int(shared_bytes),
            supports_direct_inputs=isinstance(probe, RubinInferenceGenphaseMegaMoE),
            masks_invalid_routes=bool(getattr(probe, "masks_invalid_combine_slots", False)),
            routes_adaptive=megamoe_kernel_routes_adaptive(probe),
            resolved_tactic=_unpack_tactic(resolved),
            sm103_flash=_sm103_flash(problem_key),
            supports_sm103_combine_tuning=bool(schedules),
        )

    def _megamoe_autotune_num_tokens(shapes: List[torch.Size]) -> int:
        """Shape-derivation rule: the activation token count (input[0] dim0)
        drives every other tensor's leading axis.

        Module-scope on purpose: ConstraintSpec hashes include the callable
        and the AutoTuner lru_caches on it; a per-call closure would defeat
        memoization and leak cache entries."""
        return shapes[0][0]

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
        ``get_valid_tactics`` enumerates the upstream-tested geometries
        and validates each against the kernel-side constraints.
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
            adaptive_route_experts: int = 0,
            weight_scale_codes: bool = False,
            fc2_wire_nvfp4: bool = False,
            epilogue_warpgroups: int = 1,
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
            self.sf_plain_transport = self.sm_version == 107 and _sm107_genphase_sf_plain_transport(
                self.world_size, self.max_tokens_per_rank, self.hidden_size
            )
            # The fused FP8 shared expert changes the generated kernel and its local workspace.
            if shared_intermediate_size is not None and self.sm_version not in (100, 103):
                raise ValueError("The fused shared expert requires SM100 or SM103.")
            self.shared_intermediate_size = (
                None if shared_intermediate_size is None else int(shared_intermediate_size)
            )
            self.shared_gate_up_clamp = (
                None if shared_gate_up_clamp is None else float(shared_gate_up_clamp)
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
            # > 0: the router maps and counts an adaptive load balancer's routes of this many experts
            # (codegen-changing, so in unique_id(), not in the tactic key: the tactic tables stay shared).
            self.adaptive_route_experts = int(adaptive_route_experts)
            # Per-launch adaptive route bundle (tensors, token rows, first call); set by the op per call.
            self._adaptive_route = None
            # Routed weights' SFs as exponent-offset codes (SM107 gen-phase kernel); chunk buffers set like READY's.
            if weight_scale_codes and (self.sm_version != 107 or helper_expert_count != 0):
                raise ValueError(
                    "weight scale codes need the SM107 generation-phase kernel without helper experts."
                )
            self.weight_scale_codes = bool(weight_scale_codes)
            self._scale_codes = None
            # The NVFP4 combine wire (SM107 generation-phase kernel, BF16 combine plane): its own kernel and reduce.
            if fc2_wire_nvfp4 and (self.sm_version != 107 or combine_format != "bf16"):
                raise ValueError(
                    "the NVFP4 combine wire needs the SM107 generation-phase kernel's BF16 plane"
                )
            self.fc2_wire_nvfp4 = bool(fc2_wire_nvfp4)
            # 2: the SM107 generation-phase kernel's second epilogue warpgroup (the same per-tile math and stores).
            if epilogue_warpgroups not in (1, 2) or (
                epilogue_warpgroups == 2 and (self.sm_version != 107 or self.fc2_wire_nvfp4)
            ):
                raise ValueError(
                    "epilogue_warpgroups is 1, or 2 on the SM107 generation-phase kernel without the NVFP4 "
                    f"combine wire; got {epilogue_warpgroups}"
                )
            self.epilogue_warpgroups = int(epilogue_warpgroups)
            self.schedule_candidates = None
            if not tactic_autotune and not adaptive_route_experts:
                shared = shared_intermediate_size is not None
                self.schedule_candidates = _sm103_schedules(self._tactic_lookup_key(), shared)

        def unique_id(self):
            # local_rank is intentionally excluded: every EP rank must run the
            # SAME tactic and MERGE merges timings by cache key across ranks,
            # so the key MUST be rank-identical. world_size stays so
            # single-rank and multi-rank never share entries. The key depends
            # only on constructor inputs, so each runner builds it once.
            key = self.__dict__.get("_unique_id")
            if key is None:
                key = self._unique_id = self._build_unique_id()
            return key

        def _build_unique_id(self):
            key = self._tactic_lookup_key()
            if self.adaptive_route_experts:
                key = (*key, ("adaptive_route", self.adaptive_route_experts))
            if self.shared_intermediate_size is not None:
                key = (
                    *key,
                    ("shared_fp8", self.shared_intermediate_size, self.shared_gate_up_clamp),
                )
            if self.ugpu_weight_layout != "none":
                key = (*key, self.ugpu_weight_layout)
            if self.sf_plain_transport:
                key = (*key, "sf_plain_transport")
            if self.weight_scale_codes:
                key = (*key, ("weight_scale_codes",))
            if self.fc2_wire_nvfp4:
                key = (*key, ("fc2_wire_nvfp4",))
            if self.epilogue_warpgroups != 1:
                key = (*key, ("epilogue_warpgroups", self.epilogue_warpgroups))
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

        def tactic_space_key(self) -> Optional[Tuple]:
            return ("sm103_bf16_schedule_v6",) if self.schedule_candidates else None

        def get_valid_tactics(
            self,
            inputs: List[torch.Tensor],
            profile: OptimizationProfile,
            **kwargs,
        ) -> List[Tuple]:
            del profile, kwargs
            num_tokens = int(inputs[0].shape[0])
            if self.schedule_candidates is not None:
                return list(self.schedule_candidates)
            candidates = enumerate_megamoe_candidate_tactics(
                num_tokens,
                sm_version=self.sm_version,
                load_balance=self.helper_expert_count > 0,
            )
            # Form-B remains non-bulk. FP4 only rejects peer UBLK; local TMA
            # supports its packed payload. Fields 5/6 are token-back mode and
            # use_bulk_fc2_store respectively.
            if self.in_kernel_fc2_reduce:
                candidates = [t for t in candidates if not _unpack_tactic(t)[6]]
            elif self.combine_format.startswith("16e2m1"):
                candidates = [
                    t
                    for t in candidates
                    if not (_unpack_tactic(t)[6] and _unpack_tactic(t)[5] == "epi_warps")
                ]
            default_tactic = _default_megamoe_tactic_for_problem(
                sm_version=self.sm_version,
                max_tokens_per_rank=self.max_tokens_per_rank,
                num_tokens=num_tokens,
                apply_topk_in_fc1=self.apply_topk_in_fc1,
                in_kernel_fc2_reduce=self.in_kernel_fc2_reduce,
                combine_format=self.combine_format,
            )
            # Keep the format-specific seed as well as the runner's static choice.
            selected = _unpack_tactic(self._default_tactic(num_tokens))
            defaults = [default_tactic, selected]
            if self.helper_expert_count > 0 and self.sm_version in _ATOMIC_COUNTER_TWIN_SM_VERSIONS:
                defaults.append(_atomic_counter_twin(selected, self.sm_version))
            candidates.extend(tactic for tactic in defaults if tactic not in candidates)
            # The static defaults are recorded without helper slots, so a runner with
            # helper slots also looks its shape up under the helper-free key.
            lookup_keys = [self._tactic_lookup_key()]
            if self.helper_expert_count > 0:
                lookup_keys.append(self._build_tactic_key(include_helpers=False))
            for key in lookup_keys:
                for default_tactic in (
                    _shape_tuned_megamoe_tactic(key),
                    _sm107_genphase_shape_tactic(key),
                ):
                    if default_tactic is not None:
                        default_tactic = _unpack_tactic(default_tactic)
                        if default_tactic not in candidates:
                            candidates.append(default_tactic)
            choices = _token_back_ready_granularity_choices(
                load_balance=self.helper_expert_count > 0
            )
            return [t for t in candidates if _unpack_tactic(t)[10] in choices]

        def _prepare_return_profile(self, inputs: List[torch.Tensor]) -> List[torch.Tensor]:
            """Agree on local setup before the first collective kernel launch."""
            prepared = inputs
            try:
                prepared = self._autotuner_inputs_pre_hook(inputs)
                torch.cuda.current_stream().synchronize()
            except _ReturnProfileError:
                # The allocation vote already stopped every peer.
                raise
            except Exception as exc:
                logger.warning(f"MegaMoE scratch setup failed on rank {self.local_rank}: {exc}")
                _agree_return_profile("failed")
            _agree_return_profile("ready")
            return prepared

        def _autotuner_inputs_pre_hook(self, inputs: List[torch.Tensor]) -> List[torch.Tensor]:
            """Prepare synthetic routes and symmetric inputs only on a profiling miss."""
            # Runs ONLY on a real profiling MISS (a tuning-mode cache HIT
            # early-returns in choose_one), so materializing the DEFERRED
            # scratch here keeps cache-hitting forwards allocation-free. The
            # factory's collective rendezvous is safe: MERGE lockstep tuning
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

            # The fixed profile borrows live tensors. Replace its local IDs
            # and use the symmetric scratch for all other mutable inputs.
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
                    random_picks=self.schedule_candidates is not None,
                    device=topk_idx.device,
                )
                inputs[2] = valid.to(topk_idx.dtype)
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
            """SM103 compares fixed buckets. The full sweep varies the activation token axis.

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
            if self.schedule_candidates is not None:
                # The backend pads all inputs to the launch bucket.
                config = self._tuning_config = TuningConfig(
                    inputs_pre_hook=self._prepare_return_profile,
                    use_cuda_graph=True,
                    use_cold_l2_cache=False,
                    collective_graph=True,
                    distributed_tuning_strategy=DistributedTuningStrategy.MERGE,
                )
                return config
            token_axis = (
                DynamicTensorSpec(0, 0)
                if self.helper_expert_count > 0
                else DynamicTensorSpec(
                    0, 0, get_last_power_of_2_num_tokens_buckets, last_positive_power_of_2
                )
            )
            config = self._tuning_config = TuningConfig(
                dynamic_tensor_specs=(token_axis,),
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
                # Pin the bucket ladder to the per-rank token ceiling instead
                # of whatever (KV-clamped, possibly non-pow2) num_tokens the
                # warmup forward fed. Mirrors trtllm-gen's tune_max_num_tokens.
                tune_max_num_tokens=self.max_tokens_per_rank,
                use_cuda_graph=False,
                # Ranks couple inside the fused kernel, so every EP rank must
                # profile the SAME tactic in lockstep with identical launch
                # counts; MERGE does that and all-gathers timings so all ranks
                # converge on one global-best tactic. PARALLEL would split
                # tactics across ranks -> contaminated timing + barrier desync.
                distributed_tuning_strategy=DistributedTuningStrategy.MERGE,
            )
            return config

        def _build_kernel_once(self, tactic: Tuple):
            validate_megamoe_tactic(tactic, sm_version=self.sm_version)
            policy = tuple(_unpack_tactic(tactic)[3])
            if len(policy) == 3 and not any(t[3] == policy for t in self.schedule_candidates or ()):
                raise ValueError("SM103 schedule requires an eligible Flash bucket")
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
                sm103_flash=_sm103_flash(self._tactic_lookup_key()),
                hidden=self.hidden_size,
                fc2_output_dtype=cutlass.BFloat16,
                in_kernel_fc2_reduce=self.in_kernel_fc2_reduce,
                token_back_mode=str(token_back_mode),
                token_back_ready_granularity=str(token_back_ready_granularity),
                combine_dedup=bool(combine_dedup),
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
                helper_expert_count=self.helper_expert_count,
                weight_scale_codes=self.weight_scale_codes,
                **_LOCKED_KERNEL_KWARGS,
            )
            if self.fc2_wire_nvfp4:
                common["fc2_wire_nvfp4"] = True
            if self.epilogue_warpgroups != 1:
                common["epilogue_warpgroups"] = self.epilogue_warpgroups
            if self.ready_generation_from_device:
                if self.sm_version not in (100, 103):
                    raise RuntimeError("Device READY generation is supported on SM100/103 only")
                common["ready_generation_from_device"] = True
            if self.adaptive_route_experts:
                # Absent means none, as query_megamoe_kernel_properties builds the kernel.
                common["adaptive_route_experts"] = self.adaptive_route_experts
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
                launch_config,
                self.weight_evict_first,
                "standard"
                if combine_dedup
                else _megamoe_nvlink_barrier_mode(self.sm_version, self.world_size),
                # The SM-to-die mask is per device, so it stays out of the rank-identical
                # unique_id() but must split these process-wide caches.
                _megamoe_ugpu_die_smid_mask() if self.ugpu_weight_layout != "none" else None,
            )

        def _default_tactic(self, num_tokens: int) -> Tuple:
            """Default tactic of this runner; a subclass with its own kernels overrides it."""
            tactic = _default_megamoe_tactic_for_key(
                self._tactic_lookup_key(), num_tokens=num_tokens
            )
            return tactic if len(tactic) == _TACTIC_LEN else _unpack_tactic(tactic)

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

        def __call__(
            self, inputs: List[torch.Tensor], *, coordinate: bool = False, **kwargs
        ) -> None:
            if not coordinate or torch.cuda.is_current_stream_capturing():
                return self.forward(inputs, **kwargs)
            # Reject preparation failures together. Once a peer may have submitted,
            # a partial launch is fatal: synchronizing or trying another tactic can hang.
            pending = "prepare"

            def checkpoint(stage: str) -> None:
                nonlocal pending
                pending = ""
                _agree_return_profile(stage)
                pending = "submit" if stage == "enqueue" else "reset"

            submitted = False
            try:
                self.forward(inputs, profile_vote=checkpoint, **kwargs)
                submitted = True
            finally:
                if pending == "submit":
                    _CollectiveReplayError.check(AutoTuner.get().profile_votes, submitted)
                elif pending:
                    _agree_return_profile("failed")

        def forward(
            self,
            inputs: List[torch.Tensor],
            *,
            tactic: Any = -1,
            peer_offsets: Optional[List[int]] = None,
            shared_workspace: Optional[torch.Tensor] = None,
            shared_num_tokens: int = 0,
            topk_reduce: bool = True,
            **kwargs,
        ) -> None:
            profile_vote = kwargs.get("profile_vote")
            use_default_tactic = tactic == -1 or tactic is None
            if self.ugpu_weight_layout != "none" and _megamoe_ugpu_is_genphase(
                self.max_tokens_per_rank,
                (self.hidden_size, self.intermediate_size_per_partition, self.num_topk),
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
            # The adaptive-route variant differs only in device code (it registers no
            # workspace region), so it shares the staged variant's local workspace. Both
            # advance the dispatch barrier phase of the same shared workspace (a forward
            # can run both: hash-routed layers take the staged route); a second local
            # workspace would drop out of phase and lose its barrier-reset fence.
            workspace_key = cache_key
            # Only unique_id() carries these tags: the kernels with and without them share one local workspace.
            tags = {("adaptive_route", self.adaptive_route_experts), ("weight_scale_codes",)}
            if self.adaptive_route_experts or self.weight_scale_codes:
                workspace_key = (tuple(k for k in cache_key[0] if k not in tags), *cache_key[1:])
            local_workspace = _get_or_alloc_local_workspace(
                kernel,
                cache_key=workspace_key,
                device=activation.device,
                latch_in_tuning_mode=self.tactic_autotune or self._profiling_scratch is not None,
            )
            if (
                self.weight_scale_codes
                and local_workspace.numel() != kernel.get_workspace_sizes()[0]
            ):
                raise RuntimeError(
                    "MegaMoE-CuteDSL: the weight-scale-code kernel's local workspace layout differs "
                    "from the plain kernel's it shares"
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
            # Phase/epoch coherence: both the sense-reversing barrier (local
            # phase counter + shared signal) and the lock-free epoch barrier
            # (local epoch + shared per-rank signal slots) pair PERSISTED local
            # and shared state; on a tactic or barrier-mode change the pair can
            # be phase/epoch-DECOUPLED -> the next barrier spins forever. Reset
            # both leading slices to 0 under a cross-rank consensus + fence ONCE
            # per (local_ws, shared_ws, world, protocol). The fence is ILLEGAL
            # under capture (eager warmup fences first) and valid only for pure
            # DEP (guard below). Its collective part runs at the end, after
            # every host step of the launch and the enqueue hook
            # (megamoe_reached_enqueue), so a rank-local failure before it is
            # agreed while no rank waits in the fence's collectives.
            _capturing = torch.cuda.is_current_stream_capturing()
            _bc_off, _bc_n, _sig_off, _sig_n, _barrier_protocol = _megamoe_barrier_reset_slices(
                kernel
            )
            # Fence ONCE per (local_ws, shared_ws, world, protocol) key, tracked
            # module-globally. Keys are raw pointers, so "already fenced" also
            # requires the STORAGES to be alive (ABA; _megamoe_fence_key_live).
            _fkey = (
                int(local_workspace.data_ptr()),
                int(shared_workspace.data_ptr()),
                int(self.world_size),
                _barrier_protocol,
            )
            _fkey_live = _megamoe_fence_key_live(_fkey)
            if _capturing:
                if not _fkey_live:
                    # Eager pre-passes fence every pairing a captured forward
                    # uses; reaching capture unfenced means two runners share a
                    # workspace side. Fail loud (replay would hang silently).
                    raise RuntimeError(
                        "MegaMoE-CuteDSL: CUDA-graph capture reached an "
                        "unfenced (local, shared) workspace pairing; the "
                        "barrier-reset fence cannot run during capture."
                    )
                # A serving graph owns this pairing across later launches.
                # AutoTuner synchronizes and resets each transient graph before
                # the next tactic can re-fence its dedicated profiling scratch.
                if self._profiling_scratch is None:
                    _MEGAMOE_CAPTURED_SHARED_PTRS.add(_fkey[1])
                    global _MEGAMOE_GRAPH_CAPTURE_SEEN
                    _MEGAMOE_GRAPH_CAPTURE_SEEN = True
            _fence = (not _fkey_live) and not _capturing
            _have_dist = False
            if _fence:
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
            # else: SAME tactic -- the kernel's device-side tail self-reset suffices.

            # cute.compile (JIT) launch. The
            # uint8 workspaces MUST be cute.Pointer, NOT cute.Tensor: the
            # 32-bit memref shape field overflows once shared_workspace passes
            # 2 GiB (the kernel addresses by raw base + Int64 byte offset).
            _to_cute, _, SymBufferHost, cute = _cute_launch_helpers()
            # Weights reuse the calling module's cute views and the symmetric
            # launch buffers the active provider's; tuning launches convert afresh.
            tuning = AutoTuner.get().is_tuning_mode
            weight_cache = None if tuning else _ACTIVE_MEGAMOE_CUTE_WEIGHT_CACHE
            active_buffers = None if tuning else _ACTIVE_MEGAMOE_CUTE_BUFFER_CACHE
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
            if active_buffers is None:
                cute_activation = _to_cute(activation)
                cute_activation_sf = _to_cute(activation_sf)
                cute_topk_weights = _to_cute(topk_weights)
                cute_output = _to_cute(output_activation, output_align)
                cute_topk_idx = _to_cute(topk_idx)
            else:
                buffer_cache, external_routes = active_buffers
                cute_activation = _to_cute_cached(buffer_cache, activation)
                cute_activation_sf = _to_cute_cached(buffer_cache, activation_sf)
                if external_routes:
                    cute_topk_weights = _to_cute_slot(buffer_cache, "topk_weights", topk_weights)
                    cute_topk_idx = _to_cute_slot(buffer_cache, "topk_idx", topk_idx)
                else:
                    # The provider owns the weights, but each layer owns its staging IDs.
                    cute_topk_weights = _to_cute_cached(buffer_cache, topk_weights)
                    cute_topk_idx = _to_cute_w(topk_idx)
                # Its live rows change per iteration, not between the layers of one.
                cute_output = _to_cute_slot(
                    buffer_cache, "output_activation", output_activation, output_align
                )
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
                runtime_kwargs.update(
                    shared_fc1_weight=_to_cute_w(shared_fc1_weight),
                    shared_fc1_weight_sf=_to_cute_w(shared_fc1_weight_sf),
                    shared_fc2_weight=_to_cute_w(shared_fc2_weight),
                    shared_fc2_weight_sf=_to_cute_w(shared_fc2_weight_sf),
                    shared_activation=_to_cute_w(shared_activation),
                    shared_activation_sf=_to_cute_w(shared_activation_sf),
                    # A runtime scalar, never a compile-time constant.
                    shared_num_tokens=cutlass.Int32(int(shared_num_tokens)),
                    # A fixed device address: a captured graph reads the word each replay writes.
                    shared_live_word=cutlass.Int64(
                        _shared_live_row_word_tensor(
                            self._shared_live_row_word, local_workspace.device
                        ).data_ptr()
                    ),
                )
            # The gen-phase entry has no tmp_buffer operand; the others require it.
            if hasattr(kernel, "get_tmp_buffer_bytes"):
                tmp_offset, tmp_bytes = _megamoe_tmp_buffer_span(kernel)
                runtime_kwargs["tmp_buffer"] = (
                    _to_cute_ptr_cached(local_workspace[tmp_offset:]) if tmp_bytes else None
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
            if self.weight_scale_codes:
                if self._scale_codes is None:
                    raise RuntimeError(
                        "MegaMoE-CuteDSL: a weight-scale-code kernel needs the code chunks"
                    )
                fc1_codes, fc2_codes = self._scale_codes
                runtime_kwargs.update(
                    fc1_scale_codes=_to_cute_ptr_cached(fc1_codes),
                    fc2_scale_codes=_to_cute_ptr_cached(fc2_codes),
                )
            if self.adaptive_route_experts:
                if self._adaptive_route is None:
                    raise RuntimeError(
                        "MegaMoE-CuteDSL: an adaptive-route kernel needs the layer's adaptive route; got None."
                    )
                *addresses, route_tokens, first = self._adaptive_route  # checked by the op
                for name, address in zip(_ADAPTIVE_ROUTE_BUFFERS, addresses):
                    runtime_kwargs[f"adaptive_route_{name}"] = _adaptive_route_scalar(
                        cutlass.Int64, address
                    )
                runtime_kwargs["adaptive_route_stats_tokens"] = _adaptive_route_scalar(
                    cutlass.Int32, route_tokens
                )
                runtime_kwargs["adaptive_route_stats_first"] = _adaptive_route_scalar(
                    cutlass.Int32, 1 if first else 0
                )
            unreduced_slot = (
                _ACTIVE_MEGAMOE_UNREDUCED_SLOT.get()
                if _ACTIVE_MEGAMOE_UNREDUCED_SLOT is not None
                else None
            )
            wire = (
                getattr(getattr(kernel, "combine_format", None), "name", None)
                if unreduced_slot is not None
                else None
            )
            packed_engram = (
                wire == "16e2m1xbf16"
                and hasattr(kernel, "supports_engram_fp4_fold")
                and kernel.supports_engram_fp4_fold()
                and topk_idx.dtype == torch.int64
                and topk_idx.is_contiguous()
                and topk_idx.shape[1] == 6
                and combine_output.dtype == torch.bfloat16
            )
            skip_reduce = (
                unreduced_slot is not None
                and unreduced_slot[0] is None
                and not tuning
                and hasattr(kernel, "topk_reduce_input_region")
                and (wire == "bf16" or packed_engram)
                and not getattr(kernel, "reduce_topk_in_kernel", False)
                and not getattr(kernel, "internode", False)
                and not getattr(kernel, "topk_reduce_persistent", False)
                and not getattr(kernel, "combine_dedup", False)
                and int(combine_output.shape[0]) > 0
            )
            if not topk_reduce:
                # The same kernel and workspaces, launched without its TopkReduce: the caller reduces the plane.
                if (
                    not isinstance(kernel, RubinInferenceGenphaseMegaMoE)
                    or kernel.reduce_topk_in_kernel
                ):
                    raise NotImplementedError(
                        f"{type(kernel).__name__} cannot leave its top-k reduce to the caller"
                    )
                if self.fc2_wire_nvfp4:
                    raise NotImplementedError("the NVFP4 combine wire needs its own top-k reduce")
                skip_reduce = False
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
            launch_cache_key = (
                (cache_key, "skip_topk_reduce")
                if skip_reduce
                else (cache_key, "noreduce")
                if not topk_reduce
                else cache_key
            )
            # The cache key distinguishes helper topology, generation ABI, adaptive route and skip_topk_reduce.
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
                elif not topk_reduce:
                    launch_kernel = copy.copy(kernel)
                    launch_kernel.launch_topk_reduce = False
                else:
                    launch_kernel = kernel
                compiled = cute.compile(launch_kernel, **runtime_kwargs)
                self.__class__.kernel_cache[launch_cache_key] = (compiled, launch_kernel)
            else:
                compiled, launch_kernel = cached
            # Eager launches without helper experts must not overlap the dispatch router:
            # in eager warmup that overlap can trap the persistent kernel's 2-CTA TMEM
            # teardown. Setting TRTLLM_ENABLE_PDL=0 disables PDL (main launch, post-drain
            # trigger, and TopkReduce PDL launch) for all launches, including captured
            # graphs and helper-expert runs.
            from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

            if getattr(launch_kernel, "use_pdl", False) and (
                not get_env_enable_pdl() or (not _capturing and self.helper_expert_count == 0)
            ):
                compiled = self._eager_compiled(launch_cache_key, launch_kernel, runtime_kwargs)
            if _fence:
                # A device error of earlier work surfaces at this sync: before the enqueue hook, so
                # a calibration votes it on every rank instead of leaving its peers in the barrier.
                torch.cuda.current_stream().synchronize()
            megamoe_reached_enqueue()
            if _fence:
                import torch.distributed as _dist

                if profile_vote:
                    profile_vote(f"reset-{_barrier_protocol}")
                elif _have_dist:
                    _verify_megamoe_barrier_protocol_consensus(
                        _dist,
                        int(self.world_size),
                        _barrier_protocol,
                        device=local_workspace.device,
                    )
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
                if _have_dist and not profile_vote:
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
            if profile_vote:
                profile_vote("enqueue")
            self._launch_compiled(
                compiled,
                runtime_kwargs,
                kernel=launch_kernel,
                local_workspace=local_workspace,
                fence_key=_fkey,
            )
            if not topk_reduce:
                _MEGAMOE_UNREDUCED_VIEWS[int(shared_workspace.data_ptr())] = (
                    _workspace_region_view(
                        shared_workspace,
                        launch_kernel,
                        launch_kernel.pre_reduced_activation_region,
                        combine_output.dtype,
                    ),
                    None,
                )
            if skip_reduce and unreduced_slot is not None:
                global _MEGAMOE_LAUNCH_SEQ
                _MEGAMOE_LAUNCH_SEQ += 1
                epoch = _MEGAMOE_LAUNCH_SEQ
                local_ws_ptr, shared_ws_ptr = _fkey[0], _fkey[1]
                _MEGAMOE_LAUNCH_EPOCH[shared_ws_ptr] = epoch
                _MEGAMOE_LAUNCH_EPOCH[local_ws_ptr] = epoch
                region = launch_kernel.topk_reduce_input_region()
                rows = int(combine_output.shape[0])
                off = int(region["byte_offset"])
                nbytes = int(region["nbytes"])
                raw = shared_workspace.view(torch.uint8)
                values = raw[off : off + nbytes]
                fp4_scales = None
                if packed_engram:
                    sf = int(region["scale_offset"])
                    scales = raw[sf : sf + int(region["scale_bytes"])]
                    plane = values.view(region["shape"])[:rows]
                    fp4_scales = scales.view(torch.bfloat16).view(region["scale_shape"])[:rows]
                else:
                    plane = torch.as_strided(
                        values.view(torch.bfloat16),
                        (rows, int(self.num_topk), int(self.hidden_size)),
                        tuple(int(s) for s in region["stride"]),
                    )
                shared_out = None
                shared_live_word = None
                shared_live_rows = None
                if getattr(launch_kernel, "fuse_shared", False):
                    ws = launch_kernel._device_workspace
                    sh_reg = launch_kernel.shared_output_region
                    sh_base = local_workspace.view(torch.uint8)
                    if ws.region(sh_reg).buffer_space == "tmp":
                        sh_base = sh_base[_megamoe_tmp_buffer_span(launch_kernel)[0] :]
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
                unreduced_slot[0] = MegaMoEUnreducedBF16(
                    combine_plane=plane,
                    fp4_scales=fp4_scales,
                    topk_idx=topk_idx[:rows, : int(self.num_topk)],
                    num_experts=num_experts,
                    topk_score=scores_view,
                    shared_output=shared_out,
                    is_live=(
                        lambda _sp=shared_ws_ptr, _lp=local_ws_ptr, _ep=epoch: (
                            _MEGAMOE_LAUNCH_EPOCH.get(_sp) == _ep
                            and _MEGAMOE_LAUNCH_EPOCH.get(_lp) == _ep
                        )
                    ),
                    shared_live_row_word=shared_live_word,
                    shared_live_rows=shared_live_rows,
                )
            elif _MEGAMOE_LAUNCH_EPOCH:
                _MEGAMOE_LAUNCH_EPOCH.pop(_fkey[0], None)
                _MEGAMOE_LAUNCH_EPOCH.pop(_fkey[1], None)
            # Published once the kernel is enqueued: the map names only tactics that launched.
            # Only while a balancer waits for them (record_megamoe_launched_tactics), and only for a
            # real launch, not an autotuner candidate.
            if _MEGAMOE_RECORDING_LAUNCHES and self._profiling_scratch is None:
                key = megamoe_launch_key(
                    self.world_size,
                    self.num_topk,
                    self.num_experts_per_rank,
                    self.hidden_size,
                    self.intermediate_size_per_partition,
                    self.max_tokens_per_rank,
                    self.combine_format,
                )
                _MEGAMOE_LAUNCHED_TACTICS[key] = _unpack_tactic(tactic_t)
            return combine_output

        def _launch_compiled(
            self,
            compiled: Any,
            runtime_kwargs: dict,
            *,
            kernel: Any,
            local_workspace: torch.Tensor,
            fence_key: Tuple,
        ) -> None:
            """Launch ``compiled`` with ``runtime_kwargs``; a subclass may also record the launch.

            ``kernel`` is the resolved kernel, ``local_workspace`` its local workspace and
            ``fence_key`` the barrier-fenced (local, shared) workspace pairing of the launch.
            """
            del kernel, local_workspace, fence_key
            compiled(**runtime_kwargs)

        def _eager_compiled(self, cache_key: Tuple, kernel: Any, runtime_kwargs: dict) -> Any:
            """The kernel compiled without PDL, for non-graph eager launches or TRTLLM_ENABLE_PDL=0."""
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
        runner_class=None,
        ugpu_weight_layout="none",
        ready_generation_from_device=False,
        adaptive_route_experts=0,
        weight_scale_codes=False,
        fc2_wire_nvfp4=False,
        epilogue_warpgroups=1,
    ):
        """Reuse a runner by its complete constructor key.

        ``runner_class`` (None: ``Sm100MegaMoENvfp4Runner``) is the class to build; it is part of the key.
        Reset profiling scratch on reuse; each op call supplies fresh READY inputs.
        """
        runner_class = runner_class or Sm100MegaMoENvfp4Runner
        args = (
            runner_class,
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
            adaptive_route_experts,
            bool(weight_scale_codes),
            bool(fc2_wire_nvfp4),
            int(epilogue_warpgroups),
        ) + ((True,) if ready_generation_from_device else ())

        def _make():
            return runner_class(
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
                adaptive_route_experts=adaptive_route_experts,
                weight_scale_codes=bool(weight_scale_codes),
                fc2_wire_nvfp4=bool(fc2_wire_nvfp4),
                epilogue_warpgroups=int(epilogue_warpgroups),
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
        # Adaptive route tail (all or none): the router maps ``adaptive_route_experts`` experts' staged ids
        # through the layer's packed route table row and adds the live rows' picks to its statistics row and
        # forward count while ``adaptive_route_stats_enabled`` is set (the dispatch routers' adaptive route).
        adaptive_route_experts: int = 0,
        adaptive_route_tables: Optional[torch.Tensor] = None,
        adaptive_route_stats: Optional[torch.Tensor] = None,
        adaptive_route_forwards: Optional[torch.Tensor] = None,
        adaptive_route_stats_enabled: Optional[torch.Tensor] = None,
        adaptive_route_live_word: Optional[torch.Tensor] = None,
        adaptive_route_stats_tokens: int = 0,
        adaptive_route_stats_first: bool = True,
        tune_sm103_combine: bool = False,
        # Routed weights' SFs as 4-bit exponent-offset codes (SM107 gen-phase, both or neither); alphas hold the bases.
        fc1_scale_codes: Optional[torch.Tensor] = None,
        fc2_scale_codes: Optional[torch.Tensor] = None,
        # SM107 gen-phase: NVFP4 FC2 codes with BF16 per-16 maxima on the combine plane (a lossy wire; caller's choice).
        fc2_wire_nvfp4: bool = False,
        # False (SM107 gen-phase): the caller runs the polled top-k reduce and clears the plane before the next launch.
        topk_reduce: bool = True,
        # 2: a second epilogue warpgroup shares each accumulator tile (SM107 generation-phase kernel); the same bits.
        epilogue_warpgroups: int = 1,
    ) -> None:
        """Run the fused MegaMoE CuteDSL NVFP4 kernel.

        Inputs are pre-staged by the caller (the ``MegaMoECuteDsl``
        backend in ``mega_moe_cute_dsl.py``). ``tactic_autotune=True``
        (``MEGAMOE_TACTIC_AUTOTUNE=1`` bench opt-in) picks the tactic via
        the full AutoTuner search. The backend requests a bounded comparison
        for eligible SM103 buckets during native distributed tuning. Pass ``precomputed_tactic``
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
        top-k reduction into ``combine_output``.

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
        weight_scale_codes = fc1_scale_codes is not None
        if weight_scale_codes != (fc2_scale_codes is not None):
            raise ValueError("fc1_scale_codes and fc2_scale_codes come together")
        if weight_scale_codes and tactic_autotune:
            raise NotImplementedError(
                "weight scale codes take the default tactic, not an autotuned one"
            )
        if sm_version not in (100, 103, 107):
            raise RuntimeError(
                f"MegaMoE NVFP4 requires SM100, SM103, or SM107; got SM{sm_version}."
            )

        bucket_output = combine_output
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
            runner_class=_active_megamoe_runner_class(),
            ugpu_weight_layout=ugpu_weight_layout,
            ready_generation_from_device=ready_generation_from_device,
            adaptive_route_experts=adaptive_route_experts,
            weight_scale_codes=weight_scale_codes,
            fc2_wire_nvfp4=fc2_wire_nvfp4,
            epilogue_warpgroups=epilogue_warpgroups,
        )
        runner._scale_codes = (fc1_scale_codes, fc2_scale_codes) if weight_scale_codes else None
        if adaptive_route_experts:
            # The adaptive route belongs to this launch too. The runner keeps its addresses, not
            # its tensors: a cached runner holds no balancer storage after its last launch.
            runner._adaptive_route = (
                *_adaptive_route_addresses(
                    (
                        adaptive_route_tables,
                        adaptive_route_stats,
                        adaptive_route_forwards,
                        adaptive_route_stats_enabled,
                        adaptive_route_live_word,
                    ),
                    int(adaptive_route_experts),
                    int(num_experts_per_rank) * int(world_size),
                    activation.device,
                ),
                int(adaptive_route_stats_tokens),
                bool(adaptive_route_stats_first),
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
        # Shared fusion can remove the only alternative after the workspace probe.
        if shared_intermediate_size is not None and runner.schedule_candidates is None:
            tune_sm103_combine = False
        if tune_sm103_combine and (
            activation.shape[0] != max_tokens_per_rank
            or (shared_intermediate_size is None and bucket_output.shape[0] != max_tokens_per_rank)
            or precomputed_tactic is not None
            or runner.schedule_candidates is None
        ):
            raise ValueError("SM103 tuning requires an eligible Flash bucket")
        if not tactic_autotune and not tune_sm103_combine:
            # Unrelated launches must not enter a collective sweep during warmup.
            try:
                runner(
                    inputs,
                    tactic=-1
                    if precomputed_tactic is None
                    else _parse_precomputed_tactic(precomputed_tactic),
                    peer_offsets=peer_offsets,
                    shared_workspace=shared_workspace,
                    shared_num_tokens=shared_num_tokens,
                    topk_reduce=topk_reduce,
                )
            finally:
                # Release the cached runner reference to this generation's terminal tensor.
                # The next call supplies fresh READY inputs.
                runner._helper_ready_flags = None
                runner._helper_ready_generation_tensor = None
                runner._shared_live_row_word = None
                runner._scale_codes = None
            return
        if not topk_reduce:
            raise NotImplementedError(
                "topk_reduce=False takes the default tactic, not an autotuned one"
            )
        tuner = AutoTuner.get()
        # In tuning mode the MERGE lockstep sweep runs (made safe by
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
        try:
            if (
                ready_generation_from_device
                and tuner.is_tuning_mode
                and torch.cuda.is_current_stream_capturing()
            ):
                raise RuntimeError("Parent MegaMoE graph must select its tactic before capture")
            tuning_inputs = inputs
            if tune_sm103_combine:
                tuning_inputs = inputs.copy()
                # Fused outputs have live, padded or zero-rank shapes. The activation keys
                # the bucket. Use a fixed view until the pre-hook installs writable scratch.
                tuning_inputs[11] = (
                    bucket_output if shared_intermediate_size is None else bucket_output[:1, :1]
                )
                # Profile the full bucket even when the priming launch has no live shared rows.
                runner._shared_live_row_word = None
            _, best_tactic = tuner.choose_one(
                _megamoe_tuning_op_name(runner.helper_expert_count),
                [runner],
                runner.get_tuning_config(),
                tuning_inputs,
                lookup_only=tune_sm103_combine and _MEGAMOE_GRAPH_CAPTURE_SEEN,
                coordinate=tune_sm103_combine,
                peer_offsets=prof_peer_offsets,
                shared_workspace=prof_shared_workspace,
                shared_num_tokens=max_tokens_per_rank if tune_sm103_combine else shared_num_tokens,
            )
        except _ReturnProfileError as exc:
            logger.warning(f"MegaMoE profiling unavailable, using default tactic: {exc}")
            best_tactic = -1
        finally:
            runner._shared_live_row_word = shared_live_row_word
            runner._profiling_scratch = None
            runner._profiling_scratch_factory = None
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
                coordinate=tune_sm103_combine and tuner.is_tuning_mode,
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
        mutates_args=(
            "combine_output",
            "shared_workspace",
            "adaptive_route_stats",
            "adaptive_route_forwards",
        ),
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
        # Adaptive route tail (all or none): the router maps ``adaptive_route_experts`` experts' staged ids
        # through the layer's packed route table row and adds the live rows' picks to its statistics row and
        # forward count while ``adaptive_route_stats_enabled`` is set (the dispatch routers' adaptive route).
        adaptive_route_experts: int = 0,
        adaptive_route_tables: Optional[torch.Tensor] = None,
        adaptive_route_stats: Optional[torch.Tensor] = None,
        adaptive_route_forwards: Optional[torch.Tensor] = None,
        adaptive_route_stats_enabled: Optional[torch.Tensor] = None,
        adaptive_route_live_word: Optional[torch.Tensor] = None,
        adaptive_route_stats_tokens: int = 0,
        adaptive_route_stats_first: bool = True,
        tune_sm103_combine: bool = False,
        # Routed weights' SFs as 4-bit exponent-offset codes (SM107 gen-phase, both or neither); alphas hold the bases.
        fc1_scale_codes: Optional[torch.Tensor] = None,
        fc2_scale_codes: Optional[torch.Tensor] = None,
        # SM107 gen-phase: NVFP4 FC2 codes with BF16 per-16 maxima on the combine plane (a lossy wire; caller's choice).
        fc2_wire_nvfp4: bool = False,
        # False (SM107 gen-phase): the caller runs the polled top-k reduce and clears the plane before the next launch.
        topk_reduce: bool = True,
        # 2: a second epilogue warpgroup shares each accumulator tile (SM107 generation-phase kernel); the same bits.
        epilogue_warpgroups: int = 1,
    ) -> None:
        return None

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# FORKED_FROM: tensorrt_llm/_torch/moe/custom_ops/cute_dsl_megamoe_custom_op.py@0d95ec46cc

"""CuteDSL MegaMoE NVFP4 custom op + TunableRunner.

Wraps the architecture-specific MegaMoE kernel (see
``tensorrt_llm/_torch/cute_dsl_kernels/cutedsl_megamoe/``) into the
standard TRT-LLM CuteDSL op pattern used by
``cute_dsl_custom_ops.py``:

* :class:`Sm100MegaMoENvfp4Runner` is the historically named
  architecture-dispatching :class:`TunableRunner` that
  owns the kernel compile cache, the candidate-tactic enumeration, and
  the per-launch ``cute.compile`` + invocation. Tactic representation
  is a tuple of JSON-friendly primitives so ``eval(repr(tactic))``
  round-trips (required by the autotuner cache).
* ``m31_megamoe::cute_dsl_megamoe_nvfp4_blackwell`` is the historically named
  architecture-dispatching torch
  custom op that the ``MegaMoECuteDsl`` backend calls from
  ``run_moe``. ``tactic_autotune=True`` (bench-only, enabled via the
  ``MEGAMOE_TACTIC_AUTOTUNE=1`` env var read by the backend) runs
  ``AutoTuner.choose_one`` per call; the default bypasses the AutoTuner
  and uses a shape-tuned tactic when available, otherwise the deterministic
  token-bucket heuristic tactic.

The backend never instantiates :class:`Sm100MegaMoENvfp4Runner`
directly; this mirrors how ``CuteDslFusedMoE`` only consumes
``torch.ops.trtllm.cute_dsl_nvfp4_*`` and never reaches into
``cute_dsl_custom_ops.py`` for its inner runners. Keeping the boundary
here lets us evolve the tactic enumeration / compile cache without
touching the MoE backend.
"""

from __future__ import annotations

import dataclasses
import functools
import os
import threading
import weakref
from typing import Any, ClassVar, Dict, List, Optional, Tuple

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
from tensorrt_llm._torch.utils import (
    get_last_power_of_2_num_tokens_buckets,
    last_positive_power_of_2,
)
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger
from tensorrt_llm.math_utils import ceil_div, pad_up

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

# Bumped on every prune: some barrier pairing was re-zeroed or its workspace
# died, so every cached launch (_MEGAMOE_LAUNCH_CACHE) recorded before is stale.
_MEGAMOE_FENCE_EPOCH: int = 0


def _megamoe_prune_fenced_keys(dead_keys) -> None:
    """Drop ``dead_keys`` from ``_MEGAMOE_FENCED_KEYS`` and their recorded
    workspace storage weakrefs (single helper so the two cannot drift)."""
    global _MEGAMOE_FENCE_EPOCH
    _MEGAMOE_FENCE_EPOCH += 1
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
# Raw addresses, never pruned: a shared workspace freed and re-allocated at a
# recorded address would have its first fence refused. Providers live as long
# as their backend, so that cannot happen while the graphs do.
_MEGAMOE_CAPTURED_SHARED_PTRS: set = set()

# True once ANY MegaMoE launch was captured into a CUDA graph. Before that
# the whole local-workspace cache is safely evictable; afterwards only
# tuning-latched entries may go. See ``release_megamoe_profiling_scratch``.
_MEGAMOE_GRAPH_CAPTURE_SEEN: bool = False


# ---------------------------------------------------------------------------
# Tactic representation (v4: 10-tuple perf knobs)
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
#    schedule_policy,     # ("grouped" | "phase_interleave", optional hint)
#    work_id_mode,        # "grid_stride" | "atomic_counter"
#    token_back_mode,     # "epi_warps" | "standalone_warps" | "reuse_dispatch_warps"
#    use_bulk_fc2_store,  # bool (epi -> peer UBLK; non-epi -> local TMA)
#    fc2_tma_stages,      # optional staged-bulk depth
#    flag_batch,          # int >= 1 (standalone_warps requires == 1)
#    epi_flag_batch)      # (int, int) fc1/fc2 done-counter publish batch
#
# Derived / out-of-tuple:
#   use_2cta_instrs      = (mma_tiler_mnk[0] == 256), derived in _build_kernel.
#   in_kernel_fc2_reduce -- functional config in runner unique_id, NOT a perf knob.
#
# Tuple wrapping makes the tactic hashable, which AutoTuner needs for the
# tactics cache.

_TACTIC_LEN = 10
_LEGACY_TACTIC_LEN = 8

# Kernel-side ceiling: ``flag_batch`` is hard-checked ``[1, 32]`` and
# ``epi_flag_batch`` entries are SILENTLY clamped to ``[1, 32]``; reject > 32
# here so a hand-supplied tactic fails fast instead of silently running at 32.
_FLAG_BATCH_MAX = 32


def _unpack_tactic(tactic: Tuple) -> Tuple:
    """Return the canonical 10 fields, accepting the legacy 8-tuple.

    Legacy tactics map ``static`` to grid-stride work IDs and preserve their
    grouped scheduling hint. Their single-stage bulk store is represented
    explicitly so old autotuner cache entries keep identical code generation.
    Validation remains centralized in :func:`validate_megamoe_tactic`.
    """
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
        ) = tactic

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
    )


def default_megamoe_tactic(num_tokens: int) -> Tuple:
    """Deterministic token-bucket fallback when no shape-tuned default
    exists; never profiled by the autotuner."""
    if num_tokens <= 1024:
        # decode winner: N128 only helps epi_warps + bulk.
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
        )
    # prefill: atomic_counter only helps the very large tail (>=16384).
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
    )


# ---------------------------------------------------------------------------
# Curated tuning space with staged-store and mixed-CGA candidates, filtered through
# ``validate_megamoe_tactic``. MUST be identical on every EP rank: the MERGE
# tuning sweep runs the candidate list in lockstep across ranks, so there is
# deliberately NO runtime knob selecting a different space.
# ---------------------------------------------------------------------------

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

_SM107_GENPHASE_TACTICS: dict[int, Tuple] = {
    32: (
        [256, 128, 256],
        [4, 1, 1],
        None,
        ("phase_interleave", 3),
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
        ("phase_interleave", 3),
        "atomic_counter",
        "epi_warps",
        True,
        1,
        1,
        (1, 4),
    ),
    128: (
        [256, 256, 256],
        [4, 1, 1],
        None,
        ("phase_interleave", 3),
        "atomic_counter",
        "epi_warps",
        True,
        1,
        1,
        (1, 4),
    ),
    192: (
        [256, 256, 256],
        [4, 1, 1],
        None,
        ("phase_interleave", 3),
        "atomic_counter",
        "epi_warps",
        True,
        1,
        1,
        (1, 4),
    ),
    256: (
        [256, 256, 256],
        [4, 1, 1],
        None,
        ("phase_interleave", 3),
        "atomic_counter",
        "epi_warps",
        True,
        1,
        1,
        (1, 1),
    ),
    384: (
        [256, 256, 256],
        [4, 1, 1],
        None,
        ("phase_interleave", 3),
        "atomic_counter",
        "epi_warps",
        True,
        2,
        1,
        (1, 1),
    ),
    512: (
        [256, 256, 256],
        [4, 1, 1],
        None,
        ("phase_interleave", 3),
        "atomic_counter",
        "epi_warps",
        True,
        2,
        1,
        (1, 4),
    ),
    1024: (
        [256, 256, 256],
        [4, 1, 1],
        None,
        ("phase_interleave", None),
        "atomic_counter",
        "epi_warps",
        True,
        2,
        1,
        (1, 1),
    ),
}
_SM107_GENPHASE_MAX_TOKENS_PER_RANK = 1024
# SM107 tile K every kernel builds, and the tile K only the generation-phase kernel builds (its FC1 gather writes
# 64-byte packed FP4 rows in SW64 stages at K 128); a launch at a generation-phase-only K never falls back to another
# kernel (``_construct_megamoe_kernel``).
_SM107_GENERIC_MMA_TILE_K: Tuple[int, ...] = (256, 512)
_SM107_GENPHASE_ONLY_MMA_TILE_K: Tuple[int, ...] = (128,)
_SM107_GENERIC_KERNEL_BUCKETS: frozenset[int] = frozenset()
_SM107_IN_KERNEL_FC2_REDUCE_BUCKETS: frozenset[int] = frozenset({32})

# MiniMax-M3.1 NVFP4 at DEP8, bucket 128, as _sm107_genphase_shape_key reduces its problem key.
_M31_DEP8_BUCKET128_SHAPE_KEY: Tuple = (
    107,
    8,
    4,
    16,
    6144,
    3072,
    6144,
    128,
    "torch.bfloat16",
    False,
    False,
    "bf16",
)


# MiniMax-M3.1 NVFP4 at DEP32 (EP32: 4 local experts a rank, or ``local_experts`` slots with redundant expert slots),
# as _sm107_genphase_shape_key reduces its problem key, for one token bucket.
def _m31_dep32_shape_key(bucket: int, local_experts: int = 4) -> Tuple:
    return (
        107,
        32,
        4,
        local_experts,
        6144,
        3072,
        6144,
        bucket,
        "torch.bfloat16",
        False,
        False,
        "bf16",
    )


_M31_DEP32_BUCKET32_SHAPE_KEY: Tuple = _m31_dep32_shape_key(32)
_M31_DEP32_BUCKET128_SHAPE_KEY: Tuple = _m31_dep32_shape_key(128)

# Generation-phase tactics for one problem shape, taken ahead of the bucket's _SM107_GENPHASE_TACTICS entry by every
# default-tactic lookup (provider sizing, the deferred-reduce plane, the launch). A key is the problem key reduced by
# _sm107_genphase_shape_key: the activation constants and a partition launch shape do not pick the schedule.
_SM107_GENPHASE_SHAPE_TACTICS: dict[Tuple, Tuple] = {
    # The bucket's ladder tactic with phase-interleave hint 8 and 128-token tiles (at ~20 tokens an expert, two token
    # tiles a 256-row expert block instead of one; each output keeps its K order, so the outputs are bitwise the same).
    _M31_DEP8_BUCKET128_SHAPE_KEY: (
        [256, 128, 256],
        [4, 1, 1],
        None,
        ("phase_interleave", 8),
        "atomic_counter",
        "epi_warps",
        True,
        1,
        1,
        (1, 4),
    ),
    # DEP32, bucket 32: the ladder tactic with done-counter publish batch (1, 1) (fewer rows a tile at 4 local
    # experts; the batch only times the flag publishes, the outputs are bitwise the same).
    _M31_DEP32_BUCKET32_SHAPE_KEY: (
        [256, 128, 256],
        [4, 1, 1],
        None,
        ("phase_interleave", 3),
        "atomic_counter",
        "epi_warps",
        True,
        1,
        1,
        (1, 1),
    ),
    # DEP32, bucket 128: the ladder tactic with 128-token tiles (two token tiles a 256-row expert block instead of
    # one; each output keeps its K order, so the outputs are bitwise the same).
    _M31_DEP32_BUCKET128_SHAPE_KEY: (
        [256, 128, 256],
        [4, 1, 1],
        None,
        ("phase_interleave", 3),
        "atomic_counter",
        "epi_warps",
        True,
        1,
        1,
        (1, 4),
    ),
}

# DEP32 with redundant expert slots (6 slots a rank: 4 + 2 spare): each bucket keeps the 4-expert tactic.
for _bucket in (32, 128):
    _SM107_GENPHASE_SHAPE_TACTICS[_m31_dep32_shape_key(_bucket, 6)] = _SM107_GENPHASE_SHAPE_TACTICS[
        _m31_dep32_shape_key(_bucket)
    ]
del _bucket

# Prefill tactics for one problem shape above the generation-phase ladder, taken ahead of default_megamoe_tactic by
# every default-tactic lookup; keyed like _SM107_GENPHASE_SHAPE_TACTICS. Each entry keeps the kernel's results bit for
# bit (same tile, same reduce form) and only changes the work schedule, the token-back warps and the FC2 store.
_SM107_PREFILL_SHAPE_TACTICS: dict[Tuple, Tuple] = {
    # MiniMax-M3.1 NVFP4 at DEP2 (context phase), bucket 16384: standalone token-back warps with the FC2 TMA store.
    (107, 2, 4, 64, 6144, 3072, 6144, 16384, "torch.bfloat16", False, False, "bf16"): (
        [256, 256, 256],
        [2, 1, 1],
        None,
        ("grouped", 512),
        "grid_stride",
        "standalone_warps",
        True,
        None,
        1,
        (2, 4),
    ),
}


# MiniMax-M3.1 NVFP4 on a single-rank EP group (all 128 experts on one GPU: a pipeline stage or a TEP rank): the
# ``_sm107_genphase_shape_key`` fields ahead of max_tokens_per_rank, and the fields after it. From bucket 16384 its
# context-phase launches take the phase-interleaved mixed-CGA tactic of the DSv4 Pro prefill buckets (4-CTA
# clusters with 2-CTA fallback, phase-interleave hint 3, atomic-counter work ids, epilogue token-back warps, FC2 TMA
# store in 2 stages, flag batch 1) instead of default_megamoe_tactic's (2-CTA clusters, grouped, reuse-dispatch
# token-back warps, no FC2 TMA store, flag batch 8): about -13 % per launch at 16K and -16..-19 % at 32K-64K. Same
# MMA tile and reduce form, so the outputs keep their bits; only the work schedule, the cluster shape, the token-back
# warps and the FC2 store change. Buckets up to 8192 already run an epilogue-warp FC2 TMA-store tactic and gain
# nothing.
_M31_EP1_CTX_SHAPE_PREFIX: Tuple = (107, 1, 4, 128, 6144, 3072, 6144)
# B18 (PP2NX, default on): the same single-rank context shape with the shared expert as an
# always-routed 129th expert in a 5th top-k slot. Same tactic and the same deferred plane (slots 0..3; the 5th
# slot's rows go to their own output, se_slot_to_shared).
_M31_EP1_B18_CTX_SHAPE_PREFIX: Tuple = (107, 1, 5, 129, 6144, 3072, 6144)
_M31_EP1_CTX_SHAPE_PREFIXES: Tuple = (_M31_EP1_CTX_SHAPE_PREFIX, _M31_EP1_B18_CTX_SHAPE_PREFIX)
# The bf16 and MXFP8 (32e4m3xe8m0) combine rows share the tactic: the FC2 epilogue and the reduce change, not the
# MMA tile or the schedule.
_M31_EP1_CTX_SHAPE_SUFFIXES: Tuple = (
    ("torch.bfloat16", False, False, "bf16"),
    ("torch.bfloat16", False, False, "32e4m3xe8m0"),
)
_M31_EP1_CTX_MIN_BUCKET = 16384
_M31_EP1_CTX_TACTIC: Tuple = (
    [256, 256, 256],
    [4, 1, 1],
    [2, 1, 1],
    ("phase_interleave", 3),
    "atomic_counter",
    "epi_warps",
    True,
    2,
    1,
    (1, 4),
)


# B18 at DEP2 (default on): the DEP2 context shape with the shared expert as an always-routed NVFP4 expert, one copy
# per rank (65 experts a rank, a 5th top-k slot). Its deferred launch sends the 5th slot's FC2 rows to the rank-local
# shared-expert rows from the FC2 epilogue (se_slot_to_shared), so from bucket 16384 it runs the epilogue-warp
# token-back tactic of the single-rank context shape instead of the DEP2 standalone-warp one (whose token-back warps
# push every slot to the plane).
_M31_DEP2_B18_CTX_SHAPE_PREFIX: Tuple = (107, 2, 5, 65, 6144, 3072, 6144)


def _m31_ep1_ctx_tactic(shape_key: Tuple) -> Optional[Tuple]:
    """The single-rank context-phase tactic for ``shape_key`` (a ``_sm107_genphase_shape_key``), or None. The DEP2
    B18 shape (``_M31_DEP2_B18_CTX_SHAPE_PREFIX``) takes it too."""
    if (
        tuple(shape_key[:7]) not in _M31_EP1_CTX_SHAPE_PREFIXES + (_M31_DEP2_B18_CTX_SHAPE_PREFIX,)
        or tuple(shape_key[8:]) not in _M31_EP1_CTX_SHAPE_SUFFIXES
        or int(shape_key[7]) < _M31_EP1_CTX_MIN_BUCKET
    ):
        return None
    return _M31_EP1_CTX_TACTIC


def _sm107_genphase_shape_key(problem_key: Tuple) -> Tuple:
    """The fields of a problem key (``_megamoe_problem_key``) that key ``_SM107_GENPHASE_SHAPE_TACTICS``."""
    return tuple(problem_key[:10]) + tuple(problem_key[13:15])


def _sm107_tactic_bucket(max_tokens_per_rank: int) -> Optional[int]:
    if (
        min(_SM107_GENPHASE_TACTICS) <= max_tokens_per_rank
        and max_tokens_per_rank <= _SM107_GENPHASE_MAX_TOKENS_PER_RANK
    ):
        for bucket in _SM107_GENPHASE_TACTICS:
            if max_tokens_per_rank <= bucket:
                return bucket
    return None


def megamoe_genphase_admits(max_tokens_per_rank: int) -> bool:
    """Whether a launch of ``max_tokens_per_rank`` rows a rank runs the generation-phase kernel (sm_107 buckets)."""
    bucket = _sm107_tactic_bucket(int(max_tokens_per_rank))
    return bucket is not None and bucket not in _SM107_GENERIC_KERNEL_BUCKETS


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
    launch_shape: Optional[Tuple[int, int]] = None,
) -> Tuple:
    # The partition launch shape is appended only when it is set, so whole-device keys keep their length.
    key = (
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
    )
    if launch_shape is None:
        return key
    return key + ((int(launch_shape[0]), int(launch_shape[1])),)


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
) -> Tuple:
    if combine_format != "bf16":
        # The single-rank context tactic writes MXFP8 combine rows from its epilogue warps as well (UBLK FC2 store).
        if combine_format == "32e4m3xe8m0" and shape_tuned_tactic == _M31_EP1_CTX_TACTIC:
            return shape_tuned_tactic
        return _MEGAMOE_NONBULK_STANDALONE_TACTIC
    bucket = _sm107_tactic_bucket(max_tokens_per_rank) if sm_version == 107 else None
    if bucket is not None:
        expected_in_kernel_fc2_reduce = _sm107_use_in_kernel_fc2_reduce(
            max_tokens_per_rank, apply_topk_in_fc1
        )
        if in_kernel_fc2_reduce != expected_in_kernel_fc2_reduce:
            return _MEGAMOE_NONBULK_STANDALONE_TACTIC
        if genphase_shape_tactic is not None:
            return genphase_shape_tactic
        return _SM107_GENPHASE_TACTICS[bucket]
    if in_kernel_fc2_reduce:
        return _MEGAMOE_NONBULK_STANDALONE_TACTIC
    if shape_tuned_tactic is not None:
        return shape_tuned_tactic
    return default_megamoe_tactic(num_tokens)


def _sm107_genphase_shape_tactic(problem_key: Tuple) -> Optional[Tuple]:
    """``problem_key``'s entry in ``_SM107_GENPHASE_SHAPE_TACTICS``, or None when it has none or the table is off."""
    if _GENPHASE_SHAPE_TACTICS_DISABLED:
        return None
    shape_key = _sm107_genphase_shape_key(problem_key)
    tactic = _SM107_GENPHASE_SHAPE_TACTICS.get(shape_key)
    if tactic is None:
        return None
    logger.info_once(
        f"MegaMoE: the generation-phase kernel of shape {shape_key} runs the tactic {tactic}.",
        key=f"megamoe_genphase_shape_tactic_{shape_key}",
    )
    return tactic


def _sm107_prefill_shape_tactic(problem_key: Tuple) -> Optional[Tuple]:
    """``problem_key``'s entry in ``_SM107_PREFILL_SHAPE_TACTICS``, or None when it has none or the table is off."""
    shape_key = _sm107_genphase_shape_key(problem_key)
    ep1_tactic = _m31_ep1_ctx_tactic(shape_key)
    if ep1_tactic is not None:
        logger.info_once(
            f"MegaMoE: the single-rank prefill kernel of shape {shape_key} runs the tactic {ep1_tactic}.",
            key=f"megamoe_ep1_prefill_tactic_{shape_key}",
        )
        return ep1_tactic
    tactic = _SM107_PREFILL_SHAPE_TACTICS.get(shape_key)
    if tactic is not None:
        logger.info_once(
            f"MegaMoE: the prefill kernel of shape {shape_key} runs the tactic {tactic}.",
            key=f"megamoe_prefill_shape_tactic_{shape_key}",
        )
    return tactic


def _default_megamoe_tactic_for_key(problem_key: Tuple, *, num_tokens: int) -> Tuple:
    return _default_megamoe_tactic_for_problem(
        sm_version=problem_key[0],
        max_tokens_per_rank=problem_key[7],
        num_tokens=num_tokens,
        apply_topk_in_fc1=problem_key[9],
        in_kernel_fc2_reduce=problem_key[13],
        combine_format=problem_key[14],
        shape_tuned_tactic=_sm107_prefill_shape_tactic(problem_key),
        genphase_shape_tactic=_sm107_genphase_shape_tactic(problem_key),
    )


def _megamoe_default_tactic_candidates(tactic: Tuple) -> Tuple[Tuple, ...]:
    """Return the heuristic tactic followed by shape-safe fallbacks."""
    candidates = [tactic]
    schedule_policy = _unpack_tactic(tactic)[3]
    if schedule_policy[0] == "phase_interleave" and schedule_policy[1] is not None:
        auto_hint_tactic = list(tactic)
        auto_hint_tactic[3] = ("phase_interleave", None)
        candidates.append(tuple(auto_hint_tactic))
    if _MEGAMOE_NONBULK_STANDALONE_TACTIC not in candidates:
        candidates.append(_MEGAMOE_NONBULK_STANDALONE_TACTIC)
    return tuple(candidates)


def _resolve_megamoe_kernel_tactic(
    tactic: Tuple, *, allow_fallback: bool, build: Any
) -> Tuple[Any, Tuple]:
    """Build ``tactic``, retrying safe defaults only for heuristic selection."""
    candidates = _megamoe_default_tactic_candidates(tactic) if allow_fallback else (tactic,)
    first_error = None
    for candidate in candidates:
        try:
            built = build(candidate)
        except ValueError as exc:
            if first_error is None:
                first_error = exc
            logger.debug(f"[MegaMoE] rejected tactic {candidate!r}: {type(exc).__name__}: {exc}")
            continue
        if first_error is not None:
            # A fallback runs in place of the requested tactic: say why, once per pair.
            logger.warning_once(
                f"[MegaMoE] tactic {tactic!r} was rejected ({type(first_error).__name__}: {first_error}); "
                f"running the fallback {candidate!r}.",
                key=f"megamoe_tactic_fallback_{tactic!r}_{candidate!r}",
            )
        return built, candidate
    if first_error is None:
        raise RuntimeError("MegaMoE default tactic resolution had no candidates")
    # The requested tactic's own rejection, not the last fallback's.
    raise first_error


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
    launch_cluster_count: Optional[int] = None,
) -> Tuple[int, Optional[int], Optional[int], int]:
    """Resolve canonical launch slots and physical mixed-CGA occupancy.

    The fallback occupancy probe describes a full fallback-only launch. A
    mixed launch first keeps every preferred cluster, then fills only the
    remaining CTA capacity with complete fixed groups of fallback clusters.
    One fixed group covers the same CTA count as one preferred cluster and is
    therefore one canonical scheduler slot.

    ``launch_cluster_count`` replaces the full-device occupancy query for a
    launch confined to an SM partition. It must not exceed the clusters that
    are co-resident in that partition, because the tail barrier needs every
    CTA resident at once; only single-shape launches accept it.
    """
    preferred_size = int(preferred_cluster_shape[0]) * int(preferred_cluster_shape[1])
    single_shape = fallback_cluster_shape is None or tuple(fallback_cluster_shape[:2]) == tuple(
        preferred_cluster_shape[:2]
    )
    if launch_cluster_count is not None:
        if not single_shape:
            raise ValueError("A launch_cluster_count override needs a single cluster shape.")
        if launch_cluster_count <= 0:
            raise ValueError(f"launch_cluster_count must be positive, got {launch_cluster_count}.")
        return launch_cluster_count, None, None, launch_cluster_count * preferred_size
    if single_shape:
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


def _normalize_launch_shape(
    launch_shape: Optional[Tuple[int, int]],
) -> Optional[Tuple[int, int]]:
    """Validate a ``(clusters, pushers)`` partition launch shape."""
    if launch_shape is None:
        return None
    clusters, pushers = (int(value) for value in launch_shape)
    if clusters <= 0 or pushers <= 0:
        raise ValueError(f"launch_shape needs positive clusters and pushers, got {launch_shape}.")
    return clusters, pushers


def _skip_topk_reduce(*_args) -> None:
    """Stands in for the launcher's top-k reduce when the caller reduces the plane."""


class _DeferredTopkReduce:
    """Kernel mixin whose launcher stops after the main kernel (generation-phase kernel, or the sm_107 generic
    kernel above the generation-phase range, :func:`_generic_deferred_kernel_class`).

    The launch leaves one FC2 row per (token, top-k slot) in the pre-reduced
    plane of ``shared_workspace``; the caller reduces it. Device code and
    workspaces are those of the plain launch. The plane is overwritten by the
    next launch that uses the same ``shared_workspace``, on any rank, so the
    caller has to consume it before this rank's next such launch.
    """

    defer_topk_reduce: ClassVar[bool] = True

    def __init__(self, problem_desc, impl_desc) -> None:
        super().__init__(problem_desc, impl_desc)
        if self.reduce_topk_in_kernel:
            raise ValueError(
                "defer_topk_reduce needs the standalone top-k reduce (reduce_topk_in_kernel=False)."
            )
        self._topk_reduce = _skip_topk_reduce

    def name(self) -> str:
        return f"{super().name()}_deferred_reduce"

    def pre_reduced_activation_plane(self) -> Tuple[int, Tuple[int, ...], Tuple[int, ...]]:
        """Byte offset in ``shared_workspace``, shape and element strides of the plane."""
        workspace = self._device_workspace
        region = self.pre_reduced_activation_region
        return (
            int(workspace.offset(region)),
            tuple(int(extent) for extent in workspace.region(region).shape),
            tuple(int(stride) for stride in workspace.stride(region)),
        )


def _slot_map_experts(slot_map: Optional[torch.Tensor]) -> int:
    """The logical expert count a redundant-slot map covers (0 without one): ``SLOT_MAP_WIDTH`` Int32 entries each."""
    if slot_map is None:
        return 0
    from .megamoe_replica_plan import SLOT_MAP_WIDTH

    if (
        slot_map.dtype != torch.int32
        or slot_map.dim() != 1
        or not slot_map.is_contiguous()
        or slot_map.numel() == 0
        or slot_map.numel() % SLOT_MAP_WIDTH != 0
    ):
        raise ValueError(
            f"slot_map must be a contiguous 1-D int32 tensor of experts x {SLOT_MAP_WIDTH} entries, got "
            f"{slot_map.dtype} {tuple(slot_map.shape)}."
        )
    return slot_map.numel() // SLOT_MAP_WIDTH


def _genphase_kernel_variant(
    pusher_cta_count: Optional[int] = None,
    defer_topk_reduce: bool = False,
    weight_evict_first: bool = False,
    token_comm_pdl: bool = False,
    batched_publish: bool = False,
    fenceless_exchange: bool = False,
    sort_local_prefix: bool = False,
    tail_single_sync: bool = False,
    die_aware: bool = False,
    die_table_words: Optional[Tuple[int, ...]] = None,
    rq_scaling_factor: Optional[float] = None,
    norm_emit: bool = False,
    slot_map_experts: int = 0,
    epoch_tail: bool = False,
) -> type:
    """Generation-phase kernel class with a launch variant applied.

    ``pusher_cta_count`` replaces the pusher count, a class constant sized for
    a launch over the whole device: a launch confined to an SM partition has
    fewer SMs left for the communication grid. ``defer_topk_reduce`` leaves
    the top-k reduce to the caller (:class:`_DeferredTopkReduce`).
    ``weight_evict_first``, ``token_comm_pdl``, ``batched_publish``, ``fenceless_exchange``,
    ``sort_local_prefix``, ``tail_single_sync`` and ``die_aware`` apply the MegaMoE-local levers of the
    same names (``GenphaseLeverMixin``); ``die_table_words`` is the die-aware scheduler's SM -> die
    table (None: the ``(smid >> 1) & 1`` formula). ``slot_map_experts`` (> 0) runs redundant expert slots: the
    top-k ids name that many logical experts and the launch's slot map names the slot each routed row takes.
    ``epoch_tail`` ends the kernel with the epoch tail (``BlockScaledSwapAbGenphaseMoeKernel.epoch_tail``): the
    deferred reduce then has to wait for the peers' arrivals (``megamoe_epoch_tail_words``). One
    subclass per variant keeps ``isinstance`` checks and the kernel name (which encodes all of them) consistent with
    what runs.
    """
    # Normalized before the cache, which keys on the call form: (15) and
    # (15, False) must name the same class.
    return _genphase_kernel_variant_cached(
        None if pusher_cta_count is None else int(pusher_cta_count),
        bool(defer_topk_reduce),
        bool(weight_evict_first),
        bool(token_comm_pdl),
        bool(batched_publish),
        bool(fenceless_exchange),
        bool(sort_local_prefix),
        bool(tail_single_sync),
        bool(die_aware),
        None
        if not die_aware or die_table_words is None
        else tuple(int(w) for w in die_table_words),
        None if rq_scaling_factor is None else float(rq_scaling_factor),
        bool(norm_emit),
        int(slot_map_experts),
        bool(epoch_tail),
    )


@functools.lru_cache(maxsize=None)
def _genphase_kernel_variant_cached(
    pusher_cta_count: Optional[int],
    defer_topk_reduce: bool,
    weight_evict_first: bool = False,
    token_comm_pdl: bool = False,
    batched_publish: bool = False,
    fenceless_exchange: bool = False,
    sort_local_prefix: bool = False,
    tail_single_sync: bool = False,
    die_aware: bool = False,
    die_table_words: Optional[Tuple[int, ...]] = None,
    rq_scaling_factor: Optional[float] = None,
    norm_emit: bool = False,
    slot_map_experts: int = 0,
    epoch_tail: bool = False,
) -> type:
    from .cutedsl_megamoe import RubinInferenceGenphaseMegaMoE

    levers = dict(
        weight_evict_first=weight_evict_first,
        token_comm_pdl=token_comm_pdl,
        batched_publish=batched_publish,
        fenceless_exchange=fenceless_exchange,
        sort_local_prefix=sort_local_prefix,
        tail_single_sync=tail_single_sync,
        die_aware=die_aware,
        route_quant_fold=rq_scaling_factor is not None,
        norm_emit=norm_emit,
        slot_map=slot_map_experts > 0,
    )
    if pusher_cta_count is None and not (defer_topk_reduce or epoch_tail or any(levers.values())):
        return RubinInferenceGenphaseMegaMoE
    if pusher_cta_count is not None and pusher_cta_count <= 0:
        raise ValueError(f"pusher_cta_count must be positive, got {pusher_cta_count}.")
    name = RubinInferenceGenphaseMegaMoE.__name__
    bases = (RubinInferenceGenphaseMegaMoE,)
    attrs = {"__module__": __name__}
    if pusher_cta_count is not None:
        name += f"Pushers{pusher_cta_count}"
        attrs["pusher_cta_count"] = int(pusher_cta_count)
    if defer_topk_reduce:
        name += "DeferredReduce"
        bases = (_DeferredTopkReduce,) + bases
    if epoch_tail:
        # Another tail protocol on the same workspaces: the class name keeps its fence pairing apart from the
        # barrier tail's, so switching forms on a pairing re-fences it.
        name += "EpochTail"
        attrs["epoch_tail"] = True
    if any(levers.values()):
        from .megamoe_genphase_levers import GenphaseLeverMixin

        name += "WeightEvictFirst" if weight_evict_first else ""
        name += "TokenCommPdl" if token_comm_pdl else ""
        name += "BatchedPublish" if batched_publish else ""
        name += "FencelessExchange" if fenceless_exchange else ""
        name += "SortLocalPrefix" if sort_local_prefix else ""
        name += "TailSingleSync" if tail_single_sync else ""
        if die_aware:
            from .megamoe_die_aware import die_table_tag

            name += "DieAware" + die_table_tag(die_table_words).capitalize()
            attrs["die_table_words"] = die_table_words
        if slot_map_experts > 0:
            # Redundant expert slots change only which slot a route names (the token communication's classify and
            # wire forms); workspaces and the barrier protocol are the slot-count kernel's.
            name += f"SlotMap{slot_map_experts}"
            attrs["slot_map_experts"] = int(slot_map_experts)
        levers.pop("slot_map")
        if rq_scaling_factor is not None:
            # The fold changes only what the token communication computes: the dispatch barrier, the workspaces
            # (its counter is registered with or without it) and the reset slices are the seat form's, so a fold
            # launch and a seat launch share one fenced pairing (served steps mix them on a captured bucket).
            attrs["barrier_protocol_name"] = name
            name += "RqFold"
            attrs["rq_scaling_factor"] = float(rq_scaling_factor)
        if norm_emit:
            # The routing norm sent the token communication's words and payload: the dispatch barrier, the
            # workspaces and the reset slices are the plain form's, so the two forms share one fenced pairing
            # (a bucket's first launch runs the plain form).
            attrs["barrier_protocol_name"] = name
            name += "NormEmit"
        levers.pop("route_quant_fold")
        attrs.update(levers)
        bases = (GenphaseLeverMixin,) + bases
    return type(name, bases, attrs)


@functools.lru_cache(maxsize=None)
def _generic_deferred_kernel_class() -> type:
    """The sm_107 generic kernel with :class:`_DeferredTopkReduce`. Its pre-reduced plane is the token-comm
    region the plain launch's TopkReduce reads; device code and workspaces are the plain kernel's."""
    from .cutedsl_megamoe import RubinInferenceMegaMoE

    return type(
        f"{RubinInferenceMegaMoE.__name__}DeferredReduce",
        (_DeferredTopkReduce, RubinInferenceMegaMoE),
        {
            "__module__": __name__,
            "pre_reduced_activation_region": property(
                lambda self: self.token_comm.pre_reduced_activation_region
            ),
        },
    )


@functools.lru_cache(maxsize=None)
def _generic_deferred_se_kernel_class() -> type:
    """B18 (PP2NX): :func:`_generic_deferred_kernel_class` whose FC2 rows of the last top-k slot (an always-routed
    shared expert) go to the launch's ``combine_output`` instead of the plane, which then holds the other slots in a
    contiguous ``(max_tokens, topk - 1, hidden)`` view (``RubinInferenceMegaMoE.se_slot_to_shared``)."""
    base = _generic_deferred_kernel_class()

    def pre_reduced_activation_plane(self):
        offset, shape, _ = _DeferredTopkReduce.pre_reduced_activation_plane(self)
        tokens, slots, hidden = shape
        return offset, (tokens, slots - 1, hidden), ((slots - 1) * hidden, hidden, 1)

    return type(
        f"{base.__name__}SeToShared",
        (base,),
        {
            "__module__": __name__,
            "se_slot_to_shared": True,
            "pre_reduced_activation_plane": pre_reduced_activation_plane,
        },
    )


def _generic_deferral_admitted(sm_version: int, max_tokens_per_rank: int) -> bool:
    """Whether a ``defer_topk_reduce`` launch above the generation-phase range builds
    :func:`_generic_deferred_kernel_class`."""
    return sm_version == 107 and max_tokens_per_rank > _SM107_GENPHASE_MAX_TOKENS_PER_RANK


def _construct_megamoe_kernel(
    *, sm_version: int, common: dict, combine_format: str
) -> Tuple[Any, Optional[Exception]]:
    """Construct the active architecture kernel and report a narrow gen rejection."""
    from cutlass.cute.nvgpu import OperandMajorMode

    from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.api import ImplDesc, ProblemDesc
    from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.quant_def import CombineFormat, QuantKind

    from .cutedsl_megamoe import RubinInferenceMegaMoE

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
        "launch_cluster_count": int(common["launch_cluster_count"]),
        "fallback_cluster_shape_mn": common["fallback_cluster_shape_mn"],
        "preferred_cluster_count": common["preferred_cluster_count"],
        "fallback_cluster_count": common["fallback_cluster_count"],
        "token_in_flag_batch": int(common["flag_batch"]),
        "token_back_mode": str(common["token_back_mode"]),
        "reduce_topk_in_kernel": bool(common["in_kernel_fc2_reduce"]),
    }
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
    impl_desc = ImplDesc(impl_values)

    pusher_cta_count = common.get("pusher_cta_count")
    defer_topk_reduce = bool(common.get("defer_topk_reduce", False))
    bucket = _sm107_tactic_bucket(int(common["max_tokens_per_rank"])) if sm_version == 107 else None
    rejection = None
    if bucket is not None and bucket not in _SM107_GENERIC_KERNEL_BUCKETS:
        # The levers only exist on the generation-phase kernel; the other kernels ignore them.
        genphase_cls = _genphase_kernel_variant(
            None if pusher_cta_count is None else int(pusher_cta_count),
            defer_topk_reduce,
            bool(common.get("weight_evict_first", False)),
            bool(common.get("token_comm_pdl", False)),
            bool(common.get("batched_publish", False)),
            bool(common.get("fenceless_exchange", False)),
            bool(common.get("sort_local_prefix", False)),
            bool(common.get("tail_single_sync", False)),
            bool(common.get("die_aware", False)),
            common.get("die_table_words"),
            common.get("rq_scaling_factor"),
            bool(common.get("norm_emit", False)),
            int(common.get("slot_map_experts", 0)),
            bool(common.get("epoch_tail", False)),
        )
        if common.get("epoch_tail", False):
            # The host decided the launch's reduce waits for the arrivals: a kernel that declines must not fall back.
            return genphase_cls(problem_desc, impl_desc), None
        try:
            return genphase_cls(problem_desc, impl_desc), None
        except (ValueError, TypeError, NotImplementedError) as exc:
            rejection = exc
    if sm_version == 107 and mma_tiler[2] in _SM107_GENPHASE_ONLY_MMA_TILE_K:
        # No other kernel builds (or was checked at) this K, so none stands in for the generation-phase kernel.
        raise ValueError(
            f"mma_tiler K {mma_tiler[2]} builds only the generation-phase kernel, which "
            + (
                f"rejected it: {rejection}"
                if rejection is not None
                else f"bucket {bucket} does not run."
            )
        ) from rejection
    if common.get("norm_emit", False):
        # The routing norm already sent this launch's words and payload, which only the generation-phase token
        # communication reads.
        raise ValueError(
            "norm_emit needs the generation-phase kernel, which this problem / tactic does not admit "
            f"(bucket {bucket})."
        ) from rejection
    if common.get("rq_scaling_factor") is not None:
        # Only the generation-phase token communication routes and quantizes; another kernel would read an
        # unwritten stage.
        raise ValueError(
            "the route-quant fold needs the generation-phase kernel, which this problem / tactic does not admit "
            f"(bucket {bucket})."
        ) from rejection
    if common.get("slot_map_experts", 0):
        # Only the generation-phase token communication maps logical routes onto slots.
        raise ValueError(
            "redundant expert slots need the generation-phase kernel, which this problem / tactic does not admit "
            f"(bucket {bucket})."
        ) from rejection
    if common.get("die_aware", False):
        # The weights are die-major: no other kernel can read them.
        raise ValueError(
            "die_aware weights need the generation-phase kernel, which this problem / tactic does not admit "
            f"(bucket {bucket})."
        ) from rejection
    generic_deferred = defer_topk_reduce and _generic_deferral_admitted(
        sm_version, int(common["max_tokens_per_rank"])
    )
    if pusher_cta_count is not None or (defer_topk_reduce and not generic_deferred):
        raise ValueError(
            "pusher_cta_count and defer_topk_reduce need the generation-phase kernel, which "
            f"this problem does not admit (bucket {bucket})."
        ) from rejection
    if common.get("se_slot_to_shared", False):
        # B18: only the generic deferred kernel routes the shared-expert slot to its own rows.
        if not generic_deferred:
            raise ValueError(
                "se_slot_to_shared needs the generic deferred-reduce kernel (a deferred launch above the "
                f"generation-phase range); bucket {bucket}."
            ) from rejection
        return _generic_deferred_se_kernel_class()(problem_desc, impl_desc), rejection
    if generic_deferred:
        return _generic_deferred_kernel_class()(problem_desc, impl_desc), rejection
    if sm_version != 107:
        raise ValueError(f"The M3.1 MegaMoE fork builds SM107 kernels only; got SM{sm_version}.")
    return RubinInferenceMegaMoE(problem_desc, impl_desc), rejection


#: DEP_ROUTER_EMIT: per symmetric workspace (keyed by its address), the token-communication geometry
#: (``megamoe_genphase_levers.norm_emit_geometry``) of its last generation-phase launch and the workspace pairing
#: (a ``_MEGAMOE_FENCED_KEYS`` key) that launch ran on.
_MEGAMOE_NORM_EMIT_GEOMETRY: Dict[int, Tuple[Tuple[int, ...], Tuple]] = {}


def megamoe_norm_emit_geometry(shared_workspace: torch.Tensor) -> Optional[Tuple[int, ...]]:
    """The geometry a routing norm addresses to send a launch's stage into ``shared_workspace`` the way its last
    fenceless generation-phase launch would, or None: no such launch on it yet, or the workspace pairing that launch
    ran on is no longer fenced.

    A launch on a pairing that is not fenced fences it first, and the fence zeroes the shared workspace's leading
    span, which holds the fenceless exchange's word inbox: the words a routing norm had sent would be gone, and
    every rank's sorts would wait for them forever. A pairing loses its fence when another fence on either of its
    workspaces or the release of the tuning workspaces (after the autotuner warmup, before the first graph capture)
    prunes it; the bucket's next launch then sends itself and fences.
    """
    entry = _MEGAMOE_NORM_EMIT_GEOMETRY.get(int(shared_workspace.data_ptr()))
    if entry is None or not _megamoe_fence_key_live(entry[1]):
        return None
    return entry[0]


def _megamoe_record_norm_emit_geometry(
    kernel,
    shared_workspace: Optional[torch.Tensor],
    norm_emit: bool,
    fence_key: Tuple,
    fenced: bool,
) -> None:
    """Record ``kernel``'s geometry and the workspace pairing ``fence_key`` it launches on (``fenced``: the pairing
    is fenced already) for its symmetric workspace. A ``norm_emit`` launch must find the geometry the norm used, on
    this pairing, still fenced (raises otherwise: the norm already sent into that layout, and fencing the pairing
    now would zero the words it sent). A launch whose token communication no norm may stand in for withdraws the
    geometry an earlier launch recorded for the workspace."""
    from .megamoe_genphase_levers import norm_emit_geometry, norm_emit_stand_in_refused

    if shared_workspace is None:
        if norm_emit:
            raise RuntimeError("MegaMoE norm_emit: the launch has no symmetric workspace.")
        return
    geometry = norm_emit_geometry(kernel)
    key = int(shared_workspace.data_ptr())
    if norm_emit:
        entry = _MEGAMOE_NORM_EMIT_GEOMETRY.get(key)
        recorded = None if entry is None else entry[0]
        if geometry is None or recorded != geometry:
            raise RuntimeError(
                "MegaMoE norm_emit: the launched kernel's token-communication geometry "
                f"{geometry} is not the one the routing norm sent into ({recorded})."
            )
        if not fenced or entry[1] != fence_key:
            raise RuntimeError(
                "MegaMoE norm_emit: the launch's workspace pairing is not the fenced one the routing norm sent "
                "into; fencing it now would zero the words the norm sent."
            )
    if geometry is not None:
        _MEGAMOE_NORM_EMIT_GEOMETRY[key] = (geometry, fence_key)
    elif norm_emit_stand_in_refused(kernel):
        _MEGAMOE_NORM_EMIT_GEOMETRY.pop(key, None)


#: Per symmetric workspace (data_ptr): the epoch-tail words of its last generation-phase launch, as int32 views (the
#: launch parity word in that launch's local workspace, the two arrival counters in the shared workspace), or no
#: entry when that launch ran the barrier tail.
_MEGAMOE_EPOCH_TAIL_WORDS: dict = {}


def _megamoe_record_epoch_tail_words(
    kernel, local_workspace: torch.Tensor, shared_workspace: Optional[torch.Tensor]
) -> None:
    if shared_workspace is None:
        return
    key = int(shared_workspace.data_ptr())
    if not getattr(kernel, "epoch_tail", False):
        _MEGAMOE_EPOCH_TAIL_WORDS.pop(key, None)
        return
    parity_offset, arrival_offset = kernel.epoch_tail_words()
    _MEGAMOE_EPOCH_TAIL_WORDS[key] = (
        local_workspace[parity_offset : parity_offset + 4].view(torch.int32),
        shared_workspace[arrival_offset : arrival_offset + 8].view(torch.int32),
    )


def megamoe_epoch_tail_words(
    shared_workspace: torch.Tensor,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The epoch-tail words of the last generation-phase launch on ``shared_workspace``: an int32 ``[1]`` view of its
    launch parity word and an int32 ``[2]`` view of its arrival counters, or None when that launch ran the barrier
    tail. The deferred reduce of an epoch-tail launch reads the parity once the launch completed and waits for
    ``world_size`` arrivals on the counter of the launch's parity (the other one) before it reads the plane."""
    return _MEGAMOE_EPOCH_TAIL_WORDS.get(int(shared_workspace.data_ptr()))


def _megamoe_barrier_protocol(kernel_cls: type) -> str:
    """The barrier protocol of a kernel class: the fence key part that decides which classes share a fenced pairing.

    A class names its own protocol unless it declares ``barrier_protocol_name``: a variant that leaves the dispatch
    barrier, the workspace layout and the reset slices of another class untouched shares that class's protocol, so
    launches of the two on one workspace pairing neither re-fence each other nor are refused once one was captured.
    """
    return f"export-{getattr(kernel_cls, 'barrier_protocol_name', None) or kernel_cls.__name__}"


def _megamoe_barrier_reset_slices(kernel) -> Tuple[int, int, int, int, str]:
    local_bytes, shared_bytes = kernel.require_zero_workspace_leading_bytes
    return 0, int(local_bytes), 0, int(shared_bytes), _megamoe_barrier_protocol(type(kernel))


_GATHER_INDEX_REGION = "genphase.token_comm.gather_index"
_GATHER_INDEX_OOB_BASE = 1 << 30
_MEGAMOE_LOCAL_SWITCH = "TRTLLM_M31_DISABLE_MEGAMOE_LOCAL"
# MiniMax-M3.1 NVFP4 at DEP2 (context phase): the ``_sm107_genphase_shape_key`` fields ahead of max_tokens_per_rank.
# Only this shape reports a pre-reduced plane above the generation-phase range (``megamoe_pre_reduced_plane``).
_M31_DEP2_CTX_SHAPE_PREFIX: Tuple = (107, 2, 4, 64, 6144, 3072, 6144)
# The same context shape on one rank holding every expert (``_M31_EP1_CTX_SHAPE_PREFIX``, a pipeline-parallel context
# stage): its deferred launch leaves the plane the DEP2 one does.

# Read once at import, so every rank and every step of a process sees the same setting: the MegaMoE-local master
# switch turns the generation-phase shape tactics off with that backend's levers, so its off arm runs the stock
# tactics.
_GENPHASE_SHAPE_TACTICS_DISABLED = os.environ.get(_MEGAMOE_LOCAL_SWITCH) == "1"

# Launch cache: an eager default-tactic op call whose tensors (pointer, shape, strides, dtype), scalars and stream
# all repeat an earlier call's relaunches that call's compiled kernel with its recorded launch arguments, rebuilding
# only the output view (its rows follow num_tokens). The kernel, pointers and layouts are those the full path
# builds, so results are bitwise equal; it skips the per-call runner construction, tactic / descriptor / workspace
# resolution, fence check and DLPack conversions. Recorded launch arguments hold their tensors, so a caller opts in
# (launch_cache=True) only with buffers it reuses across calls (the MegaMoE backend's staged buffers); a per-call
# tensor would stay allocated while cached. Every entry is dropped once the fence epoch moves, and an entry whose
# fenced workspace pairing is no longer live is dropped at lookup.
# value: (MegaMoELaunch, tensors)
_MEGAMOE_LAUNCH_CACHE: dict = {}
# The fence epoch the cached entries were recorded under.
_MEGAMOE_LAUNCH_CACHE_EPOCH: int = 0
_MEGAMOE_LAUNCH_CACHE_MAX_ENTRIES = 1024


@dataclasses.dataclass(frozen=True)
class MegaMoELaunch:
    """A launch the launch cache holds: the compiled kernel, its launch arguments but the output view, the fenced
    workspace pairing it needs live, and the fence epoch it was recorded under. A caller may keep one and relaunch it
    itself (:func:`megamoe_relaunch`)."""

    compiled: Any
    launch_kwargs: dict
    fence_key: Tuple
    epoch: int


# The launch the latest launch_cache op call on this thread ran from or recorded; taken by megamoe_take_last_launch.
# Per thread: the op call and the caller's take run on the caller's thread, so another thread's op call between them
# must not replace it.
_MEGAMOE_LAST_LAUNCH_SLOT = threading.local()


def _megamoe_publish_last_launch(launch: Optional[MegaMoELaunch]) -> None:
    _MEGAMOE_LAST_LAUNCH_SLOT.launch = launch


def megamoe_take_last_launch() -> Optional[MegaMoELaunch]:
    """The launch the latest ``launch_cache=True`` op call on this thread ran (from the cache or recorded into it),
    else None; taking it clears it."""
    launch = getattr(_MEGAMOE_LAST_LAUNCH_SLOT, "launch", None)
    _MEGAMOE_LAST_LAUNCH_SLOT.launch = None
    return launch


@dataclasses.dataclass(frozen=True)
class MegaMoEDispatchGate:
    """Two counters a generation-phase launch's main kernel waits on before it gathers its tokens, as this rank's
    device addresses with the values that open them (``GenphaseTokenComm``):

    * ``data``: ``token_data_ready`` (symmetric workspace), complete when every peer's pushers published their payload
      to this rank, the token dispatch's last step;
    * ``metadata``: ``metadata_ready`` (local workspace), complete when this rank's sorts placed every route.

    The launch's own tail resets both, so each reads complete only from its dispatch step until that launch ends.
    """

    data_address: int
    data_target: int
    metadata_address: int
    metadata_target: int


# The dispatch gate of the launch the latest op call on this thread ran; taken by megamoe_take_dispatch_gate.
_MEGAMOE_DISPATCH_GATE_SLOT = threading.local()
# Launch-cache key -> the dispatch gate of the kernel its cached launch runs.
_MEGAMOE_DISPATCH_GATES: Dict[Tuple, Optional[MegaMoEDispatchGate]] = {}


def _megamoe_dispatch_gate(
    kernel, local_workspace: Optional[torch.Tensor], shared_workspace: Optional[torch.Tensor]
) -> Optional[MegaMoEDispatchGate]:
    """``kernel``'s dispatch gate in these workspaces, or None for a kernel without the generation-phase token
    communication's counters."""
    comm = getattr(kernel, "token_comm", None)
    workspace = getattr(kernel, "_device_workspace", None)
    if comm is None or workspace is None or local_workspace is None or shared_workspace is None:
        return None
    bases = {"local": int(local_workspace.data_ptr()), "shared": int(shared_workspace.data_ptr())}
    try:
        addresses = [
            bases[workspace.region(name).buffer_space] + int(workspace.offset(name))
            for name in (comm.token_data_ready_region, comm.metadata_ready_region)
        ]
        targets = (int(comm.payload_ready_target), int(comm.metadata_ready_target))
    except (AttributeError, KeyError, RuntimeError):
        return None
    return MegaMoEDispatchGate(addresses[0], targets[0], addresses[1], targets[1])


def _megamoe_publish_dispatch_gate(gate: Optional[MegaMoEDispatchGate]) -> None:
    _MEGAMOE_DISPATCH_GATE_SLOT.gate = gate


def megamoe_take_dispatch_gate() -> Optional[MegaMoEDispatchGate]:
    """The dispatch gate of the launch the latest op call on this thread ran, else None (no call yet, or a launch
    without one); taking it clears it."""
    gate = getattr(_MEGAMOE_DISPATCH_GATE_SLOT, "gate", None)
    _MEGAMOE_DISPATCH_GATE_SLOT.gate = None
    return gate


def _megamoe_launch_tensor_key(t: torch.Tensor) -> Tuple:
    return (t.data_ptr(), t.shape, t.stride(), t.dtype)


def _megamoe_launch_cache() -> dict:
    """The launch cache, emptied first when the fence epoch moved since its entries were recorded."""
    global _MEGAMOE_LAUNCH_CACHE_EPOCH
    if _MEGAMOE_LAUNCH_CACHE_EPOCH != _MEGAMOE_FENCE_EPOCH:
        _MEGAMOE_LAUNCH_CACHE.clear()
        _MEGAMOE_LAUNCH_CACHE_EPOCH = _MEGAMOE_FENCE_EPOCH
    return _MEGAMOE_LAUNCH_CACHE


def _megamoe_launch_lookup(key: Tuple) -> Optional[MegaMoELaunch]:
    """The launch cached for ``key`` while its fenced workspace pairing is live, else None."""
    entry = _megamoe_launch_cache().get(key)
    if entry is None:
        return None
    launch = entry[0]
    if _megamoe_fence_key_live(launch.fence_key):
        _megamoe_publish_last_launch(launch)
        return launch
    # A dead workspace storage prunes its key, which moves the epoch and so empties the cache here.
    _megamoe_launch_cache().pop(key, None)
    return None


def _megamoe_launch_record(
    key: Tuple, records: List[Tuple], tensors: Tuple[torch.Tensor, ...]
) -> Optional[MegaMoELaunch]:
    """Cache the launch a full-path call recorded (exactly one, with a live fenced pairing); the cached launch, or
    None."""
    if len(records) != 1:
        return None
    compiled, launch_kwargs, fkey = records[0]
    if "output_activation" not in launch_kwargs or not _megamoe_fence_key_live(fkey):
        return None
    cache = _megamoe_launch_cache()
    if len(cache) >= _MEGAMOE_LAUNCH_CACHE_MAX_ENTRIES:
        cache.clear()
    launch = MegaMoELaunch(compiled, dict(launch_kwargs), fkey, _MEGAMOE_LAUNCH_CACHE_EPOCH)
    cache[key] = (launch, tensors)
    _megamoe_publish_last_launch(launch)
    logger.info_once(
        f"M31_MEGAMOE_FL_ENGAGED world={fkey[2]}",
        key="megamoe_fastlaunch_engaged",
    )
    return launch


def _megamoe_launch_output(
    launch: MegaMoELaunch, combine_output: torch.Tensor, num_tokens: int, hidden_size: int
) -> None:
    """Launch ``launch`` with the output view the op builds for ``num_tokens`` (its live-token trim)."""
    if num_tokens > 0:
        combine_output = combine_output[: min(num_tokens, combine_output.shape[0])]
    launch_kwargs = dict(launch.launch_kwargs)
    launch_kwargs["output_activation"] = _cute_launch_helpers()[0](
        combine_output.reshape(combine_output.shape[0], hidden_size)
    )
    launch.compiled(**launch_kwargs)


def megamoe_relaunch(
    launch: MegaMoELaunch, combine_output: torch.Tensor, num_tokens: int, hidden_size: int
) -> bool:
    """Relaunch ``launch`` as the op call that ran it would, with ``combine_output`` (the op's full ``combine_output``
    argument) trimmed to ``num_tokens``, while it is current: launch cache on, eager, outside tuning mode, the fence
    epoch unchanged and its workspace pairing live. Returns False, launching nothing, otherwise."""
    if (
        launch.epoch != _MEGAMOE_FENCE_EPOCH
        or torch.cuda.is_current_stream_capturing()
        or AutoTuner.get().is_tuning_mode
    ):
        return False
    # _megamoe_fence_key_live prunes (moving the epoch) when a recorded workspace storage died.
    if not _megamoe_fence_key_live(launch.fence_key) or launch.epoch != _MEGAMOE_FENCE_EPOCH:
        return False
    _megamoe_launch_output(launch, combine_output, num_tokens, hidden_size)
    return True


def _megamoe_local_workspace_layout(kernel) -> Tuple[int, int, int]:
    """The local-workspace facts the host-side initialisation depends on: the zero-required leading bytes and
    the gather-index region's (offset, bytes), or (-1, 0) when the kernel has no such region."""
    leading = int(kernel.require_zero_workspace_leading_bytes[0])
    workspace = getattr(kernel, "_device_workspace", None)
    if workspace is None:
        return leading, -1, 0
    try:
        return (
            leading,
            workspace.offset(_GATHER_INDEX_REGION),
            workspace.nbytes(_GATHER_INDEX_REGION),
        )
    except KeyError:
        return leading, -1, 0


def _megamoe_fill_gather_index_padding(kernel, local_workspace: torch.Tensor) -> int:
    """Fill the gen-phase FC1 gather-index region with distinct out-of-range row ids.

    The token-comm sort writes only the routed pool rows of this region, but the FC1
    Gather-B warps also read the ids of each token tile's padding rows and issue TMA
    gather4 for them. The gather descriptor's row bound turns an out-of-range id into
    a zero fill with no memory access, whereas id 0 (what a fresh allocation holds) is
    a valid row: every padding row then reads source row 0, concentrating the reads on
    one L2 slice and slowing the weight stream. Distinct ids avoid repeated rows within
    one gather4. Padding columns lie outside the dynamic MMA N extent, so no output bit
    changes. The region is a ``data`` region, outside both the zero-on-allocate prefix
    and the device tail reset, so the fill persists for the workspace's lifetime.

    Returns the number of ids written (0 when the kernel has no region).
    """
    _, offset, nbytes = _megamoe_local_workspace_layout(kernel)
    if offset < 0:
        return 0
    ids = local_workspace[offset : offset + nbytes].view(torch.int32)
    ids.copy_(
        torch.arange(
            _GATHER_INDEX_OOB_BASE,
            _GATHER_INDEX_OOB_BASE + ids.numel(),
            dtype=torch.int32,
            device=ids.device,
        )
    )
    logger.info_once(
        f"M31_MEGAMOE_GATHER_FILL rows={ids.numel()} region_off={offset}",
        key=f"megamoe_gather_fill_{offset}_{ids.numel()}",
    )
    return ids.numel()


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


def validate_megamoe_tactic(
    tactic: Tuple, sm_version: int = 107, max_tokens_per_rank: Optional[int] = None
) -> None:
    """Validate a tactic tuple against the kernel-side constraints
    (see the tactic-representation comment block above). Raises
    ``ValueError`` with a clear message on failure; the caller
    (``get_valid_tactics`` / ``forward``) catches and filters.

    ``max_tokens_per_rank`` names the launch bucket where the caller knows it: an SM107 tile K of 128 builds only the
    generation-phase kernel (``_SM107_GENPHASE_ONLY_MMA_TILE_K``), so it is valid only for a bucket that runs it.
    """
    if (not isinstance(tactic, tuple)) or len(tactic) not in {
        _TACTIC_LEN,
        _LEGACY_TACTIC_LEN,
    }:
        raise ValueError(
            f"MegaMoE tactic must be a {_TACTIC_LEN}-tuple (or legacy "
            f"{_LEGACY_TACTIC_LEN}-tuple), got "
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
        genphase = max_tokens_per_rank is not None and megamoe_genphase_admits(max_tokens_per_rank)
        if mma_tiler[2] in _SM107_GENPHASE_ONLY_MMA_TILE_K and not genphase:
            raise ValueError(
                f"SM107 NVFP4 mma_tiler_mnk[2]={mma_tiler[2]} builds only the generation-phase kernel, which "
                f"{'this launch does not run' if max_tokens_per_rank is not None else 'needs the launch bucket'} "
                f"(max_tokens_per_rank={max_tokens_per_rank})."
            )
        if mma_tiler[2] not in _SM107_GENERIC_MMA_TILE_K + _SM107_GENPHASE_ONLY_MMA_TILE_K:
            raise ValueError(
                f"SM107 NVFP4 mma_tiler_mnk[2] must be in "
                f"{sorted(_SM107_GENERIC_MMA_TILE_K + _SM107_GENPHASE_ONLY_MMA_TILE_K)}, got {mma_tiler[2]}."
            )
    else:
        raise ValueError(f"The M3.1 MegaMoE fork validates SM107 tactics only; got SM{sm_version}.")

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
    if schedule_mode not in {"grouped", "phase_interleave"}:
        raise ValueError(
            f"schedule_policy mode must be 'grouped' or 'phase_interleave', got {schedule_mode!r}."
        )
    if schedule_hint is not None and (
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
    if schedule_mode == "phase_interleave" and work_id_mode != "atomic_counter":
        raise ValueError("phase_interleave requires work_id_mode='atomic_counter'.")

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


def enumerate_megamoe_candidate_tactics(
    num_tokens: int,
    sm_version: int = 107,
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
            local_tma = (
                [256, 256, 256],
                [2, 1, 1],
                None,
                ("grouped", 512),
                "grid_stride",
                "reuse_dispatch_warps",
                True,
                2,
                4,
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
        return candidates
    raise ValueError(f"The M3.1 MegaMoE fork enumerates SM107 tactics only; got SM{sm_version}.")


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

        from .cutedsl_megamoe import (  # noqa: F401
            RubinInferenceGenphaseMegaMoE,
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
    # Layout each cached workspace was initialised for (``_megamoe_local_workspace_layout``). The cache key
    # covers every input of the kernel construction, so a hit must see the same layout; a mismatch would hand
    # one kernel's gather-index fill to another kernel's zero-required region, so it raises instead.
    _MEGAMOE_LOCAL_WORKSPACE_LAYOUT: dict = {}
    # Cache keys allocated during the autotune sweep. Each candidate has a
    # DISTINCT key (workspace SIZE varies with the tactic) and a multi-GiB
    # workspace; persisting all would OOM, so each candidate's workspace is
    # freed when the next one allocates (only the winner is reused).
    _MEGAMOE_TUNING_WORKSPACE_KEYS: set = set()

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
            layout = _megamoe_local_workspace_layout(kernel)
            if layout != _MEGAMOE_LOCAL_WORKSPACE_LAYOUT[cache_key]:
                raise RuntimeError(
                    f"MegaMoE local workspace for key {cache_key!r} was initialised for layout "
                    f"{_MEGAMOE_LOCAL_WORKSPACE_LAYOUT[cache_key]} but is requested by a kernel with layout {layout}"
                )
            return cached
        # Cache MISS = new (tactic, shape): release any workspace latched for
        # a previously-profiled candidate (never relaunched; profiling is
        # eager, so no captured graph holds the buffer). Within one
        # candidate's multi-launch profiling the key HITs, so nothing is
        # freed mid-candidate; outside tuning the latch set is empty.
        if _MEGAMOE_TUNING_WORKSPACE_KEYS:
            _evict_latched_tuning_workspaces()
        local_bytes, _ = kernel.get_workspace_sizes()
        # Only the atomic counters need zeroing (a stray negative byte hangs
        # spin_wait at 100% SM); the multi-GiB bulk is overwritten every launch
        # (full ``torch.zeros`` = huge wasted memset). Zero the leading counter
        # prefix plus the persisted ``nvlink_barrier_counter``, deliberately
        # OUTSIDE that prefix so the device tail-reset never touches it.
        local_workspace = torch.empty(local_bytes, dtype=torch.uint8, device=device)
        _lead = int(kernel.require_zero_workspace_leading_bytes[0])
        local_workspace[:_lead].zero_()
        _bc_off, _bc_n, _, _, _ = _megamoe_barrier_reset_slices(kernel)
        if _bc_off != 0 or _bc_n > _lead:
            local_workspace[_bc_off : _bc_off + _bc_n].zero_()
        _megamoe_fill_gather_index_padding(kernel, local_workspace)
        _MEGAMOE_LOCAL_WORKSPACE_LAYOUT[cache_key] = _megamoe_local_workspace_layout(kernel)
        _MEGAMOE_LOCAL_WORKSPACE_CACHE[cache_key] = local_workspace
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
        peer_offsets: List[int]  # symmetric peer-pointer deltas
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

        # Upstream callers (Kimi K3, GLM) hand this to
        # set_active_megamoe_cute_buffer_cache; this kernel snapshot keeps no
        # cute view cache, so it stays None.
        cute_views: Optional[dict] = None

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
            local_base = int(self._buf.data_ptr())
            self.peer_offsets: List[int] = []
            for r in range(self.world_size):
                peer_ptr = int(self._handle.buffer_ptrs[r])
                self.peer_offsets.append(peer_ptr - local_base)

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
                peer_offsets=list(self.peer_offsets),
                rank=self.rank,
                world_size=self.world_size,
            )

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
        cached = _MEGAMOE_SYMM_PROVIDER_CACHE.get(cache_key)
        if cached is not None:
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
        launch_shape: Optional[Tuple[int, int]] = None,
    ) -> Tuple[int, bool]:
        """Probe workspace size and direct-input support of the default kernel.

        ``launch_shape`` is ``(clusters, pushers)`` for a launch confined to an
        SM partition (see :func:`_launch_cluster_configuration`); None sizes the
        launch for the whole device.
        """

        launch_shape = _normalize_launch_shape(launch_shape)
        sm_version = get_sm_version()
        use_default_tactic = tactic is None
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
            validate_megamoe_tactic(
                candidate, sm_version=sm_version, max_tokens_per_rank=max_tokens_per_rank
            )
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
                None if launch_shape is None else launch_shape[0],
            )
            schedule_hint = schedule_policy[1]
            common = dict(
                pusher_cta_count=None if launch_shape is None else launch_shape[1],
                mma_tiler_mnk=mma_tiler,
                cluster_shape_mnk=tuple(cluster_shape),
                use_2cta_instrs=bool(mma_tiler[0] == 256),
                group_hint=512 if schedule_hint is None else int(schedule_hint),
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
                non_ubulk_fc2_store=(not bool(use_bulk_fc2_store)),
                flag_batch=int(flag_batch),
                epi_flag_batch=tuple(epi_flag_batch),
                apply_topk_in_fc1=bool(apply_topk_in_fc1),
                swiglu_alpha=(None if swiglu_alpha is None else float(swiglu_alpha)),
                swiglu_beta=(None if swiglu_beta is None else float(swiglu_beta)),
                gate_up_clamp=(None if gate_up_clamp is None else float(gate_up_clamp)),
                situ_beta=(None if situ_beta is None else float(situ_beta)),
                situ_linear_beta=(None if situ_linear_beta is None else float(situ_linear_beta)),
                **_LOCKED_KERNEL_KWARGS,
            )
            probe, _ = _construct_megamoe_kernel(
                sm_version=sm_version,
                common=common,
                combine_format=combine_format,
            )
            return probe

        probe, _ = _resolve_megamoe_kernel_tactic(
            tactic,
            allow_fallback=use_default_tactic,
            build=build,
        )
        # The probe MUST build the SAME kernel that runs (same combine_format):
        # otherwise the provider carves an undersized shared region and the
        # combine staging writes OOB (single-rank IMA; EP>1 looks like a hang).
        _, shared_bytes = probe.get_workspace_sizes()
        return int(shared_bytes), isinstance(probe, RubinInferenceGenphaseMegaMoE)

    def megamoe_pre_reduced_plane(
        *,
        world_size: int,
        num_topk: int,
        num_experts_per_rank: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        expand_intermediate_size_per_partition: int,
        max_tokens_per_rank: int,
        apply_topk_in_fc1: bool = True,
        swiglu_alpha: Optional[float] = None,
        swiglu_beta: Optional[float] = None,
        gate_up_clamp: Optional[float] = None,
        situ_beta: Optional[float] = None,
        situ_linear_beta: Optional[float] = None,
        combine_format: str = "bf16",
        launch_shape: Optional[Tuple[int, int]] = None,
        se_slot_to_shared: bool = False,
    ) -> Optional[Tuple[int, Tuple[int, ...], Tuple[int, ...]]]:
        """Where a ``defer_topk_reduce=True`` launch with the default tactic leaves its plane.

        Returns the byte offset in ``shared_workspace``, the shape
        ``(max_tokens_per_rank, num_topk, hidden_size)`` and the element
        strides of the BF16 plane that holds one FC2 row per (token, top-k
        slot), or None where the default kernel cannot leave the reduce to the
        caller. With ``apply_topk_in_fc1=False`` the rows carry no top-k
        weight; the caller's reduce applies it. Above the generation-phase
        range only the MiniMax-M3.1 DEP2 context shape has one
        (``_M31_DEP2_CTX_SHAPE_PREFIX``; with B18 also
        ``_M31_DEP2_B18_CTX_SHAPE_PREFIX``), and the same shape on one rank
        (``_M31_EP1_CTX_SHAPE_PREFIX``).
        ``se_slot_to_shared`` (B18) needs an epilogue-warp token-back tactic.
        """
        sm_version = get_sm_version()
        if sm_version != 107 or combine_format != "bf16":
            return None
        if _sm107_use_in_kernel_fc2_reduce(max_tokens_per_rank, apply_topk_in_fc1):
            return None
        bucket = _sm107_tactic_bucket(max_tokens_per_rank)
        generic = bucket is None or bucket in _SM107_GENERIC_KERNEL_BUCKETS
        if generic and not _generic_deferral_admitted(sm_version, max_tokens_per_rank):
            return None
        if se_slot_to_shared and not generic:
            # B18: only the generic deferred kernel routes the shared-expert slot to its own rows.
            return None
        runner = Sm100MegaMoENvfp4Runner(
            world_size=world_size,
            local_rank=0,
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
            in_kernel_fc2_reduce=False,
            combine_format=combine_format,
            launch_shape=launch_shape,
            defer_topk_reduce=True,
            se_slot_to_shared=se_slot_to_shared,
        )
        problem_key = runner.unique_id()
        if generic:
            prefix = _sm107_genphase_shape_key(problem_key)[:7]
            ep1 = prefix in _M31_EP1_CTX_SHAPE_PREFIXES
            dep2 = prefix in (_M31_DEP2_CTX_SHAPE_PREFIX, _M31_DEP2_B18_CTX_SHAPE_PREFIX)
            if not dep2 and not ep1:
                return None
        tactic = _default_megamoe_tactic_for_key(problem_key, num_tokens=max_tokens_per_rank)
        if se_slot_to_shared and _unpack_tactic(tactic)[5] != "epi_warps":  # nosec B105
            # B18: the FC2 epilogue routes the shared-expert slot; a token-back warp tactic pushes every slot.
            return None
        kernel, _ = runner._resolve_kernel_descriptor(tactic, allow_fallback=True)
        if not getattr(kernel, "defer_topk_reduce", False):
            return None
        return kernel.pre_reduced_activation_plane()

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
        # Set to a list by the op to receive (compiled, launch kwargs, fence key) of each launch (launch cache).
        _launch_record: Optional[list] = None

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
            launch_shape: Optional[Tuple[int, int]] = None,
            defer_topk_reduce: bool = False,
            weight_evict_first: bool = False,
            token_comm_pdl: bool = False,
            batched_publish: bool = False,
            fenceless_exchange: bool = False,
            sort_local_prefix: bool = False,
            tail_single_sync: bool = False,
            die_aware: bool = False,
            rq_scaling_factor: Optional[float] = None,
            norm_emit: bool = False,
            slot_map_experts: int = 0,
            epoch_tail: bool = False,
            se_slot_to_shared: bool = False,
        ) -> None:
            super().__init__()
            if (sm_version := get_sm_version()) != 107:
                raise ValueError(f"The M3.1 MegaMoE fork requires SM107; got SM{sm_version}.")
            if num_experts_per_rank <= 0:
                raise ValueError(
                    f"num_experts_per_rank must be positive, got {num_experts_per_rank}"
                )
            if max_tokens_per_rank <= 0:
                raise ValueError(f"max_tokens_per_rank must be positive, got {max_tokens_per_rank}")
            if output_dtype != torch.bfloat16:
                raise ValueError(f"MegaMoE NVFP4 only supports bfloat16 output; got {output_dtype}")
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
            # Partition launch shape (clusters, pushers); None launches over the
            # whole device. It changes the generated kernel, so it is part of
            # unique_id.
            self.launch_shape = _normalize_launch_shape(launch_shape)
            # The launcher leaves the top-k reduce to the caller. Device code and
            # workspaces are those of the plain launch, so only the compiled
            # launcher and the kernel descriptor are keyed on it; the tactic,
            # the local workspace and its barrier state stay shared with it.
            self.defer_topk_reduce = bool(defer_topk_reduce)
            # Generation-phase kernel levers (``GenphaseLeverMixin``). Like the
            # deferred reduce they keep the plain launch's workspaces and
            # tactic, so only the compiled launcher and the kernel descriptor
            # are keyed on them.
            self.weight_evict_first = bool(weight_evict_first)
            self.token_comm_pdl = bool(token_comm_pdl)
            # The batched publish adds a local workspace region, so it is part
            # of unique_id(): its launches never share a local workspace with
            # the plain form's. The tactic defaults stay those of the plain form.
            self.batched_publish = bool(batched_publish)
            # The fenceless exchange keeps the plain form's shared workspace (its
            # words and epoch are registered for every form) but runs other code
            # on it, so it is part of unique_id() too.
            self.fenceless_exchange = bool(fenceless_exchange)
            # The sort-local prefix keeps both workspaces but runs other code on them, so it is part of unique_id()
            # too.
            self.sort_local_prefix = bool(sort_local_prefix)
            self.tail_single_sync = bool(tail_single_sync)
            # Die-aware n_split: the weights are die-major and the scheduler adds two work counters to the local
            # workspace, so it is part of unique_id() with the die source (the census's SM -> die table, or the
            # formula), which the compiled scheduler bakes in.
            self.die_aware = bool(die_aware)
            self.die_table_words = None
            if self.die_aware:
                from .megamoe_die_placement import current_die_table_words

                self.die_table_words = current_die_table_words()
            # The route-quant fold (generation-phase token communication routes and quantizes): the routed scaling
            # factor it bakes in, or None. Its launches keep the plain form's workspaces (the exchange counters are
            # reset at every tail), so only the compiled launcher is keyed on it; the per-call inputs are
            # ``_rq_inputs`` (router logits, bias, hidden states, global scale, pad mask, live rows).
            self.rq_scaling_factor = None if rq_scaling_factor is None else float(rq_scaling_factor)
            self._rq_inputs = None
            # DEP_ROUTER_EMIT: the routing norm sent the token communication's words and payload. The launch keeps
            # the plain form's workspaces and tactic, so only the compiled launcher is keyed on it.
            self.norm_emit = bool(norm_emit)
            # Redundant expert slots: the logical expert count the top-k ids name (0: off). The local experts are
            # slots and the token communication maps each route through ``_slot_map`` (the per-call map), so the
            # compiled code differs: part of unique_id().
            self.slot_map_experts = int(slot_map_experts)
            self._slot_map = None
            # The local slots the per-call map names (bit s: local slot s; -1: every slot), passed to a kernel that
            # takes ``idle_slot_skip``.
            self._slot_routed_mask = -1
            # The epoch tail: another tail on the same workspaces and tactic, so only the compiled launcher and the
            # kernel descriptor are keyed on it.
            self.epoch_tail = bool(epoch_tail)
            # B18: the last top-k slot's FC2 rows go to combine_output (deferred reduce only). Same workspaces and
            # tactic, so only the compiled launcher and the kernel descriptor are keyed on it.
            self.se_slot_to_shared = bool(se_slot_to_shared)

        def unique_id(self):
            # local_rank is intentionally excluded: every EP rank must run the
            # SAME tactic and MERGE merges timings by cache key across ranks,
            # so the key MUST be rank-identical. world_size stays so
            # single-rank and multi-rank never share entries.
            forms = (
                ("batched_publish", self.batched_publish),
                ("fenceless_exchange", self.fenceless_exchange),
                ("sort_local_prefix", self.sort_local_prefix),
                ("tail_single_sync", self.tail_single_sync),
                (("die_aware", self.die_table_words), self.die_aware),
                (("slot_map", self.slot_map_experts), self.slot_map_experts > 0),
            )
            return self._problem_key() + tuple(form for form, enabled in forms if enabled)

        def _problem_key(self) -> Tuple:
            """``unique_id()`` without the launch forms that leave the tactic defaults unchanged."""
            return _megamoe_problem_key(
                sm_version=self.sm_version,
                world_size=self.world_size,
                num_topk=self.num_topk,
                num_experts_per_rank=self.num_experts_per_rank,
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
                launch_shape=self.launch_shape,
            )

        def _partition_cluster_count(self) -> Optional[int]:
            return None if self.launch_shape is None else self.launch_shape[0]

        def _launcher_cache_key(self, tactic: Tuple) -> Tuple:
            key = self._tactic_cache_key(tactic)
            for name in ("defer_topk_reduce", "weight_evict_first", "token_comm_pdl"):
                if getattr(self, name):
                    key += (name,)
            if self.rq_scaling_factor is not None:
                key += (("rq_fold", self.rq_scaling_factor),)
            if self.norm_emit:
                key += ("norm_emit",)
            if self.epoch_tail:
                key += ("epoch_tail",)
            if self.se_slot_to_shared:
                key += ("se_slot_to_shared",)
            return key

        def get_valid_tactics(
            self,
            inputs: List[torch.Tensor],
            profile: OptimizationProfile,
            **kwargs,
        ) -> List[Tuple]:
            del profile, kwargs
            num_tokens = int(inputs[0].shape[0])
            candidates = enumerate_megamoe_candidate_tactics(num_tokens, sm_version=self.sm_version)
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
            if default_tactic not in candidates:
                candidates.append(default_tactic)
            return candidates

        def _autotuner_inputs_pre_hook(self, inputs: List[torch.Tensor]) -> List[torch.Tensor]:
            """Sanitize ONLY the autotuner-regenerated fake inputs.

            AutoTuner rebuilds inputs 0-3 and 11; the static inputs (4-10) are
            the caller's REAL weights/scales, passed by reference -- filling
            those would clobber them. topk_idx becomes a valid round-robin
            (random ints index OOB); SF / weights are filled with 1.0, NOT 0
            (SF==0 degenerates the GEMMs and skews tactic timing).
            """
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

            # topk_idx is consumed LOCALLY (not peer-mapped), so the
            # regenerated tensor stays; just make the fake ids in-range.
            topk_idx = inputs[2]
            if isinstance(topk_idx, torch.Tensor) and topk_idx.dim() == 2:
                T, K = topk_idx.shape
                valid = (
                    torch.arange(
                        T * K,
                        dtype=topk_idx.dtype,
                        device=topk_idx.device,
                    )
                    % total_experts
                ).view(T, K)
                topk_idx.copy_(valid)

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

            Rebuilt on every call, NEVER cached across runners:
            ``inputs_pre_hook`` is bound to THIS runner's ``_profiling_scratch``;
            a cached hook bound to a dead runner would mix non-symmetric
            profiling tensors with the live runner's peer offsets (IMA + hang).
            """

            config = TuningConfig(
                dynamic_tensor_specs=(
                    DynamicTensorSpec(
                        0, 0, get_last_power_of_2_num_tokens_buckets, last_positive_power_of_2
                    ),
                ),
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
                # CUDA Graph capture cannot reproduce MegaMoE's runtime
                # peer-pointer table / dispatch-counter view and would
                # spin inside the captured barrier when the autotuner's
                # L2-cache buffers rotate. Plain repeat-loop profiling
                # is correct and only marginally slower.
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
            validate_megamoe_tactic(
                tactic, sm_version=self.sm_version, max_tokens_per_rank=self.max_tokens_per_rank
            )
            cached = self.__class__.kernel_cache.get(self._launcher_cache_key(tactic))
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
                self._partition_cluster_count(),
            )
            schedule_hint = schedule_policy[1]
            common = dict(
                pusher_cta_count=None if self.launch_shape is None else self.launch_shape[1],
                defer_topk_reduce=self.defer_topk_reduce,
                weight_evict_first=self.weight_evict_first,
                token_comm_pdl=self.token_comm_pdl,
                batched_publish=self.batched_publish,
                fenceless_exchange=self.fenceless_exchange,
                sort_local_prefix=self.sort_local_prefix,
                tail_single_sync=self.tail_single_sync,
                die_aware=self.die_aware,
                die_table_words=self.die_table_words,
                rq_scaling_factor=self.rq_scaling_factor,
                norm_emit=self.norm_emit,
                slot_map_experts=self.slot_map_experts,
                epoch_tail=self.epoch_tail,
                se_slot_to_shared=self.se_slot_to_shared,
                mma_tiler_mnk=tuple(mma_tiler),
                cluster_shape_mnk=tuple(cluster_shape),
                use_2cta_instrs=bool(mma_tiler[0] == 256),
                group_hint=(512 if schedule_hint is None else int(schedule_hint)),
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
                non_ubulk_fc2_store=(not bool(use_bulk_fc2_store)),
                flag_batch=int(flag_batch),
                epi_flag_batch=tuple(epi_flag_batch),
                apply_topk_in_fc1=self.apply_topk_in_fc1,
                swiglu_alpha=self.swiglu_alpha,
                swiglu_beta=self.swiglu_beta,
                gate_up_clamp=self.gate_up_clamp,
                situ_beta=self.situ_beta,
                situ_linear_beta=self.situ_linear_beta,
                **_LOCKED_KERNEL_KWARGS,
            )
            kernel, rejection = _construct_megamoe_kernel(
                sm_version=self.sm_version,
                common=common,
                combine_format=self.combine_format,
            )
            if rejection is not None:
                logger.debug(
                    f"[MegaMoE] gen specialization rejected tactic {tactic!r}: "
                    f"{type(rejection).__name__}: {rejection}"
                )
            return kernel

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
            ) = _unpack_tactic(tactic)
            launch_config = _launch_cluster_configuration(
                cluster_shape,
                fallback_cluster_shape,
                self.sm_version,
                self._partition_cluster_count(),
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
                launch_config,
            )

        def _resolve_kernel_descriptor(
            self, tactic: Tuple, *, allow_fallback: bool
        ) -> Tuple[Any, Tuple]:
            # Cache static geometry, not this per-launch runner or its tensors.
            # Keep the requested tactic and fallback policy in the key so a
            # rejected heuristic is resolved only once without accepting an
            # invalid explicitly selected tactic.
            key = (self._launcher_cache_key(tactic), allow_fallback)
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
            **kwargs,
        ) -> None:
            del kwargs
            use_default_tactic = tactic == -1 or tactic is None
            if use_default_tactic:
                num_tokens = int(inputs[0].shape[0])
                tactic_t = _default_megamoe_tactic_for_key(
                    self._problem_key(),
                    num_tokens=num_tokens,
                )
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
                allow_fallback=use_default_tactic,
            )
            if self.defer_topk_reduce and not getattr(kernel, "defer_topk_reduce", False):
                raise RuntimeError(
                    f"MegaMoE: {type(kernel).__name__} cannot leave the top-k reduce to the caller."
                )
            if bool(getattr(kernel, "se_slot_to_shared", False)) != self.se_slot_to_shared:
                raise RuntimeError(
                    f"MegaMoE: {type(kernel).__name__} does not match se_slot_to_shared={self.se_slot_to_shared}."
                )
            if getattr(kernel, "epoch_tail", False) != self.epoch_tail:
                raise RuntimeError(
                    f"MegaMoE: {type(kernel).__name__} does not run the tail the caller's reduce expects "
                    f"(epoch_tail={self.epoch_tail})."
                )

            # form-B accumulates the top-k reduction into ``combine_output``,
            # so its live rows MUST start at 0; the CALLER zeros [:num_tokens]
            # (the op has no live token count -- activation is padded to max_T
            # -- and a full zero wastes decode time). form-A overwrites.

            # Cached per FULL tactic: local workspace SIZE is tactic-dependent
            # (see _tactic_cache_key).
            local_workspace = _get_or_alloc_local_workspace(
                kernel,
                cache_key=self._tactic_cache_key(tactic_t),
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
            if self._profiling_scratch is None:
                _megamoe_publish_dispatch_gate(
                    _megamoe_dispatch_gate(kernel, local_workspace, shared_workspace)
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
            # Phase coherence: the sense-reversing dispatch barrier pairs a
            # PERSISTED local nvlink_barrier_counter with a PERSISTED shared
            # nvlink_barrier_signal; on a TACTIC CHANGE (autotune boundary,
            # profiling->real) the pair can be phase-DECOUPLED -> the next
            # barrier spins forever. So reset both to phase 0 under a
            # cross-rank fence ONCE per tactic. The fence (host sync +
            # collective barrier) is ILLEGAL under capture (eager warmup
            # fences first) and valid only for pure DEP (guard below).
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
            if self._profiling_scratch is None:
                # Before the fence below: a norm_emit launch must not fence (megamoe_norm_emit_geometry).
                _megamoe_record_norm_emit_geometry(
                    kernel, shared_workspace, self.norm_emit, _fkey, _fkey_live
                )
                _megamoe_record_epoch_tail_words(kernel, local_workspace, shared_workspace)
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
                # A later EAGER fence must never zero this captured shared side.
                _MEGAMOE_CAPTURED_SHARED_PTRS.add(_fkey[1])
                global _MEGAMOE_GRAPH_CAPTURE_SEEN
                _MEGAMOE_GRAPH_CAPTURE_SEEN = True
            if (not _fkey_live) and not _capturing:
                import torch.distributed as _dist

                # A single-rank launch (EP 1: a pipeline stage or a TEP rank) has no peer to pair its barriers
                # with, so its fence is local even when torch.distributed spans other ranks.
                _have_dist = (
                    _dist.is_available() and _dist.is_initialized() and int(self.world_size) != 1
                )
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

            # cute.compile (JIT) launch. The
            # uint8 workspaces MUST be cute.Pointer, NOT cute.Tensor: the
            # 32-bit memref shape field overflows once shared_workspace passes
            # 2 GiB (the kernel addresses by raw base + Int64 byte offset).
            _to_cute, _to_cute_ptr, SymBufferHost, cute = _cute_launch_helpers()

            # combine_output (max_T, 1, hidden) reshapes freely to 2D. Weights
            # present K stride-1 via a transpose VIEW (DLPack carries the
            # strides); do NOT ``.contiguous()``.
            output_activation = combine_output.reshape(combine_output.shape[0], self.hidden_size)
            runtime_kwargs = dict(
                activation=_to_cute(activation),
                activation_sf=_to_cute(activation_sf),
                fc1_weight=_to_cute(fc1_weight.transpose(1, 2)),
                fc1_weight_sf=_to_cute(fc1_weight_sf),
                fc2_weight=_to_cute(fc2_weight.transpose(1, 2)),
                fc2_weight_sf=_to_cute(fc2_weight_sf),
                fc1_alpha=_to_cute(fc1_alpha, assumed_align=4),
                fc2_alpha=_to_cute(fc2_alpha, assumed_align=4),
                fc1_norm_const=_to_cute(fc1_norm_const, assumed_align=4),
                output_activation=_to_cute(output_activation),
                local_workspace=_to_cute_ptr(local_workspace),
                shared_workspace=_to_cute_ptr(shared_workspace),
                stream=cuda.CUstream(torch.cuda.current_stream().cuda_stream),
            )
            if self.rq_scaling_factor is not None:
                if self._rq_inputs is None:
                    raise RuntimeError("route_quant_fold launch without its inputs")
                rq_logits, rq_bias, rq_hidden, rq_scale, rq_pad, rq_rows = self._rq_inputs
                runtime_kwargs.update(
                    rq_router_logits=_to_cute_ptr(rq_logits),
                    rq_bias=_to_cute_ptr(rq_bias),
                    rq_hidden_states=_to_cute_ptr(rq_hidden),
                    rq_global_scale=_to_cute_ptr(rq_scale, assumed_align=4),
                    rq_pad_mask=_to_cute_ptr(rq_pad, assumed_align=1),
                    rq_num_tokens=cutlass.Int32(rq_rows),
                )
            if self.slot_map_experts:
                if self._slot_map is None:
                    raise RuntimeError("redundant expert slots launch without its slot map")
                runtime_kwargs.update(slot_map=_to_cute_ptr(self._slot_map, assumed_align=4))
            if getattr(kernel, "idle_slot_skip", False):
                routed_mask = self._slot_routed_mask
                if routed_mask < 0:
                    routed_mask = (1 << int(self.num_experts_per_rank)) - 1
                runtime_kwargs.update(slot_routed_mask=cutlass.Int32(routed_mask))
            runtime_kwargs.update(
                topk_indices=_to_cute(topk_idx),
                topk_scores=_to_cute(topk_weights),
                peer_rank_ptr_mapper_host=SymBufferHost(
                    base_address=int(activation.untyped_storage().data_ptr()),
                    offsets=tuple(int(off) for off in peer_offsets),
                    rank=int(self.local_rank),
                    max_ranks=int(self.world_size),
                ),
            )
            cache_key = self._launcher_cache_key(tactic_t)
            cached = self.__class__.kernel_cache.get(cache_key)
            if cached is None:
                compiled = cute.compile(kernel, **runtime_kwargs)
                self.__class__.kernel_cache[cache_key] = (compiled, kernel)
            else:
                compiled = cached[0]
            compiled(**runtime_kwargs)
            if self._launch_record is not None:
                self._launch_record.append((compiled, runtime_kwargs, _fkey))
            return combine_output

    # ----- torch op ---------------------------------------------------------

    @torch.library.custom_op(
        "m31_megamoe::cute_dsl_megamoe_nvfp4_blackwell",
        mutates_args=("combine_output", "shared_workspace"),
        device_types="cuda",
    )
    def cute_dsl_megamoe_nvfp4_blackwell(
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
        launch_clusters: int = -1,
        launch_pushers: int = -1,
        defer_topk_reduce: bool = False,
        weight_evict_first: bool = False,
        token_comm_pdl: bool = False,
        batched_publish: bool = False,
        fenceless_exchange: bool = False,
        sort_local_prefix: bool = False,
        tail_single_sync: bool = False,
        die_aware: bool = False,
        launch_cache: bool = False,
        rq_router_logits: Optional[torch.Tensor] = None,
        rq_bias: Optional[torch.Tensor] = None,
        rq_hidden_states: Optional[torch.Tensor] = None,
        rq_global_scale: Optional[torch.Tensor] = None,
        rq_pad_mask: Optional[torch.Tensor] = None,
        rq_scaling_factor: Optional[float] = None,
        norm_emit: bool = False,
        slot_map: Optional[torch.Tensor] = None,
        slot_routed_mask: int = -1,
        epoch_tail: bool = False,
        se_slot_to_shared: bool = False,
    ) -> None:
        """Run the fused MegaMoE CuteDSL NVFP4 kernel.

        Inputs are pre-staged by the caller (the ``MegaMoECuteDsl``
        backend in ``mega_moe_cute_dsl.py``). ``tactic_autotune=True``
        (``MEGAMOE_TACTIC_AUTOTUNE=1`` bench opt-in) picks the tactic via
        AutoTuner per call; the default selects an architecture- and
        problem-specific tactic without profiling.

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

        ``launch_clusters`` / ``launch_pushers`` size a launch confined to an
        SM partition (both -1: the whole device). Both are set together, only
        for the generation-phase kernel, and ``launch_clusters`` must not
        exceed the clusters co-resident in the partition the launching stream
        runs on.

        ``defer_topk_reduce=True`` (generation-phase kernel with the
        standalone reduce and the default tactic only, see
        :func:`megamoe_pre_reduced_plane`) launches no top-k reduce:
        ``combine_output`` is left untouched and the caller reduces the
        pre-reduced plane in ``shared_workspace`` itself.

        ``weight_evict_first`` / ``token_comm_pdl`` / ``batched_publish`` / ``fenceless_exchange`` /
        ``sort_local_prefix`` / ``tail_single_sync``
        apply the MegaMoE-local levers of those names to the generation-phase kernel (see
        ``tensorrt_llm/_torch/cute_dsl_kernels/megamoe_genphase_levers.py``);
        other kernels ignore them. Results are those of the plain kernel.

        ``die_aware=True`` declares the four weight tensors die-major (``megamoe_die_placement``:
        ``(2E, N/2, K)`` weights, ``(2E, cols/2)`` scales) and runs the die-aware generation-phase
        kernel; no other kernel reads that layout, so a launch the generation-phase kernel does not
        admit raises. Results are bitwise those of the expert-major launch.

        ``norm_emit=True`` (generation-phase kernel with the fenceless exchange) declares that the routing norm already
        sent this launch's words and payload into ``shared_workspace`` (``DEP_ROUTER_EMIT``): the token communication
        only sorts and the launch raises unless its kernel's geometry is the one the norm used
        (``megamoe_norm_emit_geometry``).

        ``slot_routed_mask`` (with ``slot_map``; bit ``s``: the map names local slot ``s`` of this rank, -1: every
        slot) reaches a generation-phase kernel that takes ``idle_slot_skip``, whose entry FC1 L2 prefetch then
        skips the slots the map leaves without rows. Results are bitwise the same.

        ``epoch_tail=True`` (with ``defer_topk_reduce=True``) ends the generation-phase kernel with the epoch tail:
        it no longer waits for the peers, so the caller's reduce must wait for their arrivals on the words
        ``megamoe_epoch_tail_words`` names before it reads the plane, and must run before this rank's next launch on
        ``shared_workspace``. A kernel that cannot run it raises.

        ``launch_cache=True`` declares every tensor argument a buffer the caller reuses across calls, so an eager
        default-tactic repeat relaunches the kernel the first call compiled with its launch arguments (see
        ``_MEGAMOE_LAUNCH_CACHE``). Results are bitwise
        those of the full path.
        """
        if die_aware and tactic_autotune:
            raise ValueError(
                "die_aware runs the default tactic only (tactic_autotune must be off)."
            )
        if defer_topk_reduce and (in_kernel_fc2_reduce or tactic_autotune):
            raise ValueError(
                "defer_topk_reduce needs the standalone top-k reduce and the default tactic."
            )
        if se_slot_to_shared and not defer_topk_reduce:
            # Its rows are rank-local: the caller routes every token's last slot to an expert copy on its own rank.
            raise ValueError("se_slot_to_shared needs a deferred top-k reduce.")
        if epoch_tail and not (defer_topk_reduce and world_size > 1):
            raise ValueError(
                "epoch_tail needs a deferred top-k reduce (it waits for the arrivals) on a multi-rank EP group."
            )
        launch_shape = (
            None
            if launch_clusters < 0 and launch_pushers < 0
            else (launch_clusters, launch_pushers)
        )
        sm_version = get_sm_version()
        if sm_version != 107:
            raise RuntimeError(f"The M3.1 MegaMoE fork requires SM107; got SM{sm_version}.")

        # Launch cache (see _MEGAMOE_LAUNCH_CACHE): eager default-tactic calls the caller opted in. The key holds every
        # argument but num_tokens (only the output view depends on it), with the full combine_output.
        # Only this call's launch may be taken after it (megamoe_take_last_launch), and its dispatch gate.
        megamoe_take_last_launch()
        megamoe_take_dispatch_gate()
        launch_key = None
        cached_launch = None
        # A route-quant fold launch reads per-call rq_* inputs and a redundant-slot launch its layer's slot map, which
        # the key does not hold, and a norm_emit launch checks its geometry per call: none of them uses the cache.
        if launch_cache and not (
            tactic_autotune
            or rq_router_logits is not None
            or norm_emit
            or slot_map is not None
            or torch.cuda.is_current_stream_capturing()
            or AutoTuner.get().is_tuning_mode
        ):
            launch_tensors = (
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
                # B18: the per-call shared-expert rows never key (nor stay held by) a cached launch.
                *(() if se_slot_to_shared else (combine_output,)),
                shared_workspace,
            )
            launch_key = (
                tuple(_megamoe_launch_tensor_key(t) for t in launch_tensors),
                # The peer pointer mapper is based at activation's storage.
                int(activation.untyped_storage().data_ptr()),
                (
                    world_size,
                    local_rank,
                    num_topk,
                    num_experts_per_rank,
                    hidden_size,
                    intermediate_size_per_partition,
                    expand_intermediate_size_per_partition,
                    max_tokens_per_rank,
                    apply_topk_in_fc1,
                    swiglu_alpha,
                    swiglu_beta,
                    gate_up_clamp,
                    act_alpha,
                    act_beta,
                    in_kernel_fc2_reduce,
                    combine_format,
                    launch_clusters,
                    launch_pushers,
                    defer_topk_reduce,
                    weight_evict_first,
                    token_comm_pdl,
                    batched_publish,
                    fenceless_exchange,
                    sort_local_prefix,
                    tail_single_sync,
                    die_aware,
                    epoch_tail,
                    se_slot_to_shared,
                ),
                tuple(int(off) for off in peer_offsets),
                torch.cuda.current_stream().cuda_stream,
            )
            cached_launch = _megamoe_launch_lookup(launch_key)

        if cached_launch is not None:
            _megamoe_publish_dispatch_gate(_MEGAMOE_DISPATCH_GATES.get(launch_key))
            _megamoe_launch_output(cached_launch, combine_output, num_tokens, hidden_size)
            return

        # Live-token trim: TopkReduce sizes its grid from THIS tensor's dim0,
        # so slicing to the live count skips dead reduce rows. Negative or
        # oversized num_tokens keeps the full bucket; so does
        # num_tokens == 0 (a zero-token rank still launches so peers can cross
        # the NVLink barrier -- a 0-row slice would build a zero grid).
        if num_tokens > 0:
            combine_output = combine_output[: min(num_tokens, combine_output.shape[0])]

        runner = Sm100MegaMoENvfp4Runner(
            world_size=world_size,
            local_rank=local_rank,
            num_topk=num_topk,
            num_experts_per_rank=num_experts_per_rank,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            expand_intermediate_size_per_partition=expand_intermediate_size_per_partition,
            max_tokens_per_rank=max_tokens_per_rank,
            output_dtype=combine_output.dtype,
            apply_topk_in_fc1=apply_topk_in_fc1,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            gate_up_clamp=gate_up_clamp,
            situ_beta=act_alpha,
            situ_linear_beta=act_beta,
            in_kernel_fc2_reduce=in_kernel_fc2_reduce,
            combine_format=combine_format,
            tactic_autotune=tactic_autotune,
            launch_shape=launch_shape,
            defer_topk_reduce=defer_topk_reduce,
            weight_evict_first=weight_evict_first,
            token_comm_pdl=token_comm_pdl,
            batched_publish=batched_publish,
            fenceless_exchange=fenceless_exchange,
            sort_local_prefix=sort_local_prefix,
            tail_single_sync=tail_single_sync,
            die_aware=die_aware,
            rq_scaling_factor=rq_scaling_factor,
            norm_emit=norm_emit,
            slot_map_experts=_slot_map_experts(slot_map),
            epoch_tail=epoch_tail,
            se_slot_to_shared=se_slot_to_shared,
        )
        runner._slot_map = slot_map
        runner._slot_routed_mask = int(slot_routed_mask)
        if norm_emit and (tactic_autotune or world_size < 2):
            raise ValueError("norm_emit needs the default tactic on a multi-rank EP group.")
        if rq_scaling_factor is not None:
            # The route-quant fold: the token communication routes and quantizes these live rows itself.
            if tactic_autotune or launch_cache or num_tokens <= 0:
                raise ValueError(
                    "the route-quant fold needs the default tactic, no launch cache and the live row count."
                )
            runner._rq_inputs = (
                rq_router_logits,
                rq_bias,
                rq_hidden_states,
                rq_global_scale,
                rq_pad_mask,
                int(num_tokens),
            )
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
        if not tactic_autotune:
            # Opt-OUT (default; serving never opts in): skip the AutoTuner.
            # ``choose_one`` is NOT a safe no-op -- in tuning mode a cache miss
            # materializes the multi-GiB scratch and MERGE-sweeps every
            # candidates. tactic=-1 guarantees deterministic default selection
            # with no tuning collectives, even inside a global autotune().
            if launch_key is not None:
                runner._launch_record = []
            runner(
                inputs,
                tactic=-1,
                peer_offsets=peer_offsets,
                shared_workspace=shared_workspace,
            )
            if launch_key is not None:
                launch = _megamoe_launch_record(launch_key, runner._launch_record, launch_tensors)
                if launch is not None and se_slot_to_shared:
                    # Every relaunch passes its own output view (_megamoe_launch_output); drop this call's.
                    launch.launch_kwargs.pop("output_activation", None)
                if launch is not None:
                    if len(_MEGAMOE_DISPATCH_GATES) >= _MEGAMOE_LAUNCH_CACHE_MAX_ENTRIES:
                        _MEGAMOE_DISPATCH_GATES.clear()
                    _MEGAMOE_DISPATCH_GATES[launch_key] = getattr(
                        _MEGAMOE_DISPATCH_GATE_SLOT, "gate", None
                    )
            return
        tuner = AutoTuner.get()
        # Opt-IN: in tuning mode the MERGE lockstep sweep runs (made safe by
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
            _, best_tactic = tuner.choose_one(
                "m31_megamoe::cute_dsl_megamoe_nvfp4_blackwell",
                [runner],
                runner.get_tuning_config(),
                inputs,
                peer_offsets=prof_peer_offsets,
                shared_workspace=prof_shared_workspace,
            )
        finally:
            runner._profiling_scratch = None
            runner._profiling_scratch_factory = None
        # Real run always uses the caller's staging buffer + peer_offsets.
        runner(
            inputs,
            tactic=best_tactic,
            peer_offsets=peer_offsets,
            shared_workspace=shared_workspace,
        )

    @torch.library.register_fake("m31_megamoe::cute_dsl_megamoe_nvfp4_blackwell")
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
        launch_clusters: int = -1,
        launch_pushers: int = -1,
        defer_topk_reduce: bool = False,
        weight_evict_first: bool = False,
        token_comm_pdl: bool = False,
        batched_publish: bool = False,
        fenceless_exchange: bool = False,
        sort_local_prefix: bool = False,
        tail_single_sync: bool = False,
        die_aware: bool = False,
        launch_cache: bool = False,
        rq_router_logits: Optional[torch.Tensor] = None,
        rq_bias: Optional[torch.Tensor] = None,
        rq_hidden_states: Optional[torch.Tensor] = None,
        rq_global_scale: Optional[torch.Tensor] = None,
        rq_pad_mask: Optional[torch.Tensor] = None,
        rq_scaling_factor: Optional[float] = None,
        norm_emit: bool = False,
        slot_map: Optional[torch.Tensor] = None,
        slot_routed_mask: int = -1,
        epoch_tail: bool = False,
        se_slot_to_shared: bool = False,
    ) -> None:
        return None


# ----- entry points of the upstream op module ---------------------------------
# Callers written against the upstream MegaMoE op module (the generic MegaMoE
# backend, the Kimi K3 MegaMoE path) launch through these. This module runs the
# MiniMax-M3.1 MegaMoE kernel snapshot, whose op takes no fused shared expert and
# no dynamic-EPLB helper experts, so those arguments must stay at their defaults;
# the cute view caches the upstream launcher reuses do not exist here, so the
# setters only record what they are handed.

_UPSTREAM_ONLY_SHARED_EXPERT_ARGS = (
    "shared_fc1_weight",
    "shared_fc1_weight_sf",
    "shared_fc2_weight",
    "shared_fc2_weight_sf",
    "shared_activation",
    "shared_activation_sf",
    "shared_intermediate_size",
    "shared_gate_up_clamp",
)

_ACTIVE_MEGAMOE_CUTE_WEIGHT_CACHE: Optional[dict] = None
_ACTIVE_MEGAMOE_CUTE_BUFFER_CACHE: Optional[dict] = None


def set_active_megamoe_cute_weight_cache(cache: Optional[dict]) -> None:
    """Record the caller's cute weight-view cache (unused by this op)."""
    global _ACTIVE_MEGAMOE_CUTE_WEIGHT_CACHE
    _ACTIVE_MEGAMOE_CUTE_WEIGHT_CACHE = cache


def set_active_megamoe_cute_buffer_cache(cache: Optional[dict]) -> None:
    """Record the caller's cute buffer-view cache (unused by this op)."""
    global _ACTIVE_MEGAMOE_CUTE_BUFFER_CACHE
    _ACTIVE_MEGAMOE_CUTE_BUFFER_CACHE = cache


def run_cute_dsl_megamoe_nvfp4_blackwell(**kwargs) -> None:
    """Launch ``m31_megamoe::cute_dsl_megamoe_nvfp4_blackwell`` with the upstream keyword set.

    Raises NotImplementedError for a fused shared expert or helper experts, which
    this kernel snapshot does not build.
    """
    helper_expert_count = int(kwargs.pop("helper_expert_count", 0) or 0)
    hot_flags = kwargs.pop("hot_expert_weight_ready_flags", None)
    kwargs.pop("hot_expert_weight_ready_generation", None)
    kwargs.pop("shared_num_tokens", None)
    shared = [
        name for name in _UPSTREAM_ONLY_SHARED_EXPERT_ARGS if kwargs.pop(name, None) is not None
    ]
    if helper_expert_count or hot_flags is not None:
        raise NotImplementedError(
            "MegaMoE helper experts (dynamic EPLB) are not supported by this MegaMoE kernel build."
        )
    if shared:
        raise NotImplementedError(
            f"The fused MegaMoE shared expert ({', '.join(shared)}) is not supported by this "
            "MegaMoE kernel build."
        )
    torch.ops.m31_megamoe.cute_dsl_megamoe_nvfp4_blackwell(**kwargs)

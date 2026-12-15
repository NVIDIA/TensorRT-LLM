# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PP4 disaggregated pipeline overlap hooks and startup kernel prewarming for SM103 NVFP4 DEP.

Contains all target-local runtime hooks needed to run Kimi K3.1 Pro NVFP4 under PP>1
disaggregated context serving with zero outside-``modeling_v2/`` engine modifications:

* :func:`install_pp_disagg_pipeline_overlap_hooks`: eliminates per-iteration ``pp_allgather``
  lockstep bubbles across transceiver reap, context gen-poll, ``DisaggPPTerminationHandler``
  pipelined ring, ``RequestBroadcaster`` non-blocking dup-comm PP prompt relay, Stage-0
  ``ADPRouter`` / ``K31ConversationPrefixADPRouter`` load & prefix-match pipelining, 4-stage
  ``KVCacheManagerV2`` pool alignment + Stage-0 follower reuse-depth cap, H2D input-copy
  synchronization, and fast int64 error vote.
* :func:`prewarm_pp_context_kernels`: eagerly compiles and loads large-context Triton, CuTe DSL,
  cuBLASLt, and FlashInfer kernels on every PP rank at startup so no mid-serving
  ``cuModuleLoadData`` deadlocks against concurrent NCCL peer sends.
"""

from __future__ import annotations

import datetime
import itertools
import os
import time as _time
from collections import Counter
from collections.abc import Callable
from contextvars import ContextVar
from copy import copy
from functools import wraps

import numpy as np
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_dsa_cache_manager import (
    _PP_ONBOARD_SIDE_STREAM,
)
from tensorrt_llm.logger import logger

# Monotonic pass counter rotated once per PP>1 lookahead proposal pass so consecutive
# passes bind to disjoint side CUDA streams without head-of-line blocking promoted batches.
_PP_ONBOARD_PASS_COUNTER = itertools.count(1)

# Module-level hook configuration refreshed at every `install_pp_disagg_pipeline_overlap_hooks`
# call so hook closures never read `os.environ` per step while remaining isolated across
# multi-engine runs and test fixtures.
_PP_RUNTIME_CFG: dict[str, int | bool] = {
    "pipeline_overlap": True,
    "context_role": False,
    "agree_pp_reuse": False,
    "merge_host": False,
    "max_starved_reqs": 1,
    "probe_cache_iters": 16,
}


_PP_ADMISSION_SCHEDULER = ContextVar("k31_pp_admission_scheduler", default=None)
_PP_SCHEDULING_SCHEDULER = ContextVar("k31_pp_scheduling_scheduler", default=None)
_PP_LOOKAHEAD = ContextVar("k31_pp_lookahead", default=None)
_PP_SRPT_REQUESTS = ContextVar("k31_pp_srpt_requests", default=None)
_CURRENT_PY_EXECUTOR = ContextVar("k31_current_py_executor", default=None)


def _is_pp_phase_timing_rank(rank: int, tp_rank: int) -> bool:
    """Sample the reference ranks and the tensor-parallel leader on each pipeline stage."""
    return tp_rank == 0 or 0 <= rank <= 10 or rank in (16, 18, 24, 27)


def _has_real_pp(obj) -> bool:
    """True when ``obj`` (a Distributed or Mapping) carries a real integer ``pp_size > 1``.

    Guards against ``MagicMock`` objects in unit tests where arbitrary attributes (like ``has_pp``
    or ``pp_size``) auto-materialize as truthy mocks.
    """
    if obj is None:
        return False
    pp_size = getattr(obj, "pp_size", None)
    return isinstance(pp_size, int) and pp_size > 1


def _prewarm_pp_kv_stream_pool(cache, config, mapping) -> None:
    """Initialize the native page-lock event-merge streams with an empty batch."""
    if os.environ.get("TRTLLM_K31_PP_PREWARM_KV_STREAM_POOL") != "1":
        return

    from .pp_prefill import is_pp4_context

    if not is_pp4_context(mapping) or any(
        getattr(layer, "sparse_cache", None) is not None for layer in config.layers
    ):
        return

    from tensorrt_llm.runtime.kv_cache_manager_v2 import Batch, HostCacheTierConfig

    # Host-tier managers propagate allocation failures through the joint startup vote.
    if not any(isinstance(tier, HostCacheTierConfig) for tier in config.cache_tiers):
        return

    # An empty batch borrows one stream from the same pool as page-lock retirement.
    # It owns no cache handles, index tables or pages.
    Batch(
        cache,
        torch.cuda.current_stream().cuda_stream,
        index_tables=[],
        max_batch_size=1,
        max_blocks_per_seq=1,
    )
    logger.info("Kimi PP KV stream pool ready on rank %d", mapping.rank)


def _pp_pool_quota_bytes(
    counts: dict[str, int], slot_sizes: dict[str, tuple[int, ...]], grain: int
) -> int:
    """Round each physical pool's slot allocation independently."""
    return sum(
        ((counts[role] * size + grain - 1) // grain) * grain
        for role, sizes in slot_sizes.items()
        for size in sizes
    )


def _align_pp_pool_level(
    cache,
    level,
    dist,
    read_counts,
    role_caps: dict[str, int] | None = None,
    *,
    read_hot_layout: Callable[[int], tuple[int, dict[str, tuple[int, ...]]] | None] | None = None,
) -> None:
    """Find a common physical slot vector without releasing pages we may have to buy back."""
    hot_layout = None
    try:
        initial = read_counts(level)
        quota = int(cache.get_quota(level))
        if read_hot_layout is not None:
            hot_layout = read_hot_layout(level)
    except Exception:
        # Even a rank with no usable layout must participate in the status vote.
        initial = {}
    peers = dist.pp_allgather(initial)
    if (
        not initial
        or "kv" not in initial
        or any(not row or row.keys() != initial.keys() for row in peers)
    ):
        raise RuntimeError(f"Kimi PP pool roles disagree at level {level}: {peers}")
    caps = role_caps or {}
    ceiling = {k: min(row[k] for row in peers) for k in initial}
    current = initial
    grain = 2 << 20
    hot_sizes = {}
    if hot_layout is not None:
        gpu_grain, hot_sizes = hot_layout
        if (
            gpu_grain > 0
            and hot_sizes.keys() == initial.keys()
            and all(sizes and all(size > 0 for size in sizes) for sizes in hot_sizes.values())
            and _pp_pool_quota_bytes(initial, hot_sizes, gpu_grain) == quota
        ):
            grain = gpu_grain
        else:
            hot_sizes = {}
    previous = None
    for round_index in range(1024):
        target = {
            k: min(ceiling[k], caps.get(k, ceiling[k]), *(row[k] for row in peers)) for k in initial
        }
        if all(row == target for row in peers):
            logger.info(
                "Kimi PP pool alignment level=%s rank=%s original=%s target=%s final=%s exact=True",
                level,
                dist.rank,
                initial,
                ceiling,
                current,
            )
            if hot_sizes:
                logger.info(
                    "Kimi PP GPU pool alignment rank=%d grain=%d rounds=%d caps=%s",
                    dist.rank,
                    grain,
                    round_index,
                    caps,
                )
            return

        # Each stage descends its own quota ladder. A peer that crosses a rounding
        # boundary supplies the new common ceiling on the next iteration. No stage
        # has to allocate device memory to return to a previously observed rung.
        excess = {k: n - target[k] for k, n in current.items() if n > target[k]}
        ok = True
        if excess:
            if hot_sizes:
                # A stage can have enough KV slots and one excess SSM slot. Charge the
                # target its actual pools so trimming SSM does not discard a KV rung.
                trial = min(quota - grain, _pp_pool_quota_bytes(target, hot_sizes, grain))
            else:
                estimates = []
                for k, delta in excess.items():
                    if previous and previous[1][k] > current[k]:
                        estimates.append(
                            delta * (previous[0] - quota) // (previous[1][k] - current[k])
                        )
                    else:
                        estimates.append(delta * quota // current[k])
                decrease = max(grain, (max(estimates) * 9 // 10 // grain) * grain)
                trial = max(0, quota - decrease)
            if trial <= 0:
                ok = False
            else:
                previous = quota, current
                try:
                    ok = bool(cache.resize(level, trial))
                    quota = trial
                    if ok:
                        current = read_counts(level)
                except Exception:
                    ok = False
        # A native resize can fail or raise after changing some groups. Always
        # exchange the observed vector so every rank takes the same failure branch.
        peers = dist.pp_allgather(current if ok else {})
        if any(not row for row in peers):
            break
        if not caps and any(row["kv"] < 0.95 * ceiling["kv"] for row in peers):
            break
    raise RuntimeError(
        f"Could not align a common cap-safe Kimi PP cache capacity at level {level}: "
        f"initial={initial} ceiling={ceiling} caps={caps} final={peers}"
    )


def _pp_snapshot_points(req) -> tuple[int, ...]:
    return tuple(
        sorted(
            set(getattr(req, "expect_snapshot_points", ()) or ()).union(
                getattr(req, "py_kda_internal_points", ()) or ()
            )
        )
    )


def _set_pp_snapshot_points(req, points) -> None:
    req.expect_snapshot_points = list(points)
    if getattr(req, "py_kda_internal_points", None):
        req.py_kda_internal_points = None


def _restore_pp_batch_snapshot_points(batch) -> None:
    """Commit using the plan of the completed microbatch after intervening schedule passes."""
    chunks = getattr(batch, "_k31_ctx_chunks", None)
    if chunks:
        for req in batch.context_requests:
            info = chunks.get(req.request_id)
            if info is not None:
                _set_pp_snapshot_points(req, info[2])


def _local_deferred_reclaim(scheduler) -> bool:
    """True when this PP stage has pending preemption or inflight KV transfers that will free pages."""
    kv_mgr = getattr(scheduler, "kv_cache_manager", None)
    async_mgr = getattr(scheduler, "_async_transfer_manager", None)
    retiring_probe = getattr(scheduler, "_retiring_gen_receives_probe", None)
    return bool(
        (kv_mgr is not None and getattr(kv_mgr, "has_pending_preemption", lambda: False)())
        or (
            async_mgr is not None
            and getattr(async_mgr, "has_any_inflight_requests", lambda: False)()
        )
        or (callable(retiring_probe) and bool(retiring_probe()))
    )


def _local_agent_ready(scheduler) -> bool:
    """True unless this PP stage's native NIXL recovery agent is currently fenced/unavailable."""
    pp_exec = getattr(scheduler, "_k31_pp_executor", None)
    tx = getattr(pp_exec, "kv_cache_transceiver", None) if pp_exec is not None else None
    if tx is None or not getattr(tx, "_agent_recovery", False):
        return True
    local_ready_fn = getattr(tx, "_local_agent_ready", None)
    return bool(local_ready_fn()) if callable(local_ready_fn) else True


def _pp_claim_positions(
    claims,
    refused,
    *,
    deferred_reclaim: bool | None = None,
    agent_ready: bool = True,
) -> np.ndarray:
    """Pack ``[min_prefix_depth..., refused_flag..., (optional) status_flag]`` for ``MPI.MIN``.

    First ``N`` entries hold non-refused prefix depths (``INT64_MAX`` when refused or deeper
    than Stage 0's cap), so a refusal on one stage never erases a shallower feasible prefix on
    another stage. Second ``N`` entries hold ``0`` if refused / over-cap else ``1`` so ``MIN``
    is ``0`` iff any stage refused. When ``deferred_reclaim`` is not None, a trailing entry holds
    ``-1`` if this stage's NIXL recovery agent is fenced/unavailable, ``0`` if this stage has
    deferred reclaim (pending preemption / inflight transfer), else ``1`` so ``MPI.MIN`` is
    ``-1`` iff any stage is unavailable for recovery and ``0`` iff any stage holds pages due to
    be released.
    """
    n = len(claims)
    int64_max = np.iinfo(np.int64).max
    buf = np.empty(2 * n + (1 if deferred_reclaim is not None else 0), dtype=np.int64)
    for i, (req, plan) in enumerate(claims):
        bad = req.request_id in refused or req.context_current_position > plan[0]
        buf[i] = int64_max if bad else req.context_current_position
        buf[n + i] = 0 if bad else 1
    if deferred_reclaim is not None:
        buf[2 * n] = -1 if not agent_ready else (0 if deferred_reclaim else 1)
    return buf


def _release_pp_seq_slot(scheduler, req) -> None:
    slot = getattr(req, "_k31_pp_reserved_seq_slot", None)
    if slot is not None:
        manager = scheduler._k31_pp_seq_slots
        if manager.get_slot(req.request_id) == slot:
            manager.remove_slot(req.request_id)
        req._k31_pp_reserved_seq_slot = None


def _available_pp_seq_slots(manager, compute):
    # The attention-DP padding row may need a slot on an otherwise idle
    # column. Include this forward's still-unassigned rows before lookahead.
    needed = sum(manager.get_slot(req.request_id) is None for req in compute)
    return max(0, len(manager.free_slots) - needed - 1)


def _reserve_pp_seq_slots(scheduler, compute, claims, refused, leader_slots=None):
    manager = getattr(scheduler, "_k31_pp_seq_slots", None)
    if manager is None:
        return refused
    remaining = _available_pp_seq_slots(manager, compute)
    refused = set(refused)
    for req, plan in claims:
        rid = req.request_id
        if rid in refused or req.context_current_position != plan[0]:
            continue
        slot = manager.get_slot(rid)
        wanted = leader_slots.get(rid) if leader_slots is not None else None
        if leader_slots is not None and (wanted is None or (slot is not None and slot != wanted)):
            refused.add(rid)
            continue
        if slot is not None:
            continue
        if remaining == 0 or (wanted is not None and wanted not in manager.free_slots):
            refused.add(rid)
            continue
        if wanted is None:
            slot = manager.add_slot(rid)
        else:
            # PP relays the last stage's sampler tensors indexed by sequence slot.
            # A follower's free-set order can differ after a local refusal.
            manager.free_slots.remove(wanted)
            slot = wanted
            manager.slot_mapping[rid] = slot
        req._k31_pp_reserved_seq_slot = slot
        remaining -= 1
    return refused


def _release_pp_claim(scheduler, req) -> None:
    """Undo a provisionally reserved PP context chunk without discarding committed history."""
    if getattr(req, "is_first_context_chunk", True):
        scheduler.release_context_admission(req)
        return
    grew = getattr(req, "_k31_pp_grew_managers", None)
    req._k31_pp_grew_managers = None
    if grew is None:
        return
    for attr in grew:
        mgr = getattr(scheduler, attr, None)
        if mgr is not None and hasattr(mgr, "revert_unexecuted_context_chunk"):
            mgr.revert_unexecuted_context_chunk(req)


def _record_pp_continuation_growth(scheduler, req) -> None:
    """Record which KV managers grew *req* for a provisional continuation claim."""
    grew: list[str] = []
    for attr, cap_attr in (
        ("kv_cache_manager", "py_ctx_pre_resize_cap"),
        ("draft_kv_cache_manager", "py_draft_ctx_pre_resize_cap"),
    ):
        if getattr(scheduler, attr, None) is not None and getattr(req, cap_attr, None) is not None:
            grew.append(attr)
    req._k31_pp_grew_managers = tuple(grew)


def _clear_pp_continuation_pre_resize_caps(req) -> None:
    for cap_attr in ("py_ctx_pre_resize_cap", "py_draft_ctx_pre_resize_cap"):
        if hasattr(req, cap_attr):
            setattr(req, cap_attr, None)
    req._k31_pp_grew_managers = None


def _settle_pp_claim(scheduler, req, plan, common: int, *, refused: bool = False) -> bool:
    """Keep the native reservation only after every stage confirmed this exact start."""
    counts = getattr(scheduler, "_k31_pp_admit_counts", None)
    if counts is None:
        counts = scheduler._k31_pp_admit_counts = Counter()
    if not refused and common == plan[0]:
        counts["ok"] += 1
        req._k31_pp_reuse_cap = None
        req._k31_pp_recompute_prefix = False
        req._k31_pp_grew_managers = None
        return True
    _release_pp_seq_slot(scheduler, req)
    _release_pp_claim(scheduler, req)
    if not getattr(req, "is_first_context_chunk", True):
        counts["refuse"] += 1
        return False
    req._k31_pp_recompute_prefix = common == 0
    if common > 0 and (not refused or common < plan[0]):
        req._k31_pp_reuse_cap = common
        counts["cap"] += 1
    elif common == 0:
        req._k31_pp_reuse_cap = None
        counts["recomp"] += 1
    else:
        # Keep any previously certified positive ceiling. A refused allocation
        # gives no evidence about the depth this rank can match on a retry.
        counts["refuse"] += 1
    return False


def _finish_pp_admissions(
    scheduler,
    scheduled_ids=(),
    *,
    wait_all: bool = False,
    record_rejected: bool = False,
) -> int:
    """Publish completed, pinned first chunks and roll back refused admissions.

    Returns the number of pending claims that were released (rolled back or exited
    ``CONTEXT_INIT``) during this call. When ``record_rejected`` is True (Stage 0 only),
    released claim IDs are recorded on ``scheduler._k31_pp_recently_rejected_ids`` so the
    next serialized schedule tells followers to settle those already-completed reductions
    before allocating continuations on their freed pages.
    """
    pending = getattr(scheduler, "_k31_pp_votes", ())
    if not pending:
        return 0
    int64_max = int(np.iinfo(np.int64).max)
    remaining = []
    released_count = 0
    for vote, positions, claims in pending:
        if not vote.Test():
            # Stage 0 can re-offer a failed request, execute an agreed one, or reuse a
            # page freed by a rejected claim only after that reduction completed.
            if wait_all or any(req.request_id in scheduled_ids for req, _ in claims):
                vote.Wait()
            else:
                remaining.append((vote, positions, claims))
                continue
        n = len(claims)
        has_flags = len(positions) in (2 * n, 2 * n + 1)
        tail_flag = int(positions[2 * n]) if len(positions) == 2 * n + 1 else 1
        any_agent_unready = tail_flag < 0
        any_deferred = tail_flag <= 0
        vote_had_ok = False
        vote_had_refused = False
        for idx, (req, plan) in enumerate(claims):
            req._k31_pp_pending = False
            if not req.is_context_init_state:
                _release_pp_seq_slot(scheduler, req)
                released_count += 1
                if record_rejected:
                    rejected = getattr(scheduler, "_k31_pp_recently_rejected_ids", None)
                    if rejected is None:
                        rejected = scheduler._k31_pp_recently_rejected_ids = set()
                    rejected.add(int(req.request_id))
                continue
            if any_agent_unready:
                _release_pp_seq_slot(scheduler, req)
                _release_pp_claim(scheduler, req)
                released_count += 1
                if record_rejected:
                    rejected = getattr(scheduler, "_k31_pp_recently_rejected_ids", None)
                    if rejected is None:
                        rejected = scheduler._k31_pp_recently_rejected_ids = set()
                    rejected.add(int(req.request_id))
                continue
            raw_common = int(positions[idx])
            if has_flags:
                any_refused = int(positions[n + idx]) == 0
                common = -1 if raw_common == int64_max else raw_common
            else:
                any_refused = raw_common < 0
                common = raw_common
            if _settle_pp_claim(scheduler, req, plan, common, refused=any_refused):
                req._k31_pp_reserved_chunk = plan
                vote_had_ok = True
            else:
                released_count += 1
                if record_rejected:
                    rejected = getattr(scheduler, "_k31_pp_recently_rejected_ids", None)
                    if rejected is None:
                        rejected = scheduler._k31_pp_recently_rejected_ids = set()
                    rejected.add(int(req.request_id))
                if any_refused or not getattr(req, "is_first_context_chunk", True):
                    vote_had_refused = True
        if vote_had_ok or any_deferred:
            if hasattr(scheduler, "_stalled_schedules"):
                scheduler._stalled_schedules = 0
            scheduler._k31_pp_refusal_stalls = 0
        elif vote_had_refused:
            scheduler._k31_pp_refusal_stalls = getattr(scheduler, "_k31_pp_refusal_stalls", 0) + 1
    scheduler._k31_pp_votes = remaining
    return released_count


def _queue_pp_admissions(scheduler, batch, dist) -> None:
    """Reserve new first chunks on every stage while other chunks keep executing."""
    new_ids = set(getattr(batch, "_k31_reused_ctx", ()))
    if not new_ids:
        return
    from mpi4py import MPI

    chunks = batch._k31_ctx_chunks
    requests = batch.context_requests
    proposals = getattr(batch, "_k31_pp_proposals", ())
    by_id = {req.request_id: req for req in (*requests, *proposals)}
    claims = [(by_id[rid], chunks[rid]) for rid in batch._k31_reused_ctx]
    refused = getattr(batch, "_k31_admission_refused", ())
    compute = requests if proposals else [req for req in requests if req.request_id not in new_ids]
    if getattr(scheduler, "_k31_pp_seq_slots", None) is not None:
        refused = _reserve_pp_seq_slots(
            scheduler, compute, claims, refused, batch._k31_pp_claim_slots
        )
    for req, plan in claims:
        if (
            not getattr(req, "is_first_context_chunk", True)
            and req.request_id not in refused
            and req.context_current_position == plan[0]
            and getattr(req, "_k31_pp_grew_managers", None) is None
        ):
            _record_pp_continuation_growth(scheduler, req)
    positions = _pp_claim_positions(
        claims,
        refused,
        deferred_reclaim=_local_deferred_reclaim(scheduler),
        agent_ready=_local_agent_ready(scheduler),
    )
    vote = dist.pp_comm.Iallreduce(MPI.IN_PLACE, positions, op=MPI.MIN)
    if not hasattr(scheduler, "_k31_pp_votes"):
        scheduler._k31_pp_votes = []
    # Keep the host buffer alive through MPI completion, including idle schedule passes.
    scheduler._k31_pp_votes.append((vote, positions, claims))
    for req, _ in claims:
        req._k31_pp_pending = True
    if not proposals:
        batch.reset_context_requests([req for req in requests if req.request_id not in new_ids])


def _agree_pp_context_reuse(scheduler, batch, dist, *, reuse_ids=None) -> None:
    """Release an unagreed context claim everywhere if any stage could not allocate it."""
    if reuse_ids is None:
        reuse_ids = getattr(batch, "_k31_reused_ctx", ())
    if not reuse_ids:
        if batch.context_requests or batch.encoder_requests or batch.generation_requests:
            scheduler._k31_pp_sync_refusals = 0
        return
    chunks = batch._k31_ctx_chunks
    requests = batch.context_requests
    refused = getattr(batch, "_k31_admission_refused", ())
    reuse_set = set(reuse_ids)
    misses = [
        req.request_id
        for req in requests
        if req.request_id in reuse_set
        and (req.request_id in refused or req.context_current_position != chunks[req.request_id][0])
    ]
    local_ready = _local_agent_ready(scheduler)
    local_deferred = _local_deferred_reclaim(scheduler) or not local_ready
    # One fixed-size reduction per group of context claims. Each position
    # in the buffer is identified by the Stage-0 schedule on every rank; the
    # trailing flag agrees across PP stages on whether any stage has deferred
    # reclaim or a fenced recovery agent so `_k31_pp_sync_refusals`,
    # `batch.failed_requests`, and context admission stay identical on every PP stage.
    comm = getattr(dist, "pp_comm", None)
    any_agent_unready = False
    if comm is None:
        all_misses = dist.pp_allgather(misses)
        retry = {rid for ids in all_misses for rid in ids}
        any_deferred = None
    else:
        from mpi4py import MPI

        buf = np.empty(len(reuse_ids) + 1, dtype=np.uint8)
        for i, rid in enumerate(reuse_ids):
            buf[i] = 1 if (not local_ready or rid in misses) else 0
        buf[-1] = 2 if not local_ready else (1 if local_deferred else 0)
        comm.Allreduce(MPI.IN_PLACE, buf, op=MPI.MAX)
        any_agent_unready = int(buf[-1]) >= 2
        retry = {rid for rid, failed in zip(reuse_ids, buf[:-1]) if failed}
        any_deferred = int(buf[-1]) >= 1
    if retry:
        rejected_reqs = [req for req in requests if req.request_id in retry]
        for req in rejected_reqs:
            _release_pp_claim(scheduler, req)
            if not any_agent_unready and getattr(req, "is_first_context_chunk", True):
                req._k31_pp_recompute_prefix = chunks[req.request_id][0] > 0
        kept_ctx = [req for req in requests if req.request_id not in retry]
        for req in kept_ctx:
            if req.request_id in reuse_set:
                req._k31_pp_grew_managers = None
        batch.reset_context_requests(kept_ctx)
        logger.warning(
            "Recomputing PP context prefixes missing from a stage for requests %s", retry
        )
        whole_batch_rejected = not (kept_ctx or batch.encoder_requests or batch.generation_requests)
        if not whole_batch_rejected and getattr(batch, "_k31_async_claims", False):
            # In fallback mode, unagreed async first claims sitting in `kept_ctx` will be
            # stripped immediately by `_queue_pp_admissions`, so they are not real forward work.
            async_pending = set(getattr(batch, "_k31_reused_ctx", ()))
            real_kept = [req for req in kept_ctx if req.request_id not in async_pending]
            whole_batch_rejected = not (
                real_kept or batch.encoder_requests or batch.generation_requests
            )
        if whole_batch_rejected and any_deferred is None:
            any_deferred = any(bool(v) for v in dist.pp_allgather(local_deferred))
        if whole_batch_rejected and not any_deferred:
            sync_stalls = getattr(scheduler, "_k31_pp_sync_refusals", 0) + 1
            limit = int(getattr(scheduler, "_DEADLOCK_STALL_ITERS", 1000) or 1000)
            if sync_stalls >= limit and rejected_reqs:
                scheduler._k31_pp_sync_refusals = 0
                nominee = rejected_reqs[-1]
                if nominee not in batch.failed_requests:
                    batch.failed_requests.append(nominee)
            else:
                scheduler._k31_pp_sync_refusals = sync_stalls
        else:
            scheduler._k31_pp_sync_refusals = 0
            if not whole_batch_rejected:
                if hasattr(scheduler, "_stalled_schedules"):
                    scheduler._stalled_schedules = 0
                scheduler._k31_pp_refusal_stalls = 0
    else:
        for req in requests:
            if req.request_id in reuse_set:
                req._k31_pp_grew_managers = None
        scheduler._k31_pp_sync_refusals = 0
        if hasattr(scheduler, "_stalled_schedules"):
            scheduler._stalled_schedules = 0
        scheduler._k31_pp_refusal_stalls = 0


def _is_pp_first_claim(req) -> bool:
    return (
        req.is_first_context_chunk
        and not getattr(req, "_k31_pp_reserved_chunk", None)
        and not req.py_served_prefix_end
        and not req.is_dummy_request
    )


def _is_pp_continuation_claim(req) -> bool:
    return (
        req.is_context_init_state
        and not req.is_first_context_chunk
        and not getattr(req, "_k31_pp_reserved_chunk", None)
        and not req.is_dummy_request
    )


def _is_pp_context_claim(req) -> bool:
    return _is_pp_first_claim(req) or _is_pp_continuation_claim(req)


def _schedule_pp_fallback(scheduler, requests, inflight, schedule):
    """Run native ``schedule`` when lookahead is inactive while accounting for async PP refusals.

    Under non-chunked (or PEFT / cross-KV / mixed-gen) scheduling with asynchronous PP admission,
    ``schedule`` counts fresh first-chunk requests as provisional progress (resetting
    ``_stalled_schedules = 0``) right before ``_queue_pp_admissions`` strips them from the forward.
    Preserve ``prev_stalled`` and advance ``_detect_deadlock`` at most once per pass for settled,
    non-deferred follower refusals when no real (non-fresh) forward work is dispatched.
    """
    prev_stalled = getattr(scheduler, "_stalled_schedules", 0)
    refusal_stalls = getattr(scheduler, "_k31_pp_refusal_stalls", 0)
    has_pending_votes = bool(getattr(scheduler, "_k31_pp_votes", ()))
    # While a pending PP vote temporarily holds Stage-0 capacity, prevent the inner
    # scheduler from falsely failing another waiting request against `prev_stalled`.
    if has_pending_votes and hasattr(scheduler, "_stalled_schedules"):
        scheduler._stalled_schedules = 0
    for req in requests:
        if req.request_id not in inflight and _is_pp_continuation_claim(req):
            _clear_pp_continuation_pre_resize_caps(req)
    out = schedule(scheduler, requests, inflight)
    for req in out.context_requests:
        if _is_pp_continuation_claim(req):
            _record_pp_continuation_growth(scheduler, req)
    real_ctx = [req for req in out.context_requests if not _is_pp_context_claim(req)]
    real_forward = bool(
        out.encoder_requests
        or real_ctx
        or out.generation_requests
        or getattr(out, "fitting_disagg_gen_init_requests", ())
    )
    if real_forward:
        if hasattr(scheduler, "_stalled_schedules"):
            scheduler._stalled_schedules = 0
        scheduler._k31_pp_refusal_stalls = 0
        return out
    if out.failed_requests:
        scheduler._k31_pp_refusal_stalls = 0
        return out
    cur_stalled = getattr(scheduler, "_stalled_schedules", None)
    inner_cleared = cur_stalled == 0
    inner_added = (
        0
        if has_pending_votes
        else (
            max(0, int(cur_stalled) - int(prev_stalled))
            if isinstance(cur_stalled, int) and not inner_cleared
            else 0
        )
    )
    provisional_claims = [req for req in out.context_requests if _is_pp_context_claim(req)]
    if has_pending_votes or (inner_cleared and (provisional_claims or refusal_stalls > 0)):
        scheduler._stalled_schedules = prev_stalled
    if refusal_stalls > 0:
        scheduler._k31_pp_refusal_stalls = 0
    if inner_added == 0 and refusal_stalls > 0 and hasattr(scheduler, "_detect_deadlock"):
        pending_ctx = [
            req for req in requests if req.is_context_init_state and req.request_id not in inflight
        ]
        scheduler._detect_deadlock(requests, inflight, pending_ctx, set(), False)
        failed = getattr(scheduler, "_failed_requests", None)
        if failed and out.failed_requests is not failed:
            out.failed_requests.extend(failed)
    if out.failed_requests and provisional_claims:
        failed_ids = {req.request_id for req in out.failed_requests}
        kept = []
        for req in out.context_requests:
            if req.request_id in failed_ids and _is_pp_context_claim(req):
                if getattr(req, "is_first_context_chunk", True):
                    if hasattr(scheduler, "release_context_admission"):
                        scheduler.release_context_admission(req)
                else:
                    _release_pp_claim(scheduler, req)
            else:
                kept.append(req)
        out.context_requests[:] = kept
        if hasattr(out, "_replace") and hasattr(out, "num_fitting_requests"):
            out = out._replace(num_fitting_requests=len(kept))
    return out


def _bound_pp_prefix_search(planner, scheduler=None) -> None:
    """Optimize PrefixWaitPlanner for PP>1 context serving.

    1. Binary-search the longest present chained digest before reverse scan.
    2. Keep an owner visible in ``_owners`` until its KV cache actually commits
       its blocks (or finishes history / leaves ``kv_cache_map`` / finishes under
       ``VIRTUAL_STOP``), closing the PP>1 ``pp_size``-iteration gap between
       scheduling the last chunk and committing it in ``update_context_resources``.
    3. Recognize already-planned uncommitted snapshot points on in-flight PP
       owners when ``request_prefix_snapshot`` returns ``False`` solely because
       the owner's chunk was already allocated, and always run a fresh
       ``probe_context_reuse`` inside ``_owner_to_wait_for`` so waiters never
       observe stale TTL-cached depths.
    4. Skip full-prompt Python ``blake2b`` fingerprinting for warm returning
       requests whose positively probed uncached suffix is smaller than
       ``_min_gain_tokens``, and slice via ``memoryview`` without per-unit
       ``.tobytes()`` copies.
    """
    import hashlib

    find_owner = planner._owner_to_wait_for
    orig_is_candidate = planner._is_candidate
    orig_drop_finished = planner._drop_finished_owners

    @wraps(orig_is_candidate)
    def is_candidate(req):
        if not orig_is_candidate(req):
            return False
        if scheduler is not None:
            probes = getattr(scheduler, "_reuse_probes", None)
            if probes is not None:
                reusable = probes.get(req.py_request_id)
                if (
                    reusable is not None
                    and reusable > 0
                    and req.prompt_len - 1 - reusable < planner._min_gain_tokens
                ):
                    return False
        return True

    def fingerprints_of(req):
        request_id = req.py_request_id
        cached = planner._fingerprints.get(request_id)
        if cached is not None:
            return cached
        tokens = req.get_tokens_view(0)
        unit = planner._unit_tokens
        num_units = max(len(tokens) - 1, 0) // unit
        if num_units == 0:
            planner._fingerprints[request_id] = []
            return []
        array = np.asarray(tokens[: num_units * unit], dtype=np.int32)
        view = memoryview(array).cast("B")
        unit_bytes = unit * array.itemsize
        scope = repr((req.lora_task_id, req.cache_salt)).encode()
        digest = hashlib.blake2b(scope, digest_size=16).digest()
        fingerprints = []
        blake2b = hashlib.blake2b
        for offset in range(0, num_units * unit_bytes, unit_bytes):
            h = blake2b(digest, digest_size=16)
            h.update(view[offset : offset + unit_bytes])
            digest = h.digest()
            fingerprints.append(digest)
        planner._fingerprints[request_id] = fingerprints
        return fingerprints

    @wraps(orig_drop_finished)
    def drop_finished():
        kv_cache_map = planner._kv_cache_manager.kv_cache_map
        finished = []
        for request_id, owner in list(planner._owners.items()):
            kv = kv_cache_map.get(request_id)
            if kv is None or getattr(owner, "is_finished", False):
                finished.append(request_id)
                continue
            if owner.context_remaining_length == 0:
                prompt_len = int(getattr(owner, "prompt_len", 0) or 0)
                block = max(1, int(getattr(kv, "tokens_per_block", 64) or 64))
                floor_len = (prompt_len // block) * block
                committed = int(getattr(kv, "num_committed_tokens", 0) or 0)
                history_len = int(getattr(kv, "history_length", 0) or 0)
                if (
                    committed >= floor_len
                    or (prompt_len > 0 and history_len >= prompt_len)
                    or not getattr(kv, "is_active", True)
                ):
                    finished.append(request_id)
        for request_id in finished:
            planner._owners.pop(request_id, None)
            for digest in planner._fingerprints.pop(request_id, ()):
                owner_ids = planner._owners_by_digest.get(digest)
                if owner_ids is not None:
                    owner_ids.discard(request_id)
                    if not owner_ids:
                        planner._owners_by_digest.pop(digest, None)

    @wraps(find_owner)
    def find(req, fingerprints, pass_owners):
        live = planner._owners_by_digest
        if not fingerprints or (fingerprints[0] not in live and fingerprints[0] not in pass_owners):
            return None
        if fingerprints[-1] not in live and fingerprints[-1] not in pass_owners:
            # Both owner maps contain every preceding unit of each stored prefix.
            lo, hi = 1, len(fingerprints) - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if fingerprints[mid] in live or fingerprints[mid] in pass_owners:
                    lo = mid + 1
                else:
                    hi = mid
            fingerprints = fingerprints[:lo]
        mgr = planner._kv_cache_manager
        orig_probe = mgr.probe_context_reuse
        orig_req_snap = mgr.request_prefix_snapshot
        fresh_reusable = [0]

        def _capture_fresh_probe(target):
            val = orig_probe(target)
            if target.py_request_id == req.py_request_id:
                fresh_reusable[0] = int(val or 0)
            return val

        def _pp_request_prefix_snapshot(owner, shared):
            if orig_req_snap(owner, shared):
                return True
            kv = mgr.kv_cache_map.get(owner.py_request_id)
            if (
                kv is None
                or not getattr(kv, "is_active", True)
                or getattr(owner, "is_finished", False)
            ):
                return False
            prompt_len = int(getattr(owner, "prompt_len", 0) or 0)
            history_len = int(getattr(kv, "history_length", 0) or 0)
            if prompt_len > 0 and history_len >= prompt_len:
                return False
            block = max(1, int(getattr(mgr, "tokens_per_block", 64) or 64))
            align = max(1, int(getattr(mgr, "_kda_prefill_reuse_alignment", 1) or 1))
            point = (int(shared) // block) * block
            if point <= 0:
                return False
            pts = set(_pp_snapshot_points(owner))
            waiter_pts = (getattr(mgr, "_waiter_snapshot_points", None) or {}).get(
                owner.py_request_id
            )
            if waiter_pts:
                pts.update(waiter_pts)
            floor_len = (prompt_len // block) * block
            if floor_len > 0:
                pts.add(floor_len)
            committed = int(getattr(kv, "num_committed_tokens", 0) or 0)
            reusable_val = fresh_reusable[0]
            limit = mgr.context_reuse_claim_limit(req)
            if limit is not None:
                reusable_val = min(reusable_val, limit)
            return any(
                p % align == 0
                and committed < p <= point
                and p - reusable_val >= planner._min_gain_tokens
                for p in pts
            )

        mgr.probe_context_reuse = _capture_fresh_probe
        mgr.request_prefix_snapshot = _pp_request_prefix_snapshot
        try:
            return find_owner(req, fingerprints, pass_owners)
        finally:
            mgr.probe_context_reuse = orig_probe
            mgr.request_prefix_snapshot = orig_req_snap

    planner._is_candidate = is_candidate
    planner._fingerprints_of = fingerprints_of
    planner._drop_finished_owners = drop_finished
    planner._owner_to_wait_for = find


_PP_RETRY_PASS_ATTRS = (
    "_sched_iter",
    "_oop_gate_iter",
    "_ctx_srpt_pass",
    "_ctx_demote_skips",
    "_ctx_demote_released",
    "_transfer_held_requests",
    "_stalled_schedules",
)


def _snapshot_pp_retry_pass_state(scheduler) -> dict[str, object]:
    """Capture per-pass counters that ``schedule_request`` advances before a same-pass retry.

    The retry intentionally preserves KV growth, suspensions, and prepared context pairs from the
    first call while avoiding double-aging pass counters (``_sched_iter``, ``_oop_gate_iter``,
    ``_ctx_srpt_pass``, ``_ctx_demote_skips``, ``_ctx_demote_released``,
    ``_transfer_held_requests``, ``_stalled_schedules``).
    """
    state: dict[str, object] = {}
    for name in _PP_RETRY_PASS_ATTRS:
        if hasattr(scheduler, name):
            val = getattr(scheduler, name)
            if name == "_transfer_held_requests" and val is not None:
                state[name] = list(val)
            elif name == "_ctx_demote_released" and val is not None:
                state[name] = set(val)
            else:
                state[name] = val
    return state


def _restore_pp_retry_pass_state(scheduler, snapshot: dict[str, object]) -> None:
    for name, val in snapshot.items():
        setattr(scheduler, name, val)


def _schedule_pp_context(scheduler, requests, inflight, schedule, proposals):
    """Schedule the forward and reserve a separate budget of next-step admissions."""
    from tensorrt_llm._torch.pyexecutor.llm_request import get_draft_token_length
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import BudgetTracker, ScheduleAction

    current, fresh = [], []
    continuations = []
    for req in requests:
        if req.is_context_init_state and req.request_id not in inflight:
            if _is_pp_first_claim(req):
                fresh.append(req)
                continue
            if _is_pp_continuation_claim(req):
                continuations.append(req)
                continue
        if req.request_id not in inflight and not req.is_context_init_state:
            if scheduler.is_request_in_schedulable_state(req) or getattr(
                req, "is_disagg_generation_init_state", False
            ):
                return _schedule_pp_fallback(scheduler, requests, inflight, schedule)
        current.append(req)
    pending_claims = continuations + fresh
    if not pending_claims:
        prev_stalled = getattr(scheduler, "_stalled_schedules", 0)
        has_pending_votes = bool(getattr(scheduler, "_k31_pp_votes", ()))
        out = schedule(scheduler, current, inflight)
        if (
            has_pending_votes
            and not out.failed_requests
            and not (out.encoder_requests or out.context_requests or out.generation_requests)
            and getattr(scheduler, "_stalled_schedules", None) == 0
        ):
            scheduler._stalled_schedules = prev_stalled
        return out

    # plan() replaces its waiter set. Only unadmitted requests need a new
    # prefix-wait decision. A certified chunk already owns its pages.
    prev_stalled = getattr(scheduler, "_stalled_schedules", 0)
    planner = scheduler._prefix_wait_planner
    scheduler._prefix_wait_planner = None
    has_current_schedulable = any(
        req.request_id not in inflight and req.is_context_init_state for req in current
    )
    direct_continuations_attempted = False
    try:
        if continuations and not has_current_schedulable:
            # Avoid an empty-forward bubble (and ADP fleet veto) when unreserved continuations
            # are the only runnable work: schedule them directly with full native Stage-0
            # preemption, then agree follower allocation synchronously before forward.
            direct_continuations_attempted = True
            for req in continuations:
                _clear_pp_continuation_pre_resize_caps(req)
            fresh_ids = {req.request_id for req in fresh}
            sched_with_cont = [req for req in requests if req.request_id not in fresh_ids]
            actual = schedule(scheduler, sched_with_cont, inflight)
            for req in actual.context_requests:
                if _is_pp_continuation_claim(req):
                    _record_pp_continuation_growth(scheduler, req)
            if actual.encoder_requests or actual.context_requests or actual.generation_requests:
                scheduled_cont_ids = {req.request_id for req in actual.context_requests}
                continuations = [
                    req for req in continuations if req.request_id not in scheduled_cont_ids
                ]
            else:
                continuations = []
            pending_claims = continuations + fresh
        else:
            retry_snapshot = _snapshot_pp_retry_pass_state(scheduler) if continuations else None
            actual = schedule(scheduler, current, inflight)
            if (
                continuations
                and not actual.failed_requests
                and not (
                    actual.encoder_requests or actual.context_requests or actual.generation_requests
                )
            ):
                direct_continuations_attempted = True
                # Restore per-pass aging counters before the same-pass retry while intentionally
                # keeping KV growth, suspensions, and prepared pairs from the first call.
                _restore_pp_retry_pass_state(scheduler, retry_snapshot)
                for req in continuations:
                    _clear_pp_continuation_pre_resize_caps(req)
                fresh_ids = {req.request_id for req in fresh}
                sched_with_cont = [req for req in requests if req.request_id not in fresh_ids]
                actual = schedule(scheduler, sched_with_cont, inflight)
                for req in actual.context_requests:
                    if _is_pp_continuation_claim(req):
                        _record_pp_continuation_growth(scheduler, req)
                if actual.encoder_requests or actual.context_requests or actual.generation_requests:
                    scheduled_cont_ids = {req.request_id for req in actual.context_requests}
                    continuations = [
                        req for req in continuations if req.request_id not in scheduled_cont_ids
                    ]
                else:
                    continuations = []
                pending_claims = continuations + fresh
    finally:
        scheduler._prefix_wait_planner = planner

    if (
        getattr(actual, "fitting_disagg_gen_init_requests", ())
        or actual.generation_requests
        or actual.encoder_requests
    ):
        # A mixed batch disables PP context agreement in `from_scheduler_result`, so skip
        # lookahead proposals here to avoid allocating provisional KV growth without a vote.
        return actual
    if not pending_claims:
        if actual.encoder_requests or actual.context_requests or actual.generation_requests:
            if hasattr(scheduler, "_stalled_schedules"):
                scheduler._stalled_schedules = 0
            scheduler._k31_pp_refusal_stalls = 0
        elif actual.failed_requests:
            scheduler._k31_pp_refusal_stalls = 0
        elif (
            direct_continuations_attempted
            and bool(getattr(scheduler, "_k31_pp_votes", ()))
            and getattr(scheduler, "_stalled_schedules", None) == 0
        ):
            scheduler._stalled_schedules = prev_stalled
        return actual

    selected = {req.request_id for req in actual.context_requests}
    held = [
        (req, plan)
        for _, _, claims in getattr(scheduler, "_k31_pp_votes", ())
        for req, plan in claims
    ]
    held.extend(
        (req, req._k31_pp_reserved_chunk)
        for req in current
        if getattr(req, "_k31_pp_reserved_chunk", None) and req.request_id not in selected
    )
    has_held_claims = bool(held)

    def _finalize_stall():
        forward_progress = bool(
            actual.encoder_requests or actual.context_requests or actual.generation_requests
        )
        if forward_progress:
            if hasattr(scheduler, "_stalled_schedules"):
                scheduler._stalled_schedules = 0
            scheduler._k31_pp_refusal_stalls = 0
            return actual
        # Only executed forward work (or a confirmed PP admission vote in
        # `_finish_pp_admissions`) resets `_stalled_schedules`. Restore
        # `prev_stalled` if the inner `schedule` call saw zero candidates in
        # `current` and cleared `_stalled_schedules` to 0:
        # - When no proposal was made (leader-local refusal), advance deadlock
        #   detection once for this stalled pass.
        # - When a previous proposal was refused by a downstream PP follower,
        #   advance deadlock detection for that settled refusal before letting
        #   Stage 0 re-propose the same request indefinitely.
        # - When a fresh proposal was just made with no prior downstream refusal,
        #   preserve `prev_stalled` without advancing it yet so a request that
        #   recovers on pass `_DEADLOCK_STALL_ITERS` is not prematurely failed.
        refusal_stalls = getattr(scheduler, "_k31_pp_refusal_stalls", 0)
        cur_stalled = getattr(scheduler, "_stalled_schedules", None)
        inner_cleared = cur_stalled == 0
        inner_added = (
            max(0, int(cur_stalled) - int(prev_stalled))
            if isinstance(cur_stalled, int) and not inner_cleared
            else 0
        )
        if actual.failed_requests:
            # Inner scheduler already nominated a terminal failure and reset `_stalled_schedules`.
            scheduler._k31_pp_refusal_stalls = 0
        else:
            if inner_cleared:
                scheduler._stalled_schedules = prev_stalled
            if refusal_stalls > 0:
                scheduler._k31_pp_refusal_stalls = 0
            # Advance deadlock detection at most once per scheduling pass: if the inner
            # scheduler already ticked for a blocked continuation (`inner_added > 0`),
            # do not double-count settled refusals on the same pass.
            need_tick = inner_added == 0 and (
                refusal_stalls > 0 or (not proposals and inner_cleared and not has_held_claims)
            )
            if need_tick and hasattr(scheduler, "_detect_deadlock"):
                scheduler._detect_deadlock(requests, inflight, pending_claims, set(), False)
                failed = getattr(scheduler, "_failed_requests", None)
                if failed and actual.failed_requests is not failed:
                    actual.failed_requests.extend(failed)
        if actual.failed_requests and proposals:
            failed_ids = {req.request_id for req in actual.failed_requests}
            kept = []
            for req in proposals:
                if req.request_id in failed_ids:
                    if getattr(req, "is_first_context_chunk", True):
                        if hasattr(scheduler, "release_context_admission"):
                            scheduler.release_context_admission(req)
                    else:
                        _release_pp_claim(scheduler, req)
                else:
                    kept.append(req)
            proposals[:] = kept
        return actual

    # The leader may run several logical microbatches ahead of the last stage.
    # Each pass proposes at most one forward budget. Bound all outstanding
    # chunks by the PP depth and the scheduler's request-slot limit.
    tokens = scheduler.max_num_tokens
    held_tokens = sum(
        plan[1] + (get_draft_token_length(req) if req.is_last_context_chunk else 0)
        for req, plan in held
    )
    lookahead_tokens = min(
        tokens, tokens * scheduler.kv_cache_manager.mapping.pp_size - held_tokens
    )
    slots = scheduler.max_num_requests - len(held)
    seq_slots = getattr(scheduler, "_k31_pp_seq_slots", None)
    fresh_seq_slots = (
        _available_pp_seq_slots(seq_slots, actual.context_requests)
        if seq_slots is not None
        else None
    )
    mapper = getattr(scheduler.kv_cache_manager, "index_mapper", None)
    if mapper is not None:
        free = mapper.num_free_slots()
        if free < slots:
            caches = scheduler.kv_cache_manager.kv_cache_map
            slots = min(slots, free + sum(req.py_request_id in caches for req in pending_claims))
    if slots <= 0 or lookahead_tokens <= 0:
        return _finalize_stall()
    budget = BudgetTracker(lookahead_tokens, slots)
    if scheduler._ctx_shortest_first:
        fresh = scheduler._order_ctx_shortest_first(fresh)
    if scheduler._ctx_starvation_iterations is None:
        others, starved = fresh, []
    else:
        others, starved = scheduler._split_starved_ctx(fresh)
    waits = planner.plan(others + starved) if planner is not None else {}
    if waits:
        scheduler.kv_cache_manager.count_prefix_waits(len(waits))
    owners = set()
    shares = scheduler._starved_ctx_shares(starved, budget)
    held = sum(shares)
    budget.hold(held, len(starved))
    lookahead_pass = next(_PP_ONBOARD_PASS_COUNTER)
    for late, group in ((False, continuations + others), (True, starved)):
        if late:
            budget.release(held, len(starved))
        for index, req in enumerate(group):
            cap = None
            if late:
                held -= shares[index]
                cap = budget.remaining_tokens - held
            if budget.requests_full or not scheduler._has_context_chunk_budget(budget):
                break
            if (
                fresh_seq_slots is not None
                and seq_slots.get_slot(req.request_id) is None
                and fresh_seq_slots <= 0
            ):
                continue
            if req.request_id in waits and (
                waits[req.request_id] is None or waits[req.request_id] in owners
            ):
                continue
            if (
                req.is_first_context_chunk
                and proposals
                and scheduler._first_chunk_waits_for_budget(req, budget)
            ):
                continue
            if not req.is_first_context_chunk:
                _clear_pp_continuation_pre_resize_caps(req)
            # Lookahead must never evict work selected for this forward. Native
            # prepare and resize check both the index mapper and actual KV pools.
            # Onboard each lookahead pass on its own side CUDA stream from the
            # manager's ring so L1/L2->L0 transfers overlap with this forward
            # pass without head-of-line blocking already-promoted batches.
            side_token = _PP_ONBOARD_SIDE_STREAM.set(lookahead_pass)
            try:
                action, cost, _ = scheduler._try_schedule_context(
                    req, budget, _no_pp_preemption, cap
                )
            finally:
                _PP_ONBOARD_SIDE_STREAM.reset(side_token)
            if action is ScheduleAction.STOP:
                break
            if action is not ScheduleAction.SCHEDULED:
                continue
            if not req.is_first_context_chunk:
                _record_pp_continuation_growth(scheduler, req)
            if fresh_seq_slots is not None and seq_slots.get_slot(req.request_id) is None:
                fresh_seq_slots -= 1
            proposals.append(req)
            owners.add(req.request_id)
            budget.commit(req, cost, 0)
            if planner is not None:
                planner.add_owner(req)
    return _finalize_stall()


def _no_pp_preemption(req) -> bool:
    return False


def _pp_vote_transfer_errors(coordinator, has_error: bool, merge_timeouts: bool) -> bool:
    timed_out = coordinator.take_pending_timed_out() if merge_timeouts else ()
    flags = int(has_error) | (int(bool(timed_out)) << 1)
    try:
        votes = coordinator._dist.tp_allgather_int64([flags])
    except Exception:
        if timed_out:
            pending = getattr(coordinator, "_pending_timed_out_requests", None)
            if isinstance(pending, list):
                pending[:0] = list(timed_out)
        raise
    if merge_timeouts and (votes & 2).any():
        coordinator.fail_timed_out_synced(timed_out)
        # The timeout handler can itself change the local error state.
        return True
    return bool(votes.any())


def _install_executed_batch_timers(
    executor_cls: type,
    children: dict[str, tuple[type, str]],
    accumulate: Callable[[object, str, float], None],
) -> None:
    """Time calls on this thread inside the active executor's batch handler."""
    active: ContextVar[object | None] = ContextVar("k31_executed_batch", default=None)

    def timed_child(method: Callable, phase: str) -> Callable:
        @wraps(method)
        def timed(*args, **kwargs):
            executor = active.get()
            if executor is None:
                return method(*args, **kwargs)
            token = active.set(None)
            start = _time.perf_counter()
            try:
                return method(*args, **kwargs)
            finally:
                active.reset(token)
                accumulate(executor, phase, (_time.perf_counter() - start) * 1000)

        return timed

    for phase, (owner, name) in children.items():
        setattr(owner, name, timed_child(getattr(owner, name), phase))

    handle = executor_cls._handle_executed_batch

    @wraps(handle)
    def timed_handler(executor, executed_batch):
        token = active.set(executor)
        start = _time.perf_counter()
        try:
            return handle(executor, executed_batch)
        finally:
            active.reset(token)
            accumulate(executor, "hexec", (_time.perf_counter() - start) * 1000)

    executor_cls._handle_executed_batch = timed_handler


def _k31_ctx_reap_bypasses_pp_sync(tx) -> bool:
    """Whether ``_k31_check_context_transfer_status`` may bypass per-iter ``pp_allgather``.

    Bypassing requires:
    - pipeline overlap enabled on a real PP>1, CP=1 attention-DP transceiver with ``_ctx_need_pp_sync``;
    - block reuse enabled (when a KV cache manager is attached), so ``DisaggPPTerminationHandler``
      holds Stage 0's KV pages until every PP stage finishes its send;
    - either native NIXL agent recovery is off, or an isolated ``_k31_pp_health_comm`` pipelined
      ring is installed to keep group-wide ``_ctx_agent_ready`` unanimous across all PP stages.
    """
    m = getattr(tx, "_mapping", None)
    if not (
        _PP_RUNTIME_CFG["pipeline_overlap"]
        and m is not None
        and _has_real_pp(m)
        and getattr(m, "enable_attention_dp", False)
        and getattr(m, "cp_size", 1) == 1
        and getattr(tx, "_ctx_need_pp_sync", False)
    ):
        return False
    kvcm = getattr(tx, "_kv_cache_manager", None)
    if kvcm is not None and not getattr(kvcm, "enable_block_reuse", False):
        return False
    if getattr(tx, "_agent_recovery", False) and (
        not _PP_RUNTIME_CFG["context_role"] or getattr(tx, "_k31_pp_health_comm", None) is None
    ):
        return False
    return True


def _can_reap_context_sends_locally(pp_exec) -> bool:
    """True when follower-side ``reap_context_sends(1)`` can release KV pages without PP/TP sync."""
    if getattr(pp_exec, "_disagg_pp_termination_handler", None) is not None:
        return False
    tx = getattr(pp_exec, "kv_cache_transceiver", None)
    if tx is None:
        return True
    if getattr(tx, "_ctx_need_tp_sync", False):
        return False
    if not getattr(tx, "_ctx_need_pp_sync", False):
        return True
    return _k31_ctx_reap_bypasses_pp_sync(tx)


def _advance_pp_health_ring(tx, local_failed_rids: set[int]) -> tuple[bool, bool]:
    """Advance the pipelined non-blocking PP-wide agent-readiness and failure-signal ring.

    Returns ``(agreed_agent_ready, agreed_no_failure)`` unanimously across all PP stages.
    """
    from mpi4py import MPI

    comm = tx._k31_pp_health_comm
    ring = tx._k31_pp_health_ring
    ring_depth = len(ring)
    step = tx._k31_pp_health_iter
    slot = step % ring_depth
    prev = ring[slot]
    if prev is not None:
        prev_req, prev_buf = prev
        prev_req.Wait()
        ring[slot] = None
        agreed_ready = bool(prev_buf[0])
        agreed_no_fail = bool(prev_buf[1])
    else:
        agreed_ready = True
        agreed_no_fail = True

    recorded = getattr(tx, "_k31_pp_local_failed_rids", None)
    if recorded is None:
        recorded = tx._k31_pp_local_failed_rids = {}
    for rid in local_failed_rids:
        recorded[rid] = step

    local_ready_fn = getattr(tx, "_local_agent_ready", None)
    local_ready = 1 if (local_ready_fn() if callable(local_ready_fn) else True) else 0
    local_no_fail = 0 if (not local_ready or bool(recorded)) else 1
    buf = np.array([local_ready, local_no_fail], dtype=np.int8)
    req = comm.Iallreduce(MPI.IN_PLACE, buf, op=MPI.MIN)
    ring[slot] = (req, buf)
    tx._k31_pp_health_iter = step + 1

    # On the fault path (unanimous across all PP stages), exchange per-ID failure evidence and
    # cancel only requests actually reported as failed by some stage (never cancelling unrelated
    # healthy sends opened after a transient outage recovered).
    if not agreed_ready or not agreed_no_fail:
        dist = getattr(tx, "_dist", None)
        pp_allgather = getattr(dist, "pp_allgather", None)
        union_failed: set[int] = set(recorded)
        if callable(pp_allgather):
            gathered = pp_allgather(sorted(recorded))
            for peer_rids in gathered:
                union_failed.update(peer_rids)
        sessions = getattr(tx, "_send_sessions", None) or {}
        if union_failed and sessions:
            active_failed = union_failed.intersection(sessions)
            if active_failed:
                intents = tx.__dict__.setdefault("_ctx_failure_intents", set())
                intents.update(active_failed)
                cancel_fn = getattr(tx, "_cancel_failed_transfers", None)
                if callable(cancel_fn):
                    cancel_fn(sessions, active_failed)

    # Prune failure IDs only after their ring slot has been delivered to all PP stages.
    if recorded:
        cutoff = step - ring_depth
        for rid in [r for r, rec_step in recorded.items() if rec_step < cutoff]:
            recorded.pop(rid, None)
    return agreed_ready, agreed_no_fail


def _drain_and_free_pp_health_ring(tx) -> None:
    """Wait all pending health-ring requests in FIFO order before freeing the duplicate comm."""
    ring = getattr(tx, "_k31_pp_health_ring", None)
    if ring is not None:
        ring_depth = len(ring)
        start = getattr(tx, "_k31_pp_health_iter", 0) % ring_depth if ring_depth else 0
        for offset in range(ring_depth):
            idx = (start + offset) % ring_depth
            entry = ring[idx]
            if entry is not None:
                req, _buf = entry
                req.Wait()
                ring[idx] = None
        tx._k31_pp_health_ring = None
    comm = getattr(tx, "_k31_pp_health_comm", None)
    if comm is not None:
        tx._k31_pp_health_comm = None
        free_fn = getattr(comm, "Free", None)
        if callable(free_fn):
            free_fn()


def install_pp_disagg_pipeline_overlap_hooks() -> None:
    """Eliminate cross-PP lockstep bubbles in disaggregated context serving (modeling_v2 hook).

    1. ``KvCacheTransceiverV2.check_context_transfer_status`` performs two ``pp_allgather``
       collectives per iteration, forcing all PP stages to lockstep on every step and reducing PP4
       utilization to 25%. Under attention-DP + PP>1 with block reuse enabled, each PP stage reaps
       its own completed NIXL sends locally while ``DisaggPPTerminationHandler`` maintains exact
       cross-PP termination consensus, and a pipelined non-blocking ``Iallreduce`` ring preserves
       PP-wide agent-readiness agreement under direct-UCX recovery.
    2. ``KvCacheTransceiverV2.check_gen_transfer_status`` is polled every iteration even on a pure
       disaggregated context server (``TRTLLM_DISAGG_ROLE=context``) where ``_recv_sessions`` is
       always empty. Short-circuit to an empty ``GenTransferStatus`` while no receive session has
       ever existed and recovery readiness is either inactive or tracked by the health ring.
    3. ``DisaggPPTerminationHandler.terminate_pending_requests`` uses a 1-token ring that
       serializes the pipeline. Pipelining with ``max(8, 2 * pp_size)`` in-flight tokens keeps
       exact cross-PP termination ordering while giving full pipeline slack with zero bubbles.
    4. ``RequestBroadcaster`` uses blocking ``send_object`` along the PP chain and disables
       ``prompts_to_owners`` under ``PP > 1``. Enable PP-aware ``prompts_to_owners`` with
       disjoint even/odd duplicated MPI communicators and pipelined ``isend_object`` headers.
    5. Pipeline Stage-0 ``ADPRouter`` rank states and ``K31ConversationPrefixADPRouter`` prefix
       matches downstream, align 4-stage ``KVCacheManagerV2`` GPU/Host pool capacities by semantic
       role, enforce fail-fast Stage-0 V2 schedule following with reuse-depth capping, synchronize
       in-flight H2D input copies before host page-table mutations, and fast-path error votes.

    Note:
        Enabling overlap installs process-wide environment defaults with ``os.environ.setdefault``
        (including ``TRTLLM_PP_MULTI_STREAM_SAMPLE``, ``TLLM_PP_ASYNC_BROADCAST_SAMPLE_STATE``,
        ``TLLM_PP_MPI_PROGRESS_INTERVAL_US``, ``TLLM_PP_MPI_PROGRESS_POLL_MS``, and
        ``TRTLLM_MLA_Q_QUANT_GRID_USE_Q_LEN``). Subsequent executors created in a reused MPI worker
        process inherit those values while explicit operator environment settings remain
        authoritative.
    """
    # Single-writer draft KV ownership is a correctness invariant under PP>1
    # unified standalone draft KV: every stage hosts the draft lifecycle for
    # aligned prefix reuse, but only the last PP stage populates valid draft KV
    # bytes. Install this sender filter unconditionally even when overlap hooks
    # are disabled (`TRTLLM_K31_PP_PIPELINE_OVERLAP=0`).
    try:
        from tensorrt_llm._torch.disaggregation.native.peer import PeerRegistrar
    except Exception:
        PeerRegistrar = None
    if PeerRegistrar is not None and not getattr(
        PeerRegistrar, "_k31_pp_draft_owner_patched", False
    ):
        orig_should_send_pool = PeerRegistrar.should_send_pool

        def _k31_should_send_pool(
            self,
            peer_overlap,
            peer_rank_info,
            layer_group_id: int,
            pool_idx: int,
        ) -> bool:
            ri = getattr(self, "_ri", None)
            if (
                ri is not None
                and getattr(ri, "pp_size", 1) > 1
                and getattr(ri, "pp_rank", 0) != ri.pp_size - 1
                and getattr(ri, "num_draft_layers", 0) > 0
            ):
                ext = getattr(self, "_self_ext_cache", None)
                pt = getattr(ext, "page_table", None) if ext is not None else None
                if pt is not None and layer_group_id < len(pt.layer_groups):
                    lg = pt.layer_groups[layer_group_id]
                    total_target = sum(getattr(ri, "layer_num_per_pp", ()) or ())
                    if (
                        total_target > 0
                        and lg.local_layers
                        and all(ll.global_layer_id >= total_target for ll in lg.local_layers)
                    ):
                        return False
            return orig_should_send_pool(
                self, peer_overlap, peer_rank_info, layer_group_id, pool_idx
            )

        PeerRegistrar.should_send_pool = _k31_should_send_pool
        PeerRegistrar._k31_pp_draft_owner_patched = True
        logger.info("Kimi K3.1 PP hook: restricted unified draft KV sends to the last PP stage")

    overlap_enabled = os.environ.get("TRTLLM_K31_PP_PIPELINE_OVERLAP", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    _PP_RUNTIME_CFG["pipeline_overlap"] = overlap_enabled
    if not overlap_enabled:
        _PP_RUNTIME_CFG["context_role"] = False
        _PP_RUNTIME_CFG["agree_pp_reuse"] = False
        _PP_RUNTIME_CFG["merge_host"] = False
        return
    # Disable PyExecutor's multi-stream sampling on the last PP stage: `py_executor.py`
    # clones `batch_outputs` on `current_stream` and passes them to `_sample_async` on
    # `sample_stream` without `record_stream(sample_stream)`, causing cross-stream
    # use-after-free (CUDA_ERROR_ILLEGAL_ADDRESS) on Stage pp-1 under full PP4 overlap.
    os.environ.setdefault("TRTLLM_PP_MULTI_STREAM_SAMPLE", "0")
    # Relay PP sample states asynchronously on the dedicated `_broadcast_mpi_comm` background
    # thread so Stage 0 does not block inline in `recv_object` on Stage pp-1's `sample_state`.
    os.environ.setdefault("TLLM_PP_ASYNC_BROADCAST_SAMPLE_STATE", "1")
    # Keep the native C++ MpiProgressThread alive so large UCX rendezvous Isend buffers complete
    # while the main thread blocks in `cuda_event.synchronize()`, and disable the duplicate Python
    # `pp_utils` Iprobe pump so background threads do not contend on UCX's shared `ucp_worker_h`.
    os.environ.setdefault("TLLM_PP_MPI_PROGRESS_INTERVAL_US", "10000")
    os.environ.setdefault("TLLM_PP_MPI_PROGRESS_POLL_MS", "0")
    # In absorption-mode sparse MLA context prefill, launch `quantizeCopyInputToFp8Kernel` over
    # `acc_q_len` Q rows instead of `total_kv_len`.
    os.environ.setdefault("TRTLLM_MLA_Q_QUANT_GRID_USE_Q_LEN", "1")

    try:
        from tensorrt_llm._torch.disaggregation.orchestration.pp_termination import (
            DisaggPPTerminationHandler,
        )
        from tensorrt_llm._torch.disaggregation.transceiver import (
            GenTransferStatus,
            KvCacheTransceiverV2,
        )
        from tensorrt_llm._torch.pyexecutor.request_utils import RequestBroadcaster
    except Exception:
        return

    if not getattr(KvCacheTransceiverV2, "_k31_pp_health_comm_patched", False):
        orig_tx_init = KvCacheTransceiverV2.__init__
        orig_tx_prepare_shutdown = KvCacheTransceiverV2.prepare_shutdown
        orig_tx_shutdown_once = KvCacheTransceiverV2._shutdown_once

        def _k31_tx_init(self, *args, **kwargs):
            orig_tx_init(self, *args, **kwargs)
            self._k31_pp_health_comm = None
            self._k31_pp_health_ring = None
            self._k31_pp_health_iter = 0
            self._k31_pp_teardown_local = False
            self._k31_pp_local_failed_rids = {}
            m = getattr(self, "_mapping", None)
            dist = getattr(self, "_dist", None)
            if not (
                getattr(self, "_agent_recovery", False)
                and m is not None
                and _has_real_pp(m)
                and getattr(m, "enable_attention_dp", False)
                and getattr(m, "cp_size", 1) == 1
                and getattr(self, "_ctx_need_pp_sync", False)
            ):
                return
            kvcm = getattr(self, "_kv_cache_manager", None)
            pp_comm = getattr(dist, "pp_comm", None)
            dup = getattr(pp_comm, "Dup", None)
            pp_allgather = getattr(dist, "pp_allgather", None)
            want_ring = (
                bool(_PP_RUNTIME_CFG["pipeline_overlap"])
                and bool(_PP_RUNTIME_CFG["context_role"])
                and (kvcm is None or bool(getattr(kvcm, "enable_block_reuse", False)))
                and callable(dup)
            )
            if not callable(pp_allgather):
                return
            # Agree eligibility across every PP stage before calling `pp_comm.Dup()` so no rank
            # can enter communicator duplication unilaterally.
            if not all(pp_allgather(want_ring)):
                return
            comm = None
            ring = None
            dup_err = None
            try:
                comm = dup()
                ring = [None] * max(8, 2 * int(m.pp_size))
            except Exception as exc:
                dup_err = exc
            all_ok = all(pp_allgather(comm is not None and ring is not None))
            if all_ok:
                self._k31_pp_health_ring = ring
                self._k31_pp_health_comm = comm
            elif dup_err is not None:
                # Do not call MPI_Comm_free unilaterally on a surviving rank when a peer's
                # Dup() failed (MPI_Comm_free is collective over the communicator).
                logger.warning(
                    "Kimi K3.1 PP4 recovery health ring fallback to native PP sync: %s",
                    dup_err,
                )

        def _k31_tx_prepare_shutdown(self):
            try:
                return orig_tx_prepare_shutdown(self)
            finally:
                lock_fn = getattr(self, "_get_shutdown_lock", None)
                if callable(lock_fn):
                    with lock_fn():
                        _drain_and_free_pp_health_ring(self)
                else:
                    _drain_and_free_pp_health_ring(self)

        def _k31_tx_shutdown_once(self):
            # Runs inside `KvCacheTransceiverV2.shutdown()` with `_get_shutdown_lock()` held.
            try:
                return orig_tx_shutdown_once(self)
            finally:
                _drain_and_free_pp_health_ring(self)

        KvCacheTransceiverV2.__init__ = _k31_tx_init
        KvCacheTransceiverV2.prepare_shutdown = _k31_tx_prepare_shutdown
        KvCacheTransceiverV2._shutdown_once = _k31_tx_shutdown_once
        KvCacheTransceiverV2._k31_pp_health_comm_patched = True

    if not getattr(KvCacheTransceiverV2, "_k31_pp_async_reap_patched", False):
        orig_check = KvCacheTransceiverV2.check_context_transfer_status

        def _k31_check_context_transfer_status(self, at_least_request_num, mark_complete=False):
            if not _k31_ctx_reap_bypasses_pp_sync(self):
                return orig_check(self, at_least_request_num, mark_complete=mark_complete)
            recovery = bool(getattr(self, "_agent_recovery", False))
            teardown_local = bool(getattr(self, "_k31_pp_teardown_local", False))
            had_send = bool(getattr(self, "_ever_had_send_session", False))
            if not had_send:
                # Preserve the native never-sent stale peer-info sweep that clearing
                # `_ctx_need_pp_sync` would otherwise suppress under ADP.
                tw = getattr(self, "_transfer_worker", None)
                sweep = getattr(tw, "sweep_stale_req_infos", None)
                if callable(sweep):
                    sweep()
            prev_ctx_ready = getattr(self, "_ctx_agent_ready", True)
            saved = self._ctx_need_pp_sync
            self._ctx_need_pp_sync = False
            try:
                status = orig_check(self, at_least_request_num, mark_complete=mark_complete)
            finally:
                self._ctx_need_pp_sync = saved
                if recovery:
                    self._ctx_agent_ready = prev_ctx_ready
            if recovery:
                local_failed: set[int] = set(getattr(status, "error_request_ids", ()) or ())
                local_failed.update(getattr(status, "backend_failed_request_ids", ()) or ())
                local_failed.update(getattr(self, "_ctx_failure_intents", ()) or ())
                sessions = getattr(self, "_send_sessions", None) or {}
                if sessions:
                    from tensorrt_llm._torch.disaggregation.transceiver import SessionStatus

                    for rid, session in sessions.items():
                        if getattr(session, "status", None) == SessionStatus.ERROR:
                            local_failed.add(rid)
                if at_least_request_num == 0 and not teardown_local:
                    agreed_ready, _ = _advance_pp_health_ring(self, local_failed)
                    self._ctx_agent_ready = agreed_ready
                    if _PP_RUNTIME_CFG["context_role"] and not getattr(
                        self, "_ever_had_recv_session", False
                    ):
                        self._gen_agent_ready = agreed_ready
                elif local_failed:
                    recorded = self.__dict__.setdefault("_k31_pp_local_failed_rids", {})
                    step = getattr(self, "_k31_pp_health_iter", 0)
                    for rid in local_failed:
                        recorded[rid] = step
            return status

        KvCacheTransceiverV2.check_context_transfer_status = _k31_check_context_transfer_status
        KvCacheTransceiverV2._k31_pp_async_reap_patched = True
        logger.info(
            "Kimi K3.1 PP4 overlap hook: bypassed per-iter pp_allgather in "
            "KvCacheTransceiverV2.check_context_transfer_status (DisaggPPTerminationHandler "
            "owns cross-PP retirement)"
        )

    if not getattr(KvCacheTransceiverV2, "_k31_pp_ctx_gen_poll_skip_patched", False):
        orig_gen_check = KvCacheTransceiverV2.check_gen_transfer_status

        def _k31_check_gen_transfer_status(self, at_least_request_num):
            m = getattr(self, "_mapping", None)
            if (
                _PP_RUNTIME_CFG["pipeline_overlap"]
                and m is not None
                and m.pp_size > 1
                and _PP_RUNTIME_CFG["context_role"]
                and not getattr(self, "_ever_had_recv_session", False)
                and not getattr(self, "_recv_sessions", None)
                and not getattr(self, "_gen_deferred_receives", 0)
                and not getattr(self, "_pending_rank_info_admissions", None)
                and not getattr(self, "_rank_info_start_failures", None)
                and (
                    not getattr(self, "_agent_recovery", False)
                    or getattr(self, "_k31_pp_health_comm", None) is not None
                )
            ):
                return GenTransferStatus([], [], [])
            return orig_gen_check(self, at_least_request_num)

        KvCacheTransceiverV2.check_gen_transfer_status = _k31_check_gen_transfer_status
        KvCacheTransceiverV2._k31_pp_ctx_gen_poll_skip_patched = True
        logger.info(
            "Kimi K3.1 PP4 overlap hook: skipped empty check_gen_transfer_status pp_allgather "
            "on disaggregated context server"
        )

    if not getattr(DisaggPPTerminationHandler, "_k31_pp_pipelined_ring_patched", False):
        orig_terminate_pending = DisaggPPTerminationHandler.terminate_pending_requests

        def _k31_terminate_pending_requests(self):
            if not _PP_RUNTIME_CFG["pipeline_overlap"]:
                return orig_terminate_pending(self)
            ring_depth = max(8, int(self._dist.pp_size) * 2)
            handles = getattr(self, "_k31_send_handles", None)
            if handles is None:
                handles = [None] * ring_depth
                self._k31_send_handles = handles
            slot = self._terminating_iteration % ring_depth
            term_state = None
            if not (self._dist.is_first_pp_rank and self._terminating_iteration < ring_depth):
                term_state = self._dist.recv_object(src=self._dist.prev_pp_rank, tag=self._comm_tag)

            ready_req_map = term_state["ready"] if term_state else {}
            terminate_req_ids = term_state["term"] if term_state else []
            reqs_to_terminate = {
                req_id: self._pending_termination.pop(req_id, None)
                for req_id in terminate_req_ids
                if req_id in self._pending_termination
            }

            if self._dist.is_first_pp_rank:
                ready_req_map = {req_id: 1 for req_id in self._pending_termination}
            else:
                for req_id in ready_req_map.keys():
                    if req_id in self._pending_termination:
                        ready_req_map[req_id] += 1

            if self._dist.is_last_pp_rank:
                new_terminate_req_ids = [
                    req_id
                    for req_id, num_ranks in ready_req_map.items()
                    if num_ranks == self._dist.pp_size
                ]
                new_term_state = {"ready": {}, "term": new_terminate_req_ids}
            else:
                new_term_state = {"ready": ready_req_map, "term": terminate_req_ids}

            # Drain the previous send on this ring slot after recv_object so the peer has
            # already consumed that earlier token even if MPI uses rendezvous mode.
            if handles[slot] is not None:
                handles[slot].wait()
                handles[slot] = None
            handles[slot] = self._dist.isend_object(
                new_term_state, dest=self._dist.next_pp_rank, tag=self._comm_tag
            )
            for req in reqs_to_terminate.values():
                if req:
                    self._terminator_func(req)
            self._terminating_iteration += 1

        DisaggPPTerminationHandler.terminate_pending_requests = _k31_terminate_pending_requests
        DisaggPPTerminationHandler._k31_pp_pipelined_ring_patched = True
        logger.info(
            "Kimi K3.1 PP4 overlap hook: enabled pp_size-token pipelined ring in "
            "DisaggPPTerminationHandler.terminate_pending_requests"
        )

    if not getattr(RequestBroadcaster, "_k31_pp_async_header_patched", False):
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.runtime import (
            K31DeltaRequestBroadcaster,
            _is_prompt_splice_available,
        )
        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
        from tensorrt_llm._torch.pyexecutor.request_utils import (
            _OWNER_PROMPT_TAG,
            _prompt_batch_slices,
        )

        if not getattr(PyExecutor, "_k31_current_exec_init_patched", False):
            orig_exec_init = PyExecutor.__init__
            orig_exec_init_exec = getattr(PyExecutor, "_initialize_execution", None)
            orig_release_exec = getattr(PyExecutor, "_release_execution_resources", None)

            def _k31_exec_init(self, *args, **kwargs):
                tok = _CURRENT_PY_EXECUTOR.set(self)
                try:
                    return orig_exec_init(self, *args, **kwargs)
                finally:
                    _CURRENT_PY_EXECUTOR.reset(tok)

            PyExecutor.__init__ = _k31_exec_init
            if orig_exec_init_exec is not None:

                def _k31_exec_init_execution(self, *args, **kwargs):
                    tok = _CURRENT_PY_EXECUTOR.set(self)
                    try:
                        return orig_exec_init_exec(self, *args, **kwargs)
                    finally:
                        _CURRENT_PY_EXECUTOR.reset(tok)

                PyExecutor._initialize_execution = _k31_exec_init_execution
            if orig_release_exec is not None:

                def _k31_release_execution_resources(self, *args, **kwargs):
                    rb = getattr(self, "request_broadcaster", None)
                    released = orig_release_exec(self, *args, **kwargs)
                    if released:
                        close_fn = getattr(rb, "_k31_pp_close_comms", None)
                        if callable(close_fn):
                            close_fn()
                    return released

                PyExecutor._release_execution_resources = _k31_release_execution_resources
            PyExecutor._k31_current_exec_init_patched = True

        orig_rb_init = RequestBroadcaster.__init__
        orig_broadcast_header = RequestBroadcaster._broadcast_header
        orig_broadcast_requests = RequestBroadcaster._broadcast_requests
        orig_deliver_prompts = RequestBroadcaster.deliver_prompts

        def _k31_rb_init(self, dist, hang_detector, sync_clock=False, prompts_to_owners=False):
            # Under PP>1 + attention-DP (with MPI), PyExecutor disables `prompts_to_owners`
            # because `world_size != tp_size`, forcing rank 0 to pickle and serialize every
            # 100K-token prompt to all 36 ranks (20+ MB per step, causing 150-300 ms host stalls).
            # Enable PP-aware `prompts_to_owners` ONLY for Kimi K3.1 attention-DP executors
            # (never for non-Kimi or non-attention-DP executors sharing the same MPI worker pool,
            # whose `Distributed.get` may cache an earlier caller's mapping).
            exe = _CURRENT_PY_EXECUTOR.get()
            if exe is not None:
                from tensorrt_llm._torch.modeling_v2.models.kimi_k31.runtime import (
                    K31ConversationPrefixADPRouter,
                )

                router = getattr(exe, "adp_router", None)
                # Generic KVCacheAwareADPRouter sorts unscheduled requests locally by the
                # first 64 prompt tokens, so peers with 1-token placeholders would disagree
                # on owner assignment. K31ConversationPrefixADPRouter routes strictly from
                # allgathered rank states + synchronized prefix match lengths.
                router_ok = not getattr(router, "reads_prompt_tokens", False) or (
                    isinstance(router, K31ConversationPrefixADPRouter)
                    and bool(getattr(type(router), "_k31_pp_prefix_sync_patched", False))
                )
                adp_ok = (
                    bool(getattr(exe, "enable_attention_dp", False))
                    and not getattr(exe, "_disable_mpi", False)
                    and router_ok
                )
            else:
                adp_ok = bool(getattr(getattr(dist, "mapping", None), "enable_attention_dp", False))
            pp_owners_eligible = (
                _PP_RUNTIME_CFG["pipeline_overlap"]
                and isinstance(self, K31DeltaRequestBroadcaster)
                and adp_ok
                and not prompts_to_owners
                and _has_real_pp(dist)
                and isinstance(getattr(dist, "tp_size", 1), int)
                and dist.tp_size > 1
                and getattr(dist, "cp_size", 1) == 1
            )
            allgather = getattr(dist, "allgather", None)
            dup = None
            dup_err = None
            enable_pp_owners = False
            want_dup = False
            if pp_owners_eligible:
                local_splice_ok = _is_prompt_splice_available()
                try:
                    from tensorrt_llm._utils import mpi_comm

                    base_comm = mpi_comm()
                    dup = getattr(base_comm, "Dup", None)
                except Exception as exc:
                    dup = None
                    dup_err = exc
                local_dup_ok = callable(dup)
                if callable(allgather):
                    votes = allgather((local_splice_ok, local_dup_ok))
                    enable_pp_owners = all(bool(v[0]) for v in votes)
                    want_dup = enable_pp_owners and all(bool(v[1]) for v in votes)
                else:
                    enable_pp_owners = local_splice_ok
                    want_dup = enable_pp_owners and local_dup_ok
            orig_rb_init(
                self,
                dist,
                hang_detector,
                sync_clock=sync_clock,
                prompts_to_owners=(prompts_to_owners or enable_pp_owners),
            )
            self._k31_pp_prompts_to_owners = enable_pp_owners
            self._k31_pp_comms = None
            self._k31_pp_recv_comm = None
            self._k31_pp_send_comm = None
            self._k31_pp_send_q = None
            self._k31_pp_pending_sends = []
            if enable_pp_owners and want_dup:
                comm_even = None
                comm_odd = None
                # Duplicate two disjoint communicators (even hops 0->1, 2->3 and
                # odd hops 1->2, 3->4) so upstream Isend/isend and downstream
                # Recv/recv never collide on pkl5.Intracomm's lock, while keeping
                # ALL MPI calls on the main executor thread.
                try:
                    comm_even = dup()
                except Exception as exc:
                    dup_err = exc
                even_ok = comm_even is not None
                if callable(allgather):
                    even_ok = all(bool(v) for v in allgather(even_ok))
                odd_ok = False
                if even_ok:
                    try:
                        comm_odd = dup()
                    except Exception as exc:
                        dup_err = exc
                    odd_ok = comm_odd is not None
                    if callable(allgather):
                        odd_ok = all(bool(v) for v in allgather(odd_ok))
                if even_ok and odd_ok:
                    self._k31_pp_comms = (comm_even, comm_odd)
                    pp_rank = int(dist.pp_rank)
                    recv_comm = comm_even if (pp_rank % 2 == 1) else comm_odd
                    send_comm = comm_even if (pp_rank % 2 == 0) else comm_odd
                    self._k31_pp_recv_comm = recv_comm
                    self._k31_pp_send_comm = send_comm
                else:
                    if even_ok and comm_even is not None:
                        # Every rank succeeded on `comm_even`, so collective `Free()` is safe.
                        free_fn = getattr(comm_even, "Free", None)
                        if callable(free_fn):
                            try:
                                free_fn()
                            except Exception:
                                pass
                    if dup_err is not None:
                        logger.warning(
                            "Kimi K3.1 PP4 non-blocking prompt relay fallback to sync send: %s",
                            dup_err,
                        )

        def _k31_pp_close_comms(self) -> None:
            pending = getattr(self, "_k31_pp_pending_sends", None)
            if pending:
                for req, _buf in pending:
                    try:
                        if hasattr(req, "wait"):
                            req.wait()
                        else:
                            req.Wait()
                    except Exception:
                        pass
                pending.clear()
            comms = getattr(self, "_k31_pp_comms", None)
            self._k31_pp_comms = None
            self._k31_pp_recv_comm = None
            self._k31_pp_send_comm = None
            if comms:
                for comm in comms:
                    free_fn = getattr(comm, "Free", None)
                    if callable(free_fn):
                        try:
                            free_fn()
                        except Exception:
                            pass

        RequestBroadcaster._k31_pp_close_comms = _k31_pp_close_comms

        def _k31_pump_pending_sends(self, max_keep: int = 256) -> None:
            pending = getattr(self, "_k31_pp_pending_sends", None)
            if not pending:
                return
            still = []
            for req, buf in pending:
                # Non-blocking completion check: releases finished buffers & advances UCX
                # without ever blocking the executor thread unless backlog > max_keep.
                done = req.test()[0] if hasattr(req, "test") else req.Test()
                if not done:
                    still.append((req, buf))
            while len(still) > max_keep:
                req, _ = still.pop(0)
                if hasattr(req, "wait"):
                    req.wait()
                else:
                    req.Wait()
            self._k31_pp_pending_sends = still

        def _k31_broadcast_requests(self, new_requests):
            recv_comm = getattr(self, "_k31_pp_recv_comm", None)
            send_comm = getattr(self, "_k31_pp_send_comm", None)
            if (
                not getattr(self, "_k31_pp_prompts_to_owners", False)
                or recv_comm is None
                or send_comm is None
                or self.dist.world_size == 1
                or not self.dist.has_pp
            ):
                return orig_broadcast_requests(self, new_requests)
            _k31_pump_pending_sends(self)
            if self.dist.rank == 0:
                payloads = self._root_payloads(new_requests)
            else:
                payloads = new_requests
            if self.dist.is_first_pp_rank:
                payloads = self.dist.tp_cp_broadcast(payloads, root=0)
            tag = self.dist.pp_size
            if not self.dist.is_first_pp_rank:
                payloads = recv_comm.recv(source=self.dist.prev_pp_rank, tag=tag)
            if not self.dist.is_last_pp_rank:
                req = send_comm.isend(payloads, dest=self.dist.next_pp_rank, tag=tag)
                self._k31_pp_pending_sends.append((req, payloads))
            return payloads

        def _k31_deliver_prompts(self, all_ranks_new_requests):
            if not getattr(self, "_k31_pp_prompts_to_owners", False):
                return orig_deliver_prompts(self, all_ranks_new_requests)
            if not self.prompts_to_owners:
                return
            dist = self.dist
            tp_rank = dist.tp_rank
            # Rank 0 sends directly to the stage-0 owners. Each owner forwards the same
            # receive buffer down its PP column and keeps per-request views of that buffer.
            if dist.rank == 0:
                payloads, sends = [], []
                for dp_rank, items in all_ranks_new_requests.items():
                    if dp_rank == 0 or not items:
                        continue
                    lengths = [item.request.num_input_tokens for item in items]
                    for start, stop, _ in _prompt_batch_slices(lengths):
                        batch = [
                            item.request.get_input_token_ids_array() for item in items[start:stop]
                        ]
                        payloads.append(batch[0] if len(batch) == 1 else np.concatenate(batch))
                        sends.append(dist.isend(payloads[-1], dp_rank, _OWNER_PROMPT_TAG))
                for send in sends:
                    send.Wait()

            items = all_ranks_new_requests[tp_rank]
            if not items:
                return
            recv_comm = getattr(self, "_k31_pp_recv_comm", None)
            send_comm = getattr(self, "_k31_pp_send_comm", None)
            pp_tag = _OWNER_PROMPT_TAG + 1
            _k31_pump_pending_sends(self)
            lengths = [
                int(item.request.num_input_tokens if dist.rank == 0 else item.num_input_tokens)
                for item in items
            ]
            for start, stop, total_tokens in _prompt_batch_slices(lengths):
                if dist.rank == 0:
                    batch = [item.request.get_input_token_ids_array() for item in items[start:stop]]
                    payload = batch[0] if len(batch) == 1 else np.concatenate(batch)
                else:
                    payload = np.empty(total_tokens, dtype=np.int32)
                    if dist.is_first_pp_rank:
                        dist.recv(payload, 0, _OWNER_PROMPT_TAG)
                    elif recv_comm is not None:
                        recv_comm.Recv(payload, source=dist.prev_pp_rank, tag=pp_tag)
                    else:
                        dist.recv(payload, dist.prev_pp_rank, pp_tag)
                    offset = 0
                    for item, num_tokens in zip(items[start:stop], lengths[start:stop]):
                        item.prompt_token_ids = payload[offset : offset + num_tokens]
                        offset += num_tokens
                if not dist.is_last_pp_rank:
                    if send_comm is not None:
                        req = send_comm.Isend(payload, dest=dist.next_pp_rank, tag=pp_tag)
                        self._k31_pp_pending_sends.append((req, payload))
                    else:
                        dist.send(payload, dist.next_pp_rank, pp_tag)

        def _k31_broadcast_header(self, header, prefer_cpu=False):
            if (
                not _PP_RUNTIME_CFG["pipeline_overlap"]
                or self.dist.world_size == 1
                or not self.dist.has_pp
            ):
                return orig_broadcast_header(self, header, prefer_cpu=prefer_cpu)
            if self.dist.is_first_pp_rank:
                header = [int(v) for v in self.dist.tp_cp_broadcast_int64(header, root=0)]
            tag = self.dist.pp_size + 1
            if not self.dist.is_first_pp_rank:
                header = self.dist.recv_object(self.dist.prev_pp_rank, tag)
            if not self.dist.is_last_pp_rank:
                depth = max(16, int(self.dist.pp_size) * 4)
                handles = getattr(self, "_k31_hdr_handles", None)
                if handles is None:
                    handles = [None] * depth
                    self._k31_hdr_handles = handles
                    self._k31_hdr_idx = 0
                slot = self._k31_hdr_idx % depth
                if handles[slot] is not None:
                    handles[slot].wait()
                    handles[slot] = None
                handles[slot] = self.dist.isend_object(header, self.dist.next_pp_rank, tag)
                self._k31_hdr_idx += 1
            return header

        RequestBroadcaster.__init__ = _k31_rb_init
        RequestBroadcaster._broadcast_requests = _k31_broadcast_requests
        RequestBroadcaster.deliver_prompts = _k31_deliver_prompts
        RequestBroadcaster._broadcast_header = _k31_broadcast_header
        RequestBroadcaster._k31_pp_async_header_patched = True
        logger.info(
            "Kimi K3.1 PP4 overlap hook: enabled non-blocking dup-comm PP prompt relay, "
            "PP-aware prompts_to_owners, and pipelined header in RequestBroadcaster"
        )

    try:
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
        from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import ADPRouter
        from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import (
            SerializableSchedulerOutput,
            drop_decoder_context_requests_waiting_for_encoder_output,
        )
        from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
    except Exception:
        return

    if not getattr(ADPRouter, "_k31_pp_rank_state_sync_patched", False):
        orig_gather_rank_states = ADPRouter.gather_all_rank_states

        def _k31_gather_all_rank_states(
            self,
            active_requests,
            new_requests=None,
            iter_stats_payload=None,
            forward_work=None,
            num_connector_transfers=0,
            connector_poll_failed=False,
            include_kv_cache_load=False,
            num_pending_new_requests=0,
            iter_stats_enabled=False,
        ):
            states = orig_gather_rank_states(
                self,
                active_requests,
                new_requests=new_requests,
                iter_stats_payload=iter_stats_payload,
                forward_work=forward_work,
                num_connector_transfers=num_connector_transfers,
                connector_poll_failed=connector_poll_failed,
                include_kv_cache_load=include_kv_cache_load,
                num_pending_new_requests=num_pending_new_requests,
                iter_stats_enabled=iter_stats_enabled,
            )
            dist = self.dist
            if not _PP_RUNTIME_CFG["pipeline_overlap"] or not _has_real_pp(dist) or not states:
                return states
            # Pipeline Stage 0's per-DP-rank load vector downstream so every PP
            # stage sees the exact same `num_active_requests`, `num_active_tokens`,
            # and `num_retiring_requests` when running `pop_requests` and
            # `route_requests`. Without this, a 1-step skew in retiring a request
            # across PP stages makes `ConversationAwareADPRouter` (`least_prefill`)
            # route a newly arrived conversation to different DP ranks on different
            # PP stages, causing `KeyError` in `to_scheduler_result`.
            tag = 20050
            if dist.is_first_pp_rank:
                loads = [
                    (
                        int(s.num_active_requests),
                        int(s.num_active_tokens),
                        int(s.num_retiring_requests),
                    )
                    for s in states
                ]
            else:
                loads = dist.recv_object(dist.prev_pp_rank, tag)
            if not dist.is_last_pp_rank:
                depth = max(16, int(dist.pp_size) * 4)
                handles = getattr(self, "_k31_rs_handles", None)
                if handles is None:
                    handles = [None] * depth
                    self._k31_rs_handles = handles
                    self._k31_rs_idx = 0
                slot = self._k31_rs_idx % depth
                if handles[slot] is not None:
                    handles[slot].wait()
                    handles[slot] = None
                handles[slot] = dist.isend_object(loads, dist.next_pp_rank, tag)
                self._k31_rs_idx += 1
            if not dist.is_first_pp_rank and len(loads) == len(states):
                for s, (n_act, n_tok, n_ret) in zip(states, loads):
                    s.num_active_requests = n_act
                    s.num_active_tokens = n_tok
                    s.num_retiring_requests = n_ret
            return states

        ADPRouter.gather_all_rank_states = _k31_gather_all_rank_states
        ADPRouter._k31_pp_rank_state_sync_patched = True
        logger.info(
            "Kimi K3.1 PP4 overlap hook: pipelined Stage-0 ADP RankState loads across PP stages"
        )

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.runtime import (
        K31ConversationPrefixADPRouter,
        _get_input_token_ids_fast,
    )
    from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import (
        KVCacheAwareADPRouter,
        _prompt_trimmed_prefix,
    )

    def _install_pp_prefix_sync(router_cls, *, filter_unknown_conv: bool) -> None:
        if getattr(router_cls, "_k31_pp_prefix_sync_patched", False):
            return
        orig_gather_prefix = router_cls.gather_prefix_matches

        def _k31_gather_prefix_matches(self, new_requests):
            dist = getattr(self, "dist", None)
            if not _PP_RUNTIME_CFG["pipeline_overlap"] or not _has_real_pp(dist):
                return orig_gather_prefix(self, new_requests)
            tag = 27931
            if dist.is_first_pp_rank:
                # Under PP-aware `prompts_to_owners`, `_broadcast_requests` strips
                # prompts to 1-token placeholders on DP ranks 1..tp-1 so returning turns
                # never broadcast 20+ MB per step. Broadcast ONLY the prompts to probe
                # within Stage 0 so every DP rank probes its real local radix tree.
                if filter_unknown_conv:
                    candidates = (
                        [
                            item
                            for item in new_requests
                            if self._conversation_id(item) not in self._conv_to_rank
                        ]
                        if self.needs_prefix_matches
                        else []
                    )
                    min_tokens = 2048
                else:
                    candidates = list(new_requests) if self.needs_prefix_matches else []
                    min_tokens = 2
                to_probe = [
                    item
                    for item in candidates
                    if item.request is not None
                    and int(getattr(item, "num_input_tokens", 0) or 0) >= min_tokens
                    and not _prompt_trimmed_prefix(item.request)
                ]
                if not to_probe:
                    self._all_ranks_prefix_matches = []
                elif not filter_unknown_conv:
                    # Generic KVCacheAwareADPRouter receives full prompts on every rank
                    # (owner-only placeholders are disabled for it), so probe locally without
                    # re-broadcasting the prompt token arrays within Stage 0.
                    local_matches = []
                    for item in to_probe:
                        arr = _get_input_token_ids_fast(item.request)
                        if arr is None or len(arr) <= 1:
                            local_matches.extend([item.id, 0])
                            continue
                        req = item.request
                        lora_cfg = getattr(req, "lora_config", None)
                        lora_task_id = lora_cfg.task_id if lora_cfg is not None else None
                        cache_salt = getattr(req, "cache_salt", None)
                        match_len = self.kv_cache_manager.probe_prefix_match_length(
                            arr[:-1],
                            lora_task_id,
                            cache_salt=cache_salt,
                        )
                        local_matches.extend([item.id, match_len])
                    all_data = dist.tp_allgather(local_matches)
                    self._all_ranks_prefix_matches = [
                        {rd[i]: rd[i + 1] for i in range(0, len(rd), 2)} for rd in all_data
                    ]
                else:
                    if dist.rank == 0:
                        probe_payload = [
                            (
                                item.id,
                                np.asarray(_get_input_token_ids_fast(item.request), dtype=np.int32),
                            )
                            for item in to_probe
                        ]
                    else:
                        probe_payload = None
                    probe_payload = dist.tp_cp_broadcast(probe_payload, root=0)
                    tok_map = dict(probe_payload)
                    local_matches: list[int] = []
                    for item in to_probe:
                        arr = tok_map.get(item.id)
                        if arr is None or len(arr) <= 1:
                            local_matches.extend([item.id, 0])
                            continue
                        req = item.request
                        lora_cfg = getattr(req, "lora_config", None)
                        lora_task_id = lora_cfg.task_id if lora_cfg is not None else None
                        cache_salt = getattr(req, "cache_salt", None)
                        match_len = self.kv_cache_manager.probe_prefix_match_length(
                            arr[:-1],
                            lora_task_id,
                            cache_salt=cache_salt,
                        )
                        local_matches.extend([item.id, match_len])
                    all_data = dist.tp_allgather(local_matches)
                    self._all_ranks_prefix_matches = [
                        {rd[i]: rd[i + 1] for i in range(0, len(rd), 2)} for rd in all_data
                    ]
                matches = self._all_ranks_prefix_matches
            else:
                matches = dist.recv_object(dist.prev_pp_rank, tag)
                self._all_ranks_prefix_matches = matches
            if not dist.is_last_pp_rank:
                depth = max(16, int(dist.pp_size) * 4)
                handles = getattr(self, "_k31_pm_handles", None)
                if handles is None:
                    handles = [None] * depth
                    self._k31_pm_handles = handles
                    self._k31_pm_idx = 0
                slot = self._k31_pm_idx % depth
                if handles[slot] is not None:
                    handles[slot].wait()
                    handles[slot] = None
                handles[slot] = dist.isend_object(matches, dist.next_pp_rank, tag)
                self._k31_pm_idx += 1

        router_cls.gather_prefix_matches = _k31_gather_prefix_matches
        router_cls._k31_pp_prefix_sync_patched = True

    _install_pp_prefix_sync(K31ConversationPrefixADPRouter, filter_unknown_conv=True)
    _install_pp_prefix_sync(KVCacheAwareADPRouter, filter_unknown_conv=False)
    logger.info(
        "Kimi K3.1 PP4 overlap hook: selective Stage-0 prefix probing and "
        "pipelined ADP prefix-match sync across PP stages"
    )

    if not getattr(KVCacheManagerV2, "_k31_pp_pool_align_patched", False):
        orig_alloc_pools = KVCacheManagerV2._allocate_cache_pools
        orig_reuse_limit = KVCacheManagerV2.context_reuse_claim_limit
        orig_report_unstarted = getattr(KVCacheManagerV2, "_report_unstarted_donation", None)
        orig_build_manager_cfg = getattr(KVCacheManagerV2, "_build_manager_config", None)
        orig_lay_out_regions = getattr(KVCacheManagerV2, "_lay_out_regions", None)

        def _k31_report_unstarted_donation(self, error):
            # Record rank-local pre-allocation remote-tier failures so `_lay_out_regions`
            # (which runs once per init right after remote-tier prep) can synchronize all
            # PP stages before healthy peers enter `_allocate_cache_pools`.
            self._k31_pre_alloc_init_error = error
            try:
                return orig_report_unstarted(self, error)
            except (OSError, ValueError) as report_error:
                if not _PP_RUNTIME_CFG["pipeline_overlap"] or not _has_real_pp(
                    getattr(self, "mapping", None)
                ):
                    raise
                # Resolving the donor directory can itself fail. Keep the original
                # initialization failure for the PP vote before pool allocation.
                logger.warning(f"Kimi PP could not publish the donor failure ({report_error!r})")

        def _k31_build_manager_config(
            self,
            kv_cache_config,
            *,
            tokens_per_block,
            cache_tiers,
        ):
            self._k31_has_remote_cfg = (
                getattr(kv_cache_config, "remote_cache_config", None) is not None
            )
            return orig_build_manager_cfg(
                self,
                kv_cache_config,
                tokens_per_block=tokens_per_block,
                cache_tiers=cache_tiers,
            )

        def _k31_lay_out_regions(self, config):
            laid_out = orig_lay_out_regions(self, config)
            self._k31_pp_peer_pre_alloc_failed = False
            local_pre_err = getattr(self, "_k31_pre_alloc_init_error", None)
            self._k31_pre_alloc_init_error = None
            has_remote = getattr(self, "_k31_has_remote_cfg", False) or any(
                "RemoteCacheTier" in type(t).__name__
                for t in (getattr(laid_out, "cache_tiers", ()) or ())
            )
            self._k31_has_remote_cfg = False
            mapping = getattr(self, "mapping", None)
            if (
                _PP_RUNTIME_CFG["pipeline_overlap"]
                and has_remote
                and _has_real_pp(mapping)
                and not getattr(self, "is_estimating_kv_cache", False)
                and not getattr(self, "is_draft", False)
            ):
                from tensorrt_llm._torch.distributed import Distributed
                from tensorrt_llm._utils import mpi_world_size

                if mapping.world_size <= mpi_world_size():
                    dist = Distributed.get(mapping)
                    peer_errs = dist.pp_allgather(local_pre_err is not None)
                    self._k31_pp_peer_pre_alloc_failed = any(peer_errs or ())
            return laid_out

        def _k31_allocate_cache_pools(
            self,
            config,
            *,
            event_manager,
            cold_page_codec,
            max_gpu_total_bytes=None,
        ):
            if getattr(self, "_k31_pp_peer_pre_alloc_failed", False):
                self._k31_pp_peer_pre_alloc_failed = False
                raise RuntimeError(
                    "Kimi PP remote cache tier initialization failed on another PP stage"
                )
            mapping = getattr(self, "mapping", None)
            need_pp_align = (
                _PP_RUNTIME_CFG["pipeline_overlap"]
                and _has_real_pp(mapping)
                and not getattr(self, "is_estimating_kv_cache", False)
                and not getattr(self, "is_draft", False)
            )
            if not need_pp_align:
                return orig_alloc_pools(
                    self,
                    config,
                    event_manager=event_manager,
                    cold_page_codec=cold_page_codec,
                    max_gpu_total_bytes=max_gpu_total_bytes,
                )

            from tensorrt_llm._torch.distributed import Distributed
            from tensorrt_llm._utils import mpi_world_size
            from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, StorageStatistics

            if mapping.world_size > mpi_world_size():
                return orig_alloc_pools(
                    self,
                    config,
                    event_manager=event_manager,
                    cold_page_codec=cold_page_codec,
                    max_gpu_total_bytes=max_gpu_total_bytes,
                )

            # Run the initial pool allocation inside a collective-safe envelope: if
            # one PP stage fails (e.g. host KV tier OOM), every PP stage still enters
            # the same `pp_allgather` before exiting with an error, preventing a rank
            # that failed from entering the outer world status vote while peers block
            # in `pp_allgather`.
            cache = None
            alloc_exc: Exception | None = None
            try:
                cache = orig_alloc_pools(
                    self,
                    config,
                    event_manager=event_manager,
                    cold_page_codec=cold_page_codec,
                    max_gpu_total_bytes=max_gpu_total_bytes,
                )
            except Exception as exc:
                alloc_exc = exc

            dist = Distributed.get(mapping)
            local_ssm_cap = None
            if alloc_exc is None and hasattr(self, "_is_local_mamba_layer"):
                try:
                    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.mamba_cache_manager_v2 import (
                        MambaRole,
                    )

                    conv_dtype = getattr(self, "conv_state_dtype", None)
                    itemsize = int(getattr(conv_dtype, "itemsize", 2) or 2)
                    kda_conv_bytes = []
                    for layer_cfg in getattr(config, "layers", ()) or ():
                        lid = int(layer_cfg.layer_id)
                        if not self._is_local_mamba_layer(lid):
                            continue
                        bufs = getattr(layer_cfg, "buffers", ()) or ()
                        conv_sizes = [
                            int(b.size)
                            for b in bufs
                            if getattr(b, "role", None) == MambaRole.CONV_STATE
                            and int(getattr(b, "size", 0) or 0) > 0
                        ]
                        if not conv_sizes:
                            conv_sizes = [
                                int(b.size) for b in bufs if int(getattr(b, "size", 0) or 0) > 0
                            ]
                        if conv_sizes:
                            kda_conv_bytes.append(min(conv_sizes))
                    if kda_conv_bytes:
                        conv_elems = max(min(kda_conv_bytes) // itemsize, 1)
                        stride_elems = len(kda_conv_bytes) * conv_elems
                        local_ssm_cap = (2**31 - conv_elems - 1) // stride_elems
                except Exception as exc:
                    alloc_exc = exc

            num_levels = len(cache.cache_tier_list) if cache is not None else 0
            votes = dist.pp_allgather((alloc_exc is None, local_ssm_cap, num_levels))
            if any(not ok for ok, _, _ in (votes or ())):
                if cache is not None:
                    try:
                        cache.shutdown()
                    except Exception:
                        pass
                if alloc_exc is not None:
                    raise alloc_exc
                raise RuntimeError("Kimi PP initial KV pool allocation failed on another PP stage")

            level_counts = {lvl for _, _, lvl in (votes or ())}
            if len(level_counts) != 1:
                if cache is not None:
                    cache.shutdown()
                raise RuntimeError(
                    f"Kimi PP cache tier count mismatch across stages: {sorted(level_counts)}"
                )

            all_ssm_caps = [cap for _, cap, _ in votes]
            if any(c is not None and c <= 0 for c in all_ssm_caps):
                try:
                    cache.shutdown()
                except Exception:
                    pass
                raise RuntimeError(
                    f"Kimi PP4 GPU SSM int32 cap is non-positive on at least one stage: "
                    f"{all_ssm_caps}"
                )
            valid_caps = [c for c in all_ssm_caps if c is not None]
            lvl0_caps = {"ssm": min(valid_caps)} if valid_caps else None

            draft_local_ids = frozenset(getattr(self, "_unified_draft_layer_specs", {}).keys())

            def _lc_role(lc_idx: int) -> str:
                lids = [int(buf.layer_id) for buf in cache.buffer_grouping[lc_idx]]
                if lids and all(lid in draft_local_ids for lid in lids):
                    return "draft"
                if (
                    lids
                    and hasattr(self, "_is_local_mamba_layer")
                    and all(self._is_local_mamba_layer(lid) for lid in lids)
                ):
                    return "ssm"
                return "kv"

            def _pg_by_role(lvl_obj: int) -> dict[str, StorageStatistics]:
                stats_cur = cache.get_storage_statistics(lvl_obj)
                lc_to_pg = [int(p) for p in cache.get_life_cycle_pool_group_indices(lvl_obj)]
                pg_roles: dict[int, set[str]] = {}
                for lc_i, pg_i in enumerate(lc_to_pg):
                    pg_roles.setdefault(pg_i, set()).add(_lc_role(lc_i))
                out: dict[str, StorageStatistics] = {}
                for pg_i, s in enumerate(stats_cur):
                    key = "+".join(sorted(pg_roles.get(pg_i, {f"pg{pg_i}"})))
                    if key in out:
                        return {}
                    out[key] = s
                return out

            def _pg_role_totals(lvl_obj: int) -> dict[str, int]:
                return {role: int(group.total) for role, group in _pg_by_role(lvl_obj).items()}

            def _hot_layout(lvl_obj: int) -> tuple[int, dict[str, tuple[int, ...]]] | None:
                from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
                    _gpu_alloc_granularity,
                )

                if getattr(cache, "num_locality_domains", 1) != 1 or not config.cache_tiers:
                    return None
                sizes = {
                    role: KVCacheManagerV2._stats_slot_sizes(group)
                    for role, group in _pg_by_role(lvl_obj).items()
                }
                return _gpu_alloc_granularity(config.cache_tiers[0].quota), sizes

            try:
                for lvl_idx in range(num_levels):
                    _align_pp_pool_level(
                        cache,
                        CacheLevel(lvl_idx),
                        dist,
                        _pg_role_totals,
                        role_caps=lvl0_caps if lvl_idx == 0 else None,
                        read_hot_layout=_hot_layout if lvl_idx == 0 else None,
                    )
                _prewarm_pp_kv_stream_pool(cache, config, mapping)
            except Exception:
                try:
                    cache.shutdown()
                except Exception:
                    pass
                raise
            # Optional Stage-0 cache margin (default 0.0: equal aligned pools across all PP stages;
            # shrinking Stage 0 causes LRU inversion when Stage 0 re-inserts evicted branch snapshots
            # at MRU while followers still hold the older copy at LRU tail).
            s0_margin = float(os.environ.get("TRTLLM_K31_PP_STAGE0_CACHE_MARGIN", "0.0"))
            if dist.is_first_pp_rank and 0.0 < s0_margin < 0.25:
                for lvl_idx in range(num_levels):
                    lvl = CacheLevel(lvl_idx)
                    cur_q = int(cache.get_quota(lvl))
                    target_q = int(cur_q * (1.0 - s0_margin))
                    if target_q > 0 and target_q < cur_q:
                        before = _pg_role_totals(lvl)
                        if cache.resize(lvl, target_q):
                            after = _pg_role_totals(lvl)
                            logger.info(
                                "Kimi PP Stage-0 eviction margin level=%s rank=%s "
                                "margin=%.3f slots %s -> %s (quota %.2f -> %.2f GiB)",
                                lvl_idx,
                                dist.rank,
                                s0_margin,
                                before,
                                after,
                                cur_q / (1 << 30),
                                int(cache.get_quota(lvl)) / (1 << 30),
                            )
            return cache

        def _pp_reuse_limit(self, req, limit):
            retry_cap = getattr(req, "_k31_pp_reuse_cap", None)
            if isinstance(retry_cap, int):
                limit = retry_cap if limit is None else min(limit, retry_cap)
            caps = getattr(self, "_k31_pp_reuse_caps", None)
            if caps:
                cap = caps.get(int(req.request_id))
                if cap is not None:
                    limit = cap if limit is None else min(limit, cap)
            return limit

        def _k31_context_reuse_claim_limit(self, req):
            if getattr(req, "_k31_pp_recompute_prefix", False) is True:
                return 0
            return _pp_reuse_limit(self, req, orig_reuse_limit(self, req))

        orig_prepare_context_cache = KVCacheManagerV2.prepare_context_cache

        def _k31_pp_prepare_context_cache(self, req, reuse_limit=None):
            if (
                _PP_RUNTIME_CFG["context_role"]
                and req.is_first_context_chunk
                and _has_real_pp(getattr(self, "mapping", None))
                and self.mapping.pp_rank == 0
                and not getattr(self, "is_draft", False)
                and req.py_request_id not in self.kv_cache_map
            ):
                req._k31_pp_lookup_points = _pp_snapshot_points(req)
            reused = orig_prepare_context_cache(self, req, reuse_limit)
            # Under PP>1 context-only serving, ignore tiny (<= 1024 token, e.g. 64-token
            # branch-snapshot) first-chunk reuse claims on Stage 0 so Stage 0 and all
            # followers start cleanly at 0 with ZERO cross-PP `pp_allgather` pipeline drains
            # and ZERO `local_pos=0 != s0_pos=64` mismatches!
            if (
                reused is not None
                and 0 < reused <= 1024
                and getattr(req, "_k31_pp_reuse_cap", None) is None
                and req.is_first_context_chunk
                and not req.py_served_prefix_end
                and not req.is_dummy_request
                and _PP_RUNTIME_CFG["context_role"]
                and _has_real_pp(getattr(self, "mapping", None))
                and getattr(self.mapping, "pp_rank", 0) == 0
                and not getattr(self, "_k31_pp_reuse_caps", None)
            ):
                self.free_resources(req)
                reused = orig_prepare_context_cache(self, req, 0)
            return reused

        orig_context_reuse_tokens = KVCacheManagerV2._context_reuse_tokens

        def _k31_context_reuse_tokens(self, req, reuse_limit=None):
            # When PP follower caps a request's reuse depth via `_k31_pp_reuse_caps`, also
            # clamp the token slice passed into radix-tree lookup so `prepare_context_cache`
            # never claims a deeper block than Stage 0 even when `reuse_limit` was passed
            # explicitly (e.g. `draft_reuse` in paired `_prepare_context_pair`) or when
            # `reuse_match_backoff > 0`.
            if getattr(req, "_k31_pp_recompute_prefix", False) is True:
                reuse_limit = 0
            return orig_context_reuse_tokens(self, req, _pp_reuse_limit(self, req, reuse_limit))

        KVCacheManagerV2._allocate_cache_pools = _k31_allocate_cache_pools
        if orig_report_unstarted is not None:
            KVCacheManagerV2._report_unstarted_donation = _k31_report_unstarted_donation
        if orig_build_manager_cfg is not None:
            KVCacheManagerV2._build_manager_config = _k31_build_manager_config
        if orig_lay_out_regions is not None:
            KVCacheManagerV2._lay_out_regions = _k31_lay_out_regions
        KVCacheManagerV2.context_reuse_claim_limit = _k31_context_reuse_claim_limit
        KVCacheManagerV2.prepare_context_cache = _k31_pp_prepare_context_cache
        KVCacheManagerV2._context_reuse_tokens = _k31_context_reuse_tokens
        KVCacheManagerV2._k31_pp_pool_align_patched = True
        logger.info(
            "Kimi K3.1 PP4 overlap hook: enabled cross-PP GPU/Host pool slot alignment and "
            "Stage-0 reuse depth cap"
        )

    try:
        from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs import (
            DecoderInputPreparer,
        )
    except Exception:
        DecoderInputPreparer = None
    if DecoderInputPreparer is not None and not getattr(
        DecoderInputPreparer, "_k31_pp_input_copy_sync_patched", False
    ):
        orig_prepare_inputs = DecoderInputPreparer.prepare_inputs

        def _k31_pp_prepare_inputs(self, *args, **kwargs):
            # Under PP>1, `_executor_loop_pp` synchronizes `previous_batch` (microbatch t-1)
            # after queuing microbatch t, so when microbatch t+1 enters `prepare_inputs`,
            # microbatch t's asynchronous H2D DMA copies from persistent pinned host buffers
            # can still be in flight. Wait for `record_input_copy()` before mutating any pinned
            # host buffer (~0.1 ms DMA wait, zero forward-overlap loss).
            dist = getattr(self, "dist", None)
            if (
                _PP_RUNTIME_CFG["pipeline_overlap"]
                and dist is not None
                and getattr(dist, "has_pp", False)
                and not torch.cuda.is_current_stream_capturing()
            ):
                self.wait_for_input_copy()
            return orig_prepare_inputs(self, *args, **kwargs)

        DecoderInputPreparer.prepare_inputs = _k31_pp_prepare_inputs
        DecoderInputPreparer._k31_pp_input_copy_sync_patched = True
        logger.info(
            "Kimi K3.1 PP4 overlap hook: synchronized previous microbatch H2D input copies "
            "before DecoderInputPreparer.prepare_inputs"
        )

    # Load-time hook switches (CODE_RULES ModelCore): refreshed on every install call so tests
    # and multi-engine processes do not inherit stale closure state while avoiding per-step env reads.
    # - TRTLLM_K31_PP_AGREE_REUSE (default "0"): set to "1" to enable synchronous per-step
    #   pp_allgather reuse-depth agreement across PP stages (drains pipeline overlap when enabled;
    #   zero-cost microbatch snapshot-plan retention stays active regardless).
    # - TRTLLM_K31_PP_MERGE_RESPONSE_VOTE (default "0"): set to "1" on disaggregated context
    #   workers to fold response-flush and transfer-timeout votes into the loop-head error vote.
    context_role = os.environ.get("TRTLLM_DISAGG_ROLE") == "context"
    _PP_RUNTIME_CFG["context_role"] = context_role
    _PP_RUNTIME_CFG["agree_pp_reuse"] = (
        context_role and os.environ.get("TRTLLM_K31_PP_AGREE_REUSE", "0") == "1"
    )
    _PP_RUNTIME_CFG["merge_host"] = (
        context_role and os.environ.get("TRTLLM_K31_PP_MERGE_RESPONSE_VOTE", "0") == "1"
    )
    _PP_RUNTIME_CFG["max_starved_reqs"] = int(os.environ.get("TRTLLM_K31_MAX_STARVED_REQS", "1"))
    _PP_RUNTIME_CFG["probe_cache_iters"] = int(os.environ.get("TRTLLM_K31_PROBE_CACHE_ITERS", "16"))

    if not getattr(PyExecutor, "_k31_pp_handle_batch_input_sync_patched", False):
        orig_handle_executed_batch = PyExecutor._handle_executed_batch
        orig_flush = PyExecutor._flush_pending_transfer_responses

        def _k31_pp_handle_executed_batch(self, executed_batch):
            if getattr(self, "_event_loop_completed", False):
                tx = getattr(self, "kv_cache_transceiver", None)
                if tx is not None:
                    tx._k31_pp_teardown_local = True
            if not _PP_RUNTIME_CFG["pipeline_overlap"]:
                return orig_handle_executed_batch(self, executed_batch)
            # Wait for microbatch t's `record_input_copy()` event (~0.1 ms) before mutating
            # any V2 host page table in `_update_v2_context_resources` / `free_resources`.
            if (
                executed_batch is not None
                and getattr(self, "_is_kv_manager_v2", False)
                and getattr(self.dist, "has_pp", False)
            ):
                self._wait_for_model_engine_input_copy()
            if not (
                _PP_RUNTIME_CFG["merge_host"]
                and self.dist.has_pp
                and self.enable_attention_dp
                and not self._event_loop_completed
            ):
                return orig_handle_executed_batch(self, executed_batch)
            # The PP termination ring runs after _handle_responses publishes the merged
            # responses. Its non-dummy requests retain their resources through that gather.
            self._k31_pp_merge_flush = (
                self._disagg_pp_termination_handler is not None
                and self.capturable_guided_decoder is None
                and not self.gather_all_responses
            )
            self.disagg._k31_pp_defer_timeout = True
            try:
                return orig_handle_executed_batch(self, executed_batch)
            finally:
                self._k31_pp_merge_flush = False
                self.disagg._k31_pp_defer_timeout = False
                if getattr(self, "_merged_transfer_flush", None) is not None:
                    orig_flush(self, merge=False)

        def _k31_flush_responses(self, merge=False):
            return orig_flush(
                self,
                merge=merge
                or (_PP_RUNTIME_CFG["merge_host"] and getattr(self, "_k31_pp_merge_flush", False)),
            )

        PyExecutor._handle_executed_batch = _k31_pp_handle_executed_batch
        PyExecutor._flush_pending_transfer_responses = _k31_flush_responses
        orig_fetch_activate = getattr(PyExecutor, "_fetch_and_activate_new_requests", None)
        if callable(orig_fetch_activate) and not getattr(
            PyExecutor, "_k31_pp_teardown_boundary_patched", False
        ):

            def _k31_fetch_and_activate_new_requests(self):
                res = orig_fetch_activate(self)
                if getattr(self, "should_stop_processing", False):
                    tx = getattr(self, "kv_cache_transceiver", None)
                    if tx is not None:
                        tx._k31_pp_teardown_local = True
                return res

            PyExecutor._fetch_and_activate_new_requests = _k31_fetch_and_activate_new_requests
            PyExecutor._k31_pp_teardown_boundary_patched = True
        orig_idle_wait = getattr(PyExecutor, "_idle_kv_transfer_poll_timeout", None)
        if callable(orig_idle_wait) and not getattr(PyExecutor, "_k31_pp_idle_wait_patched", False):

            def _k31_idle_kv_transfer_poll_timeout(self):
                res = orig_idle_wait(self)
                if res is not None or not _PP_RUNTIME_CFG["pipeline_overlap"]:
                    return res
                transceiver = getattr(self, "kv_cache_transceiver", None)
                handler = getattr(self, "_disagg_pp_termination_handler", None)
                if (
                    transceiver is None
                    or handler is None
                    or not _has_real_pp(getattr(self, "dist", None))
                ):
                    return None
                local_pending = bool(getattr(handler, "_pending_termination", None))
                tp_size = getattr(self.dist, "tp_size", 1)
                if getattr(self, "enable_attention_dp", False) and tp_size > 1:
                    from tensorrt_llm._torch.distributed.communicator import ReduceOp

                    any_pending = bool(self.dist.tp_allreduce(int(local_pending), op=ReduceOp.MAX))
                else:
                    any_pending = local_pending
                if not any_pending:
                    return None
                poll_interval_ms = (
                    getattr(transceiver, "kv_transfer_poll_interval_ms", None) or 1000
                )
                return datetime.timedelta(milliseconds=poll_interval_ms)

            PyExecutor._idle_kv_transfer_poll_timeout = _k31_idle_kv_transfer_poll_timeout
            PyExecutor._k31_pp_idle_wait_patched = True
        PyExecutor._k31_pp_handle_batch_input_sync_patched = True
        logger.info(
            "Kimi K3.1 PP4 overlap hook: synchronized in-flight input copies before "
            "PyExecutor._handle_executed_batch V2 page-table mutations"
        )

    if not getattr(PyExecutor, "_k31_pp_v2_schedule_sync_patched", False):
        orig_from_sched = SerializableSchedulerOutput.from_scheduler_result
        orig_pp_sched_prop = PyExecutor._pp_schedule_and_propagate
        orig_v2_sched_req = KVCacheV2Scheduler.schedule_request
        orig_v2_suspend_req = KVCacheV2Scheduler._suspend_request
        orig_srpt_clock = KVCacheV2Scheduler._advance_ctx_srpt_clock
        orig_update_context = PyExecutor._update_v2_context_resources

        def _k31_v2_suspend_request(self, req):
            recorded = getattr(self, "_k31_pp_suspended_ids", None)
            if recorded is not None:
                recorded.add(int(req.request_id))
            if getattr(req, "_k31_pp_reserved_chunk", None) is not None:
                req._k31_pp_reserved_chunk = None
            if getattr(req, "_k31_pp_grew_managers", None) is not None:
                req._k31_pp_grew_managers = None
            return orig_v2_suspend_req(self, req)

        def _k31_update_context(self, scheduled_batch):
            if (
                self.enable_attention_dp
                and getattr(scheduled_batch, "_k31_ctx_chunks", None) is not None
            ):
                _restore_pp_batch_snapshot_points(scheduled_batch)
            return orig_update_context(self, scheduled_batch)

        @classmethod
        def _k31_from_scheduler_result(
            cls,
            scheduled_requests,
            fitting_disagg_gen_init_requests,
            num_fitting_requests,
            wait_for_disagg_gen_transfer_progress=False,
        ):
            out = orig_from_sched.__func__(
                cls,
                scheduled_requests,
                fitting_disagg_gen_init_requests,
                num_fitting_requests,
                wait_for_disagg_gen_transfer_progress,
            )
            if not _PP_RUNTIME_CFG["pipeline_overlap"]:
                return out

            proposals = tuple(_PP_LOOKAHEAD.get() or ())
            planned = [*scheduled_requests.context_requests, *proposals]
            out._k31_pp_proposal_ids = tuple(req.request_id for req in proposals)
            scheduled_requests._k31_pp_proposals = proposals
            chunks = {
                int(req.request_id): (
                    int(req.context_current_position),
                    int(req.context_chunk_size),
                    _pp_snapshot_points(req),
                )
                for req in planned
            }
            lookup_points = {
                req.request_id: req._k31_pp_lookup_points
                for req in planned
                if hasattr(req, "_k31_pp_lookup_points") and req.is_first_context_chunk
            }
            out._k31_ctx_lookup_points = scheduled_requests._k31_ctx_lookup_points = lookup_points
            out._k31_ctx_chunks = scheduled_requests._k31_ctx_chunks = chunks
            scheduler = _PP_ADMISSION_SCHEDULER.get()
            susp_scheduler = scheduler or _PP_SCHEDULING_SCHEDULER.get()
            rejected_ids = getattr(scheduler, "_k31_pp_recently_rejected_ids", None)
            if rejected_ids:
                out._k31_pp_settled_rejected_ids = tuple(sorted(rejected_ids))
                rejected_ids.clear()
            suspended_ids = set(getattr(susp_scheduler, "_k31_pp_suspended_ids", None) or ())
            if getattr(susp_scheduler, "_k31_pp_suspended_ids", None) is not None:
                susp_scheduler._k31_pp_suspended_ids = None
            for paused in getattr(scheduled_requests, "paused_requests", ()):
                suspended_ids.add(int(paused.request_id))
            if suspended_ids:
                out._k31_pp_suspended_ids = scheduled_requests._k31_pp_suspended_ids = tuple(
                    sorted(suspended_ids)
                )
            s0_pending_ids = getattr(scheduler, "_k31_pp_s0_pending_ids", None)
            if s0_pending_ids is not None:
                scheduler._k31_pp_s0_pending_ids = None
                if s0_pending_ids:
                    out._k31_pp_s0_pending_ids = scheduled_requests._k31_pp_s0_pending_ids = tuple(
                        sorted(s0_pending_ids)
                    )
            out._k31_async_claims = scheduled_requests._k31_async_claims = (
                scheduler is not None and not _PP_RUNTIME_CFG["agree_pp_reuse"]
            )
            if (
                (_PP_RUNTIME_CFG["agree_pp_reuse"] or scheduler is not None)
                and not fitting_disagg_gen_init_requests
                and not scheduled_requests.generation_requests
                and not scheduled_requests.encoder_requests
            ):
                if out._k31_async_claims:
                    sync_claims = tuple(
                        req.request_id
                        for req in scheduled_requests.context_requests
                        if _is_pp_continuation_claim(req)
                    )
                    sync_set = set(sync_claims)
                    if sync_claims:
                        out._k31_sync_ctx_claims = scheduled_requests._k31_sync_ctx_claims = (
                            sync_claims
                        )
                    reuse_ids = tuple(
                        req.request_id
                        for req in planned
                        if _is_pp_context_claim(req) and req.request_id not in sync_set
                    )
                else:
                    reuse_ids = tuple(
                        req.request_id for req in planned if _is_pp_context_claim(req)
                    )
                out._k31_reused_ctx = scheduled_requests._k31_reused_ctx = reuse_ids
                slots = getattr(scheduler, "_k31_pp_seq_slots", None)
                if out._k31_async_claims and reuse_ids and slots is not None:
                    fresh = set(reuse_ids)
                    compute = [
                        req
                        for req in scheduled_requests.context_requests
                        if req.request_id not in fresh
                    ]
                    claims = [
                        (req, chunks[req.request_id]) for req in planned if req.request_id in fresh
                    ]
                    refused = _reserve_pp_seq_slots(scheduler, compute, claims, ())
                    slot_plan = {
                        rid: slots.get_slot(rid)
                        for rid in reuse_ids
                        if rid not in refused and slots.get_slot(rid) is not None
                    }
                    out._k31_pp_claim_slots = scheduled_requests._k31_pp_claim_slots = slot_plan
            return out

        def _k31_pp_schedule_and_propagate(self, microbatch_id: int):
            if not _PP_RUNTIME_CFG["pipeline_overlap"]:
                return orig_pp_sched_prop(self, microbatch_id)
            # Ensure microbatch t's GPU-side `copyBatchBlockOffsetsToDevice` has finished BEFORE
            # `schedule_request()` on iteration t+1 mutates host page tables.
            if getattr(self, "_is_kv_manager_v2", False) and getattr(self.dist, "has_pp", False):
                self._wait_for_model_engine_input_copy()
            active = (
                _PP_RUNTIME_CFG["context_role"]
                and self.enable_attention_dp
                and getattr(self, "_is_kv_manager_v2", False)
                and self.dist.cp_size == 1
            )
            check = _PP_ADMISSION_SCHEDULER.set(self.scheduler if active else None)
            sched_ctx = _PP_SCHEDULING_SCHEDULER.set(
                self.scheduler
                if getattr(self, "_is_kv_manager_v2", False) and self._pp_rank_schedules()
                else None
            )
            if active and not hasattr(self.scheduler, "_k31_pp_seq_slots"):
                from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
                from tensorrt_llm._torch.pyexecutor.scheduler.prefix_wait_planner import (
                    PrefixWaitPlanner,
                )

                sequence = self.resource_manager.get_resource_manager(
                    ResourceManagerType.SEQ_SLOT_MANAGER
                )
                self.scheduler._k31_pp_seq_slots = sequence.slot_manager
                planner = getattr(self.scheduler, "_prefix_wait_planner", None)
                if type(planner) is PrefixWaitPlanner and self.dist.is_first_pp_rank:
                    _bound_pp_prefix_search(planner, self.scheduler)
            if active:
                self.scheduler._k31_pp_executor = self
            ahead = _PP_LOOKAHEAD.set(
                []
                if active and not _PP_RUNTIME_CFG["agree_pp_reuse"] and self.dist.is_first_pp_rank
                else None
            )
            try:
                res = orig_pp_sched_prop(self, microbatch_id)
            finally:
                _PP_LOOKAHEAD.reset(ahead)
                _PP_SCHEDULING_SCHEDULER.reset(sched_ctx)
                _PP_ADMISSION_SCHEDULER.reset(check)
            if not self.enable_attention_dp and (
                getattr(res[0], "_k31_reused_ctx", ())
                or getattr(res[0], "_k31_sync_ctx_claims", ())
            ):
                # A TP group shares a schedule across several independent PP columns.
                # Only attention DP can retry a request within its own column.
                res[0]._k31_reused_ctx = ()
                res[0]._k31_sync_ctx_claims = ()
            if not self._pp_rank_schedules() and getattr(self, "_is_kv_manager_v2", False):
                scheduled_batch, fitting_disagg_gen_init_requests, _, _ = res
                # Capture the exact batch Stage 0 chose so PP stages 1..pp-1 allocate V2 KV
                # caches ONLY for those exact requests, chunk sizes, and snapshot points.
                self.scheduler._k31_pp_forced_batch = (
                    scheduled_batch,
                    fitting_disagg_gen_init_requests,
                )
                self.scheduler._k31_pp_executor = self
            return res

        orig_try_context = KVCacheV2Scheduler._try_schedule_context

        def _k31_try_context(self, req, budget, preempt_for_pages, token_cap=None):
            plan = getattr(req, "_k31_pp_reserved_chunk", None)
            if plan is None:
                forced_mixed = getattr(self, "_k31_pp_forced_mixed_chunks", None)
                if forced_mixed is not None:
                    info = forced_mixed.get(int(req.request_id))
                    if info is not None:
                        from tensorrt_llm._torch.pyexecutor.llm_request import (
                            get_draft_token_length,
                            rewind_context_after_cache_drop,
                        )
                        from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import (
                            ScheduleAction,
                        )

                        s0_pos, s0_chunk, s0_snaps = info
                        rid = int(req.request_id)
                        lookup_points = getattr(self, "_k31_pp_forced_mixed_lookup", {}).get(rid)
                        if lookup_points is not None:
                            _set_pp_snapshot_points(req, lookup_points)
                        if not self._prepare_context_pair(req):
                            return ScheduleAction.SKIP, 0, False
                        if int(req.context_current_position) > int(s0_pos):
                            if not getattr(req, "is_first_context_chunk", True):
                                return ScheduleAction.SKIP, 0, False
                            self._free_kv_caches(req)
                            rewind_context_after_cache_drop(
                                req, self.kv_cache_manager.tokens_per_block
                            )
                            caps = getattr(self.kv_cache_manager, "_k31_pp_reuse_caps", None)
                            if isinstance(caps, dict):
                                caps[rid] = max(int(s0_pos), 0)
                            if not self._prepare_context_pair(req):
                                return ScheduleAction.SKIP, 0, False
                            if int(req.context_current_position) > int(s0_pos):
                                self._free_kv_caches(req)
                                rewind_context_after_cache_drop(
                                    req, self.kv_cache_manager.tokens_per_block
                                )
                                if isinstance(caps, dict):
                                    caps[rid] = 0
                                if not self._prepare_context_pair(req):
                                    return ScheduleAction.SKIP, 0, False
                        if int(req.context_current_position) != int(s0_pos):
                            return ScheduleAction.SKIP, 0, False
                        target_chunk = max(int(s0_chunk), 1)
                        if int(req.context_remaining_length) < target_chunk:
                            return ScheduleAction.SKIP, 0, False
                        _set_pp_snapshot_points(req, s0_snaps)
                        req.context_chunk_size = target_chunk
                        replay_fn = getattr(self.kv_cache_manager, "context_replay_tokens", None)
                        replay_tokens = (replay_fn(req) or 0) if callable(replay_fn) else 0
                        draft_len = get_draft_token_length(req) if req.is_last_context_chunk else 0
                        chunk_tokens = target_chunk + replay_tokens + draft_len
                        resize_tokens = target_chunk + draft_len
                        if not budget.can_fit_tokens(chunk_tokens):
                            return ScheduleAction.SKIP, 0, False
                        if not self._try_allocate_context(req, resize_tokens):
                            return ScheduleAction.SKIP, 0, False
                        if getattr(self, "cross_kv_cache_manager", None) is not None:
                            cross_action = self._try_schedule_cross_context(req)
                            if cross_action is not ScheduleAction.SCHEDULED:
                                self._suspend_request(req)
                                return cross_action, 0, False
                        return (
                            ScheduleAction.SCHEDULED,
                            chunk_tokens,
                            target_chunk < int(req.context_remaining_length),
                        )
                return orig_try_context(self, req, budget, preempt_for_pages, token_cap)
            from tensorrt_llm._torch.pyexecutor.llm_request import get_draft_token_length
            from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import ScheduleAction

            start, chunk, points = plan
            assert req.context_current_position == start
            req.context_chunk_size = chunk
            last = req.is_last_context_chunk
            tokens = chunk + (get_draft_token_length(req) if last else 0)
            if not budget.can_fit_tokens(tokens) or (token_cap is not None and chunk > token_cap):
                return ScheduleAction.SKIP, 0, False
            # The original prepare and resize pinned this exact chunk in all pools.
            # Include branch checkpoints requested while the admission was in flight.
            _set_pp_snapshot_points(req, sorted(set(points).union(_pp_snapshot_points(req))))
            return ScheduleAction.SCHEDULED, tokens, not last

        def _k31_srpt_clock(self, active_requests):
            pending = _PP_SRPT_REQUESTS.get()
            if pending is not None and pending[0] is self:
                active_requests = drop_decoder_context_requests_waiting_for_encoder_output(
                    pending[1]
                )
            return orig_srpt_clock(self, active_requests)

        def _k31_v2_schedule_request(self, active_requests, inflight_request_ids):
            if not _PP_RUNTIME_CFG["pipeline_overlap"]:
                return orig_v2_sched_req(self, active_requests, inflight_request_ids)
            forced = getattr(self, "_k31_pp_forced_batch", None)
            if forced is None:
                clock_requests = active_requests
                self._k31_pp_suspended_ids = set()
                self._k31_pp_s0_pending_ids = set()
                if getattr(self, "_k31_pp_votes", None):
                    _finish_pp_admissions(self, record_rejected=True)
                    self._k31_pp_s0_pending_ids = {
                        int(r.request_id)
                        for r in active_requests
                        if getattr(r, "_k31_pp_pending", False)
                    }
                    active_requests = [
                        r for r in active_requests if not getattr(r, "_k31_pp_pending", False)
                    ]
                pp_exec = getattr(self, "_k31_pp_executor", None)
                tx = getattr(pp_exec, "kv_cache_transceiver", None) if pp_exec is not None else None
                held_only = False
                if tx is not None and getattr(tx, "can_admit_ctx_requests", True) is False:
                    filtered = [r for r in active_requests if not _is_pp_first_claim(r)]
                    if len(filtered) != len(active_requests):
                        held_only = len(filtered) == 0
                        active_requests = filtered
                proposals = _PP_LOOKAHEAD.get()
                if proposals is not None:
                    if (
                        self.chunking_enabled
                        and self.max_num_tokens
                        and self.peft_cache_manager is None
                        and self.cross_kv_cache_manager is None
                    ):
                        # The native scheduler executes resident work. Its aging clock also needs the
                        # fresh proposals and requests waiting for a pipeline admission vote.
                        mark = None
                        if getattr(self, "_ctx_srpt_max_wait_passes", 0) > 0:
                            mark = _PP_SRPT_REQUESTS.set((self, clock_requests))
                        try:
                            out = _schedule_pp_context(
                                self,
                                active_requests,
                                inflight_request_ids,
                                orig_v2_sched_req,
                                proposals,
                            )
                        finally:
                            if mark is not None:
                                _PP_SRPT_REQUESTS.reset(mark)
                    else:
                        out = _schedule_pp_fallback(
                            self, active_requests, inflight_request_ids, orig_v2_sched_req
                        )
                else:
                    for req in active_requests:
                        if req.request_id not in inflight_request_ids and _is_pp_continuation_claim(
                            req
                        ):
                            _clear_pp_continuation_pre_resize_caps(req)
                    out = orig_v2_sched_req(self, active_requests, inflight_request_ids)
                    for req in out.context_requests:
                        if _is_pp_continuation_claim(req):
                            _record_pp_continuation_growth(self, req)
                if held_only:
                    if hasattr(self, "_stalled_schedules"):
                        self._stalled_schedules = 0
                    self._k31_pp_refusal_stalls = 0
                return out
            self._k31_pp_forced_batch = None
            scheduled_batch, fitting_disagg = forced
            forced_chunks = getattr(scheduled_batch, "_k31_ctx_chunks", None) or {}
            s0_suspended = getattr(scheduled_batch, "_k31_pp_suspended_ids", ())
            s0_recompute = tuple(
                int(r.request_id) for r in getattr(scheduled_batch, "recompute_paused_requests", ())
            )
            if getattr(self, "_k31_pp_votes", None):
                settled_rejected = getattr(scheduled_batch, "_k31_pp_settled_rejected_ids", ())
                wait_ids = set(forced_chunks)
                if settled_rejected:
                    wait_ids.update(settled_rejected)
                if s0_suspended:
                    wait_ids.update(s0_suspended)
                if s0_recompute:
                    wait_ids.update(s0_recompute)
                _finish_pp_admissions(self, wait_ids)
            ctx_reqs = [
                *scheduled_batch.context_requests,
                *getattr(scheduled_batch, "_k31_pp_proposals", ()),
            ]
            gen_reqs = list(scheduled_batch.generation_requests)
            enc_reqs = list(scheduled_batch.encoder_requests)
            disagg_reqs = list(fitting_disagg or ())
            evicted = []
            recompute_evicted = []
            recompute_set = set(s0_recompute)
            suspended_set = set(s0_suspended)
            if recompute_set:
                for other in active_requests:
                    oid = int(other.request_id)
                    if (
                        oid in recompute_set
                        and getattr(self, "_preempt_or_defer", None) is not None
                    ):
                        if getattr(other, "_k31_pp_reserved_chunk", None) is not None:
                            other._k31_pp_reserved_chunk = None
                        if getattr(other, "_k31_pp_grew_managers", None) is not None:
                            other._k31_pp_grew_managers = None
                        self._preempt_or_defer(other, recompute_evicted)
            if suspended_set:
                for other in active_requests:
                    oid = int(other.request_id)
                    if (
                        oid in suspended_set
                        and oid not in recompute_set
                        and self.kv_cache_manager.is_request_active(oid)
                    ):
                        self._suspend_request(other)
                        evicted.append(other)
            if gen_reqs or enc_reqs or disagg_reqs:
                s0_pending_set = set(getattr(scheduled_batch, "_k31_pp_s0_pending_ids", ()))
                # Restrict follower mixed-batch candidates to Stage 0's exact selected membership
                # across context, generation, encoder, and disagg-gen-init requests (and exclude
                # Stage-0 suspended / recompute-paused / pending IDs) so the follower can never
                # admit surplus generations or unselected transfers or steal Stage 0's token budget.
                s0_ctx_ids = {int(r.request_id) for r in scheduled_batch.context_requests}
                s0_gen_ids = {int(r.request_id) for r in gen_reqs}
                s0_enc_ids = {int(r.request_id) for r in enc_reqs}
                s0_disagg_ids = {int(r.request_id) for r in disagg_reqs}
                s0_selected_ids = s0_ctx_ids | s0_gen_ids | s0_enc_ids | s0_disagg_ids
                filtered_active = [
                    r
                    for r in active_requests
                    if int(r.request_id) in s0_selected_ids
                    and int(r.request_id) not in suspended_set
                    and int(r.request_id) not in recompute_set
                    and int(r.request_id) not in s0_pending_set
                    and not getattr(r, "_k31_pp_pending", False)
                ]
                prev_caps = getattr(self.kv_cache_manager, "_k31_pp_reuse_caps", None)
                prev_mixed = getattr(self, "_k31_pp_forced_mixed_chunks", None)
                prev_mixed_lookup = getattr(self, "_k31_pp_forced_mixed_lookup", None)
                if s0_ctx_ids and forced_chunks:
                    self.kv_cache_manager._k31_pp_reuse_caps = {
                        rid: int(info[0]) for rid, info in forced_chunks.items()
                    }
                    self._k31_pp_forced_mixed_chunks = forced_chunks
                    self._k31_pp_forced_mixed_lookup = (
                        getattr(scheduled_batch, "_k31_ctx_lookup_points", None) or {}
                    )
                try:
                    out_mixed = orig_v2_sched_req(self, filtered_active, inflight_request_ids)
                finally:
                    self.kv_cache_manager._k31_pp_reuse_caps = prev_caps
                    self._k31_pp_forced_mixed_chunks = prev_mixed
                    self._k31_pp_forced_mixed_lookup = prev_mixed_lookup
                out_gen_ids = {int(r.request_id) for r in out_mixed.generation_requests}
                if out_gen_ids != s0_gen_ids:
                    raise RuntimeError(
                        f"PP downstream follower mixed-batch generation mismatch: "
                        f"scheduled={sorted(out_gen_ids)} != s0={sorted(s0_gen_ids)}"
                    )
                out_enc_ids = {int(r.request_id) for r in out_mixed.encoder_requests}
                if out_enc_ids != s0_enc_ids:
                    raise RuntimeError(
                        f"PP downstream follower mixed-batch encoder mismatch: "
                        f"scheduled={sorted(out_enc_ids)} != s0={sorted(s0_enc_ids)}"
                    )
                out_disagg_ids = {
                    int(r.request_id)
                    for r in getattr(out_mixed, "fitting_disagg_gen_init_requests", ())
                }
                if out_disagg_ids != s0_disagg_ids:
                    raise RuntimeError(
                        f"PP downstream follower mixed-batch disagg-gen-init mismatch: "
                        f"scheduled={sorted(out_disagg_ids)} != s0={sorted(s0_disagg_ids)}"
                    )
                out_ctx_by_id = {int(r.request_id): r for r in out_mixed.context_requests}
                if set(out_ctx_by_id) != s0_ctx_ids:
                    raise RuntimeError(
                        f"PP downstream follower mixed-batch context mismatch: "
                        f"scheduled={sorted(out_ctx_by_id)} != s0={sorted(s0_ctx_ids)}"
                    )
                for rid in s0_ctx_ids:
                    info = forced_chunks.get(rid)
                    if info is not None:
                        req = out_ctx_by_id[rid]
                        if int(req.context_current_position) != int(info[0]) or int(
                            req.context_chunk_size
                        ) != int(info[1]):
                            raise RuntimeError(
                                f"PP downstream follower mixed-batch chunk mismatch for req {rid}: "
                                f"local=({req.context_current_position}, {req.context_chunk_size}) "
                                f"!= s0=({info[0]}, {info[1]})"
                            )
                        _set_pp_snapshot_points(req, info[2])
                if evicted:
                    existing_paused = {int(r.request_id) for r in out_mixed.paused_requests}
                    for other in evicted:
                        if int(other.request_id) not in existing_paused:
                            out_mixed.paused_requests.append(other)
                if recompute_evicted:
                    existing_recomp = {
                        int(r.request_id) for r in out_mixed.recompute_paused_requests
                    }
                    for other in recompute_evicted:
                        if int(other.request_id) not in existing_recomp:
                            out_mixed.recompute_paused_requests.append(other)
                return out_mixed

            from tensorrt_llm._torch.pyexecutor.llm_request import get_draft_token_length
            from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import SchedulerOutput

            self._sched_iter += 1
            self._reuse_probes.clear()
            self._failed_requests = []
            if not ctx_reqs:
                return SchedulerOutput(
                    encoder_requests=[],
                    context_requests=[],
                    generation_requests=[],
                    paused_requests=evicted,
                    recompute_paused_requests=recompute_evicted,
                    failed_requests=[],
                    fitting_disagg_gen_init_requests=[],
                    num_fitting_requests=0,
                )

            caps = {rid: int(info[0]) for rid, info in forced_chunks.items()}
            prev_caps = getattr(self.kv_cache_manager, "_k31_pp_reuse_caps", None)
            self.kv_cache_manager._k31_pp_reuse_caps = caps
            refused = scheduled_batch._k31_admission_refused = set()
            admissions = set(getattr(scheduled_batch, "_k31_reused_ctx", ())) | set(
                getattr(scheduled_batch, "_k31_sync_ctx_claims", ())
            )
            pp_exec = getattr(self, "_k31_pp_executor", None)

            proposal_ids = {r.request_id for r in getattr(scheduled_batch, "_k31_pp_proposals", ())}
            raw_retries = (
                getattr(pp_exec, "pp_scheduler_max_retry_count", None) if pp_exec is not None else 1
            )
            reap_retries_left = [10 if raw_retries is None else max(0, int(raw_retries))]

            def _try_reclaim_for_follower(rid) -> bool:
                if rid in proposal_ids:
                    return False
                # If a pending admission vote already finished on Stage 0 as rejected
                # (freeing pages Stage 0 reused for this continuation) while the local Iallreduce
                # handle has not flipped Test() yet, settle pending votes now before polling sends.
                if getattr(self, "_k31_pp_votes", None):
                    if _finish_pp_admissions(self, wait_all=True) > 0:
                        return True
                # Under PP4, a follower can still hold GPU KV pages pinned by an in-flight NIXL
                # context-send. Reap locally only when the transceiver poll is provably free of
                # PP/TP collectives; for committed continuations, poll across multiple bounded
                # cycles up to `pp_scheduler_max_retry_count` so a send completing on a later
                # poll releases its pages instead of failing the follower.
                if (
                    pp_exec is not None
                    and reap_retries_left[0] > 0
                    and _can_reap_context_sends_locally(pp_exec)
                ):
                    atm = getattr(pp_exec, "async_transfer_manager", None)
                    if atm is not None and atm.has_any_inflight_requests():
                        sends = {
                            tid
                            for tid, item in atm.requests_in_transfer().items()
                            if item.is_context_only_request
                        }
                        if sends:
                            max_polls = (
                                min(1, reap_retries_left[0])
                                if rid in admissions
                                else reap_retries_left[0]
                            )
                            check_timeouts = getattr(
                                pp_exec.disagg, "check_transfer_timeouts", None
                            )
                            polls = 0
                            while polls < max_polls and sends:
                                polls += 1
                                reap_retries_left[0] -= 1
                                if callable(check_timeouts):
                                    check_timeouts()
                                pp_exec.disagg.reap_context_sends(1)
                                cur_sends = {
                                    tid
                                    for tid, item in atm.requests_in_transfer().items()
                                    if item.is_context_only_request
                                }
                                if not sends.issubset(cur_sends):
                                    return True
                                sends = cur_sends
                return False

            def _prepare_with_points(req, points):
                if points is not None:
                    _set_pp_snapshot_points(req, points)
                return self._prepare_context_pair(req)

            try:
                proposal_pass = next(_PP_ONBOARD_PASS_COUNTER) if proposal_ids else 0
                for req in ctx_reqs:
                    rid = int(req.request_id)
                    side_token = (
                        _PP_ONBOARD_SIDE_STREAM.set(proposal_pass) if rid in proposal_ids else None
                    )
                    try:
                        lookup_points = getattr(scheduled_batch, "_k31_ctx_lookup_points", {}).get(
                            rid
                        )
                        info = forced_chunks.get(rid)
                        if info is not None:
                            s0_pos, s0_chunk, s0_snaps = info
                        else:
                            s0_pos = int(req.context_current_position)
                            s0_chunk = (
                                int(req.context_chunk_size) if req.is_context_init_state else 1
                            )
                            s0_snaps = ()
                        if not req.is_context_init_state:
                            raise RuntimeError(
                                f"PP downstream follower state mismatch for req {rid}: "
                                f"state={req.state} expected CONTEXT_INIT (s0_pos={s0_pos}, s0_chunk={s0_chunk})"
                            )
                        plan = getattr(req, "_k31_pp_reserved_chunk", None)
                        if plan is not None:
                            if (s0_pos, s0_chunk) != plan[
                                :2
                            ] or req.context_current_position != s0_pos:
                                raise RuntimeError(f"PP reserved chunk changed for request {rid}")
                            req.context_chunk_size = s0_chunk
                            _set_pp_snapshot_points(req, s0_snaps)
                            continue
                        prepared = False
                        for _attempt in range(17):
                            if _prepare_with_points(req, lookup_points):
                                prepared = True
                                break
                            if _attempt == 16 or not _try_reclaim_for_follower(rid):
                                break
                        if not prepared:
                            if rid in admissions:
                                refused.add(rid)
                                continue
                            raise RuntimeError(
                                f"PP downstream follower failed to prepare KV for req {rid} "
                                f"(s0_pos={s0_pos}, s0_chunk={s0_chunk})"
                            )
                        # Guard against a follower holding a deeper cached prefix than Stage 0 on a
                        # first-chunk claim: re-claim capped strictly to s0_pos so every PP stage
                        # runs the exact same [s0_pos, s0_pos + s0_chunk) slice. Never destructively
                        # free/rewind committed history for a continuation chunk — refuse mismatch.
                        if int(req.context_current_position) > int(s0_pos):
                            if not getattr(req, "is_first_context_chunk", True):
                                if rid in admissions:
                                    refused.add(rid)
                                    continue
                                raise RuntimeError(
                                    f"PP downstream follower continuation ahead of leader for req {rid}: "
                                    f"local_pos={req.context_current_position} > s0_pos={s0_pos} "
                                    f"(s0_chunk={s0_chunk}); aborting before destructive rewind"
                                )
                            from tensorrt_llm._torch.pyexecutor.llm_request import (
                                rewind_context_after_cache_drop,
                            )

                            old_pos = int(req.context_current_position)
                            self._free_kv_caches(req)
                            rewind_context_after_cache_drop(
                                req, self.kv_cache_manager.tokens_per_block
                            )
                            tight_cap = max(int(s0_pos), 0)
                            caps[rid] = tight_cap
                            re_ok = False
                            for _attempt in range(17):
                                if _prepare_with_points(req, lookup_points):
                                    re_ok = True
                                    break
                                if _attempt == 16 or not _try_reclaim_for_follower(rid):
                                    break
                            if re_ok and int(req.context_current_position) > int(s0_pos):
                                self._free_kv_caches(req)
                                rewind_context_after_cache_drop(
                                    req, self.kv_cache_manager.tokens_per_block
                                )
                                caps[rid] = 0
                                re_ok = _prepare_with_points(req, lookup_points)
                            if not re_ok:
                                if rid in admissions:
                                    refused.add(rid)
                                    continue
                                raise RuntimeError(
                                    f"PP downstream follower failed to re-claim capped KV for req {rid} "
                                    f"(old_pos={old_pos} > s0_pos={s0_pos}, s0_chunk={s0_chunk})"
                                )
                            logger.warning(
                                "Kimi K3.1 PP4 follower reclaimed req %d from local_pos=%d -> %d "
                                "(matching s0_pos=%d, s0_chunk=%d)",
                                rid,
                                old_pos,
                                int(req.context_current_position),
                                s0_pos,
                                s0_chunk,
                            )
                        if int(req.context_current_position) != int(s0_pos):
                            if rid in admissions:
                                if not getattr(req, "is_first_context_chunk", True):
                                    refused.add(rid)
                                # First-chunk claim stays pinned until every stage agrees on this admission.
                                continue
                            raise RuntimeError(
                                f"PP downstream follower position mismatch for req {rid}: "
                                f"local_pos={req.context_current_position} != s0_pos={s0_pos} "
                                f"(s0_chunk={s0_chunk}); aborting before silent wrong-slice forward"
                            )
                        _set_pp_snapshot_points(req, s0_snaps)
                        if int(req.context_remaining_length) < int(s0_chunk):
                            raise RuntimeError(
                                f"PP downstream follower chunk mismatch for req {rid}: "
                                f"local_pos={req.context_current_position} rem={req.context_remaining_length} "
                                f"< s0_chunk={s0_chunk} (s0_pos={s0_pos}); aborting before NCCL hang"
                            )
                        target_chunk = max(int(s0_chunk), 1)
                        req.context_chunk_size = target_chunk
                        resize_tokens = target_chunk
                        if req.is_last_context_chunk:
                            draft_len = get_draft_token_length(req)
                            if draft_len > 0:
                                resize_tokens += draft_len
                        if not getattr(req, "is_first_context_chunk", True):
                            _clear_pp_continuation_pre_resize_caps(req)
                        allocated = False
                        reprepared = True
                        for _attempt in range(17):
                            if reprepared and self._try_allocate_context(req, resize_tokens):
                                allocated = True
                                break
                            if _attempt == 16 or not _try_reclaim_for_follower(rid):
                                break
                            reprepared = bool(_prepare_with_points(req, lookup_points))
                            if not reprepared:
                                continue
                            if int(req.context_current_position) != int(s0_pos):
                                if rid in admissions:
                                    break
                                raise RuntimeError(
                                    f"PP downstream follower position mismatch after retry for req {rid}: "
                                    f"local_pos={req.context_current_position} != s0_pos={s0_pos} "
                                    f"(s0_chunk={s0_chunk}); aborting before silent wrong-slice forward"
                                )
                            _set_pp_snapshot_points(req, s0_snaps)
                            req.context_chunk_size = target_chunk
                            resize_tokens = target_chunk
                            if req.is_last_context_chunk:
                                draft_len = get_draft_token_length(req)
                                if draft_len > 0:
                                    resize_tokens += draft_len
                        if not allocated:
                            if rid in admissions:
                                refused.add(rid)
                                continue
                            raise RuntimeError(
                                f"PP downstream follower failed to allocate {resize_tokens} KV tokens "
                                f"for req {rid} (s0_pos={s0_pos}, s0_chunk={s0_chunk})"
                            )
                        if not getattr(req, "is_first_context_chunk", True) and rid in admissions:
                            _record_pp_continuation_growth(self, req)
                    finally:
                        if side_token is not None:
                            _PP_ONBOARD_SIDE_STREAM.reset(side_token)
                return SchedulerOutput(
                    encoder_requests=[],
                    context_requests=ctx_reqs,
                    generation_requests=[],
                    paused_requests=evicted,
                    recompute_paused_requests=recompute_evicted,
                    failed_requests=self._failed_requests,
                    fitting_disagg_gen_init_requests=[],
                    num_fitting_requests=len(ctx_reqs),
                )
            finally:
                self.kv_cache_manager._k31_pp_reuse_caps = prev_caps

        orig_to_sched = SerializableSchedulerOutput.to_scheduler_result
        orig_fail_sched = PyExecutor._fail_scheduler_requests
        orig_revert_alloc = PyExecutor._revert_unexecuted_alloc
        orig_revert_chunks = PyExecutor._revert_context_chunks

        from tensorrt_llm._torch.pyexecutor.seq_slot_manager import SeqSlotManager

        orig_prepare_seq = SeqSlotManager.prepare_resources

        def _k31_prepare_seq(self, batch):
            for req, _ in getattr(batch, "_k31_dispatched_claims", ()):
                slot = getattr(req, "_k31_pp_reserved_seq_slot", None)
                if slot is not None:
                    assert self.slot_manager.get_slot(req.request_id) == slot
                    req.seq_slot = req.py_seq_slot = slot
                    req._k31_pp_reserved_seq_slot = None
                    if req.return_perf_metrics:
                        req.set_first_scheduled_time()
            return orig_prepare_seq(self, batch)

        def _k31_revert_chunks(self, requests):
            return orig_revert_chunks(
                self, [req for req in requests if not getattr(req, "_k31_pp_reserved_chunk", None)]
            )

        def _k31_revert_alloc(self, batch):
            claims = getattr(batch, "_k31_dispatched_claims", ())
            if not claims:
                return orig_revert_alloc(self, batch)
            # Another attention-DP column can veto this forward. Keep the
            # certified first chunks pinned until their next dispatch while
            # reverting ordinary speculative growth for all other requests.
            kept = {req.request_id for req, _ in claims}
            other = copy(batch)
            other.reset_context_requests(
                [req for req in batch.context_requests if req.request_id not in kept]
            )
            orig_revert_alloc(self, other)
            for req, plan in claims:
                req._k31_pp_reserved_chunk = plan
            self._num_skipped_forward_ctx_chunks += len(claims)

        orig_uncached_tokens = KVCacheV2Scheduler._uncached_tokens
        orig_split_starved = KVCacheV2Scheduler._split_starved_ctx

        def _k31_split_starved_ctx(self, pending_ctx):
            """Keep at most ``TRTLLM_K31_MAX_STARVED_REQS`` (default 1) oldest starved request in
            ``starved_ctx`` per iteration on PP>1 context schedulers, reserving at most 25% of the
            chunk budget for starved long prompts while short high-hit returning turns continue
            without HoL blocking."""
            if getattr(self, "_k31_pp_forced_mixed_chunks", None) is not None:
                # Stage 0 already chose exact chunk sizes for this forced mixed-batch replay;
                # bypass local follower starvation holds so differing ages cannot reject them.
                return list(pending_ctx), []
            others, starved = orig_split_starved(self, pending_ctx)
            if (
                not starved
                or not _has_real_pp(getattr(self.kv_cache_manager, "mapping", None))
                or not _PP_RUNTIME_CFG["context_role"]
            ):
                return others, starved
            max_starved = int(_PP_RUNTIME_CFG["max_starved_reqs"])
            if max_starved <= 0 or len(starved) <= max_starved:
                return others, starved
            return others + starved[max_starved:], starved[:max_starved]

        def _k31_uncached_tokens(self, req, *, local_only: bool = False) -> int:
            """Cache per-request ``probe_context_reuse`` across scheduler passes for a short
            window (default 16 iters, env ``TRTLLM_K31_PROBE_CACHE_ITERS``) on Stage-0 PP>1
            context schedulers."""
            if (
                not _has_real_pp(getattr(self.kv_cache_manager, "mapping", None))
                or not _PP_RUNTIME_CFG["context_role"]
            ):
                return orig_uncached_tokens(self, req, local_only=local_only)
            if getattr(req, "_k31_pp_reserved_chunk", None):
                return 0
            if not req.is_first_context_chunk:
                return req.context_remaining_length
            rid = req.py_request_id
            if rid in self._reuse_probes:
                reusable = self._reuse_probes[rid]
            else:
                ttl = int(_PP_RUNTIME_CFG["probe_cache_iters"])
                cache = getattr(self, "_k31_probe_ttl_cache", None)
                if cache is None:
                    cache = {}
                    self._k31_probe_ttl_cache = cache
                now_it = getattr(self, "_sched_iter", 0)
                planner = getattr(self, "_prefix_wait_planner", None)
                is_waiter = planner is not None and rid in getattr(planner, "_wait_passes", ())
                min_gain = int(getattr(planner, "_min_gain_tokens", 4096) or 4096)
                if ttl > 1 and not is_waiter:
                    entry = cache.get(rid)
                    if entry is not None and (
                        (now_it - entry[0]) < ttl
                        or (
                            entry[1] is not None
                            and entry[1] > 0
                            and getattr(req, "prompt_len", 0) - entry[1] < min_gain
                        )
                    ):
                        reusable = entry[1]
                    else:
                        reusable = self.kv_cache_manager.probe_context_reuse(req)
                        cache[rid] = (now_it, reusable)
                        if len(cache) > 4096:
                            cutoff = now_it - ttl
                            stale = [k for k, v in cache.items() if v[0] <= cutoff]
                            for k in stale:
                                cache.pop(k, None)
                else:
                    return orig_uncached_tokens(self, req, local_only=local_only)
            if reusable is not None:
                limit = self.kv_cache_manager.context_reuse_claim_limit(req)
                if limit is not None:
                    reusable = min(reusable, limit)
            self._reuse_probes[rid] = reusable
            return orig_uncached_tokens(self, req, local_only=local_only)

        def _k31_fail_scheduler_requests(self, scheduled_batch):
            # Fresh reservations carry their own column-local completion vote.
            # Existing chunks can enter the pipeline while that vote is pending.
            if (
                getattr(self, "_is_kv_manager_v2", False)
                and getattr(self.dist, "pp_size", 1) > 1
                and _PP_RUNTIME_CFG["context_role"]
            ):
                if getattr(scheduled_batch, "_k31_async_claims", False):
                    dispatched = []
                    for req in scheduled_batch.context_requests:
                        plan = getattr(req, "_k31_pp_reserved_chunk", None)
                        if plan is not None:
                            dispatched.append((req, plan))
                            req._k31_pp_reserved_chunk = None
                    scheduled_batch._k31_dispatched_claims = dispatched
                    sync_claims = getattr(scheduled_batch, "_k31_sync_ctx_claims", ())
                    if sync_claims:
                        _agree_pp_context_reuse(
                            self.scheduler, scheduled_batch, self.dist, reuse_ids=sync_claims
                        )
                    _queue_pp_admissions(self.scheduler, scheduled_batch, self.dist)
                    if not sync_claims and (
                        scheduled_batch.context_requests
                        or scheduled_batch.encoder_requests
                        or scheduled_batch.generation_requests
                    ):
                        self.scheduler._k31_pp_sync_refusals = 0
                    counts = getattr(self.scheduler, "_k31_pp_admit_counts", None)
                    if counts and self.iter_counter % 100 == 0:
                        if self.dist.is_first_pp_rank:
                            logger.info(
                                "[K31_PP_ADMIT] rank=%d iter=%d pp_admit_ok=%d pp_admit_cap=%d "
                                "pp_admit_recomp=%d pp_admit_refuse=%d",
                                self.dist.rank,
                                self.iter_counter,
                                counts["ok"],
                                counts["cap"],
                                counts["recomp"],
                                counts["refuse"],
                            )
                        counts.clear()
                else:
                    _agree_pp_context_reuse(self.scheduler, scheduled_batch, self.dist)
                # Under ADP PP>1 context-only serving, Stage 0 broadcasts `failed_requests`
                # in `SerializableSchedulerOutput` and followers never append local failures,
                # so `failed_requests` and `_pending_scheduler_failures` match across all PP
                # stages on every microbatch. Skipping `orig_fail_sched` while both are empty
                # avoids a 64-tick blocking `pp_allgather` pipeline drain on the healthy path,
                # while keeping full consensus and terminal retirement once a failure arrives.
                if (
                    getattr(self, "enable_attention_dp", False)
                    and getattr(self.dist, "cp_size", 1) == 1
                    and not scheduled_batch.failed_requests
                    and not getattr(self, "_pending_scheduler_failures", None)
                ):
                    return
            return orig_fail_sched(self, scheduled_batch)

        def _k31_to_scheduler_result(self, active_requests):
            scheduled_requests, fitting, num_fit = orig_to_sched(self, active_requests)
            proposal_ids = getattr(self, "_k31_pp_proposal_ids", ())
            if proposal_ids:
                by_id = {req.request_id: req for req in active_requests}
                scheduled_requests._k31_pp_proposals = tuple(by_id[rid] for rid in proposal_ids)
            if hasattr(self, "_k31_pp_claim_slots"):
                scheduled_requests._k31_pp_claim_slots = self._k31_pp_claim_slots
            chunks = getattr(self, "_k31_ctx_chunks", None)
            if chunks is not None:
                scheduled_requests._k31_ctx_chunks = chunks
                scheduled_requests._k31_ctx_lookup_points = getattr(
                    self, "_k31_ctx_lookup_points", {}
                )
                scheduled_requests._k31_async_claims = getattr(self, "_k31_async_claims", False)
                if hasattr(self, "_k31_reused_ctx"):
                    scheduled_requests._k31_reused_ctx = self._k31_reused_ctx
                if hasattr(self, "_k31_sync_ctx_claims"):
                    scheduled_requests._k31_sync_ctx_claims = self._k31_sync_ctx_claims
                if hasattr(self, "_k31_pp_settled_rejected_ids"):
                    scheduled_requests._k31_pp_settled_rejected_ids = (
                        self._k31_pp_settled_rejected_ids
                    )
                if hasattr(self, "_k31_pp_suspended_ids"):
                    scheduled_requests._k31_pp_suspended_ids = self._k31_pp_suspended_ids
                if hasattr(self, "_k31_pp_s0_pending_ids"):
                    scheduled_requests._k31_pp_s0_pending_ids = self._k31_pp_s0_pending_ids
            return scheduled_requests, fitting, num_fit

        SerializableSchedulerOutput.from_scheduler_result = _k31_from_scheduler_result
        SerializableSchedulerOutput.to_scheduler_result = _k31_to_scheduler_result
        PyExecutor._pp_schedule_and_propagate = _k31_pp_schedule_and_propagate
        PyExecutor._update_v2_context_resources = _k31_update_context
        SeqSlotManager.prepare_resources = _k31_prepare_seq
        PyExecutor._revert_context_chunks = _k31_revert_chunks
        PyExecutor._revert_unexecuted_alloc = _k31_revert_alloc
        PyExecutor._fail_scheduler_requests = _k31_fail_scheduler_requests
        KVCacheV2Scheduler._try_schedule_context = _k31_try_context
        KVCacheV2Scheduler._advance_ctx_srpt_clock = _k31_srpt_clock
        KVCacheV2Scheduler.schedule_request = _k31_v2_schedule_request
        KVCacheV2Scheduler._suspend_request = _k31_v2_suspend_request
        KVCacheV2Scheduler._uncached_tokens = _k31_uncached_tokens
        KVCacheV2Scheduler._split_starved_ctx = _k31_split_starved_ctx
        PyExecutor._k31_pp_v2_schedule_sync_patched = True
        logger.info(
            "Kimi K3.1 PP4 overlap hook: enabled Stage-0 V2 KV schedule following and pinned first-chunk agreement, "
            "cached shortest-first reuse probes, capped starved-ctx hold to 1 req (25%%), "
            "and disabled context-only PP failure-vote drain"
        )

    # Deduplicate redundant `reap_context_sends(0)` inside `_send_kv_async` on PP>1 context-only
    # disagg since `_handle_executed_batch` calls it immediately after `_handle_responses`.
    if os.environ.get("TRTLLM_K31_PP_DEDUP_CTX_REAP", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    ) and not getattr(PyExecutor, "_k31_pp_dedup_reap_patched", False):
        orig_send_kv_async = PyExecutor._send_kv_async

        def _k31_send_kv_async(self, scheduled_requests):
            if getattr(self.dist, "pp_size", 1) > 1 and _PP_RUNTIME_CFG["context_role"]:
                self.disagg.send_completed_context(
                    [
                        request
                        for request in scheduled_requests
                        if not getattr(request, "py_nonfinite_logits", False)
                    ]
                )
                self._save_kv_to_connector_async(scheduled_requests)
                return
            return orig_send_kv_async(self, scheduled_requests)

        PyExecutor._send_kv_async = _k31_send_kv_async
        PyExecutor._k31_pp_dedup_reap_patched = True
        logger.info(
            "Kimi K3.1 PP4 overlap hook: deduplicated redundant reap_context_sends(0) inside "
            "PyExecutor._send_kv_async"
        )

    # Fast-path DisaggTransferCoordinator.handle_errors_synced on PP>1 context-only ADP with a
    # 1-int64 `tp_allgather_int64` check before falling back to pickled dict gather.
    try:
        from tensorrt_llm._torch.disaggregation.orchestration.coordinator import (
            DisaggTransferCoordinator,
        )
    except Exception:
        DisaggTransferCoordinator = None
    if DisaggTransferCoordinator is not None and not getattr(
        DisaggTransferCoordinator, "_k31_pp_fast_err_vote_patched", False
    ):
        orig_handle_errors_synced = DisaggTransferCoordinator.handle_errors_synced
        orig_handle_timeouts = DisaggTransferCoordinator.handle_timeouts_synced

        def _k31_handle_timeouts(self):
            if (
                _PP_RUNTIME_CFG["merge_host"]
                and getattr(self, "_k31_pp_defer_timeout", False)
                and not self.inflight_cancel_active()
            ):
                # The loop-head error vote precedes request activation and the stop decision.
                return
            return orig_handle_timeouts(self)

        def _k31_handle_errors_synced(self):
            if (
                self._enable_attention_dp
                and getattr(self._dist, "pp_size", 1) > 1
                and self._dist.world_size != 1
                and _PP_RUNTIME_CFG["context_role"]
                and not self.inflight_cancel_active()
            ):
                pending_ids = self.take_pending_context_failures()
                has_local = bool(pending_ids) or bool(self._retiring_gen_receives)
                if not has_local:
                    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState

                    for req in self._registry.active_requests():
                        if req.state == LlmRequestState.DISAGG_TRANS_ERROR:
                            has_local = True
                            break
                if pending_ids:
                    self._pending_ctx_transfer_failures.update(pending_ids)
                if not _pp_vote_transfer_errors(self, has_local, _PP_RUNTIME_CFG["merge_host"]):
                    self._fleet_has_retiring_gen_receives = False
                    return False
            return orig_handle_errors_synced(self)

        DisaggTransferCoordinator.handle_timeouts_synced = _k31_handle_timeouts
        DisaggTransferCoordinator.handle_errors_synced = _k31_handle_errors_synced
        DisaggTransferCoordinator._k31_pp_fast_err_vote_patched = True
        logger.info(
            "Kimi K3.1 PP4 overlap hook: fast int64 error vote in "
            "DisaggTransferCoordinator.handle_errors_synced"
        )

    # Optional per-phase CPU timer for PP4 context workers (TRTLLM_K31_PP_PHASE_TIMING=1).
    if os.environ.get("TRTLLM_K31_PP_PHASE_TIMING", "0") == "1" and not getattr(
        PyExecutor, "_k31_pp_phase_timing_patched", False
    ):
        orig_fetch = PyExecutor._fetch_and_activate_new_requests
        orig_sched_prop_t = PyExecutor._pp_schedule_and_propagate
        orig_can_queue_t = PyExecutor._can_queue
        orig_prep_in_t = DecoderInputPreparer.prepare_inputs
        orig_adp_counts_t = DecoderInputPreparer._get_all_rank_num_tokens_and_spec_counts
        orig_head_vote_t = DisaggTransferCoordinator.handle_errors_synced

        from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManager

        extra_children = {
            "flush_responses": (PyExecutor, "_flush_pending_transfer_responses"),
            "cancel": (PyExecutor, "_handle_canceled_requests"),
            "guided_errors": (PyExecutor, "_handle_capturable_guided_decoder_errors"),
            "acceptance": (PyExecutor, "_update_batch_acceptance_rate"),
            "update_gen": (PyExecutor, "_update_v2_generation_resources"),
            "remove_inflight": (PyExecutor, "_remove_inflight_ids"),
            "check_timeouts": (DisaggTransferCoordinator, "check_transfer_timeouts"),
            "kv_stats": (PyExecutor, "_commit_kv_cache_stats"),
            "iter_stats": (PyExecutor, "_process_iter_stats"),
            "flush_stats": (PyExecutor, "_flush_iter_stats_synced"),
        }
        children = {
            **extra_children,
            "updv2": (PyExecutor, "_update_v2_context_resources"),
            "sendkv": (PyExecutor, "_send_kv_async"),
            "hresp": (PyExecutor, "_handle_responses"),
            "in_copy_wait": (PyExecutor, "_wait_for_model_engine_input_copy"),
            "upd_req": (PyExecutor, "_update_requests"),
            "reap_sends": (DisaggTransferCoordinator, "reap_context_sends"),
            "term_ring": (DisaggPPTerminationHandler, "terminate_pending_requests"),
            "timeout_vote": (DisaggTransferCoordinator, "handle_timeouts_synced"),
            "upd_res": (ResourceManager, "update_resources"),
        }

        def _empty_pt():
            return {
                "n": 0,
                "fetch": 0.0,
                "sched": 0.0,
                "canq": 0.0,
                "prep": 0.0,
                "adpc": 0.0,
                "hexec": 0.0,
                "loop_error_vote": 0.0,
                **dict.fromkeys(children, 0.0),
                "max_fetch": 0.0,
                "max_sched": 0.0,
                "max_canq": 0.0,
                "max_adpc": 0.0,
                "max_hexec": 0.0,
            }

        def _acc(exec_self, key: str, dt_ms: float) -> None:
            st = getattr(exec_self, "_k31_pt_stats", None)
            if st is None:
                st = _empty_pt()
                exec_self._k31_pt_stats = st
            st[key] += dt_ms
            mk = f"max_{key}"
            if mk in st and dt_ms > st[mk]:
                st[mk] = dt_ms

        current_executor: ContextVar[PyExecutor | None] = ContextVar(
            "k31_pp_phase_executor", default=None
        )

        def _t_head_vote(self):
            start = _time.perf_counter()
            try:
                return orig_head_vote_t(self)
            finally:
                executor = current_executor.get()
                if executor is not None and executor.disagg is self:
                    _acc(executor, "loop_error_vote", (_time.perf_counter() - start) * 1000)

        def _t_fetch(self, *args, **kwargs):
            current_executor.set(self)
            t0 = _time.perf_counter()
            r = orig_fetch(self, *args, **kwargs)
            _acc(self, "fetch", (_time.perf_counter() - t0) * 1000.0)
            return r

        def _t_sched(self, microbatch_id):
            t0 = _time.perf_counter()
            r = orig_sched_prop_t(self, microbatch_id)
            _acc(self, "sched", (_time.perf_counter() - t0) * 1000.0)
            return r

        def _t_prep_in(self, *args, **kwargs):
            t0 = _time.perf_counter()
            r = orig_prep_in_t(self, *args, **kwargs)
            ex = current_executor.get()
            if ex is not None:
                _acc(ex, "prep", (_time.perf_counter() - t0) * 1000.0)
            return r

        def _t_adp_counts(self, *args, **kwargs):
            t0 = _time.perf_counter()
            r = orig_adp_counts_t(self, *args, **kwargs)
            ex = current_executor.get()
            if ex is not None:
                _acc(ex, "adpc", (_time.perf_counter() - t0) * 1000.0)
            return r

        def _t_canq(self, scheduled_batch):
            t0 = _time.perf_counter()
            r = orig_can_queue_t(self, scheduled_batch)
            _acc(self, "canq", (_time.perf_counter() - t0) * 1000.0)
            st = self._k31_pt_stats
            st["n"] += 1
            if st["n"] >= 100 and _is_pp_phase_timing_rank(self.dist.rank, self.dist.tp_rank):
                n = st["n"]
                logger.info(
                    "[K31_PP_PHASE][RANK %d] iter=%d avg_ms(n=%d): fetch=%.1f(m=%.0f) "
                    "sched=%.1f(m=%.0f) canq=%.1f(m=%.0f) prep=%.1f adpc=%.1f(m=%.0f) "
                    "hexec=%.1f(m=%.0f)[updv2=%.1f sendkv=%.1f hresp=%.1f] "
                    "in_copy_wait=%.2f upd_req=%.2f reap_sends=%.2f term_ring=%.2f "
                    "timeout_vote=%.2f upd_res=%.2f loop_error_vote=%.3f %s",
                    self.dist.rank,
                    self.iter_counter,
                    n,
                    st["fetch"] / n,
                    st["max_fetch"],
                    st["sched"] / n,
                    st["max_sched"],
                    st["canq"] / n,
                    st["max_canq"],
                    st["prep"] / n,
                    st["adpc"] / n,
                    st["max_adpc"],
                    st["hexec"] / n,
                    st["max_hexec"],
                    st["updv2"] / n,
                    st["sendkv"] / n,
                    st["hresp"] / n,
                    st["in_copy_wait"] / n,
                    st["upd_req"] / n,
                    st["reap_sends"] / n,
                    st["term_ring"] / n,
                    st["timeout_vote"] / n,
                    st["upd_res"] / n,
                    st["loop_error_vote"] / n,
                    " ".join(f"{name}={st[name] / n:.3f}" for name in extra_children),
                )
                self._k31_pt_stats = _empty_pt()
            return r

        PyExecutor._fetch_and_activate_new_requests = _t_fetch
        PyExecutor._pp_schedule_and_propagate = _t_sched
        PyExecutor._can_queue = _t_canq
        _install_executed_batch_timers(PyExecutor, children, _acc)
        DisaggTransferCoordinator.handle_errors_synced = _t_head_vote
        DecoderInputPreparer.prepare_inputs = _t_prep_in
        DecoderInputPreparer._get_all_rank_num_tokens_and_spec_counts = _t_adp_counts
        PyExecutor._k31_pp_phase_timing_patched = True


# Each row selects a distinct cuBLAS kernel for the token-major 96-head value projection on SM103.
# fmt: off
_PP_VALUE_BMM_ROWS = (
    1, 9, 17, 33, 49, 65, 81, 97, 129, 145, 177, 193, 209, 241, 257, 273, 289, 321, 337,
    353, 385, 401, 433, 481, 497, 529, 577, 593, 625, 673, 689, 769, 785, 817, 865, 961,
    977, 1057, 1073, 1089, 1153, 1169, 1201, 1249, 1281, 1329, 1345, 1361, 1393, 1409,
    1537, 1553, 1569, 1617, 1633, 1697, 1969, 1985, 2049, 2113, 2401, 2465, 2817, 4097,
    5873,
)
# fmt: on


def _prewarm_pp_value_bmm(weight: torch.Tensor, max_rows: int) -> None:
    """Warm the token-major input and output descriptors used by sparse MLA value absorption."""
    rows = tuple(n for n in _PP_VALUE_BMM_ROWS if n <= max_rows)
    if not rows:
        return
    latent = weight.new_zeros((rows[-1], 128, 512))[:, :96]
    output = weight.new_empty((rows[-1], 96, 128))
    value = weight.transpose(1, 2)
    for n in rows:
        torch.bmm(latent[:n].transpose(0, 1), value, out=output[:n].transpose(0, 1))


def prewarm_pp_context_kernels(
    config=None,
    *,
    fused_gnq: bool = False,
    packed_gnq: bool = False,
    prefill_mix: bool = False,
    shared_mx: bool = False,
    pp4_prefill_max_rows: int = 0,
) -> None:
    """Precompile and load large-context Triton/CuTe kernels on every PP rank at startup.

    Under PP>1, a first-time ``cuModuleLoadData`` during serving blocks until all in-flight GPU
    kernels complete, which deadlocks against concurrent ``ncclSend``/``ncclRecv`` kernels queued
    by adjacent PP stages. Prewarming every large-context variant here guarantees zero mid-serving
    module loads on all ranks.
    """
    try:
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.ssm.reset_recurrent_state_rows import (
            reset_recurrent_state_rows as _reset_ssm,
        )
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.ssm.rms_norm_gated import (
            rms_norm_gated_token_major as _rms_gated,
        )
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dep_mla_ctx_q_fp8 import (
            dep_mla_ctx_q_fp8 as _ctx_q_fp8,
        )
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dep_mla_ctx_q_fp8 import (
            dep_mla_ctx_q_fp8_and_pad_pe as _ctx_q_fp8_pad_pe,
        )
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.strict_accept import (
            strict_accept as _strict_accept,
        )

        from ..gemm import ctx_cublas_mxfp8 as _cm8
        from . import jit_prewarm as _jp

        device = torch.device("cuda", torch.cuda.current_device())
        heads = 96
        hd = 128

        # 1. Prewarm reset_recurrent_state_rows for both large_context=False and True.
        ssm = torch.zeros((2, heads, hd, hd), dtype=torch.float32, device=device)
        conv = torch.zeros((2, 3 * heads * hd, 3), dtype=torch.bfloat16, device=device)
        slots = torch.tensor([0], dtype=torch.int32, device=device)
        has_init = torch.tensor([False], dtype=torch.bool, device=device)
        _reset_ssm(ssm, slots, has_init, large_context=False)
        _reset_ssm(ssm, slots, has_init, large_context=True)
        _reset_ssm(ssm, slots, has_init, conv, large_context=False)
        if pp4_prefill_max_rows:
            _jp.prewarm_pp_kda_reset(ssm, slots, has_init)
        del ssm, conv, slots, has_init

        # 2. Prewarm rms_norm_gated_token_major for large_context=False and True.
        x = torch.zeros((16 * heads, hd), dtype=torch.bfloat16, device=device)
        z = torch.zeros((16, heads, hd), dtype=torch.bfloat16, device=device)
        w = torch.ones((hd,), dtype=torch.float32, device=device)
        for lc in (False, True):
            _rms_gated(x, z, w, 1e-5, gate_activation="sigmoid", large_context=lc)
        del x, z, w
        if pp4_prefill_max_rows:
            _jp.prewarm_pp_kda_output_norm(device, pp4_prefill_max_rows)

        if fused_gnq:
            _jp.prewarm_pp_kda_gnq(device, packed_gnq)

        if prefill_mix:
            from ....ops.norm.rubin_attn_res_add_rmsnorm_persistent_x import (
                rubin_attn_res_add_rmsnorm_persistent_x,
            )

            prefix = torch.zeros((16, 7168), dtype=torch.bfloat16, device=device)
            bank = prefix.new_zeros((8, 16, 7168))
            weight = prefix.new_ones(7168)
            for count in range(1, 9):
                addends = (
                    ((prefix, prefix), (prefix, None), (None, None))
                    if shared_mx
                    else ((prefix, prefix),)
                )
                for first, second in addends:
                    rubin_attn_res_add_rmsnorm_persistent_x(
                        prefix,
                        first,
                        second,
                        bank[:count],
                        weight,
                        weight,
                        weight,
                        1e-5,
                        1e-5,
                        mx=True,
                    )

        # 3. Compile and load the packed convolution for one to five requests at every supported width.
        if torch.cuda.get_device_capability(device) == (10, 3):
            _jp.prewarm_packed_conv()

        # 4. Prewarm FP8 MLA context Q pack / fill Triton kernels (_prepare_fp8_ctx_q).
        _fq = torch.zeros((8, 128, 576), dtype=torch.bfloat16, device=device)
        _qq = torch.empty_like(_fq, dtype=torch.float8_e4m3fn)
        _qpe = torch.zeros((8, 96, 64), dtype=torch.bfloat16, device=device)
        _ctx_q_fp8(_qq, _fq)
        _ctx_q_fp8_pad_pe(_qq, _fq, _qpe)
        del _fq, _qq, _qpe

        # 5. Prewarm Stage-3 strict_accept Triton kernel.
        for _k in (4, 5, 7):
            _tt = torch.zeros((1 + _k + 1,), dtype=torch.int32, device=device)
            _dt = torch.zeros((1, _k), dtype=torch.int32, device=device)
            _strict_accept(_tt, _dt, 1, 2)
            del _tt, _dt

        # 6. Prewarm cuBLASLt BF16 strided-batched GEMM (bmm_out) for odd-M context shapes.
        _bmm_heads = int(getattr(config, "num_attention_heads", heads))
        _bmm_nope = int(getattr(config, "qk_nope_head_dim", hd))
        _bmm_lora = int(getattr(config, "kv_lora_rank", 512))
        _bmm_v = int(getattr(config, "v_head_dim", hd))
        _bmm_w1 = torch.zeros(
            (_bmm_heads, _bmm_nope, _bmm_lora), dtype=torch.bfloat16, device=device
        )
        _bmm_w2 = torch.zeros((_bmm_heads, _bmm_lora, _bmm_v), dtype=torch.bfloat16, device=device)
        for _m in (64, 1025, 4096, 8153, 8192, 12233, 12246, 12257, 12288):
            _a1 = torch.zeros((_bmm_heads, _m, _bmm_nope), dtype=torch.bfloat16, device=device)
            _o1 = torch.empty((_bmm_heads, _m, _bmm_lora), dtype=torch.bfloat16, device=device)
            torch.bmm(_a1, _bmm_w1, out=_o1)
            _o2 = torch.empty((_bmm_heads, _m, _bmm_v), dtype=torch.bfloat16, device=device)
            torch.bmm(_o1, _bmm_w2, out=_o2)
            del _a1, _o1, _o2
        warm_pp4_rows = (
            0 < pp4_prefill_max_rows <= 10240
            and torch.cuda.get_device_capability(device) == (10, 3)
            and torch.cuda.get_device_properties(device).multi_processor_count == 152
        )
        if warm_pp4_rows and (_bmm_heads, _bmm_nope, _bmm_lora, _bmm_v) == (96, 128, 512, 128):
            _prewarm_pp_value_bmm(_bmm_w1, pp4_prefill_max_rows)
        del _bmm_w1, _bmm_w2

        # 7. Prewarm cuBLASLt block-scaled MXFP8 GEMMs (_scaled_mm) across all DEP shapes.
        _dep_m8_shapes = (
            (49152, 7168),
            (7168, 12288),
            (12288, 7168),
            (7168, 6144),
            (224, 7168),
        )
        if _cm8.ctx_cublas_min_rows() > 0:
            for _n, _k in _dep_m8_shapes:
                _w = torch.zeros((_n, _k), dtype=torch.float8_e4m3fn, device=device)
                _ws = torch.full(
                    ((-(-_n // 128) * (_k // 128) * 512),),
                    127,
                    dtype=torch.uint8,
                    device=device,
                )
                for _m in (4096, 8153, 8192, 12233, 12246, 12288):
                    _x = torch.zeros((_m, _k), dtype=torch.bfloat16, device=device)
                    _cm8.nv_mxfp8_project(_x, _w, _ws)
                    del _x
                if warm_pp4_rows and (_n, _k) == (49152, 7168):
                    _cm8.prewarm_qkvg_row_families(_w, _ws, pp4_prefill_max_rows)
                del _w, _ws

        # 8. Prewarm CuTe DSL R128c4 MXFP8 activation quant, low/mid-M MXFP8 (incl.
        #    (224, 7168)), FlashInfer cute-dsl ctx MXFP8 GEMM (M=257..2047), KDA BT16
        #    chunked prefill (both with/without checkpoints), and GVR prefill.
        _dep_shapes_set = set(_dep_m8_shapes)
        _jp.prewarm_mxfp8(_dep_shapes_set, {(7168, 6144), (7168, 12288)}, launch=True)
        _jp.prewarm_flashinfer_ctx(_dep_shapes_set)
        _jp.prewarm_gvr_prefill()

        from tensorrt_llm._torch.custom_ops.cute_dsl_kimi_k3_custom_ops import (
            _compile_prefill as _compile_kda_prefill_base,
        )
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.ssm.rubin_kda_prefill_ops import (
            _compile_prefill as _compile_kda_prefill,
        )

        gate_lower_bound = -5.0
        lin_cfg = getattr(config, "linear_attn_config", None)
        if lin_cfg is None and hasattr(config, "text_config"):
            lin_cfg = getattr(config.text_config, "linear_attn_config", None)
        if isinstance(lin_cfg, dict) and lin_cfg.get("gate_lower_bound") is not None:
            gate_lower_bound = float(lin_cfg["gate_lower_bound"])
        for _bt_mode in ("auto", "engine"):
            _compile_kda_prefill_base(device, torch.float32, gate_lower_bound, _bt_mode)
        for _indexed in (False, True):
            _compile_kda_prefill(
                device, torch.float32, gate_lower_bound, indexed_checkpoints=_indexed
            )

        torch.cuda.current_stream(device).synchronize()
        logger.info(
            "Kimi K3.1 PP4 startup prewarm: compiled/loaded large-context Triton, FP8 ctx Q, "
            "strict_accept, & CuTe KDA kernels"
        )
    except Exception as exc:
        logger.warning("Kimi K3.1 PP4 startup prewarm skipped: %s", exc)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-level host/runtime hooks and ``device_copy.CopyPlan`` for Mistral Large 4 deployments.

Provides unified :class:`RuntimeHooks` and :class:`CopyPlan` builders shared across TP, TEP,
and DEP ModelCores without cross-ModelCore imports or model-specific boolean fields on
:class:`RuntimeHooks`:

- Shared executor thread pinning via ``RuntimeHooks.executor_thread_pin_cores=1``
  (handled by ``pyexecutor/host_stall.py::arm_executor_thread``, honoring
  ``TRTLLM_EXECUTOR_THREAD_PIN_CORES`` and ``TLLM_NUMA_AWARE_WORKER_AFFINITY``);
- GPU-local NUMA pinned staging buffers via ``RuntimeHooks.numa_local_pinned_buffers=True``
  for the stock copy pack, steady MTP staging, and standard V2 KV block tables;
- 200 us Python thread switch interval and optional post-warmup GC freeze/disable
  lifecycle (:class:`Ml4ExecutorEvents`);
- :class:`MistralLarge4PerfCacheManager` (subclass of :class:`MistralLarge4CacheManager`)
  preserving the owner-only ``fp8_ds_mla`` latent pool, static non-TTL retention filter,
  HBM-aware admission capacity registration, and opt-in sparse handoff subclasses;
- Single-launch Triton :func:`fused_spec_offsets_op` plugged into
  ``RuntimeHooks.spec_offsets_op``;
- Opt-in :func:`build_ml4_copy_plan` (SM103) and :func:`build_sm107_copy_plan` (SM107)
  merging per-step decoder, DSA metadata, and speculative H2D/D2D copies into the
  in-graph early-copy pack with row-level ``changed_span`` tracking on DSA block tables.

Invocation lifecycle: each SM103/SM107 ModelCore assigns ``self.runtime_hooks`` and
``self.copy_plan`` in ``__init__``; ``PyExecutor`` / ``DecoderRunner`` read them via
``runtime_hooks_of(model)`` and ``copy_plan_of(model)`` at KV-cache creation
(``pyexecutor/_util.py``, ``engine/model_setup.py``), decoder runner init
(``engine/runners/decoder/{runner,inputs,metadata}.py``), executor lifecycle boundaries
(``py_executor.py``: ``after_warmup``, ``before_overlap_loop``, ``at_shutdown``), and
per-step decode input preparation (``inputs.py``: ``spec_offsets_op``, ``device_copy``).
"""

from __future__ import annotations

import copy
import gc
import math
import sys
import weakref
from collections import OrderedDict
from dataclasses import replace
from typing import List, Optional, Sequence

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.cache_manager import (
    MistralLarge4CacheManager,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.sparse_layout import (
    SUPPORTED_SPARSE_HANDOFF_DEPTH,
    SUPPORTED_SPARSE_HANDOFF_DEPTHS,
    requested_sparse_handoff_depth,
    requested_sparse_prefetch_followers,
    resolved_disagg_role,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.dspark.ctx_ops import (
    fused_spec_offsets_op,
)
from tensorrt_llm._torch.pyexecutor.device_copy import CopyPlan, CopySite, InGraph
from tensorrt_llm._torch.pyexecutor.runtime_hooks import QuadraticKvCostBudget, RuntimeHooks
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import (
    KV_BALANCE_WINDOW,
    plan_kv_balanced_admission,
)
from tensorrt_llm.bindings.executor import KvCacheRetentionConfig
from tensorrt_llm.logger import logger

__all__ = [
    "GIL_SWITCH_US",
    "MistralLarge4PerfCacheManager",
    "MistralLarge4SparseHandoffDepth3PrefetchPerfCacheManager",
    "MistralLarge4SparseHandoffDepth12PerfCacheManager",
    "MistralLarge4SparseHandoffDepth12PrefetchPerfCacheManager",
    "MistralLarge4SparseHandoffDepth24PerfCacheManager",
    "MistralLarge4SparseHandoffDepth24PrefetchPerfCacheManager",
    "MistralLarge4SparseHandoffDepth33PerfCacheManager",
    "MistralLarge4SparseHandoffDepth33PrefetchPerfCacheManager",
    "MistralLarge4SparseHandoffDepth39PerfCacheManager",
    "MistralLarge4SparseHandoffDepth39PrefetchPerfCacheManager",
    "MistralLarge4SparseHandoffDepth45PerfCacheManager",
    "MistralLarge4SparseHandoffDepth45PrefetchPerfCacheManager",
    "MistralLarge4SparseHandoffPerfCacheManager",
    "Ml4ExecutorEvents",
    "Ml4HbmAwareAdmissionPlanner",
    "build_dep_runtime_hooks",
    "build_ml4_copy_plan",
    "build_sm107_copy_plan",
    "build_tep_runtime_hooks",
    "build_tp_runtime_hooks",
    "fused_spec_offsets_op",
    "resolve_dep_kv_cache_manager_cls",
]

_LOG = "ML4 runtime"

# Python thread switch interval while serving (interpreter default is 5000 us).
GIL_SWITCH_US = 200.0

# Keep each int64 speculative RNG upload within 8 KiB (1024 int64 entries),
# including expanded verify rows, so the in-graph replay window (16 KiB) does
# not overflow on large batches.
_MAX_MERGED_RNG_ROWS = 1024

_SPEC_RNG_SITES: frozenset[CopySite] = frozenset(
    {
        CopySite.SPEC_RNG_REQUEST_SEEDS,
        CopySite.SPEC_RNG_REQUEST_OFFSETS,
        CopySite.SPEC_RNG_SEEDS,
        CopySite.SPEC_RNG_OFFSETS,
    }
)

# Per-step copies that no device work reads before the decode graph replay (or
# before DSA/decoder internal device_copy.barrier() points).
_ML4_BASE_MERGED_SITES: frozenset[CopySite] = frozenset(
    {
        CopySite.GRAPH_INPUT_IDS,
        CopySite.GRAPH_POSITION_IDS,
        CopySite.INPUT_IDS,
        CopySite.INPUT_DRAFT_TOKENS,
        CopySite.INPUT_POSITION_IDS,
        CopySite.ATTN_KV_LENS,
        CopySite.ATTN_PROMPT_LENS,
        CopySite.DSA_BLOCK_TABLE,
        CopySite.DSA_INDEXER_BLOCK_OFFSETS,
        CopySite.DSA_KV_LENS_EXPANDED,
        CopySite.DSA_BLOCK_TABLE_EXPANDED,
        CopySite.DSA_GEN_CACHED_TOKEN_INDPTR,
        CopySite.DSA_GEN_KV_INDPTR,
        CopySite.DSA_REQ_IDX_PER_TOKEN,
        CopySite.DSA_SLOT_MAPPING_FP8,
        CopySite.DSA_SLOT_MAPPING_SCALE,
        CopySite.SPEC_REAL_DRAFT_ROWS,
        CopySite.SPEC_DRAFT_PROB_LENS,
        CopySite.SPEC_BATCH_SLOT_IDS,
        CopySite.SPEC_SLOT_TABLE,
        CopySite.SPEC_LOGPROB_DIVISORS,
        CopySite.SPEC_LOGIT_SHIFT_ROWS,
    }
)

_ML4_CHANGED_SPAN_SITES: frozenset[CopySite] = frozenset(
    {
        CopySite.DSA_BLOCK_TABLE,
        CopySite.DSA_INDEXER_BLOCK_OFFSETS,
    }
)


def build_ml4_copy_plan(
    *,
    use_cuda_graph: bool = True,
    max_batch_size: Optional[int] = None,
    max_draft_len: Optional[int] = None,
) -> CopyPlan:
    """Build the Mistral Large 4 :class:`CopyPlan`.

    Returns an empty plan when CUDA graphs are disabled because ``device_copy``
    only opens its pack on replayed CUDA graphs. Drops speculative RNG sites
    from ``merge`` when expanded verify rows exceed ``_MAX_MERGED_RNG_ROWS``
    so the 16 KiB in-graph replay window stays bounded.
    """
    if not use_cuda_graph:
        return CopyPlan()
    merge = _ML4_BASE_MERGED_SITES
    if (
        max_batch_size is not None
        and max_batch_size > 0
        and max_batch_size * (1 + max(int(max_draft_len or 0), 0)) <= _MAX_MERGED_RNG_ROWS
    ):
        merge = merge | _SPEC_RNG_SITES
    return CopyPlan(
        merge=merge,
        changed_span=_ML4_CHANGED_SPAN_SITES,
        parallel_scatter=True,
        final_flush=InGraph(early_copy=True),
    )


def build_sm107_copy_plan(*, use_cuda_graph: bool = True) -> CopyPlan:
    """Build the SM107 Mistral Large 4 :class:`CopyPlan`.

    Returns an empty plan when CUDA graphs are disabled because ``device_copy``
    only opens its pack on replayed CUDA graphs.
    """
    if not use_cuda_graph:
        return CopyPlan()
    return CopyPlan(
        merge=_ML4_BASE_MERGED_SITES | _SPEC_RNG_SITES,
        changed_span=_ML4_CHANGED_SPAN_SITES,
        parallel_scatter=True,
        final_flush=InGraph(early_copy=True),
    )


class Ml4ExecutorEvents:
    """Executor lifecycle events for Mistral Large 4 serving (``ExecutorEvents``).

    Lowers the Python GIL switch interval during the overlap serving loop, optionally
    freezes/disables cyclic GC after warmup, and restores interpreter state cleanly on
    shutdown. Thread affinity is owned by the shared executor policy
    (``RuntimeHooks.executor_thread_pin_cores``).
    """

    def __init__(
        self,
        *,
        gil_switch_us: float = GIL_SWITCH_US,
        freeze_gc: bool = False,
        disable_gc: bool = False,
    ) -> None:
        self.gil_switch_us = float(gil_switch_us)
        self.freeze_gc = bool(freeze_gc)
        self._disable_gc = bool(disable_gc)
        self._prev_switch_interval: Optional[float] = None
        self._gc_frozen: bool = False
        self._gc_prev_enabled: Optional[bool] = None

    def after_warmup(self) -> None:
        if not self.freeze_gc and not self._disable_gc:
            return
        if self._gc_frozen or self._gc_prev_enabled is not None:
            return
        if self.freeze_gc:
            gc.collect()
            gc.freeze()
            self._gc_frozen = True
        if self._disable_gc:
            self._gc_prev_enabled = gc.isenabled()
            if self._gc_prev_enabled:
                gc.disable()
        logger.info(
            f"{_LOG}: after_warmup gc frozen={self._gc_frozen} disabled={not gc.isenabled()}"
        )

    def before_overlap_loop(self) -> None:
        self._prev_switch_interval = sys.getswitchinterval()
        sys.setswitchinterval(self.gil_switch_us / 1_000_000)
        logger.info(f"{_LOG}: thread switch interval {sys.getswitchinterval() * 1e6:.0f} us")

    def on_iteration(self, iteration: int) -> None:
        del iteration

    def at_shutdown(self) -> None:
        if self._gc_frozen:
            gc.unfreeze()
            self._gc_frozen = False
        if self._gc_prev_enabled is not None:
            if self._gc_prev_enabled:
                gc.enable()
            self._gc_prev_enabled = None
        if self._prev_switch_interval is not None:
            sys.setswitchinterval(self._prev_switch_interval)
            self._prev_switch_interval = None


class MistralLarge4PerfCacheManager(MistralLarge4CacheManager):
    """``MistralLarge4CacheManager`` with static retention and HBM admission capacity registration.

    Preserves the owner-only ``fp8_ds_mla`` latent pool and every layout accessor of
    :class:`MistralLarge4CacheManager`, registers rank HBM capacity with
    :class:`Ml4HbmAwareAdmissionPlanner`, and applies a static non-TTL retention filter on
    disk-backed block-reuse pools so short first-turn prompts drop at HBM instead of
    offloading to Host/Disk.
    """

    AUTO_COLD_TIER_OFFLOAD_MIN_PRIORITY: int = 35
    AUTO_DISK_OFFLOAD_MIN_PRIORITY: int = 45
    RETENTION_DROP_PRIORITY: int = 30
    RETENTION_HOST_ONLY_PRIORITY: int = 40
    RETENTION_KEEP_PRIORITY: int = 50
    RETENTION_SHORT_T0_MAX_TOKENS: int = 16384
    RETENTION_SUBAGENT_T0_PURE_U_MAX_TOKENS: int = 163840
    RETENTION_SEEN_CONV_CAP: int = 65536

    def __init__(self, *args, **kwargs) -> None:
        self._ml4_cold_tier_offload_min_priority: int = 0
        self._ml4_disk_offload_min_priority: int = 0
        self._ml4_seen_conv_ids: OrderedDict[object, None] = OrderedDict()
        super().__init__(*args, **kwargs)
        self._registered_hbm_planners: tuple[Ml4HbmAwareAdmissionPlanner, ...] = ()
        self._maybe_register_hbm_admission_capacity()
        if self._is_static_retention_filter_active():
            logger.info(
                f"{_LOG}: static non-TTL KV retention filter active "
                f"(cold_tier_offload_min_priority={self._ml4_cold_tier_offload_min_priority}, "
                f"disk_offload_min_priority={self._ml4_disk_offload_min_priority}, "
                f"drop_prio={self.RETENTION_DROP_PRIORITY}, "
                f"host_only_prio={self.RETENTION_HOST_ONLY_PRIORITY}, "
                f"keep_prio={self.RETENTION_KEEP_PRIORITY}, "
                f"short_t0_max_tokens={self.RETENTION_SHORT_T0_MAX_TOKENS})"
            )

    def _is_static_retention_filter_active(self) -> bool:
        return (
            getattr(self, "_ml4_cold_tier_offload_min_priority", 0) > self.RETENTION_DROP_PRIORITY
            and getattr(self, "enable_block_reuse", False)
            and not getattr(self, "is_draft", False)
            and not getattr(self, "is_estimating_kv_cache", False)
        )

    def _build_manager_config(
        self,
        kv_cache_config,
        *,
        tokens_per_block: int,
        cache_tiers,
    ):
        auto_retention = (
            getattr(kv_cache_config, "enable_block_reuse", False)
            and not getattr(self, "is_draft", False)
            and not getattr(self, "is_estimating_kv_cache", False)
            and bool(getattr(kv_cache_config, "disk_cache_path", None))
            and getattr(kv_cache_config, "cold_tier_offload_min_priority", None) is None
        )
        disk_offload_min_prio = 0
        tiers_for_build = cache_tiers
        if cache_tiers:
            updated_tiers = []
            for tier in cache_tiers:
                if hasattr(tier, "offload_min_priority"):
                    cur_prio = int(getattr(tier, "offload_min_priority", 0) or 0)
                    if auto_retention and cur_prio == 0:
                        tier = copy.copy(tier)
                        setattr(tier, "offload_min_priority", self.AUTO_DISK_OFFLOAD_MIN_PRIORITY)
                        cur_prio = self.AUTO_DISK_OFFLOAD_MIN_PRIORITY
                    disk_offload_min_prio = max(disk_offload_min_prio, cur_prio)
                updated_tiers.append(tier)
            tiers_for_build = updated_tiers
        config = super()._build_manager_config(
            kv_cache_config,
            tokens_per_block=tokens_per_block,
            cache_tiers=tiers_for_build,
        )
        if auto_retention:
            config = replace(
                config,
                cold_tier_offload_min_priority=self.AUTO_COLD_TIER_OFFLOAD_MIN_PRIORITY,
            )
        self._ml4_cold_tier_offload_min_priority = int(
            getattr(config, "cold_tier_offload_min_priority", 0)
        )
        self._ml4_disk_offload_min_priority = disk_offload_min_prio
        return config

    @staticmethod
    def _conversation_id_for_request(req) -> object:
        conv_params = getattr(req, "py_conversation_params", None)
        return getattr(conv_params, "conversation_id", None) if conv_params is not None else None

    def _mark_conversation_seen(self, conv_id: object) -> bool:
        seen = getattr(self, "_ml4_seen_conv_ids", None)
        if seen is None:
            seen = OrderedDict()
            self._ml4_seen_conv_ids = seen
        if conv_id in seen:
            seen.move_to_end(conv_id)
            return False
        seen[conv_id] = None
        if len(seen) > self.RETENTION_SEEN_CONV_CAP:
            seen.popitem(last=False)
        return True

    def _retention_config_for_request(self, req) -> Optional[KvCacheRetentionConfig]:
        base = super()._retention_config_for_request(req)
        if (
            base is not None
            or getattr(req, "is_dummy", False)
            or not self._is_static_retention_filter_active()
        ):
            return base

        token_range_cls = KvCacheRetentionConfig.TokenRangeRetentionConfig
        min_offload_prio = int(getattr(self, "_ml4_cold_tier_offload_min_priority", 0))
        keep_prio = min(100, max(self.RETENTION_KEEP_PRIORITY, min_offload_prio))
        drop_prio = self.RETENTION_DROP_PRIORITY
        prompt_len = int(getattr(req, "prompt_len", 0) or 0)
        conv_id = self._conversation_id_for_request(req)
        seen = getattr(self, "_ml4_seen_conv_ids", None)
        is_first_turn = conv_id is not None and (seen is None or conv_id not in seen)

        if is_first_turn and 0 < prompt_len < self.RETENTION_SHORT_T0_MAX_TOKENS:
            probed = self.probe_context_reuse(req)
            matched = max(0, min(int(probed) if probed is not None else 0, prompt_len))
            if matched < prompt_len:
                if matched > 0:
                    ranges = [
                        token_range_cls(0, matched, keep_prio, None),
                        token_range_cls(matched, None, drop_prio, None),
                    ]
                else:
                    ranges = [token_range_cls(0, None, drop_prio, None)]
                return KvCacheRetentionConfig(
                    ranges,
                    decode_retention_priority=drop_prio,
                    decode_duration_ms=None,
                )

        disk_min_prio = int(getattr(self, "_ml4_disk_offload_min_priority", 0))
        host_only_prio = self.RETENTION_HOST_ONLY_PRIORITY
        if disk_min_prio > host_only_prio and host_only_prio >= min_offload_prio:
            sched = getattr(req, "py_scheduling_params", None)
            affinity_id = (
                getattr(sched, "subagent_affinity_id", None) if sched is not None else None
            )
            is_subagent = bool(affinity_id) and affinity_id != conv_id
            if is_subagent and prompt_len > 0:
                probed = self.probe_context_reuse(req)
                matched = max(0, min(int(probed) if probed is not None else 0, prompt_len))
                unmatched = prompt_len - matched
                if (not is_first_turn) or unmatched < self.RETENTION_SUBAGENT_T0_PURE_U_MAX_TOKENS:
                    if matched > 0:
                        ranges = [
                            token_range_cls(0, matched, keep_prio, None),
                            token_range_cls(matched, None, host_only_prio, None),
                        ]
                    else:
                        ranges = [token_range_cls(0, None, host_only_prio, None)]
                    return KvCacheRetentionConfig(
                        ranges,
                        decode_retention_priority=host_only_prio,
                        decode_duration_ms=None,
                    )

        return KvCacheRetentionConfig(
            [token_range_cls(0, None, keep_prio, None)],
            decode_retention_priority=keep_prio,
            decode_duration_ms=None,
        )

    def prepare_context_cache(self, req, reuse_limit: Optional[int] = None) -> Optional[int]:
        req_id = getattr(req, "py_request_id", None)
        kv_cache_map = getattr(self, "kv_cache_map", None)
        was_present = req_id in kv_cache_map if kv_cache_map is not None else True
        res = super().prepare_context_cache(req, reuse_limit)
        if (
            not was_present
            and kv_cache_map is not None
            and req_id in kv_cache_map
            and getattr(req, "is_first_context_chunk", False)
            and not getattr(req, "is_dummy", False)
            and self._is_static_retention_filter_active()
        ):
            conv_id = self._conversation_id_for_request(req)
            if conv_id is not None:
                self._mark_conversation_seen(conv_id)
        return res

    def _resolve_primary_max_num_blocks(self) -> int:
        block_counts = getattr(type(self), "get_primary_block_counts", None)
        if callable(block_counts):
            try:
                _, total = block_counts(self)
                if isinstance(total, int) and not isinstance(total, bool) and total > 0:
                    return total
            except Exception:  # noqa: BLE001 -- partial test stubs may omit storage impl
                pass
        for attr in ("max_num_blocks", "blocks_in_primary_pool", "num_blocks"):
            try:
                val = getattr(self, attr, 0)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return val
        return 0

    def _maybe_register_hbm_admission_capacity(self) -> None:
        if getattr(self, "is_estimating_kv_cache", False) or getattr(
            self, "enable_block_reuse", True
        ):
            return
        primary_blocks = self._resolve_primary_max_num_blocks()
        max_num_blocks = primary_blocks
        host_blocks: Optional[int] = None
        if getattr(self, "sparse_layout", None) is not None:
            raw_host_blocks = getattr(self, "_host_history_capacity_blocks", None)
            if (
                isinstance(raw_host_blocks, int)
                and not isinstance(raw_host_blocks, bool)
                and raw_host_blocks > 0
            ):
                host_blocks = raw_host_blocks
                max_num_blocks = min(max_num_blocks, host_blocks)
        tokens_per_block = int(getattr(self, "tokens_per_block", 0) or 0)
        rank_hbm_tokens = max_num_blocks * tokens_per_block
        if rank_hbm_tokens <= 0:
            return
        default_max_util = Ml4HbmAwareAdmissionPlanner.DEFAULT_MAX_UTIL_FOR_RESUME
        max_util = max(
            float(getattr(self, "_max_util_for_resume", default_max_util)),
            default_max_util,
        )
        self._registered_hbm_planners = _register_dep_hbm_capacity(rank_hbm_tokens, max_util)
        if self._registered_hbm_planners:
            cap = self._registered_hbm_planners[0].rank_plan_cap
            sparse_info = (
                f", primary_blocks={primary_blocks}, host_history_blocks={host_blocks}"
                if host_blocks is not None
                else ""
            )
            logger.info(
                f"{_LOG}: registered pooled HBM admission capacity "
                f"rank_hbm_tokens={rank_hbm_tokens} "
                f"(blocks={max_num_blocks}, tokens_per_block={tokens_per_block}{sparse_info}), "
                f"max_util_for_resume={max_util:.4f}, rank_plan_cap={cap}"
            )

    def shutdown(self) -> None:
        for planner in getattr(self, "_registered_hbm_planners", ()):
            planner.reset_rank_capacity()
        self._registered_hbm_planners = ()
        seen = getattr(self, "_ml4_seen_conv_ids", None)
        if seen is not None:
            seen.clear()
        super().shutdown()


class MistralLarge4SparseHandoffPerfCacheManager(MistralLarge4PerfCacheManager):
    """Explicit opt-in perf cache manager for matched SM103 ML4 CTX/GEN depth-3 sparse handoff.

    Leaves ``MistralLarge4CacheManager`` and ``MistralLarge4PerfCacheManager`` dense by default
    (``_sparse_handoff_depth = None``), keeps follower prefetch disabled, and activates only when
    selected explicitly through ``resolve_dep_kv_cache_manager_cls``.
    """

    _sparse_handoff_depth = SUPPORTED_SPARSE_HANDOFF_DEPTH
    _prefetch_sparse_followers = False


class MistralLarge4SparseHandoffDepth3PrefetchPerfCacheManager(MistralLarge4PerfCacheManager):
    """Explicit opt-in perf cache manager for SM103 ML4 GEN depth-3 sparse offload with follower prefetch."""

    _sparse_handoff_depth = SUPPORTED_SPARSE_HANDOFF_DEPTH
    _prefetch_sparse_followers = True


class MistralLarge4SparseHandoffDepth12PerfCacheManager(MistralLarge4PerfCacheManager):
    """Explicit opt-in perf cache manager for matched SM103 ML4 CTX/GEN depth-12 sparse handoff."""

    _sparse_handoff_depth = 12
    _prefetch_sparse_followers = False


class MistralLarge4SparseHandoffDepth12PrefetchPerfCacheManager(MistralLarge4PerfCacheManager):
    """Explicit opt-in perf cache manager for SM103 ML4 GEN depth-12 sparse offload with follower prefetch."""

    _sparse_handoff_depth = 12
    _prefetch_sparse_followers = True


class MistralLarge4SparseHandoffDepth24PerfCacheManager(MistralLarge4PerfCacheManager):
    """Explicit opt-in perf cache manager for matched SM103 ML4 CTX/GEN depth-24 sparse handoff."""

    _sparse_handoff_depth = 24
    _prefetch_sparse_followers = False


class MistralLarge4SparseHandoffDepth24PrefetchPerfCacheManager(MistralLarge4PerfCacheManager):
    """Explicit opt-in perf cache manager for SM103 ML4 GEN depth-24 sparse offload with follower prefetch."""

    _sparse_handoff_depth = 24
    _prefetch_sparse_followers = True


class MistralLarge4SparseHandoffDepth33PerfCacheManager(MistralLarge4PerfCacheManager):
    """Explicit opt-in perf cache manager for matched SM103 ML4 CTX/GEN depth-33 sparse handoff."""

    _sparse_handoff_depth = 33
    _prefetch_sparse_followers = False


class MistralLarge4SparseHandoffDepth33PrefetchPerfCacheManager(MistralLarge4PerfCacheManager):
    """Explicit opt-in perf cache manager for SM103 ML4 GEN depth-33 sparse offload with follower prefetch."""

    _sparse_handoff_depth = 33
    _prefetch_sparse_followers = True


class MistralLarge4SparseHandoffDepth39PerfCacheManager(MistralLarge4PerfCacheManager):
    """Explicit opt-in perf cache manager for matched SM103 ML4 CTX/GEN depth-39 sparse handoff."""

    _sparse_handoff_depth = 39
    _prefetch_sparse_followers = False


class MistralLarge4SparseHandoffDepth39PrefetchPerfCacheManager(MistralLarge4PerfCacheManager):
    """Explicit opt-in perf cache manager for SM103 ML4 GEN depth-39 sparse offload with follower prefetch."""

    _sparse_handoff_depth = 39
    _prefetch_sparse_followers = True


class MistralLarge4SparseHandoffDepth45PerfCacheManager(MistralLarge4PerfCacheManager):
    """Explicit opt-in perf cache manager for matched SM103 ML4 CTX/GEN depth-45 sparse handoff."""

    _sparse_handoff_depth = 45
    _prefetch_sparse_followers = False


class MistralLarge4SparseHandoffDepth45PrefetchPerfCacheManager(MistralLarge4PerfCacheManager):
    """Explicit opt-in perf cache manager for SM103 ML4 GEN depth-45 sparse offload with follower prefetch."""

    _sparse_handoff_depth = 45
    _prefetch_sparse_followers = True


_SPARSE_HANDOFF_MANAGER_BY_DEPTH: dict[int, type[MistralLarge4PerfCacheManager]] = {
    3: MistralLarge4SparseHandoffPerfCacheManager,
    12: MistralLarge4SparseHandoffDepth12PerfCacheManager,
    24: MistralLarge4SparseHandoffDepth24PerfCacheManager,
    33: MistralLarge4SparseHandoffDepth33PerfCacheManager,
    39: MistralLarge4SparseHandoffDepth39PerfCacheManager,
    45: MistralLarge4SparseHandoffDepth45PerfCacheManager,
}

_SPARSE_HANDOFF_PREFETCH_MANAGER_BY_DEPTH: dict[int, type[MistralLarge4PerfCacheManager]] = {
    3: MistralLarge4SparseHandoffDepth3PrefetchPerfCacheManager,
    12: MistralLarge4SparseHandoffDepth12PrefetchPerfCacheManager,
    24: MistralLarge4SparseHandoffDepth24PrefetchPerfCacheManager,
    33: MistralLarge4SparseHandoffDepth33PrefetchPerfCacheManager,
    39: MistralLarge4SparseHandoffDepth39PrefetchPerfCacheManager,
    45: MistralLarge4SparseHandoffDepth45PrefetchPerfCacheManager,
}


def _get_sparse_handoff_manager_cls(
    depth: int, *, prefetch_followers: bool = False
) -> type[MistralLarge4PerfCacheManager]:
    """Return the cached named perf cache manager subclass for a supported sparse handoff depth."""
    cache = (
        _SPARSE_HANDOFF_PREFETCH_MANAGER_BY_DEPTH
        if prefetch_followers
        else _SPARSE_HANDOFF_MANAGER_BY_DEPTH
    )
    cls = cache.get(depth)
    if cls is None:
        suffix = "PrefetchPerfCacheManager" if prefetch_followers else "PerfCacheManager"
        cls = type(
            f"MistralLarge4SparseHandoffDepth{depth}{suffix}",
            (MistralLarge4PerfCacheManager,),
            {
                "__module__": __name__,
                "__doc__": (
                    "Explicit opt-in perf cache manager for matched SM103 ML4 CTX/GEN "
                    f"depth-{depth} sparse handoff"
                    + (" with follower prefetch." if prefetch_followers else ".")
                ),
                "_sparse_handoff_depth": depth,
                "_prefetch_sparse_followers": bool(prefetch_followers),
            },
        )
        cache[depth] = cls
    return cls


class Ml4HbmAwareAdmissionPlanner:
    """Deterministic pooled HBM-aware attention-DP admission planner for disagg GEN.

    Admits waiting generation-only requests only onto ranks whose projected
    effective token load (``loads[r] + counts[r] * osl_headroom_per_request``)
    stays within ``rank_plan_cap`` (derived from ``rank_hbm_tokens`` and
    ``max_util_for_resume``) while keeping post-admission per-rank request
    counts balanced within ``count_slack`` and preferring ranks that do not
    step up the global max padded CUDA-graph batch bucket when
    ``cuda_graph_batch_sizes`` is configured. Unfitted requests stay in the
    shared global waiting queue until any rank has headroom. Forced candidates
    (``skipped_rounds >= 64``) reserve the least-loaded open rank to prevent
    starvation of long prompts, and prompts larger than ``rank_plan_cap`` admit
    onto any empty rank (``loads[r] == 0``) to prevent deadlock. Falls back to
    ``plan_kv_balanced_admission`` when ``rank_hbm_tokens`` is unset or
    non-positive.
    """

    DEFAULT_WINDOW = KV_BALANCE_WINDOW
    DEFAULT_COUNT_SLACK = 1
    DEFAULT_MAX_UTIL_FOR_RESUME = 0.985
    DEFAULT_OSL_HEADROOM_PER_REQUEST = 768
    MAX_PLAN_CAP_UTIL = 0.994
    MAX_RESERVED_RANKS = 1

    @staticmethod
    def _normalize_cuda_graph_batch_sizes(
        cuda_graph_batch_sizes: Optional[Sequence[int]],
    ) -> tuple[int, ...]:
        if not cuda_graph_batch_sizes:
            return ()
        return tuple(
            sorted(
                {int(b) for b in cuda_graph_batch_sizes if not isinstance(b, bool) and int(b) > 0}
            )
        )

    def __init__(
        self,
        *,
        rank_hbm_tokens: Optional[int] = None,
        max_util_for_resume: float = DEFAULT_MAX_UTIL_FOR_RESUME,
        count_slack: int = DEFAULT_COUNT_SLACK,
        window_size: int = DEFAULT_WINDOW,
        max_reserved_ranks: int = MAX_RESERVED_RANKS,
        osl_headroom_per_request: int = DEFAULT_OSL_HEADROOM_PER_REQUEST,
        cuda_graph_batch_sizes: Optional[Sequence[int]] = None,
    ) -> None:
        self.rank_hbm_tokens: Optional[int] = (
            int(rank_hbm_tokens) if rank_hbm_tokens is not None else None
        )
        self.max_util_for_resume: float = float(max_util_for_resume)
        self.count_slack: int = max(0, int(count_slack))
        self.window_size: int = max(1, int(window_size))
        self.max_reserved_ranks: int = max(1, int(max_reserved_ranks))
        self.osl_headroom_per_request: int = max(0, int(osl_headroom_per_request))
        self.cuda_graph_batch_sizes: tuple[int, ...] = self._normalize_cuda_graph_batch_sizes(
            cuda_graph_batch_sizes
        )

    def configure_cuda_graph_batch_sizes(
        self,
        cuda_graph_batch_sizes: Optional[Sequence[int]],
    ) -> None:
        self.cuda_graph_batch_sizes = self._normalize_cuda_graph_batch_sizes(cuda_graph_batch_sizes)

    def _graph_bucket(self, num_requests: int) -> int:
        """Smallest captured CUDA graph batch size >= ``num_requests``
        (``num_requests`` above max; 0 if disabled or <= 0)."""
        if not self.cuda_graph_batch_sizes or num_requests <= 0:
            return 0
        for bucket in self.cuda_graph_batch_sizes:
            if num_requests <= bucket:
                return bucket
        return num_requests

    def configure_rank_capacity(
        self,
        rank_hbm_tokens: Optional[int],
        max_util_for_resume: Optional[float] = None,
    ) -> None:
        self.rank_hbm_tokens = int(rank_hbm_tokens) if rank_hbm_tokens is not None else None
        if max_util_for_resume is not None:
            self.max_util_for_resume = float(max_util_for_resume)

    def reset_rank_capacity(self) -> None:
        self.rank_hbm_tokens = None

    @property
    def rank_plan_cap(self) -> Optional[int]:
        if self.rank_hbm_tokens is None or self.rank_hbm_tokens <= 0:
            return None
        raw_util = float(self.max_util_for_resume)
        if not math.isfinite(raw_util) or raw_util <= 0.0:
            return None
        util = min(raw_util, self.MAX_PLAN_CAP_UTIL)
        return max(1, int(self.rank_hbm_tokens * util))

    def window(self, max_new_requests: int, free_slots: int) -> int:
        return max(self.window_size, min(max_new_requests, free_slots))

    def plan(
        self,
        *,
        candidate_tokens: List[int],
        candidate_forced: List[bool],
        rank_tokens: List[int],
        rank_num_requests: List[int],
        max_requests_per_rank: int,
        max_new_requests: int,
        candidate_groups: Optional[List[int]] = None,
    ) -> List[tuple[int, int]]:
        cap = self.rank_plan_cap
        if cap is None:
            return plan_kv_balanced_admission(
                candidate_tokens=candidate_tokens,
                candidate_forced=candidate_forced,
                rank_tokens=rank_tokens,
                rank_num_requests=rank_num_requests,
                max_requests_per_rank=max_requests_per_rank,
                max_new_requests=max_new_requests,
                candidate_groups=candidate_groups,
            )

        loads = list(rank_tokens)
        counts = list(rank_num_requests)
        num_ranks = len(counts)
        if num_ranks == 0 or max_requests_per_rank <= 0 or not candidate_tokens:
            return []
        free_slots = sum(max(0, max_requests_per_rank - count) for count in counts)
        budget = min(max_new_requests, free_slots, len(candidate_tokens))
        if budget <= 0:
            return []

        groups = [0] * len(candidate_tokens) if candidate_groups is None else list(candidate_groups)
        slack = self.count_slack
        osl_headroom = self.osl_headroom_per_request
        effective_loads = [loads[r] + counts[r] * osl_headroom for r in range(num_ranks)]
        max_reserved = min(self.max_reserved_ranks, num_ranks)
        graph_sizes = self.cuda_graph_batch_sizes
        plan: List[tuple[int, int]] = []
        reserved_ranks: set[int] = set()

        def choose_rank(tokens: int) -> Optional[int]:
            open_unreserved = [
                r
                for r in range(num_ranks)
                if counts[r] < max_requests_per_rank and r not in reserved_ranks
            ]
            if not open_unreserved:
                return None
            if tokens > cap:
                fitting = [r for r in open_unreserved if loads[r] == 0]
            else:
                fitting = [r for r in open_unreserved if effective_loads[r] + tokens <= cap]
            if not fitting:
                return None
            min_count = min(counts[r] for r in open_unreserved)
            count_limit = min_count + slack
            use_graph_bucket = bool(graph_sizes) and max(counts) <= graph_sizes[-1]
            max_current_bucket = (
                max(self._graph_bucket(c) for c in counts) if use_graph_bucket else 0
            )

            def rank_key(r: int) -> tuple[int, int, int, int, int]:
                bucket_rise = (
                    max(0, self._graph_bucket(counts[r] + 1) - max_current_bucket)
                    if use_graph_bucket
                    else 0
                )
                return (
                    bucket_rise,
                    max(0, (counts[r] + 1) - count_limit),
                    effective_loads[r],
                    counts[r],
                    r,
                )

            return min(fitting, key=rank_key)

        def admit(idx: int, rank: int) -> None:
            plan.append((idx, rank))
            loads[rank] += candidate_tokens[idx]
            counts[rank] += 1
            effective_loads[rank] += candidate_tokens[idx] + osl_headroom

        for group in dict.fromkeys(groups):
            if len(plan) >= budget:
                break
            members = [i for i, g in enumerate(groups) if g == group]
            admitted_in_group: set[int] = set()

            for idx in members:
                if len(plan) >= budget:
                    break
                if not candidate_forced[idx]:
                    continue
                rank = choose_rank(candidate_tokens[idx])
                if rank is not None:
                    admit(idx, rank)
                    admitted_in_group.add(idx)
                elif len(reserved_ranks) < max_reserved:
                    open_unreserved = [
                        r
                        for r in range(num_ranks)
                        if counts[r] < max_requests_per_rank and r not in reserved_ranks
                    ]
                    if open_unreserved:
                        res_rank = min(
                            open_unreserved,
                            key=lambda r: (effective_loads[r], counts[r], r),
                        )
                        reserved_ranks.add(res_rank)

            remaining = [
                idx for idx in members if idx not in admitted_in_group and not candidate_forced[idx]
            ]
            remaining.sort(key=lambda i: (-candidate_tokens[i], i))
            for idx in remaining:
                if len(plan) >= budget:
                    break
                rank = choose_rank(candidate_tokens[idx])
                if rank is not None:
                    admit(idx, rank)
                    admitted_in_group.add(idx)

            if len(admitted_in_group) < len(members):
                break

        return plan


_DEP_HBM_PLANNERS: weakref.WeakSet[Ml4HbmAwareAdmissionPlanner] = weakref.WeakSet()


def _register_dep_hbm_capacity(
    rank_hbm_tokens: int,
    max_util_for_resume: float,
) -> tuple[Ml4HbmAwareAdmissionPlanner, ...]:
    planners = tuple(_DEP_HBM_PLANNERS)
    for planner in planners:
        planner.configure_rank_capacity(rank_hbm_tokens, max_util_for_resume)
    return planners


def resolve_dep_kv_cache_manager_cls(
    *,
    allow_sparse_handoff: bool = False,
    sparse_handoff_depth: Optional[int] = None,
    prefetch_sparse_followers: Optional[bool] = None,
    use_cuda_graph: bool = True,
) -> type[MistralLarge4PerfCacheManager]:
    """Select the DEP KV cache manager class without enabling sparse offload by default.

    Ordinary DEP deployments keep :class:`MistralLarge4PerfCacheManager` with
    ``_sparse_handoff_depth = None``. Only an SM103 DEP caller with
    ``allow_sparse_handoff=True`` and an explicit opt-in depth in
    ``SUPPORTED_SPARSE_HANDOFF_DEPTHS`` selects the matching sparse handoff
    subclass (with :class:`MistralLarge4SparseHandoffPerfCacheManager` for depth 3
    without prefetch). On CUDA-graph GEN (never on dense/eager CTX), follower
    prefetch defaults ON when a supported sparse handoff depth is active, selecting
    the matching ``*PrefetchPerfCacheManager`` subclass with
    ``_prefetch_sparse_followers = True`` unless explicitly opted out via
    ``TRTLLM_ML4_GEN_SPARSE_PREFETCH_FOLLOWERS=0`` or
    ``prefetch_sparse_followers=False``.
    """
    if not allow_sparse_handoff:
        if sparse_handoff_depth is not None or prefetch_sparse_followers:
            raise NotImplementedError(
                "ML4 sparse handoff manager selection is supported only on SM103 DEP"
            )
        return MistralLarge4PerfCacheManager
    depth = (
        requested_sparse_handoff_depth() if sparse_handoff_depth is None else sparse_handoff_depth
    )
    if prefetch_sparse_followers is None:
        prefetch = requested_sparse_prefetch_followers(handoff_depth=depth)
    else:
        if type(prefetch_sparse_followers) is not bool:
            raise ValueError(
                f"prefetch_sparse_followers must be a bool, got {prefetch_sparse_followers!r}"
            )
        prefetch = prefetch_sparse_followers
        if prefetch and depth is None:
            raise ValueError(
                "ML4 sparse follower prefetch requires an explicit sparse handoff depth in "
                f"{SUPPORTED_SPARSE_HANDOFF_DEPTHS}"
            )
    if depth is None:
        return MistralLarge4PerfCacheManager
    if type(depth) is not int or depth not in SUPPORTED_SPARSE_HANDOFF_DEPTHS:
        raise ValueError(
            f"ML4 sparse handoff supports only depths {SUPPORTED_SPARSE_HANDOFF_DEPTHS}, "
            f"got {depth!r}"
        )
    # Matched CTX peers stay dense and eager (use_cuda_graph=False or TRTLLM_DISAGG_ROLE=context)
    # and never enable cross-layer follower prefetch.
    if prefetch and (not use_cuda_graph or resolved_disagg_role() == "context"):
        prefetch = False
    return _get_sparse_handoff_manager_cls(depth, prefetch_followers=prefetch)


def _build_runtime_hooks(
    mapping: object,
    *,
    use_cuda_graph: bool,
    enable_attention_dp: bool,
    perf_hooks: bool = False,
    kv_cache_manager_cls: Optional[type[MistralLarge4CacheManager]] = None,
) -> RuntimeHooks:
    if not perf_hooks:
        del mapping, use_cuda_graph, enable_attention_dp
        return RuntimeHooks(
            kv_cache_manager_cls=kv_cache_manager_cls or MistralLarge4CacheManager,
            executor_events=Ml4ExecutorEvents(),
            executor_thread_pin_cores=1,
            numa_local_pinned_buffers=True,
            kv_lens_update_once=True,
            spec_offsets_op=fused_spec_offsets_op,
            loop_on_execution_stream=True,
            iteration_timing_one_event=True,
            perf_metrics_timing_side_stream=True,
        )
    graph_worker = bool(use_cuda_graph)
    events = Ml4ExecutorEvents(
        freeze_gc=True,
        disable_gc=not enable_attention_dp,
    )
    admission_planner: Optional[Ml4HbmAwareAdmissionPlanner] = None
    if enable_attention_dp and graph_worker:
        admission_planner = Ml4HbmAwareAdmissionPlanner()
        _DEP_HBM_PLANNERS.add(admission_planner)
    tp_size = getattr(mapping, "tp_size", 0)
    context_chunk_cost_policy = (
        QuadraticKvCostBudget(c_clamp_tokens=95114.5, kv_ref_tokens=82100.0)
        if enable_attention_dp and not graph_worker and isinstance(tp_size, int) and tp_size >= 8
        else None
    )
    return RuntimeHooks(
        kv_cache_manager_cls=kv_cache_manager_cls or MistralLarge4PerfCacheManager,
        executor_events=events,
        executor_thread_pin_cores=1,
        numa_local_pinned_buffers=True,
        kv_lens_update_once=True,
        spec_offsets_op=fused_spec_offsets_op,
        loop_on_execution_stream=True,
        iteration_timing_one_event=True,
        perf_metrics_timing_side_stream=True,
        kv_balanced_admission_planner=admission_planner,
        prompts_to_owners=enable_attention_dp and not graph_worker,
        context_chunk_cost_policy=context_chunk_cost_policy,
    )


def build_tp_runtime_hooks(
    mapping: object = None,
    *,
    use_cuda_graph: bool = True,
    perf_hooks: bool = False,
) -> RuntimeHooks:
    """Build Mistral Large 4 :class:`RuntimeHooks` for tensor-parallel (TP) deployments."""
    return _build_runtime_hooks(
        mapping,
        use_cuda_graph=use_cuda_graph,
        enable_attention_dp=False,
        perf_hooks=perf_hooks,
    )


def build_tep_runtime_hooks(
    mapping: object = None,
    *,
    use_cuda_graph: bool = True,
    perf_hooks: bool = False,
) -> RuntimeHooks:
    """Build Mistral Large 4 :class:`RuntimeHooks` for TP-attention + EP-MoE (TEP) deployments."""
    return _build_runtime_hooks(
        mapping,
        use_cuda_graph=use_cuda_graph,
        enable_attention_dp=False,
        perf_hooks=perf_hooks,
    )


def build_dep_runtime_hooks(
    mapping: object = None,
    *,
    use_cuda_graph: bool = True,
    enable_attention_dp: Optional[bool] = None,
    allow_sparse_handoff: bool = False,
    sparse_handoff_depth: Optional[int] = None,
    prefetch_sparse_followers: Optional[bool] = None,
    perf_hooks: Optional[bool] = None,
) -> RuntimeHooks:
    """Build Mistral Large 4 :class:`RuntimeHooks` for attention-DP (DEP) deployments.

    Args:
        mapping: Parallelism mapping providing ``local_rank`` and ``enable_attention_dp``.
        use_cuda_graph: Whether the worker replays CUDA graphs. Eager disaggregated context
            workers set ``use_cuda_graph=False`` so graph-only packing/skip caches stay off while
            preserving :class:`MistralLarge4CacheManager`, shared thread pinning,
            ``spec_offsets_op``, single-stream loop ordering, and side-stream timing.
        enable_attention_dp: Explicit override for attention-DP mode; defaults to
            ``bool(getattr(mapping, "enable_attention_dp", True))``.
        allow_sparse_handoff: True only for SM103 DEP when explicit multi-depth CTX/GEN sparse
            handoff opt-in (``SUPPORTED_SPARSE_HANDOFF_DEPTHS``) may select a sparse handoff
            subclass of :class:`MistralLarge4PerfCacheManager`.
        sparse_handoff_depth: Optional explicit depth override (for tests or callers that already
            resolved the opt-in); ``None`` reads ``TRTLLM_ML4_GEN_SPARSE_HANDOFF_DEPTH`` only when
            ``allow_sparse_handoff=True``.
        prefetch_sparse_followers: Optional explicit override for GEN follower prefetch; ``None``
            resolves via :func:`requested_sparse_prefetch_followers` when
            ``allow_sparse_handoff=True`` (defaults ON for CUDA-graph GEN when an active
            sparse handoff depth is set, with ``TRTLLM_ML4_GEN_SPARSE_PREFETCH_FOLLOWERS=0``
            opt-out, and always kept ``False`` on dense/eager CTX).
        perf_hooks: Enable SM103 perf hooks (``MistralLarge4PerfCacheManager``, GC freeze/disable,
            HBM-aware admission planner, and context chunk cost policy). Defaults to
            ``allow_sparse_handoff`` so callers without opt-in keep the base
            :class:`MistralLarge4CacheManager` profile.
    """
    if enable_attention_dp is None:
        enable_attention_dp = bool(getattr(mapping, "enable_attention_dp", True))
    use_perf_hooks = allow_sparse_handoff if perf_hooks is None else bool(perf_hooks)
    if (
        use_perf_hooks
        or allow_sparse_handoff
        or sparse_handoff_depth is not None
        or prefetch_sparse_followers
    ):
        kv_cache_manager_cls: type[MistralLarge4CacheManager] = resolve_dep_kv_cache_manager_cls(
            allow_sparse_handoff=allow_sparse_handoff,
            sparse_handoff_depth=sparse_handoff_depth,
            prefetch_sparse_followers=prefetch_sparse_followers,
            use_cuda_graph=use_cuda_graph,
        )
    else:
        kv_cache_manager_cls = MistralLarge4CacheManager
    return _build_runtime_hooks(
        mapping,
        use_cuda_graph=use_cuda_graph,
        enable_attention_dp=enable_attention_dp,
        perf_hooks=use_perf_hooks,
        kv_cache_manager_cls=kv_cache_manager_cls,
    )

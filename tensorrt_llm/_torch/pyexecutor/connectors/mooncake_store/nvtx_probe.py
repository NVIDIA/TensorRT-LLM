# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in NVTX ranges around the Mooncake store connector's host work (``TRTLLM_MC_NVTX=1``).

Off by default: nothing is wrapped and no code path changes. When on, ``install()`` wraps the methods
listed in ``_TARGETS`` (on their classes, once per process) with an NVTX range named ``mc.<label>``, so an
nsys trace splits the executor's ``_schedule`` / ``prepare_resources`` ranges into store lookup, probe,
reservation, allocation, metadata build and broadcast, and shows the store threads' save and load work.
Each range is a push/pop pair, only around calls that already cost tens of microseconds or more.
"""

import functools
import importlib
import os
import threading

import torch

from tensorrt_llm.logger import logger

NVTX_ENV = "TRTLLM_MC_NVTX"

_PKG = "tensorrt_llm._torch.pyexecutor"
#: (module, class, method, label)
_TARGETS = (
    (
        f"{_PKG}.connectors.kv_cache_connector",
        "KvCacheConnectorManager",
        "_run_on_leader",
        "leader_bcast",
    ),
    (
        f"{_PKG}.connectors.kv_cache_connector",
        "KvCacheConnectorManager",
        "reserve_prefix",
        "reserve_prefix",
    ),
    (
        f"{_PKG}.connectors.kv_cache_connector",
        "KvCacheConnectorManager",
        "get_num_new_matched_tokens",
        "matched_tokens",
    ),
    (
        f"{_PKG}.connectors.kv_cache_connector",
        "KvCacheConnectorManager",
        "build_scheduler_output",
        "build_sched_output",
    ),
    (
        f"{_PKG}.connectors.kv_cache_connector",
        "KvCacheConnectorManager",
        "handle_metadata",
        "handle_metadata",
    ),
    (
        f"{_PKG}.connectors.mooncake_store.scheduler",
        "MooncakeStoreConnectorScheduler",
        "_lookup",
        "lookup",
    ),
    (
        f"{_PKG}.connectors.mooncake_store.scheduler",
        "MooncakeStoreConnectorScheduler",
        "_state_for",
        "hash_chain",
    ),
    (
        f"{_PKG}.connectors.mooncake_store.scheduler",
        "MooncakeStoreConnectorScheduler",
        "build_connector_meta",
        "build_meta",
    ),
    (
        f"{_PKG}.connectors.mooncake_store.worker",
        "MooncakeStoreConnectorWorker",
        "follow_prefix_lookup",
        "follow_lookup",
    ),
    (
        f"{_PKG}.connectors.mooncake_store.worker",
        "MooncakeStoreConnectorWorker",
        "find_prefix_hit",
        "probe_window",
    ),
    (
        f"{_PKG}.connectors.mooncake_store.worker",
        "MooncakeStoreConnectorWorker",
        "count_prefix_hit",
        "probe_full",
    ),
    (
        f"{_PKG}.connectors.mooncake_store.worker",
        "MooncakeStoreConnectorWorker",
        "_probe",
        "probe_rpc",
    ),
    (
        f"{_PKG}.connectors.mooncake_store.worker",
        "MooncakeStoreConnectorWorker",
        "_agree_min",
        "probe_allreduce",
    ),
    (
        f"{_PKG}.connectors.mooncake_store.worker",
        "MooncakeStoreConnectorWorker",
        "bind_connector_meta",
        "bind_meta",
    ),
    (
        f"{_PKG}.connectors.mooncake_store.worker",
        "MooncakeStoreConnectorWorker",
        "start_load_kv",
        "start_load",
    ),
    (
        f"{_PKG}.connectors.mooncake_store.worker",
        "MooncakeStoreConnectorWorker",
        "_load_pages",
        "load_pages",
    ),
    (
        f"{_PKG}.connectors.mooncake_store.worker",
        "MooncakeStoreConnectorWorker",
        "_put",
        "save_put",
    ),
    (
        f"{_PKG}.connectors.mooncake_store.worker",
        "MooncakeStoreConnectorWorker",
        "_resolve",
        "resolve_keys",
    ),
    (
        f"{_PKG}.kv_cache.kv_cache_manager_v2",
        "KVCacheManagerV2",
        "prepare_context",
        "kv_prepare_context",
    ),
    (
        f"{_PKG}.kv_cache.kv_cache_manager_v2",
        "KVCacheManagerV2",
        "_prepare_connector_prefix_reservation",
        "kv_reserve",
    ),
    (
        f"{_PKG}.kv_cache.kv_cache_manager_v2",
        "KVCacheManagerV2",
        "report_batch_to_connector",
        "kv_report_batch",
    ),
    (
        f"{_PKG}.kv_cache.kv_cache_manager_v2",
        "KVCacheManagerV2",
        "prepare_context_cache",
        "kv_prepare_cache",
    ),
    (
        f"{_PKG}.kv_cache.kv_cache_manager_v2",
        "KVCacheManagerV2",
        "_reuse_token_source",
        "kv_reuse_tokens",
    ),
    (
        f"{_PKG}.kv_cache.kv_cache_manager_v2",
        "KVCacheManagerV2",
        "_augment_tokens_for_block_reuse",
        "kv_augment_tokens",
    ),
    (
        f"{_PKG}.kv_cache.kv_cache_manager_v2",
        "KVCacheManagerV2",
        "_create_kv_cache",
        "kv_create_cache",
    ),
    (
        f"{_PKG}.kv_cache.kv_cache_manager_v2",
        "KVCacheManagerV2",
        "_resume_and_restore",
        "kv_resume",
    ),
    (
        f"{_PKG}.kv_cache.kv_cache_manager_v2",
        "KVCacheManagerV2",
        "resize_context",
        "kv_resize_context",
    ),
    (
        f"{_PKG}.kv_cache.kv_cache_manager_v2",
        "KVCacheManagerV2",
        "_fill_fresh_kv_pages",
        "kv_fill_fresh",
    ),
    # kv_report_batch, split: prefix-reservation accept (first chunks), stream adoption, the per-request report and its
    # page tables (full, and the PAGE_DELTA suffix), and the sparse-metadata publish.
    (
        f"{_PKG}.kv_cache.kv_cache_manager_v2",
        "KVCacheManagerV2",
        "_accept_connector_prefix_reservations",
        "kv_accept_reservations",
    ),
    (
        f"{_PKG}.kv_cache.kv_cache_manager_v2",
        "KVCacheManagerV2",
        "_adopt_allocation_stream",
        "kv_adopt_stream",
    ),
    (
        f"{_PKG}.kv_cache.kv_cache_manager_v2",
        "KVCacheManagerV2",
        "_publish_sparse_metadata",
        "kv_publish_sparse",
    ),
    (
        f"{_PKG}.kv_cache.kv_cache_manager_v2",
        "KVCacheManagerV2",
        "get_page_indices_by_layer_group",
        "kv_page_indices",
    ),
    (
        f"{_PKG}.kv_cache.kv_cache_manager_v2",
        "KVCacheManagerV2",
        "get_page_indices_by_layer_group_from",
        "kv_page_indices_from",
    ),
    (
        f"{_PKG}.connectors.kv_cache_connector",
        "KvCacheConnectorSchedulerOutputRequest",
        "update_and_build_data",
        "conn_update_build",
    ),
    (f"{_PKG}.py_executor", "PyExecutor", "_kv_connector_terminate_requests", "ex_terminate"),
    (f"{_PKG}.py_executor", "PyExecutor", "_kv_connector_sync_status", "ex_sync_status"),
    (f"{_PKG}.py_executor", "PyExecutor", "_fetch_and_enqueue_requests", "ex_fetch_enqueue"),
    (f"{_PKG}.py_executor", "PyExecutor", "_pop_from_waiting_queue", "ex_pop_waiting"),
    (f"{_PKG}.py_executor", "PyExecutor", "_release_transfer", "ex_release_transfer"),
    (
        f"{_PKG}.connectors.kv_cache_connector",
        "KvCacheConnectorManager",
        "get_finished",
        "conn_get_finished",
    ),
    (
        f"{_PKG}.kv_cache.kv_cache_manager_v2",
        "KVCacheManagerV2",
        "free_resources",
        "kv_free_resources",
    ),
    # kv_free_resources, split (11-29): the native close (synchronous path), the connector's per-request releases, the
    # lease decision; under TRTLLM_KV_CLOSE_ASYNC the closer thread's close and the executor's settle waits.
    (
        f"{_PKG}.kv_cache.kv_cache_manager_v2",
        "KVCacheManagerV2",
        "_close_kv_cache",
        "kv_close_native",
    ),
    (
        f"{_PKG}.connectors.kv_cache_connector",
        "KvCacheConnectorManager",
        "release_unstarted_prefix_loads",
        "kvf_release_loads",
    ),
    (
        f"{_PKG}.connectors.kv_cache_connector",
        "KvCacheConnectorManager",
        "reset_request_state",
        "kvf_conn_reset",
    ),
    (
        f"{_PKG}.connectors.kv_cache_connector",
        "KvCacheConnectorSchedulerOutputManager",
        "reset_request",
        "kvf_out_reset",
    ),
    (f"{_PKG}.kv_cache.kv_cache_manager_v2", "_SessionLeases", "can_lease", "kvf_lease_check"),
    (f"{_PKG}.kv_cache.kv_cache_manager_v2", "_AsyncCloser", "_close_item", "kv_close_async"),
    (
        f"{_PKG}.kv_cache.kv_cache_manager_v2",
        "KVCacheManagerV2",
        "_close_async_settle",
        "kv_close_settle",
    ),
    (
        f"{_PKG}.scheduler.scheduler_v2",
        "KVCacheV2Scheduler",
        "_try_schedule_context",
        "sched_try_ctx",
    ),
    (
        f"{_PKG}.scheduler.scheduler_v2",
        "KVCacheV2Scheduler",
        "_prepare_context_pair",
        "sched_prepare",
    ),
    (
        f"{_PKG}.scheduler.scheduler_v2",
        "KVCacheV2Scheduler",
        "_try_allocate_context",
        "sched_allocate",
    ),
)

_lock = threading.Lock()
_installed = False


def enabled() -> bool:
    return os.environ.get(NVTX_ENV, "0") == "1"


def _wrap(fn, name: str):
    push, pop = torch.cuda.nvtx.range_push, torch.cuda.nvtx.range_pop

    @functools.wraps(fn)
    def ranged(*args, **kwargs):
        push(name)
        try:
            return fn(*args, **kwargs)
        finally:
            pop()

    ranged.__mc_nvtx__ = True
    return ranged


def install() -> int:
    """Wrap every target that exists; return how many were wrapped. A no-op unless ``TRTLLM_MC_NVTX=1``."""
    global _installed
    if not enabled():
        return 0
    with _lock:
        if _installed:
            return 0
        wrapped, missing = 0, []
        for module_name, class_name, method, label in _TARGETS:
            try:
                cls = getattr(importlib.import_module(module_name), class_name)
            except (ImportError, AttributeError):
                missing.append(f"{class_name}.{method}")
                continue
            fn = cls.__dict__.get(method)
            if fn is None or getattr(fn, "__mc_nvtx__", False):
                missing.append(f"{class_name}.{method}")
                continue
            if isinstance(fn, (staticmethod, classmethod)):
                setattr(cls, method, type(fn)(_wrap(fn.__func__, f"mc.{label}")))
            else:
                setattr(cls, method, _wrap(fn, f"mc.{label}"))
            wrapped += 1
        _installed = True
    logger.info(
        f"[mc-nvtx] {wrapped} connector/scheduler methods wrapped in NVTX ranges ({NVTX_ENV}=1); "
        f"not found: {missing or 'none'}"
    )
    return wrapped

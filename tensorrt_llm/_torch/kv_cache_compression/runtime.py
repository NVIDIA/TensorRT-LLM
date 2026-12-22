# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check KV compression compatibility and bind local cache resources."""

from __future__ import annotations

from dataclasses import replace

import torch

from ..distributed.communicator import Distributed, ReduceOp, TorchDist
from ..memory.monitor import providers as monitor_providers
from ..pyexecutor.connectors.registry import uses_connector
from ..pyexecutor.resource_manager import KVCacheCompressionManager, ResourceManagerType


def validate_connector(args, worker, speculative_prefill_only: bool) -> None:
    """Only allow shortening when a connector cannot hold published decode pages."""
    config = args.kv_cache_compression_config
    extra = args.extra_resource_managers.get(ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER)
    if extra is not None:
        observer = getattr(extra, "config", None)
        if config is not None and (
            config.algorithm != "quantization_for_cold_page"
            or not isinstance(extra, KVCacheCompressionManager)
            or extra.provides_cold_page_codec
            or getattr(observer, "changes_physical_kv_length", None) is not False
        ):
            raise ValueError("Only a length-preserving observer can share a cold-page codec")
        config = observer
    if not getattr(config, "changes_physical_kv_length", extra is not None):
        return
    if uses_connector(args.kv_connector_config, "mooncake-store"):
        raise NotImplementedError("mooncake-store requires stable KV page indices")
    if worker.capacity_only is True:
        return
    if args.kv_connector_config.context_only or speculative_prefill_only:
        # Only the built-in policy guarantees that prefill never releases decode pages.
        if extra is None and config.algorithm == "triattention":
            return
        if extra is not None:
            from .triattention.triattention import TriAttentionCompressionManager

            if type(extra) is TriAttentionCompressionManager:
                return
    raise NotImplementedError("KV compression can release pages published to the KV connector")


def bind_compression_manager(
    manager, mapping, target, draft, *, model_engine=None, max_num_sequences=None, role=None
) -> None:
    """Bind the registered instance. Publish history ownership after all ranks succeed."""
    if not isinstance(manager, KVCacheCompressionManager):
        manager.bind_kv_cache_managers(target, draft)
        return

    # All ranks register the manager. Only some may exchange data during inference.
    group = Distributed.get(mapping) if mapping.world_size > 1 else None
    failed = True
    try:
        try:
            if manager._binding_state == "bound":
                manager.unbind_kv_cache_managers()
            manager._binding_state = "binding"
            manager.bind_kv_cache_managers(target, draft)
            if manager.query_window_spec is not None:
                from .inputs import QueryWindows

                spec = manager.query_window_spec
                # Some models keep modules for all stages. KVCM owns the local layer list.
                local = spec.layers
                if mapping.pp_size > 1:
                    local = tuple(i for i in local if i in target.pp_layers)
                if local:
                    manager.query_windows = QueryWindows.bind(
                        replace(spec, layers=local),
                        model_engine,
                        capacity=max_num_sequences,
                        role=role,
                    )
                if role != "generation" and spec.requires_recompute:
                    # Limit every stage, even those without a local subscription.
                    windows = manager.query_windows
                    if local and (windows is None or not windows.layers.issuperset(local)):
                        raise ValueError("Cannot recompute a query window without a local source")
                    target.kv_compression_recompute_tail = spec.recompute_tail
            failed = False
        finally:
            if group is not None:
                # A CUDA allocation failure must still reach the host vote.
                flag = int(failed)
                if isinstance(group, TorchDist):
                    flag = torch.tensor(flag, device="cpu")
                if group.allreduce(flag, op=ReduceOp.MAX) and not failed:
                    raise RuntimeError("KV compression binding failed on another rank")
        manager._binding_state = "bound"
        manager._set_history_ownership(manager.config.changes_physical_kv_length)
    except BaseException:
        # Each policy drains its own outstanding work before dropping its buffers.
        manager.unbind_kv_cache_managers()
        manager._binding_state = "detached"
        raise


def release_compression_manager(manager, *, profiling_args=None) -> None:
    """Detach a borrowed observer once per profile. Close owned managers before the pools."""
    if not isinstance(manager, KVCacheCompressionManager):
        monitor_providers.unregister_providers_of(manager)
        manager.shutdown()
        return

    if manager._binding_state is None:
        return
    if manager._binding_state == "failed":
        raise RuntimeError("KV compression shutdown previously failed")
    extra = getattr(profiling_args, "extra_resource_managers", {})
    borrowed = manager is extra.get(ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER)
    if borrowed and manager._binding_state == "detached":
        return

    monitor_providers.unregister_providers_of(manager)
    if borrowed:
        manager.unbind_kv_cache_managers()
        manager._binding_state = "detached"
        return

    # A failed close must not be retried or let teardown proceed to the pools.
    try:
        manager.shutdown()
    except BaseException:
        manager._binding_state = "failed"
        raise
    manager._binding_state = None

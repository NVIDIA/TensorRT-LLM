# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check KV compression compatibility and bind local cache resources."""

from __future__ import annotations

from contextlib import contextmanager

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


def bind_compression_manager(manager, mapping, target, draft) -> None:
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
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        manager.unbind_kv_cache_managers()
        manager._binding_state = "detached"
        raise


def release_compression_manager(manager, *, profiling_args=None) -> None:
    """Detach a borrowed observer once per profile. Close owned managers before the pools."""
    registered = isinstance(manager, KVCacheCompressionManager)
    if registered and manager._binding_state == "closed":
        return
    extra = getattr(profiling_args, "extra_resource_managers", {})
    borrowed = registered and manager is extra.get(ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER)
    if borrowed and manager._binding_state != "bound":
        return

    monitor_providers.unregister_providers_of(manager)
    if borrowed:
        manager.unbind_kv_cache_managers()
        manager._binding_state = "detached"
    else:
        manager.shutdown()
        if registered:
            manager._binding_state = "closed"


@contextmanager
def compression_startup(manager):
    """Keep the injected observer alive across sizing and close it if startup fails."""
    try:
        yield
    except BaseException:
        if isinstance(manager, KVCacheCompressionManager) and manager._binding_state != "closed":
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            release_compression_manager(manager)
        raise

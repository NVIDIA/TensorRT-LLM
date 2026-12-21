# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check KV compression compatibility and bind local cache resources."""

from __future__ import annotations

import copy

import torch

from ..distributed.communicator import Distributed, ReduceOp, TorchDist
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
    if (
        (args.kv_connector_config.context_only or speculative_prefill_only)
        and extra is None
        and config.algorithm == "triattention"
    ):
        return
    raise NotImplementedError("KV compression can release pages published to the KV connector")


def bind_compression_manager(manager, mapping, target, draft):
    """Publish history ownership only after all ranks have bound their local caches."""

    if (
        mapping.world_size == 1
        or not isinstance(manager, KVCacheCompressionManager)
        or not (manager.config.changes_physical_kv_length or manager.cross_rank_stages)
    ):
        manager.bind_kv_cache_managers(target, draft)
        return

    group = Distributed.get(mapping)
    # Keep the vote on the host even when a CUDA allocation failed.
    staged = None
    failed = True
    try:
        manager.unbind_kv_cache_managers()
        staged = copy.copy(manager)
        staged._defer_history = True
        staged.bind_kv_cache_managers(target, draft)
        failed = False
    finally:
        flag = int(failed)
        if isinstance(group, TorchDist):
            flag = torch.tensor(flag, device="cpu")
        if group.allreduce(flag, op=ReduceOp.MAX):
            if staged is not None:
                staged.unbind_kv_cache_managers()
            if not failed:
                raise RuntimeError("KV compression binding failed on another rank")

    del staged._defer_history
    vars(manager).update(vars(staged))
    manager._set_history_ownership(manager.config.changes_physical_kv_length)

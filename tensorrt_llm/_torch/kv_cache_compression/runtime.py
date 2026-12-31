# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check KV compression compatibility and bind local cache resources."""

from __future__ import annotations

import torch

from tensorrt_llm._utils import CudaStreamScope

from ..distributed.communicator import Distributed, ReduceOp, TorchDist
from ..memory.monitor import providers as monitor_providers
from ..pyexecutor.connectors.registry import uses_connector
from ..pyexecutor.resource_manager import KVCacheCompressionManager, ResourceManagerType
from .buffers import KVCCBuffers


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


def initialize_compression_manager(configured, args, model_engine, *, is_disagg: bool) -> None:
    """Prepare the iteration policy before allocating caches. The codec can be separate."""
    extra = getattr(args, "extra_resource_managers", {})
    policy = extra.get(ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER, configured)
    if isinstance(policy, KVCacheCompressionManager) and policy.query_capture is not None:
        if policy._binding_state == "bound":
            policy.unbind_kv_cache_managers()
        policy.query_capture.initialize(model_engine, is_disagg=is_disagg)


def bind_compression_manager(
    manager, mapping, target, draft, *, model_engine=None, max_num_sequences=None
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
            capture = manager.query_capture
            if capture is None:
                manager.bind_kv_cache_managers(target, draft)
            else:
                buffers = manager.kvcc_buffers = KVCCBuffers()
                capture.reserve(buffers, model_engine, target, max_num_sequences)
                with CudaStreamScope(target._stream):
                    manager.bind_kv_cache_managers(target, draft)
                    if (
                        manager.kv_cache_manager is not target
                        or manager.kvcc_buffers is not buffers
                    ):
                        raise RuntimeError("Query capture requires the base KVCC binding")
                    # Only a policy with outstanding reservations allocates here.
                    buffers.allocate()
                    capture.bind(buffers, model_engine)
            failed = False
        finally:
            if group is not None:
                # A CUDA allocation failure must still reach the host vote.
                flag = int(failed)
                if isinstance(group, TorchDist):
                    flag = torch.tensor(flag, device="cpu")
                if group.allreduce(flag, op=ReduceOp.MAX) and not failed:
                    raise RuntimeError("KV compression binding failed on another rank")
        # Publish the reuse constraint only after all ranks have bound their sources.
        # A stage with no local queries must still honor the same prefix limit.
        if capture is not None and capture.requires_prompt_recomputation:
            if group is not None and mapping.pp_size > 1:
                missing = set(capture.layers).difference(*group.allgather(target.pp_layers))
                if missing:
                    raise ValueError(f"No pipeline stage owns query layers {sorted(missing)}")
            target.required_prompt_tail = capture.recompute_tail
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

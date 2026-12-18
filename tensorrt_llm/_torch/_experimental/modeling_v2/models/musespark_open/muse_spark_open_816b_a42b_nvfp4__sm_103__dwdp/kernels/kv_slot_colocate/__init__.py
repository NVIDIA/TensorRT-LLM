# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host code of the kv_slot_colocate fast path: the engine's ``RuntimeHooks.kv_cache_manager_class``.

``KvSlotColocate`` is the hook the executor's ``KvCacheCreator`` asks once per KV cache manager it
builds (the estimation manager and the serving manager). For the image's ``KVCacheManagerV2`` it
answers the subclass with ``manager.KvColocateMixin`` (``manager.colocated_class``), which requests the
co-located K/V slot order of the declared engine edits E1 + E2; for any other resolved class, or a KV
cache config that rebalances the pools (``enable_kv_pool_rebalance``: a pool resize remaps the physical
pages the die tables of ``global_decode_dielocal`` were learned on), it keeps the resolved class and
logs why once. Inert unless a model's hooks carry it: the engine edits change nothing for a manager that
does not set the order.
"""

from __future__ import annotations

from typing import Any

from tensorrt_llm.logger import logger

from ...dispatch import TAG


def engine_reads_k_page_offset() -> bool:
    """Whether the loaded ``libth_common.so`` is engine edit E2's (its ABI probe op answers >= 1)."""
    import torch

    try:
        return int(torch.ops.trtllm.kv_pool_mapping_k_page_offset_abi()) >= 1
    except (AttributeError, RuntimeError):
        return False


class KvSlotColocate:
    """``RuntimeHooks.kv_cache_manager_class`` of the dep8 target (see the module docstring)."""

    def __call__(self, resolved: type, kv_cache_config: Any) -> type:
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

        from .manager import colocated_class

        reason = None
        if resolved is not KVCacheManagerV2:
            reason = f"the executor resolved {getattr(resolved, '__name__', resolved)}, not KVCacheManagerV2"
        elif getattr(kv_cache_config, "enable_kv_pool_rebalance", False):
            reason = (
                "kv_cache_config.enable_kv_pool_rebalance is set (a pool resize remaps the pages)"
            )
        if reason is not None:
            logger.warning_once(
                f"{TAG} dep8 kv_slot_colocate: keeping {getattr(resolved, '__name__', resolved)} with the image's "
                f"slot order: {reason}",
                key="musespark_open.dep8.kv_slot_colocate.declined",
            )
            return resolved
        cls = colocated_class(resolved)
        logger.info_once(
            f"{TAG} dep8 kv_slot_colocate: the executor builds {cls.__name__} (KVCacheManagerV2 + the "
            "co-located K/V slot order of engine edits E1/E2)",
            key="musespark_open.dep8.kv_slot_colocate.class",
        )
        return cls

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The co-located K/V slot order of the KV cache manager V2 (declared engine edits E1 + E2) as a mixin.

What the engine edits do. With the rebuilt ``libtensorrt_llm.so`` (E1, ``storage/config.cpp``) the C++
storage config orders every pool whose coalesced buffer is made of per-layer (key, value) pairs, with a
layer count divisible by G, as ``K(l0..l{G-1}) V(l0..l{G-1}) K(lG..) V(lG..) ...`` instead of
``K(l0) V(l0) K(l1) V(l1) ...``, when the environment variable ``TRTLLM_KVCM2_KV_GROUP`` is G >= 2 at the
manager's construction (read once per construction; unset is the image's order). Then V(l) = K(l) + G
pages. With G = 128 KiB / 32 KiB = 4 for the checkpoint's 16 global layers, V sits at K + 2^17 (address
bit 17, outside the die-selecting address bits), so a head pair's K and V granules live
on the same die. The rebuilt ``libth_common.so`` (E2, ``thop/attentionOp.cpp``) takes each layer's K page
offset from an optional third column of the host pool mapping; with two columns it runs the image's
expression, so it is inert for every manager that does not write the column.

``KvColocateMixin`` makes a ``KVCacheManagerV2`` subclass request that order and describe it. It overrides
only documented hooks of ``KVCacheManagerV2`` (``_validate_speculative_config``, ``_build_cache_config``,
``_prepare_page_table_tensor``, ``_build_pool_mapping_tensors``, ``_kv_pool_mapping_offset``) and
``get_buffers``; no installed file is edited. The environment variable is set only between this manager's
``_build_cache_config`` and its ``_prepare_page_table_tensor`` (under a lock, the previous value restored),
which is where the C++ manager is built.

Step observers. ``copy_batch_block_offsets`` (called by ``TrtllmAttentionMetadata.prepare`` once per
forward, CUDA-graph replays included) and ``shutdown`` run the image's method unchanged, then tell each
object in ``STEP_OBSERVERS`` (host-side calls only: ``step(manager, dst, num_contexts, num_seqs)`` after
the copy, ``shutdown(manager)`` before the manager closes). ``global_decode_dielocal``'s installer registers
its engagement counter there; with no observer both are plain pass-throughs. An observer that raises is
logged once and never fails the forward.

Safety. If the loaded ``libtensorrt_llm.so`` is the image's, no pool is reordered and the manager stays
pristine (two-column mapping; logged). If it reordered a pool but the loaded ``libth_common.so`` cannot read
the third column (``engine_reads_k_page_offset``), construction raises: the image's attention op would
address the wrong pages. Declined (the variable is never set; logged): an NVFP4 KV cache, a cache that is not
a self-attention K+V cache, beam search, speculative decoding (draft-token KV relocation assumes the image's
order), disaggregated serving (the transfer page table needs a layer's K and V contiguous), SWA scratch
reuse (per-layer page tables, not validated), and ``TRTLLM_KV_GUARD_PAGE`` / ``TRTLLM_KV_FRESH_PAGE_FILL``
(the engine's own page fills write through the K/V axis of ``get_buffers``).

Validated with the order on and off: the logical K/V bytes, every attention output, host offload, block
and partial reuse are bitwise equal; the log lines carry this target's tag.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Dict, List, Optional, Tuple

import torch

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    CacheTypeCpp,
    DataType,
    PageIndexMode,
    Role,
    TensorWrapper,
    convert_to_torch_tensor,
    exact_div,
    prefer_pinned,
)
from tensorrt_llm.logger import logger

from ...dispatch import TAG
from . import engine_reads_k_page_offset
from .optin import MIXINS as OPTIN_MIXINS

#: The environment variable the rebuilt ``storage/config.cpp`` reads per manager construction.
KV_GROUP_ENV = "TRTLLM_KVCM2_KV_GROUP"
#: The engine's own page-fill switches; either set means the order is declined.
DECLINE_ENVS = ("TRTLLM_KV_GUARD_PAGE", "TRTLLM_KV_FRESH_PAGE_FILL")
#: Desired V - K distance in bytes: 128 KiB = address bit 17.
KV_COLOCATE_BYTES = 1 << 17

_ENV_LOCK = threading.Lock()
_NOT_SET = object()  # this manager did not touch the env var
_ABSENT = object()  # the env var did not exist before this manager set it

#: Host-side observers of every co-located-class manager's forwards (see the module docstring):
#: ``step(manager, dst, num_contexts, num_seqs)`` and ``shutdown(manager)``.
STEP_OBSERVERS: List[Any] = []


def _notify(method: str, *args) -> None:
    for observer in list(STEP_OBSERVERS):
        try:
            getattr(observer, method)(*args)
        except Exception as error:  # counting must never fail a forward or a shutdown
            logger.warning_once(
                f"{TAG} dep8 kv_slot_colocate: step observer {type(observer).__name__}.{method} failed: {error!r}",
                key=f"musespark_open.dep8.kv_slot_colocate.observer.{type(observer).__name__}.{method}",
            )


class KvColocateMixin:
    """Request and describe the co-located K/V slot order (see the module docstring)."""

    #: Desired V - K distance in bytes.
    kv_colocate_bytes: int = KV_COLOCATE_BYTES

    def __init__(self, *args, **kwargs):
        self._kvco_env_saved = _NOT_SET
        self._kvco_group = 0
        self._kvco_pools: Dict[int, int] = {}
        self._kvco_decline: Optional[str] = None
        self._kvco_spec = None
        try:
            super().__init__(*args, **kwargs)
        finally:
            self._kvco_restore_env()

    # ------------------------------------------------------------------ KVCacheManagerV2 hooks
    def _validate_speculative_config(self, spec_config) -> None:
        self._kvco_spec = spec_config
        return super()._validate_speculative_config(spec_config)

    def _build_cache_config(self, config):
        config = super()._build_cache_config(config)
        group, reason = self._kvco_plan(config)
        if group:
            with _ENV_LOCK:
                self._kvco_env_saved = os.environ.get(KV_GROUP_ENV, _ABSENT)
                os.environ[KV_GROUP_ENV] = str(group)
            self._kvco_group = group
        else:
            self._kvco_decline = reason
            logger.info(
                f"{TAG} dep8 kv_slot_colocate declined for this manager: {reason}; the image's slot order"
            )
        return config

    def _prepare_page_table_tensor(self, index_mapper_capacity: int) -> None:
        self._kvco_restore_env()
        self._kvco_pools = self._kvco_detect() if self._kvco_group else {}
        if self._kvco_pools and not engine_reads_k_page_offset():
            raise RuntimeError(
                f"{TAG} dep8 kv_slot_colocate: libtensorrt_llm.so reordered the KV slot (E1) but the loaded "
                "libth_common.so does not read the K page offset column (E2); mount both rebuilt libraries"
            )
        super()._prepare_page_table_tensor(index_mapper_capacity)
        if self._kvco_pools:
            for pool_id, group in self._kvco_pools.items():
                kv_offset = int(self.kv_offset[pool_id])
                if kv_offset != group:
                    raise RuntimeError(
                        f"{TAG} dep8 kv_slot_colocate: pool {pool_id}: kv_offset {kv_offset} != {group}"
                    )
            logger.info(
                f"{TAG} dep8 kv_slot_colocate: K/V co-located in pools {sorted(self._kvco_pools)} "
                f"(V = K + {self.kv_colocate_bytes} B); kv_offset {self.kv_offset.tolist()}; "
                f"K page offsets {self.kv_k_page_offsets()}"
            )
        elif self._kvco_group:
            logger.warning(
                f"{TAG} dep8 kv_slot_colocate: requested (G={self._kvco_group}) but no pool was reordered (the "
                "image's libtensorrt_llm.so, or no eligible pool); the image's slot order"
            )

    def _kv_pool_mapping_offset(self, layer_id, layer_group_id: int, key_base_addr: int) -> int:
        if int(layer_group_id) not in self._kvco_pools:
            return super()._kv_pool_mapping_offset(layer_id, layer_group_id, key_base_addr)
        # Column 1 keeps the meaning "position of the layer in its pool"; the address comes from column 2.
        return sorted(int(x) for x in self.impl.layer_grouping[int(layer_group_id)]).index(
            int(layer_id)
        )

    def _build_pool_mapping_tensors(self):
        pointers, mapping = super()._build_pool_mapping_tensors()
        if not self._kvco_pools or self._use_per_layer_page_tables:
            return pointers, mapping
        col2 = torch.full((mapping.shape[0],), -1, dtype=torch.int32)
        for layer_id in range(mapping.shape[0]):
            pool_id = int(mapping[layer_id, 0])
            if pool_id not in self._kvco_pools:
                continue
            k_addr = self.impl.get_mem_pool_base_address(layer_id, Role.KEY, PageIndexMode.SHARED)
            base = int(pointers[pool_id].reshape(-1)[0])
            col2[layer_id] = exact_div(k_addr - base, self.impl.get_page_stride(layer_id, Role.KEY))
        out = torch.empty(
            (mapping.shape[0], 3), dtype=torch.int32, device="cpu", pin_memory=prefer_pinned()
        )
        out[:, :2] = mapping
        out[:, 2] = col2
        return pointers, out

    def get_buffers(self, layer_idx: int, kv_layout: str = "NHD") -> Optional[torch.Tensor]:
        """The image's view for pristine pools. For a co-located pool: the same shape and base (K of this
        layer), but axis 1 is no longer (K, V) of one block; address V pages as the K page index +
        ``kv_offset`` (the block-offset V entry)."""
        layer_offset = self.layer_offsets[layer_idx]
        if (
            not self._kvco_pools
            or int(self.impl.get_layer_group_id(layer_offset)) not in self._kvco_pools
        ):
            return super().get_buffers(layer_idx, kv_layout)
        assert kv_layout in ("NHD", "HND"), f"Unsupported kv_layout: {kv_layout}"
        pool_id = int(self.impl.get_layer_group_id(layer_offset))
        addr_key = self.impl.get_mem_pool_base_address(layer_offset, Role.KEY, PageIndexMode.SHARED)
        addr_value = self.impl.get_mem_pool_base_address(
            layer_offset, Role.VALUE, PageIndexMode.SHARED
        )
        page = self.impl.get_page_stride(layer_offset, Role.KEY)
        assert addr_value - addr_key == self._kvco_pools[pool_id] * page
        heads = self.num_kv_heads_per_layer[layer_offset]
        head_dim = self.head_dim_per_layer[layer_offset]
        n = self.impl.get_page_index_upper_bound(layer_offset, Role.KEY) // self.kv_factor
        if kv_layout == "NHD":
            shape = [n, self.kv_factor, self.tokens_per_block, heads, head_dim]
        else:
            shape = [n, self.kv_factor, heads, self.tokens_per_block, head_dim]
        return convert_to_torch_tensor(TensorWrapper(addr_key, self.dtype, shape))

    # ------------------------------------------------------------------ step observers (host only)
    def copy_batch_block_offsets(
        self, dst_tensor, request_ids, beam_width, num_contexts, num_seqs, *args, **kwargs
    ):
        result = super().copy_batch_block_offsets(
            dst_tensor, request_ids, beam_width, num_contexts, num_seqs, *args, **kwargs
        )
        if STEP_OBSERVERS:
            _notify("step", self, dst_tensor, num_contexts, num_seqs)
        return result

    def shutdown(self):
        if STEP_OBSERVERS:
            _notify("shutdown", self)
        return super().shutdown()

    # ------------------------------------------------------------------ what the target reads
    def kv_colocated_pools(self) -> Dict[int, int]:
        """``{pool id: V - K distance in pages}`` of the pools whose slot this manager co-located."""
        return dict(self._kvco_pools)

    def kv_layer_k_page_offset(self, local_layer: int) -> int:
        """K page offset of a local layer inside its pool slot (what the attention op adds to the pool pointer)."""
        row = self.kv_cache_pool_mapping[local_layer].tolist()
        if len(row) >= 3 and row[2] >= 0:
            return int(row[2])
        return int(row[1]) * self.kv_factor

    def kv_k_page_offsets(self) -> Dict[int, list]:
        """``{pool id: [K page offset of each of its local layers, in local-layer order]}`` of the co-located pools."""
        out: Dict[int, list] = {}
        for local in range(self.kv_cache_pool_mapping.shape[0]):
            pool_id = int(self.kv_cache_pool_mapping[local][0])
            if pool_id in self._kvco_pools:
                out.setdefault(pool_id, []).append(self.kv_layer_k_page_offset(local))
        return out

    # ------------------------------------------------------------------ internals
    def _kvco_plan(self, config) -> Tuple[int, Optional[str]]:
        if self.dtype == DataType.NVFP4:
            return 0, "NVFP4 KV cache (block-scale pools are addressed by layer index)"
        if self.kv_cache_type != CacheTypeCpp.SELF:
            return 0, f"cache type {self.kv_cache_type} (needs a self-attention K+V cache)"
        if self.max_beam_width != 1:
            return 0, "beam search (not validated)"
        if self._kvco_spec is not None:
            return (
                0,
                "speculative decoding (draft-token KV relocation assumes the image's slot order)",
            )
        if getattr(self, "is_disagg", False):
            return (
                0,
                "disaggregated serving (the KV transfer page table needs K and V of a layer contiguous)",
            )
        if getattr(self, "enable_swa_scratch_reuse", False):
            return 0, "SWA scratch reuse (per-layer page tables, not validated)"
        for name in DECLINE_ENVS:
            if os.environ.get(name, "").strip():
                return 0, f"{name} is set (fills pages through get_buffers' K/V axis)"
        sizes = {
            int(b.size)
            for layer in config.layers
            for b in getattr(layer, "buffers", ())
            if b.role == Role.KEY
        }
        if len(sizes) != 1:
            return 0, f"K page sizes {sorted(sizes)} are not uniform"
        page = sizes.pop()
        if page <= 0 or self.kv_colocate_bytes % page or self.kv_colocate_bytes // page < 2:
            return (
                0,
                f"page {page} B does not divide kv_colocate_bytes {self.kv_colocate_bytes} into >= 2 layers",
            )
        return self.kv_colocate_bytes // page, None

    def _kvco_detect(self) -> Dict[int, int]:
        pools = {}
        for pool_id, layer_ids in enumerate(self.impl.layer_grouping):
            deltas = set()
            for layer_id in layer_ids:
                try:
                    k = self.impl.get_mem_pool_base_address(
                        layer_id, Role.KEY, PageIndexMode.SHARED
                    )
                    v = self.impl.get_mem_pool_base_address(
                        layer_id, Role.VALUE, PageIndexMode.SHARED
                    )
                except (KeyError, IndexError):
                    deltas.add(None)
                    continue
                page = self.impl.get_page_stride(layer_id, Role.KEY)
                deltas.add((v - k) // page if (v - k) % page == 0 else None)
            if deltas == {1} or None in deltas:
                continue
            if deltas != {self._kvco_group}:
                raise RuntimeError(
                    f"{TAG} dep8 kv_slot_colocate: pool {pool_id}: unexpected V-K "
                    f"page distances {deltas}"
                )
            pools[pool_id] = self._kvco_group
        return pools

    def _kvco_restore_env(self) -> None:
        saved = getattr(self, "_kvco_env_saved", _NOT_SET)
        if saved is _NOT_SET:
            return
        with _ENV_LOCK:
            if saved is _ABSENT:
                os.environ.pop(KV_GROUP_ENV, None)
            else:
                os.environ[KV_GROUP_ENV] = saved
            self._kvco_env_saved = _NOT_SET


_CLASSES: Dict[type, type] = {}


def colocated_class(resolved: type) -> type:
    """``KvColocateMixin`` over ``resolved`` (one class per resolved class, so the executor's estimation
    and serving managers are the same class)."""
    cls = _CLASSES.get(resolved)
    if cls is None:
        # OPTIN_MIXINS: the opt-in prefix line and side-stream resume (optin.py); passthroughs unless enabled.
        cls = type(
            f"Dep8Colocated{resolved.__name__}",
            (*OPTIN_MIXINS, KvColocateMixin, resolved),
            {"__module__": __name__},
        )
        _CLASSES[resolved] = cls
    return cls

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KV cache manager V2 for Step-5's sliding-window and sparse-attention layers.

Step-5's decoder repeats [sliding, sliding, sliding, full], optionally followed
by shared sliding-window MTP layers (e.g., Layer 92 for 3-head stateless MTP).
The sliding layers keep a ``sliding_window``-token window (the engine derives
the per-layer windows from ``layer_types`` and ``mtp_layer_types``, so V2 gives
them a life cycle of their own); the full-attention layers keep the whole
sequence and, beside their K/V, the sparse indexer's state. Sliding and draft
heads are padded to 256 for paged FMHA. The full-attention layers can store
their native 192 columns when ``TRTLLM_STEP5_NATIVE_SPARSE_KV=1`` is set.

Two indexer storage layouts are supported:

1. **Packed 2-pool layout (default, ``compact_kz=False``)**:
   Each full-attention block stores one ``Role.INDEX_KEY`` page holding
   ``tokens_per_block`` bf16 ``[k | z]`` rows followed by
   ``tokens_per_block // region_block_size`` BF16 region summaries. Both
   parts share the full-attention life cycle and slot space, and partial block
   reuse stays enabled.

2. **Compact 3-pool layout (opt-in, ``compact_kz=True`` or
   :class:`Step5CompactCacheManager`)**:
   Once an 8-token region is compressed into its 512-byte BF16 summary, its bf16
   ``[k | z]`` rows are never read again. Compact mode decouples the two
   lifetimes natively inside ``KVCacheManagerV2``:

   * ``Role.INDEX_KEY`` on each full-attention layer holds only the BF16 region
     summaries (``2,048 B/block`` = ``64 B/token``) under dedicated
     ``coalescing_group=3`` so V2 places summaries in their own physical pool
     across every KV-head split.
   * Per-token bf16 ``[k | z]`` (``32,768 B/block``) lives in appended virtual
     ``AttentionLayerConfig`` layers with ``DataRole("index_kz")``, a small
     sliding window (default ``kz_window_size=32``), and ``ReusePolicy.PRIVATE``.
   * Partial reuse is disabled so resumed requests align to complete
     ``tokens_per_block`` (32-token = 4-region) boundaries and never depend on
     historical ``[k | z]`` rows from a donor block.
   * Disaggregated serving (``page_table_spec``, ``get_disagg_role_mapper_kinds``,
     ``get_disagg_global_layer_ids``) exposes ``INDEX_KZ`` as ``REPLICATED``
     with its sliding window so NIXL transfers full-history summaries plus only
     the active tail 1-2 ``[k | z]`` blocks.

Every view this manager serves is slot-major: index it with the raw slot ids of
the request's block table (``get_batch_cache_indices(..., raw_indices=True)``,
or ``kv_cache_block_offsets[pool, :, 0] // scale`` on the device, see
:meth:`Step5CacheManager.get_block_offset_slot_scale` and
:meth:`Step5CacheManager.get_block_offset_slot_scale_kz`).

The GPU budget is split between the life cycles by the engine's limits:
* Each private ``kz`` pool receives only its active sliding-window slots
  (padded for ``max_util_for_resume``).
* Each reusable sliding-window pool receives its active batch windows plus,
  when endpoint-aware SWA reuse is active (``swa_endpoint_rewind_tokens > 0``
  or a non-``ALL_REUSABLE`` reuse policy), retained endpoint slots capped at 8%
  of GPU grains so multi-session prefix reuse avoids SWA starvation without
  over-shrinking the full-attention pool.
* The full-attention life cycle takes every remaining grain.
"""

import copy
import math
import os
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple

import torch

from tensorrt_llm._torch.disaggregation.resource.page import MapperKind
from tensorrt_llm._torch.model_config import KVCacheLayerSpec
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    BlockReusePolicy,
    KVCacheManagerV2,
    Role,
    _get_generation_kv_capacity,
    _gpu_alloc_granularity,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.page_table import PageTableSpec, Replicated
from tensorrt_llm._torch.pyexecutor.resource_manager import get_pp_layers
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType as CacheTypeCpp
from tensorrt_llm.logger import logger
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BufferConfig,
    DataRole,
    LayerId,
    PageIndexMode,
    ReusePolicy,
)

from .cache_params import (
    STEP5_DEFAULT_KZ_SLIDING_WINDOW,
    STEP5_INDEX_KZ_DTYPE,
    STEP5_INDEX_KZ_PLANES,
    STEP5_INDEX_SUMMARY_DTYPE,
    STEP5_SUMMARY_COALESCING_GROUP,
    STEP5_SWA_REUSE_MAX_GPU_FRACTION,
    Step5IndexerCacheGeometry,
    step5_compact_kz_enabled,
    step5_kv_head_dim,
    step5_kz_pool_blocks,
    step5_sliding_pool_blocks,
    step5_swa_reuse_pool_blocks,
    step5_text_config,
    step5_window_blocks,
)

INDEX_KZ = DataRole("index_kz")
_MAIN_KV_ROLES = (Role.KEY, Role.VALUE)
_IDENTITY_PAGE_INDEX_EXPANSION = 1


def _cache_head_dims(
    geometry: Step5IndexerCacheGeometry, head_dim: int, num_layers: int
) -> list[int]:
    """Keep the native width only on layers served exclusively by sparse attention."""
    padded = step5_kv_head_dim(head_dim)
    # Default off (0): use uniform 256-wide pages everywhere; set
    # TRTLLM_STEP5_NATIVE_SPARSE_KV=1 at manager construction to store native
    # 192-column pages on sparse layers and save 25% full-attention KV bytes.
    native = os.environ.get("TRTLLM_STEP5_NATIVE_SPARSE_KV") == "1"
    return [
        head_dim if native and geometry.is_sparse_layer(layer) else padded
        for layer in range(num_layers)
    ]


@dataclass(frozen=True)
class Step5PoolSplit:
    """How the GPU budget is split between the life cycles."""

    # V2's initial_pool_ratio: one share per life cycle, in life-cycle order.
    ratio: tuple[float, ...]
    # Slots each sliding-window pool must hold, by window.
    sliding_blocks: dict[int, int]
    # Allocator grains of the sliding-window pools, together, and of the
    # full-attention pools (the rest of the budget).
    sliding_grains: int
    full_grains: int
    grain_bytes: int
    # Slots and allocator grains reserved for the private compact ``kz`` pool (0 when packed).
    kz_blocks: int = 0
    kz_grains: int = 0


class Step5CacheManager(KVCacheManagerV2):
    """V2 manager whose full-attention layers also hold the sparse indexer state."""

    # Keep a bounded part of the assistant response reusable in the next turn.
    _swa_protected_decode_tokens = 4096
    _default_compact_kz: bool = False

    def __init__(
        self,
        *args,
        pretrained_config: Optional[Any] = None,
        sparse_attention_config: Optional[Any] = None,
        compact_kz: Optional[bool] = None,
        kz_window_size: int = STEP5_DEFAULT_KZ_SLIDING_WINDOW,
        use_coalescing_isolation: bool = True,
        **kwargs,
    ) -> None:
        if pretrained_config is None:
            raise ValueError("Step5CacheManager needs the checkpoint's pretrained_config")
        if sparse_attention_config is not None:
            raise ValueError(
                "Step-5 reads its sparse geometry from text_config.sparse_config; "
                "a sparse_attention_config would describe a different algorithm"
            )
        text_config = step5_text_config(pretrained_config)
        if compact_kz is not None:
            self.compact_kz = bool(compact_kz)
        elif self._default_compact_kz:
            self.compact_kz = True
        else:
            self.compact_kz = step5_compact_kz_enabled(text_config)
        if int(kz_window_size) <= 0:
            raise ValueError(f"kz_window_size must be positive, got {kz_window_size}")
        self.kz_window_size = int(kz_window_size)
        self._use_coalescing_isolation = bool(use_coalescing_isolation)
        self._kz_virtual_layer_by_global: Dict[int, int] = {}
        self._kz_global_layer_by_virtual: Dict[int, int] = {}
        self._kz_pool_id: Optional[int] = None
        kv_cache_config = args[0] if args else kwargs.get("kv_cache_config")
        dtype = kwargs.setdefault("dtype", DataType.BF16)
        if (
            dtype != DataType.BF16
            or getattr(kv_cache_config, "dtype", "auto") != "auto"
            or kwargs.get("cold_page_codec_provider") is not None
            or getattr(kv_cache_config, "mixed_precision_kv", None) is not None
        ):
            raise ValueError("Step-5 requires a uniform BF16 KV cache")
        self._enable_block_reuse_requested = bool(
            getattr(kv_cache_config, "enable_block_reuse", False)
        )
        # Decoupled PRIVATE kz blocks are not in the radix tree, so compact mode
        # aligns prefix reuse to whole tokens_per_block boundaries.
        self._supports_partial_reuse = not self.compact_kz
        # Set before super().__init__: _build_base_config calls
        # _extra_buffers_per_layer and get_layer_bytes_per_token, which read it.
        self.step5_geometry = Step5IndexerCacheGeometry.from_config(text_config)
        _, layer_count = get_pp_layers(
            kwargs["num_layers"],
            kwargs["mapping"],
            spec_config=kwargs.get("spec_config"),
            layer_mask=kwargs.get("layer_mask"),
        )
        widths = _cache_head_dims(self.step5_geometry, int(text_config.head_dim), layer_count)
        # The profiling manager normally puts every attention layer in a single
        # full-context group. Use padded pages there so its offset table stays
        # indexed by pool, including the private indexer pool.
        if kwargs.get("is_estimating_kv_cache") and not getattr(
            kv_cache_config, "max_attention_window", None
        ):
            widths = [step5_kv_head_dim(int(text_config.head_dim))] * layer_count
        # Keep the scalar wire format for homogeneous layouts.
        kwargs["head_dim"] = widths[0] if len(set(widths)) == 1 else widths
        num_kv_heads = kwargs.get("num_kv_heads")
        num_groups = getattr(text_config, "num_attention_groups", None)
        if isinstance(num_kv_heads, int) and num_groups is not None and num_kv_heads != num_groups:
            raise ValueError(
                f"Step-5 has {num_groups} KV heads (num_attention_groups), but the cache "
                f"was asked for {num_kv_heads}"
            )
        super().__init__(*args, **kwargs)
        if self.num_attention_op_pools != self.num_pools or self._use_per_layer_page_tables:
            raise ValueError(
                "Step-5 requires pool-indexed block tables. Use separate windows for "
                "sliding and full attention when their page widths differ."
            )
        if any(
            self.head_dim_per_layer[local] != widths[layer]
            for local, layer in enumerate(self.pp_layers)
        ):
            raise ValueError("Step-5 KV page widths disagree with the model's attention layers")
        if self.kv_cache_type != CacheTypeCpp.SELF:
            raise ValueError(f"Step-5 keeps both K and V, got cache type {self.kv_cache_type}")
        self.step5_regions_per_block = self.step5_geometry.regions_per_block(self.tokens_per_block)
        self._check_index_page_mapping()
        if self.compact_kz:
            self._init_kz_pool_state()
            self._check_compact_invariants()

    @property
    def is_compact_kz(self) -> bool:
        """Whether ``[k | z]`` is decoupled into its own sliding-window pool."""
        return self.compact_kz

    # ------------------------------------------------------------------
    # Layer bookkeeping
    # ------------------------------------------------------------------
    @property
    def sparse_layer_ids(self) -> tuple[int, ...]:
        """Global ids of the layers that hold indexer state."""
        return self.step5_geometry.sparse_layer_ids

    @property
    def local_sparse_layer_ids(self) -> List[int]:
        """Sparse layers this rank holds, in model order."""
        return [layer for layer in self.sparse_layer_ids if layer in self.layer_offsets]

    def _is_local_sparse(self, local_layer_idx: int) -> bool:
        return self.step5_geometry.is_sparse_layer(self.pp_layers[local_layer_idx])

    @property
    def _kz_disagg_global_layer_base(self) -> int:
        """Global layer id offset for virtual ``index_kz`` layers, strictly past
        all decoder and MTP layers (e.g. 92 without MTP, 93 with 1 MTP layer).
        """
        return max(int(self.num_layers), int(self.step5_geometry.num_layers))

    # ------------------------------------------------------------------
    # Buffer registration and sizing
    # ------------------------------------------------------------------
    @staticmethod
    def _collect_life_cycles(
        config: Any,
    ) -> tuple[dict[tuple, dict[tuple[int, int], int]], dict[tuple, Optional[int]]]:
        """Group ``config.layers`` into V2 life cycles and coalesced pools.

        Keys pools by ``(coalescing_group, buffer.size)`` matching V2's C++
        storage coalescer.
        """
        life_cycles: dict[tuple, dict[tuple[int, int], int]] = {}
        windows: dict[tuple, Optional[int]] = {}
        for layer in config.layers:
            buffers = list(layer.buffers)
            key = (
                layer.sliding_window_size,
                layer.num_sink_tokens,
                bool(buffers) and bool(buffers[0].is_sparse),
                layer.reuse_policy,
            )
            windows[key] = layer.sliding_window_size
            pools = life_cycles.setdefault(key, {})
            for buffer in buffers:
                pool_key = (int(buffer.coalescing_group), int(buffer.size))
                pools[pool_key] = pools.get(pool_key, 0) + 1
        return life_cycles, windows

    def _build_cache_config(self, config: Any) -> Any:
        """Register compact virtual ``kz`` layers when enabled and derive or
        adapt the GPU life-cycle split.
        """
        config = super()._build_cache_config(config)
        self._kz_virtual_layer_by_global = {}
        self._kz_global_layer_by_virtual = {}
        if self.compact_kz and self.local_sparse_layer_ids:
            layers = list(config.layers)
            kz_bytes = self._kz_page_bytes(config.tokens_per_block)
            next_local_id = len(layers)
            for global_layer_id in self.local_sparse_layer_ids:
                virt_local = next_local_id
                next_local_id += 1
                self._kz_virtual_layer_by_global[global_layer_id] = virt_local
                self._kz_global_layer_by_virtual[virt_local] = global_layer_id
                layers.append(
                    AttentionLayerConfig(
                        layer_id=LayerId(virt_local),
                        buffers=[BufferConfig(role=INDEX_KZ, size=kz_bytes, coalescing_group=0)],
                        sliding_window_size=self.kz_window_size,
                        reuse_policy=ReusePolicy.PRIVATE,
                    )
                )
            # Enforce whole-block reuse alignment even when speculative decoding
            # applies reuse_match_backoff (e.g. 93L MTP backoff=1), so resumed
            # prefills never start mid-block without private [k | z] rows.
            reuse_alignment = max(
                int(getattr(config, "reuse_match_alignment", 1) or 1),
                int(config.tokens_per_block),
            )
            config = replace(config, layers=layers, reuse_match_alignment=reuse_alignment)

        self.step5_pool_split = None
        if config.initial_pool_ratio is not None:
            if self.compact_kz and self._kz_virtual_layer_by_global:
                return self._adapt_initial_pool_ratio_for_kz(config)
            return config
        if config.typical_step is not None:
            return config
        split = self._derive_pool_split(config)
        if split is None:
            return config
        self.step5_pool_split = split
        return replace(config, initial_pool_ratio=list(split.ratio))

    def _adapt_initial_pool_ratio_for_kz(self, config: Any) -> Any:
        """Adapt a legacy 2-group ``initial_pool_ratio`` (e.g. ``[0.05, 0.95]``)
        to the 3-group compact layout by carving out the exact ``kz`` share.

        A ratio that already lists every life cycle (3 entries) is kept verbatim.
        """
        ratio = list(config.initial_pool_ratio)
        life_cycles, windows = self._collect_life_cycles(config)
        keys = list(life_cycles)
        if len(ratio) == len(keys):
            return config
        kz_keys = []
        for layer in config.layers:
            if int(layer.layer_id) not in self._kz_global_layer_by_virtual:
                continue
            buffers = list(layer.buffers)
            key = (
                layer.sliding_window_size,
                layer.num_sink_tokens,
                bool(buffers) and bool(buffers[0].is_sparse),
                layer.reuse_policy,
            )
            if key not in kz_keys:
                kz_keys.append(key)
        if len(kz_keys) != 1 or len(ratio) != len(keys) - 1:
            return config
        if any(float(r) <= 0.0 for r in ratio):
            return config

        kz_key = kz_keys[0]
        kz_idx = keys.index(kz_key)
        quota = int(config.cache_tiers[0].quota)
        grain = _gpu_alloc_granularity(quota)
        total_grains = max(1, -(-quota // grain))
        chunk_tokens = (
            self.max_num_tokens if self.max_num_tokens is not None else self.max_seq_len
        ) + self.num_extra_kv_tokens
        max_util = float(getattr(config, "max_util_for_resume", 0.95) or 0.95)
        kz_blocks = step5_kz_pool_blocks(
            max_batch_size=self._get_generation_request_capacity(),
            kz_window=int(windows[kz_key]),
            chunk_tokens=int(chunk_tokens),
            tokens_per_block=self.tokens_per_block,
            headroom=self._generation_kv_capacity_headroom,
            beam_width=self.max_beam_width,
            max_util_for_resume=max_util,
        )
        kz_grains = sum(
            -(-kz_blocks * page * count // grain)
            for (_cg, page), count in life_cycles[kz_key].items()
        )
        r_kz = min(0.25, max(1e-4, kz_grains / total_grains))
        ratio_sum = sum(float(r) for r in ratio)
        scaled = [(float(r) / ratio_sum) * (1.0 - r_kz) for r in ratio]
        adapted = scaled[:kz_idx] + [r_kz] + scaled[kz_idx:]
        # Absorb float64->float32 rounding residual into the largest entry.
        largest = max(range(len(adapted)), key=lambda i: adapted[i])
        adapted[largest] += 1.0 - sum(adapted)
        logger.info(
            f"Step5CacheManager (compact_kz): adapted {len(ratio)}-group pool_ratio "
            f"{ratio} -> {[round(x, 6) for x in adapted]} "
            f"(kz_blocks={kz_blocks}, kz_grains={kz_grains}/{total_grains})"
        )
        return replace(config, initial_pool_ratio=adapted)

    def _derive_pool_split(self, config: Any) -> Optional[Step5PoolSplit]:
        """Split the GPU budget across all life cycles in allocator grains.

        * Private sliding life cycles (compact ``kz``) receive only their active
          sliding-window slots padded by ``1 / max_util_for_resume``.
        * Reusable sliding life cycles (``SWA-512``) receive their active batch
          windows plus, when endpoint-aware SWA reuse is active, retained
          session endpoint slots capped at ``STEP5_SWA_REUSE_MAX_GPU_FRACTION``
          and never crowding out one ``max_seq_len`` full-attention request.
        * The full-attention life cycle takes every remaining grain.
        """
        life_cycles, windows = self._collect_life_cycles(config)
        full = [key for key, window in windows.items() if window is None]
        sliding = [key for key, window in windows.items() if window is not None]
        if len(full) != 1 or not sliding:
            return None

        quota = int(config.cache_tiers[0].quota)
        grain = _gpu_alloc_granularity(quota)
        total_grains = -(-quota // grain)

        def grains(key: tuple, slots: int) -> int:
            return sum(
                -(-slots * page * count // grain) for (_cg, page), count in life_cycles[key].items()
            )

        chunk_tokens = (
            self.max_num_tokens if self.max_num_tokens is not None else self.max_seq_len
        ) + self.num_extra_kv_tokens
        headroom = self._generation_kv_capacity_headroom
        gen_cap = self._get_generation_request_capacity()
        max_util = float(getattr(config, "max_util_for_resume", 0.95) or 0.95)

        enable_block_reuse = bool(
            getattr(self, "enable_block_reuse", self._enable_block_reuse_requested)
        )
        endpoint_reuse_active = enable_block_reuse and (
            self._swa_endpoint_rewind > 0
            or self.block_reuse_policy != BlockReusePolicy.ALL_REUSABLE
        )
        if enable_block_reuse and not endpoint_reuse_active:
            logger.warning(
                "Step5CacheManager: enable_block_reuse=True with default "
                "swa_endpoint_rewind_tokens=0 and no explicit pool_ratio leaves the "
                "SWA-512 pool sized for active batches only; multi-turn prefix reuse "
                "under concurrent load will evict SWA endpoints. Set "
                "kv_cache_config.block_reuse_config.swa_endpoint_rewind_tokens=1024 "
                "(and optionally pool_ratio=[0.05, 0.95])."
            )

        # Pass 1: bare minimum active blocks for every sliding life cycle.
        base_blocks: dict[tuple, int] = {}
        base_grains: dict[tuple, int] = {}
        for key in sliding:
            win = int(windows[key])
            if key[3] == ReusePolicy.PRIVATE:
                need = step5_kz_pool_blocks(
                    max_batch_size=gen_cap,
                    kz_window=win,
                    chunk_tokens=int(chunk_tokens),
                    tokens_per_block=self.tokens_per_block,
                    headroom=headroom,
                    beam_width=self.max_beam_width,
                    max_util_for_resume=max_util,
                )
            else:
                need = step5_sliding_pool_blocks(
                    max_batch_size=gen_cap,
                    window=win,
                    chunk_tokens=int(chunk_tokens),
                    tokens_per_block=self.tokens_per_block,
                    headroom=headroom,
                    beam_width=self.max_beam_width,
                )
            base_blocks[key] = need
            base_grains[key] = grains(key, need)

        one_request = -(-(self.max_seq_len + headroom) // self.tokens_per_block)
        full_min_grains = grains(full[0], one_request)
        if sum(base_grains.values()) + full_min_grains > total_grains:
            return None

        # Pass 2: expand reusable SWA life cycles for multi-session endpoint reuse,
        # bounded by both the 8% cap and spare grains above one full request.
        spare_grains = total_grains - sum(base_grains.values()) - full_min_grains
        final_blocks: dict[tuple, int] = dict(base_blocks)
        final_grains: dict[tuple, int] = dict(base_grains)
        if endpoint_reuse_active:
            rewind = self._swa_endpoint_rewind
            for key in sliding:
                if key[3] == ReusePolicy.PRIVATE:
                    continue
                win = int(windows[key])
                active_blocks = base_blocks[key]
                active_g = base_grains[key]
                cap_g = max(
                    active_g,
                    min(
                        int(total_grains * STEP5_SWA_REUSE_MAX_GPU_FRACTION),
                        active_g + spare_grains,
                    ),
                )
                slot_bytes = sum(page * count for (_cg, page), count in life_cycles[key].items())
                max_blocks = (cap_g * grain) // max(1, slot_bytes)
                # Multi-pool life cycles round each
                # pool independently to whole grains; tighten so exact grains <= cap_g.
                while max_blocks > active_blocks and grains(key, max_blocks) > cap_g:
                    max_blocks -= 1
                total_blocks = step5_swa_reuse_pool_blocks(
                    active_blocks=active_blocks,
                    max_batch_size=gen_cap,
                    window=win,
                    rewind_tokens=rewind,
                    tokens_per_block=self.tokens_per_block,
                    headroom=headroom,
                    max_blocks=max_blocks,
                )
                new_g = grains(key, total_blocks)
                spare_grains -= new_g - active_g
                final_blocks[key] = total_blocks
                final_grains[key] = new_g

        full_grains = total_grains - sum(final_grains.values())
        ratio = tuple(
            (full_grains if key == full[0] else final_grains[key]) / total_grains
            for key in life_cycles
        )
        sliding_blocks: dict[int, int] = {}
        kz_blocks = 0
        kz_grains = 0
        for key in sliding:
            win = int(windows[key])
            if key[3] == ReusePolicy.PRIVATE:
                kz_blocks = final_blocks[key]
                kz_grains = final_grains[key]
                if win not in sliding_blocks:
                    sliding_blocks[win] = final_blocks[key]
            else:
                sliding_blocks[win] = final_blocks[key]
        return Step5PoolSplit(
            ratio=ratio,
            sliding_blocks=sliding_blocks,
            sliding_grains=sum(final_grains.values()),
            full_grains=full_grains,
            grain_bytes=grain,
            kz_blocks=kz_blocks,
            kz_grains=kz_grains,
        )

    def _get_pool_roles(self, pool_id: int) -> Tuple[DataRole, Optional[DataRole]]:
        if self.compact_kz and (pool_id, INDEX_KZ) in self._pool_layer_ids_by_role:
            return INDEX_KZ, None
        return super()._get_pool_roles(pool_id)

    def _kz_page_bytes(self, tokens_per_block: int) -> int:
        return self.step5_geometry.kz_bytes_per_token * tokens_per_block

    def _summary_page_bytes(self, tokens_per_block: int) -> int:
        return self.step5_geometry.summary_bytes_per_token * tokens_per_block

    def _index_page_bytes(self, tokens_per_block: int) -> int:
        if self.compact_kz:
            return self._summary_page_bytes(tokens_per_block)
        return self.step5_geometry.bytes_per_token * tokens_per_block

    def _extra_buffers_per_layer(self, *, tokens_per_block: int) -> dict[int, list[BufferConfig]]:
        """One ``Role.INDEX_KEY`` page per block on every local sparse layer."""
        self.step5_geometry.regions_per_block(tokens_per_block)
        if self.compact_kz:
            summary_bytes = self._summary_page_bytes(tokens_per_block)
            cg = STEP5_SUMMARY_COALESCING_GROUP if self._use_coalescing_isolation else 0
            return {
                local_idx: [
                    BufferConfig(role=Role.INDEX_KEY, size=summary_bytes, coalescing_group=cg)
                ]
                for local_idx, layer_id in enumerate(self.pp_layers)
                if self.step5_geometry.is_sparse_layer(layer_id)
            }
        page_bytes = self._index_page_bytes(tokens_per_block)
        main_sizes = self._main_page_sizes(tokens_per_block)
        if page_bytes in main_sizes:
            raise ValueError(
                f"A {page_bytes}-byte Step-5 indexer page would coalesce into a K/V pool "
                f"(main page sizes {sorted(main_sizes)})"
            )
        return {
            local_idx: [BufferConfig(role=Role.INDEX_KEY, size=page_bytes)]
            for local_idx, layer_id in enumerate(self.pp_layers)
            if self.step5_geometry.is_sparse_layer(layer_id)
        }

    def _main_page_sizes(self, tokens_per_block: int) -> set[int]:
        """Every K/V page size a local layer can have, at any
        split of its KV heads over ranks; the same on every TP and DP layout.
        """
        sizes = set()
        for local_idx, layer_id in enumerate(self.pp_layers):
            heads = self.num_kv_heads_per_layer[local_idx]
            total = (
                self.num_kv_heads
                if isinstance(self.num_kv_heads, int)
                else self.num_kv_heads[layer_id]
            )
            if not heads or not total:
                continue
            for role in self._get_buffer_roles_for_layer(local_idx):
                page = (
                    KVCacheManagerV2.get_layer_bytes_per_token(self, local_idx, role)
                    * tokens_per_block
                )
                sizes.update(page // heads * h for h in range(1, total + 1))
        return sizes

    def get_layer_bytes_per_token(self, local_layer_idx: int, data_role: DataRole) -> int:
        if self.compact_kz and local_layer_idx >= self.num_local_layers:
            if data_role in (INDEX_KZ, Role.ALL):
                return self.step5_geometry.kz_bytes_per_token
            return 0
        sparse = self._is_local_sparse(local_layer_idx)
        index_bpt = (
            self.step5_geometry.summary_bytes_per_token
            if self.compact_kz
            else self.step5_geometry.bytes_per_token
        )
        if data_role == Role.INDEX_KEY:
            return index_bpt if sparse else 0
        cache_bytes = super().get_layer_bytes_per_token(local_layer_idx, data_role)
        if data_role == Role.ALL and sparse:
            cache_bytes += index_bpt
        return cache_bytes

    def get_cache_bytes_per_token(self) -> int:
        return sum(
            self.get_layer_bytes_per_token(local_layer_idx, Role.ALL)
            for local_layer_idx in range(self.num_local_layers)
        )

    def _get_runtime_cache_size_layer_components(self) -> tuple[List[int], List[Optional[int]]]:
        layer_sizes, attention_windows = super()._get_runtime_cache_size_layer_components()
        if self.compact_kz:
            kz_bpt = self.step5_geometry.kz_bytes_per_token
            for _ in self.local_sparse_layer_ids:
                layer_sizes.append(kz_bpt)
                attention_windows.append(self.kz_window_size)
        return layer_sizes, attention_windows

    @staticmethod
    def _text_model_config(model_config: Any, num_layers: Optional[int] = None) -> Any:
        """Give the V2 cost model each layer's physical width and unsharded heads."""
        text_config = step5_text_config(model_config.pretrained_config)
        geometry = Step5IndexerCacheGeometry.from_config(text_config)
        widths = _cache_head_dims(
            geometry, int(text_config.head_dim), num_layers or geometry.num_layers
        )
        text_model_config = copy.copy(model_config)
        text_model_config.pretrained_config = text_config
        # V2 rounds per-layer heads up across TP, including replicated KV heads.
        text_model_config.set_kv_cache_layer_specs(
            [
                KVCacheLayerSpec(
                    head_dim=width,
                    num_kv_heads=text_config.num_attention_groups,
                    num_q_heads=text_config.num_attention_heads,
                )
                for width in widths
            ]
        )
        return text_model_config

    @staticmethod
    def _local_sparse_layer_count(
        model_config: Any, mapping: Any, num_layers: Optional[int]
    ) -> int:
        geometry = Step5IndexerCacheGeometry.from_config(model_config.pretrained_config)
        total_layers = geometry.num_layers if num_layers is None else num_layers
        local_layers, _ = get_pp_layers(total_layers, mapping)
        return sum(geometry.is_sparse_layer(layer) for layer in local_layers)

    @classmethod
    def _resolve_static_compact_kz(cls, pretrained_config: Any, compact_kz: Optional[bool]) -> bool:
        if compact_kz is not None:
            return bool(compact_kz)
        if cls._default_compact_kz:
            return True
        return step5_compact_kz_enabled(pretrained_config)

    @classmethod
    def get_cache_size_per_token(
        cls,
        model_config: Any,
        mapping: Any,
        num_layers: Optional[int] = None,
        *,
        compact_kz: Optional[bool] = None,
        kz_window_size: int = STEP5_DEFAULT_KZ_SLIDING_WINDOW,
        **kwargs,
    ):
        """V2's affine cost of the K/V pools plus the indexer state of the
        local sparse layers.

        In packed mode the full indexer state adds to the per-token slope. In
        compact mode only the BF16 summaries add to the per-token slope while the
        sliding ``kz`` pool adds a small fixed intercept.
        """
        text_model_config = cls._text_model_config(model_config, num_layers)
        slope, fixed_cost = super().get_cache_size_per_token(
            text_model_config, mapping, num_layers, **kwargs
        )
        geometry = Step5IndexerCacheGeometry.from_config(text_model_config.pretrained_config)
        num_sparse = cls._local_sparse_layer_count(text_model_config, mapping, num_layers)
        use_compact = cls._resolve_static_compact_kz(
            text_model_config.pretrained_config, compact_kz
        )
        if not use_compact:
            return slope + num_sparse * geometry.bytes_per_token, fixed_cost

        if isinstance(fixed_cost, (int, float)) and num_sparse > 0:
            tokens_per_block = int(kwargs.get("tokens_per_block") or 32)
            max_batch_size = int(kwargs.get("max_batch_size") or 0)
            gen_preemption_headroom = int(kwargs.get("gen_preemption_headroom") or 0)
            max_num_tokens = int(kwargs.get("max_num_tokens") or 0)
            spec_config = kwargs.get("spec_config")
            is_draft = bool(kwargs.get("is_draft", False))
            _, headroom = _get_generation_kv_capacity(spec_config, is_draft=is_draft)
            kz_win_tokens = (
                step5_window_blocks(int(kz_window_size), tokens_per_block, headroom)
                * tokens_per_block
            )
            kz_bpt = num_sparse * geometry.kz_bytes_per_token
            fixed_cost = int(fixed_cost) + kz_bpt * (
                kz_win_tokens * (max_batch_size + gen_preemption_headroom) + max_num_tokens
            )
        return slope + num_sparse * geometry.summary_bytes_per_token, fixed_cost

    @classmethod
    def get_cache_bytes_per_request(
        cls,
        model_config: Any,
        mapping: Any,
        num_layers: Optional[int] = None,
        *,
        tokens_per_block: int,
        max_seq_len: Optional[int] = None,
        spec_config=None,
        is_draft: bool = False,
        compact_kz: Optional[bool] = None,
        kz_window_size: int = STEP5_DEFAULT_KZ_SLIDING_WINDOW,
        **kwargs,
    ) -> Optional[int]:
        """V2's slope-funded spend of one max-length request, with the indexer
        state its full-attention layers pin.
        """
        text_model_config = cls._text_model_config(model_config, num_layers)
        spend = super().get_cache_bytes_per_request(
            text_model_config,
            mapping,
            num_layers,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            spec_config=spec_config,
            is_draft=is_draft,
            **kwargs,
        )
        if spend is None or max_seq_len is None:
            return spend
        _, headroom = _get_generation_kv_capacity(spec_config, is_draft=is_draft)
        full_tokens = math.ceil((int(max_seq_len) + headroom) / tokens_per_block) * tokens_per_block
        geometry = Step5IndexerCacheGeometry.from_config(text_model_config.pretrained_config)
        num_sparse = cls._local_sparse_layer_count(text_model_config, mapping, num_layers)
        use_compact = cls._resolve_static_compact_kz(
            text_model_config.pretrained_config, compact_kz
        )
        if not use_compact:
            return spend + num_sparse * geometry.bytes_per_token * full_tokens
        kz_tokens = (
            step5_window_blocks(int(kz_window_size), tokens_per_block, headroom) * tokens_per_block
        )
        return (
            spend
            + num_sparse * geometry.summary_bytes_per_token * full_tokens
            + num_sparse * geometry.kz_bytes_per_token * kz_tokens
        )

    # ------------------------------------------------------------------
    # Page-mapping checks
    # ------------------------------------------------------------------
    def _check_index_page_mapping(self) -> None:
        """The indexer views assume what V2 is free to change: one slot id
        addresses a layer's K/V and indexer pages, and the indexer pages of all
        local sparse layers share one page-index mapping.
        """
        sparse_locals = [self.layer_offsets[layer] for layer in self.local_sparse_layer_ids]
        if not sparse_locals:
            return
        group_ids = {self.layer_to_pool_mapping_dict[local] for local in sparse_locals}
        if len(group_ids) != 1:
            raise RuntimeError(
                f"Step-5 sparse layers span V2 layer groups {sorted(group_ids)}; "
                "the indexer views need one slot space"
            )
        scales = set()
        for local in sparse_locals:
            converter = self.impl.get_page_index_converter(local, Role.INDEX_KEY)
            if int(converter.expansion) != _IDENTITY_PAGE_INDEX_EXPANSION:
                raise RuntimeError("Step-5 indexer pages do not support page expansion")
            scales.add(int(converter.scale))
        if len(scales) != 1:
            raise RuntimeError(
                f"Step-5 indexer pages have different page-index scales {sorted(scales)} "
                "across the sparse layers"
            )

    def _init_kz_pool_state(self) -> None:
        if not self._kz_virtual_layer_by_global:
            self._kz_pool_id = None
            return
        pool_ids = {
            int(self.impl.get_buffer_group_id(virt_local, INDEX_KZ))
            for virt_local in self._kz_virtual_layer_by_global.values()
        }
        if len(pool_ids) != 1:
            raise RuntimeError(f"Step-5 virtual kz layers span layer groups {sorted(pool_ids)}")
        self._kz_pool_id = next(iter(pool_ids))

    def _check_compact_invariants(self) -> None:
        """Verify summary-only ``Role.INDEX_KEY`` and virtual ``INDEX_KZ`` pools
        remain physically isolated from K/V pools.
        """
        sparse_locals = [self.layer_offsets[layer] for layer in self.local_sparse_layer_ids]
        if not sparse_locals:
            return
        expected_summary = self._summary_page_bytes(self.tokens_per_block)
        expected_kz = self._kz_page_bytes(self.tokens_per_block)
        for local in sparse_locals:
            sum_stride = self.impl.get_page_stride(local, Role.INDEX_KEY)
            if sum_stride != expected_summary:
                raise RuntimeError(
                    f"layer {local}: summary stride {sum_stride} != {expected_summary}"
                )
            sum_scale = int(self.impl.get_page_index_converter(local, Role.INDEX_KEY).scale)
            if sum_scale != len(sparse_locals):
                raise RuntimeError(
                    f"layer {local}: summary scale {sum_scale} != {len(sparse_locals)} "
                    "(coalesced with another role)"
                )
            sum_base = self.impl.get_mem_pool_base_address(
                local, Role.INDEX_KEY, PageIndexMode.SHARED
            )
            key_base = self.impl.get_mem_pool_base_address(local, Role.KEY, PageIndexMode.SHARED)
            if sum_base == key_base:
                raise RuntimeError(f"layer {local}: summary pool collided with KEY pool")

        kz_scales = set()
        for global_id, virt_local in self._kz_virtual_layer_by_global.items():
            kz_stride = self.impl.get_page_stride(virt_local, INDEX_KZ)
            if kz_stride != expected_kz:
                raise RuntimeError(f"layer {global_id}: kz stride {kz_stride} != {expected_kz}")
            conv = self.impl.get_page_index_converter(virt_local, INDEX_KZ)
            if int(conv.expansion) != _IDENTITY_PAGE_INDEX_EXPANSION:
                raise RuntimeError("Step-5 kz pages do not support page expansion")
            kz_scales.add(int(conv.scale))
        if kz_scales != {len(sparse_locals)}:
            raise RuntimeError(f"Step-5 kz scales {sorted(kz_scales)} != [{len(sparse_locals)}]")

    # ------------------------------------------------------------------
    # Views the forward reads
    # ------------------------------------------------------------------
    def _slot_pages_by_local(self, local: int, role: DataRole, planes: int = 1) -> torch.Tensor:
        """uint8 ``[slots, planes, page_bytes]`` for local layer ``local``."""
        address = self.impl.get_mem_pool_base_address(local, role, PageIndexMode.SHARED)
        page_bytes = self.impl.get_page_stride(local, role)
        converter = self.impl.get_page_index_converter(local, role)
        scale = int(converter.scale)
        if int(converter.expansion) != _IDENTITY_PAGE_INDEX_EXPANSION:
            raise RuntimeError(f"Step-5 {role} pages do not support page expansion")
        if planes > scale:
            raise RuntimeError(
                f"Step-5 {role} of local layer {local}: {planes} pages per slot requested, "
                f"the pool holds {scale}"
            )
        pages = self.impl.get_page_index_upper_bound(local, role) + int(converter.layer_offset)
        if pages % scale:
            raise RuntimeError(
                f"Step-5 {role} of local layer {local}: {pages} pages are not whole slots "
                f"of {scale} pages"
            )
        raw = convert_to_torch_tensor(
            TensorWrapper(address, torch.uint8, [pages // scale, scale, page_bytes])
        )
        return raw[:, :planes]

    def _slot_pages(self, layer_idx: int, role: DataRole, planes: int = 1) -> torch.Tensor:
        """uint8 ``[slots, planes, page_bytes]``: ``role``'s page of
        ``layer_idx`` in every slot, with the ``planes - 1`` pages that follow it
        in the slot (V after K).

        V2 lays a slot of a coalesced pool out as ``scale`` consecutive pages, so
        slot ``s`` of this layer is page ``scale * s`` from the layer's own base
        address.
        """
        return self._slot_pages_by_local(self.layer_offsets[layer_idx], role, planes=planes)

    @staticmethod
    def _typed(raw: torch.Tensor, dtype: torch.dtype, shape: List[int]) -> torch.Tensor:
        """``raw``'s last axis, a whole number of ``shape`` rows of ``dtype``, typed."""
        expected = math.prod(shape) * dtype.itemsize
        if raw.shape[-1] != expected:
            raise RuntimeError(f"a {raw.shape[-1]}-byte region is not {shape} {dtype}")
        return raw.view(dtype).unflatten(-1, shape)

    def get_index_kz_buffer(self, layer_idx: int) -> Optional[torch.Tensor]:
        """bf16 ``[slots, tokens_per_block, 2, proxy_dim]``: token ``t`` of slot
        ``s`` holds its proxy key at ``[s, t, 0]`` and its z logits at
        ``[s, t, 1]``. None for a layer without indexer state on this rank.

        In compact mode, ``slots`` is the sliding-window ``kz`` slot space
        addressed by :meth:`get_block_offset_slot_scale_kz` /
        :meth:`get_kz_slot_table`.
        """
        if self.compact_kz:
            virt_local = self._kz_virtual_layer_by_global.get(layer_idx)
            if virt_local is None:
                return None
            pages = self._slot_pages_by_local(virt_local, INDEX_KZ)[:, 0]
            return self._typed(
                pages,
                STEP5_INDEX_KZ_DTYPE,
                [self.tokens_per_block, STEP5_INDEX_KZ_PLANES, self.step5_geometry.proxy_dim],
            )
        if layer_idx not in self.local_sparse_layer_ids:
            return None
        pages = self._slot_pages(layer_idx, Role.INDEX_KEY)[:, 0]
        kz_bytes = self._kz_page_bytes(self.tokens_per_block)
        return self._typed(
            pages[:, :kz_bytes],
            STEP5_INDEX_KZ_DTYPE,
            [self.tokens_per_block, STEP5_INDEX_KZ_PLANES, self.step5_geometry.proxy_dim],
        )

    def get_index_summary_buffer(self, layer_idx: int) -> Optional[torch.Tensor]:
        """BF16 ``[slots, tokens_per_block // region_block_size, proxy_dim]``:
        ``[s, r]`` is the summary of region ``r`` of slot ``s``'s block in the
        full-attention slot space, valid once the region's last token is written.
        None for a layer without indexer state on this rank.
        """
        if layer_idx not in self.local_sparse_layer_ids:
            return None
        pages = self._slot_pages(layer_idx, Role.INDEX_KEY)[:, 0]
        if self.compact_kz:
            raw = pages
        else:
            raw = pages[:, self._kz_page_bytes(self.tokens_per_block) :]
        return self._typed(
            raw,
            STEP5_INDEX_SUMMARY_DTYPE,
            [self.step5_regions_per_block, self.step5_geometry.proxy_dim],
        )

    def _kv_page_shape(self, layer_idx: int, width: int, kv_layout: str) -> List[int]:
        if kv_layout not in ("NHD", "HND"):
            raise ValueError(f"Unsupported kv_layout: {kv_layout}")
        heads = self.num_kv_heads_per_layer[self.layer_offsets[layer_idx]]
        if kv_layout == "NHD":
            return [self.tokens_per_block, heads, width]
        return [heads, self.tokens_per_block, width]

    def get_kv_slot_buffers(self, layer_idx: int, kv_layout: str = "NHD") -> Optional[torch.Tensor]:
        """``[slots, 2, tokens_per_block, heads, width]`` (NHD) or ``[slots, 2,
        heads, tokens_per_block, width]`` (HND), K then V, for any local
        attention layer, slot-indexed like the indexer views.

        The last axis is the physical BF16 head width for this layer.
        """
        if layer_idx not in self.layer_offsets:
            return None
        head_dim = self.head_dim_per_layer[self.layer_offsets[layer_idx]]
        pages = self._slot_pages(layer_idx, Role.KEY, planes=len(_MAIN_KV_ROLES))
        return self._typed(
            pages, torch.bfloat16, self._kv_page_shape(layer_idx, head_dim, kv_layout)
        )

    def get_block_offset_slot_scale(self, layer_idx: int) -> tuple[int, int]:
        """``(pool, scale)``: the K lane of ``kv_cache_block_offsets[pool]``
        holds ``slot * scale`` for this layer's blocks, so a forward turns the
        engine's device block table into the slot ids every view here takes
        without a host round trip. One pair serves all sparse layers.
        """
        local = self.layer_offsets[layer_idx]
        pool = self.layer_to_pool_mapping_dict[local]
        return pool, int(self.index_scales[pool])

    def get_block_offset_slot_scale_kz(self) -> tuple[int, int]:
        """``(kz_pool, kz_scale)`` for ``kv_cache_block_offsets[kz_pool, :, 0] // kz_scale``.

        In compact mode this points to the private sliding-window ``kz`` pool;
        in packed mode it returns the full-attention pool pair so model forwards
        can consume one uniform API in both modes.
        """
        if self.compact_kz:
            if self._kz_pool_id is None:
                raise RuntimeError("No local sparse layers on this rank")
            return self._kz_pool_id, int(self.index_scales[self._kz_pool_id])
        if not self.local_sparse_layer_ids:
            raise RuntimeError("No local sparse layers on this rank")
        return self.get_block_offset_slot_scale(self.local_sparse_layer_ids[0])

    def get_slot_table(self, request_ids: List[int], layer_idx: int) -> List[List[int]]:
        """Host slot ids of each request's blocks in ``layer_idx``'s life cycle."""
        return self.get_batch_cache_indices(request_ids, layer_idx=layer_idx, raw_indices=True)

    def get_index_slot_table(self, request_ids: List[int]) -> List[List[int]]:
        """Host slot ids of each request's blocks in the full-attention summary space."""
        if not self.local_sparse_layer_ids:
            return [[] for _ in request_ids]
        return self.get_slot_table(request_ids, self.local_sparse_layer_ids[0])

    def get_kz_slot_table(self, request_ids: List[int]) -> List[List[int]]:
        """Host slot ids of each request's blocks in the ``[k | z]`` slot space.

        In compact mode these address the private sliding-window ``kz`` pool; in
        packed mode they match :meth:`get_index_slot_table`.
        """
        if not self.local_sparse_layer_ids:
            return [[] for _ in request_ids]
        if not self.compact_kz:
            return self.get_index_slot_table(request_ids)
        assert self._kz_pool_id is not None
        return [
            list(self.kv_cache_map[req_id].get_base_page_indices(self._kz_pool_id))
            for req_id in request_ids
        ]

    # ------------------------------------------------------------------
    # Disaggregation contract (NIXL PageTableSpec & kv_extractor)
    # ------------------------------------------------------------------
    def get_disagg_role_mapper_kinds(self) -> dict[DataRole, MapperKind]:
        kinds = super().get_disagg_role_mapper_kinds()
        if not self.compact_kz or not self._kz_virtual_layer_by_global:
            return kinds
        return {**kinds, INDEX_KZ: MapperKind.REPLICATED}

    def get_disagg_global_layer_ids(self, lg_idx: int) -> list[int]:
        local_layer_ids = list(
            dict.fromkeys(int(buffer.layer_id) for buffer in self.impl.buffer_grouping[lg_idx])
        )
        if not self.compact_kz or not self._kz_virtual_layer_by_global:
            return [int(self.pp_layers[lid]) for lid in local_layer_ids]
        kz_base = self._kz_disagg_global_layer_base
        return [
            int(self.pp_layers[lid])
            if lid < self.num_local_layers
            else int(kz_base + self._kz_global_layer_by_virtual[lid])
            for lid in local_layer_ids
        ]

    def page_table_spec(self) -> PageTableSpec:
        spec = super().page_table_spec()
        if not self.compact_kz or not self._kz_virtual_layer_by_global:
            return spec
        layer_ids: dict[int, tuple[int, int]] = {
            local: (int(global_id), int(global_id))
            for local, global_id in enumerate(self.pp_layers)
        }
        kz_base = self._kz_disagg_global_layer_base
        for global_id, virt_local in self._kz_virtual_layer_by_global.items():
            layer_ids[virt_local] = (int(kz_base + global_id), int(global_id))
        return replace(
            spec,
            role_layouts={**spec.role_layouts, INDEX_KZ: Replicated()},
            layer_ids=layer_ids,
        )


class Step5CompactCacheManager(Step5CacheManager):
    """``Step5CacheManager`` defaulting to the 3-pool compact ``kz`` layout."""

    _default_compact_kz = True


__all__ = [
    "INDEX_KZ",
    "Step5CacheManager",
    "Step5CompactCacheManager",
    "Step5PoolSplit",
]

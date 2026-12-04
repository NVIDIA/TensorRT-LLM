# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels: dense attention reads two GPU cache levels through main's mixed-precision staging."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import numpy as np
import torch

from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.base import (
    KIND_STAGING,
    MANAGER_ATTRIBUTE,
    READ_CONVERT,
    CacheLevelsReader,
    LayerGroupPages,
    check_step_tables,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.rows import (
    NVFP4_ROWS,
    RAW,
    ROW_ALIGNMENT,
    row_page_layouts,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.mixed_precision_staging import MixedPrecisionKVStaging
from tensorrt_llm.logger import logger

__all__ = [
    "MANAGER_ATTRIBUTE",
    "STAGING_DECLARATION",
    "LayerGroupPages",
    "CacheLevelsKVStaging",
    "CacheLevelsStagingLayout",
    "CacheLevelsStagingReader",
    "CacheLevelsStagingSource",
    "StagedLayer",
    "attach_cache_levels_staging_reader",
    "attention_enters_staging",
    "attention_modules_outside_staging",
    "dense_staging_formats",
    "dense_staging_low_formats",
    "dense_staging_reasons",
    "dense_staging_unsupported_reasons",
]

#: Page index of a block that has no page in a level.
NO_PAGE = -1
#: The ONE place a model family says whether its attention can take the default connection of dense attention: a class
#: attribute of its KV cache manager class.
STAGING_DECLARATION = "cache_levels_attention_enters_staging"


def attention_enters_staging(manager_cls: type) -> bool:
    """Whether this very class says that its attention layers run inside main's staging context: the base manager
    class itself, or a class that declares :data:`STAGING_DECLARATION` in its own body."""
    declared = manager_cls.__dict__.get(STAGING_DECLARATION)
    if declared is not None:
        return bool(declared)
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    return manager_cls is KVCacheManagerV2


def attention_modules_outside_staging(model: object) -> Optional[tuple]:
    """The fact about a model's attention modules that "this layer is staged" rests on: the class names of the
    modules that own an attention backend and do NOT call it inside main's mixed-precision staging context."""
    if not isinstance(model, torch.nn.Module):
        return None
    from tensorrt_llm._torch.attention.attention import Attention
    from tensorrt_llm._torch.attention.backends.interface import AttentionBackend
    from tensorrt_llm._torch.attention.mla import MLA

    outside = set()
    for module in model.modules():
        if not any(isinstance(value, AttentionBackend) for value in vars(module).values()):
            continue
        cls = type(module)
        inside = (isinstance(module, Attention) and cls._attn_impl is Attention._attn_impl) or (
            isinstance(module, MLA) and cls.forward_impl is MLA.forward_impl
        )
        if not inside:
            outside.add(cls.__name__)
    return tuple(sorted(outside))


def _staged_by(manager_cls: type, outside: Optional[Sequence[str]]) -> str:
    """On what the statement "every attention layer of this manager's model runs inside main's staging context" rests
    for a manager class: ``"class"`` (the class says so in its own body: its own word about its own model),
    ``"executor"`` (the executor looked at the model's attention modules and found none outside), ``"unchecked"``
    (nobody looked: a manager built without an executor; the caller vouches), or ``""``: it does not hold (modules
    outside the context were found)."""
    if manager_cls.__dict__.get(STAGING_DECLARATION):
        return "class"
    if outside is None:
        return "unchecked"
    return "" if outside else "executor"


@dataclass(frozen=True)
class StagedLayer:
    """One attention layer that is read from both GPU levels."""

    layer_idx: int  # model layer id (the attention module's layer_idx)
    local_layer: int  # manager layer id
    layer_group_id: int
    kv_factor: int
    num_kv_heads: int
    head_dim: int
    low_offset: (
        int  # bytes from the start of a gpu.lo page to the layer's first row (K rows, then V rows)
    )
    low_row_bytes: int  # bytes of one (token, head) row in the gpu.lo page


@dataclass(frozen=True)
class CacheLevelsStagingLayout:
    """Where the staging finds things in the read-in-place level. Fixed for the life of a manager."""

    level: int  # the cache level that is read in place
    low_format: str  # "raw" or "nvfp4_rows"
    tokens_per_block: int
    groups: Mapping[int, LayerGroupPages]  # layer group id -> its gpu.lo pool
    layers: Mapping[int, StagedLayer]  # model layer id -> the staged layer

    @property
    def layer_group_ids(self) -> tuple[int, ...]:
        return tuple(sorted(self.groups))

    # What the cache-levels mover reads of a reader's layout (one layer group): the first staged layer group.
    @property
    def layer_group_id(self) -> int:
        return self.layer_group_ids[0]

    @property
    def page_bytes(self) -> int:
        return self.groups[self.layer_group_id].page_bytes

    @property
    def pool_base(self) -> int:
        return self.groups[self.layer_group_id].pool_base

    @property
    def num_slots(self) -> int:
        return self.groups[self.layer_group_id].num_slots

    @property
    def rows_per_page(self) -> int:
        """(K or V, token, head) rows of every staged layer in one page of the first staged layer group."""
        group = self.layer_group_id
        return sum(
            layer.kv_factor * self.tokens_per_block * layer.num_kv_heads
            for layer in self.layers.values()
            if layer.layer_group_id == group
        )


class CacheLevelsStagingSource:
    """What ``MixedPrecisionKVStaging`` asks of its manager, answered for the two GPU cache levels."""

    def __init__(self, reader: "CacheLevelsStagingReader") -> None:
        self.reader = reader
        self.manager = manager = reader.manager
        self.tokens_per_block = int(manager.tokens_per_block)
        self.kv_factor = int(manager.kv_factor)
        self.dtype = manager.dtype
        # The engine's sequence capacity, as main's staging sizes itself (see _init_mixed_precision).
        self.mixed_precision_max_seq_len = int(manager.mixed_precision_max_seq_len)
        self.layer_offsets = manager.layer_offsets
        # Local layer id -> itself: the staging only asks whether a layer is in here.
        self.mixed_precision_high_layers = {
            layer.local_layer: layer.local_layer for layer in reader.layout.layers.values()
        }
        self._low_views: dict[tuple[int, str], torch.Tensor] = {}
        self._batch_cached_lengths: Optional[Sequence[int]] = None
        self._batch_seq_lens: Optional[Sequence[int]] = None

    @property
    def kv_cache_map(self) -> Mapping[int, object]:
        return self.manager.kv_cache_map

    @property
    def mixed_precision_low_dtype(self) -> object:
        """The key of the conversion kernel's low codec: main's NVFP4 rows, or the cache-levels copy codec."""
        from tensorrt_llm.bindings import DataType

        if self.reader.layout.low_format == NVFP4_ROWS:
            return DataType.NVFP4
        from tensorrt_llm._torch.attention.kernels.blackwell.mixed_precision_kv import (
            CACHE_LEVELS_RAW_ROWS,
        )

        return CACHE_LEVELS_RAW_ROWS

    def get_buffers(
        self, layer_idx: int, kv_layout: str = "NHD", *, mixed_precision_pool: str = "low"
    ) -> torch.Tensor:
        """The level-0 view ("high") or the view of the layer's rows inside the gpu.lo pages ("low")."""
        if mixed_precision_pool == "high":
            return self.manager.get_buffers(layer_idx, kv_layout)
        key = (int(layer_idx), kv_layout)
        view = self._low_views.get(key)
        if view is None:
            layout = self.reader.layout
            layer = layout.layers[int(layer_idx)]
            group = layout.groups[layer.layer_group_id]
            pool = self.reader.pool_bytes(group.layer_group_id)
            tokens, heads, row = layout.tokens_per_block, layer.num_kv_heads, layer.low_row_bytes
            kv_bytes = tokens * heads * row
            if kv_layout == "NHD":
                shape = (group.num_slots, layer.kv_factor, tokens, heads, row)
                strides = (group.page_bytes, kv_bytes, heads * row, row, 1)
            elif kv_layout == "HND":
                shape = (group.num_slots, layer.kv_factor, heads, tokens, row)
                strides = (group.page_bytes, kv_bytes, tokens * row, row, 1)
            else:
                raise ValueError(f"Unsupported kv_layout: {kv_layout}")
            view = self._low_views[key] = torch.as_strided(pool, shape, strides, layer.low_offset)
        return view

    def mixed_precision_page_table_key(self, layer_idx: int) -> tuple:
        """Layers with equal keys have identical page tables: the layer group and the level-0 view's scale."""
        layer = self.reader.layout.layers[int(layer_idx)]
        return (layer.layer_group_id, *self._level0_scale(int(layer_idx)))

    def _level0_scale(self, layer_idx: int) -> tuple[int, int]:
        """``(scale, divisor)``: a base page index times scale over divisor indexes ``get_buffers(layer_idx)``."""
        manager = self.manager
        scale = int(manager.get_layer_page_index_scale(layer_idx))
        return scale, int(
            manager._get_cache_view_page_stride(scale, manager.get_layer_kv_factor(layer_idx))
        )

    def begin_batch(
        self, cached_lengths: Sequence[int], seq_lens: Optional[Sequence[int]] = None
    ) -> None:
        """The cached lengths and the new tokens of the batch whose tables are filled next (for the step check and
        the read counts)."""
        self._batch_cached_lengths = list(cached_lengths)
        self._batch_seq_lens = None if seq_lens is None else list(seq_lens)

    def fill_mixed_precision_page_tables(
        self, request_ids: Sequence[int], layer_idx: int, out: np.ndarray
    ) -> None:
        """Write the gpu.lo slots (``out[0]``) and the level-0 pages (``out[1]``) of a layer's blocks."""
        layer = self.reader.layout.layers[int(layer_idx)]
        group = layer.layer_group_id
        scale, divisor = self._level0_scale(int(layer_idx))
        width = out.shape[2]
        tokens_per_block = self.tokens_per_block
        level0, level1 = self.reader.page_tables(request_ids, width, group)
        out[0, : len(request_ids)] = level1
        out[1, : len(request_ids)] = np.where(
            level0 < 0, NO_PAGE, level0.astype(np.int64) * scale // divisor
        )
        cached = self._batch_cached_lengths
        if cached is None:
            return
        held = np.array(
            [
                min(int(self.manager.kv_cache_map[request_id].num_blocks), width)
                for request_id in request_ids
            ],
            dtype=np.int64,
        )
        cached_tokens = np.asarray(cached[: len(request_ids)], dtype=np.int64)
        new_tokens = (
            np.zeros_like(cached_tokens)
            if self._batch_seq_lens is None
            else np.asarray(self._batch_seq_lens[: len(request_ids)], dtype=np.int64)
        )
        # The blocks that hold KV of this step: the staging reads the cached ones and the kernel writes the new.
        used = np.minimum(held, -(-(cached_tokens + new_tokens) // tokens_per_block))
        in_low = check_step_tables(
            request_ids,
            level0,
            level1,
            used_blocks=used,
            first_written_block=cached_tokens // tokens_per_block,
            layer_group_id=group,
        )
        # Counted: the blocks that hold cached tokens, which the staging reads at this step.
        tokens = np.minimum(cached_tokens, held * tokens_per_block)
        read = -(-tokens // tokens_per_block)
        columns = np.arange(width)[None, :]
        is_read = columns < read[:, None]
        block_tokens = np.clip(tokens[:, None] - columns * tokens_per_block, 0, tokens_per_block)
        low = is_read & in_low
        high = is_read & ~in_low
        layers = self.reader.layers_sharing_tables(int(layer_idx))
        self.reader.count_reads(
            int(high.sum()) * layers,
            int(low.sum()) * layers,
            int(block_tokens[high].sum()) * layers,
            int(block_tokens[low].sum()) * layers,
        )


class CacheLevelsKVStaging(MixedPrecisionKVStaging):
    """Main's staging copy, fed by a :class:`CacheLevelsStagingSource`."""

    def __init__(self, source: CacheLevelsStagingSource, buffers: object, **kwargs: object) -> None:
        super().__init__(source, buffers, **kwargs)
        self.source = source
        self.manager = source.manager

    def update(
        self,
        request_ids: Sequence[int],
        cached_lengths: Sequence[int],
        seq_lens: Sequence[int],
        *,
        capture_graph: bool,
    ) -> None:
        """Load this batch's two page tables and lengths; counts the blocks read from each level."""
        source = self.source
        source.begin_batch(cached_lengths, seq_lens)
        self.manager = source
        try:
            super().update(request_ids, cached_lengths, seq_lens, capture_graph=capture_graph)
        finally:
            self.manager = source.manager
            source._batch_cached_lengths = None
            source._batch_seq_lens = None
        source.reader.count_batch()
        source.reader.note_read(READ_CONVERT)


class CacheLevelsStagingReader(CacheLevelsReader):
    """The reader of a KV cache manager whose dense attention layers are read from two GPU cache levels."""

    kind = KIND_STAGING
    connections = frozenset({READ_CONVERT})

    def __init__(
        self, manager: object, layout: CacheLevelsStagingLayout, staged_by: str = "unchecked"
    ) -> None:
        super().__init__(layout, manager=manager)
        #: On what "the attention layers of this manager's model run inside main's staging context" rests
        #: (``_staged_by``): "class", "executor" or "unchecked"; empty when it does NOT hold.
        self.staged_by: str = staged_by
        self._source: Optional[CacheLevelsStagingSource] = None
        self._counts = {
            "batches": 0,
            "level0_blocks": 0,
            "level1_blocks": 0,
            "level0_rows": 0,
            "level1_rows": 0,
        }
        self._table_sharers: dict[int, int] = {}

    @property
    def source(self) -> CacheLevelsStagingSource:
        if self._source is None:
            self._source = CacheLevelsStagingSource(self)
        return self._source

    def create_staging(
        self, manager: object, buffers: object, **kwargs: object
    ) -> CacheLevelsKVStaging:
        """The staging copy of one attention metadata (the arguments of ``MixedPrecisionKVStaging``)."""
        if manager is not self.manager:
            raise RuntimeError(
                "Cache levels staging: the reader belongs to another KV cache manager"
            )
        return CacheLevelsKVStaging(self.source, buffers, **kwargs)

    def reads_layer(self, layer_idx: int) -> bool:
        """Whether the staging presents this model layer (it is read from both GPU levels)."""
        return int(layer_idx) in self.layout.layers

    def layers_sharing_tables(self, layer_idx: int) -> int:
        """Staged layers whose page tables are those of ``layer_idx`` (the staging builds one table for them)."""
        count = self._table_sharers.get(layer_idx)
        if count is None:
            source = self.source
            key = source.mixed_precision_page_table_key(layer_idx)
            count = self._table_sharers[layer_idx] = sum(
                source.mixed_precision_page_table_key(other) == key for other in self.layout.layers
            )
        return count

    def count_reads(
        self, level0_blocks: int, level1_blocks: int, level0_rows: int, level1_rows: int
    ) -> None:
        counts = self._counts
        counts["level0_blocks"] += level0_blocks
        counts["level1_blocks"] += level1_blocks
        counts["level0_rows"] += level0_rows
        counts["level1_rows"] += level1_rows

    def count_batch(self) -> None:
        self._counts["batches"] += 1

    def read_counts(self) -> dict[str, int]:
        """What the staging read so far, counted on the host from the two page tables of every prepared batch."""
        return dict(self._counts)

    def life_cycle_rules(self) -> list[dict]:
        """The level rules of every life cycle (layer group) of the manager, as the native manager was built."""
        return life_cycle_rules(self.manager, self.layer_group_ids)

    def release(self) -> None:
        """Drop the views of the gpu.lo pools; call before the manager frees them."""
        super().release()
        if self._source is not None:
            self._source._low_views.clear()
            self._source = None


def _level_names(manager: object) -> list[str]:
    """``gpu.hi``, ``gpu.lo``, ``host.hi``, ... for the native manager's cache levels."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, CachePrecision

    native = manager.impl
    names = []
    for level, tier in enumerate(manager._stats_cache_level_tier_names()):
        precision = native.cache_precision(CacheLevel(level))
        names.append(f"{tier}.{'hi' if precision == CachePrecision.HIGH else 'lo'}")
    return names


def life_cycle_rules(manager: object, staged_groups: Sequence[int] = ()) -> list[dict]:
    """See :meth:`CacheLevelsStagingReader.life_cycle_rules`."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import AttentionLayerConfig, CacheLevel

    native = manager.impl
    names = _level_names(manager)
    in_place = native.read_in_place_level
    configs = {int(layer.layer_id): layer for layer in manager.kv_cache_manager_py_config.layers}
    rules = []
    for group, layer_ids in enumerate(native.layer_grouping):
        layer_ids = sorted(int(layer_id) for layer_id in layer_ids)
        config = configs.get(layer_ids[0]) if layer_ids else None
        if not isinstance(config, AttentionLayerConfig):
            kind = "state"
        elif config.sliding_window_size is not None:
            kind = "sliding_window"
        else:
            kind = "full_history"
        held = [
            level
            for level in range(len(names))
            if native.holds_layer_group(CacheLevel(level), group)
        ]
        read_in_place = in_place is not None and bool(native.is_read_in_place_layer_group(group))
        # Pressure: from level 0 along the eviction successors; a level the group holds no pages at is passed by.
        route, level = [0], native.eviction_successor(CacheLevel(0))
        while level is not None:
            level = int(level)
            if level in held:
                route.append(level)
            level = native.eviction_successor(CacheLevel(level))
        returns, hops = {}, {}
        for src, dst in zip(route, route[1:]):
            hops[f"{names[src]}->{names[dst]}"] = native.migration_op(
                CacheLevel(dst), CacheLevel(src)
            ).name
        for level in held:
            if level == 0:
                continue
            # A committed page is read at gpu.lo when it is there or comes to it by a plain copy; else at level 0.
            target = 0
            if read_in_place and (
                level == in_place
                or (
                    native.can_migrate(CacheLevel(in_place), CacheLevel(level))
                    and native.migration_op(CacheLevel(in_place), CacheLevel(level)).name
                    == "RAW_COPY"
                )
            ):
                target = int(in_place)
            returns[names[level]] = names[target]
            if level != target:
                hops[f"{names[level]}->{names[target]}"] = native.migration_op(
                    CacheLevel(target), CacheLevel(level)
                ).name
        if read_in_place and int(in_place) in held:
            # The request's own move between two steps (the policy): level 0 -> gpu.lo.
            hops[f"{names[0]}->{names[int(in_place)]}"] = native.migration_op(
                CacheLevel(int(in_place)), CacheLevel(0)
            ).name
        rules.append(
            {
                "layer_group": group,
                "layers": layer_ids,
                "kind": kind,
                "staged": group in staged_groups,
                "levels": [names[level] for level in held],
                "read_levels": [names[0]] + ([names[int(in_place)]] if read_in_place else []),
                "pressure_route": [names[level] for level in route],
                "return_level": returns,
                "hops": hops,
            }
        )
    return rules


def attach_cache_levels_staging_reader(
    manager: object, codec_provider: object, *, num_kv_shared_layers: int = 0
) -> Optional[CacheLevelsStagingReader]:
    """Give a KV cache manager V2 its :class:`CacheLevelsStagingReader`, when it has a read-in-place level."""
    from tensorrt_llm._utils import binding_to_torch_dtype
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    native = manager.impl
    level = getattr(native, "read_in_place_level", None)
    if level is None:
        return None
    level = int(level)
    reasons: list[str] = []
    if num_kv_shared_layers:
        reasons.append(
            f"the model has {num_kv_shared_layers} layers that read another layer's KV; they stay on the "
            "native path in main's staging"
        )
    if manager.dtype not in (DataType.FP8, DataType.BF16, DataType.HALF):
        raise NotImplementedError(
            f"Cache levels staging: the KV cache dtype {manager.dtype} has no lower-precision page format; a "
            "low-precision GPU level needs FP8, BF16 or FP16 at level 0"
        )
    element_bytes = torch.empty(0, dtype=binding_to_torch_dtype(manager.dtype)).element_size()
    tokens_per_block = int(manager.tokens_per_block)
    # Every attention layer of a layer group the native manager reads in place.
    candidates: dict[int, tuple[int, int]] = {}  # model layer id -> (local layer id, layer group)
    for layer_idx, local in manager.layer_offsets.items():
        group = int(native.get_layer_group_id(local))
        if native.is_read_in_place_layer_group(group):
            candidates[int(layer_idx)] = (int(local), group)
    geometry: dict[int, tuple[int, int, int, int]] = {}
    for layer_idx, (local, group) in candidates.items():
        kv_factor = int(manager.get_layer_kv_factor(layer_idx))
        heads = int(manager.num_kv_heads_per_layer[local] or 0)
        head_dim = int(manager.head_dim_per_layer[local])
        if manager._get_layer_dtype_by_local_id(local) != manager.dtype:
            reasons.append(f"layer {layer_idx} has a KV dtype of its own")
        if kv_factor != int(manager.kv_factor):
            reasons.append(
                f"layer {layer_idx} has K{'/V' if kv_factor == 2 else ' only'} while the manager's layers have "
                f"kv_factor {manager.kv_factor}"
            )
        if heads <= 0:
            reasons.append(f"layer {layer_idx} has no KV heads")
        if head_dim % 16:
            reasons.append(
                f"layer {layer_idx} has a head dimension of {head_dim}, not a multiple of 16"
            )
        geometry[local] = (kv_factor, heads, head_dim, element_bytes)
    if not candidates:
        reasons.append(
            "no attention layer is in a layer group that is read in the low-precision GPU level"
        )
    pages = (
        row_page_layouts(native, codec_provider, tokens_per_block, geometry) if not reasons else {}
    )
    groups: dict[int, LayerGroupPages] = {}
    layers: dict[int, StagedLayer] = {}
    for layer_idx, (local, group) in candidates.items() if not reasons else ():
        page = pages.get(group)
        try:
            row_layer = page.layer(local) if page is not None else None
        except KeyError:
            row_layer = None
        if row_layer is None:
            reasons.append(
                f"the K / V buffers of layer {layer_idx} (layer group {group}) are not rows of the "
                f"low-precision page"
            )
            continue
        kv_factor, heads, head_dim, _ = geometry[local]
        if group not in groups:
            page_bytes = int(native.get_in_place_page_bytes(group))
            pool_base = int(native.get_in_place_pool_base_address(group))
            if page_bytes != page.cold_page_bytes:
                reasons.append(
                    f"layer group {group}: the read-in-place level holds pages of {page_bytes} bytes, the "
                    f"{page.low_format} page has {page.cold_page_bytes}"
                )
            if page_bytes % ROW_ALIGNMENT or pool_base % ROW_ALIGNMENT:
                reasons.append(
                    f"layer group {group}: pages of {page_bytes} bytes at {pool_base:#x} are not on a "
                    f"{ROW_ALIGNMENT}-byte boundary"
                )
            pool_group = native.get_life_cycle_pool_group_indices(CacheLevel(level))[group]
            num_slots = int(native.get_storage_statistics(CacheLevel(level))[pool_group].total)
            groups[group] = LayerGroupPages(group, pool_base, page_bytes, num_slots)
        if row_layer.offset % ROW_ALIGNMENT:
            reasons.append(
                f"layer {layer_idx}: its rows start {row_layer.offset} bytes into the page, not on a "
                f"{ROW_ALIGNMENT}-byte boundary"
            )
        if (row_layer.kv_factor, row_layer.rows, row_layer.head_dim) != (
            kv_factor,
            tokens_per_block * heads,
            head_dim,
        ):
            reasons.append(f"layer {layer_idx}: the page has another geometry than the manager")
        layers[layer_idx] = StagedLayer(
            layer_idx=layer_idx,
            local_layer=local,
            layer_group_id=group,
            kv_factor=kv_factor,
            num_kv_heads=heads,
            head_dim=head_dim,
            low_offset=int(row_layer.offset),
            low_row_bytes=int(row_layer.row_bytes),
        )
    if reasons:
        raise NotImplementedError(
            "Cache levels staging cannot read this manager's low-precision GPU level: "
            + "; ".join(reasons)
        )
    low_format = getattr(codec_provider, "low_format", None)
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.switch import deployment_facts

    outside = getattr(deployment_facts(), "attention_outside_staging", None)
    reader = CacheLevelsStagingReader(
        manager,
        CacheLevelsStagingLayout(
            level=level,
            low_format=str(low_format),
            tokens_per_block=tokens_per_block,
            groups=groups,
            layers=layers,
        ),
        staged_by=_staged_by(type(manager), outside),
    )
    reader.attach(manager)
    if not reader.staged_by:
        # The start-up reasons keep such a deployment without a low GPU level (dense_staging_reasons); a
        # caller that attached all the same is told at the first block that reaches that level.
        logger.warning(
            f"Cache levels staging: the model of {type(manager).__name__} has attention modules that call "
            f"their backend outside main's mixed-precision staging context ({', '.join(outside)}): no "
            "layer group counts as read through the staging, and a step with a block in the low GPU level "
            "is refused"
        )
    for rule in reader.life_cycle_rules():
        logger.info(
            f"Cache levels staging ({low_format}): layer group {rule['layer_group']} ({rule['kind']}, "
            f"{len(rule['layers'])} layers): levels {rule['levels']}, read at {rule['read_levels']}, under "
            f"pressure {' -> '.join(rule['pressure_route'])}, returns {rule['return_level']}, conversions "
            f"{rule['hops']}"
        )
    return reader


def dense_staging_low_formats(kv_dtype: object) -> tuple[str, ...]:
    """The low formats the staging reads for a level-0 dtype, best first (empty: none, e.g. an NVFP4 level 0)."""
    from tensorrt_llm.bindings import DataType

    if kv_dtype in (DataType.FP8, DataType.BF16, DataType.HALF):
        return (NVFP4_ROWS, RAW)
    return ()


def dense_staging_unsupported_reasons(
    *,
    kv_dtype: object = None,
    attn_backend: Optional[str] = None,
    sm_major: Optional[int] = None,
    cp_size: int = 1,
    max_beam_width: int = 1,
    separate_draft_manager: bool = False,
    num_kv_shared_layers: int = 0,
    head_dims: Sequence[int] = (),
    kv_factors: Sequence[int] = (),
    sparse_algorithm: Optional[str] = None,
    fmha_libraries: Sequence[str] = (),
    layer_dtypes: Sequence[object] = (),
    dynamic_tree: bool = False,
) -> list[str]:
    """Why a deployment cannot read a low-precision GPU level through the staging (empty = it can)."""
    reasons = []
    if kv_dtype is not None and not dense_staging_low_formats(kv_dtype):
        reasons.append(
            f"the KV cache dtype {kv_dtype} has no lower-precision page format (level 0 must be FP8, BF16 or FP16)"
        )
    if len(set(layer_dtypes)) > 1:
        reasons.append("the layer specs have several KV dtypes")
    if attn_backend is not None and str(attn_backend).upper() not in ("TRTLLM", "FLASHINFER"):
        reasons.append(
            f"the {attn_backend} attention backend does not run on the staging copy (TRTLLM and FLASHINFER do)"
        )
    if sm_major is not None and sm_major not in (10, 12):
        reasons.append("the staging conversion kernel needs a Blackwell GPU")
    if cp_size > 1:
        reasons.append("context parallelism: the Helix generation path does not enter the staging")
    if max_beam_width > 1:
        reasons.append("beam search is not validated on the staging copy")
    if dynamic_tree:
        # Main refuses the same for the mixed precision and the cold-page window that use this staging.
        reasons.append(
            "dynamic-tree speculative decoding moves accepted KV rows inside the cache pools, which the "
            "staging copy does not follow"
        )
    if separate_draft_manager:
        reasons.append(
            "a separate draft KV cache manager has no staging of its own in this version"
        )
    if num_kv_shared_layers:
        reasons.append(
            "layers that read another layer's KV stay on the native path in main's staging"
        )
    if any(int(head_dim) % 16 for head_dim in head_dims):
        reasons.append("a head dimension that is not a multiple of 16")
    if len(set(int(kv_factor) for kv_factor in kv_factors)) > 1:
        reasons.append("K / V layers and key-only layers in one manager")
    if sparse_algorithm:
        reasons.append(
            f"the {sparse_algorithm} sparse attention keeps a second table derived from the level-0 block table"
        )
    blocked = [
        name
        for name in fmha_libraries
        if name in ("flash_attn4_generation", "sampling_shared_prefix", "beam_shared_prefix")
    ]
    if blocked:
        reasons.append(f"the opt-in FMHA libraries {blocked} keep page tables of their own")
    return reasons


# ---- what a manager class declares when its attention enters the staging context --------------------------------
#
# The two class methods of the family interface (``KVCacheManagerV2.cache_levels_low_formats`` and
# ``cache_levels_gpu_lo_unsupported_reasons``) of every class that takes the default connection of dense attention.


def dense_staging_formats(manager_cls: type, facts: object, formats: Sequence[object]) -> tuple:
    """``formats`` with the connection of the staging reader on the formats it reads at ``gpu.lo``."""
    formats = tuple(formats)
    if not attention_enters_staging(manager_cls):
        return formats
    from dataclasses import replace

    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.manager import RAW_PROVIDER
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.table import RAW_FORMAT, LowFormat

    staged = set(dense_staging_low_formats(getattr(facts, "kv_dtype", None)))
    if not staged:
        return formats
    readers = frozenset({READ_CONVERT})
    rows = [
        replace(fmt, readers=readers, by_name=False, auto_needs_gpu_lo=True)
        for fmt in formats
        if fmt.name in staged and fmt.name != RAW_FORMAT
    ]
    rest = [fmt for fmt in formats if fmt.name not in staged]
    raw = [replace(fmt, readers=readers, by_name=True) for fmt in formats if fmt.name == RAW_FORMAT]
    if RAW_FORMAT in staged and not raw:
        raw = [LowFormat(RAW_FORMAT, readers=readers, provider=RAW_PROVIDER, by_name=True)]
    return (*rows, *rest, *raw)


def enabled_opt_in_fmha_libraries() -> tuple:
    """Names of the enabled FMHA libraries (``TLLM_FMHA_LIBS``), for ``dense_staging_unsupported_reasons``."""
    try:
        from tensorrt_llm._torch.attention.backends.fmha.registry import (
            FMHA_LIBS,
            get_enabled_fmha_lib_classes,
        )
    except (
        Exception
    ):  # the registry needs its kernels' toolchains; without them nothing opt-in is enabled
        return ()
    enabled = set(get_enabled_fmha_lib_classes())
    return tuple(name for name, fmha_cls in FMHA_LIBS.items() if fmha_cls in enabled)


def dense_staging_reasons(manager_cls: type, facts: object) -> list:
    """Why this deployment of ``manager_cls`` cannot read a low-precision GPU level through the default connection of
    dense attention; empty when it can."""
    if not attention_enters_staging(manager_cls):
        return [
            f"{manager_cls.__name__} has no reader for a low-precision GPU level: it has not declared that "
            "every attention layer of its model runs inside main's mixed-precision staging context "
            f"({STAGING_DECLARATION}), which is the default connection of dense attention"
        ]
    outside = getattr(facts, "attention_outside_staging", None)
    if not _staged_by(manager_cls, outside):
        # A fact about the attention modules of the model, stated by the executor: "staged" is not concluded
        # from the class being the base class. A class that declares it in its own body keeps its own word.
        return [
            "the model has attention modules that call their backend outside main's mixed-precision staging "
            f"context ({', '.join(outside)}): they would read a block of the low GPU level as a level-0 block. "
            "Only modules that are main's Attention or MLA enter it"
        ]
    manager = getattr(facts, "manager", None)
    backend = getattr(facts, "attn_backend_cls", None) or getattr(facts, "attn_backend", None)
    if backend is not None:
        # The class the built model resolved (TrtllmAttention, FlashInferAttention) or the argument.
        lowered = str(backend).lower()
        backend = (
            "TRTLLM"
            if "trtllm" in lowered
            else "FLASHINFER"
            if "flashinfer" in lowered
            else backend
        )
    sparse = getattr(facts, "sparse_attention_config", None)
    sm_version = getattr(facts, "sm_version", None)
    reasons = dense_staging_unsupported_reasons(
        kv_dtype=getattr(facts, "kv_dtype", None),
        attn_backend=backend,
        sm_major=None if sm_version is None else int(sm_version) // 10,
        cp_size=getattr(getattr(manager, "mapping", None), "cp_size", 1) or 1,
        max_beam_width=getattr(manager, "max_beam_width", 1) or 1,
        separate_draft_manager=bool(getattr(facts, "separate_draft_kv", False)),
        num_kv_shared_layers=int(getattr(facts, "num_kv_shared_layers", 0) or 0),
        head_dims=getattr(facts, "head_dims", ()) or (),
        sparse_algorithm=getattr(sparse, "algorithm", None),
        fmha_libraries=enabled_opt_in_fmha_libraries(),
        layer_dtypes=("several", "dtypes") if getattr(facts, "mixed_layer_dtypes", False) else (),
        dynamic_tree=bool(getattr(getattr(facts, "spec_config", None), "use_dynamic_tree", False)),
    )
    if getattr(facts, "cp_helix", False):
        reasons.append(
            "HELIX context parallelism: the Helix generation path does not enter the staging"
        )
    return reasons

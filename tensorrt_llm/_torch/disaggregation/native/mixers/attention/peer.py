# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections.abc import Sequence
from typing import Optional

import numpy as np

from tensorrt_llm._torch.disaggregation.base.region import (
    MemRegionGroup,
    RegionMapperBase,
    SpecRegion,
    SpecRegionPair,
)
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
from tensorrt_llm._torch.disaggregation.resource.page import (
    CacheKind,
    KVCachePageTable,
    MapperKind,
    PoolView,
)
from tensorrt_llm._torch.disaggregation.resource.placement import Shard, share_offsets
from tensorrt_llm._torch.disaggregation.resource.utils import find_replicated_role_mismatch
from tensorrt_llm._utils import nvtx_range


class IntactMapper(RegionMapperBase):
    """
    ---- mapper_intact ----

    Copy the selected layers' class regions between slots. Consumes slot-base
    pointers from the extractor and expands them with slot-relative per-layer
    byte offsets taken from the logical view's buffer entries, so it handles
    non-uniform layer strides (a slot may interleave other role classes
    between this class's layers).

    src slot: [ base ]--+off(L2)--> [L2 region] --+off(L3)--> [L3 region] ...
    dst slot: [ base ]--+off'(L2)-> [L2 region] --+off'(L3)-> [L3 region] ...

    Layers whose regions are contiguous on BOTH sides are merged into one
    fragment, so a fully contiguous class (e.g. K/V in a dedicated pool)
    degrades to a single whole-region copy per block.
    """

    def __init__(
        self,
        src_layer_offsets: Sequence[int] | np.ndarray,
        dst_layer_offsets: Sequence[int] | np.ndarray,
        self_bytes_per_layer: int,
        peer_bytes_per_layer: int,
        *,
        mapper_name: str = "Intact",
    ) -> None:
        if self_bytes_per_layer != peer_bytes_per_layer:
            raise ValueError(
                f"{mapper_name} cache region size mismatch: "
                f"local={self_bytes_per_layer}, peer={peer_bytes_per_layer}"
            )
        src = np.asarray(src_layer_offsets, dtype=np.int64)
        dst = np.asarray(dst_layer_offsets, dtype=np.int64)
        if src.size == 0 or src.size != dst.size:
            raise ValueError(
                f"{mapper_name} layer offsets must be non-empty and equal-length: "
                f"src={src.size}, dst={dst.size}"
            )
        self._runs = self._merge_contiguous(src, dst, self_bytes_per_layer)

    @staticmethod
    def _merge_contiguous(
        src: np.ndarray, dst: np.ndarray, bytes_per_layer: int
    ) -> list[tuple[int, int, int]]:
        runs: list[tuple[int, int, int]] = []
        run_start = 0
        for i in range(1, src.size + 1):
            if (
                i == src.size
                or src[i] != src[i - 1] + bytes_per_layer
                or dst[i] != dst[i - 1] + bytes_per_layer
            ):
                run_layers = i - run_start
                runs.append(
                    (int(src[run_start]), int(dst[run_start]), run_layers * bytes_per_layer)
                )
                run_start = i
        return runs

    @nvtx_range("IntactMapper.map")
    def map(self, src_regions: SpecRegion, dst_regions: SpecRegion):
        src_group = src_regions.memory
        dst_group = dst_regions.memory
        if src_group.ptrs.size != dst_group.ptrs.size:
            raise ValueError(
                f"Number of regions of src({src_group.ptrs.size}) and "
                f"dst({dst_group.ptrs.size}) must match"
            )
        pairs = [
            SpecRegionPair(
                src=SpecRegion(
                    memory=MemRegionGroup(
                        ptrs=src_group.ptrs + src_off, bytes_per_region=run_bytes
                    ),
                    spec=src_regions.spec,
                ),
                dst=SpecRegion(
                    memory=MemRegionGroup(
                        ptrs=dst_group.ptrs + dst_off, bytes_per_region=run_bytes
                    ),
                    spec=dst_regions.spec,
                ),
            )
            for src_off, dst_off, run_bytes in self._runs
        ]
        return pairs[0] if len(pairs) == 1 else pairs


class ReplicatedMapper(IntactMapper):
    """Copy TP-replicated per-layer regions without KV-head remapping.

    Every TP rank holds identical bytes per layer (MiniMax M3 index-key, DSA
    indexer K), so no head slicing applies. Layer selection under partial PP
    overlap happens through the per-layer offsets, and the replica election
    (one sender per destination) happens upstream in
    ``PeerRegistrar.should_send_pool``.
    """

    def __init__(
        self,
        src_layer_offsets: Sequence[int] | np.ndarray,
        dst_layer_offsets: Sequence[int] | np.ndarray,
        self_bytes_per_layer: int,
        peer_bytes_per_layer: int,
    ) -> None:
        super().__init__(
            src_layer_offsets,
            dst_layer_offsets,
            self_bytes_per_layer,
            peer_bytes_per_layer,
            mapper_name="Replicated",
        )


class RingMapper(RegionMapperBase):
    """Copy a replicated per-layer token ring between differently sized rings.

    Each layer's region holds ``num_slots`` token slots of ``slot_bytes``, and
    the token at global position ``p`` lives in slot ``p % num_slots`` of the
    ring in the page holding ``p``. Sender and receiver may size the ring
    differently (a generation worker reserves extra slots for speculative
    rewind), so the same position can sit in different slots on each side.
    The mapper therefore moves positions, not regions: each position range
    is split wherever either ring wraps, giving at most three runs per layer.

    The positions to move depend on the request, so this mapper is driven
    through :meth:`map_positions` instead of :meth:`map`.
    """

    def __init__(
        self,
        src_layer_offsets: Sequence[int] | np.ndarray,
        dst_layer_offsets: Sequence[int] | np.ndarray,
        *,
        slot_bytes: int,
        src_num_slots: int,
        dst_num_slots: int,
    ) -> None:
        src = np.asarray(src_layer_offsets, dtype=np.int64)
        dst = np.asarray(dst_layer_offsets, dtype=np.int64)
        if src.size == 0 or src.size != dst.size:
            raise ValueError(
                "Ring layer offsets must be non-empty and equal-length: "
                f"src={src.size}, dst={dst.size}"
            )
        if slot_bytes <= 0 or src_num_slots <= 0 or dst_num_slots <= 0:
            raise ValueError(
                "Ring geometry must be positive: "
                f"slot_bytes={slot_bytes}, src_num_slots={src_num_slots}, "
                f"dst_num_slots={dst_num_slots}"
            )
        self._src_layer_offsets = src
        self._dst_layer_offsets = dst
        self.slot_bytes = int(slot_bytes)
        self.src_num_slots = int(src_num_slots)
        self.dst_num_slots = int(dst_num_slots)

    @property
    def retained_positions(self) -> int:
        """Number of most recent positions both rings can hold."""
        return min(self.src_num_slots, self.dst_num_slots)

    def map(self, src_regions: SpecRegion, dst_regions: SpecRegion):
        raise NotImplementedError("RingMapper needs token positions; use map_positions().")

    def _slot_runs(self, start: int, end: int) -> list[tuple[int, int, int]]:
        """Split ``[start, end)`` into ``(src_slot, dst_slot, num_slots)`` runs."""
        runs = []
        position = start
        while position < end:
            src_slot = position % self.src_num_slots
            dst_slot = position % self.dst_num_slots
            length = min(
                end - position,
                self.src_num_slots - src_slot,
                self.dst_num_slots - dst_slot,
            )
            runs.append((src_slot, dst_slot, length))
            position += length
        return runs

    @nvtx_range("RingMapper.map_positions")
    def map_positions(
        self,
        src_block_ptrs: np.ndarray,
        dst_block_ptrs: np.ndarray,
        position_ranges: Sequence[tuple[int, int]],
    ) -> list[SpecRegionPair]:
        """Fragments that move ``position_ranges[i]`` of block pair ``i``.

        Args:
            src_block_ptrs: Base address of each source block.
            dst_block_ptrs: Base address of each paired destination block.
            position_ranges: Global ``[start, end)`` token positions to move
                for each block pair; each range must lie within that block's
                page and span at most ``retained_positions`` tokens.

        Returns:
            One region pair per distinct run length; empty ranges contribute
            nothing.
        """
        src_block_ptrs = np.asarray(src_block_ptrs, dtype=np.int64)
        dst_block_ptrs = np.asarray(dst_block_ptrs, dtype=np.int64)
        if not src_block_ptrs.size == dst_block_ptrs.size == len(position_ranges):
            raise ValueError(
                "Ring blocks and position ranges must pair one to one: "
                f"src={src_block_ptrs.size}, dst={dst_block_ptrs.size}, "
                f"ranges={len(position_ranges)}"
            )
        by_length: dict[int, tuple[list[np.ndarray], list[np.ndarray]]] = {}
        for src_base, dst_base, (start, end) in zip(
            src_block_ptrs, dst_block_ptrs, position_ranges
        ):
            if end - start > self.retained_positions:
                raise ValueError(
                    f"Ring range [{start}, {end}) exceeds the {self.retained_positions} "
                    "positions both rings retain"
                )
            for src_slot, dst_slot, length in self._slot_runs(int(start), int(end)):
                src_parts, dst_parts = by_length.setdefault(length, ([], []))
                src_parts.append(src_base + self._src_layer_offsets + src_slot * self.slot_bytes)
                dst_parts.append(dst_base + self._dst_layer_offsets + dst_slot * self.slot_bytes)
        return [
            SpecRegionPair(
                src=SpecRegion(
                    memory=MemRegionGroup(
                        ptrs=np.concatenate(src_parts),
                        bytes_per_region=length * self.slot_bytes,
                    )
                ),
                dst=SpecRegion(
                    memory=MemRegionGroup(
                        ptrs=np.concatenate(dst_parts),
                        bytes_per_region=length * self.slot_bytes,
                    )
                ),
            )
            for length, (src_parts, dst_parts) in sorted(by_length.items())
        ]


class HNDHeadMismatchMapper(RegionMapperBase):
    """
    ---- mapper_hnd_head_mismatch ----

    Fine-grained mapping when head counts or head shards differ.
    Split layers into per-head (or contiguous-heads) fragments and map them individually.
    Handles kv_factor (e.g., key+value duplication) and head-shard offsets.

    Source (layers x heads):
    L0: [S00 S01] [S02 S03] ...
    L1: [S10 S11] [S12 S13] ...

    Destination (layers x heads, different layout possible):
    L0': [D00] [D01] [D02] ...
    L1': [D10] [D11] ...

    Mapping (each arrow = copy cont_heads_frag):
    [S00 S01] -> [D00]
    [S02 S03] -> [D01]
    [S10 S11] -> [D02]

    An entry can hold several pages, as a standalone draft head does for a whole ledger
    block: each head row ``[pages_per_entry * tokens, head_dim]`` holds the pages in order.
    The mapper then copies one page of each head row; ``page_strides`` locate the page.
    """

    def __init__(
        self,
        *,
        src_layer_offsets: "Sequence[int] | np.ndarray",
        dst_layer_offsets: "Sequence[int] | np.ndarray",
        self_head_shard: Shard,
        peer_head_shard: Shard,
        self_bytes_per_layer: int,
        peer_bytes_per_layer: int,
        self_buffers_per_layer: int,
        peer_buffers_per_layer: int,
        self_kv_heads: int,
        peer_kv_heads: int,
        self_pages_per_entry: int = 1,
        peer_pages_per_entry: int = 1,
    ):
        if self_buffers_per_layer != peer_buffers_per_layer:
            raise ValueError(
                "HND buffer count per layer mismatch: "
                f"local={self_buffers_per_layer}, peer={peer_buffers_per_layer}"
            )
        src_offsets = np.asarray(src_layer_offsets, dtype=np.int64)
        dst_offsets = np.asarray(dst_layer_offsets, dtype=np.int64)
        if src_offsets.size == 0 or src_offsets.size != dst_offsets.size:
            raise ValueError(
                "HND layer offsets must be non-empty and equal-length: "
                f"src={src_offsets.size}, dst={dst_offsets.size}"
            )

        # Byte geometry is derived from the per-layer region size registered
        # by storage (always whole bytes) rather than element_bytes x dims
        # arithmetic, so sub-byte dtypes (e.g. NVFP4) stay exact-integer.
        src_buffer_bytes = self._bytes_per_buffer(
            bytes_per_layer=self_bytes_per_layer,
            buffers_per_layer=self_buffers_per_layer,
            side="local",
        )
        dst_buffer_bytes = self._bytes_per_buffer(
            bytes_per_layer=peer_bytes_per_layer,
            buffers_per_layer=peer_buffers_per_layer,
            side="peer",
        )
        src_row_bytes = self._bytes_per_head(src_buffer_bytes, self_kv_heads, side="local")
        dst_row_bytes = self._bytes_per_head(dst_buffer_bytes, peer_kv_heads, side="peer")
        src_page_bytes = self._bytes_per_page(src_row_bytes, self_pages_per_entry, side="local")
        dst_page_bytes = self._bytes_per_page(dst_row_bytes, peer_pages_per_entry, side="peer")
        if src_page_bytes != dst_page_bytes:
            raise ValueError(
                "HND bytes per head and page mismatch: "
                f"local={src_page_bytes}, peer={dst_page_bytes}"
            )
        copied_heads = min(self_kv_heads, peer_kv_heads)
        src_head_idx, dst_head_idx = share_offsets(
            self_head_shard, peer_head_shard, local_units=self_kv_heads, peer_units=peer_kv_heads
        )
        if self_pages_per_entry == peer_pages_per_entry == 1:
            # The copied heads are contiguous in each buffer: one fragment per layer and buffer.
            self._fragment_bytes = copied_heads * src_page_bytes
            src_heads = np.array([src_head_idx], dtype=np.int64)
            dst_heads = np.array([dst_head_idx], dtype=np.int64)
        else:
            # Head rows are longer than one page: one fragment per layer, buffer and head.
            self._fragment_bytes = src_page_bytes
            self.page_strides = (src_page_bytes, dst_page_bytes)
            src_heads = src_head_idx + np.arange(copied_heads, dtype=np.int64)
            dst_heads = dst_head_idx + np.arange(copied_heads, dtype=np.int64)

        # Pre-compute flat 1D offset arrays: one fragment per (layer, buffer, head run)
        # where buffers are the layer's K/V (or scale) buffers laid out
        # back-to-back within the layer's region. Layer starts come from the
        # view's buffer entries, so interleaved role classes (non-uniform
        # layer strides) are handled the same way as everywhere else. At
        # map() time a single np.add.outer(bases, flat_offsets) expands the
        # per-block base pointers.
        self._src_flat_offsets = self._build_flat_offsets(
            layer_offsets=src_offsets,
            buffers_per_layer=self_buffers_per_layer,
            buffer_bytes=src_buffer_bytes,
            head_offsets=src_heads * src_row_bytes,
        )
        self._dst_flat_offsets = self._build_flat_offsets(
            layer_offsets=dst_offsets,
            buffers_per_layer=peer_buffers_per_layer,
            buffer_bytes=dst_buffer_bytes,
            head_offsets=dst_heads * dst_row_bytes,
        )

    @staticmethod
    def _build_flat_offsets(
        *,
        layer_offsets: np.ndarray,
        buffers_per_layer: int,
        buffer_bytes: int,
        head_offsets: np.ndarray,
    ) -> np.ndarray:
        buffer_indices = np.arange(buffers_per_layer, dtype=np.int64)
        return (
            layer_offsets[:, None, None]
            + buffer_bytes * buffer_indices[None, :, None]
            + head_offsets[None, None, :]
        ).ravel()

    @nvtx_range("HNDHeadMismatchMapper.map")
    def map(self, src_regions: SpecRegion, dst_regions: SpecRegion) -> SpecRegionPair:
        src_group = src_regions.memory
        dst_group = dst_regions.memory
        assert src_group.ptrs.size == dst_group.ptrs.size, (
            f"Number of regions of src({src_group.ptrs.size}) and dst({dst_group.ptrs.size}) must match"
        )
        # np.add.outer(ptrs, offsets) produces every (base + offset) combination:
        #   shape (n_blocks, transfer_layers * kv_factor * head_runs)
        # .ravel() flattens in C-order: for each block, emit all layer×kv fragments.
        # The per-fragment offsets are pre-computed in __init__ so map() does a single
        # vectorized add.
        all_src_ptrs = np.add.outer(src_group.ptrs, self._src_flat_offsets).ravel()
        all_dst_ptrs = np.add.outer(dst_group.ptrs, self._dst_flat_offsets).ravel()
        new_src = MemRegionGroup(ptrs=all_src_ptrs, bytes_per_region=self._fragment_bytes)
        new_dst = MemRegionGroup(ptrs=all_dst_ptrs, bytes_per_region=self._fragment_bytes)
        return SpecRegionPair(
            src=SpecRegion(memory=new_src, spec=src_regions.spec),
            dst=SpecRegion(memory=new_dst, spec=dst_regions.spec),
        )

    @staticmethod
    def _bytes_per_buffer(*, bytes_per_layer: int, buffers_per_layer: int, side: str) -> int:
        """Bytes of one buffer (K or V) within a layer's region."""
        if buffers_per_layer <= 0 or bytes_per_layer % buffers_per_layer != 0:
            raise ValueError(
                f"HND layer geometry is not evenly divisible ({side}): "
                f"bytes_per_layer={bytes_per_layer}, buffers_per_layer={buffers_per_layer}"
            )
        return bytes_per_layer // buffers_per_layer

    @staticmethod
    def _bytes_per_head(layer_kv_bytes: int, heads: int, *, side: str) -> int:
        """Bytes of one head's rows within a K/V buffer.

        Byte-granular head slicing is only valid when a head lands on a byte
        boundary; sub-byte dtypes (e.g. NVFP4) satisfy this whenever the
        per-head element count covers whole bytes, which this divisibility
        check enforces without any fractional arithmetic.
        """
        if heads <= 0 or layer_kv_bytes % heads != 0:
            raise ValueError(
                f"HND head slicing is not byte-aligned ({side}): "
                f"layer_kv_bytes={layer_kv_bytes}, kv_heads={heads}"
            )
        return layer_kv_bytes // heads

    @staticmethod
    def _bytes_per_page(row_bytes: int, pages_per_entry: int, *, side: str) -> int:
        """Bytes of one page in a head row that holds ``pages_per_entry`` pages."""
        if pages_per_entry <= 0 or row_bytes % pages_per_entry != 0:
            raise ValueError(
                f"HND head rows do not hold whole pages ({side}): "
                f"row_bytes={row_bytes}, pages_per_entry={pages_per_entry}"
            )
        return row_bytes // pages_per_entry


class NHDHeadMismatchMapper(HNDHeadMismatchMapper):
    """Map heterogeneous KV heads stored token-major as ``[N, H, D]``.

    ``HNDHeadMismatchMapper`` selects one contiguous head range per K/V buffer,
    which is correct for HND storage. In NHD storage, the selected head range
    is contiguous only within one token, so this mapper emits one fragment per
    ``(layer, K/V, token)`` of one page. Only offset precomputation differs from the
    parent; the inherited :meth:`map` consumes ``_src_flat_offsets``,
    ``_dst_flat_offsets``, and ``_fragment_bytes``. An entry that holds several
    pages keeps them in token order, so ``page_strides`` is the size of one page.
    """

    def __init__(
        self,
        *,
        src_layer_offsets: Sequence[int] | np.ndarray,
        dst_layer_offsets: Sequence[int] | np.ndarray,
        self_head_shard: Shard,
        peer_head_shard: Shard,
        tokens_per_page: int,
        self_bytes_per_layer: int,
        peer_bytes_per_layer: int,
        self_buffers_per_layer: int,
        peer_buffers_per_layer: int,
        self_kv_heads: int,
        peer_kv_heads: int,
        self_pages_per_entry: int = 1,
        peer_pages_per_entry: int = 1,
    ) -> None:
        # Deliberately do not call HNDHeadMismatchMapper.__init__: its offsets
        # assume HND-contiguous heads. Initialize the three attributes consumed
        # by the inherited map() with NHD token-granular geometry instead.
        if self_buffers_per_layer != peer_buffers_per_layer:
            raise ValueError(
                "NHD buffer count per layer mismatch: "
                f"local={self_buffers_per_layer}, peer={peer_buffers_per_layer}"
            )
        src_offsets = np.asarray(src_layer_offsets, dtype=np.int64)
        dst_offsets = np.asarray(dst_layer_offsets, dtype=np.int64)
        if src_offsets.size == 0 or src_offsets.size != dst_offsets.size:
            raise ValueError(
                "NHD layer offsets must be non-empty and equal-length: "
                f"src={src_offsets.size}, dst={dst_offsets.size}"
            )
        self_tokens_per_entry = tokens_per_page * self_pages_per_entry
        peer_tokens_per_entry = tokens_per_page * peer_pages_per_entry

        self_bytes_per_token_head = self._bytes_per_token_head(
            bytes_per_layer=self_bytes_per_layer,
            buffers_per_layer=self_buffers_per_layer,
            tokens_per_entry=self_tokens_per_entry,
            heads=self_kv_heads,
        )
        peer_bytes_per_token_head = self._bytes_per_token_head(
            bytes_per_layer=peer_bytes_per_layer,
            buffers_per_layer=peer_buffers_per_layer,
            tokens_per_entry=peer_tokens_per_entry,
            heads=peer_kv_heads,
        )
        if self_bytes_per_token_head != peer_bytes_per_token_head:
            raise ValueError(
                "NHD bytes per token/head mismatch: "
                f"local={self_bytes_per_token_head}, peer={peer_bytes_per_token_head}"
            )
        self._fragment_bytes = min(self_kv_heads, peer_kv_heads) * self_bytes_per_token_head
        if self_pages_per_entry != 1 or peer_pages_per_entry != 1:
            self.page_strides = (
                tokens_per_page * self_kv_heads * self_bytes_per_token_head,
                tokens_per_page * peer_kv_heads * peer_bytes_per_token_head,
            )

        src_head_idx, dst_head_idx = share_offsets(
            self_head_shard, peer_head_shard, local_units=self_kv_heads, peer_units=peer_kv_heads
        )

        self._src_flat_offsets = self._build_flat_offsets(
            layer_offsets=src_offsets,
            buffers_per_layer=self_buffers_per_layer,
            tokens_per_entry=self_tokens_per_entry,
            tokens_per_page=tokens_per_page,
            heads=self_kv_heads,
            bytes_per_token_head=self_bytes_per_token_head,
            head_offset=src_head_idx * self_bytes_per_token_head,
        )
        self._dst_flat_offsets = self._build_flat_offsets(
            layer_offsets=dst_offsets,
            buffers_per_layer=peer_buffers_per_layer,
            tokens_per_entry=peer_tokens_per_entry,
            tokens_per_page=tokens_per_page,
            heads=peer_kv_heads,
            bytes_per_token_head=peer_bytes_per_token_head,
            head_offset=dst_head_idx * peer_bytes_per_token_head,
        )

    @staticmethod
    def _bytes_per_token_head(
        *,
        bytes_per_layer: int,
        buffers_per_layer: int,
        tokens_per_entry: int,
        heads: int,
    ) -> int:
        denominator = buffers_per_layer * tokens_per_entry * heads
        if denominator <= 0 or bytes_per_layer % denominator != 0:
            raise ValueError(
                "NHD region geometry is not evenly divisible: "
                f"bytes_per_layer={bytes_per_layer}, "
                f"buffers_per_layer={buffers_per_layer}, "
                f"tokens_per_entry={tokens_per_entry}, kv_heads={heads}, "
                f"denominator={denominator}"
            )
        return bytes_per_layer // denominator

    @staticmethod
    def _build_flat_offsets(
        *,
        layer_offsets: np.ndarray,
        buffers_per_layer: int,
        tokens_per_entry: int,
        tokens_per_page: int,
        heads: int,
        bytes_per_token_head: int,
        head_offset: int,
    ) -> np.ndarray:
        buffer_indices = np.arange(buffers_per_layer, dtype=np.int64)
        token_indices = np.arange(tokens_per_page, dtype=np.int64)
        token_bytes = heads * bytes_per_token_head
        buffer_bytes = tokens_per_entry * token_bytes
        return (
            layer_offsets[:, None, None]
            + buffer_bytes * buffer_indices[None, :, None]
            + token_bytes * token_indices[None, None, :]
            + head_offset
        ).ravel()


class AttentionPolicy:
    def __init__(self, self_rank_info: RankInfo):
        self._ri = self_rank_info

    @staticmethod
    def _require(cond: bool, reason: str, **kv) -> None:
        """Raise ``ValueError`` with ``reason`` and the given values when ``cond`` is false."""
        if cond:
            return
        details = ", ".join(f"{k}={v!r}" for k, v in kv.items())
        raise ValueError(
            f"AttentionPolicy: incompatible: {reason}" + (f"; {details}" if details else "")
        )

    def _require_equal(self, field: str, local, peer) -> None:
        self._require(local == peer, f"{field} mismatch", local=local, peer=peer)

    @staticmethod
    def validate_peer_compatible(
        self_page_table: Optional[KVCachePageTable],
        peer_page_table: Optional[KVCachePageTable],
    ) -> None:
        """Reject a peer whose PAGED groups declare different replicated roles.

        Pool matching drops a view with no counterpart silently, so an
        index-key side cache the peer never declares would leave the receiver
        holding zeroed state instead of raising. Raises ``ValueError``.
        """
        differing = find_replicated_role_mismatch(self_page_table, peer_page_table, CacheKind.PAGED)
        if differing:
            raise ValueError(
                "AttentionPolicy.validate_peer_compatible: replicated roles differ on "
                f"overlapping layers: {differing}"
            )

    def validate_topology(self, peer_ri: RankInfo) -> None:
        """Reject a peer whose attention cache geometry cannot pair with this rank's."""
        a = self._ri.attention
        b = peer_ri.attention
        self._require_equal("is_mla", a.is_mla, b.is_mla)
        self._require(
            self._ri.cp_size == 1 or peer_ri.cp_size == 1,
            "cp_size must be 1 on at least one side (helix pairs a cp=1 "
            "context instance with a cp=N generation instance)",
            local=self._ri.cp_size,
            peer=peer_ri.cp_size,
        )
        self._require_equal("element_bytes", a.element_bytes, b.element_bytes)
        self._require(
            a.kv_heads_per_rank == b.kv_heads_per_rank
            or float(a.tokens_per_block * a.dims_per_head * a.element_bytes).is_integer(),
            "sub-byte head slicing is not byte-aligned",
            tokens_per_block=a.tokens_per_block,
            dims_per_head=a.dims_per_head,
            element_bytes=a.element_bytes,
        )
        self._require_equal("dims_per_head", a.dims_per_head, b.dims_per_head)
        self._require(
            not a.is_mla or (a.kv_heads_per_rank == 1 and b.kv_heads_per_rank == 1),
            "MLA requires kv_heads_per_rank == 1 for both ranks",
            local=a.kv_heads_per_rank,
            peer=b.kv_heads_per_rank,
        )

    @staticmethod
    def view_kv_heads(pool_view: PoolView) -> int:
        """Require the per-rank head count published by an attention view."""
        heads = pool_view.num_kv_heads
        if heads is None or heads <= 0:
            raise ValueError(
                "Attention pool views must publish a positive num_kv_heads; "
                f"pool={pool_view.pool_idx}, role={sorted(pool_view.pool_role)}, "
                f"num_kv_heads={heads}"
            )
        return heads

    def heads_match(self, self_pv: PoolView, peer_pv: PoolView) -> bool:
        """Whether the matched views hold the same number of heads per rank."""
        return self.view_kv_heads(self_pv) == self.view_kv_heads(peer_pv)

    def duplicate_head_factor(
        self, self_pv: PoolView, peer_pv: PoolView, self_shards: int, peer_shards: int
    ) -> int:
        """Count the connected senders that hold each head of the peer view.

        Each side splits ``heads per rank x shards`` heads, counting a duplicated head once per
        rank that holds it. More local shards than heads (an MLA latent on every TP rank, or
        GQA heads fewer than ranks) give several local copies of one peer head.
        """
        local = self.view_kv_heads(self_pv) * self_shards
        peer = self.view_kv_heads(peer_pv) * peer_shards
        return max(1, local // peer)

    def build_mapper(
        self,
        *,
        peer_ri: RankInfo,
        mapper_kind: MapperKind,
        self_layer_offsets: "Sequence[int] | np.ndarray",
        peer_layer_offsets: "Sequence[int] | np.ndarray",
        self_bytes_per_layer: int,
        peer_bytes_per_layer: int,
        self_buffers_per_layer: int = 1,
        peer_buffers_per_layer: int = 1,
        self_lg=None,
        peer_lg=None,
        self_pv=None,
        peer_pv=None,
        self_head_shard: Shard,
        peer_head_shard: Shard,
        self_pages_per_entry: int = 1,
        peer_pages_per_entry: int = 1,
    ) -> RegionMapperBase:
        """Pick the mapper for one view pair.

        Every view is entries-driven: layer selection always uses explicit
        slot-relative per-layer byte offsets, never positional arithmetic
        (other role classes may interleave between this class's layers).
        The kind only decides the two irreducible semantic differences:

        - REPLICATED skips head matching entirely (bytes are identical on
          every TP rank; the registrar elects one sender).
        - Under head mismatch, HND (INDEXED) slices one contiguous head
          range per K/V buffer, while NHD must slice inside every token.

        ``self_head_shard`` and ``peer_head_shard`` are the head shards of the
        two view placements. Head-matched views of any kind collapse into IntactMapper,
        whose run merging degrades to a single whole-region copy per block
        when the selected layers are contiguous on both sides. An entry that
        holds several pages always takes a head mapper, which copies one page.
        """
        self_ring = getattr(self_pv, "ring_slot_bytes", None)
        peer_ring = getattr(peer_pv, "ring_slot_bytes", None)
        if mapper_kind == MapperKind.REPLICATED and (self_ring or peer_ring):
            if self_ring != peer_ring:
                raise ValueError(
                    f"Ring cache slot size mismatch: local={self_ring}, peer={peer_ring}"
                )
        if (
            mapper_kind == MapperKind.REPLICATED
            and self_ring
            and self_bytes_per_layer != peer_bytes_per_layer
        ):
            # Equal rings place every position in the same slot, so the
            # region copy below already moves them; only unequal rings need
            # the position-wise copy.
            return RingMapper(
                self_layer_offsets,
                peer_layer_offsets,
                slot_bytes=self_ring,
                src_num_slots=self_bytes_per_layer // self_ring,
                dst_num_slots=peer_bytes_per_layer // peer_ring,
            )
        if mapper_kind == MapperKind.REPLICATED:
            return ReplicatedMapper(
                self_layer_offsets,
                peer_layer_offsets,
                self_bytes_per_layer,
                peer_bytes_per_layer,
            )

        if self_pv is None or peer_pv is None:
            raise ValueError("Both pool views are required for per-view head geometry")
        single_page_entries = self_pages_per_entry == peer_pages_per_entry == 1
        if single_page_entries and self.heads_match(self_pv, peer_pv):
            return IntactMapper(
                self_layer_offsets,
                peer_layer_offsets,
                self_bytes_per_layer,
                peer_bytes_per_layer,
                mapper_name=mapper_kind.name,
            )

        geometry = dict(
            src_layer_offsets=self_layer_offsets,
            dst_layer_offsets=peer_layer_offsets,
            self_head_shard=self_head_shard,
            peer_head_shard=peer_head_shard,
            self_bytes_per_layer=self_bytes_per_layer,
            peer_bytes_per_layer=peer_bytes_per_layer,
            self_buffers_per_layer=self_buffers_per_layer,
            peer_buffers_per_layer=peer_buffers_per_layer,
            self_kv_heads=self.view_kv_heads(self_pv),
            peer_kv_heads=self.view_kv_heads(peer_pv),
            self_pages_per_entry=self_pages_per_entry,
            peer_pages_per_entry=peer_pages_per_entry,
        )
        if mapper_kind == MapperKind.NHD:
            # Registration requires the same page width on both sides.
            return NHDHeadMismatchMapper(tokens_per_page=self._ri.tokens_per_page, **geometry)
        return HNDHeadMismatchMapper(**geometry)
